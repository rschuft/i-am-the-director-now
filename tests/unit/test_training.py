"""Actor LoRA training (post-S13 L1b): the recipe, the training set, the export, the discovery of trained LoRAs, the
job's state machine (with a fake trainer process), the runtime's pause / reload, the API and the assets.

Nothing here runs the trainer or touches a GPU: the driver's processes are replaced by :class:`FakeChild`, which
writes the driver's progress events and a small safetensors checkpoint the way the real driver does. The real
trainer is exercised by the opt-in GPU proof (build provenance, post-S13 L1b).
"""

from __future__ import annotations

import json
import struct
import subprocess
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from i_am_the_director_now.cast import geometry as geo
from i_am_the_director_now.cast.library import CastLibrary, CastRejected
from i_am_the_director_now.domain.coordinator import SubmissionRejected
from i_am_the_director_now.application.runtime import GpuSelection, SceneRuntime
from i_am_the_director_now.domain.types import IdentityLora
from i_am_the_director_now.models import lora as loras
from i_am_the_director_now.models import training_assets as assets
from i_am_the_director_now.models.formats import read_safetensors_header
from i_am_the_director_now.models.layout import pending_deletes
from i_am_the_director_now.models.overrides import HashCache, select_lora_slot
from i_am_the_director_now.persistence.store import MediaRoots, SqliteSceneStore
from i_am_the_director_now.persistence.training import TrainingRows
from i_am_the_director_now.settings import STATE_ROOT_ENV, Settings
from i_am_the_director_now.steering.prompts import PromptCatalog
from i_am_the_director_now.training import dataset, environment, export, jobs, recipe

from .test_api import BASE, GPU, REPO, TIMEOUT, _jpeg, _seed
from .training_fakes import (MODEL, TARGETS, FakeChild, fake_detect, lora_tensors, no_downloads, plenty_memory,
                             train_ok, write_safetensors)
from .test_cast import CastRig, FakeDetector, _png_bytes

# --- the recipe and the training set --------------------------------------------------------------------------


def _paths(tmp_path: Path) -> recipe.Paths:
    return recipe.Paths(tmp_path / "job", tmp_path / "dev.safetensors", tmp_path / "te.safetensors", tmp_path / "vae.safetensors")


def test_the_trainer_config_is_the_recipe_on_stills(tmp_path) -> None:
    cfg = recipe.trainer_config(_paths(tmp_path), "adarxk")
    strategy = cfg["training_strategy"]
    assert strategy["name"] == "flexible" and strategy["training_mode"] == "lora"
    assert strategy["lora"] == {"rank": 32, "alpha": 32, "dropout": 0.0, "target_modules": list(recipe.TARGET_MODULES)}
    assert strategy["quantization"] == "int8-quanto"
    assert strategy["data"]["resolution_buckets"] == [[768, 448, 1], [448, 768, 1]]
    assert strategy["data"]["lora_trigger"] == "adarxk"  # prepended by the trainer: the Cast's training caption
    assert strategy["data"]["num_dataloader_workers"] == 0 and strategy["data"]["encode_num_workers"] == 0
    assert strategy["video"] == {"is_generated": True, "latents_dir": "latents", "conditions": []}  # stills: no first frame
    # Post-S13 C2a: one result sample (the trigger in a fixed sentence, 576x320x25, seed 42, silent) at step 0 and
    # every 500 steps: step 0 is the base model, the last step the LoRA (the with/without pair).
    assert strategy["validation"] == {"samples": [{"prompt": recipe.sample_prompt("adarxk")}],
                                      "video_dims": [576, 320, 25], "frame_rate": 24.0, "seed": 42,
                                      "generate_audio": False} and cfg["wandb"] == {"enabled": False}  # fmt: skip
    assert cfg["validation"] == {"interval": 500, "skip_initial_validation": False}
    assert recipe.sample_prompt("adarxk").startswith("adarxk, a person, looks into the camera")
    assert strategy["optimizer"]["learning_rate"] == 1e-4 and strategy["optimizer"]["gradient_checkpointing"] is True
    assert cfg["optimization"]["steps"] == 1500 and cfg["optimization"]["batch_size"] == 1
    assert cfg["checkpoints"]["interval"] == 250 and cfg["checkpoints"]["precision"] == "bfloat16"
    assert strategy["model"]["load_text_encoder_in_8bit"] is False  # bitsandbytes is Linux-only
    with pytest.raises(ValueError):
        recipe.trainer_config(_paths(tmp_path), "  ")


def _photo_row(i: int, folder: Path, *, caption: str | None = "a woman", size=(768, 448), crop: bool = True) -> dict:
    row = {"photo_id": f"photo_{i:016x}", "crop_file": None, "crop_sha256": None, "caption": caption,
           "crop_width": size[0], "crop_height": size[1]}  # fmt: skip
    if crop:
        path = folder / f"photo_{i:016x}.crop-0000000{i % 10}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(_png_bytes(size, (i * 7 % 255, 90, 120)))
        row.update(crop_file=path.name, crop_sha256=dataset._sha256(path))
    return row


def test_readiness_needs_eight_captioned_crops_and_warns_below_fifteen(tmp_path) -> None:
    folder = tmp_path / "cast"
    rows = [_photo_row(i, folder) for i in range(7)] + [_photo_row(7, folder, caption=None)]
    r = dataset.readiness(rows)
    assert (r["ready"], r["cropped"], r["can_train"]) == (7, 8, False) and "wait for a caption" in r["note"]
    rows[-1]["caption"] = "a woman"
    r = dataset.readiness(rows)
    assert r["can_train"] and "15 or more" in r["note"]
    rows += [_photo_row(i, folder) for i in range(8, 15)]
    assert dataset.readiness(rows)["note"] is None
    assert "Add photos" in dataset.readiness([_photo_row(1, folder, crop=False)])["note"]


def test_the_training_set_is_copied_with_its_captions_and_verified(tmp_path) -> None:
    folder = tmp_path / "cast"
    rows = [_photo_row(i, folder, size=(768, 448) if i % 2 else (448, 768)) for i in range(9)]
    rows[0]["crop_sha256"] = "0" * 64  # changed since: left out
    stills = dataset.stills_of(rows, folder)
    assert len(stills) == 8
    summary = dataset.write_dataset(stills, tmp_path / "job")
    assert summary["photos"] == 8 and summary["landscape"] + summary["portrait"] == 8
    data = json.loads((tmp_path / "job" / "dataset.json").read_text(encoding="utf-8"))
    assert [d["caption"] for d in data] == ["a woman"] * 8  # without the trigger: the trainer prepends it
    assert all((tmp_path / "job" / d["video"]).is_file() and d["video"].startswith("stills/") for d in data)
    with pytest.raises(dataset.DatasetRejected):
        dataset.write_dataset(stills[:7], tmp_path / "job2")
    odd = [dataset.Still(s.photo_id, s.crop, s.sha256, s.caption, 512, 512) for s in stills]
    with pytest.raises(dataset.DatasetRejected, match="bucket"):
        dataset.write_dataset(odd, tmp_path / "job3")


# --- the export and the discovery of trained LoRAs -------------------------------------------------------------


def _metadata(trigger: str = "adarxk", actor: str = "actor_00000000000000aa") -> dict[str, str]:
    return export.metadata_for(trigger=trigger, actor_id=actor, job_id="train_0000000000000001", steps=1500,
                               recipe=recipe.recipe_summary(), trainer=jobs.TRAINER, dataset={"photos": 16},
                               base_model=recipe.BASE_MODEL_LABEL)  # fmt: skip


def test_the_export_adds_metadata_the_detection_reads_and_keeps_the_tensors(tmp_path) -> None:
    weights = write_safetensors(tmp_path / "weights.safetensors", lora_tensors())
    out = tmp_path / "with.safetensors"
    export.rewrite_metadata(weights, out, _metadata())
    a, b = read_safetensors_header(weights), read_safetensors_header(out)
    assert a.structure() == b.structure()
    def data(path: Path) -> bytes:
        raw = path.read_bytes()
        return raw[8 + struct.unpack("<Q", raw[:8])[0]:]

    assert data(weights) == data(out) and len(data(out)) > 0  # the tensor bytes are copied unchanged
    found = loras.detect(b)
    assert (found.kind, found.trigger, found.base_model) == ("identity", "adarxk", "LTX-2.5 dev")
    assert found.evidence["trigger"] == "header metadata iatdn.trigger"
    assert json.loads(b.metadata["iatdn.recipe"])["rank"] == 32 and b.metadata["iatdn.steps"] == "1500"
    fmt = loras.inspect_file(b, MODEL, found.kind)
    assert fmt.ranks == (2,) and len(fmt.targets) == 2 and fmt.prefixed


def _loras(folder: Path) -> list[str]:
    """The LoRA folders of a trained\\ folder (its retired\\ and .staging\\ aside, post-S13 L7)."""
    return sorted(p.name for p in folder.iterdir() if p.name not in (export.RETIRED, export.TRAINED_STAGING))


def test_install_is_atomic_and_keeps_one_lora_per_actor(tmp_path) -> None:
    trained = tmp_path / "models" / "overrides" / "video" / "ltx-2.5" / "trained"  # post-S13 L7: in its video model
    weights = write_safetensors(tmp_path / "w.safetensors", lora_tensors())
    actor = "actor_00000000000000aa"
    assert export.next_version(trained, actor) == 1
    first = export.install(trained, actor, export.lora_id_for(actor, 1), weights, _metadata())
    assert first == trained / f"{actor}-1" and [p.name for p in first.iterdir()] == [f"{actor}-1.safetensors"]
    assert export.next_version(trained, actor) == 2
    second = export.install(trained, actor, export.lora_id_for(actor, 2), weights, _metadata())
    assert _loras(trained) == [second.name]  # the earlier one is retired
    assert (trained / "retired" / f"{actor}-1").is_dir() and export.next_version(trained, actor) == 3
    assert not any((trained / ".staging").iterdir())
    with pytest.raises(export.ExportError):
        export.install(trained, actor, second.name, weights, _metadata())


def test_deleted_actors_loras_are_removed_at_the_next_start(tmp_path) -> None:
    training, trained = tmp_path / "training", tmp_path / "trained"
    weights = write_safetensors(tmp_path / "w.safetensors", lora_tensors())
    for actor in ("actor_00000000000000aa", "actor_00000000000000bb"):
        export.install(trained, actor, export.lora_id_for(actor, 1), weights, _metadata(actor=actor))
    export.schedule_removal(training, "actor_00000000000000aa")
    assert (trained / "actor_00000000000000aa-1").is_dir()  # the running launch may have it fused
    assert export.purge_scheduled(training, trained) == ["actor_00000000000000aa-1"]
    assert _loras(trained) == ["actor_00000000000000bb-1"]
    assert export.scheduled(training) == []


def _transformer_header(tmp_path: Path):
    path = write_safetensors(tmp_path / "transformer.safetensors",
                             {f"model.diffusion_model.{t}.weight": ("BF16", (8, 8)) for t in TARGETS})  # fmt: skip
    return lambda: read_safetensors_header(path)


def test_trained_loras_load_after_the_override_slot_within_the_limits(tmp_path) -> None:
    overrides = tmp_path / "overrides"
    trained = overrides / "video" / "ltx-2.5" / "trained"  # post-S13 L7
    weights = write_safetensors(tmp_path / "w.safetensors", lora_tensors())
    write_safetensors(overrides / "lora" / "mine" / "mine.safetensors", lora_tensors(), {"iatdn.trigger": "mine"})
    # An actor LoRA by its manifest (post-S13 W23: one of no declared role is a plain video LoRA, outside the actors'
    # limit; tests/unit/test_plain_loras.py).
    (overrides / "lora" / "mine" / "manifest.toml").write_text('kind = "identity"\n', encoding="utf-8")
    for actor in ("actor_00000000000000aa", "actor_00000000000000bb"):
        export.install(trained, actor, export.lora_id_for(actor, 1), weights, _metadata(trigger=actor[-6:], actor=actor))
    hashes = HashCache(tmp_path / "hashes.json")
    found, reports = select_lora_slot(overrides, _transformer_header(tmp_path), hashes, trained=trained)
    assert [lo.id for lo in found] == ["mine", "actor_00000000000000aa-1"]  # identity LoRAs: two at most
    assert found[1].ref == ("overrides/video/ltx-2.5/trained/actor_00000000000000aa-1/"
                            "actor_00000000000000aa-1.safetensors")  # fmt: skip
    assert found[1].trigger == "0000aa" and found[1].base_model == "LTX-2.5 dev"
    by_slot = {r.slot: r for r in reports}
    assert by_slot["trained/actor_00000000000000bb-1"].status == "rejected"
    assert "over the limit" in by_slot["trained/actor_00000000000000bb-1"].reason
    # The override slot switched off: the trained LoRAs still load (they are the app's own).
    found, _ = select_lora_slot(overrides, _transformer_header(tmp_path), hashes, frozenset({"lora"}),
                                trained=trained)  # fmt: skip
    assert [lo.id for lo in found] == ["actor_00000000000000aa-1", "actor_00000000000000bb-1"]
    # Post-S13 L7: IATDN_DISABLE_OVERRIDES=trained ignores them (never listed); a LoRA trained on another family is not
    # offered for this one.
    found, _ = select_lora_slot(overrides, _transformer_header(tmp_path), hashes, frozenset({"lora", "trained"}),
                                trained=trained)  # fmt: skip
    assert found == ()
    found, reports = select_lora_slot(overrides, _transformer_header(tmp_path), hashes, frozenset({"lora"}),
                                      trained=trained, family="wan")  # their header says ltx  # fmt: skip
    assert found == () and "offered only for a video model of that family" in reports[-1].reason
    found, _ = select_lora_slot(overrides, _transformer_header(tmp_path), hashes, frozenset({"lora"}),
                                trained=[("ltx-2.5", trained, "ltx")])  # fmt: skip
    assert [lo.id for lo in found] == ["actor_00000000000000aa-1", "actor_00000000000000bb-1"]
    found, _ = select_lora_slot(overrides, _transformer_header(tmp_path), hashes)  # no trained folder: as before L1b
    assert [lo.id for lo in found] == ["mine"]


def test_the_worker_gets_the_apps_state_root(tmp_path) -> None:
    from i_am_the_director_now.inference.client import default_worker_config

    plain = Settings(repo_root=tmp_path / "clone")
    assert default_worker_config(plain).extra_env == ()
    rooted = Settings(repo_root=tmp_path / "clone", state_root=tmp_path / "state")
    assert dict(default_worker_config(rooted).extra_env) == {STATE_ROOT_ENV: str((tmp_path / "state").resolve())}


# --- the dev transformer --------------------------------------------------------------------------------------


def test_the_dev_transformer_pin_matches_the_ltx_bundle_revision() -> None:
    lock = json.loads((REPO / "models.lock.json").read_text(encoding="utf-8"))
    assert assets.DEV_TRANSFORMER.revision == lock["bundles"]["ltx"]["revision"]
    assert assets.DEV_TRANSFORMER.size == 42018190584 and len(assets.DEV_TRANSFORMER.sha256) == 64


def test_the_dev_transformer_is_hashed_once_and_refused_when_wrong(tmp_path) -> None:
    settings = Settings(repo_root=tmp_path / "clone")
    small = assets.TrainingAsset("t", "diffusion_models/t.safetensors", "0" * 40, 4, "", "test")
    path = assets.asset_path(settings, small)
    assert assets.status(settings, small)["state"] == "missing"
    with pytest.raises(assets.TrainingAssetUnavailable, match="not downloaded: press Train again"):
        assets.verified_transformer(settings, small)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"abcd")
    real = assets.sha256_file(path)
    pinned = assets.TrainingAsset("t", small.path, small.revision, 4, real, "test")
    calls = []
    hasher = lambda p: calls.append(p) or assets.sha256_file(p)  # noqa: E731
    assert assets.status(settings, pinned)["state"] == "unverified"
    assert assets.verified_transformer(settings, pinned, hasher=hasher) == path
    assert assets.verified_transformer(settings, pinned, hasher=hasher) == path and len(calls) == 1  # remembered
    assert assets.status(settings, pinned)["state"] == "verified"
    wrong = assets.TrainingAsset("t", small.path, small.revision, 4, "f" * 64, "test")
    with pytest.raises(assets.TrainingAssetUnavailable, match="does not match"):
        assets.verified_transformer(settings, wrong, hasher=hasher)
    assert assets.status(settings, wrong)["state"] == "mismatch"
    path.write_bytes(b"abcde")
    with pytest.raises(assets.TrainingAssetUnavailable, match="is not complete: press Train again"):
        assets.verified_transformer(settings, pinned)


def test_the_doctor_reports_the_training_assets(tmp_path, monkeypatch) -> None:
    from i_am_the_director_now import doctor

    settings = Settings(repo_root=tmp_path / "clone")
    ctx = SimpleNamespace(settings=settings)
    check = doctor.check_training(ctx)
    assert check.status == "WARN" and "downloads it (about 42 GB) when an actor LoRA is first trained" in check.detail
    assert "after asking" in check.detail and check.fix.startswith("or fetch it now with")  # the fallback
    # post-S13 T1: the fix names the folder inside the system video model
    assert str(Path(".local", "models", "downloaded", "video", "ltx-2.5", "training", "diffusion_models")) in check.fix
    monkeypatch.setattr(assets, "status", lambda s, a=assets.DEV_TRANSFORMER: {"state": "verified"})
    assert doctor.check_training(ctx).status == "OK"


# --- the training environment ----------------------------------------------------------------------------------


def _clone(tmp_path: Path) -> Settings:
    root = tmp_path / "clone"
    (root / ".venv" / "Scripts").mkdir(parents=True)
    (root / ".venv" / "Scripts" / "python.exe").write_bytes(b"")
    (root / ".local" / "tools" / "uv").mkdir(parents=True)
    (root / ".local" / "tools" / "uv" / "uv.exe").write_bytes(b"")
    (root / "pyproject.toml").write_text("", encoding="utf-8")
    (root / "components.lock.toml").write_text((REPO / "components.lock.toml").read_text(encoding="utf-8"),
                                               encoding="utf-8")  # fmt: skip
    return Settings(repo_root=root)


def test_the_environment_is_built_once_from_hashed_pins_and_the_app_site(tmp_path) -> None:
    settings = _clone(tmp_path)
    calls = []

    def run(args, env):
        calls.append(list(args))
        if "venv" in args:
            environment.venv_python(settings.training_venv_dir).parent.mkdir(parents=True, exist_ok=True)
            environment.venv_python(settings.training_venv_dir).write_bytes(b"")
            return 0, ""
        if args[-1] == "probe":
            return 0, "noise\n" + environment.PROBE_MARK + json.dumps({"ltx-trainer": "1.6.2"}) + "\nleaked 3 types\n"
        assert env["UV_CACHE_DIR"].endswith("cache\\uv") or env["UV_CACHE_DIR"].endswith("cache/uv")
        return 0, ""

    env = environment.ensure_environment(settings, run=run, build=True)
    assert env.stamp["probe"] == {"ltx-trainer": "1.6.2"} and environment.is_current(settings)
    hashed = next(c for c in calls if "--require-hashes" in c)
    assert "--no-deps" in hashed and hashed[-1] == str(environment.REQUIREMENTS)
    trainer = next(c for c in calls if c[-1].startswith("ltx-trainer @ git+"))
    assert "--no-deps" in trainer and "f0f2f8607189c78a72420b2b63cb1975b5eca179" in trainer[-1]
    pth = (environment.site_packages(settings.training_venv_dir) / environment.APP_SITE_PTH).read_text(encoding="utf-8")
    assert pth.startswith("import site; site.addsitedir(") and ".venv" in pth
    count = len(calls)
    environment.ensure_environment(settings, run=run, build=True)
    assert len(calls) == count  # current: nothing rebuilt


def test_a_failed_environment_build_leaves_nothing_behind(tmp_path) -> None:
    settings = _clone(tmp_path)

    def run(args, env):
        if "venv" in args:
            environment.venv_python(settings.training_venv_dir).parent.mkdir(parents=True, exist_ok=True)
            return 0, ""
        return 1, "error: Failed to fetch: https://pypi.org/simple/peft/\n"

    with pytest.raises(environment.TrainingEnvironmentError, match="Failed to fetch"):
        environment.ensure_environment(settings, run=run, build=True)
    assert not settings.training_venv_dir.exists()


def test_the_requirements_are_pinned_and_hashed() -> None:
    text = environment.REQUIREMENTS.read_text(encoding="utf-8")
    names = [line.split("==")[0] for line in text.splitlines() if line and not line.startswith((" ", "#"))]
    assert names == ["ninja", "optimum-quanto", "pandas", "peft", "python-dateutil", "tzdata"]
    assert "wandb" not in text and "openai" not in text and "google-genai" not in text and "heif" not in text
    assert text.count("--hash=sha256:") >= len(names)


def test_the_driver_stubs_wandb_and_reports_events(tmp_path) -> None:
    from i_am_the_director_now.training import driver

    events = driver.Events(tmp_path / "e.jsonl")
    events.emit("step", step=1, loss=0.5)
    events.emit("done", checkpoint="x")
    lines = [json.loads(x) for x in (tmp_path / "e.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [x["event"] for x in lines] == ["step", "done"] and lines[0]["loss"] == 0.5


# --- the job, with a fake trainer -------------------------------------------------------------------------------


class FakeHost:
    def __init__(self) -> None:
        self.calls: list[str] = []
        self.busy: str | None = None
        self.loaded: list[str] = []
        self.paused: str | None = None

    def training_busy_reason(self):
        return self.busy

    def pause_renders(self, reason):
        self.calls.append("pause")
        self.paused = reason
        self.hold = object()
        return self.hold

    def stop_renderer(self, hold):
        assert hold is self.hold
        self.calls.append("stop")

    def reload_models(self):
        self.calls.append("reload")
        return {"loaded": list(self.loaded)}

    def resume_renders(self, hold):
        assert hold is self.hold
        self.calls.append("resume")
        self.paused = None


class JobRig:
    def __init__(self, tmp_path: Path, script=train_ok, steps: int = 6) -> None:
        self.settings = Settings(repo_root=tmp_path / "clone", state_root=tmp_path / "state")
        self.store = SqliteSceneStore.open(self.settings.state_db_file, MediaRoots(
            tmp_path / "m" / "u", tmp_path / "m" / "s", tmp_path / "m" / "p", self.settings.cast_dir))  # fmt: skip
        self.cast = CastLibrary(self.settings.cast_dir, self.store, detector=FakeDetector(), caption_thread=False)
        self.host = FakeHost()
        self.children: list[FakeChild] = []
        self.script = script
        self.steps = steps
        self.measure = plenty_memory
        self.runner = self.make_runner()

    def make_runner(self) -> jobs.TrainingRunner:
        def spawn(args, **kw):
            child = FakeChild(args, script=self.script, **kw)
            self.children.append(child)
            return child

        return jobs.TrainingRunner(
            self.settings, self.store, self.cast, self.host, spawn=spawn, environment=lambda s, log: Path("python.exe"),
            assets=lambda s: Path("dev.safetensors"), base_files=lambda s: (Path("te"), Path("vae")), detect=fake_detect,
            measure=self.measure, steps=self.steps, checkpoint_every=3, poll_s=0.01, picture=None, downloads=no_downloads(self.settings),
        )  # fmt: skip

    def actor(self, photos: int = 9, name: str = "Ada") -> str:
        aid = self.cast.create_actor(name)["actor_id"]
        for i in range(photos):
            path = self.settings.state_root / f"in{i}.png"
            path.write_bytes(_png_bytes((1200, 900), (i * 20 % 255, 100, 140)))
            photo = self.cast.add_photo(aid, path)
            self.cast.update_photo(photo["photo_id"], caption=f"a woman with dark hair, photo {i}")
        return aid

    def wait(self, timeout: float = TIMEOUT) -> dict:
        deadline = time.monotonic() + timeout
        while self.runner.running:
            if time.monotonic() > deadline:
                raise TimeoutError("the job did not end")
            threading.Event().wait(0.01)
        return TrainingRows(self.store).jobs()[0]

    def close(self) -> None:
        self.runner.close()
        self.cast.close()
        self.store.close()


@pytest.fixture
def job_rig(tmp_path):
    rig = JobRig(tmp_path)
    yield rig
    rig.close()


def test_a_job_trains_exports_detects_binds_and_restarts_rendering(job_rig) -> None:
    rig = job_rig
    aid = rig.actor()
    trigger = rig.cast.rows.actor(aid)["trigger"]
    rig.host.loaded = ["ada-0001"]
    view = rig.runner.start(aid)
    assert view["state"] in jobs.STATES and view["running"]
    job = rig.wait()
    assert job["state"] == "done" and job["lora_id"] == "ada-0001", job
    assert job["message"] == f"Bound: ada-0001. Scenes with Ada use it from the next segment."
    assert rig.host.calls == ["pause", "stop", "reload", "resume"] and rig.host.paused is None
    assert [c.command for c in rig.children] == ["preprocess", "train"]
    assert rig.children[1].config["training_strategy"]["data"]["lora_trigger"] == trigger
    folder = rig.settings.trained_lora_dir / "ada-0001"
    header = read_safetensors_header(folder / f"ada-0001.safetensors")
    assert header.metadata["iatdn.trigger"] == trigger and header.metadata["iatdn.actor_id"] == aid
    assert header.metadata["iatdn.base_model"] == "LTX-2.5 dev" and header.metadata["iatdn.kind"] == "identity"
    actor = rig.cast.actor_view(aid)
    assert actor["lora_id"] == "ada-0001" and actor["lora_training"] is False
    job_dir = rig.settings.training_jobs_dir / job["job_id"]
    assert sorted(p.name for p in job_dir.iterdir()) == ["config.json", "dataset.json", "events.jsonl", "prepared.json",
                                                         "stills"]  # post-S13 C2c: the background record (kept)
    assert len(list((job_dir / "stills").iterdir())) == 9
    assert job["dataset"]["photos"] == 9 and job["stats"]["loss_first"] == 0.99
    assert job["stats"]["memory"]["max_vram_peak_gib"] == 30.1 and job["stats"]["step_s"] == 0.6
    assert set(job["stats"]["phases_s"]) >= {"preparing", "preprocessing", "loading", "training", "exporting"}
    # Train again: version 2, the first retired.
    rig.host.loaded = ["ada-0002"]
    rig.runner.start(aid)
    assert rig.wait()["lora_id"] == "ada-0002"
    assert _loras(rig.settings.trained_lora_dir) == ["ada-0002"]
    assert header.metadata["iatdn.base_video_model"] == "ltx-2.5" and header.metadata["iatdn.family"] == "ltx"
    assert rig.settings.trained_lora_dir == rig.settings.state_root / "models" / "overrides" / "video" / "ltx-2.5" / "trained"


# How a training job of a build before the page's one rule for errors ended: technical text, made up here.
EARLIER = ("Training failed while training: the train step stopped (exit 0xC0000005): KeyError: 'made_up'; "
           "see logs\\training.log")  # fmt: skip


def test_the_cast_shows_a_stored_training_failure_only_in_words_written_for_it(job_rig) -> None:
    """A job that failed in an earlier build kept technical text as its message: the Cast gets plain words instead. A
    failure of this build keeps its words once the job has ended (the view reads it from the store), and so does a job
    the app's stop cut off."""
    rig = job_rig
    rows, old, cut = TrainingRows(rig.store), rig.actor(name="Old"), rig.actor(name="Cut")
    rows.insert("train_0000000000000001", old, recipe.recipe_summary(rig.steps))  # as an earlier build wrote it
    rows.update("train_0000000000000001", {"state": "failed", "message": EARLIER})
    rows.insert("train_0000000000000002", cut, recipe.recipe_summary(rig.steps))  # left running by an earlier build
    rig.runner = rig.make_runner()  # the next launch marks it interrupted
    now = rig.actor(name="Now")
    rig.runner._assets = lambda settings: (_ for _ in ()).throw(jobs.TrainingFailed("the made-up lamp is off"))  # noqa: SLF001
    rig.runner.start(now)
    assert rig.wait()["state"] == "failed"
    last = rig.runner.view()["last"]
    assert "KeyError" not in json.dumps(last) and "training.log" not in json.dumps(last), last[old]
    assert last[old]["message"] == "Training failed. Press Train again; if it fails again, restart the app."
    assert last[cut]["message"] == jobs.INTERRUPTED
    assert last[now]["message"] == "Training failed while preparing the training set: the made-up lamp is off"
    assert rows.jobs(old)[0]["message"] == EARLIER  # the record keeps what it was

def test_the_view_says_rendering_is_paused_only_while_the_job_holds_the_gpu(job_rig) -> None:
    """Until it takes the GPU a training only prepares and scenes render as usual; a take that is refused pauses
    nothing, and once it gave the GPU back nothing is paused either."""
    rig = job_rig
    aid = rig.actor()
    seen: list[tuple[str, bool, bool]] = []

    def note(when: str) -> None:
        view = rig.runner.view()
        assert view["running"]["running"] is True, when
        seen.append((when, view["running"]["rendering_paused"], view["paused_note"] is not None))

    real = {name: getattr(rig.runner, name) for name in ("_assets", "_hand_off", "_cleanup")}
    rig.runner._assets = lambda s: (note("preparing"), real["_assets"](s))[1]
    rig.runner._hand_off = lambda live, hold: (note("held"), real["_hand_off"](live, hold))[1]
    rig.runner._cleanup = lambda job_id: (note("given back"), real["_cleanup"](job_id))[1]
    pause = rig.host.pause_renders
    rig.host.pause_renders = lambda reason: (note("taking"), pause(reason))[1]
    rig.runner.start(aid)
    assert rig.wait()["state"] == "done"
    assert seen == [("preparing", False, False), ("taking", False, False), ("held", True, True),
                    ("given back", False, False)]  # fmt: skip
    assert rig.runner.view()["paused_note"] is None

    def refused(reason: str):  # noqa: ANN202
        raise SubmissionRejected("a scene is being started; start this when it is ready")

    seen.clear()
    rig.host.pause_renders = refused
    rig.runner.start(aid)
    assert rig.wait()["state"] == "failed"
    assert seen == [("preparing", False, False), ("given back", False, False)]


def test_a_lora_not_loaded_is_said_plainly_and_the_job_starts_no_worker(job_rig) -> None:
    rig = job_rig
    aid = rig.actor()
    rig.runner.start(aid)
    message = rig.wait()["message"]
    assert "not loaded now: at most two identity LoRAs" in message and "restart" not in message.lower()
    assert rig.host.calls[-2:] == ["reload", "resume"]  # the models selected again, rendering resumed; nothing more


def test_training_is_refused_with_too_few_photos_while_busy_or_while_another_trains(job_rig) -> None:
    rig = job_rig
    few = rig.actor(photos=5, name="Bea")
    with pytest.raises(jobs.TrainingRejected, match="5 of the 8"):
        rig.runner.start(few)
    with pytest.raises(KeyError):
        rig.runner.start("actor_ffffffffffffffff")
    aid = rig.actor()
    rig.host.busy = "a segment is being made; train when it is published"
    with pytest.raises(jobs.TrainingRejected, match="segment"):
        rig.runner.start(aid)
    rig.host.busy = None
    gate = threading.Event()

    def slow(child):
        if child.command == "preprocess":
            gate.wait(TIMEOUT)
        train_ok(child)

    rig.script = slow
    rig.runner = rig.make_runner()
    rig.runner.start(aid)
    with pytest.raises(jobs.TrainingRejected, match="one training runs at a time"):
        rig.runner.start(aid)
    assert rig.runner.training_actor() == aid
    gate.set()
    assert rig.wait()["state"] == "done"
    assert TrainingRows(rig.store).jobs(few) == []  # refused: no row


def test_cancel_kills_the_trainer_and_restarts_rendering_without_a_lora(job_rig) -> None:
    rig = job_rig
    started = threading.Event()

    def hang(child):
        if child.command == "preprocess":
            train_ok(child)
            return
        child.emit("phase", phase="train", total=6)
        child.emit("step", step=1, total=6, loss=0.9, step_s=0.6)
        started.set()  # then never ends on its own

    rig.script = hang
    rig.runner = rig.make_runner()
    aid = rig.actor()
    rig.runner.start(aid)
    assert started.wait(TIMEOUT)
    deadline = time.monotonic() + TIMEOUT
    while rig.runner.view()["running"]["state"] != "training":
        assert time.monotonic() < deadline
        threading.Event().wait(0.01)
    view = rig.runner.cancel()
    assert view is not None and view["actor_id"] == aid
    job = rig.wait()
    assert job["state"] == "cancelled" and job["message"] == "Cancelled." and job["lora_id"] is None
    assert rig.children[-1].killed
    assert rig.host.calls == ["pause", "stop", "reload", "resume"]  # the models selected again (no worker start)
    assert not rig.settings.trained_lora_dir.exists() or not any(rig.settings.trained_lora_dir.iterdir())
    assert rig.cast.actor_view(aid)["lora_id"] is None
    assert not (rig.settings.training_jobs_dir / job["job_id"] / "precomputed").exists()
    assert rig.runner.cancel() is None


def test_a_failed_step_ends_the_job_with_a_plain_message_and_resumes_rendering(job_rig, caplog) -> None:
    rig = job_rig

    def crash(child):
        child.emit("phase", phase="preprocess")
        child.exit(1)

    rig.script = crash
    rig.runner = rig.make_runner()
    aid = rig.actor()
    rig.runner.start(aid)
    job = rig.wait()
    assert job["state"] == "failed"
    assert job["message"] == ("Training failed while encoding the photos. Press Train again; if it fails again, restart "
                              "the app.")  # fmt: skip
    assert "the preprocess step stopped (exit 1" in caplog.text and "logs\\training.log" in caplog.text
    assert "RuntimeError: CUDA error: out of memory" in caplog.text
    assert rig.host.calls == ["pause", "stop", "reload", "resume"]
    assert rig.cast.actor_view(aid)["lora_id"] is None


def test_a_lora_the_detection_refuses_is_withdrawn(job_rig) -> None:
    rig = job_rig

    def wrong_trigger(settings, folder):
        return SimpleNamespace(kind="identity", trigger="someoneelse")

    rig.runner._detect = wrong_trigger
    aid = rig.actor()
    rig.runner.start(aid)
    job = rig.wait()
    assert job["state"] == "failed" and "detected as identity with trigger 'someoneelse'" in job["message"]
    assert _loras(rig.settings.trained_lora_dir) == []


def _trained_once(rig) -> tuple[str, Path, dict[str, bytes]]:
    aid = rig.actor()
    rig.runner.start(aid)
    assert rig.wait()["lora_id"] == "ada-0001"
    folder = rig.settings.trained_lora_dir / "ada-0001"
    return aid, folder, {p.name: p.read_bytes() for p in folder.iterdir()}


def _keeps_the_earlier_lora(rig, aid: str, folder: Path, before: dict[str, bytes]) -> None:
    assert rig.cast.actor_view(aid)["lora_id"] == "ada-0001"  # still bound
    assert _loras(rig.settings.trained_lora_dir) == ["ada-0001"]  # in place, the refused one withdrawn
    assert not (rig.settings.trained_lora_dir / export.RETIRED / "ada-0001").exists()
    assert {p.name: p.read_bytes() for p in folder.iterdir()} == before


@pytest.mark.parametrize("refusal", ["rejected", "wrong trigger"])
def test_a_retrained_lora_the_detection_refuses_leaves_the_earlier_one_bound_and_in_place(job_rig, refusal) -> None:
    """#80: the earlier LoRA is retired only once the new one passed the detection."""
    rig = job_rig
    aid, folder, before = _trained_once(rig)

    def refuse(settings, found):
        if refusal == "rejected":
            raise loras.LoraRejected("a made-up refusal")
        return SimpleNamespace(kind="identity", trigger="someoneelse")

    rig.runner._detect = refuse
    rig.runner.start(aid)
    job = rig.wait()
    assert job["state"] == "failed" and job["lora_id"] is None, job
    _keeps_the_earlier_lora(rig, aid, folder, before)


def test_a_retrained_lora_whose_earlier_one_cannot_be_retired_is_withdrawn(job_rig, monkeypatch) -> None:
    """#80: retiring the earlier LoRA failing (its folder held) withdraws the new one, as when the install retired."""
    rig = job_rig
    aid, folder, before = _trained_once(rig)

    def held(loras_dir, actor_id, keep=None, **kw):
        raise PermissionError(13, "made up: the folder is in use")

    monkeypatch.setattr(export, "retire_earlier", held)
    rig.runner.start(aid)
    job = rig.wait()
    assert job["state"] == "failed", job
    # #86: the step's name keeps its spelling ("LoRA"), only its first letter lowercased.
    assert job["message"] == ("Training failed while saving the LoRA: the LoRA could not be saved; check that the disk "
                              "has free space, then train again")  # fmt: skip
    _keeps_the_earlier_lora(rig, aid, folder, before)


def test_a_job_interrupted_by_the_app_stopping_is_marked_at_the_next_start(tmp_path) -> None:
    rig = JobRig(tmp_path)
    try:
        aid = rig.actor()
        TrainingRows(rig.store).insert("train_00000000000000ff", aid, recipe.recipe_summary())
        TrainingRows(rig.store).update("train_00000000000000ff", {"state": "training", "step": 400})
        (rig.settings.training_jobs_dir / "train_00000000000000ff" / "out").mkdir(parents=True)
        runner = rig.make_runner()
        assert runner.recovered == ["train_00000000000000ff"]
        job = TrainingRows(rig.store).job("train_00000000000000ff")
        assert job["state"] == "failed" and job["message"] == jobs.INTERRUPTED and job["finished_at"]
        assert not (rig.settings.training_jobs_dir / "train_00000000000000ff" / "out").exists()
        assert runner.view()["last"][aid]["state"] == "failed"
    finally:
        rig.close()


def test_closing_the_app_kills_a_running_training(job_rig) -> None:
    rig = job_rig
    started = threading.Event()

    def hang(child):
        started.set()

    rig.script = hang
    rig.runner = rig.make_runner()
    rig.runner.start(rig.actor())
    assert started.wait(TIMEOUT)
    rig.runner.close()
    job = TrainingRows(rig.store).jobs()[0]
    assert job["state"] == "cancelled" and job["message"] == jobs.INTERRUPTED
    assert "reload" not in rig.host.calls and rig.host.calls[-1] == "resume"
    with pytest.raises(jobs.TrainingRejected, match="stopping"):
        rig.runner.start("actor_0000000000000001")


# --- the runtime and the API ----------------------------------------------------------------------------------------


class TrainRig(CastRig):
    """The API rig with a training runner (fake trainer) and a re-selection that finds the trained LoRAs."""

    def __init__(self, root: Path) -> None:
        super().__init__(root, loras=())
        self.settings = Settings(repo_root=root, port=self.settings.port, state_root=root / "state")
        self.children: list[FakeChild] = []
        self.script = train_ok
        self.renderer.stopped = 0
        self.renderer.stop = lambda: setattr(self.renderer, "stopped", self.renderer.stopped + 1)
        self.renderer.starts = []  # W18: nothing may start the worker ahead of a video job
        self.renderer.start = lambda **kw: self.renderer.starts.append(kw)

    def reselect(self) -> GpuSelection:
        found = []
        folder = self.settings.trained_lora_dir
        deleting = pending_deletes(folder)  # W23: as the selection, a LoRA whose deletion is pending is not offered
        for sub in sorted(p for p in folder.iterdir() if p.name not in ("retired", ".staging")
                          and p.name.lower() not in deleting) if folder.is_dir() else ():  # fmt: skip
            header = read_safetensors_header(next(sub.glob("*.safetensors")))
            found.append(IdentityLora(sub.name, header.metadata["iatdn.trigger"], "s" * 64, 1.0))
        return GpuSelection("ltx25-distilled@7ea1fed00b1b" if found else GPU, tuple(found), None, None)

    def factory(self, settings):
        cast_root = settings.cast_dir
        store = SqliteSceneStore.open(settings.state_db_file, MediaRoots.of(self.media, cast_root))
        cast = CastLibrary(cast_root, store, detector=self.detector, captioner=self.captioner)
        prompts = PromptCatalog.open(settings.config_dir, REPO / "config" / "director.system.default.md")
        self.runtime = SceneRuntime(director=self.director, renderer=self.renderer, media=self.media, gpu_bundle_id=GPU,
                                    store=store, prompts=prompts, cast=cast, reselect=self.reselect)  # fmt: skip

        def spawn(args, **kw):
            child = FakeChild(args, script=self.script, **kw)
            self.children.append(child)
            return child

        self.runtime.training = jobs.TrainingRunner(
            settings, store, cast, self.runtime, spawn=spawn, environment=lambda s, log: Path("python.exe"),
            assets=lambda s: Path("dev.safetensors"), base_files=lambda s: (Path("te"), Path("vae")), detect=fake_detect,
            measure=plenty_memory, steps=6, checkpoint_every=3, poll_s=0.01, picture=None, downloads=no_downloads(settings),
        )  # fmt: skip
        return self.runtime


def _client(rig):
    return TestClient(rig.app(web_dist=rig.settings.repo_root / "no-dist"), base_url=BASE)


def _ready_actor(c, name: str = "Ada", photos: int = 9) -> dict:
    actor = next(a for a in c.post("/api/cast/actors", json={"name": name}).json()["actors"] if a["name"] == name)
    for i in range(photos):
        r = c.post(f"/api/cast/actors/{actor['actor_id']}/photos",
                   files={"image": ("p.png", _png_bytes((1200, 900), (i * 25 % 255, 90, 110)), "image/png")})  # fmt: skip
        assert r.status_code == 200, r.text
    deadline = time.monotonic() + TIMEOUT
    while c.get("/api/cast").json()["captions"]["pending"]:
        assert time.monotonic() < deadline
        threading.Event().wait(0.02)
    return next(a for a in c.get("/api/cast").json()["actors"] if a["actor_id"] == actor["actor_id"])


def _wait_job(c, timeout: float = TIMEOUT) -> dict:
    deadline = time.monotonic() + timeout
    while True:
        view = c.get("/api/cast").json()
        if view["training"]["running"] is None:
            return view
        assert time.monotonic() < deadline
        threading.Event().wait(0.02)


def test_train_through_the_api_pauses_renders_reloads_models_and_binds(tmp_path) -> None:
    rig = TrainRig(tmp_path)
    gate = threading.Event()

    def held(child):
        if child.command == "train":
            gate.wait(TIMEOUT)
        train_ok(child)

    rig.script = held
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        actor = _ready_actor(c)
        aid = actor["actor_id"]
        assert actor["training_set"]["can_train"] and actor["training_set"]["ready"] == 9
        assert "15 or more" in actor["training_set"]["note"]
        r = c.post(f"/api/cast/actors/{aid}/train")
        assert r.status_code == 202, r.text
        assert r.json()["training"]["running"]["actor_id"] == aid
        deadline = time.monotonic() + TIMEOUT
        while not rig.runtime.renders_paused:
            assert time.monotonic() < deadline
            threading.Event().wait(0.01)
        state = c.get("/api/state").json()
        assert "LoRA trains" in state["renders_paused"] and "Ada" in state["renders_paused"]
        refused = _seed(c, prompt="she smiles")
        assert refused.status_code in (409, 422) and "trains" in refused.json()["detail"]
        assert c.post(f"/api/cast/actors/{aid}/train").status_code == 409  # one at a time
        assert c.request("DELETE", f"/api/cast/actors/{aid}", json={}).status_code == 409  # cancel first
        gate.set()
        view = _wait_job(c)
        job = view["training"]["last"][aid]
        assert job["state"] == "done" and job["lora_id"] == "ada-0001"
        assert view["loras"] == [{"id": "ada-0001", "trigger": actor["trigger"], "strength": 1.0}]
        actor = next(a for a in view["actors"] if a["actor_id"] == aid)
        assert actor["lora_id"] == "ada-0001" and actor["lora_loaded"] is True
        assert rig.renderer.stopped == 1 and rig.runtime.renders_paused is None
        assert c.get("/api/state").json()["renders_paused"] is None
        # The next scene renders with the re-selected bundle, the actor's trigger bound through I6.
        seeded = c.post("/api/seed", files={"image": ("photo.jpg", _jpeg(), "image/jpeg")},
                        data={"seed_prompt": "she smiles", "cast": json.dumps([aid])})
        assert seeded.status_code == 202, seeded.text
        record = rig.runtime.wait_for_revision(seeded.json()["revision"], TIMEOUT)
        assert record.status == "published", (record.error, record.result)
        assert rig.renderer.requests[-1].model_bundle_id == "ltx25-distilled@7ea1fed00b1b"
        assert actor["trigger"] in rig.renderer.requests[-1].prompt
        assert record.revision == seeded.json()["revision"]


def test_cancel_and_refusals_through_the_api(tmp_path) -> None:
    rig = TrainRig(tmp_path)
    started = threading.Event()

    def hang(child):
        if child.command == "preprocess":
            started.set()

    rig.script = hang
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        few = _ready_actor(c, "Bea", photos=3)
        r = c.post(f"/api/cast/actors/{few['actor_id']}/train")
        assert r.status_code == 409 and "3 of the 8" in r.json()["detail"]
        assert c.post("/api/cast/actors/actor_ffffffffffffffff/train").status_code == 404
        assert c.post("/api/cast/training/cancel").status_code == 409
        aid = _ready_actor(c)["actor_id"]
        assert c.post(f"/api/cast/actors/{aid}/train").status_code == 202
        assert started.wait(TIMEOUT)
        r = c.post("/api/cast/training/cancel")
        assert r.status_code == 200
        view = _wait_job(c)
        assert view["training"]["last"][aid]["state"] == "cancelled"
        assert rig.runtime.renders_paused is None and view["loras"] == []
        assert c.request("DELETE", f"/api/cast/actors/{aid}", json={}).status_code == 200


def test_runtime_pause_refuses_submissions_and_reload_adopts_new_identity_loras(tmp_path) -> None:
    rig = TrainRig(tmp_path)
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        rt = rig.runtime
        hold = rt.pause_renders("paused for a test")
        with pytest.raises(SubmissionRejected, match="paused for a test"):
            rt.submit_instruction("hello")
        rt.resume_renders(hold)
        assert rt.reload_models() == {"loaded": []}
        weights = write_safetensors(tmp_path / "w.safetensors", lora_tensors())
        export.install(rig.settings.trained_lora_dir, "actor_00000000000000aa", "actor_00000000000000aa-1", weights,
                       _metadata())  # fmt: skip
        assert rt.reload_models()["loaded"] == ["actor_00000000000000aa-1"]
        assert [lo.id for lo in rt.identity_loras] == ["actor_00000000000000aa-1"]
        assert rt.snapshot().gpu_bundle_id == "ltx25-distilled@7ea1fed00b1b"
        assert rig.renderer.starts == []  # W18: the new selection applies when the next video job starts the worker


# --- the two L1a defects ---------------------------------------------------------------------------------------------


def test_a_full_body_crop_is_portrait_and_holds_the_face() -> None:
    # The Owner's case: a close portrait photo (426x640) with a large face, "Full body" chosen.
    face = geo.Face(115, 100, 200, 260, 0.9)
    for framing in (geo.HEAD, geo.BODY):
        proposal = geo.propose(face, 426, 640, framing)
        box = proposal.box
        assert box.x <= face.x and box.y <= face.y and box.x + box.w >= face.x + face.w and box.y + box.h >= face.y + face.h
    assert geo.propose(face, 426, 640, geo.BODY).orientation == geo.PORTRAIT
    # A landscape render frame: a full body is portrait too, never a 768x448 strip.
    small = geo.Face(450, 60, 90, 110, 0.9)
    body = geo.propose(small, 768, 448, geo.BODY)
    assert body.orientation == geo.PORTRAIT and body.box.h == 448
    with pytest.raises(ValueError, match="448x768"):
        geo.propose(small, 768, 448, geo.BODY, geo.LANDSCAPE)
    # A bucket box smaller than the face is enlarged around it (up to the largest box the photo allows).
    held = geo.hold_face(geo.Box(0, 0, 117, 200), face, 426, 640, geo.PORTRAIT)
    assert held.h >= face.h and held.y <= face.y and held.y + held.h >= face.y + face.h
    assert held.x <= face.x and held.x + held.w >= face.x + face.w
    # 426x248 is the largest landscape box of this photo: it cannot hold the face, so it is centred on the face's
    # middle (not the top of the head) and the Cast refuses that bucket for this photo.
    widest = geo.hold_face(geo.Box(0, 0, 200, 117), face, 426, 640, geo.LANDSCAPE)
    assert (widest.w, widest.h) == (426, 248) and not geo.holds_face(widest, face)
    assert abs((widest.y + widest.h / 2) - (face.y + face.h / 2)) <= 1
    proposal = geo.propose(face, 426, 640, geo.HEAD)  # both buckets tried: the one that holds the face wins
    assert proposal.orientation == geo.PORTRAIT and geo.holds_face(proposal.box, face)


def test_the_cast_keeps_full_body_portrait_and_switches_a_wide_request_to_head(tmp_path) -> None:
    from .test_cast import _store

    store = _store(tmp_path)
    lib = CastLibrary(tmp_path / "cast", store, detector=FakeDetector(), caption_thread=False)
    try:
        aid = lib.create_actor("Ada")["actor_id"]
        source = tmp_path / "frame.png"
        source.write_bytes(_png_bytes((768, 448)))
        photo = lib.add_photo(aid, source)
        body = lib.set_box(photo["photo_id"], framing="body")
        assert body["orientation"] == "portrait" and body["crop"]["width"] == 448 and body["crop"]["height"] == 768
        with pytest.raises(CastRejected, match="448x768"):
            lib.set_box(photo["photo_id"], framing="body", orientation="landscape")
        wide = lib.set_box(photo["photo_id"], orientation="landscape")  # the bucket toggle on a full body
        assert wide["framing"] == "head" and wide["orientation"] == "landscape"
        drawn = lib.set_box(photo["photo_id"], framing="body")
        drawn = lib.set_box(photo["photo_id"], box={"x": 100, "y": 50, "w": 400, "h": 200})  # a wide box drawn
        assert drawn["framing"] == "head" and drawn["orientation"] == "landscape"
        lib._detector = FakeDetector(faces=[geo.Face(70, 100, 289, 370, 0.9)])  # a close portrait: a large face
        big = lib.add_photo(aid, _big_face(tmp_path))
        with pytest.raises(CastRejected, match="too large for a 768x448 crop"):
            lib.set_box(big["photo_id"], orientation="landscape")
        assert lib.photo_view(big["photo_id"])["orientation"] == "portrait"
        face = geo.Face.from_json(drawn["faces"][0])
        b = drawn["box"]
        assert b["x"] <= face.x and b["y"] <= face.y and b["x"] + b["w"] >= face.x + face.w and b["y"] + b["h"] >= face.y + face.h
    finally:
        lib.close()
        store.close()


def _big_face(tmp_path: Path) -> Path:
    path = tmp_path / "close.png"
    path.write_bytes(_png_bytes((426, 640)))
    return path


def test_a_scene_render_is_unchanged_without_trained_loras(tmp_path) -> None:
    """No trained LoRA: the request bytes are what they were (the empty trained folder adds nothing)."""
    rig = TrainRig(tmp_path)
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        seeded = _seed(c, image=_jpeg(), prompt="she smiles")
        rig.wait_published(seeded.json()["revision"])
        assert rig.renderer.requests[-1].model_bundle_id == GPU
