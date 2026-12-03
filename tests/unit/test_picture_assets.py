"""W87: what the picture LoRA trains on (#26: its base transformer verified by SHA-256 before each training, its trainer
script), what the doctor says of them (#71), and the training's question about them (#26). Fictional files only: a
made-up lock and small stand-in bytes; nothing is downloaded."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from i_am_the_director_now import doctor
from i_am_the_director_now.models import downloads as dl
from i_am_the_director_now.models.manifest import FLUX2_KLEIN_BASE_TRANSFORMER
from i_am_the_director_now.models.training_assets import TrainingAssetUnavailable
from i_am_the_director_now.settings import Settings
from i_am_the_director_now.training import picture_assets, picture_recipe

from .test_training import _clone

CONFIG, WEIGHTS = b'{"num_layers": 5}', b"made-up base transformer weights " * 64
REAL_LOCK = Path(__file__).parents[2] / "models.lock.json"
SCHEMA = json.loads(REAL_LOCK.read_text(encoding="utf-8"))["schema"]


def _settings(tmp_path: Path, *, weights: bytes = WEIGHTS, place: bool = True) -> Settings:
    """A clone whose models.lock.json pins a made-up base (its real name and folders, these bytes)."""
    settings = _clone(tmp_path)
    files = [{"path": "transformer/config.json", "bytes": len(CONFIG), "sha256": hashlib.sha256(CONFIG).hexdigest(),
              "verification": "verified"},
             {"path": "transformer/diffusion_pytorch_model.safetensors", "bytes": len(WEIGHTS),
              "sha256": hashlib.sha256(WEIGHTS).hexdigest(), "verification": "verified"}]  # fmt: skip
    lock = {"schema": SCHEMA, "bundles": {FLUX2_KLEIN_BASE_TRANSFORMER.name: {
        "bundle_id": "flux2-klein-4b-base-transformer@a3b4f4849157", "label": FLUX2_KLEIN_BASE_TRANSFORMER.label,
        "repository": FLUX2_KLEIN_BASE_TRANSFORMER.repo_id, "revision": FLUX2_KLEIN_BASE_TRANSFORMER.revision,
        "gated": False, "target": "image/flux2-klein-4b/training", "files": files}}}  # fmt: skip
    settings.models_lock_file.write_text(json.dumps(lock), encoding="utf-8")
    if place:
        folder = picture_assets.base_dir(settings)
        folder.mkdir(parents=True)
        (folder / "config.json").write_bytes(CONFIG)
        (folder / "diffusion_pytorch_model.safetensors").write_bytes(weights)
    return settings


def test_the_lock_is_read_as_the_real_one_writes_it(tmp_path) -> None:
    from i_am_the_director_now.models.manifest import ModelLock

    real = json.loads(Path(__file__).parents[2].joinpath("models.lock.json").read_text(encoding="utf-8"))
    settings = _settings(tmp_path)
    assert json.loads(settings.models_lock_file.read_text(encoding="utf-8"))["schema"] == real["schema"]
    assert ModelLock.load(settings.models_lock_file).bundles[FLUX2_KLEIN_BASE_TRANSFORMER.name].files


def test_the_base_is_hashed_before_each_training_and_a_mismatch_is_asked_for_again(tmp_path) -> None:
    settings = _settings(tmp_path)
    hashed: list[str] = []

    def hasher(path: Path) -> str:
        hashed.append(path.name)
        return hashlib.sha256(path.read_bytes()).hexdigest()

    assert picture_assets.base_status(settings)["state"] == "unverified" and not picture_assets.base_needed(settings)
    assert picture_assets.verified_base(settings, hasher=hasher) == picture_assets.base_dir(settings)
    assert picture_assets.verified_base(settings, hasher=hasher) == picture_assets.base_dir(settings)
    assert hashed == ["config.json", "diffusion_pytorch_model.safetensors"] * 2  # every training, not once
    assert picture_assets.base_status(settings)["state"] == "verified"
    weights = picture_assets.base_dir(settings) / "diffusion_pytorch_model.safetensors"
    weights.write_bytes(WEIGHTS[:-1] + b"!")  # the same size, other bytes
    os.utime(weights, ns=(1, 1))  # another modification time than the remembered one
    with pytest.raises(TrainingAssetUnavailable, match="does not match the file the app expects: train it again"):
        picture_assets.verified_base(settings, hasher=hasher)
    assert picture_assets.base_status(settings)["state"] == "mismatch" and picture_assets.base_needed(settings)


@pytest.mark.parametrize("weights, words", [(None, "which is not downloaded"), (WEIGHTS[:10], "is not complete")])
def test_a_missing_or_incomplete_base_refuses_the_training_plainly(tmp_path, weights, words) -> None:
    settings = _settings(tmp_path, weights=weights or WEIGHTS, place=weights is not None)
    with pytest.raises(TrainingAssetUnavailable, match=words):
        picture_assets.verified_base(settings)
    assert picture_assets.base_needed(settings)


def test_the_trainer_script_is_kept_at_its_pinned_place_and_checked_by_its_bytes(tmp_path) -> None:
    settings = _settings(tmp_path)
    pin = picture_recipe.script_pin(settings.components_lock_file)
    path = picture_assets.script_file(settings)
    assert path == settings.tools_dir / "picture-trainer" / pin.commit / "train_dreambooth_lora_flux2_klein.py"
    assert picture_assets.script_status(settings) == "missing" and picture_assets.script_needed(settings)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"x" * pin.bytes)
    assert picture_assets.script_status(settings) == "mismatch"
    requirement = next(r for r in dl.app_requirements() if r.name == dl.PICTURE_TRAINER)
    assert (requirement.url.url, requirement.url.bytes, requirement.url.sha256) == (pin.url, pin.bytes, pin.sha256)
    assert requirement.url.url.startswith("https://raw.githubusercontent.com/huggingface/diffusers/")
    assert requirement.folder(settings) == path.parent


# --- the doctor (#71) -------------------------------------------------------------------------------------------------


def test_the_doctor_reports_the_picture_training_base_as_it_reports_the_video_one(tmp_path, monkeypatch) -> None:
    ctx = SimpleNamespace(settings=_settings(tmp_path, place=False))
    check = doctor.check_picture_training(ctx)
    assert check.name == "models.picture-training" and check.status == "WARN"
    assert "is not downloaded yet: the app downloads it (about 7.8 GB) when an actor's picture LoRA is first trained, " \
           "after asking" in check.detail  # fmt: skip
    assert "the trainer script is not downloaded yet" in check.detail
    assert check.fix.startswith("or fetch the transformer now with") and "flux2-klein-4b-base-transformer" in check.fix
    ctx = SimpleNamespace(settings=_settings(tmp_path / "b"))
    monkeypatch.setattr(picture_assets, "script_status", lambda s: "verified")
    check = doctor.check_picture_training(ctx)
    assert check.status == "OK" and "size matches (SHA-256 checked before each training)" in check.detail
    picture_assets.verified_base(ctx.settings)
    assert "SHA-256 verified at the last training" in doctor.check_picture_training(ctx).detail
    weights = picture_assets.base_dir(ctx.settings) / "diffusion_pytorch_model.safetensors"
    weights.write_bytes(WEIGHTS[:5])
    assert doctor.check_picture_training(ctx).status == "WARN"
    assert "does not match its pin" in doctor.check_picture_training(ctx).detail


def test_the_doctor_runs_the_picture_training_check(tmp_path, monkeypatch) -> None:
    ran: list[str] = []
    monkeypatch.setattr(doctor, "check_picture_training", lambda ctx: ran.append("picture") or doctor.Check(
        "models.picture-training", doctor.OK, "made up"))  # fmt: skip
    source = Path(doctor.__file__).read_text(encoding="utf-8")
    assert 'guarded("models.picture-training", lambda: check_picture_training(ctx))' in source


# --- the question (#26) -----------------------------------------------------------------------------------------------


def test_the_question_asks_for_the_picture_part_s_models_with_their_sizes_and_space(tmp_path) -> None:
    from .picture_fakes import tools
    from .test_training import JobRig

    rig = JobRig(tmp_path)
    rig.settings.repo_root.mkdir(parents=True, exist_ok=True)
    rig.settings.models_lock_file.write_bytes(REAL_LOCK.read_bytes())  # the real pins, nothing on disk
    try:
        downloads = dl.ModelDownloads(rig.settings, disk_free=lambda p: 10**13)
        from i_am_the_director_now.training import jobs

        rig.runner = jobs.TrainingRunner(rig.settings, rig.store, rig.cast, rig.host, downloads=downloads,
                                         picture=tools(tmp_path / "assets"))  # fmt: skip
        picture = rig.runner.models_offer("keep", ("picture",))
        names = [m["name"] for m in picture["models"]]
        assert names == ["flux2-klein-4b", "flux2-klein-4b-base-transformer", "picture-trainer", "training-environment"]
        sizes = {m["name"]: m["bytes"] for m in picture["models"]}
        assert sizes["flux2-klein-4b-base-transformer"] == 7_751_109_744 + 531 and sizes["picture-trainer"] == 87_383
        assert picture["enough_space"] and "Training needs 4 models that aren't downloaded yet" in picture["text"]
        both = [m["name"] for m in rig.runner.models_offer("mask")["models"]]
        assert both[:2] == ["ltx-dev-transformer", "birefnet"] and set(names) <= set(both)
        rig.runner.downloads = dl.ModelDownloads(rig.settings, disk_free=lambda p: 10**9)
        short = rig.runner.models_offer("keep", ("picture",))
        assert not short["enough_space"] and short["space_text"].startswith("Not enough free space for the download")
        aid = rig.actor()
        rig.cast.bind_trained_lora(aid, "made-up-video-lora")
        rig.runner.set_background_mode("keep")
        with pytest.raises(jobs.ModelsNeeded) as asked:
            rig.runner.start(aid, picture_only=True)
        assert [m["name"] for m in asked.value.offer["models"]] == names and rig.runner.view()["running"] is None
    finally:
        rig.close()
