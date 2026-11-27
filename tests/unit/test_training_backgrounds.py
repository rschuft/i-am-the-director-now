"""The training photos' backgrounds (post-S13 C2c): the pinned BiRefNet asset and its optional fallback, the background
modes and the caption rule, the job's hand-off ordering with the background step, the prepared images' record and
route, and the vendored model code (no network, nothing executed from the download folder).

The background step's process is the fake driver of ``training_fakes.py`` (it paints each crop's outer band in the
item's colour); the real BiRefNet runs only in the opt-in GPU evidence (``dev/train_c2c``).
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from i_am_the_director_now.models import birefnet
from i_am_the_director_now.models.manifest import (BIREFNET, BUNDLE_SPECS, VERIFIED, LockedBundle, LockedFile,
                                                   ModelLock)
from i_am_the_director_now.persistence.training import TrainingRows
from i_am_the_director_now.settings import Settings
from i_am_the_director_now.training import backgrounds, jobs

from .test_training import TIMEOUT, JobRig, TrainRig, _client, _ready_actor, _wait_job
from .training_fakes import FakeChild, fake_detect, no_downloads, plenty_memory, train_ok

REPO = Path(__file__).resolve().parents[2]
VENDORED = REPO / "src" / "i_am_the_director_now" / "vendored"
GREY_TAIL = "Plain neutral grey studio background."


# --- the pinned asset and its optional fallback -------------------------------------------------------------------


def test_birefnet_is_an_optional_pinned_bundle_of_the_reviewed_revision() -> None:
    assert BUNDLE_SPECS["birefnet"] is BIREFNET and BIREFNET.optional and not BIREFNET.gated
    assert (BIREFNET.repo_id, BIREFNET.revision, BIREFNET.files) == (
        "ZhengPeng7/BiRefNet", "e2bf8e4460fc8fa32bba5ea4d94b3233d367b0e4", ("model.safetensors",))  # fmt: skip
    locked = ModelLock.load(REPO / "models.lock.json").bundles["birefnet"]
    assert locked.covers(BIREFNET) and locked.fully_verified
    assert [(f.bytes, f.sha256) for f in locked.files] == [
        (444473596, "9ab37426bf4de0567af6b5d21b16151357149139362e6e8992021b8ce356a154")]  # fmt: skip
    header = (VENDORED / "birefnet.py").read_text(encoding="utf-8")
    assert BIREFNET.revision in header  # the vendored code names the revision whose weights are pinned


def _pin(root: Path, data: bytes) -> Settings:
    settings = Settings(repo_root=root)
    file = LockedFile("model.safetensors", len(data), hashlib.sha256(data).hexdigest(), VERIFIED)
    ModelLock({"birefnet": LockedBundle(BIREFNET.label, BIREFNET.repo_id, BIREFNET.revision, False, (file,))}).save(
        root / "models.lock.json")  # fmt: skip
    return settings


def test_find_model_verifies_the_pin_and_says_why_not(tmp_path) -> None:
    root = tmp_path / "clone"
    root.mkdir()
    assert "pins no background-removal model" in birefnet.find_model(Settings(repo_root=root)).reason
    settings = _pin(root, b"birefnet-weights")
    state = birefnet.find_model(settings)
    assert state.path is None and "not installed" in state.reason and "asks to download it" in state.reason
    assert "bootstrap" not in state.reason and "python" not in state.reason  # a page-facing reason (W16)
    path = birefnet.model_path(settings)
    assert path == root / ".local" / "models" / "downloaded" / "birefnet" / "model.safetensors"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"birefnet")
    assert "is 8 bytes, not 16" in birefnet.find_model(settings).reason
    path.write_bytes(b"birefnet-WEIGHTS")
    assert "does not match its pinned SHA-256" in birefnet.find_model(settings).reason
    path.write_bytes(b"birefnet-weights")
    st = path.stat()  # the hash is cached per (path, size, mtime): a same-size rewrite within one clock tick
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))  # would look unchanged
    state = birefnet.find_model(settings)
    assert state.path == path and state.reason is None
    assert state.id == "birefnet@" + hashlib.sha256(b"birefnet-weights").hexdigest()[:12]


# --- the modes and the caption rule ------------------------------------------------------------------------------


def test_the_modes_their_backgrounds_and_the_default() -> None:
    assert backgrounds.MODES[:3] == ("keep", "grey", "varied") and backgrounds.DEFAULT_MODE in backgrounds.MODES
    assert backgrounds.normalized_mode("bogus") == backgrounds.DEFAULT_MODE == backgrounds.normalized_mode(None)
    assert backgrounds.background_for("grey", 5) == ("neutral grey", (128, 128, 128))
    names = [backgrounds.background_for("varied", i)[0] for i in range(10)]
    assert names[:8] == [n for n, _ in backgrounds.PALETTE] and len(set(names[:8])) == 8 and names[8:] == names[:2]
    with pytest.raises(ValueError):
        backgrounds.background_for("keep", 0)


def test_the_composite_keeps_the_subject_and_paints_the_rest() -> None:
    image = np.zeros((48, 64, 3), np.uint8)
    image[...] = (20, 160, 40)  # the old background (green)
    image[12:36, 20:44] = (200, 30, 30)  # the subject
    alpha = np.zeros((48, 64), np.float32)
    alpha[12:36, 20:44] = 1.0
    out = backgrounds.composite(image, alpha, (128, 128, 128))
    assert out.shape == image.shape and out.dtype == np.uint8
    assert (out[0, 0] == 128).all() and (out[47, 63] == 128).all()
    assert np.abs(out[24, 32].astype(int) - (200, 30, 30)).max() <= 1


CAPTION = ("A young woman with dark hair in two long braids, wearing an olive-green t-shirt. She stands on a mountain "
           "trail, facing the camera, in a head-and-shoulders close-up. Soft natural daylight; the background is a "
           "blurred forest with green trees.")  # fmt: skip


def test_the_caption_rule_removes_the_place_and_names_the_new_background() -> None:
    assert backgrounds.training_caption("  A  woman,  smiling. ", "keep", 0) == "A woman, smiling."  # keep: as is
    assert backgrounds.training_caption(CAPTION, "grey", 3) == (
        "A young woman with dark hair in two long braids, wearing an olive-green t-shirt. She stands, facing the "
        f"camera, in a head-and-shoulders close-up. Soft natural daylight. {GREY_TAIL}")  # fmt: skip
    assert backgrounds.training_caption(CAPTION, "varied", 1).endswith("Plain warm beige studio background.")
    cases = {
        "A smiling young woman with dark braids, in the shade of pine trees beside a trail. Close-up, soft light.":
            "A smiling young woman with dark braids. Close-up, soft light.",
        "A woman with her hands behind her back sits on a rock beside a mountain trail, in trail running shoes.":
            "A woman with her hands behind her back sits, in trail running shoes.",
        "A man in a houndstooth jacket at a table in an empty restaurant, warm light from a window on the left.":
            "A man in a houndstooth jacket, warm light.",
        "A woman walks toward the camera on a wide mountain trail, outdoors, small in the frame.":
            "A woman walks toward the camera, small in the frame.",
        "The background shows a street at night. A man with a grey beard.": "A man with a grey beard.",
        "A man in a coat. The lighting is bright, and the background consists of mountains and a blue sky.":
            "A man in a coat. The lighting is bright.",  # the director's usual last sentence: lighting kept
    }  # fmt: skip
    for given, kept in cases.items():
        assert backgrounds.strip_setting(given) == kept, given


# --- the job: hand-off ordering, the prepared images, the fallbacks ----------------------------------------------


FAKE_MODEL = SimpleNamespace(path=Path("birefnet.safetensors"), reason=None, sha256="b" * 64, id="birefnet@bbbbbbbbbbbb")


class BgRig(JobRig):
    """The job rig with the background model's state and the host's calls seen by each child at its start."""

    def __init__(self, tmp_path: Path, script=train_ok, model=FAKE_MODEL) -> None:
        self.model = model
        self.calls_at_spawn: list[tuple[str, list[str]]] = []
        super().__init__(tmp_path, script=script)

    def make_runner(self) -> jobs.TrainingRunner:
        def spawn(args, **kw):
            child = FakeChild(args, script=self.script, **kw)
            self.calls_at_spawn.append((child.command, list(self.host.calls)))
            self.children.append(child)
            return child

        return jobs.TrainingRunner(
            self.settings, self.store, self.cast, self.host, spawn=spawn, environment=lambda s, log: Path("python.exe"),
            assets=lambda s: Path("dev.safetensors"), base_files=lambda s: (Path("te"), Path("vae")), detect=fake_detect,
            measure=self.measure, backgrounds_model=lambda s: self.model, steps=self.steps, checkpoint_every=3,
            poll_s=0.01, downloads=no_downloads(self.settings),
        )  # fmt: skip


@pytest.fixture
def bg_rig(tmp_path):
    rig = BgRig(tmp_path)
    yield rig
    rig.close()


def _dataset(rig: JobRig, job_id: str) -> list[dict]:
    return json.loads((rig.settings.training_jobs_dir / job_id / "dataset.json").read_text(encoding="utf-8"))


def test_grey_backgrounds_run_after_the_handoff_and_before_the_encoding(bg_rig) -> None:
    rig = bg_rig
    aid = rig.actor()
    assert rig.runner.backgrounds_view()["mode"] == backgrounds.DEFAULT_MODE
    rig.runner.set_background_mode("grey")
    rig.host.loaded = ["ada-0001"]
    rig.runner.start(aid)
    job = rig.wait()
    assert job["state"] == "done", job
    # The order: renders paused and the video model (and klein) stopped, then the background process, which has
    # ended before the trainer's encoding process starts; nothing else runs on the GPU between.
    assert [c for c, _ in rig.calls_at_spawn] == ["backgrounds", "preprocess", "train"]
    assert rig.calls_at_spawn[0][1] == ["pause", "stop"]
    assert rig.children[0].code == 0 and rig.children[1].args[-2].endswith("config.json")
    assert rig.host.calls == ["pause", "stop", "reload", "resume"]
    request = rig.children[0].config
    assert request["mode"] == "grey" and request["model_sha256"] == "b" * 64 and len(request["items"]) == 9
    assert {tuple(i["color"]) for i in request["items"]} == {(128, 128, 128)}
    job_dir = rig.settings.training_jobs_dir / job["job_id"]
    rows = _dataset(rig, job["job_id"])
    assert all(r["video"].startswith("prepared/") and (job_dir / r["video"]).is_file() for r in rows)
    assert all(r["caption"].endswith(GREY_TAIL) for r in rows)
    record = json.loads((job_dir / "prepared.json").read_text(encoding="utf-8"))
    assert (record["mode"], record["used"], record["reason"], record["model"]) == ("grey", "grey", None, FAKE_MODEL.id)
    assert len(record["images"]) == 9 and all(len(i["sha256"]) == 64 for i in record["images"])
    summary = job["dataset"]
    assert summary["backgrounds"]["used"] == "grey" and summary["photos"] == 9
    # The prepared images as the view and the file route see them; kept with the job (with the crops).
    view = rig.runner.prepared_view(job["job_id"])
    assert view["used"] == "grey" and len(view["images"]) == 9
    first = view["images"][0]
    assert first["url"] == f"/training/jobs/{job['job_id']}/prepared/{first['photo_id']}.png"
    assert rig.runner.prepared_file(job["job_id"], f"{first['photo_id']}.png").is_file()
    assert rig.runner.prepared_file(job["job_id"], "dataset.json") is None
    assert rig.runner.prepared_file("train_" + "0" * 16, f"{first['photo_id']}.png") is None
    assert rig.runner.prepared_file("../x", "y.png") is None
    result = rig.runner.result_view(aid, "ada-0001")
    assert result["prepared"]["images"] == view["images"]  # shown after training, with what it learned
    assert rig.runner.view()["last"][aid]["prepared"]["used"] == "grey"


def test_keep_is_todays_training_set(bg_rig) -> None:
    rig = bg_rig
    aid = rig.actor()
    rig.runner.set_background_mode("keep")  # post-S13 C2d-default: keep is a choice now, not the default
    rig.runner.start(aid)
    job = rig.wait()
    assert job["state"] == "done" and [c.command for c in rig.children] == ["preprocess", "train"]
    rows = _dataset(rig, job["job_id"])
    assert all(r["video"].startswith("stills/") for r in rows)
    assert [r["caption"] for r in rows] == [f"a woman with dark hair, photo {i}" for i in range(9)]
    assert job["dataset"]["backgrounds"] == {"mode": "keep", "used": "keep", "reason": None, "model": None, "s": None}
    assert not (rig.settings.training_jobs_dir / job["job_id"] / "prepared").exists()


def test_without_the_model_the_training_keeps_the_backgrounds_and_says_why(tmp_path) -> None:
    rig = BgRig(tmp_path, model=SimpleNamespace(path=None, reason="the background-removal model (BiRefNet) is not "
                                                "installed; run scripts\\bootstrap.ps1 -Models", sha256=None, id=None))
    try:
        aid = rig.actor()
        rig.runner.set_background_mode("varied")
        rig.runner.start(aid)
        job = rig.wait()
        assert job["state"] == "done" and [c.command for c in rig.children] == ["preprocess", "train"]
        assert all(r["video"].startswith("stills/") for r in _dataset(rig, job["job_id"]))
        bg = job["dataset"]["backgrounds"]
        assert (bg["mode"], bg["used"]) == ("varied", "keep") and "not installed" in bg["reason"]
        view = rig.runner.prepared_view(job["job_id"])
        assert view["used"] == "keep" and view["images"] == [] and "not installed" in view["reason"]
    finally:
        rig.close()


def test_a_failed_background_step_keeps_the_backgrounds_and_the_training_goes_on(tmp_path) -> None:
    def broken(child):
        if child.command == "backgrounds":
            child.emit("backgrounds_check", vram_free_gib=2.0, vram_total_gib=31.8, need_vram_gib=6.0)
            child.exit(1)
            return
        train_ok(child)

    rig = BgRig(tmp_path, script=broken)
    try:
        aid = rig.actor()
        rig.runner.set_background_mode("grey")
        rig.runner.start(aid)
        job = rig.wait()
        assert job["state"] == "done" and [c.command for c in rig.children] == ["backgrounds", "preprocess", "train"]
        assert all(r["video"].startswith("stills/") for r in _dataset(rig, job["job_id"]))
        assert job["dataset"]["backgrounds"]["used"] == "keep"
        reason = job["dataset"]["backgrounds"]["reason"]
        assert reason.startswith("the background step failed: the backgrounds step stopped (exit 1")
        assert "CUDA error: out of memory" in reason  # the step's own exception line (the fake's)
    finally:
        rig.close()


def test_the_background_step_shows_progress_and_can_be_cancelled(tmp_path) -> None:
    gate, seen = threading.Event(), threading.Event()

    def held(child):
        if child.command == "backgrounds":
            child.emit("matte", index=1, total=9, photo_id="p", s=0.2)
            seen.set()
            gate.wait(TIMEOUT)
            return  # killed by the cancel
        train_ok(child)

    rig = BgRig(tmp_path, script=held)
    try:
        aid = rig.actor()
        rig.runner.set_background_mode("grey")
        rig.runner.start(aid)
        assert seen.wait(TIMEOUT)
        deadline = time.monotonic() + TIMEOUT
        while rig.runner.job_view()["step"] != 1:
            assert time.monotonic() < deadline
            threading.Event().wait(0.01)
        view = rig.runner.job_view()
        assert (view["state"], view["label"], view["step"], view["total"]) == (
            "preprocessing", jobs.BACKGROUNDS_LABEL, 1, 9)  # fmt: skip
        rig.runner.cancel()
        gate.set()
        job = rig.wait()
        assert job["state"] == "cancelled" and [c.command for c in rig.children] == ["backgrounds"]
        assert rig.children[0].killed and rig.host.calls[-1] == "resume"
    finally:
        rig.close()


def test_deleting_the_actor_removes_its_job_folders_with_the_prepared_images(bg_rig) -> None:
    rig = bg_rig
    aid = rig.actor()
    other = rig.actor(name="Bea")
    rig.runner.set_background_mode("grey")
    rig.runner.start(aid)
    mine = rig.wait()["job_id"]
    rig.runner.start(other)
    theirs = rig.wait()["job_id"]
    assert (rig.settings.training_jobs_dir / mine / "prepared").is_dir()
    rig.cast.delete_actor(aid)
    rig.runner.actor_deleted(aid)
    assert not (rig.settings.training_jobs_dir / mine).exists()
    assert (rig.settings.training_jobs_dir / theirs / "prepared").is_dir()
    assert TrainingRows(rig.store).job(mine)["state"] == "done"  # the row is history


def test_the_setting_and_the_prepared_images_through_the_api(tmp_path) -> None:
    rig = TrainRig(tmp_path)
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        view = c.get("/api/cast").json()["training"]["backgrounds"]
        assert view["mode"] == backgrounds.DEFAULT_MODE and [m["id"] for m in view["modes"]] == list(backgrounds.MODES)
        assert view["available"] is False and "Train asks to download it" in view["note"]  # the rig has no model
        r = c.put("/api/cast/training/backgrounds", json={"mode": "grey"})
        assert r.status_code == 200 and r.json()["training"]["backgrounds"]["mode"] == "grey"
        assert c.put("/api/cast/training/backgrounds", json={"mode": "blue"}).status_code == 422
        rig.runtime.training._backgrounds_model = lambda s: FAKE_MODEL
        aid = _ready_actor(c)["actor_id"]
        assert c.post(f"/api/cast/actors/{aid}/train").status_code == 202
        job = _wait_job(c)["training"]["last"][aid]
        assert job["state"] == "done" and job["prepared"]["used"] == "grey"
        url = job["prepared"]["images"][0]["url"]
        got = c.get(url)
        assert got.status_code == 200 and got.headers["content-type"] == "image/png" and got.content[:4] == b"\x89PNG"
        assert c.get(url.replace("/prepared/", "/prepared/x")).status_code == 404
        assert c.get(f"/training/jobs/{job['job_id']}/prepared/dataset.json").status_code == 404
        actor = next(a for a in c.get("/api/cast").json()["actors"] if a["actor_id"] == aid)
        assert actor["training_result"] is None or actor["training_result"]["prepared"]["used"] == "grey"


# --- the vendored code ----------------------------------------------------------------------------------------------

ALLOWED_IMPORTS = {"__future__", "math", "torch", "torch.nn", "torch.nn.functional", "einops", "torchvision.ops",
                   "numpy", "cv2"}  # fmt: skip


def test_the_vendored_code_is_model_definition_only() -> None:
    """No file, network, process or eval: the imports are torch/einops/torchvision.ops/numpy/cv2 and no call reads,
    writes, fetches or evaluates anything."""
    for path in (VENDORED / "birefnet.py", VENDORED / "foreground.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported |= {a.name for a in node.names}
            elif isinstance(node, ast.ImportFrom):
                imported.add(node.module)
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id not in {"eval", "exec", "open", "compile", "__import__", "print"}, (path, node.func.id)
            elif isinstance(node, ast.Attribute):
                assert node.attr not in {"load", "save", "urlopen", "system", "Popen", "download"}, (path, node.attr)
        assert imported <= ALLOWED_IMPORTS, (path, imported - ALLOWED_IMPORTS)


def test_the_vendored_model_builds_and_loads_without_network(monkeypatch, tmp_path) -> None:
    import importlib
    import socket

    import torch
    from safetensors.torch import save_file

    def refuse(*_a, **_k):
        raise AssertionError("the model code opened a connection")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    from i_am_the_director_now.vendored import birefnet as vendored

    importlib.reload(vendored)
    with torch.device("meta"):
        model = vendored.BiRefNet()
    state = model.state_dict()
    assert len(state) == 754  # exactly the pinned file's tensors (header read in C2c)
    assert tuple(state["bb.patch_embed.proj.weight"].shape) == (192, 3, 4, 4)
    assert tuple(state["squeeze_module.0.conv_in.weight"].shape) == (64, 5760, 3, 3)
    assert tuple(state["decoder.conv_out1.0.weight"].shape) == (1, 240, 1, 1)
    wrong = tmp_path / "not-birefnet.safetensors"
    save_file({"bb.patch_embed.proj.weight": torch.zeros(192, 3, 4, 4, dtype=torch.float16)}, str(wrong))
    with pytest.raises(ValueError, match="does not match BiRefNet: missing"):
        birefnet.load_model(wrong)
    real = REPO / ".local" / "models" / "downloaded" / "birefnet" / "model.safetensors"
    if real.is_file():  # the pinned weights, when this clone has them: loaded strictly on the CPU, one tiny forward
        loaded = birefnet.load_model(real, "cpu", torch.float32)
        with torch.no_grad():
            out = loaded(torch.zeros(1, 3, 64, 96))[-1]
        assert tuple(out.shape) == (1, 1, 64, 96) and torch.isfinite(out).all()
