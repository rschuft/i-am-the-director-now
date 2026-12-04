"""Live S11 contract: file-drop overrides across real app launches (real director, no GPU render).

Each launch is the real :func:`create_app` with the real runtime factory, in this process
(TestClient lifespan): overrides are read, the real CPU llama-server starts and runs its
image-grounded probe, the selection is recorded in the scene database and served by ``/api/state`` and
``/api/director/status``. The app's state is on scratch roots (tests/windows_gpu/scratch_roots.py: database,
media, logs and prompt edits under ``<tmp_path>/roots``, shared by the five launches); nothing of the Owner's
configuration, data, media or logs is read or written. The models and overrides are the clone's own.
The GPU worker starts lazily and is never started here (no render). Overrides are NTFS hard links to the verified downloaded files (same
volume, no copies); only the links are deleted afterwards, never the downloaded files.

Launches: A defaults -> B director pair (model.gguf + mmproj.gguf) selected and validated ->
C an incompatible pair (the projector as model.gguf) rejected, default director, the GPU bundle
unchanged (a persisted scene, if the roots held one, still served) -> D the video VAE in ``video_vae\\``
selected -> E the audio VAE in ``video_vae\\`` rejected. Evidence: ``<tmp_path>/s11-overrides.json``.

Opt-in; refuses to run unless ``.local\\models\\overrides`` is absent or empty:
    .venv\\Scripts\\python.exe -I -m pytest -m director_live tests/contract/test_model_overrides_live.py -s
"""

from __future__ import annotations

import ctypes
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from i_am_the_director_now.models.resolver import BundleUnavailableError, resolve_bundle, select_bundle
from i_am_the_director_now.server.api import create_app
from i_am_the_director_now.settings import load_settings

pytestmark = [
    pytest.mark.director_live,
    pytest.mark.links("tools"),  # the director runs from .local\tools\llama (the path guard checks it)
    pytest.mark.skipif(sys.platform != "win32", reason="Windows app"),
]

SETTINGS = load_settings(environ={})  # the clone's models and overrides; the app's state is on scratch roots
REPO = Path(__file__).resolve().parents[2]
BASE = f"http://127.0.0.1:{SETTINGS.port}"
OVERRIDES = SETTINGS.models_overrides_dir
try:
    DIRECTOR = resolve_bundle(SETTINGS, "director")
    LTX = resolve_bundle(SETTINGS, "ltx")
    SKIP = None
except BundleUnavailableError as exc:
    SKIP = f"model bundles not verified ({exc}); run bootstrap -Models"
if SKIP is None and OVERRIDES.exists() and any(OVERRIDES.iterdir()):
    SKIP = f"{OVERRIDES} is not empty; this test only runs on a default install (it never touches your overrides)"

MODEL, MMPROJ = "gemma-4-E2B-it-UD-Q4_K_XL.gguf", "mmproj-F16.gguf"
VIDEO_VAE, AUDIO_VAE = "vae/ltx-2.5-video-vae-conv-bf16.safetensors", "vae/ltx-2.5-audio-vae-bf16.safetensors"


def _alive(pid: int | None, wait_s: float = 10.0) -> bool:
    if not pid:
        return False
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenProcess.restype = ctypes.c_void_p
    handle = k32.OpenProcess(0x00100000 | 0x1000, False, pid)
    if not handle:
        return False
    try:
        return k32.WaitForSingleObject(ctypes.c_void_p(handle), int(wait_s * 1000)) != 0
    finally:
        k32.CloseHandle(ctypes.c_void_p(handle))


def _link(src: Path, slot: str, name: str) -> Path:
    dst = OVERRIDES / slot / name
    dst.parent.mkdir(parents=True, exist_ok=True)
    os.link(src, dst)  # same-volume NTFS hard link: no copy of the weights
    assert os.stat(dst).st_nlink >= 2 and os.path.samefile(src, dst)
    return dst


def _clear_slot(slot: str) -> None:
    directory = OVERRIDES / slot
    if directory.is_dir():
        for entry in directory.iterdir():
            entry.unlink()  # removes the link only; the downloaded file keeps its other name
        directory.rmdir()


def _scratch(root: Path):
    spec = importlib.util.spec_from_file_location("scratch_roots", REPO / "tests" / "windows_gpu" / "scratch_roots.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.scratch_settings(root, SETTINGS.port)


def _launch(name: str, evidence: dict, roots) -> dict:
    started = time.perf_counter()
    with TestClient(create_app(roots), base_url=BASE) as c:
        ready_s = time.perf_counter() - started
        assert c.get("/").status_code == 200
        state = c.get("/api/state").json()
        status = c.get("/api/director/status").json()
        current = state["current"]
        served = None
        if current and current.get("idle_url"):
            r = c.get(current["idle_url"], headers={"Range": "bytes=0-15"})
            served = {"bundle_id": current["bundle_id"], "status": r.status_code, "ftyp": r.content[4:8] == b"ftyp"}
        worker = c.app.state.runtime.renderer.status()
        pid = status["server_pid"]
    models = state["diagnostics"]["models"]
    record = {
        "ready_s": round(ready_s, 2),
        "director_bundle_id": status["bundle_id"],
        "director_source": status["bundle_source"],
        "multimodal_validated": status["multimodal_validated"],
        "multimodal_detail": status["multimodal_detail"],
        "fallback_reason": status["fallback_reason"],
        "gpu_bundle_id": state["gpu_bundle_id"],
        "launch_id": models["launch_id"],
        "last_known_good": models["last_known_good"],
        "slots": {s["slot"]: {k: s[k] for k in ("status", "reason", "files")}
                  for part in ("director", "gpu") for s in models[part]["slots"]},  # fmt: skip
        "override_files": [f for part in ("director", "gpu") for f in models[part]["files"] if f["source"] == "override"],
        "served_head": served,
        "worker_state": worker.state,
        "director_server_gone": not _alive(pid),
    }
    evidence[name] = record
    print(f"[s11] launch {name}: {json.dumps(record)[:600]}", flush=True)
    assert record["director_server_gone"] and worker.state == "not_started"
    return record


@pytest.mark.skipif(SKIP is not None, reason=SKIP or "")
def test_file_drop_overrides_across_real_launches(tmp_path) -> None:
    evidence: dict = {}
    roots = _scratch(tmp_path / "roots")
    cache = SETTINGS.cache_dir / "model-hashes.json"
    cache_existed = cache.exists()
    try:
        a = _launch("A_defaults", evidence, roots)
        assert a["director_source"] == "default" and a["slots"] == {} and a["multimodal_validated"]
        d0, g0 = a["director_bundle_id"], a["gpu_bundle_id"]

        _link(DIRECTOR.files[MODEL], "director", "model.gguf")
        _link(DIRECTOR.files[MMPROJ], "director", "mmproj.gguf")
        t = time.perf_counter()
        b = _launch("B_director_pair", evidence, roots)
        evidence["B_director_pair"]["launch_incl_first_hash_s"] = round(time.perf_counter() - t, 2)
        assert b["slots"]["director"]["status"] == "selected" and b["director_source"] == "override"
        assert b["multimodal_validated"] and b["director_bundle_id"] != d0 and b["gpu_bundle_id"] == g0
        assert b["last_known_good"]["director_bundle_id"] == d0
        assert {f["ref"] for f in b["override_files"]} == {"overrides/director/model.gguf", "overrides/director/mmproj.gguf"}

        (OVERRIDES / "director" / "model.gguf").unlink()
        _link(DIRECTOR.files[MMPROJ], "director", "model.gguf")  # the projector posing as the model
        c = _launch("C_incompatible_director", evidence, roots)
        assert c["slots"]["director"]["status"] == "rejected" and "is a projector" in c["slots"]["director"]["reason"]
        assert c["director_bundle_id"] == d0 and c["director_source"] == "default" and c["multimodal_validated"]
        assert c["gpu_bundle_id"] == g0 and c["last_known_good"]["director_bundle_id"] == b["director_bundle_id"]
        if a["served_head"] is not None:
            assert c["served_head"] == a["served_head"] and c["served_head"]["status"] == 206  # video unaffected
        _clear_slot("director")

        _link(LTX.files[VIDEO_VAE], "video_vae", "ltx-2.5-video-vae-conv-bf16.safetensors")
        d = _launch("D_video_vae", evidence, roots)
        assert d["slots"]["video_vae"]["status"] == "selected" and d["gpu_bundle_id"] != g0 and d["director_bundle_id"] == d0
        _clear_slot("video_vae")

        _link(LTX.files[AUDIO_VAE], "video_vae", "ltx-2.5-audio-vae-bf16.safetensors")
        e = _launch("E_audio_vae_in_video_slot", evidence, roots)
        assert e["slots"]["video_vae"]["status"] == "rejected" and "belongs in the audio_vae slot" in e["slots"]["video_vae"]["reason"]
        assert e["gpu_bundle_id"] == g0 and e["last_known_good"]["gpu_bundle_id"] == d["gpu_bundle_id"]
    finally:
        for slot in ("director", "video_vae"):
            _clear_slot(slot)
        if OVERRIDES.is_dir() and not any(OVERRIDES.iterdir()):
            OVERRIDES.rmdir()
        if not cache_existed and cache.exists():
            cache.unlink()  # held only the removed links' hashes
        evidence["after"] = {
            "overrides_dir_exists": OVERRIDES.exists(),
            "director_bundle_id": select_bundle(SETTINGS, "director").bundle_id,
            "gpu_bundle_id": select_bundle(SETTINGS, "ltx").bundle_id,
            "downloaded_intact": {
                p: os.stat(DIRECTOR.files[p] if p in DIRECTOR.files else LTX.files[p]).st_nlink
                for p in (MODEL, MMPROJ, VIDEO_VAE, AUDIO_VAE)
            },
        }
        (tmp_path / "s11-overrides.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
        print(f"[s11] after: {json.dumps(evidence['after'])}", flush=True)
    assert evidence["after"]["director_bundle_id"] == d0 and evidence["after"]["gpu_bundle_id"] == g0
    assert all(n == 1 for n in evidence["after"]["downloaded_intact"].values())
