"""Real override-format smoke: the Owner's ComfyUI INT8 transformer + text encoder, read directly.

Two narrow real checks (run each in its OWN pytest invocation, under memwatch):

* ``test_int8_overrides_render_on_the_resident_worker``: the effective LTX bundle must select a
  decoded (non-native) transformer AND text encoder; one resident worker, then a seeded opening (the first
  job: the transformer is RAM-filled and decoded) and a continuation with a new prompt (Gemma disk-streamed
  as INT8, decoded on the GPU).
* ``test_default_bundle_still_renders``: the default bundle (``select_bundle(use_overrides=False)``,
  the Owner's files stay where they are) loaded IN-PROCESS through the same ``LtxAdapter.load``:
  no decode stage, one continuation.

The prompt is a fixed narrow test prompt (this checks weights, not direction). Evidence JSON,
MP4s and frame grabs go to ``IATDN_SMOKE_OUT`` (default ``<basetemp>``). Opt-in:
    .venv\\Scripts\\python.exe -I -m pytest -m windows_gpu tests/windows_gpu/test_override_formats_smoke.py::<test> -s
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from i_am_the_director_now.inference import recipe
from i_am_the_director_now.inference.client import GpuWorkerClient, WorkerConfig, ltx_bundle_probe
from i_am_the_director_now.inference.protocol import RenderRequest
from i_am_the_director_now.media.anchors import normalize_upload
from i_am_the_director_now.media.ffmpeg import FFmpegTools, ffmpeg_args, probe, run_tool
from i_am_the_director_now.models.resolver import BundleUnavailableError, select_bundle
from i_am_the_director_now.settings import load_settings

pytestmark = [pytest.mark.windows_gpu, pytest.mark.skipif(sys.platform != "win32", reason="Windows GPU worker")]

REPO = Path(__file__).resolve().parents[2]
IMAGES = REPO / "tests" / "fixtures" / "images"
GiB = 2**30
ACTION_PROMPT = (
    "The man at the table reaches for the cup in front of him, lifts it and takes a slow sip, then sets it "
    "back down and looks toward the window. The camera holds a static frame. Soft room tone fills the space."
)
SETTINGS = load_settings()
try:
    LTX = select_bundle(SETTINGS, "ltx")
    DECODED = {f.role: f.format for f in LTX.identity if f.decoded}
    SKIP = None if len(DECODED) == 2 else f"needs decoded transformer + text encoder overrides, found {DECODED}"
except BundleUnavailableError as exc:
    LTX, DECODED, SKIP = None, {}, f"LTX bundle not verified ({exc})"


def _out(tmp_path: Path, name: str) -> Path:
    out = Path(os.environ.get("IATDN_SMOKE_OUT", tmp_path)) / name
    out.mkdir(parents=True, exist_ok=True)
    return out


def decode_rgb_frames(tools: FFmpegTools, media: Path, width: int, height: int) -> np.ndarray:
    raw = media.with_suffix(".rgb")
    run_tool(ffmpeg_args(tools, "-y", "-i", str(media), "-map", "0:v:0", "-f", "rawvideo", "-pix_fmt", "rgb24", str(raw)),
             cwd=media.parent, timeout_s=300)  # fmt: skip
    try:
        return np.frombuffer(raw.read_bytes(), np.uint8).reshape(-1, height, width, 3)
    finally:
        raw.unlink(missing_ok=True)


def video_stats(tools: FFmpegTools, media: Path, grab_dir: Path, label: str) -> dict:
    """Not black, not noise, moving: luma level/contrast, neighbour-pixel roughness, frame-to-frame change."""
    info = probe(tools, media)
    frames = decode_rgb_frames(tools, media, info.video.width, info.video.height).astype(np.float32)
    y = frames @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    std = float(y.std(axis=(1, 2)).mean())
    roughness = float(np.abs(np.diff(y, axis=2)).mean())  # horizontal neighbour |dY|; noise ~ 1.1 * std
    steps = np.abs(np.diff(y, axis=0)).mean(axis=(1, 2))
    middle = len(frames) // 2
    for index in (0, middle, len(frames) - 1):
        run_tool(
            ffmpeg_args(tools, "-y", "-i", str(media), "-vf", f"select=eq(n\\,{index})", "-frames:v", "1",
                        "-fps_mode", "passthrough", str(grab_dir / f"{label}-f{index:03d}.png")),
            cwd=grab_dir, timeout_s=120,
        )  # fmt: skip
    return {"frames": len(frames), "mean_luma": float(y.mean()), "luma_std": std, "roughness": roughness,
            "roughness_per_std": roughness / max(std, 1e-6), "step_mean": float(steps.mean()),
            "step_p90": float(np.percentile(steps, 90))}  # fmt: skip


def assert_picture(stats: dict) -> None:
    assert stats["mean_luma"] > 15 and stats["luma_std"] > 8, stats  # not black / not flat
    assert stats["roughness_per_std"] < 0.5, stats  # natural images are smooth; noise is not
    assert stats["step_mean"] > 0.05, stats  # something moves


def worker_log_numbers(log: str) -> dict:
    """Load/warm-up times and the last retained-pinned / peak numbers from the worker log."""
    out: dict = {}
    m = re.search(r"pipeline ready in (\d+) ms", log)
    out["pipeline_ready_ms"] = int(m.group(1)) if m else None
    mem = [line.split(": ws=", 1)[1] for line in log.splitlines() if " mem " in line and ": ws=" in line]
    values = [dict(kv.split("=", 1) for kv in ("ws=" + line).split() if "=" in kv) for line in mem]
    if values:
        out["last_mem"] = values[-1]
        out["max_retained_pinned_gib"] = max(float(v.get("retained_pinned", 0)) for v in values)
        out["max_ws_peak_gib"] = max(float(v.get("ws_peak", 0)) for v in values)
        out["max_vram_device_used_gib"] = max(float(v.get("vram_device_used", 0)) for v in values)
    out["decode_lines"] = [line.split(": ", 1)[-1] for line in log.splitlines() if "weight format of" in line or "decode stage" in line]
    return out


def _requests(media: Path, anchor: Path, bundle_id: str):
    opening = RenderRequest.seeded_opening(image_path=os.path.realpath(anchor), job_id="opening", revision=1,
                                           model_bundle_id=bundle_id, prompt=ACTION_PROMPT, seed=11,
                                           output_dir=os.path.realpath(media / "opening"))  # fmt: skip
    action = RenderRequest.continuation(anchor_path=os.path.realpath(anchor), job_id="action", revision=2,
                                        model_bundle_id=bundle_id, prompt=ACTION_PROMPT, seed=12,
                                        output_dir=os.path.realpath(media / "action"))  # fmt: skip
    for r in (opening, action):
        Path(r.output_dir).mkdir(parents=True, exist_ok=True)
    return opening, action


def _done_json(done) -> dict:
    return {"timings": done.timings, "peak_vram_gib": done.peak_vram_bytes / GiB,
            "peak_vram_reserved_gib": done.peak_vram_reserved_bytes / GiB, "host_rss_gib": done.host_rss_bytes / GiB,
            "io_read_gib": done.io_read_bytes / GiB, "media_path": done.media_path, "frames": done.frames}  # fmt: skip


@pytest.mark.skipif(SKIP is not None, reason=SKIP or "")
def test_int8_overrides_render_on_the_resident_worker(tmp_path) -> None:
    tools = FFmpegTools.from_settings(SETTINGS)
    out = _out(tmp_path, "int8")
    media = tmp_path / "media"
    media.mkdir()
    anchor = normalize_upload(IMAGES / "person_beside_table.jpg", media / "anchor.png").path
    log_file = tmp_path / "gpu-worker.log"
    client = GpuWorkerClient(
        WorkerConfig(allow_roots=(media,), cwd=SETTINGS.local_dir, log_file=log_file),
        bundle_probe=ltx_bundle_probe(SETTINGS),
    )
    evidence: dict = {"bundle_id": LTX.bundle_id, "formats": DECODED,
                      "slots": [s.to_json() for s in LTX.slots]}  # fmt: skip
    try:
        started = time.perf_counter()
        ready = client.start()
        evidence["worker_ready_s"] = time.perf_counter() - started
        assert not ready.fake and ready.model_bundle_id == LTX.bundle_id
        opening_req, action_req = _requests(media, anchor, LTX.bundle_id)
        for name, request in (("opening", opening_req), ("action", action_req)):
            t0 = time.perf_counter()
            done = client.render(request, timeout_s=3600)
            evidence[name] = {**_done_json(done), "wall_s": time.perf_counter() - t0}
            print(f"\n{name}: {evidence[name]}")
    finally:
        client.stop()
    log = log_file.read_text(encoding="utf-8", errors="replace")
    evidence["worker_log"] = worker_log_numbers(log)
    assert len(evidence["worker_log"]["decode_lines"]) >= 2, evidence["worker_log"]
    for name in ("opening", "action"):
        dest = out / f"int8-{name}.mp4"
        shutil.copyfile(evidence[name]["media_path"], dest)
        evidence[name]["copied_to"] = str(dest)
        evidence[name]["picture"] = video_stats(tools, dest, out, f"int8-{name}")
    shutil.copyfile(log_file, out / "gpu-worker.log")
    (out / "s-int8-smoke.json").write_text(json.dumps(evidence, indent=1, default=str), encoding="utf-8")
    print(json.dumps(evidence, indent=1, default=str))
    for name in ("opening", "action"):
        assert_picture(evidence[name]["picture"])
    assert evidence["action"]["frames"] == recipe.SEGMENT_FRAMES


@pytest.mark.skipif(LTX is None, reason=SKIP or "")
def test_default_bundle_still_renders(tmp_path) -> None:
    from i_am_the_director_now.inference import ltx_adapter

    tools = FFmpegTools.from_settings(SETTINGS)
    out = _out(tmp_path, "default")
    media = tmp_path / "media"
    media.mkdir()
    anchor = normalize_upload(IMAGES / "person_beside_table.jpg", media / "anchor.png").path
    bundle = select_bundle(SETTINGS, "ltx", use_overrides=False)
    assert not bundle.overridden and ltx_adapter.decoded_formats(bundle) == {}
    started = time.perf_counter()
    adapter = ltx_adapter.LtxAdapter.load(bundle)
    evidence: dict = {"bundle_id": bundle.bundle_id, "load_s": time.perf_counter() - started}
    try:
        p = adapter.pipeline
        names = [op.name for op in p.stage._transformer_builder.base.sd_ops] + [
            op.name for op in p.prompt_encoder._embeddings_processor_builder.sd_ops
        ]  # fmt: skip
        assert not any(n.startswith("iatdn-weight-decode") for n in names), names
        _, action = _requests(media, anchor, bundle.bundle_id)
        t0 = time.perf_counter()
        result = adapter.render(action, Path(action.output_dir), lambda *progress: None)  # (phase, step, steps)
        timings = {k: getattr(result, k) for k in ("conditioning_ms", "diffusion_ms", "decode_ms", "encode_ms")}
        evidence["action"] = {"wall_s": time.perf_counter() - t0, "timings": timings,
                              "peak_vram_gib": result.peak_vram_bytes / GiB, "media_path": str(result.media_path)}  # fmt: skip
    finally:
        adapter.close()
    dest = out / "default-action.mp4"
    shutil.copyfile(evidence["action"]["media_path"], dest)
    evidence["action"]["copied_to"] = str(dest)
    evidence["action"]["picture"] = video_stats(tools, dest, out, "default-action")
    (out / "s-default-smoke.json").write_text(json.dumps(evidence, indent=1, default=str), encoding="utf-8")
    print(json.dumps(evidence, indent=1, default=str))
    assert_picture(evidence["action"]["picture"])
