"""R1 MEASUREMENT (not acceptance): 10-second continuation actions at two render sizes.

Owner requirement R1: action segments of about 10 s (idle stays about 2 s). This measures two real
241-frame continuation renders (8 * 30 + 1 frames, 10.04 s at 24 FPS) on one resident worker,
with the SAME real director prompt for "set the table":
(1) 576x320 final (stage 1 288x160) and (2) 448x256 final (stage 1 224x128).
The anchor is the literal fixture ``person_beside_table.jpg``, normalized to each render size.

The recipe defaults are NOT changed: the worker is launched through the measurement-only entry
``r1_measurement_worker.py`` (extra profiles in the worker process only), and this test widens
``recipe.RENDER_PROFILES`` in its own process with ``monkeypatch``. A 49-frame idle on the
576x320 anchor warms the worker first (different prompt, so render 1 still encodes its prompt;
render 2 reuses it through the S05.1 prompt-encoding cache).

Opt-in twice (about 4 minutes, about 71 GB of model reads):
    $env:IATDN_R1_MEASUREMENT = "1"
    .venv\\Scripts\\python.exe -I -m pytest -m windows_gpu tests/windows_gpu/test_r1_measurement.py -s
"""

import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from i_am_the_director_now.childproc import ManagedChild
from i_am_the_director_now.inference import recipe
from i_am_the_director_now.inference.client import WORKER_MODULE, GpuWorkerClient, WorkerConfig, ltx_bundle_probe
from i_am_the_director_now.inference.protocol import RenderRequest
from i_am_the_director_now.media.anchors import normalize_upload
from i_am_the_director_now.media.ffmpeg import FFmpegTools, ffmpeg_args, probe, run_tool
from i_am_the_director_now.models.resolver import BundleUnavailableError, resolve_bundle
from i_am_the_director_now.settings import load_settings

pytestmark = [pytest.mark.windows_gpu, pytest.mark.skipif(sys.platform != "win32", reason="Windows GPU worker")]

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
IMAGES = REPO / "tests" / "fixtures" / "images"
SHIM = HERE / "r1_measurement_worker.py"
NO_WINDOW = 0x08000000
GiB = 2**30
INSTRUCTION = "set the table"
FRAMES = 241
SEED = 2
SIZES = ((576, 320), (448, 256))
REVIEW_FRAMES = (0, 60, 120, 180, 240)

SETTINGS = load_settings()
try:
    LTX = resolve_bundle(SETTINGS, "ltx")
    SKIP = None
except BundleUnavailableError as exc:
    LTX, SKIP = None, f"LTX bundle not verified ({exc}); run bootstrap -Models after Hugging Face access"
if SKIP is None and os.environ.get("IATDN_R1_MEASUREMENT") != "1":
    SKIP = "R1 measurement is opt-in: set IATDN_R1_MEASUREMENT=1"


def _r1_profiles() -> frozenset:
    spec = importlib.util.spec_from_file_location("r1_measurement_worker", SHIM)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.R1_PROFILES


def _spawn_measurement_worker(args, **kwargs) -> ManagedChild:
    """Launch the measurement-only worker entry instead of ``-m <worker module>``."""
    args = list(args)
    i = args.index("-m")
    assert args[i + 1] == WORKER_MODULE, args
    return ManagedChild([*args[:i], str(SHIM), *args[i + 2 :]], **kwargs)


def _director_prompt(anchor: Path):
    from i_am_the_director_now.steering.director import AnchorRef, start_director_service
    from i_am_the_director_now.steering.scene_context import SceneContext

    service = start_director_service(SETTINGS)
    try:
        sha = service.prompts.current().sha256
        direction = service.director.resolve_direction(AnchorRef("anchor_0000", anchor, 0), INSTRUCTION, SceneContext(), sha)
        assert direction.enhanced, direction.failure_reason
        return direction
    finally:
        service.close()


def _host_memory(log: str, job_id: str) -> dict:
    """Max working set / commit and min available RAM over the job's memory lines (worker log)."""
    lines, inside = [], False
    for line in log.splitlines():
        if f"mem {job_id} " in line or f"mem sample {job_id}:" in line:
            inside = True
        if inside and " mem " in line and ": ws=" in line:  # memory_line() output starts with ws=
            kv = dict(item.split("=", 1) for item in ("ws=" + line.rsplit(": ws=", 1)[1]).split() if "=" in item)
            lines.append({k: float(v) for k, v in kv.items() if re.fullmatch(r"\d+(\.\d+)?", v)})
        if f"mem {job_id} done:" in line:
            break
    return {
        "samples": len(lines),
        "ws_max_gib": max(x["ws"] for x in lines),
        "ws_peak_gib": max(x.get("ws_peak", 0.0) for x in lines),
        "avail_min_gib": min(x["avail_phys"] for x in lines),
        "commit_max_gib": max(x["commit"] for x in lines),
        "vram_device_used_max_gib": max(x.get("vram_device_used", 0.0) for x in lines),
    }


@pytest.mark.skipif(SKIP is not None, reason=SKIP or "")
def test_r1_ten_second_continuations_at_two_sizes(tmp_path, monkeypatch) -> None:
    profiles = _r1_profiles()
    assert {(w, h, recipe.FPS, FRAMES) for w, h in SIZES} == set(profiles)
    assert (recipe.WIDTH, recipe.HEIGHT, recipe.FRAMES) == (576, 320, 49)  # defaults untouched
    monkeypatch.setattr(recipe, "RENDER_PROFILES", recipe.RENDER_PROFILES | profiles)
    tools = FFmpegTools.from_settings(SETTINGS)
    media = tmp_path / "media"
    media.mkdir()
    anchors = {(w, h): normalize_upload(IMAGES / "person_beside_table.jpg", media / f"anchor_{w}x{h}.png", width=w,
                                        height=h) for w, h in SIZES}  # fmt: skip
    direction = _director_prompt(anchors[SIZES[0]].path)  # closed before the worker starts
    print(f"\ndirector continuation ({direction.original_text!r}): {direction.prompt}")

    log_file = tmp_path / "gpu-worker.log"
    client = GpuWorkerClient(
        WorkerConfig(allow_roots=(media,), cwd=SETTINGS.local_dir, log_file=log_file),
        bundle_probe=ltx_bundle_probe(SETTINGS),
        spawn=_spawn_measurement_worker,
    )
    results = {}
    pids: list[int] = []
    try:
        ready = client.start()
        assert not ready.fake and ready.load_count == 1
        warm_dir = media / "warmup_idle"
        warm_dir.mkdir()
        warm = client.render(
            RenderRequest.idle(anchor_path=os.path.realpath(anchors[SIZES[0]].path), job_id="warmup_idle", revision=1,
                               model_bundle_id=LTX.bundle_id, prompt=recipe.IDLE_PROMPT, seed=SEED,
                               output_dir=os.path.realpath(warm_dir)),
            timeout_s=3600,
        )  # fmt: skip
        print(f"\nwarmup idle (49 frames, cold): {warm.timings}")
        for w, h in SIZES:
            name = f"r1_{w}x{h}"
            out = media / name
            out.mkdir()
            request = RenderRequest.continuation(
                anchor_path=os.path.realpath(anchors[(w, h)].path), job_id=name, revision=2,
                model_bundle_id=LTX.bundle_id, prompt=direction.prompt, seed=SEED, output_dir=os.path.realpath(out),
                width=w, height=h, frames=FRAMES,
            )  # fmt: skip
            results[(w, h)] = client.render(request, timeout_s=3600)
        status = client.status()
        pids = [p for p in (status.pid, status.worker_pid) if p]
        assert status.generation == 1 and status.restarts == 0
    finally:
        client.stop()

    log = log_file.read_text(encoding="utf-8", errors="replace")
    review = tmp_path / "review"
    review.mkdir()
    table = {}
    for (w, h), done in results.items():
        info = probe(tools, Path(done.media_path))
        assert info.video is not None and info.audio is not None
        assert (info.video.width, info.video.height, info.video.frames) == (w, h, FRAMES)
        assert (done.stage1_width, done.stage1_height) == (w // 2, h // 2)
        row = {
            "timings_ms": done.timings,
            "peak_vram_allocated_gib": round(done.peak_vram_bytes / GiB, 2),
            "peak_vram_reserved_gib": round(done.peak_vram_reserved_bytes / GiB, 2),
            "io_read_gib": round(done.io_read_bytes / GiB, 3),
            "host_rss_after_gib": round(done.host_rss_bytes / GiB, 2),
            "host": _host_memory(log, done.job_id),
            "output_bytes": Path(done.media_path).stat().st_size,
            "has_audio": done.has_audio,
            "audio_sample_rate": done.audio_sample_rate,
            "video_duration_s": info.video.duration_s,
            "audio_duration_s": info.audio.duration_s,
            "av_duration_diff_s": round(abs(info.video.duration_s - info.audio.duration_s), 4),
            "media": done.media_path,
        }
        table[f"{w}x{h}"] = row
        for n in REVIEW_FRAMES:
            run_tool(
                ffmpeg_args(tools, "-y", "-i", done.media_path, "-vf", f"select=eq(n\\,{n})", "-fps_mode", "passthrough",
                            "-frames:v", "1", str(review / f"{w}x{h}_f{n:03d}.png")),
                cwd=review,
            )  # fmt: skip
    cache_lines = [line.split(": ", 1)[1] for line in log.splitlines() if "prompt encoding cache" in line]
    report = {"prompt": direction.prompt, "warmup_idle_ms": warm.timings, "renders": table, "cache": cache_lines}
    (tmp_path / "r1-measurement.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n" + json.dumps(report, indent=2))
    for (w, h), done in results.items():
        assert done.has_audio and table[f"{w}x{h}"]["av_duration_diff_s"] < 0.15

    for pid in pids:
        listing = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/NH", "/FO", "CSV"],
            capture_output=True, text=True, creationflags=NO_WINDOW, check=True,
        ).stdout  # fmt: skip
        assert f'"{pid}"' not in listing, "GPU worker survived shutdown"
