"""Real check (ADR 0035): an opening and a continuation with a picked transformer file, on the real GPU worker (not a
test module). Run once with a GGUF picked in the clone's own overlay and once with the official file, same words and
picture, to compare.

usage (from the clone root, in the foreground, under memwatch)::

    .venv\\Scripts\\python.exe -I tests\\windows_gpu\\memwatch.py --out <out>\\mw -- <abs .venv python> -I
        tests\\windows_gpu\\gguf_smoke.py --root <scratch state root> --out <out> --image <fixture picture>
        --transformer <file name to pick>

The app's real path on a scratch state root (``scratch_roots``, ``start_scene_runtime``): the transformer picked by name
(``--transformer``, recorded), a seeded opening and one direction (both as typed), 5 s each at 768x448. Records per
render the worker's timings, the device-memory peak (``nvidia-smi -lms 250``; less than 1.5 GiB free ends the run, exit
98), the bundle id, the video stream MD5 (``ffmpeg -map 0:v:0 -c copy -f md5 -``) and its first, middle and last frames
cut to the upper half of the picture (the upper body only); copies the worker's log. Writes ``<out>/run.json``.

Models: as ``continue_smoke.py`` (``.local\\models`` an ordinary folder, ``downloaded`` and ``tools`` linked,
``bundles.json`` copied; ``smoke_links.py`` refuses anything else); a GGUF placed as an ordinary file in the clone's own
``.local\\models\\overrides\\video\\ltx-2.5\\transformer\\``. Run with ``IATDN_DISABLE_OVERRIDES`` naming every other slot
and the LoRAs (``director,text_encoder,video_vae,audio_vae,spatial_upscaler,lora,image,trained,overrides-lora``).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CLONE = HERE.parents[1]
sys.path.insert(0, str(HERE))

import guard  # noqa: E402

guard.install()

import smoke_links  # noqa: E402
import smoke_picks  # noqa: E402
import storyboard_smoke as w42  # noqa: E402

NO_WINDOW = 0x08000000
SIZE = (768, 448)
LONGEST_S = 5
TIMEOUT_S = 1800.0  # a hang bound per revision, not an expected duration
OPENING = "She stands beside the table and slowly turns her head toward the window."
NEXT = "She raises her right hand to her chin, thinking, while the camera holds still."


def _md5(tools, path: Path) -> str:  # noqa: ANN001
    out = subprocess.run([str(tools.ffmpeg), "-nostdin", "-v", "error", "-i", str(path), "-map", "0:v:0", "-c", "copy",
                          "-f", "md5", "-"], capture_output=True, text=True, check=True,
                         creationflags=NO_WINDOW).stdout.strip()  # fmt: skip
    return out.removeprefix("MD5=")


def _frame(tools, path: Path, index: int, out: Path) -> None:  # noqa: ANN001
    """Frame ``index`` of ``path``, cut to the upper half of the picture (the upper body only)."""
    subprocess.run([str(tools.ffmpeg), "-nostdin", "-v", "error", "-y", "-i", str(path), "-vf",
                    f"select=eq(n\\,{index}),crop=iw:ih/2:0:0", "-frames:v", "1", str(out)], check=True,
                   creationflags=NO_WINDOW)  # fmt: skip


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--image", type=Path, required=True)
    ap.add_argument("--transformer", required=True, help="the transformer file to pick by name")
    args = ap.parse_args()
    if w42.port_listeners(w42.PORT):
        print(f"GGUF STOP: port {w42.PORT} is listening", flush=True)
        return 4
    links = smoke_links.check("tools")  # the app's director runs from .local\tools\llama
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    import i_am_the_director_now

    assert Path(i_am_the_director_now.__file__).resolve().is_relative_to(CLONE / "src"), i_am_the_director_now.__file__
    from hold_smoke import GpuSampler, mark
    from scratch_roots import scratch_settings

    from i_am_the_director_now.application.runtime import start_scene_runtime
    from i_am_the_director_now.inference.client import GpuWorkerClient

    settings = scratch_settings(args.root.resolve())
    image = settings.scratch / "start.png"
    shutil.copyfile(args.image, image)
    result: dict = {"junctions": links, "image": str(args.image), "transformer": args.transformer,
                    "overrides_disabled": os.environ.get("IATDN_DISABLE_OVERRIDES"), "renders": []}  # fmt: skip

    def trip(row) -> None:  # noqa: ANN001
        print(f"GGUF VRAM GUARD: {row[1]} of {row[2]} MiB used", flush=True)
        os._exit(98)

    sampler = GpuSampler(out, trip)
    mark("start")
    t0 = time.perf_counter()
    runtime = start_scene_runtime(settings)
    result["startup_s"] = round(time.perf_counter() - t0, 1)
    client = runtime.renderer
    assert isinstance(client, GpuWorkerClient), type(client)
    real = client.render

    def render(request, **kw):  # noqa: ANN001, ANN003, ANN202
        name = f"render-{len(result['renders']) + 1}"
        mark(name)
        started, t = time.time(), time.perf_counter()
        done = real(request, **kw)
        row = {"name": name, "job_id": request.job_id, "revision": request.revision, "mode": request.mode,
               "model_bundle_id": request.model_bundle_id, "seed": getattr(request, "seed", None),
               "prompt": request.prompt, "frames": request.frames, "width": request.width, "height": request.height,
               "timings": done.timings, "peak_vram_bytes": done.peak_vram_bytes,
               "peak_vram_reserved_bytes": done.peak_vram_reserved_bytes, "host_rss_bytes": done.host_rss_bytes,
               "vram_device_peak_mib": sampler.peak(started, time.time()),
               "render_wall_s": round(time.perf_counter() - t, 2)}  # fmt: skip
        result["renders"].append(row)
        print(f"GGUF {name}: wall {row['render_wall_s']} s, worker {done.timings.get('total_ms')} ms, "
              f"VRAM peak {row['vram_device_peak_mib']} MiB", flush=True)  # fmt: skip
        return done

    client.render = render
    code = 1

    def made(revision: int, what: str) -> dict:
        record = runtime.wait_for_revision(revision, TIMEOUT_S)
        assert str(record.status) == "published", (what, record.status, record.error)
        print(f"GGUF {what}: #{revision} published ({record.result.bundle_id})", flush=True)
        return {"revision": revision, "bundle_id": record.result.bundle_id, "gpu_bundle_id": record.gpu_bundle_id,
                "frames": record.render_profile.frames}  # fmt: skip

    try:
        runtime.set_segment_length(longest_s=LONGEST_S, predict=False)
        result["picks"] = smoke_picks.apply(runtime, args.transformer, ())
        result["model_picks"] = runtime.model_picks()
        opening = made(runtime.submit_seed(image, OPENING, size=SIZE, direct=True), "opening")
        following = made(runtime.submit_instruction(NEXT, direct=True), "continuation")
        result["segments"] = {"opening": opening, "continuation": following}
        tools = runtime.media.tools
        published = settings.media_published_dir
        result["stream_md5"] = {}
        for name, seg in (("opening", opening), ("continuation", following)):
            clip = published / seg["bundle_id"] / "action.mp4"
            shutil.copyfile(clip, out / f"{name}.mp4")
            result["stream_md5"][name] = _md5(tools, clip)
            last = seg["frames"] - 1
            for where, index in (("first", 0), ("middle", last // 2), ("last", last)):
                _frame(tools, clip, index, out / f"{name}-{where}-upper.png")
        code = 0
    finally:
        mark("close")
        runtime.close()
        sampler.stop()
        if settings.gpu_worker_log_file.is_file():
            shutil.copyfile(settings.gpu_worker_log_file, out / "gpu-worker.log")
        result["code"] = code
        (out / "run.json").write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
    print(f"GGUF RUN EXIT {code}", flush=True)
    return code


if __name__ == "__main__":
    os._exit(main())
