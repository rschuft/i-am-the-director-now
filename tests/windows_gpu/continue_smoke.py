"""Real check (W83, ADR 0032): continuing another scene on the real GPU worker (not a test module).

usage (from the clone root, in the foreground, under memwatch)::

    .venv\\Scripts\\python.exe -I tests\\windows_gpu\\memwatch.py --out <out>\\mw -- <abs .venv python> -I
        tests\\windows_gpu\\continue_smoke.py --root <scratch state root> --out <out> --image <fixture picture>

Shaped like ``test_restart_smoke.py``, on the app's real path on a scratch state root (``scratch_roots``,
``start_scene_runtime``): scene A with two segments (a seeded opening and one direction, both as typed), scene B (the
picture alone), then A is continued and one more direction is made in it. Records the picks and each segment's bundle,
the new segment's conditioning record (it should continue from A's old head with its motion prefix), each segment's
video stream MD5 (``ffmpeg -map 0:v:0 -c copy -f md5 -``), A's three segments joined as the export joins them (frames:
the sum of the segments'), and the frames on each side of the join cut to the upper body, for a look. Writes
``<out>/run.json``.

Models: as ``close_inflight_smoke.py`` (``.local\\models`` an ordinary folder, ``downloaded`` and ``tools`` linked,
``bundles.json`` copied; ``smoke_links.py`` refuses anything else). Run with ``IATDN_DISABLE_OVERRIDES=1``.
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
TIMEOUT_S = 1800.0  # a hang bound per revision, not an expected duration
OPENING = "She stands beside the table and slowly turns her head toward the window."
FIRST = "She raises her right hand to her chin, thinking, while the camera holds still."
AFTER = "She lowers her hand and smiles at the camera, while the camera holds still."


def _md5(tools, path: Path) -> str:  # noqa: ANN001
    out = subprocess.run([str(tools.ffmpeg), "-nostdin", "-v", "error", "-i", str(path), "-map", "0:v:0", "-c", "copy",
                          "-f", "md5", "-"], capture_output=True, text=True, check=True,
                         creationflags=NO_WINDOW).stdout.strip()  # fmt: skip
    return out.removeprefix("MD5=")


def _frame(tools, path: Path, out: Path, *, last: bool) -> None:  # noqa: ANN001
    """One frame of ``path`` (its first or last), cut to the upper half of the picture (the upper body only)."""
    seek = ["-sseof", "-0.1"] if last else []
    subprocess.run([str(tools.ffmpeg), "-nostdin", "-v", "error", "-y", *seek, "-i", str(path), "-vf",
                    "crop=iw:ih/2:0:0", "-frames:v", "1", str(out)], check=True, creationflags=NO_WINDOW)  # fmt: skip


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--image", type=Path, required=True)
    args = ap.parse_args()
    if w42.port_listeners(w42.PORT):
        print(f"W83 STOP: port {w42.PORT} is listening", flush=True)
        return 4
    links = smoke_links.check("tools")  # the app's director runs from .local\tools\llama
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    import i_am_the_director_now

    assert Path(i_am_the_director_now.__file__).resolve().is_relative_to(CLONE / "src"), i_am_the_director_now.__file__
    from scratch_roots import scratch_settings

    from i_am_the_director_now.application.runtime import start_scene_runtime
    from i_am_the_director_now.media import export as ex

    settings = scratch_settings(args.root.resolve())
    image = settings.scratch / "start.png"
    shutil.copyfile(args.image, image)
    result: dict = {"junctions": links, "image": str(args.image),
                    "overrides_disabled": os.environ.get("IATDN_DISABLE_OVERRIDES")}  # fmt: skip
    t0 = time.perf_counter()
    runtime = start_scene_runtime(settings)
    result["startup_s"] = round(time.perf_counter() - t0, 1)
    code = 1

    def made(revision: int, what: str) -> dict:
        began = time.perf_counter()
        record = runtime.wait_for_revision(revision, TIMEOUT_S)
        assert str(record.status) == "published", (what, record.status, record.error)
        print(f"W83 {what}: #{revision} published ({record.result.bundle_id})", flush=True)
        return {"revision": revision, "bundle_id": record.result.bundle_id, "gpu_bundle_id": record.gpu_bundle_id,
                "frames": record.render_profile.frames, "conditioning": record.conditioning,
                "waited_s": round(time.perf_counter() - began, 1)}  # fmt: skip

    try:
        runtime.set_segment_length(longest_s=10, predict=False)
        result["picks"] = smoke_picks.apply(runtime, smoke_picks.transformer(), w42.LORAS_OFF)
        result["model_picks"] = runtime.model_picks()
        a_opening = made(runtime.submit_seed(image, OPENING, size=SIZE, direct=True), "A opening")
        a_first = made(runtime.submit_instruction(FIRST, direct=True), "A segment 2")
        a_epoch = runtime.snapshot().epoch
        b_opening = made(runtime.submit_seed(image, size=SIZE), "B (the picture alone)")
        result["scenes"] = {"A": a_epoch, "B": runtime.snapshot().epoch}
        began = time.perf_counter()
        assert runtime.continue_scene(a_epoch) == a_epoch
        result["continue_s"] = round(time.perf_counter() - began, 3)
        snap = runtime.snapshot()
        assert snap.epoch == a_epoch and snap.head_bundle_id == a_first["bundle_id"], snap.head_bundle_id
        a_after = made(runtime.submit_instruction(AFTER, direct=True), "A segment 3 (after the continue)")
        result["segments"] = {"A1": a_opening, "A2": a_first, "B1": b_opening, "A3": a_after}
        cond = a_after["conditioning"] or {}
        result["motion_prefix_from_A_head"] = (cond.get("mode") == "motion_prefix"
                                               and cond.get("bundle_id") == a_first["bundle_id"])  # fmt: skip
        tools = runtime.media.tools
        published = settings.media_published_dir
        clips = [published / s["bundle_id"] / "action.mp4" for s in (a_opening, a_first, a_after)]
        result["stream_md5"] = {name: _md5(tools, path) for name, path in zip(("A1", "A2", "A3"), clips, strict=True)}
        frames = [s["frames"] for s in (a_opening, a_first, a_after)]
        joined = out / "scene-a.mp4"
        export_clips = [ex.ExportClip(s["bundle_id"], s["revision"], path, s["frames"], 24, path.stat().st_size)
                        for s, path in zip((a_opening, a_first, a_after), clips, strict=True)]  # fmt: skip
        join = ex.join_clips(tools, export_clips, joined)
        result["join"] = {"segment_frames": frames, "sum": sum(frames), "joined_frames": join.frames,
                          "video": join.video, "one_timeline": join.frames == sum(frames)}  # fmt: skip
        _frame(tools, clips[1], out / "join-before-upper.png", last=True)
        _frame(tools, clips[2], out / "join-after-upper.png", last=False)
        code = 0 if result["motion_prefix_from_A_head"] and result["join"]["one_timeline"] else 2
    finally:
        runtime.close()
        result["code"] = code
        (out / "run.json").write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
    print(f"W83 RUN EXIT {code}", flush=True)
    return code


if __name__ == "__main__":
    os._exit(main())
