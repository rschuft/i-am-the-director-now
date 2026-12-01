"""Real check: a new starting picture stops the render of the scene it replaces (not a test module).

usage (from the clone root, in the foreground, under memwatch)::

    .venv\\Scripts\\python.exe -I tests\\windows_gpu\\memwatch.py --out <out>\\mw -- <abs .venv python> -I
        tests\\windows_gpu\\supersede_smoke.py --mode cancel|terminate --root <scratch state root> --out <out>
        --image <fixture png> --replacement <second fixture png>

The app's real path on a scratch state root (``scratch_roots.scratch_settings``, as the other smokes): the real GPU
worker with the main checkout's downloaded models, the transformer picked by name and the plain LoRAs off (a
scratch root has no picks), 10 s segments without a length prediction, 768x448, the words as typed. A scene
starts from ``--image``; while its opening renders (after its second denoising step), a new scene starts from
``--replacement``.

``--mode cancel`` is the product: the scene start's ``StopRender`` cancels the render in the worker at its next
step; the worker keeps its models. ``--mode terminate`` measures the alternative (how closing the app ends a
render): the same stop terminates the worker tree instead (``GpuWorkerClient.stop`` with the render in flight), and
the replacement's render starts a new worker and loads the models again.

Measured from the replacement request: the old render's end (time to stop), the replacement's render call (its start
on the GPU lane), its first denoising step, its publish. Checked: the replacement publishes, nothing of the old render
is published and its staging is gone. Writes ``<out>/run.json``, the replacement's last frame cut to the upper body and
the decoded video stream's MD5 (the two modes' replacements are the same request: equal MD5s show the cancelled
worker renders exactly as a fresh one). ``guard.py`` refuses protected paths. Less than 1.5 GiB of free VRAM
ends the run (exit 98).

Models: the clone is inside the main checkout, its ``.local`` and ``.local\\models`` are ordinary folders,
``.local\\models\\downloaded`` and ``.local\\tools`` (the director's llama.cpp) are junctions to the main checkout's, and
``.local\\models\\bundles.json`` is a copy of its file. ``smoke_links.py`` stops the run on anything else and says how to
set the links up. ``.local\\models`` and its overrides folders are never linked: they hold the LoRAs trained from the
user's cast.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CLONE = HERE.parents[1]
sys.path.insert(0, str(HERE))

import guard  # noqa: E402

guard.install()

sys.path.append(str(HERE.parent))  # tests/checkout.py: the tests' FFmpeg, never looked for on PATH
import checkout  # noqa: E402
import smoke_links  # noqa: E402
import smoke_picks  # noqa: E402

import storyboard_smoke as w42  # noqa: E402

SIZE = (768, 448)
TRANSFORMER = smoke_picks.transformer()  # IATDN_SMOKE_TRANSFORMER (unset: no pick)
OLD_WORDS = "She slowly turns her head toward the mountains and smiles, then looks back at the camera."
NEW_WORDS = "She lifts her chin, looks at the camera and nods once, calm and friendly."
STOP_AFTER_STEP = 2
TIMEOUT_S = 1800.0  # a hang bound, not an expected duration
UPPER = 0.55  # the upper body only in evidence frames (W41's analyze.py)


class Renders:
    """Every render call of the client: when it was called and ended, its progress (time, phase, step), its outcome."""

    def __init__(self, client) -> None:  # noqa: ANN001
        self.rows: dict[str, dict] = {}
        self.cv = threading.Condition()
        real = client.render

        def render(request, *, timeout_s, on_progress=None):  # noqa: ANN001, ANN202
            row = {"called": time.perf_counter(), "mode": request.mode, "frames": request.frames,
                   "output_frames": request.output_frames, "progress": []}  # fmt: skip
            with self.cv:
                self.rows[request.job_id] = row
                self.cv.notify_all()

            def progress(p):  # noqa: ANN001, ANN202
                with self.cv:
                    row["progress"].append((time.perf_counter(), p.phase, p.step))
                    self.cv.notify_all()
                if on_progress is not None:
                    on_progress(p)

            try:
                done = real(request, timeout_s=timeout_s, on_progress=progress)
                row["outcome"] = "complete"
                return done
            except BaseException as exc:
                row["outcome"] = f"{type(exc).__name__}: {str(exc).splitlines()[0][:300]}"
                raise
            finally:
                with self.cv:
                    row["ended"] = time.perf_counter()
                    self.cv.notify_all()

        client.render = render

    def wait(self, predicate, what: str) -> None:  # noqa: ANN001
        with self.cv:
            if not self.cv.wait_for(predicate, TIMEOUT_S):
                raise RuntimeError(f"timed out waiting for {what}")


def video_md5(ffmpeg: str, action: Path) -> str:
    out = subprocess.run([ffmpeg, "-v", "error", "-i", str(action), "-map", "0:v:0", "-c", "copy", "-f", "md5", "-"],
                         capture_output=True, text=True, check=True, creationflags=w42.NO_WINDOW).stdout  # fmt: skip
    return out.strip().removeprefix("MD5=")


def upper_crop(src: Path, dest: Path) -> None:
    from PIL import Image

    with Image.open(src) as img:
        img.crop((0, 0, img.width, int(img.height * UPPER))).save(dest)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("cancel", "terminate"), required=True)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--image", type=Path, required=True)
    ap.add_argument("--replacement", type=Path, required=True)
    args = ap.parse_args()
    if w42.port_listeners(w42.PORT):
        print(f"W47 STOP: port {w42.PORT} is listening", flush=True)
        return 4
    links = smoke_links.check("tools")  # the app's director runs from .local\tools\llama
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    import i_am_the_director_now

    assert Path(i_am_the_director_now.__file__).resolve().is_relative_to(CLONE / "src"), i_am_the_director_now.__file__
    from hold_smoke import GpuSampler, mark
    from scratch_roots import scratch_settings

    from i_am_the_director_now.application.runtime import start_scene_runtime
    from i_am_the_director_now.domain.types import Phase
    from i_am_the_director_now.inference.client import GpuWorkerClient

    def trip(row) -> None:  # noqa: ANN001
        print(f"W47 VRAM GUARD: {row[1]} of {row[2]} MiB used", flush=True)
        os._exit(98)

    sampler = GpuSampler(out, trip)
    settings = scratch_settings(args.root.resolve())
    first, second = settings.scratch / "start.png", settings.scratch / "replacement.png"
    shutil.copyfile(args.image, first)
    shutil.copyfile(args.replacement, second)
    result: dict = {"mode": args.mode, "junctions": links, "image": str(args.image), "replacement": str(args.replacement),
                    "size": list(SIZE), "stop_after_step": STOP_AFTER_STEP,
                    "picks": {"transformer": TRANSFORMER, **{k: "off" for k in w42.LORAS_OFF}}}  # fmt: skip
    mark("start")
    t0 = time.perf_counter()
    runtime = start_scene_runtime(settings)
    client = runtime.renderer
    assert isinstance(client, GpuWorkerClient), type(client)
    result["startup_s"] = round(time.perf_counter() - t0, 1)
    renders = Renders(client)
    stops: list[dict] = []
    real_cancel = client.cancel

    def cancel(job_id: str) -> bool:
        began = time.perf_counter()
        if args.mode == "terminate":  # option (b): W45's termination of an in-flight worker, then a fresh worker
            client.stop()
            reached = True
        else:
            reached = real_cancel(job_id)
        stops.append({"job_id": job_id, "reached": reached, "at": began, "call_ms": round((time.perf_counter() - began)
                                                                                          * 1000.0, 1)})  # fmt: skip
        return reached

    client.cancel = cancel
    code = 1
    try:
        runtime.set_segment_length(longest_s=10, predict=False)
        smoke_picks.apply(runtime, TRANSFORMER, w42.LORAS_OFF)
        mark("old opening")
        r_old = runtime.submit_seed(first, OLD_WORDS, size=SIZE, direct=True)
        old_job = runtime.snapshot().record(r_old).job_id
        renders.wait(lambda: any(p == "diffusion" and (s or 0) >= STOP_AFTER_STEP
                                 for _, p, s in renders.rows.get(old_job, {}).get("progress", ())),
                     "the old opening's diffusion")  # fmt: skip
        before = client.status()
        result["worker_before"] = {"pid": before.worker_pid, "generation": before.generation, "state": before.state}
        mark("replacement")
        t_req = time.perf_counter()
        r_new = runtime.submit_seed(second, NEW_WORDS, size=SIZE, direct=True)
        t_returned = time.perf_counter()
        record = runtime.wait_for_revision(r_new, TIMEOUT_S)
        t_published = time.perf_counter()
        new_job = record.job_id  # set when its render was dispatched
        mark("published")
        old_row, new_row = renders.rows[old_job], renders.rows.get(new_job, {})
        first_step = next((t for t, p, s in new_row.get("progress", ()) if p == "diffusion" and s), None)
        old_steps = [s for _, p, s in old_row["progress"] if p == "diffusion" and s]

        def since(t: float | None) -> float | None:
            return None if t is None else round(t - t_req, 3)

        after = client.status()
        result["worker_after"] = {"pid": after.worker_pid, "generation": after.generation, "state": after.state,
                                  "restarts": after.restarts}  # fmt: skip
        result["times_s"] = {
            "submit_returned": since(t_returned),
            "stop_call": stops[0]["call_ms"] / 1000.0 if stops else None,
            "old_render_ended": since(old_row.get("ended")),  # time to stop
            "new_render_called": since(new_row.get("called")),  # the replacement's render starts on the lane
            "new_first_step": since(first_step),
            "new_render_ended": since(new_row.get("ended")),
            "new_published": since(t_published),
        }  # fmt: skip
        result["old"] = {"revision": r_old, "job_id": old_job, "outcome": old_row.get("outcome"),
                         "last_step": max(old_steps) if old_steps else None,
                         "phases": sorted({p for _, p, _ in old_row["progress"]}),
                         "status": str(runtime.store.load_record(r_old).status),
                         "staging_left": (Path(runtime.media.staging_root) / old_job).exists()}  # fmt: skip
        result["stops"] = stops
        published = [e.data["bundle_id"] for e in runtime.events_after(0) if e.kind == "bundle.published"]
        result["new"] = {"revision": r_new, "job_id": new_job, "status": str(record.status),
                         "bundle": record.result.bundle_id, "outcome": new_row.get("outcome"),
                         "frames": new_row.get("frames"), "error": record.error}  # fmt: skip
        result["published_bundles"] = published
        print(f"W47 {args.mode}: {json.dumps(result['times_s'])}", flush=True)
        ok = (record.status is Phase.PUBLISHED and published == [record.result.bundle_id]
              and result["old"]["status"].endswith("superseded") and not result["old"]["staging_left"])  # fmt: skip
        if record.result.bundle_id:
            bundle = Path(runtime.media.published_root) / record.result.bundle_id
            ffmpeg = checkout.ffmpeg_source()
            if ffmpeg.tools is None:
                result["new"]["video_md5_skipped"] = ffmpeg.problem or ffmpeg.absent
            elif (bundle / "action.mp4").is_file():
                result["new"]["video_md5"] = video_md5(str(ffmpeg.tools.ffmpeg), bundle / "action.mp4")
            if (bundle / "anchor.png").is_file():
                upper_crop(bundle / "anchor.png", out / f"replacement-last-frame-upper-{args.mode}.png")
        result["vram_peak_mib"] = sampler.peak(time.time() - (time.perf_counter() - t0), time.time())
        code = 0 if ok else 3
    finally:
        runtime.close()
        sampler.stop()
        result["code"] = code
        (out / "run.json").write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
    print(f"W47 RUN EXIT {code}", flush=True)
    return code


if __name__ == "__main__":
    os._exit(main())
