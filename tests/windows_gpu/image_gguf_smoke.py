"""Real check (ADR 0035, #96): a GGUF image transformer through the app's own image-model paths (not a test module).
Run once with a GGUF alone in its own folder of the clone's image overlay and once with the official transformer
(``IATDN_DISABLE_OVERRIDES=image``), same words, picture and seeds, to compare.

usage (from the clone root, in the foreground, under memwatch at 50 ms)::

    .venv\\Scripts\\python.exe -I tests\\windows_gpu\\memwatch.py --interval 0.05 --out <out>\\mw -- <abs .venv python>
        -I tests\\windows_gpu\\image_gguf_smoke.py --root <scratch state root> --out <out> --image <fixture picture>
        --expect gguf|official

The app's real image paths on a scratch state root (``scratch_roots``), no video worker and no director (Generate and
an exclusive edit have the card to themselves, as with the worker stopped):

1. Generate from words alone (``StartImageRunner.start``: the app's prompt, seed, job file and driver child);
2. a keyframe edit of the fixture picture (``KleinStills.make``, exclusive, unloaded after it).

Records per job the model the app chose (its id, layout, file and evidence), the driver's events (load time, render
time, host RAM and commit available, torch's peaks) and the device-memory peak (``nvidia-smi -lms 250``; less than
1.5 GiB free ends the run, exit 98); copies the pictures. Writes ``<out>/run.json``. Memory phases are marked for
memwatch (``generate``, ``edit``).

Models: ``.local\\models`` an ordinary folder with only ``downloaded`` linked (``smoke_links.py`` refuses anything else)
and ``bundles.json`` copied; the GGUF placed as an ordinary file in ``.local\\models\\overrides\\image\\<name>\\``.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CLONE = HERE.parents[1]
sys.path.insert(0, str(HERE))

import guard  # noqa: E402

guard.install()

import smoke_links  # noqa: E402
import storyboard_smoke as w42  # noqa: E402

SIZE = (768, 448)
TIMEOUT_S = 1800.0  # a hang bound per job, not an expected duration
WORDS = "A woman with short grey hair in a dark blue sweater sits at a wooden kitchen table and smiles at the camera."
EDIT = "she raises her right hand to wave at the camera, smiling"
EDIT_SEED = 96


class Host:
    """The runtime as a starting-image job sees it, with no video worker to pause or stop."""

    def training_busy_reason(self):  # noqa: ANN201
        return None

    def pause_renders(self, reason):  # noqa: ANN001, ANN201
        return object()

    def stop_renderer(self, hold) -> None:  # noqa: ANN001
        pass

    def resume_renders(self, hold) -> None:  # noqa: ANN001
        pass


def _events(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--image", type=Path, required=True)
    ap.add_argument("--expect", choices=("gguf", "official"), required=True)
    args = ap.parse_args()
    if w42.port_listeners(w42.PORT):
        print(f"#96 STOP: port {w42.PORT} is listening", flush=True)
        return 4
    links = smoke_links.check()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    import i_am_the_director_now

    assert Path(i_am_the_director_now.__file__).resolve().is_relative_to(CLONE / "src"), i_am_the_director_now.__file__
    from hold_smoke import GpuSampler, mark
    from scratch_roots import scratch_settings

    from i_am_the_director_now.imagegen import detect, start_jobs, still

    settings = scratch_settings(args.root.resolve())
    found = detect.installed(settings)
    chosen = found.choose(use=detect.STILLS)
    model = chosen.model
    if (model.layout == detect.SINGLE_FILE) != (args.expect == "gguf"):
        print(f"#96 STOP: the app chose {model.id} ({model.layout}), expected {args.expect}", flush=True)
        return 5
    reference = settings.scratch / "reference.png"
    from PIL import Image

    with Image.open(args.image) as opened:
        opened.convert("RGB").save(reference, format="PNG")
    result: dict = {"expect": args.expect, "image": str(args.image), "image_sha256": w42.sha256(args.image),
                    "junctions": links, "disabled_overrides": os.environ.get("IATDN_DISABLE_OVERRIDES"),
                    "model": {k: model.to_json().get(k) for k in ("id", "layout", "path", "components", "evidence")},
                    "loras": [x.id for x in chosen.extra], "rejected": [(r.id, r.reason) for r in found.rejected],
                    "jobs": {}}  # fmt: skip
    if args.expect == "gguf":
        result["model"]["file_sha256"] = w42.sha256(Path(model.path))
    print(f"#96 model: {result['model']}", flush=True)

    def trip(row) -> None:  # noqa: ANN001
        print(f"#96 VRAM GUARD: {row[1]} of {row[2]} MiB used", flush=True)
        os._exit(98)

    sampler = GpuSampler(out, trip)
    code = 1
    try:
        # 1. Generate from words alone.
        mark("generate")
        runner = start_jobs.StartImageRunner(settings, Host(), root=settings.scratch / "start-images")
        t_wall, t0 = time.perf_counter(), time.time()
        accepted = runner.start(start_jobs.GENERATE, size=SIZE, text=WORDS)
        runner._thread.join(TIMEOUT_S)  # noqa: SLF001 - the job's own thread: its end is the completion signal
        view = runner.view()
        job = view.get("last") or {}
        folder = settings.scratch / "start-images" / accepted["job_id"]
        made = runner.result_file(accepted["job_id"])
        result["jobs"]["generate"] = {"wall_s": round(time.perf_counter() - t_wall, 1), "view": view,
                                      "events": _events(folder / "events.jsonl"),
                                      "vram_device_peak_mib": sampler.peak(t0, time.time())}  # fmt: skip
        print(f"#96 generate: {job.get('state')} {job.get('message')}", flush=True)
        if made is None:
            raise RuntimeError(f"Generate made no picture: {job}")
        shutil.copyfile(made, out / "generate.png")
        runner.close()

        # 2. A keyframe edit of the fixture picture, the card to itself.
        mark("edit")
        stills = still.KleinStills(settings)
        work = settings.scratch / "edit"
        t_wall, t0 = time.perf_counter(), time.time()
        outcome = stills.make(still.StillJob("edit-1", str(reference), still.description_clause(EDIT), EDIT_SEED,
                                             SIZE[0], SIZE[1], work), keep_resident=False, exclusive=True)  # fmt: skip
        result["jobs"]["edit"] = {"wall_s": round(time.perf_counter() - t_wall, 1), "load_s": outcome.load_s,
                                  "seconds": outcome.seconds, "figures": outcome.figures, "model": outcome.model,
                                  "events": _events(work / "events.jsonl"), "last": stills.last,
                                  "vram_device_peak_mib": sampler.peak(t0, time.time())}  # fmt: skip
        shutil.copyfile(outcome.output, out / "edit.png")
        stills.close()
        mark("end")
        code = 0
    finally:
        sampler.stop()
        (out / "run.json").write_text(json.dumps(result, indent=1, default=str) + "\n", encoding="utf-8")
    print(f"#96 done: {out / 'run.json'}", flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
