"""H1 real smoke: a held scene through the app's own runtime, worker, director and image model (not a test module).

usage (from the clone root, in the foreground, under memwatch)::

    .venv\\Scripts\\python.exe -I tests\\windows_gpu\\memwatch.py --out <out>\\mw -- <abs .venv python> -I
        tests\\windows_gpu\\hold_smoke.py --root <scratch state root> --out <out> --image <fixture png>

The app's real path on a scratch ``IATDN_STATE_ROOT`` (``scratch_roots.scratch_settings``): ``start_scene_runtime``
(the resident CPU director on llama.cpp, the LTX GPU worker process, ``imagegen.still.KleinStills`` with the installed
FLUX.2 [klein]), driven through :class:`SceneRuntime` exactly as the API drives it. The scene (H1's smoke plan):

1. a seeded opening with the scene's Hold switch on (held, the reference is the starting image);
2. 3. two held directions (the toggle follows the switch);
4. one direction rendered unheld (toggle off): the reference re-bases to its committed anchor;
5. one held direction (its still is edited from that anchor);
6. the switch off (klein released), one unheld direction: a warm render without the image model, the comparison for
   the first warm render after klein loaded (segment 2).

Per segment it records the submit-to-published wall time, the director, still, end-state and worker times, the hold
record (held / reason, residency, memory figures, the reference) and the device memory peak in the segment (an
``nvidia-smi -lms 250`` stream, timestamped; a VRAM guard stops the run, exit 98, if less than 1.5 GiB stays free).
Writes ``<out>/smoke.json`` and ``<out>/gpu.csv``; ``hold_smoke_read.py`` measures the segments afterwards.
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
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))

from scratch_roots import scratch_settings  # noqa: E402

NO_WINDOW = 0x08000000
HEADROOM_MIB = 1536
GUARD_EXIT = 98
TIMEOUT_S = 1800.0
SEED_PROMPT = "she lowers her hand from her hood, rests both hands on the table and smiles at the camera"
STEPS = (  # (instruction, hold toggle: None = follow the scene's switch)
    ("she tilts her head slightly, then straightens up and looks at the camera", None),
    ("she folds her hands together on the table and smiles at the camera", None),
    ("she brushes a strand of hair from her face, then rests her hand on the table and looks at the camera", False),
    ("she leans back slightly in her chair, then leans forward again and smiles at the camera", None),
)
NO_HOLD_STEP = "she nods slowly and holds still, looking at the camera"


class GpuSampler:
    """``nvidia-smi -lms 250`` streamed into ``gpu.csv`` (time, used MiB, total MiB) with a headroom guard."""

    def __init__(self, out: Path, on_trip) -> None:  # noqa: ANN001
        self.path = out / "gpu.csv"
        self.rows: list[tuple[float, int, int]] = []
        self.tripped: tuple[float, int, int] | None = None
        self._on_trip = on_trip
        self._proc = subprocess.Popen(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits",
                                       "-lms", "250"], stdout=subprocess.PIPE, text=True, creationflags=NO_WINDOW)  # fmt: skip
        self._thread = threading.Thread(target=self._read, daemon=True)
        self._thread.start()

    def _read(self) -> None:
        with open(self.path, "w", encoding="utf-8") as fh:
            for line in self._proc.stdout:
                try:
                    used, total = (int(x) for x in line.strip().split(","))
                except ValueError:
                    continue
                t = time.time()
                self.rows.append((t, used, total))
                fh.write(f"{t:.3f},{used},{total}\n")
                fh.flush()
                if total - used < HEADROOM_MIB and self.tripped is None:
                    self.tripped = (t, used, total)
                    self._on_trip(self.tripped)

    def peak(self, t0: float, t1: float) -> int | None:
        used = [u for t, u, _ in self.rows if t0 <= t <= t1]
        return max(used) if used else None

    def stop(self) -> None:
        self._proc.terminate()
        self._proc.wait(10.0)


def mark(phase: str) -> None:
    path = os.environ.get("IATDN_MEMWATCH_MARKS")
    if path:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"t": time.time(), "phase": phase}) + "\n")


def segment(runtime, sampler: GpuSampler, name: str, submit) -> dict:  # noqa: ANN001
    mark(name)
    t0, wall0 = time.perf_counter(), time.time()
    revision = submit()
    record = runtime.wait_for_revision(revision, TIMEOUT_S)
    wall = round(time.perf_counter() - t0, 2)
    hold = (record.recipe or {}).get("hold") or {}
    still = hold.get("still") or {}
    row = {
        "name": name, "revision": revision, "status": str(record.status), "error": record.error,
        "instruction": record.instruction, "resolved_prompt": record.resolved_prompt,
        "direction_mode": None if record.direction_mode is None else str(record.direction_mode),
        "hold_requested": record.hold_requested, "held": hold.get("held"), "reason": hold.get("reason"),
        "detail": hold.get("detail"), "end_state": hold.get("end_state"), "reference": hold.get("reference"),
        "residency": still.get("residency"), "still_figures": still.get("figures"), "still_seconds": still.get("seconds"),
        "still_load_s": still.get("load_s"), "still_wall_s": still.get("wall_s"), "still_path": still.get("path"),
        "still_sha256": still.get("sha256"), "hold_timings": hold.get("timings"), "timings_ms": record.timings_ms,
        "wall_s": wall, "vram_peak_mib": sampler.peak(wall0, time.time()), "bundle_id": record.result.bundle_id,
        "anchor_sha256": record.result.next_anchor_sha256, "job_id": record.job_id,
    }  # fmt: skip
    print(f"H1 {name}: r{revision} {row['status']} held={row['held']} reason={row['reason']} "
          f"residency={row['residency']} wall {wall:.1f} s, worker {record.timings_ms.get('worker_ms')} ms, "
          f"VRAM peak {row['vram_peak_mib']} MiB", flush=True)  # fmt: skip
    if record.status != "published":
        raise RuntimeError(f"{name} did not publish: {record.error}")
    return row


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--image", type=Path, required=True)
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    settings = scratch_settings(args.root)
    image = settings.scratch / "opening.png"
    shutil.copyfile(args.image, image)
    from i_am_the_director_now.domain.runtime import start_scene_runtime

    state: dict = {"code": 1}
    runtime_box: dict = {}

    def trip(row) -> None:  # noqa: ANN001
        print(f"H1 VRAM GUARD: {row[1]} of {row[2]} MiB used", flush=True)
        state["code"] = GUARD_EXIT
        rt = runtime_box.get("rt")
        if rt is not None and rt.stills is not None:
            rt.stills.release("VRAM guard")
        os._exit(GUARD_EXIT)

    sampler = GpuSampler(out, trip)
    result: dict = {"image": str(args.image), "segments": [], "started": time.time()}
    t_start = time.perf_counter()
    mark("start")
    runtime = start_scene_runtime(settings, warm_up=True)
    runtime_box["rt"] = runtime
    result["startup_s"] = round(time.perf_counter() - t_start, 1)
    result["models"] = runtime.models
    try:
        seg = result["segments"]
        seg.append(segment(runtime, sampler, "s1", lambda: runtime.submit_seed(image, SEED_PROMPT, hold=True)))
        for k, (text, toggle) in enumerate(STEPS, start=2):
            seg.append(segment(runtime, sampler, f"s{k}", lambda t=text, h=toggle: runtime.submit_instruction(t, hold=h)))
        mark("switch-off")
        result["hold_view_before_off"] = runtime.hold_view()
        runtime.set_scene_hold(False)
        result["hold_view_after_off"] = runtime.hold_view()
        seg.append(segment(runtime, sampler, "s6", lambda: runtime.submit_instruction(NO_HOLD_STEP)))
        result["media_root"] = str(settings.media_dir)
        state["code"] = 0
    finally:
        mark("close")
        runtime.close()
        sampler.stop()
        result["total_s"] = round(time.perf_counter() - t_start, 1)
        result["code"] = state["code"]
        (out / "smoke.json").write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
    print(f"H1 SMOKE EXIT {state['code']}", flush=True)
    return state["code"]


if __name__ == "__main__":
    sys.exit(main())
