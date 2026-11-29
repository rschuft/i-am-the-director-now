"""The GPU smokes' shared helpers: the device-memory sampler with its headroom guard, and memwatch phase marks.

H1's own held-scene smoke lived here (post-S13 H1, "Preserve styling"); W41 superseded the end-frame hold with keyframe
directions, and its smoke is ``keyframe_smoke.py`` (``hold_smoke_read.py`` still reads an H1 run's ``smoke.json``).
The dev harnesses import :class:`GpuSampler` and :func:`mark` from here.
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from pathlib import Path

NO_WINDOW = 0x08000000
HEADROOM_MIB = 1536
GUARD_EXIT = 98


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
