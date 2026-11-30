"""The hand-off join probe (post-S13 H1): the tone/contrast/detail step where generation resumes after a prefix.

Promoted from the gate-E architecture consultation's probe (``summary.py`` / ``rawhf.py``). A continuation
renders 313 frames: the regenerated prefix (pixel frames 0..24, the played tail and the anchor) and the new
frames from 25 on. A worker hook (no longer in the tree) saved the worker's raw decoded frames 0..27 of every continuation as
``<job>.head.npy`` (uint8 RGB, before the seam residual and before H.264). The join step compares, in that one
decode, the first new frames 25..27 with the regenerated prefix frames 13..24, whole frame:

* **mean luma** (BT.709, 0..255): new minus prefix;
* **luma std ratio**: mean per-frame luma standard deviation, new over prefix (contrast);
* **detail ratio**: un-normalised high-pass energy ``mean((Y - GaussianBlur(Y, sigma 1))^2)``, new over
  prefix (fine detail; not divided by the mean luma, so a lightness change alone does not move it).

Predeclared H1 classes (the dispatch's words, frozen here before any H1 GPU run):

* **step present**: ``|mean luma| >= 1.0`` or ``detail <= 0.93`` or ``std ratio`` outside ``1 +- 0.02``;
* **step absent**: ``|mean luma| <= 0.5`` and ``detail >= 0.97`` and ``std ratio`` within ``1 +- 0.01``;
* anything else is **in between**.
* **Join thresholds** (hand-off continuity holds): ``|mean luma| <= 0.7``, ``std ratio`` within ``1 +- 0.015``
  and, on the table fixture only, ``detail >= 0.93``.

Usage (CPU only)::

    python -I tests/windows_gpu/identity_eval/join_probe.py [--json out.json] ARM=<run dir> [ARM=<run dir> ...]

prints one row per join (``<run>/sidecar/<job>.head.npy`` for every published continuation).
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

PREFIX = slice(13, 25)  # the regenerated prefix's last second half (pixel frames 13..24, the anchor included)
NEW = slice(25, 28)  # the first three new frames
HIGHPASS_SIGMA = 1.0

STEP_PRESENT = {"abs_luma": 1.0, "detail_max": 0.93, "std_tol": 0.02}
STEP_ABSENT = {"abs_luma": 0.5, "detail_min": 0.97, "std_tol": 0.01}
JOIN_THRESHOLDS = {"abs_luma": 0.7, "std_tol": 0.015, "detail_min": 0.93, "detail_fixtures": ("table",)}


@dataclass(frozen=True)
class FrameStats:
    luma: float  # mean BT.709 luma, 0..255
    std: float  # luma standard deviation
    detail: float  # un-normalised high-pass energy


@dataclass(frozen=True)
class JoinStep:
    d_luma: float
    std_ratio: float
    detail_ratio: float

    def to_json(self) -> dict:
        return {k: round(v, 4) for k, v in asdict(self).items()}


def frame_stats(frame: np.ndarray) -> FrameStats:
    """Whole-frame measures of one ``(h, w, 3)`` RGB frame (uint8 0..255 or float in the same scale)."""
    f = frame.astype(np.float64)
    y = 0.2126 * f[..., 0] + 0.7152 * f[..., 1] + 0.0722 * f[..., 2]
    high = y - cv2.GaussianBlur(y, (0, 0), HIGHPASS_SIGMA)
    return FrameStats(float(y.mean()), float(y.std()), float(np.mean(high**2)))


def step_between(prefix: np.ndarray, new: np.ndarray) -> JoinStep:
    """The step from ``prefix`` frames to ``new`` frames (each ``(n, h, w, 3)``), means over frames."""
    p = [frame_stats(f) for f in prefix]
    n = [frame_stats(f) for f in new]

    def mean(rows: list[FrameStats], key: str) -> float:
        return float(np.mean([getattr(r, key) for r in rows]))

    return JoinStep(mean(n, "luma") - mean(p, "luma"), mean(n, "std") / mean(p, "std"),
                    mean(n, "detail") / mean(p, "detail"))  # fmt: skip


def join_step(head: np.ndarray) -> JoinStep:
    """The hand-off step of one continuation from its raw decoded frames 0..27 (``head.npy``)."""
    if head.shape[0] < NEW.stop:
        raise ValueError(f"head holds {head.shape[0]} frames, the probe needs {NEW.stop}")
    return step_between(head[PREFIX], head[NEW])


def step_class(step: JoinStep) -> str:
    """``present``, ``absent`` or ``between`` (the predeclared H1 definitions)."""
    if (abs(step.d_luma) >= STEP_PRESENT["abs_luma"] or step.detail_ratio <= STEP_PRESENT["detail_max"]
            or abs(step.std_ratio - 1.0) > STEP_PRESENT["std_tol"]):  # fmt: skip
        return "present"
    if (abs(step.d_luma) <= STEP_ABSENT["abs_luma"] and step.detail_ratio >= STEP_ABSENT["detail_min"]
            and abs(step.std_ratio - 1.0) <= STEP_ABSENT["std_tol"]):  # fmt: skip
        return "absent"
    return "between"


def meets_join_thresholds(step: JoinStep, fixture: str) -> tuple[bool, list[str]]:
    """Whether the join meets the H1 continuity thresholds, and which measures miss them."""
    t = JOIN_THRESHOLDS
    misses = []
    if abs(step.d_luma) > t["abs_luma"]:
        misses.append("luma")
    if abs(step.std_ratio - 1.0) > t["std_tol"]:
        misses.append("std")
    if fixture in t["detail_fixtures"] and step.detail_ratio < t["detail_min"]:
        misses.append("detail")
    return not misses, misses


EPOCH_FIXTURE = {"e0001": "table", "e0002": "portrait"}  # the protocol's scene order (protocol.FIXTURES)


def run_joins(run: Path) -> list[dict]:
    """Every join of a run directory (the chain runner's layout) with its step, class and threshold verdict."""
    published = sorted(p for p in (run / "roots" / "media" / "published").iterdir() if (p / "action.mp4").exists())
    rows = []
    for epoch, fixture in EPOCH_FIXTURE.items():
        segs = [p.name for p in published if p.name.startswith(epoch)]
        for k, name in enumerate(segs, start=1):
            head = run / "sidecar" / f"{name}.head.npy"
            if k == 1 or not head.exists():
                continue
            step = join_step(np.load(head))
            ok, misses = meets_join_thresholds(step, fixture)
            rows.append({"fixture": fixture, "join": f"{k - 1}-{k}", "job": name, **step.to_json(),
                         "class": step_class(step), "thresholds_met": ok, "misses": misses})  # fmt: skip
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--json", type=Path)
    ap.add_argument("runs", nargs="+", help="ARM=<run dir>")
    args = ap.parse_args(argv)
    out = {}
    print(f"{'arm':6s} {'fixture':8s} join  {'d luma':>7s} {'std':>6s} {'detail':>6s}  class    thresholds")
    for spec in args.runs:
        arm, run = spec.split("=", 1)
        out[arm] = run_joins(Path(run))
        for r in out[arm]:
            verdict = "met" if r["thresholds_met"] else "MISS " + ",".join(r["misses"])
            print(f"{arm:6s} {r['fixture']:8s} {r['join']}  {r['d_luma']:+7.2f} {r['std_ratio']:6.3f} "
                  f"{r['detail_ratio']:6.3f}  {r['class']:8s} {verdict}")  # fmt: skip
    if args.json:
        args.json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    sys.exit(main())
