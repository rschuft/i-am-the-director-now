"""Pass/fail of one chain against the frozen thresholds (pure; no models, no files)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any


def identity_verdict(scores: Sequence[float | None], t: float, cfg: Mapping[str, Any]) -> dict[str, Any]:
    """S_k >= T for every measurable segment, the last measurable S no more than ``max_drop`` below the
    first, and at least ``min_measurable_segments`` measurable segments (None = unmeasurable)."""
    measurable = [(k, s) for k, s in enumerate(scores, start=1) if s is not None]
    below = [k for k, s in measurable if s < t]
    enough = len(measurable) >= int(cfg["min_measurable_segments"])
    drop = None
    if measurable:
        (k1, s1), (kn, sn) = measurable[0], measurable[-1]
        drop = {"first": k1, "last": kn, "S_first": s1, "S_last": sn, "drop": s1 - sn}
    drop_ok = drop is not None and drop["drop"] <= float(cfg["max_drop"]) + 1e-12
    return {
        "passed": bool(enough and not below and drop_ok),
        "measurable": len(measurable),
        "enough_measurable": enough,
        "below_T": below,
        "drop": drop,
        "drop_ok": drop_ok,
        "T": t,
    }


def ageing_verdict(first: Mapping[str, Any], last: Mapping[str, Any], cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Segment 1 -> last: |L* shift| <= max, |C* shift| <= max, texture gain within [lo, hi]."""
    needed = ("L", "C", "texture")
    if any(first.get(k) is None or last.get(k) is None for k in needed):
        return {"status": "unmeasurable", "passed": False}
    lightness = float(last["L"]) - float(first["L"])
    chroma = float(last["C"]) - float(first["C"])
    gain = float(last["texture"]) / float(first["texture"]) if first["texture"] else float("inf")
    lo, hi = cfg["texture_gain"]
    checks = {
        "lightness": abs(lightness) <= float(cfg["max_abs_lightness_shift"]),
        "chroma": abs(chroma) <= float(cfg["max_abs_chroma_shift"]),
        "texture": float(lo) <= gain <= float(hi),
    }
    passed = all(checks.values())
    return {"status": "pass" if passed else "fail", "passed": passed, "lightness_shift": lightness,
            "chroma_shift": chroma, "texture_gain": gain, "checks": checks}  # fmt: skip


def seam_verdict(joins: Sequence[Mapping[str, Any]], segment_frames: Sequence[int], cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Every join below the largest ordinary step around it AND (<= ratio x median OR below p90);
    every segment exactly ``frames_per_segment`` frames."""
    rows = []
    for j in joins:
        below_max = j["join_step_luma"] < j["within_step_max"]
        small = j["join_step_luma"] <= float(cfg["max_ratio_to_median"]) * j["within_step_median"] or j["join_step_luma"] < j["within_step_p90"]
        rows.append({"below_max": below_max, "ratio_or_p90": small, "passed": below_max and small})
    frames_ok = all(int(n) == int(cfg["frames_per_segment"]) for n in segment_frames)
    return {"passed": frames_ok and all(r["passed"] for r in rows), "frames_ok": frames_ok, "joins": rows}


def cost_verdict(segment_s: float, baseline_s: float, guard_tripped: bool, cfg: Mapping[str, Any]) -> dict[str, Any]:
    ratio = segment_s / baseline_s
    return {"passed": ratio <= float(cfg["max_time_ratio"]) and not guard_tripped, "ratio": ratio, "guard_tripped": guard_tripped}
