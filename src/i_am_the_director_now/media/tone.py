"""Hold opening look (post-S13 T1): a scene's anchor look as global CIELAB statistics, and the bounded hold.

Chained segments drift darker, flatter and greyer step by step (docs/build-provenance.md "Hold opening look
(post-S13 T1)"). The tone hold pins each new segment's global tone and colour to the scene's ANCHOR LOOK, so
the drift no longer accumulates:

* **The anchor look** is the statistics of one still: the scene's normalized upload (the seeded opening's
  literal first frame: the look the scene opened with), or, after a direction that requested a lighting or
  colour change, the last frame of the segment that carried it out (its committed anchor, from which the
  requested look goes on). Only the statistics are recorded (``recipe_json``), never pixels.
* **The statistics** (:class:`ToneStats`) are taken on the frame reduced by averaging ``MEASURE_BLOCK`` x
  ``MEASURE_BLOCK`` pixel blocks, in CIELAB (D65, sRGB): the 5/50/95 % quantiles of L* (shadows, mid-tones,
  highlights), the means and standard deviations of L*, a*, b*. Global and low-frequency: detail does not
  enter them.
* **The hold** (:func:`hold_params`, applied per pixel by the worker, :func:`apply_lab` the reference) is one
  global map per frame: on L* a monotone piecewise-linear tone curve through the segment tail's quantiles to
  the anchor's (slope 1 beyond the outer knots), on a* and b* an affine map ``pivot + scale * (x - pivot) +
  shift`` (tail mean to anchor mean, tail deviation to anchor deviation). Per segment no L* knot moves by more
  than :data:`MAX_SHIFT_L`, the curve's slope stays within ``1 / MAX_SLOPE .. MAX_SLOPE``, the a*/b* means move
  by at most :data:`MAX_SHIFT_AB` and their deviations change by at most :data:`MAX_SCALE_AB`: a legitimate
  change (a camera move that reveals a darker area) is never flattened by more than one bounded step.
* **Within a segment** the map is weighted by ``w(t)``, a smoothstep from 0 at the segment's first published
  frame to 1 at its last (:func:`weights`): the first frame is untouched, so it continues the previous
  segment's held tail, which the render saw as its motion prefix (the join adds no step); the last frame - the
  next segment's anchor and the end of its prefix - is fully held, so the next render starts from the anchor
  look and the drift does not accumulate.

This module is numpy only (the server measures stills, the worker measures its frames reduced on the GPU and
computes the map here); the per-pixel application on the GPU lives with the torch code
(``inference/ltx_adapter.py``) and follows :func:`apply_lab`. The constants are recipe values
(``recipe.TONE_HOLD_*``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from i_am_the_director_now.inference import recipe

MEASURE_BLOCK = recipe.TONE_HOLD_MEASURE_BLOCK
QUANTILES = recipe.TONE_HOLD_QUANTILES
TAIL_FRAMES = recipe.TONE_HOLD_TAIL_FRAMES
MAX_SHIFT_L = recipe.TONE_HOLD_MAX_SHIFT_L
MAX_SLOPE = recipe.TONE_HOLD_MAX_SLOPE
MAX_SHIFT_AB = recipe.TONE_HOLD_MAX_SHIFT_AB
MAX_SCALE_AB = recipe.TONE_HOLD_MAX_SCALE_AB
_MIN_STD = 0.5  # a deviation below this (a flat channel, e.g. a* of a black-and-white still) counts as this
_MIN_SPAN = 1e-3  # two L* knots closer than this are one knot (slope 1 between them)

# sRGB (D65) -> CIE XYZ, and the D65 white point (CIE 1931 2 degrees), as IEC 61966-2-1 / CIE 15 give them.
RGB_TO_XYZ = np.array(
    [[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]],
    dtype=np.float64,
)
XYZ_TO_RGB = np.linalg.inv(RGB_TO_XYZ)
WHITE = np.array([0.95047, 1.0, 1.08883], dtype=np.float64)
LAB_EPS = 216.0 / 24389.0
LAB_KAPPA = 24389.0 / 27.0


@dataclass(frozen=True)
class ToneStats:
    """Global CIELAB statistics of one frame or still (see the module docstring)."""

    L: float
    a: float
    b: float
    sL: float
    sa: float
    sb: float
    L05: float
    L50: float
    L95: float

    KEYS = ("L", "a", "b", "sL", "sa", "sb", "L05", "L50", "L95")

    def __post_init__(self) -> None:
        for key in self.KEYS:
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"tone statistic {key} must be a finite number")
            object.__setattr__(self, key, float(value))
        if min(self.sL, self.sa, self.sb) < 0.0:
            raise ValueError("tone deviations must not be negative")
        if not self.L05 <= self.L50 <= self.L95:
            raise ValueError("L* quantiles must be ordered")

    @property
    def knots(self) -> tuple[float, float, float]:
        return (self.L05, self.L50, self.L95)

    @property
    def chroma(self) -> float:
        """The chroma of the mean colour (C* of mean a*, b*)."""
        return math.hypot(self.a, self.b)

    @property
    def hue(self) -> float:
        """The hue angle of the mean colour, degrees in [0, 360)."""
        return math.degrees(math.atan2(self.b, self.a)) % 360.0

    def to_json(self) -> dict[str, float]:
        return {key: round(getattr(self, key), 4) for key in self.KEYS}

    @classmethod
    def from_json(cls, data: Any) -> ToneStats:
        if not isinstance(data, dict) or set(data) != set(cls.KEYS):
            raise ValueError(f"tone statistics must have exactly {cls.KEYS}")
        return cls(**{key: data[key] for key in cls.KEYS})


@dataclass(frozen=True)
class HoldParams:
    """One segment's hold at full weight: the L* curve's knots (source -> target) and the a*/b* affine maps."""

    source: tuple[float, float, float]  # the tail's L* quantiles
    target: tuple[float, float, float]  # where the curve maps them (bounded)
    pivot: tuple[float, float]  # a*, b*: the tail's means
    shift: tuple[float, float]
    scale: tuple[float, float]
    bounded: tuple[str, ...]  # which limits were reached ("shift_L05", "slope_low", "scale_a", ...)

    def to_json(self) -> dict[str, Any]:
        def r(values: tuple[float, ...]) -> list[float]:
            return [round(v, 4) for v in values]

        return {"source": r(self.source), "target": r(self.target), "pivot": r(self.pivot), "shift": r(self.shift),
                "scale": r(self.scale), "bounded": list(self.bounded)}  # fmt: skip

    @property
    def identity(self) -> bool:
        return self.source == self.target and self.shift == (0.0, 0.0) and self.scale == (1.0, 1.0)

    def segments(self) -> tuple[tuple[float, float, float, float], ...]:
        """The L* curve as (x0, y0, slope) pieces: below the first knot, between the knots, above the last."""
        s, t = self.source, self.target
        slopes = []
        for i in range(2):
            span = s[i + 1] - s[i]
            slopes.append(1.0 if span < _MIN_SPAN else (t[i + 1] - t[i]) / span)
        return ((s[0], t[0], 1.0, -math.inf), (s[0], t[0], slopes[0], s[0]), (s[1], t[1], slopes[1], s[1]),
                (s[2], t[2], 1.0, s[2]))  # fmt: skip


def srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """CIELAB (D65) of sRGB values in [0, 1], shape ``(..., 3)``."""
    c = np.clip(np.asarray(rgb, dtype=np.float64), 0.0, 1.0)
    linear = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    xyz = (linear @ RGB_TO_XYZ.T) / WHITE
    f = np.where(xyz > LAB_EPS, np.cbrt(xyz), (LAB_KAPPA * xyz + 16.0) / 116.0)
    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack((L, a, b), axis=-1)


def lab_to_srgb(lab: np.ndarray) -> np.ndarray:
    """sRGB in [0, 1] (clipped) of CIELAB (D65) values ``(..., 3)``: the inverse of :func:`srgb_to_lab`."""
    lab = np.asarray(lab, dtype=np.float64)
    fy = (lab[..., 0] + 16.0) / 116.0
    f = np.stack((fy + lab[..., 1] / 500.0, fy, fy - lab[..., 2] / 200.0), axis=-1)
    xyz = np.where(f**3 > LAB_EPS, f**3, (116.0 * f - 16.0) / LAB_KAPPA) * WHITE
    linear = np.clip(xyz @ XYZ_TO_RGB.T, 0.0, 1.0)
    return np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1.0 / 2.4) - 0.055)


def block_mean(rgb: np.ndarray, block: int = MEASURE_BLOCK) -> np.ndarray:
    """``rgb`` (..., H, W, 3) averaged over ``block`` x ``block`` pixel blocks (H, W multiples of ``block``)."""
    arr = np.asarray(rgb, dtype=np.float64)
    h, w = arr.shape[-3], arr.shape[-2]
    if h % block or w % block:
        raise ValueError(f"a {w}x{h} frame does not divide into {block}x{block} blocks")
    shaped = arr.reshape(*arr.shape[:-3], h // block, block, w // block, block, 3)
    return shaped.mean(axis=(-4, -2))


def stats_of_reduced(reduced: np.ndarray) -> list[ToneStats]:
    """Statistics of block-reduced sRGB frames ``(N, h, w, 3)`` in [0, 1] (one per frame)."""
    lab = srgb_to_lab(reduced).reshape(reduced.shape[0], -1, 3)
    means, stds = lab.mean(axis=1), lab.std(axis=1)
    knots = np.quantile(lab[..., 0], QUANTILES, axis=1).T
    return [ToneStats(*m, *s, *q) for m, s, q in zip(means.tolist(), stds.tolist(), knots.tolist(), strict=True)]


def measure(rgb: np.ndarray) -> ToneStats:
    """Statistics of one sRGB frame ``(H, W, 3)``: uint8, or float in [0, 1]."""
    arr = np.asarray(rgb)
    if arr.ndim != 3 or arr.shape[-1] != 3:
        raise ValueError("a frame is (height, width, 3)")
    if arr.dtype == np.uint8:
        arr = arr.astype(np.float64) / 255.0
    return stats_of_reduced(block_mean(arr)[None])[0]


def measure_image(path: Path) -> ToneStats:
    """Statistics of a still (the normalized upload, or a committed anchor PNG)."""
    from PIL import Image

    with Image.open(path) as image:
        pixels = np.asarray(image.convert("RGB"), dtype=np.uint8)
    return measure(pixels)


def mean_stats(stats: list[ToneStats]) -> ToneStats:
    """The per-key mean of several frames' statistics (a segment's tail)."""
    if not stats:
        raise ValueError("no statistics to average")
    return ToneStats(*(float(np.mean([getattr(s, key) for s in stats])) for key in ToneStats.KEYS))


def _clamp(value: float, low: float, high: float) -> float:
    return min(max(value, low), high)


def hold_params(anchor: ToneStats, tail: ToneStats) -> HoldParams:
    """The bounded map that brings ``tail`` (a segment's last frames) toward ``anchor`` (module docstring)."""
    bounded: list[str] = []
    source = tail.knots
    target = []
    for name, s, a in zip(("L05", "L50", "L95"), source, anchor.knots, strict=True):
        t = s + _clamp(a - s, -MAX_SHIFT_L, MAX_SHIFT_L)
        if t != a:
            bounded.append(f"shift_{name}")
        target.append(t)
    # The slopes, from the mid-tone knot outward: a clamped slope moves the outer knot toward its own shift.
    for outer, side in ((0, "low"), (2, "high")):
        span = source[outer] - source[1]
        if abs(span) < _MIN_SPAN:
            target[outer] = target[1] + span
            continue
        slope = (target[outer] - target[1]) / span
        kept = _clamp(slope, 1.0 / MAX_SLOPE, MAX_SLOPE)
        if kept != slope:
            bounded.append(f"slope_{side}")
            target[outer] = target[1] + kept * span
    pivot, shift, scale = [], [], []
    for name, a_mean, t_mean, a_std, t_std in (("a", anchor.a, tail.a, anchor.sa, tail.sa),
                                               ("b", anchor.b, tail.b, anchor.sb, tail.sb)):  # fmt: skip
        want = a_mean - t_mean
        got = _clamp(want, -MAX_SHIFT_AB, MAX_SHIFT_AB)
        if got != want:
            bounded.append(f"shift_{name}")
        ratio = max(a_std, _MIN_STD) / max(t_std, _MIN_STD)
        k = _clamp(ratio, 1.0 / MAX_SCALE_AB, MAX_SCALE_AB)
        if k != ratio:
            bounded.append(f"scale_{name}")
        pivot.append(t_mean)
        shift.append(got)
        scale.append(k)
    return HoldParams(tuple(source), tuple(target), tuple(pivot), tuple(shift), tuple(scale), tuple(bounded))


def weights(frames: int) -> np.ndarray:
    """The hold's weight per published frame: smoothstep from 0 (first frame) to 1 (last frame)."""
    if frames < 2:
        return np.ones(max(frames, 0))
    u = np.arange(frames, dtype=np.float64) / (frames - 1)
    return u * u * (3.0 - 2.0 * u)


def curve(L: np.ndarray, params: HoldParams) -> np.ndarray:
    """The L* tone curve at full weight."""
    L = np.asarray(L, dtype=np.float64)
    out = np.empty_like(L)
    for x0, y0, slope, start in params.segments():
        mask = L >= start
        out = np.where(mask, y0 + slope * (L - x0), out)
    return out


def apply_lab(lab: np.ndarray, params: HoldParams, weight: float) -> np.ndarray:
    """The hold at ``weight`` on CIELAB values ``(..., 3)`` (the reference the GPU application follows)."""
    lab = np.asarray(lab, dtype=np.float64)
    out = lab.copy()
    out[..., 0] = lab[..., 0] + weight * (curve(lab[..., 0], params) - lab[..., 0])
    for c in (1, 2):
        pivot, shift, scale = params.pivot[c - 1], params.shift[c - 1], params.scale[c - 1]
        out[..., c] = lab[..., c] + weight * ((scale - 1.0) * (lab[..., c] - pivot) + shift)
    return out
