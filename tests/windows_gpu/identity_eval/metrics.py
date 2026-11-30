"""Per-segment measures of the yardstick (pure functions over decoded frames; no GPU).

* **Identity** (:func:`score_segment`): frames sampled at ``fps`` (2 per second: every 12th frame at
  24 FPS), the largest YuNet face of each, kept only when it passes the frozen gate (detector score,
  face size, face box inside the frame); S is the median SFace cosine of the kept faces to the
  reference embedding. Fewer kept faces than ``min_frames`` leave the segment unmeasurable (S None).
* **Skin colour**: on the same aligned 112x112 crops, the pixels of three fixed skin patches (nose
  bridge and both upper cheeks, :data:`SKIN_PATCHES`) converted sRGB -> CIELAB (D65, colour-science);
  per frame the median L*, a*, b*; per segment the median over frames; C* = hypot(a*, b*).
* **Texture**: high-frequency energy of the aligned face, measured at one fixed scale: the crop is
  reduced (area) to :data:`TEXTURE_SIDE` square, so a face never contributes detail the frame did not
  hold at that scale (the size gate keeps faces at or above it), then the energy of
  ``gray - GaussianBlur(gray, sigma)`` inside the face interior over the squared mean gray (contrast,
  independent of a pure lightness change). The gain of segment k is its median over segment 1's.
* **Seams** (:func:`join_metrics`): slice E's join metric: mean absolute BT.709 luma step from a segment's
  last frame to the next one's first, against the ordinary neighbouring-frame steps of the ``window``
  frames on each side (median / p90 / max).
"""

from __future__ import annotations

import warnings
from dataclasses import asdict, dataclass, field
from typing import Any

import cv2
import numpy as np

from identity_eval.faces import ALIGNED, Face, FaceModels, cosine

with warnings.catch_warnings():
    warnings.simplefilter("ignore")  # colour-science warns that matplotlib is absent
    import colour

# Skin patches in SFace's aligned 112x112 crop (x0, y0, x1, y1): the nose bridge and both upper
# cheeks, below glasses and above a beard or a mouth (checked on both fixtures' aligned crops).
SKIN_PATCHES: tuple[tuple[int, int, int, int], ...] = ((50, 58, 62, 72), (26, 64, 40, 78), (72, 64, 86, 78))
TEXTURE_SIDE = 48
TEXTURE_SIGMA = 1.0
# The face interior of the aligned crop for texture (x0, y0, x1, y1 in 112 coordinates): brows to chin,
# cheek to cheek, without the background corners the similarity warp brings in.
TEXTURE_INTERIOR = (22, 30, 90, 104)


@dataclass(frozen=True)
class Gate:
    min_score: float
    min_face_px: float
    inside_frame: bool
    min_frames: int

    def passes(self, face: Face, width: int, height: int) -> tuple[bool, str]:
        if face.score < self.min_score:
            return False, "score"
        if face.size < self.min_face_px:
            return False, "size"
        if self.inside_frame and (face.x < 0 or face.y < 0 or face.x + face.w > width or face.y + face.h > height):
            return False, "edge"
        return True, "ok"


@dataclass
class FrameSample:
    index: int
    faces: int
    kept: bool
    reason: str  # ok | none | score | size | edge
    score: float | None = None
    size: float | None = None
    box: tuple[float, float, float, float] | None = None
    landmarks: tuple[float, ...] | None = None  # YuNet's 5 points (x, y) x 5, image coordinates
    cos: dict[str, float] = field(default_factory=dict)
    lab: tuple[float, float, float] | None = None
    texture: float | None = None


@dataclass
class SegmentScore:
    frames: int
    sampled: int
    kept: int
    reasons: dict[str, int]
    s: dict[str, float | None]  # reference name -> median cosine of kept faces (None: unmeasurable)
    lightness: float | None
    a: float | None
    b: float | None
    chroma: float | None
    texture: float | None
    samples: list[FrameSample]

    def summary(self) -> dict[str, Any]:
        out = asdict(self)
        out.pop("samples")
        return out


def sample_indices(frames: int, fps: float, sample_fps: float) -> list[int]:
    step = max(1, int(round(fps / sample_fps)))
    return list(range(0, frames, step))


def skin_lab(aligned_rgb: np.ndarray) -> tuple[float, float, float]:
    """Median CIELAB (L*, a*, b*) of the skin patches of an aligned crop (sRGB, D65)."""
    pixels = np.concatenate([aligned_rgb[y0:y1, x0:x1].reshape(-1, 3) for x0, y0, x1, y1 in SKIN_PATCHES])
    lab = colour.XYZ_to_Lab(colour.sRGB_to_XYZ(pixels.astype(np.float64) / 255.0))
    return tuple(float(v) for v in np.median(lab, axis=0))  # type: ignore[return-value]


def texture_energy(aligned_rgb: np.ndarray) -> float:
    gray = cv2.cvtColor(np.ascontiguousarray(aligned_rgb), cv2.COLOR_RGB2GRAY).astype(np.float64)
    small = cv2.resize(gray, (TEXTURE_SIDE, TEXTURE_SIDE), interpolation=cv2.INTER_AREA)
    high = small - cv2.GaussianBlur(small, (0, 0), TEXTURE_SIGMA)
    s = TEXTURE_SIDE / ALIGNED
    x0, y0, x1, y1 = (int(round(v * s)) for v in TEXTURE_INTERIOR)
    region, base = high[y0:y1, x0:x1], small[y0:y1, x0:x1]
    return float(np.mean(region**2) / max(float(np.mean(base)) ** 2, 1e-9))


def score_frames(
    models: FaceModels,
    frames: np.ndarray,
    indices: list[int],
    references: dict[str, np.ndarray],
    gate: Gate,
) -> list[FrameSample]:
    out = []
    height, width = frames.shape[1:3]
    for i in indices:
        rgb = frames[i]
        faces = models.detect(rgb)
        if not faces:
            out.append(FrameSample(i, 0, False, "none"))
            continue
        face = faces[0]
        kept, reason = gate.passes(face, width, height)
        sample = FrameSample(i, len(faces), kept, reason, face.score, face.size, box=(face.x, face.y, face.w, face.h),
                             landmarks=tuple(float(v) for v in face.landmarks.reshape(-1)))  # fmt: skip
        # Measured for every detected face (rejected ones too, for the record); only kept ones count.
        aligned = models.align(rgb, face)
        emb = models.embed(aligned)
        sample.cos = {name: cosine(emb, ref) for name, ref in references.items()}
        sample.lab = skin_lab(aligned)
        sample.texture = texture_energy(aligned)
        out.append(sample)
    return out


def regate(samples: list[FrameSample], gate: Gate, width: int, height: int) -> list[FrameSample]:
    """The same samples judged by another gate (calibration); faces were measured either way."""
    out = []
    for s in samples:
        if s.box is None:
            out.append(s)
            continue
        x, y, w, h = s.box
        kept, reason = gate.passes(Face(x, y, w, h, s.score or 0.0, np.zeros(15, np.float32)), width, height)
        out.append(FrameSample(s.index, s.faces, kept, reason, s.score, s.size, s.box, s.landmarks, s.cos, s.lab, s.texture))
    return out


def _median(values: list[float]) -> float | None:
    return float(np.median(values)) if values else None


def summarize(samples: list[FrameSample], frames: int, gate: Gate, references: list[str]) -> SegmentScore:
    kept = [s for s in samples if s.kept]
    reasons: dict[str, int] = {}
    for s in samples:
        reasons[s.reason] = reasons.get(s.reason, 0) + 1
    measurable = len(kept) >= gate.min_frames
    s_scores = {name: (_median([k.cos[name] for k in kept]) if measurable else None) for name in references}
    if measurable:
        lab = np.median(np.array([k.lab for k in kept]), axis=0)
        lightness, a, b = (float(v) for v in lab)
        chroma = float(np.hypot(a, b))
        texture = _median([k.texture for k in kept if k.texture is not None])
    else:
        lightness = a = b = chroma = texture = None
    return SegmentScore(frames, len(samples), len(kept), reasons, s_scores, lightness, a, b, chroma, texture, samples)


def score_segment(
    models: FaceModels,
    frames: np.ndarray,
    references: dict[str, np.ndarray],
    gate: Gate,
    *,
    fps: float = 24.0,
    sample_fps: float = 2.0,
) -> SegmentScore:
    indices = sample_indices(frames.shape[0], fps, sample_fps)
    samples = score_frames(models, frames, indices, references, gate)
    return summarize(samples, int(frames.shape[0]), gate, list(references))


def reference_embedding(models: FaceModels, rgb: np.ndarray) -> np.ndarray:
    """The SFace embedding of the largest face of a reference image (no gate: the reference is chosen)."""
    faces = models.detect(rgb)
    if not faces:
        raise ValueError("no face in the reference image")
    return models.embed(models.align(rgb, faces[0]))


# --- seams (slice E's join metric) --------------------------------------------------------------


def luma(frame: np.ndarray) -> np.ndarray:
    f = frame.astype(np.float64)
    return 0.2126 * f[..., 0] + 0.7152 * f[..., 1] + 0.0722 * f[..., 2]


def step(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.abs(luma(a) - luma(b))))


def join_metrics(left: np.ndarray, right: np.ndarray, window: int = 36) -> dict[str, float]:
    """The join step against the ordinary steps of ``window`` frames each side (slice E)."""
    within = [step(left[-window + i], left[-window + i + 1]) for i in range(window - 1)]
    within += [step(right[i], right[i + 1]) for i in range(window - 1)]
    join = step(left[-1], right[0])
    median = float(np.median(within))
    return {
        "join_step_luma": join,
        "within_step_median": median,
        "within_step_p90": float(np.percentile(within, 90)),
        "within_step_max": float(np.max(within)),
        "join_over_median": join / median if median > 0 else float("inf"),
    }
