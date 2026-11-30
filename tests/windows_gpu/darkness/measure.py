"""DK per-frame measures (pure functions over uint8 RGB frames; no GPU).

* **Frame tone**: per frame the mean CIELAB L*, a*, b* over every pixel (sRGB -> XYZ -> Lab, D65, the same formulas
  as colour-science; :func:`lab` is checked against ``colour`` by ``analyze.py --selfcheck``).
* **Face tone**: per frame the largest YuNet face, kept only when it passes the frozen I1 gate
  (``dev/identity_eval/thresholds.json``: detector score, size, inside the frame); its L*, a*, b* are the I1
  yardstick's own skin measure (``identity_eval.metrics.skin_lab``: median over three skin patches of SFace's aligned
  crop).
* **Identity**: SFace cosine of each kept face to the clip's frame-0 face (and, for the table fixture, to the tracked
  fixture image), read at the yardstick's 2 samples a second; S = the median over the kept samples.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from identity_eval.faces import FaceModels
from identity_eval.metrics import Gate, skin_lab

_M = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]])
_WHITE = np.array([0.95047, 1.0, 1.08883])
_C = np.arange(256) / 255.0
_LINEAR = np.where(_C <= 0.04045, _C / 12.92, ((_C + 0.055) / 1.055) ** 2.4)


def _f(t: np.ndarray) -> np.ndarray:
    d = 6.0 / 29.0
    return np.where(t > d**3, np.cbrt(t), t / (3 * d * d) + 4.0 / 29.0)


def lab(rgb: np.ndarray) -> np.ndarray:
    """CIELAB (..., 3) of uint8 sRGB pixels (..., 3)."""
    linear = _LINEAR[rgb.astype(np.intp)]
    xyz = linear @ _M.T / _WHITE
    fx, fy, fz = _f(xyz[..., 0]), _f(xyz[..., 1]), _f(xyz[..., 2])
    return np.stack([116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)], axis=-1)


def frame_tone(frames: np.ndarray) -> np.ndarray:
    """(n, 3): the mean L*, a*, b* of each frame."""
    return np.array([lab(f.reshape(-1, 3)).mean(axis=0) for f in frames])


@dataclass
class FaceRow:
    index: int
    kept: bool
    reason: str
    L: float | None = None
    a: float | None = None
    b: float | None = None
    cos0: float | None = None  # SFace cosine to the clip's frame-0 face
    cos_ref: float | None = None  # SFace cosine to the fixture image (table only)
    size: float | None = None


def face_rows(models: FaceModels, frames: np.ndarray, gate: Gate, *, ref: np.ndarray | None = None,
              cos_every: int = 12) -> list[FaceRow]:  # fmt: skip
    """Every frame's gated face tone; identity cosines on every ``cos_every``-th frame (and frame 0)."""
    height, width = frames.shape[1:3]
    rows: list[FaceRow] = []
    emb0 = None
    for i, rgb in enumerate(frames):
        faces = models.detect(rgb)
        if not faces:
            rows.append(FaceRow(i, False, "none"))
            continue
        face = faces[0]
        kept, reason = gate.passes(face, width, height)
        row = FaceRow(i, kept, reason, size=face.size)
        if kept:
            aligned = models.align(rgb, face)
            row.L, row.a, row.b = skin_lab(aligned)
            if i == 0 or i % cos_every == 0:
                emb = models.embed(aligned)
                if i == 0:
                    emb0 = emb
                row.cos0 = None if emb0 is None else float(np.dot(emb, emb0))
                row.cos_ref = None if ref is None else float(np.dot(emb, ref))
        rows.append(row)
    return rows


def face_curve(rows: list[FaceRow]) -> np.ndarray:
    """(n,) face L* per frame, NaN where no face was kept."""
    return np.array([r.L if r.kept and r.L is not None else np.nan for r in rows], dtype=np.float64)
