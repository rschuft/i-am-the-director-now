"""Where the starting image is cropped (the Owner's request of 2026-11-24): around its faces, or as dragged.

"When using a starting image with a face, and the size requires cropping, the face can get cut off. It might be good
to scale/crop with the subject bounding box in mind." The upload is still scaled to COVER the scene's ``width x
height`` (upstream's ``resize_and_center_crop`` scale: no padding, no bars, it is the scene's first frame) and cut to
exactly that size; only the place of the cut changes. After the cover scale the image overflows the canvas along at
most one axis, the *free axis* (``y`` for an image taller than the scene's shape, ``x`` for a wider one, none for the
same shape); the window slides along it, in whole pixels of the scaled image (:attr:`Framing.offset`).

* **faces** - the YuNet faces the Cast's detector finds (``cast/faces.py``; CPU) each need their box plus
  :data:`HEADROOM` of the face height above it (hair), :data:`CHIN` below and :data:`SIDE` of the face width either
  side. The window is centred on the span of every face; when they do not all fit, the largest face wins and the
  next largest ones are kept while they still fit with it. A face too large for the window with its margins is kept
  by its box alone (centred on its box when even that does not fit).
* **center** - no free axis, no face found, or no detector installed: upstream's centred cut, ``(new - target) // 2``,
  exactly as before U4 (the same bytes).
* **user** - the window the user dragged in the starting-image panel (:func:`user_framing`), in the oriented
  image's pixels: it must have the scene's shape (its size within :data:`TOLERANCE_PX` of the window's) and lie inside
  the image (at most :data:`TOLERANCE_PX` outside, which is clamped); anything else is refused.

Pure values and arithmetic (no PIL, no OpenCV); ``media/anchors.py`` applies a framing.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from i_am_the_director_now.domain.user_error import UserError

HEADROOM = 0.5  # of a face's height above YuNet's box (brow to chin): the hair (cast/geometry.py uses the same)
CHIN = 0.3  # below the box: the chin and the neck
SIDE = 0.25  # of the face width either side: the ears
TOLERANCE_PX = 2.0  # oriented-image pixels a dragged window may be off (the page's rounding)
REASON_FACES, REASON_CENTER, REASON_USER = "faces", "center", "user"
REASONS = (REASON_FACES, REASON_CENTER, REASON_USER)


class FramingRejected(UserError, ValueError):
    """A dragged window that cannot be used (nothing is cropped)."""


def cover(src_w: int, src_h: int, width: int, height: int) -> tuple[float, int, int]:
    """Upstream's cover scale and the scaled image's size (``ceil``), as ``anchors.normalize_upload`` uses it."""
    scale = max(height / src_h, width / src_w)
    return scale, math.ceil(src_w * scale), math.ceil(src_h * scale)


@dataclass(frozen=True)
class Framing:
    """One crop window of a ``src_w x src_h`` (oriented) image for a ``width x height`` scene."""

    src_w: int
    src_h: int
    width: int
    height: int
    offset: int  # along the free axis, in pixels of the cover-scaled image (0 without one)
    reason: str  # faces | center | user
    faces: int = 0  # faces found (faces / center)
    kept: int = 0  # of them inside the window with their margins (faces)
    note: str | None = None  # why the centred cut was used, when it says something

    @property
    def scale(self) -> float:
        return cover(self.src_w, self.src_h, self.width, self.height)[0]

    @property
    def axis(self) -> str | None:
        _, new_w, new_h = cover(self.src_w, self.src_h, self.width, self.height)
        over_x, over_y = new_w - self.width, new_h - self.height  # one is 0 (or 1: the ceil of a float product)
        return "y" if over_y > over_x else "x" if over_x > 0 else "y" if over_y > 0 else None

    @property
    def limit(self) -> int:
        """The largest offset (the scaled image's overflow along the free axis)."""
        _, new_w, new_h = cover(self.src_w, self.src_h, self.width, self.height)
        return new_h - self.height if self.axis == "y" else new_w - self.width if self.axis == "x" else 0

    @property
    def centred(self) -> bool:
        return self.offset == self.limit // 2

    def crop_box(self) -> tuple[int, int, int, int]:
        """The cut in the cover-scaled image: (left, top, right, bottom)."""
        left, top = (self.offset, 0) if self.axis == "x" else (0, self.offset)
        if self.axis is None:
            left = top = 0
        _, new_w, new_h = cover(self.src_w, self.src_h, self.width, self.height)
        if self.axis == "y":
            left = (new_w - self.width) // 2  # 0, or the ceil's spare pixel as upstream cuts it
        if self.axis == "x":
            top = (new_h - self.height) // 2
        return left, top, left + self.width, top + self.height

    def box(self) -> dict[str, float]:
        """The window in the oriented image's pixels (what the page draws and sends back)."""
        left, top, right, bottom = self.crop_box()
        s = self.scale
        return {"x": round(left / s, 2), "y": round(top / s, 2), "w": round((right - left) / s, 2),
                "h": round((bottom - top) / s, 2)}  # fmt: skip

    def record(self) -> dict[str, Any]:
        """What the scene keeps (``sessions.framing_json``) and the page is told."""
        out: dict[str, Any] = {"reason": self.reason, "box": self.box(), "axis": self.axis, "offset": self.offset,
                               "image": [self.src_w, self.src_h], "size": [self.width, self.height]}  # fmt: skip
        if self.reason != REASON_USER:
            out["faces"] = self.faces
        if self.reason == REASON_FACES:
            out["kept"] = self.kept
        if self.note:
            out["note"] = self.note
        return out


def centre_framing(src_w: int, src_h: int, width: int, height: int, *, faces: int = 0,
                   note: str | None = None) -> Framing:  # fmt: skip
    """Upstream's centred cut (the cut of every upload before U4)."""
    probe = Framing(src_w, src_h, width, height, 0, REASON_CENTER)
    return Framing(src_w, src_h, width, height, probe.limit // 2, REASON_CENTER, faces, 0, note)


def _span(face: Sequence[float], axis: str, scale: float) -> tuple[float, float, float, float]:
    """A face's needed span along ``axis`` in scaled pixels: (with margins lo, hi, box alone lo, hi)."""
    x, y, w, h = (float(v) for v in face[:4])
    if axis == "y":
        return (y - HEADROOM * h) * scale, (y + h + CHIN * h) * scale, y * scale, (y + h) * scale
    return (x - SIDE * w) * scale, (x + w + SIDE * w) * scale, x * scale, (x + w) * scale


def face_framing(src_w: int, src_h: int, width: int, height: int, faces: Sequence[Sequence[float]]) -> Framing:
    """The window around ``faces`` (``(x, y, w, h)`` boxes in the oriented image's pixels), else the centred cut."""
    base = centre_framing(src_w, src_h, width, height, faces=len(faces))
    axis = base.axis
    if axis is None:
        return centre_framing(src_w, src_h, width, height, faces=len(faces), note="the image has the scene's shape")
    if not faces:
        return base
    scale, limit = base.scale, base.limit
    length = height if axis == "y" else width
    ordered = sorted(faces, key=lambda f: float(f[2]) * float(f[3]), reverse=True)  # the largest first
    spans = [_span(f, axis, scale) for f in ordered]
    lo, hi = spans[0][0], spans[0][1]
    kept = 1
    if hi - lo > length:  # the largest face with its margins is too large: its box alone
        lo, hi = spans[0][2], spans[0][3]
        kept = 1 if hi - lo <= length else 0
    else:
        for s_lo, s_hi, _, _ in spans[1:]:
            if max(hi, s_hi) - min(lo, s_lo) <= length:
                lo, hi = min(lo, s_lo), max(hi, s_hi)
                kept += 1
    offset = min(limit, max(0, round((lo + hi) / 2 - length / 2)))
    return Framing(src_w, src_h, width, height, offset, REASON_FACES, len(faces), kept)


def user_framing(src_w: int, src_h: int, width: int, height: int, box: Mapping[str, Any]) -> Framing:
    """The dragged window ``box`` (``x, y, w, h`` in the oriented image's pixels), checked (:class:`FramingRejected`)."""
    try:
        x, y, w, h = (float(box[k]) for k in ("x", "y", "w", "h"))
    except (KeyError, TypeError, ValueError):
        raise FramingRejected("the frame must be {x, y, w, h} in the image's pixels") from None
    if not all(math.isfinite(v) for v in (x, y, w, h)):
        raise FramingRejected("the frame must be {x, y, w, h} in the image's pixels")
    probe = centre_framing(src_w, src_h, width, height)
    expected = probe.box()
    if abs(w - expected["w"]) > TOLERANCE_PX or abs(h - expected["h"]) > TOLERANCE_PX:
        raise FramingRejected(f"the frame must keep the scene's {width}x{height} shape: "
                              f"{expected['w']:.0f}x{expected['h']:.0f} pixels of this image, not {w:.0f}x{h:.0f}")
    t = TOLERANCE_PX
    if x < -t or y < -t or x + w > src_w + t or y + h > src_h + t:
        raise FramingRejected("the frame must lie inside the image")
    position = y if probe.axis == "y" else x if probe.axis == "x" else 0.0
    offset = min(probe.limit, max(0, round(position * probe.scale)))
    return Framing(src_w, src_h, width, height, offset, REASON_USER)
