"""Where a photo goes when it is FIT into the scene, not cut to fill it (post-S13 S1, the Owner's request of 2026-11-24).

"It might be good to allow 'fill' vs 'fit' approaches as options. Then a vertical photo could be used without zooming,
but the image edit model would need to engage to fill in the blanks." Fill is the U4 cut (``media/framing.py``): the
photo scaled to COVER the scene's ``width x height`` and cut. Fit scales the whole photo to fit INSIDE it (the largest
scale at which neither side exceeds the scene's), so nothing of the photo is lost; the photo then leaves empty
*margins* along one axis, the *free axis* (``x``: left and right for a photo taller than the scene's shape; ``y``: top
and bottom for a wider one; none when the shapes match: an exact fit needs no margins and no model).

**Placement: centred** (:data:`PLACEMENT`). The photo sits in the middle of the free axis, so the margins are equal
(within one pixel). Face-aware placement along the free axis was considered and not chosen: in a fit the photo's faces
are all inside the frame whatever the placement, and equal margins give the image model the same amount of scene to
continue on both sides.

The photo's box in the scene (:class:`FitBox`) is where its ORIGINAL pixels stay in the first frame, exactly
(``imagegen/start_compose.py`` composites them back over the image model's output). The image model itself works on a
larger canvas of the scene's shape (``imagegen/still.edit_size``, about one megapixel): :meth:`FitBox.scaled` is the
same box on that canvas.

Pure arithmetic (no PIL).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

PLACEMENT = "centred"
SIDES = {"x": "left and right", "y": "top and bottom"}


@dataclass(frozen=True)
class FitBox:
    """A ``src_w x src_h`` photo fitted into a ``width x height`` scene: its box ``x, y, w, h`` (scene pixels)."""

    src_w: int
    src_h: int
    width: int
    height: int
    x: int
    y: int
    w: int
    h: int

    @property
    def axis(self) -> str | None:
        """The free axis: ``x`` (margins left and right), ``y`` (top and bottom), None (an exact fit)."""
        return "x" if self.w < self.width else "y" if self.h < self.height else None

    @property
    def exact(self) -> bool:
        return self.axis is None

    @property
    def sides(self) -> str | None:
        """The margins in words ("left and right"), None for an exact fit."""
        return None if self.axis is None else SIDES[self.axis]

    @property
    def margins(self) -> tuple[int, int]:
        """The two margins along the free axis, in scene pixels (before, after); (0, 0) for an exact fit."""
        if self.axis == "x":
            return self.x, self.width - self.x - self.w
        if self.axis == "y":
            return self.y, self.height - self.y - self.h
        return 0, 0

    def box(self) -> tuple[int, int, int, int]:
        """(left, top, right, bottom) in scene pixels."""
        return self.x, self.y, self.x + self.w, self.y + self.h

    def scaled(self, width: int, height: int) -> tuple[int, int, int, int]:
        """The same box on a ``width x height`` canvas of (about) the scene's shape: (left, top, right, bottom); the
        photo spans the canvas exactly along the other axis."""
        sx, sy = width / self.width, height / self.height
        left, top = round(self.x * sx), round(self.y * sy)
        right, bottom = round((self.x + self.w) * sx), round((self.y + self.h) * sy)
        if self.axis != "x":
            left, right = 0, width
        if self.axis != "y":
            top, bottom = 0, height
        return left, top, right, bottom

    def record(self) -> dict[str, Any]:
        """What the scene records (``sessions.framing_json`` of a Fit start, ``box``: the original pixels)."""
        return {"image": [self.src_w, self.src_h], "size": [self.width, self.height],
                "box": {"x": self.x, "y": self.y, "w": self.w, "h": self.h}, "axis": self.axis,
                "margins": list(self.margins), "placement": PLACEMENT}  # fmt: skip


def fit_box(src_w: int, src_h: int, width: int, height: int) -> FitBox:
    """The photo scaled to fit inside the scene (the limiting side exactly the scene's), centred (see the module)."""
    if min(src_w, src_h, width, height) <= 0:
        raise ValueError("sizes must be positive")
    if width * src_h <= height * src_w:  # as wide as the scene or wider (in shape): the width limits
        w, h = width, min(height, max(1, round(src_h * width / src_w)))
    else:  # taller: the height limits
        w, h = min(width, max(1, round(src_w * height / src_h))), height
    return FitBox(src_w, src_h, width, height, (width - w) // 2, (height - h) // 2, w, h)
