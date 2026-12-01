"""Subject boxes, crops and view kinds of cast photos: pure geometry, no I/O.

**Training geometry.** Every crop is one of two buckets the trainer takes (W and H divisible by 32):
``landscape`` 768x448 or ``portrait`` 448x768 (:data:`BUCKETS`). A subject box always has its bucket's exact
aspect ratio, so the crop is the box resized (never stretched); a box whose short side is under the bucket's
(448 px) is enlarged and the photo is flagged (:func:`crop_plan` ``upscaled``).

**Proposals from a face** (YuNet's face box: roughly brow to chin, ``fw`` x ``fh``):

* ``head`` (head and shoulders, the default): the region from ``0.5 fh`` above the face box to ``1.3 fh`` below
  it, ``1.5 fw`` either side of the face centre, then widened or heightened to the bucket aspect around that
  region's centre. The bucket follows the photo: portrait for a portrait photo, else landscape.
* ``body`` (full body, derived by adult body proportions; no person detector): ``0.6 fh`` above the face box to
  ``9 fh`` below its top, ``2 fw`` either side; always the portrait bucket (only that bucket is
  tried, so a photo too short for the body gives a portrait box on the face, never a landscape strip).

A box larger than the photo is shrunk (centre kept) to the largest bucket box that fits, then moved inside
the photo, and moved again to hold the face (with its head room) if the shrink left it out; a box that would take in
part of another face is shrunk around this one (:func:`propose`). **A crop always holds its face** (
:func:`hold_face`): a box shorter or narrower than the face needs is enlarged around the face first. ``fits`` says
whether the whole proposal region stayed inside. The subject is thus centred with a margin whenever the photo allows it.

**View kind** (a subject's views, ``SceneMaterial.views``): ``full`` for a body box whose region
fits the photo; else from the five landmarks: the nose's horizontal offset from the eyes' midpoint in units of
the eye distance (``yaw``), and the eye distance relative to the face width: ``profile`` when the eyes nearly
overlap (ratio under :data:`PROFILE_EYE_RATIO`) or the nose is far out (``|yaw| > 0.6``), ``three_quarter`` when
``|yaw| > 0.18``, else ``face``. Without a face: ``full`` for a body box, else ``face``. The user can change it.

**One source of truth** (:func:`view_of`): whether a crop is the ``full`` view is its framing, nothing else:
a full-body crop is always ``full`` (even where the photo cuts the body off: the user asked for the full body), and a
head-and-shoulders crop is always one of the :data:`ANGLES` (the user's or the detected one). Before C2e the view was
a second, independent choice, so "Full body" could be picked in one control and not in the other.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from i_am_the_director_now.domain.user_error import UserError

LANDSCAPE, PORTRAIT = "landscape", "portrait"
BUCKETS = {LANDSCAPE: (768, 448), PORTRAIT: (448, 768)}
ORIENTATIONS = (LANDSCAPE, PORTRAIT)
HEAD, BODY = "head", "body"
FRAMINGS = (HEAD, BODY)
FACE, THREE_QUARTER, PROFILE, FULL = "face", "three_quarter", "profile", "full"
VIEW_KINDS = (FACE, THREE_QUARTER, PROFILE, FULL)  # a subject's views, in order
ANGLES = (FACE, THREE_QUARTER, PROFILE)  # the views of a head-and-shoulders crop
VIEW_LABELS = {FACE: "Face close-up", THREE_QUARTER: "Three-quarter", PROFILE: "Profile", FULL: "Full body"}
MIN_BOX_SIDE = 64  # a box's short side in photo pixels
UPSCALE_SIDE = 448  # a crop from a region with a shorter short side is enlarged
PROFILE_EYE_RATIO = 0.28
_HEAD = (0.5, 1.3, 1.5)  # above the face box, below it, either side (in fh, fh, fw)
_BODY = (0.6, 9.0, 2.0)  # above the face box, below its top, either side
HOLD_FACE = (1.2, 1.7)  # the smallest box that holds a face: face width and height multiples
HOLD_FACE_CHIN = 0.2  # of the face height below the face box, within HOLD_FACE's height
BODY_IS_PORTRAIT = "a full-body crop is always 448x768 (portrait); choose Head & shoulders for a 768x448 crop"
FACE_TOO_LARGE = "the face is too large for a {size} crop of this photo: a crop always holds the whole face"


@dataclass(frozen=True)
class Face:
    """One detected face in photo pixels: YuNet's box, score and five landmarks."""

    x: float
    y: float
    w: float
    h: float
    score: float
    landmarks: tuple[tuple[float, float], ...] = ()  # right eye, left eye, nose tip, right/left mouth corner

    def to_json(self) -> dict[str, Any]:
        return {"x": round(self.x, 1), "y": round(self.y, 1), "w": round(self.w, 1), "h": round(self.h, 1),
                "score": self.score, "landmarks": [[round(a, 1), round(b, 1)] for a, b in self.landmarks]}  # fmt: skip

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> Face:
        return cls(float(data["x"]), float(data["y"]), float(data["w"]), float(data["h"]), float(data.get("score", 0)),
                   tuple((float(a), float(b)) for a, b in data.get("landmarks", ())))  # fmt: skip


@dataclass(frozen=True)
class Box:
    """A subject box in photo pixels (integers)."""

    x: int
    y: int
    w: int
    h: int

    def to_json(self) -> dict[str, int]:
        return {"x": self.x, "y": self.y, "w": self.w, "h": self.h}

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> Box:
        return cls(int(round(float(data["x"]))), int(round(float(data["y"]))), int(round(float(data["w"]))),
                   int(round(float(data["h"]))))  # fmt: skip


@dataclass(frozen=True)
class Proposal:
    box: Box
    orientation: str
    framing: str
    fits: bool  # the whole proposal region is inside the photo


def aspect(orientation: str) -> float:
    w, h = BUCKETS[orientation]
    return w / h


def photo_orientation(width: int, height: int) -> str:
    return PORTRAIT if height > width else LANDSCAPE


def _region(face: Face, framing: str) -> tuple[float, float, float, float]:
    """The proposal region (left, top, right, bottom) a framing needs around a face."""
    cx = face.x + face.w / 2
    if framing == HEAD:
        above, below, side = _HEAD
        return cx - side * face.w, face.y - above * face.h, cx + side * face.w, face.y + face.h + below * face.h
    above, below, side = _BODY
    return cx - side * face.w, face.y - above * face.h, cx + side * face.w, face.y + below * face.h


def fit_box(cx: float, cy: float, w: float, h: float, width: int, height: int, orientation: str) -> Box:
    """A box of the bucket aspect centred at (cx, cy) with at least ``w`` x ``h``, shrunk/moved inside the photo."""
    a = aspect(orientation)
    if w / max(h, 1e-6) > a:
        h = w / a
    else:
        w = h * a
    scale = min(1.0, width / w, height / h)
    w, h = w * scale, h * scale
    if min(w, h) < MIN_BOX_SIDE:  # at least the minimum, unless the photo itself is smaller
        k = MIN_BOX_SIDE / max(min(w, h), 1e-6)
        w, h = w * k, h * k
        s = min(1.0, width / w, height / h)
        w, h = w * s, h * s
    x = min(max(cx - w / 2, 0.0), width - w)
    y = min(max(cy - h / 2, 0.0), height - h)
    iw, ih = int(round(w)), int(round(h))
    ix, iy = int(round(x)), int(round(y))
    ix, iy = max(0, min(ix, width - iw)), max(0, min(iy, height - ih))
    return Box(ix, iy, min(iw, width), min(ih, height))


def _touches(box: Box, face: Face) -> bool:
    """Whether ``box`` takes in any part of ``face``'s box."""
    return box.x < face.x + face.w and face.x < box.x + box.w and box.y < face.y + face.h and face.y < box.y + box.h


def _holds_face(box: Box, face: Face) -> bool:
    return box.x <= face.x + 1 and box.y <= face.y + 1 and box.x + box.w >= face.x + face.w - 1 and \
        box.y + box.h >= face.y + face.h - 1


def _coverage(box: Box, region: tuple[float, float, float, float]) -> float:
    left, top, right, bottom = region
    w = max(0.0, min(right, box.x + box.w) - max(left, box.x))
    h = max(0.0, min(bottom, box.y + box.h) - max(top, box.y))
    return (w * h) / max((right - left) * (bottom - top), 1e-6)


def _candidate(face: Face, region: tuple[float, float, float, float], width: int, height: int, orientation: str,
               others: tuple[Face, ...]) -> tuple[Box, bool]:  # fmt: skip
    """The orientation's box for the region, shrunk around the face until it takes in no part of another face.

    Returns ``(box, alone)``: ``alone`` is False when even the tightest box holding the face keeps another one.
    """
    left, top, right, bottom = region
    cx, cy = (left + right) / 2, (top + bottom) / 2
    box = fit_box(cx, cy, right - left, bottom - top, width, height, orientation)
    if not any(_touches(box, o) for o in others):
        return box, True
    fx, fy = face.x + face.w / 2, face.y + face.h / 2
    lo, hi, best = 0.0, 1.0, None
    for _ in range(24):  # the largest shrink (towards the face centre) that leaves the others out
        s = (lo + hi) / 2
        mx, my = fx + (cx - fx) * s, fy + (cy - fy) * s
        trial = fit_box(mx, my, (right - left) * s, (bottom - top) * s, width, height, orientation)
        if not _holds_face(trial, face):
            lo = s
            continue
        if any(_touches(trial, o) for o in others):
            hi = s
        else:
            best, lo = trial, s
    return (best, True) if best is not None else (box, False)


def _keep_face(box: Box, face: Face, width: int, height: int) -> Box:
    """``box`` moved (not resized) so that it holds the face with its head room, when the photo allows."""
    want_top = face.y - _HEAD[0] * face.h  # the head room above the face box
    x, y = float(box.x), float(box.y)
    if x > face.x:
        x = face.x
    elif x + box.w < face.x + face.w:
        x = face.x + face.w - box.w
    if y > want_top:
        y = want_top
    elif y + box.h < face.y + face.h:
        y = face.y + face.h - box.h
    x = min(max(x, 0.0), width - box.w)
    y = min(max(y, 0.0), height - box.h)
    return Box(int(round(x)), int(round(y)), box.w, box.h)


def hold_face(box: Box, face: Face, width: int, height: int, orientation: str) -> Box:
    """``box`` grown (bucket aspect kept) and moved so that it holds ``face`` with its head room.

    A region larger than the photo (a full body from a close portrait) is shrunk to fit the photo, and a box
    from the other bucket can be shorter than the face: either could leave the face out. The crop always holds its
    subject's face: a box smaller than :data:`HOLD_FACE` times the face is enlarged around the face (up to the largest
    bucket box the photo allows), then moved to hold it. A face larger than any box of this bucket the photo allows
    cannot be held (:func:`holds_face` is False): the box is then the largest one, centred on the face, and the
    callers refuse it where the user chose the bucket (:data:`FACE_TOO_LARGE`) or take the other bucket.
    """
    need_w, need_h = HOLD_FACE[0] * face.w, HOLD_FACE[1] * face.h
    if box.w < need_w or box.h < need_h:
        cx = face.x + face.w / 2
        cy = face.y + face.h / 2 - (_HEAD[0] - HOLD_FACE_CHIN) * face.h / 2  # the head room above, a little chin below
        grown = fit_box(cx, cy, max(need_w, box.w), max(need_h, box.h), width, height, orientation)
        box = grown if grown.w * grown.h > box.w * box.h else box
    if box.w < face.w or box.h < face.h:  # cannot hold it: the face's middle (eyes to mouth), not the top of the head
        return fit_box(face.x + face.w / 2, face.y + face.h / 2, box.w, box.h, width, height, orientation)
    return _keep_face(box, face, width, height)


def holds_face(box: Box, face: Face) -> bool:
    """Whether ``box`` holds the whole face box (one pixel of rounding allowed)."""
    return _holds_face(box, face)


def propose(face: Face, width: int, height: int, framing: str = HEAD, orientation: str | None = None,
            others: tuple[Face, ...] | list[Face] = ()) -> Proposal:  # fmt: skip
    """The subject box a framing proposes for ``face`` in a ``width`` x ``height`` photo.

    ``others``: the photo's other faces. A box that would take in part of another face is shrunk around this
    face until it does not; the other bucket is tried too, and the box that keeps the others out and covers most of
    the proposal region wins (the preferred bucket on a tie). ``orientation`` given: only that bucket.
    """
    if framing not in FRAMINGS:
        raise ValueError(f"a framing is one of {', '.join(FRAMINGS)}")
    if framing == BODY and orientation not in (None, PORTRAIT):
        raise ValueError(BODY_IS_PORTRAIT)
    preferred = orientation or (PORTRAIT if framing == BODY else photo_orientation(width, height))
    if orientation or framing == BODY:  # a full body is always the portrait bucket
        order: tuple[str, ...] = (preferred,)
    else:
        order = (preferred, PORTRAIT if preferred == LANDSCAPE else LANDSCAPE)
    region = _region(face, framing)
    others = tuple(o for o in others if o != face)
    scored = []
    for rank, kind in enumerate(order):
        box, alone = _candidate(face, region, width, height, kind, others)
        coverage = _coverage(box, region)
        # Prefer: no other face; then coverage (the preferred bucket wins within 5 points).
        held = hold_face(box, face, width, height, kind)
        # Prefer: a box that can hold the face; no other face; then coverage (the preferred bucket wins
        # within 5 points).
        scored.append(((_holds_face(held, face), alone, coverage + (0.05 if rank == 0 else 0.0)), held, kind))
    _, box, kind = max(scored, key=lambda item: item[0])
    left, top, right, bottom = region
    fits = left >= -1 and top >= -1 and right <= width + 1 and bottom <= height + 1 and _coverage(box, region) > 0.99
    return Proposal(box, kind, framing, fits)


class BoxRejected(UserError, ValueError):
    """A box cannot be chosen (the message is user-facing)."""


def size_text(orientation: str) -> str:
    w, h = BUCKETS[orientation]
    return f"{w}x{h}"


def choose_box(faces: list[Face], width: int, height: int, *, framing: str, orientation: str | None = None,
               face: int | None = None, drawn: Box | None = None, current: Box | None = None,
               current_orientation: str | None = None) -> tuple[Box, str, str, Face | None]:  # fmt: skip
    """The box the Cast's rules give a photo: ``(box, orientation, framing, the face it holds or None)``.

    ``face``: the clicked face (its ``framing`` proposal); ``drawn``: a box the user drew (put at its bucket's aspect, and
    grown to hold the face drawn on); neither: the face the current box holds, else the only face, else the current
    box itself re-bucketed. A drawn wide box on a full body is head and shoulders (a full body is portrait). Raises
    :class:`BoxRejected` (no such face, nothing to choose, a face too large for the bucket asked for).
    """
    if face is not None and not 0 <= face < len(faces):
        raise BoxRejected("no such face in this photo")
    subject: Face | None
    if drawn is not None:
        if drawn.w <= 0 or drawn.h <= 0:
            raise BoxRejected("a box needs a width and a height")
        kind = orientation or orientation_of(drawn)
        if framing == BODY and kind == LANDSCAPE:
            framing = HEAD  # a wide box drawn on a full body: a head-and-shoulders crop (full body is portrait)
        chosen = normalized_box(drawn, width, height, kind)
        subject = face_in(chosen, faces)
        if subject is not None:
            chosen = hold_face(chosen, subject, width, height, kind)  # the crop holds the face it was drawn on
            if not holds_face(chosen, subject):
                raise BoxRejected(FACE_TOO_LARGE.format(size=size_text(kind)))
        return chosen, kind, framing, subject
    if face is not None:
        subject = faces[face]
    elif current is not None:
        subject = face_in(current, faces)
    else:
        subject = faces[0] if len(faces) == 1 else None
    if subject is None:
        if current is None:
            raise BoxRejected("click a face, or draw a box around the person")
        kind = PORTRAIT if framing == BODY else orientation or (current_orientation or orientation_of(current))
        return normalized_box(current, width, height, kind), kind, framing, None  # no face: the box itself, re-bucketed
    others = [f for f in faces if f != subject]
    proposal = propose(subject, width, height, framing, orientation, others)
    if orientation is not None and not holds_face(proposal.box, subject):
        raise BoxRejected(FACE_TOO_LARGE.format(size=size_text(proposal.orientation)))
    return proposal.box, proposal.orientation, framing, subject


# The face widened to hold the hair (a reference's Face only crop): the head room above the face box that a crop always
# keeps (``_HEAD[0]``), a little chin below (:data:`HOLD_FACE_CHIN`) and this many face widths across.
FACE_AND_HAIR_WIDTH = 1.8


def face_and_hair(face: Face, width: int, height: int) -> Box:
    """The face box widened to hold the hair: ``_HEAD[0]`` face heights above it, :data:`HOLD_FACE_CHIN` below,
    :data:`FACE_AND_HAIR_WIDTH` face widths across around its centre; inside the photo (no bucket aspect: a face crop
    is never trained on)."""
    cx = face.x + face.w / 2
    left = max(0.0, cx - FACE_AND_HAIR_WIDTH * face.w / 2)
    right = min(float(width), cx + FACE_AND_HAIR_WIDTH * face.w / 2)
    top = max(0.0, face.y - _HEAD[0] * face.h)
    bottom = min(float(height), face.y + face.h + HOLD_FACE_CHIN * face.h)
    x, y = int(round(left)), int(round(top))
    w = max(1, min(width - x, int(round(right)) - x))
    h = max(1, min(height - y, int(round(bottom)) - y))
    return Box(x, y, w, h)


def normalized_box(box: Box, width: int, height: int, orientation: str) -> Box:
    """A user's box at the bucket aspect (its centre and height kept where possible), inside the photo."""
    h = max(box.h, 1)
    return fit_box(box.x + box.w / 2, box.y + h / 2, h * aspect(orientation), h, width, height, orientation)


def face_in(box: Box, faces: list[Face]) -> Face | None:
    """The largest face whose centre lies in ``box`` (None: no face inside)."""
    inside = [f for f in faces if box.x <= f.x + f.w / 2 <= box.x + box.w and box.y <= f.y + f.h / 2 <= box.y + box.h]
    return max(inside, key=lambda f: f.w * f.h) if inside else None


def view_kind(face: Face | None, framing: str, fits: bool) -> str:
    """The view kind a box shows (see the module)."""
    if framing == BODY and (fits or face is None):
        return FULL
    if face is None or len(face.landmarks) < 3:
        return FACE
    (rx, ry), (lx, ly), (nx, _) = face.landmarks[:3]
    eye_dist = ((lx - rx) ** 2 + (ly - ry) ** 2) ** 0.5
    if face.w <= 0 or eye_dist / face.w < PROFILE_EYE_RATIO:
        return PROFILE
    yaw = (nx - (rx + lx) / 2) / max(eye_dist, 1e-6)
    if abs(yaw) > 0.6:
        return PROFILE
    if abs(yaw) > 0.18:
        return THREE_QUARTER
    return FACE


def view_of(framing: str | None, view: str | None, face: Face | None) -> str:
    """A cropped photo's view kind from its framing (see the module): ``full`` for a full-body crop,
    else the stored angle, else the angle detected from ``face`` (a head crop stored as ``full`` before C2e)."""
    if framing == BODY:
        return FULL
    if view in ANGLES:
        return str(view)
    return view_kind(face, HEAD, True)


@dataclass(frozen=True)
class CropPlan:
    box: Box
    size: tuple[int, int]  # the bucket (output) size
    scale: float  # output pixels per photo pixel
    upscaled: bool


def crop_plan(box: Box, orientation: str) -> CropPlan:
    """How a box becomes a training crop: its bucket size and whether it is enlarged."""
    size = BUCKETS[orientation]
    scale = size[0] / max(box.w, 1)
    return CropPlan(box, size, round(scale, 4), min(box.w, box.h) < UPSCALE_SIDE)


def orientation_of(box: Box) -> str:
    return PORTRAIT if box.h > box.w else LANDSCAPE
