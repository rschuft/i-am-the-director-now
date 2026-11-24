"""Which of the actor's photos each reference-sheet view is made from, and how each is scaled (post-S13 C2b).

Owner reports 2026-11-24: the sheet did not use all of the actor's photos, nobody could see which photo made which
view, and the photos' faces came in very different sizes. So every cropped photo of the actor is a candidate for every
view, the choice is recorded with the view (and shown with it), the user can pick other photos for a view and redo it,
and each chosen photo is scaled so that its face is one fixed size before the image model sees it.

**Roles.** A view is rendered from at most two of the actor's photos (``recipe.MAX_IDENTITY_IMAGES``):

* ``face`` - the photo whose face serves the view best: per view a preferred order of the Cast's view kinds
  (:data:`PREFER`: a profile photo for the side view, a three-quarter photo for the three-quarter view, ...), weighed
  against the photo's quality (below), so a sharp, large three-quarter face can beat a tiny, soft frontal one;
* ``outfit`` - the photo that shows the clothes and build best: the best full-body photo (Cast view kind ``full``)
  other than the face photo; without one, the next best photo for the view, so a second photo still counts.

**Quality** of a candidate, from 0 to 1: ``0.5 detail + 0.3 sharpness + 0.2 detector score``. *detail* is the face's
height in the photo against the target the photo is scaled to (1 when it needs no enlargement); *sharpness* is the
variance of the Laplacian of the face region resampled to 128x128 grey, mapped to ``v / (v + SHARP_HALF)``; the
detector score is YuNet's. A photo without a detected face (a box drawn by hand) counts with the box's short side
instead of a face, sharpness of the box, and score 0. The total of a ``face`` candidate is :data:`MATCH` of the rank of
its view kind in the view's order plus its quality; ties go to the earlier photo.

**Scaling.** Each chosen photo is cut from the ORIGINAL photo (not the 768x448 training crop) inside its subject box
and placed on a fixed canvas so that its face (YuNet's box) has a fixed height at a fixed place: a ``face`` picture
is always a head-and-shoulders picture (:data:`CLOSE`, 768x1024, face 288 px high), an ``outfit`` picture of a
full-body photo a full-length picture (:data:`BODY`, 576x1152, face 104 px high; another ``outfit`` photo is a ``CLOSE``
picture). Small faces are enlarged, large ones reduced (Lanczos); whatever the photo or its box does not cover is the
studio grey. Both canvases are under one megapixel and multiples of 32, so FLUX.2 [klein] takes them as they are and
Qwen-Image-Edit (which resamples every picture to about one megapixel) sees the same face size in every one. An
enlargement above :data:`LOW_DETAIL_SCALE` is flagged ("low detail source"). Without a face the box is fitted whole.

Pure PIL/numpy; nothing here logs a name or a path.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from i_am_the_director_now.cast import geometry as geo

FACE_ROLE, OUTFIT_ROLE = "face", "outfit"
ROLES = (FACE_ROLE, OUTFIT_ROLE)
CLOSE, BODY = "close", "body"
CANVAS = {CLOSE: (768, 1024), BODY: (576, 1152)}  # width, height
FACE_PX = {CLOSE: 288, BODY: 104}  # the face box's height on the canvas
FACE_CENTRE = {CLOSE: (0.5, 0.42), BODY: (0.5, 0.165)}  # the face box's centre, in canvas fractions
BACKGROUND = (214, 214, 214)  # recipe.BACKGROUND, the studio grey
LOW_DETAIL_SCALE = 2.0
LOW_DETAIL_NOTE = "low detail source"
SHARP_SIDE = 128
SHARP_HALF = 60.0
MATCH = (1.0, 0.6, 0.3, 0.0)  # by the rank of the photo's view kind in the view's order
# Per sheet view, the Cast view kinds in order of preference for its face picture.
PREFER = {
    "face": (geo.FACE, geo.THREE_QUARTER, geo.PROFILE, geo.FULL),
    "front": (geo.FACE, geo.THREE_QUARTER, geo.FULL, geo.PROFILE),
    "three_quarter": (geo.THREE_QUARTER, geo.FACE, geo.PROFILE, geo.FULL),
    "side": (geo.PROFILE, geo.THREE_QUARTER, geo.FACE, geo.FULL),
    "back": (geo.PROFILE, geo.THREE_QUARTER, geo.FACE, geo.FULL),
}


class SourceRejected(ValueError):
    """A picked source photo cannot be used; the message is user-facing."""


@dataclass(frozen=True)
class SourcePhoto:
    """One cropped photo of the actor as the sheet sees it (``imagegen/sheets.py`` builds these from the Cast rows)."""

    photo_id: str
    position: int
    view: str  # the Cast's view kind (face, three_quarter, profile, full)
    photo: Path  # the stored (normalized) photo
    box: geo.Box  # the subject box, photo pixels
    face: geo.Face | None  # the subject's face in photo pixels, None without one


@dataclass(frozen=True)
class Quality:
    detail: float
    sharpness: float
    score: float
    face_px: float | None  # the face's height in the photo

    @property
    def value(self) -> float:
        return 0.5 * self.detail + 0.3 * self.sharpness + 0.2 * self.score


@dataclass(frozen=True)
class Chosen:
    """One photo chosen for a role of a view."""

    role: str
    photo: SourcePhoto
    canvas: str  # CLOSE | BODY
    total: float
    picked: bool  # the user picked it


def canvas_for(role: str, photo: SourcePhoto) -> str:
    return BODY if role == OUTFIT_ROLE and photo.view == geo.FULL else CLOSE


def subject_face(faces_json: str | None, box: geo.Box) -> geo.Face | None:
    """The subject's face of a photo row: the largest detected face inside its box."""
    if not faces_json:
        return None
    faces = [geo.Face.from_json(f) for f in json.loads(faces_json).get("faces", [])]
    return geo.face_in(box, faces)


def _sharpness(region: Image.Image) -> float:
    grey = np.asarray(region.convert("L").resize((SHARP_SIDE, SHARP_SIDE), Image.Resampling.BILINEAR), dtype=np.float64)
    lap = grey[1:-1, :-2] + grey[1:-1, 2:] + grey[:-2, 1:-1] + grey[2:, 1:-1] - 4.0 * grey[1:-1, 1:-1]
    v = float(lap.var())
    return v / (v + SHARP_HALF)


def measure(photo: SourcePhoto, canvas: str, image: Image.Image | None = None) -> Quality:
    """The candidate's quality when scaled to ``canvas`` (see the module)."""
    opened = image if image is not None else Image.open(photo.photo)
    try:
        face = photo.face
        if face is not None and face.h > 0:
            pad = 0.1 * max(face.w, face.h)
            region = opened.crop((round(face.x - pad), round(face.y - pad), round(face.x + face.w + pad),
                                  round(face.y + face.h + pad)))  # fmt: skip
            detail = min(1.0, face.h / FACE_PX[canvas])
            return Quality(round(detail, 4), round(_sharpness(region), 4), round(min(1.0, max(0.0, face.score)), 4),
                           round(face.h, 1))  # fmt: skip
        box = photo.box
        region = opened.crop((box.x, box.y, box.x + box.w, box.y + box.h))
        detail = min(1.0, min(box.w, box.h) / geo.UPSCALE_SIDE)
        return Quality(round(detail, 4), round(_sharpness(region), 4), 0.0, None)
    finally:
        if image is None:
            opened.close()


def _rank(view_kind: str, photo: SourcePhoto) -> int:
    order = PREFER[view_kind]
    return order.index(photo.view) if photo.view in order else len(order)


def _total(view_kind: str, photo: SourcePhoto, quality: Quality) -> float:
    rank = _rank(view_kind, photo)
    return round((MATCH[rank] if rank < len(MATCH) else 0.0) + quality.value, 4)


def _best(items: list[tuple[float, SourcePhoto]]) -> tuple[float, SourcePhoto] | None:
    return min(items, key=lambda t: (-t[0], t[1].position, t[1].photo_id)) if items else None


def choose(view_kind: str, photos: Sequence[SourcePhoto], quality: Mapping[tuple[str, str], Quality],
           picked: Mapping[str, str | None] | None = None) -> list[Chosen]:  # fmt: skip
    """The view's pictures: the ``face`` photo, then the ``outfit`` photo when there is another one.

    ``quality``: per ``(photo_id, canvas)`` the candidate's :func:`measure`. ``picked``: the user's choice
    (``{"face": photo id, "outfit": photo id or None}``; None: chosen here). A picked photo the actor no longer has
    raises :class:`SourceRejected`.
    """
    if view_kind not in PREFER:
        raise ValueError(f"no sheet view {view_kind!r}")
    if not photos:
        return []
    by_id = {p.photo_id: p for p in photos}
    if picked is not None:
        face_id, outfit_id = picked.get(FACE_ROLE), picked.get(OUTFIT_ROLE)
        if not face_id or face_id not in by_id:
            raise SourceRejected("pick one of the actor's cropped photos for the face")
        if outfit_id is not None and outfit_id not in by_id:
            raise SourceRejected("pick one of the actor's cropped photos for the outfit, or none")
        face = by_id[face_id]
        out = [Chosen(FACE_ROLE, face, CLOSE, _total(view_kind, face, quality[(face.photo_id, CLOSE)]), True)]
        if outfit_id is not None and outfit_id != face_id:
            outfit = by_id[outfit_id]
            canvas = canvas_for(OUTFIT_ROLE, outfit)
            out.append(Chosen(OUTFIT_ROLE, outfit, canvas, round(quality[(outfit.photo_id, canvas)].value, 4), True))
        return out
    faces = [(_total(view_kind, p, quality[(p.photo_id, CLOSE)]), p) for p in photos]
    best_face = _best(faces)
    assert best_face is not None
    face = best_face[1]
    out = [Chosen(FACE_ROLE, face, CLOSE, best_face[0], False)]
    bodies = [(round(quality[(p.photo_id, BODY)].value, 4), p) for p in photos
              if p.view == geo.FULL and p.photo_id != face.photo_id]  # fmt: skip
    best_body = _best(bodies)
    if best_body is not None:
        out.append(Chosen(OUTFIT_ROLE, best_body[1], BODY, best_body[0], False))
    else:
        others = _best([t for t in faces if t[1].photo_id != face.photo_id])
        if others is not None:
            out.append(Chosen(OUTFIT_ROLE, others[1], CLOSE, others[0], False))
    return out


@dataclass(frozen=True)
class Prepared:
    """A chosen photo as the image model gets it."""

    path: Path
    canvas: str
    scale: float  # canvas pixels per photo pixel
    face_px: float | None  # the face's height on the canvas (FACE_PX unless no face)
    size: tuple[int, int]

    @property
    def low_detail(self) -> bool:
        return self.scale > LOW_DETAIL_SCALE


def prepare(photo: SourcePhoto, canvas: str, dest: Path, image: Image.Image | None = None) -> Prepared:
    """Write ``photo`` scaled onto ``canvas`` as a PNG at ``dest`` (see the module)."""
    width, height = CANVAS[canvas]
    opened = image if image is not None else Image.open(photo.photo)
    try:
        rgb = opened.convert("RGB")
        box = photo.box
        face = photo.face
        if face is not None and face.h > 0:
            k = FACE_PX[canvas] / face.h
            fx, fy = FACE_CENTRE[canvas]
            left = face.x + face.w / 2 - fx * width / k
            top = face.y + face.h / 2 - fy * height / k
        else:
            k = min(width / max(box.w, 1), height / max(box.h, 1))
            left = box.x + box.w / 2 - width / (2 * k)
            top = box.y + box.h / 2 - height / (2 * k)
        right, bottom = left + width / k, top + height / k
        # Only the subject box (which holds the subject and leaves other faces out) and the photo itself are shown.
        il, it = max(left, float(box.x), 0.0), max(top, float(box.y), 0.0)
        ir = min(right, float(box.x + box.w), float(rgb.width))
        ib = min(bottom, float(box.y + box.h), float(rgb.height))
        out = Image.new("RGB", (width, height), BACKGROUND)
        if ir > il and ib > it:
            part = rgb.crop((round(il), round(it), round(ir), round(ib)))
            dw, dh = max(1, round((ir - il) * k)), max(1, round((ib - it) * k))
            part = part.resize((dw, dh), Image.Resampling.LANCZOS)
            out.paste(part, (max(0, round((il - left) * k)), max(0, round((it - top) * k))))
    finally:
        if image is None:
            opened.close()
    dest.parent.mkdir(parents=True, exist_ok=True)
    out.save(dest, format="PNG")
    face_px = None if face is None or face.h <= 0 else round(face.h * k, 1)
    return Prepared(dest, canvas, round(k, 4), face_px, (width, height))


def record(chosen: Chosen, prepared: Prepared, quality: Quality) -> dict[str, Any]:
    """What a view records about one of its pictures (``imagegen/jobs.py``; the Cast shows it)."""
    return {"role": chosen.role, "photo_id": chosen.photo.photo_id, "view": chosen.photo.view, "canvas": chosen.canvas,
            "picked": chosen.picked, "total": chosen.total, "quality": round(quality.value, 4),
            "face_px_photo": quality.face_px, "face_px": prepared.face_px, "scale": prepared.scale,
            "low_detail": prepared.low_detail}  # fmt: skip
