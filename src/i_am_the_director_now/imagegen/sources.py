"""Which of an actor's photos Generate sends, and how it is scaled (``imagegen/start_jobs.py``).

Generate with cast actors sends one picture per actor: the actor's best face photo, scaled so that its face is one
fixed size before the image model sees it. (The rule was made for the reference sheet's face close-up, C2b; the sheet
maker was removed in post-S13 W37, and Generate keeps the rule it used from the start.)

**The face photo** is the photo whose face serves a face close-up best: an order of the Cast's view kinds
(:data:`PREFER`: a frontal face photo first, then three-quarter, profile, full body), weighed against the photo's
quality (below), so a sharp, large three-quarter face can beat a tiny, soft frontal one.

**Quality** of a candidate, from 0 to 1: ``0.5 detail + 0.3 sharpness + 0.2 detector score``. *detail* is the face's
height in the photo against the target the photo is scaled to (1 when it needs no enlargement); *sharpness* is the
variance of the Laplacian of the face region resampled to 128x128 grey, mapped to ``v / (v + SHARP_HALF)``; the
detector score is YuNet's. A photo without a detected face (a box drawn by hand) counts with the box's short side
instead of a face, sharpness of the box, and score 0. The total of a candidate is :data:`MATCH` of the rank of its view
kind in the order plus its quality; ties go to the earlier photo.

**Scaling.** The chosen photo is cut from the ORIGINAL photo (not the 768x448 training crop) inside its subject box and
placed on a fixed head-and-shoulders canvas (:data:`CLOSE`, 768x1024) so that its face (YuNet's box) is 288 px high at
a fixed place. Small faces are enlarged, large ones reduced (Lanczos); whatever the photo or its box does not cover is
the studio grey. An enlargement above :data:`LOW_DETAIL_SCALE` is flagged ("low detail source"). Without a face the
box is fitted whole.

Pure PIL/numpy (:class:`ActorPhotos` reads the Cast's rows); nothing here logs a name or a path.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from i_am_the_director_now.cast import geometry as geo
from i_am_the_director_now.domain.types import NotFound
from i_am_the_director_now.domain.user_error import UserError

FACE_ROLE = "face"
CLOSE = "close"
CANVAS = {CLOSE: (768, 1024)}  # width, height
FACE_PX = {CLOSE: 288}  # the face box's height on the canvas
FACE_CENTRE = {CLOSE: (0.5, 0.42)}  # the face box's centre, in canvas fractions
BACKGROUND = (214, 214, 214)  # the studio grey
LOW_DETAIL_SCALE = 2.0
SHARP_SIDE = 128
SHARP_HALF = 60.0
MATCH = (1.0, 0.6, 0.3, 0.0)  # by the rank of the photo's view kind in PREFER
PREFER = (geo.FACE, geo.THREE_QUARTER, geo.PROFILE, geo.FULL)  # the face photo's view kinds, in order of preference
ACTOR_ID_RE = re.compile(r"^actor_[0-9a-f]{16}$")


class SourceRejected(UserError, ValueError):
    """An actor's photo cannot be used; the message is user-facing."""


@dataclass(frozen=True)
class SourcePhoto:
    """One cropped photo of the actor (:class:`ActorPhotos` builds these from the Cast rows)."""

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
    """The photo chosen as the actor's face picture."""

    role: str
    photo: SourcePhoto
    canvas: str  # CLOSE
    total: float
    picked: bool  # the user picked it (never, since W37: kept in the record)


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


def measure(photo: SourcePhoto, canvas: str = CLOSE, image: Image.Image | None = None) -> Quality:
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


def _total(photo: SourcePhoto, quality: Quality) -> float:
    rank = PREFER.index(photo.view) if photo.view in PREFER else len(PREFER)
    return round((MATCH[rank] if rank < len(MATCH) else 0.0) + quality.value, 4)


def choose_face(photos: Sequence[SourcePhoto], quality: Mapping[tuple[str, str], Quality]) -> Chosen:
    """The actor's face picture among ``photos`` (``quality``: per ``(photo_id, CLOSE)`` the candidate's
    :func:`measure`); raises :class:`SourceRejected` without photos."""
    if not photos:
        raise SourceRejected("an actor has no cropped photo")
    scored = [(_total(p, quality[(p.photo_id, CLOSE)]), p) for p in photos]
    total, face = min(scored, key=lambda t: (-t[0], t[1].position, t[1].photo_id))
    return Chosen(FACE_ROLE, face, CLOSE, total, False)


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
    """What a starting image records about an actor's picture."""
    return {"role": chosen.role, "photo_id": chosen.photo.photo_id, "view": chosen.photo.view, "canvas": chosen.canvas,
            "picked": chosen.picked, "total": chosen.total, "quality": round(quality.value, 4),
            "face_px_photo": quality.face_px, "face_px": prepared.face_px, "scale": prepared.scale,
            "low_detail": prepared.low_detail}  # fmt: skip


class ActorPhotos:
    """The actors' names and cropped photos as Generate takes them (the Cast's rows and files; ``lora_refs``: the
    trained LoRAs' reference images, ``cast/lora_references.py``, for an actor without photos)."""

    def __init__(self, root: Path, store: Any, lora_refs: Any = None) -> None:
        from i_am_the_director_now.persistence.cast import CastRows

        self.root = Path(root)
        self.cast_rows = CastRows(store)
        self.lora_refs = lora_refs

    def actor_name(self, actor_id: str) -> str:
        row = self.cast_rows.actor(actor_id) if ACTOR_ID_RE.match(str(actor_id)) else None
        if row is None:
            raise NotFound("no such actor in the cast")
        return str(row["name"])

    def picture_loras(self, actor_ids: list[str]) -> dict[str, str | None]:
        """W87: each actor's picture LoRA (``actors.image_lora_id``; None: none or no such actor)."""
        rows = {r["actor_id"]: r for r in self.cast_rows.actors()}
        return {a: (rows[a].get("image_lora_id") or None) if a in rows else None for a in actor_ids}

    def sources(self, actor_id: str) -> list[SourcePhoto]:
        """The actor's cropped photos, each with its stored photo, subject box and face."""
        out = []
        for photo in self.cast_rows.photos(actor_id):
            if not photo["crop_file"] or not photo["box_json"]:
                continue
            path = self.root / actor_id / photo["file"]
            if not path.is_file() or not (self.root / actor_id / photo["crop_file"]).is_file():
                continue
            box = geo.Box.from_json(json.loads(photo["box_json"]))
            face = subject_face(photo["faces_json"], box)
            view = geo.view_of(photo["framing"], photo["view"], face)  # the crop's framing decides
            out.append(SourcePhoto(photo["photo_id"], int(photo["position"]), view, path, box, face))
        return out

    def scene_sources(self, actor_id: str) -> list[SourcePhoto]:
        """The pictures Generate may take of the actor: their cropped photos (they win), else the
        reference image of their bound LoRA (``cast/lora_references.py``), as one source."""
        own = self.sources(actor_id)
        if own:
            return own
        actor = self.cast_rows.actor(actor_id)
        ref = None if actor is None or self.lora_refs is None else self.lora_refs.get(actor["lora_id"])
        if ref is None:
            return []
        box = geo.Box.from_json(ref["box"])
        face = None if ref.get("face") is None else geo.Face.from_json(ref["face"])
        view = geo.view_of(ref.get("framing"), ref.get("view"), face)
        return [SourcePhoto(f"lora-reference:{actor['lora_id']}", 0, view, Path(ref["photo_path"]), box, face)]
