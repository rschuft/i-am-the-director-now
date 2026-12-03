"""The picture LoRA's part of an actor's training (W87, #26): its data and its with/without pair. No torch; the job
(``training/jobs.py``) runs the steps.

**The data.** The same photos and checks as the video LoRA: in one press of Train, exactly the photos the video LoRA
trained on with the captions it trained with (its ``dataset.json``, so the director's descriptions are used again); for
"Train the picture LoRA" alone, the actor's usable photos (``dataset.usable``; "Face and hair only" leaves out those
without a face large enough, ``backgrounds.head_plan``) with the caption rule of the background setting
(:func:`rule_captions`). Each picture is cut again from the stored photo (its SHA-256 checked first: a photo that
changed is left out) with its stored box, at one megapixel in the crop's own 12:7 (:data:`picture_recipe.SIZES`:
1344x784 landscape, 784x1344 portrait), as the Cast cuts its crops (``cast/library.py`` ``_write_crop``).

**The backgrounds** (the trainer has no loss mask): *Keep* trains the cut as it is; *Grey* and *Varied* the prepared
picture (the background step at the picture's size, the same colours in the same order as the video LoRA's); *Mask*
the person cut out on plain grey (the step's grey composite); *Face and hair only* the same with everything outside the
head region grey (:func:`grey_outside`, the head region of ``backgrounds.head_region`` at the picture's size).

**The pair** (:func:`pair_job`): the same prompt (:func:`pair_prompt`: the trigger and one training picture's caption,
as the LoRA trained on them) and seed, made by the app's own image model (the installed FLUX.2 [klein] 4B,
``imagegen/driver.py render``) without and with the new LoRA: the with/without pair of "What the training learned".
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from i_am_the_director_now.training import backgrounds, picture_recipe

PICTURES_DIR = "pictures"  # the job's cut pictures (<photo id>.png)
PAIR_DIR = "pair"  # the with/without pair's jobs, events and pictures
# The pair's prompt when no training picture has a caption. With captions it is not used: the LoRA ties what they
# describe (hair, age, build) to their words rather than to the trigger alone, so with this sentence the pair showed
# someone else with and without the LoRA (#29, the fixture person).
PAIR_PROMPT = ("{trigger}, a person, head and shoulders, looks into the camera with a slight smile. Soft window light, "
               "a plain wall behind.")  # fmt: skip
PAIR_SEED = 42
PAIR_SIZE = (784, 1344)  # width, height: the portrait bucket the LoRA trained at
GREY = backgrounds.GREY_BACKGROUND[1]  # what Mask and Face and hair only put around the person


@dataclass(frozen=True)
class Picture:
    """One training picture: the photo it was cut from, the file, its size and caption (without the trigger), and for
    Face and hair only the head region in its pixels."""

    photo_id: str
    path: Path
    sha256: str
    width: int
    height: int
    caption: str
    head: tuple[float, float, float, float] | None = None


def size_for(orientation: str | None) -> tuple[int, int]:
    """The picture size of a crop's orientation (width, height)."""
    landscape, portrait = picture_recipe.SIZES
    return portrait if orientation == "portrait" else landscape


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _loads(raw: Any, default: Any) -> Any:
    try:
        return json.loads(raw) if raw else default
    except ValueError:
        return default


def video_set(job_dir: Path) -> tuple[list[tuple[str, str]], str]:
    """What a video LoRA's job trained on: ``(photo id, caption)`` in its order, from its ``dataset.json`` (the trainer's
    captions, without the trigger), and the background setting it used (its ``prepared.json``; ``keep`` without one)."""
    rows = json.loads((Path(job_dir) / "dataset.json").read_text(encoding="utf-8"))
    items = [(Path(str(r["video"])).stem, str(r["caption"])) for r in rows]
    try:
        record = json.loads((Path(job_dir) / backgrounds.PREPARED_FILE).read_text(encoding="utf-8"))
        used = str(record.get("used") or backgrounds.KEEP)
    except (OSError, ValueError):
        used = backgrounds.KEEP
    return items, used if used in backgrounds.MODES else backgrounds.KEEP


def rule_captions(stills: Sequence[Any], used: str) -> list[tuple[str, str]]:
    """``(photo id, caption)`` of "Train the picture LoRA" alone: each photo's caption with the caption rule of the
    background setting used (the video LoRA's rule when its photos are not described: ``jobs._todays_caption``)."""
    from i_am_the_director_now.training.jobs import _todays_caption

    return [(s.photo_id, _todays_caption(s, used, i)) for i, s in enumerate(stills)]


def head_of(photo: Mapping[str, Any], width: int, height: int) -> tuple[float, float, float, float] | None:
    """The head region of a photo's face in its picture of ``width`` x ``height`` (None: no face its box holds)."""
    from i_am_the_director_now.cast import geometry as geo

    faces = [geo.Face.from_json(f) for f in (_loads(photo.get("faces_json"), {}) or {}).get("faces", [])]
    raw = _loads(photo.get("box_json"), None)
    box = geo.Box.from_json(raw) if raw else None
    face = backgrounds.face_box(faces, box)
    if face is None or box is None:
        return None
    return backgrounds.head_region(face, box, width, height)


def cut_pictures(photos: Mapping[str, Mapping[str, Any]], items: Sequence[tuple[str, str]], cast_root: Path,
                 folder: Path, *, heads: bool = False) -> tuple[list[Picture], list[dict[str, str]]]:  # fmt: skip
    """Cut each ``(photo id, caption)`` of ``items`` from its stored photo (``photos``: the rows by id; the files under
    ``cast_root\\<actor id>``) into ``folder\\pictures``; returns the pictures and the photos left out with why
    (``reason``: ``changed`` when its file is not the one stored, ``gone`` without its row, box or file, ``no_face``
    for Face and hair only (``heads``) when its box holds no face)."""
    from PIL import Image

    from i_am_the_director_now.cast import geometry as geo

    out_dir = Path(folder) / PICTURES_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    pictures: list[Picture] = []
    left: list[dict[str, str]] = []
    for photo_id, caption in items:
        row = photos.get(photo_id)
        raw_box = _loads(row.get("box_json"), None) if row else None
        source = Path(cast_root) / str(row["actor_id"]) / str(row["file"]) if row else None
        if row is None or raw_box is None or source is None or not source.is_file():
            left.append({"photo_id": photo_id, "reason": "gone"})
            continue
        if _sha256(source) != row["sha256"]:  # the photo's SHA-256 first: never a changed file
            left.append({"photo_id": photo_id, "reason": "changed"})
            continue
        width, height = size_for(row.get("orientation"))
        head = head_of(row, width, height) if heads else None
        if heads and head is None:
            left.append({"photo_id": photo_id, "reason": "no_face"})
            continue
        box = geo.Box.from_json(raw_box)
        with Image.open(source) as opened:
            cut = opened.convert("RGB").crop((box.x, box.y, box.x + box.w, box.y + box.h))
            cut = cut.resize((width, height), Image.Resampling.LANCZOS)
        dest = out_dir / f"{photo_id}.png"
        cut.save(dest, format="PNG")
        pictures.append(Picture(photo_id, dest, _sha256(dest), width, height, " ".join(caption.split()), head))
    return pictures, left


def grey_outside(path: Path, head: tuple[float, float, float, float]) -> None:
    """Face and hair only: paint everything of the picture at ``path`` outside the head region plain grey."""
    import math

    from PIL import Image

    with Image.open(path) as opened:
        image = opened.convert("RGB")
    w, h = image.size
    left, top, right, bottom = head
    x0, y0 = max(0, min(w, int(left))), max(0, min(h, int(top)))
    x1, y1 = max(x0, min(w, math.ceil(right))), max(y0, min(h, math.ceil(bottom)))
    out = Image.new("RGB", (w, h), GREY)
    out.paste(image.crop((x0, y0, x1, y1)), (x0, y0))
    tmp = Path(path).with_name(Path(path).name + ".tmp")
    out.save(tmp, format="PNG")
    tmp.replace(path)


def set_summary(pictures: Sequence[Picture], used: str, left: Sequence[Mapping[str, str]]) -> dict[str, Any]:
    """The picture set's summary (the job record and the LoRA's ``iatdn.dataset``): counts, the set's hash (the pictures
    as trained and their captions), the background setting used and the photos left out."""
    from i_am_the_director_now.training.dataset import set_digest

    landscape = sum(1 for p in pictures if p.width > p.height)
    return {"pictures": len(pictures), "landscape": landscape, "portrait": len(pictures) - landscape,
            "set_sha256": set_digest([(p.sha256, p.caption) for p in pictures]), "backgrounds": used,
            "left_out": [dict(x) for x in left]}  # fmt: skip


def pair_caption(pictures: Sequence[Picture]) -> str:
    """The training caption the pair describes its person with: the first picture's of the pair's own shape
    (:data:`PAIR_SIZE`, portrait) that has one, else the first picture's that has one; "" when none has."""
    same = [p for p in pictures if (p.width, p.height) == PAIR_SIZE]
    return next((p.caption for p in [*same, *(p for p in pictures if p not in same)] if p.caption.strip()), "")


def pair_prompt(trigger: str, caption: str) -> str:
    """The pair's prompt: the trigger and ``caption`` as the pictures file gives them to the trainer
    (``picture_recipe.pictures_rows``); :data:`PAIR_PROMPT` without a caption."""
    if not caption.strip():
        return PAIR_PROMPT.format(trigger=trigger.strip())
    return f"{trigger.strip()} {' '.join(caption.split())}"


def pair_job(model: Mapping[str, Any], loras: Sequence[Mapping[str, Any]], *, prompt: str, output: Path,
             sampling: Mapping[str, Any]) -> dict[str, Any]:  # fmt: skip
    """One picture of the pair for ``imagegen/driver.py render``: the installed model (``model``: its ``to_json``),
    ``loras`` (none, or the new LoRA's entry), the pair's prompt (:func:`pair_prompt`), seed and size, the model's own
    sampling."""
    width, height = PAIR_SIZE
    view = {"kind": "pair", "seed": PAIR_SEED, "prompt": prompt, "width": width, "height": height,
            "steps": sampling["steps"], "guidance": sampling["guidance"], "images": [], "output": str(output)}  # fmt: skip
    return {"family": model["family"], "model": dict(model), "loras": [dict(x) for x in loras], "views": [view],
            "scheduler_from": sampling["scheduler_from"]}  # fmt: skip
