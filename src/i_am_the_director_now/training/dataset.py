"""An actor's training set (post-S13 L1b): its cropped, captioned photos, copied into the job's folder.

A photo counts when it has a crop (``crop_file``, verified by its SHA-256) and a caption (drafted or edited): the
trainer's caption is the Cast's ``training_caption``, i.e. ``"<trigger> " + caption`` (the trigger is prepended by the
trainer's preprocessing, ``data.lora_trigger``). :data:`~.recipe.MIN_PHOTOS` are needed to train; below
:data:`~.recipe.GOOD_PHOTOS` the Cast warns. The crops are copied (``stills\\<photo id>.png``), so the job trains on the
set as it was when it started whatever the user changes meanwhile; ``dataset.json`` names them relative to itself.
Nothing here logs a caption or a path.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from i_am_the_director_now.training import recipe

STILLS_DIR = "stills"


class DatasetRejected(ValueError):
    """The actor cannot be trained yet; the message is user-facing."""


@dataclass(frozen=True)
class Still:
    photo_id: str
    crop: Path
    sha256: str
    caption: str
    width: int
    height: int
    origin: str | None = None  # the Cast caption's origin: "drafted" by the director or "edited" (post-S13 C2e)


def is_portrait(photo: dict[str, Any]) -> bool:
    """Post-S13 P1b: a photo made by the actor's LoRA (P1's withdrawn portrait feature, ``portrait_json``): never part
    of a training set, since a LoRA trained on its own output would reinforce its errors."""
    return bool(photo.get("portrait_json"))


def usable(photo: dict[str, Any]) -> bool:
    """A photo row the trainer can use: cropped and captioned, and not a portrait made by the LoRA (post-S13 P1b)."""
    return bool(photo.get("crop_file") and photo.get("crop_sha256") and (photo.get("caption") or "").strip()
                and not is_portrait(photo))  # fmt: skip


def readiness(photos: list[dict[str, Any]]) -> dict[str, Any]:
    """Whether an actor can be trained now (``photos``: its photo rows), with the user-facing reason. Post-S13 P1b:
    photos made by the LoRA count nowhere here (``portraits``: how many were left out, which the note says)."""
    portraits = sum(1 for p in photos if is_portrait(p))
    photos = [p for p in photos if not is_portrait(p)]
    cropped = sum(1 for p in photos if p.get("crop_file"))
    ready = sum(1 for p in photos if usable(p))
    can = ready >= recipe.MIN_PHOTOS
    if can:
        note = None if ready >= recipe.GOOD_PHOTOS else (
            f"{ready} photos can train a LoRA, but {recipe.GOOD_PHOTOS} or more (different angles, expressions and "
            "framings) hold the identity better.")  # fmt: skip
    elif cropped > ready:
        note = (f"{ready} of {recipe.MIN_PHOTOS} photos are ready; {cropped - ready} still wait for a caption "
                "(captions are drafted in the background, or type one).")  # fmt: skip
    else:
        note = f"Add photos: {ready} of the {recipe.MIN_PHOTOS} needed are cropped and captioned."
    if portraits and not can:
        note += (f" The {portraits} photo{'s' if portraits > 1 else ''} made by the LoRA "
                 f"{'do' if portraits > 1 else 'does'} not count: a LoRA is trained on photos of the actor only.")  # fmt: skip
    return {"ready": ready, "cropped": cropped, "needed": recipe.MIN_PHOTOS, "good": recipe.GOOD_PHOTOS,
            "can_train": can, "note": note, "portraits": portraits}  # fmt: skip


def stills_of(photos: list[dict[str, Any]], folder: Path) -> list[Still]:
    """The usable photos of one actor (``folder``: its cast folder), crops verified by SHA-256."""
    out = []
    for p in photos:
        if not usable(p):
            continue
        crop = Path(folder) / p["crop_file"]
        if not crop.is_file() or _sha256(crop) != p["crop_sha256"]:
            continue  # changed or gone since: not part of this set
        out.append(Still(p["photo_id"], crop, p["crop_sha256"], " ".join(p["caption"].split()),
                         int(p["crop_width"]), int(p["crop_height"]), p.get("caption_origin")))  # fmt: skip
    return out


def write_dataset(stills: list[Still], job_dir: Path) -> dict[str, Any]:
    """Copy the stills into ``job_dir`` and write the trainer's ``dataset.json``; returns the set's summary."""
    if len(stills) < recipe.MIN_PHOTOS:
        raise DatasetRejected(f"{len(stills)} photos are ready; training needs at least {recipe.MIN_PHOTOS} cropped and "
                              "captioned photos")  # fmt: skip
    buckets = {(w, h) for w, h, _frames in recipe.BUCKETS}
    odd = [s for s in stills if (s.width, s.height) not in buckets]
    if odd:
        raise DatasetRejected(f"{len(odd)} crop(s) are not at a training bucket (768x448 or 448x768)")
    folder = Path(job_dir) / STILLS_DIR
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for still in stills:
        dest = folder / f"{still.photo_id}.png"
        shutil.copyfile(still.crop, dest)
        if _sha256(dest) != still.sha256:
            raise DatasetRejected("a crop changed while the training set was copied; try again")
        rows.append((f"{STILLS_DIR}/{dest.name}", still.caption))
    data = recipe.dataset_rows(rows)
    (Path(job_dir) / "dataset.json").write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    landscape = sum(1 for s in stills if s.width > s.height)
    return {"photos": len(stills), "landscape": landscape, "portrait": len(stills) - landscape,
            "set_sha256": set_digest([(s.sha256, s.caption) for s in stills])}  # fmt: skip


def set_digest(items: list[tuple[str, str]]) -> str:
    """The training set's hash: its images' SHA-256 and captions, in order (post-S13 C2c: also of prepared images)."""
    return hashlib.sha256("\n".join(f"{sha} {caption}" for sha, caption in items).encode()).hexdigest()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()
