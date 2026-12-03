"""What is saved with an actor's LoRA (the Owner's decisions of 2026-11-25): "just ask for a reference image
to be saved with any trained lora", and "when a lora is detected and it has a photo, it should detect both from the file
system as the cast details might be cleared but the lora could be still present".

**The LoRA's folder describes its actor.** A trained LoRA's folder (``<trained>\\<lora id>\\``, the app's trained-LoRA
storage, ``Settings.trained_lora_dir``) holds, beside ``<lora id>.safetensors`` (whose header already carries the trigger,
the actor id, the base model and family, the time it was made and, since P3, the actor's name), the files
``models.lora.TRAINED_SIDECAR_FILES``:

* ``actor.json`` - the sidecar: the actor (id, name, trigger), when and on what it was trained, and the reference image's
  record (its face box, face, framing, orientation, view, crop size, both files' SHA-256, where it came from). The
  header is not extended for these: rewriting an existing LoRA file would change its hash and every bundle id.
* ``reference.png`` / ``reference-crop.png`` - the reference image: a real photo of the actor (the Cast's stored,
  metadata-free photo) and its crop at the training bucket, as the Cast made it.

A LoRA the app did not train (a LoRA folder of the Owner's: the app never writes there) keeps the same three files in
the app's own ``<training>\\lora-references\\<lora id>\\``. Such an id comes from a file's name, so it may not be
usable as a folder's name (a device's name, or one that ends with a dot or a space). It then never becomes a path: its
folder is the one whose sidecar names that id, else a new one named after the id's hash. Every file is written under a
staging folder and renamed into place (the sidecar last), so the LoRA discovery never sees a half-written file.

**At training** the app saves one of the photos the LoRA was trained on (:func:`best_photo`): the clearest face of the
set - a crop whose view is a face close-up before a three-quarter, a profile or a full body (the order a scene's subject
slot prefers), then a crop that was not enlarged, then the face detector's highest score, then the earliest photo. No
image is generated. **Without one** (a LoRA trained before P3, or one of the user's) the Cast asks for it: one of the
actor's cropped photos becomes it (an uploaded photo first gets its face box as usual); the sidecar then gains the
actor's current name and trigger where it lacks them.

**Detection** (:meth:`LoraStore.scan`): every folder of the trained-LoRA storage (not ``retired``, not ``.staging``)
holding its ``<id>.safetensors``: its header metadata and its sidecar (a missing or unreadable sidecar: listed by its id
alone). The Cast lists those no actor is bound to under "LoRAs without an actor" with "Restore actor". W87 (#27): a
second store reads the picture LoRAs' trained folder (``Settings.trained_picture_lora_dir``) the same way; a picture
LoRA has no sidecar or reference image (its header names its actor, their name and trigger).

The reference image is never part of a training set by itself (when it was chosen from the actor's photos, that photo
is the training photo). Nothing here logs a name or a path of the cast.
"""

from __future__ import annotations

import json
import hashlib
import os
import re
import shutil
import time
import uuid
from pathlib import Path
from typing import Any

from i_am_the_director_now.cast import geometry as geo
from i_am_the_director_now.domain.references import is_lora_id
from i_am_the_director_now.media.trees import is_link
from i_am_the_director_now.models.layout import pending_deletes
from i_am_the_director_now.safe_paths import inside

SIDECAR, PHOTO_FILE, CROP_FILE = "actor.json", "reference.png", "reference-crop.png"
SCHEMA = "iatdn-lora-actor.v1"
OTHER_DIR = "lora-references"  # under <training>: the reference of a LoRA the app did not train
RETIRED, STAGING = "retired", ".staging"
VIDEO_KIND, PICTURE_KIND = "video", "picture"  # W87: which model a trained LoRA is for (models.downloads' parts)
ORIGIN_TRAINING, ORIGIN_CHOSEN = "training", "chosen"
SIDECAR_OK, SIDECAR_MISSING, SIDECAR_UNREADABLE = "ok", "missing", "unreadable"
_ORDER = (geo.FACE, geo.THREE_QUARTER, geo.PROFILE, geo.FULL)


_SHA_CACHE: dict[tuple[str, int, int], str] = {}  # (path, size, mtime_ns) -> SHA-256: the Cast reads these per view


def _sha(path: Path) -> str:
    st = os.stat(path)
    key = (os.fspath(path), st.st_size, st.st_mtime_ns)
    if key in _SHA_CACHE:
        return _SHA_CACHE[key]
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    if len(_SHA_CACHE) > 4096:
        _SHA_CACHE.clear()
    _SHA_CACHE[key] = digest.hexdigest()
    return _SHA_CACHE[key]


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def subject_face(row: dict[str, Any]) -> geo.Face | None:
    """The detected face inside the photo row's box (None without a box or a face in it)."""
    if not row.get("box_json"):
        return None
    faces = [geo.Face.from_json(f) for f in json.loads(row.get("faces_json") or "{}").get("faces", [])]
    return geo.face_in(geo.Box.from_json(json.loads(row["box_json"])), faces)


def best_photo(rows: list[dict[str, Any]], view_of: Any) -> dict[str, Any] | None:
    """The photo a training saves as its LoRA's reference image (see the module); ``view_of(row)``: the Cast's view kind
    of a cropped photo. None when no row is cropped."""
    cropped = [r for r in rows if r.get("crop_file") and r.get("box_json")]
    if not cropped:
        return None

    def rank(row: dict[str, Any]) -> tuple[Any, ...]:
        view = view_of(row)
        face = subject_face(row)
        return (_ORDER.index(view) if view in _ORDER else len(_ORDER), 1 if row.get("upscaled") else 0,
                -(face.score if face is not None else 0.0), int(row.get("position") or 0))  # fmt: skip

    return min(cropped, key=rank)


def name_from_id(lora_id: str) -> str:
    """An actor name for a LoRA restored without a sidecar name: its id without the unique suffix, words capitalized."""
    base = re.sub(r"-[0-9a-f]{4}$", "", lora_id)
    words = [w for w in re.split(r"[-_ .]+", base) if w]
    return " ".join(w.capitalize() for w in words)[:40] or "Actor"


class LoraStore:
    """The sidecars and reference images of the LoRAs (see the module). ``trained_dir``: the trained-LoRA storage;
    ``training_dir``: the app's training folder (``lora-references`` for the LoRAs it did not train)."""

    def __init__(self, trained_dir: Path, training_dir: Path) -> None:
        self.trained = Path(trained_dir)
        self.other = Path(training_dir) / OTHER_DIR

    # -- where -----------------------------------------------------------------------------------------------------

    def _check_id(self, lora_id: str) -> str:
        if not is_lora_id(lora_id) or lora_id.lower() in (RETIRED, STAGING):
            raise ValueError(f"not a LoRA id: {lora_id!r}")
        return lora_id

    def trained_folder(self, lora_id: str) -> Path | None:
        """The LoRA's folder in the trained-LoRA storage, or None (not a LoRA the app trained)."""
        weights = inside(self.trained, self._check_id(lora_id), f"{lora_id}.safetensors")
        return weights.parent if weights is not None and weights.is_file() else None

    def folder(self, lora_id: str) -> Path:
        """Where the LoRA's sidecar and reference image are: its trained folder, else the app's own folder for it."""
        return self.trained_folder(lora_id) or self._other_folder(self._check_id(lora_id))

    def _other_folder(self, lora_id: str) -> Path:
        """The app's own folder for a LoRA it did not train (see the module for an id no folder can be named after)."""
        folder = inside(self.other, lora_id)
        if folder is not None:
            return folder
        try:
            made = sorted(p for p in self.other.iterdir() if not is_link(p) and p.is_dir())
        except OSError:
            made = []
        found = next((p for p in made if (self._read(p)[0] or {}).get("lora_id") == lora_id), None)
        return found or self.other / f"~{hashlib.sha256(lora_id.encode('utf-8')).hexdigest()[:16]}"

    # -- reading ---------------------------------------------------------------------------------------------------

    def sidecar(self, lora_id: str) -> tuple[dict[str, Any] | None, str]:
        """(the sidecar, SIDECAR_OK) or (None, SIDECAR_MISSING / SIDECAR_UNREADABLE)."""
        data, status = self._read(self.folder(lora_id))
        if data is not None and data.get("lora_id") != lora_id:
            return None, SIDECAR_UNREADABLE
        return data, status

    @staticmethod
    def _read(folder: Path) -> tuple[dict[str, Any] | None, str]:
        """The sidecar in ``folder``, whichever LoRA it names, and how it read."""
        try:
            raw = (folder / SIDECAR).read_text(encoding="utf-8")
        except FileNotFoundError:
            return None, SIDECAR_MISSING
        except OSError:
            return None, SIDECAR_UNREADABLE
        try:
            data = json.loads(raw)
        except ValueError:
            return None, SIDECAR_UNREADABLE
        if not isinstance(data, dict) or data.get("schema") != SCHEMA:
            return None, SIDECAR_UNREADABLE
        return data, SIDECAR_OK

    def header(self, lora_id: str) -> dict[str, str]:
        from i_am_the_director_now.training.export import header_metadata

        folder = self.trained_folder(lora_id)
        return {} if folder is None else header_metadata(folder / f"{lora_id}.safetensors")

    def get(self, lora_id: str | None) -> dict[str, Any] | None:
        """The LoRA's reference image record with its files' paths (``photo_path``, ``crop_path``), verified by SHA-256;
        None without one (no sidecar, no reference in it, or a file changed or gone)."""
        if not lora_id:
            return None
        try:
            data, _ = self.sidecar(lora_id)
            folder = self.folder(lora_id)
        except ValueError:
            return None
        ref = None if data is None else data.get("reference")
        if not isinstance(ref, dict) or not isinstance(ref.get("box"), dict):
            return None
        photo, crop = folder / PHOTO_FILE, folder / CROP_FILE
        try:
            if _sha(photo) != ref.get("photo_sha256") or _sha(crop) != ref.get("crop_sha256"):
                return None
        except OSError:
            return None
        return {**ref, "lora_id": lora_id, "photo_path": photo, "crop_path": crop}

    def file(self, lora_id: str, name: str) -> Path | None:
        """A reference file for serving (the photo or the crop), or None."""
        if name not in (PHOTO_FILE, CROP_FILE) or self.get(lora_id) is None:
            return None
        return self.folder(lora_id) / name

    # -- writing ---------------------------------------------------------------------------------------------------

    def _staging(self, lora_id: str) -> Path:
        base = self.trained if self.trained_folder(lora_id) is not None else self.other
        stage = base / STAGING
        stage.mkdir(parents=True, exist_ok=True)
        return stage

    def _put(self, lora_id: str, name: str, write: Any) -> None:
        """Write one file of the LoRA's folder through the staging folder and rename it into place (same volume)."""
        folder = self.folder(lora_id)
        folder.mkdir(parents=True, exist_ok=True)
        tmp = self._staging(lora_id) / f"{uuid.uuid4().hex}.{name}"
        try:
            write(tmp)
            os.replace(tmp, folder / name)
        finally:
            tmp.unlink(missing_ok=True)

    def write_sidecar(self, lora_id: str, changes: dict[str, Any], *, fill_actor: dict[str, Any] | None = None
                      ) -> dict[str, Any]:  # fmt: skip
        """Merge ``changes`` into the LoRA's sidecar (a new one when missing or unreadable); ``fill_actor``: actor fields
        written only where the sidecar has none. Returns the sidecar written."""
        data, _ = self.sidecar(lora_id)
        data = dict(data or {"schema": SCHEMA, "lora_id": lora_id})
        actor = dict(data.get("actor") or {})
        for key, value in (fill_actor or {}).items():
            if value and not actor.get(key):
                actor[key] = value
        for key, value in changes.items():
            if key == "actor":
                actor.update({k: v for k, v in value.items() if v is not None})
            else:
                data[key] = value
        if actor:
            data["actor"] = actor
        data["updated_at"] = _now()
        text = json.dumps(data, indent=1, ensure_ascii=False) + "\n"
        self._put(lora_id, SIDECAR, lambda tmp: tmp.write_text(text, encoding="utf-8"))
        return data

    def save_reference(self, lora_id: str, row: dict[str, Any], actor_folder: Path, view: str | None, origin: str, *,
                       actor: dict[str, Any] | None = None, extra: dict[str, Any] | None = None,
                       fill_actor: bool = False) -> dict[str, Any]:  # fmt: skip
        """A cropped Cast photo (``row``, its files in ``actor_folder``) as the LoRA's reference image (replacing one),
        then the sidecar (``actor``: its actor fields, written over the sidecar's, or with ``fill_actor`` only where it
        has none; ``extra``: more sidecar fields). Raises BoxRejected when the photo has no crop."""
        if not row.get("crop_file") or not row.get("box_json"):
            raise geo.BoxRejected("choose the photo's box first: the reference image is the photo with its face box")
        face = subject_face(row)
        for name, source in ((PHOTO_FILE, row["file"]), (CROP_FILE, row["crop_file"])):
            self._put(lora_id, name, lambda tmp, s=source: shutil.copyfile(Path(actor_folder) / s, tmp))
        folder = self.folder(lora_id)
        reference = {"origin": origin, "actor_id": row["actor_id"], "photo_id": row["photo_id"], "width": row["width"],
                     "height": row["height"], "box": json.loads(row["box_json"]),
                     "face": None if face is None else face.to_json(), "framing": row.get("framing"),
                     "orientation": row.get("orientation"), "view": view, "crop_width": row.get("crop_width"),
                     "crop_height": row.get("crop_height"), "upscaled": bool(row.get("upscaled")),
                     "photo_sha256": _sha(folder / PHOTO_FILE), "crop_sha256": _sha(folder / CROP_FILE),
                     "saved_at": _now()}  # fmt: skip
        changes = {**(extra or {}), "reference": reference}
        if actor and not fill_actor:
            changes["actor"] = actor
        return self.write_sidecar(lora_id, changes, fill_actor=actor if fill_actor else None)

    # -- detection -------------------------------------------------------------------------------------------------

    def scan(self) -> list[dict[str, Any]]:
        """Every LoRA of the trained-LoRA storage (see the module), id order: its id, the actor it belongs to, the name
        and trigger it records, when it was made, whether it has a reference image and how its sidecar read."""
        try:
            folders = sorted(p for p in self.trained.iterdir() if p.is_dir())
        except OSError:
            return []
        out = []
        deleting = pending_deletes(self.trained)  # W23: deleted on request, waiting for its files: never listed
        for folder in folders:
            lora_id = folder.name
            if not is_lora_id(lora_id) or lora_id.lower() in (RETIRED, STAGING) or lora_id.lower() in deleting or \
                    self.trained_folder(lora_id) is None:  # fmt: skip
                continue
            meta = self.header(lora_id)
            data, status = self.sidecar(lora_id)
            actor = (data or {}).get("actor") or {}
            out.append({
                "lora_id": lora_id,
                "actor_id": actor.get("actor_id") or meta.get("iatdn.actor_id") or None,
                "name": actor.get("name") or meta.get("iatdn.actor_name") or None,
                "trigger": actor.get("trigger") or meta.get("iatdn.trigger") or None,
                "trained_at": (data or {}).get("trained_at") or meta.get("iatdn.created") or None,
                "reference": self.get(lora_id) is not None,
                "sidecar": status,
            })  # fmt: skip
        return out
