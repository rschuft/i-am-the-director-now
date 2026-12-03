"""The cast library: actors defined once, their photos, subject boxes, crops and captions.

The app detects and proposes; the user only corrects:

* **Actor**: a name (the label scenes use; the reference label rules, unique), a trigger generated from the name
  (``cast/triggers.py``), optionally a bound identity LoRA (one of the launch's) or "train one later" (L1b).
* **Photo**: an uploaded image stored as a metadata-free PNG (orientation applied, long side at most
  :data:`MAX_PHOTO_SIDE`) in ``<cast>\\<actor id>\\<photo id>.png``. The face detector (``cast/faces.py``) runs at
  once: with exactly one face its head-and-shoulders box is chosen (zero clicks); with several the user clicks
  one; with none (or no detector) the user draws a box. Any box can be moved, resized, switched to the full-body
  proposal or the other bucket (``cast/geometry.py``).
* **Crop**: the box resized to its bucket (768x448 / 448x768), ``<photo id>.crop-<token>.png``, flagged when
  enlarged; its view kind is detected from the box and the face's landmarks unless the user set one.
* **Caption**: drafted per crop by the CPU director in a background thread (never on a request thread), cached by
  crop SHA-256 (+ director and request revision); a caption the user edited is never overwritten. The trainer's
  caption is ``"<trigger> " + caption``.

The **reference image of the actor's LoRA** (``cast/lora_references.py``, saved with the LoRA) lets an
actor bound to a LoRA join scenes and Generate without a cropped photo of their own (:meth:`CastLibrary.scene_material`);
the actor's own cropped photos win when there are any.

Files live in the cast folder only (outside the media tree, so the media reclaimer never removes them); rows in
SQLite (``persistence/cast.py``). Nothing here logs a name, a caption or a photo path.
"""

from __future__ import annotations

import logging
import os
import queue
import re
import shutil
import threading
import uuid
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote

from PIL import Image

import i_am_the_director_now.domain.references as refs
from i_am_the_director_now import page_errors
from i_am_the_director_now.cast import geometry as geo
from i_am_the_director_now.cast import triggers
from i_am_the_director_now.cast.lora_references import (
    CROP_FILE,
    ORIGIN_CHOSEN,
    ORIGIN_TRAINING,
    PHOTO_FILE,
    PICTURE_KIND,
    VIDEO_KIND,
    best_photo,
    name_from_id,
)
from i_am_the_director_now.domain.types import NotFound, ReferenceView, RuntimeClosed
from i_am_the_director_now.domain.user_error import UserError, words_or_raise
from i_am_the_director_now.media import anchors, cache_policy
from i_am_the_director_now.persistence.cast import CastRows
from i_am_the_director_now.training import dataset as training_set

_log = logging.getLogger("i_am_the_director_now.cast")

RIGHTS_NOTE = ("Cast only people you have the right to use: yourself, people who agreed to it, or fictional "
               "characters.")  # fmt: skip
MAX_PHOTO_SIDE = 4096
MAX_ACTORS = 64
MAX_PHOTOS = 48  # per actor
ACTOR_ID_RE = re.compile(r"^actor_[0-9a-f]{16}$")
PHOTO_ID_RE = re.compile(r"^photo_[0-9a-f]{16}$")
# A crop's token: 16 hex digits (older names have 8 and stay valid).
FILE_RE = re.compile(r"^photo_[0-9a-f]{16}(?:\.crop-(?:[0-9a-f]{8}|[0-9a-f]{16}))?\.png$")
PRIMARY_ORDER = (geo.FACE, geo.THREE_QUARTER, geo.PROFILE, geo.FULL)  # the image a scene's subject slot shows
STATUS_QUEUED, STATUS_DRAFTING = "queued", "drafting"
# W23b (the Owner's decision): an actor given a LoRA that is now a plain video LoRA (no declared role) keeps the
# binding as stored, but it applies neither a strength nor a segment to that LoRA; the Cast says so in plain words.
PLAIN_LORA_STATUS = "now a video LoRA used in every render; set its strength in Settings"
NO_DIRECTOR = ("captions are drafted by the director, whose model is not downloaded yet: the app asks to download it "
               "when a caption is drafted")  # W17: the launch started without the director's model
_STOP = object()


class CastRejected(UserError, ValueError):
    """A cast change cannot be accepted (nothing changed); the message is user-facing."""


@dataclass(frozen=True)
class SceneMaterial:
    """What a scene takes from an actor: its name, primary crop, views and LoRA."""

    actor_id: str
    name: str
    trigger: str
    lora_id: str | None
    primary: Path  # the primary crop
    views: tuple[ReferenceView, ...]  # one crop per view kind (empty with fewer than two kinds)
    face: tuple[float, float, float, float] | None = None  # the actor's face in the primary crop (fractions), if known


def detect_faces(detector: Any, path: Path, unavailable: str | None = None
                 ) -> tuple[list[geo.Face], str | None, str | None]:  # fmt: skip
    """The Cast's detection of one stored picture: ``(faces largest first, detector id, note)``. No detector: no faces
    and ``unavailable`` (why); a failed detection: no faces and a note (the box is then drawn by hand). Used for cast
    photos and for a scene's reference pictures alike."""
    if detector is None:
        return [], None, unavailable
    try:
        with Image.open(path) as opened:
            faces = detector.detect(opened.convert("RGB"))
    except Exception as exc:  # noqa: BLE001 - a failed detection leaves the box to the user
        _log.warning("face detection failed: %s: %s", type(exc).__name__, exc)
        return [], getattr(detector, "model_id", None), "face detection failed on this photo: draw the box by hand"
    return list(faces), getattr(detector, "model_id", None), None


def _json(value: Any) -> str:
    import json

    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _loads(raw: str | None, default: Any) -> Any:
    import json

    return default if raw is None else json.loads(raw)


class CastLibrary:
    def __init__(self, root: Path, store: Any, *, detector: Any = None,
                 detector_factory: Callable[[], Any] | None = None, captioner: Any = None,
                 caption_thread: bool = True) -> None:  # fmt: skip
        self.root = Path(root)
        self.rows = CastRows(store)
        self._lock = threading.RLock()
        self._detector = detector
        self._detector_factory = detector_factory
        self._detector_build = detector_factory  # W16: built again after the detector was downloaded
        self._detector_note: str | None = None if detector is not None or detector_factory is not None else \
            "no face detector in this runtime"  # fmt: skip
        self.captioner = captioner
        self.lora_refs: Any = None  # the LoRAs' sidecars and reference images (cast.lora_references.LoraStore)
        self.picture_refs: Any = None  # W87 (#27): the picture LoRAs' trained folder (a LoraStore of it), or None
        self.removal_scheduled: Any = None  # () -> actor ids whose LoRAs are removed at the next start
        self._queue: queue.Queue[Any] = queue.Queue()
        self._status: dict[str, str] = {}
        self._batch = {"total": 0, "done": 0, "failed": 0}
        self._closed = False
        self._thread: threading.Thread | None = None
        if caption_thread:
            self._thread = threading.Thread(target=self._caption_loop, name="cast-captions", daemon=True)
            self._thread.start()

    # -- lifecycle ----------------------------------------------------------------------------

    def close(self, timeout_s: float = 10.0) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self._queue.put(_STOP)
        if self._thread is not None:
            self._thread.join(timeout_s)

    @property
    def closed(self) -> bool:
        return self._closed

    # -- the detector -------------------------------------------------------------------------

    def detector(self) -> Any:
        """The face detector, built on first use (None with the reason in :meth:`detector_view`)."""
        with self._lock:
            if self._detector is None and self._detector_factory is not None:
                factory, self._detector_factory = self._detector_factory, None
                try:
                    self._detector = factory()
                    self._detector_note = None
                except Exception as exc:  # noqa: BLE001 - the Cast still works: boxes are drawn by hand
                    page_errors.log_failure(_log, "the face detector did not start", exc)
                    self._detector_note = page_errors.page_text(exc, "the face detector did not start")[:300]
            return self._detector

    def rearm_detector(self) -> None:
        """The detector was downloaded (W16): the next use builds it again (a first try failed for want of it)."""
        with self._lock:
            if self._detector is None and self._detector_build is not None:
                self._detector_factory = self._detector_build

    def detect_waiting(self) -> int:
        """The photos no detector looked at and with no box yet get their faces found now (the only face proposed as
        the box, as when a photo is added); returns how many were looked at."""
        if self.detector() is None:
            return 0
        done = 0
        for row in self.rows.photos():
            found = _loads(row["faces_json"], {})
            if found.get("detector") is not None or row["box_json"] is not None:
                continue
            faces, detector_id, note = self._detect(self.path_of(row))
            with self._lock:
                if self.rows.photo(row["photo_id"]) is None:
                    continue  # deleted meanwhile
                self.rows.update_photo(row["photo_id"], {"faces_json": _json(
                    {"detector": detector_id, "faces": [f.to_json() for f in faces], "note": note})})  # fmt: skip
                if len(faces) == 1:
                    self._set_box(row["photo_id"], face=0, framing=geo.HEAD, origin="proposed")
            done += 1
        return done

    def detector_view(self) -> dict[str, Any]:
        det = self.detector()
        if det is None:
            return {"available": False, "model": None, "note": f"No face boxes are proposed: {self._detector_note}. "
                    "Draw each box by hand."}  # fmt: skip
        return {"available": True, "model": getattr(det, "model_id", None), "note": None}

    # -- actors -------------------------------------------------------------------------------

    def _actor_row(self, actor_id: str) -> dict[str, Any]:
        row = self.rows.actor(actor_id) if ACTOR_ID_RE.match(str(actor_id)) else None
        if row is None:
            raise NotFound("no such actor in the cast")
        return row

    def _checked_name(self, name: Any, exclude: str | None = None) -> str:
        try:
            text = refs.checked_label(name)
        except refs.ReferenceRejected as exc:
            raise CastRejected(words_or_raise(exc).replace("a reference label", "an actor's name").replace(
                "a reference needs", "an actor needs")) from None  # fmt: skip
        if any(a["name"].casefold() == text.casefold() and a["actor_id"] != exclude for a in self.rows.actors()):
            raise CastRejected(f"there is already an actor called {text!r}; names tell actors apart in a scene")
        return text

    def create_actor(self, name: str) -> dict[str, Any]:
        with self._lock:
            self._check_open()
            text = self._checked_name(name)
            if len(self.rows.actors()) >= MAX_ACTORS:
                raise CastRejected(f"the cast holds at most {MAX_ACTORS} actors")
            actor_id = f"actor_{uuid.uuid4().hex[:16]}"
            trigger = triggers.generate(text, self.rows.triggers())
            self.rows.insert_actor(actor_id, text, trigger)
            return self.actor_view(actor_id)

    def update_actor(self, actor_id: str, *, name: str | None = None, trigger: str | None = None,
                     lora: Any = ..., lora_training: bool | None = None, loaded: Sequence[str] = ()) -> dict[str, Any]:  # fmt: skip
        """Rename, set the trigger or bind a loaded identity LoRA (``None``: unbind).

        ``lora_training`` is kept for the API's sake only: the L1a "train one later" flag, which nothing ever read
        (no longer shown; training is the Train button, and a finished training binds its LoRA)."""
        with self._lock:
            self._check_open()
            row = self._actor_row(actor_id)
            changes: dict[str, Any] = {}
            if name is not None:
                changes["name"] = self._checked_name(name, exclude=actor_id)
            if trigger is not None:
                try:
                    token = triggers.checked(trigger, self.rows.triggers(exclude=[actor_id]))
                except triggers.TriggerRejected as exc:
                    raise CastRejected(words_or_raise(exc)) from None
                if token != row["trigger"]:
                    changes.update(trigger=token, trigger_origin="edited")
            if lora is not ...:
                if lora is not None:
                    if lora != row["lora_id"] and lora not in loaded:
                        raise CastRejected(f"identity LoRA {lora!r} is not loaded in this launch; the loaded ones are: "
                                           + (", ".join(repr(x) for x in loaded) or "none"))  # fmt: skip
                    owner = next((a for a in self.rows.actors() if a["lora_id"] == lora and a["actor_id"] != actor_id),
                                 None)  # fmt: skip
                    if owner is not None:
                        raise CastRejected(f"identity LoRA {lora!r} is already bound to {owner['name']!r}; a LoRA is "
                                           "one actor's")  # fmt: skip
                changes["lora_id"] = lora
                if lora is not None:
                    changes["lora_training"] = 0
            if lora_training is not None:
                changes["lora_training"] = 1 if lora_training else 0
            self.rows.update_actor(actor_id, changes)
            return self.actor_view(actor_id)

    def bind_trained_lora(self, actor_id: str, lora_id: str) -> dict[str, Any]:
        """Bind a LoRA trained for ``actor_id``, loaded or not (the status says which)."""
        with self._lock:
            self._check_open()
            self._actor_row(actor_id)
            for other in self.rows.actors():
                if other["lora_id"] == lora_id and other["actor_id"] != actor_id:
                    self.rows.update_actor(other["actor_id"], {"lora_id": None})
            self.rows.update_actor(actor_id, {"lora_id": lora_id, "lora_training": 0})
            return self.actor_view(actor_id)

    def bind_picture_lora(self, actor_id: str, lora_id: str | None) -> dict[str, Any]:
        """W87: give the actor a picture LoRA (None: none). A picture LoRA is one actor's: another actor who had it
        has none after this."""
        if lora_id is not None and not refs.is_lora_id(lora_id):
            raise CastRejected("a picture LoRA is named by its LoRA folder name")
        with self._lock:
            self._check_open()
            self._actor_row(actor_id)
            if lora_id is not None:
                for other in self.rows.actors():
                    if other.get("image_lora_id") == lora_id and other["actor_id"] != actor_id:
                        self.rows.update_actor(other["actor_id"], {"image_lora_id": None})
            self.rows.update_actor(actor_id, {"image_lora_id": lora_id})
            return self.actor_view(actor_id)

    def delete_actor(self, actor_id: str) -> str | None:
        """Delete the actor, their photos and folder; returns the id of the LoRA they had (their trained LoRAs are the
        training runner's to delete, ``TrainingRunner.actor_deleted``)."""
        with self._lock:
            self._check_open()
            row = self._actor_row(actor_id)
            for photo in self.rows.photos(actor_id):
                self._status.pop(photo["photo_id"], None)
            self.rows.delete_actor(actor_id)
            folder = self.root / actor_id
            if folder.resolve().is_relative_to(self.root.resolve()) and folder != self.root:
                shutil.rmtree(folder, ignore_errors=True)
            return row["lora_id"] or None

    # -- photos -------------------------------------------------------------------------------

    def _photo_row(self, photo_id: str) -> dict[str, Any]:
        row = self.rows.photo(photo_id) if PHOTO_ID_RE.match(str(photo_id)) else None
        if row is None:
            raise NotFound("no such photo in the cast")
        return row

    def path_of(self, row: dict[str, Any], key: str = "file") -> Path:
        return self.root / row["actor_id"] / row[key]

    def add_photo(self, actor_id: str, source: Path) -> dict[str, Any]:
        """Store one uploaded photo, detect its faces and, with exactly one, choose its box (raises AnchorError)."""
        with self._lock:
            self._check_open()
            self._actor_row(actor_id)
            if len(self.rows.photos(actor_id)) >= MAX_PHOTOS:
                raise CastRejected(f"an actor has at most {MAX_PHOTOS} photos")
        photo_id = f"photo_{uuid.uuid4().hex[:16]}"
        folder = self.root / actor_id
        folder.mkdir(parents=True, exist_ok=True)
        dest = folder / f"{photo_id}.png"
        image = anchors.normalize_reference(Path(source), dest, max_side=MAX_PHOTO_SIDE)
        faces, detector_id, note = self._detect(dest)
        found = {"detector": detector_id, "faces": [f.to_json() for f in faces], "note": note}
        with self._lock:
            try:
                self._actor_row(actor_id)
            except KeyError:
                dest.unlink(missing_ok=True)
                raise
            self.rows.insert_photo({"photo_id": photo_id, "actor_id": actor_id, "file": dest.name,
                                    "sha256": image.sha256, "width": image.width, "height": image.height,
                                    "faces_json": _json(found)})  # fmt: skip
            if len(faces) == 1:
                self._set_box(photo_id, face=0, framing=geo.HEAD, origin="proposed")
            return self.photo_view(photo_id)

    # -- the reference image of the actor's LoRA ----------------------------------------------

    def lora_reference(self, lora_id: str | None) -> dict[str, Any] | None:
        """The LoRA's reference image record (with ``photo_path`` / ``crop_path``), or None."""
        return None if self.lora_refs is None else self.lora_refs.get(lora_id)

    def set_lora_reference(self, actor_id: str, photo_id: str) -> dict[str, Any]:
        """Make the actor's cropped photo ``photo_id`` the reference image of the actor's bound LoRA (replacing one);
        returns the actor's view (raises KeyError / :class:`CastRejected`)."""
        with self._lock:
            self._check_open()
            actor = self._actor_row(actor_id)
            row = self._photo_row(photo_id)
            if row["actor_id"] != actor_id:
                raise NotFound("no such photo in the cast")
            if self.lora_refs is None:
                raise CastRejected("LoRA reference images are not available in this runtime")
            if not actor["lora_id"]:
                raise CastRejected(f"{actor['name']} has no LoRA: a reference image is saved with a LoRA")
            if not row["crop_file"] or not row["box_json"]:
                raise CastRejected("choose the photo's box first: the reference image is the photo with its face box")
            try:
                self.lora_refs.save_reference(actor["lora_id"], row, self.root / actor_id, self._view_kind(row),
                                              ORIGIN_CHOSEN, actor=self._sidecar_actor(actor), fill_actor=True)  # fmt: skip
            except geo.BoxRejected as exc:
                raise CastRejected(words_or_raise(exc)) from None
            return self.actor_view(actor_id)

    @staticmethod
    def _sidecar_actor(actor: dict[str, Any]) -> dict[str, Any]:
        return {"actor_id": actor["actor_id"], "name": actor["name"], "trigger": actor["trigger"]}

    def save_training_reference(self, actor_id: str, lora_id: str, photo_ids: Sequence[str],
                                extra: dict[str, Any] | None = None) -> dict[str, Any] | None:  # fmt: skip
        """At the end of a training: the new LoRA's sidecar (the actor, ``extra``: when and on what it was trained) with
        one of the photos it trained on (``photo_ids``; ``lora_references.best_photo``) as its reference image; the
        sidecar alone when none of them is still cropped. Returns the sidecar (None without a store)."""
        if self.lora_refs is None:
            return None
        with self._lock:
            actor = self._actor_row(actor_id)
            wanted = set(photo_ids)
            rows = [p for p in self.rows.photos(actor_id) if p["photo_id"] in wanted]
            best = best_photo(rows, self._view_kind)
            if best is None:
                return self.lora_refs.write_sidecar(lora_id, {**(extra or {}), "actor": self._sidecar_actor(actor)})
            return self.lora_refs.save_reference(lora_id, best, self.root / actor_id, self._view_kind(best),
                                                 ORIGIN_TRAINING, actor=self._sidecar_actor(actor), extra=extra)  # fmt: skip

    # -- LoRAs without an actor ---------------------------------------------------------------

    def orphan_loras(self) -> list[dict[str, Any]]:
        """The trained LoRAs on disk no actor is bound to (``LoraStore.scan``), except those of an actor deleted on
        purpose (their removal is scheduled for the next start): each with its id, its ``kind`` (W87, #27: ``video``,
        or ``picture`` for a LoRA of :attr:`picture_refs` no actor's ``image_lora_id`` names), the name and trigger it
        records, whether it has a reference image (and its URL; a picture LoRA has none), the existing actor it belongs
        to, if any (then it is bound in that actor's LoRA list rather than restored), and ``restores_with``: the one LoRA
        of the other kind without an actor that was trained for the same actor, which Restore actor brings back with it
        (None: none, or more than one)."""
        if self.lora_refs is None:
            return []
        scheduled = set(self.removal_scheduled() if callable(self.removal_scheduled) else ())
        actors = {a["actor_id"]: a for a in self.rows.actors()}
        out = []
        stores = ((VIDEO_KIND, self.lora_refs, "lora_id"), (PICTURE_KIND, self.picture_refs, "image_lora_id"))
        for kind, store, key in stores:
            if store is None:
                continue
            bound = {a.get(key) for a in actors.values() if a.get(key)}
            for entry in store.scan():
                if entry["lora_id"] in bound or (entry["actor_id"] and entry["actor_id"] in scheduled):
                    continue
                owner = actors.get(entry["actor_id"]) if entry["actor_id"] else None
                reference = self._reference_json(entry["lora_id"]) if kind == VIDEO_KIND else None
                out.append({**entry, "kind": kind, "reference": reference,
                            "owner": None if owner is None else {"actor_id": owner["actor_id"], "name": owner["name"]},
                            "restore_name": entry["name"] or name_from_id(entry["lora_id"])})  # fmt: skip
        for entry in out:
            others = [e for e in out if e["kind"] != entry["kind"] and entry["actor_id"] and e["owner"] is None
                      and e["actor_id"] == entry["actor_id"]] if entry["owner"] is None else []  # fmt: skip
            entry["restores_with"] = others[0]["lora_id"] if len(others) == 1 else None
        return out

    def restore_lora_actor(self, lora_id: str, loaded: Sequence[str] = ()) -> dict[str, Any]:
        """"Restore actor" (raises KeyError / :class:`CastRejected`): a new actor from a LoRA without one - its recorded
        name (a free one: a number is added when taken) and trigger (when usable and free; else one is generated), its
        reference image as the actor's photo with the recorded face box, and the LoRA bound. W87 (#27): a picture LoRA
        is bound as the actor's picture LoRA, and the LoRA it ``restores_with`` (the other kind, trained for the same
        actor) is bound with it, so the actor comes back once with both; the name, the trigger and the reference image
        are then the video LoRA's. A LoRA whose actor is in the cast is not restored (a video LoRA is bound in their
        LoRA list; a picture LoRA comes only from a training)."""
        orphans = self.orphan_loras()
        entry = next((e for e in orphans if e["lora_id"] == lora_id), None)
        if entry is None:
            raise NotFound("no such LoRA without an actor")
        if entry["owner"] is not None:
            owner = entry["owner"]["name"]
            if entry["kind"] == PICTURE_KIND:
                raise CastRejected(f"this picture LoRA belongs to {owner}: an actor's picture LoRA comes only from "
                                   "their training")  # fmt: skip
            raise CastRejected(f"this LoRA belongs to {owner}: bind it in their LoRA list")
        partner = next((e for e in orphans if e["lora_id"] == entry["restores_with"]), None)
        chosen = [entry] if partner is None else [entry, partner]
        video = next((e for e in chosen if e["kind"] == VIDEO_KIND), None)
        picture = next((e for e in chosen if e["kind"] == PICTURE_KIND), None)
        main = video or entry
        name = main["restore_name"]
        with self._lock:
            taken = {a["name"].casefold() for a in self.rows.actors()}
            candidate, n = name, 1
            while candidate.casefold() in taken:
                n += 1
                candidate = f"{name} {n}"
            actor_id = self.create_actor(candidate)["actor_id"]
            if main["trigger"]:
                try:
                    token = triggers.checked(main["trigger"], self.rows.triggers(exclude=[actor_id]))
                    self.rows.update_actor(actor_id, {"trigger": token, "trigger_origin": "edited"})
                except triggers.TriggerRejected:
                    pass  # the generated trigger stays (the LoRA's own trigger is what the prompts use)
            if video is not None:
                self.bind_trained_lora(actor_id, video["lora_id"])
            if picture is not None:
                self.bind_picture_lora(actor_id, picture["lora_id"])
        ref = None if video is None else self.lora_reference(video["lora_id"])
        if ref is not None:
            photo = self.add_photo(actor_id, ref["photo_path"])
            try:
                self.set_box(photo["photo_id"], box=ref["box"], orientation=ref.get("orientation"),
                             framing=ref.get("framing"))  # fmt: skip
            except CastRejected:
                pass  # the detector's own proposal (or none: the box is drawn by hand) stays
        return self.actor_view(actor_id, loaded)

    def _reference_json(self, lora_id: str | None) -> dict[str, Any] | None:
        ref = self.lora_reference(lora_id)
        if ref is None:
            return None
        base = f"/lora-references/{quote(str(lora_id))}"
        # Each file's URL carries that file's content tag (the route serves it immutable only under it):
        # a LoRA id can come back with another image (a replaced reference, a reset, another install).
        url = cache_policy.versioned(f"{base}/{PHOTO_FILE}", ref["photo_sha256"])
        crop_url = cache_policy.versioned(f"{base}/{CROP_FILE}", ref["crop_sha256"])
        return {"lora_id": lora_id, "origin": ref.get("origin"), "photo_id": ref.get("photo_id"),
                "actor_id": ref.get("actor_id"), "url": url, "crop_url": crop_url,
                "width": ref.get("width"), "height": ref.get("height"), "crop_width": ref.get("crop_width"),
                "crop_height": ref.get("crop_height"), "photo_sha256": ref.get("photo_sha256"),
                "view": ref.get("view"), "upscaled": ref.get("upscaled")}  # fmt: skip

    def _detect(self, path: Path) -> tuple[list[geo.Face], str | None, str | None]:
        return detect_faces(self.detector(), path, self._detector_note)

    @staticmethod
    def faces_of(row: dict[str, Any]) -> list[geo.Face]:
        return [geo.Face.from_json(f) for f in _loads(row["faces_json"], {}).get("faces", [])]

    def set_box(self, photo_id: str, *, face: int | None = None, framing: str | None = None,
                orientation: str | None = None, box: dict[str, Any] | None = None) -> dict[str, Any]:  # fmt: skip
        """Choose or correct a photo's subject box: a face (its proposal), a framing, a bucket, or a drawn box."""
        with self._lock:
            self._check_open()
            self._photo_row(photo_id)
            self._set_box(photo_id, face=face, framing=framing, orientation=orientation, box=box, origin="user")
            return self.photo_view(photo_id)

    def _set_box(self, photo_id: str, *, face: int | None = None, framing: str | None = None,
                 orientation: str | None = None, box: dict[str, Any] | None = None, origin: str) -> None:  # fmt: skip
        row = self._photo_row(photo_id)
        width, height = row["width"], row["height"]
        faces = self.faces_of(row)
        current = None if row["box_json"] is None else geo.Box.from_json(_loads(row["box_json"], {}))
        if framing == geo.BODY and orientation == geo.LANDSCAPE:
            raise CastRejected(geo.BODY_IS_PORTRAIT)
        if framing is None and orientation == geo.LANDSCAPE and row["framing"] == geo.BODY:
            framing = geo.HEAD  # a 768x448 crop asked of a full body is a head-and-shoulders crop
        framing = framing or row["framing"] or geo.HEAD
        if framing not in geo.FRAMINGS:
            raise CastRejected(f"a framing is one of {', '.join(geo.FRAMINGS)}")
        if orientation is not None and orientation not in geo.ORIENTATIONS:
            raise CastRejected(f"a crop is {' or '.join(geo.ORIENTATIONS)}")
        if face is not None and not 0 <= face < len(faces):
            raise CastRejected("no such face in this photo")
        drawn = None
        if box is not None:
            try:
                drawn = geo.Box.from_json(box)
            except (KeyError, TypeError, ValueError):
                raise CastRejected("a box is {x, y, w, h} in photo pixels") from None
        try:  # the Cast's box rules (shared with a scene reference's person pick)
            chosen, kind, framing, subject = geo.choose_box(
                faces, width, height, framing=framing, orientation=orientation, face=face, drawn=drawn,
                current=current, current_orientation=row["orientation"])  # fmt: skip
        except geo.BoxRejected as exc:
            raise CastRejected(words_or_raise(exc)) from None
        plan = geo.crop_plan(chosen, kind)
        crop_name, crop_sha = self._write_crop(row, chosen, plan.size)
        changes: dict[str, Any] = {
            "box_json": _json(chosen.to_json()), "box_origin": origin, "framing": framing, "orientation": kind,
            "crop_file": crop_name, "crop_sha256": crop_sha, "crop_width": plan.size[0], "crop_height": plan.size[1],
            "upscaled": 1 if plan.upscaled else 0,
        }  # fmt: skip
        # The view follows the crop's framing (one source of truth, geometry.view_of): a full body is the
        # full view; the user's angle is kept only while the crop stays head and shoulders.
        if framing == geo.BODY:
            changes.update(view=geo.FULL, view_origin="detected")
        elif row["view_origin"] != "user" or row["framing"] != geo.HEAD or row["view"] not in geo.ANGLES:
            changes.update(view=geo.view_kind(subject, geo.HEAD, True), view_origin="detected")
        if row["caption_origin"] != "edited" and crop_sha != row["crop_sha256"]:
            changes.update(caption=None, caption_origin=None, caption_error=None)
        self.rows.update_photo(photo_id, changes)
        if row["crop_file"] and row["crop_file"] != crop_name:
            (self.root / row["actor_id"] / row["crop_file"]).unlink(missing_ok=True)
        if row["caption_origin"] != "edited" and crop_sha != row["crop_sha256"]:
            self._enqueue(photo_id)

    def _write_crop(self, row: dict[str, Any], box: geo.Box, size: tuple[int, int]) -> tuple[str, str]:
        with Image.open(self.path_of(row)) as opened:
            crop = opened.convert("RGB").crop((box.x, box.y, box.x + box.w, box.y + box.h))
            crop = crop.resize(size, Image.Resampling.LANCZOS)
        # 64 random bits (was 32), so a crop's name, served immutable, is never reused with other pixels.
        name = f"{row['photo_id']}.crop-{uuid.uuid4().hex[:16]}.png"
        sha, _ = anchors._write_png_once(crop.tobytes(), crop.size, self.root / row["actor_id"] / name)
        return name, sha

    def update_photo(self, photo_id: str, *, caption: str | None = None, view: str | None = None) -> dict[str, Any]:
        """The user's caption (an empty one asks for a new draft) or view kind for a photo.

        The view and the framing are one choice. ``full`` makes the crop the full-body crop (as the Full
        body button does); an angle of a full-body crop makes it a head-and-shoulders crop with that angle."""
        with self._lock:
            self._check_open()
            row = self._photo_row(photo_id)
            changes: dict[str, Any] = {}
            if view is not None:
                if view not in geo.VIEW_KINDS:
                    raise CastRejected(f"a view is one of {', '.join(geo.VIEW_KINDS)}")
                framing = geo.BODY if view == geo.FULL else geo.HEAD
                if framing != row["framing"] or not row["crop_file"]:
                    if row["box_json"] is None:
                        raise CastRejected("choose the photo's box first: the view is the crop's")
                    self._set_box(photo_id, framing=framing, origin="user")
                    row = self._photo_row(photo_id)
                if view != geo.FULL:
                    changes.update(view=view, view_origin="user")
            redraft = False
            if caption is not None:
                text = " ".join(caption.split())
                if len(text) > 1000 or any(ch in text for ch in "<>{}"):
                    raise CastRejected("a caption is at most 1000 characters without <>{}")
                if text:
                    changes.update(caption=text, caption_origin="edited", caption_error=None)
                else:
                    changes.update(caption=None, caption_origin=None, caption_error=None)
                    redraft = True
            self.rows.update_photo(photo_id, changes)
            if redraft and row["crop_sha256"]:
                self._enqueue(photo_id)
            return self.photo_view(photo_id)

    def redraft(self, photo_id: str) -> dict[str, Any]:
        """Discard the photo's caption (even an edited one) and draft a new one."""
        with self._lock:
            self._check_open()
            row = self._photo_row(photo_id)
            if not row["crop_sha256"]:
                raise CastRejected("choose the photo's box first: captions describe its crop")
            self.rows.update_photo(photo_id, {"caption": None, "caption_origin": None, "caption_error": None})
            self._enqueue(photo_id, cached=False)
            return self.photo_view(photo_id)

    def remove_photo(self, photo_id: str) -> None:
        with self._lock:
            self._check_open()
            row = self._photo_row(photo_id)
            self.rows.delete_photo(photo_id)
            self._status.pop(photo_id, None)
            for key in ("file", "crop_file"):
                if row[key]:
                    (self.root / row["actor_id"] / row[key]).unlink(missing_ok=True)

    def file(self, actor_id: str, name: str) -> tuple[Path, str] | None:
        """A stored photo or crop (``(path, sha256)``) for serving, or None."""
        if not ACTOR_ID_RE.match(actor_id) or not FILE_RE.match(name):
            return None
        photo_id = name.split(".", 1)[0]
        row = self.rows.photo(photo_id)
        if row is None or row["actor_id"] != actor_id:
            return None
        if name == row["file"]:
            sha = row["sha256"]
        elif name == row["crop_file"]:
            sha = row["crop_sha256"]
        else:
            return None
        path = self.root / actor_id / name
        return (path, sha) if path.is_file() else None

    # -- captions -----------------------------------------------------------------------------

    def _enqueue(self, photo_id: str, *, cached: bool = True) -> None:
        if self.captioner is None or self._closed:
            return
        if self._status.get(photo_id) == STATUS_QUEUED:
            return
        if not self._status:
            self._batch = {"total": 0, "done": 0, "failed": 0}
        self._status[photo_id] = STATUS_QUEUED
        self._batch["total"] += 1
        self._queue.put((photo_id, cached))

    def _previous_caption(self, actor_id: str, photo_id: str) -> str | None:
        for photo in self.rows.photos(actor_id):
            if photo["photo_id"] != photo_id and photo["caption"]:
                return photo["caption"]
        return None

    def _caption_loop(self) -> None:
        while True:
            item = self._queue.get()
            if item is _STOP:
                return
            photo_id, cached = item
            try:
                self._caption_one(photo_id, cached)
            except Exception as exc:  # noqa: BLE001 - one failed draft never stops the queue
                _log.warning("caption draft failed: %s", type(exc).__name__)
                with self._lock:
                    self._batch["failed"] += 1
            finally:
                with self._lock:
                    if self._status.pop(photo_id, None) is not None:
                        self._batch["done"] += 1

    def _caption_one(self, photo_id: str, cached: bool) -> None:
        with self._lock:
            if self._closed:
                return
            row = self.rows.photo(photo_id)
            if row is None or not row["crop_sha256"] or row["caption_origin"] == "edited":
                return
            self._status[photo_id] = STATUS_DRAFTING
            crop, crop_sha = self.path_of(row, "crop_file"), row["crop_sha256"]
            previous = self._previous_caption(row["actor_id"], photo_id)
        key = getattr(self.captioner, "caption_key", None)
        text = None
        if cached and key is not None:
            director_id, request_sha = key()
            text = self.rows.caption(crop_sha, director_id, request_sha)
        error = None
        drafted = None
        if text is None:
            result = self.captioner.caption_image(crop, previous)
            text, error = result.text, result.failure
            drafted = result if text is not None else None
        with self._lock:
            now = self.rows.photo(photo_id)
            if drafted is not None and now is not None:  # W28b: never a draft for a photo deleted meanwhile
                self.rows.save_caption(crop_sha, drafted.director_id, drafted.request_sha256, text)
            if now is None or now["crop_sha256"] != crop_sha or now["caption_origin"] == "edited":
                return  # changed meanwhile: its own draft is queued (or the user's words win)
            if text is not None:
                self.rows.update_photo(photo_id, {"caption": text, "caption_origin": "drafted", "caption_error": None})
            else:
                _log.warning("caption draft failed: %s", error)
                said = page_errors.stored_words(error)
                self.rows.update_photo(photo_id, {"caption_error": f"no caption drafted{f' ({said})' if said else ''}"[:300]})
                self._batch["failed"] += 1

    def draft_waiting(self) -> int:
        """W17: the director started after its model was downloaded: every photo whose crop has no caption yet (not the
        user's, not a portrait) gets its draft now. Returns how many were queued."""
        with self._lock:
            if self.captioner is None or self._closed:
                return 0
            waiting = [row["photo_id"] for row in self.rows.photos()
                       if row["crop_sha256"] and not row["caption"] and row["caption_origin"] != "edited"]
            for photo_id in waiting:
                self._enqueue(photo_id)
            return len(waiting)

    def captions_view(self) -> dict[str, Any]:
        with self._lock:
            pending = len(self._status)
            batch = dict(self._batch)
        return {"pending": pending, "batch": batch["total"] if pending else 0,
                "done": batch["done"] if pending else 0, "available": self.captioner is not None,
                "note": None if self.captioner is not None else NO_DIRECTOR}  # fmt: skip

    def wait_captions(self, timeout_s: float) -> bool:
        """Block until no caption is queued or drafting (tests; the UI polls)."""
        import time

        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            with self._lock:
                if not self._status:
                    return True
            threading.Event().wait(0.02)
        return False

    # -- views --------------------------------------------------------------------------------

    def photo_view(self, photo_id: str, trigger: str | None = None) -> dict[str, Any]:
        row = self._photo_row(photo_id)
        if trigger is None:
            trigger = self._actor_row(row["actor_id"])["trigger"]
        return self._photo_json(row, trigger)

    def _photo_json(self, row: dict[str, Any], trigger: str) -> dict[str, Any]:
        found = _loads(row["faces_json"], {})
        box = None if row["box_json"] is None else _loads(row["box_json"], {})
        status = self._status.get(row["photo_id"])
        crop = None
        if row["crop_file"]:
            crop = {"url": f"/cast/{row['actor_id']}/{row['crop_file']}", "sha256": row["crop_sha256"],
                    "width": row["crop_width"], "height": row["crop_height"]}  # fmt: skip
        caption_status = status or ("failed" if row["caption_error"] else "done" if row["caption"] else None)
        return {
            "photo_id": row["photo_id"], "actor_id": row["actor_id"], "position": row["position"],
            "url": f"/cast/{row['actor_id']}/{row['file']}", "sha256": row["sha256"], "width": row["width"],
            "height": row["height"], "faces": found.get("faces", []), "detector": found.get("detector"),
            "detector_note": found.get("note"), "box": box, "box_origin": row["box_origin"], "framing": row["framing"],
            "orientation": row["orientation"], "crop": crop, "upscaled": bool(row["upscaled"]),
            "upscale_note": "The box is under 448 px on its short side: the crop is enlarged and may look soft."
            if row["upscaled"] else None,
            "view": self._view_kind(row), "view_origin": row["view_origin"], "caption": row["caption"],
            "caption_origin": row["caption_origin"], "caption_status": caption_status,
            "caption_error": row["caption_error"],
            "training_caption": f"{trigger} {row['caption']}" if row["caption"] else None,
        }  # fmt: skip

    def actor_view(self, actor_id: str, loaded: Sequence[str] = ()) -> dict[str, Any]:
        row = self._actor_row(actor_id)
        return self._actor_json(row, self.rows.photos(actor_id), loaded)

    def _actor_json(self, row: dict[str, Any], photos: list[dict[str, Any]], loaded: Sequence[str],
                    plain: Collection[str] = ()) -> dict[str, Any]:  # fmt: skip
        items = [self._photo_json(p, row["trigger"]) for p in photos]
        if row["lora_id"] and row["lora_id"] in plain:  # W23b: kept as stored, never applied: a plain video LoRA now
            lora_status = f"{row['lora_id']}: {PLAIN_LORA_STATUS}"
        elif row["lora_id"]:
            lora_status = f"bound {row['lora_id']}" + ("" if row["lora_id"] in loaded else " (not loaded now)")
        else:  # the "training later" flag did nothing, so it is no state
            lora_status = "none"
        kinds = sorted({self._view_kind(p) for p in photos if p["crop_file"]}, key=geo.VIEW_KINDS.index)
        ready = sum(1 for p in photos if p["crop_file"])
        reference = self._reference_json(row["lora_id"])
        return {
            "actor_id": row["actor_id"], "name": row["name"], "trigger": row["trigger"],
            "trigger_origin": self._trigger_origin(row), "lora_id": row["lora_id"],
            "image_lora_id": row.get("image_lora_id"),  # W87: the actor's picture LoRA (None: none)
            "lora_loaded": row["lora_id"] in loaded if row["lora_id"] else None,
            "lora_plain": bool(row["lora_id"]) and row["lora_id"] in plain,
            "lora_training": bool(row["lora_training"]), "lora_status": lora_status, "photos": items,
            "ready": ready, "views": kinds,
            "training_set": training_set.readiness(photos),  # photos ready to train / needed
            # The bound LoRA's reference image (None: none, or no LoRA), what a scene takes from the actor
            # ("photos": their own cropped photos win; "lora_reference": the LoRA's image; None: nothing yet).
            "lora_reference": reference,
            "scene_image": "photos" if ready else "lora_reference" if reference is not None else None,
            "can_join": bool(ready or reference is not None),
        }  # fmt: skip

    def _trigger_origin(self, row: dict[str, Any]) -> str:
        """``generated`` / ``edited`` as stored, or ``lora`` (W4) when the actor's trigger is the one its bound LoRA
        was trained with (its header's ``iatdn.trigger``): a restored actor's trigger is the LoRA's own, never an edit
        (stored as ``edited`` all the same: a trigger set from outside the name stays as it is)."""
        lora_id = row["lora_id"]
        if not lora_id or self.lora_refs is None:
            return row["trigger_origin"]
        try:
            own = self.lora_refs.header(lora_id).get("iatdn.trigger")
        except (OSError, ValueError):
            own = None
        return "lora" if own and own == row["trigger"] else row["trigger_origin"]

    def view(self, loaded: Sequence[str] = (), *, plain: Collection[str] = ()) -> dict[str, Any]:
        """The Cast screen: every actor with its photos, the detector, caption progress and the limits."""
        # Caption progress first: a draft that lands while the rows are read still counts as pending, so the screen
        # polls once more (read after the rows, it could report nothing pending over a row read before the draft).
        captions = self.captions_view()
        photos: dict[str, list[dict[str, Any]]] = {}
        for p in self.rows.photos():
            photos.setdefault(p["actor_id"], []).append(p)
        actors = [self._actor_json(a, photos.get(a["actor_id"], []), loaded, plain) for a in self.rows.actors()]
        return {
            "actors": actors, "note": RIGHTS_NOTE, "detector": self.detector_view(), "captions": captions,
            "view_kinds": [{"kind": k, "label": geo.VIEW_LABELS[k]} for k in geo.VIEW_KINDS],
            "buckets": {k: {"width": w, "height": h} for k, (w, h) in geo.BUCKETS.items()},
            "limits": {"actors": MAX_ACTORS, "photos": MAX_PHOTOS, "name_chars": refs.MAX_LABEL_CHARS,
                       "image_bytes": anchors.MAX_UPLOAD_BYTES, "upscale_side": geo.UPSCALE_SIDE},
        }  # fmt: skip

    # -- scenes -------------------------------------------------------------------------------

    def scene_material(self, actor_id: str) -> SceneMaterial:
        """What a scene's subject slot takes from an actor (raises KeyError / :class:`CastRejected`)."""
        with self._lock:
            row = self._actor_row(actor_id)
            crops = [p for p in self.rows.photos(actor_id)
                     if p["crop_file"] and (self.root / actor_id / p["crop_file"]).is_file()]  # fmt: skip
            if not crops:
                # No cropped photo of their own: the bound LoRA's reference image, when it has one.
                ref = self.lora_reference(row["lora_id"])
                if ref is not None:
                    return SceneMaterial(row["actor_id"], row["name"], row["trigger"], row["lora_id"], ref["crop_path"], ())
                raise CastRejected(f"{row['name']!r} has no cropped photo yet: add a photo and choose its box in the Cast"
                                   + (" (or a reference image for its LoRA)" if row["lora_id"] else ""))  # fmt: skip
            rank = {kind: i for i, kind in enumerate(PRIMARY_ORDER)}
            primary = min(crops, key=lambda p: (rank.get(self._view_kind(p), len(rank)), p["position"]))
            views: list[ReferenceView] = []
            for kind in geo.VIEW_KINDS:
                first = next((p for p in crops if self._view_kind(p) == kind), None)
                if first is not None:
                    views.append(ReferenceView(kind, os.path.realpath(self.path_of(first, "crop_file")),
                                               first["crop_sha256"]))  # fmt: skip
            several = len(views) >= 2
            return SceneMaterial(row["actor_id"], row["name"], row["trigger"], row["lora_id"],
                                 self.path_of(primary, "crop_file"), tuple(views) if several else (),
                                 face=self._crop_face(primary))  # fmt: skip

    def _crop_face(self, row: dict[str, Any]) -> tuple[float, float, float, float] | None:
        """The face a photo's box holds, in fractions of its crop (``x, y, w, h``); None: no box or no face in it."""
        if row["box_json"] is None:
            return None
        box = geo.Box.from_json(_loads(row["box_json"], {}))
        face = geo.face_in(box, self.faces_of(row))
        if face is None or box.w <= 0 or box.h <= 0:
            return None
        return ((face.x - box.x) / box.w, (face.y - box.y) / box.h, face.w / box.w, face.h / box.h)

    # -- internals ----------------------------------------------------------------------------

    def _view_kind(self, row: dict[str, Any]) -> str | None:
        """A photo's view kind as its crop is (``geometry.view_of``); None before it has a crop."""
        if not row["crop_file"]:
            return row["view"]
        if row["framing"] == geo.BODY or row["view"] in geo.ANGLES:
            return geo.view_of(row["framing"], row["view"], None)
        box = None if row["box_json"] is None else geo.Box.from_json(_loads(row["box_json"], {}))
        return geo.view_of(row["framing"], row["view"], None if box is None else geo.face_in(box, self.faces_of(row)))

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeClosed("the cast is closed")
