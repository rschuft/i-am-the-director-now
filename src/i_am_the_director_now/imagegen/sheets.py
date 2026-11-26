"""The actors' reference sheets (post-S13 L1c): their views, the composed card, what the user used.

* **Views.** A finished view (``imagegen/jobs.py``) is stored in the actor's cast folder as
  ``sheet-<kind>-<8 hex>.png`` (the PNG the model wrote, unchanged) with its row (``persistence/sheets.py``):
  ``proposed``, its seed, attempt, prompt and what made it. A redo replaces the view and its file. **Use** marks a
  view ``accepted``; **Use all** marks every view the actor has (the one action a sheet needs).
* **The card.** Whenever all five views exist, the card is composed from them (``imagegen/sheet.py``) as
  ``sheet-card-<8 hex>.png``: a ``draft`` until every view is used, then ``accepted``. Redoing a used view makes the
  card a draft again until the new view is used.
* **Scenes.** Only an accepted card is used: References -> Add actor sends it as the subject's reference sheet for
  Ingredients (``cast/library.py`` ``SceneMaterial.sheet``).
* **Sources (post-S13 C2b).** The job's candidates are all of the actor's cropped photos (:meth:`SheetLibrary.sources`:
  the stored photo, its subject box and the face in it). Each view shows the photos it was made from (the crop's
  thumbnail, the role, whether the user picked it, how much it was enlarged and the "low detail source" flag) from its
  record; a photo removed since is shown as removed. Post-S13 C2f: and whether the photos were cut out
  (``sources_mode``; a view made before C2f was made from the photos as they are).
* **Outfit (post-S13 C2g).** Each view records the outfit text it was made with (``outfit``; None: the photos'
  clothes, as every view made before C2g); the sheet's ``outfit`` is the one all its made views share, and
  ``outfit_mixed`` says when they differ (a view made again in another outfit).

Everything is kept beside the actor's photos (``<cast>\\<actor id>\\``), so deleting the actor removes it (the rows
go with the actor's row). Nothing here logs a name or a path.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import threading
import uuid
from pathlib import Path
from typing import Any

from PIL import Image

from i_am_the_director_now.cast import geometry as geo
from i_am_the_director_now.imagegen import recipe, sources
from i_am_the_director_now.imagegen import sheet as cards
from i_am_the_director_now.persistence.cast import CastRows
from i_am_the_director_now.persistence.sheets import SheetRows

ACTOR_ID_RE = re.compile(r"^actor_[0-9a-f]{16}$")
# A view's or card's token: 16 hex digits since post-S13 MC1 (8 before; such names stay valid).
FILE_RE = re.compile(r"^sheet-(face|front|three_quarter|side|back|card)-(?:[0-9a-f]{8}|[0-9a-f]{16})\.png$")
CARD = "card"


class SheetChangeRejected(ValueError):
    """A sheet change cannot be made; the message is user-facing."""


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class SheetLibrary:
    def __init__(self, root: Path, store: Any) -> None:
        self.root = Path(root)
        self.rows = SheetRows(store)
        self.cast_rows = CastRows(store)
        self._lock = threading.RLock()

    # -- what the job needs (jobs.SheetSink) ---------------------------------------------------------

    def actor_name(self, actor_id: str) -> str:
        row = self.cast_rows.actor(actor_id) if ACTOR_ID_RE.match(str(actor_id)) else None
        if row is None:
            raise KeyError(actor_id)
        return str(row["name"])

    def actor_folder(self, actor_id: str) -> Path:
        if not ACTOR_ID_RE.match(str(actor_id)):
            raise KeyError(actor_id)
        return self.root / actor_id

    def sources(self, actor_id: str) -> list[sources.SourcePhoto]:
        """The actor's cropped photos, each with its stored photo, subject box and face (post-S13 C2b)."""
        import json

        out = []
        for photo in self.cast_rows.photos(actor_id):
            if not photo["crop_file"] or not photo["box_json"]:
                continue
            path = self.root / actor_id / photo["file"]
            if not path.is_file() or not (self.root / actor_id / photo["crop_file"]).is_file():
                continue
            box = geo.Box.from_json(json.loads(photo["box_json"]))
            face = sources.subject_face(photo["faces_json"], box)
            view = geo.view_of(photo["framing"], photo["view"], face)  # post-S13 C2e: the crop's framing decides
            out.append(sources.SourcePhoto(photo["photo_id"], int(photo["position"]), view, path, box, face))
        return out

    def scene_sources(self, actor_id: str) -> list[sources.SourcePhoto]:
        """Post-S13 P3: the pictures Generate may take of the actor: their cropped photos (they win), else the
        reference image of their bound LoRA (``cast/lora_references.py``), as one source."""
        own = self.sources(actor_id)
        if own:
            return own
        actor = self.cast_rows.actor(actor_id)
        refs = getattr(self, "lora_refs", None)
        ref = None if actor is None or refs is None else refs.get(actor["lora_id"])
        if ref is None:
            return []
        box = geo.Box.from_json(ref["box"])
        face = None if ref.get("face") is None else geo.Face.from_json(ref["face"])
        view = geo.view_of(ref.get("framing"), ref.get("view"), face)
        return [sources.SourcePhoto(f"lora-reference:{actor['lora_id']}", 0, view, Path(ref["photo_path"]), box, face)]

    def _source_items(self, actor_id: str, record: dict[str, Any]) -> list[dict[str, Any]]:
        photos = {p["photo_id"]: p for p in self.cast_rows.photos(actor_id)}
        items = []
        for used in record.get("sources") or []:
            photo = photos.get(used.get("photo_id"))
            url = f"/cast/{actor_id}/{photo['crop_file']}" if photo is not None and photo["crop_file"] else None
            items.append({"role": used.get("role"), "photo_id": used.get("photo_id"), "url": url,
                          "removed": photo is None, "view": used.get("view"), "picked": bool(used.get("picked")),
                          "scale": used.get("scale"), "face_px_photo": used.get("face_px_photo"),
                          "low_detail": bool(used.get("low_detail"))})  # fmt: skip
        return items

    def attempts(self, actor_id: str) -> dict[str, int]:
        return {v["kind"]: int(v["attempt"]) for v in self.rows.views(actor_id)}

    def outfits(self, actor_id: str) -> dict[str, str | None]:
        """The outfit text each stored view was made with (post-S13 C2g; None: the photos' clothes)."""
        return {v["kind"]: (v["record"] or {}).get("outfit") for v in self.rows.views(actor_id)}

    def save_view(self, actor_id: str, kind: str, png: Path, record: dict[str, Any]) -> None:
        if kind not in recipe.VIEWS:
            raise ValueError(kind)
        with self._lock:
            self.actor_name(actor_id)
            folder = self.actor_folder(actor_id)
            name = f"sheet-{kind}-{uuid.uuid4().hex[:16]}.png"  # post-S13 MC1: 64 random bits (served immutable)
            target = folder / name
            tmp = target.with_name(name + ".tmp")
            shutil.copyfile(png, tmp)
            os.replace(tmp, target)
            with Image.open(target) as opened:
                width, height = opened.size
            old = self.rows.view(actor_id, kind)
            self.rows.put_view(actor_id, kind, file=name, sha256=_sha(target), width=width, height=height,
                               attempt=int(record["attempt"]), seed=int(record["seed"]), prompt=str(record["prompt"]),
                               record=record)  # fmt: skip
            if old is not None and old["file"] != name:
                (folder / old["file"]).unlink(missing_ok=True)
            self._recompose(actor_id)

    # -- the user's choices --------------------------------------------------------------------------

    def use_view(self, actor_id: str, kind: str) -> dict[str, Any]:
        """Use (accept) the actor's current ``kind`` view; with all five used, the card is accepted."""
        with self._lock:
            self.actor_name(actor_id)
            if kind not in recipe.VIEWS:
                raise SheetChangeRejected(f"a view is one of {', '.join(recipe.VIEWS)}")
            if self.rows.view(actor_id, kind) is None:
                raise SheetChangeRejected("this view has not been made yet: press Make reference sheet")
            self.rows.set_view_status(actor_id, kind, "accepted")
            self._recompose(actor_id)
            return self.actor_view(actor_id)

    def use_all(self, actor_id: str) -> dict[str, Any]:
        """Use every view the actor has (one action instead of five); with all five made, the card is accepted."""
        with self._lock:
            self.actor_name(actor_id)
            views = self.rows.views(actor_id)
            if not views:
                raise SheetChangeRejected("no view has been made yet: press Make reference sheet")
            for view in views:
                if view["status"] != "accepted":
                    self.rows.set_view_status(actor_id, view["kind"], "accepted")
            self._recompose(actor_id)
            return self.actor_view(actor_id)

    def _recompose(self, actor_id: str) -> None:
        folder = self.actor_folder(actor_id)
        views = {v["kind"]: v for v in self.rows.views(actor_id)}
        old = self.rows.sheet(actor_id)
        if any(k not in views for k in recipe.VIEWS):
            if old is not None:
                self.rows.delete_sheet(actor_id)
                (folder / old["file"]).unlink(missing_ok=True)
            return
        shas = {k: views[k]["sha256"] for k in recipe.VIEWS}
        status = "accepted" if all(views[k]["status"] == "accepted" for k in recipe.VIEWS) else "draft"
        if old is not None and old["views"] == shas and (folder / old["file"]).is_file():
            if old["status"] != status:
                self.rows.put_sheet(actor_id, file=old["file"], sha256=old["sha256"], width=old["width"],
                                    height=old["height"], status=status, views=shas, layout=old["layout"])  # fmt: skip
            return
        image, boxes = cards.compose({k: folder / views[k]["file"] for k in recipe.VIEWS})
        data = cards.png_bytes(image)
        sha = hashlib.sha256(data).hexdigest()
        name = f"sheet-{CARD}-{sha[:16]}.png"  # post-S13 MC1: 64 bits of its hash (served immutable)
        tmp = folder / (name + ".tmp")
        tmp.write_bytes(data)
        os.replace(tmp, folder / name)
        layout = {"version": cards.LAYOUT_VERSION, "panels": boxes}
        self.rows.put_sheet(actor_id, file=name, sha256=sha, width=image.width, height=image.height, status=status,
                            views=shas, layout=layout)  # fmt: skip
        if old is not None and old["file"] != name:
            (folder / old["file"]).unlink(missing_ok=True)

    # -- views and files -------------------------------------------------------------------------------

    def actor_view(self, actor_id: str) -> dict[str, Any]:
        """The Cast screen's sheet part of one actor: its views in sheet order, the card and whether it is used."""
        views = {v["kind"]: v for v in self.rows.views(actor_id)}
        items = []
        for kind in recipe.VIEWS:
            v = views.get(kind)
            item: dict[str, Any] = {"kind": kind, "label": recipe.VIEW_LABELS[kind], "made": v is not None}
            if v is not None:
                record = v["record"] or {}
                used = self._source_items(actor_id, record)
                item.update({"url": f"/cast/{actor_id}/{v['file']}", "sha256": v["sha256"], "status": v["status"],
                             "seed": v["seed"], "attempt": v["attempt"], "width": v["width"], "height": v["height"],
                             "model": (record.get("model") or {}).get("id"), "seconds": record.get("seconds"),
                             "sources": used, "sources_recorded": "sources" in record,
                             "sources_mode": record.get("sources_mode", "original"),  # post-S13 C2f
                             "sources_reason": record.get("sources_reason"),
                             "low_detail": any(u["low_detail"] for u in used),
                             "low_detail_note": sources.LOW_DETAIL_NOTE if any(u["low_detail"] for u in used) else None,
                             "prompt_files": record.get("prompt_files"),
                             "prompt_errors": record.get("prompt_errors") or [],
                             "outfit": record.get("outfit"),  # post-S13 C2g
                             "outfit_photo_omitted": bool(record.get("outfit_photo_omitted"))})  # fmt: skip
            items.append(item)
        card = self.rows.sheet(actor_id)
        card_json = None
        if card is not None:
            card_json = {"url": f"/cast/{actor_id}/{card['file']}", "sha256": card["sha256"], "status": card["status"],
                         "width": card["width"], "height": card["height"]}  # fmt: skip
        outfits = {(v["record"] or {}).get("outfit") for v in views.values()}
        return {"views": items, "card": card_json, "accepted": card is not None and card["status"] == "accepted",
                "used": sum(1 for v in views.values() if v["status"] == "accepted"), "total": len(recipe.VIEWS),
                "outfit": next(iter(outfits)) if len(outfits) == 1 else None,
                "outfit_mixed": len(outfits) > 1}  # fmt: skip

    def accepted_card(self, actor_id: str) -> tuple[Path, str] | None:
        """The actor's accepted card (path, SHA-256) when its file still matches, else None."""
        card = self.rows.sheet(actor_id)
        if card is None or card["status"] != "accepted":
            return None
        path = self.root / actor_id / card["file"]
        if not path.is_file() or _sha(path) != card["sha256"]:
            return None
        return path, card["sha256"]

    def file(self, actor_id: str, name: str) -> tuple[Path, str] | None:
        """A stored view or card (``(path, sha256)``) for serving, or None."""
        match = FILE_RE.match(name)
        if not ACTOR_ID_RE.match(actor_id) or match is None:
            return None
        if match.group(1) == CARD:
            row = self.rows.sheet(actor_id)
        else:
            row = self.rows.view(actor_id, match.group(1))
        if row is None or row["file"] != name:
            return None
        path = self.root / actor_id / name
        return (path, row["sha256"]) if path.is_file() else None
