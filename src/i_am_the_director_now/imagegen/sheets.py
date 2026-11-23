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

from i_am_the_director_now.imagegen import recipe
from i_am_the_director_now.imagegen import sheet as cards
from i_am_the_director_now.persistence.cast import CastRows
from i_am_the_director_now.persistence.sheets import SheetRows

ACTOR_ID_RE = re.compile(r"^actor_[0-9a-f]{16}$")
FILE_RE = re.compile(r"^sheet-(face|front|three_quarter|side|back|card)-[0-9a-f]{8}\.png$")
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

    def crops(self, actor_id: str) -> list[tuple[str, Path]]:
        out = []
        for photo in self.cast_rows.photos(actor_id):
            if photo["crop_file"]:
                path = self.root / actor_id / photo["crop_file"]
                if path.is_file():
                    out.append((str(photo["view"] or "face"), path))
        return out

    def attempts(self, actor_id: str) -> dict[str, int]:
        return {v["kind"]: int(v["attempt"]) for v in self.rows.views(actor_id)}

    def save_view(self, actor_id: str, kind: str, png: Path, record: dict[str, Any]) -> None:
        if kind not in recipe.VIEWS:
            raise ValueError(kind)
        with self._lock:
            self.actor_name(actor_id)
            folder = self.actor_folder(actor_id)
            name = f"sheet-{kind}-{uuid.uuid4().hex[:8]}.png"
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
        name = f"sheet-{CARD}-{sha[:8]}.png"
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
                item.update({"url": f"/cast/{actor_id}/{v['file']}", "sha256": v["sha256"], "status": v["status"],
                             "seed": v["seed"], "attempt": v["attempt"], "width": v["width"], "height": v["height"],
                             "model": (record.get("model") or {}).get("id"), "seconds": record.get("seconds")})  # fmt: skip
            items.append(item)
        card = self.rows.sheet(actor_id)
        card_json = None
        if card is not None:
            card_json = {"url": f"/cast/{actor_id}/{card['file']}", "sha256": card["sha256"], "status": card["status"],
                         "width": card["width"], "height": card["height"]}  # fmt: skip
        return {"views": items, "card": card_json, "accepted": card is not None and card["status"] == "accepted",
                "used": sum(1 for v in views.values() if v["status"] == "accepted"), "total": len(recipe.VIEWS)}  # fmt: skip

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
