"""Actors' reference sheet rows (post-S13 L1c, migration 12), on the scene store's connection.

``actor_sheet_views``: one row per actor and view kind, the view the actor has now (a redo replaces it), ``proposed``
until the user uses it. ``actor_sheets``: the card composed from the five current views, ``accepted`` when every view
is used. Both go with the actor (``ON DELETE CASCADE``). Metadata only: the files live in the cast folder; prompts are
the app's own words (no user text); ``record_json`` is what made the view (model id, family, revision, LoRA, recipe,
seed, timing).
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from i_am_the_director_now.persistence.store import SqliteSceneStore

VIEW_STATUSES = ("proposed", "accepted")
SHEET_STATUSES = ("draft", "accepted")


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


class SheetRows:
    def __init__(self, store: SqliteSceneStore) -> None:
        self.store = store

    def views(self, actor_id: str) -> list[dict[str, Any]]:
        rows = self.store._query("SELECT * FROM actor_sheet_views WHERE actor_id = ?", (actor_id,))
        return [_decoded(r) for r in rows]

    def view(self, actor_id: str, kind: str) -> dict[str, Any] | None:
        rows = self.store._query("SELECT * FROM actor_sheet_views WHERE actor_id = ? AND kind = ?", (actor_id, kind))
        return _decoded(rows[0]) if rows else None

    def put_view(self, actor_id: str, kind: str, *, file: str, sha256: str, width: int, height: int, attempt: int,
                 seed: int, prompt: str, record: Mapping[str, Any]) -> None:  # fmt: skip
        """Store the actor's new ``kind`` view (``proposed``), replacing the one it had."""
        now = self.store._now()
        with self.store._transaction() as db:
            db.execute(
                "INSERT INTO actor_sheet_views (actor_id, kind, file, sha256, width, height, status, attempt, seed, "
                "prompt, record_json, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, 'proposed', ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT (actor_id, kind) DO UPDATE SET file = excluded.file, sha256 = excluded.sha256, "
                "width = excluded.width, height = excluded.height, status = 'proposed', attempt = excluded.attempt, "
                "seed = excluded.seed, prompt = excluded.prompt, record_json = excluded.record_json, "
                "updated_at = excluded.updated_at",
                (actor_id, kind, file, sha256, int(width), int(height), int(attempt), int(seed), prompt,
                 _json(dict(record)), now, now),
            )  # fmt: skip

    def set_view_status(self, actor_id: str, kind: str, status: str) -> None:
        if status not in VIEW_STATUSES:
            raise ValueError(status)
        with self.store._transaction() as db:
            db.execute("UPDATE actor_sheet_views SET status = ?, updated_at = ? WHERE actor_id = ? AND kind = ?",
                       (status, self.store._now(), actor_id, kind))  # fmt: skip

    def sheet(self, actor_id: str) -> dict[str, Any] | None:
        rows = self.store._query("SELECT * FROM actor_sheets WHERE actor_id = ?", (actor_id,))
        return _decoded(rows[0]) if rows else None

    def put_sheet(self, actor_id: str, *, file: str, sha256: str, width: int, height: int, status: str,
                  views: Mapping[str, str], layout: Mapping[str, Any]) -> None:  # fmt: skip
        if status not in SHEET_STATUSES:
            raise ValueError(status)
        now = self.store._now()
        with self.store._transaction() as db:
            db.execute(
                "INSERT INTO actor_sheets (actor_id, file, sha256, width, height, status, views_json, layout_json, "
                "created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT (actor_id) DO UPDATE SET "
                "file = excluded.file, sha256 = excluded.sha256, width = excluded.width, height = excluded.height, "
                "status = excluded.status, views_json = excluded.views_json, layout_json = excluded.layout_json, "
                "updated_at = excluded.updated_at",
                (actor_id, file, sha256, int(width), int(height), status, _json(dict(views)), _json(dict(layout)), now,
                 now),
            )  # fmt: skip

    def delete_sheet(self, actor_id: str) -> None:
        with self.store._transaction() as db:
            db.execute("DELETE FROM actor_sheets WHERE actor_id = ?", (actor_id,))


def _decoded(row: Any) -> dict[str, Any]:
    data = dict(row)
    for key in ("record_json", "views_json", "layout_json"):
        if key in data:
            raw = data.pop(key)
            data[key[: -len("_json")]] = None if raw is None else json.loads(raw)
    return data
