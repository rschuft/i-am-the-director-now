"""The cast's rows: actors, their photos, crop caption drafts and the LoRA slot's detections.

The cast is written by :class:`~..cast.library.CastLibrary` (its own writer, one lock), never by the scene
runtime's critical section; both share the store's single connection, whose lock serializes every transaction.
Rows hold metadata only: photo and crop files live in the cast folder (paths relative to it), never bytes.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from i_am_the_director_now.persistence.store import SqliteSceneStore

ACTOR_COLUMNS = ("actor_id", "name", "trigger", "trigger_origin", "lora_id", "lora_training", "created_at", "updated_at")
PHOTO_COLUMNS = (
    "photo_id", "actor_id", "position", "file", "sha256", "width", "height", "faces_json", "box_json", "box_origin",
    "framing", "orientation", "crop_file", "crop_sha256", "crop_width", "crop_height", "upscaled", "view",
    "view_origin", "caption", "caption_origin", "caption_error", "created_at", "updated_at",
    "portrait_json",  # migration 19: a frame of a portrait rendered with the actor's LoRA; NULL: uploaded
)  # fmt: skip
_PHOTO_EDITABLE = frozenset(PHOTO_COLUMNS) - {"photo_id", "actor_id", "created_at", "updated_at"}
_ACTOR_EDITABLE = frozenset({"name", "trigger", "trigger_origin", "lora_id", "lora_training"})


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


class CastRows:
    """Cast reads and writes on the scene store's connection (each write one transaction)."""

    def __init__(self, store: SqliteSceneStore) -> None:
        self.store = store

    def _now(self) -> str:
        return self.store._now()

    # -- actors -------------------------------------------------------------------------------

    def actors(self) -> list[dict[str, Any]]:
        return [dict(r) for r in self.store._query("SELECT * FROM actors ORDER BY rowid")]  # creation order

    def actor(self, actor_id: str) -> dict[str, Any] | None:
        rows = self.store._query("SELECT * FROM actors WHERE actor_id = ?", (actor_id,))
        return dict(rows[0]) if rows else None

    def insert_actor(self, actor_id: str, name: str, trigger: str) -> None:
        now = self._now()
        with self.store._transaction() as db:
            db.execute(
                "INSERT INTO actors (actor_id, name, trigger, trigger_origin, lora_id, lora_training, created_at,"
                " updated_at) VALUES (?, ?, ?, 'generated', NULL, 0, ?, ?)",
                (actor_id, name, trigger, now, now),
            )

    def update_actor(self, actor_id: str, changes: Mapping[str, Any]) -> None:
        unknown = set(changes) - _ACTOR_EDITABLE
        if unknown:
            raise ValueError(f"not actor columns: {sorted(unknown)}")
        if not changes:
            return
        sets = ", ".join(f"{k} = ?" for k in changes)
        with self.store._transaction() as db:
            db.execute(f"UPDATE actors SET {sets}, updated_at = ? WHERE actor_id = ?",
                       (*changes.values(), self._now(), actor_id))  # fmt: skip

    def delete_actor(self, actor_id: str) -> None:
        with self.store._transaction() as db:
            db.execute("DELETE FROM actor_photos WHERE actor_id = ?", (actor_id,))
            db.execute("DELETE FROM actors WHERE actor_id = ?", (actor_id,))

    def forget_removed_actors(self) -> dict[str, int]:
        """Post-S13 W28b (Delete all actors): what is left of actors no longer in the cast goes too - their finished
        training jobs' rows (``training_jobs``; one not finished is never touched: the caller refuses while a LoRA
        trains, and this keeps such a row anyway) and the caption drafts cached for crops no photo has any more
        (``crop_captions``). One transaction. Returns the rows removed by kind."""
        from i_am_the_director_now.persistence.training import TERMINAL

        marks = ", ".join("?" for _ in TERMINAL)
        with self.store._transaction() as db:
            jobs = db.execute(f"DELETE FROM training_jobs WHERE state IN ({marks}) AND actor_id NOT IN "
                              "(SELECT actor_id FROM actors)", TERMINAL).rowcount  # fmt: skip
            drafts = db.execute("DELETE FROM crop_captions WHERE crop_sha256 NOT IN (SELECT crop_sha256 FROM "
                                "actor_photos WHERE crop_sha256 IS NOT NULL)").rowcount  # fmt: skip
        return {"training_jobs": int(jobs), "caption_drafts": int(drafts)}

    # -- photos -------------------------------------------------------------------------------

    def photos(self, actor_id: str | None = None) -> list[dict[str, Any]]:
        if actor_id is None:
            rows = self.store._query("SELECT * FROM actor_photos ORDER BY actor_id, position")
        else:
            rows = self.store._query("SELECT * FROM actor_photos WHERE actor_id = ? ORDER BY position", (actor_id,))
        return [dict(r) for r in rows]

    def photo(self, photo_id: str) -> dict[str, Any] | None:
        rows = self.store._query("SELECT * FROM actor_photos WHERE photo_id = ?", (photo_id,))
        return dict(rows[0]) if rows else None

    def insert_photo(self, row: Mapping[str, Any]) -> None:
        now = self._now()
        values = {**{c: None for c in PHOTO_COLUMNS}, "upscaled": 0, **row, "created_at": now, "updated_at": now}
        with self.store._transaction() as db:
            values["position"] = int(db.execute("SELECT COALESCE(MAX(position), 0) + 1 FROM actor_photos WHERE"
                                                " actor_id = ?", (values["actor_id"],)).fetchone()[0])  # fmt: skip
            db.execute(f"INSERT INTO actor_photos ({', '.join(PHOTO_COLUMNS)}) VALUES "
                       f"({', '.join('?' for _ in PHOTO_COLUMNS)})", tuple(values[c] for c in PHOTO_COLUMNS))  # fmt: skip

    def update_photo(self, photo_id: str, changes: Mapping[str, Any]) -> None:
        unknown = set(changes) - _PHOTO_EDITABLE
        if unknown:
            raise ValueError(f"not photo columns: {sorted(unknown)}")
        if not changes:
            return
        sets = ", ".join(f"{k} = ?" for k in changes)
        with self.store._transaction() as db:
            db.execute(f"UPDATE actor_photos SET {sets}, updated_at = ? WHERE photo_id = ?",
                       (*changes.values(), self._now(), photo_id))  # fmt: skip

    def delete_photo(self, photo_id: str) -> None:
        with self.store._transaction() as db:
            db.execute("DELETE FROM actor_photos WHERE photo_id = ?", (photo_id,))

    # -- caption drafts -----------------------------------------------------------------------

    def caption(self, crop_sha256: str, director_id: str, request_sha256: str) -> str | None:
        rows = self.store._query(
            "SELECT caption FROM crop_captions WHERE crop_sha256 = ? AND director_id = ? AND request_sha256 = ?",
            (crop_sha256, director_id, request_sha256),
        )
        return rows[0]["caption"] if rows else None

    def save_caption(self, crop_sha256: str, director_id: str, request_sha256: str, caption: str) -> None:
        with self.store._transaction() as db:
            db.execute(
                "INSERT OR IGNORE INTO crop_captions (crop_sha256, director_id, request_sha256, caption, created_at)"
                " VALUES (?, ?, ?, ?, ?)",
                (crop_sha256, director_id, request_sha256, caption, self._now()),
            )

    # -- LoRA detections ----------------------------------------------------------------------

    def save_lora_detections(self, rows: Iterable[Mapping[str, Any]]) -> None:
        """Record what the LoRA slot's header detection found (one row per file and id; the latest wins)."""
        items = list(rows)
        if not items:
            return
        now = self._now()
        with self.store._transaction() as db:
            db.executemany(
                "INSERT INTO lora_detections (sha256, lora_id, ref, kind, base_model, trigger, evidence_json,"
                " detected_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT (sha256, lora_id) DO UPDATE SET"
                " ref = excluded.ref, kind = excluded.kind, base_model = excluded.base_model,"
                " trigger = excluded.trigger, evidence_json = excluded.evidence_json, detected_at = excluded.detected_at",
                [(r["sha256"], r["id"], r["ref"], r["kind"], r["base_model"], r.get("trigger"), _json(r["evidence"]), now)
                 for r in items],
            )  # fmt: skip

    def lora_detections(self) -> list[dict[str, Any]]:
        rows = self.store._query("SELECT * FROM lora_detections ORDER BY lora_id, sha256")
        return [{**dict(r), "evidence": json.loads(r["evidence_json"])} for r in rows]

    def triggers(self, exclude: Sequence[str] = ()) -> list[str]:
        marks = ", ".join("?" for _ in exclude)
        sql = "SELECT trigger FROM actors" + (f" WHERE actor_id NOT IN ({marks})" if exclude else "")
        return [r["trigger"] for r in self.store._query(sql, tuple(exclude))]
