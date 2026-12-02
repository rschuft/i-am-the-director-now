"""Actor LoRA training jobs' rows (migration 11), on the scene store's connection.

Written only by :class:`~..training.jobs.TrainingRunner` (one job at a time). Metadata only: no captions, no paths of
the user's photos; ``message`` is the user-facing text (a failed job's only when its ``stats`` say that the page's rule
wrote it: an earlier build wrote technical text there, ``training/jobs.py`` ``shown_message``).
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from i_am_the_director_now.persistence.store import SqliteSceneStore

TERMINAL = ("done", "failed", "cancelled")
_EDITABLE = frozenset({"state", "step", "total", "loss", "message", "lora_id", "dataset_json", "stats_json", "finished_at"})


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


class TrainingRows:
    def __init__(self, store: SqliteSceneStore) -> None:
        self.store = store

    def _now(self) -> str:
        return self.store._now()

    def insert(self, job_id: str, actor_id: str, recipe: Mapping[str, Any],
               stats: Mapping[str, Any] | None = None) -> None:  # fmt: skip
        now = self._now()
        stats_json = None if stats is None else _json(dict(stats))
        with self.store._transaction() as db:
            db.execute("INSERT INTO training_jobs (job_id, actor_id, state, recipe_json, stats_json, created_at, "
                       "updated_at) VALUES (?, ?, 'queued', ?, ?, ?, ?)",
                       (job_id, actor_id, _json(dict(recipe)), stats_json, now, now))  # fmt: skip

    def update(self, job_id: str, changes: Mapping[str, Any]) -> None:
        unknown = set(changes) - _EDITABLE
        if unknown:
            raise ValueError(f"not training job columns: {sorted(unknown)}")
        values = {k: (_json(v) if k.endswith("_json") and v is not None and not isinstance(v, str) else v)
                  for k, v in changes.items()}  # fmt: skip
        if values.get("state") in TERMINAL and "finished_at" not in values:
            values["finished_at"] = self._now()
        sets = ", ".join(f"{k} = ?" for k in values)
        with self.store._transaction() as db:
            db.execute(f"UPDATE training_jobs SET {sets}, updated_at = ? WHERE job_id = ?",
                       (*values.values(), self._now(), job_id))  # fmt: skip

    def job(self, job_id: str) -> dict[str, Any] | None:
        rows = self.store._query("SELECT * FROM training_jobs WHERE job_id = ?", (job_id,))
        return _decoded(rows[0]) if rows else None

    def jobs(self, actor_id: str | None = None, limit: int = 20) -> list[dict[str, Any]]:
        if actor_id is None:
            rows = self.store._query("SELECT * FROM training_jobs ORDER BY created_at DESC, rowid DESC LIMIT ?", (limit,))
        else:
            rows = self.store._query("SELECT * FROM training_jobs WHERE actor_id = ? ORDER BY created_at DESC, rowid DESC "
                                     "LIMIT ?", (actor_id, limit))  # fmt: skip
        return [_decoded(r) for r in rows]

    def unfinished(self) -> list[dict[str, Any]]:
        marks = ", ".join("?" for _ in TERMINAL)
        rows = self.store._query(f"SELECT * FROM training_jobs WHERE state NOT IN ({marks})", TERMINAL)
        return [_decoded(r) for r in rows]


def _decoded(row: Any) -> dict[str, Any]:
    data = dict(row)
    for key in ("recipe_json", "dataset_json", "stats_json"):
        raw = data.pop(key)
        data[key[: -len("_json")]] = None if raw is None else json.loads(raw)
    return data
