"""SQLite scene memory (S10): sessions, session records, committed heads and the context builder.

One database, ``.local\\data\\state.sqlite3`` (stdlib :mod:`sqlite3`, WAL, ``synchronous=FULL``,
foreign keys on), migrated on open (:mod:`.migrations`). What it holds is small metadata only:

* ``sessions`` - one row per scene epoch: seed mode (literal anchor / seeded opening), the
  seed prompt with its provenance (``user_requested``), the normalized upload, the scene's render
  size and the latest FULLY committed head (bundle + anchor);
* ``scenes`` - one row per revision (the architecture's session record): the user's words as
  requested, the resolved prompt, how it was directed (``direct`` when the director was off),
  director/GPU bundle and prompt revisions (every built-in prompt's fingerprint), status, result;
* ``contexts`` + ``facts`` - each scene-context revision: rolling summary, user-stated
  constraints and visually observed facts with their confidence and provenance;
* ``assets`` / ``leases`` / ``preferences`` - media the metadata refers to with its lifecycle
  state (published/active -> retiring -> deleted; orphans found at startup), the durable
  browser leases and server holds the S12 reclaimer honours, and the user's render preferences;
* ``model_launches`` (S11) - per started launch, the effective director/GPU bundle ids and the
  model selection report; the newest row is the last-known-good bundle set;
* ``scene_references`` / ``reference_descriptions`` (post-S13 I4) - each scene's current ordered
  reference set (managed uploads with label, role and SHA-256; each also an ``upload`` asset row; since
  post-S13 I6 a subject's bound identity LoRA id; since post-S13 L1a the cast actor a subject was filled from and
  its views, cast crops by kind) and the director's cached description of each reference image;
* ``actors`` / ``actor_photos`` / ``crop_captions`` / ``lora_detections`` (post-S13 L1a) - the cast
  (``persistence/cast.py``, its own writer) and the LoRA slot's header detections.

Paths are stored relative to the managed media roots (``uploads/...``, ``published/...``);
no image or video bytes, and no model context or KV cache, are ever stored.

Writer discipline: the scene runtime is the single writer - every write happens inside its
critical section (:meth:`save_step` per coordinator step, in one transaction), and startup
recovery runs before its lanes start. One connection serves all callers under a lock, so a
read from an API thread never sees a half-written step.

:meth:`SqliteSceneStore.scene_context` is THE bounded context builder: it rebuilds the director's
:class:`SceneContext` for an epoch from rows - the latest context revision's summary, its
constraints and observed facts, and the last four committed direction/outcome pairs - reading
a bounded number of rows however long the session grew. A request is only ever a beat's
``requested`` text; ``observed`` comes from the ``observed`` column (a visual check), never
from the request.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

from i_am_the_director_now.domain.types import (
    TERMINAL_PHASES,
    AnchorInfo,
    DirectionMode,
    EpochStart,
    EpochStatus,
    Phase,
    ReferenceImage,
    ReferenceView,
    RenderProfile,
    RevisionKind,
    RevisionResult,
    SeedMode,
    SessionRecord,
    Step,
    UploadRef,
)
from i_am_the_director_now.persistence.migrations import SCHEMA_VERSION, MigrationReport, migrate
from i_am_the_director_now.steering.scene_context import (
    COMMITTED,
    MAX_ITEMS,
    MAX_RECENT_BEATS,
    ObservedFact,
    SceneBeat,
    SceneContext,
)

DB_FILE_NAME = "state.sqlite3"
SEED_PROMPT_PROVENANCE = "user_requested"
_TERMINAL = tuple(str(p) for p in TERMINAL_PHASES)


def _utc_now() -> datetime:
    return datetime.now(UTC)


@dataclass(frozen=True)
class MediaRoots:
    """The managed media roots that stored paths are relative to."""

    uploads: Path
    staging: Path
    published: Path
    cast: Path | None = None  # post-S13 L1a: the cast folder (an actor's views are its crops), when known

    @classmethod
    def of(cls, media: Any, cast: Path | None = None) -> MediaRoots:
        return cls(Path(media.uploads_root), Path(media.staging_root), Path(media.published_root),
                   None if cast is None else Path(cast))  # fmt: skip

    def _roots(self) -> dict[str, Path]:
        roots = {"uploads": self.uploads, "published": self.published, "staging": self.staging}
        if self.cast is not None:
            roots["cast"] = self.cast
        return roots

    def ref(self, path: str | Path) -> str:
        """``<root>/<relative posix path>`` for a file under a managed root (else ValueError)."""
        real = Path(os.path.realpath(path))
        for name, root in self._roots().items():
            base = Path(os.path.realpath(root))
            if real != base and real.is_relative_to(base):
                return f"{name}/{real.relative_to(base).as_posix()}"
        raise ValueError(f"{path} is not inside a managed media root")

    def path(self, ref: str) -> Path:
        name, _, rel = ref.partition("/")
        root = self._roots().get(name)
        parts = PurePosixPath(rel).parts
        if root is None or not parts or any(p in ("..", ".", "") or ":" in p or "\\" in p for p in parts):
            raise ValueError(f"not a managed media reference: {ref!r}")
        return root.joinpath(*parts)


@dataclass(frozen=True)
class SessionRow:
    """One persisted scene epoch and its latest fully committed head."""

    epoch: int
    mode: SeedMode
    seed_prompt: str | None
    seed_prompt_provenance: str | None
    opening_revision: int
    upload: UploadRef
    status: EpochStatus
    head_revision: int | None
    head_bundle_id: str | None
    head_anchor: AnchorInfo | None
    size: tuple[int, int] | None = None  # the scene's render size; None: the 576x320 of pre-D-ui scenes
    hold: bool = False  # the scene's "Hold" switch (post-S13 H1; an earlier build's scene: off)
    model: dict[str, Any] | None = None  # the scene's GPU bundle choice (post-S13 I8, scene_model.SceneModel JSON)


@dataclass(frozen=True)
class StoredState:
    """What startup recovery reads first."""

    max_epoch: int
    max_revision: int
    max_context_revision: int
    session: SessionRow | None  # the latest epoch
    unfinished: tuple[SessionRecord, ...]  # revisions not in a terminal phase (in flight at shutdown/crash)
    known_bundles: frozenset[str]  # bundle ids some scene record committed


@dataclass(frozen=True)
class OrphanAsset:
    kind: str  # "bundle" | "staging"
    name: str  # directory name under published/ or staging/
    reason: str

    def to_json(self) -> dict[str, str]:
        return {"kind": self.kind, "name": self.name, "reason": self.reason}


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _loads(text: str | None) -> Any:
    """A stored JSON column; None when NULL (an earlier build's row) or unreadable."""
    if text is None:
        return None
    try:
        return json.loads(text)
    except ValueError:
        return None


_RECORD_COLUMNS = (
    "revision", "epoch", "kind", "status", "instruction", "resolved_prompt", "direction_mode", "director_failure",
    "gpu_bundle_id", "cpu_director_id", "director_prompt_sha256", "context_revision", "settings_json",
    "boundary_anchor_id", "boundary_anchor_sha256", "job_id", "bundle_id", "action_id", "idle_id", "anchor_id",
    "anchor_sha256", "idle_source", "error", "timings_json", "appearance", "appearance_origin", "conditioning_json",
    "prompts_json", "references_json", "recipe_json", "hold_requested", "slot", "redo_json", "part_json",
)  # fmt: skip
# Post-S13 R1: a revision's segment slot, and whether it is its slot's active take (no ``takes`` row: the slot's
# own revision is). SQL fragments over ``scenes s LEFT JOIN takes t ON t.slot = <SLOT>``.
_SLOT = "COALESCE(s.slot, s.revision)"
_ACTIVE = f"s.revision = COALESCE(t.revision, {_SLOT})"


def _record_values(r: SessionRecord) -> tuple[Any, ...]:
    res = r.result
    return (
        r.revision, r.epoch, str(r.kind), str(r.status), r.instruction, r.resolved_prompt,
        None if r.direction_mode is None else str(r.direction_mode), r.director_failure, r.gpu_bundle_id,
        r.cpu_director_id, r.director_prompt_sha256, r.context_revision, _json(r.render_profile.to_json()),
        r.boundary_anchor_id, r.boundary_anchor_sha256, r.job_id, res.bundle_id, res.action_id, res.idle_id,
        res.next_anchor_id, res.next_anchor_sha256, res.idle_source, r.error, _json(r.timings_ms), r.appearance,
        r.appearance_origin, None if r.conditioning is None else _json(r.conditioning),
        None if not r.prompts else _json(r.prompts), None if r.references is None else _json(r.references),
        None if r.recipe is None else _json(r.recipe), None if r.hold_requested is None else int(r.hold_requested),
        r.slot, None if r.redo is None else _json(r.redo), None if r.part is None else _json(r.part),
    )  # fmt: skip


def _record_from_row(row: sqlite3.Row) -> SessionRecord:
    return SessionRecord(
        revision=row["revision"],
        epoch=row["epoch"],
        kind=RevisionKind(row["kind"]),
        instruction=row["instruction"],
        resolved_prompt=row["resolved_prompt"],
        direction_mode=None if row["direction_mode"] is None else DirectionMode(row["direction_mode"]),
        director_failure=row["director_failure"],
        gpu_bundle_id=row["gpu_bundle_id"],
        cpu_director_id=row["cpu_director_id"],
        director_prompt_sha256=row["director_prompt_sha256"],
        context_revision=row["context_revision"],
        render_profile=RenderProfile(**json.loads(row["settings_json"])),
        boundary_anchor_id=row["boundary_anchor_id"],
        boundary_anchor_sha256=row["boundary_anchor_sha256"],
        job_id=row["job_id"],
        status=Phase(row["status"]),
        result=RevisionResult(row["bundle_id"], row["action_id"], row["idle_id"], row["anchor_id"],
                              row["anchor_sha256"], row["idle_source"]),  # fmt: skip
        error=row["error"],
        timings_ms={k: float(v) for k, v in json.loads(row["timings_json"]).items()},
        appearance=row["appearance"],
        appearance_origin=row["appearance_origin"],
        conditioning=None if row["conditioning_json"] is None else json.loads(row["conditioning_json"]),
        prompts=None if row["prompts_json"] is None else json.loads(row["prompts_json"]),
        references=None if row["references_json"] is None else json.loads(row["references_json"]),
        recipe=None if row["recipe_json"] is None else json.loads(row["recipe_json"]),
        hold_requested=None if row["hold_requested"] is None else bool(row["hold_requested"]),
        slot=row["slot"],
        redo=None if row["redo_json"] is None else json.loads(row["redo_json"]),
        part=None if row["part_json"] is None else json.loads(row["part_json"]),
    )


class SqliteSceneStore:
    def __init__(
        self,
        conn: sqlite3.Connection,
        roots: MediaRoots,
        *,
        db_path: Path | None,
        migration: MigrationReport,
        journal_mode: str,
        clock: Any = _utc_now,
    ) -> None:
        conn.row_factory = sqlite3.Row
        self._conn = conn
        self.roots = roots
        self.db_path = db_path
        self.migration = migration
        self.journal_mode = journal_mode
        self._clock = clock
        self._lock = threading.RLock()
        self._closed = False

    # -- opening -------------------------------------------------------------------------

    @classmethod
    def open(cls, db_path: Path, roots: MediaRoots, *, clock: Any = _utc_now) -> SqliteSceneStore:
        """Open (creating if needed) and migrate the database file at ``db_path``."""
        db_path = Path(db_path)
        db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(db_path, isolation_level=None, check_same_thread=False, timeout=10.0)
        try:
            journal = str(conn.execute("PRAGMA journal_mode = WAL").fetchone()[0])
            conn.execute("PRAGMA synchronous = FULL")  # a commit after a publish survives power loss
            conn.execute("PRAGMA foreign_keys = ON")
            report = migrate(conn, db_path, clock=clock)
        except BaseException:
            conn.close()
            raise
        return cls(conn, roots, db_path=db_path, migration=report, journal_mode=journal, clock=clock)

    @classmethod
    def in_memory(cls, roots: MediaRoots, *, clock: Any = _utc_now) -> SqliteSceneStore:
        """A private in-memory database (the same schema; nothing survives :meth:`close`)."""
        conn = sqlite3.connect(":memory:", isolation_level=None, check_same_thread=False)
        conn.execute("PRAGMA foreign_keys = ON")
        report = migrate(conn, None, clock=clock)
        return cls(conn, roots, db_path=None, migration=report, journal_mode="memory", clock=clock)

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._closed = True
                self._conn.close()

    @property
    def closed(self) -> bool:
        return self._closed

    def schema_version(self) -> int:
        with self._lock:
            return int(self._conn.execute("PRAGMA user_version").fetchone()[0])

    def describe(self) -> dict[str, Any]:
        return {
            "file": None if self.db_path is None else self.db_path.name,
            "schema_version": SCHEMA_VERSION,
            "journal_mode": self.journal_mode,
            "migration": self.migration.to_json(),
        }

    # -- writes (the runtime's single-writer critical section) ---------------------------

    def _now(self) -> str:
        return self._clock().isoformat(timespec="milliseconds")

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield self._conn
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
            self._conn.execute("COMMIT")

    def save_step(self, step: Step) -> None:
        """Persist what one coordinator step changed, atomically (one transaction)."""
        if not (step.records or step.commit or step.epoch_start or step.epoch_status or step.references or step.takes
                or step.take_published or step.context):  # fmt: skip
            return
        now = self._now()
        with self._transaction() as db:
            if step.epoch_start is not None:
                self._insert_epoch(db, step.epoch_start, now)
            for record in step.records:
                self._upsert_record(db, record, now)
            if step.commit is not None:
                self._commit_head(db, *step.commit, now)
            if step.take_published is not None:  # post-S13 R1: a body redo's take (the head does not move)
                bundle_id, epoch, revision = step.take_published
                self._published_asset(db, bundle_id, epoch, revision, now)
            if step.context is not None:
                self._insert_context(db, step.context, now)
            for epoch, slot, revision in step.takes:
                db.execute(
                    "INSERT INTO takes (slot, epoch, revision, updated_at) VALUES (?, ?, ?, ?)"
                    " ON CONFLICT (slot) DO UPDATE SET revision = excluded.revision, updated_at = excluded.updated_at",
                    (slot, epoch, revision, now),
                )
            if step.epoch_status is not None:
                epoch, status = step.epoch_status
                db.execute("UPDATE sessions SET status = ?, updated_at = ? WHERE epoch = ?", (str(status), now, epoch))
            if step.references is not None:
                self._replace_references(db, *step.references, now)

    def _insert_epoch(self, db: sqlite3.Connection, start: EpochStart, now: str) -> None:
        provenance = None if start.seed_prompt is None else SEED_PROMPT_PROVENANCE
        upload_ref = self.roots.ref(start.upload.path)
        width, height = (None, None) if start.profile is None else (start.profile.width, start.profile.height)
        db.execute(
            "INSERT INTO sessions (epoch, seed_mode, seed_prompt, seed_prompt_provenance, opening_revision,"
            " upload_ref, upload_sha256, status, render_width, render_height, started_at, updated_at, hold)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (start.epoch, str(start.mode), start.seed_prompt, provenance, start.revision, upload_ref,
             start.upload.sha256, str(EpochStatus.INITIALIZING), width, height, now, now, int(bool(start.hold))),
        )  # fmt: skip
        self._insert_context(db, start.context, now)
        name = PurePosixPath(upload_ref).stem
        db.execute(
            "INSERT OR REPLACE INTO assets (id, kind, path, state, epoch, revision, note, updated_at)"
            " VALUES (?, 'upload', ?, 'active', ?, ?, ?, ?)",
            (f"upload:{name}", upload_ref, start.epoch, start.revision, "normalized starting image", now),
        )
        self._replace_references(db, start.epoch, start.references, now)

    def _replace_references(self, db: sqlite3.Connection, epoch: int, references: Sequence[ReferenceImage],
                            now: str) -> None:  # fmt: skip
        """The epoch's reference set becomes ``references`` (slot = order); each image is an upload asset.

        An image no longer in the set keeps its asset row (its revisions recorded it): it is committed
        history, which the reclaimer removes only under pressure (no server hold keeps it).
        """
        db.execute("DELETE FROM scene_references WHERE epoch = ?", (epoch,))
        for slot, ref in enumerate(references, 1):
            upload_ref = self.roots.ref(ref.path)
            views = None if not ref.views else _json(
                [{"kind": v.kind, "ref": self.roots.ref(v.path), "sha256": v.sha256} for v in ref.views])  # fmt: skip
            db.execute(
                "INSERT INTO scene_references (epoch, slot, ref_id, role, label, upload_ref, sha256, width, height,"
                " updated_at, lora_id, actor_id, views_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (epoch, slot, ref.ref_id, ref.role, ref.label, upload_ref, ref.sha256, ref.width, ref.height, now,
                 ref.lora_id, ref.actor_id, views),
            )  # fmt: skip
            db.execute(
                "INSERT OR IGNORE INTO assets (id, kind, path, state, epoch, revision, note, updated_at)"
                " VALUES (?, 'upload', ?, 'active', ?, (SELECT opening_revision FROM sessions WHERE epoch = ?),"
                " 'scene reference image', ?)",
                (f"upload:{ref.ref_id}", upload_ref, epoch, epoch, now),
            )

    def _insert_context(self, db: sqlite3.Connection, ctx: SceneContext, now: str) -> None:
        inserted = db.execute(
            "INSERT OR IGNORE INTO contexts (context_revision, epoch, anchor_revision, summary, appearance,"
            " appearance_origin, appearance_revision, references_sha256, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (ctx.context_revision, ctx.epoch, ctx.anchor_revision, ctx.summary, ctx.appearance or None,
             ctx.appearance_origin or None, ctx.appearance_revision or None, ctx.appearance_references or None, now),
        ).rowcount  # fmt: skip
        if not inserted:
            return
        rows = [(ctx.context_revision, "user_constraint", c, None, "user_stated") for c in ctx.user_constraints]
        rows += [(ctx.context_revision, "observed", o.fact, o.confidence, "visual_check") for o in ctx.observed]
        db.executemany(
            "INSERT INTO facts (context_revision, kind, text, confidence, provenance) VALUES (?, ?, ?, ?, ?)", rows
        )

    def _upsert_record(self, db: sqlite3.Connection, record: SessionRecord, now: str) -> None:
        columns = ", ".join(_RECORD_COLUMNS)
        marks = ", ".join("?" for _ in _RECORD_COLUMNS)
        updates = ", ".join(f"{c} = excluded.{c}" for c in _RECORD_COLUMNS if c != "revision")
        db.execute(
            f"INSERT INTO scenes ({columns}, created_at, updated_at) VALUES ({marks}, ?, ?)"
            f" ON CONFLICT (revision) DO UPDATE SET {updates}, updated_at = excluded.updated_at",
            (*_record_values(record), now, now),
        )

    def _commit_head(self, db: sqlite3.Connection, anchor: AnchorInfo, bundle_id: str, ctx: SceneContext,
                     now: str) -> None:  # fmt: skip
        changed = db.execute(
            "UPDATE sessions SET head_revision = ?, head_bundle_id = ?, anchor_id = ?, anchor_sha256 = ?,"
            " anchor_ref = ?, anchor_revision = ?, anchor_source = ?, updated_at = ? WHERE epoch = ?",
            (anchor.revision, bundle_id, anchor.anchor_id, anchor.sha256, self.roots.ref(anchor.path),
             anchor.revision, anchor.source, now, ctx.epoch),
        ).rowcount  # fmt: skip
        if changed != 1:
            raise ValueError(f"no persisted epoch {ctx.epoch} for committed bundle {bundle_id}")
        self._insert_context(db, ctx, now)
        self._published_asset(db, bundle_id, ctx.epoch, anchor.revision, now)

    def _published_asset(self, db: sqlite3.Connection, bundle_id: str, epoch: int, revision: int, now: str) -> None:
        db.execute(
            "INSERT INTO assets (id, kind, path, state, epoch, revision, note, updated_at)"
            " VALUES (?, 'bundle', ?, 'published', ?, ?, NULL, ?)"
            " ON CONFLICT (id) DO UPDATE SET state = 'published', epoch = excluded.epoch,"
            " revision = excluded.revision, note = NULL, updated_at = excluded.updated_at",
            (f"bundle:{bundle_id}", f"published/{bundle_id}", epoch, revision, now),
        )

    def record_orphans(self, orphans: Sequence[OrphanAsset]) -> None:
        """Record media found without metadata (startup scan); the S12 reclaimer removes them.

        A row the reclaimer already retired keeps its state; a ``deleted`` row whose directory
        is back on disk is an orphan again.
        """
        if not orphans:
            return
        now = self._now()
        root = {"bundle": "published", "staging": "staging"}
        with self._transaction() as db:
            db.executemany(
                "INSERT INTO assets (id, kind, path, state, note, updated_at) VALUES (?, ?, ?, 'orphan', ?, ?)"
                " ON CONFLICT (id) DO UPDATE SET state = 'orphan', path = excluded.path, note = excluded.note,"
                " updated_at = excluded.updated_at WHERE assets.state IN ('orphan', 'deleted')",
                [(f"{o.kind}:{o.name}", o.kind, f"{root[o.kind]}/{o.name}", o.reason, now) for o in orphans],
            )

    # -- media lifecycle and leases (S12; called by the runtime's single writer) -------------

    def update_assets(self, changes: Sequence[Mapping[str, Any]]) -> None:
        """Upsert asset lifecycle rows in one transaction.

        Each change has ``id``, ``kind``, ``path``, ``state`` and optional ``bytes``/``note``; an
        existing row keeps its epoch/revision (history) and only its lifecycle columns change.
        """
        if not changes:
            return
        now = self._now()
        with self._transaction() as db:
            db.executemany(
                "INSERT INTO assets (id, kind, path, state, bytes, note, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?)"
                " ON CONFLICT (id) DO UPDATE SET path = excluded.path, state = excluded.state,"
                " bytes = COALESCE(excluded.bytes, assets.bytes), note = excluded.note,"
                " updated_at = excluded.updated_at",
                [(c["id"], c["kind"], c["path"], c["state"], c.get("bytes"), c.get("note"), now) for c in changes],
            )

    def epoch_opening_bundle(self, epoch: int) -> str | None:
        """The committed bundle of ``epoch``'s opening (the bundle holding its A0: the opening slot's active take)."""
        rows = self._query(
            f"SELECT s.bundle_id FROM sessions e JOIN scenes s ON {_SLOT} = e.opening_revision"
            " LEFT JOIN takes t ON t.slot = e.opening_revision"
            f" WHERE e.epoch = ? AND s.status = 'published' AND {_ACTIVE}",
            (epoch,),
        )
        return rows[0]["bundle_id"] if rows else None

    def epoch_bundles(self, epoch: int) -> list[str]:
        """The epoch's timeline: each slot's active published bundle in slot order (its segments, oldest first)."""
        rows = self._query(
            f"SELECT s.bundle_id FROM scenes s LEFT JOIN takes t ON t.slot = {_SLOT}"
            f" WHERE s.epoch = ? AND s.status = 'published' AND s.bundle_id IS NOT NULL AND {_ACTIVE}"
            f" ORDER BY {_SLOT}",
            (epoch,),
        )
        return [row["bundle_id"] for row in rows]

    def epoch_take_bundles(self, epoch: int) -> list[str]:
        """Every published bundle of the epoch, every take of every slot (post-S13 R1), in revision order."""
        rows = self._query(
            "SELECT bundle_id FROM scenes WHERE epoch = ? AND status = 'published' AND bundle_id IS NOT NULL"
            " ORDER BY revision",
            (epoch,),
        )
        return [row["bundle_id"] for row in rows]

    def active_takes(self, epoch: int | None = None) -> dict[int, int]:
        """Slot -> active take for the slots whose active take is not their first revision (post-S13 R1)."""
        where, params = ("WHERE epoch = ?", (epoch,)) if epoch is not None else ("", ())
        return {row["slot"]: row["revision"] for row in self._query(f"SELECT slot, revision FROM takes {where}", params)}

    def context_after_slot(self, epoch: int, slot: int | None, anchor_sha256: str | None) -> SceneContext | None:
        """The director context as it was committed after ``slot`` ended on ``anchor_sha256`` (post-S13 R1: the
        context a redo of the NEXT segment starts from); ``slot`` None: the epoch's first context (before its
        opening). Its beats are the active takes up to that slot. None when no such context is stored."""
        with self._lock:
            if slot is None:
                row = self._conn.execute(
                    "SELECT * FROM contexts WHERE epoch = ? ORDER BY context_revision LIMIT 1", (epoch,)
                ).fetchone()
                upto = 0
            else:
                row = self._conn.execute(
                    f"SELECT c.* FROM contexts c JOIN scenes s ON s.revision = c.anchor_revision"
                    f" WHERE c.epoch = ? AND {_SLOT} = ? AND s.anchor_sha256 = ?"
                    " ORDER BY c.context_revision DESC LIMIT 1",
                    (epoch, slot, anchor_sha256),
                ).fetchone()
                upto = slot
            return None if row is None else self._context_from_row(epoch, row, upto)

    def save_browser_leases(self, holder: str, leases: Sequence[tuple[str, str, str]], now: str) -> None:
        """Replace ``holder``'s browser leases with ``(media, asset_id, deadline)`` rows; prune expired ones."""
        with self._transaction() as db:
            db.execute("DELETE FROM leases WHERE kind = 'browser' AND (holder = ? OR deadline <= ?)", (holder, now))
            db.executemany(
                "INSERT INTO leases (holder, media, asset_id, kind, deadline, updated_at)"
                " VALUES (?, ?, ?, 'browser', ?, ?)",
                [(holder, media, asset, deadline, now) for media, asset, deadline in leases],
            )

    def browser_leases(self, now: str) -> list[dict[str, Any]]:
        """Unexpired browser leases (deadline after ``now``)."""
        rows = self._query(
            "SELECT holder, media, asset_id, deadline FROM leases WHERE kind = 'browser' AND deadline > ?"
            " ORDER BY holder, media",
            (now,),
        )
        return [dict(row) for row in rows]

    def save_server_holds(self, holds: Sequence[tuple[str, str]]) -> None:
        """Replace every server hold with ``(holder, asset_id)`` rows (the running app's references)."""
        now = self._now()
        with self._transaction() as db:
            db.execute("DELETE FROM leases WHERE kind = 'server'")
            db.executemany(
                "INSERT INTO leases (holder, media, asset_id, kind, deadline, updated_at)"
                " VALUES (?, ?, ?, 'server', NULL, ?)",
                [(holder, asset, asset, now) for holder, asset in holds],
            )

    def prune_leases(self, now: str) -> dict[str, int]:
        """Startup: drop expired browser leases and every server hold of the previous launch."""
        with self._transaction() as db:
            expired = db.execute("DELETE FROM leases WHERE kind = 'browser' AND deadline <= ?", (now,)).rowcount
            server = db.execute("DELETE FROM leases WHERE kind = 'server'").rowcount
        return {"expired_browser": expired, "previous_server_holds": server}

    def lease_rows(self) -> list[dict[str, Any]]:
        return [dict(row) for row in self._query("SELECT * FROM leases ORDER BY kind, holder, media")]

    def set_scene_hold(self, epoch: int, enabled: bool) -> bool:
        """The scene's "Hold" switch (post-S13 H1); False when there is no such epoch (nothing changed)."""
        with self._transaction() as db:
            changed = db.execute("UPDATE sessions SET hold = ?, updated_at = ? WHERE epoch = ?",
                                 (int(bool(enabled)), self._now(), int(epoch))).rowcount  # fmt: skip
        return changed == 1

    def set_scene_model(self, epoch: int, model: Mapping[str, Any]) -> bool:
        """The GPU bundle chosen for the scene when it started (post-S13 I8); False when there is no such epoch."""
        with self._transaction() as db:
            changed = db.execute("UPDATE sessions SET model_json = ?, updated_at = ? WHERE epoch = ?",
                                 (_json(dict(model)), self._now(), int(epoch))).rowcount  # fmt: skip
        return changed == 1

    def save_preferences(self, preferences: Mapping[str, Any]) -> None:
        with self._transaction() as db:
            db.executemany(
                "INSERT INTO preferences (key, value, schema_version) VALUES (?, ?, ?)"
                " ON CONFLICT (key) DO UPDATE SET value = excluded.value, schema_version = excluded.schema_version",
                [(key, _json(value), SCHEMA_VERSION) for key, value in sorted(preferences.items())],
            )

    def save_reference_description(self, sha256: str, role: str, request_sha256: str, director_id: str,
                                   description: str) -> None:  # fmt: skip
        """Cache the director's description of a reference image (post-S13 I4; the first one stays)."""
        with self._transaction() as db:
            db.execute(
                "INSERT OR IGNORE INTO reference_descriptions (sha256, role, request_sha256, director_id, description,"
                " created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (sha256, role, request_sha256, director_id, description, self._now()),
            )

    def record_model_launch(self, director_bundle_id: str, gpu_bundle_id: str, report: Mapping[str, Any]) -> int:
        """Record a launch whose services started with these bundles (S11); returns its id."""
        with self._transaction() as db:
            cursor = db.execute(
                "INSERT INTO model_launches (started_at, director_bundle_id, gpu_bundle_id, report_json)"
                " VALUES (?, ?, ?, ?)",
                (self._now(), director_bundle_id, gpu_bundle_id, _json(report)),
            )
            return int(cursor.lastrowid)

    # -- reads ---------------------------------------------------------------------------

    def last_model_launch(self) -> dict[str, Any] | None:
        """The newest recorded launch (the last-known-good bundle set), or ``None``."""
        rows = self._query("SELECT * FROM model_launches ORDER BY launch_id DESC LIMIT 1")
        if not rows:
            return None
        row = rows[0]
        return {
            "launch_id": row["launch_id"],
            "started_at": row["started_at"],
            "director_bundle_id": row["director_bundle_id"],
            "gpu_bundle_id": row["gpu_bundle_id"],
            "report": json.loads(row["report_json"]),
        }

    def _query(self, sql: str, params: Sequence[Any] = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._conn.execute(sql, params).fetchall()

    def reference_description(self, sha256: str, role: str, request_sha256: str, director_id: str) -> str | None:
        rows = self._query(
            "SELECT description FROM reference_descriptions WHERE sha256 = ? AND role = ? AND request_sha256 = ?"
            " AND director_id = ?",
            (sha256, role, request_sha256, director_id),
        )
        return rows[0]["description"] if rows else None

    def references(self, epoch: int) -> tuple[ReferenceImage, ...]:
        """The epoch's reference set in slot order, as stored (``status`` ok: recovery re-verifies it)."""
        rows = self._query("SELECT * FROM scene_references WHERE epoch = ? ORDER BY slot", (epoch,))
        return tuple(
            ReferenceImage(row["ref_id"], row["role"], row["label"], str(self.roots.path(row["upload_ref"])),
                           row["sha256"], row["width"], row["height"], lora_id=row["lora_id"],
                           actor_id=row["actor_id"], views=self._views(row["views_json"]))  # fmt: skip
            for row in rows
        )

    def _views(self, raw: str | None) -> tuple[ReferenceView, ...]:
        """An actor reference's views as stored; a view whose cast folder is unknown here is left out."""
        views = []
        for item in json.loads(raw) if raw else ():
            try:
                views.append(ReferenceView(item["kind"], str(self.roots.path(item["ref"])), item["sha256"]))
            except (KeyError, ValueError):
                continue
        return tuple(views)

    def load_preferences(self) -> dict[str, Any]:
        return {row["key"]: json.loads(row["value"]) for row in self._query("SELECT key, value FROM preferences")}

    def load_record(self, revision: int) -> SessionRecord | None:
        rows = self._query("SELECT * FROM scenes WHERE revision = ?", (revision,))
        return _record_from_row(rows[0]) if rows else None

    def records(self, *, epoch: int | None = None, limit: int | None = None) -> tuple[SessionRecord, ...]:
        """Session records, oldest first (the newest ``limit`` when given)."""
        where, params = ("WHERE epoch = ?", [epoch]) if epoch is not None else ("", [])
        sql = f"SELECT * FROM scenes {where} ORDER BY revision DESC"
        if limit is not None:
            sql += " LIMIT ?"
            params.append(int(limit))
        return tuple(_record_from_row(row) for row in reversed(self._query(sql, params)))

    def scene_list(self) -> list[tuple[SessionRow, str]]:
        """Every scene epoch, oldest first, with the time it started (post-S13 D7: the scene list)."""
        rows = self._query("SELECT * FROM sessions ORDER BY epoch")
        return [(self._session_from_row(row), row["started_at"]) for row in rows]

    def session(self, epoch: int) -> SessionRow | None:
        rows = self._query("SELECT * FROM sessions WHERE epoch = ?", (epoch,))
        return self._session_from_row(rows[0]) if rows else None

    def _session_from_row(self, row: sqlite3.Row) -> SessionRow:
        anchor = None
        if row["head_bundle_id"] is not None:
            anchor = AnchorInfo(row["anchor_id"], row["anchor_sha256"], str(self.roots.path(row["anchor_ref"])),
                                row["anchor_revision"], row["anchor_source"])  # fmt: skip
        return SessionRow(
            epoch=row["epoch"],
            mode=SeedMode(row["seed_mode"]),
            seed_prompt=row["seed_prompt"],
            seed_prompt_provenance=row["seed_prompt_provenance"],
            opening_revision=row["opening_revision"],
            upload=UploadRef(str(self.roots.path(row["upload_ref"])), row["upload_sha256"]),
            status=EpochStatus(row["status"]),
            head_revision=row["head_revision"],
            head_bundle_id=row["head_bundle_id"],
            head_anchor=anchor,
            size=None if row["render_width"] is None else (row["render_width"], row["render_height"]),
            hold=bool(row["hold"]),
            model=_loads(row["model_json"]),
        )

    def load_state(self) -> StoredState:
        with self._lock:
            one = lambda sql: int(self._conn.execute(sql).fetchone()[0])  # noqa: E731
            max_epoch = one("SELECT COALESCE(MAX(epoch), 0) FROM sessions")
            max_revision = one("SELECT COALESCE(MAX(revision), 0) FROM scenes")
            max_context = one("SELECT COALESCE(MAX(context_revision), 0) FROM contexts")
            marks = ", ".join("?" for _ in _TERMINAL)
            unfinished = tuple(
                _record_from_row(row)
                for row in self._conn.execute(
                    f"SELECT * FROM scenes WHERE status NOT IN ({marks}) ORDER BY revision", _TERMINAL
                )
            )
            known = frozenset(
                row[0] for row in self._conn.execute("SELECT bundle_id FROM scenes WHERE bundle_id IS NOT NULL")
            )
            session = self.session(max_epoch) if max_epoch else None
        return StoredState(max_epoch, max_revision, max_context, session, unfinished, known)

    def assets(self, state: str | None = None) -> list[dict[str, Any]]:
        sql = "SELECT * FROM assets" + (" WHERE state = ?" if state else "") + " ORDER BY id"
        return [dict(row) for row in self._query(sql, (state,) if state else ())]

    def scene_context(self, epoch: int) -> SceneContext:
        """THE bounded context builder: the epoch's director context, rebuilt from rows.

        The latest context revision's anchor revision, summary, constraints and observed facts
        (at most :data:`MAX_ITEMS` of each), plus the last :data:`MAX_RECENT_BEATS` committed
        direction/outcome pairs up to that anchor. The director pairs it with the image of the
        current accepted anchor; nothing else (no transcript, no KV cache) is memory.
        """
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM contexts WHERE epoch = ? ORDER BY context_revision DESC LIMIT 1", (epoch,)
            ).fetchone()
            if row is None:
                return SceneContext(epoch=epoch)
            anchor = self._conn.execute(
                "SELECT COALESCE(slot, revision) FROM scenes WHERE revision = ?", (row["anchor_revision"],)
            ).fetchone()
            return self._context_from_row(epoch, row, row["anchor_revision"] if anchor is None else anchor[0])

    def _context_from_row(self, epoch: int, row: sqlite3.Row, upto_slot: int) -> SceneContext:
        """One stored context revision with its facts and the last committed beats: since post-S13 R1 the active take
        of each slot up to ``upto_slot``, in slot order (the anchor's slot; before any redo, the anchor revision)."""
        with self._lock:
            revision = row["context_revision"]

            def facts(kind: str) -> list[sqlite3.Row]:
                return self._conn.execute(
                    "SELECT text, confidence FROM facts WHERE context_revision = ? AND kind = ?"
                    " ORDER BY id DESC LIMIT ?",
                    (revision, kind, MAX_ITEMS),
                ).fetchall()[::-1]

            beats = self._conn.execute(
                f"SELECT s.revision, s.instruction, s.observed FROM scenes s LEFT JOIN takes t ON t.slot = {_SLOT}"
                f" WHERE s.epoch = ? AND s.status = ? AND s.kind != ? AND {_ACTIVE} AND {_SLOT} <= ?"
                f" ORDER BY {_SLOT} DESC LIMIT ?",
                (epoch, str(Phase.PUBLISHED), str(RevisionKind.LITERAL_ANCHOR), upto_slot, MAX_RECENT_BEATS),
            ).fetchall()[::-1]
            return SceneContext(
                epoch=epoch,
                context_revision=revision,
                anchor_revision=row["anchor_revision"],
                summary=row["summary"],
                user_constraints=tuple(f["text"] for f in facts("user_constraint")),
                observed=tuple(ObservedFact(f["text"], f["confidence"]) for f in facts("observed")),
                recent_beats=tuple(SceneBeat(b["revision"], b["instruction"], COMMITTED, b["observed"]) for b in beats),
                appearance=row["appearance"] or "",
                appearance_origin=row["appearance_origin"] or "",
                appearance_revision=row["appearance_revision"] or 0,
                appearance_references=row["references_sha256"] or "",
            )
