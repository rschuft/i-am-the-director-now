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
  browser leases and server holds the S12 reclaimer honours, and the user's render preferences (W83: and which scene
  is edited, :data:`EDITED_SCENE_KEY`, written only by :meth:`SqliteSceneStore.save_step`);
* ``model_launches`` (S11) - per started launch, the effective director/GPU bundle ids and the
  model selection report; the newest row is the last-known-good bundle set;
* ``scene_references`` / ``reference_descriptions`` - each scene's current ordered
  reference set (managed uploads with label, role and SHA-256; each also an ``upload`` asset row;
  a subject's bound identity LoRA id; the cast actor a subject was filled from and
  its views, cast crops by kind) and the director's cached description of each reference image;
* ``actors`` / ``actor_photos`` / ``crop_captions`` / ``lora_detections`` - the cast
  (``persistence/cast.py``, its own writer) and the LoRA slot's header detections;
* ``deletions`` - each delete the user confirmed, with id floors and whether it ended the live scene
  (:meth:`SqliteSceneStore.plan_scenes` and the other plans; applied by :meth:`SqliteSceneStore.save_step`);
* ``sessions.queue_json`` / ``scenes.queue_json`` - each scene's direction queue (the waiting
  directions in order with their reference sets, and the failed one holding them) and what the queue did with a
  revision (removed by the user, cleared and why, held the queue);
* ``storyboards`` (W42) - each scene's storyboard and the next new scene's: the starting picture and the planned
  beats (``domain/storyboard.py``); deleted with its scene.

Paths are stored relative to the managed media roots (``uploads/...``, ``published/...``);
no image or video bytes, and no model context or KV cache, are ever stored.

Writer discipline: the scene runtime is the single writer - every write happens inside its
critical section (:meth:`save_step` per coordinator step, in one transaction), and startup
recovery runs before its lanes start. One connection serves all callers under a lock, so a
read from an API thread never sees a half-written step.

Space (post-S13 W28): deleted rows leave free pages and the write-ahead log keeps its size, so a delete alone never
shrinks the file. :meth:`SqliteSceneStore.usage` says about how much of the file the scenes' history and the cast's
records take and how much deleted rows left; :meth:`SqliteSceneStore.compact` gives that space back (checkpoint,
``VACUUM``, checkpoint), on the one connection under its lock, so no read or write of this process runs meanwhile.
The runtime decides when (never while anything renders: ``SceneRuntime.compact_database``).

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
import re
import sqlite3
import threading
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

from i_am_the_director_now.domain.types import (
    NotFound,
    DELETE_ALL,
    DELETE_ENTRY,
    DELETE_SCENE,
    DELETE_SEGMENT,
    DELETE_TAKE,
    TERMINAL_PHASES,
    AnchorInfo,
    Deletion,
    DirectionMode,
    EpochStart,
    EpochStatus,
    Phase,
    QueuedDirection,
    QueueState,
    ReferenceCrop,
    ReferenceImage,
    ReferencePerson,
    ReferenceView,
    RenderProfile,
    RevisionKind,
    RevisionResult,
    SeedMode,
    SessionRecord,
    Step,
    UploadRef,
)
from i_am_the_director_now.domain.takes import TakeRow
from i_am_the_director_now.media.gc import USER_DELETED_NOTE
from i_am_the_director_now.persistence.migrations import (
    SCHEMA_VERSION,
    MigrationReport,
    backup_files,
    migrate,
    refusal,
    remove_backups,
)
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
# The note of a media asset the user deleted (its row is ``retiring`` until the reclaimer removed it).
_LIVE_ASSET_STATES = ("active", "published", "orphan")
_SHA_RE = re.compile(r"^[0-9a-f]{64}$")
_CHUNK = 500  # SQL variables per statement
# W83: the scene a restart resumes (``preferences``; 0: none), written in the transaction of the step that changes it (a
# scene start, a continue, a delete that ends the live scene). A value naming a scene that no longer exists: none. No
# value (a database from before it): the latest scene, unless a delete ended the live scene after it.
EDITED_SCENE_KEY = "edited_scene"
# W28: the tables that hold the scenes' history (Delete history empties them) and the cast's records (Delete all
# actors empties them; W28b: with the trainings' rows and the caption drafts); every other table is the app's own
# records (settings, launches, the media journal and the delete records that keep media ids unique, LoRA detections).
HISTORY_TABLES = ("sessions", "scenes", "contexts", "facts", "takes", "scene_references", "reference_descriptions")
CAST_TABLES = ("actors", "actor_photos", "training_jobs", "crop_captions")


def _utc_now() -> datetime:
    return datetime.now(UTC)


@dataclass(frozen=True)
class MediaRoots:
    """The managed media roots that stored paths are relative to."""

    uploads: Path
    staging: Path
    published: Path
    cast: Path | None = None  # the cast folder (an actor's views are its crops), when known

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
    model: dict[str, Any] | None = None  # the scene's GPU bundle choice (scene_model.SceneModel JSON)
    framing: dict[str, Any] | None = None  # where its starting image was cut (None: centred, pre-U4)


@dataclass(frozen=True)
class StoredState:
    """What startup recovery reads first."""

    max_epoch: int
    max_revision: int
    max_context_revision: int
    session: SessionRow | None  # the live epoch (the edited scene: :meth:`SqliteSceneStore.live_epoch`)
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


def _walk(value: Any, key: str) -> Iterator[Any]:
    """Every value stored under ``key`` anywhere in a JSON value (sheet keys, image SHA-256)."""
    stack = [value]
    while stack:
        item = stack.pop()
        if isinstance(item, dict):
            for k, v in item.items():
                if k == key:
                    yield v
                stack.append(v)
        elif isinstance(item, list):
            stack.extend(item)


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
    "boundary_anchor_id", "boundary_anchor_sha256", "job_id", "bundle_id", "action_id", "anchor_id",
    "anchor_sha256", "error", "timings_json", "appearance", "appearance_origin", "conditioning_json",
    "prompts_json", "references_json", "recipe_json", "slot", "redo_json", "part_json",
    "appearance_people", "queue_json", "keyframe_json",
)  # fmt: skip
# A revision's segment slot, and whether it is its slot's active take (no ``takes`` row: the slot's
# own revision is). SQL fragments over ``scenes s LEFT JOIN takes t ON t.slot = <SLOT>``.
_SLOT = "COALESCE(s.slot, s.revision)"
_ACTIVE = f"s.revision = COALESCE(t.revision, {_SLOT})"


def _record_values(r: SessionRecord) -> tuple[Any, ...]:
    res = r.result
    return (
        r.revision, r.epoch, str(r.kind), str(r.status), r.instruction, r.resolved_prompt,
        None if r.direction_mode is None else str(r.direction_mode), r.director_failure, r.gpu_bundle_id,
        r.cpu_director_id, r.director_prompt_sha256, r.context_revision, _json(r.render_profile.to_json()),
        r.boundary_anchor_id, r.boundary_anchor_sha256, r.job_id, res.bundle_id, res.action_id,
        res.next_anchor_id, res.next_anchor_sha256, r.error, _json(r.timings_ms), r.appearance,
        r.appearance_origin, None if r.conditioning is None else _json(r.conditioning),
        None if not r.prompts else _json(r.prompts), None if r.references is None else _json(r.references),
        None if r.recipe is None else _json(r.recipe),
        r.slot, None if r.redo is None else _json(r.redo), None if r.part is None else _json(r.part),
        r.appearance_people, None if r.queue is None else _json(r.queue),
        None if r.keyframe is None else _json(r.keyframe),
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
        result=RevisionResult(row["bundle_id"], row["action_id"], row["anchor_id"], row["anchor_sha256"]),
        error=row["error"],
        timings_ms={k: float(v) for k, v in json.loads(row["timings_json"]).items()},
        appearance=row["appearance"],
        appearance_origin=row["appearance_origin"],
        appearance_people=row["appearance_people"],
        conditioning=None if row["conditioning_json"] is None else json.loads(row["conditioning_json"]),
        prompts=None if row["prompts_json"] is None else json.loads(row["prompts_json"]),
        references=None if row["references_json"] is None else json.loads(row["references_json"]),
        recipe=None if row["recipe_json"] is None else json.loads(row["recipe_json"]),
        slot=row["slot"],
        redo=None if row["redo_json"] is None else json.loads(row["redo_json"]),
        part=None if row["part_json"] is None else json.loads(row["part_json"]),
        queue=_loads(row["queue_json"]),
        keyframe=_loads(row["keyframe_json"]),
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
        """Open (creating if needed) and migrate the database file at ``db_path``.

        A database this build does not open (from an earlier build, of an unknown schema, or a newer build's) is
        refused before anything opens it for writing (:func:`.migrations.refusal`, post-S13 W48a): the
        :class:`.migrations.DatabaseRefused` raised says what to do, and the file stays exactly as it was."""
        db_path = Path(db_path)
        refused = refusal(db_path)
        if refused is not None:
            raise refused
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

    # -- the migration backups (post-S13 W28b) -------------------------------------------------

    def check(self) -> str | None:
        """The database's own checks: it is at this build's schema (``user_version`` and the recorded
        ``schema_version`` both :data:`SCHEMA_VERSION`) and SQLite's ``quick_check`` finds nothing wrong. Returns what
        failed, or None."""
        with self._lock:
            try:
                level = int(self._conn.execute("PRAGMA user_version").fetchone()[0])
                recorded = self._conn.execute("SELECT MAX(version) FROM schema_version").fetchone()[0]
                found = [str(r[0]) for r in self._conn.execute("PRAGMA quick_check").fetchall()]
            except sqlite3.Error as exc:
                return f"the database cannot be checked ({type(exc).__name__}: {exc})"
        if level != SCHEMA_VERSION or recorded != SCHEMA_VERSION:
            return f"the database is at schema {level} (recorded {recorded}), not {SCHEMA_VERSION}"
        if found != ["ok"]:
            return f"SQLite's quick check found a problem: {'; '.join(found[:3])}"
        return None

    def backups(self) -> list[Path]:
        """The migration backups next to the database file (none for an in-memory database)."""
        return [] if self.db_path is None else backup_files(self.db_path)

    def settle_backups(self) -> tuple[list[Path], str | None]:
        """A start's last word on the migration backups: once the database opened at the current schema (this start's
        migration, if any, committed) and the launch's checks passed - startup recovery restored the scene from it, the
        launch record was written, :meth:`check` finds nothing - every backup next to it has done its job and is
        deleted: this start's, an earlier update's, the one a restore was copied from. A failed check keeps them all
        (the reason is returned and logged by the caller). Returns ``(removed, kept_reason)``."""
        found = self.backups()
        if not found:
            return [], None
        problem = self.check()
        if problem is not None:
            return [], problem
        assert self.db_path is not None
        removed, failed = remove_backups(self.db_path)
        return removed, None if not failed else f"{len(failed)} backup(s) could not be deleted now (in use)"

    def describe(self) -> dict[str, Any]:
        return {
            "file": None if self.db_path is None else self.db_path.name,
            "schema_version": SCHEMA_VERSION,
            "journal_mode": self.journal_mode,
            "migration": self.migration.to_json(),
        }

    # -- space (W28) -----------------------------------------------------------------------

    def file_bytes(self) -> int:
        """The database's bytes on disk: the file and its write-ahead log (in memory: its pages)."""
        if self.db_path is None:
            with self._lock:
                return int(self._conn.execute("PRAGMA page_count").fetchone()[0]) * self._page_size()
        total = 0
        for path in (self.db_path, self.db_path.with_name(self.db_path.name + "-wal")):
            try:
                total += path.stat().st_size
            except OSError:
                continue
        return total

    def _page_size(self) -> int:
        return int(self._conn.execute("PRAGMA page_size").fetchone()[0])

    def usage(self) -> dict[str, int]:
        """About how much of the file each kind of record takes: the pages in use shared out by each table's stored
        bytes (``history_bytes``: :data:`HISTORY_TABLES`, ``cast_bytes``: :data:`CAST_TABLES`; the rest is the app's
        own records: settings, launches, the media journal), ``free_bytes`` (what deleted rows left and the write-ahead
        log: :meth:`compact` returns it), and the counts of history entries and actors."""
        with self._lock:
            page = self._page_size()
            pages = int(self._conn.execute("PRAGMA page_count").fetchone()[0])
            free_pages = int(self._conn.execute("PRAGMA freelist_count").fetchone()[0])
            stored: dict[str, int] = {}
            tables = self._conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'"
                                        " AND name NOT LIKE 'sqlite_%'").fetchall()  # fmt: skip
            for (table,) in tables:
                columns = [row[1] for row in self._conn.execute(f'PRAGMA table_info("{table}")').fetchall()]
                if not columns:
                    continue
                parts = " + ".join(f'COALESCE(LENGTH(CAST("{c}" AS BLOB)), 0)' for c in columns)
                stored[table] = int(self._conn.execute(f'SELECT COALESCE(SUM({parts}), 0) FROM "{table}"').fetchone()[0])
            entries = int(self._conn.execute("SELECT COUNT(*) FROM scenes").fetchone()[0])
            actors = int(self._conn.execute("SELECT COUNT(*) FROM actors").fetchone()[0])
        used = (pages - free_pages) * page
        total = sum(stored.values())

        def share(tables: Sequence[str]) -> int:
            return round(used * sum(stored.get(t, 0) for t in tables) / total) if total else 0

        return {"file_bytes": self.file_bytes(), "history_bytes": share(HISTORY_TABLES),
                "cast_bytes": share(CAST_TABLES), "free_bytes": max(0, self.file_bytes() - used),
                "history_entries": entries, "actors": actors}  # fmt: skip

    def compact(self) -> dict[str, Any]:
        """Give the space deleted rows left back to the disk: the write-ahead log is checkpointed, the file rebuilt
        (``VACUUM``, its working copy in memory, never in a temp folder) and the log emptied, on this one connection
        under its lock (no read or write of this process runs meanwhile; a reader in another process, such as the
        doctor, only delays the log's emptying: ``complete`` False, the next checkpoint finishes it). The caller makes
        sure nothing renders. Returns the bytes before and after."""
        with self._lock:
            self._check_writable()
            before = self.file_bytes()
            if self.db_path is not None:
                self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
            self._conn.execute("PRAGMA temp_store = MEMORY")
            try:
                self._conn.execute("VACUUM")
            finally:
                self._conn.execute("PRAGMA temp_store = DEFAULT")
            busy = 0
            if self.db_path is not None:
                busy = int(self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0])
            return {"before": before, "after": self.file_bytes(), "complete": not busy}

    def _check_writable(self) -> None:
        if self._closed:
            raise sqlite3.ProgrammingError("the database is closed")
        if self._conn.in_transaction:  # never: every transaction ends inside the lock
            raise sqlite3.OperationalError("a transaction is open")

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

    def save_step(self, step: Step, *, scene: Mapping[str, Any] | None = None) -> None:
        """Persist what one coordinator step changed, atomically (one transaction). ``scene`` (W45): a scene start's
        own records (``model``, ``framing``) for the epoch this step starts, written in the same transaction, and the
        ``storyboard`` that becomes the new scene's (W66: ``{"from", "to", "board"}``, its scopes and what it is)."""
        if not (step.records or step.commit or step.epoch_start or step.epoch_status or step.references or step.takes
                or step.take_published or step.context or step.deletion or step.queue
                or step.reference_sets or step.edited is not None):  # fmt: skip
            return
        now = self._now()
        with self._transaction() as db:
            if step.edited is not None:  # W83: with the step that changes it, or not at all
                db.execute("INSERT INTO preferences (key, value, schema_version) VALUES (?, ?, ?)"
                           " ON CONFLICT (key) DO UPDATE SET value = excluded.value, schema_version = excluded.schema_version",
                           (EDITED_SCENE_KEY, _json(int(step.edited)), SCHEMA_VERSION))  # fmt: skip
            if step.deletion is not None:  # before the head fallback it may commit
                self._apply_deletion(db, step.deletion, now)
            if step.epoch_start is not None:
                self._insert_epoch(db, step.epoch_start, now)
                if scene:
                    db.execute("UPDATE sessions SET model_json = ?, framing_json = ?, updated_at = ? WHERE epoch = ?",
                               (None if scene.get("model") is None else _json(dict(scene["model"])),
                                None if scene.get("framing") is None else _json(dict(scene["framing"])), now,
                                step.epoch_start.epoch))  # fmt: skip
                    moved = scene.get("storyboard")
                    if moved is not None:
                        db.execute("DELETE FROM storyboards WHERE scope = ?", (moved["from"],))
                        self._put_storyboard(db, moved["to"], step.epoch_start.epoch, moved["board"], now)
            for record in step.records:
                self._upsert_record(db, record, now)
            if step.commit is not None:
                self._commit_head(db, *step.commit, now)
            if step.take_published is not None:  # a body redo's take (the head does not move)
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
            if step.epoch_status is not None and step.epoch_status[1] is not EpochStatus.NONE:
                epoch, status = step.epoch_status  # NONE: the live scene was deleted (no row is left to mark)
                db.execute("UPDATE sessions SET status = ?, updated_at = ? WHERE epoch = ?", (str(status), now, epoch))
            if step.references is not None:
                self._replace_references(db, *step.references, now)
            for queue in step.queue:  # after the epoch row exists (a deleted one is no longer updated)
                db.execute("UPDATE sessions SET queue_json = ?, updated_at = ? WHERE epoch = ?",
                           (_json(self._queue_json(queue)), now, queue.epoch))  # fmt: skip
            for revision, references in step.reference_sets:  # after its record row exists
                db.execute("UPDATE scenes SET reference_set_json = ? WHERE revision = ?",
                           (_json([self._image_json(r) for r in references]), revision))  # fmt: skip

    # -- the direction queue -----------------------------------------------------------------------

    def _image_json(self, ref: ReferenceImage) -> dict[str, Any]:
        """One reference image as the queue and a revision's reference set store it (paths relative to the roots)."""
        item: dict[str, Any] = {"ref_id": ref.ref_id, "role": ref.role, "label": ref.label,
                                "ref": self.roots.ref(ref.path), "sha256": ref.sha256, "width": ref.width,
                                "height": ref.height}  # fmt: skip
        if ref.lora_id is not None:
            item["lora_id"] = ref.lora_id
        if ref.actor_id is not None:
            item["actor_id"] = ref.actor_id
        if ref.views:
            item["views"] = [{"kind": v.kind, "ref": self.roots.ref(v.path), "sha256": v.sha256} for v in ref.views]
        if ref.person is not None:
            item["person"] = self._person_json(ref.person)
        if ref.face_only:
            item["face_only"] = True
        return item

    def _image_from(self, item: Mapping[str, Any]) -> ReferenceImage:
        views = tuple(ReferenceView(v["kind"], str(self.roots.path(v["ref"])), v["sha256"])
                      for v in item.get("views") or ())  # fmt: skip
        return ReferenceImage(item["ref_id"], item["role"], item["label"], str(self.roots.path(item["ref"])),
                              item["sha256"], int(item["width"]), int(item["height"]), lora_id=item.get("lora_id"),
                              actor_id=item.get("actor_id"), views=views, person=self._person_from(item.get("person")),
                              face_only=bool(item.get("face_only")))  # fmt: skip

    # A subject's faces, pick and crops (paths relative to the roots), as the live set, the queue and each revision's
    # reference set keep them.

    def _person_json(self, person: ReferencePerson) -> dict[str, Any]:
        def crop(c: ReferenceCrop | None) -> dict[str, Any] | None:
            return None if c is None else {"ref_id": c.ref_id, "ref": self.roots.ref(c.path), "sha256": c.sha256,
                                           "width": c.width, "height": c.height, "box": list(c.box)}  # fmt: skip

        out = {"faces": [[round(v, 1) for v in f] for f in person.faces], "detector": person.detector,
               "note": person.note, "face": person.face, "origin": person.origin, "person": crop(person.person),
               "head": crop(person.head)}  # fmt: skip
        return out

    def _person_from(self, data: Any) -> ReferencePerson | None:
        if not isinstance(data, Mapping):
            return None

        def crop(c: Any) -> ReferenceCrop | None:
            if not isinstance(c, Mapping):
                return None
            box = tuple(int(v) for v in c["box"])
            return ReferenceCrop(c["ref_id"], str(self.roots.path(c["ref"])), c["sha256"], int(c["width"]),
                                 int(c["height"]), (box[0], box[1], box[2], box[3]))  # fmt: skip

        faces = tuple((float(f[0]), float(f[1]), float(f[2]), float(f[3])) for f in data.get("faces") or ())
        face = data.get("face")
        return ReferencePerson(faces, data.get("detector"), data.get("note"), None if face is None else int(face),
                               data.get("origin"), crop(data.get("person")), crop(data.get("head")))  # fmt: skip

    def reference_set(self, revision: int) -> tuple[ReferenceImage, ...] | None:
        """The reference set a revision was made with (``scenes.reference_set_json``); None when none
        was kept (a revision of an earlier build) or it is unreadable."""
        rows = self._query("SELECT reference_set_json FROM scenes WHERE revision = ?", (revision,))
        data = _loads(rows[0]["reference_set_json"]) if rows else None
        if not isinstance(data, list):
            return None
        try:
            return tuple(self._image_from(item) for item in data)
        except (KeyError, TypeError, ValueError):
            return None

    def _queue_json(self, queue: QueueState) -> dict[str, Any]:
        """``sessions.queue_json``: the waiting directions in order, each with the reference set it renders with."""
        return {"waiting": [{"revision": w.revision, "split": w.split,
                             "references": [self._image_json(r) for r in w.references]} for w in queue.waiting],
                "held": queue.held}  # fmt: skip

    def live_queue(self, epoch: int) -> QueueState | None:
        """The scene's persisted direction queue; None when none was kept (a scene of an earlier build, which kept at
        most one pending instruction and never restored it) or it is unreadable."""
        rows = self._query("SELECT queue_json FROM sessions WHERE epoch = ?", (epoch,))
        data = _loads(rows[0]["queue_json"]) if rows else None
        if not isinstance(data, dict):
            return None
        try:
            waiting = []
            for entry in data.get("waiting") or ():
                images = tuple(self._image_from(item) for item in entry.get("references") or ())
                waiting.append(QueuedDirection(int(entry["revision"]), images, bool(entry.get("split"))))
            held = data.get("held")
            return QueueState(epoch, tuple(waiting), None if held is None else int(held))
        except (KeyError, TypeError, ValueError):
            return None

    def _insert_epoch(self, db: sqlite3.Connection, start: EpochStart, now: str) -> None:
        provenance = None if start.seed_prompt is None else SEED_PROMPT_PROVENANCE
        upload_ref = self.roots.ref(start.upload.path)
        width, height = (None, None) if start.profile is None else (start.profile.width, start.profile.height)
        db.execute(
            "INSERT INTO sessions (epoch, seed_mode, seed_prompt, seed_prompt_provenance, opening_revision,"
            " upload_ref, upload_sha256, status, render_width, render_height, started_at, updated_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (start.epoch, str(start.mode), start.seed_prompt, provenance, start.revision, upload_ref,
             start.upload.sha256, str(EpochStatus.INITIALIZING), width, height, now, now),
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
        history, kept until the user deletes its scene (no server hold keeps it, and the reclaimer never removes it).
        """
        db.execute("DELETE FROM scene_references WHERE epoch = ?", (epoch,))
        for slot, ref in enumerate(references, 1):
            upload_ref = self.roots.ref(ref.path)
            views = None if not ref.views else _json(
                [{"kind": v.kind, "ref": self.roots.ref(v.path), "sha256": v.sha256} for v in ref.views])  # fmt: skip
            person = None
            if ref.person is not None or ref.face_only:
                person = _json({"person": None if ref.person is None else self._person_json(ref.person),
                                "face_only": ref.face_only})  # fmt: skip
            db.execute(
                "INSERT INTO scene_references (epoch, slot, ref_id, role, label, upload_ref, sha256, width, height,"
                " updated_at, lora_id, actor_id, views_json, person_json)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (epoch, slot, ref.ref_id, ref.role, ref.label, upload_ref, ref.sha256, ref.width, ref.height, now,
                 ref.lora_id, ref.actor_id, views, person),
            )  # fmt: skip
            uploads = [(ref.ref_id, upload_ref, "scene reference image")]
            uploads += [(c.ref_id, self.roots.ref(c.path), "scene reference crop")
                        for c in (ref.person.crops() if ref.person is not None else ())]  # fmt: skip
            for ref_id, ref_path, note in uploads:
                db.execute(
                    "INSERT OR IGNORE INTO assets (id, kind, path, state, epoch, revision, note, updated_at)"
                    " VALUES (?, 'upload', ?, 'active', ?, (SELECT opening_revision FROM sessions WHERE epoch = ?),"
                    " ?, ?)",
                    (f"upload:{ref_id}", ref_path, epoch, epoch, note, now),
                )

    def _insert_context(self, db: sqlite3.Connection, ctx: SceneContext, now: str) -> None:
        inserted = db.execute(
            "INSERT OR IGNORE INTO contexts (context_revision, epoch, anchor_revision, summary, appearance,"
            " appearance_origin, appearance_revision, references_sha256, appearance_people, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (ctx.context_revision, ctx.epoch, ctx.anchor_revision, ctx.summary, ctx.appearance or None,
             ctx.appearance_origin or None, ctx.appearance_revision or None, ctx.appearance_references or None,
             ctx.appearance_people, now),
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
        """Every published bundle of the epoch, every take of every slot, in revision order."""
        rows = self._query(
            "SELECT bundle_id FROM scenes WHERE epoch = ? AND status = 'published' AND bundle_id IS NOT NULL"
            " ORDER BY revision",
            (epoch,),
        )
        return [row["bundle_id"] for row in rows]

    def published_takes(self, epoch: int) -> list[TakeRow]:
        """W46b (F8): the epoch's published takes that carry a segment, in revision order, as a take list shows them:
        only those columns of their records (no prompt, recipe or director record is read or parsed)."""
        rows = self._query(
            "SELECT revision, COALESCE(slot, revision) AS slot_id, bundle_id, instruction, anchor_sha256,"
            " json_extract(redo_json, '$.mode') AS redo_mode FROM scenes"
            " WHERE epoch = ? AND status = 'published' AND bundle_id IS NOT NULL AND bundle_id != '' AND kind != ?"
            " ORDER BY revision",
            (epoch, str(RevisionKind.LITERAL_ANCHOR)),
        )
        return [TakeRow(r["revision"], r["slot_id"], r["bundle_id"], r["instruction"], r["anchor_sha256"],
                        r["redo_mode"]) for r in rows]  # fmt: skip

    def active_takes(self, epoch: int | None = None) -> dict[int, int]:
        """Slot -> active take for the slots whose active take is not their first revision."""
        where, params = ("WHERE epoch = ?", (epoch,)) if epoch is not None else ("", ())
        return {row["slot"]: row["revision"] for row in self._query(f"SELECT slot, revision FROM takes {where}", params)}

    def context_after_slot(self, epoch: int, slot: int | None, anchor_sha256: str | None) -> SceneContext | None:
        """The director context as it was committed after ``slot`` ended on ``anchor_sha256`` (the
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

    def set_scene_model(self, epoch: int, model: Mapping[str, Any]) -> bool:
        """The GPU bundle chosen for the scene when it started; False when there is no such epoch."""
        with self._transaction() as db:
            changed = db.execute("UPDATE sessions SET model_json = ?, updated_at = ? WHERE epoch = ?",
                                 (_json(dict(model)), self._now(), int(epoch))).rowcount  # fmt: skip
        return changed == 1

    def set_scene_framing(self, epoch: int, framing: Mapping[str, Any]) -> bool:
        """Where the scene's starting image was cut; False when there is no such epoch."""
        with self._transaction() as db:
            changed = db.execute("UPDATE sessions SET framing_json = ?, updated_at = ? WHERE epoch = ?",
                                 (_json(dict(framing)), self._now(), int(epoch))).rowcount  # fmt: skip
        return changed == 1

    # -- storyboards (W42) ------------------------------------------------------------------------------

    def load_storyboard(self, scope: str) -> dict[str, Any] | None:
        """The storyboard ``scope`` (``new`` or ``scene:<epoch>``) as saved, or None."""
        rows = self._query("SELECT storyboard_json FROM storyboards WHERE scope = ?", (scope,))
        return _loads(rows[0]["storyboard_json"]) if rows else None

    def save_storyboard(self, scope: str, epoch: int | None, storyboard: Mapping[str, Any]) -> None:
        with self._transaction() as db:
            self._put_storyboard(db, scope, epoch, storyboard, self._now())

    @staticmethod
    def _put_storyboard(db: sqlite3.Connection, scope: str, epoch: int | None, storyboard: Mapping[str, Any],
                        now: str) -> None:  # fmt: skip
        db.execute(
            "INSERT INTO storyboards (scope, epoch, storyboard_json, updated_at) VALUES (?, ?, ?, ?)"
            " ON CONFLICT (scope) DO UPDATE SET epoch = excluded.epoch, storyboard_json = excluded.storyboard_json,"
            " updated_at = excluded.updated_at", (scope, epoch, _json(dict(storyboard)), now))  # fmt: skip

    def delete_storyboard(self, scope: str) -> bool:
        with self._transaction() as db:
            return db.execute("DELETE FROM storyboards WHERE scope = ?", (scope,)).rowcount == 1

    def storyboards(self) -> list[dict[str, Any]]:
        """Every saved storyboard (the keyframe collector keeps their pictures)."""
        return [_loads(row["storyboard_json"]) for row in self._query("SELECT storyboard_json FROM storyboards")]

    def unmade_keyframe_drafts(self) -> set[str]:
        """W86: the keyframe drafts that direction records of any scene name and that were not made into a segment
        (the keyframe column alone: a failed, cleared or stopped direction keeps its end picture until its History entry
        or its scene is deleted)."""
        rows = self._query("SELECT keyframe_json FROM scenes WHERE keyframe_json IS NOT NULL AND status != ?",
                           (str(Phase.PUBLISHED),))  # fmt: skip
        out = set()
        for row in rows:
            keyframe = _loads(row["keyframe_json"])
            if isinstance(keyframe, Mapping) and isinstance(keyframe.get("draft"), str):
                out.add(keyframe["draft"])
        return out

    def save_preferences(self, preferences: Mapping[str, Any]) -> None:
        with self._transaction() as db:
            db.executemany(
                "INSERT INTO preferences (key, value, schema_version) VALUES (?, ?, ?)"
                " ON CONFLICT (key) DO UPDATE SET value = excluded.value, schema_version = excluded.schema_version",
                [(key, _json(value), SCHEMA_VERSION) for key, value in sorted(preferences.items())],
            )

    def save_reference_description(self, sha256: str, role: str, request_sha256: str, director_id: str,
                                   description: str) -> None:  # fmt: skip
        """Cache the director's description of a reference image (the first one stays)."""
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

    # -- deleting history ------------------------------------------------------------
    #
    # A plan is read here (what goes, from rows) and applied by :meth:`save_step` in ONE transaction with the step that
    # carries it: the rows go, the media's asset rows become ``retiring`` (the reclaimer removes the files at once, or
    # when the lease that keeps one ends; a crash leaves ``retiring`` rows that the startup run completes) and a
    # ``deletions`` row records it. Cast, training, sheets, preferences, model launches and LoRA detections are never
    # touched; the asset rows stay (as the journal; the reclaimer purges a ``deleted`` one once the id floors, the
    # ``deletions`` rows among them, cover its ids: W46b).

    def plan_scenes(self, epochs: Sequence[int], kind: str = DELETE_SCENE) -> Deletion:
        """Everything of the scenes ``epochs``: sessions, records, takes, contexts, reference links, media, the cached
        descriptions nothing else uses. Raises KeyError for an unknown scene."""
        wanted = tuple(sorted({int(e) for e in epochs}))
        known = {row["epoch"] for row in self._query("SELECT epoch FROM sessions")}
        unknown = [e for e in wanted if e not in known]
        if unknown or (kind != DELETE_ALL and not wanted):
            raise NotFound(f"no scene {unknown[0] if unknown else ''}".strip())
        scope = set(wanted)
        records = [r for r in self.records() if r.epoch in scope]
        contexts = tuple(row["context_revision"] for row in self._query("SELECT epoch, context_revision FROM contexts")
                         if row["epoch"] in scope)  # fmt: skip
        assets = [row["id"] for row in self.assets() if row["epoch"] in scope and row["kind"] in ("bundle", "upload")
                  and row["state"] in _LIVE_ASSET_STATES]  # fmt: skip
        gone = {r.revision for r in records}
        shas = self._unshared_descriptions(scope)
        return self._plan(kind, None if kind == DELETE_ALL else wanted[0], records, gone, contexts, assets,
                          epochs=wanted, description_shas=shas)  # fmt: skip

    def plan_segment(self, epoch: int, slot: int) -> Deletion:
        """Segment ``slot`` of scene ``epoch`` and everything after it in the scene: every record whose slot is that
        one or a later one (their takes, redos and history entries), their contexts and their media. Raises KeyError
        when ``slot`` is not a published segment of the scene."""
        if self.session(epoch) is None:
            raise NotFound(f"no scene {epoch}")
        records = list(self.records(epoch=epoch))
        if slot not in self.segment_slots(epoch):
            raise NotFound(f"segment {slot} is not part of scene {epoch}")
        doomed = [r for r in records if r.slot_id >= slot]
        gone = {r.revision for r in doomed}
        contexts = tuple(row["context_revision"] for row in self._query(
            "SELECT context_revision, anchor_revision FROM contexts WHERE epoch = ?", (epoch,))
            if row["anchor_revision"] in gone)  # fmt: skip
        return self._plan(DELETE_SEGMENT, epoch, doomed, gone, contexts, self._bundle_assets(doomed),
                          slots=tuple(sorted({r.slot_id for r in doomed})), target=slot)  # fmt: skip

    def plan_revision(self, revision: int) -> Deletion:
        """One history entry (no published media: ``entry``) or one published take (``take``). The rules about what may
        go (the active take, an opening, work in progress) are the runtime's; this only reads what it would remove."""
        record = self.load_record(revision)
        if record is None:
            raise NotFound(f"no history entry {revision}")
        published = record.status is Phase.PUBLISHED and bool(record.result.bundle_id)
        latest = self._query("SELECT MAX(context_revision) AS c FROM contexts WHERE epoch = ?", (record.epoch,))
        newest = latest[0]["c"] if latest else None
        contexts = tuple(row["context_revision"] for row in self._query(
            "SELECT context_revision FROM contexts WHERE epoch = ? AND anchor_revision = ?", (record.epoch, revision))
            if row["context_revision"] != newest)  # fmt: skip
        return self._plan(DELETE_TAKE if published else DELETE_ENTRY, record.epoch, [record], {revision}, contexts,
                          self._bundle_assets([record]), target=revision)  # fmt: skip

    def segment_slots(self, epoch: int) -> list[int]:
        """The scene's slots in order whose active take is published (its starting image's included)."""
        active = self.active_takes(epoch)
        found = [r.slot_id for r in self.records(epoch=epoch)
                 if r.status is Phase.PUBLISHED and r.result.bundle_id and r.revision == active.get(r.slot_id, r.slot_id)]
        return sorted(found)

    def _bundle_assets(self, records: Sequence[SessionRecord]) -> list[str]:
        ids = {f"bundle:{r.result.bundle_id}" for r in records if r.result.bundle_id}
        return [row["id"] for row in self.assets() if row["id"] in ids and row["state"] in _LIVE_ASSET_STATES]

    def _plan(self, kind: str, epoch: int | None, records: Sequence[SessionRecord], gone: set[int],
              contexts: Sequence[int], assets: Sequence[str], **fields: Any) -> Deletion:  # fmt: skip
        active = self.active_takes()
        segments = takes = entries = 0
        bundles: list[tuple[int, str]] = []
        for r in records:
            if r.status is Phase.PUBLISHED and r.result.bundle_id:
                if r.kind is RevisionKind.LITERAL_ANCHOR:
                    continue  # the starting image: not a segment
                if r.revision == active.get(r.slot_id, r.slot_id):
                    segments += 1
                    bundles.append((r.slot_id, r.result.bundle_id))
                else:
                    takes += 1
            elif r.status is not Phase.PUBLISHED:
                entries += 1
        return Deletion(kind, epoch, revisions=tuple(sorted(gone)), contexts=tuple(sorted(set(contexts))),
                        assets=tuple(sorted(set(assets))), segments=segments, takes=takes, entries=entries,
                        bundle_ids=tuple(b for _, b in sorted(bundles)), **fields)  # fmt: skip

    def _unshared_descriptions(self, epochs: set[int]) -> tuple[str, ...]:
        """The reference images (SHA-256 with a cached description) only the scenes ``epochs`` used. (W49: the
        composed reference and face sheets, and their cleanup here, went with identity hold.)"""
        gone_shas: set[str] = set()
        kept_shas: set[str] = set()
        for row in self._query("SELECT epoch, references_json FROM scenes"):
            found = {v for v in _walk(_loads(row["references_json"]), "sha256") if isinstance(v, str)}
            (gone_shas if row["epoch"] in epochs else kept_shas).update(found)
        for row in self._query("SELECT epoch, sha256, person_json FROM scene_references"):
            found = {row["sha256"], *(v for v in _walk(_loads(row["person_json"]), "sha256") if isinstance(v, str))}
            (gone_shas if row["epoch"] in epochs else kept_shas).update(found)
        cached = {row["sha256"] for row in self._query("SELECT DISTINCT sha256 FROM reference_descriptions")}
        return tuple(sorted({s for s in gone_shas - kept_shas if _SHA_RE.match(s)} & cached))

    def _apply_deletion(self, db: sqlite3.Connection, d: Deletion, now: str) -> None:
        """Remove what ``d`` names (inside :meth:`save_step`'s transaction; children before their parents)."""

        def run(sql: str, values: Sequence[Any], *before: Any) -> int:
            values, count = list(values), 0
            for i in range(0, len(values), _CHUNK):
                chunk = values[i : i + _CHUNK]
                count += db.execute(sql.format(marks=", ".join("?" for _ in chunk)), (*before, *chunk)).rowcount
            return count

        epochs, contexts = list(d.epochs), list(d.contexts)
        run("DELETE FROM facts WHERE context_revision IN ({marks})", contexts)
        run("DELETE FROM facts WHERE context_revision IN (SELECT context_revision FROM contexts WHERE epoch IN ({marks}))",
            epochs)  # fmt: skip
        run("DELETE FROM contexts WHERE context_revision IN ({marks})", contexts)
        run("DELETE FROM contexts WHERE epoch IN ({marks})", epochs)
        run("DELETE FROM takes WHERE slot IN ({marks})", list(d.slots))
        run("DELETE FROM takes WHERE epoch IN ({marks})", epochs)
        run("DELETE FROM scene_references WHERE epoch IN ({marks})", epochs)
        run("DELETE FROM scenes WHERE revision IN ({marks})", list(d.revisions))
        run("DELETE FROM scenes WHERE epoch IN ({marks})", epochs)
        run("DELETE FROM sessions WHERE epoch IN ({marks})", epochs)
        run("DELETE FROM storyboards WHERE epoch IN ({marks})", epochs)  # W42: a scene's storyboard goes with it
        retired = run("UPDATE assets SET state = 'retiring', note = ?, updated_at = ? WHERE id IN ({marks})"
                      " AND state IN ('active', 'published', 'orphan')", list(d.assets), USER_DELETED_NOTE, now)  # fmt: skip
        run("DELETE FROM reference_descriptions WHERE sha256 IN ({marks})", list(d.description_shas))
        db.execute(
            "INSERT INTO deletions (kind, epoch, target, max_epoch, max_revision, ended_live, revisions, assets, bytes,"
            " deleted_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (d.kind, d.epoch, d.target, max([*d.epochs, d.epoch or 0]) or None, max(d.revisions, default=None),
             int(d.ends_live), len(d.revisions), retired, int(d.bytes), now),
        )  # fmt: skip

    def deletions(self) -> list[dict[str, Any]]:
        return [dict(row) for row in self._query("SELECT * FROM deletions ORDER BY id")]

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
                           actor_id=row["actor_id"], views=self._views(row["views_json"]),
                           **self._person_row(row["person_json"]))  # fmt: skip
            for row in rows
        )

    def _person_row(self, raw: str | None) -> dict[str, Any]:
        """A live reference's faces, pick and Face only switch as stored (none: as before); unreadable: none."""
        data = _loads(raw)
        if not isinstance(data, Mapping):
            return {}
        try:
            return {"person": self._person_from(data.get("person")), "face_only": bool(data.get("face_only"))}
        except (KeyError, TypeError, ValueError, IndexError):
            return {"face_only": bool(data.get("face_only"))}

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
        """Every scene epoch, oldest first, with the time it started (the scene list)."""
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
            model=_loads(row["model_json"]),
            framing=_loads(row["framing_json"]),
        )

    def live_epoch(self) -> int | None:
        """The epoch a restart resumes (W83): the stored edited scene (:data:`EDITED_SCENE_KEY`; 0, or a scene that no
        longer exists: none); with no stored value, the latest session, unless a delete ended the live scene after it
        (then no earlier scene becomes live again)."""
        with self._lock:
            row = self._conn.execute("SELECT value FROM preferences WHERE key = ?", (EDITED_SCENE_KEY,)).fetchone()
            if row is not None:
                edited = _loads(row[0])
                if not isinstance(edited, int) or isinstance(edited, bool) or edited <= 0:
                    return None
                found = self._conn.execute("SELECT 1 FROM sessions WHERE epoch = ?", (edited,)).fetchone()
                return edited if found is not None else None
            latest = int(self._conn.execute("SELECT COALESCE(MAX(epoch), 0) FROM sessions").fetchone()[0])
            ended = int(self._conn.execute(
                "SELECT COALESCE(MAX(max_epoch), 0) FROM deletions WHERE ended_live = 1").fetchone()[0])  # fmt: skip
        return latest if latest and latest > ended else None

    def load_state(self) -> StoredState:
        with self._lock:
            one = lambda sql: int(self._conn.execute(sql).fetchone()[0])  # noqa: E731
            # A deleted epoch or revision number is never used again (the deletions' id floors).
            max_epoch = max(one("SELECT COALESCE(MAX(epoch), 0) FROM sessions"),
                            one("SELECT COALESCE(MAX(max_epoch), 0) FROM deletions"))  # fmt: skip
            max_revision = max(one("SELECT COALESCE(MAX(revision), 0) FROM scenes"),
                               one("SELECT COALESCE(MAX(max_revision), 0) FROM deletions"))  # fmt: skip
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
            live = self.live_epoch()
            session = self.session(live) if live else None
        return StoredState(max_epoch, max_revision, max_context, session, unfinished, known)

    def assets(self, state: str | None = None) -> list[dict[str, Any]]:
        sql = "SELECT * FROM assets" + (" WHERE state = ?" if state else "") + " ORDER BY id"
        return [dict(row) for row in self._query(sql, (state,) if state else ())]

    def id_floors(self) -> tuple[int, int]:
        """The newest epoch and revision the database keeps outside ``assets`` (its sessions and records, and the
        deletions' id floors): no number at most these is used again, whatever ``assets`` holds (``load_state``)."""
        with self._lock:
            one = lambda sql: int(self._conn.execute(sql).fetchone()[0])  # noqa: E731
            epoch = max(one("SELECT COALESCE(MAX(epoch), 0) FROM sessions"),
                        one("SELECT COALESCE(MAX(max_epoch), 0) FROM deletions"))  # fmt: skip
            revision = max(one("SELECT COALESCE(MAX(revision), 0) FROM scenes"),
                           one("SELECT COALESCE(MAX(max_revision), 0) FROM deletions"))  # fmt: skip
        return epoch, revision

    def purge_assets(self, asset_ids: Sequence[str]) -> int:
        """W46b (F8): drop ``deleted`` journal rows (the reclaimer's, for entries gone from disk whose ids the floors
        cover); a row in any other state is never dropped. Returns how many went."""
        removed = 0
        ids = list(dict.fromkeys(asset_ids))
        with self._transaction() as db:
            for start in range(0, len(ids), 500):
                chunk = ids[start : start + 500]
                marks = ", ".join("?" for _ in chunk)
                removed += db.execute(f"DELETE FROM assets WHERE state = 'deleted' AND id IN ({marks})", chunk).rowcount
        return removed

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
        """One stored context revision with its facts and the last committed beats: the active take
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
                appearance_people=row["appearance_people"],
            )
