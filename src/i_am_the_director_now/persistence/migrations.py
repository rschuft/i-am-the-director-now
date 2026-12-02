"""The SQLite schema: one baseline and the additive migrations after it (post-S13 W48a).

The schema level is ``PRAGMA user_version`` and each applied migration is also recorded in ``schema_version``
(architecture "Compatibility contract": back up the DB, apply a numbered migration, record the schema version).

**The baseline** (post-S13 W48a, the Owner, 2026-11-29: "I am the sole user currently and the app is stopped. You
don't need to migrate or support prior states if we want to clean up."). The migration chain of the earlier builds
(schema 1 to 26) is replaced by one baseline schema, :data:`BASELINE_VERSION` 27: exactly the tables and columns the
current code reads and writes, created in one step on an empty database. Its number continues the old chain, so no
earlier build's database ever carries it and an earlier build refuses a baseline database as newer than it knows
(its own migrations never run on one).

**Refusals** (:func:`refusal`, read-only, before anything opens the file for writing). A database from an earlier
build (schema 1 to 26), one whose level is not a schema this build knows (an unversioned file holding tables, a level
that disagrees with its recorded ``schema_version``, a file SQLite cannot read as a database) and one written by a
newer build are refused at start-up with a plain message: the fact and what to do. The app never deletes, renames or
alters such a file: the user removes it, and the next start makes a new, empty database.

**Later migrations** go forward from the baseline only, numbered 28, 29, ... (:data:`MIGRATIONS`): an additive,
nullable column or a new table (NULL means "as before"). Rules:

* migrations run in order on open, each in ONE transaction (``BEGIN IMMEDIATE`` ... ``COMMIT``) together with its
  ``schema_version`` row and the ``user_version`` bump, so a failure leaves the previous level intact;
* before the first migration is applied to an EXISTING database (at the baseline or later), a consistent copy is
  written next to it (``<name>.v<level>-<UTC stamp>.bak``, via the SQLite backup API); a fresh database needs none;
* post-S13 W28b (the Owner: backups before updates or migrations are cleaned up automatically): a backup is the
  safety net of the start that wrote it. It stays while the migration or the migrated database's checks fail (the
  failure names it), and every backup goes once a start opened the database at the current schema and it passed
  the start's checks (``SqliteSceneStore.settle_backups``, called by the app's launch);
* applying migrations again is a no-op (idempotent).

Statements are plain DDL; nothing here stores media bytes.
"""

from __future__ import annotations

import os
import re
import sqlite3
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path


class SchemaError(RuntimeError):
    """The database schema cannot be brought to the level this build needs."""


class DatabaseRefused(SchemaError):
    """A database this build does not open: the fact (``fact``) and what the user can do (``fix``). Its text is
    user-facing: the app's console and the doctor show it as it is."""

    def __init__(self, fact: str, fix: str, level: int | None = None) -> None:
        super().__init__(f"{fact} {fix}")
        self.fact = fact
        self.fix = fix
        self.level = level  # the file's ``user_version`` (None: unreadable)


class SchemaFromEarlierBuild(DatabaseRefused):
    """The database was written by an earlier build (a schema before :data:`BASELINE_VERSION`)."""


class SchemaUnknown(DatabaseRefused):
    """The database's level is not a schema this build knows (or the file is not one SQLite can read)."""


class SchemaTooNew(DatabaseRefused):
    """The database was written by a newer schema than this build knows."""


@dataclass(frozen=True)
class Migration:
    version: int
    description: str
    statements: tuple[str, ...]


@dataclass(frozen=True)
class MigrationReport:
    from_version: int
    to_version: int
    applied: tuple[int, ...]
    backup: Path | None

    def to_json(self) -> dict[str, object]:
        return {
            "from_version": self.from_version,
            "to_version": self.to_version,
            "applied": list(self.applied),
            "backup": None if self.backup is None else self.backup.name,
        }


# --- the baseline (schema 27) -----------------------------------------------------------------
#
# Paths are stored relative to the managed media roots ("uploads/...", "published/<id>/...", "cast/...");
# image and video bytes stay on the filesystem. "Requested" (the user's words, the seed prompt) and "observed" (a
# visual check) live in distinct columns/rows; nothing promotes one to the other. A nullable JSON column is NULL when
# the revision or scene has none of it.

BASELINE_VERSION = 27

_BASELINE = (
    """CREATE TABLE schema_version (
        version INTEGER PRIMARY KEY,
        description TEXT NOT NULL,
        applied_at TEXT NOT NULL
    )""",
    # The user's settings and choices, one JSON value per key.
    """CREATE TABLE preferences (
        key TEXT PRIMARY KEY,
        value TEXT NOT NULL,              -- JSON
        schema_version INTEGER NOT NULL
    )""",
    # One row per scene epoch (a starting picture) and its committed head: the scene's render size, the GPU bundle it
    # renders on (``application/scene_model.py``), where its starting picture was cut (``media/framing.py``) and its
    # direction queue (the waiting directions in order and the failed one holding them).
    """CREATE TABLE sessions (
        epoch INTEGER PRIMARY KEY,
        seed_mode TEXT NOT NULL CHECK (seed_mode IN ('literal_anchor', 'seeded_opening')),
        seed_prompt TEXT,                 -- verbatim; a requested action, never an observed fact
        seed_prompt_provenance TEXT CHECK (seed_prompt_provenance IN ('user_requested')),
        opening_revision INTEGER NOT NULL,
        upload_ref TEXT NOT NULL,         -- the normalized upload, relative to the media root
        upload_sha256 TEXT NOT NULL,
        status TEXT NOT NULL CHECK (status IN ('initializing', 'ready', 'failed')),
        head_revision INTEGER,            -- the latest fully committed revision of this epoch
        head_bundle_id TEXT,
        anchor_id TEXT,
        anchor_sha256 TEXT,
        anchor_ref TEXT,                  -- the committed anchor image, relative to the media root
        anchor_revision INTEGER,
        anchor_source TEXT,
        started_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        render_width INTEGER,
        render_height INTEGER,
        model_json TEXT,
        framing_json TEXT,
        queue_json TEXT,
        CHECK ((seed_mode = 'seeded_opening') = (seed_prompt IS NOT NULL)),
        CHECK ((seed_prompt IS NULL) = (seed_prompt_provenance IS NULL))
    )""",
    # One row per revision: the architecture's session record. ``slot``/``redo_json``: a redo's segment and how it was
    # made; ``part_json``: the direction part it is; ``queue_json``: what the queue did with it; ``reference_set_json``:
    # the reference set it renders with (Retry and the re-run of an interrupted render); ``keyframe_json``: its end
    # keyframe as submitted (what the render did with it is in ``recipe_json["keyframe"]``).
    """CREATE TABLE scenes (
        revision INTEGER PRIMARY KEY,
        epoch INTEGER NOT NULL REFERENCES sessions (epoch),
        kind TEXT NOT NULL CHECK (kind IN ('literal_anchor', 'seeded_opening', 'continuation')),
        status TEXT NOT NULL,
        instruction TEXT,                 -- the user's words as REQUESTED (seed prompt or direction)
        resolved_prompt TEXT,
        direction_mode TEXT,
        director_failure TEXT,
        gpu_bundle_id TEXT,
        cpu_director_id TEXT,
        director_prompt_sha256 TEXT,
        context_revision INTEGER,
        settings_json TEXT NOT NULL,      -- render profile
        boundary_anchor_id TEXT,
        boundary_anchor_sha256 TEXT,
        job_id TEXT,
        bundle_id TEXT,
        action_id TEXT,
        anchor_id TEXT,
        anchor_sha256 TEXT,
        observed TEXT,                    -- what a visual check saw; NULL = not visually checked
        error TEXT,
        timings_json TEXT NOT NULL,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        appearance TEXT,
        appearance_origin TEXT CHECK (appearance_origin IS NULL OR appearance_origin IN ('observed', 'requested', 'kept')),
        conditioning_json TEXT,           -- how its action render was conditioned (media/prefix.py)
        prompts_json TEXT,                -- the SHA-256 of every built-in prompt it used, by prompt id
        references_json TEXT,             -- its effective reference set (domain/references.py record_for)
        recipe_json TEXT,                 -- how its render was set up (reference guide, length, keyframe, redo)
        slot INTEGER,
        redo_json TEXT,
        part_json TEXT,
        appearance_people INTEGER CHECK (appearance_people IS NULL OR appearance_people >= 0),
        queue_json TEXT,
        reference_set_json TEXT,
        keyframe_json TEXT
    )""",
    "CREATE INDEX scenes_by_epoch ON scenes (epoch, revision)",
    "CREATE UNIQUE INDEX scenes_by_bundle ON scenes (bundle_id) WHERE bundle_id IS NOT NULL",
    "CREATE INDEX scenes_slot ON scenes (slot)",
    # One row per scene-context revision (epoch start, then each accepted render), with the scene's appearance anchor,
    # its origin, the revision that wrote it, the reference set it was composed from and how many people it describes.
    """CREATE TABLE contexts (
        context_revision INTEGER PRIMARY KEY,
        epoch INTEGER NOT NULL REFERENCES sessions (epoch),
        anchor_revision INTEGER NOT NULL,
        summary TEXT NOT NULL DEFAULT '',
        created_at TEXT NOT NULL,
        appearance TEXT,
        appearance_origin TEXT CHECK (appearance_origin IS NULL OR appearance_origin IN ('observed', 'requested')),
        appearance_revision INTEGER,
        references_sha256 TEXT,
        appearance_people INTEGER CHECK (appearance_people IS NULL OR appearance_people >= 0)
    )""",
    # The constraints and observed facts of one context revision, with provenance.
    """CREATE TABLE facts (
        id INTEGER PRIMARY KEY,
        context_revision INTEGER NOT NULL REFERENCES contexts (context_revision),
        kind TEXT NOT NULL CHECK (kind IN ('user_constraint', 'observed')),
        text TEXT NOT NULL,
        confidence TEXT,                  -- observed only: 'visual', 'uncertain', ...
        provenance TEXT NOT NULL CHECK (provenance IN ('user_stated', 'visual_check')),
        CHECK ((kind = 'observed') = (confidence IS NOT NULL)),
        CHECK ((kind = 'observed') = (provenance = 'visual_check'))
    )""",
    "CREATE INDEX facts_by_context ON facts (context_revision, id)",
    # Media the metadata refers to and media found without metadata, with the reclaim states (S12): ``retiring``
    # (removal pending or deferred by an open Windows handle) and ``deleted`` (gone from disk; the row keeps id floors).
    """CREATE TABLE assets (
        id TEXT PRIMARY KEY,              -- '<kind>:<name>'
        kind TEXT NOT NULL CHECK (kind IN ('upload', 'bundle', 'staging')),
        path TEXT NOT NULL,               -- relative to the media root (trash/... while retiring)
        state TEXT NOT NULL CHECK (state IN ('active', 'published', 'orphan', 'retiring', 'deleted')),
        bytes INTEGER,
        epoch INTEGER,
        revision INTEGER,
        note TEXT,
        updated_at TEXT NOT NULL
    )""",
    "CREATE INDEX assets_by_state ON assets (state)",
    # The durable lease journal: browser leases carry a UTC deadline; server holds (head, current A0, in-flight
    # inputs) have none - the running app releases them and startup prunes them.
    """CREATE TABLE leases (
        holder TEXT NOT NULL,             -- a browser player id, or 'server:<role>'
        media TEXT NOT NULL,              -- '<media id>/<file>' (browser) or the asset id (server)
        asset_id TEXT NOT NULL,           -- the asset the lease keeps ('bundle:<id>', 'upload:<id>', ...)
        kind TEXT NOT NULL CHECK (kind IN ('browser', 'server')),
        deadline TEXT,                    -- UTC ISO-8601; NULL for a server hold
        updated_at TEXT NOT NULL,
        PRIMARY KEY (holder, media),
        CHECK ((kind = 'browser') = (deadline IS NOT NULL))
    )""",
    "CREATE INDEX leases_by_asset ON leases (asset_id)",
    # One row per launch whose services started (S11): the effective director and GPU bundle ids and the selection
    # report. The newest row before a launch is that launch's last-known-good bundle set.
    """CREATE TABLE model_launches (
        launch_id INTEGER PRIMARY KEY,
        started_at TEXT NOT NULL,
        director_bundle_id TEXT NOT NULL,
        gpu_bundle_id TEXT NOT NULL,
        report_json TEXT NOT NULL         -- selection report; relative refs only, no absolute paths
    )""",
    # Each scene epoch's current ordered reference set (a managed upload with the user's label, the identity LoRA a
    # subject is bound to, the actor it was filled from and that actor's views, the person picked in it with its crops
    # and the Face only switch) and the director's cached description of a reference image.
    """CREATE TABLE scene_references (
        epoch INTEGER NOT NULL REFERENCES sessions (epoch),
        slot INTEGER NOT NULL CHECK (slot BETWEEN 1 AND 5),
        ref_id TEXT NOT NULL,             -- the managed upload id ('upload_<16 hex>')
        role TEXT NOT NULL CHECK (role IN ('subject', 'background')),
        label TEXT NOT NULL,              -- the user's words: never logged
        upload_ref TEXT NOT NULL,         -- relative to the media root
        sha256 TEXT NOT NULL,
        width INTEGER NOT NULL,
        height INTEGER NOT NULL,
        updated_at TEXT NOT NULL,
        lora_id TEXT,
        actor_id TEXT,
        views_json TEXT,
        person_json TEXT,
        PRIMARY KEY (epoch, slot),
        UNIQUE (epoch, ref_id)
    )""",
    """CREATE TABLE reference_descriptions (
        sha256 TEXT NOT NULL,
        role TEXT NOT NULL,
        request_sha256 TEXT NOT NULL,
        director_id TEXT NOT NULL,
        description TEXT NOT NULL,
        created_at TEXT NOT NULL,
        PRIMARY KEY (sha256, role, request_sha256, director_id)
    )""",
    # The cast (``persistence/cast.py``): each actor once (the user's name, a trigger token, the bound identity LoRA,
    # whether one is to be trained) and the actor's photos in order (files in the cast folder, outside the media tree);
    # the director's caption drafts by crop SHA-256; the LoRA slot's header detections (the app never writes into the
    # override folders).
    """CREATE TABLE actors (
        actor_id TEXT PRIMARY KEY,        -- 'actor_<16 hex>'
        name TEXT NOT NULL,               -- the user's words: never logged
        trigger TEXT NOT NULL UNIQUE COLLATE NOCASE,
        trigger_origin TEXT NOT NULL CHECK (trigger_origin IN ('generated', 'edited')),
        lora_id TEXT,                     -- the bound identity LoRA (its LoRA slot id); NULL: none
        lora_training INTEGER NOT NULL DEFAULT 0 CHECK (lora_training IN (0, 1)),
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )""",
    """CREATE TABLE actor_photos (
        photo_id TEXT PRIMARY KEY,        -- 'photo_<16 hex>'
        actor_id TEXT NOT NULL REFERENCES actors (actor_id) ON DELETE CASCADE,
        position INTEGER NOT NULL,
        file TEXT NOT NULL,               -- relative to the cast folder
        sha256 TEXT NOT NULL,
        width INTEGER NOT NULL,
        height INTEGER NOT NULL,
        faces_json TEXT NOT NULL,
        box_json TEXT,
        box_origin TEXT CHECK (box_origin IS NULL OR box_origin IN ('proposed', 'user')),
        framing TEXT CHECK (framing IS NULL OR framing IN ('head', 'body')),
        orientation TEXT CHECK (orientation IS NULL OR orientation IN ('landscape', 'portrait')),
        crop_file TEXT,
        crop_sha256 TEXT,
        crop_width INTEGER,
        crop_height INTEGER,
        upscaled INTEGER NOT NULL DEFAULT 0 CHECK (upscaled IN (0, 1)),
        view TEXT CHECK (view IS NULL OR view IN ('face', 'three_quarter', 'profile', 'full')),
        view_origin TEXT CHECK (view_origin IS NULL OR view_origin IN ('detected', 'user')),
        caption TEXT,                     -- without the trigger (the trainer prepends it)
        caption_origin TEXT CHECK (caption_origin IS NULL OR caption_origin IN ('drafted', 'edited')),
        caption_error TEXT,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )""",
    "CREATE INDEX actor_photos_by_actor ON actor_photos (actor_id, position)",
    """CREATE TABLE crop_captions (
        crop_sha256 TEXT NOT NULL,
        director_id TEXT NOT NULL,
        request_sha256 TEXT NOT NULL,
        caption TEXT NOT NULL,
        created_at TEXT NOT NULL,
        PRIMARY KEY (crop_sha256, director_id, request_sha256)
    )""",
    """CREATE TABLE lora_detections (
        sha256 TEXT NOT NULL,
        lora_id TEXT NOT NULL,
        ref TEXT NOT NULL,                -- relative display path (overrides/lora/...)
        kind TEXT NOT NULL,
        base_model TEXT NOT NULL,
        trigger TEXT,
        evidence_json TEXT NOT NULL,      -- where each value came from (header metadata key, tensors, manifest)
        detected_at TEXT NOT NULL,
        PRIMARY KEY (sha256, lora_id)
    )""",
    # One row per "Train" press (``training/jobs.py``): a job found unfinished at startup is marked ``failed``.
    # ``actor_id`` is kept when the actor is deleted (no foreign key; the row is history).
    """CREATE TABLE training_jobs (
        job_id TEXT PRIMARY KEY,          -- 'train_<16 hex>'
        actor_id TEXT NOT NULL,
        state TEXT NOT NULL CHECK (state IN ('queued', 'preparing', 'pausing', 'preprocessing', 'loading', 'training',
                                             'exporting', 'restarting', 'done', 'failed', 'cancelled')),
        step INTEGER,
        total INTEGER,
        loss REAL,
        message TEXT,
        lora_id TEXT,
        recipe_json TEXT NOT NULL,
        dataset_json TEXT,
        stats_json TEXT,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        finished_at TEXT
    )""",
    "CREATE INDEX training_jobs_by_actor ON training_jobs (actor_id, created_at)",
    # A segment slot's active take when it is not the slot's own revision (absent: the slot's own revision is active).
    """CREATE TABLE takes (
        slot INTEGER PRIMARY KEY,         -- the slot's first revision
        epoch INTEGER NOT NULL REFERENCES sessions (epoch),
        revision INTEGER NOT NULL,        -- its active take (a published revision of this slot)
        updated_at TEXT NOT NULL
    )""",
    # One row per delete the user confirmed, written with the rows it removes (no user words, no paths). ``max_epoch``
    # / ``max_revision`` are id floors; ``ended_live`` = 1: the delete ended the live scene.
    """CREATE TABLE deletions (
        id INTEGER PRIMARY KEY,
        kind TEXT NOT NULL CHECK (kind IN ('scene', 'segment', 'entry', 'take', 'all')),
        epoch INTEGER,                    -- the scene it touched (NULL: every scene)
        target INTEGER,                   -- the segment slot, or the entry / take revision
        max_epoch INTEGER,                -- id floors: the newest epoch and revision it removed
        max_revision INTEGER,
        ended_live INTEGER NOT NULL CHECK (ended_live IN (0, 1)),
        revisions INTEGER NOT NULL,
        assets INTEGER NOT NULL,
        bytes INTEGER NOT NULL,
        deleted_at TEXT NOT NULL
    )""",
    # The storyboards (W42): one per scene (``scene:<epoch>``) plus one for the next new scene (``new``).
    """CREATE TABLE storyboards (
        scope TEXT PRIMARY KEY CHECK (scope = 'new' OR scope GLOB 'scene:[0-9]*'),
        epoch INTEGER,
        storyboard_json TEXT NOT NULL CHECK (json_valid(storyboard_json)),
        updated_at TEXT NOT NULL
    )""",
    "CREATE INDEX storyboards_epoch ON storyboards (epoch)",
)

MIGRATIONS: tuple[Migration, ...] = (
    Migration(BASELINE_VERSION, "the baseline: scenes, revisions, contexts, media, launches, references, the cast, "
                                "trainings, takes, deletes and storyboards", _BASELINE),  # fmt: skip
    # W87: an actor's picture LoRA (FLUX.2 [klein], ``overrides\image\<model>\trained\<id>\``), beside the video one
    # (``lora_id``); NULL: none.
    Migration(28, "the actor's picture LoRA (actors.image_lora_id)",
              ("ALTER TABLE actors ADD COLUMN image_lora_id TEXT",)),
)

SCHEMA_VERSION = MIGRATIONS[-1].version


def _utc_now() -> datetime:
    return datetime.now(UTC)


def current_version(conn: sqlite3.Connection) -> int:
    return int(conn.execute("PRAGMA user_version").fetchone()[0])


def _recorded_version(conn: sqlite3.Connection) -> int | None:
    exists = conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'schema_version'").fetchone()
    if exists is None:
        return None
    row = conn.execute("SELECT MAX(version) FROM schema_version").fetchone()
    return None if row[0] is None else int(row[0])


def _has_tables(conn: sqlite3.Connection) -> bool:
    return conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'").fetchone() \
        is not None


# --- the refusals (post-S13 W48a) ---------------------------------------------------------------


def _where(db_path: Path | None) -> tuple[str, str]:
    if db_path is None:
        return "The scene database", "its folder"
    path = Path(db_path)
    return f"The scene database {path.name}", str(path.parent)


def _remove_it(db_path: Path | None) -> str:
    name = "it" if db_path is None else Path(db_path).name
    _, folder = _where(db_path)
    return (f"Remove it first: stop the app, then move {name} out of {folder} or delete it. The next start makes a new, "
            "empty database; the scenes, actors and settings in the old one do not carry over.")


def _refusal_for(level: int, recorded: int | None, has_tables: bool, target: int, db_path: Path | None,
                 baseline: int) -> DatabaseRefused | None:  # fmt: skip
    what, folder = _where(db_path)
    if level == 0:
        if has_tables:
            return SchemaUnknown(f"{what} in {folder} has no schema version this build of the app knows (it holds "
                                 "tables but no version); the app has not changed it.", _remove_it(db_path), level)  # fmt: skip
        return None
    if recorded != level:
        return SchemaUnknown(f"{what} in {folder} is not a database this build of the app knows (its schema level "
                             f"{level} does not match its recorded version {recorded}); the app has not changed it.",
                             _remove_it(db_path), level)  # fmt: skip
    if level < baseline:
        return SchemaFromEarlierBuild(f"{what} in {folder} is from an earlier build of the app (schema {level}), "
                                      f"which this build does not read: it starts from schema {baseline}. The app "
                                      "has not changed it.", _remove_it(db_path), level)  # fmt: skip
    if level > target:
        return SchemaTooNew(f"{what} in {folder} was written by a newer build of the app (schema {level}; this build "
                            f"knows up to {target}); the app has not changed it.",
                            "Update the app again (git pull, then scripts\\start.ps1): an older build cannot open a database a newer "
                            "one changed.", level)  # fmt: skip
    return None


def refusal(db_path: Path, migrations: Sequence[Migration] = MIGRATIONS) -> DatabaseRefused | None:
    """Why the database file at ``db_path`` is refused, or None (no file, an empty one, or a schema this build opens).

    Read-only: nothing is written, renamed or deleted, so a refused file stays byte for byte as it was. Without a
    write-ahead log beside it the file is read as immutable (SQLite then creates no ``-wal`` or ``-shm`` file next to
    it); with one, read-only through the log (a crash left it: its last commits count). An SQLite error other than an
    unreadable file (the file is locked or cannot be opened) is raised as it is."""
    db_path = Path(db_path)
    if not db_path.is_file():
        return None
    has_log = db_path.with_name(db_path.name + "-wal").is_file()
    uri = Path(os.path.abspath(db_path)).as_uri() + ("?mode=ro" if has_log else "?mode=ro&immutable=1")
    try:
        conn = sqlite3.connect(uri, uri=True, timeout=10.0)
        try:
            level = current_version(conn)
            recorded = _recorded_version(conn)
            tables = _has_tables(conn)
        finally:
            conn.close()
    except sqlite3.OperationalError:  # locked, or cannot be opened: not a verdict on the file
        raise
    except sqlite3.DatabaseError as exc:  # "file is not a database" and the like
        what, folder = _where(db_path)
        return SchemaUnknown(f"{what} in {folder} cannot be read as a database ({exc}); the app has not changed it.",
                             _remove_it(db_path))  # fmt: skip
    versions = [m.version for m in migrations]
    return _refusal_for(level, recorded, tables, versions[-1] if versions else 0, db_path,
                        versions[0] if versions else BASELINE_VERSION)  # fmt: skip


# The name of a backup :func:`backup_database` writes (``<name>.v<level>-<UTC stamp>.bak``); Settings > Storage
# shows them (post-S13 W28).
BACKUP_RE = re.compile(r"^.+\.v\d+-\d{8}T\d{12}Z\.bak$")


def backup_files(db_path: Path) -> list[Path]:
    """The backups :func:`backup_database` wrote next to ``db_path`` (its name, ``BACKUP_RE``), in name order: plain
    files only (a link or a junction with such a name is never the app's)."""
    prefix = f"{Path(db_path).name}.v"
    found = []
    try:
        entries = list(os.scandir(Path(db_path).parent))
    except OSError:
        return []
    for entry in entries:
        if not (entry.name.startswith(prefix) and BACKUP_RE.match(entry.name)):
            continue
        try:
            if entry.is_symlink() or entry.is_junction() or not entry.is_file(follow_symlinks=False):
                continue
        except OSError:
            continue
        found.append(Path(entry.path))
    return sorted(found)


def remove_backups(db_path: Path) -> tuple[list[Path], list[Path]]:
    """Delete every backup next to ``db_path`` (post-S13 W28b: a backup is the safety net of one start and goes once
    its job is done). Returns ``(removed, failed)``; a backup that cannot be deleted now stays for the next time."""
    removed, failed = [], []
    for path in backup_files(db_path):
        try:
            path.unlink()
        except FileNotFoundError:
            continue
        except OSError:
            failed.append(path)
            continue
        removed.append(path)
    return removed, failed


def backup_database(conn: sqlite3.Connection, db_path: Path, version: int, now: datetime) -> Path:
    """A consistent copy of the live database next to it (SQLite online backup)."""
    stamp = now.strftime("%Y%m%dT%H%M%S%fZ")
    target = db_path.with_name(f"{db_path.name}.v{version}-{stamp}.bak")
    if target.exists():
        raise SchemaError(f"backup {target.name} already exists")
    dest = sqlite3.connect(target)
    try:
        conn.backup(dest)
    finally:
        dest.close()
    return target


def migrate(
    conn: sqlite3.Connection,
    db_path: Path | None,
    migrations: Sequence[Migration] = MIGRATIONS,
    *,
    clock: Callable[[], datetime] = _utc_now,
) -> MigrationReport:
    """Bring ``conn`` (autocommit mode) to the newest level of ``migrations``: the baseline first (its first entry)
    on an empty database, then each later one. A database this build does not open is refused
    (:class:`DatabaseRefused`) before anything is written.

    ``db_path`` is the database file (``None`` for an in-memory database: no backup).
    """
    if conn.isolation_level is not None:
        raise SchemaError("migrations need an autocommit connection (isolation_level=None)")
    versions = [m.version for m in migrations]
    if not versions or versions != list(range(versions[0], versions[0] + len(versions))):
        raise SchemaError(f"migrations must be the baseline and then consecutive versions, got {versions}")
    start = current_version(conn)
    refused = _refusal_for(start, _recorded_version(conn), _has_tables(conn), versions[-1], db_path, versions[0])
    if refused is not None:
        raise refused
    backup = None
    applied: list[int] = []
    for migration in migrations:
        if migration.version <= start:
            continue
        if backup is None and start >= versions[0] and db_path is not None:
            backup = backup_database(conn, db_path, start, clock())
        conn.execute("BEGIN IMMEDIATE")
        try:
            for statement in migration.statements:
                conn.execute(statement)
            conn.execute(
                "INSERT INTO schema_version (version, description, applied_at) VALUES (?, ?, ?)",
                (migration.version, migration.description, clock().isoformat(timespec="milliseconds")),
            )
            conn.execute(f"PRAGMA user_version = {int(migration.version)}")
            conn.execute("COMMIT")
        except BaseException:
            conn.execute("ROLLBACK")
            raise
        applied.append(migration.version)
    return MigrationReport(start, current_version(conn), tuple(applied), backup)
