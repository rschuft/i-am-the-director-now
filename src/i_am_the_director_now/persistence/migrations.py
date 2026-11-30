"""Numbered, transactional SQLite schema migrations (S10).

The schema level is ``PRAGMA user_version`` and each applied migration is also recorded in
``schema_version`` (architecture "Compatibility contract": back up the DB, apply a numbered
migration, record the schema version). Rules:

* migrations run in order on open, each in ONE transaction (``BEGIN IMMEDIATE`` ... ``COMMIT``)
  together with its ``schema_version`` row and the ``user_version`` bump, so a failure leaves
  the previous level intact;
* before the first migration is applied to an EXISTING database (level >= 1), a consistent copy
  is written next to it (``<name>.v<level>-<UTC stamp>.bak``, via the SQLite backup API); a
  fresh database needs no backup;
* post-S13 W28b (the Owner: backups before updates or migrations are cleaned up automatically): a backup is the
  safety net of the start that wrote it. It stays while the migration or the migrated database's checks fail (the
  failure names it), and every backup goes once a start opened the database at the current schema and it passed
  the start's checks (``SqliteSceneStore.settle_backups``, called by the app's launch);
* a database newer than this build knows is refused (:class:`SchemaTooNew`): run the matching
  (newer) application, or a backup a failed start kept, rather than guess;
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


class SchemaTooNew(SchemaError):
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


# --- migration 1: the minimal scene-memory schema ------------------------------------------
#
# Paths are stored relative to the managed media root ("uploads/...", "published/<id>/...");
# image and video bytes stay on the filesystem. "Requested" (the user's words, the seed prompt)
# and "observed" (a visual check) live in distinct columns/rows; nothing promotes one to the other.

_V1 = (
    """CREATE TABLE schema_version (
        version INTEGER PRIMARY KEY,
        description TEXT NOT NULL,
        applied_at TEXT NOT NULL
    )""",
    """CREATE TABLE preferences (
        key TEXT PRIMARY KEY,
        value TEXT NOT NULL,              -- JSON
        schema_version INTEGER NOT NULL
    )""",
    # One row per scene epoch (an uploaded starting image) and its committed head.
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
        CHECK ((seed_mode = 'seeded_opening') = (seed_prompt IS NOT NULL)),
        CHECK ((seed_prompt IS NULL) = (seed_prompt_provenance IS NULL))
    )""",
    # One row per revision: the architecture's session record.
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
        idle_id TEXT,
        anchor_id TEXT,
        anchor_sha256 TEXT,
        idle_source TEXT,
        observed TEXT,                    -- what a visual check saw; NULL = not visually checked
        error TEXT,
        timings_json TEXT NOT NULL,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )""",
    "CREATE INDEX scenes_by_epoch ON scenes (epoch, revision)",
    "CREATE UNIQUE INDEX scenes_by_bundle ON scenes (bundle_id) WHERE bundle_id IS NOT NULL",
    # One row per scene-context revision (epoch start, then each accepted render).
    """CREATE TABLE contexts (
        context_revision INTEGER PRIMARY KEY,
        epoch INTEGER NOT NULL REFERENCES sessions (epoch),
        anchor_revision INTEGER NOT NULL,
        summary TEXT NOT NULL DEFAULT '',
        created_at TEXT NOT NULL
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
    # Media the metadata refers to, and media found without metadata (orphans for S12 cleanup).
    """CREATE TABLE assets (
        id TEXT PRIMARY KEY,              -- '<kind>:<name>'
        kind TEXT NOT NULL CHECK (kind IN ('upload', 'bundle', 'staging')),
        path TEXT NOT NULL,               -- relative to the media root
        state TEXT NOT NULL CHECK (state IN ('active', 'published', 'orphan')),
        bytes INTEGER,
        expires_at TEXT,
        epoch INTEGER,
        revision INTEGER,
        note TEXT,
        updated_at TEXT NOT NULL
    )""",
    # Playback leases (placeholder; replaced by migration 3, S12).
    """CREATE TABLE leases (
        id INTEGER PRIMARY KEY,
        asset_id TEXT NOT NULL REFERENCES assets (id),
        holder TEXT NOT NULL,
        deadline TEXT NOT NULL
    )""",
)

# --- migration 2: model bundle selection per launch (S11) -----------------------------------
#
# One row per launch whose services started: the effective director and GPU bundle ids and the
# selection report (selected files as relative refs with sizes and SHA-256, every override slot
# with its status and reason, any director fallback). The newest row before a launch is that
# launch's last-known-good bundle set.

_V2 = (
    """CREATE TABLE model_launches (
        launch_id INTEGER PRIMARY KEY,
        started_at TEXT NOT NULL,
        director_bundle_id TEXT NOT NULL,
        gpu_bundle_id TEXT NOT NULL,
        report_json TEXT NOT NULL         -- selection report; relative refs only, no absolute paths
    )""",
)

# --- migration 3: media lifecycle states and durable leases (S12) ---------------------------
#
# ``assets.state`` gains the reclaim states: ``retiring`` (the reclaimer decided to remove it;
# the removal is pending or was deferred by an open Windows handle) and ``deleted`` (gone from
# disk; the row stays so history and id floors survive). SQLite cannot alter a CHECK constraint,
# so the table is rebuilt (rows copied). The unused v1 ``leases`` table is replaced by the
# durable lease journal: browser leases carry a UTC deadline; server holds (head, current A0,
# in-flight inputs) have none - the running app releases them and startup prunes them.

_V3 = (
    "DROP TABLE leases",
    """CREATE TABLE assets_v3 (
        id TEXT PRIMARY KEY,              -- '<kind>:<name>'
        kind TEXT NOT NULL CHECK (kind IN ('upload', 'bundle', 'staging')),
        path TEXT NOT NULL,               -- relative to the media root (trash/... while retiring)
        state TEXT NOT NULL CHECK (state IN ('active', 'published', 'orphan', 'retiring', 'deleted')),
        bytes INTEGER,
        expires_at TEXT,
        epoch INTEGER,
        revision INTEGER,
        note TEXT,
        updated_at TEXT NOT NULL
    )""",
    "INSERT INTO assets_v3 (id, kind, path, state, bytes, expires_at, epoch, revision, note, updated_at)"
    " SELECT id, kind, path, state, bytes, expires_at, epoch, revision, note, updated_at FROM assets",
    "DROP TABLE assets",
    "ALTER TABLE assets_v3 RENAME TO assets",
    "CREATE INDEX assets_by_state ON assets (state)",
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
)

# --- migration 4: the scene's appearance anchor --------------------------------------------
#
# ``contexts`` carries the scene's appearance anchor (one fixed description of the people and
# the setting, included verbatim in every LTX prompt of the scene) with its origin: ``observed``
# (the director described the opening image) or ``requested`` (a direction changed it) and the
# revision that wrote it. ``scenes`` records the anchor each revision's prompt used and whether
# that revision wrote it, so startup recovery commits an adopted bundle's anchor exactly as the
# live publish would have. Existing rows get NULL: older scenes have no anchor until their next
# direction writes one.

_V4 = (
    "ALTER TABLE contexts ADD COLUMN appearance TEXT",
    "ALTER TABLE contexts ADD COLUMN appearance_origin TEXT"
    " CHECK (appearance_origin IS NULL OR appearance_origin IN ('observed', 'requested'))",
    "ALTER TABLE contexts ADD COLUMN appearance_revision INTEGER",
    "ALTER TABLE scenes ADD COLUMN appearance TEXT",
    "ALTER TABLE scenes ADD COLUMN appearance_origin TEXT"
    " CHECK (appearance_origin IS NULL OR appearance_origin IN ('observed', 'requested', 'kept'))",
)

# --- migration 5: how each action render was conditioned ------------------------------------
#
# (motion prefix / video extend): a continuation is conditioned on the frames that
# played just before its seam when the head idle is LTX scene motion, otherwise on the anchor
# alone. ``scenes.conditioning_json`` records which path each revision's render used and why
# (media/prefix.py). Existing rows get NULL: they were all conditioned on their frame-0 image.

_V5 = ("ALTER TABLE scenes ADD COLUMN conditioning_json TEXT",)

# --- migration 6: scene size, direct prompts and prompt fingerprints ------------
#
# ``sessions.render_width/render_height``: the size every render of the scene uses (chosen for the
# next new scene in Settings; one of recipe.SIZES). Existing scenes get NULL, read as the 576x320
# they were rendered at. ``scenes.direction_mode`` gains the value ``direct`` (the user switched the
# director off: the typed text is the LTX prompt as typed); the column has no CHECK, so only its
# documented values change. ``scenes.prompts_json``: the SHA-256 of every built-in prompt the
# revision used, by prompt id (director_system, appearance_request, idle); existing rows keep NULL
# (their director_prompt_sha256 stays the record of the system prompt).

_V6 = (
    "ALTER TABLE sessions ADD COLUMN render_width INTEGER",
    "ALTER TABLE sessions ADD COLUMN render_height INTEGER",
    "ALTER TABLE scenes ADD COLUMN prompts_json TEXT",
)

# --- migration 7: scene reference images ----------------------------------------
#
# ``scene_references``: the current ordered reference set of each scene epoch (slot = 1-based order;
# up to five: at most four subjects and one background). Each row is a managed upload (``uploads/...``,
# normalized without metadata) with its SHA-256 and the user's label, which is the user's words
# (treated like a prompt). ``reference_descriptions``: the director's description of a reference image,
# cached by the image's SHA-256, its role, the appearance-request revision and the director bundle.
# ``scenes.references_json``: each revision's effective reference set (slots with role, label, SHA-256
# and description fingerprint, a user-supplied change, unavailable images and why). ``contexts.
# references_sha256``: the reference set the scene's appearance anchor was composed from. Existing rows
# get NULL: a scene from before references used its starting image, exactly as it still does.

_V7 = (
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
    "ALTER TABLE scenes ADD COLUMN references_json TEXT",
    "ALTER TABLE contexts ADD COLUMN references_sha256 TEXT",
)

# --- migration 8: the render recipe record -------------------------------------------
#
# ``scenes.recipe_json``: how each revision's action render was set up beyond its conditioning record:
# the reference mode that ran (``msr`` through the identity-hold reference adapter, the scene
# reference ``guide``, or ``none``), the adapter's LoRA id and SHA-256, the slots it used (role, source,
# image SHA-256), and the stage-2 sigmas when they differ from upstream's. Existing rows get NULL: they
# were rendered without a reference adapter.

_V8 = ("ALTER TABLE scenes ADD COLUMN recipe_json TEXT",)

# --- migration 9: identity LoRA bindings ----------------------------------------------
#
# ``scene_references.lora_id``: the identity LoRA (its LoRA slot folder name) a subject reference is
# bound to; NULL: none. Existing rows get NULL: nothing was bound before I6. Each revision records its
# bindings in ``scenes.references_json`` (no new column there).

_V9 = ("ALTER TABLE scene_references ADD COLUMN lora_id TEXT",)

# --- migration 10: the cast -------------------------------------------------------
#
# ``actors``: each actor defined once - the user's name for them (user words: never logged), a trigger token
# (generated from the name, unique case-insensitively, then stable; ``trigger_origin`` says whether the user
# edited it), the identity LoRA bound to the actor (NULL: none) and whether one is to be trained later (L1b).
# ``actor_photos``: the actor's photos in order. Files live in the cast folder (``<state>\cast\<actor id>\``,
# outside the media tree and its reclaimer); ``file``/``crop_file`` are relative to it. ``faces_json`` is the face
# detector's finding (boxes, landmarks, scores, the detector id), ``box_json`` the chosen subject box in photo
# pixels (NULL: none chosen yet, e.g. several faces and no click) with its origin (``proposed`` / ``user``), framing
# and bucket, the crop's file, SHA-256 and size, whether it was enlarged, its view kind (detected or the user's)
# and its caption (drafted by the director or edited by the user; NULL: none yet). ``crop_captions``: the director's
# caption drafts cached by crop SHA-256, director and caption request. ``lora_detections``: what the LoRA slot's
# header detection found per file (kind, base model, trigger and the evidence), persisted here because the app
# never writes into the override folders. ``scene_references.actor_id`` / ``views_json``: a subject filled from an
# actor and its further views (kind, cast file, SHA-256). Existing rows get NULL: no scene used the cast before.

_V10 = (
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
    "ALTER TABLE scene_references ADD COLUMN actor_id TEXT",
    "ALTER TABLE scene_references ADD COLUMN views_json TEXT",
)

# --- migration 11: actor LoRA training jobs ---------------------------------------
#
# ``training_jobs``: one row per "Train" press. The job's state machine (``training/jobs.py``) is persisted here so a
# restart shows the last job: a job found unfinished at startup is marked ``failed`` (interrupted). ``actor_id`` is
# kept when the actor is deleted (no foreign key; the row is history). Progress (step, total, loss) is written at most
# every few seconds; ``stats_json`` holds what was measured (times, peak VRAM, loss curve summary), ``dataset_json``
# the training set's summary (counts, set hash; never captions or paths), ``recipe_json`` the recipe, ``lora_id`` the
# exported LoRA. ``message`` is user-facing (no paths of the user's photos).

_V11 = (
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
)

# --- migration 12: actors' reference sheets ----------------------------------------------
#
# ``actor_sheet_views``: per actor and view kind, the view the actor has now (made by the local image-edit model,
# ``imagegen/jobs.py``; a redo replaces it): its file in the actor's cast folder, SHA-256, size, ``proposed`` until the
# user uses it, its attempt, seed and prompt (the app's own words) and ``record_json`` (model id, family, revision,
# LoRA, recipe, timing). ``actor_sheets``: the card composed from the five current views (``imagegen/sheet.py``),
# ``accepted`` once every view is used; ``views_json`` the views' SHA-256 it was composed from. Both go with the actor.

_V12 = (
    """CREATE TABLE actor_sheet_views (
        actor_id TEXT NOT NULL REFERENCES actors (actor_id) ON DELETE CASCADE,
        kind TEXT NOT NULL CHECK (kind IN ('face', 'front', 'three_quarter', 'side', 'back')),
        file TEXT NOT NULL,               -- relative to the actor's cast folder
        sha256 TEXT NOT NULL,
        width INTEGER NOT NULL,
        height INTEGER NOT NULL,
        status TEXT NOT NULL CHECK (status IN ('proposed', 'accepted')),
        attempt INTEGER NOT NULL,
        seed INTEGER NOT NULL,
        prompt TEXT NOT NULL,
        record_json TEXT NOT NULL,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        PRIMARY KEY (actor_id, kind)
    )""",
    """CREATE TABLE actor_sheets (
        actor_id TEXT PRIMARY KEY REFERENCES actors (actor_id) ON DELETE CASCADE,
        file TEXT NOT NULL,
        sha256 TEXT NOT NULL,
        width INTEGER NOT NULL,
        height INTEGER NOT NULL,
        status TEXT NOT NULL CHECK (status IN ('draft', 'accepted')),
        views_json TEXT NOT NULL,
        layout_json TEXT NOT NULL,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )""",
)

# --- migration 13: the end-frame hold switches -------------------------------------------------------
#
# ``sessions.hold``: the scene's "Hold" switch (1 on, 0 off; NULL: a scene of an earlier build, off). ``scenes
# .hold_requested``: the direction's own hold toggle as the user submitted it (1 / 0; NULL: the scene's switch decides,
# or a revision of an earlier build). What a render actually did (held, or released and why) is recorded in its
# ``recipe_json["hold"]``, never here: these columns are the user's request only.

_V13 = (
    "ALTER TABLE sessions ADD COLUMN hold INTEGER",
    "ALTER TABLE scenes ADD COLUMN hold_requested INTEGER",
)

# --- migration 14: takes of a segment -------------------------------------------------------------
#
# A segment's SLOT is the revision that first published it. ``scenes.slot``: for a redo revision (a new take of an
# existing segment), its slot; NULL: the revision is its own slot (every revision of an earlier build).
# ``scenes.redo_json``: how the redo was made (``latest`` | ``body``, the take it replaced, the pinned frames; no
# paths); NULL otherwise. ``takes``: the active take of a slot whose active take is not its first one (absent: the
# slot's own revision is active). Playback, the timeline, the history and the export use the active takes.

_V14 = (
    "ALTER TABLE scenes ADD COLUMN slot INTEGER",
    "ALTER TABLE scenes ADD COLUMN redo_json TEXT",
    """CREATE TABLE takes (
        slot INTEGER PRIMARY KEY,         -- the slot's first revision
        epoch INTEGER NOT NULL REFERENCES sessions (epoch),
        revision INTEGER NOT NULL,        -- its active take (a published revision of this slot)
        updated_at TEXT NOT NULL
    )""",
    "CREATE INDEX scenes_slot ON scenes (slot)",
)

# --- migration 15: the GPU bundle a scene renders on ---------------------------------------------------
#
# ``sessions.model_json``: the bundle chosen when the scene started (``application/scene_model.py``: its id, default |
# official, whether the scene uses Ingredients, and why a wanted Ingredients was released); NULL: a scene of an earlier
# build (the default bundle). Each revision's own ``scenes.gpu_bundle_id`` stays what it rendered with.

_V15 = ("ALTER TABLE sessions ADD COLUMN model_json TEXT",)

# --- migration 16: parts of a direction ---------------------------------------------------------------
#
# ``scenes.part_json``: the direction part a revision is (``SessionRecord.part``: the direction's first revision, its
# 1-based index and the part count, the user's words of the whole direction and, on the first part, how the director
# split it); NULL: a direction that was not split (splitting off, a direct prompt, a seed prompt, a redo, or a revision
# of an earlier build). Each part's own length is its ``settings_json`` frames and ``recipe_json["length"]``.

_V16 = ("ALTER TABLE scenes ADD COLUMN part_json TEXT",)

# --- migration 17: user deletes of scenes, segments and history ------------------------------------------
#
# ``deletions``: one row per delete the user confirmed (a scene, a segment and every later one of its scene, a history
# entry without published media, a non-active take, or every scene), written in the same transaction as the rows it
# removes: what it was, how many records and media assets it removed and their size, and when (no user words, no
# paths). ``max_epoch`` / ``max_revision`` are id floors: a removed epoch or revision number is never used again (its
# bundle id may still be on disk while a lease keeps it). ``ended_live`` = 1: the delete ended the live scene, so a
# restart resumes no earlier scene (the latest remaining session is not live when its epoch is at most that floor).

_V17 = (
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
)

# --- migration 18: where the starting image was cut -----------------------------------------------------
#
# ``sessions.framing_json``: the crop of the scene's starting image (``media/framing.py`` ``Framing.record``: the window
# in the image's pixels, its axis and offset, and why it lies there: ``faces`` | ``center`` | ``user``); NULL: a scene of
# an earlier build (upstream's centred cut).

_V18 = ("ALTER TABLE sessions ADD COLUMN framing_json TEXT",)

# --- migration 19: an actor's portrait made by their LoRA -------------------------------------------------
#
# The portrait feature was withdrawn (the Owner's decision of 2026-11-25); the column stays (migrations go
# forward only) and marks the photos it made, which stay ordinary photos that are never trained on (``training/dataset``).
#
# ``actor_photos.portrait_json``: the photo is a frame of a portrait the app rendered with the actor's identity LoRA
# (``cast/portrait.py`` ``PortraitRunner``): the LoRA id, the render's seed, size and length, the frame taken and its face
# score; NULL: a photo the user added.

_V19 = ("ALTER TABLE actor_photos ADD COLUMN portrait_json TEXT",)

# --- migration 20: how many people the scene's appearance anchor describes --------------------------------
#
# The appearance request asks for a typed count ("People: N", director.parse_scene_description). ``contexts`` and
# ``scenes`` carry it next to their ``appearance``: the count of the anchor that context holds and that revision's prompt
# started with. NULL: unknown (a free-prose description, a whole rewritten one, or an anchor of an earlier build), which
# behaves exactly as before W1. Additive only: existing rows keep every value and get NULL.

_V20 = (
    "ALTER TABLE contexts ADD COLUMN appearance_people INTEGER"
    " CHECK (appearance_people IS NULL OR appearance_people >= 0)",
    "ALTER TABLE scenes ADD COLUMN appearance_people INTEGER"
    " CHECK (appearance_people IS NULL OR appearance_people >= 0)",
)

# --- migration 21: the direction queue (the Owner's decision "Several entered directions should queue") ---
#
# ``sessions.queue_json``: the scene's direction queue as the coordinator keeps it: the waiting directions in order
# (first in, first out), each with the reference set it renders with and whether it is still to be split, and the
# failed direction holding them ({"waiting": [{"revision", "split", "references"}], "held": revision | null}). A restart
# restores it. NULL: a scene of an earlier build, which kept at most one pending instruction; it is treated exactly as
# before (an unfinished revision is interrupted at a restart). ``scenes.queue_json``: what the queue did with a
# revision ({"removed": "you"} | {"cleared": reason} | {"held": true}); NULL: none of these (every earlier build's row).
# Additive only: existing rows keep every value and get NULL.

_V21 = (
    "ALTER TABLE sessions ADD COLUMN queue_json TEXT",
    "ALTER TABLE scenes ADD COLUMN queue_json TEXT",
)

# --- migration 22: the reference set each direction renders with ---------------------------------------
#
# ``scenes.reference_set_json``: the scene's reference set as it was when the revision was made (the images with their
# label, role, bound LoRA, actor and views; paths relative to the media roots): what a Retry or the automatic re-run of a
# render cut off by a crash or an app stop uses again, exactly. NULL: none was kept (every earlier build's row; a Retry
# then rebuilds the set from the scene's current images, or explains why it cannot). Additive only: existing rows keep
# every value and get NULL.

_V22 = ("ALTER TABLE scenes ADD COLUMN reference_set_json TEXT",)

# --- migration 23: the person a reference picture is for, and Face only -------------------------------
#
# ``scene_references.person_json``: a reference's faces as the Cast's face detector found them, the person the Owner
# picked (a face, or a box he drew) with the person crop and the face crop cut from the picture (managed uploads of
# their own, paths relative to the media roots), and the Face only switch ({"person": {...} | null, "face_only": bool}).
# NULL: nothing was looked for and the switch is off (every earlier build's row): the whole picture, exactly as before.
# Each revision's own set (``scenes.reference_set_json``) and the queue keep the same fields in their JSON. Additive
# only: existing rows keep every value and get NULL.

_V23 = ("ALTER TABLE scene_references ADD COLUMN person_json TEXT",)

# --- migration 24: the reference sheet maker and Ingredients removed (post-S13 W37) -----------------------
#
# The Owner, 2026-11-29: "Remove ingredients and the reference sheet maker". The actors' reference sheets' tables
# (migration 12) are dropped; the sheet files their rows named are deleted by the app after this start was verified
# (``SqliteSceneStore.retired_sheet_files``, read before this migration). Identity hold's choice of mechanism
# (``identity_hold_mechanism``: a choice of Ingredients means the reference adapter, MSR, from now on) and the model
# picks only those features read are dropped: an image LoRA's switch for the reference sheets
# (``lora-use:<model>:<name>:sheets``), the pick of a camera-angle LoRA (``image-lora:<family>:camera-angles``) and of
# the reference-sheet IC-LoRA (``lora:reference-sheet``). Every scene, revision and recipe keeps what it recorded
# (``sessions.model_json`` of a scene on the official transformer, a recipe's ``reference_mode: ingredients`` and its
# sheet): they are read as they are.

_DEAD_PICK = ("(j.key GLOB 'lora-use:*:sheets' OR j.key GLOB 'image-lora:*:camera-angles' "
              "OR j.key = 'lora:reference-sheet')")
_V24 = (
    "DROP TABLE actor_sheet_views",
    "DROP TABLE actor_sheets",
    "DELETE FROM preferences WHERE key = 'identity_hold_mechanism'",
    "UPDATE preferences SET value = (SELECT json_group_object(j.key, CASE WHEN j.type IN ('object', 'array') "
    f"THEN json(j.value) ELSE j.value END) FROM json_each(preferences.value) AS j WHERE NOT {_DEAD_PICK}) "
    "WHERE key = 'model_picks' AND json_valid(value) AND json_type(value) = 'object' "
    f"AND EXISTS (SELECT 1 FROM json_each(preferences.value) AS j WHERE {_DEAD_PICK})",
)

# --- migration 25: keyframe directions (post-S13 W41) ---------------------------------------------------------
#
# ``scenes.keyframe_json``: the end keyframe the Owner approved with the direction's words, as submitted (its source -
# edit, generate, upload, frame or preview-frame - the file relative to the media root, its SHA-256 and how it was
# made); what the render did with it is in ``recipe_json["keyframe"]``. NULL: none (every earlier build's row).
# Preserve styling (migration 13) is gone as a switch: ``sessions.hold`` and ``scenes.hold_requested`` stay as earlier
# builds wrote them and are read for the history only (never written or acted on now). Additive only.

_V25 = ("ALTER TABLE scenes ADD COLUMN keyframe_json TEXT",)

# --- migration 26: storyboards (post-S13 W42) ---------------------------------------------------------------------
#
# ``storyboards``: the Owner's planned beats, one storyboard per scene (``scene:<epoch>``) plus one for the next new
# scene (``new``): its starting picture and its ordered beats (each beat's words, director setting, optional end
# keyframe - a keyframe draft's id - and, once sent, the revision it went into the direction queue as;
# ``domain/storyboard.py``). A draft that survives restarts until it is cleared or its scene is deleted. A new table:
# nothing an earlier build wrote changes.

_V26 = (
    "CREATE TABLE storyboards (scope TEXT PRIMARY KEY CHECK (scope = 'new' OR scope GLOB 'scene:[0-9]*'),"
    " epoch INTEGER, storyboard_json TEXT NOT NULL CHECK (json_valid(storyboard_json)), updated_at TEXT NOT NULL)",
    "CREATE INDEX storyboards_epoch ON storyboards (epoch)",
)

MIGRATIONS: tuple[Migration, ...] = (
    Migration(1, "scene memory: sessions, scenes, contexts, facts, assets", _V1),
    Migration(2, "model bundle selection per launch", _V2),
    Migration(3, "media lifecycle states and durable leases", _V3),
    Migration(4, "the scene's appearance anchor", _V4),
    Migration(5, "how each action render was conditioned (motion prefix)", _V5),
    Migration(6, "scene render size, direct prompts and per-revision prompt fingerprints", _V6),
    Migration(7, "scene reference images, their descriptions and per-revision reference sets", _V7),
    Migration(8, "per-revision render recipe record (reference adapter mode)", _V8),
    Migration(9, "identity LoRA bound to a subject reference", _V9),
    Migration(10, "the cast: actors, photos, crops, captions; LoRA detections; actor references", _V10),
    Migration(11, "actor LoRA training jobs", _V11),
    Migration(12, "actors' reference sheets: views and the composed card", _V12),
    Migration(13, "the end-frame hold: the scene's switch and each direction's toggle", _V13),
    Migration(14, "takes of a segment: a redo's slot and how it was made, the active take per slot", _V14),
    Migration(15, "the GPU bundle each scene renders on (Ingredients scenes on the official transformer)", _V15),
    Migration(16, "parts of a direction: each part's direction, index and count, and how it was split", _V16),
    Migration(17, "user deletes of scenes, segments and history: what went, id floors, the live scene ended", _V17),
    Migration(18, "where each scene's starting image was cut: the window and why (faces, centre or dragged)", _V18),
    Migration(19, "an actor's portrait made by their LoRA: which photo is one, and how it was rendered", _V19),
    Migration(20, "how many people the scene's appearance anchor describes (the typed count)", _V20),
    Migration(21, "the direction queue: each scene's waiting directions in order, and what the queue did with each", _V21),
    Migration(22, "the reference set each direction renders with (Retry and the re-run of an interrupted render)", _V22),
    Migration(23, "the person a scene reference picture is for (its pick and crops) and its Face only switch", _V23),
    Migration(24, "the reference sheet maker and Ingredients removed: the sheet tables and their preferences", _V24),
    Migration(25, "keyframe directions: each direction's end keyframe as submitted (Preserve styling's switches unused)",
              _V25),
    Migration(26, "storyboards: each scene's planned beats and the next new scene's (a draft kept across restarts)",
              _V26),
)

RETIRED_SHEETS_FROM = 12  # the schema level that added the actors' reference sheets (migration 12)
RETIRED_SHEETS_UNTIL = 24  # the migration that drops them


def retired_sheet_files(conn: sqlite3.Connection) -> list[tuple[str, str]]:
    """Before migration 24 drops them: the files the actors' reference sheet rows name, ``(actor id, file name)``
    (relative to the actor's cast folder); empty when the database is not between the two migrations."""
    level = current_version(conn)
    if not RETIRED_SHEETS_FROM <= level < RETIRED_SHEETS_UNTIL:
        return []
    rows = conn.execute("SELECT actor_id, file FROM actor_sheet_views UNION SELECT actor_id, file FROM actor_sheets")
    return sorted((str(actor), str(name)) for actor, name in rows.fetchall())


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
    """Bring ``conn`` (autocommit mode) to the newest level of ``migrations``.

    ``db_path`` is the database file (``None`` for an in-memory database: no backup).
    """
    if conn.isolation_level is not None:
        raise SchemaError("migrations need an autocommit connection (isolation_level=None)")
    versions = [m.version for m in migrations]
    if versions != list(range(1, len(versions) + 1)):
        raise SchemaError(f"migrations must be numbered 1..n without gaps, got {versions}")
    start = current_version(conn)
    recorded = _recorded_version(conn)
    if start and recorded != start:
        raise SchemaError(f"user_version {start} does not match the recorded schema_version {recorded}")
    target = versions[-1] if versions else 0
    if start > target:
        raise SchemaTooNew(
            f"the database is at schema {start}; this build knows up to {target}. "
            "Run the matching application version (update again): an older version cannot open a database a newer one "
            "changed."
        )
    backup = None
    applied: list[int] = []
    for migration in migrations:
        if migration.version <= start:
            continue
        if backup is None and start >= 1 and db_path is not None:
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
