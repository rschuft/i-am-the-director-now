---
status: accepted
date: 2026-11-18
decision-makers: the project owner
---

# SQLite holds the metadata; the filesystem holds the media

## Context and Problem Statement

Scenes, revisions, scene context, preferences, the cast and the media journal must survive a restart and an update.
Where are they stored, who writes, and how does the schema change?

## Decision Drivers

* A restart must restore the committed scene without a model cache or a replay.
* No extra service to install or run.
* An update must never leave a half-migrated database.

## Considered Options

* One SQLite file written by the single writer, with numbered migrations (chosen).
* A database daemon, Redis, Celery or a cron service: excluded ("No Redis, Celery, cron service or database daemon").
* Storing image or video bytes, or model context, in the database: excluded.

## Decision Outcome

Chosen: `.local\data\state.sqlite3`, one connection under a lock, write-ahead logging, full synchronous commits. The
scene runtime is the only writer: each coordinator step is saved in one transaction inside its critical section.
Paths are stored relative to the managed roots; media bytes stay in files. Migrations are numbered and run on open,
each in one transaction with its version record; before the first one on an existing database a consistent backup is
written; a database newer than the build is refused. On startup, interrupted work is marked non-publishable, the last
committed head and context are restored, and staging and leases are reconciled.

Amended by W28b (2026-11-28): a backup is the safety net of the start that wrote it and is deleted once the migrated
database passed that start's checks.

Amended by W48a (2026-11-30, the Owner: "I am the sole user currently and the app is stopped. You don't need to migrate
or support prior states if we want to clean up."): the chain of 26 migrations is replaced by one baseline schema,
schema 27, holding exactly the columns the current code reads and writes. Its number continues the old chain, so no
earlier build's database carries it and an earlier build refuses a baseline database as newer. A database from an
earlier build (schema 1 to 26), of no schema this build knows, or of a newer build is refused at start-up, read-only
and before anything opens it for writing, with a plain message (the fact, and that the user removes it first); the
app, start.ps1's preflight and the doctor say the same, and the app never deletes, renames or alters the file. Later
migrations go forward from the baseline (28, 29, ...) under the rules above.

### Consequences

* Good: recovery reads the rows and verifies the files; a failed migration leaves the previous level and its backup.
* Good: rows a build since the baseline wrote keep reading: new columns are nullable and mean "as before".
* Good (W48a): the schema holds no column only a removed feature used, and no reader of such records stays behind.
* Bad (W48a): a database from before the baseline cannot be opened; its scenes, cast and settings do not carry over.
* Bad: after a clean start on a newer build there is no backup to return to an older one.
* Bad: one connection and one lock serialize every read behind every write.

### Confirmation

`tests/unit/test_persistence.py` (the fresh database is exactly the baseline; an earlier build's database is refused
and left byte for byte), `tests/unit/test_backup_cleanup.py`, `tests/unit/test_doctor.py`,
`tests/unit/test_startup_launch.py`, `tests/windows_gpu/test_restart_smoke.py`.

## More Information

* Authority: `docs/architecture.html` "SQLite tables (minimal)", "Recovery", "Compatibility contract", slice S10,
  "Settings > Storage" (W28b), "One baseline schema; the readers of removed features removed (W48a)".
* Code: `persistence/store.py`, `persistence/migrations.py`, `persistence/recovery.py`.
* Commits: `3604467` (S10, 2026-11-18); `d031dd2` (W28, 2026-11-28); W48a (2026-11-30, `docs/work-packages.json`).
