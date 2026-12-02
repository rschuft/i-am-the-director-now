"""Post-S13 W28b: the migration backups clean themselves up; Delete all actors leaves nothing personal.

The Owner: "after a successful restoration, any backups before updates or migration should get cleaned up
automatically." A backup (``state.sqlite3.v<N>-<stamp>.bak``) is the safety net of the start that wrote it: the launch
deletes every backup once the database opened at the current schema and passed the start's checks (startup recovery
restored the scene from it, the launch record was written, ``SqliteSceneStore.check`` found nothing); a failed
migration, open or check keeps them all and the log names them. Delete history deletes any that remain (they hold the
history); Delete all actors also deletes the removed actors' finished trainings' rows and caption drafts.

The real ``start_scene_runtime`` on scratch state roots under ``tmp_path`` (stand-in model selection, no director, no
GPU worker); fixture databases and fictional actors only.
"""

from __future__ import annotations

import logging
import shutil
import sqlite3
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from i_am_the_director_now import doctor
from i_am_the_director_now.application import runtime_startup, storage
from i_am_the_director_now.application.storage import DELETE_ACTORS, DELETE_HISTORY, Context, Places
from i_am_the_director_now.inference import client as client_module
from i_am_the_director_now.persistence import migrations, store as store_module
from i_am_the_director_now.persistence.cast import CastRows
from i_am_the_director_now.persistence.migrations import BASELINE_VERSION, MIGRATIONS, Migration, backup_files, migrate
from i_am_the_director_now.persistence.store import MediaRoots, SqliteSceneStore
from i_am_the_director_now.persistence.training import TrainingRows
from i_am_the_director_now.settings import Settings

from .test_lora_delete import _client, _trained_actor
from .test_lora_references import RefRig
from .test_scene_runtime import GPU
from .test_startup_launch import REPO, RecordingClient

STARTUP_LOG = "i_am_the_director_now.startup"
STAMP = "20261128T101500123456Z"

# Post-S13 W48a: the schema is one baseline and the migrations after it; these tests run a build with one more additive
# migration (``NEXT``), so a start that migrates (from the baseline or the current schema) writes and then removes its
# backup exactly as a real later migration would.
NEXT = Migration(MIGRATIONS[-1].version + 1, "test: a later additive column",
                 ("ALTER TABLE preferences ADD COLUMN note TEXT",))  # fmt: skip
CURRENT = NEXT.version


@pytest.fixture(autouse=True)
def later_build(monkeypatch) -> None:
    real_migrate, real_refusal = migrations.migrate, migrations.refusal
    monkeypatch.setattr(store_module, "migrate", lambda conn, path, clock: real_migrate(conn, path, (*MIGRATIONS, NEXT),
                                                                                        clock=clock))  # fmt: skip
    monkeypatch.setattr(store_module, "refusal", lambda path: real_refusal(path, (*MIGRATIONS, NEXT)))
    monkeypatch.setattr(migrations, "refusal", lambda path, migrations_=None: real_refusal(path, (*MIGRATIONS, NEXT)))
    monkeypatch.setattr(store_module, "SCHEMA_VERSION", CURRENT)
    monkeypatch.setattr(migrations, "SCHEMA_VERSION", CURRENT)



def _settings(tmp_path: Path) -> Settings:
    clone = tmp_path / "clone"
    if not clone.exists():
        shutil.copytree(REPO / "config", clone / "config")
    return Settings(repo_root=clone, port=8799, state_root=tmp_path / "state")


def _launch(settings: Settings, monkeypatch) -> object:
    """The app's launch as ``test_startup_launch`` runs it: the real ``start_scene_runtime``, the models stood in."""
    gpu = SimpleNamespace(bundle_id=GPU, loras=(), cast_loras=(), reference_sheet=None)
    monkeypatch.setattr(runtime_startup, "launch_video_selection", lambda *a, **k: gpu)
    monkeypatch.setattr(runtime_startup, "bundle_options", lambda *a, **k: runtime_startup.no_bundle_options())
    monkeypatch.setattr(runtime_startup, "identity_loras_of", lambda selection: ())
    monkeypatch.setattr(runtime_startup, "record_lora_detections", lambda store, selection: None)
    monkeypatch.setattr(runtime_startup, "model_report", lambda *a, **k: {"gpu": {"bundle_id": GPU}})
    monkeypatch.setattr(runtime_startup, "launch_director_missing", lambda s: True)
    from i_am_the_director_now.media import ffmpeg

    monkeypatch.setattr(ffmpeg.FFmpegTools, "from_settings", classmethod(lambda cls, s: SimpleNamespace()))
    monkeypatch.setattr(client_module, "GpuWorkerClient", RecordingClient)
    return runtime_startup.start_scene_runtime(settings)


def _database(db: Path, *, level: int = CURRENT, fps: int = 24) -> None:
    """A database at ``level`` (the baseline, or this build's ``CURRENT``) with one preference, as a start left it."""
    db.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db, isolation_level=None)
    try:
        conn.execute("PRAGMA journal_mode = WAL")
        migrate(conn, db, (*MIGRATIONS, NEXT)[: level - BASELINE_VERSION + 1])
        conn.execute("INSERT INTO preferences (key, value, schema_version) VALUES ('fps', ?, ?)", (str(fps), level))
    finally:
        conn.close()


def _backup_of(db: Path, level: int, stamp: str = STAMP) -> Path:
    """A copy of ``db`` named like the backup a start at ``level`` writes."""
    target = db.with_name(f"{db.name}.v{level}-{stamp}.bak")
    shutil.copyfile(db, target)
    return target


def _level(db: Path) -> int:
    conn = sqlite3.connect(db)
    try:
        return int(conn.execute("PRAGMA user_version").fetchone()[0])
    finally:
        conn.close()


def _names(folder: Path) -> list[str]:
    return sorted(p.name for p in folder.iterdir())


# --- a start that migrates ----------------------------------------------------------------------------------------


def test_a_start_that_migrates_deletes_its_backup_once_the_database_passed_its_checks(tmp_path, monkeypatch,
                                                                                      caplog) -> None:  # fmt: skip
    settings = _settings(tmp_path)
    db = settings.state_db_file
    _database(db, level=CURRENT - 1)
    with caplog.at_level(logging.INFO, logger=STARTUP_LOG):
        runtime = _launch(settings, monkeypatch)
    try:
        report = runtime.store.migration
        assert (report.from_version, report.applied) == (CURRENT - 1, (CURRENT,))
        assert report.backup is not None and report.backup.name.startswith(f"state.sqlite3.v{CURRENT - 1}-")
        assert not report.backup.exists() and backup_files(db) == []  # it did its job: gone at this start
        assert runtime.store.schema_version() == CURRENT and runtime.store.check() is None
        assert runtime.store.load_preferences()["fps"] == 24  # the history came through the migration
    finally:
        runtime.close()
    assert f"removed 1 database backup(s): the database opened and passed its checks at schema {CURRENT}" \
        in caplog.text  # fmt: skip


def test_a_failing_migration_keeps_the_backup_and_the_log_names_it(tmp_path, monkeypatch, caplog) -> None:
    settings = _settings(tmp_path)
    db = settings.state_db_file
    _database(db)
    broken = Migration(CURRENT + 1, "test: broken", ("CREATE TABLE half (x INTEGER)", "THIS IS NOT SQL"))
    real = migrations.migrate
    monkeypatch.setattr(store_module, "migrate", lambda conn, path, clock: real(conn, path, (*MIGRATIONS, NEXT, broken),
                                                                                clock=clock))  # fmt: skip
    with caplog.at_level(logging.INFO, logger=STARTUP_LOG), pytest.raises(sqlite3.OperationalError):
        _launch(settings, monkeypatch)
    (kept,) = backup_files(db)
    assert kept.name.startswith(f"state.sqlite3.v{CURRENT}-")
    assert _level(db) == _level(kept) == CURRENT  # the failed migration changed nothing; the backup is whole
    assert f"the database could not be opened or migrated: its backup(s) are kept next to it: {kept.name}" in caplog.text


def test_a_failing_start_after_the_migration_keeps_the_backup(tmp_path, monkeypatch) -> None:
    """The migration committed, but the launch failed before its checks (here: the cast cannot start): the backup
    stays, because the migrated database was never known good."""
    settings = _settings(tmp_path)
    db = settings.state_db_file
    _database(db, level=CURRENT - 1)

    def broken_cast(*a, **k):  # noqa: ANN002, ANN003, ANN202
        raise RuntimeError("the cast cannot start")

    monkeypatch.setattr(runtime_startup, "start_cast", broken_cast)
    with pytest.raises(RuntimeError, match="the cast cannot start"):
        _launch(settings, monkeypatch)
    (kept,) = backup_files(db)
    assert _level(db) == CURRENT and _level(kept) == CURRENT - 1  # migrated; the way back is kept


# --- backups an earlier update left -------------------------------------------------------------------------------


def test_backups_an_earlier_update_left_go_at_a_good_start_and_nothing_else(tmp_path, monkeypatch) -> None:
    settings = _settings(tmp_path)
    db = settings.state_db_file
    _database(db)
    old = [_backup_of(db, CURRENT - 2, "20261101T080000000000Z"),
           _backup_of(db, CURRENT - 1, "20261120T080000000000Z")]  # fmt: skip
    others = ["notes.bak", "state.sqlite3.bak", f"other.sqlite3.v{CURRENT}-{STAMP}.bak"]  # not the app's backups
    for name in others:
        (db.parent / name).write_bytes(b"mine")
    (db.parent / f"state.sqlite3.v1-{STAMP}.bak.d").mkdir()  # nor a folder
    assert backup_files(db) == old
    runtime = _launch(settings, monkeypatch)
    try:
        assert runtime.store.migration.applied == () and runtime.store.migration.backup is None  # nothing to migrate
        assert backup_files(db) == []
    finally:
        runtime.close()
    assert set(others) <= set(_names(db.parent)) and (db.parent / f"state.sqlite3.v1-{STAMP}.bak.d").is_dir()


def _break_a_check(db: Path) -> None:
    """A row SQLite's quick check finds wrong (it breaks a CHECK constraint) that no part of the launch reads."""
    conn = sqlite3.connect(db, isolation_level=None)
    try:
        conn.execute("PRAGMA ignore_check_constraints = ON")
        conn.execute("INSERT INTO actors (actor_id, name, trigger, trigger_origin, created_at, updated_at) VALUES "
                     "('actor_00000000000000aa', 'Nobody', 'nbdyx', 'bogus', '2026', '2026')")  # fmt: skip
    finally:
        conn.close()


def test_a_start_whose_database_fails_its_check_keeps_every_backup(tmp_path, monkeypatch, caplog) -> None:
    settings = _settings(tmp_path)
    db = settings.state_db_file
    _database(db)
    _break_a_check(db)
    old = [_backup_of(db, CURRENT - 1)]
    with caplog.at_level(logging.INFO, logger=STARTUP_LOG):
        runtime = _launch(settings, monkeypatch)
    try:
        assert runtime.store.check() == "SQLite's quick check found a problem: CHECK constraint failed in actors"
        assert backup_files(db) == old  # the app runs as before; the safety net stays
    finally:
        runtime.close()
    assert ("SQLite's quick check found a problem: CHECK constraint failed in actors: its backup(s) are kept next to "
            f"it: {old[0].name}") in caplog.text  # fmt: skip


def test_the_store_check(tmp_path) -> None:
    roots = MediaRoots(tmp_path / "u", tmp_path / "s", tmp_path / "p")
    memory = SqliteSceneStore.in_memory(roots)
    try:
        assert memory.check() is None and memory.backups() == []
        assert memory.settle_backups() == ([], None)
    finally:
        memory.close()
    db = tmp_path / "data" / "state.sqlite3"
    store = SqliteSceneStore.open(db, roots)
    try:
        assert store.check() is None
        store._conn.execute(f"PRAGMA user_version = {CURRENT - 1}")
        assert store.check() == (f"the database is at schema {CURRENT - 1} (recorded {CURRENT}), "
                                 f"not {CURRENT}")  # fmt: skip
        store._conn.execute(f"PRAGMA user_version = {CURRENT}")
        kept = _backup_of(db, CURRENT - 1)
        store._conn.execute(f"PRAGMA user_version = {CURRENT + 1}")
        assert store.settle_backups()[0] == [] and kept.is_file()  # a failed check keeps it
        store._conn.execute(f"PRAGMA user_version = {CURRENT}")
        assert store.settle_backups() == ([kept], None) and not kept.exists()
    finally:
        store.close()


# --- a restore ----------------------------------------------------------------------------------------------------


def test_a_restored_backup_starts_and_leaves_no_backup(tmp_path, monkeypatch) -> None:
    """There is no in-app restore; the manual one (copy a kept backup over the database) is covered by the same rule:
    the restored database migrates at the next start, passes its checks, and no backup is left - neither the one it
    was restored from nor the one this start wrote."""
    settings = _settings(tmp_path)
    db = settings.state_db_file
    _database(db, level=CURRENT - 1, fps=30)
    kept = _backup_of(db, CURRENT - 1)  # kept by a start whose check failed
    db.unlink()
    _database(db, fps=12)  # the database the failed start left (another history)
    shutil.copyfile(kept, db)  # the restore: the backup copied back over the database
    runtime = _launch(settings, monkeypatch)
    try:
        assert runtime.store.migration.applied == (CURRENT,) and runtime.store.load_preferences()["fps"] == 30
        assert backup_files(db) == []
    finally:
        runtime.close()


# --- the doctor ---------------------------------------------------------------------------------------------------


def test_the_doctor_names_a_backup_only_when_one_exists(tmp_path) -> None:
    settings = _settings(tmp_path)
    ctx = SimpleNamespace(settings=settings)
    db = settings.state_db_file
    _database(db)
    conn = sqlite3.connect(db)
    conn.execute("INSERT INTO schema_version VALUES (?, 'a newer build', 'x')", (CURRENT + 1,))
    conn.execute(f"PRAGMA user_version = {CURRENT + 1}")  # a newer version started on it
    conn.commit()
    conn.close()
    newer = doctor.check_database(ctx)
    assert newer.status == doctor.FAIL and ".bak" not in newer.fix and doctor.NO_BACKUP in newer.fix
    assert newer.fix.startswith("update the app again")
    kept = _backup_of(db, CURRENT)  # the newer version's start did not pass its checks
    newer = doctor.check_database(ctx)
    assert newer.fix.startswith(f"update the app again, or copy the backup {kept.name} over state.sqlite3")


# --- Delete history -----------------------------------------------------------------------------------------------


def _places(root: Path) -> Places:
    return Places(root / "media", root / "cast", root / "training",
                  root / "models" / "overrides" / "video" / "ltx-2.5" / "trained", root / "logs", root / "data")  # fmt: skip


def test_delete_history_removes_the_backups_and_no_longer_keeps_them(tmp_path) -> None:
    p = _places(tmp_path)
    db = p.data / "state.sqlite3"
    _database(db)
    backups = [_backup_of(db, CURRENT - 1), _backup_of(db, CURRENT - 2, "20261101T080000000000Z")]
    (p.data / "notes.bak").write_bytes(b"mine")
    ctx = Context(jobs={}, actors={}, bound=frozenset())
    category = {c["id"]: c for c in storage.measure(p, scenes=0)}["database-backups"]
    assert (category["count"], category["action"], category["note"]) == (2, DELETE_HISTORY,
                                                                          "Delete history removes them.")  # fmt: skip
    plan = storage.plan(DELETE_HISTORY, p, ctx).to_json()
    assert [i["label"] for i in plan["items"]] == ["2 database backups made before an update"]
    assert plan["kept"] == [] and plan["bytes"] == sum(b.stat().st_size for b in backups)
    report = storage.run(DELETE_HISTORY, p, ctx)
    assert (report["removed"], report["failed"]) == (1, []) and backup_files(db) == []
    assert _names(p.data) == ["notes.bak", "state.sqlite3"]  # the database and the file that is not a backup stay
    assert storage.plan(DELETE_HISTORY, p, ctx).to_json()["items"] == []  # nothing more
    category = {c["id"]: c for c in storage.measure(p, scenes=0)}["database-backups"]
    assert (category["count"], category["bytes"]) == (0, 0)  # the category stays, empty


def test_delete_history_waits_with_the_backups_too(tmp_path) -> None:
    p = _places(tmp_path)
    db = p.data / "state.sqlite3"
    _database(db)
    kept = _backup_of(db, CURRENT - 1)
    ctx = Context(jobs={}, actors={}, bound=frozenset(), history_busy="Wait until the render finishes.")
    report = storage.run(DELETE_HISTORY, p, ctx)
    assert report["blocked"] == "Wait until the render finishes." and report["removed"] == 0 and kept.is_file()


# --- Delete all actors --------------------------------------------------------------------------------------------


def _count(store, table: str) -> int:
    return int(store._query(f"SELECT COUNT(*) FROM {table}")[0][0])


def test_delete_all_actors_removes_their_training_rows_and_caption_drafts(tmp_path) -> None:
    rig = RefRig(tmp_path)
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        wren = _trained_actor(c, "Wren")
        _trained_actor(c, "Ash")
        store = rig.runtime.store
        assert c.request("DELETE", f"/api/cast/actors/{wren}", json={}).status_code == 200  # deleted on its own first
        rows = TrainingRows(store).jobs(limit=100)
        assert {r["actor_id"] for r in rows} >= {wren} and all(r["state"] == "done" for r in rows)  # kept by that
        assert _count(store, "crop_captions") > 0
        r = c.post("/api/settings/storage/clean", json={"action": DELETE_ACTORS})
        assert r.status_code == 200 and r.json()["failed"] == [], r.text
        assert _count(store, "actors") == _count(store, "training_jobs") == _count(store, "crop_captions") == 0
        assert {cat["id"]: cat for cat in c.get("/api/settings/storage").json()["categories"]}["actor-records"][
            "bytes"] == 0  # fmt: skip


def test_forget_removed_actors_keeps_what_the_cast_still_has_and_an_unfinished_training(tmp_path) -> None:
    roots = MediaRoots(tmp_path / "u", tmp_path / "s", tmp_path / "p")
    store = SqliteSceneStore.open(tmp_path / "data" / "state.sqlite3", roots)
    try:
        cast, jobs = CastRows(store), TrainingRows(store)
        cast.insert_actor("actor_000000000000000a", "Wren", "wrnzq")
        store._conn.execute(
            "INSERT INTO actor_photos (photo_id, actor_id, position, file, sha256, width, height, faces_json, crop_sha256,"
            " created_at, updated_at) VALUES ('photo_000000000000000a', 'actor_000000000000000a', 0, 'p.png', 'x', 1, 1,"
            " '[]', ?, '2026', '2026')", ("c" * 64,))  # fmt: skip
        cast.save_caption("c" * 64, "director", "r" * 64, "a woman with short hair")  # Wren's photo has it
        cast.save_caption("d" * 64, "director", "r" * 64, "a man with a beard")  # a deleted actor's crop
        for job, actor, state in (("train_000000000000000a", "actor_000000000000000a", "done"),
                                  ("train_000000000000000b", "actor_000000000000000b", "failed"),
                                  ("train_000000000000000c", "actor_000000000000000b", "cancelled"),
                                  ("train_000000000000000d", "actor_000000000000000c", "training")):  # fmt: skip
            jobs.insert(job, actor, {})
            jobs.update(job, {"state": state})
        assert cast.forget_removed_actors() == {"training_jobs": 2, "caption_drafts": 1}
        assert sorted(r["job_id"] for r in jobs.jobs(limit=100)) == ["train_000000000000000a", "train_000000000000000d"]
        assert cast.caption("c" * 64, "director", "r" * 64) == "a woman with short hair"
        assert cast.caption("d" * 64, "director", "r" * 64) is None
    finally:
        store.close()


def test_a_caption_drafted_while_its_photo_was_deleted_is_not_cached(tmp_path) -> None:
    from i_am_the_director_now.cast.library import CastLibrary

    roots = MediaRoots(tmp_path / "u", tmp_path / "s", tmp_path / "p")
    store = SqliteSceneStore.open(tmp_path / "data" / "state.sqlite3", roots)
    started, release = threading.Event(), threading.Event()

    class SlowCaptioner:
        def caption_image(self, crop, previous):  # noqa: ANN001, ANN201
            started.set()
            assert release.wait(10)
            return SimpleNamespace(text="a woman with short hair", failure=None, director_id="director",
                                   request_sha256="r" * 64)  # fmt: skip

    library = CastLibrary(tmp_path / "cast", store, caption_thread=False)
    library.captioner = SlowCaptioner()
    try:
        actor = library.create_actor("Wren")["actor_id"]
        store._conn.execute(
            "INSERT INTO actor_photos (photo_id, actor_id, position, file, sha256, width, height, faces_json, crop_file,"
            " crop_sha256, created_at, updated_at) VALUES ('photo_000000000000000a', ?, 0, 'p.png', 'x', 1, 1, '[]',"
            " 'crop.png', ?, '2026', '2026')", (actor, "c" * 64))  # fmt: skip
        drafting = threading.Thread(target=library._caption_one, args=("photo_000000000000000a", False))
        drafting.start()
        assert started.wait(10)
        library.delete_actor(actor)  # the photo goes while its caption is being drafted
        release.set()
        drafting.join(10)
        assert not drafting.is_alive()
        assert _count(store, "crop_captions") == 0
    finally:
        library.close()
        store.close()


def test_migrations_module_lists_only_its_own_backups(tmp_path) -> None:
    db = tmp_path / "state.sqlite3"
    db.write_bytes(b"")
    mine = db.with_name(f"state.sqlite3.v3-{STAMP}.bak")
    mine.write_bytes(b"x")
    db.with_name(f"state.sqlite3.v3-{STAMP}.bak.tmp").write_bytes(b"x")
    db.with_name(f"other.v3-{STAMP}.bak").write_bytes(b"x")
    assert migrations.backup_files(db) == [mine]
    assert migrations.remove_backups(db) == ([mine], []) and not mine.exists()
    assert migrations.backup_files(tmp_path / "missing" / "state.sqlite3") == []
