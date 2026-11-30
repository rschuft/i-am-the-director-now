"""Post-S13 W37: migration 24 and the reference sheet maker's leftovers; an earlier build's database still opens.

Migration 24 drops the actors' reference sheet tables (``actor_sheet_views``, ``actor_sheets``), the identity hold's
mechanism preference (a saved ``ingredients`` means MSR now: the hold has one mechanism) and the dead model picks
(the sheets' per-use LoRA switches, the camera-angle LoRA pick, the reference-sheet LoRA pick); every other preference
and pick stays as it was. The rows' files (``sheet-<kind>-<hex>.png`` in an actor's cast folder) are read before the
tables go and deleted after the start's checks passed (with the W28b backups), each by its exact name; an actor's
emptied ``sheet-jobs`` folder goes by a plain ``rmdir``. Nothing is listed.

Fixture databases under ``tmp_path`` (the newest migrations undone, as an earlier build left them) and fictional actors.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from pathlib import Path

from i_am_the_director_now.application import runtime_startup
from i_am_the_director_now.models import retired
from i_am_the_director_now.persistence import migrations
from i_am_the_director_now.persistence.cast import CastRows
from i_am_the_director_now.persistence.migrations import SCHEMA_VERSION, backup_files
from i_am_the_director_now.persistence.store import MediaRoots, SqliteSceneStore

from . import schema_undo
from .test_backup_cleanup import STARTUP_LOG, _launch, _settings

ADA, BO = "actor_0123456789abcdef", "actor_fedcba9876543210"
NOW = "2026-11-20T10:00:00+00:00"
PICKS = {
    "image-model": "flux2-klein-4b",
    "lora-use:flux2-klein-4b:t2i:fit": "on",
    "lora-use:flux2-klein-4b:t2i:sheets": "off",  # dead: the sheets' use
    "lora-use:qwen-image-edit-2511:multiple-angles:sheets": "on",  # dead
    "image-lora:qwen-image-edit:camera-angles": "multiple-angles",  # dead: the camera-angle pick
    "lora:reference-sheet": "ic-lora-ingredients",  # dead: the reference-sheet LoRA pick
    "lora:reference-adapter": "licon-msr-v2",
    "lora-on:ltx-2.5:me": "off",
    "strength:flux2-klein-4b:t2i": "0.8",
}
KEPT_PICKS = {k: v for k, v in PICKS.items()
              if not (k.endswith(":sheets") or k.endswith(":camera-angles") or k == "lora:reference-sheet")}  # fmt: skip


def _earlier_database(db: Path, *, prefs: dict, actors=(ADA, BO), views=(), cards=()) -> None:  # noqa: ANN001
    """A database at schema 23 (the build before W37) with ``prefs``, the actors and their sheet rows."""
    store = SqliteSceneStore.open(db, MediaRoots(db.parent / "u", db.parent / "s", db.parent / "p"))
    rows = CastRows(store)
    for i, actor in enumerate(actors):
        rows.insert_actor(actor, f"Actor {i}", f"zq{i}person")
    store.save_preferences(prefs)
    store.close()
    conn = sqlite3.connect(db, isolation_level=None)
    try:
        for statement in (*schema_undo.UNDO_V26, *schema_undo.UNDO_V25, *schema_undo.UNDO_V24):
            conn.execute(statement)
        for actor, kind, name in views:
            conn.execute("INSERT INTO actor_sheet_views VALUES (?, ?, ?, ?, 64, 64, 'accepted', 1, 7, 'p', '{}', ?, ?)",
                         (actor, kind, name, "ab" * 32, NOW, NOW))  # fmt: skip
        for actor, name in cards:
            conn.execute("INSERT INTO actor_sheets VALUES (?, ?, ?, 64, 64, 'accepted', '{}', '{}', ?, ?)",
                         (actor, name, "cd" * 32, NOW, NOW))  # fmt: skip
        conn.execute("UPDATE preferences SET schema_version = 23")
        assert int(conn.execute("PRAGMA user_version").fetchone()[0]) == 23
    finally:
        conn.close()


def _tables(store: SqliteSceneStore) -> set[str]:
    return {r["name"] for r in store._query("SELECT name FROM sqlite_master WHERE type = 'table'")}


def test_migration_24_drops_the_sheet_tables_the_mechanism_and_the_dead_picks_and_keeps_the_rest(tmp_path) -> None:
    db = tmp_path / "state.sqlite3"
    prefs = {"identity_hold": True, "identity_hold_mechanism": "ingredients", "fps": 24,
             migrations_key(): PICKS, "sheet_sources": "cutout"}  # fmt: skip
    _earlier_database(db, prefs=prefs, views=[(ADA, "front", "sheet-front-0123456789abcdef.png")],
                      cards=[(ADA, "sheet-card-00112233aabbccdd.png")])  # fmt: skip
    store = SqliteSceneStore.open(db, MediaRoots(tmp_path / "u", tmp_path / "s", tmp_path / "p"))
    try:
        assert store.migration.applied == (24, 25, 26) and store.schema_version() == SCHEMA_VERSION == 26
        assert not {"actor_sheet_views", "actor_sheets"} & _tables(store)
        stored = store.load_preferences()
        assert "identity_hold_mechanism" not in stored and stored["identity_hold"] is True  # the hold: MSR, still on
        assert stored[migrations_key()] == KEPT_PICKS
        assert stored["fps"] == 24 and stored["sheet_sources"] == "cutout"  # Generate's actor photos keep their key
        assert store.retired_sheet_files == ((ADA, "sheet-card-00112233aabbccdd.png"),
                                             (ADA, "sheet-front-0123456789abcdef.png"))  # fmt: skip
        assert [a["actor_id"] for a in CastRows(store).actors()] == [ADA, BO]  # the actors stay
        assert store.check() is None
    finally:
        store.close()
    again = SqliteSceneStore.open(db, MediaRoots(tmp_path / "u", tmp_path / "s", tmp_path / "p"))
    try:
        assert again.migration.applied == () and again.retired_sheet_files == ()  # once
    finally:
        again.close()


def migrations_key() -> str:
    from i_am_the_director_now.models import picks

    return picks.PREFERENCE_KEY


def test_picks_without_a_dead_key_and_a_picks_value_that_is_not_an_object_are_left_as_they_are(tmp_path) -> None:
    db = tmp_path / "state.sqlite3"
    _earlier_database(db, prefs={migrations_key(): KEPT_PICKS})
    conn = sqlite3.connect(db)
    before = conn.execute("SELECT value FROM preferences WHERE key = ?", (migrations_key(),)).fetchone()[0]
    conn.close()
    store = SqliteSceneStore.open(db, MediaRoots(tmp_path / "u", tmp_path / "s", tmp_path / "p"))
    try:
        after = store._query("SELECT value FROM preferences WHERE key = ?", (migrations_key(),))[0]["value"]
        assert after == before and json.loads(after) == KEPT_PICKS  # not rewritten at all
    finally:
        store.close()
    db2 = tmp_path / "other.sqlite3"
    _earlier_database(db2, prefs={migrations_key(): ["lora:reference-sheet"]})
    store = SqliteSceneStore.open(db2, MediaRoots(tmp_path / "u", tmp_path / "s", tmp_path / "p"))
    try:
        assert store.load_preferences()[migrations_key()] == ["lora:reference-sheet"]
    finally:
        store.close()


def test_the_rows_files_are_read_only_between_the_two_migrations(tmp_path) -> None:
    db = tmp_path / "state.sqlite3"
    store = SqliteSceneStore.open(db, MediaRoots(tmp_path / "u", tmp_path / "s", tmp_path / "p"))
    store.close()
    conn = sqlite3.connect(db)
    try:
        assert migrations.retired_sheet_files(conn) == []  # schema 24: the tables are gone, nothing is read
    finally:
        conn.close()
    assert (migrations.RETIRED_SHEETS_FROM, migrations.RETIRED_SHEETS_UNTIL) == (12, 24)


def test_a_start_after_migration_24_deletes_the_sheet_files_by_name_and_the_emptied_job_folders(tmp_path, monkeypatch,
                                                                                               caplog) -> None:  # fmt: skip
    settings = _settings(tmp_path)
    cast = settings.cast_dir
    front, card = "sheet-front-0123456789abcdef.png", "sheet-card-00112233aabbccdd.png"
    _earlier_database(settings.state_db_file, prefs={"identity_hold": True, "identity_hold_mechanism": "ingredients"},
                      views=[(ADA, "front", front), (BO, "side", "../escape.png")], cards=[(ADA, card)])  # fmt: skip
    for name in (front, card, "photo_00000000000000aa.png", "sheet-back-fedcba9876543210.png"):
        (cast / ADA / name).parent.mkdir(parents=True, exist_ok=True)
        (cast / ADA / name).write_bytes(b"png")
    (cast / ADA / "sheet-jobs").mkdir()  # emptied when its jobs ended: goes
    (cast / BO / "sheet-jobs" / "job_1").mkdir(parents=True)  # a job folder left in it: kept
    (cast / "escape.png").write_bytes(b"not the app's")
    monkeypatch.setattr(retired, "_last", [])
    with caplog.at_level(logging.INFO, logger=STARTUP_LOG):
        runtime = _launch(settings, monkeypatch)
    try:
        assert runtime.store.migration.applied == (24, 25, 26) and backup_files(settings.state_db_file) == []
        view = runtime.identity_hold_view()
        assert view["enabled"] is True and "mechanism" not in view  # the saved Ingredients choice: the one hold
    finally:
        runtime.close()
    assert not (cast / ADA / front).exists() and not (cast / ADA / card).exists()
    assert not (cast / ADA / "sheet-jobs").exists() and (cast / BO / "sheet-jobs" / "job_1").is_dir()
    assert (cast / ADA / "photo_00000000000000aa.png").exists()  # never a file no row names
    assert (cast / ADA / "sheet-back-fedcba9876543210.png").exists()
    assert (cast / "escape.png").exists()  # a name that is not the sheet maker's is never followed
    (note,) = retired.notices()
    assert note == ("The reference sheet maker was removed from the app: removed 3 of its file(s) and folder(s) from "
                    f"the actors' folders: {ADA}\\{card}, {ADA}\\{front}, {ADA}\\sheet-jobs.")  # fmt: skip
    assert note in caplog.text


def test_a_start_at_the_current_schema_touches_no_cast_folder(tmp_path, monkeypatch) -> None:
    settings = _settings(tmp_path)
    store = SqliteSceneStore.open(settings.state_db_file, MediaRoots(tmp_path / "u", tmp_path / "s", tmp_path / "p"))
    CastRows(store).insert_actor(ADA, "Ada", "zqada")
    store.close()
    (settings.cast_dir / ADA / "sheet-jobs").mkdir(parents=True)
    calls = []
    monkeypatch.setattr(runtime_startup, "remove_retired_sheets", lambda *a: calls.append(a) or [])
    runtime = _launch(settings, monkeypatch)
    runtime.close()
    assert calls == [] and (settings.cast_dir / ADA / "sheet-jobs").is_dir()
