"""SQLite scene memory (S10): the baseline schema and its refusals (W48a), later migrations with backup, store round trips, the context builder.

Pure stdlib sqlite3 on temporary files; no media, no services. Restart recovery through the real
runtime is covered in test_scene_runtime.py, and over HTTP in test_api.py.
"""

import dataclasses
import hashlib
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import pytest

from i_am_the_director_now.domain.coordinator import anchor_id_for
from i_am_the_director_now.domain.types import (
    AnchorInfo,
    DirectionMode,
    EpochStart,
    EpochStatus,
    Phase,
    RenderProfile,
    RevisionKind,
    RevisionResult,
    SeedMode,
    SessionRecord,
    Step,
    UploadRef,
)
from i_am_the_director_now.persistence.migrations import (
    BASELINE_VERSION,
    MIGRATIONS,
    SCHEMA_VERSION,
    Migration,
    SchemaError,
    SchemaFromEarlierBuild,
    SchemaTooNew,
    SchemaUnknown,
    migrate,
    refusal,
)
from i_am_the_director_now.persistence.store import MediaRoots, OrphanAsset, SqliteSceneStore
from i_am_the_director_now.steering.scene_context import ObservedFact, SceneContext

PROFILE = RenderProfile(576, 320, 24, 241)
NEXT = SCHEMA_VERSION + 1  # a synthetic migration after the real ones


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


@pytest.fixture
def roots(tmp_path) -> MediaRoots:
    r = MediaRoots(tmp_path / "media" / "uploads", tmp_path / "media" / "staging", tmp_path / "media" / "published")
    for d in (r.uploads, r.staging, r.published):
        d.mkdir(parents=True)
    return r


def _tables(conn: sqlite3.Connection) -> set[str]:
    return {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}


def _backups(directory: Path) -> list[Path]:
    return sorted(directory.glob("*.bak"))


# --- the baseline schema and its refusals (post-S13 W48a) ----------------------------------------

# Exactly the fresh schema (the baseline and the migrations after it): every table's columns in order and every index (a
# later migration adds to this, never drops).
BASELINE_COLUMNS = {
    "actor_photos": ("photo_id", "actor_id", "position", "file", "sha256", "width", "height", "faces_json", "box_json",
                     "box_origin", "framing", "orientation", "crop_file", "crop_sha256", "crop_width", "crop_height",
                     "upscaled", "view", "view_origin", "caption", "caption_origin", "caption_error", "created_at",
                     "updated_at"),
    "actors": ("actor_id", "name", "trigger", "trigger_origin", "lora_id", "lora_training", "created_at", "updated_at",
               "image_lora_id"),  # 28: the actor's picture LoRA (W87)
    "assets": ("id", "kind", "path", "state", "bytes", "epoch", "revision", "note", "updated_at"),
    "contexts": ("context_revision", "epoch", "anchor_revision", "summary", "created_at", "appearance",
                 "appearance_origin", "appearance_revision", "references_sha256", "appearance_people"),
    "crop_captions": ("crop_sha256", "director_id", "request_sha256", "caption", "created_at"),
    "deletions": ("id", "kind", "epoch", "target", "max_epoch", "max_revision", "ended_live", "revisions", "assets",
                  "bytes", "deleted_at"),
    "facts": ("id", "context_revision", "kind", "text", "confidence", "provenance"),
    "leases": ("holder", "media", "asset_id", "kind", "deadline", "updated_at"),
    "lora_detections": ("sha256", "lora_id", "ref", "kind", "base_model", "trigger", "evidence_json", "detected_at"),
    "model_launches": ("launch_id", "started_at", "director_bundle_id", "gpu_bundle_id", "report_json"),
    "preferences": ("key", "value", "schema_version"),
    "reference_descriptions": ("sha256", "role", "request_sha256", "director_id", "description", "created_at"),
    "scene_references": ("epoch", "slot", "ref_id", "role", "label", "upload_ref", "sha256", "width", "height",
                         "updated_at", "lora_id", "actor_id", "views_json", "person_json"),
    "scenes": ("revision", "epoch", "kind", "status", "instruction", "resolved_prompt", "direction_mode",
               "director_failure", "gpu_bundle_id", "cpu_director_id", "director_prompt_sha256", "context_revision",
               "settings_json", "boundary_anchor_id", "boundary_anchor_sha256", "job_id", "bundle_id", "action_id",
               "anchor_id", "anchor_sha256", "observed", "error", "timings_json", "created_at", "updated_at",
               "appearance", "appearance_origin", "conditioning_json", "prompts_json", "references_json",
               "recipe_json", "slot", "redo_json", "part_json", "appearance_people", "queue_json",
               "reference_set_json", "keyframe_json"),
    "schema_version": ("version", "description", "applied_at"),
    "sessions": ("epoch", "seed_mode", "seed_prompt", "seed_prompt_provenance", "opening_revision", "upload_ref",
                 "upload_sha256", "status", "head_revision", "head_bundle_id", "anchor_id", "anchor_sha256",
                 "anchor_ref", "anchor_revision", "anchor_source", "started_at", "updated_at", "render_width",
                 "render_height", "model_json", "framing_json", "queue_json"),
    "storyboards": ("scope", "epoch", "storyboard_json", "updated_at"),
    "takes": ("slot", "epoch", "revision", "updated_at"),
    "training_jobs": ("job_id", "actor_id", "state", "step", "total", "loss", "message", "lora_id", "recipe_json",
                      "dataset_json", "stats_json", "created_at", "updated_at", "finished_at"),
}
BASELINE_INDEXES = ("actor_photos_by_actor", "assets_by_state", "facts_by_context", "leases_by_asset", "scenes_by_bundle",
                    "scenes_by_epoch", "scenes_slot", "storyboards_epoch", "training_jobs_by_actor")
# What only removed features read or wrote (W48a dropped them from the schema).
DROPPED = {"scenes": ("idle_id", "idle_source", "hold_requested"), "sessions": ("hold",), "assets": ("expires_at",),
           "actor_photos": ("portrait_json",)}


def _columns(conn: sqlite3.Connection) -> dict[str, tuple[str, ...]]:
    return {t: tuple(r[1] for r in conn.execute(f"PRAGMA table_info({t})")) for t in sorted(_tables(conn))}


def _earlier_build(db: Path, level: int) -> bytes:
    """A database as an earlier build left it (its own tables, schema ``level`` recorded): its bytes."""
    conn = sqlite3.connect(db, isolation_level=None)
    conn.execute("CREATE TABLE schema_version (version INTEGER PRIMARY KEY, description TEXT NOT NULL, "
                 "applied_at TEXT NOT NULL)")  # fmt: skip
    conn.executemany("INSERT INTO schema_version VALUES (?, 'an earlier build', '2026-11-29T00:00:00.000+00:00')",
                     [(v,) for v in range(1, level + 1)])  # fmt: skip
    conn.execute("CREATE TABLE sessions (epoch INTEGER PRIMARY KEY, hold INTEGER)")
    conn.execute("INSERT INTO sessions VALUES (1, 1)")
    conn.execute(f"PRAGMA user_version = {level}")
    conn.close()
    return db.read_bytes()


def test_a_fresh_database_is_exactly_the_baseline_without_backup(tmp_path, roots) -> None:
    db = tmp_path / "data" / "state.sqlite3"
    store = SqliteSceneStore.open(db, roots)
    try:
        assert store.schema_version() == SCHEMA_VERSION == 28 and BASELINE_VERSION == 27
        assert [m.version for m in MIGRATIONS] == [BASELINE_VERSION, 28]
        assert store.migration.from_version == 0 and store.migration.applied == (BASELINE_VERSION, 28)
        assert store.migration.backup is None and store.journal_mode == "wal"
        conn = sqlite3.connect(db)
        try:
            assert _columns(conn) == BASELINE_COLUMNS
            indexes = conn.execute("SELECT name FROM sqlite_master WHERE type = 'index' AND sql IS NOT NULL "
                                   "ORDER BY name").fetchall()  # fmt: skip
            assert tuple(r[0] for r in indexes) == BASELINE_INDEXES
            assert conn.execute("SELECT version FROM schema_version").fetchall() == [(BASELINE_VERSION,), (28,)]
            assert conn.execute("SELECT COUNT(*) FROM preferences").fetchone()[0] == 0
            for table, gone in DROPPED.items():
                assert not set(gone) & set(_columns(conn)[table]), table
        finally:
            conn.close()
    finally:
        store.close()
    assert _backups(db.parent) == []


def test_reopening_is_idempotent(tmp_path, roots) -> None:
    db = tmp_path / "state.sqlite3"
    SqliteSceneStore.open(db, roots).close()
    again = SqliteSceneStore.open(db, roots)
    try:
        assert again.migration.applied == () and again.migration.backup is None
        assert again.schema_version() == SCHEMA_VERSION
    finally:
        again.close()
    assert _backups(tmp_path) == []


@pytest.mark.parametrize("level", [1, 13, 26])
def test_an_earlier_builds_database_is_refused_and_left_byte_for_byte(tmp_path, roots, level) -> None:
    """The Owner (2026-11-29): no migration from earlier builds. The app says plainly that the database is from an
    earlier build and must be removed first; it never deletes, renames or alters it (no log or index files beside it
    either)."""
    db = tmp_path / "data" / "state.sqlite3"
    db.parent.mkdir()
    before = _earlier_build(db, level)
    assert refusal(db) is not None
    with pytest.raises(SchemaFromEarlierBuild) as refused:
        SqliteSceneStore.open(db, roots)
    text = str(refused.value)
    assert f"is from an earlier build of the app (schema {level})" in text and str(db.parent) in text
    assert "Remove it first" in text and "move state.sqlite3 out of" in text and "or delete it" in text
    assert refused.value.level == level and text == f"{refused.value.fact} {refused.value.fix}"
    assert db.read_bytes() == before and sorted(p.name for p in db.parent.iterdir()) == ["state.sqlite3"]
    conn = sqlite3.connect(":memory:", isolation_level=None)  # migrate() itself refuses such a level too
    conn.execute(f"PRAGMA user_version = {level}")
    conn.execute("CREATE TABLE schema_version (version INTEGER PRIMARY KEY, description TEXT, applied_at TEXT)")
    conn.execute("INSERT INTO schema_version VALUES (?, 'x', 'x')", (level,))
    with pytest.raises(SchemaFromEarlierBuild):
        migrate(conn, None)


def test_a_database_of_no_known_schema_is_refused_and_left_as_it_is(tmp_path, roots) -> None:
    unversioned = tmp_path / "a" / "state.sqlite3"
    unversioned.parent.mkdir()
    conn = sqlite3.connect(unversioned)
    conn.execute("CREATE TABLE something (x INTEGER)")
    conn.commit()
    conn.close()
    mismatched = tmp_path / "b" / "state.sqlite3"
    mismatched.parent.mkdir()
    SqliteSceneStore.open(mismatched, roots).close()
    conn = sqlite3.connect(mismatched, isolation_level=None)
    conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION + 5}")  # disagrees with its recorded version
    conn.close()
    text_file = tmp_path / "c" / "state.sqlite3"
    text_file.parent.mkdir()
    text_file.write_bytes(b"not a database, only text " * 40)
    for db, says in ((unversioned, "holds tables but no version"), (mismatched, "does not match its recorded version"),
                     (text_file, "cannot be read as a database")):  # fmt: skip
        before = db.read_bytes()
        with pytest.raises(SchemaUnknown, match=says) as refused:
            SqliteSceneStore.open(db, roots)
        assert "Remove it first" in str(refused.value)
        assert db.read_bytes() == before and sorted(p.name for p in db.parent.iterdir()) == ["state.sqlite3"]


def test_an_empty_file_becomes_the_baseline(tmp_path, roots) -> None:
    db = tmp_path / "state.sqlite3"
    db.write_bytes(b"")
    assert refusal(db) is None
    store = SqliteSceneStore.open(db, roots)
    try:
        assert store.schema_version() == SCHEMA_VERSION
    finally:
        store.close()


def test_migration_28_gives_a_baseline_databases_actors_a_picture_lora_column(tmp_path, roots) -> None:
    """W87: a database at the baseline (27) with an actor and its video LoRA is migrated at its next open: a backup
    first, then the additive, nullable ``actors.image_lora_id``; the actor keeps everything, with no picture LoRA."""
    from i_am_the_director_now.persistence.cast import CastRows

    db = tmp_path / "state.sqlite3"
    conn = sqlite3.connect(db, isolation_level=None)
    try:
        migrate(conn, db, MIGRATIONS[:1])
        conn.execute("INSERT INTO actors (actor_id, name, trigger, trigger_origin, lora_id, lora_training, created_at, "
                     "updated_at) VALUES ('actor_00000000000000a1', 'Wren Example', 'wrnx', 'generated', 'wren-3f9a', 0, "
                     "'2026-12-01T00:00:00Z', '2026-12-01T00:00:00Z')")  # fmt: skip
    finally:
        conn.close()
    store = SqliteSceneStore.open(db, roots)
    try:
        assert (store.migration.from_version, store.migration.applied) == (BASELINE_VERSION, (28,))
        assert store.migration.backup is not None and store.migration.backup.name.startswith("state.sqlite3.v27-")
        rows = CastRows(store)
        actor = rows.actors()[0]
        assert actor["image_lora_id"] is None and (actor["name"], actor["lora_id"]) == ("Wren Example", "wren-3f9a")
        rows.update_actor("actor_00000000000000a1", {"image_lora_id": "wren-pic-1"})
        assert rows.actor("actor_00000000000000a1")["image_lora_id"] == "wren-pic-1"
    finally:
        store.close()
    backup = sqlite3.connect(next(tmp_path.glob("state.sqlite3.v27-*.bak")))
    try:  # the copy from before the migration, as it was
        assert "image_lora_id" not in [c[1] for c in backup.execute("PRAGMA table_info(actors)")]
    finally:
        backup.close()


def test_upgrade_backs_up_the_existing_database_first(tmp_path, roots) -> None:
    db = tmp_path / "state.sqlite3"
    store = SqliteSceneStore.open(db, roots)
    store.save_preferences({"fps": 24})
    store.close()
    second = Migration(NEXT, "test: add a column", ("ALTER TABLE preferences ADD COLUMN note TEXT",))
    conn = sqlite3.connect(db, isolation_level=None)
    try:
        report = migrate(conn, db, (*MIGRATIONS, second), clock=lambda: datetime(2026, 11, 18, 12, 0, tzinfo=UTC))
        assert (report.from_version, report.to_version, report.applied) == (SCHEMA_VERSION, NEXT, (NEXT,))
        assert report.backup is not None and report.backup.name.startswith(f"state.sqlite3.v{SCHEMA_VERSION}-20261118T120000")
        assert [c[1] for c in conn.execute("PRAGMA table_info(preferences)")][-1] == "note"
        again = migrate(conn, db, (*MIGRATIONS, second))  # idempotent: nothing applied, no second backup
        assert again.applied == () and again.backup is None
    finally:
        conn.close()
    backup = sqlite3.connect(report.backup)
    try:
        assert backup.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION  # the pre-upgrade copy
        assert backup.execute("SELECT key, value FROM preferences").fetchall() == [("fps", "24")]
    finally:
        backup.close()
    assert _backups(tmp_path) == [report.backup]


def test_a_failing_migration_rolls_back_to_the_previous_level(tmp_path, roots) -> None:
    db = tmp_path / "state.sqlite3"
    SqliteSceneStore.open(db, roots).close()
    broken = Migration(NEXT, "test: broken", ("CREATE TABLE half (x INTEGER)", "THIS IS NOT SQL"))
    conn = sqlite3.connect(db, isolation_level=None)
    try:
        with pytest.raises(sqlite3.OperationalError):
            migrate(conn, db, (*MIGRATIONS, broken))
        assert conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
        assert "half" not in _tables(conn)
        assert conn.execute("SELECT MAX(version) FROM schema_version").fetchone()[0] == SCHEMA_VERSION
    finally:
        conn.close()
    assert len(_backups(tmp_path)) == 1  # taken before the attempt; the database is unchanged anyway


def test_a_newer_schema_is_refused(tmp_path, roots) -> None:
    db = tmp_path / "state.sqlite3"
    SqliteSceneStore.open(db, roots).close()
    conn = sqlite3.connect(db, isolation_level=None)
    conn.execute("INSERT INTO schema_version VALUES (?, 'from the future', 'x')", (NEXT,))
    conn.execute(f"PRAGMA user_version = {NEXT}")
    conn.close()
    before = db.read_bytes()
    with pytest.raises(SchemaTooNew, match=f"schema {NEXT}") as refused:
        SqliteSceneStore.open(db, roots)
    assert "Update the app again" in str(refused.value) and db.read_bytes() == before


def test_migrations_are_the_baseline_then_consecutive_versions() -> None:
    conn = sqlite3.connect(":memory:", isolation_level=None)
    with pytest.raises(SchemaError, match="consecutive"):
        migrate(conn, None, (*MIGRATIONS, Migration(NEXT + 1, "x", ())))
    with pytest.raises(SchemaError, match="consecutive"):
        migrate(conn, None, ())
    with pytest.raises(SchemaError, match="autocommit"):
        migrate(sqlite3.connect(":memory:"), None)


# --- store round trips -----------------------------------------------------------------------


def _epoch(roots: MediaRoots, epoch: int, revision: int, seed: str | None, ctx_rev: int) -> EpochStart:
    upload = roots.uploads / f"upload_{epoch:016x}.png"
    upload.write_bytes(b"\x89PNG upload")
    mode = SeedMode.SEEDED_OPENING if seed else SeedMode.LITERAL_ANCHOR
    context = SceneContext(epoch=epoch, context_revision=ctx_rev, anchor_revision=0 if seed else revision)
    return EpochStart(epoch, mode, revision, seed, UploadRef(str(upload), _sha(f"upload {epoch}")), context)


def _record(revision: int, epoch: int, kind: RevisionKind, status: Phase, text: str | None, **kw) -> SessionRecord:
    base = dict(
        revision=revision, epoch=epoch, kind=kind, instruction=text, resolved_prompt=None, direction_mode=None,
        director_failure=None, gpu_bundle_id="ltx@1", cpu_director_id=None, director_prompt_sha256=None,
        context_revision=None, render_profile=PROFILE, boundary_anchor_id=None, boundary_anchor_sha256=None,
        job_id=None, status=status, result=RevisionResult(), error=None, timings_ms={},
    )  # fmt: skip
    base.update(kw)
    return SessionRecord(**base)


def test_session_records_and_epochs_round_trip(tmp_path, roots) -> None:
    store = SqliteSceneStore.open(tmp_path / "state.sqlite3", roots)
    try:
        start = _epoch(roots, 3, 11, "he smiles", 5)
        record = _record(
            11, 3, RevisionKind.SEEDED_OPENING, Phase.RENDERING, "he smiles", resolved_prompt="He smiles, warmly.",
            direction_mode=DirectionMode.LITERAL_FALLBACK, director_failure="timeout", cpu_director_id="gemma@1",
            director_prompt_sha256=_sha("p"), boundary_anchor_sha256=start.upload.sha256,
            job_id="e0003-r000011-opening", result=RevisionResult(), error=None,
            timings_ms={"director_ms": 12.5, "render_ms": 3.0},
        )  # fmt: skip
        store.save_step(Step((), (), (record,), epoch_start=start))
        assert store.load_record(11) == record and store.records() == (record,)
        session = store.session(3)
        assert session.mode is SeedMode.SEEDED_OPENING and session.seed_prompt == "he smiles"
        assert session.seed_prompt_provenance == "user_requested" and session.status is EpochStatus.INITIALIZING
        assert session.upload == start.upload and session.head_anchor is None
        assert store.scene_context(3) == start.context
        assert [a["id"] for a in store.assets()] == ["upload:upload_0000000000000003"]
        assert store.assets()[0]["path"] == "uploads/upload_0000000000000003.png"  # relative, never absolute

        state = store.load_state()
        assert (state.max_epoch, state.max_revision, state.max_context_revision) == (3, 11, 5)
        assert state.unfinished == (record,) and state.known_bundles == frozenset()
    finally:
        store.close()


def test_paths_are_stored_relative_to_the_managed_roots(tmp_path, roots) -> None:
    anchor = roots.published / "e0001-r000002-action" / "anchor.png"
    assert roots.ref(anchor) == "published/e0001-r000002-action/anchor.png"
    assert roots.path("published/e0001-r000002-action/anchor.png") == anchor
    with pytest.raises(ValueError):
        roots.ref(tmp_path / "elsewhere.png")
    for bad in ("published/../secret", "models/x.gguf", "uploads/", "uploads/C:/x", "uploads/a\\b"):
        with pytest.raises(ValueError):
            roots.path(bad)


def test_preferences_round_trip(tmp_path, roots) -> None:
    db = tmp_path / "state.sqlite3"
    store = SqliteSceneStore.open(db, roots)
    assert store.load_preferences() == {}
    store.save_preferences({"width": 576, "height": 320, "fps": 24})
    store.close()
    store = SqliteSceneStore.open(db, roots)
    try:
        assert store.load_preferences() == {"width": 576, "height": 320, "fps": 24}
    finally:
        store.close()


def test_the_context_builder_is_bounded_and_keeps_requested_apart_from_observed(tmp_path, roots) -> None:
    store = SqliteSceneStore.open(tmp_path / "state.sqlite3", roots)
    try:
        start = _epoch(roots, 1, 1, None, 1)
        a0 = AnchorInfo(anchor_id_for(1), start.upload.sha256, str(roots.published / "e0001-r000001-a0idle" / "a.png"),
                        1, "upload")  # fmt: skip
        store.save_step(Step((), (), (_record(1, 1, RevisionKind.LITERAL_ANCHOR, Phase.PUBLISHED, None),),
                             commit=(a0, "e0001-r000001-a0idle", start.context), epoch_start=start,
                             epoch_status=(1, EpochStatus.READY)))  # fmt: skip
        live = start.context
        for i in range(2, 9):  # seven accepted directions
            live = live.with_committed_beat(context_revision=i, revision=i, requested=f"direction number {i}")
            if i == 8:  # the newest context carries constraints and observed facts with confidence
                live = SceneContext(
                    epoch=1, context_revision=8, anchor_revision=8, summary="A person at a table.",
                    user_constraints=("same person", "same room"),
                    observed=(ObservedFact("a table", "visual"), ObservedFact("a cat, maybe", "uncertain")),
                    recent_beats=live.recent_beats,
                )  # fmt: skip
            bundle = f"e0001-r{i:06d}-action"
            anchor = AnchorInfo(anchor_id_for(i), _sha(bundle), str(roots.published / bundle / "anchor.png"), i,
                                "render_last_frame")  # fmt: skip
            rec = _record(i, 1, RevisionKind.CONTINUATION, Phase.PUBLISHED, f"direction number {i}", job_id=bundle,
                          result=RevisionResult(bundle_id=bundle))  # fmt: skip
            store.save_step(Step((), (), (rec,), commit=(anchor, bundle, live)))
            assert store.scene_context(1) == live  # the builder agrees with the live context at every commit

        built = store.scene_context(1)
        assert [b.revision for b in built.recent_beats] == [5, 6, 7, 8]  # the last four pairs only
        assert all(b.outcome == "committed" and b.observed is None for b in built.recent_beats)
        assert built.observed == (ObservedFact("a table", "visual"), ObservedFact("a cat, maybe", "uncertain"))
        assert built.user_constraints == ("same person", "same room") and built.summary == "A person at a table."
        conn = sqlite3.connect(store.db_path)
        try:
            facts = conn.execute("SELECT kind, text, confidence, provenance FROM facts ORDER BY id").fetchall()
            observed_cols = conn.execute("SELECT DISTINCT observed FROM scenes").fetchall()
        finally:
            conn.close()
        assert facts == [("user_constraint", "same person", None, "user_stated"),
                         ("user_constraint", "same room", None, "user_stated"),
                         ("observed", "a table", "visual", "visual_check"),
                         ("observed", "a cat, maybe", "uncertain", "visual_check")]  # fmt: skip
        assert observed_cols == [(None,)]  # no request was ever recorded as observed
        text = built.render()
        assert 'requested "direction number 8"; outcome committed; observed: not visually checked' in text
        session = store.session(1)
        assert session.head_bundle_id == "e0001-r000008-action" and session.head_revision == 8
        assert session.head_anchor.path == str(roots.published / "e0001-r000008-action" / "anchor.png")
    finally:
        store.close()


def test_orphans_are_recorded_not_deleted_and_never_demote_a_published_asset(tmp_path, roots) -> None:
    store = SqliteSceneStore.open(tmp_path / "state.sqlite3", roots)
    try:
        store.record_orphans([OrphanAsset("staging", "e0001-r000004-action", "left by a crash"),
                              OrphanAsset("bundle", "e0000-r000001-a0idle", "no record")])  # fmt: skip
        assert {a["id"]: (a["state"], a["path"]) for a in store.assets("orphan")} == {
            "staging:e0001-r000004-action": ("orphan", "staging/e0001-r000004-action"),
            "bundle:e0000-r000001-a0idle": ("orphan", "published/e0000-r000001-a0idle"),
        }
    finally:
        store.close()


def test_a_failed_step_writes_nothing(tmp_path, roots) -> None:
    store = SqliteSceneStore.open(tmp_path / "state.sqlite3", roots)
    try:
        start = _epoch(roots, 1, 1, None, 1)
        orphan_record = _record(2, 99, RevisionKind.CONTINUATION, Phase.QUEUED, "x")  # epoch 99 does not exist
        with pytest.raises(sqlite3.IntegrityError):
            store.save_step(Step((), (), (orphan_record,), epoch_start=start))
        assert store.session(1) is None and store.records() == ()  # the epoch insert rolled back too
    finally:
        store.close()


def test_the_appearance_anchor_survives_a_restart(tmp_path, roots) -> None:
    db = tmp_path / "state.sqlite3"
    store = SqliteSceneStore.open(db, roots)
    try:
        start = _epoch(roots, 1, 1, None, 1)
        a0 = AnchorInfo(anchor_id_for(1), start.upload.sha256, str(roots.published / "e0001-r000001-a0idle" / "a.png"),
                        1, "upload")  # fmt: skip
        store.save_step(Step((), (), (_record(1, 1, RevisionKind.LITERAL_ANCHOR, Phase.PUBLISHED, None),),
                             commit=(a0, "e0001-r000001-a0idle", start.context), epoch_start=start,
                             epoch_status=(1, EpochStatus.READY)))  # fmt: skip
        assert store.scene_context(1).appearance == ""  # none until a direction writes it
        live = start.context.with_committed_beat(context_revision=2, revision=2, requested="she smiles",
                                                 appearance="One woman at a table.", appearance_origin="observed")
        bundle = "e0001-r000002-action"
        anchor = AnchorInfo(anchor_id_for(2), _sha(bundle), str(roots.published / bundle / "anchor.png"), 2,
                            "render_last_frame")  # fmt: skip
        rec = dataclasses.replace(
            _record(2, 1, RevisionKind.CONTINUATION, Phase.PUBLISHED, "she smiles", job_id=bundle,
                    result=RevisionResult(bundle_id=bundle)),
            appearance="One woman at a table.", appearance_origin="observed",
        )  # fmt: skip
        store.save_step(Step((), (), (rec,), commit=(anchor, bundle, live)))
    finally:
        store.close()
    store = SqliteSceneStore.open(db, roots)  # a restart rebuilds it from rows
    try:
        built = store.scene_context(1)
        assert built == live and (built.appearance, built.appearance_origin, built.appearance_revision) == (
            "One woman at a table.", "observed", 2)  # fmt: skip
        assert (store.load_record(2).appearance, store.load_record(2).appearance_origin) == ("One woman at a table.", "observed")
    finally:
        store.close()


def test_how_each_render_was_conditioned_is_recorded(tmp_path, roots) -> None:
    db = tmp_path / "state.sqlite3"
    store = SqliteSceneStore.open(db, roots)
    try:
        start = _epoch(roots, 1, 1, None, 1)
        store.save_step(Step((), (), (_record(1, 1, RevisionKind.LITERAL_ANCHOR, Phase.PUBLISHED, None),),
                             epoch_start=start))  # fmt: skip
        prefix = {"mode": "motion_prefix", "image": "anchor", "source": "action_tail", "frames": 24, "start_frame": 263,
                  "action_frames": 288, "bundle_id": "e0001-r000001-opening"}  # fmt: skip
        anchor_only = {"mode": "first_frame", "image": "anchor", "reason": "the head bundle has no action"}
        store.save_step(Step((), (), (
            _record(2, 1, RevisionKind.CONTINUATION, Phase.PUBLISHED, "she smiles", conditioning=prefix),
            _record(3, 1, RevisionKind.CONTINUATION, Phase.PUBLISHED, "she nods", conditioning=anchor_only),
        )))  # fmt: skip
    finally:
        store.close()
    store = SqliteSceneStore.open(db, roots)
    try:
        assert [store.load_record(r).conditioning for r in (1, 2, 3)] == [None, prefix, anchor_only]
    finally:
        store.close()


def test_scene_size_direct_prompts_and_prompt_fingerprints_survive(tmp_path, roots) -> None:
    """Rows round-trip their size (a start without a profile keeps NULL), direction mode and prompt fingerprints."""
    db = tmp_path / "state.sqlite3"
    store = SqliteSceneStore.open(db, roots)
    try:
        legacy = _epoch(roots, 1, 1, None, 1)  # an EpochStart without a profile: NULL size
        store.save_step(Step((), (), (_record(1, 1, RevisionKind.LITERAL_ANCHOR, Phase.PUBLISHED, None),),
                             epoch_start=legacy))  # fmt: skip
        sized = dataclasses.replace(_epoch(roots, 2, 2, "he smiles", 2), profile=RenderProfile(768, 448, 24, 241))
        prompts = {"idle": _sha("idle")}
        direct = _record(2, 2, RevisionKind.SEEDED_OPENING, Phase.PUBLISHED, "he smiles", resolved_prompt="he smiles",
                         direction_mode=DirectionMode.DIRECT, render_profile=RenderProfile(768, 448, 24, 241),
                         prompts=prompts)  # fmt: skip
        directed = _record(3, 2, RevisionKind.CONTINUATION, Phase.PUBLISHED, "she waves",
                           direction_mode=DirectionMode.IMAGE_GROUNDED, render_profile=RenderProfile(768, 448, 24, 241),
                           prompts={"director_system": _sha("p"), "appearance_request": _sha("a"), "idle": _sha("i")})  # fmt: skip
        store.save_step(Step((), (), (direct,), epoch_start=sized))
        store.save_step(Step((), (), (directed,)))
    finally:
        store.close()
    store = SqliteSceneStore.open(db, roots)
    try:
        assert store.migration.applied == () and store.migration.backup is None
        assert store.session(1).size is None and store.session(2).size == (768, 448)
        assert store.load_record(1).prompts is None
        assert store.load_record(2) == direct and store.load_record(2).direction_mode is DirectionMode.DIRECT
        assert store.load_record(3) == directed
    finally:
        store.close()
