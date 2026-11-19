"""SQLite scene memory (S10): numbered migrations with backup, store round trips, the context builder.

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
    MIGRATIONS,
    SCHEMA_VERSION,
    Migration,
    SchemaError,
    SchemaTooNew,
    migrate,
)
from i_am_the_director_now.persistence.store import MediaRoots, OrphanAsset, SqliteSceneStore
from i_am_the_director_now.steering.scene_context import ObservedFact, SceneContext

PROFILE = RenderProfile(576, 320, 24, 241)
TABLES = {"schema_version", "preferences", "sessions", "scenes", "contexts", "facts", "assets", "leases", "model_launches"}
LEVELS = tuple(range(1, SCHEMA_VERSION + 1))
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


# --- migrations ------------------------------------------------------------------------------


def test_fresh_database_is_created_at_the_current_schema_without_backup(tmp_path, roots) -> None:
    db = tmp_path / "data" / "state.sqlite3"
    store = SqliteSceneStore.open(db, roots)
    try:
        assert store.schema_version() == SCHEMA_VERSION == MIGRATIONS[-1].version
        assert store.migration.from_version == 0 and store.migration.applied == LEVELS and store.migration.backup is None
        assert store.journal_mode == "wal"
        conn = sqlite3.connect(db)
        try:
            assert TABLES <= _tables(conn)
            assert conn.execute("SELECT version FROM schema_version").fetchall() == [(v,) for v in LEVELS]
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
    with pytest.raises(SchemaTooNew, match=f"schema {NEXT}"):
        SqliteSceneStore.open(db, roots)


def test_migrations_must_be_numbered_without_gaps() -> None:
    conn = sqlite3.connect(":memory:", isolation_level=None)
    with pytest.raises(SchemaError, match="without gaps"):
        migrate(conn, None, (Migration(2, "x", ()),))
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
            job_id="e0003-r000011-opening", result=RevisionResult(idle_source="ltx"), error=None,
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


def test_the_appearance_anchor_survives_a_restart_and_older_databases_migrate(tmp_path, roots) -> None:
    db = tmp_path / "state.sqlite3"
    conn = sqlite3.connect(db, isolation_level=None)
    migrate(conn, db, MIGRATIONS[:3])  # a database written before the anchor existed
    conn.close()
    store = SqliteSceneStore.open(db, roots)
    try:
        assert store.migration.applied == tuple(range(4, SCHEMA_VERSION + 1)) and store.migration.backup is not None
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


def test_how_each_render_was_conditioned_is_recorded_and_older_databases_migrate(tmp_path, roots) -> None:
    db = tmp_path / "state.sqlite3"
    conn = sqlite3.connect(db, isolation_level=None)
    migrate(conn, db, MIGRATIONS[:4])  # a database written before the motion prefix existed
    conn.close()
    store = SqliteSceneStore.open(db, roots)
    try:
        assert store.migration.applied == tuple(range(5, SCHEMA_VERSION + 1)) and store.migration.backup is not None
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


def test_scene_size_direct_prompts_and_prompt_fingerprints_survive_and_older_databases_migrate(tmp_path, roots) -> None:
    """Migration 6 (post-S13 D-ui) on a database written before it: backed up first, old rows keep NULL
    (a pre-D-ui scene reads as the default size), new rows round-trip their size, direction mode and
    prompt fingerprints."""
    db = tmp_path / "state.sqlite3"
    conn = sqlite3.connect(db, isolation_level=None)
    migrate(conn, db, MIGRATIONS[:5])  # a database written before scene sizes existed
    conn.execute("PRAGMA foreign_keys = ON")
    conn.close()
    store = SqliteSceneStore.open(db, roots)
    try:
        assert store.migration.applied == tuple(range(6, SCHEMA_VERSION + 1)) and store.migration.backup is not None
        assert store.migration.backup.name.startswith("state.sqlite3.v5-")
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
    backup = sqlite3.connect(next(tmp_path.glob("state.sqlite3.v5-*.bak")))
    try:
        assert backup.execute("PRAGMA user_version").fetchone()[0] == 5  # the pre-upgrade copy
    finally:
        backup.close()
