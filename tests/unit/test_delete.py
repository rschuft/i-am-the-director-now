"""Post-S13 X1: deleting scenes, segments and history entries (the runtime over fake services, the store, the API).

Each delete is one SQLite transaction (rows gone, media rows ``retiring``) followed by the reclaimer, which removes the
files at once unless a lease or a running job keeps them (then as soon as that ends; a crash in between is finished
at the next start). Waits use the runtime's own state-change signal (no sleeps).
"""

import _winapi
import os
import sqlite3
import threading
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from i_am_the_director_now.application.runtime import SceneRuntime, SubmissionRejected
from i_am_the_director_now.domain.types import EpochStatus, Phase
from i_am_the_director_now.media import gc
from i_am_the_director_now.media.hold_stills import HoldStills
from i_am_the_director_now.persistence.migrations import SCHEMA_VERSION
from i_am_the_director_now.persistence.store import USER_DELETED_NOTE, MediaRoots, SqliteSceneStore

from .schema_undo import UNDO_V26, UNDO_V25, UNDO_V24, UNDO_V23, UNDO_V22, UNDO_V21, UNDO_V20, UNDO_V19, UNDO_V18, UNDO_V17
from .test_api import BASE, SEED as API_SEED, Rig, _seed
from .test_redo_runtime import TAIL_DIRECTION, TailMedia
from .test_scene_runtime import GPU, PNG_MAGIC, SEED, TIMEOUT, Site
from .test_timeline import FakeJoin


def published(rt: SceneRuntime, revision: int):
    record = rt.wait_for_revision(revision, TIMEOUT)
    assert record.status is Phase.PUBLISHED, record
    return record


def scene(rt: SceneRuntime, image: Path, segments: int = 3, *, seed: str | None = SEED) -> list:
    records = [published(rt, rt.submit_seed(image, seed))]
    for n in range(1, segments):
        records.append(published(rt, rt.submit_instruction(f"direction {n}", direct=True)))
    return records


class TailSite(Site):
    """One installation (media tree + database) whose media packages pinned-tail takes like the worker."""

    def __init__(self, root: Path) -> None:
        super().__init__(root)
        self.media = TailMedia(root / "tail-media")


@pytest.fixture
def site(tmp_path):
    return TailSite(tmp_path)


@pytest.fixture
def rt(site):
    runtime = site.start()
    yield runtime
    runtime.close()
    assert runtime.faults == []


def _files(root: Path) -> set[str]:
    return {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}


def _bundle(site: Site, record) -> Path:
    return site.media.published_root / record.result.bundle_id


def _tables(store: SqliteSceneStore, epoch: int) -> dict[str, int]:
    count = lambda sql: store._query(sql, (epoch,))[0][0]  # noqa: E731, SLF001 - the rows are the contract
    return {
        "sessions": count("SELECT COUNT(*) FROM sessions WHERE epoch = ?"),
        "scenes": count("SELECT COUNT(*) FROM scenes WHERE epoch = ?"),
        "contexts": count("SELECT COUNT(*) FROM contexts WHERE epoch = ?"),
        "facts": count("SELECT COUNT(*) FROM facts WHERE context_revision IN"
                       " (SELECT context_revision FROM contexts WHERE epoch = ?)"),
        "takes": count("SELECT COUNT(*) FROM takes WHERE epoch = ?"),
        "references": count("SELECT COUNT(*) FROM scene_references WHERE epoch = ?"),
    }


# --- whole scenes --------------------------------------------------------------------------------------------


def test_deleting_an_earlier_scene_removes_its_rows_and_media_and_leaves_the_live_scene(site, rt) -> None:
    old = scene(rt, site.portrait)
    live = scene(rt, site.image, 2, seed=None)
    epoch = old[0].epoch
    upload = Path(rt.store.session(epoch).upload.path)
    before = rt.snapshot()
    preview = rt.delete_preview("scene", epoch=epoch)
    assert (preview["segments"], preview["revisions"], preview["live"], preview["ends_scene"]) == (3, 3, False, False)
    assert preview["files"] == 4 and preview["bytes"] > 0 and preview["blocked"] is None  # 3 bundles + the upload
    report = rt.delete("scene", epoch=epoch)
    assert report["freed"]["files"] == 4 and report["freed"]["bytes"] == preview["bytes"]
    assert report["deferred"] == {"files": 0, "bytes": 0} and report["ended_scene"] is False
    assert _tables(rt.store, epoch) == dict.fromkeys(_tables(rt.store, epoch), 0)
    assert rt.store.records(epoch=epoch) == () and rt.store.session(epoch) is None
    assert not any(_bundle(site, r).exists() for r in old) and not upload.exists()
    assert all(_bundle(site, r).is_dir() for r in live)
    after = rt.snapshot()
    assert (after.epoch, after.head_bundle_id, after.context) == (before.epoch, before.head_bundle_id, before.context)
    assert not any(r.epoch == epoch for r in after.records)  # the history no longer lists it
    assert all(rt.media_hidden(r.result.bundle_id) for r in old)
    rows = {row["id"]: row for row in rt.store.assets()}
    assert {rows[f"bundle:{r.result.bundle_id}"]["state"] for r in old} == {"deleted"}  # the journal keeps tombstones
    (row,) = rt.store.deletions()
    assert (row["kind"], row["epoch"], row["revisions"], row["assets"], row["ended_live"]) == ("scene", epoch, 3, 4, 0)


def test_deleting_the_live_scene_returns_to_the_start_state_and_a_restart_resumes_no_earlier_scene(site) -> None:
    rt = site.start()
    try:
        earlier = scene(rt, site.image, 2, seed=None)
        live = scene(rt, site.portrait, 2)
        report = rt.delete("scene", epoch=live[0].epoch)
        assert report["ended_scene"] is True and report["head_bundle_id"] is None
        snap = rt.snapshot()
        assert (snap.epoch, snap.epoch_status, snap.head_bundle_id, snap.preview) == (0, EpochStatus.NONE, None, None)
        assert rt.scene_bundle_ids() == [] and rt.scene_model_view() is None
        events = [e for e in rt.events_after(0) if e.kind == "history.deleted"]
        assert events[-1].data["ended"] is True and events[-1].data["live"] is True
        assert not any(_bundle(site, r).exists() for r in live)
        with pytest.raises(SubmissionRejected, match="no scene yet"):
            rt.submit_instruction("more")
    finally:
        rt.close()
    rt = site.start()
    try:
        snap = rt.snapshot()
        assert (snap.epoch, snap.epoch_status) == (0, EpochStatus.NONE)  # the earlier scene stays view-only
        assert [row.epoch for row, _ in rt.scene_list()] == [earlier[0].epoch]
        fresh = published(rt, rt.submit_seed(site.image))
        assert fresh.epoch > live[0].epoch and fresh.revision > live[-1].revision  # deleted ids are never reused
        assert rt.snapshot().epoch == fresh.epoch
    finally:
        rt.close()


def test_the_live_scene_and_its_segments_cannot_be_deleted_while_something_of_it_is_queued_or_rendering(site, rt) -> None:
    earlier = scene(rt, site.image, 1, seed=None)
    live = scene(rt, site.portrait, 2)
    site.renderer.gates["continuation"] = gate = threading.Event()
    rendering = rt.submit_instruction("a new direction", direct=True)
    rt.wait_until(lambda s: s.active is not None and s.active.revision == rendering, TIMEOUT)
    assert rt.delete_preview("scene", epoch=live[0].epoch)["blocked"]
    for kind, target in (("scene", {"epoch": live[0].epoch}), ("segment", {"epoch": live[0].epoch, "slot": live[1].revision}),
                         ("all", {})):  # fmt: skip
        with pytest.raises(SubmissionRejected, match="being made"):  # post-S13 W2: a whole scene waits only for that
            rt.delete(kind, **target)
    with pytest.raises(SubmissionRejected, match="still queued or being made"):
        rt.delete("entry", revision=rendering)
    assert rt.store.deletions() == [] and _bundle(site, live[1]).is_dir()
    rt.delete("scene", epoch=earlier[0].epoch)  # an earlier scene can go meanwhile
    gate.set()
    published(rt, rendering)
    rt.delete("segment", epoch=live[0].epoch, slot=rendering)  # once it is published, it can go too
    assert rt.snapshot().head_bundle_id == live[1].result.bundle_id


def test_delete_all_clears_every_scene_and_keeps_the_cast_loras_settings_and_models(site, rt) -> None:
    scene(rt, site.image, 2, seed=None)
    scene(rt, site.portrait, 2)
    rt.save_preferences({"width": 768, "height": 448, "fps": 24})
    now = "2026-11-24T00:00:00.000+00:00"
    with rt.store._transaction() as db:  # noqa: SLF001 - cast, training and launch rows written as their owners do
        db.execute("INSERT INTO actors (actor_id, name, trigger, trigger_origin, created_at, updated_at)"
                   " VALUES ('actor_0123456789abcdef', 'Ann', 'ann1', 'generated', ?, ?)", (now, now))
        db.execute("INSERT INTO training_jobs (job_id, actor_id, state, recipe_json, created_at, updated_at)"
                   " VALUES ('train_0123456789abcdef', 'actor_0123456789abcdef', 'done', '{}', ?, ?)", (now, now))
        db.execute("INSERT INTO lora_detections (sha256, lora_id, ref, kind, base_model, evidence_json, detected_at)"
                   " VALUES (?, 'ann', 'overrides/lora/ann', 'identity', 'ltx', '{}', ?)", ("1" * 64, now))
    rt.record_model_launch("director@1", GPU, {"report": True})
    outside = site.root / "outside"
    for name in ("cast/actor_0123456789abcdef/photo.png", "training/train_0123456789abcdef/lora.safetensors",
                 "models/overrides/lora/ann/ann.safetensors", "config/director.system.md"):
        (outside / name).parent.mkdir(parents=True, exist_ok=True)
        (outside / name).write_bytes(b"keep me")
    kept = _files(outside)
    report = rt.delete("all")
    assert report["ended_scene"] is True and report["scenes"] == 2
    count = lambda table: rt.store._query(f"SELECT COUNT(*) FROM {table}")[0][0]  # noqa: E731, SLF001
    for table in ("sessions", "scenes", "contexts", "facts", "takes", "scene_references"):
        assert count(table) == 0, table
    for table in ("actors", "training_jobs", "lora_detections", "model_launches", "preferences"):
        assert count(table) >= 1, table
    assert rt.load_preferences()["width"] == 768 and _files(outside) == kept
    assert list(site.media.published_root.iterdir()) == [] and list(site.media.uploads_root.iterdir()) == []
    with pytest.raises(SubmissionRejected, match="no scenes"):
        rt.delete("all")


# --- segments ------------------------------------------------------------------------------------------------


def test_deleting_the_latest_segment_puts_the_head_and_the_director_context_back_as_they_were(site, rt) -> None:
    first, second = scene(rt, site.portrait, 2)
    before = rt.snapshot()  # as segment 2 left the scene
    third = published(rt, rt.submit_instruction("direction 3", direct=True))
    report = rt.delete("segment", epoch=first.epoch, slot=third.revision)
    assert (report["segments"], report["revisions"], report["bundle_ids"]) == (1, 1, [third.result.bundle_id])
    after = rt.snapshot()
    assert (after.head_anchor, after.head_bundle_id, after.head_revision, after.head_slot) == (
        before.head_anchor, before.head_bundle_id, before.head_revision, before.head_slot)
    assert after.reference_anchor == before.reference_anchor
    assert after.context.context_revision > before.context.context_revision  # a new revision, the same content
    assert after.context == type(before.context)(**{**before.context.__dict__, "context_revision": after.context.context_revision})
    assert rt.store.scene_context(after.epoch) == after.context
    assert rt.store.session(after.epoch).head_bundle_id == second.result.bundle_id
    assert rt.scene_bundle_ids() == [first.result.bundle_id, second.result.bundle_id]
    assert not _bundle(site, third).exists() and rt.store.load_record(third.revision) is None
    # The next direction continues from segment 2's anchor, with the director input segment 2 left.
    nxt = published(rt, rt.submit_instruction("direction 4", direct=True))
    request = site.renderer.requests[-1]
    assert request.conditioning[0].path == os.path.realpath(_bundle(site, second) / "anchor.png")
    assert nxt.boundary_anchor_sha256 == second.result.next_anchor_sha256


def test_after_a_latest_segment_delete_a_restart_resumes_the_same_head_and_context(site) -> None:
    rt = site.start()
    try:
        first, second, third = scene(rt, site.portrait)
        rt.delete("segment", epoch=first.epoch, slot=third.revision)
        before = rt.snapshot()
    finally:
        rt.close()
    rt = site.start()
    try:
        after = rt.snapshot()
        assert (after.head_bundle_id, after.head_anchor.sha256, after.head_slot) == (
            before.head_bundle_id, before.head_anchor.sha256, before.head_slot)
        assert after.context == before.context and after.reference_anchor.sha256 == before.reference_anchor.sha256
        assert rt.scene_bundle_ids() == [first.result.bundle_id, second.result.bundle_id]
        nxt = published(rt, rt.submit_instruction("direction 4", direct=True))
        assert nxt.boundary_anchor_sha256 == second.result.next_anchor_sha256 and nxt.revision > third.revision
    finally:
        rt.close()


def test_deleting_a_middle_segment_deletes_every_later_one_with_their_takes_and_entries(site, rt) -> None:
    first, second, third = scene(rt, site.portrait)
    take = published(rt, rt.submit_redo(second.revision, TAIL_DIRECTION, direct=True))  # an earlier segment's take
    site.renderer.fail_prompts.add("FAILME")
    failed = rt.wait_for_revision(rt.submit_instruction("FAILME", direct=True), TIMEOUT)
    assert failed.status is Phase.FAILED
    preview = rt.delete_preview("segment", epoch=first.epoch, slot=second.revision)
    assert (preview["segments"], preview["takes"], preview["entries"]) == (2, 1, 1)
    rt.delete("segment", epoch=first.epoch, slot=second.revision)
    gone = (second, third, take, failed)
    assert all(rt.store.load_record(r.revision) is None for r in gone)
    assert rt.active_takes(first.epoch) == {} and rt.scene_bundle_ids() == [first.result.bundle_id]
    assert not any(_bundle(site, r).exists() for r in (second, third, take))
    snap = rt.snapshot()
    assert snap.head_bundle_id == first.result.bundle_id and snap.head_slot == first.revision
    assert [b.revision for b in snap.context.recent_beats] == [first.revision]
    assert rt.store.scene_context(snap.epoch) == snap.context


def test_deleting_the_opening_segment_deletes_the_scene(site, rt) -> None:
    records = scene(rt, site.portrait, 2)
    preview = rt.delete_preview("segment", epoch=records[0].epoch, slot=records[0].revision)
    assert (preview["kind"], preview["ends_scene"]) == ("scene", True)
    report = rt.delete("segment", epoch=records[0].epoch, slot=records[0].revision)
    assert report["kind"] == "scene" and report["ended_scene"] and rt.store.session(records[0].epoch) is None


def test_a_segment_of_an_earlier_scene_rewrites_its_stored_head(site, rt) -> None:
    old = scene(rt, site.portrait)
    scene(rt, site.image, 1, seed=None)
    rt.delete("segment", epoch=old[0].epoch, slot=old[2].revision)
    session = rt.store.session(old[0].epoch)
    assert (session.head_revision, session.head_bundle_id) == (old[1].revision, old[1].result.bundle_id)
    assert [b.revision for b in rt.store.scene_context(old[0].epoch).recent_beats] == [old[0].revision, old[1].revision]
    with pytest.raises(KeyError):
        rt.delete("segment", epoch=old[0].epoch, slot=old[2].revision)


# --- history entries and takes ---------------------------------------------------------------------------------


def test_history_entries_without_media_and_non_active_takes_can_be_deleted_but_not_the_playing_take(site, rt) -> None:
    first, second, third = scene(rt, site.portrait)
    site.renderer.fail_prompts.add("FAILME")
    failed = rt.wait_for_revision(rt.submit_instruction("FAILME", direct=True), TIMEOUT)
    report = rt.delete("entry", revision=failed.revision)
    assert (report["kind"], report["entries"], report["files"]) == ("entry", 1, 0)
    assert rt.store.load_record(failed.revision) is None and rt.snapshot().record(failed.revision) is None
    assert rt.snapshot().last_error is None  # it no longer reports a deleted entry's failure
    take = published(rt, rt.submit_redo(second.revision, TAIL_DIRECTION, direct=True))
    with pytest.raises(SubmissionRejected, match="take that plays"):
        rt.delete("entry", revision=take.revision)
    with pytest.raises(SubmissionRejected, match="delete the scene instead"):
        rt.delete("entry", revision=first.revision)
    report = rt.delete("entry", revision=second.revision)  # the replaced first take of segment 2
    assert (report["kind"], report["takes"], report["segments"]) == ("take", 1, 0)
    assert not _bundle(site, second).exists() and _bundle(site, take).is_dir()
    assert rt.scene_bundle_ids() == [r.result.bundle_id for r in (first, take, third)]
    assert rt.snapshot().head_bundle_id == third.result.bundle_id
    with pytest.raises(KeyError):
        rt.delete("entry", revision=second.revision)


def test_a_failed_opening_entry_deletes_its_scene(site, rt) -> None:
    site.renderer.fail_prompts.add("FAILME")
    failed = rt.wait_for_revision(rt.submit_seed(site.portrait, "FAILME", direct=True), TIMEOUT)
    assert failed.status is Phase.FAILED and rt.snapshot().epoch_status is EpochStatus.FAILED
    report = rt.delete("entry", revision=failed.revision)
    assert report["kind"] == "scene" and report["ended_scene"] and rt.snapshot().epoch_status is EpochStatus.NONE


# --- safety: leases, crashes, paths --------------------------------------------------------------------------


def test_leased_media_is_marked_and_removed_only_when_its_lease_ends(site, rt) -> None:
    first, second, third = scene(rt, site.portrait)
    rt.playback_heartbeat("player-1", [f"{third.result.bundle_id}/action.mp4"], 30.0)
    preview = rt.delete_preview("segment", epoch=first.epoch, slot=third.revision)
    assert preview["in_use"]["files"] == 1
    report = rt.delete("segment", epoch=first.epoch, slot=third.revision)
    assert report["deferred"]["files"] == 1 and report["freed"]["files"] == 0
    row = next(r for r in rt.store.assets() if r["id"] == f"bundle:{third.result.bundle_id}")
    assert row["state"] == "retiring" and row["note"].startswith(USER_DELETED_NOTE)
    assert _bundle(site, third).is_dir() and rt.media_hidden(third.result.bundle_id)  # kept, never served again
    rt.collect_media("timer")
    assert _bundle(site, third).is_dir()
    rt.playback_release("player-1")
    assert not _bundle(site, third).exists()
    assert next(r for r in rt.store.assets() if r["id"] == f"bundle:{third.result.bundle_id}")["state"] == "deleted"


def test_an_open_file_defers_the_removal_and_the_next_run_completes_it(site, rt) -> None:
    first, second = scene(rt, site.portrait, 2)
    with open(_bundle(site, second) / "action.mp4", "rb"):  # a player outside the leases still has it open
        report = rt.delete("segment", epoch=first.epoch, slot=second.revision)
        assert report["deferred"]["files"] == 1 and _bundle(site, second).is_dir()
        row = next(r for r in rt.store.assets() if r["id"] == f"bundle:{second.result.bundle_id}")
        assert row["state"] == "retiring" and row["note"].startswith(gc.USER_DELETED_NOTE) and "open handle" in row["note"]
    rt.collect_media("timer")
    assert not _bundle(site, second).exists()
    assert gc.USER_DELETED_NOTE == USER_DELETED_NOTE


def test_a_crash_after_the_commit_leaves_the_removal_to_the_next_start(site) -> None:
    rt = site.start()
    try:
        old = scene(rt, site.portrait, 2)
        scene(rt, site.image, 1, seed=None)
        stills = HoldStills.for_media(site.media).root / old[1].result.bundle_id  # an earlier build's end still
        stills.mkdir(parents=True)
        (stills / "end-still.png").write_bytes(PNG_MAGIC)
        keyframe = site.media.uploads_root.parent / "keyframes" / old[1].result.bundle_id  # W41: its end keyframe
        keyframe.mkdir(parents=True)
        (keyframe / "keyframe.png").write_bytes(PNG_MAGIC)
        rt.wait_reclaimed()  # W46b: no run of the publishes above is still outstanding
        rt._collect = lambda *a, **k: None  # noqa: SLF001 - the app stops right after the delete's commit
        rt.delete("scene", epoch=old[0].epoch)
        assert all(_bundle(site, r).is_dir() for r in old)  # committed, not removed yet
        assert {r["state"] for r in rt.store.assets() if r["epoch"] == old[0].epoch} == {"retiring"}
    finally:
        rt.close()
    rt = site.start()
    try:
        assert not any(_bundle(site, r).exists() for r in old) and not stills.exists() and not keyframe.exists()
        assert {r["state"] for r in rt.store.assets() if r["epoch"] == old[0].epoch} == {"deleted"}
        assert rt.store.session(old[0].epoch) is None
    finally:
        rt.close()


def test_a_delete_touches_nothing_outside_the_media_holds_and_exports_folders(site, rt, tmp_path) -> None:
    old = scene(rt, site.portrait)
    scene(rt, site.image, 1, seed=None)
    outside = tmp_path / "outside-target"
    outside.mkdir()
    (outside / "precious.txt").write_bytes(b"not media")
    # A bundle folder replaced by a junction to a folder outside the tree: the reclaimer never follows it.
    hijacked = _bundle(site, old[1])
    for child in hijacked.iterdir():
        child.unlink()
    hijacked.rmdir()
    _winapi.CreateJunction(str(outside), str(hijacked))
    (site.media.published_root.parent / "notes.txt").write_bytes(b"beside the managed areas")
    managed = {"published", "uploads", "staging", "trash", "holds", "exports", "sheets"}

    def unmanaged() -> dict[str, bytes]:  # every file but the managed media areas and the database (it changes)
        return {p: (tmp_path / p).read_bytes() for p in _files(tmp_path)
                if not p.startswith("data/") and not (p.startswith("tail-media/") and p.split("/")[1] in managed)}

    before = unmanaged()
    assert "outside-target/precious.txt" in before and "tail-media/notes.txt" in before
    rt.delete("scene", epoch=old[0].epoch)
    assert unmanaged() == before
    assert any(r["entry"].endswith(hijacked.name) for r in rt.gc_last["refused"])
    os.rmdir(hijacked)  # remove the junction itself


# --- the store and its migration ---------------------------------------------------------------------------


def test_migration_17_adds_the_deletions_journal(tmp_path) -> None:
    db = tmp_path / "data" / "state.sqlite3"
    roots = MediaRoots(tmp_path / "u", tmp_path / "s", tmp_path / "p")
    store = SqliteSceneStore.open(db, roots)
    assert store.schema_version() == SCHEMA_VERSION == 26
    store.close()
    conn = sqlite3.connect(db)
    for statement in (*UNDO_V26, *UNDO_V25, *UNDO_V24, *UNDO_V23, *UNDO_V22, *UNDO_V21, *UNDO_V20, *UNDO_V19, *UNDO_V18, *UNDO_V17):
        conn.execute(statement)
    conn.commit()
    conn.close()
    store = SqliteSceneStore.open(db, roots)
    try:
        assert store.migration.from_version == 16 and store.migration.applied == (17, 18, 19, 20, 21, 22, 23, 24, 25, 26)
        assert store.deletions() == [] and store.live_epoch() is None and store.load_state().max_epoch == 0
    finally:
        store.close()


# --- the API -----------------------------------------------------------------------------------------------


@pytest.fixture
def api(tmp_path):
    rig, join = Rig(tmp_path), FakeJoin()
    with TestClient(rig.app(web_dist=rig.settings.repo_root / "no-dist", export_join=join), base_url=BASE) as client:
        assert client.get("/").status_code == 200
        yield client, rig, join
    assert rig.runtime is not None and rig.runtime.faults == []


def _direct(client, rig, text: str):
    return rig.wait_published(client.post("/api/scene", json={"instruction": text}).json()["revision"])


def test_a_running_export_keeps_its_clips_until_it_ends_and_its_file_is_never_offered(api) -> None:
    client, rig, join = api
    first = [rig.wait_published(_seed(client, prompt=API_SEED).json()["revision"]), _direct(client, rig, "set the table")]
    rig.wait_published(_seed(client).json()["revision"])
    join.gate = threading.Event()
    started = client.post("/api/scenes/1/export", json={}).json()
    assert join.entered.wait(TIMEOUT)
    preview = client.get("/api/deletion", params={"kind": "scene", "epoch": 1}).json()
    assert preview["in_use"]["files"] == 2  # both clips are leased by the export
    report = client.request("DELETE", "/api/scenes/1", json={"confirm": True}).json()
    assert report["deferred"]["files"] == 2 and report["freed"]["files"] == 1  # the upload went at once
    published = rig.media.published_root
    assert all((published / r.result.bundle_id).is_dir() for r in first)
    join.gate.set()
    job = client.app.state.exports.get(started["id"])
    assert job.done.wait(TIMEOUT) and job.state == "deleted" and not job.path.exists()
    assert not any((published / r.result.bundle_id).exists() for r in first)  # its leases ended: removed at once


def test_the_api_previews_then_deletes_with_a_confirmation_and_drops_the_scenes_export(api) -> None:
    client, rig, join = api
    first = [rig.wait_published(_seed(client, prompt=API_SEED).json()["revision"])]
    first += [_direct(client, rig, "set the table"), _direct(client, rig, "pour the wine")]
    rig.wait_published(_seed(client).json()["revision"])
    started = client.post("/api/scenes/1/export", json={}).json()
    job = client.app.state.exports.get(started["id"])
    assert job.done.wait(TIMEOUT) and job.state == "done"
    preview = client.get("/api/deletion", params={"kind": "segment", "epoch": 1, "slot": first[1].revision})
    assert preview.status_code == 200, preview.text
    body = preview.json()
    assert (body["kind"], body["segments"], body["exports"]["files"], body["live"]) == ("segment", 2, 1, False)
    assert body["bytes"] > body["exports"]["bytes"] > 0
    assert client.request("DELETE", f"/api/scenes/1/segments/{first[1].revision}", json={"confirm": False}).status_code == 422
    assert client.request("DELETE", f"/api/scenes/1/segments/{first[1].revision}", json={}).status_code == 422
    done = client.request("DELETE", f"/api/scenes/1/segments/{first[1].revision}", json={"confirm": True})
    assert done.status_code == 200, done.text
    assert done.json()["freed"]["files"] == 3 and job.state == "deleted" and not job.path.exists()
    detail = client.get("/api/scenes/1").json()
    assert [s["bundle_id"] for s in detail["segments"]] == [first[0].result.bundle_id]
    assert client.request("DELETE", "/api/scenes/9", json={"confirm": True}).status_code == 404
    assert client.get("/api/deletion", params={"kind": "scene", "epoch": 9}).status_code == 404
    assert client.request("DELETE", f"/api/history/{first[0].revision}", json={"confirm": True}).status_code == 409
    assert client.get("/api/deletion", params={"kind": "nonsense"}).status_code == 409
    gone = client.request("DELETE", "/api/scenes", json={"confirm": True})
    assert gone.status_code == 200 and gone.json()["ended_scene"] is True
    assert client.get("/api/scenes").json() == {"current": 0, "scenes": []}
    state = client.get("/api/state").json()
    assert state["epoch"] == 0 and state["epoch_status"] == "none"
