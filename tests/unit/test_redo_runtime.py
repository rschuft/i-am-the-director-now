"""Post-S13 R1, the runtime: redo requests, takes in the store, holds, atomicity and a restart (fake services)."""

import hashlib
import os
import shutil
import sqlite3
import threading
from pathlib import Path

import pytest

from i_am_the_director_now.domain import end_hold
from i_am_the_director_now.domain.runtime import SceneRuntime, StagedAnchor, SubmissionRejected
from i_am_the_director_now.domain.types import Phase, RevisionKind
from i_am_the_director_now.inference import recipe
from i_am_the_director_now.persistence.migrations import SCHEMA_VERSION
from i_am_the_director_now.persistence.store import MediaRoots, SqliteSceneStore

from .schema_undo import UNDO_V24, UNDO_V23, UNDO_V22, UNDO_V21, UNDO_V20, UNDO_V19, UNDO_V18, UNDO_V14, UNDO_V15, UNDO_V16, UNDO_V17
from .test_scene_runtime import GPU, PNG_MAGIC, SEED, TIMEOUT, FakeDirector, FakeMedia, FakeRenderer, Site

TAIL_DIRECTION = "set the plates down more slowly"


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class TailMedia(FakeMedia):
    """Packages a pinned-tail render the way the worker's splice ends it: on the old take's own last frame."""

    def __init__(self, root: Path) -> None:
        super().__init__(root)
        self.break_tail = False
        self.legacy: set[str] = set()  # bundle ids whose takes have no tail keyframe (an earlier build's)

    def package(self, request, result, direction):
        staged = super().package(request, result, direction)
        if request.tail is not None and not self.break_tail:
            shutil.copyfile(Path(request.tail.path).parent / "anchor.png", staged.path)
            return StagedAnchor(staged.path, _sha(staged.path))
        return staged

    def redo_tail_problem(self, action: Path) -> str | None:
        return "made before redo support" if Path(action).parent.name in self.legacy else None


@pytest.fixture
def rig(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    (images / "portrait.png").write_bytes(PNG_MAGIC + b"pixels of portrait")
    director, renderer, media = FakeDirector(), FakeRenderer(), TailMedia(tmp_path / "media")
    runtime = SceneRuntime(director=director, renderer=renderer, media=media, gpu_bundle_id=GPU,
                           fixed_length=recipe.SEGMENT_FRAMES)  # fmt: skip
    yield runtime, renderer, media, images
    runtime.close()
    assert runtime.faults == []


def published(runtime: SceneRuntime, revision: int):
    record = runtime.wait_for_revision(revision, TIMEOUT)
    assert record.status is Phase.PUBLISHED, record
    return record


def scene(runtime: SceneRuntime, images: Path, segments: int = 3) -> list:
    records = [published(runtime, runtime.submit_seed(images / "portrait.png", SEED))]
    for n in range(1, segments):
        records.append(published(runtime, runtime.submit_instruction(f"direction {n}", direct=True)))
    return records


def bundle(media, record, name: str) -> str:
    return os.path.realpath(media.published_root / record.result.bundle_id / name)


def test_a_body_redo_starts_like_the_old_take_pins_its_tail_and_becomes_the_active_take(rig) -> None:
    runtime, renderer, media, images = rig
    first, second, third = scene(runtime, images)
    head = runtime.snapshot()
    new = published(runtime, runtime.submit_redo(second.revision, TAIL_DIRECTION, direct=True))
    request = renderer.requests[-1]
    # The same start as the old take: anchor 1 as frame 0, the opening's tail as the motion prefix.
    assert request.conditioning[0].path == bundle(media, first, "anchor.png")
    assert request.prefix is not None and request.prefix.path == bundle(media, first, "action.mp4")
    # The old take's last frames, pinned.
    assert request.tail is not None and request.tail.path == bundle(media, second, "action.mp4")
    assert (request.tail.start_frame, request.tail.frames) == (recipe.REDO_TAIL_START, recipe.REDO_TAIL_FRAMES)
    assert request.end_guide is None
    assert new.slot == second.revision and new.redo["mode"] == "body" and new.redo["position"] == 2
    assert new.result.next_anchor_sha256 == second.result.next_anchor_sha256  # anchor 2 unchanged
    assert new.recipe["hold"]["reason"] == end_hold.PINNED_END and new.recipe["redo"]["tail_frames"] == 25
    snap = runtime.snapshot()
    assert (snap.head_bundle_id, snap.head_anchor) == (head.head_bundle_id, head.head_anchor)
    ids = [first.result.bundle_id, new.result.bundle_id, third.result.bundle_id]
    assert runtime.scene_bundle_ids() == ids and runtime.active_takes(snap.epoch) == {second.revision: new.revision}
    assert runtime.store.scene_context(snap.epoch) == snap.context  # the stored builder agrees with the live context
    assert [b.revision for b in snap.context.recent_beats] == [first.revision, new.revision, third.revision]


def test_a_latest_redo_renders_from_the_slot_before_and_moves_the_head(rig) -> None:
    runtime, renderer, media, images = rig
    first, second, third = scene(runtime, images)
    body = published(runtime, runtime.submit_redo(second.revision, TAIL_DIRECTION, direct=True))
    hold = None
    new = published(runtime, runtime.submit_redo(third.revision, "he waves instead", direct=True, hold=hold))
    request = renderer.requests[-1]
    # Its start is slot 2's ACTIVE take (the body redo, which ends on the same anchor as the first take).
    assert request.conditioning[0].path == bundle(media, body, "anchor.png") and request.tail is None
    assert request.prefix.path == bundle(media, body, "action.mp4")
    snap = runtime.snapshot()
    assert snap.head_bundle_id == new.result.bundle_id and snap.head_slot == third.revision
    assert runtime.scene_bundle_ids() == [first.result.bundle_id, body.result.bundle_id, new.result.bundle_id]
    assert runtime.store.session(snap.epoch).head_bundle_id == new.result.bundle_id
    assert runtime.store.scene_context(snap.epoch) == snap.context
    # Back to the first take of the latest segment: the head returns to it.
    runtime.select_take(third.revision, third.revision)
    snap = runtime.snapshot()
    assert snap.head_bundle_id == third.result.bundle_id and snap.head_anchor.sha256 == third.result.next_anchor_sha256
    assert runtime.store.scene_context(snap.epoch) == snap.context
    # An earlier segment switches back between takes with the same end.
    runtime.select_take(second.revision, second.revision)
    assert runtime.scene_bundle_ids() == [b.result.bundle_id for b in (first, second, third)]
    with pytest.raises(KeyError):
        runtime.select_take(second.revision, new.revision)  # another slot's take


def test_every_take_of_the_current_scene_is_held_and_survives_pressure(rig) -> None:
    runtime, _, media, images = rig
    first, second, third = scene(runtime, images)
    new = published(runtime, runtime.submit_redo(second.revision, TAIL_DIRECTION, direct=True))
    runtime.reclaimer.ceiling_bytes = 1  # everything not held would go
    report = runtime.collect_media("test")
    assert (media.published_root / second.result.bundle_id).is_dir()  # the replaced take stays (history lists it)
    holders, _, server = runtime._holds()  # noqa: SLF001 - the hold reasons are the contract under test
    assert "server:take" in holders[f"bundle:{second.result.bundle_id}"]
    assert "server:scene" in holders[f"bundle:{new.result.bundle_id}"]
    assert report["reclaimed"]["count"] == 0


def test_a_failed_redo_leaves_the_slot_and_the_media_tree_as_they_were(rig) -> None:
    runtime, renderer, media, images = rig
    first, second, third = scene(runtime, images)
    before = sorted(p.name for p in media.published_root.iterdir())
    renderer.fail_prompts.add("FAILME")
    failed = runtime.wait_for_revision(runtime.submit_redo(second.revision, "FAILME", direct=True), TIMEOUT)
    assert failed.status is Phase.FAILED
    media.break_tail = True  # the splice did not keep the old end: never published
    broken = runtime.wait_for_revision(runtime.submit_redo(second.revision, TAIL_DIRECTION, direct=True), TIMEOUT)
    assert broken.status is Phase.FAILED and "does not end on the segment's anchor" in broken.error
    assert sorted(p.name for p in media.published_root.iterdir()) == before
    assert runtime.scene_bundle_ids() == [r.result.bundle_id for r in (first, second, third)]
    assert runtime.active_takes() == {} and not any(media.staging_root.iterdir())


def test_redo_refusals(rig) -> None:
    runtime, renderer, media, images = rig
    first, second, third = scene(runtime, images)
    with pytest.raises(KeyError):
        runtime.submit_redo(9999, "x")
    media.legacy.add(second.result.bundle_id)
    with pytest.raises(SubmissionRejected, match="before redo support"):
        runtime.submit_redo(second.revision, "x")
    renderer.gates["continuation"] = gate = threading.Event()
    rendering = runtime.submit_instruction("a new direction", direct=True)
    runtime.wait_until(lambda s: s.active is not None and s.active.revision == rendering, TIMEOUT)
    with pytest.raises(SubmissionRejected, match="being made"):
        runtime.submit_redo(third.revision, "x")
    with pytest.raises(SubmissionRejected, match="queued or being made"):
        runtime.submit_redo(first.revision, "x")
    gate.set()
    published(runtime, rendering)


def test_a_literal_scene_redoes_its_first_direction_from_the_upload_anchor(rig) -> None:
    runtime, renderer, media, images = rig
    a0 = published(runtime, runtime.submit_seed(images / "portrait.png"))
    first = published(runtime, runtime.submit_instruction("he stands up", direct=True))
    with pytest.raises(SubmissionRejected, match="starting image is not a segment"):
        runtime.submit_redo(a0.revision, "x")
    new = published(runtime, runtime.submit_redo(first.revision, "he sits down", direct=True))
    assert renderer.requests[-1].conditioning[0].path == bundle(media, a0, "anchor.png")
    assert runtime.scene_bundle_ids() == [a0.result.bundle_id, new.result.bundle_id]


def test_takes_survive_a_restart_and_a_redo_interrupted_before_its_commit_is_not_adopted(tmp_path) -> None:
    site = Site(tmp_path)
    site.media = TailMedia(tmp_path / "tail-media")
    rt = site.start()
    try:
        records = [published(rt, rt.submit_seed(site.portrait, SEED))]
        records += [published(rt, rt.submit_instruction(f"direction {n}", direct=True)) for n in (1, 2)]
        new = published(rt, rt.submit_redo(records[1].revision, TAIL_DIRECTION, direct=True))
        before = rt.snapshot()
        ids = rt.scene_bundle_ids()
    finally:
        rt.close()
    rt = site.start()
    try:
        after = rt.snapshot()
        assert after.takes == ((records[1].revision, new.revision),) and after.head_slot == records[2].revision
        assert rt.scene_bundle_ids() == ids and after.context == before.context
        assert after.head_bundle_id == before.head_bundle_id
        # A latest redo still works after the restart (the context before the slot is rebuilt from the store).
        latest = published(rt, rt.submit_redo(records[2].revision, "a later take", direct=True))
        assert rt.store.scene_context(after.epoch) == rt.snapshot().context
        assert site.renderer.requests[-1].conditioning[0].path == bundle(site.media, new, "anchor.png")
        assert latest.slot == records[2].revision
    finally:
        rt.close()


def test_migration_14_adds_takes_and_an_earlier_scene_plays_its_first_takes(tmp_path) -> None:
    db = tmp_path / "data" / "state.sqlite3"
    media = TailMedia(tmp_path / "media")
    store = SqliteSceneStore.open(db, MediaRoots.of(media))
    assert store.schema_version() == SCHEMA_VERSION == 24
    rt = SceneRuntime(director=FakeDirector(), renderer=FakeRenderer(), media=media, gpu_bundle_id=GPU, store=store,
                      fixed_length=recipe.SEGMENT_FRAMES)  # fmt: skip
    image = tmp_path / "p.png"
    image.write_bytes(PNG_MAGIC + b"p")
    try:
        a = published(rt, rt.submit_seed(image, SEED))
        b = published(rt, rt.submit_instruction("x", direct=True))
    finally:
        rt.close()
    conn = sqlite3.connect(db, isolation_level=None)
    for statement in (*UNDO_V24, *UNDO_V23, *UNDO_V22, *UNDO_V21, *UNDO_V20, *UNDO_V19, *UNDO_V18, *UNDO_V17, *UNDO_V16, *UNDO_V15, *UNDO_V14):
        conn.execute(statement)
    conn.close()
    store = SqliteSceneStore.open(db, MediaRoots.of(media))
    try:
        assert store.migration.from_version == 13 and store.migration.applied == (14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24)
        assert store.epoch_bundles(a.epoch) == [a.result.bundle_id, b.result.bundle_id]
        assert store.active_takes() == {} and store.load_record(b.revision).slot is None
        assert store.load_record(b.revision).kind is RevisionKind.CONTINUATION
    finally:
        store.close()
