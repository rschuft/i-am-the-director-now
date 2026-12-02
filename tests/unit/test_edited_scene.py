"""W83 outcome 1: the scene being edited is a stored fact, and a restart resumes it.

The step that changes which scene is edited (a scene start, a delete that ends the live scene; continuing a scene, see
``test_continue_scene.py``) says so (``Step.edited``) and the store writes it in that step's own transaction
(``preferences`` key ``edited_scene``; 0: none). A restart restores the stored scene by the one function that restores a
scene (``recovery.restored_scene``), with ITS OWN newest records. A value that names a scene that no longer exists, or
0, restores none; a database without the value keeps the rule before it (the latest scene, unless a delete ended the
live scene). The runtime is the real :class:`SceneRuntime` over the fake media, director and renderer of
``test_scene_runtime.py``; a database whose stored scene is not the latest is made by saving, by hand, the steps a
continue saves (its value, its queue) before the continue itself exists.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from i_am_the_director_now.application.runtime import ReferenceUpload, SceneRuntime
from i_am_the_director_now.domain.types import (
    EpochStatus,
    Phase,
    QueuedDirection,
    QueueState,
    RevisionResult,
    Step,
)
from i_am_the_director_now.persistence.store import MediaRoots, SqliteSceneStore

from .test_scene_runtime import GPU, LEGACY, TIMEOUT, Site, _published
from .test_start_again import _normalize_reference

SIZE = (1024, 576)
EDITED_SCENE_KEY = "edited_scene"  # persistence.store.EDITED_SCENE_KEY (the stored name is the contract)


def _site(tmp_path: Path) -> Site:
    site = Site(tmp_path)
    site.media.normalize_reference = _normalize_reference
    return site


def _start(site: Site, **kw) -> SceneRuntime:  # noqa: ANN003
    """A launch on the site's database and media (``kw``: the runtime's other arguments)."""
    from .test_scene_runtime import FakeDirector

    site.director = FakeDirector()
    store = SqliteSceneStore.open(site.db, MediaRoots.of(site.media))
    return SceneRuntime(director=site.director, renderer=site.renderer, media=site.media, gpu_bundle_id=GPU,
                        store=store, fixed_length=LEGACY, **kw)  # fmt: skip


def _stored(site: Site) -> object:
    """The stored value, read with a store of its own (None: no value)."""
    store = SqliteSceneStore.open(site.db, MediaRoots.of(site.media))
    try:
        row = store._query("SELECT value FROM preferences WHERE key = ?", (EDITED_SCENE_KEY,))  # noqa: SLF001
        return None if not row else json.loads(row[0]["value"])
    finally:
        store.close()


def _save(site: Site, step: Step) -> None:
    store = SqliteSceneStore.open(site.db, MediaRoots.of(site.media))
    try:
        store.save_step(step)
    finally:
        store.close()


def _two_scenes(site: Site) -> dict:
    """Scene 1 (a reference, its own size, two segments, a second take of its latest), then scene 2 (the latest)."""
    rt = _start(site)
    try:
        a0 = _published(rt, rt.submit_seed(site.image, size=SIZE,
                                           references=[ReferenceUpload(site.portrait, "Anna", "subject")]))  # fmt: skip
        first = _published(rt, rt.submit_instruction("she sets the table", direct=True))
        second = _published(rt, rt.submit_instruction("she pours the wine", direct=True))
        take = _published(rt, rt.submit_redo(second.revision, "she pours the water", direct=True))
        one = rt.snapshot()
        b0 = _published(rt, rt.submit_seed(site.portrait))
        two = rt.snapshot()
    finally:
        rt.close()
    return {"a0": a0, "first": first, "second": second, "take": take, "one": one, "b0": b0, "two": two}


def test_scene_start_and_a_delete_of_the_live_scene_store_which_scene_is_edited_in_their_own_step(tmp_path) -> None:
    site = _site(tmp_path)
    rt = _start(site)
    saved: list[Step] = []
    real = rt.store.save_step

    def save(step, **kw):  # noqa: ANN001, ANN003, ANN202
        saved.append(step)
        return real(step, **kw)

    rt.store.save_step = save
    try:
        _published(rt, rt.submit_seed(site.image))
        start = next(s for s in saved if s.epoch_start is not None)
        assert start.edited == 1 and start.epoch_start.epoch == 1  # the start's own step says it
        assert [s.edited for s in saved if s.edited is not None] == [1]  # and no other step changes it
        _published(rt, rt.submit_seed(site.portrait))
        assert [s.edited for s in saved if s.edited is not None] == [1, 2]
        rt.delete("scene", epoch=1)  # an earlier scene: the edited one stays
        assert [s.edited for s in saved if s.edited is not None] == [1, 2]
        rt.delete("scene", epoch=2)  # the live one: none is edited
        ended = next(s for s in saved if s.deletion is not None and s.deletion.ends_live)
        assert ended.edited == 0 and [s.edited for s in saved if s.edited is not None] == [1, 2, 0]
    finally:
        rt.close()
    assert _stored(site) == 0
    rt = _start(site)
    try:
        assert rt.snapshot().epoch == 0
    finally:
        rt.close()


def test_the_value_is_written_in_the_steps_transaction_and_a_failed_save_leaves_the_old_one(tmp_path) -> None:
    site = _site(tmp_path)
    rt = _start(site)
    try:
        _published(rt, rt.submit_seed(site.image))
    finally:
        rt.close()
    store = SqliteSceneStore.open(site.db, MediaRoots.of(site.media))
    try:
        record = store.load_record(1)
        real = store._upsert_record  # noqa: SLF001 - a write after the value's, in the same transaction

        def failing(*args, **kw):  # noqa: ANN002, ANN003, ANN202
            raise OSError(28, "No space left on device")

        store._upsert_record = failing  # noqa: SLF001
        with pytest.raises(OSError):
            store.save_step(Step((), (), (record,), edited=7))
        store._upsert_record = real  # noqa: SLF001
        assert store.load_preferences()[EDITED_SCENE_KEY] == 1 and store.live_epoch() == 1
        store.save_step(Step((), (), (), edited=0))  # a step that changes only the edited scene is saved too
        assert store.load_preferences()[EDITED_SCENE_KEY] == 0 and store.live_epoch() is None
    finally:
        store.close()


def test_a_restart_resumes_the_stored_scene_with_its_own_state_not_the_latest(tmp_path) -> None:
    site = _site(tmp_path)
    made = _two_scenes(site)
    one, second, take = made["one"], made["second"], made["take"]
    # What continuing scene 1 saves (outcome 3): which scene is edited. Then, as directions given to it would: a render
    # cut off by the stop and a direction waiting behind it (its queue).
    store = SqliteSceneStore.open(site.db, MediaRoots.of(site.media))
    try:
        top = store.load_state().max_revision
        refs = store.references(1)
        cut = dataclasses.replace(second, revision=top + 1, slot=None, redo=None, status=Phase.RENDERING,
                                  instruction="she lights a candle", job_id=f"e0001-r{top + 1:06d}-action",
                                  result=RevisionResult(), queue=None)  # fmt: skip
        waiting = dataclasses.replace(cut, revision=top + 2, status=Phase.DIRECTED, instruction="she sits down",
                                      job_id=None)  # fmt: skip
        store.save_step(Step((), (), (cut, waiting), queue=(QueueState(1, (QueuedDirection(top + 2, refs),)),),
                             reference_sets=((top + 1, refs), (top + 2, refs)), edited=1))  # fmt: skip
    finally:
        store.close()

    rt = _start(site)
    try:
        snap = rt.snapshot()
        assert (snap.epoch, snap.epoch_status, snap.head_bundle_id) == (1, EpochStatus.READY, one.head_bundle_id)
        assert snap.head_revision == take.revision and snap.head_slot == second.revision
        assert snap.takes == ((second.revision, take.revision),)
        assert snap.context == rt.store.scene_context(1) == one.context
        assert snap.reference_anchor == one.reference_anchor and snap.profile.width, snap.profile.height == SIZE
        assert [(r.ref_id, r.sha256, r.status) for r in snap.references] == \
            [(r.ref_id, r.sha256, r.status) for r in one.references]  # fmt: skip
        assert {r.epoch for r in snap.records} == {1}  # its own records, never scene 2's
        assert {r.revision for r in snap.records} == {r.revision for r in rt.store.records(epoch=1)}
        # Its queue and its cut-off render come back with it.
        assert rt.recovery.waiting == (top + 2,) and rt.recovery.reruns == (top + 1,)
        assert snap.record(top + 1).status is Phase.FAILED and snap.record(top + 2).status is Phase.DIRECTED
        rt.resume_queue()
        rerun = _published(rt, top + 3)
        assert rerun.instruction == "she lights a candle" and rerun.boundary_anchor_sha256 == one.head_anchor.sha256
        assert _published(rt, top + 2).boundary_anchor_sha256 == rerun.result.next_anchor_sha256
        assert rt.store.session(2).head_bundle_id == made["two"].head_bundle_id  # scene 2 as it was
    finally:
        rt.close()
    assert rt.faults == []


def test_the_startup_reclaimer_holds_the_stored_scene_and_keeps_the_latest(tmp_path) -> None:
    """W85 (ADR 0011): the stored scene is held; the scene after it is not, and stays all the same."""
    site = _site(tmp_path)
    made = _two_scenes(site)
    _save(site, Step((), (), (), edited=1))
    rt = _start(site)
    try:
        bundles = [r.result.bundle_id for r in rt.store.records(epoch=1) if r.result.bundle_id]
        assert len(bundles) == 4 and all((site.media.published_root / b).is_dir() for b in bundles)
        assert Path(rt.store.session(1).upload.path).is_file()
        held = {asset for asset, holders in rt.collect_media("check")["protected"].items()}
        assert {f"bundle:{b}" for b in bundles} <= held and f"bundle:{made['b0'].result.bundle_id}" not in held
        assert (site.media.published_root / made["b0"].result.bundle_id).is_dir()
        assert rt.snapshot().epoch == 1
    finally:
        rt.close()


@pytest.mark.parametrize("value", [0, 99, "deleted"])
def test_a_value_naming_no_scene_or_a_deleted_one_restores_none(tmp_path, value) -> None:
    site = _site(tmp_path)
    _two_scenes(site)
    if value == "deleted":  # scene 1 is the stored one, then it is deleted (as Delete scene on the timeline would)
        _save(site, Step((), (), (), edited=1))
        rt = _start(site)
        try:
            rt.delete("scene", epoch=1)
        finally:
            rt.close()
        assert _stored(site) == 0  # deleting the live scene ends it
        _save(site, Step((), (), (), edited=1))  # a value naming a scene that no longer exists
    else:
        _save(site, Step((), (), (), edited=value))
    rt = _start(site)
    try:
        snap = rt.snapshot()
        assert (snap.epoch, snap.epoch_status, snap.head_bundle_id) == (0, EpochStatus.NONE, None)
        assert rt.recovery.epoch is None and rt.store.live_epoch() is None
    finally:
        rt.close()


def test_without_a_stored_value_the_rule_before_holds(tmp_path) -> None:
    site = _site(tmp_path)
    made = _two_scenes(site)

    def forget() -> None:
        store = SqliteSceneStore.open(site.db, MediaRoots.of(site.media))
        try:
            with store._transaction() as db:  # noqa: SLF001 - a database of a build before W83
                db.execute("DELETE FROM preferences WHERE key = ?", (EDITED_SCENE_KEY,))
        finally:
            store.close()

    forget()
    rt = _start(site)
    try:
        assert rt.snapshot().epoch == 2 and rt.snapshot().head_bundle_id == made["two"].head_bundle_id  # the latest
    finally:
        rt.close()
    forget()
    rt = _start(site)
    try:
        rt.delete("scene", epoch=2)  # it ends the live scene: its step stores 0
    finally:
        rt.close()
    assert _stored(site) == 0
    forget()  # and without the value, the delete's own record still says that it ended the live scene
    rt = _start(site)
    try:
        assert rt.snapshot().epoch == 0 and rt.store.session(1) is not None
    finally:
        rt.close()
