"""W46b (F4, F8): the media reclaimer plans inside the runtime's lock and removes after it; its journal stays bounded.

A run is planned (holds, reconciliation, choice, every chosen entry marked ``retiring`` and hidden) inside the critical
section and carried out on ``scene-gc`` with the lock released. These tests show the three cases the split must get
right: a crash between the mark and the removal converges on the next run; a lease asked for after the plan does not
hold what the plan marked (a holder from before the plan keeps its media); and a reader's ``snapshot()`` does not wait
for the removals. Then F8: ``deleted`` rows the id floors cover are purged, one run reads the journal once, and the
state view's take lists read only their columns. Synthetic media and fake ports only.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest

import i_am_the_director_now.domain.takes as takes
from i_am_the_director_now.domain.types import Phase
from i_am_the_director_now.media.gc import USER_DELETED_NOTE, Holds, MediaReclaimer

from .test_api import BASE, SEED as API_SEED, _seed
from .test_delete import TailSite, scene
from .test_media_gc import Tree, _job, _sized
from .test_scene_runtime import TIMEOUT


@pytest.fixture
def tree(tmp_path):
    t = Tree(tmp_path)
    yield t
    t.store.close()


# --- the plan, the mark and a crash before the removal ------------------------------------------------------------


def test_the_plan_marks_and_hides_what_it_chose_and_removes_nothing(tree) -> None:
    old, head = _job(1), _job(2)
    tree.bundle(old, 300, row="orphan")  # an orphan: no scene refers to it
    tree.bundle(head, 300)
    gc = MediaReclaimer(tree.media, tree.store)
    holds = Holds({f"bundle:{head}": ["server:head"]})

    plan = gc.plan(holds, trigger="publish")
    assert plan.assets == {f"bundle:{old}"}
    assert tree.states() == {f"bundle:{old}": "retiring", f"bundle:{head}": "published"}  # journaled first
    assert old in gc.hidden and head not in gc.hidden  # never served again from the mark on
    assert (tree.media / "published" / old / "action.mp4").is_file()  # nothing renamed or deleted yet

    report = gc.act(plan)
    assert report["reclaimed"]["first"] == [f"bundle:{old}"] and report["act_ms"] >= 0
    assert not (tree.media / "published" / old).exists() and (tree.media / "published" / head).is_dir()
    assert tree.states()[f"bundle:{old}"] == "deleted" and not any((tree.media / "trash").iterdir())


def test_a_crash_between_the_mark_and_the_removal_converges_on_the_next_run(tree) -> None:
    old, head = _job(1), _job(2)
    tree.bundle(old, 300, row="orphan")  # an orphan: no scene refers to it
    tree.bundle(head, 300)
    holds = Holds({f"bundle:{head}": ["server:head"]})
    gc = MediaReclaimer(tree.media, tree.store)
    gc.plan(holds, trigger="publish")  # marked ... and the app stops before the removal
    assert tree.states()[f"bundle:{old}"] == "retiring" and (tree.media / "published" / old).is_dir()

    after = MediaReclaimer(tree.media, tree.store)  # the next launch
    report = after.run(holds, trigger="startup", startup=True)
    assert report["reclaimed"]["first"] == [f"bundle:{old}"]
    assert not (tree.media / "published" / old).exists() and (tree.media / "published" / head).is_dir()
    assert tree.states()[f"bundle:{old}"] == "deleted"


def test_a_crash_inside_the_removal_converges_on_the_next_run(tree) -> None:
    old, head = _job(1), _job(2)
    tree.bundle(old, 300, row="orphan")  # an orphan: no scene refers to it
    tree.bundle(head, 300)
    holds = Holds({f"bundle:{head}": ["server:head"]})
    gc = MediaReclaimer(tree.media, tree.store)
    plan = gc.plan(holds, trigger="publish")

    def stop(top: Path) -> list[str]:
        raise RuntimeError("the app stopped")  # after the rename into trash/, before its deletion and journal

    gc._delete_tree = stop  # noqa: SLF001
    with pytest.raises(RuntimeError, match="stopped"):
        gc.act(plan)
    assert not (tree.media / "published" / old).exists()  # the media id stopped resolving with the rename
    assert len(list((tree.media / "trash").iterdir())) == 1 and tree.states()[f"bundle:{old}"] == "retiring"

    report = MediaReclaimer(tree.media, tree.store).run(holds, trigger="startup", startup=True)
    assert not any((tree.media / "trash").iterdir()) and tree.states()[f"bundle:{old}"] == "deleted"
    assert report["reclaimed"]["count"] == 1  # the trash entry


# --- the runtime: the removals after the lock; leases asked meanwhile; readers -------------------------------------


@pytest.fixture
def site(tmp_path):
    return TailSite(tmp_path)


class Gate:
    """Holds the reclaimer's first removal until :attr:`go` is set (a slow filesystem operation)."""

    def __init__(self, reclaimer) -> None:
        self.entered, self.go = threading.Event(), threading.Event()
        self.seen: list[Path] = []
        real = reclaimer.remove

        def remove(entry_path, area, *, label):
            self.seen.append(Path(entry_path))
            self.entered.set()
            assert self.go.wait(TIMEOUT)
            return real(entry_path, area, label=label)

        reclaimer.remove = remove


def test_a_lease_asked_after_the_plan_does_not_hold_what_it_marked_and_readers_never_wait(site) -> None:
    rt = site.start()
    try:
        first, second, third = scene(rt, site.portrait)
        b2, b3 = second.result.bundle_id, third.result.bundle_id
        rt.playback_heartbeat("early-tab", [f"{b2}/action.mp4"], 30.0)  # a page plays b2 before the delete
        rt.wait_reclaimed()
        gate = Gate(rt.reclaimer)
        done: list[dict] = []
        deleter = threading.Thread(target=lambda: done.append(rt.delete("segment", epoch=first.epoch,
                                                                        slot=second.revision)))  # fmt: skip
        deleter.start()
        assert gate.entered.wait(TIMEOUT)  # planned and marked; its removal (of b3) is under way, the lock released

        # A reader does not wait for the removal: snapshot() and the scene's state answer at once.
        times = []
        for _ in range(50):
            started = time.perf_counter()
            snap = rt.snapshot()
            times.append(time.perf_counter() - started)
        assert snap.head_bundle_id == first.result.bundle_id and max(times) < 0.5, max(times)
        print(f"\nsnapshot() during a blocked removal: max {max(times) * 1000:.2f} ms over {len(times)} reads")

        # A lease asked now for what the plan marked is not taken (the media is hidden: never served again) ...
        assert rt.media_hidden(b3)
        late = rt.playback_heartbeat("late-tab", [f"{b3}/action.mp4"], 30.0)
        assert late == [] and "bundle:" + b3 not in rt.leases.leased_assets()
        # ... while the page that held b2 before the plan renews it and keeps it (it was never in the plan).
        early = rt.playback_heartbeat("early-tab", [f"{b2}/action.mp4"], 30.0)
        assert [lease.media_id for lease in early] == [f"{b2}/action.mp4"]

        gate.go.set()
        deleter.join(TIMEOUT)
        report = done[0]
        assert [p.name for p in gate.seen] == [b3]  # the plan never chose the leased b2
        assert report["deferred"]["files"] == 1 and report["freed"]["files"] >= 1
        published = site.media.published_root
        assert not (published / b3).exists() and (published / b2).is_dir()  # removed; kept by its lease
        states = {r["id"]: r for r in rt.store.assets()}
        assert states[f"bundle:{b3}"]["state"] == "deleted"
        assert states[f"bundle:{b2}"]["state"] == "retiring" and states[f"bundle:{b2}"]["note"].startswith(
            USER_DELETED_NOTE)  # fmt: skip
        rt.playback_release("early-tab")  # its lease ends: it goes (the release waits for the run)
        assert not (published / b2).exists()
    finally:
        rt.close()
    assert rt.faults == []


def test_a_run_due_while_one_is_removing_is_planned_when_that_one_ends(site) -> None:
    rt = site.start()
    try:
        old = scene(rt, site.portrait, 2)
        scene(rt, site.image, 1, seed=None)
        rt.wait_reclaimed()
        gate = Gate(rt.reclaimer)
        deleter = threading.Thread(target=lambda: rt.delete("scene", epoch=old[0].epoch))
        deleter.start()
        assert gate.entered.wait(TIMEOUT)
        with rt._lock:  # noqa: SLF001 - one run is outstanding: the next one waits for it
            assert rt._reclaim is not None  # noqa: SLF001
            rt._collect("test")  # noqa: SLF001
            assert rt._reclaim_due == "test"  # noqa: SLF001
        gate.go.set()
        deleter.join(TIMEOUT)
        assert rt.wait_reclaimed() and rt.gc_last["trigger"] == "test"
        assert not any((site.media.published_root / r.result.bundle_id).exists() for r in old)
    finally:
        rt.close()
    assert rt.faults == []


# --- F8: a bounded journal, one read per run --------------------------------------------------------------------


def test_deleted_rows_whose_entry_is_gone_and_ids_are_under_the_floors_are_purged(tree) -> None:
    gone, later, back = _job(1), _job(9, epoch=3), _job(2)
    for name in (gone, later, back):
        tree.store.update_assets([{"id": f"bundle:{name}", "kind": "bundle", "path": f"published/{name}",
                                   "state": "deleted"}])  # fmt: skip
    tree.store.update_assets([{"id": "upload:upload_00000000000000aa", "kind": "upload",
                               "path": "uploads/upload_00000000000000aa.png", "state": "deleted"}])  # fmt: skip
    tree.bundle(back, row=None)  # a deleted row whose entry is on disk again: removed (retried), never purged
    gc = MediaReclaimer(tree.media, tree.store)
    reads = []
    real = tree.store.assets
    tree.store.assets = lambda *a, **k: reads.append(a) or real(*a, **k)

    report = gc.run(Holds(), trigger="timer", floors=(2, 5))  # epochs <= 2 and revisions <= 5 are kept elsewhere
    assert reads == [()]  # F8: the journal is read once per run
    assert report["journal"]["purged"] == 2
    states = tree.states()
    assert f"bundle:{gone}" not in states and "upload:upload_00000000000000aa" not in states
    assert states[f"bundle:{later}"] == "deleted"  # above the floors: it is a floor itself
    assert states[f"bundle:{back}"] == "deleted" and not (tree.media / "published" / back).exists()
    assert {gone, later, back} <= gc.hidden  # still never served in this process

    report = gc.run(Holds(), trigger="timer")  # without floors nothing is purged
    assert report["journal"]["purged"] == 0 and f"bundle:{back}" in tree.states()


def test_purged_rows_never_let_an_epoch_or_revision_be_used_again(site) -> None:
    rt = site.start()
    try:
        old = scene(rt, site.portrait, 2)
        scene(rt, site.image, 1, seed=None)
        rt.delete("scene", epoch=old[0].epoch)
        rt.collect_media("timer")  # the run after the removal purges their rows
        ids = {r["id"] for r in rt.store.assets()}
        assert not {f"bundle:{r.result.bundle_id}" for r in old} & ids
        top = max(r.revision for r in rt.snapshot().records)
    finally:
        rt.close()
    rt = site.start()
    try:
        record = rt.wait_for_revision(rt.submit_seed(site.image), TIMEOUT)
        assert record.epoch == 3 and record.revision > top  # the floors outlive the rows
    finally:
        rt.close()


def test_the_state_view_lists_takes_from_their_columns_not_whole_records(tmp_path) -> None:
    from fastapi.testclient import TestClient

    from .test_api import Rig

    rig = Rig(tmp_path)
    with TestClient(rig.app(web_dist=rig.settings.repo_root / "no-dist"), base_url=BASE) as client:
        assert client.get("/").status_code == 200
        rig.wait_published(_seed(client, prompt=API_SEED).json()["revision"])
        for text in ("set the table", "pour the wine"):
            revision = client.post("/api/scene", json={"instruction": text}).json()["revision"]
            assert rig.wait_published(revision).status is Phase.PUBLISHED
        rt = rig.runtime
        snap = rt.snapshot()
        expected = takes.slot_views(takes.take_rows(rt.scene_records(snap.epoch)), rt.active_takes(snap.epoch),
                                    snap.head_slot, live=True)  # fmt: skip
        assert takes.take_rows(rt.scene_records(snap.epoch)) == rt.scene_takes(snap.epoch)

        def no_records(*args, **kwargs):
            raise AssertionError("GET /api/state read whole records")

        rt.store.records = no_records
        state = client.get("/api/state").json()
        assert state["takes"] == expected and len(state["takes"]) == 3
        assert [t["takes"][0]["instruction"] for t in state["takes"][1:]] == ["set the table", "pour the wine"]
