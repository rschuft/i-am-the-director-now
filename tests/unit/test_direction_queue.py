"""Post-S13 W2, the Owner's decision "Several entered directions should queue": first in, first out, the cap, Remove,
clearing (a new scene, Stop, deleting the scene; post-S13 W3: never playback), a redo while directions wait, the
scene description and the cast in queue order, a failed render holding the queue, a restart restoring it, and the
additive migration 21.

Pure coordinator tests drive :class:`Sim` (test_coordinator); runtime tests use the fake services of
test_scene_runtime (waits on the runtime's own state-change signal, no sleeps).
"""

from __future__ import annotations

import os
import sqlite3
import threading

import pytest

import i_am_the_director_now.domain.references as refs
from i_am_the_director_now.domain.coordinator import (
    MAX_WAITING_DIRECTIONS,
    QUEUE_FULL,
    Coordinator,
    CoordinatorConfig,
    SubmissionRejected,
)
from i_am_the_director_now.domain.types import (
    Deletion,
    DirectionFailed,
    EpochStatus,
    HistoryDeleted,
    InstructionSubmitted,
    JobFailed,
    Phase,
    QueueCleared,
    QueuedDirectionRemoved,
    RedoMode,
    ReferenceImage,
    ReferencesChanged,
    RenderAction,
    RenderProfile,
    StartContinuationDirection,
    StartOpeningDirection,
)
from i_am_the_director_now.persistence.migrations import SCHEMA_VERSION
from i_am_the_director_now.persistence.recovery import INTERRUPTED_ERROR
from i_am_the_director_now.persistence.store import MediaRoots, SqliteSceneStore

from .schema_undo import UNDO_V26, UNDO_V25, UNDO_V24, UNDO_V23, UNDO_V22, UNDO_V21
from .test_cast_loras import ANNA, CAST_BUNDLES, GPU_A, GPU_W, WREN
from .test_coordinator import DIRECTOR, GPU, PROMPT_1, UPLOAD_A, Sim, literal_ready
from .test_length_parts import BEATS, TEXT, PartSim
from .test_redo_coordinator import published_scene, redo, spec
from .test_scene_runtime import (
    COAT,
    NEW_LOOK,
    PNG_MAGIC,
    SITS,
    TIMEOUT,
    ChangingDirector,
    Site,
    _continuations,
    _published,
    _sha,
    _status,
    _stop_mid_job,
)


def ready_sim() -> Sim:
    sim = Sim()
    literal_ready(sim)
    return sim


def line(sim: Sim) -> tuple[int, ...]:
    snap = sim.c.snapshot()
    return tuple(r for r in (snap.pending_revision, *snap.queued_revisions) if r is not None)


def run_next(sim: Sim) -> int:
    """Direct (when the director is on) and render the next direction (the one rendering, else the first waiting
    one); return its revision."""
    snap = sim.c.snapshot()
    target = snap.active.revision if snap.active is not None else snap.pending_revision
    if snap.record(target).status in (Phase.QUEUED, Phase.DIRECTING):
        sim.direct(sim.last(StartContinuationDirection))
    render = [e for e in sim.effects if isinstance(e, RenderAction) and e.job.revision == target][-1]
    sim.complete_action(render)
    return target


def queue_events(sim: Sim, change: str) -> list:
    return [e for e in sim.events if e.kind == "queue.changed" and e.data.get("change") == change]


# --- first in, first out -------------------------------------------------------------------------------------


def test_four_quick_directions_render_in_the_order_typed_each_as_its_own_segment() -> None:
    sim = ready_sim()
    typed = ["set the table", "pour the wine", "light the candles", "sit down"]
    revisions = [sim.send(InstructionSubmitted(t, sim.tick(), direct=(i == 2))).revision for i, t in enumerate(typed)]
    assert line(sim) == tuple(revisions)  # none replaced
    places = [e.data["place"] for e in sim.events if e.kind == "revision.phase" and e.data.get("phase") == "queued"
              and e.revision in revisions]  # fmt: skip
    assert places == [1, 2, 3, 4]
    rendered = [run_next(sim) for _ in typed]
    assert rendered == revisions
    snap = sim.c.snapshot()
    assert [snap.record(r).status for r in revisions] == [Phase.PUBLISHED] * 4
    # Each continues the previous one's actual render, and the director-off one renders its words as typed.
    for before, after in zip(revisions, revisions[1:]):
        assert snap.record(after).boundary_anchor_sha256 == snap.record(before).result.next_anchor_sha256
    assert snap.record(revisions[2]).resolved_prompt == "light the candles"
    assert [b.revision for b in snap.context.recent_beats] == revisions
    assert line(sim) == ()


def test_director_off_directions_queue_the_same_way() -> None:
    sim = ready_sim()
    revisions = [sim.send(InstructionSubmitted(f"typed {n}", sim.tick(), direct=True)).revision for n in range(3)]
    snap = sim.c.snapshot()
    # Each is its own prompt at once, but waits its turn: one render at a time, in order.
    assert [snap.record(r).status for r in revisions] == [Phase.RENDERING, Phase.DIRECTED, Phase.DIRECTED]
    assert line(sim) == tuple(revisions[1:])
    for revision in revisions:
        render = sim.last(RenderAction)
        assert render.job.revision == revision and render.job.prompt == f"typed {revision - revisions[0]}"
        sim.complete_action(render)
    assert all(sim.c.snapshot().record(r).status is Phase.PUBLISHED for r in revisions)


# --- the cap -----------------------------------------------------------------------------------------------------


def test_at_most_eight_directions_wait_and_a_ninth_is_refused_with_nothing_changed() -> None:
    sim = ready_sim()
    first = sim.send(InstructionSubmitted("rendering now", sim.tick(), direct=True)).revision
    assert sim.c.snapshot().active.revision == first  # not waiting: it is being made
    waiting = [sim.send(InstructionSubmitted(f"later {n}", sim.tick(), direct=True)).revision
               for n in range(MAX_WAITING_DIRECTIONS)]  # fmt: skip
    assert len(line(sim)) == MAX_WAITING_DIRECTIONS == 8
    before = (sim.c.snapshot(), len(sim.events))
    with pytest.raises(SubmissionRejected) as refused:
        sim.send(InstructionSubmitted("one too many", sim.tick(), direct=True))
    assert str(refused.value) == QUEUE_FULL and "Your words stay in the box" in QUEUE_FULL
    assert sim.c.snapshot() == before[0] and len(sim.events) == before[1]
    # When the next one starts rendering, one more fits.
    sim.complete_action(sim.last(RenderAction))
    assert sim.c.snapshot().active.revision == waiting[0]
    assert sim.send(InstructionSubmitted("now it fits", sim.tick(), direct=True)).revision == waiting[-1] + 1


def test_a_split_directions_parts_count_once() -> None:
    sim = PartSim()
    literal_ready(sim)
    first = sim.say(TEXT).revision
    sim.split(BEATS)  # three parts: one direction waiting
    for n in range(MAX_WAITING_DIRECTIONS - 1):
        sim.say(f"later {n}", split=False, direct=True)
    assert len(line(sim)) == 3 + MAX_WAITING_DIRECTIONS - 1
    with pytest.raises(SubmissionRejected, match="The queue is full"):
        sim.say("one too many", split=False)
    assert sim.record(first).part["count"] == 3


# --- Remove ------------------------------------------------------------------------------------------------------


def test_remove_takes_a_waiting_direction_out_and_marks_it_removed_by_you() -> None:
    sim = ready_sim()
    a = sim.instruct("set the table").revision  # being directed
    b = sim.instruct("pour the wine").revision
    c = sim.instruct("light the candles").revision
    directing_a = sim.last(StartContinuationDirection)
    step = sim.send(QueuedDirectionRemoved(b, sim.tick()))
    snap = sim.c.snapshot()
    record = snap.record(b)
    assert record.status is Phase.REMOVED and record.queue == {"removed": "you"}
    assert step.records and any(r.revision == b and r.status is Phase.REMOVED for r in step.records)  # persisted
    assert line(sim) == (a, c)
    (event,) = queue_events(sim, "removed")
    assert event.data["revisions"] == [b] and event.data["waiting"] == 2
    # The first one, while the director works on it: its result is discarded, the next one is directed.
    sim.send(QueuedDirectionRemoved(a, sim.tick()))
    step = sim.direct(directing_a)
    assert [e.revision for e in step.events if e.kind == "revision.proposal_discarded"] == [a]
    (direct_c,) = [e for e in step.effects if isinstance(e, StartContinuationDirection)]
    assert direct_c.revision == c
    assert run_next(sim) == c
    assert [sim.c.snapshot().record(r).status for r in (a, b, c)] == [Phase.REMOVED, Phase.REMOVED, Phase.PUBLISHED]


def test_remove_refuses_the_render_in_progress_and_anything_not_waiting() -> None:
    sim = ready_sim()
    rendering = sim.send(InstructionSubmitted("rendering", sim.tick(), direct=True)).revision
    with pytest.raises(SubmissionRejected, match="never interrupted"):
        sim.send(QueuedDirectionRemoved(rendering, sim.tick()))
    with pytest.raises(SubmissionRejected, match="not waiting"):
        sim.send(QueuedDirectionRemoved(1, sim.tick()))  # the published starting image
    assert sim.c.snapshot().record(rendering).status is Phase.RENDERING


def test_removing_a_part_removes_the_parts_after_it() -> None:
    sim = PartSim()
    literal_ready(sim)
    first = sim.say(TEXT).revision
    sim.split(BEATS)
    later = sim.say("he laughs", split=False).revision
    sim.send(QueuedDirectionRemoved(first + 1, sim.tick()))
    assert [sim.record(r).status for r in (first + 1, first + 2)] == [Phase.REMOVED, Phase.REMOVED]
    assert line(sim) == (first, later)


# --- clearing ----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("reason", ["stop"])
def test_stop_clears_the_queue_but_never_the_render(reason) -> None:
    sim = ready_sim()
    rendering = sim.send(InstructionSubmitted("rendering", sim.tick(), direct=True)).revision
    waiting = [sim.instruct(f"later {n}").revision for n in range(3)]
    sim.send(QueueCleared(reason, sim.tick()))
    snap = sim.c.snapshot()
    assert line(sim) == () and snap.active.revision == rendering
    for revision in waiting:
        assert snap.record(revision).status is Phase.SUPERSEDED and snap.record(revision).queue == {"cleared": reason}
    (event,) = queue_events(sim, "cleared")
    assert (event.data["count"], event.data["reason"], event.data["revisions"]) == (3, reason, waiting)
    assert snap.queue_cleared["count"] == 3 and snap.queue_cleared["seq"] == event.seq
    sim.complete_action(sim.last(RenderAction))  # the segment being made still publishes
    assert sim.c.snapshot().record(rendering).status is Phase.PUBLISHED
    assert not any(isinstance(e, StartContinuationDirection) and e.revision in waiting for e in sim.effects)


def test_a_clear_with_an_unknown_reason_is_refused_and_an_empty_queue_reports_nothing() -> None:
    sim = ready_sim()
    with pytest.raises(SubmissionRejected, match="unknown reason"):
        sim.send(QueueCleared("whatever", sim.tick()))
    # Post-S13 W3 (fix-forward of W2): playback never clears the queue: play-from and switching scenes are no reasons.
    for playback in ("play_from", "switch_scene"):
        with pytest.raises(SubmissionRejected, match="unknown reason"):
            sim.send(QueueCleared(playback, sim.tick()))
    sim.send(QueueCleared("stop", sim.tick()))
    assert queue_events(sim, "cleared") == [] and sim.c.snapshot().queue_cleared is None


def test_a_new_scene_clears_the_queue_and_says_how_many() -> None:
    sim = ready_sim()
    sim.send(InstructionSubmitted("rendering", sim.tick(), direct=True))
    waiting = [sim.instruct(f"later {n}").revision for n in range(2)]
    sim.seed(UPLOAD_A)
    snap = sim.c.snapshot()
    assert snap.epoch == 2 and line(sim) == ()
    assert [snap.record(r).queue for r in waiting] == [{"cleared": "new_scene"}] * 2
    (event,) = queue_events(sim, "cleared")
    assert (event.data["count"], event.data["reason"]) == (2, "new_scene")


def test_deleting_the_live_scene_clears_its_queue_but_waits_for_a_render() -> None:
    sim = ready_sim()
    rendering = sim.send(InstructionSubmitted("rendering", sim.tick(), direct=True)).revision
    waiting = sim.instruct("later").revision
    epoch = sim.c.snapshot().epoch
    revisions = tuple(sorted(sim.c.snapshot().record(r).revision for r in (1, rendering, waiting)))
    deletion = Deletion("scene", epoch, epochs=(epoch,), revisions=revisions)
    with pytest.raises(SubmissionRejected, match="being made"):
        sim.send(HistoryDeleted(deletion))
    assert line(sim) == (waiting,)  # nothing changed
    sim.complete_action(sim.last(RenderAction))  # the waiting one is being directed now: it does not block
    step = sim.send(HistoryDeleted(deletion))  # only the waiting direction is left: it goes with the scene
    assert step.deletion.ends_live and sim.c.snapshot().epoch_status is EpochStatus.NONE
    (event,) = queue_events(sim, "cleared")
    assert (event.data["count"], event.data["reason"]) == (1, "delete")
    assert not any(r.revision == waiting for r in step.records)  # its row goes with the scene, never re-written


# --- a redo while directions wait --------------------------------------------------------------------------------


def test_a_latest_redo_runs_before_the_waiting_directions() -> None:
    sim, revs = published_scene(2)
    a = sim.instruct("then sit down").revision  # directing
    b = sim.instruct("then stand up").revision
    r = redo(sim, spec(sim, revs, 1, RedoMode.LATEST), direct=True).revision
    snap = sim.c.snapshot()
    assert snap.active.revision == r and line(sim) == (a, b)  # nothing waiting was replaced
    sim.complete_action(sim.last(RenderAction))
    redone = sim.c.snapshot().record(r).result.next_anchor_sha256
    assert sim.c.snapshot().head_revision == r
    # The waiting directions continue from the new take, in order.
    stale = [e for e in sim.effects if isinstance(e, StartContinuationDirection) and e.revision == a][0]
    sim.direct(stale)  # the proposal computed on the old take is discarded and re-asked
    direct = sim.last(StartContinuationDirection)
    assert direct.revision == a and direct.anchor.sha256 == redone
    assert run_next(sim) == a and run_next(sim) == b


# --- the scene description and the cast in queue order --------------------------------------------------------------


def test_typed_appearance_changes_apply_in_queue_order(tmp_path) -> None:
    """Three directions typed at once: the second asks for a new look, the third is resolved against it (the director
    describes each one only after the previous segment published), and its render is guided by the changed look."""
    site = Site(tmp_path, composing=True, director_cls=ChangingDirector)
    rt = site.start()
    site.renderer.gates["continuation"] = gate = threading.Event()
    try:
        r1 = _published(rt, rt.submit_seed(site.image))
        r2 = rt.submit_instruction("set the table")
        rt.wait_until(_status(r2, Phase.RENDERING), TIMEOUT)
        r3 = rt.submit_instruction(COAT)
        r4 = rt.submit_instruction(SITS)
        assert rt.snapshot().queued_revisions == (r4,) and rt.snapshot().pending_revision == r3
        gate.set()
        rec2, rec3, rec4 = (_published(rt, r) for r in (r2, r3, r4))
        assert (rec2.appearance_origin, rec3.appearance_origin, rec4.appearance_origin) == ("observed", "requested", "kept")
        assert rec3.resolved_prompt.startswith(NEW_LOOK) and "red coat" in rec3.appearance
        # The next direction is directed with the changed description as its context.
        assert rec3.appearance in site.director.payloads[-1]["messages"][0]["content"]
        assert rec4.context_revision == rec3.context_revision + 1  # directed after the change was committed
        c2, c3, c4 = _continuations(site.renderer)
        coat = site.media.published_root / rec3.result.bundle_id / "anchor.png"
        # The change renders unguided; the next one is guided by its committed result and continues its own anchor.
        assert c3.reference is None and c4.reference.path == os.path.realpath(coat)
        assert c4.conditioning[0].path == os.path.realpath(coat)
        assert r1.revision < r2 < r3 < r4
    finally:
        rt.close()


def _cast_ref(ref_id: str, actor: str, lora: str) -> ReferenceImage:
    return ReferenceImage(ref_id, refs.ROLE_SUBJECT, actor, f"C:\\m\\{ref_id}.png", "ab" * 32, 10, 10, "ok", lora,
                          actor)  # fmt: skip


def test_a_cast_change_applies_from_the_next_direction_in_queue_order() -> None:
    """L1: a LoRA enters the scene with its actor at the next revision; directions typed before the change keep the
    cast they were typed with even though they render after it."""
    sim = Sim()
    sim.c = Coordinator(CoordinatorConfig(GPU, DIRECTOR, PROMPT_1, RenderProfile(576, 320, 24, 288),
                                          identity_loras=(WREN, ANNA), cast_bundles=CAST_BUNDLES,
                                          actor_loras=frozenset({("actor_wren", WREN.id), ("actor_anna", ANNA.id)})))
    literal_ready(sim)
    wren = _cast_ref("upload_00000000000000a1", "actor_wren", WREN.id)
    anna = _cast_ref("upload_00000000000000a2", "actor_anna", ANNA.id)
    sim.send(ReferencesChanged((wren,), "add"))
    a = sim.send(InstructionSubmitted("A", sim.tick(), direct=True)).revision  # renders now, with Wren
    b = sim.send(InstructionSubmitted("B", sim.tick(), direct=True)).revision  # typed with Wren
    sim.send(ReferencesChanged((anna,), "replace"))  # the cast changes while B waits
    c = sim.send(InstructionSubmitted("C", sim.tick(), direct=True)).revision  # typed with Anna
    bundles = {}
    for revision in (a, b, c):
        render = sim.last(RenderAction)
        assert render.job.revision == revision
        bundles[revision] = (render.job.gpu_bundle_id, [r.actor_id for r in render.job.references])
        sim.complete_action(render)
    assert bundles == {a: (GPU_W, ["actor_wren"]), b: (GPU_W, ["actor_wren"]), c: (GPU_A, ["actor_anna"])}
    snap = sim.c.snapshot()
    assert snap.record(c).references["change"] == "user_supplied" and snap.record(b).references["change"] is None


# --- a failed render keeps the queue -----------------------------------------------------------------------------


@pytest.mark.parametrize("where", ["render", "director"])
def test_a_failed_direction_stays_first_and_the_queue_does_not_advance_past_it(where) -> None:
    sim = ready_sim()
    if where == "render":
        failing = sim.send(InstructionSubmitted("will fail", sim.tick(), direct=True)).revision
        b, c = sim.instruct("B").revision, sim.instruct("C").revision
        sim.send(JobFailed(sim.last(RenderAction).effect_id, "render", "boom", sim.tick()))
    else:
        failing = sim.instruct("will fail").revision
        b, c = sim.instruct("B").revision, sim.instruct("C").revision
        sim.send(DirectionFailed(sim.last(StartContinuationDirection).effect_id, "director down", sim.tick()))
    snap = sim.c.snapshot()
    record = snap.record(failing)
    assert record.status is Phase.FAILED and record.queue == {"held": True}  # not lost: its words and error stay
    assert snap.held_revision == failing and (snap.pending_revision, snap.queued_revisions) == (None, (b, c))
    assert snap.active is None and not snap.director_busy  # nothing behind it starts
    d = sim.instruct("D").revision  # a new one joins the back of the queue
    assert sim.c.snapshot().queued_revisions == (b, c, d) and not sim.c.snapshot().director_busy
    (held,) = queue_events(sim, "held")
    assert held.revision == failing and held.data["waiting"] == 2
    # Removing the failed one lets the queue go on (its record stays failed: it is recoverable for a Retry).
    assert sim.send(QueuedDirectionRemoved(failing, sim.tick())).revision is None
    snap = sim.c.snapshot()
    assert snap.held_revision is None and snap.pending_revision == b
    assert snap.record(failing).status is Phase.FAILED and snap.record(failing).queue == {"held": True, "removed": "you"}
    assert [run_next(sim) for _ in range(3)] == [b, c, d]


def test_a_failure_with_nothing_waiting_holds_nothing() -> None:
    sim = ready_sim()
    failing = sim.send(InstructionSubmitted("will fail", sim.tick(), direct=True)).revision
    sim.send(JobFailed(sim.last(RenderAction).effect_id, "render", "boom", sim.tick()))
    assert sim.c.snapshot().held_revision is None and sim.c.snapshot().record(failing).queue is None
    later = sim.send(InstructionSubmitted("next", sim.tick(), direct=True)).revision
    assert sim.c.snapshot().active.revision == later  # exactly as before the queue


def test_removing_every_direction_behind_a_failed_one_releases_the_hold() -> None:
    sim = ready_sim()
    failing = sim.send(InstructionSubmitted("will fail", sim.tick(), direct=True)).revision
    b = sim.instruct("B").revision
    sim.send(JobFailed(sim.last(RenderAction).effect_id, "render", "boom", sim.tick()))
    assert sim.c.snapshot().held_revision == failing
    sim.send(QueuedDirectionRemoved(b, sim.tick()))
    assert sim.c.snapshot().held_revision is None
    later = sim.send(InstructionSubmitted("next", sim.tick(), direct=True)).revision
    assert sim.c.snapshot().active.revision == later


def test_a_failed_opening_fails_every_waiting_direction_and_says_so() -> None:
    sim = Sim()
    sim.seed(UPLOAD_A, "he waves")
    waiting = [sim.instruct(f"later {n}").revision for n in range(3)]
    sim.direct(sim.last(StartOpeningDirection))
    sim.send(JobFailed(sim.last(RenderAction).effect_id, "render", "boom", sim.tick()))
    snap = sim.c.snapshot()
    assert snap.epoch_status is EpochStatus.FAILED and line(sim) == ()
    assert [snap.record(r).status for r in waiting] == [Phase.FAILED] * 3
    assert [snap.record(r).queue for r in waiting] == [{"cleared": "opening_failed"}] * 3
    (event,) = queue_events(sim, "cleared")
    assert (event.data["count"], event.data["reason"]) == (3, "opening_failed")


# --- a restart restores the queue --------------------------------------------------------------------------------


def test_a_restart_restores_the_waiting_directions_and_they_continue_once_the_scene_is_ready(tmp_path) -> None:
    site = Site(tmp_path)
    rt = site.start()
    try:
        a0 = _published(rt, rt.submit_seed(site.image))
        published = _published(rt, rt.submit_instruction("set the table"))
        site.director.gate = gate = threading.Event()  # the director is busy with the next one when the app stops
        waiting = [rt.submit_instruction("pour the wine"), rt.submit_instruction("light the candles", direct=True),
                   rt.submit_instruction("sit down")]  # fmt: skip
        rt.wait_until(_status(waiting[0], Phase.DIRECTING), TIMEOUT)
    finally:
        rt.close(timeout_s=0.05)
        gate.set()
        rt._director_lane.thread.join(TIMEOUT)
    rt = site.start()
    try:
        snap = rt.snapshot()
        assert rt.recovery.interrupted == () and rt.recovery.waiting == tuple(waiting) and rt.recovery.held is None
        assert (snap.pending_revision, snap.queued_revisions, snap.held_revision) == (waiting[0], tuple(waiting[1:]), None)
        statuses = [snap.record(r).status for r in waiting]
        assert statuses == [Phase.QUEUED, Phase.DIRECTED, Phase.QUEUED]  # the direct one stays its own prompt
        assert snap.record(waiting[0]).resolved_prompt is None  # directed anew against the restored head
        assert rt.recovery.to_json()["waiting_revisions"] == waiting
        rt.resume_queue()  # the launch starts it once the renders' services are wired
        records = [_published(rt, r) for r in waiting]
        order = [r.revision for r in site.renderer.requests if r.mode == "continuation"]
        assert order[-3:] == waiting  # in the order typed, after the restart
        assert records[0].boundary_anchor_sha256 == published.result.next_anchor_sha256
        assert records[1].resolved_prompt == "light the candles" and records[1].direction_mode == "direct"
        assert records[2].boundary_anchor_sha256 == records[1].result.next_anchor_sha256
        assert rt.store.live_queue(a0.epoch).waiting == ()  # persisted empty again
    finally:
        rt.close()


def test_a_restored_waiting_direction_keeps_the_reference_set_it_was_typed_with(tmp_path) -> None:
    site = Site(tmp_path)
    rt = site.start()
    site.renderer.gates["continuation"] = gate = threading.Event()
    try:
        _published(rt, rt.submit_seed(site.image))
        path = site.media.uploads_root / "upload_00000000000000a1.png"
        path.write_bytes(PNG_MAGIC + b"pixels of Anna")
        anna = ReferenceImage("upload_00000000000000a1", refs.ROLE_SUBJECT, "Anna", str(path), _sha(path), 10, 10)
        rt._deliver(ReferencesChanged((anna,), "add"))
        first = rt.submit_instruction("set the table", direct=True)
        rt.wait_until(_status(first, Phase.RENDERING), TIMEOUT)
        typed = rt.submit_instruction("Anna waves", direct=True)  # typed with Anna in the scene
        rt._deliver(ReferencesChanged((), "remove"))  # removed from the scene while it waits
        stored = rt.store.live_queue(rt.snapshot().epoch)
        assert [w.revision for w in stored.waiting] == [typed] and stored.waiting[0].references[0].ref_id == anna.ref_id
    finally:
        _stop_mid_job(rt, gate)
    rt = site.start()
    try:
        # Post-S13 W3: the interrupted render runs again first (with its own set), then the waiting one.
        assert rt.recovery.reruns == (first,) and rt.recovery.waiting == (typed,) and rt.recovery.held is None
        assert rt.references() == ()
        rt.resume_queue()
        rerun = _published(rt, typed + 1)
        assert rerun.queue == {"rerun_of": first, "auto": "restart"}
        assert [s["ref_id"] for s in rerun.references["slots"]] == [anna.ref_id]  # the set it was typed with
        record = _published(rt, typed)
        # It rendered with the set it was typed with (the scene has none now).
        assert [(s["ref_id"], s["sha256"]) for s in record.references["slots"]] == [(anna.ref_id, anna.sha256)]
        assert record.references["source"] == "user"
    finally:
        rt.close()


# --- migration 21 ------------------------------------------------------------------------------------------------


def test_migration_21_is_additive_and_a_scene_of_an_earlier_build_behaves_as_before(tmp_path) -> None:
    """Existing rows keep every value and get NULL queue columns; NULL means no queue was kept, so recovery interrupts
    every unfinished revision exactly as before (nothing is restored as waiting)."""
    site = Site(tmp_path)
    rt = site.start()
    site.renderer.gates["continuation"] = gate = threading.Event()
    try:
        _published(rt, rt.submit_seed(site.image))
        r2 = rt.submit_instruction("set the table")
        rt.wait_until(_status(r2, Phase.RENDERING), TIMEOUT)
        r3 = rt.submit_instruction("pour the wine")
    finally:
        _stop_mid_job(rt, gate)
    conn = sqlite3.connect(site.db)
    for statement in (*UNDO_V26, *UNDO_V25, *UNDO_V24, *UNDO_V23, *UNDO_V22, *UNDO_V21):  # the database as an earlier build left it (schema 20)
        conn.execute(statement)
    conn.commit()
    conn.row_factory = sqlite3.Row
    before = {t: [dict(r) for r in conn.execute(f"SELECT * FROM {t} ORDER BY rowid")] for t in ("sessions", "scenes")}
    conn.close()
    assert "queue_json" not in before["scenes"][0] and "queue_json" not in before["sessions"][0]
    store = SqliteSceneStore.open(site.db, MediaRoots.of(site.media))
    try:
        assert store.schema_version() == SCHEMA_VERSION == 26 and store.migration.applied == (21, 22, 23, 24, 25, 26)
        assert store.migration.backup is not None
        assert store.live_queue(1) is None  # NULL: no queue was kept
    finally:
        store.close()
    conn = sqlite3.connect(site.db)
    conn.row_factory = sqlite3.Row
    for table, rows in before.items():
        after = [dict(r) for r in conn.execute(f"SELECT * FROM {table} ORDER BY rowid")]
        assert [{k: v for k, v in r.items() if k not in ("queue_json", "reference_set_json", "keyframe_json")} for r in after] == rows
        assert all(r["queue_json"] is None for r in after)
    conn.close()
    rt = site.start()
    try:
        assert rt.recovery.interrupted == (r2, r3) and rt.recovery.waiting == ()  # exactly the pre-W2 behaviour
        for revision in (r2, r3):
            assert rt.snapshot().record(revision).status is Phase.FAILED
            assert rt.snapshot().record(revision).error == INTERRUPTED_ERROR
    finally:
        rt.close()


def test_the_queue_round_trips_through_the_store(tmp_path) -> None:
    site = Site(tmp_path)
    rt = site.start()
    site.renderer.gates["continuation"] = gate = threading.Event()
    try:
        _published(rt, rt.submit_seed(site.image))
        first = rt.submit_instruction("one", direct=True)
        rt.wait_until(_status(first, Phase.RENDERING), TIMEOUT)
        b, c = rt.submit_instruction("two"), rt.submit_instruction("three", direct=True)
        epoch = rt.snapshot().epoch
        stored = rt.store.live_queue(epoch)
        assert [(w.revision, w.split) for w in stored.waiting] == [(b, False), (c, False)] and stored.held is None
        rt.remove_queued(b)
        assert [w.revision for w in rt.store.live_queue(epoch).waiting] == [c]
        assert rt.store.load_record(b).status is Phase.REMOVED and rt.store.load_record(b).queue == {"removed": "you"}
        assert rt.clear_queue("stop") == 1
        assert rt.store.live_queue(epoch).waiting == () and rt.store.load_record(c).queue == {"cleared": "stop"}
        gate.set()
        _published(rt, first)
    finally:
        rt.close()

