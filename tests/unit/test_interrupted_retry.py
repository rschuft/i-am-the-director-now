"""Post-S13 W3: a render cut off by a GPU worker crash or an app stop is re-run once, automatically, first in line, as
a fresh render (a new revision; the cut-off one stays failed and is never resumed); a genuine failure holds the queue
until Retry or Remove; Retry makes a failed direction again (same words, director setting, end keyframe and reference
set); after a crash the runtime restarts the GPU worker at once and reports the recovery; the worker reports a cold
model load as its own "loading" phase; migration 22 is additive.
"""

from __future__ import annotations

import sqlite3
import threading

import pytest

from i_am_the_director_now.domain.coordinator import Coordinator, CoordinatorConfig, SubmissionRejected
from i_am_the_director_now.domain.types import (
    DirectionFailed,
    DirectionRetried,
    DiscardStaging,
    InstructionSubmitted,
    JobFailed,
    Phase,
    QueuedDirectionRemoved,
    RedoMode,
    ReferencesChanged,
    RenderAction,
    RenderProfile,
    StartContinuationDirection,
)
from i_am_the_director_now.inference import protocol
from i_am_the_director_now.inference.client import WorkerCrashed
from i_am_the_director_now.persistence.migrations import SCHEMA_VERSION
from i_am_the_director_now.persistence.recovery import INTERRUPTED_ERROR
from i_am_the_director_now.persistence.store import MediaRoots, SqliteSceneStore
from i_am_the_director_now.application.runtime_ports import RendererCannot

from .schema_undo import UNDO_V26, UNDO_V25, UNDO_V24, UNDO_V23, UNDO_V22
from .test_cast_loras import ANNA, CAST_BUNDLES, GPU_A, GPU_W, WREN
from .test_coordinator import DIRECTOR, GPU, PROMPT_1, Sim, literal_ready
from .test_direction_queue import _cast_ref, line, queue_events, ready_sim, run_next
from .test_length_parts import BEATS, TEXT, PartSim
from .test_redo_coordinator import published_scene, redo, spec
from .test_scene_runtime import TIMEOUT, Site, _published, _status, _stop_mid_job

CRASH = "WorkerCrashed: GPU worker failed during e0001-r000002-action (worker exited, exit 15 (0x0000000F))"


def crash(sim: Sim, revision: int | None = None):
    render = sim.last(RenderAction)
    assert revision is None or render.job.revision == revision
    return sim.send(JobFailed(render.effect_id, "render", CRASH, sim.tick(), crashed=True))


def fail(sim: Sim):
    return sim.send(JobFailed(sim.last(RenderAction).effect_id, "render", "INTERNAL: boom", sim.tick()))


def retry(sim: Sim, revision: int, references=()):
    return sim.send(DirectionRetried(sim.c.snapshot().record(revision), tuple(references), sim.tick()))


# --- a crash re-runs the direction once, as a fresh render --------------------------------------------------------


# W41: the re-run renders toward the same end keyframe (the coordinator carries the request as it was submitted).
KEYFRAME = {"source": "upload", "file": "keyframes/drafts/k_00000000000a/keyframe.png", "sha256": "a" * 64, "draft": "k_00000000000a"}


def test_a_crashed_render_runs_again_first_in_line_as_a_new_revision() -> None:
    sim = ready_sim()
    keyframe = KEYFRAME
    a = sim.send(InstructionSubmitted("set the table", sim.tick(), direct=True, keyframe=keyframe)).revision
    old_job = sim.last(RenderAction).job.job_id
    b = sim.instruct("pour the wine").revision
    step = crash(sim, a)
    snap = sim.c.snapshot()
    again = a + 2  # after b
    record = snap.record(a)
    assert record.status is Phase.FAILED and record.error == CRASH
    assert record.queue == {"interrupted": "crash", "rerun_by": again}
    rerun = snap.record(again)
    assert (rerun.instruction, rerun.keyframe, rerun.direction_mode.value) == ("set the table", keyframe, "direct")
    assert rerun.queue == {"rerun_of": a, "auto": "crash"}
    assert snap.held_revision is None and snap.active.revision == again and line(sim) == (b,)
    # A fresh render: a new job (the cut-off one's staging is discarded, never resumed or published).
    assert sim.last(RenderAction).job.job_id != old_job
    assert any(isinstance(e, DiscardStaging) and e.job_id == old_job for e in step.effects)
    (event,) = queue_events(sim, "rerun")
    assert (event.revision, event.data["cause"], event.data["of"]) == (again, "crash", a)
    assert step.reference_sets == ((again, ()),)  # its set is kept with it
    assert [run_next(sim) for _ in range(2)] == [again, b]


def test_a_crashed_director_on_direction_is_directed_anew() -> None:
    sim = ready_sim()
    a = sim.instruct("set the table").revision
    sim.direct(sim.last(StartContinuationDirection))
    crash(sim, a)
    again = a + 1
    snap = sim.c.snapshot()
    assert snap.record(again).status is Phase.DIRECTING and snap.pending_revision == again
    direction = sim.last(StartContinuationDirection)
    assert (direction.revision, direction.instruction) == (again, "set the table")
    assert run_next(sim) == again and sim.c.snapshot().record(again).status is Phase.PUBLISHED


def test_an_automatic_re_run_that_crashes_again_holds_the_queue_with_retry() -> None:
    sim = ready_sim()
    a = sim.send(InstructionSubmitted("set the table", sim.tick(), direct=True)).revision
    b = sim.instruct("pour the wine").revision
    crash(sim, a)
    again = a + 2
    crash(sim, again)  # once per direction: this one is a failure now
    snap = sim.c.snapshot()
    assert snap.record(again).status is Phase.FAILED and snap.held_revision == again
    assert snap.record(again).queue == {"rerun_of": a, "auto": "crash", "held": True}
    assert snap.active is None and line(sim) == (b,) and sim.c.snapshot().pending_revision is None
    third = retry(sim, again).revision  # Retry resets the automatic budget (a new attempt of the user's)
    assert sim.c.snapshot().record(third).queue == {"retry_of": again}
    crash(sim, third)
    assert sim.c.snapshot().record(third + 1).queue == {"rerun_of": third, "auto": "crash"}


def test_a_crash_in_a_split_part_keeps_the_parts_after_it() -> None:
    sim = PartSim()
    literal_ready(sim)
    first = sim.say(TEXT).revision
    sim.split(BEATS)
    sim.direct(sim.last(StartContinuationDirection))
    crash(sim, first)
    again = first + 3
    snap = sim.c.snapshot()
    assert snap.record(again).part["index"] == 1 and snap.record(again).instruction == BEATS[0]
    assert line(sim) == (again, first + 1, first + 2)  # nothing of the direction was dropped
    assert [snap.record(r).status for r in (first + 1, first + 2)] == [Phase.QUEUED, Phase.QUEUED]


def test_a_crashed_redo_is_a_plain_failure() -> None:
    sim, revs = published_scene(2)
    r = redo(sim, spec(sim, revs, 1, RedoMode.LATEST), direct=True).revision
    crash(sim, r)
    snap = sim.c.snapshot()
    assert snap.record(r).status is Phase.FAILED and snap.pending_revision is None and snap.active is None


def test_a_genuine_failure_still_holds_until_retry_or_remove() -> None:
    sim = ready_sim()
    a = sim.send(InstructionSubmitted("set the table", sim.tick(), direct=True)).revision
    b = sim.instruct("pour the wine").revision
    fail(sim)
    assert sim.c.snapshot().held_revision == a and line(sim) == (b,)
    assert not queue_events(sim, "rerun")


# --- Retry ----------------------------------------------------------------------------------------------------------


def test_retry_on_the_held_direction_puts_it_back_first_in_line() -> None:
    sim = ready_sim()
    a = sim.send(InstructionSubmitted("set the table", sim.tick(), direct=True)).revision
    b = sim.instruct("pour the wine").revision
    fail(sim)
    with pytest.raises(SubmissionRejected, match="only a failed direction"):
        retry(sim, 1)  # the starting image is no direction
    step = retry(sim, a)
    again = step.revision
    snap = sim.c.snapshot()
    assert snap.held_revision is None and snap.active.revision == again and line(sim) == (b,)
    record = snap.record(again)
    assert (record.instruction, record.keyframe, record.direction_mode.value) == ("set the table", None, "direct")
    assert record.queue == {"retry_of": a}
    assert snap.record(a).status is Phase.FAILED and snap.record(a).queue == {"held": True, "retried_by": again}
    with pytest.raises(SubmissionRejected, match="already made again"):
        retry(sim, a)
    assert [run_next(sim) for _ in range(2)] == [again, b]


def test_retry_of_any_failed_direction_once_nothing_waits() -> None:
    sim = ready_sim()
    a = sim.instruct("set the table").revision
    sim.send(DirectionFailed(sim.last(StartContinuationDirection).effect_id, "director down", sim.tick()))
    assert sim.c.snapshot().held_revision is None  # nothing waited: no hold
    b = sim.send(InstructionSubmitted("rendering", sim.tick(), direct=True)).revision
    c = sim.instruct("waiting").revision
    with pytest.raises(SubmissionRejected, match="directions are waiting"):
        retry(sim, a)
    sim.send(QueuedDirectionRemoved(c, sim.tick()))
    again = retry(sim, a).revision  # nothing waits (one renders): it waits for that render, first in line
    assert sim.c.snapshot().pending_revision == again and sim.c.snapshot().active.revision == b
    with pytest.raises(SubmissionRejected, match="only a failed direction"):
        retry(sim, 1)


def test_while_a_direction_holds_the_queue_only_that_one_can_be_retried() -> None:
    sim = ready_sim()
    a = sim.send(InstructionSubmitted("first", sim.tick(), direct=True)).revision
    fail(sim)  # nothing waited: failed, no hold
    b = sim.send(InstructionSubmitted("second", sim.tick(), direct=True)).revision
    sim.instruct("third")
    fail(sim)  # holds
    assert sim.c.snapshot().held_revision == b
    with pytest.raises(SubmissionRejected, match="another direction holds the queue"):
        retry(sim, a)
    assert retry(sim, b).revision is not None


def test_retry_uses_the_reference_set_the_direction_was_typed_with() -> None:
    sim = Sim()
    sim.c = Coordinator(CoordinatorConfig(GPU, DIRECTOR, PROMPT_1, RenderProfile(576, 320, 24, 288),
                                          identity_loras=(WREN, ANNA), cast_bundles=CAST_BUNDLES,
                                          actor_loras=frozenset({("actor_wren", WREN.id), ("actor_anna", ANNA.id)})))
    literal_ready(sim)
    wren = _cast_ref("upload_00000000000000a1", "actor_wren", WREN.id)
    anna = _cast_ref("upload_00000000000000a2", "actor_anna", ANNA.id)
    sim.send(ReferencesChanged((wren,), "add"))
    a = sim.send(InstructionSubmitted("Wren waves", sim.tick(), direct=True)).revision
    fail(sim)
    sim.send(ReferencesChanged((anna,), "replace"))  # the scene's cast changed since
    again = retry(sim, a, (wren,)).revision
    render = sim.last(RenderAction)
    assert render.job.revision == again and render.job.gpu_bundle_id == GPU_W
    assert [r.actor_id for r in render.job.references] == ["actor_wren"]
    later = sim.send(InstructionSubmitted("Anna waves", sim.tick(), direct=True)).revision
    sim.complete_action(render)
    assert sim.last(RenderAction).job.revision == later and sim.last(RenderAction).job.gpu_bundle_id == GPU_A


# --- the runtime: a crash, the eager restart, the recovery view, Retry -------------------------------------------


class CrashOnce(RendererCannot):
    """A renderer wrapper: the render of ``prompt`` crashes the "worker" once; ``start`` is the eager restart."""

    def __init__(self, inner, word: str) -> None:
        self.inner, self.word, self.crashed = inner, word, False
        self.starts: list[float] = []
        self.started = threading.Event()
        self.release = threading.Event()
        self.state = "ready"

    def render(self, request, *, timeout_s, on_progress=None):
        if self.word in request.prompt and not self.crashed:
            self.crashed = True
            self.state = "crashed"
            raise WorkerCrashed(f"GPU worker failed during {request.job_id} (worker exited, exit 15 (0x0000000F))")
        return self.inner.render(request, timeout_s=timeout_s, on_progress=on_progress)

    def start(self):
        self.started.set()
        self.state = "starting"
        assert self.release.wait(TIMEOUT)
        self.starts.append(1.0)
        self.state = "ready"

    def status(self):
        from types import SimpleNamespace

        return SimpleNamespace(state=self.state)


def test_a_crash_restarts_the_worker_at_once_and_the_direction_runs_again(tmp_path) -> None:
    site = Site(tmp_path)
    rt = site.start()
    crasher = CrashOnce(site.renderer, "pour the wine")
    rt.renderer = crasher
    try:
        _published(rt, rt.submit_seed(site.image))
        a = rt.submit_instruction("pour the wine", direct=True)
        b = rt.submit_instruction("light the candles", direct=True)
        assert crasher.started.wait(TIMEOUT)  # restarted at once, before the re-run's render
        view = rt.gpu_view()["recovery"]
        assert view["phase"] == "restarting" and view["revision"] == a and view["rerun"] == b + 1
        assert rt.gpu_view()["indicator"] == "restarting"
        crasher.release.set()
        again = _published(rt, b + 1)
        assert again.queue == {"rerun_of": a, "auto": "crash"} and again.instruction == "pour the wine"
        assert _published(rt, b).boundary_anchor_sha256 == again.result.next_anchor_sha256
        assert rt.store.load_record(a).queue == {"interrupted": "crash", "rerun_by": b + 1}
        assert rt.gpu_view()["recovery"] is None  # over once the re-run finished
        assert len(crasher.starts) == 1
    finally:
        crasher.release.set()
        rt.close()


def test_retry_through_the_runtime_uses_the_kept_reference_set(tmp_path) -> None:
    site = Site(tmp_path)
    rt = site.start()
    try:
        _published(rt, rt.submit_seed(site.image))
        site.renderer.fail_prompts.add("will fail")
        a = rt.submit_instruction("will fail", direct=True)
        assert rt.wait_for_revision(a, TIMEOUT).status is Phase.FAILED
        assert rt.store.reference_set(a) == ()  # kept: the implicit starting image (no references)
        site.renderer.fail_prompts.clear()
        again = rt.retry(a)
        record = _published(rt, again)
        assert record.queue == {"retry_of": a} and record.instruction == "will fail"
        with pytest.raises(SubmissionRejected, match="already made again"):
            rt.retry(a)
        with pytest.raises(KeyError):
            rt.retry(999)
    finally:
        rt.close()


def test_an_interrupted_automatic_re_run_is_not_re_run_again_after_a_restart(tmp_path) -> None:
    site = Site(tmp_path)
    rt = site.start()
    crasher = CrashOnce(site.renderer, "pour the wine")
    crasher.release.set()
    rt.renderer = crasher
    site.renderer.gates["continuation"] = gate = threading.Event()
    try:
        _published(rt, rt.submit_seed(site.image))
        a = rt.submit_instruction("pour the wine", direct=True)
        b = rt.submit_instruction("light the candles", direct=True)
        rt.wait_until(_status(b + 1, Phase.RENDERING), TIMEOUT)  # the automatic re-run renders ...
    finally:
        _stop_mid_job(rt, gate)  # ... and the app stops under it
    rt = site.start()
    try:
        # One automatic re-run per direction: this one holds the queue (Retry or Remove), it does not run a third time.
        assert rt.recovery.reruns == () and rt.recovery.held == b + 1 and rt.recovery.waiting == (b,)
        record = rt.snapshot().record(b + 1)
        assert record.error == INTERRUPTED_ERROR and record.queue == {"rerun_of": a, "auto": "crash", "held": True}
        rt.resume_queue()
        assert rt.snapshot().active is None and rt.snapshot().held_revision == b + 1
        third = rt.retry(b + 1)
        assert _published(rt, third).instruction == "pour the wine" and _published(rt, b).status is Phase.PUBLISHED
    finally:
        rt.close()


# --- the loading phase ----------------------------------------------------------------------------------------------


def test_the_worker_protocol_carries_a_loading_phase() -> None:
    assert "loading" in protocol.PHASES and protocol.PHASES.index("loading") == 1
    message = protocol.Progress("e0001-r000002-action", "loading")
    assert protocol.Progress.from_json(message.to_json()) == message


# --- migration 22 ---------------------------------------------------------------------------------------------------


def test_migration_22_is_additive(tmp_path) -> None:
    site = Site(tmp_path)
    rt = site.start()
    try:
        _published(rt, rt.submit_seed(site.image))
        r2 = _published(rt, rt.submit_instruction("set the table")).revision
    finally:
        rt.close()
    conn = sqlite3.connect(site.db)
    for statement in (*UNDO_V26, *UNDO_V25, *UNDO_V24, *UNDO_V23, *UNDO_V22):  # the database as W2 left it (schema 21)
        conn.execute(statement)
    conn.commit()
    conn.row_factory = sqlite3.Row
    before = [dict(r) for r in conn.execute("SELECT * FROM scenes ORDER BY rowid")]
    conn.close()
    store = SqliteSceneStore.open(site.db, MediaRoots.of(site.media))
    try:
        assert store.schema_version() == SCHEMA_VERSION == 26 and store.migration.applied == (22, 23, 24, 25, 26)
        assert store.reference_set(r2) is None  # NULL: none was kept
    finally:
        store.close()
    conn = sqlite3.connect(site.db)
    conn.row_factory = sqlite3.Row
    after = [dict(r) for r in conn.execute("SELECT * FROM scenes ORDER BY rowid")]
    conn.close()
    assert [{k: v for k, v in r.items() if k not in ("reference_set_json", "keyframe_json")} for r in after] == before
    assert all(r["reference_set_json"] is None for r in after)
