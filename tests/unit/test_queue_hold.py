"""A restored queue waits for the user's answer, whatever happens meanwhile (W66).

A queue restored at a launch whose models are missing is held until the user answers. The hold is the coordinator's:
its scheduling starts nothing that waits in the line (``Coordinator._startable``), so no event can start a restored
direction or re-run. New directions and Retries take their place in that line and wait with it; a redo of the latest
segment is not in the line and runs; what needs an empty line is refused with what to do. Directions typed as-is need no
director: they never wait for it, unless one that does is before them.

The runtime is the real one over fakes, its downloads the app's over a fake Hub (``test_model_downloads``).
"""

from __future__ import annotations

import threading
from pathlib import Path

import pytest

from i_am_the_director_now.domain.coordinator import SubmissionRejected
from i_am_the_director_now.domain.types import (
    ActorLorasObserved,
    DirectorAdopted,
    GpuBundleRequested,
    GpuWorkerObserved,
    Phase,
    ReferencesChanged,
)
from i_am_the_director_now.models import downloads as dl
from i_am_the_director_now.persistence.store import MediaRoots, SqliteSceneStore

from .download_fakes import app_path, install
from .test_director_download import Service
from .test_model_downloads import LengthRenderer, QueueSite, hub  # noqa: F401 - a fixture
from .test_scene_runtime import DIRECTOR, GPU, TIMEOUT, _published, _status

HELD_BY = "Rendering is paused while Wren's LoRA trains (about 20 min); new segments start after it."
A, B = "pour the wine", "light the candles"


class Renderer(LengthRenderer):
    """The fake renderer; a render of words in ``fail_prompts`` fails."""

    fail_prompts: frozenset[str] = frozenset()

    def render(self, request, **kw):  # noqa: ANN001, ANN003, ANN201
        done = super().render(request, **kw)
        if request.prompt in self.fail_prompts:
            raise RuntimeError("scripted render failure")
        return done


class Held(QueueSite):
    """One installation. :meth:`stop_with` leaves a scene whose segment "set the table" is published, then what waited
    or rendered when the app stopped; :meth:`launch` is the next launch, without the length or the director's model."""

    def __init__(self, root: Path, hub) -> None:  # noqa: ANN001, F811
        super().__init__(root, hub)
        self.renderer = Renderer(self.renderer.head_installed)
        self.started: list = []

    def stop_with(self, *waiting: tuple[str, bool], rendering: tuple[str, bool] | None = None,
                  failed: str | None = None) -> list[int]:  # fmt: skip
        """The revisions of ``failed`` (it holds the queue), of the one whose render is cut off, and of those waiting
        (each ``(words, typed as-is)``)."""
        install(self.settings, "duration-head")
        rt = self.start()
        gate = threading.Event()
        try:
            _published(rt, rt.submit_seed(self.site.image))
            self.segment = _published(rt, rt.submit_instruction("set the table", direct=True))
            out = []
            if rendering is not None:
                self.renderer.gates["continuation"] = gate
                out.append(rt.submit_instruction(rendering[0], direct=rendering[1]))
                rt.wait_until(_status(out[0], Phase.RENDERING), TIMEOUT)
            elif failed is not None:
                self.renderer.gates["continuation"] = fail = threading.Event()
                self.renderer.fail_prompts = frozenset({failed})
                out.append(rt.submit_instruction(failed, direct=True))
                rt.wait_until(_status(out[0], Phase.RENDERING), TIMEOUT)
            else:  # the director is busy with the next one when the app stops
                self.director.gate = gate
            out += [rt.submit_instruction(words, direct=direct) for words, direct in waiting]
            if failed is not None:
                fail.set()
                rt.wait_until(lambda s: s.held_revision == out[0], TIMEOUT)
            elif rendering is None and waiting and not waiting[0][1]:
                rt.wait_until(_status(out[0], Phase.DIRECTING), TIMEOUT)
        finally:
            rt.close(timeout_s=0.05)
            gate.set()
            rt._director_lane.thread.join(TIMEOUT)  # noqa: SLF001
            rt._gpu_lane.thread.join(TIMEOUT)  # noqa: SLF001
        self.renderer.gates.clear()
        self.renderer.fail_prompts = frozenset()
        return out

    def launch(self, *, length: bool = True, director: bool = True):  # noqa: ANN201
        """The next launch: without the length model (not ``length``) or the director's (not ``director``)."""
        if not length:
            app_path(self.settings, "duration-head").unlink(missing_ok=True)
        if director:
            rt = self.start()
        else:
            rt = self._without_director()
        self.renderer.requests.clear()
        return rt

    def _without_director(self):  # noqa: ANN202
        from i_am_the_director_now.application.runtime import SceneRuntime
        from i_am_the_director_now.application.runtime_ports import ServiceDirector

        from .download_fakes import installed, make_app_downloads
        from .test_scene_runtime import FakeDirector

        self.director = FakeDirector()
        store = SqliteSceneStore.open(self.site.db, MediaRoots.of(self.site.media))
        rt = SceneRuntime(director=ServiceDirector(None, Service(self.director).prompts), renderer=self.renderer,
                          media=self.site.media, gpu_bundle_id=GPU, store=store)  # fmt: skip
        rt.downloads = make_app_downloads(self.settings, self.hub)
        rt.director_missing = True

        def start() -> Service:
            assert installed(self.settings, "director")
            self.started.append(Service(self.director))
            return self.started[-1]

        rt.start_director = start
        return rt

    def rendered(self) -> list[str]:
        return [r.prompt.replace("Test prompt for: ", "").split(".")[0] for r in self.renderer.requests]


@pytest.fixture
def site(tmp_path, hub):  # noqa: ANN001, ANN201, F811
    return Held(tmp_path, hub)


def _nothing_started(rt, waiting: list[int]) -> None:  # noqa: ANN001
    """What a step starts is decided in it, so this holds right after any event."""
    snap = rt.snapshot()
    assert (snap.active, snap.director_busy) == (None, False), snap.to_json()
    line = [r for r in (snap.pending_revision, *snap.queued_revisions) if r is not None]
    assert [r for r in line if r in waiting] == waiting
    assert all(snap.record(r).status in (Phase.QUEUED, Phase.DIRECTED) for r in waiting)


# --- while the question is open, nothing of the line starts ------------------------------------------------------------

EVENTS = {
    "the prompt was edited": lambda s, rt: (setattr(s.director, "prompt_sha", "cd" * 32), rt.refresh_prompts()),
    "an actor was given a LoRA": lambda s, rt: rt._deliver(ActorLorasObserved(frozenset({("actor_a", "lora-a")}))),  # noqa: SLF001
    "another bundle, or a LoRA strength": lambda s, rt: rt._deliver(GpuBundleRequested(GPU, "a strength")),  # noqa: SLF001
    "the GPU worker's state": lambda s, rt: rt._deliver(GpuWorkerObserved("ready")),  # noqa: SLF001
    "the director was adopted": lambda s, rt: rt._deliver(DirectorAdopted(DIRECTOR)),  # noqa: SLF001
    "a reference was removed": lambda s, rt: rt._deliver(ReferencesChanged((), "remove")),  # noqa: SLF001
    "a new direction": lambda s, rt: rt.submit_instruction("sit down"),
    "a new direction typed as-is": lambda s, rt: rt.submit_instruction("sit down", direct=True),
}


@pytest.mark.parametrize("event", EVENTS)
@pytest.mark.parametrize("first_as_typed", [False, True])
def test_no_event_starts_a_restored_direction_before_the_answer(site: Held, event: str, first_as_typed: bool) -> None:
    if first_as_typed:  # behind a failed direction (else it would render before the app stops), removed below
        failed, *waiting = site.stop_with((A, True), (B, True), failed="frown")
    else:
        waiting = site.stop_with((A, False), (B, True))
    rt = site.launch(length=False)
    try:
        assert rt.resume_restored_queue() is True
        if first_as_typed:
            rt.remove_queued(failed)
            _nothing_started(rt, waiting)
        for _ in range(2):
            EVENTS[event](site, rt)
            _nothing_started(rt, waiting)
        assert site.director.calls == [] and site.renderer.requests == []
        assert rt.length_question()["operation"] == dl.LENGTH  # still open
        rt.answer_length_question(False)
        for revision in waiting:
            _published(rt, revision)
        rt.wait_until(lambda s: s.pending_revision is None and s.active is None and not s.director_busy, TIMEOUT)
        assert site.rendered()[:2] == [A, B]  # in the order they were typed, each once
        assert site.rendered()[2:] == (["sit down", "sit down"] if "direction" in event else [])
    finally:
        rt.close()
    assert rt.faults == []


def test_no_event_starts_the_rerun_of_a_direction_the_stop_cut_off(site: Held) -> None:
    cut, waiting = site.stop_with((B, True), rendering=(A, True))
    rt = site.launch(length=False)
    try:
        assert rt.resume_restored_queue() is True and rt.recovery.reruns == (cut,)
        for event in EVENTS:
            EVENTS[event](site, rt)
            _nothing_started(rt, [waiting])
        rt.answer_length_question(False)
        _published(rt, waiting)
        assert site.rendered()[:2] == [A, B]  # the re-run first
    finally:
        rt.close()
    assert rt.faults == []


def test_the_waiting_directions_can_be_edited_removed_and_stopped_without_an_answer(site: Held) -> None:
    first, second = site.stop_with((A, False), (B, True))
    rt = site.launch(length=False)
    try:
        assert rt.resume_restored_queue() is True
        edited = rt.edit_queued(first, "pour the water", direct=True)
        _nothing_started(rt, [edited, second])
        assert rt.remove_queued(edited) == [edited]
        _nothing_started(rt, [second])
        assert rt.clear_queue("stop") == 1
        snap = rt.snapshot()
        assert (snap.active, snap.pending_revision, snap.queued_revisions) == (None, None, ())
        assert rt.length_question() is None  # nothing of it waits any more: nothing is asked
        _published(rt, rt.submit_instruction("sit down", direct=True))  # nor does what comes next wait for it
        assert site.rendered() == ["sit down"]
    finally:
        rt.close()
    assert rt.faults == []


def test_removing_the_last_waiting_direction_ends_the_hold_without_an_answer(site: Held) -> None:
    (only,) = site.stop_with((A, False))
    rt = site.launch(length=False)
    try:
        assert rt.resume_restored_queue() is True
        rt.remove_queued(only)
        assert rt.length_question() is None and rt.queue_wait() is None
        _published(rt, rt.submit_instruction("sit down", direct=True))
        assert site.rendered() == ["sit down"]
    finally:
        rt.close()
    assert rt.faults == []


def test_a_new_scene_ends_the_hold(site: Held) -> None:
    cut, _ = site.stop_with((B, True), rendering=(A, True))
    rt = site.launch(length=False)
    try:
        assert rt.resume_restored_queue() is True
        _published(rt, rt.submit_seed(site.site.image))
        assert rt.length_question() is None
        _published(rt, rt.submit_instruction("sit down", direct=True))
        assert site.rendered() == ["sit down"] and rt.snapshot().epoch == 2
    finally:
        rt.close()
    assert rt.faults == []


# --- what the user starts meanwhile ----------------------------------------------------------------------------------


def test_a_redo_of_the_latest_segment_runs_and_the_line_still_waits_behind_it(site: Held) -> None:
    waiting = site.stop_with((A, False), (B, True))
    rt = site.launch(length=False)
    try:
        assert rt.resume_restored_queue() is True
        take = rt.submit_redo(site.segment.slot_id, "set the table slowly", direct=True)
        _published(rt, take)  # finished work schedules too
        _nothing_started(rt, waiting)
        assert site.rendered() == ["set the table slowly"]
        rt.answer_length_question(False)
        records = [_published(rt, r) for r in waiting]
        assert records[0].boundary_anchor_sha256 == rt.store.load_record(take).result.next_anchor_sha256
    finally:
        rt.close()
    assert rt.faults == []


def test_a_retry_takes_its_place_first_in_line_and_waits_there(site: Held) -> None:
    failed, waiting = site.stop_with((B, True), failed=A)
    rt = site.launch(length=False)
    try:
        assert rt.resume_restored_queue() is True and rt.snapshot().held_revision == failed
        again = rt.retry(failed)
        _nothing_started(rt, [again, waiting])
        rt.answer_length_question(False)
        _published(rt, waiting)
        assert site.rendered() == [A, B]
    finally:
        rt.close()
    assert rt.faults == []


def test_a_retry_of_the_direction_that_was_cut_off_makes_it_once(site: Held) -> None:
    (cut,) = site.stop_with(rendering=(A, True))
    rt = site.launch(length=False)
    try:
        assert rt.resume_restored_queue() is True and rt.recovery.reruns == (cut,)
        again = rt.retry(cut)
        _nothing_started(rt, [again])
        rt.answer_length_question(False)
        _published(rt, again)
        rt.wait_until(lambda s: s.pending_revision is None and s.active is None, TIMEOUT)
        assert site.rendered() == [A]
    finally:
        rt.close()
    assert rt.faults == []


def test_stop_takes_back_the_rerun_too_also_after_a_restart(site: Held) -> None:
    cut, waiting = site.stop_with((B, True), rendering=(A, True))
    rt = site.launch(length=False)
    try:
        assert rt.resume_restored_queue() is True
        assert rt.clear_queue("stop") == 2
        assert rt.length_question() is None
    finally:
        rt.close()
    rt = site.launch(length=False)  # at once: no segment was made after it, its record alone says that it was stopped
    try:
        assert rt.recovery.reruns == () and rt.recovery.waiting == () and rt.resume_restored_queue() is False
        _published(rt, rt.submit_instruction("sit down", direct=True))
        assert site.rendered() == ["sit down"]
    finally:
        rt.close()


@pytest.mark.parametrize("what", ["a redo of an earlier segment", "another take", "a deleted segment"])
def test_what_needs_an_empty_line_says_the_queue_waits_for_an_answer(site: Held, what: str) -> None:
    install(site.settings, "duration-head")
    site.stop_with((A, False))
    rt = site.launch(length=False)
    try:
        assert rt.resume_restored_queue() is True
        redo = rt.submit_redo(site.segment.slot_id, "set the table slowly", direct=True)
        _published(rt, redo)
        with pytest.raises(SubmissionRejected, match="press Stop to clear them, then"):
            if what == "another take":
                rt.select_take(site.segment.slot_id, site.segment.revision)
            elif what == "a deleted segment":
                rt.delete("segment", epoch=rt.snapshot().epoch, slot=site.segment.slot_id)
            else:
                with rt._lock:  # noqa: SLF001 - as if a segment were made after it: an earlier one
                    rt._coordinator._head_slot = -1  # noqa: SLF001
                spec = rt._redo_spec(site.segment.slot_id)  # noqa: SLF001
                import dataclasses

                from i_am_the_director_now.domain.types import RedoMode, RedoSubmitted

                spec = dataclasses.replace(spec, mode=RedoMode.BODY, end_anchor=rt.snapshot().head_anchor, tail_path="x")
                rt._deliver(RedoSubmitted("again", spec))  # noqa: SLF001
    finally:
        rt.close()


# --- the director ------------------------------------------------------------------------------------------------------


def test_directions_typed_as_is_never_wait_for_a_missing_director(site: Held) -> None:
    waiting = site.stop_with((A, True), (B, True), rendering=("sit down", True))[1:]
    rt = site.launch(director=False)
    try:
        assert rt.resume_restored_queue() is False  # nothing to ask
        for revision in waiting:
            _published(rt, revision)
        assert site.rendered() == ["sit down", A, B] and rt.length_question() is None
    finally:
        rt.close()
    assert rt.faults == [] and site.started == []


def test_after_a_no_those_typed_as_is_go_on_up_to_the_first_that_needs_the_director(site: Held) -> None:
    first, second, third = site.stop_with((A, True), (B, False), ("sit down", True), rendering=("pour", True))[1:]
    rt = site.launch(director=False)
    try:
        assert rt.resume_restored_queue() is True
        rt._deliver(GpuWorkerObserved("ready"))  # noqa: SLF001
        _nothing_started(rt, [first, second, third])  # the question is open
        assert rt.answer_length_question(False) is None
        _published(rt, first)
        rt.wait_until(lambda s: s.active is None, TIMEOUT)
        _nothing_started(rt, [second, third])
        assert site.rendered() == ["pour", A]
        rt.remove_queued(second)  # a way out without the director
        _published(rt, third)
    finally:
        rt.close()
    assert rt.faults == [] and site.started == []


def test_an_answer_about_the_length_does_not_send_what_needs_the_missing_director(site: Held) -> None:
    waiting = site.stop_with((A, False), (B, True))
    rt = site.launch(length=False, director=False)
    try:
        assert rt.resume_restored_queue() is True
        rt.decline_length(rt.snapshot().epoch)  # as a new direction's No does
        _nothing_started(rt, waiting)
        assert rt.length_question()["operation"] == dl.DIRECTOR  # what is left to answer
        view = rt.answer_length_question(True)
        assert view["operation"] == dl.DIRECTOR and rt.downloads.wait_idle(TIMEOUT)
        for revision in waiting:
            _published(rt, revision)
    finally:
        rt.close()
    assert rt.faults == [] and len(site.started) == 1


def test_editing_the_direction_that_needs_the_director_lets_the_queue_go_on(site: Held) -> None:
    first, second = site.stop_with((A, False), (B, True))
    rt = site.launch(director=False)
    try:
        assert rt.resume_restored_queue() is True
        edited = rt.edit_queued(first, "pour the water", direct=True)  # nothing needs the director any more
        _published(rt, edited)
        _published(rt, second)
        assert rt.length_question() is None and site.rendered() == ["pour the water", B]
    finally:
        rt.close()
    assert rt.faults == [] and site.started == []


def test_removing_the_direction_that_needs_the_director_lets_the_queue_go_on_with_the_question_open(
        site: Held) -> None:  # fmt: skip
    first, second = site.stop_with((A, False), (B, True))
    rt = site.launch(director=False)
    try:
        assert rt.resume_restored_queue() is True
        rt.remove_queued(first)  # nothing needs the director any more
        _published(rt, second)
        assert rt.length_question() is None and site.rendered() == [B]
    finally:
        rt.close()
    assert rt.faults == [] and site.started == []


def test_a_new_direction_typed_as_is_waits_behind_the_one_that_needs_the_director_and_the_queue_says_so(
        site: Held) -> None:  # fmt: skip
    (first,) = site.stop_with((A, False))
    rt = site.launch(director=False)
    try:
        assert rt.resume_restored_queue() is True
        question = rt.length_question()
        assert rt.queue_wait() == {"text": "The direction waits for your answer about a model that is not downloaded.",
                                   "action": "Answer", "question": question}  # fmt: skip
        rt.answer_length_question(False)
        new = rt.submit_instruction("sit down", direct=True)
        _nothing_started(rt, [first, new])
        assert rt.length_question() is None  # not asked again by itself, but offered
        wait = rt.queue_wait()
        assert wait["text"] == (f"The directions wait for the director: “{A}” needs it, and its model is not "
                                "downloaded. Download it, or remove that direction (Stop clears them all).")  # fmt: skip
        assert wait["action"] == "Download the director" and wait["question"]["operation"] == dl.DIRECTOR
        assert rt.answer_length_question(True)["operation"] == dl.DIRECTOR and rt.downloads.wait_idle(TIMEOUT)
        _published(rt, first)
        _published(rt, new)
        assert rt.queue_wait() is None and site.rendered() == [A, "sit down"]
    finally:
        rt.close()
    assert rt.faults == []


def test_a_rerun_that_needs_the_declined_director_names_stop_and_keeps_no_job_away(site: Held) -> None:
    """It is not in the line (W63: it keeps no job from the GPU), so it cannot be removed alone."""
    (cut,) = site.stop_with(rendering=(A, False))
    rt = site.launch(director=False)
    try:
        assert rt.resume_restored_queue() is True and rt.recovery.reruns == (cut,)
        rt.answer_length_question(False)
        assert rt.training_busy_reason() is None and rt.snapshot().pending_revision is None
        assert rt.queue_wait()["text"].endswith(
            "Download it, or press Stop: that direction was cut off when the app closed and is made again first.")
        assert rt.clear_queue("stop") == 1 and rt.queue_wait() is None
        assert rt.store.load_record(cut).queue == {"interrupted": "restart", "cleared": "stop"}
    finally:
        rt.close()
    assert rt.faults == []


def test_a_director_that_is_downloaded_but_does_not_start_can_be_started_again(site: Held, monkeypatch) -> None:
    """Nothing is left to download, so no question can be asked: the queue's own line is the way on."""
    (first,) = site.stop_with((A, False))
    rt = site.launch(director=False)
    start = rt.start_director

    def broken():  # noqa: ANN202
        raise RuntimeError("no such port")

    rt.start_director = broken
    try:
        assert rt.resume_restored_queue() is True
        rt.answer_length_question(True)
        assert rt.downloads.wait_idle(TIMEOUT)
        _nothing_started(rt, [first])
        assert rt.length_question() is None and rt.queue_wait() == {
            "text": f"The direction waits for the director, which did not start: “{A}” needs it. Start it again, or "
                    "remove that direction (Stop clears them all).", "action": "Start the director",
            "question": None}  # fmt: skip
        with pytest.raises(SubmissionRejected, match="^the director's server could not be started; try again"):
            rt.answer_length_question(True)
        rt.start_director = start
        assert rt.answer_length_question(True) is None
        _published(rt, first)
    finally:
        rt.close()
    assert rt.faults == []


# --- closing and starting again, and a job on the GPU ------------------------------------------------------------------


def test_a_held_queue_comes_back_whole_at_every_later_launch(site: Held) -> None:
    """Its re-run too: it was planned only by the launch that marked the direction interrupted."""
    cut, waiting = site.stop_with((B, True), rendering=(A, True))
    for _ in range(3):
        rt = site.launch(length=False)
        try:
            assert rt.recovery.reruns == (cut,) and rt.recovery.waiting == (waiting,)
            assert rt.resume_restored_queue() is True
            rt.refresh_prompts()
            _nothing_started(rt, [waiting])
            assert rt.training_busy_reason().startswith("directions are waiting in the queue")
        finally:
            rt.close()
    rt = site.launch(length=False)
    try:
        assert rt.resume_restored_queue() is True
        rt.answer_length_question(False)
        _published(rt, waiting)
        assert site.rendered() == [A, B]
    finally:
        rt.close()
    rt = site.launch()
    try:  # each once: nothing of it comes back
        assert rt.recovery.reruns == () and rt.recovery.waiting == () and rt.resume_restored_queue() is False
    finally:
        rt.close()


def test_a_redo_made_meanwhile_keeps_the_rerun_and_a_later_segment_ends_it(site: Held) -> None:
    (cut,) = site.stop_with(rendering=(A, True))
    rt = site.launch(length=False)
    try:
        assert rt.resume_restored_queue() is True and rt.training_busy_reason() is None  # (W63: no job is kept away)
        _published(rt, rt.submit_redo(site.segment.slot_id, "set the table slowly", direct=True))
    finally:
        rt.close()
    rt = site.launch(length=False)
    try:
        assert rt.recovery.reruns == (cut,)
        assert rt.resume_restored_queue() is True
        rt.answer_length_question(False)
        rt.wait_until(lambda s: s.active is None and site.rendered() == [A], TIMEOUT)
    finally:
        rt.close()


@pytest.mark.parametrize("round_", range(20))
def test_a_queue_released_while_a_job_holds_the_gpu_goes_on_once_whatever_comes_between(site: Held, round_: int) -> None:
    """W63's deferred release. Events arrive on another thread exactly while the job gives the GPU back."""
    cut, waiting = site.stop_with((B, True), rendering=(A, True))
    rt = site.launch(length=False)
    try:
        assert rt.resume_restored_queue() is True
        epoch = rt.snapshot().epoch
        with rt._lock:  # noqa: SLF001 - a job took the GPU before the direction waited (only its re-run did)
            rt._gpu.refusal, refusal = (lambda work, **kw: None), rt._gpu.refusal  # noqa: SLF001
            hold = rt.pause_renders(HELD_BY)
            rt._gpu.refusal = refusal  # noqa: SLF001
        EVENTS["the GPU worker's state"](site, rt)
        _nothing_started(rt, [waiting])
        with pytest.raises(SubmissionRejected, match="Rendering is paused"):
            rt.decline_length(epoch)
        install(site.settings, "duration-head")  # its model arrives: it may go on by itself
        assert rt.length_question() is None and rt._length_release_due  # noqa: SLF001
        assert rt.queue_wait() == {"text": f"The queue waits for the GPU and then goes on by itself. {HELD_BY}",
                                   "action": None, "question": None}  # fmt: skip
        EVENTS["another bundle, or a LoRA strength"](site, rt)
        _nothing_started(rt, [waiting])
        assert site.renderer.requests == []
        ready = threading.Barrier(2)

        def events() -> None:
            ready.wait(TIMEOUT)
            for name in ("the GPU worker's state", "another bundle, or a LoRA strength", "an actor was given a LoRA"):
                EVENTS[name](site, rt)

        other = threading.Thread(target=events, daemon=True)
        other.start()
        ready.wait(TIMEOUT)
        rt.resume_renders(hold)
        rt._release_length_hold()  # noqa: SLF001 - late, as a download's end may be
        other.join(TIMEOUT)
        _published(rt, waiting)
        rt.wait_until(lambda s: s.pending_revision is None and s.active is None, TIMEOUT)
        assert site.rendered() == [A, B]
    finally:
        rt.close()
    assert rt.faults == []
