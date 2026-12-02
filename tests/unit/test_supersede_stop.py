"""A new starting picture stops the render of the scene it replaces (post-S13 W47), and its other GPU work (W47s).

The Owner's decision of 2026-11-29: "I would let queued renders finish their work unless the task is for the current
item, then interrupt it to let the replacement start." The real coordinator and runtime, a fake renderer whose render
can be stopped (as the GPU client's can) and fake media whose packaging and publish can be held. Waits use the fakes'
and the runtime's own signals (no sleeps).

W47s: the replaced scene's video-model previews and end pictures (keyframe edits, storyboard beat pictures) are for it
too: dropped while they wait, a running preview cancelled per step, a running image-model edit finished and its picture
discarded. Work for the scene about to start runs to its end.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest

import i_am_the_director_now.domain.storyboard as sb
from i_am_the_director_now.application.runtime import SceneRuntime, SubmissionRejected
from i_am_the_director_now.application.runtime_keyframes import REPLACED
from i_am_the_director_now.domain.types import EpochStatus, Phase
from i_am_the_director_now.inference.client import RenderCancelled

from .test_keyframe_gpu_exclusion import _running
from .test_keyframes import SIZE, KeyframeRig, _scene
from .test_scene_runtime import GPU, LEGACY, SEED, TIMEOUT, FakeDirector, FakeMedia, FakeRenderer
from .test_storyboard_pictures import HeldStills, PictureRig

BUSY_SEGMENT = "a segment is being made; start this when it is published"
PAUSE = "Rendering is paused while Wren's LoRA trains (about 20 min); new segments start after it."
REASON = "superseded by a new starting image"


class StoppableRenderer(FakeRenderer):
    """A renderer whose render can be stopped, as ``GpuWorkerClient.cancel`` stops one: a held render waits for its
    mode to be opened or for its stop (then it raises :class:`RenderCancelled`); a render stopped before it was
    called is refused without rendering."""

    def __init__(self) -> None:
        super().__init__()
        self.cancels: list[tuple[str, bool]] = []  # (job id, whether its render was in flight)
        self.stopped: list[str] = []  # renders that ended stopped
        self.entered: list[str] = []  # held renders that started waiting
        self.called: list[str] = []  # every render the runtime called, stopped or not
        self._stops: set[str] = set()
        self._inflight: set[str] = set()
        self._held: dict[str, bool] = {}
        self._modes: dict[str, str] = {}
        self._cv = threading.Condition()

    def hold(self, mode: str) -> None:
        with self._cv:
            self._held[mode] = True

    def open(self, mode: str) -> None:
        with self._cv:
            self._held[mode] = False
            self._cv.notify_all()

    def cancel(self, job_id: str) -> bool:
        with self._cv:
            reached = job_id in self._inflight
            self._stops.add(job_id)
            self.cancels.append((job_id, reached))
            self._cv.notify_all()
        return reached

    def wait_entered(self, mode: str) -> str:
        """The job id of the first held render of ``mode`` once it waits."""
        with self._cv:
            assert self._cv.wait_for(lambda: any(j for j, m in self._modes.items() if m == mode and j in self.entered),
                                     TIMEOUT)  # fmt: skip
            return next(j for j in self.entered if self._modes[j] == mode)

    def render(self, request, *, timeout_s, on_progress=None):  # noqa: ANN001, ANN201
        job = request.job_id
        with self._cv:
            self._modes[job] = request.mode
            self.called.append(job)
            if job in self._stops:
                self.stopped.append(job)
                raise RenderCancelled(f"job {job} was cancelled before it was sent")
            self._inflight.add(job)
            if len(self._inflight) > 1:
                self.overlaps += 1
        try:
            with self._cv:
                if self._held.get(request.mode):
                    self.entered.append(job)
                    self._cv.notify_all()
                    assert self._cv.wait_for(lambda: not self._held.get(request.mode) or job in self._stops, TIMEOUT)
                    if job in self._stops:
                        self.stopped.append(job)
                        raise RenderCancelled(f"CANCELLED: job {job} was cancelled")
            return super().render(request, timeout_s=timeout_s, on_progress=on_progress)
        finally:
            with self._cv:
                self._inflight.discard(job)


class HeldMedia(FakeMedia):
    """Fake media whose packaging, motion prefix and publish can be held (``hold_*`` Events; ``*_entered`` say it)."""

    def __init__(self, root: Path) -> None:
        super().__init__(root)
        self.hold_package: threading.Event | None = None
        self.package_entered = threading.Event()
        self.hold_prefix: threading.Event | None = None
        self.prefix_entered = threading.Event()
        self.on_publish = None  # called with the bundle id inside the publish (the runtime lock held)

    def package(self, request, result, direction):  # noqa: ANN001, ANN201
        if self.hold_package is not None:
            self.package_entered.set()
            assert self.hold_package.wait(TIMEOUT)
        return super().package(request, result, direction)

    def motion_prefix(self, anchor, anchor_sha256):  # noqa: ANN001, ANN201
        if self.hold_prefix is not None:
            self.prefix_entered.set()
            assert self.hold_prefix.wait(TIMEOUT)
        return super().motion_prefix(anchor, anchor_sha256)

    def publish(self, staging_dir, bundle_id):  # noqa: ANN001, ANN201
        hook, self.on_publish = self.on_publish, None
        if hook is not None:
            hook(bundle_id)
        return super().publish(staging_dir, bundle_id)


@pytest.fixture
def rig(tmp_path):  # noqa: ANN001, ANN201
    images = tmp_path / "images"
    images.mkdir()
    for name in ("table", "kitchen", "garden"):
        (images / f"{name}.png").write_bytes(f"pixels of {name}".encode())
    renderer, media = StoppableRenderer(), HeldMedia(tmp_path / "media")
    runtime = SceneRuntime(director=FakeDirector(), renderer=renderer, media=media, gpu_bundle_id=GPU,
                           fixed_length=LEGACY)  # fmt: skip
    yield runtime, renderer, media, images
    renderer.open("continuation")
    for gate in (media.hold_package, media.hold_prefix):
        if gate is not None:
            gate.set()
    runtime.close()
    assert runtime.faults == [] and renderer.overlaps == 0


def _published_bundles(runtime: SceneRuntime) -> list[str]:
    return [e.data["bundle_id"] for e in runtime.events_after(0) if e.kind == "bundle.published"]


def _superseded_event(runtime: SceneRuntime, revision: int) -> dict:
    phases = [e.data for e in runtime.events_after(0) if e.kind == "revision.phase" and e.revision == revision]
    assert phases[-1]["phase"] == "superseded", phases
    return phases[-1]


def _scene_with_a_render_in_flight(runtime, renderer, images):  # noqa: ANN001, ANN202
    """An image-only scene whose first direction renders (held): its revision and job id."""
    runtime.wait_for_revision(runtime.submit_seed(images / "table.png"), TIMEOUT)
    renderer.hold("continuation")
    ra = runtime.submit_instruction("set the table")
    return ra, renderer.wait_entered("continuation")


def test_a_new_starting_picture_stops_the_render_of_the_scene_it_replaces(rig) -> None:  # noqa: ANN001
    """An interrupt mid-render: stopped at once (never let run to its end), nothing of it published, its staging gone,
    the records and the database consistent, and the replacement's opening rendered and published after it."""
    runtime, renderer, media, images = rig
    ra, job = _scene_with_a_render_in_flight(runtime, renderer, images)
    first_bundles = _published_bundles(runtime)
    r_new = runtime.submit_seed(images / "kitchen.png", SEED, direct=True)
    assert renderer.cancels == [(job, True)]  # in the scene start's own step
    opening = runtime.wait_for_revision(r_new, TIMEOUT)
    assert opening.status is Phase.PUBLISHED and opening.epoch == 2
    assert renderer.stopped == [job] and renderer._held["continuation"]  # noqa: SLF001 - never let through
    # The replacement's render started only after the stop: one render at a time, in that order.
    assert renderer.called == [job, opening.job_id]
    # Nothing of the stopped render was published; its staging went with the discard.
    assert _published_bundles(runtime) == [*first_bundles, opening.result.bundle_id]
    assert not (media.staging_root / job).exists()
    assert sorted(p.name for p in media.published_root.iterdir()) == sorted(_published_bundles(runtime))
    events = runtime.events_after(0)
    discarded = [e for e in events if e.kind == "job.discarded" and e.data["job_id"] == job]
    assert len(discarded) == 1 and discarded[0].data["stage"] == "render"
    assert _superseded_event(runtime, ra)["stopped"] == "render"
    # The record and the database agree: superseded, not failed, no half-published bundle.
    record = runtime.store.load_record(ra)
    assert record.status is Phase.SUPERSEDED and record.error is None and record.result.bundle_id is None
    assert runtime.store.session(1).head_bundle_id == first_bundles[0]  # epoch 1 keeps its committed head
    snap = runtime.snapshot()
    assert snap.epoch == 2 and snap.epoch_status is EpochStatus.READY and snap.active is None
    assert runtime.wait_reclaimed()
    assert not (media.staging_root / job).exists()


def test_a_scene_start_during_packaging_lets_it_end_and_publishes_nothing_of_it(rig) -> None:  # noqa: ANN001
    """The publish window, side one: past its render (packaging) the transaction is not stopped (it is short); the
    packaged result arrives after the scene start and is discarded with its staging: nothing of it is published."""
    runtime, renderer, media, images = rig
    runtime.wait_for_revision(runtime.submit_seed(images / "table.png"), TIMEOUT)
    first_bundles = _published_bundles(runtime)
    media.hold_package = threading.Event()
    ra = runtime.submit_instruction("set the table")
    assert media.package_entered.wait(TIMEOUT)
    job = runtime.snapshot().active.job_id
    r_new = runtime.submit_seed(images / "kitchen.png", SEED, direct=True)
    assert renderer.cancels == []  # nothing to stop: its render is done
    assert "stopped" not in _superseded_event(runtime, ra)
    media.hold_package.set()
    opening = runtime.wait_for_revision(r_new, TIMEOUT)
    assert opening.status is Phase.PUBLISHED
    assert _published_bundles(runtime) == [*first_bundles, opening.result.bundle_id]
    assert not (media.staging_root / job).exists()
    assert any(e.kind == "job.discarded" and e.data["job_id"] == job and e.data["stage"] == "package"
               for e in runtime.events_after(0))  # fmt: skip
    assert runtime.store.load_record(ra).status is Phase.SUPERSEDED


def test_a_scene_start_during_the_publish_waits_for_it_and_the_publish_wins(rig) -> None:  # noqa: ANN001
    """The publish window, side two: the publish (verify, ready manifest, rename) and its commit run inside the
    runtime lock in one step, so a scene start asked meanwhile waits for both: the segment is published and committed
    whole as its scene's head, then the new scene starts; nothing is stopped and nothing is half published."""
    runtime, renderer, media, images = rig
    runtime.wait_for_revision(runtime.submit_seed(images / "table.png"), TIMEOUT)
    seeded: list = []
    starter = threading.Thread(target=lambda: seeded.append(runtime.submit_seed(images / "kitchen.png", SEED,
                                                                                direct=True)))  # fmt: skip

    def publishing(bundle_id: str) -> None:
        assert runtime._lock._is_owned()  # noqa: SLF001 - the publish runs inside the critical section
        starter.start()  # the scene start asks now: it waits for the lock

    media.on_publish = publishing
    ra = runtime.submit_instruction("set the table")
    published = runtime.wait_for_revision(ra, TIMEOUT)
    starter.join(TIMEOUT)
    assert not starter.is_alive() and len(seeded) == 1
    opening = runtime.wait_for_revision(seeded[0], TIMEOUT)
    assert published.status is Phase.PUBLISHED and opening.status is Phase.PUBLISHED
    assert renderer.cancels == []
    events = runtime.events_after(0)
    seq_published = next(e.seq for e in events if e.kind == "bundle.published" and e.revision == ra)
    seq_epoch = next(e.seq for e in events if e.kind == "scene.epoch" and e.epoch == 2)
    assert seq_published < seq_epoch
    assert runtime.store.session(1).head_bundle_id == published.result.bundle_id  # committed whole, then superseded
    assert (media.published_root / published.result.bundle_id / "action.mp4").is_file()


def test_the_replaced_scenes_queued_directions_are_dropped_and_never_rendered(rig) -> None:  # noqa: ANN001
    """Queued work of the replaced scene: every waiting direction (director-made or direct) is cleared, none renders;
    the replacement's opening is the next render after the stopped one."""
    runtime, renderer, media, images = rig
    ra, job = _scene_with_a_render_in_flight(runtime, renderer, images)
    rb = runtime.submit_instruction("pour the wine")
    rc = runtime.submit_instruction("light the candles", direct=True)
    r_new = runtime.submit_seed(images / "kitchen.png")  # image only: its anchor is staged, nothing renders
    opening = runtime.wait_for_revision(r_new, TIMEOUT)
    assert opening.status is Phase.PUBLISHED and opening.epoch == 2
    for revision in (rb, rc):
        record = runtime.store.load_record(revision)
        assert record.status is Phase.SUPERSEDED and record.queue == {"cleared": "new_scene"}
    assert renderer.called == [job] and renderer.stopped == [job]  # neither waiting direction rendered
    cleared = [e for e in runtime.events_after(0) if e.kind == "queue.changed" and e.data.get("change") == "cleared"]
    assert cleared[-1].data["reason"] == "new_scene" and set(cleared[-1].data["revisions"]) == {rb, rc}


def test_a_render_stopped_before_it_reached_the_renderer_is_never_sent(rig) -> None:  # noqa: ANN001
    """The stop can land while the render's step prepares (its motion prefix, its length): the request never goes to
    the renderer; the GPU goes straight to the replacement."""
    runtime, renderer, media, images = rig
    runtime.wait_for_revision(runtime.submit_seed(images / "table.png", SEED, direct=True), TIMEOUT)
    media.hold_prefix = threading.Event()
    ra = runtime.submit_instruction("set the table")
    assert media.prefix_entered.wait(TIMEOUT)
    job = runtime.snapshot().active.job_id
    r_new = runtime.submit_seed(images / "kitchen.png", SEED, direct=True)
    assert renderer.cancels == [(job, False)]  # not in flight yet
    media.hold_prefix.set()
    opening = runtime.wait_for_revision(r_new, TIMEOUT)
    assert opening.status is Phase.PUBLISHED
    assert job not in renderer.called  # never sent
    assert runtime.store.load_record(ra).status is Phase.SUPERSEDED
    assert not runtime._stopped  # noqa: SLF001 - forgotten once its outcome was delivered


def test_a_replacement_while_a_training_or_a_starting_image_holds_the_gpu_is_refused_as_before(rig) -> None:  # noqa: ANN001
    """An exclusive job holds the GPU (nothing renders then): the new scene is refused with its reason, nothing is
    stopped. And while a render is being stopped and the replacement waits, the GPU stays busy for an exclusive job
    (no gap opens between the stopped render and the replacement)."""
    runtime, renderer, media, images = rig
    runtime.wait_for_revision(runtime.submit_seed(images / "table.png"), TIMEOUT)
    hold = runtime.pause_renders(PAUSE)
    with pytest.raises(SubmissionRejected) as refused:
        runtime.submit_seed(images / "kitchen.png", SEED, direct=True)
    assert str(refused.value) == PAUSE and renderer.cancels == []
    assert runtime.snapshot().epoch == 1
    runtime.resume_renders(hold)

    renderer.hold("continuation")
    ra = runtime.submit_instruction("set the table")
    job = renderer.wait_entered("continuation")
    assert runtime.training_busy_reason() == BUSY_SEGMENT
    renderer.hold("seeded_opening")  # the replacement's render waits too, so the GPU is never free in between
    r_new = runtime.submit_seed(images / "kitchen.png", SEED, direct=True)
    assert runtime.training_busy_reason() == BUSY_SEGMENT
    with pytest.raises(SubmissionRejected, match="a segment is being made"):
        runtime.pause_renders(PAUSE)
    opening_job = renderer.wait_entered("seeded_opening")
    assert renderer.stopped == [job] and runtime.training_busy_reason() == BUSY_SEGMENT
    renderer.open("seeded_opening")
    assert runtime.wait_for_revision(r_new, TIMEOUT).status is Phase.PUBLISHED
    assert runtime.training_busy_reason() is None
    assert renderer.called == [job, opening_job] and runtime.store.load_record(ra).status is Phase.SUPERSEDED


def test_a_preview_for_the_next_scene_is_not_stopped_and_runs_to_its_end(tmp_path) -> None:  # noqa: ANN001
    """GPU work not tied to the replaced scene runs to its end: a video-model preview of the next scene's opening,
    waiting on the GPU lane behind the replaced scene's render, is not stopped; only the render is. It renders whole,
    then the replacement's opening."""
    rig = KeyframeRig(tmp_path)
    rig.renderer = renderer = StoppableRenderer()
    rt = rig.start()
    try:
        _scene(rig)
        renderer.hold("continuation")
        ra = rt.submit_instruction("she stands up")
        job = renderer.wait_entered("continuation")
        preview = rt.start_keyframe_preview("he waves", opening=True, image=rig.image)
        _running(rt, preview["id"], "waiting")  # on the GPU lane, behind the render
        r_new = rt.submit_seed(rig.image, SEED, direct=True)
        assert renderer.cancels == [(job, True)]
        done = rt.wait_keyframe_job(preview["id"], TIMEOUT)
        assert done["state"] == "done", done  # rendered whole, never stopped
        opening = rig.published(r_new)
        preview_job = next(j for j in renderer.called if j.startswith("preview-"))
        assert renderer.called[-3:] == [job, preview_job, opening.job_id]
        assert renderer.stopped == [job] and rt.store.load_record(ra).status is Phase.SUPERSEDED
    finally:
        renderer.open("continuation")
        rt.close()
    assert rt.faults == []


def test_the_worker_honours_a_cancel_only_at_a_step_or_a_phase_start_never_inside_a_model_load() -> None:
    """The worker's check points: a cancel taken off stdin (never queued for the serve loop) stops its render at the
    next finished step or phase start; the ``loading`` progress (a model unit being filled) never raises, so a stop
    never leaves a model half filled; another job's cancel changes nothing."""
    import io

    from i_am_the_director_now.inference import protocol, worker
    from i_am_the_director_now.inference.engine import RenderCancelled as EngineCancelled
    from i_am_the_director_now.inference.protocol import CancelRequest

    out = io.BytesIO()
    w = worker.Worker(engine=None, out=worker.ProtocolOut(out), generation=1, roots=())  # type: ignore[arg-type]
    assert w.intercept(protocol.encode(CancelRequest("job_0007"))) is True
    assert w.intercept(protocol.encode(protocol.ShutdownRequest())) is False  # left for the serve loop
    assert w.intercept(b'{"type":"cancel", broken\n') is False  # a malformed line is the serve loop's to refuse
    w._progress("job_0008", "diffusion", 1, 11, check=True)  # another job: goes on  # noqa: SLF001
    w._progress("job_0007", "loading", check=True)  # inside a model fill: never stopped there  # noqa: SLF001
    with pytest.raises(EngineCancelled):
        w._progress("job_0007", "diffusion", 3, 11, check=True)  # noqa: SLF001
    with pytest.raises(EngineCancelled):
        w._progress("job_0007", "decode", check=True)  # noqa: SLF001
    sent = [protocol.decode_worker_message(line) for line in out.getvalue().splitlines(keepends=True)]
    assert [(m.job_id, m.phase, m.step) for m in sent] == [("job_0008", "diffusion", 1), ("job_0007", "loading", None),
                                                           ("job_0007", "diffusion", 3), ("job_0007", "decode", None)]
    assert EngineCancelled("x").code == "CANCELLED" and not EngineCancelled("x").fatal


# --- W47s: the replaced scene's previews and end pictures -----------------------------------------------------------


def _keyframe_rig(tmp_path: Path) -> tuple[KeyframeRig, StoppableRenderer, HeldStills]:
    rig = KeyframeRig(tmp_path, stills_=HeldStills())
    rig.renderer = renderer = StoppableRenderer()
    rig.start()
    return rig, renderer, rig.stills


def _preview_id(rt: SceneRuntime, job_id: str) -> str:
    return rt._keyframe_jobs[job_id].preview_id  # noqa: SLF001 - the folder the preview renders into


def _replaced(rt: SceneRuntime, job_id: str) -> None:
    done = rt.wait_keyframe_job(job_id, TIMEOUT)
    assert done["state"] == "failed" and done["error"] == REPLACED and done["result"] is None, done


def _work_left(rig: KeyframeRig) -> list[str]:
    work = rig.keyframes_root / "work"
    return [] if not work.exists() else [p.name for p in work.iterdir()]


def test_the_replaced_scenes_waiting_preview_and_end_picture_are_dropped_and_the_next_scenes_preview_runs(tmp_path) -> None:  # noqa: ANN001
    """Waiting on the GPU lane behind the replaced scene's render: its video-model preview and its end picture are
    dropped (never rendered, never edited, their folders gone); a preview for the scene about to start runs whole, as in
    W47; then the replacement's opening."""
    rig, renderer, stills = _keyframe_rig(tmp_path)
    rt = rig.runtime
    try:
        _scene(rig)
        renderer.hold("continuation")
        ra = rt.submit_instruction("she stands up")
        job = renderer.wait_entered("continuation")
        edit = rt.start_keyframe_edit("last", "she stands by the window")
        old_preview = rt.start_keyframe_preview("she sits down", direct=True)
        next_preview = rt.start_keyframe_preview("he waves", opening=True, image=rig.image)
        for waiting in (edit["id"], old_preview["id"], next_preview["id"]):
            _running(rt, waiting, "waiting")  # on the GPU lane (or on its way), behind the render
        old_pid = _preview_id(rt, old_preview["id"])
        edits_before = len(stills.jobs)
        r_new = rt.submit_seed(rig.image, SEED, direct=True)
        assert renderer.cancels[0] == (job, True)  # the segment, as in W47
        assert (f"preview-{old_pid}", False) in renderer.cancels  # not in flight: never sent later
        _replaced(rt, edit["id"])
        _replaced(rt, old_preview["id"])
        assert rt.wait_keyframe_job(next_preview["id"], TIMEOUT)["state"] == "done"  # for the next scene: run whole
        opening = rig.published(r_new)
        assert f"preview-{old_pid}" not in renderer.called and len(stills.jobs) == edits_before  # neither ran
        next_job = f"preview-{_preview_id(rt, next_preview['id'])}"
        assert renderer.called[-3:] == [job, next_job, opening.job_id]
        assert not (rig.keyframes_root / "previews" / old_pid).exists() and _work_left(rig) == []
        assert rt.store.load_record(ra).status is Phase.SUPERSEDED
        assert rt.training_busy_reason() is None  # no claim of the dropped work is left on the GPU
    finally:
        renderer.open("continuation")
        rt.close()
    assert rt.faults == [] and renderer.overlaps == 0


def test_a_running_preview_of_the_replaced_scene_is_cancelled_per_step_and_nothing_of_it_is_kept(tmp_path) -> None:  # noqa: ANN001
    """A video-model preview of the replaced scene renders: it is cancelled the W47 way (its render raises at the next
    step, the worker keeps its models), its folder goes, the page sees it stopped, and the replacement renders next."""
    rig, renderer, _ = _keyframe_rig(tmp_path)
    rt = rig.runtime
    try:
        _scene(rig)
        renderer.hold("continuation")  # a preview of the next direction renders as a continuation
        preview = rt.start_keyframe_preview("she sits down", direct=True)
        render = renderer.wait_entered("continuation")
        pid = _preview_id(rt, preview["id"])
        assert render == f"preview-{pid}"
        r_new = rt.submit_seed(rig.image, SEED, direct=True)
        assert renderer.cancels == [(render, True)]  # in flight: the cancel line, at once, in the scene start
        _replaced(rt, preview["id"])
        opening = rig.published(r_new)
        assert renderer.stopped == [render] and renderer.called[-2:] == [render, opening.job_id]
        assert not (rig.keyframes_root / "previews" / pid).exists()
        assert rt.preview_file(pid) is None
    finally:
        renderer.open("continuation")
        rt.close()
    assert rt.faults == [] and renderer.overlaps == 0


def test_a_running_end_picture_of_the_replaced_scene_finishes_and_its_picture_is_kept_in_its_place(tmp_path) -> None:  # noqa: ANN001
    """An image-model edit (klein) of the replaced scene is not stoppable mid-way: it finishes (seconds); the
    replacement's opening renders after it. W86 (ruling C2, ADR 0033) changed this test on purpose: the picture is no
    longer discarded but kept in its place, the replaced scene's end-picture place (its result not used yet)."""
    rig, renderer, stills = _keyframe_rig(tmp_path)
    rt = rig.runtime
    try:
        first = _scene(rig)
        drafts = rig.keyframes_root / "drafts"
        before = set() if not drafts.exists() else {p.name for p in drafts.iterdir()}
        stills.hold = threading.Event()
        edit = rt.start_keyframe_edit("last", "she stands by the window")
        _running(rt, edit["id"], "editing")
        r_new = rt.submit_seed(rig.image, SEED, direct=True)
        assert rt.keyframe_job(edit["id"])["state"] == "editing"  # klein is not stopped mid-way
        stills.hold.set()
        done = rt.wait_keyframe_job(edit["id"], TIMEOUT)
        assert done["state"] == "done" and done["result"] is not None, done
        opening = rig.published(r_new)
        assert len(stills.jobs) == 1 and renderer.cancels == []
        assert opening.status is Phase.PUBLISHED
        rt.wait_reclaimed()
        rt.collect_media("test")
        after = set() if not drafts.exists() else {p.name for p in drafts.iterdir()}
        assert after == before | {done["result"]["id"]} and _work_left(rig) == []  # kept, its work folder gone
        place = sb.place_of(rt.store.load_storyboard(sb.scene_scope(first.epoch)))
        assert place["result"] == done["result"]["id"] and place["asked"]["description"] == "she stands by the window"
        assert rt.end_picture_view("scene")["result"] is None  # the new scene's place is its own
    finally:
        if stills.hold is not None:
            stills.hold.set()
        rt.close()
    assert rt.faults == []


def test_a_keyframe_job_asked_for_a_scene_that_was_replaced_meanwhile_is_refused(tmp_path) -> None:  # noqa: ANN001
    """An edit asked for a scene (a storyboard picture names its scene) after a new starting picture replaced it starts
    nothing: refused with the same plain reason, its work folder gone."""
    rig, _, stills = _keyframe_rig(tmp_path)
    rt = rig.runtime
    try:
        first = _scene(rig)
        rig.published(rt.submit_seed(rig.image, SEED, direct=True))
        with pytest.raises(SubmissionRejected) as refused:
            rt.start_keyframe_edit("last", "she stands by the window", scene_epoch=first.epoch)
        assert str(refused.value) == REPLACED and stills.jobs == [] and _work_left(rig) == []
    finally:
        rt.close()
    assert rt.faults == []


def test_the_replaced_scenes_storyboard_pictures_stop_and_the_new_scenes_storyboard_goes_on(tmp_path) -> None:  # noqa: ANN001
    """The replaced scene's storyboard: beat 1's end picture is being made (klein finishes it), beat 2's waits for it
    (dropped: never made). The new scene's storyboard picture, behind them on the lane, is made. W86 (ruling C2, ADR
    0033) changed this test on purpose: beat 1's picture, whose edit already ran, is no longer let go: it becomes beat
    1's end picture in the replaced scene's storyboard."""
    rig = PictureRig(tmp_path)
    rt = rig.start()
    try:
        first = rig.published(rt.submit_seed(rig.image, "she waves"))
        view = rt.add_beat("scene", text="she sits down")
        a = view["beats"][0]["id"]
        b = rt.add_beat("scene", text="she stands up again")["beats"][1]["id"]
        rt.set_storyboard_start(size=SIZE, image=rig.real)
        c = rt.add_beat("new", text="he walks in", size=SIZE)["beats"][0]["id"]
        rig.stills.hold = threading.Event()
        rt.make_beat_picture("scene", a)
        rt.make_beat_picture("scene", b)
        rt.make_beat_picture("new", c, size=SIZE)
        deadline = time.monotonic() + TIMEOUT

        def ready() -> bool:  # beat 1's edit is in klein, beat 2's request waits for it
            edit = rt._beat_pictures[a].job_id  # noqa: SLF001
            waiting = rt.storyboard_view("scene")["beats"][1]["picture"] or {}
            return edit is not None and rt.keyframe_job(edit)["state"] == "editing" and waiting.get("after") == 1

        while not ready():
            assert time.monotonic() < deadline, rt.storyboard_view("scene")
            with rt._changed:  # noqa: SLF001 - the runtime's own signal
                rt._changed.wait(0.05)  # noqa: SLF001
        r_new = rt.submit_seed(rig.image, SEED, direct=True)
        assert set(rt._beat_pictures) == {a, c}  # noqa: SLF001 - beat 2's request is gone; beat 1's edit runs on
        rig.stills.hold.set()
        assert rt.wait_beat_picture(c, TIMEOUT)["state"] == "made"  # the new scene's storyboard goes on
        assert rt.wait_beat_picture(a, TIMEOUT)["state"] == "made"
        rig.published(r_new)
        rt.wait_reclaimed()
        rt.collect_media("test")
        old = sb.checked(rt.store.load_storyboard(sb.scene_scope(first.epoch)))
        kept = old["beats"][0].get("keyframe")
        assert kept is not None and old["beats"][1].get("keyframe") is None  # beat 1's picture kept; beat 2's never made
        assert (rig.keyframes_root / "drafts" / kept).is_dir()
        assert len(rig.stills.jobs) == 2  # beat 1 (finished, kept) and the new scene's; beat 2 never started
        assert rt.storyboard_view("new", size=SIZE)["beats"][0]["keyframe"] is not None
        assert rt.training_busy_reason() is None  # no claim of the stopped pictures is left on the GPU
    finally:
        if rig.stills.hold is not None:
            rig.stills.hold.set()
        rt.close()
    assert rt.faults == []
