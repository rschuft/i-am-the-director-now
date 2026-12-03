"""The one owner of GPU work (post-S13 W46a, the architecture pass's F2 (c)), and the runtime's GPU face.

The GPU does one thing at a time. :class:`GpuOwner` is the only place that decides what may use it, and it holds
everything that decision reads or changes:

* the GPU lane (its thread, its backlog, the item it runs): every GPU step runs there, in order, and every model
  the app loads for itself is loaded there;
* the hold of an exclusive job (a starting image or a LoRA training takes the whole GPU: the video worker is
  stopped for it) and its plain reason. The hold is an item of the lane (:class:`GpuHold`): the job starts once
  the lane reaches it, so whatever was on the lane before has ended, and it occupies the lane until the job gives
  the GPU back, so whatever comes after waits its turn;
* the GPU work outside the coordinator (keyframe edits, storyboard end pictures and video-model previews), each
  registered from the moment it is accepted until it ends, and the scene starts being prepared;
* early work (the image model loaded ahead of a keyframe edit while the GPU is idle);
* the restart after a worker crash, queued ahead of the re-run's render;
* how a picture's image model finds room beside the video worker, or takes its place (:meth:`GpuOwner.make_picture`;
  ADR 0031: on a small card one model at a time);
* that no model loads while another model's process may still be there, also one that could not be ended (ADR 0031;
  ``serving()`` and ``resident()`` only say whether a model can be used);
* the room check at each hand-over to video work (klein released unless the render fits beside it, always on a small
  card) and the hand-over of the whole GPU to an exclusive job.

It answers one question for every kind of GPU work (:class:`GpuWork`): may it start now, and if not, why
(:meth:`GpuOwner.refusal`). Renders, end pictures and previews take their turn on the lane, so only an exclusive job's
hold refuses them, at their submission and again in the locked step that accepts them (:meth:`GpuOwner.claim` is
that check and the registration in one step); an exclusive job needs the GPU free of everything else.
:meth:`GpuOwner.take` is the same rule's check and hold in one step. Once the app closes
(:meth:`GpuOwner.begin_close`), nothing new is accepted and nothing that waits on the lane loads a model.

:class:`GpuMixin` is the runtime's face of it (the methods the server, the jobs and the tests call).
"""

from __future__ import annotations

import enum
import itertools
import threading
import time
import uuid
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, TypeVar

import i_am_the_director_now.domain.lora_bindings as bindings
import i_am_the_director_now.application.scene_model as scene_models
from i_am_the_director_now.childproc import ProcessStuckError
from i_am_the_director_now.domain.coordinator import AppStopping, SubmissionRejected
from i_am_the_director_now.application.model_processes import APP_STOPPING as STOPPING
from i_am_the_director_now.application.runtime_ports import (
    ExclusiveGpuJobs,
    RendererPort,
    StartImagesPort,
    StillsPort,
    Unsupported,
    or_cannot,
)
from i_am_the_director_now.application.runtime_support import (
    GPU_HANDOFF_WAIT_S,
    GPU_LABELS,
    GPU_LOADING_IMAGE,
    GPU_RESTARTING,
    GPU_UNLOADING_VIDEO,
    _Lane,
    _PrepareGpu,
    _RestartGpu,
    _startup_log,
    clip_error,
)
from i_am_the_director_now import page_errors
from i_am_the_director_now.domain.types import SceneSnapshot, Step
from i_am_the_director_now.inference import recipe
from i_am_the_director_now.inference.protocol import Progress


T = TypeVar("T")
# User-facing (ADR 0031): whose process may still be there, and what did not load beside it: ``{what}`` is the other
# model (or the image model again), or a starting image's or a training's job.
NO_VIDEO = "the video model was not started"
NO_IMAGE = "the image model was not loaded"
NO_IMAGE_AGAIN = "it was not loaded again"  # the image model beside one of its own processes
NO_JOB = "this did not start"
KLEIN_STUCK = "the image model could not be unloaded, so {what}; restart the app"
WORKER_STUCK = "the video model could not be unloaded, so {what}; restart the app"
TRAINING_STUCK = "the training could not be ended, so {what}; restart the app"
NOT_PRELOADED = "the image model was not loaded early"
NOT_RELEASED = "the video worker could not release its optional parts"


class GpuWork(enum.Enum):
    """What may ask for the GPU."""

    RENDER = "render"  # a segment's render: a scene start, a direction, a redo, a retry (the coordinator's)
    SCENE_START = "scene start"  # a scene start being prepared, until its step is delivered (then it is a render)
    END_PICTURE = "end picture"  # an image-model edit: a keyframe edit or a storyboard beat's end picture
    PREVIEW = "preview"  # a video-model preview render (never published)
    START_IMAGE = "starting image"  # Fit or Generate: the whole GPU, the video worker stopped
    TRAINING = "training"  # an actor's LoRA training: the whole GPU, the video worker stopped


# Work that takes its turn on the GPU lane (only an exclusive job's hold refuses it), the part of it that is claimed
# (outside the coordinator), and work that needs the whole GPU.
SHARED = frozenset({GpuWork.RENDER, GpuWork.SCENE_START, GpuWork.END_PICTURE, GpuWork.PREVIEW})
CLAIMED = SHARED - {GpuWork.RENDER}
EXCLUSIVE = frozenset({GpuWork.START_IMAGE, GpuWork.TRAINING})

# The plain reasons (user-facing).
GPU_IN_USE = "The GPU is in use: {reason} Make the end picture or the preview again when it is done."
HELD = "another GPU job holds the GPU: {reason}"
BUSY_SEGMENT = "a segment is being made; start this when it is published"
BUSY_QUEUE = ("directions are waiting in the queue; start this when they are made, or press Stop in the queue to clear "
              "them")  # fmt: skip
BUSY_SCENE = "a scene is being started; start this when it is ready"
BUSY_PREVIEW = "a video-model preview is being made; start this when it is done"
BUSY_PICTURE = "an end picture is being made; start this when it is done"
BUSY_LANE = "the GPU is finishing other work; start this when it is done"
TRAINING_RUNS = "an actor's LoRA is training; wait for it to finish"
START_IMAGE_RUNS = "a starting image is being made; wait for it to finish"
NOT_GRANTED = "the GPU is still finishing other work, so this did not start; start it again when that is done"


@dataclass(eq=False)
class GpuHold:
    """An exclusive job's hold of the GPU: the token :meth:`GpuOwner.take` gives it, and its item on the GPU lane. Its
    flags change only under the runtime lock."""

    reason: str  # user-facing: why renders, end pictures and previews are refused meanwhile
    granted: bool = False  # the lane reached it: nothing else runs there until it is over
    over: bool = False  # given back, or not waited for any more: the lane passes it


class GpuHost(Protocol):
    """What the GPU owner reads of the runtime: the GPU's collaborators as they are now, and the scene."""

    renderer: RendererPort
    stills: StillsPort | None
    training: ExclusiveGpuJobs | None
    start_images: StartImagesPort | None
    device_free_gib: Callable[[], float | None]  # the device's free VRAM (GiB) now; None: unreadable
    host_memory: Callable[[], Any]  # W56: the computer's memory now (``host_memory.Memory``); None: unreadable

    @property
    def closed(self) -> bool: ...

    def snapshot(self) -> SceneSnapshot: ...

    def worker_loaded(self) -> bool:
        """Whether the running worker has rendered (its weights are filled); True when it cannot be told."""
        ...

    def video_mode(self, bundle_id: str) -> tuple[str, float]:
        """W56: the video worker's memory mode for ``bundle_id`` (``host_memory.FP8`` / ``NVFP4``) and the GiB it
        page-locks beyond the table's (an NVFP4 transformer's run-time LoRA factors)."""
        ...

    def four_bit_extra(self, bundle_id: str) -> float:
        """W59: the GiB an NVFP4 transformer would page-lock for ``bundle_id``'s LoRAs, were it picked instead."""
        ...


class GpuOwner:
    """The one owner of GPU work (see the module). Shares the runtime's lock: its state changes with the scene's."""

    def __init__(
        self,
        host: GpuHost,
        *,
        lock: Any,
        changed: threading.Condition,
        run: Callable[[Any], None],
        done: Callable[[Any], None],
        fault: Callable[[str], None],
        indicator: Callable[[str | None], None],
        clock: Callable[[], float],
        work_dir: Callable[[str], Path],
        discard_work: Callable[[str], None],
    ) -> None:
        self._host = host
        self._lock = lock
        self._changed = changed
        self._run_effect = run
        self._done = done
        self._fault = fault
        self._tell_indicator = indicator
        self._clock = clock
        self._work_dir = work_dir
        self._discard_work = discard_work
        self.lane: _Lane | None = None  # opened by :meth:`open`, once the runtime is ready to run effects
        self._hold: GpuHold | None = None  # the exclusive job's hold
        self._closing = False  # the app closes: nothing new is accepted, nothing on the lane loads a model
        self._claims: dict[str, GpuWork] = {}  # GPU work outside the coordinator, accepted and not ended
        self._scene_starts = itertools.count(1)  # their claims' keys
        # Early work: ``(width, height, why)`` to load the image model for while the GPU is idle (a keyframe edit was
        # opened); done once, on the lane, when nothing blocks it (:meth:`blockers`), replaced by a newer intent.
        # The early klein load asked for: size, why, and (#28) the cast whose picture LoRAs it fuses (None: the scene's)
        self._prepare_klein: tuple[int, int, str, tuple[Any, ...] | None] | None = None
        self._prepare_queued = False
        self._activity: str | None = None  # GPU_LOADING_IMAGE / GPU_RESTARTING while the lane does it
        self._indicator: str | None = None  # the last indicator the page was told about
        self._crash: dict[str, Any] | None = None  # the last GPU worker crash until its re-run finished
        self.prepared: list[dict[str, Any]] = []  # the early actions of this launch and their outcome (diagnostics)

    # -- the lane ------------------------------------------------------------------------------------

    def open(self) -> None:
        self.lane = _Lane("gpu", self._run, self._fault, self._done)

    def put(self, item: Any) -> None:
        assert self.lane is not None, "the GPU lane is not open yet"
        self.lane.put(item)

    def put_claimed(self, item: Any) -> None:
        """Put the lane item of claimed work (:meth:`claim`), unless the app closes: then nothing would run it or let
        go of its claim, so its caller does (:class:`~i_am_the_director_now.domain.coordinator.AppStopping`)."""
        with self._lock:
            if self.closing:
                raise AppStopping(STOPPING)
            self.put(item)

    @property
    def closing(self) -> bool:
        """Whether the app closes: what still waits on the lane loads no model."""
        return self._closing or self._host.closed

    def begin_close(self) -> None:
        """The app closes (before the exclusive jobs are cancelled, whose give-back would let the lane go on): nothing
        new is accepted, a hold no longer occupies the lane, and what waits there loads no model any more."""
        with self._changed:
            self._closing = True
            self._changed.notify_all()

    def _run(self, item: Any) -> None:
        if isinstance(item, GpuHold):  # an exclusive job's turn
            self._run_hold(item)
            return
        if isinstance(item, _PrepareGpu):  # early work
            try:
                self._run_prepare()
            finally:
                with self._changed:
                    self._changed.notify_all()  # wait_prepared
            return
        if isinstance(item, _RestartGpu):  # after a crash
            self._run_restart()
            return
        self._run_effect(item)  # a coordinator effect, or a keyframe edit or preview

    def _run_hold(self, hold: GpuHold) -> None:
        """On the lane: ``hold`` is granted and occupies the lane until it is over (or the app closes)."""
        with self._changed:
            if hold.over or self.closing:
                return
            hold.granted = True
            self._changed.notify_all()  # hand_over waits for it
            self._changed.wait_for(lambda: hold.over or self.closing)

    # -- the one question: may this GPU work start now? --------------------------------------------------

    def refusal(self, work: GpuWork, *, taking: bool = False) -> str | None:
        """None when ``work`` may start now, else the plain reason why not.

        Renders, scene starts, end pictures and previews (:data:`SHARED`) wait their turn on the lane: only an
        exclusive job's hold refuses them (asked at their submission, and again in the locked step that accepts
        them). An exclusive job (a starting image, a training) needs the whole GPU: no other exclusive job may run,
        and nothing may render, be about to (a scene start being prepared), wait to render, be directed for a render,
        or run or wait on the lane. ``taking``: the exclusive job asking is the one running (:meth:`take`): then
        another's hold refuses it instead."""
        if work in SHARED:
            with self._lock:
                if self.closing:
                    return STOPPING
                paused = self.paused
            if not paused:
                return None
            return GPU_IN_USE.format(reason=paused) if work in (GpuWork.END_PICTURE, GpuWork.PREVIEW) else paused
        if not taking:  # a runner asks under its own lock, so ``running`` takes none
            for runner, running in ((self._host.training, TRAINING_RUNS), (self._host.start_images, START_IMAGE_RUNS)):
                if runner is not None and runner.running:
                    return running
        with self._lock:
            if taking and self._hold is not None:
                return HELD.format(reason=self._hold.reason)
            return self.busy()

    def busy(self) -> str | None:
        """Why the GPU is not free for an exclusive job now (None: it is)."""
        if self.closing:
            return STOPPING
        snap = self._host.snapshot()
        if snap.active is not None or snap.director_busy:
            return BUSY_SEGMENT
        # Directions only wait, and would render meanwhile: the first one of a restored queue that is held for a
        # question, or those behind a failed one. The queue's Stop clears either.
        if snap.pending_revision is not None or snap.queued_revisions:
            return BUSY_QUEUE
        claimed = self.claimed()
        if claimed:
            return claimed
        # Anything else the lane runs or holds besides early work (a klein preload, which a hold waits behind) and
        # holds (the running job's own is ``_hold``; one that is over is only still to be passed).
        lane = self.lane
        items = [] if lane is None else [lane.running, *lane.items()]
        if any(item is not None and not isinstance(item, (_PrepareGpu, GpuHold)) for item in items):
            return BUSY_LANE
        return None

    def take(self, reason: str) -> GpuHold:
        """An exclusive job takes the GPU (the same rule, checked and held in one step, and the hold put on the lane
        in it too): renders, end pictures and previews are refused with ``reason`` until :meth:`give_back` of the hold
        returned. The GPU is the job's once :meth:`hand_over` says so."""
        with self._lock:
            if self.closing:
                raise AppStopping(STOPPING)
            refused = self.refusal(GpuWork.TRAINING, taking=True)
            if refused:
                raise SubmissionRejected(refused)
            hold = GpuHold(reason)
            self.put(hold)  # first: without its item there is no hold
            self._hold = hold
            return hold

    def give_back(self, hold: GpuHold) -> None:
        """The job of ``hold`` is done with the GPU: the lane goes on. Only its own hold ends (a late or repeated call
        changes nothing for the next job's)."""
        with self._changed:
            hold.over = True
            if self._hold is hold:
                self._hold = None
            self._changed.notify_all()
        self.maybe_prepare()  # early work recorded while held runs now (if nothing blocks it)

    @property
    def paused(self) -> str | None:
        """Why renders are refused now (an exclusive job holds the GPU), or None."""
        with self._lock:
            return None if self._hold is None else self._hold.reason

    # -- GPU work outside the coordinator -----------------------------------------------------------------

    def claim(self, key: str, work: GpuWork) -> None:
        """Accept ``work`` (:data:`CLAIMED`): asked for and registered in one step, it counts as GPU work until
        :meth:`release`, so no exclusive job takes the GPU in between. Raises ``SubmissionRejected`` (nothing is
        registered) when it may not start now."""
        assert work in CLAIMED, work
        with self._lock:
            refused = self.refusal(work)
            if refused:
                raise SubmissionRejected(refused)
            self._claims[key] = work

    def release(self, key: str) -> None:
        with self._lock:
            self._claims.pop(key, None)

    @contextmanager
    def accepting(self, key: str, work: GpuWork) -> Iterator[None]:
        """:meth:`claim` ``work`` while it is prepared and accepted: released when that fails, else it goes on as the
        accepted work's claim, which its end releases."""
        self.claim(key, work)
        try:
            yield
        except BaseException:
            self.release(key)
            raise

    @contextmanager
    def starting_scene(self) -> Iterator[None]:
        """A scene start, from its one check on. It prepares pictures and plans its models with the model picks before
        its step is delivered, and a training selects the models again, so it holds its place: no exclusive job takes
        the GPU until it was delivered (the opening it made then counts) or refused."""
        key = f"scene:{next(self._scene_starts)}"
        self.claim(key, GpuWork.SCENE_START)
        try:
            yield
        finally:
            self.release(key)

    def claimed(self) -> str | None:
        """Why the GPU is not free because of a scene start, end pictures or previews (in flight, waiting for the lane,
        or on their way to it), or None."""
        with self._lock:
            kinds = set(self._claims.values())
        if GpuWork.SCENE_START in kinds:
            return BUSY_SCENE
        if GpuWork.PREVIEW in kinds:
            return BUSY_PREVIEW
        if kinds:
            return BUSY_PICTURE
        return None

    # -- a GPU worker crash ------------------------------------------------------------------------------

    def crashed(self, revision: int | None) -> None:
        """A render was cut off by a worker crash: remember it for the page and restart the worker at once (queued on
        the lane BEFORE the crash is reported, so it runs ahead of the re-run's render)."""
        with self._lock:
            self._crash = {"at": time.time(), "revision": revision, "rerun": None, "ready_at": None}
        self.put(_RestartGpu())

    def crash_rerun(self, rerun: int | None) -> None:
        with self._lock:
            if self._crash is not None:
                self._crash["rerun"] = rerun
        self.indicator_changed()

    def revision_ended(self, revision: int, rerun_by: Any) -> None:
        """A revision reached a terminal phase: the crash is over once its re-run did (published, or failed and
        holds)."""
        crash = self._crash
        if crash is not None and crash.get("rerun") == revision and not rerun_by:
            self._crash = None

    def recovery_view(self) -> dict[str, Any] | None:
        """After a GPU worker crash: ``phase`` restarting | ready | failed, since when (wall clock), the crashed revision
        and its re-run; None when there was no crash or it is over (the re-run finished). Ready: the worker runs again;
        the re-run's own render loads the video model (its progress says so)."""
        with self._lock:
            crash = None if self._crash is None else dict(self._crash)
            activity = self._activity
        if crash is None:
            return None
        status = or_cannot(self._host.renderer.status, None)
        state = status.state if status is not None else "ready"
        if activity == GPU_RESTARTING or state in ("starting", "crashed", "not_started", "stopped", "stopping"):
            phase = "restarting"
        elif state == "failed":
            phase = "failed"
        else:
            phase = "ready"
        if phase == "ready" and crash.get("rerun") is None:
            return None
        return {"phase": phase, **crash}

    def _run_restart(self) -> None:
        """On the lane: start the worker now, before the re-run's render (which loads the video model)."""
        if self.closing:
            return
        self.set_activity(GPU_RESTARTING)
        snap = self._host.snapshot()
        try:
            self.make_room(None, snap.profile.width, snap.profile.height, "the worker's restart")
            self._host.renderer.start()
        except Unsupported:
            pass  # a renderer without a worker of its own: its next render is the restart
        except Exception as exc:  # noqa: BLE001 - the re-run's render starts (or reports) it again
            _startup_log.warning("GPU worker restart after a crash failed: %s", clip_error(f"{type(exc).__name__}: {exc}"))
        finally:
            with self._lock:
                if self._crash is not None:
                    self._crash["ready_at"] = time.time()
            self.set_activity(None)

    # -- the room check and the hand-overs ---------------------------------------------------------------

    def resident(self) -> bool:
        """Whether the image model is loaded now."""
        stills = self._host.stills
        return stills is not None and or_cannot(stills.resident, False)

    def release_stills(self, reason: str) -> None:
        stills = self._host.stills
        if stills is not None:
            try:
                stills.release(reason)
            except Exception as exc:  # noqa: BLE001 - a defect is surfaced, never fatal
                self._fault(f"image model release: {type(exc).__name__}: {exc}"[:1000])

    def clear_stills(self, reason: str, what: str = NO_VIDEO) -> None:
        """Release klein, and go on only when no process is left of it (the edits' one, also one that could not be
        ended before: the release tries again) or of an exclusive job (:class:`ProcessStuckError` otherwise; ``what``
        did not happen)."""
        self._jobs_gone(what)
        self.release_stills(reason)
        stills = self._host.stills
        if self.resident() or (stills is not None and or_cannot(stills.process_left, False)):
            raise ProcessStuckError(KLEIN_STUCK.format(what=what))

    def _jobs_gone(self, what: str) -> None:
        """Every way to a model asks this first, also when the model is loaded already: go on only when no process of an
        exclusive job's ended step is left (one more bounded attempt to end each; ``what`` did not happen otherwise).
        The steps that run now are no concern of it: their job holds the lane."""
        images, training = self._host.start_images, self._host.training
        if training is not None and not training.end_process():
            raise ProcessStuckError(TRAINING_STUCK.format(what=what))
        if images is not None and not images.end_process():
            raise ProcessStuckError(KLEIN_STUCK.format(what=NO_IMAGE_AGAIN if what == NO_IMAGE else what))

    def _stop_worker(self, what: str) -> None:
        """Stop the worker, ready or not, and go on only when its process is gone (``what`` did not happen otherwise)."""
        renderer, failed = self._host.renderer, False
        try:
            or_cannot(renderer.stop, None)
        except Exception as exc:  # noqa: BLE001 - it may still run, so nothing loads in its place
            failed = True
            _startup_log.warning("the video worker's stop failed: %s: %s", type(exc).__name__, exc)
        if failed or or_cannot(renderer.serving, None) is not None or or_cannot(renderer.process_left, False):
            raise ProcessStuckError(WORKER_STUCK.format(what=what))

    def make_picture(self, make: Callable[[bool], T], what: str,
                     unloading: Callable[[], None] = lambda: None) -> tuple[T, dict[str, Any] | None]:  # fmt: skip
        """On the lane, where every worker start is: one picture of the image model (``make``, called with whether it has
        the card to itself) and what making room did to the video worker (None: nothing). ADR 0031:

        * no worker runs: klein alone (Generate's and Fit's rule, ``still.exclusive_mode``);
        * a small card, or one whose free memory cannot be read with klein not loaded: the worker stops, then klein alone;
        * else klein whole beside the worker. Short of host RAM only, the worker first releases its optional parts (W57,
          :meth:`release_parts`); still short, or the card's memory short, it stops, then klein alone.

        The worker stops only after :meth:`_stop_refusal` finds that klein could load then. The stop returns when its
        process has exited, and klein's child then reads the card again itself: nothing counts on the expected memory
        (the driver had it back before either model's exit, W61, so there is nothing to wait for). ``unloading`` is
        called when the worker goes (before a stop). Raises ``still.StillUnavailable`` when there is no room."""
        from i_am_the_director_now.imagegen.still import MEMORY, StillUnavailable

        self._jobs_gone(NO_IMAGE)
        serving = or_cannot(self._host.renderer.serving, None)
        if serving is None:
            if or_cannot(self._host.renderer.process_left, False):  # none is ready, but one may still be there
                self._stop_worker(NO_IMAGE)
            return make(True), None
        stills = self._host.stills
        small = stills is not None and or_cannot(stills.small_card, False)
        if small or (not self.resident() and self._host.device_free_gib() is None):
            return self._alone(make, serving, {}, what, unloading)
        try:
            return make(False), None
        except StillUnavailable as exc:
            if exc.code != MEMORY:
                raise
            short = exc.host_short_gib
        released = self.release_parts(short, what)
        worker: dict[str, Any] = {}
        if released is not None:
            if released.get("stopped"):  # the release failed, and that stopped the worker
                unloading()
                return make(True), {"stopped": True, "release_failed": released}
            worker["released"] = released
            try:
                return make(False), worker
            except StillUnavailable as again:
                if again.code != MEMORY:
                    raise
                worker["still_short"] = again.figures
        return self._alone(make, serving, worker, what, unloading)

    def _alone(self, make: Callable[[bool], T], serving: str, worker: dict[str, Any], what: str,
               unloading: Callable[[], None]) -> tuple[T, dict[str, Any]]:  # fmt: skip
        """Stop the running worker, its process gone, then ``make`` with the card to itself."""
        refused = self._stop_refusal(serving, what)
        if refused is not None:
            raise refused
        before = self.activity()
        unloading()
        self.set_activity(GPU_UNLOADING_VIDEO)
        try:
            self._stop_worker(NO_IMAGE)
        finally:
            self.set_activity(before)
        worker["stopped"] = True
        return make(True), worker

    def _stop_refusal(self, serving: str, what: str) -> Exception | None:
        """No pointless stop (ADR 0031): None when klein could load once the worker has stopped, else the plain refusal.
        Counted: what is free on the card now plus what a stop gives back there by measurement
        (``still.WORKER_STOP_GIB``), and the RAM available plus what this worker holds (the memory table, by its mode
        and retention; nothing before its first render filled it). What cannot be read does not refuse."""
        from i_am_the_director_now import host_memory
        from i_am_the_director_now.imagegen.still import WORKER_STOP_GIB

        free, memory, ram = self._host.device_free_gib(), self._host.host_memory(), 0.0
        if self._host.worker_loaded():
            retention = or_cannot(self._host.renderer.retention, None) or host_memory.FULL
            ram = host_memory.retained_gib(self._host.video_mode(serving)[0], retention)
        stills = self._host.stills
        assert stills is not None
        try:
            refused = stills.shortfall(None if free is None else free + WORKER_STOP_GIB,
                                       None if memory is None else memory.avail_gib + ram)  # fmt: skip
        except Unsupported:
            refused = None  # an image model that does not know its needs: its own check after the stop decides
        _startup_log.info("%s needs the video worker's room: card %s GiB free (+%s), RAM %s GiB available (+%s): %s", what,
                          None if free is None else round(free, 2), WORKER_STOP_GIB,
                          None if memory is None else round(memory.avail_gib, 2), ram,
                          f"the worker keeps serving ({refused})" if refused else "the worker stops")  # fmt: skip
        return refused

    def make_room(self, bundle_id: str | None, width: int, height: int, what: str) -> dict[str, Any] | None:
        """The lane's hand-over to video work (a render, a worker's start), the Owner's rule (2026-11-27): "just wait
        if it doesn't have room and run sequentially". On a small card a resident klein always goes (ADR 0031: one
        model at a time), and the video work starts only when its process has exited. Otherwise the card's free memory is
        measured now, device-wide, and compared with what the video work needs: an LTX render at this size
        (``still.ltx_render_gib``), the worker's own memory when no worker serves ``bundle_id`` yet (``still.LTX_WORKER_GIB``; ``bundle_id`` None: only
        a worker's start), plus the headroom. Without that room (or when it cannot be measured) klein is released
        first; the video work then runs, strictly after it, on this lane. W51: an offloaded klein (its weights in host
        RAM) is released before any worker's start, whose RAM that is (it only ever loads while no worker runs, so it is
        never beside a running one). On any card no video work starts while a klein process may be left that cannot be
        used (:meth:`clear_stills`). Returns the check's record (None: klein was not resident, nothing to decide)."""
        from i_am_the_director_now.imagegen import still as stills

        self._jobs_gone(NO_VIDEO)
        if not self.resident():
            if self._host.stills is not None and or_cannot(self._host.stills.process_left, False):
                self.clear_stills(f"its process was still there ({what})")
            return None
        serving = or_cannot(self._host.renderer.serving, None)
        render = 0.0 if bundle_id is None else stills.ltx_render_gib(width, height)
        worker = stills.LTX_WORKER_GIB if bundle_id is None or serving != bundle_id else 0.0
        need = round(render + worker + stills.HEADROOM_GIB, 2)
        free = self._host.device_free_gib()
        # W51: an offloaded klein holds its weights in host RAM, which a worker's start needs: it goes first then
        offloaded = or_cannot(self._host.stills.offloaded, False)
        small = or_cannot(self._host.stills.small_card, False)
        released = small or free is None or free < need or (offloaded and worker > 0.0)
        if released:
            why = ("one model at a time on this card" if small else
                   "its memory goes to the video model's start" if offloaded and worker > 0.0 else
                   "no room for the video model beside it")  # fmt: skip
            self.clear_stills(f"{why} ({what})")
        free = None if free is None else round(free, 2)
        row = {"what": what, "free_gib": free, "need_gib": need, "worker_running": worker == 0.0,
               "klein": "released" if released else "kept", **({"klein_offloaded": True} if offloaded else {}),
               **({"small_card": True} if small else {})}  # fmt: skip
        _startup_log.info("GPU hand-over to %s%s: %s GiB free, %s GiB needed: klein %s", what,
                          " (a small card: one model at a time)" if small else "", free, need, row["klein"])  # fmt: skip
        return row

    def check_video_memory(self, bundle_id: str, what: str) -> dict[str, Any] | None:
        """W56 (ADR 0027): the lane's check before video work whose worker fills the video model's weights into host
        RAM (no worker serves ``bundle_id`` yet, or the one serving it has not rendered: after a start, a crash or a
        switch), right after :meth:`make_room` and before anything reaches the worker (the length prediction already
        fills the prompt encoder's part). The need of the picked transformer (``host_memory.VIDEO_WORKER``: FP8, or NVFP4
        with its LoRAs' run-time factors) plus the floor is compared with the RAM available and the commit left now;
        a worker serving another bundle that has rendered is stopped before the new one fills (the GPU client's switch),
        so its retained weights count as available. Short: :class:`~i_am_the_director_now.host_memory.HostMemoryError`
        (plain words) is raised and nothing starts. W57 (ADR 0028): the check also chooses how the worker keeps its
        weights (``host_memory.video_retention``: full on a computer large enough for the app's whole budget when the
        full need fits now, else lean, whose smaller need is then the one checked) and tells the renderer
        (``use_retention``) before anything fills. (W59 released an offloaded image model beside a running worker here
        first; since ADR 0031 there is none: it loads only while no worker runs, and :meth:`make_room` releases it
        before one starts.) Returns the check's record (None: no fill ahead, or a renderer that cannot say what it
        serves)."""
        from i_am_the_director_now import host_memory

        renderer = self._host.renderer
        try:
            serving = renderer.serving()
        except Unsupported:
            return None
        loaded = self._host.worker_loaded()
        if serving == bundle_id and loaded:
            return None  # its weights are filled: nothing to load
        mode, extra = self._host.video_mode(bundle_id)
        credit = 0.0
        if serving is not None and serving != bundle_id and loaded:
            running = or_cannot(renderer.retention, None) or host_memory.FULL
            credit = host_memory.retained_gib(self._host.video_mode(serving)[0], running)
        memory = self._host.host_memory()
        four_bit_extra = self._host.four_bit_extra(bundle_id) if mode == host_memory.FP8 else 0.0

        def choose() -> tuple[str, host_memory.HostMemoryError | None]:
            kept = host_memory.video_retention(memory, mode, credit_gib=credit, extra_gib=extra)
            return kept, host_memory.video_shortfall(memory, mode, credit_gib=credit, extra_gib=extra, retention=kept,
                                                     four_bit_extra_gib=four_bit_extra)  # fmt: skip

        retention, refused = choose()
        need = host_memory.video_need(mode, extra, retention)
        row: dict[str, Any] = {"what": what, "mode": mode, "retention": retention, "need_ram_gib": need.ram_gib,
                               "need_commit_gib": need.commit_gib, "credit_gib": credit,
                               "total_gib": None if memory is None else round(memory.total_gib, 2),
                               "avail_gib": None if memory is None else round(memory.avail_gib, 2),
                               "commit_avail_gib": None if memory is None else round(memory.commit_avail_gib, 2),
                               "loaded": "refused" if refused else "checked"}  # fmt: skip
        _startup_log.info("video model memory check before %s (%s, %s): RAM %s GiB of %s available, %s needed; commit %s "
                          "GiB left, %s needed (%s GiB from the running worker's stop): %s", what, mode, retention,
                          row["avail_gib"], row["total_gib"], need.ram_gib, row["commit_avail_gib"], need.commit_gib,
                          credit, row["loaded"])  # fmt: skip
        if refused is not None:
            raise refused
        try:
            released = renderer.use_retention(retention)
        except Unsupported:
            released = None
        except Exception as exc:  # noqa: BLE001 - the render starts a lean worker, unless this one is still there
            released = {"failed": clip_error(f"{type(exc).__name__}: {exc}"),
                        "stopped": not or_cannot(renderer.process_left, False)}  # fmt: skip
            _startup_log.warning("the video worker's release before %s failed (%s): %s", what,
                                 "it stopped" if released["stopped"] else "it may still be there", released["failed"])
        if released is not None:  # a started worker that had not rendered yet: it held nothing to drop
            row["released"] = released
        return row

    def release_parts(self, short_gib: float | None, what: str) -> dict[str, Any] | None:
        """W57 (ADR 0028), the release before a stop: work that needs host RAM (the image model's load) is
        ``short_gib`` short while a full worker serves. When dropping its optional parts gives that back
        (``host_memory.VIDEO_PARTS_GIB`` of its mode covers the shortfall), the worker drops them and keeps serving,
        lean until it is restarted (no cold reload for the next render). Returns the release's record; None when it
        does not apply (no shortfall in host RAM, no worker that rendered, a lean one already, not enough), and the
        caller then stops the worker as before (the W18 rule). A release that fails stops the worker itself."""
        from i_am_the_director_now import host_memory

        if short_gib is None:
            return None
        renderer = self._host.renderer
        serving = or_cannot(renderer.serving, None)
        if serving is None or not self._host.worker_loaded():
            return None
        if or_cannot(renderer.retention, None) != host_memory.FULL:
            return None
        parts = host_memory.VIDEO_PARTS_GIB[self._host.video_mode(serving)[0]]
        if short_gib > parts:
            _startup_log.info("%s is %.1f GiB short; the video worker's optional parts give back %.1f: it stops",
                              what, short_gib, parts)  # fmt: skip
            return None
        started = self._clock()
        row: dict[str, Any] = {"what": what, "short_gib": round(short_gib, 2), "parts_gib": parts}
        try:
            row.update(renderer.use_retention(host_memory.LEAN) or {})
        except Unsupported:
            return None
        except Exception as exc:  # noqa: BLE001 - the worker goes, and its memory back that way, or nothing loads
            _startup_log.warning("the video worker's release failed: %s: %s", type(exc).__name__, exc)
            self._stop_worker(NO_IMAGE)
            row.update(failed=page_errors.page_text(exc, NOT_RELEASED), stopped=True)
        row["wall_ms"] = round((self._clock() - started) * 1000.0, 1)
        _startup_log.info("%s is %.1f GiB short: the video worker released its optional parts instead of stopping (%s)",
                          what, short_gib, row)  # fmt: skip
        return row

    def hand_over(self, hold: GpuHold, timeout_s: float = GPU_HANDOFF_WAIT_S) -> dict[str, Any]:
        """Hand the whole GPU to the exclusive job of ``hold`` (the Owner's rule): wait until the lane grants it, so
        whatever was on the lane before (a klein preload in flight) has ended and nothing comes after it, then release
        klein and stop the GPU worker (its VRAM and host RAM go to the trainer or the image job); nothing starts it
        again until the next video job needs it (W18). Not granted within ``timeout_s`` (or not the current hold): a
        plain ``SubmissionRejected``, no model is touched, and the lane passes the hold whenever it reaches it (it is
        still given back as usual). Raises :class:`ProcessStuckError` when a model may still be there (ADR 0031).
        Returns what was released."""
        with self._changed:
            self._changed.wait_for(lambda: hold.granted or hold.over or self.closing, timeout_s)
            if self.closing:
                raise AppStopping(STOPPING)
            if self._hold is not hold or hold.over or not hold.granted:
                hold.over = True  # never granted later, for a job that has ended
                self._changed.notify_all()
                raise SubmissionRejected(NOT_GRANTED)
        klein = self.resident()
        renderer = self._host.renderer
        serving = or_cannot(renderer.serving, None)
        self.clear_stills("rendering is paused for a starting image or a training", NO_JOB)
        self._stop_worker(NO_JOB)
        status = or_cannot(renderer.status, None)
        state = status.state if status is not None else None
        return {"klein_released": klein, "worker_bundle": serving, "worker_state": state}

    # -- early work ---------------------------------------------------------------------------------------

    def intend_klein(self, width: int, height: int, why: str, cast: tuple[Any, ...] | None = None) -> None:
        """Record early work (a newer intent replaces an older one) and start it when nothing blocks it. ``cast`` (#28):
        the actors whose picture LoRAs the load fuses (``actor_loras.CastMember``s; None: the scene's cast now)."""
        with self._lock:
            if self.closing:
                return
            self._prepare_klein = (width, height, why, cast)
        self.maybe_prepare()

    def drop_early_work(self) -> None:
        """The scene changed: early work intended for the earlier one is forgotten."""
        with self._lock:
            self._prepare_klein = None

    def blockers(self) -> str | None:
        """Why the outstanding klein preload cannot run now (None: it can, or there is none).

        Never while a GPU transaction runs or other GPU work waits, nor while an exclusive job holds the GPU. klein
        loads only beside a ready worker (so its memory checks see the worker; W41: without one, a keyframe edit loads
        it itself), so never on a small card (ADR 0031: one model at a time, and a preload stops nothing). Nothing here starts a worker that is not running: the video model is never loaded ahead of need.
        (Post-S13 W37 removed the early bundle switch, which only I8's per-scene official transformer used.)"""
        with self._lock:
            if self.closing:
                return "closed"
            klein, paused = self._prepare_klein, self.paused
            snap = self._host.snapshot()
        if paused:
            return "paused"
        if snap.active is not None or (self.lane is not None and self.lane.pending()):
            return "busy"
        if klein is None:
            return "none"
        renderer = self._host.renderer
        status = or_cannot(renderer.status, None)
        state = status.state if status is not None else None
        serving = or_cannot(renderer.serving, None)
        if serving is None or state == "starting":
            return "no ready worker"
        if self._host.stills is not None and or_cannot(self._host.stills.small_card, False):
            return "one model at a time on this card"
        return None

    def maybe_prepare(self) -> None:
        if self.blockers() is not None:
            return
        with self._lock:
            if self._prepare_queued or self.closing:
                return
            self._prepare_queued = True
        self.put(_PrepareGpu())

    def _run_prepare(self) -> None:
        """On the lane: the klein preload, if nothing blocks it (else it waits for a trigger)."""
        with self._lock:
            self._prepare_queued = False
        if self.blockers() is None:
            with self._lock:
                width, height, reason, cast = self._prepare_klein  # type: ignore[misc]
                self._prepare_klein = None
            self._prepare_still(width, height, reason, cast)

    def _prepare_still(self, width: int, height: int, reason: str, cast: tuple[Any, ...] | None = None) -> None:
        from i_am_the_director_now.imagegen.still import StillUnavailable

        stills = self._host.stills
        if stills is None:
            return
        model, _ = stills.model()
        if model is None:
            return
        row: dict[str, Any] = {"kind": "klein", "reason": reason, "size": [width, height], "at": time.time()}
        job_id = f"preload_{uuid.uuid4().hex[:12]}"
        started = self._clock()
        self.set_activity(GPU_LOADING_IMAGE)
        try:
            # W41: the load's work folder lives under keyframes\work, registered in flight: the collector never
            # removes it mid-load (before, it sat where a prune took it for a dead job's).
            self._jobs_gone(NO_IMAGE)
            work = self._work_dir(job_id)
            # #28: the next new scene's early load fuses the seed panel's cast (None: the scene's, the maker asks)
            made = stills.preload(width, height, work) if cast is None else stills.preload(width, height, work, cast=cast)
            row.update(residency=made.residency, load_s=made.load_s, figures=made.figures,
                       ms=round((self._clock() - started) * 1000.0, 1))  # fmt: skip
        except StillUnavailable as exc:
            row.update(released=exc.code, detail=page_errors.page_text(exc, NOT_PRELOADED), figures=exc.figures)
        except Exception as exc:  # noqa: BLE001 - the held direction loads it itself (or releases the hold)
            page_errors.log_failure(_startup_log, "early image-model load", exc)
            row["error"] = page_errors.page_text(exc, NOT_PRELOADED)
        finally:
            self._discard_work(job_id)
            self.set_activity(None)
        with self._lock:
            self.prepared.append(row)
        _startup_log.info("early image-model load (%s): %s", reason,
                          row.get("error") or row.get("released") or row.get("residency"))  # fmt: skip

    def wait_prepared(self, timeout_s: float) -> bool:
        """Block until no early GPU work is queued or running; whether it ended in time."""
        with self._changed:
            return self._changed.wait_for(lambda: self._host.closed or (not self._prepare_queued and self._activity is None),
                                          timeout_s)  # fmt: skip

    # -- what the page shows ------------------------------------------------------------------------------

    def set_activity(self, activity: str | None) -> None:
        with self._lock:
            self._activity = activity
        self.indicator_changed()

    def activity(self) -> str | None:
        with self._lock:
            return self._activity

    def indicator_changed(self) -> None:
        """Tell the page when the indicator changes (``gpu.worker``: it re-reads the state)."""
        indicator = self.activity()
        with self._lock:
            if indicator == self._indicator or self._host.closed:
                return
            self._indicator = indicator
        self._tell_indicator(indicator)

    def hold_changed(self) -> None:
        """An exclusive job took the GPU or gave it back: the page re-reads the state (``gpu.worker``), so what it says
        can be done follows :attr:`paused`."""
        if not self.closing:
            self._tell_indicator(self.activity())

    def view(self) -> dict[str, Any]:
        """What the page shows of the lane's early work: ``indicator`` (loading_image_model | restarting | None) and its
        words, the running worker's bundle, the last early action, and a crash's recovery."""
        indicator = self.activity()
        with self._lock:
            last = self.prepared[-1] if self.prepared else None
            outstanding = {"klein": self._prepare_klein is not None}
        return {"indicator": indicator, "label": GPU_LABELS.get(indicator) if indicator else None,
                "serving": or_cannot(self._host.renderer.serving, None),
                "outstanding": outstanding, "last": last,
                "recovery": self.recovery_view()}  # fmt: skip


class GpuMixin:
    """The runtime's face of its :class:`GpuOwner` (``self._gpu``) for :class:`~.runtime_core.SceneRuntime`."""

    _gpu: GpuOwner

    # -- a GPU worker crash ------------------------------------------------------------------

    def recovery_view(self) -> dict[str, Any] | None:
        return self._gpu.recovery_view()

    def _crashed(self, revision: int | None) -> None:
        self._gpu.crashed(revision)

    def _crash_rerun(self, step: Step) -> None:
        rerun = next((e.revision for e in step.events if e.kind == "queue.changed" and e.data.get("change") == "rerun"),
                     None)  # fmt: skip
        self._gpu.crash_rerun(rerun)

    def _switch_renderer(self, effect: Any, job: Any) -> dict[str, Any] | None:
        """Before a render on another bundle than the running worker's, when the two fuse different identity LoRAs (the
        segment's cast changed): report ``switching_model``, release the image model and switch the worker (stop it,
        start one on the job's bundle). Returns the switch's record, or None. Every other switch (another base bundle: a
        strength or pick applied) stays the GPU client's own, inside its render."""
        if not self.cast_bundles:
            return None
        running = or_cannot(self.renderer.serving, None)
        if running is None or running == job.gpu_bundle_id:
            return None  # no worker up (the render starts the right one), or already the render's bundle
        (_, running_cast), (_, job_cast) = (bindings.cast_of(self.cast_bundles, b) for b in (running, job.gpu_bundle_id))
        if running_cast == job_cast:
            return None  # the same cast LoRAs: the GPU client's own switch
        self._progress_reporter(effect.effect_id, job.job_id, "action")(Progress(job.job_id, scene_models.SWITCHING_PHASE))
        started = self._clock()
        self._gpu.clear_stills("the video model is switching")  # klein out, its process gone, before the worker restarts
        self.renderer.switch_to(job.gpu_bundle_id)
        return {"from": running, "to": job.gpu_bundle_id, "ms": self._elapsed(started)}

    def _make_room(self, bundle_id: str | None, width: int, height: int, what: str) -> dict[str, Any] | None:
        return self._gpu.make_room(bundle_id, width, height, what)

    def _check_video_memory(self, bundle_id: str, what: str) -> dict[str, Any] | None:
        """W56: refuse video work whose worker would fill more weights than the computer's memory holds now
        (:meth:`GpuOwner.check_video_memory`); returns the check's record, or None."""
        return self._gpu.check_video_memory(bundle_id, what)

    def worker_loaded(self) -> bool:
        """Whether the running worker has rendered since it started (the same fact the ``loading`` phase is reported
        from, ``runtime_jobs._loading_model``); True when the renderer gives no generation."""
        generation = self._worker_generation()
        return generation is None or generation == self._rendered_generation

    def video_mode(self, bundle_id: str) -> tuple[str, float]:
        """W56: the memory mode of ``bundle_id``'s transformer and its extra page-locked GiB
        (``models_in_use.video_memory_mode``); a bundle this runtime knows no selection of: the default FP8 path."""
        from i_am_the_director_now.application.models_in_use import video_memory_mode

        ctx = self.models_context
        return video_memory_mode(None if ctx is None else ctx.bundles.get(bundle_id))

    def four_bit_extra(self, bundle_id: str) -> float:
        """W59: what an NVFP4 transformer would page-lock for the LoRAs of ``bundle_id`` (the refusal names the 4-bit
        file only when it fits with them)."""
        from i_am_the_director_now.application.models_in_use import lora_factors_gib

        ctx = self.models_context
        return lora_factors_gib(None if ctx is None else ctx.bundles.get(bundle_id))

    def _release_stills(self, reason: str) -> None:
        self._gpu.release_stills(reason)

    # -- early GPU work ------------------------------------------------------------------------------

    def prepare_keyframe_edit(self, size: tuple[int, int] | None = None,
                              cast: Sequence[str] | None = None) -> dict[str, Any]:  # fmt: skip
        """W41: the page opened a keyframe's edit: klein loads early while the GPU is idle (beside a ready worker, or
        alone), so the first edit finds it resident. #28: ``cast``, for the next new scene (its size given), the actors
        chosen in the seed panel (ids): the load fuses their picture LoRAs, as that scene's edits do (none sent: the
        scene's cast, as before). Returns :meth:`gpu_view`."""
        self._check_open()
        snap = self.snapshot()
        if size is None:
            size = (snap.profile.width, snap.profile.height)
        width, height = recipe.check_size(*size)
        checked = self.checked_seed_cast(cast)
        members = None if checked is None else self.seed_picture_cast(checked)
        self._gpu.intend_klein(width, height, "a keyframe edit was opened", members)
        return self.gpu_view()

    def _prepare_blockers(self) -> str | None:
        return self._gpu.blockers()

    def _maybe_prepare(self) -> None:
        self._gpu.maybe_prepare()

    def _set_activity(self, activity: str | None) -> None:
        self._gpu.set_activity(activity)

    @property
    def prepared(self) -> list[dict[str, Any]]:
        """The early actions of this launch and their outcome (diagnostics)."""
        return self._gpu.prepared

    def wait_prepared(self, timeout_s: float) -> None:
        """Block until no early GPU work is queued or running (tests, harnesses)."""
        if not self._gpu.wait_prepared(timeout_s):
            raise TimeoutError(f"early GPU work still outstanding after {timeout_s:g}s: {self.gpu_view()}")

    def gpu_view(self) -> dict[str, Any]:
        return self._gpu.view()

    # -- the one rule: may this GPU work start now? -----------------------------------------------------------

    @property
    def _gpu_lane(self) -> _Lane:
        assert self._gpu.lane is not None
        return self._gpu.lane

    def gpu_refusal(self, work: GpuWork) -> str | None:
        """May ``work`` start now? None: it may; else the plain reason (:meth:`GpuOwner.refusal`)."""
        return self._gpu.refusal(work)

    def _check_gpu(self, work: GpuWork) -> None:
        refused = self._gpu.refusal(work)
        if refused:
            raise SubmissionRejected(refused)

    def _check_renders(self) -> None:
        self._check_gpu(GpuWork.RENDER)

    @property
    def renders_paused(self) -> str | None:
        """Why new renders are refused now (an exclusive job holds the GPU), or None."""
        return self._gpu.paused

    def training_busy_reason(self) -> str | None:
        """None when a GPU job that takes the whole GPU - a LoRA training or a starting image - can start now, else why
        not (user-facing). The same rule answers both (:data:`EXCLUSIVE`): each needs the GPU the worker gives up."""
        return self._gpu.refusal(GpuWork.TRAINING)

    def pause_renders(self, reason: str) -> GpuHold:
        """Refuse new scenes and directions with ``reason`` until :meth:`resume_renders` of the hold returned (nothing
        in flight; one GPU job at a time holds the GPU)."""
        hold = self._gpu.take(reason)
        self._gpu.hold_changed()
        return hold

    def resume_renders(self, hold: GpuHold) -> None:
        try:
            self._gpu.give_back(hold)
        finally:
            self._gpu.hold_changed()
            self._resume_waiting_queue()  # a restored queue that could go on while the GPU was held

    def stop_renderer(self, hold: GpuHold, timeout_s: float = GPU_HANDOFF_WAIT_S) -> dict[str, Any]:
        """Hand the GPU over to the exclusive job of ``hold`` (:meth:`GpuOwner.hand_over`); returns what was
        released."""
        return self._gpu.hand_over(hold, timeout_s)
