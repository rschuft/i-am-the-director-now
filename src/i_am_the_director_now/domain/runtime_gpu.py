"""The GPU worker's state: crash recovery, early work for the next scene, pausing renders and switching."""

from __future__ import annotations

import time
import uuid
from typing import Any

import i_am_the_director_now.domain.lora_bindings as bindings
import i_am_the_director_now.domain.scene_model as scene_models
from i_am_the_director_now.domain.coordinator import SubmissionRejected
from i_am_the_director_now.domain.runtime_support import (
    GPU_HANDOFF_WAIT_S,
    GPU_LABELS,
    GPU_LOADING_IMAGE,
    GPU_RESTARTING,
    _PrepareGpu,
    _RestartGpu,
    _startup_log,
    clip_error,
)
from i_am_the_director_now.domain.types import GpuWorkerObserved, Step
from i_am_the_director_now.inference import recipe
from i_am_the_director_now.inference.protocol import Progress


class GpuMixin:
    """Runs the GPU worker's own work for :class:`~.runtime_core.SceneRuntime`."""

    # -- a GPU worker crash ------------------------------------------------------------------

    def recovery_view(self) -> dict[str, Any] | None:
        """After a GPU worker crash: ``phase`` restarting | ready | failed, since when (wall clock), the crashed revision
        and its re-run; None when there was no crash or it is over (the re-run finished). Ready: the worker runs again;
        the re-run's own render loads the video model (its progress says so)."""
        with self._lock:
            crash = None if self._crash is None else dict(self._crash)
            activity = self._gpu_activity
        if crash is None:
            return None
        status = getattr(self.renderer, "status", None)
        state = status().state if status is not None else "ready"
        if activity == GPU_RESTARTING or state in ("starting", "crashed", "not_started", "stopped"):
            phase = "restarting"
        elif state == "failed":
            phase = "failed"
        else:
            phase = "ready"
        if phase == "ready" and crash.get("rerun") is None:
            return None
        return {"phase": phase, **crash}

    def _crashed(self, revision: int | None) -> None:
        """A render was cut off by a worker crash: remember it for the page and restart the worker at once (queued on
        the GPU lane BEFORE the crash is reported, so it runs ahead of the re-run's render)."""
        with self._lock:
            self._crash = {"at": time.time(), "revision": revision, "rerun": None, "ready_at": None}
        self._gpu_lane.put(_RestartGpu())

    def _crash_rerun(self, step: Step) -> None:
        rerun = next((e.revision for e in step.events if e.kind == "queue.changed" and e.data.get("change") == "rerun"),
                     None)  # fmt: skip
        with self._lock:
            if self._crash is not None:
                self._crash["rerun"] = rerun
        self._gpu_changed()

    def _run_restart(self) -> None:
        """On the GPU lane: start the worker now, before the re-run's render (which loads the video model)."""
        start = getattr(self.renderer, "start", None)
        if start is None or self._closed:
            return
        self._set_activity(GPU_RESTARTING)
        snap = self._coordinator.snapshot()
        self._make_room(None, snap.profile.width, snap.profile.height, "the worker's restart")
        try:
            start()
        except Exception as exc:  # noqa: BLE001 - the re-run's render starts (or reports) it again
            _startup_log.warning("GPU worker restart after a crash failed: %s", clip_error(f"{type(exc).__name__}: {exc}"))
        finally:
            with self._lock:
                if self._crash is not None:
                    self._crash["ready_at"] = time.time()
            self._set_activity(None)

    def _switch_renderer(self, effect: Any, job: Any) -> dict[str, Any] | None:
        """Before a render on another bundle than the running worker's, when the two fuse different identity LoRAs (the
        segment's cast changed): report ``switching_model``, release the image model and switch the worker (stop it,
        start one on the job's bundle). Returns the switch's record, or None. Every other switch (MSR's identity hold
        on or off) stays the GPU client's own, inside its render."""
        serving = getattr(self.renderer, "serving", None)
        switch = getattr(self.renderer, "switch_to", None)
        if serving is None or switch is None or not self.cast_bundles:
            return None
        running = serving()
        if running is None or running == job.gpu_bundle_id:
            return None  # no worker up (the render starts the right one), or already the render's bundle
        (_, running_cast), (_, job_cast) = (bindings.cast_of(self.cast_bundles, b) for b in (running, job.gpu_bundle_id))
        if running_cast == job_cast:
            return None  # the same cast LoRAs: MSR's own switch
        self._progress_reporter(effect.effect_id, job.job_id, "action")(Progress(job.job_id, scene_models.SWITCHING_PHASE))
        started = self._clock()
        self._release_stills("the video model is switching")  # klein out before the worker restarts (H1)
        switch(job.gpu_bundle_id)
        return {"from": running, "to": job.gpu_bundle_id, "ms": self._elapsed(started)}

    def _make_room(self, bundle_id: str | None, width: int, height: int, what: str) -> dict[str, Any] | None:
        """The GPU lane's hand-over to video work (a render, a worker's start), the Owner's rule (2026-11-27): "just wait
        if it doesn't have room and run sequentially". When klein is resident, the device's free VRAM is measured now
        and compared with what the video work needs: an LTX render at this size (``still.ltx_render_gib``), the
        worker's own memory when no worker serves ``bundle_id`` yet (``still.LTX_WORKER_GIB``; ``bundle_id`` None: only
        a worker's start), plus the headroom. Without that room (or when it cannot be measured) klein is released
        first; the video work then runs, strictly after it, on this lane. Returns the check's record (None: klein was
        not resident, nothing to decide)."""
        from i_am_the_director_now.imagegen import still as stills

        resident = getattr(self.stills, "resident", False)
        if not (resident() if callable(resident) else resident):
            return None
        serving = getattr(self.renderer, "serving", lambda: None)()
        render = 0.0 if bundle_id is None else stills.ltx_render_gib(width, height)
        worker = stills.LTX_WORKER_GIB if bundle_id is None or serving != bundle_id else 0.0
        need = round(render + worker + stills.HEADROOM_GIB, 2)
        free = self.device_free_gib()
        released = free is None or free < need
        if released:
            self._release_stills(f"no room for the video model beside it ({what})")
        row = {"what": what, "free_gib": free, "need_gib": need, "worker_running": worker == 0.0,
               "klein": "released" if released else "kept"}  # fmt: skip
        _startup_log.info("GPU hand-over to %s: %s GiB free, %s GiB needed: klein %s", what, free, need, row["klein"])
        return row

    # -- early GPU work ------------------------------------------------------------------------------

    def prepare_next_scene(self, preparing: bool, *, hold: bool = False, size: tuple[int, int] | None = None
                           ) -> dict[str, Any]:  # fmt: skip
        """The page opened (``preparing``) or closed the starting-image panel: while it is open klein loads when its
        Hold choice is on; closed without starting, a klein loaded only for the next scene is released. Returns
        :meth:`gpu_view`."""
        self._check_open()
        if not isinstance(preparing, bool) or not isinstance(hold, bool):
            raise SubmissionRejected("preparing and hold are on or off")
        snap = self._coordinator.snapshot()
        if size is None:
            size = (snap.profile.width, snap.profile.height)
        width, height = recipe.check_size(*size)
        with self._lock:
            was_for_next = self._next_scene_hold
            self._next_scene_hold = preparing and hold
            scene_hold = self._scene_hold and bool(snap.epoch)
        if was_for_next and not (preparing and hold) and not scene_hold:  # a klein loaded only for the next scene
            with self._lock:
                self._prepare_klein = None
            self._release_stills("the new scene's Hold choice was withdrawn")
        self._intend(klein=(width, height, "the new scene's Hold choice is on") if preparing and hold else None)
        return self.gpu_view()

    def _intend(self, *, klein: tuple[int, int, str] | None = None) -> None:
        """Record early work (a newer intent replaces an older one) and start it when nothing blocks it."""
        with self._lock:
            if self._closed:
                return
            if klein is not None:
                self._prepare_klein = klein
        self._maybe_prepare()

    def _prepare_blockers(self) -> str | None:
        """Why the outstanding klein preload cannot run now (None: it can, or there is none).

        Never while a GPU transaction runs or other GPU work waits, nor while renders are paused. klein loads only
        beside a ready worker (so its memory checks see the worker). Nothing here starts a worker that is not running:
        the video model is never loaded ahead of need. (Post-S13 W37 removed the early bundle switch, which only I8's
        per-scene official transformer used.)"""
        with self._lock:
            if self._closed:
                return "closed"
            klein, paused = self._prepare_klein, self._renders_paused
            snap = self._coordinator.snapshot()
        if paused:
            return "paused"
        if snap.active is not None or self._gpu_lane.pending():
            return "busy"
        if klein is None:
            return "none"
        status = getattr(self.renderer, "status", None)
        state = status().state if status is not None else None
        serving = getattr(self.renderer, "serving", lambda: None)()
        if serving is None or state == "starting":
            return "no ready worker"
        return None

    def _maybe_prepare(self) -> None:
        if self._prepare_blockers() is not None:
            return
        with self._lock:
            if self._prepare_queued or self._closed:
                return
            self._prepare_queued = True
        self._gpu_lane.put(_PrepareGpu())

    def _run_prepare(self) -> None:
        """On the GPU lane: the klein preload, if nothing blocks it (else it waits for a trigger)."""
        with self._lock:
            self._prepare_queued = False
        if self._prepare_blockers() is None:
            with self._lock:
                width, height, reason = self._prepare_klein  # type: ignore[misc]
                self._prepare_klein = None
            self._prepare_still(width, height, reason)

    def _prepare_still(self, width: int, height: int, reason: str) -> None:
        from i_am_the_director_now.imagegen.still import StillUnavailable

        if self.stills is None or self._klein_excluded():
            return
        model, _ = self.stills.model()
        if model is None:
            return
        row: dict[str, Any] = {"kind": "klein", "reason": reason, "size": [width, height], "at": time.time()}
        job_id = f"preload_{uuid.uuid4().hex[:12]}"
        started = self._clock()
        self._set_activity(GPU_LOADING_IMAGE)
        try:
            made = self.stills.preload(width, height, self._hold_stills.work_dir(job_id))
            row.update(residency=made.residency, load_s=made.load_s, figures=made.figures, ms=self._elapsed(started))
        except StillUnavailable as exc:
            row.update(released=exc.code, detail=str(exc), figures=exc.figures)
        except Exception as exc:  # noqa: BLE001 - the held direction loads it itself (or releases the hold)
            row["error"] = clip_error(f"{type(exc).__name__}: {exc}")
        finally:
            self._hold_stills.discard_work(job_id)
            self._set_activity(None)
        with self._lock:
            self.prepared.append(row)
        _startup_log.info("early image-model load (%s): %s", reason,
                          row.get("error") or row.get("released") or row.get("residency"))  # fmt: skip

    def _klein_excluded(self) -> bool:
        """True when the scene klein would load for cannot hold (identity hold active: the holds exclude each other)."""
        with self._lock:
            enabled = self._identity_hold
        return enabled and self.reference_adapter is not None

    def _set_activity(self, activity: str | None) -> None:
        with self._lock:
            self._gpu_activity = activity
        self._gpu_changed()

    def _gpu_indicator_now(self) -> str | None:
        with self._lock:
            return self._gpu_activity

    def _gpu_changed(self) -> None:
        """Tell the page when the indicator changes (``gpu.worker``: it re-reads the state)."""
        indicator = self._gpu_indicator_now()
        with self._lock:
            if indicator == self._gpu_indicator or self._closed:
                return
            self._gpu_indicator = indicator
        try:
            self._deliver(GpuWorkerObserved(indicator or "ready", self._clock()))
        except Exception as exc:  # noqa: BLE001 - display only
            self._fault(f"gpu indicator: {type(exc).__name__}: {exc}"[:1000])

    def wait_prepared(self, timeout_s: float) -> None:
        """Block until no early GPU work is queued or running (tests, harnesses)."""
        with self._changed:
            ok = self._changed.wait_for(lambda: self._closed or (not self._prepare_queued and self._gpu_activity is None),
                                        timeout_s)  # fmt: skip
        if not ok:
            raise TimeoutError(f"early GPU work still outstanding after {timeout_s:g}s: {self.gpu_view()}")

    def gpu_view(self) -> dict[str, Any]:
        """What the page shows of the GPU lane's early work: ``indicator`` (loading_image_model | restarting | None)
        and its words, the running worker's bundle, and the last early action."""
        indicator = self._gpu_indicator_now()
        with self._lock:
            last = self.prepared[-1] if self.prepared else None
            outstanding = {"klein": self._prepare_klein is not None}
        return {"indicator": indicator, "label": GPU_LABELS.get(indicator) if indicator else None,
                "serving": getattr(self.renderer, "serving", lambda: None)(),
                "outstanding": outstanding, "last": last,
                "recovery": self.recovery_view()}  # fmt: skip

    # -- lifecycle ------------------------------------------------------------------

    # -- actor LoRA training: the training job's host -----------------------------------------------

    def _check_renders(self) -> None:
        with self._lock:
            paused = self._renders_paused
        if paused:
            raise SubmissionRejected(paused)

    @property
    def renders_paused(self) -> str | None:
        """Why new renders are refused now (a LoRA trains), or None."""
        with self._lock:
            return self._renders_paused

    def training_busy_reason(self) -> str | None:
        """None when a GPU job - a LoRA training or a starting image - can start now, else why not
        (user-facing). The jobs exclude each other: each needs the GPU the worker gives up."""
        if self.training is not None and self.training.running:
            return "an actor's LoRA is training; wait for it to finish"
        if self.start_images is not None and self.start_images.running:
            return "a starting image is being made; wait for it to finish"
        return self._renders_busy_reason()

    def _renders_busy_reason(self) -> str | None:
        if self._closed:
            return "the app is stopping"
        snap = self.snapshot()
        if snap.active is not None or snap.pending_revision is not None or snap.director_busy:
            return "a segment is being made; start this when it is published"
        if snap.queued_revisions:  # directions wait (behind a failed one): they would render meanwhile
            return "directions are waiting in the queue; start this when they are made, or clear the queue"
        return None

    def pause_renders(self, reason: str) -> None:
        """Refuse new scenes and directions with ``reason`` until :meth:`resume_renders` (nothing in flight; one GPU
        job at a time holds the pause)."""
        with self._lock:
            self._check_open()
            if self._renders_paused:
                raise SubmissionRejected(f"another GPU job holds the GPU: {self._renders_paused}")
            busy = self._renders_busy_reason()
            if busy:
                raise SubmissionRejected(busy)
            self._renders_paused = reason

    def resume_renders(self) -> None:
        with self._lock:
            self._renders_paused = None
        self._maybe_prepare()  # early work recorded while paused runs now (if nothing blocks it)

    def stop_renderer(self, timeout_s: float = GPU_HANDOFF_WAIT_S) -> dict[str, Any]:
        """Hand the GPU over (the Owner's rule): with renders paused, let early GPU work in flight (a klein preload)
        end - none starts while paused - then release klein and stop the GPU worker (its VRAM and host RAM go to the
        trainer or the image job); nothing starts it again until the next video job needs it (W18). Returns what was
        released."""
        with self._changed:
            idle = self._changed.wait_for(lambda: self._closed or (not self._prepare_queued and self._gpu_activity is None),
                                          timeout_s)  # fmt: skip
        resident = getattr(self.stills, "resident", False)
        klein = bool(resident() if callable(resident) else resident)
        self._release_stills("rendering is paused for a starting image or a training")
        serving = getattr(self.renderer, "serving", lambda: None)()
        status = getattr(self.renderer, "status", None)
        stop = getattr(self.renderer, "stop", None)
        if stop is not None:
            stop()
        state = status().state if status is not None else None
        return {"early_work_idle": idle, "klein_released": klein, "worker_bundle": serving, "worker_state": state}

