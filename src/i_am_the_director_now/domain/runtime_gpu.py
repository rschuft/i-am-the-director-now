"""The GPU worker's state: crash recovery, early work for the next scene, pausing renders and switching."""

from __future__ import annotations

import time
import uuid
from typing import Any

import i_am_the_director_now.domain.lora_bindings as bindings
import i_am_the_director_now.domain.references as refs
import i_am_the_director_now.domain.scene_model as scene_models
from i_am_the_director_now.domain.coordinator import SubmissionRejected
from i_am_the_director_now.domain.runtime_support import (
    GPU_HANDOFF_WAIT_S,
    GPU_LABELS,
    GPU_LOADING_IMAGE,
    GPU_RESTARTING,
    GPU_SWITCHING,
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
        """Before a render on another bundle than the running worker's, when one of the two is the official
        (Ingredients) bundle (I8) or the two fuse different identity LoRAs (the segment's cast changed):
        report ``switching_model``, release the image model and switch the worker (stop it, start one on the job's
        bundle). Returns the switch's record, or None. Every other switch (MSR's identity hold on or off) stays the GPU
        client's own, inside its render, exactly as before I8."""
        serving = getattr(self.renderer, "serving", None)
        switch = getattr(self.renderer, "switch_to", None)
        official = None if self.hold_bundles is None else self.hold_bundles.get(refs.MECHANISM_INGREDIENTS)
        if serving is None or switch is None or (official is None and not self.cast_bundles):
            return None
        running = serving()
        if running is None or running == job.gpu_bundle_id:
            return None  # no worker up (the render starts the right one), or already the render's bundle
        (running_base, running_cast), (job_base, job_cast) = (bindings.cast_of(self.cast_bundles, b)
                                                              for b in (running, job.gpu_bundle_id))  # fmt: skip
        if (official is None or official not in (running_base, job_base)) and running_cast == job_cast:
            return None  # not I8's, and the same cast LoRAs: MSR's own switch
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

    def _next_scene_bundle(self) -> str:
        """The bundle a scene started now would render on (I8's choice; the official files are checked)."""
        return self._choose_scene_model().bundle_id

    def _settings_intent(self) -> tuple[str, str] | None:
        """After an identity-hold change: the bundle the next render will need, i.e. the next scene's when the change
        applies to the next scene (Ingredients), else the current scene's (MSR: from the next segment)."""
        if self.hold_bundles is None:
            return None
        view = self.identity_hold_view()
        if view.get("applies_to") == "the next scene" or not self._coordinator.snapshot().epoch:
            return (self._render_target(self._next_scene_bundle(), scene=False),
                    "identity hold changed for the next scene")  # fmt: skip
        return self._render_target(self._scene_target()), "identity hold changed from the next segment"

    def prepare_next_scene(self, preparing: bool, *, hold: bool = False, size: tuple[int, int] | None = None
                           ) -> dict[str, Any]:  # fmt: skip
        """The page opened (``preparing``) or closed the starting-image panel: while it is open the idle worker serves
        the next scene's bundle (and klein loads when its Hold choice is on); closed without starting, the current
        scene's bundle again (and a klein loaded only for the next scene is released). Returns :meth:`gpu_view`."""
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
        if preparing:
            bundle = ((self._render_target(self._next_scene_bundle(), scene=False), "the starting-image panel is open")
                      if self.hold_bundles else None)  # fmt: skip
            self._intend(bundle=bundle, klein=(width, height, "the new scene's Hold choice is on") if hold else None)
        else:
            bundle = None
            if self.hold_bundles is not None and snap.epoch:
                bundle = (self._render_target(self._scene_target()), "the starting-image panel closed")
            self._intend(bundle=bundle)
        return self.gpu_view()

    def _intend(self, *, bundle: tuple[str, str] | None = None, klein: tuple[int, int, str] | None = None) -> None:
        """Record early work (a newer intent replaces an older one) and start it when nothing blocks it."""
        with self._lock:
            if self._closed:
                return
            if bundle is not None:
                self._prepare_bundle = bundle
            if klein is not None:
                self._prepare_klein = klein
        self._maybe_prepare()

    def _prepare_blockers(self) -> tuple[str | None, str | None]:
        """Why the outstanding bundle switch and klein preload cannot run now (None: it can, or there is none).

        Never while a GPU transaction runs or other GPU work waits, nor while renders are paused. A switch runs while
        nothing renders; to another bundle than the one new work of the current scene uses, only while nothing of it
        is in flight (never under a scene that is still rendering); never while a worker is still starting. klein
        loads only beside a ready worker (so its memory checks see the worker), after any outstanding switch. Nothing
        here starts a worker that is not running: the video model is never loaded ahead of need."""
        with self._lock:
            if self._closed:
                return "closed", "closed"
            bundle, klein, paused = self._prepare_bundle, self._prepare_klein, self._renders_paused
            snap = self._coordinator.snapshot()
        if paused:
            return "paused", "paused"
        if snap.active is not None or self._gpu_lane.pending():
            return "busy", "busy"
        status = getattr(self.renderer, "status", None)
        state = status().state if status is not None else None
        why_bundle = None
        if bundle is None:
            why_bundle = "none"
        elif state == "starting":
            why_bundle = "starting"
        elif bundle[0] != snap.gpu_bundle_id and (snap.pending_revision is not None or snap.director_busy
                                                  or snap.queued_revisions):
            why_bundle = "the scene is rendering"
        why_klein = None
        if klein is None:
            why_klein = "none"
        elif bundle is not None:
            why_klein = "a switch comes first"
        else:
            serving = getattr(self.renderer, "serving", lambda: None)()
            if serving is None or state == "starting":
                why_klein = "no ready worker"
        return why_bundle, why_klein

    def _maybe_prepare(self) -> None:
        why_bundle, why_klein = self._prepare_blockers()
        if why_bundle is not None and why_klein is not None:
            return
        with self._lock:
            if self._prepare_queued or self._closed:
                return
            self._prepare_queued = True
        self._gpu_lane.put(_PrepareGpu())

    def _run_prepare(self) -> None:
        """On the GPU lane: the bundle switch, then klein, each if nothing blocks it (else it waits for a trigger)."""
        with self._lock:
            self._prepare_queued = False
        why_bundle, why_klein = self._prepare_blockers()
        if why_bundle is None:
            with self._lock:
                target, reason = self._prepare_bundle  # type: ignore[misc]
                self._prepare_bundle = None
            self._prepare_switch(target, reason)
            return  # klein in the next round (this lane item's end asks for it)
        if why_klein is None:
            with self._lock:
                width, height, reason = self._prepare_klein  # type: ignore[misc]
                self._prepare_klein = None
            self._prepare_still(width, height, reason)

    def _prepare_switch(self, target: str, reason: str) -> None:
        serving = getattr(self.renderer, "serving", lambda: None)()
        switch = getattr(self.renderer, "switch_to", None)
        official = None if self.hold_bundles is None else self.hold_bundles.get(refs.MECHANISM_INGREDIENTS)
        # A bundle with a cast's identity LoRAs counts as its base here. Only I8's model change switches
        # early; a cast change waits for the render that needs it (the next scene's cast is not known yet).
        bases = tuple(bindings.cast_of(self.cast_bundles, b)[0] if b is not None else None for b in (serving, target))
        if serving is None or serving == target or switch is None or official not in bases:
            # Nothing to switch: a worker that is not running starts with the next render, as before, and every other
            # switch (MSR's identity hold, from the next segment) stays the GPU client's own, inside its render (I5b).
            return
        row: dict[str, Any] = {"kind": "switch", "from": serving, "to": target, "reason": reason, "at": time.time()}
        started = self._clock()
        self._set_activity(GPU_SWITCHING)
        try:
            if serving is not None:
                self._release_stills("the video model is switching")  # klein out before the worker restarts (H1)
            switch(target)
            row["ms"] = self._elapsed(started)
        except Exception as exc:  # noqa: BLE001 - the next render switches (or starts) the worker itself
            row["error"] = clip_error(f"{type(exc).__name__}: {exc}")
            _startup_log.warning("early GPU bundle switch failed (the next render switches): %s", row["error"])
        finally:
            self._set_activity(None)
        with self._lock:
            self.prepared.append(row)
        _startup_log.info("early GPU bundle switch %s -> %s (%s): %s", serving, target, reason,
                          row.get("error") or f"{row.get('ms')} ms")  # fmt: skip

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
            for_next = self._next_scene_hold
            enabled = self._identity_hold
            model = self._scene_model
        mechanism = self._mechanism() if enabled else None
        if for_next:  # the next scene: Ingredients (its own bundle) or MSR would be active
            return mechanism is not None
        return (model is not None and model.ingredients) or mechanism == refs.MECHANISM_MSR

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
        """Block until no early GPU work is queued or running and no bundle switch is outstanding (tests, harnesses)."""
        with self._changed:
            ok = self._changed.wait_for(lambda: self._closed or (not self._prepare_queued and self._gpu_activity is None
                                                                  and self._prepare_bundle is None), timeout_s)  # fmt: skip
        if not ok:
            raise TimeoutError(f"early GPU work still outstanding after {timeout_s:g}s: {self.gpu_view()}")

    def gpu_view(self) -> dict[str, Any]:
        """What the page shows of the GPU lane's early work: ``indicator`` (switching | loading_image_model |
        restarting | None) and its words, the running worker's bundle, and the last early action."""
        indicator = self._gpu_indicator_now()
        with self._lock:
            last = self.prepared[-1] if self.prepared else None
            outstanding = {"bundle": None if self._prepare_bundle is None else self._prepare_bundle[0],
                           "klein": self._prepare_klein is not None}  # fmt: skip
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
        """None when a GPU job - a LoRA training or a reference sheet - can start now, else why not
        (user-facing). The two jobs exclude each other: each needs the GPU the worker gives up."""
        if self.training is not None and self.training.running:
            return "an actor's LoRA is training; wait for it to finish"
        if self.sheets is not None and self.sheets.running:
            return "a reference sheet is being made; wait for it to finish"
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
        """Hand the GPU over (the Owner's rule): with renders paused, let early GPU work in flight (an
        I8 switch, a klein preload) end - none starts while paused - then release klein and stop the GPU worker (its
        VRAM and host RAM go to the trainer or the sheet); nothing starts it again until the next video job needs it
        (W18). Returns what was released."""
        with self._changed:
            idle = self._changed.wait_for(lambda: self._closed or (not self._prepare_queued and self._gpu_activity is None),
                                          timeout_s)  # fmt: skip
        resident = getattr(self.stills, "resident", False)
        klein = bool(resident() if callable(resident) else resident)
        self._release_stills("rendering is paused for a reference sheet or a training")
        serving = getattr(self.renderer, "serving", lambda: None)()
        status = getattr(self.renderer, "status", None)
        stop = getattr(self.renderer, "stop", None)
        if stop is not None:
            stop()
        state = status().state if status is not None else None
        return {"early_work_idle": idle, "klein_released": klein, "worker_bundle": serving, "worker_state": state}

