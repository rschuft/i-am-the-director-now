"""The end-frame hold and the tone hold: their settings and each render's plan."""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import i_am_the_director_now.domain.end_hold as end_hold
import i_am_the_director_now.domain.tone_hold as tones
from i_am_the_director_now.domain.coordinator import SubmissionRejected
from i_am_the_director_now.domain.runtime_support import END_STATE_PHASE, END_STILL_PHASE, _log, _sha256_file
from i_am_the_director_now.domain.types import RedoMode
from i_am_the_director_now.media import tone


class HoldsMixin:
    """Plans the end-frame and tone holds for :class:`~.runtime_core.SceneRuntime`."""

    # -- end-frame hold ----------------------------------------------------------------

    def hold_view(self) -> dict[str, Any]:
        """The scene's "Hold" switch and the image model's state, as the direction bar shows them."""
        with self._lock:
            enabled = self._scene_hold
            epoch = self._coordinator.snapshot().epoch
        stills = None
        if self.stills is not None:
            try:
                stills = self.stills.view()
            except Exception as exc:  # noqa: BLE001 - display only
                _log.warning("end-frame hold view: %s: %s", type(exc).__name__, exc)
                stills = {"available": False, "note": "the image-edit model could not be read (the log has the details)"}
        available = bool(stills and stills.get("available"))
        return {
            "label": end_hold.LABEL, "tooltip": end_hold.TOOLTIP, "experimental": end_hold.EXPERIMENTAL, "enabled": enabled,
            "epoch": epoch or None, "default": end_hold.SCENE_DEFAULT, "available": available,
            "note": end_hold.NOTE,
            "model_note": (stills or {}).get("note") or "This launch has no image-edit backend: styling is not preserved.",
            "model": (stills or {}).get("model"), "resident": bool((stills or {}).get("resident")),
            "last": (stills or {}).get("last"),
        }  # fmt: skip

    def set_scene_hold(self, enabled: bool) -> dict[str, Any]:
        """Switch the current scene's "Hold" (persisted with the scene; directions submitted without their own toggle
        follow it when they render). Off releases the image model."""
        if not isinstance(enabled, bool):
            raise SubmissionRejected("the scene's Preserve styling switch is on or off")
        with self._lock:
            self._check_open()
            epoch = self._coordinator.snapshot().epoch
            if not epoch or not self.store.set_scene_hold(epoch, enabled):
                raise SubmissionRejected("no scene yet: add a starting image first")
            self._scene_hold = enabled
        if not enabled:
            with self._lock:
                self._prepare_klein = None
            self._release_stills("holds were switched off")
        else:
            profile = self._coordinator.snapshot().profile
            self._intend(klein=(profile.width, profile.height, "the scene's Hold switch turned on"))
        return self.hold_view()

    def _release_stills(self, reason: str) -> None:
        if self.stills is not None:
            try:
                self.stills.release(reason)
            except Exception as exc:  # noqa: BLE001 - a defect is surfaced, never fatal
                self._fault(f"end-still release: {type(exc).__name__}: {exc}"[:1000])

    def _hold_reference(self, job: Any) -> end_hold.HoldReference | None:
        """The render's hold reference (``end_hold.reference_for``), verified by SHA-256; None: none that verifies."""
        starting = None
        if job.starting_image is not None:
            starting = (os.path.realpath(job.starting_image.path), job.starting_image.sha256)
        opening = job.render_mode == "seeded_opening"
        previous = None
        if not opening and job.conditioning_anchor_id is not None:
            for rec in reversed(self.store.records(epoch=job.epoch)):
                if rec.revision < job.revision and rec.result.next_anchor_id == job.conditioning_anchor_id:
                    previous = rec
                    break
        ref = end_hold.reference_for(
            opening=opening, starting=starting,
            anchor=None if opening else (os.path.realpath(job.conditioning_path), job.conditioning_sha256),
            previous_kind=None if previous is None else str(previous.kind),
            previous_revision=None if previous is None else previous.revision,
            previous_hold=None if previous is None else (previous.recipe or {}).get(end_hold.RECORD_KEY),
        )  # fmt: skip
        if ref is None:
            return None
        try:
            return ref if _sha256_file(Path(ref.path)) == ref.sha256 else None
        except OSError:
            return None

    def _end_hold_plan(self, job: Any, identity_active: bool,
                       report: Callable[[str], None] | None = None) -> tuple[str | None, dict[str, Any]]:  # fmt: skip
        """The end-frame hold of one render: the still to guide its last frame (None: released) and its record.
        ``report``: the progress phase of each step that runs (the end state, the still)."""
        from i_am_the_director_now.imagegen.still import StillFailed, StillJob, StillUnavailable

        with self._lock:
            switch = self._scene_hold
            direction = self._directions.get(job.revision)
        toggle = job.hold_requested
        wanted = end_hold.requested(toggle, switch)
        base = {"requested_hold": wanted, "scene_switch": switch, "toggle": toggle}

        def release(code: str, detail: str | None = None, **extra: Any) -> tuple[None, dict[str, Any]]:
            return None, end_hold.record(held=False, reason=code, detail=detail, **base, **extra)

        if job.redo is not None and job.redo.mode is RedoMode.BODY:  # its end is the old take's own
            return release(end_hold.PINNED_END)
        if not wanted:
            return release(end_hold.NOT_HELD)
        if direction is None:
            return release(end_hold.DIRECT_PROMPT)
        if not direction.enhanced or not (direction.prompt or "").strip():
            return release(end_hold.DIRECTOR_FALLBACK, direction.failure_reason)
        if getattr(direction, "appearance_people", None) == 0:
            # The end state is a person's final pose and the edit keeps "the same person"; in a scene
            # whose description counts nobody (after this direction: a newcomer it brings in counts) it would invent
            # one.
            return release(end_hold.NO_PERSON)
        if identity_active:
            return release(end_hold.IDENTITY_HOLD)
        reference = self._hold_reference(job)
        if reference is None:
            return release(end_hold.REFERENCE_UNVERIFIED)
        if self.stills is None:
            return release(end_hold.NO_IMAGE_MODEL, "this launch has no image-edit backend")
        model, note = self.stills.model()
        if model is None:
            return release(end_hold.NO_IMAGE_MODEL, note)
        writer = getattr(self.director, "end_state", None)
        if writer is None:
            return release(end_hold.NO_END_STATE, "the director cannot write end states")
        ref_json = reference.to_json()
        if report is not None:
            report(END_STATE_PHASE)
        # The director's prompt holds the action (W22: there is no separate action text any more).
        written = writer(Path(reference.path), direction.prompt, family=getattr(model, "family", None))
        timings = {"end_state_ms": written.ms}
        said = {"end_state": written.text, "end_state_request_sha256": written.request_sha256, "reference": ref_json}
        guides = tuple(getattr(written, "guides", ()) or ())
        if guides:  # recorded only when guides were composed (records without them are unchanged)
            said["end_state_guides"] = list(guides)
        if written.text is None:
            return release(end_hold.NO_END_STATE, written.failure, timings=timings, **said)
        # Garments the user's words name may change; the prompt describes every garment worn, so it allows none.
        garment = end_hold.garment_conflict(written.text, direction.original_text)
        if garment is not None:
            return release(end_hold.NO_END_STATE, f"the end state names '{garment}', which the direction does not change",
                           timings=timings, **said)  # fmt: skip
        clause = end_hold.end_state_clause(written.text)
        width, height = job.profile.width, job.profile.height
        started = self._clock()
        if report is not None:
            report(END_STILL_PHASE)
        try:
            work = self._hold_stills.work_dir(job.job_id)
            made = self.stills.make(StillJob(job.job_id, reference.path, clause, job.seed, width, height, work),
                                    keep_resident=switch)  # fmt: skip
        except StillUnavailable as exc:
            self._hold_stills.discard_work(job.job_id)
            return release(exc.code, str(exc), timings=timings, figures=exc.figures, **said)
        except Exception as exc:  # noqa: BLE001 - a failed still releases the hold, never the render
            self._hold_stills.discard_work(job.job_id)
            text = str(exc) if isinstance(exc, StillFailed) else f"{type(exc).__name__}: {exc}"
            return release(end_hold.STILL_FAILED, text[:500], timings=timings, **said)
        timings["still_ms"] = round((self._clock() - started) * 1000.0, 1)
        still = {"residency": made.residency, "seconds": made.seconds, "load_s": made.load_s, "wall_s": made.wall_s,
                 "model": made.model, "figures": made.figures, "seed": job.seed % 2**63,
                 "clause": clause}  # fmt: skip
        if getattr(made, "sampling", None):  # the LoRAs fused, those skipped (why), the steps
            still.update(loras=list(made.loras), loras_skipped=list(made.loras_skipped), sampling=dict(made.sampling))
        try:
            path, sha = self._hold_stills.store(job.job_id, made.output, width, height, {
                "job_id": job.job_id, "revision": job.revision, "end_state": written.text, "clause": clause,
                "director_id": written.director_id, "end_state_request_sha256": written.request_sha256,
                "reference": {"sha256": reference.sha256, "source": reference.source, "revision": reference.revision},
                "still": still, "timings": timings,
                **({"end_state_guides": list(guides)} if guides else {})})  # fmt: skip
        except Exception as exc:  # noqa: BLE001
            self._hold_stills.discard_work(job.job_id)
            _log.warning("end still not stored: %s: %s", type(exc).__name__, exc)
            return release(end_hold.STILL_FAILED, "the still could not be stored (the log has the details)",
                           timings=timings, **said)  # fmt: skip
        still.update(path=str(path), sha256=sha, width=width, height=height)
        return str(path), end_hold.record(held=True, **base, still=still, timings=timings, **said)

    # -- hold opening look -------------------------------------------------------------

    def tone_hold_view(self) -> dict[str, Any]:
        with self._lock:
            return tones.view(self._tone_hold)

    def set_tone_hold(self, enabled: bool) -> dict[str, Any]:
        """Switch the tone hold (persisted; applies from the next dispatched render, no reload)."""
        if not isinstance(enabled, bool):
            raise SubmissionRejected("hold opening look is on or off")
        with self._lock:
            self._check_open()
            self.store.save_preferences({tones.PREFERENCE_KEY: enabled})
            self._tone_hold = enabled
        return self.tone_hold_view()

    def _tone_plan(self, job: Any, image: str) -> tones.Plan:
        """The render's tone hold (``domain/tone_hold.py``): the anchor look in force and its recipe record."""
        with self._lock:
            enabled = self._tone_hold
            direction = self._directions.get(job.revision)
        opening = job.render_mode == "seeded_opening"
        previous, previous_revision = None, None
        if not opening and job.conditioning_anchor_id is not None:
            for rec in reversed(self.store.records(epoch=job.epoch)):
                if rec.revision < job.revision and rec.result.next_anchor_id == job.conditioning_anchor_id:
                    previous_revision = rec.revision
                    previous = (rec.recipe or {}).get(tones.RECORD_KEY)
                    break
        starting = job.starting_image

        def measure_upload() -> tone.ToneStats | None:
            if starting is None:
                return None
            try:
                if _sha256_file(Path(starting.path)) != starting.sha256:
                    return None
                return tone.measure_image(Path(starting.path))
            except (OSError, ValueError):
                return None

        return tones.plan(
            enabled=enabled, opening=opening, lighting_requested=bool(getattr(direction, "lighting_requested", False)),
            previous=previous, previous_revision=previous_revision,
            measure_start=lambda: tone.measure_image(Path(image)), measure_upload=measure_upload,
        )  # fmt: skip
