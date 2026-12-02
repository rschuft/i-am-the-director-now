"""What the runtime reports to the coordinator: references, render bundles, the worker, LoRAs, prompts, progress."""

from __future__ import annotations

from typing import Any

import i_am_the_director_now.domain.lora_bindings as bindings
import i_am_the_director_now.domain.references as refs
from i_am_the_director_now.domain.coordinator_records import SubmissionRejected, _Revision
from i_am_the_director_now.domain.types import (
    ActorLorasObserved,
    DirectorAdopted,
    DirectorPromptObserved,
    EpochStatus,
    GpuBundleRequested,
    GpuWorkerObserved,
    PicturesObserved,
    JobSpec,
    ReferenceImage,
    ReferencesChanged,
    RenderProgress,
)
from i_am_the_director_now.domain.user_error import words_or_raise


class ObservedMixin:
    """Takes the runtime's observations for :class:`~.coordinator.Coordinator`."""

    def _take_references(self, rec: _Revision) -> None:
        """The revision uses the scene's reference set as it is now (a later change applies from the next)."""
        assert self._preview is not None
        rec.ref_set = self._references  # kept while it waits, whatever changes after it
        self._ref_sets_step.append((rec.revision, rec.ref_set))  # persisted (Retry, a re-run)
        rec.ref_images = refs.used(self._references)
        rec.references = refs.record_for(self._references, self._preview.path, self._preview.sha256,
                                         self._references_last, previous_bindings=self._bindings_last,
                                         loras=self._loras, previous_views=self._views_last)  # fmt: skip
        self._references_last = rec.references["set_sha256"]
        self._bindings_last = rec.references.get("lora_bindings_sha256")
        self._views_last = rec.references.get("views_sha256")

    def _on_references(self, ev: ReferencesChanged) -> None:
        if self._status is EpochStatus.NONE:
            raise SubmissionRejected("no scene yet: references come with a starting image")
        if self._status is EpochStatus.FAILED:
            raise SubmissionRejected("the scene opening failed: upload a starting image again")
        if ev.change not in refs.CHANGES:
            raise SubmissionRejected(f"unknown reference change {ev.change!r}")
        try:
            references = refs.check_set(ev.references)
        except refs.ReferenceRejected as exc:
            raise SubmissionRejected(words_or_raise(exc)) from None
        self._references = references
        self._references_step = (self._epoch, references)
        # Ids and hashes only: labels are the user's words and stay out of the event log.
        self._emit("scene.references", None, change=ev.change, count=len(references),
                   set_sha256=refs.set_sha256(refs.usable(references)) if references else None,
                   ref_ids=[r.ref_id for r in references])  # fmt: skip

    def _on_bundle_requested(self, ev: GpuBundleRequested) -> None:
        self._request_bundle(ev, self._checked_models(ev))

    def _checked_models(self, ev: GpuBundleRequested) -> tuple[dict, Any]:
        """The identity LoRAs and per-cast bundles ``ev`` makes the next ones (nothing changes): they must serve its
        bundle with every cast."""
        if not isinstance(ev.bundle_id, str) or not ev.bundle_id:
            raise SubmissionRejected("a GPU bundle id is required")
        now_loras, now_cast = self._next_models if self._next_models is not None else (self._loras, self._cast_bundles)
        loras = now_loras if ev.identity_loras is None else {lora.id: lora for lora in ev.identity_loras}
        cast_bundles = now_cast if ev.cast_bundles is None else ev.cast_bundles
        problem = bindings.cast_bundles_problem(cast_bundles, ev.bundle_id, loras)
        if problem is not None:
            raise SubmissionRejected(problem)
        return loras, cast_bundles

    def _request_bundle(self, ev: GpuBundleRequested, models: tuple[dict, Any]) -> None:
        self._next_gpu_bundle = ev.bundle_id
        self._next_models = models  # the models were re-selected: they land with the bundle
        self._emit("gpu.bundle_requested", None, bundle_id=ev.bundle_id, reason=ev.reason)
        self._apply_bundle()

    def _on_worker_observed(self, ev: GpuWorkerObserved) -> None:
        """Display only (the page re-reads the GPU lane's state); nothing is recorded."""
        if not isinstance(ev.state, str) or not ev.state:
            raise SubmissionRejected("a GPU worker state is required")
        self._emit("gpu.worker", None, state=ev.state)

    def _on_pictures_observed(self, ev: PicturesObserved) -> None:
        """W86: display only (every open page reads its end-picture places again); nothing is recorded."""
        if not isinstance(ev.scope, str) or not ev.scope:
            raise SubmissionRejected("a storyboard scope is required")
        self._emit("pictures.changed", None, scope=ev.scope)

    def _render_bundle(self, images: tuple[ReferenceImage, ...]) -> str:
        """The bundle a render with the reference set ``images`` uses: the scene's base bundle with the identity LoRAs
        of its cast actors fused, and every loaded one given to no actor (checked complete whenever
        the base or the LoRAs change)."""
        person = [lora.id for lora in self._loras.values() if lora.person]  # never global
        fused = bindings.fused_lora_ids(images, self._loras, self._actor_loras, person)
        return bindings.cast_bundle(self._cast_bundles, self._gpu_bundle, fused)

    def _active_bundle(self, job: JobSpec) -> str:
        """The bundle ``job`` must have rendered with to be validated and published now (its cast on the current base;
        a set the re-selected models no longer know names the base, which then cannot match)."""
        try:
            return self._render_bundle(job.references)
        except ValueError:
            return self._gpu_bundle

    def render_bundle(self, images: tuple[ReferenceImage, ...]) -> str:
        """:meth:`_render_bundle` for the runtime (the bundle the next render of ``images`` needs)."""
        return self._render_bundle(images)

    def _apply_bundle(self) -> None:
        """Switch to the requested GPU bundle when no transaction is active (none renders with two bundles)."""
        wanted = self._next_gpu_bundle
        if wanted is None or self._active is not None:
            return
        self._next_gpu_bundle = None
        if self._next_models is not None:  # W12: a render still running kept the models it was dispatched with
            (self._loras, self._cast_bundles), self._next_models = self._next_models, None
        if wanted != self._gpu_bundle:
            previous, self._gpu_bundle = self._gpu_bundle, wanted
            self._emit("gpu.bundle", None, bundle_id=wanted, previous=previous)

    def _on_actor_loras(self, ev: ActorLorasObserved) -> None:
        """From the next job on, LoRAs given to an actor are fused only into its segments."""
        self._actor_loras = frozenset(ev.bindings)

    def _on_director_adopted(self, ev: DirectorAdopted) -> None:
        """W17: the director the launch did not have started: proposals are its from now on (a direction dispatched before,
        one a restart restored, waited for it and is computed by it)."""
        if not isinstance(ev.director_id, str) or not ev.director_id:
            raise SubmissionRejected("a director id is required")
        if ev.director_id != self._director_id:
            previous, self._director_id = self._director_id, ev.director_id
            self._emit("director.adopted", None, director_id=ev.director_id, previous=previous)

    def _on_prompt(self, ev: DirectorPromptObserved) -> None:
        if ev.sha256 and ev.sha256 != self._prompt_sha:
            self._prompt_sha = ev.sha256
            self._emit("director.prompt", None, sha256=ev.sha256)

    def _on_progress(self, ev: RenderProgress) -> None:
        """The active job's render progressed; anything else (a finished or other job) is dropped quietly."""
        active = self._active
        if active is None or active.effect_id != ev.effect_id or active.job.job_id != ev.job_id or active.stale:
            return
        progress: dict[str, Any] = {"render": ev.render, "phase": ev.phase, "step": ev.step, "steps": ev.steps}
        frames = ev.frames if ev.frames is not None else (active.progress or {}).get("frames")
        if frames is not None:  # the segment's chosen length, once known
            progress["frames"] = frames
        active.progress = progress
        self._emit("job.progress", active.job.revision, epoch=active.job.epoch, job_id=active.job.job_id,
                   stage=active.stage, **progress)  # fmt: skip
