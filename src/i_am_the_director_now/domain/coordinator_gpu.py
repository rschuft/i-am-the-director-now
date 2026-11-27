"""The GPU lane: starting renders, checking each stage's result and publishing the bundle."""

from __future__ import annotations

from i_am_the_director_now.domain.coordinator_records import (
    _SHA_RE,
    _Active,
    _reference_basis,
    _Revision,
    anchor_id_for,
    published_result,
)
from i_am_the_director_now.domain.types import (
    TERMINAL_PHASES,
    ActionPackaged,
    ActionRendered,
    AnchorInfo,
    AnchorStaged,
    BundlePublished,
    DiscardStaging,
    EpochStatus,
    JobFailed,
    JobSpec,
    PackageAction,
    Phase,
    Proposal,
    PublishBundle,
    RedoMode,
    RedoSpec,
    RenderAction,
    RenderOutcome,
    RevisionKind,
    StageAnchor,
)
from i_am_the_director_now.steering.scene_context import APPEARANCE_REQUESTED


class GpuLaneMixin:
    """Runs the GPU lane for :class:`~.coordinator.Coordinator`."""

    # -- GPU lane ----------------------------------------------------------------------

    def _continuation_reference(self, proposal: Proposal) -> tuple[AnchorInfo | None, str]:
        """The reference frame a continuation is guided by, or ``None`` and why."""
        if proposal.appearance_origin == APPEARANCE_REQUESTED:
            return None, "this revision carries out a requested appearance change (the reference would undo it)"
        return self._reference, self._reference_note

    def _dispatch_gpu(self) -> bool:
        if self._active is not None:
            return False
        self._apply_bundle()  # a requested bundle switch lands between transactions
        if self._status in (EpochStatus.NONE, EpochStatus.FAILED):
            return False
        opening = self._rev(self._opening)
        if opening is not None:
            if opening.kind is RevisionKind.LITERAL_ANCHOR and opening.phase is Phase.QUEUED:
                a0 = self._head_anchor
                assert a0 is not None
                job = self._job(opening, None, None, a0.path, a0.sha256, a0.anchor_id)
                eid = self._effect_id()
                self._active = _Active(eid, job, "anchor", staged_anchor=a0)
                self._set_phase(opening, Phase.RENDERING, job_id=job.job_id, stage="anchor")
                self._effects.append(StageAnchor(eid, job, a0))
                return True
            if opening.kind is RevisionKind.SEEDED_OPENING and opening.phase is Phase.DIRECTED:
                assert self._preview is not None
                if opening.direct:  # the seed prompt as typed: nothing a director computed can be obsolete
                    assert opening.resolved_prompt is not None
                    job = self._job(opening, "seeded_opening", opening.resolved_prompt, self._preview.path,
                                    self._preview.sha256, None)  # fmt: skip
                    return self._start_render(opening, job)
                assert opening.proposal is not None
                verdict = self._obsolete_opening(opening.proposal)
                if verdict is not None:
                    action, reason = verdict
                    if action == "fail":
                        self._fail(opening, "director", reason)
                    else:
                        self._drop_proposal(opening, reason)
                    return True
                assert opening.resolved_prompt is not None
                job = self._job(opening, "seeded_opening", opening.resolved_prompt, self._preview.path,
                                self._preview.sha256, None)  # fmt: skip
                return self._start_render(opening, job)
            return False  # nothing else runs until the opening is committed
        if self._status is not EpochStatus.READY:
            return False
        rec = self._rev(self._pending)
        if rec is None or rec.phase is not Phase.DIRECTED:
            return False
        if rec.redo_spec is not None:
            return self._dispatch_redo(rec, rec.redo_spec)
        if rec.direct:  # the typed text as is; the scene's reference frame still guides it
            head = self._head_anchor
            assert head is not None and rec.resolved_prompt is not None
            job = self._job(rec, "continuation", rec.resolved_prompt, head.path, head.sha256, head.anchor_id,
                            self._reference, self._reference_note)  # fmt: skip
            self._pending = None
            self._promote_next()
            return self._start_render(rec, job)
        assert rec.proposal is not None and self._head_anchor is not None
        verdict = self._obsolete_continuation(rec.proposal)
        if verdict is not None:
            action, reason = verdict
            if action == "fail":
                self._fail(rec, "director", reason)
            else:
                self._drop_proposal(rec, reason)
            return True
        head = self._head_anchor
        reference, note = self._continuation_reference(rec.proposal)
        assert rec.resolved_prompt is not None
        job = self._job(rec, "continuation", rec.resolved_prompt, head.path, head.sha256, head.anchor_id, reference,
                        note)  # fmt: skip
        self._pending = None
        self._promote_next()
        return self._start_render(rec, job)

    def _dispatch_redo(self, rec: _Revision, spec: RedoSpec) -> bool:
        """Render a redo from the segment's own start, while it can still publish."""
        stale = self._redo_stale(spec)
        if stale is not None:
            self._fail(rec, "redo", stale)
            return True
        if not rec.direct:
            assert rec.proposal is not None
            verdict = self._obsolete_redo(rec.proposal, spec)
            if verdict is not None:
                action, reason = verdict
                if action == "fail":
                    self._fail(rec, "director", reason)
                else:
                    self._drop_proposal(rec, reason)
                return True
        assert rec.resolved_prompt is not None and self._preview is not None
        if spec.base is None:  # the seeded opening's take: from the upload, as the opening rendered
            job = self._job(rec, "seeded_opening", rec.resolved_prompt, self._preview.path, self._preview.sha256, None)
        else:
            reference, note = spec.reference, spec.reference_note
            if rec.proposal is not None and rec.proposal.appearance_origin == APPEARANCE_REQUESTED:
                reference, note = self._continuation_reference(rec.proposal)
            job = self._job(rec, "continuation", rec.resolved_prompt, spec.base.path, spec.base.sha256,
                            spec.base.anchor_id, reference, note)  # fmt: skip
        self._pending = None
        self._promote_next()  # the waiting directions continue from the new take
        return self._start_render(rec, job)

    def _start_render(self, rec: _Revision, job: JobSpec) -> bool:
        eid = self._effect_id()
        self._active = _Active(eid, job, "render")
        self._set_phase(
            rec, Phase.RENDERING, job_id=job.job_id, stage="render", conditioning_sha256=job.conditioning_sha256
        )
        self._effects.append(RenderAction(eid, job))
        return True

    def _gpu_outcome(self, ev: object, stage: str | None) -> tuple[_Active, _Revision] | None:
        active = self._active
        if active is None or active.effect_id != getattr(ev, "effect_id", None) or (stage and active.stage != stage):
            self._ignored(ev)
            return None
        rec = self._rev(active.job.revision)
        if active.stale or rec is None or rec.phase in TERMINAL_PHASES or active.job.epoch != self._epoch:
            self._discard_active("result of a superseded job (newer starting image)")
            return None
        return active, rec

    def _discard_active(self, reason: str) -> None:
        active = self._active
        assert active is not None
        self._active = None
        self._emit("job.discarded", active.job.revision, epoch=active.job.epoch, job_id=active.job.job_id,
                   stage=active.stage, reason=reason)  # fmt: skip
        self._effects.append(DiscardStaging(self._effect_id(), active.job.job_id, reason))

    def _reject(self, active: _Active, rec: _Revision, stage: str, error: str) -> None:
        self._active = None
        self._fail(rec, stage, error)
        self._effects.append(DiscardStaging(self._effect_id(), active.job.job_id, f"{stage} failed"))

    def _render_problems(self, job: JobSpec, out: RenderOutcome) -> list[str]:
        problems = []
        if (out.job_id, out.revision) != (job.job_id, job.revision):
            problems.append(f"result {out.job_id}/r{out.revision} is not job {job.job_id}/r{job.revision}")
        if out.mode != job.render_mode:
            problems.append(f"mode {out.mode} != {job.render_mode}")
        active_bundle = self._active_bundle(job)
        if out.model_bundle_id != job.gpu_bundle_id or job.gpu_bundle_id != active_bundle:
            problems.append(f"model bundle {out.model_bundle_id} is not the active {active_bundle}")
        size = lambda p: (p.width, p.height, p.fps)  # noqa: E731 - the length is per segment
        if size(out.profile) != size(job.profile) or size(job.profile) != size(self._profile):
            problems.append(f"render profile {out.profile} is not the scene's {self._profile}")
        lengths = self.config.segment_lengths
        if lengths and out.profile.frames not in lengths:
            problems.append(f"a {out.profile.frames}-frame segment is not a valid segment length")
        if job.redo is not None and job.redo.frames is not None and out.profile.frames != job.redo.frames:
            problems.append(f"a body redo of a {job.redo.frames}-frame take rendered {out.profile.frames} frames")
        if out.conditioning_sha256 != job.conditioning_sha256:
            problems.append("the conditioning image changed during dispatch")
        if job.redo is not None:
            problems += self._redo_problems(job)
        elif job.kind is RevisionKind.CONTINUATION:
            head = self._head_anchor
            if head is None or head.sha256 != job.conditioning_sha256:
                problems.append("its conditioning anchor is no longer the committed head")
        if job.kind is RevisionKind.SEEDED_OPENING:
            if self._preview is None or self._preview.sha256 != job.conditioning_sha256:
                problems.append("its first frame is not this epoch's upload")
        return problems

    def _next_stage(self, active: _Active, stage: str) -> None:
        """The active transaction moves on to its next GPU-lane step (``job.stage`` for the progress bar)."""
        active.stage, active.effect_id, active.progress = stage, self._effect_id(), None
        self._emit("job.stage", active.job.revision, epoch=active.job.epoch, job_id=active.job.job_id, stage=stage)

    def _on_rendered(self, ev: ActionRendered) -> None:
        found = self._gpu_outcome(ev, "render")
        if found is None:
            return
        active, rec = found
        rec.timings["render_ms"] = ev.elapsed_ms
        rec.timings["worker_ms"] = ev.outcome.worker_ms
        rec.conditioning = ev.outcome.conditioning
        rec.recipe = ev.outcome.recipe
        attached = (ev.outcome.recipe or {}).get("adapter")
        if attached and rec.references is not None:
            # Identity hold attached the references to this render through the adapter.
            rec.references = {**rec.references, "attached": True, "adapter": attached.get("id")}
        problems = self._render_problems(active.job, ev.outcome)
        if problems:
            self._reject(active, rec, "render", "stale or mismatched render result: " + "; ".join(problems))
            return
        rec.profile = ev.outcome.profile  # the record carries the segment's own length
        self._next_stage(active, "package")
        self._effects.append(PackageAction(active.effect_id, active.job))

    def _on_packaged(self, ev: ActionPackaged) -> None:
        found = self._gpu_outcome(ev, "package")
        if found is None:
            return
        active, rec = found
        rec.timings["package_ms"] = ev.elapsed_ms
        if not _SHA_RE.match(ev.anchor_sha256):
            self._reject(active, rec, "package", "the packaged anchor has no valid sha256")
            return
        if active.job.kind is RevisionKind.SEEDED_OPENING and ev.anchor_sha256 == active.job.conditioning_sha256:
            self._reject(active, rec, "package", "a seeded opening must not keep the uploaded image as the frame the scene continues from")
            return
        anchor = AnchorInfo(anchor_id_for(rec.revision), ev.anchor_sha256, ev.anchor_path, rec.revision,
                            "render_last_frame")  # fmt: skip
        spec = active.job.redo
        if spec is not None and spec.mode is RedoMode.BODY:
            # A body redo keeps the old take's end, so it must end on exactly the segment's anchor.
            end = spec.end_anchor
            assert end is not None
            if ev.anchor_sha256 != end.sha256:
                self._reject(active, rec, "package", "the new take does not end on the segment's anchor (its kept "
                             "frames did not survive packaging); the segment keeps its take")  # fmt: skip
                return
            anchor = AnchorInfo(end.anchor_id, end.sha256, ev.anchor_path, end.revision, "render_last_frame")
        active.staged_anchor = anchor
        self._set_phase(rec, Phase.PACKAGED, anchor_id=anchor.anchor_id, anchor_sha256=anchor.sha256)
        self._validate_and_publish(active, rec)

    def _on_anchor_staged(self, ev: AnchorStaged) -> None:
        found = self._gpu_outcome(ev, "anchor")
        if found is None:
            return
        active, rec = found
        rec.timings["anchor_ms"] = ev.elapsed_ms
        assert active.staged_anchor is not None
        if ev.anchor_sha256 != active.staged_anchor.sha256:
            self._reject(active, rec, "anchor", "the staged anchor is not the normalized upload")
            return
        self._validate_and_publish(active, rec)

    def _validate_and_publish(self, active: _Active, rec: _Revision) -> None:
        """The transaction's media is staged: check the commit rules, then publish it."""
        self._set_phase(rec, Phase.VALIDATED)
        problems = self._commit_problems(active)
        if problems:
            self._reject(active, rec, "publish", "; ".join(problems))
            return
        self._next_stage(active, "publish")
        self._effects.append(PublishBundle(active.effect_id, active.job, active.job.bundle_id))

    def _commit_problems(self, active: _Active) -> list[str]:
        job = active.job
        problems = []
        if job.epoch != self._epoch:
            problems.append(f"job of epoch {job.epoch}, scene is epoch {self._epoch}")
        active_bundle = self._active_bundle(job)
        if job.gpu_bundle_id != active_bundle:
            problems.append(f"rendered with {job.gpu_bundle_id}, active model bundle is {active_bundle}")
        if job.redo is not None:
            problems += self._redo_problems(job)
        elif job.kind is RevisionKind.CONTINUATION:
            head = self._head_anchor
            if head is None or head.sha256 != job.conditioning_sha256:
                problems.append("its conditioning anchor is no longer the committed head")
        return problems

    def _redo_problems(self, job: JobSpec) -> list[str]:
        """A redo publishes only while it replaces the slot's active take, from the segment's own start."""
        spec = job.redo
        assert spec is not None
        problems = []
        stale = self._redo_stale(spec)
        if stale is not None:
            problems.append(stale)
        start = self._preview.sha256 if spec.base is None and self._preview is not None else (
            None if spec.base is None else spec.base.sha256)  # fmt: skip
        if start != job.conditioning_sha256:
            problems.append("its first frame is not the segment's start")
        return problems

    def _on_published(self, ev: BundlePublished) -> None:
        found = self._gpu_outcome(ev, "publish")
        if found is None:
            return
        active, rec = found
        job, staged = active.job, active.staged_anchor
        assert staged is not None
        rec.timings["publish_ms"] = ev.elapsed_ms
        if ev.bundle_id != job.bundle_id or ev.anchor_sha256 != staged.sha256:
            self._active = None
            self._fail(rec, "publish", f"published bundle {ev.bundle_id} does not match job {job.job_id}")
            return
        anchor = AnchorInfo(staged.anchor_id, staged.sha256, ev.anchor_path, staged.revision, staged.source)
        if job.redo is not None:
            self._published_take(rec, job.redo, ev, anchor)
            return
        self._head_anchor, self._head_bundle, self._head_revision = anchor, ev.bundle_id, rec.revision
        self._head_slot = rec.revision
        if job.kind is not RevisionKind.CONTINUATION or rec.appearance_origin == APPEARANCE_REQUESTED:
            # The scene's reference frame: its committed opening anchor (A0), or the committed result
            # of a requested appearance change; kept in the published bundle.
            self._reference = anchor
            self._reference_note = _reference_basis(anchor, None, opening=job.kind is not RevisionKind.CONTINUATION)
        if job.kind is not RevisionKind.LITERAL_ANCHOR:
            # An accepted render advances the scene context with the committed anchor. The
            # request is recorded as requested, never as an observed fact. An appearance anchor
            # this revision wrote (observed at the opening, or changed as requested) is committed.
            assert rec.instruction is not None
            self._context = self._context.with_committed_beat(
                context_revision=self._take_context_revision(), revision=rec.revision, requested=rec.instruction,
                appearance=rec.appearance, appearance_origin=rec.appearance_origin,
                appearance_references=rec.appearance_references, appearance_people=rec.appearance_people,
            )  # fmt: skip
        has_action = job.kind is not RevisionKind.LITERAL_ANCHOR
        rec.result = published_result(ev.bundle_id, has_action, anchor)
        if ev.at is not None and rec.received_at is not None:
            rec.timings["total_ms"] = round((ev.at - rec.received_at) * 1000.0, 1)
        self._active = None
        if rec.revision == self._opening:
            self._opening = None
            self._status = EpochStatus.READY
        self._set_phase(rec, Phase.PUBLISHED, bundle_id=ev.bundle_id)
        self._emit(
            "bundle.published", rec.revision, bundle_id=ev.bundle_id, kind=ev.kind, anchor_id=anchor.anchor_id,
            anchor_sha256=anchor.sha256, context_revision=self._context.context_revision,
        )  # fmt: skip
        self._commit = (anchor, ev.bundle_id, self._context)

    def _published_take(self, rec: _Revision, spec: RedoSpec, ev: BundlePublished, anchor: AnchorInfo) -> None:
        """A redo's take is published: it becomes its slot's active take.

        A latest redo's anchor becomes the head (nothing follows it); the scene context is the one after the slot
        before, advanced by this take, and the scene reference frame what it was before the slot unless this take
        set it (the opening's take, or a requested appearance change). A body redo ends on the segment's own anchor:
        the head stays, and only the slot's beat in the director context changes to this take's request.
        """
        assert rec.instruction is not None
        self._takes[spec.slot] = rec.revision
        self._take_changes.append((rec.epoch, spec.slot, rec.revision))
        rec.result = published_result(ev.bundle_id, True, anchor)
        if ev.at is not None and rec.received_at is not None:
            rec.timings["total_ms"] = round((ev.at - rec.received_at) * 1000.0, 1)
        self._active = None
        if spec.mode is RedoMode.LATEST:
            self._head_anchor, self._head_bundle, self._head_revision = anchor, ev.bundle_id, rec.revision
            self._head_slot = spec.slot
            self._context = spec.base_context.with_committed_beat(
                context_revision=self._take_context_revision(), revision=rec.revision, requested=rec.instruction,
                appearance=rec.appearance, appearance_origin=rec.appearance_origin,
                appearance_references=rec.appearance_references, appearance_people=rec.appearance_people,
            )  # fmt: skip
            self._set_reference_after(anchor, spec.base is None, rec.appearance_origin, spec.reference,
                                      spec.reference_note)  # fmt: skip
            self._commit = (anchor, ev.bundle_id, self._context)
        else:
            self._replace_beat(spec.replaces, rec.revision, rec.instruction)
            self._take_published = (ev.bundle_id, rec.epoch, rec.revision)
        self._set_phase(rec, Phase.PUBLISHED, bundle_id=ev.bundle_id)
        self._emit(
            "bundle.published", rec.revision, bundle_id=ev.bundle_id, kind=ev.kind, anchor_id=anchor.anchor_id,
            anchor_sha256=anchor.sha256, context_revision=self._context.context_revision, slot=spec.slot,
            redo=str(spec.mode), replaces=spec.replaces, replaces_bundle_id=spec.replaces_bundle_id,
            position=spec.position,
        )  # fmt: skip

    def _on_job_failed(self, ev: JobFailed) -> None:
        found = self._gpu_outcome(ev, None)
        if found is not None:
            active, rec = found
            if ev.crashed and self._may_rerun(rec):  # cut off by a crash, not failed: run it again
                self._interrupt(active, rec, ev.error, "crash", ev.at)
            else:
                self._reject(active, rec, ev.stage, ev.error)
