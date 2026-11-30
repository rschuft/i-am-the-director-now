"""Running the coordinator's effects on the lanes: director calls, renders, packaging and publishing."""

from __future__ import annotations

import dataclasses
import os
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import i_am_the_director_now.domain.references as refs
import i_am_the_director_now.application.tone_hold as tones
from i_am_the_director_now.application.runtime_downloads import LENGTH_DECLINED
from i_am_the_director_now.application.runtime_support import (
    LENGTH_LONGEST,
    LOADING_MODEL_PHASE,
    PREDICT_OFF,
    PROMPT_PHASE,
    _JobState,
    _log,
    _sha256_file,
    clip_error,
    director_references,
    proposal_from,
)
from i_am_the_director_now.domain.types import (
    ActionPackaged,
    ActionRendered,
    AnchorStaged,
    BundlePublished,
    DirectionFailed,
    DirectionResolved,
    DirectionSplit,
    DiscardStaging,
    Effect,
    JobFailed,
    PackageAction,
    PublishBundle,
    RedoMode,
    ReferenceImage,
    RenderAction,
    RenderOutcome,
    RenderProfile,
    RenderProgress,
    StageAnchor,
    StartContinuationDirection,
    StartDirectionSplit,
    StartOpeningDirection,
    StopRender,
)
from i_am_the_director_now.application.runtime_keyframes import RECORD_KEY, _KeyframeGpu
from i_am_the_director_now.application.runtime_ports import Unsupported, or_cannot
from i_am_the_director_now.inference import recipe
from i_am_the_director_now.inference.client import RenderCancelled, WorkerCrashed
from i_am_the_director_now.inference.protocol import (
    LengthRequest,
    PinnedTail,
    Progress,
    ReferenceInput,
    RenderRequest,
    ToneHold,
)
from i_am_the_director_now.media.prefix import first_frame
from i_am_the_director_now.media.reference import choose_reference, no_reference
from i_am_the_director_now.steering.director import AnchorRef
from i_am_the_director_now.steering.split import SplitResult


def _takes_keyword(fn: Callable[..., Any], name: str) -> bool:
    """Whether ``fn`` accepts the keyword ``name`` (by name or through ``**kwargs``): a director port without W41's
    keyframe keyword is called exactly as before."""
    import inspect

    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(p.name == name or p.kind is inspect.Parameter.VAR_KEYWORD for p in params)


class JobsMixin:
    """Runs effects on the lanes for :class:`~.runtime_core.SceneRuntime`."""

    def _hold_inputs(self, effect: Effect) -> None:
        """Server holds for what a dispatched effect reads or writes, until it is done."""
        if isinstance(effect, StartOpeningDirection):
            entry = ("director", (effect.image_path, *(r.path for r in effect.references)))
        elif isinstance(effect, StartContinuationDirection):
            entry = ("director", (effect.anchor.path, *(r.path for r in effect.references)))
        elif isinstance(effect, RenderAction):
            reference = () if effect.job.reference is None else (effect.job.reference.path,)
            images = tuple(r.path for r in effect.job.references)
            entry = ("gpu", (effect.job.conditioning_path, *reference, *images,
                             str(self._staging_dir(effect.job.job_id))))  # fmt: skip
        elif isinstance(effect, StageAnchor):
            entry = ("gpu", (effect.anchor.path, str(self._staging_dir(effect.job.job_id))))
        elif isinstance(effect, PackageAction):
            entry = ("gpu", (str(self._staging_dir(effect.job.job_id)),))
        else:
            return
        self._effect_inputs[effect.effect_id] = entry

    def _effect_done(self, effect: Effect) -> None:
        with self._lock:
            # A lane item that is not a coordinator effect (early work, a restart, a keyframe job) has no effect id.
            self._effect_inputs.pop(getattr(effect, "effect_id", -1), None)
        self._maybe_prepare()  # early work waits for the GPU to become idle

    # -- effect execution -----------------------------------------------------------

    def _run_director(self, effect: Effect) -> None:
        if isinstance(effect, StartDirectionSplit):
            self._run_split(effect)
            return
        at_start = self._clock()
        try:
            # The reference keywords only when the revision has references (its Cast), so a scene without
            # references calls the director exactly as before.
            extra: dict[str, Any] = {}
            if effect.references:
                extra = {"references": director_references(effect.references), "descriptions": self._descriptions}
            keyframe = self._director_keyframe(effect.keyframe)
            resolve = (self.director.resolve_opening if isinstance(effect, StartOpeningDirection)
                       else self.director.resolve_direction)  # fmt: skip
            if keyframe is not None and _takes_keyword(resolve, "keyframe"):
                extra["keyframe"] = keyframe  # W41: the director sees the end keyframe with the start
            if isinstance(effect, StartOpeningDirection):
                image = Path(effect.image_path)
                result = self.director.resolve_opening(image, effect.seed_prompt, effect.prompt_sha256, **extra)
            else:
                assert isinstance(effect, StartContinuationDirection)
                anchor = AnchorRef(effect.anchor.anchor_id, Path(effect.anchor.path), effect.anchor.revision)
                result = self.director.resolve_direction(
                    anchor, effect.instruction, effect.context, effect.prompt_sha256, **extra
                )
        except Exception as exc:  # noqa: BLE001 - reported as the revision's failure
            self._deliver(DirectionFailed(effect.effect_id, f"{type(exc).__name__}: {exc}"[:500], self._clock()))
            return
        with self._lock:
            self._directions[effect.revision] = result
        proposal = proposal_from(result)
        if not proposal.director_ms:
            proposal = dataclasses.replace(proposal, director_ms=round((self._clock() - at_start) * 1000.0, 1))
        self._deliver(DirectionResolved(effect.effect_id, proposal, self._clock()))

    def _run_split(self, effect: StartDirectionSplit) -> None:
        """The direction's beats (a director without the request, or any failure: one beat)."""
        try:
            try:
                result = self.director.split_direction(effect.text)
            except Unsupported:
                result = SplitResult((effect.text,), "this director cannot split directions", 0.0,
                                     self.director.bundle_id, None)  # fmt: skip
        except Exception as exc:  # noqa: BLE001 - the direction stays whole
            self._deliver(DirectionFailed(effect.effect_id, f"split: {type(exc).__name__}: {exc}"[:500], self._clock()))
            return
        self._deliver(DirectionSplit(effect.effect_id, tuple(result.beats), result.record(), self._clock()))

    def _staging_dir(self, job_id: str) -> Path:
        return self.media.staging_root / job_id

    def _director_keyframe(self, request: dict[str, Any] | None) -> Path | None:
        """The end keyframe a director call sees (W41): the request's picture when it verifies, else None."""
        if not request:
            return None
        try:
            return self._keyframes.verify(request)
        except Exception:  # noqa: BLE001 - the render records what became of it; the director goes on without
            return None

    def _segment_length(self, effect_id: int | None, job: Any, prompt: str, *,
                        prefix: bool = False, quiet: bool = False) -> tuple[int, dict[str, Any]]:  # fmt: skip
        """The published length of this render and its record (``recipe_json["length"]``). ``prefix``: the render
        carries a motion prefix (W38c: it then publishes at most ``recipe.max_published(prefix=True)``, 19 s).
        ``quiet``: no progress to the coordinator (a keyframe preview, W41: no revision of its own)."""
        fps = job.profile.fps
        redo = job.redo
        limit = recipe.max_published(prefix=prefix)

        def chosen(frames: int, source: str, **extra: Any) -> tuple[int, dict[str, Any]]:
            return frames, {"frames": frames, "seconds": round(frames / fps, 3), "source": source, **extra}

        def cap(frames: int) -> tuple[int, dict[str, Any]]:
            """W38c: ``frames`` within the model's 20 s range, and the record of the cap when it applied."""
            if frames <= limit:
                return frames, {}
            return limit, {"cap": {"frames": limit, "from": frames, "reason": recipe.CONTINUATION_CAP_REASON}}

        if redo is not None and redo.mode is RedoMode.BODY:
            # Never capped: the body keeps its take's length to end where the take ended (a take longer than the cap
            # with a motion prefix is refused when the redo is asked for, SceneRuntime._redo_spec).
            return chosen(redo.frames or recipe.SEGMENT_FRAMES, "take",
                          reason="a body redo keeps its take's length")  # fmt: skip
        if self.fixed_length is not None:
            frames, note = cap(self.fixed_length)
            return chosen(frames, "fixed", reason="a fixed length (test or harness)", **note)
        # W38: the longest segment (a setting) caps a prediction and is the length without one.
        longest, predicting = self._length_setting()
        longest_s = longest // fps

        def capped(frames: int, source: str, **extra: Any) -> tuple[int, dict[str, Any]]:
            frames, note = cap(frames)
            return chosen(frames, source, **extra, longest_s=longest_s, **note)

        if not predicting:
            return capped(longest, LENGTH_LONGEST, reason=PREDICT_OFF)
        fallback = longest
        if self.length_declined(job.epoch):  # W16: the Owner said No to the length model for this scene
            return capped(fallback, "fallback", predicted_s=None, reason=LENGTH_DECLINED)
        if not self.renderer.predicts_length:
            return capped(fallback, "fallback", predicted_s=None, reason="this renderer cannot predict a length")
        # The prediction encodes the prompt on the worker (the text encoder, then the duration head); the
        # render reuses that encoding. It is most of the time between a render's start and the worker's first phase
        # (C2f: 10.2 of 10.1 s in an opening, 4.6 of 4.5 s in a direction), so the page names it; without a worker
        # serving the bundle yet, the prediction starts it and loads the models first, and the page says that instead.
        if not quiet and not self._loading_model(effect_id, job):
            self._progress_reporter(effect_id, job.job_id, "action")(Progress(job.job_id, PROMPT_PHASE))
        try:
            result = self.renderer.predict_length(LengthRequest(job.job_id, job.gpu_bundle_id, prompt, fps),
                                                  timeout_s=self.render_timeout_s)  # fmt: skip
        except Exception as exc:  # noqa: BLE001 - the fallback length; the render goes on
            _log.warning("length prediction failed: %s: %s", type(exc).__name__, exc)
            return capped(fallback, "fallback", predicted_s=None,
                          reason="the prediction failed (the log has the details)")  # fmt: skip
        if result.seconds is None:
            return capped(fallback, "fallback", predicted_s=None, reason=result.failure, head=result.head,
                          ms=round(result.ms, 1))  # fmt: skip
        try:
            frames = recipe.snap_length(result.seconds, fps, longest=longest)
        except ValueError as exc:
            return capped(fallback, "fallback", predicted_s=None, reason=str(exc), head=result.head)
        return capped(frames, "duration-head", predicted_s=round(result.seconds, 3), head=result.head,
                      ms=round(result.ms, 1))  # fmt: skip

    def _worker_generation(self) -> int | None:
        status = or_cannot(self.renderer.status, None)
        return getattr(status, "generation", None)  # a status without one (a fake's): unknown

    def _loading_model(self, effect_id: int, job: Any) -> bool:
        """Report :data:`LOADING_MODEL_PHASE` once per job when its render will load the video model: no worker serves
        ``job``'s bundle yet (the first render of a run, or a switch inside the GPU client), or the worker serving it
        has not rendered yet (started after a crash or by an early switch: it loads nothing until a render needs it).
        Nothing loaded the model ahead of need, so the page says so. Returns whether it was reported."""
        if self._loading_job == job.job_id:
            return False
        try:
            serving = self.renderer.serving()
        except Unsupported:
            return False  # a renderer that cannot say what it serves: nothing to report
        generation = self._worker_generation()
        if serving == job.gpu_bundle_id and (generation is None or generation == self._rendered_generation):
            return False
        self._loading_job = job.job_id
        self._progress_reporter(effect_id, job.job_id, "action")(Progress(job.job_id, LOADING_MODEL_PHASE))
        return True

    def _progress_reporter(self, effect_id: int, job_id: str, render: str) -> Callable[..., None]:
        """Hands the worker's progress of one render to the coordinator (``job.progress``); the runtime
        also reports the chosen length (``phase="length"``, ``frames``)."""

        def report(progress: Progress, *, phase: str | None = None, frames: int | None = None) -> None:
            try:
                self._deliver(RenderProgress(effect_id, job_id, render, phase or progress.phase, progress.step,
                                             progress.steps, self._clock(), frames))  # fmt: skip
            except Exception as exc:  # noqa: BLE001 - progress is display only; a defect never fails the render
                self._fault(f"progress: {type(exc).__name__}: {exc}"[:1000])

        return report

    def _run_gpu(self, effect: Effect) -> None:
        """One item of the GPU owner's lane that is the runtime's to run (the owner runs its early work and restarts)."""
        if isinstance(effect, _KeyframeGpu):  # W41: a keyframe edit or a preview, not a coordinator effect
            try:
                self._run_keyframe_gpu(effect)
            finally:
                with self._changed:
                    self._changed.notify_all()  # wait_keyframe_job
            return
        started = self._clock()
        stage = {RenderAction: "render", PackageAction: "package", StageAnchor: "anchor"}[type(effect)]
        crashed = False
        try:
            event = self._gpu_step(effect, started)
        except Exception as exc:  # noqa: BLE001 - any failure of a step fails its revision
            crashed = isinstance(exc, WorkerCrashed)  # cut off, not failed
            event = JobFailed(effect.effect_id, stage, clip_error(f"{type(exc).__name__}: {exc}"), self._clock(),
                              crashed)  # fmt: skip
        if crashed:
            self._crashed(effect.job.revision)
        step = self._deliver(event)
        if crashed:
            self._crash_rerun(step)
        if isinstance(effect, RenderAction):
            with self._lock:
                self._stopped.pop(effect.job.job_id, None)  # its outcome is delivered (discarded when it was stopped)

    def _stop_render(self, effect: StopRender) -> None:
        """W47: a new starting picture replaced the scene this render is for: stop it now, without waiting (inline, in
        the scene start's step). The renderer stops it at its next check point and its ``render`` raises; a render not
        sent yet is never sent (:meth:`_check_stopped`). Its outcome then arrives as a failure the coordinator discards
        as a superseded job's, with its staging; a renderer that cannot stop a render lets it finish (discarded the same
        way)."""
        self._stopped[effect.job_id] = effect.reason
        while len(self._stopped) > 16:  # bounded; each is popped once its outcome is delivered
            self._stopped.pop(next(iter(self._stopped)))
        try:
            sent = or_cannot(lambda: self.renderer.cancel(effect.job_id), None)
        except Exception as exc:  # noqa: BLE001 - the render then runs to its end and is discarded
            _log.warning("render %s not stopped: %s: %s", effect.job_id, type(exc).__name__, exc)
            return
        _log.info("render %s stopped (%s): %s", effect.job_id, effect.reason,
                  "sent to the worker" if sent else "not in flight" if sent is False else "this renderer cannot stop it")  # fmt: skip

    def _check_stopped(self, job: Any) -> None:
        """Raise when the render of ``job`` was stopped (W47) before it reached the renderer."""
        with self._lock:
            reason = self._stopped.get(job.job_id)
        if reason is not None:
            raise RenderCancelled(f"job {job.job_id} was stopped before it was sent ({reason})")

    def _elapsed(self, started: float) -> float:
        return round((self._clock() - started) * 1000.0, 1)

    def _gpu_step(self, effect: Effect, started: float) -> object:
        if isinstance(effect, RenderAction):
            job = effect.job
            self._check_stopped(job)  # W47: stopped while it waited on the lane (nothing starts or loads for it)
            switched = self._switch_renderer(effect, job)  # the scene's bundle, before anything else
            out_dir = self._staging_dir(job.job_id)
            out_dir.mkdir(parents=True, exist_ok=True)
            image = os.path.realpath(job.conditioning_path)
            common = dict(job_id=job.job_id, revision=job.revision, model_bundle_id=job.gpu_bundle_id,
                          prompt=job.prompt, seed=job.seed, output_dir=os.path.realpath(out_dir),
                          width=job.profile.width, height=job.profile.height, fps=job.profile.fps)  # fmt: skip
            # The revision's reference images (verified now) ride in the optional ``references``
            # key; without any the key is absent and the request is exactly what it was before references.
            sent, dropped = self._verified_references(job.references)
            if sent:
                common["references"] = sent
            hold, recipe_rec = self._identity_hold_plan(job, sent, dropped)
            if hold is not None:
                common.update(hold)
            # Hold opening look (the key only with the switch on; the plan is recorded either way).
            looks = self._tone_plan(job, image)
            if looks.anchor is not None:
                common["tone_hold"] = ToneHold(looks.anchor)
            recipe_rec = {**recipe_rec, tones.RECORD_KEY: dict(looks.record)}
            # W41: the direction's end keyframe guides the render's last frame (copied into the job's folder first;
            # identity hold may be on too). Recorded only for a direction that has one.
            end_still, keyframe_rec = self._keyframe_plan(job)
            if keyframe_rec is not None:
                recipe_rec[RECORD_KEY] = keyframe_rec
            if end_still is not None:
                common["end_still_path"] = end_still
            # The hand-over to the video work: klein (resident after a keyframe edit) stays only if the render fits.
            room = self._make_room(job.gpu_bundle_id, job.profile.width, job.profile.height, "this render")
            if room is not None:
                recipe_rec["gpu_room"] = room
            # The segment's length, predicted for the exact prompt this request renders.
            # W38c: whether the render carries a motion prefix bounds its length, so the prefix is chosen first (the
            # same choice the request below sends).
            choice = None
            if job.render_mode != "seeded_opening":
                choice = self.media.motion_prefix(Path(image), job.conditioning_sha256)
            carries = choice is not None and choice.prefix is not None
            frames, length_rec = self._segment_length(effect.effect_id, job, common.get("prompt", job.prompt),
                                                      prefix=carries)  # fmt: skip
            recipe_rec["length"] = length_rec
            common["output_frames"] = frames
            self._progress_reporter(effect.effect_id, job.job_id, "action")(Progress(job.job_id, "accepted"),
                                                                            phase="length", frames=frames)  # fmt: skip
            redo = job.redo
            if redo is not None and redo.mode is RedoMode.BODY:
                # The old take's last frames guide the render's end and are kept bit for bit.
                assert redo.tail_path is not None
                start = recipe.redo_tail_start(frames)
                common["tail"] = PinnedTail(os.path.realpath(redo.tail_path), start,
                                            recipe.REDO_TAIL_FRAMES, recipe.REDO_TAIL_STRENGTH)  # fmt: skip
                recipe_rec["redo"] = {"mode": str(redo.mode), "slot": redo.slot, "replaces": redo.replaces,
                                      "tail_frames": recipe.REDO_TAIL_FRAMES, "tail_start": start,
                                      "tail_strength": recipe.REDO_TAIL_STRENGTH}  # fmt: skip
            elif redo is not None:
                recipe_rec["redo"] = {"mode": str(redo.mode), "slot": redo.slot, "replaces": redo.replaces}
            if job.render_mode == "seeded_opening":
                request = RenderRequest.seeded_opening(image_path=image, **common)
                choice = first_frame("upload", "seeded opening: the upload is the literal first frame")
                record = choice.record
            elif hold is not None and "reference_adapter" in hold:
                # The adapter's references replace the scene reference guide; the motion prefix stays.
                assert choice is not None
                reference = no_reference("replaced by the reference adapter (identity hold)")
                request = RenderRequest.continuation(anchor_path=image, prefix=choice.prefix, **common)
                record = {**choice.record, "reference": reference.record}
                recipe_rec["replaced_guide"] = job.reference is not None
            else:
                # The previous action's tail, the frames that played just before this
                # segment; without one (an image-only scene's first segment) the anchor alone (chosen above).
                assert choice is not None
                # The scene's reference frame as an out-of-clip guide, when it verifies.
                ref = job.reference
                reference = choose_reference(
                    None if ref is None else ref.path, None if ref is None else ref.sha256,
                    None if ref is None else ref.anchor_id, None if ref is None else ref.revision, job.reference_note,
                )  # fmt: skip
                request = RenderRequest.continuation(anchor_path=image, prefix=choice.prefix,
                                                     reference_path=reference.path, **common)  # fmt: skip
                record = {**choice.record, "reference": reference.record}
                recipe_rec["reference_mode"] = reference.record.get("mode", "none")
            if job.references:
                kept = [r for r in job.references if r.ref_id not in {d["ref_id"] for d in dropped}]
                attached_via = refs.ADAPTER_NONE
                if hold is not None:
                    attached_via = hold["reference_adapter"].id
                record = {**record, "references": {
                    "attached": hold is not None,
                    "adapter": attached_via,
                    "sent": [{"slot": item.slot, "ref_id": r.ref_id, "sha256": r.sha256} for item, r in zip(sent, kept)],
                    "dropped": dropped,
                }}  # fmt: skip
            if keyframe_rec is not None and keyframe_rec.get("guided"):
                guide = request.end_guide
                assert guide is not None
                keyframe_rec["guide"] = {"binding": guide.binding, "frame_idx": guide.frame_idx,
                                         "strength": guide.strength}  # fmt: skip
            conditioning_sha = _sha256_file(Path(image))  # what is actually dispatched
            self._loading_model(effect.effect_id, job)  # no length prediction said it: the render loads the model
            self._check_stopped(job)  # W47: stopped during the length prediction (the renderer refuses it too)
            complete = self.renderer.render(request, timeout_s=self.render_timeout_s,
                                            on_progress=self._progress_reporter(effect.effect_id, job.job_id, "action"))  # fmt: skip
            self._rendered_generation = self._worker_generation()  # this worker's models are loaded now
            with self._lock:
                self._jobs[job.job_id] = _JobState(request, complete)
            if complete.tone is not None:
                recipe_rec[tones.RECORD_KEY]["applied"] = complete.tone
            if complete.splice is not None and "redo" in recipe_rec:
                recipe_rec["redo"]["splice"] = complete.splice
            if switched is not None:  # recorded only when the worker switched bundles for this render
                recipe_rec["model_switch"] = switched
            # The outcome's profile holds the published length (this segment's own); the render
            # itself is longer by the motion prefix (or by the frame an opening drops).
            outcome = RenderOutcome(
                complete.job_id, complete.revision, complete.mode, complete.model_bundle_id,
                RenderProfile(complete.width, complete.height, complete.fps, complete.frames),
                conditioning_sha, complete.media_path, float(complete.timings.get("total_ms", 0.0)), record,
                recipe_rec,
            )  # fmt: skip
            return ActionRendered(effect.effect_id, outcome, self._elapsed(started), self._clock())
        if isinstance(effect, PackageAction):
            with self._lock:
                state = self._jobs.get(effect.job.job_id)
                direction = self._directions.get(effect.job.revision)
            if state is None or state.request is None or state.complete is None:
                raise RuntimeError(f"no render result recorded for {effect.job.job_id}")
            staged = self.media.package(state.request, state.complete, direction)
            elapsed = self._elapsed(started)
            return ActionPackaged(effect.effect_id, str(staged.path), staged.sha256, elapsed, self._clock())
        assert isinstance(effect, StageAnchor)
        job = effect.job
        staged = self.media.stage_anchor(job.job_id, Path(effect.anchor.path), width=job.profile.width,
                                         height=job.profile.height)  # fmt: skip
        return AnchorStaged(effect.effect_id, staged.sha256, self._elapsed(started), self._clock())

    @staticmethod
    def _verified_references(images: Sequence[ReferenceImage]) -> tuple[tuple[ReferenceInput, ...], list[dict[str, Any]]]:
        """The reference images whose file still matches its SHA-256 (slot order), and those left out and why."""
        sent: list[ReferenceInput] = []
        dropped: list[dict[str, Any]] = []
        for ref in images:
            try:
                ok = _sha256_file(Path(ref.path)) == ref.sha256
                reason = "its image no longer matches its SHA-256"
            except OSError:
                ok, reason = False, "its image is missing"
            if ok:
                sent.append(ReferenceInput(os.path.realpath(ref.path), ref.role, ref.label, len(sent) + 1))
            else:
                dropped.append({"ref_id": ref.ref_id, "sha256": ref.sha256, "reason": reason})
        return tuple(sent), dropped

    def _publish(self, effect: PublishBundle) -> object:
        started = self._clock()
        try:
            done = self.media.publish(self._staging_dir(effect.job.job_id), effect.bundle_id)
        except Exception as exc:  # noqa: BLE001 - nothing was published; the head is kept
            return JobFailed(effect.effect_id, "publish", f"{type(exc).__name__}: {exc}"[:1000], self._clock())
        return BundlePublished(effect.effect_id, effect.bundle_id, done.kind, str(done.anchor_path),
                               done.anchor_sha256, self._elapsed(started), self._clock())  # fmt: skip

    def _run_inline(self, effect: DiscardStaging) -> None:
        self._jobs.pop(effect.job_id, None)
        try:
            self.media.discard(self._staging_dir(effect.job_id))
        except Exception:  # noqa: BLE001 - leftover staging is reconciled by S12
            pass
