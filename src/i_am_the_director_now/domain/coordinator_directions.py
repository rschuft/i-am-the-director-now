"""Submissions and the direction queue: a new scene, directions in line, interrupted renders and Retry."""

from __future__ import annotations

from typing import Any

import i_am_the_director_now.domain.lora_bindings as bindings
import i_am_the_director_now.domain.references as refs
from i_am_the_director_now.domain.coordinator_records import (
    _SHA_RE,
    CLEAR_REASONS,
    MAX_TEXT_CHARS,
    MAX_WAITING_DIRECTIONS,
    QUEUE_FULL,
    REMOVED_BY_USER,
    USER_CLEAR_REASONS,
    SubmissionRejected,
    _Active,
    _Revision,
    anchor_id_for,
)
from i_am_the_director_now.domain.types import (
    TERMINAL_PHASES,
    AnchorInfo,
    DirectionMode,
    DirectionRetried,
    DiscardStaging,
    EpochStart,
    EpochStatus,
    InstructionSubmitted,
    Phase,
    QueueCleared,
    QueuedDirection,
    QueuedDirectionEdited,
    QueuedDirectionRemoved,
    QueueHold,
    QueueResumed,
    QueueState,
    ReferenceImage,
    RenderProfile,
    RevisionKind,
    SeedMode,
    SeedSubmitted,
    SessionRecord,
    StopRender,
    UploadRef,
)
from i_am_the_director_now.domain.user_error import words_or_raise
from i_am_the_director_now.steering.scene_context import SceneContext
from i_am_the_director_now.steering.typed_words import as_sent


class DirectionsMixin:
    """Takes submissions and keeps the direction queue for :class:`~.coordinator.Coordinator`."""

    # -- submissions -------------------------------------------------------------------

    def _on_seed(self, ev: SeedSubmitted) -> int:
        if not isinstance(ev.image_path, str) or not ev.image_path or not _SHA_RE.match(str(ev.image_sha256)):
            raise SubmissionRejected("a normalized upload path and its sha256 are required")
        seed = ev.seed_prompt if isinstance(ev.seed_prompt, str) and ev.seed_prompt.strip() else None
        if seed is not None and len(seed) > MAX_TEXT_CHARS:
            raise SubmissionRejected(f"the seed prompt is longer than {MAX_TEXT_CHARS} characters")
        profile = self.config.profile
        if ev.size is not None:
            sizes = self.config.sizes or ((profile.width, profile.height),)
            size = tuple(ev.size)
            if size not in sizes:
                choices = ", ".join(f"{w}x{h}" for w, h in sizes)
                raise SubmissionRejected(f"unsupported render size {size}; the sizes are {choices}")
            profile = RenderProfile(size[0], size[1], profile.fps, profile.frames)
        try:
            references = refs.check_set(ev.references)
        except refs.ReferenceRejected as exc:
            raise SubmissionRejected(words_or_raise(exc)) from None
        if ev.keyframe is not None and seed is None:
            raise SubmissionRejected("an end keyframe needs an opening action: without one the image itself is the "
                                     "scene and nothing is rendered")  # fmt: skip
        models = None if ev.gpu is None else self._checked_models(ev.gpu)
        for direction in ev.then:
            self._check_instruction(direction.text)
        if len(ev.then) > MAX_WAITING_DIRECTIONS:
            raise SubmissionRejected(f"at most {MAX_WAITING_DIRECTIONS} directions can wait behind the opening")

        self._supersede_epoch("superseded by a new starting image")
        if ev.gpu is not None and models is not None:
            self._request_bundle(ev.gpu, models)
        self._epoch = self._next_epoch
        self._next_epoch += 1
        self._edited_step = self._epoch
        mode = SeedMode.SEEDED_OPENING if seed is not None else SeedMode.LITERAL_ANCHOR
        kind = RevisionKind(mode.value)
        revision = self._take_revision()
        self._mode, self._status = mode, EpochStatus.INITIALIZING
        self._profile = profile
        self._preview = UploadRef(ev.image_path, ev.image_sha256)
        self._head_anchor = self._head_bundle = self._head_revision = None
        self._takes, self._head_slot = {}, None
        self._reference, self._reference_note = None, "the scene's opening is not committed yet"
        self._references, self._references_last, self._bindings_last = references, None, None
        self._views_last = None
        self._context = SceneContext(epoch=self._epoch, context_revision=self._take_context_revision())
        self._emit(
            "scene.epoch", revision, epoch=self._epoch, mode=str(mode), upload_sha256=ev.image_sha256,
            context_revision=self._context.context_revision, width=profile.width, height=profile.height,
        )  # fmt: skip
        rec = _Revision(revision, self._epoch, kind, seed, Phase.RECEIVED, profile, ev.at)
        if seed is not None:  # the opening's end keyframe (W41)
            rec.keyframe = None if ev.keyframe is None else dict(ev.keyframe)
        self._revisions[revision] = rec
        self._take_references(rec)
        self._set_phase(rec, Phase.RECEIVED)
        if mode is SeedMode.LITERAL_ANCHOR:
            # Image only: the normalized upload IS A0, committed now and published as anchor.png.
            a0 = AnchorInfo(anchor_id_for(revision), ev.image_sha256, ev.image_path, revision, "upload")
            self._head_anchor = a0
            self._context = SceneContext(
                epoch=self._epoch, context_revision=self._context.context_revision, anchor_revision=revision
            )
            rec.boundary_anchor_id, rec.boundary_anchor_sha256 = a0.anchor_id, a0.sha256
            rec.context_revision = self._context.context_revision
        else:
            # Seeded opening: the upload is only the literal first frame (and the preview).
            rec.boundary_anchor_sha256 = ev.image_sha256
        self._epoch_start = EpochStart(self._epoch, mode, revision, seed, self._preview, self._context, profile,
                                       references)  # fmt: skip
        self._opening = revision
        self._set_phase(rec, Phase.QUEUED)
        if seed is not None and ev.direct:
            self._resolve_direct(rec)
        for direction in ev.then:  # an opening that fails at once takes them down with it: none is left unsent
            self._on_instruction(direction)
        return revision

    @staticmethod
    def _check_instruction(text: object) -> None:
        if not isinstance(text, str) or not text.strip():
            raise SubmissionRejected("the instruction is empty")
        if len(text) > MAX_TEXT_CHARS:
            raise SubmissionRejected(f"the instruction is longer than {MAX_TEXT_CHARS} characters")

    def _resolve_direct(self, rec: _Revision) -> None:
        """A direct prompt resolves to itself at once: no director call, no appearance description (its lines as one
        paragraph, ``as_sent``; the record keeps them as typed)."""
        assert rec.instruction is not None
        rec.direct = True
        rec.resolved_prompt = as_sent(rec.instruction, director=False)
        rec.direction_mode = DirectionMode.DIRECT
        if bindings.has_bindings(rec.references):  # typed text is never changed
            assert rec.references is not None
            hint = bindings.direct_record(bindings.bound_slots(rec.references))
            rec.references = {**rec.references, "triggers": hint}
        self._set_phase(rec, Phase.DIRECTED, direction_mode=str(DirectionMode.DIRECT))

    # -- the direction queue ------------------------------------------------------------

    def _line(self) -> list[int]:
        """Every waiting revision in order: the pending one, then the queue (never the one rendering)."""
        return [r for r in (self._pending, *self._queue)
                if r is not None and (rec := self._rev(r)) is not None and rec.phase not in TERMINAL_PHASES]  # fmt: skip

    def _directions(self) -> list[int]:
        """The waiting revisions that are directions or their parts (a waiting redo is not part of the queue)."""
        return [r for r in self._line() if self._revisions[r].redo is None]

    @staticmethod
    def _direction_of(rec: _Revision) -> int:
        return int((rec.part or {}).get("direction", rec.revision))

    def _waiting_count(self) -> int:
        """How many directions wait (a split direction's parts count once)."""
        return len({self._direction_of(self._revisions[r]) for r in self._directions()})

    def _promote_next(self) -> None:
        """Nothing is pending: the first queued revision becomes pending, unless a failed direction holds the queue."""
        if self._pending is None and self._held is None and self._queue:
            self._pending = self._queue.pop(0)

    def _drop_from_line(self, revisions: set[int]) -> None:
        if self._pending in revisions:
            self._pending = None
        self._queue = [r for r in self._queue if r not in revisions]

    def _stop_director_for(self, revisions: set[int]) -> None:
        """An in-flight director call for one of ``revisions`` is stale: its result is discarded when it arrives."""
        if self._director is not None and self._director.revision in revisions:
            self._director.stale = True

    def _demote_pending(self) -> None:
        """The pending direction goes back to the front of the queue (a latest redo runs first, or a failed direction
        holds the queue). A director call computed for it is dropped (it is directed again when its turn comes); a
        split in flight finishes (it reads the words only)."""
        revision, self._pending = self._pending, None
        rec = self._rev(revision)
        if revision is None or rec is None or rec.phase in TERMINAL_PHASES:
            return
        if rec.phase is Phase.DIRECTING and not rec.split_wanted:
            self._stop_director_for({revision})
            self._set_phase(rec, Phase.QUEUED, waiting_for="earlier work", reason="its turn moved back")
        elif rec.phase is Phase.DIRECTED and not rec.direct:
            rec.proposal = None
            self._set_phase(rec, Phase.QUEUED, waiting_for="earlier work", reason="its turn moved back")
        self._queue.insert(0, revision)

    def _drop_later_parts(self, rec: _Revision, phase: Phase, reason: str, queue: dict[str, Any] | None = None) -> list[int]:
        """The waiting parts after ``rec`` of its direction leave the queue with ``phase``."""
        direction, index = self._direction_of(rec), int((rec.part or {}).get("index", 1))
        later = [r for r in self._line() if (p := self._revisions[r].part) is not None
                 and p.get("direction") == direction and int(p.get("index", 1)) > index]  # fmt: skip
        for revision in later:
            part = self._revisions[revision]
            if queue is not None:
                part.queue = dict(queue)
            self._set_phase(part, phase, reason=reason)
        self._stop_director_for(set(later))
        self._drop_from_line(set(later))
        return later

    def _queue_cleared_now(self, reason: str, revisions: list[int]) -> None:
        count = len({self._direction_of(self._revisions[r]) if r in self._revisions else r for r in revisions})
        self._queue_cleared = {"count": count, "reason": reason, "label": CLEAR_REASONS.get(reason, reason),
                               "revisions": list(revisions), "seq": self._seq + 1}  # fmt: skip
        self._emit("queue.changed", None, change="cleared", reason=reason, count=count, revisions=list(revisions))

    def _clear_line(self, reason: str) -> None:
        """Every waiting revision leaves the queue (superseded, with why), a failed direction no longer holds it, and
        a cut-off direction is not made again (W66: its record says why, also for the next start)."""
        line = self._line()
        reruns, self._restored_reruns = self._restored_reruns, []
        for waiting in reruns:
            source = self._rerun_source(waiting.record)
            source.queue = {**(source.queue or {}), "cleared": reason}
        label = CLEAR_REASONS.get(reason, reason)
        for revision in line:
            rec = self._revisions[revision]
            rec.queue = {"cleared": reason}
            self._set_phase(rec, Phase.SUPERSEDED, reason=f"cleared from the queue ({label})")
        self._stop_director_for(set(line))
        held, self._held = self._held, None
        self._pending, self._queue, self._queue_hold = None, [], None
        if line or reruns or held is not None:
            self._queue_cleared_now(reason, [*(w.record.revision for w in reruns), *line])

    def _rerun_source(self, record: SessionRecord) -> _Revision:
        """The cut-off direction ``record`` a re-run is made from, changed in this step."""
        source = self._revisions.get(record.revision)
        if source is None:
            source = self._revisions[record.revision] = _Revision.restored(record)
        self._changed[record.revision] = None
        return source

    def _waits(self, what: str, then: str) -> str:
        """Why ``then``, which needs an empty line, cannot be done: ``what``, or (W66) the line waits for the user and
        does not end by itself (the page says there what for)."""
        if self._queue_hold is None or self._active is not None:
            return what
        return ("the directions in the queue wait for you (the queue says what for): let them go on there, or press "
                f"Stop to clear them, then {then}")  # fmt: skip

    def _queue_state(self) -> QueueState:
        epoch = self._epoch if self._status is not EpochStatus.NONE else 0
        waiting = tuple(QueuedDirection(r, self._revisions[r].ref_set, self._revisions[r].split_wanted)
                        for r in self._directions())  # fmt: skip
        return QueueState(epoch, waiting, self._held if waiting else None)

    def _queue_changes(self) -> tuple[QueueState, ...]:
        """The queue states this step persists: the live scene's, and an earlier scene's emptied queue."""
        state, saved = self._queue_state(), self._queue_saved
        if state == saved:
            return ()
        self._queue_saved = state
        changes = []
        if saved is not None and saved.epoch and saved.epoch != state.epoch and (saved.waiting or saved.held):
            changes.append(QueueState(saved.epoch))
        if state.epoch:
            changes.append(state)
        return tuple(changes)

    def _on_queue_removed(self, ev: QueuedDirectionRemoved) -> None:
        if self._status is EpochStatus.NONE:
            raise SubmissionRejected("no scene yet: nothing is waiting")
        revision = ev.revision
        if revision is not None and revision == self._held:
            # The failed direction that holds the queue: the queue goes on without it (its record stays failed).
            rec = self._revisions[revision]
            rec.queue = {**(rec.queue or {}), "removed": "you"}
            self._changed[revision] = None
            self._held = None
            self._emit("queue.changed", revision, change="released", waiting=self._waiting_count())
            self._promote_next()
            return
        if revision not in self._line():
            active = self._active
            if active is not None and not active.stale and active.job.revision == revision:
                raise SubmissionRejected("that direction is being made: a render in progress is never interrupted")
            raise SubmissionRejected("that direction is not waiting any more (it is being made, or it already finished)")
        rec = self._revisions[revision]
        rec.queue = {"removed": "you"}
        self._set_phase(rec, Phase.REMOVED, reason=REMOVED_BY_USER)
        self._stop_director_for({revision})
        self._drop_from_line({revision})
        removed = [revision]
        if rec.part is not None and rec.part.get("count", 1) > 1:  # its later parts would continue it
            removed += self._drop_later_parts(rec, Phase.REMOVED, REMOVED_BY_USER, {"removed": "you"})
        if self._held is not None and not self._directions():
            self._held = None  # nothing waits behind the failed direction any more
        self._promote_next()
        self._emit("queue.changed", revision, change="removed", revisions=removed, waiting=self._waiting_count())

    def _on_queue_edited(self, ev: QueuedDirectionEdited) -> int:
        """A waiting direction made anew with other words (or keyframe) in the same place in line (W42)."""
        if self._status is EpochStatus.NONE:
            raise SubmissionRejected("no scene yet: nothing is waiting")
        revision = ev.revision
        if revision not in self._directions():
            active = self._active
            if active is not None and not active.stale and active.job.revision == revision:
                raise SubmissionRejected("that direction is being made: a render in progress is never interrupted")
            raise SubmissionRejected("that direction is not waiting any more (it is being made, or it already finished)")
        old = self._revisions[revision]
        if old.part is not None:
            raise SubmissionRejected("a part of a split direction cannot be edited: remove it and send the words again")
        text = ev.text
        self._check_instruction(text)
        assert self._preview is not None
        new = self._take_revision()
        rec = _Revision(new, self._epoch, RevisionKind.CONTINUATION, text, Phase.RECEIVED, self._profile, ev.at)
        rec.keyframe = None if ev.keyframe is None else dict(ev.keyframe)
        rec.queue = {"edit_of": revision}
        rec.ref_set, rec.ref_images = old.ref_set, old.ref_images  # the set it was sent with
        rec.references = refs.record_for(rec.ref_set, self._preview.path, self._preview.sha256, self._references_last,
                                         previous_bindings=self._bindings_last, loras=self._loras,
                                         previous_views=self._views_last)  # fmt: skip
        self._revisions[new] = rec
        self._ref_sets_step.append((new, rec.ref_set))
        self._set_phase(rec, Phase.RECEIVED, edit_of=revision)
        old.queue = {**(old.queue or {}), "removed": "edited", "edited_by": new}
        self._set_phase(old, Phase.REMOVED, reason=f"edited: made again as #{new}")
        self._stop_director_for({revision})
        line = self._line()
        place = line.index(revision) + 1 if revision in line else len(line) + 1
        if self._pending == revision:
            self._pending = new
        else:
            self._queue = [new if r == revision else r for r in self._queue]
        if self._held is not None:
            waiting = "a failed direction (remove it to go on)"
        elif self._pending != new:
            waiting = "earlier direction"
        elif self._status is EpochStatus.INITIALIZING:
            waiting = "scene opening"
        else:
            waiting = "active render" if self._active is not None and not self._active.stale else (
                "GPU" if ev.direct else "director")  # fmt: skip
        self._set_phase(rec, Phase.QUEUED, waiting_for=waiting, place=place)
        if ev.direct:
            self._resolve_direct(rec)
        self._emit("queue.changed", new, change="edited", of=revision, waiting=self._waiting_count())
        return new

    def _on_queue_cleared(self, ev: QueueCleared) -> None:
        if ev.reason not in USER_CLEAR_REASONS:
            raise SubmissionRejected(f"unknown reason to clear the queue {ev.reason!r}")
        self._clear_line(ev.reason)

    def _on_queue_resumed(self, ev: QueueResumed) -> None:
        """A restored queue starts moving (the step's scheduling), or (W66) only its directions typed as-is. A
        direction whose render the stop interrupted runs again first, as a fresh render (a new revision; recovery kept
        the interrupted one failed, never resumed)."""
        self._queue_hold = None if ev.directed else QueueHold.DIRECTED
        reruns, self._restored_reruns = self._restored_reruns, []
        for waiting in reversed(reruns):  # each goes first in line: the earliest ends up first
            record = waiting.record
            if self._status is not EpochStatus.READY or record.epoch != self._epoch:
                continue
            source = self._rerun_source(record)
            again = self._again(record.instruction, record.direction_mode is DirectionMode.DIRECT, record.keyframe,
                                record.part, waiting.entry.references, {"rerun_of": record.revision, "auto": "restart"},
                                ev.at)  # fmt: skip
            source.queue = {**(source.queue or {}), "interrupted": "restart", "rerun_by": again.revision}
            self._emit("queue.changed", again.revision, change="rerun", cause="restart", of=record.revision)

    # -- interrupted renders and Retry -------------------------------------------------------

    def _again(self, instruction: str | None, direct: bool, keyframe: dict[str, Any] | None,
               part: dict[str, Any] | None, ref_set: tuple[ReferenceImage, ...], note: dict[str, Any],
               at: float | None) -> _Revision:  # fmt: skip
        """A direction made again (a re-run or a Retry): a NEW revision with the same words, director setting, end
        keyframe, part and reference set, first in line (what waits keeps its order behind it)."""
        assert instruction is not None and self._preview is not None
        revision = self._take_revision()
        rec = _Revision(revision, self._epoch, RevisionKind.CONTINUATION, instruction, Phase.RECEIVED, self._profile, at)
        rec.keyframe = None if keyframe is None else dict(keyframe)
        rec.part = None if part is None else dict(part)
        rec.queue = dict(note)
        rec.ref_set, rec.ref_images = tuple(ref_set), refs.used(tuple(ref_set))
        rec.references = refs.record_for(rec.ref_set, self._preview.path, self._preview.sha256, self._references_last,
                                         previous_bindings=self._bindings_last, loras=self._loras,
                                         previous_views=self._views_last)  # fmt: skip
        self._revisions[revision] = rec
        self._ref_sets_step.append((revision, rec.ref_set))
        self._set_phase(rec, Phase.RECEIVED, **{k: v for k, v in note.items() if k != "auto"})
        self._demote_pending()
        self._pending = revision
        waiting = "active render" if self._active is not None and not self._active.stale else (
            "GPU" if direct else "director")  # fmt: skip
        self._set_phase(rec, Phase.QUEUED, waiting_for=waiting, place=1)
        if direct:
            self._resolve_direct(rec)
        return rec

    def _may_rerun(self, rec: _Revision) -> bool:
        """A direction cut off by a GPU worker crash runs again once, automatically (an automatic re-run that is cut
        off again fails like any render and holds the queue; a redo or an opening is not a direction)."""
        return (rec.kind is RevisionKind.CONTINUATION and rec.redo is None and rec.redo_spec is None
                and rec.revision != self._opening and rec.epoch == self._epoch and self._status is EpochStatus.READY
                and rec.instruction is not None and not (rec.queue or {}).get("auto"))  # fmt: skip

    def _interrupt(self, active: _Active, rec: _Revision, error: str, cause: str, at: float | None) -> None:
        """The render was cut off (not a failure of its own): the revision ends failed - its job and media are never
        resumed or published - and a fresh render of the same direction takes its place first in line."""
        self._active = None
        rec.error = error
        rec.queue = {**(rec.queue or {}), "interrupted": cause}
        self._set_phase(rec, Phase.FAILED, stage="render", error=error, interrupted=cause)
        self._effects.append(DiscardStaging(self._effect_id(), active.job.job_id, f"render cut off ({cause})"))
        again = self._again(rec.instruction, rec.direct, rec.keyframe, rec.part, rec.ref_set,
                            {"rerun_of": rec.revision, "auto": cause}, at)  # fmt: skip
        rec.queue["rerun_by"] = again.revision
        self._changed[rec.revision] = None
        self._emit("queue.changed", again.revision, change="rerun", cause=cause, of=rec.revision)

    def _on_retry(self, ev: DirectionRetried) -> int:
        """Retry a failed direction: the one holding the queue, or any failed direction of the scene while nothing
        waits. It goes first in line as a new revision; the failed record stays (history, ``retried_by``)."""
        self._check_scene_ready("retry a direction")
        src = ev.record
        if (src.epoch != self._epoch or src.status is not Phase.FAILED or src.kind is not RevisionKind.CONTINUATION
                or src.redo is not None or src.instruction is None):  # fmt: skip
            raise SubmissionRejected("only a failed direction of the current scene can be retried")
        source = self._revisions.get(src.revision)
        note = (source.queue if source is not None else src.queue) or {}
        again_of = note.get("retried_by") or note.get("rerun_by")
        if again_of:
            raise SubmissionRejected(f"this direction was already made again (#{again_of})")
        if self._held is not None and self._held != src.revision:
            raise SubmissionRejected("another direction holds the queue: retry or remove that one first")
        if self._held is None and self._directions():
            raise SubmissionRejected(self._waits("directions are waiting: a failed direction can be retried once "
                                                 "nothing waits (or when it holds the queue)", "retry it"))  # fmt: skip
        if self._held == src.revision:
            self._held = None
        if source is None:
            source = self._revisions[src.revision] = _Revision.restored(src)
        again = self._again(src.instruction, src.direction_mode is DirectionMode.DIRECT, src.keyframe, src.part,
                            ev.references, {"retry_of": src.revision}, ev.at)  # fmt: skip
        source.queue = {**(source.queue or {}), "retried_by": again.revision}
        self._changed[src.revision] = None
        # W66: a cut-off direction whose re-run still waited: this Retry is it.
        self._restored_reruns = [w for w in self._restored_reruns if w.record.revision != src.revision]
        self._emit("queue.changed", again.revision, change="retried", of=src.revision)
        return again.revision

    def _supersede_epoch(self, reason: str, clear: str = "new_scene") -> None:
        """Everything of the scene a new starting picture (or, W83, continuing another scene: ``clear``
        ``other_scene``) replaces ends: what waits is cleared, a director call in
        flight is dropped when it answers, and the segment being made stops (W47, the Owner's decision of 2026-11-29):
        a render is stopped at once (:class:`StopRender`) so the new scene's opening starts as soon as the GPU is
        free; a transaction past its render (packaging, staging an image-only anchor) is short and ends by itself.
        Either way its outcome is discarded when it arrives and nothing of it is published (the publish runs inside
        the critical section, so a scene start never falls between a check and its publish)."""
        self._clear_line(clear)
        rec = self._rev(self._opening)
        if rec is not None and rec.phase not in TERMINAL_PHASES:
            self._set_phase(rec, Phase.SUPERSEDED, reason=reason)
        self._opening = None
        if self._director is not None:
            self._director.stale = True
        if self._active is not None and not self._active.stale:
            active = self._active
            active.stale = True
            stopping = active.stage == "render"
            if stopping:
                self._effects.append(StopRender(self._effect_id(), active.job.job_id, reason))
            rec = self._rev(active.job.revision)
            if rec is not None and rec.phase not in TERMINAL_PHASES:
                self._set_phase(rec, Phase.SUPERSEDED, reason=reason, **({"stopped": "render"} if stopping else {}))

    def _on_instruction(self, ev: InstructionSubmitted) -> int:
        if self._status is EpochStatus.NONE:
            raise SubmissionRejected("no scene yet: upload a starting image first")
        if self._status is EpochStatus.FAILED:
            raise SubmissionRejected("the scene opening failed: upload a starting image again")
        text = ev.text
        self._check_instruction(text)
        if self._waiting_count() >= MAX_WAITING_DIRECTIONS:
            raise SubmissionRejected(QUEUE_FULL)
        revision = self._take_revision()
        # The direction joins the end of the queue (first in, first out); nothing waiting is replaced
        # and the active render is untouched.
        rec = _Revision(
            revision, self._epoch, RevisionKind.CONTINUATION, text, Phase.RECEIVED, self._profile, ev.at
        )
        rec.keyframe = None if ev.keyframe is None else dict(ev.keyframe)
        rec.split_wanted = bool(ev.split) and not ev.direct and self.config.max_parts > 1
        self._revisions[revision] = rec
        self._take_references(rec)
        self._set_phase(rec, Phase.RECEIVED)
        ahead = len(self._line())
        if self._pending is None and self._held is None and not self._queue:
            self._pending = revision
        else:
            self._queue.append(revision)
        if self._held is not None:
            waiting = "a failed direction (remove it to go on)"
        elif self._pending != revision:
            waiting = "earlier direction"
        else:
            if self._status is EpochStatus.INITIALIZING:
                waiting = "scene opening"
            else:
                waiting = "director" if self._active is None else "active render"
            if ev.direct and waiting == "director":
                waiting = "GPU"
            if rec.split_wanted:
                waiting = "director (parts)"
        self._set_phase(rec, Phase.QUEUED, waiting_for=waiting, place=ahead + 1)
        if ev.direct:
            self._resolve_direct(rec)
        return revision
