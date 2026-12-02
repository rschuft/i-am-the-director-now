"""Directions after the opening: the queue, retries, split directions, redos and takes."""

from __future__ import annotations

import os
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from i_am_the_director_now.domain.coordinator import SubmissionRejected, reference_basis
from i_am_the_director_now.application.runtime_ports import or_cannot
from i_am_the_director_now.application.runtime_support import (
    LONGEST_PREFERENCE_KEY,
    PREDICT_PREFERENCE_KEY,
    SPLIT_DEFAULT,
    SPLIT_PREFERENCE_KEY,
    take_frames,
)
from i_am_the_director_now.domain.types import (
    NotFound,
    AnchorInfo,
    DirectionRetried,
    EpochStatus,
    InstructionSubmitted,
    Phase,
    QueueCleared,
    QueuedDirectionEdited,
    QueuedDirectionRemoved,
    QueueResumed,
    RedoMode,
    RedoSpec,
    RedoSubmitted,
    RevisionKind,
    SessionRecord,
    TakeSelected,
)
from i_am_the_director_now.domain.user_error import words_or_raise
from i_am_the_director_now.inference import recipe
from i_am_the_director_now.steering.scene_context import APPEARANCE_REQUESTED, SceneContext
from i_am_the_director_now.steering.split import MAX_DIRECTION_PARTS


class DirectionsMixin:
    """Takes directions, redos and take choices for :class:`~.runtime_core.SceneRuntime`."""

    def submit_instruction(self, text: str, *, direct: bool = False, keyframe: str | None = None,
                           split: bool | None = None) -> int:
        """Queue a continuation instruction; return its revision (raises SubmissionRejected).

        ``direct``: the text is sent to LTX as typed (no director, no appearance description). ``keyframe`` (W41):
        the id of the direction's end keyframe (a draft at the scene's size), approved with the words: the render ends
        on it (a split direction's last part does). ``split`` (W42): False: never split (a storyboard beat); None: the
        "Split directions into parts" setting.
        """
        self._check_open()
        self._check_renders()
        profile = self.snapshot().profile
        request = self._keyframe_request(keyframe, width=profile.width, height=profile.height)
        with self._lock:  # only a director that can split is asked to
            split = (self._split if split is None else split) and self.director.splits_directions
            self._check_renders()  # again, in the step that accepts it: an exclusive job may have taken the GPU
            step = self._deliver(InstructionSubmitted(text, self._clock(), direct, keyframe=request, split=split))
        assert step.revision is not None
        self._sent(request)
        return step.revision

    # -- the direction queue ---------------------------------------------------------------------

    def remove_queued(self, revision: int) -> list[int]:
        """Take a waiting direction out of the queue (and a part's later parts); return the revisions removed (empty:
        it was the failed direction holding the queue, which now goes on). Raises SubmissionRejected."""
        self._check_open()
        step = self._deliver(QueuedDirectionRemoved(int(revision), self._clock()))
        self._release_length_hold()  # W66: what is left of a restored queue may need no answer any more
        for event in step.events:
            if event.kind == "queue.changed" and event.data.get("change") in ("removed", "released"):
                return list(event.data.get("revisions") or [])
        return []

    def edit_queued(self, revision: int, text: str, *, direct: bool = False, keyframe: str | None = None) -> int:
        """W42: a waiting direction made anew with ``text`` (and ``keyframe``, a draft id; None: none) in its place in
        line; returns the new revision (raises SubmissionRejected: it started, it is a part, the words are empty)."""
        self._check_open()
        self._check_renders()
        profile = self.snapshot().profile
        request = self._keyframe_request(keyframe, width=profile.width, height=profile.height)
        with self._lock:
            self._check_renders()
            step = self._deliver(QueuedDirectionEdited(int(revision), text, self._clock(), bool(direct), request))
        assert step.revision is not None
        self._sent(request)
        self._release_length_hold()  # W66: as above
        return step.revision

    def clear_queue(self, reason: str) -> int:
        """Every waiting direction leaves the queue (Stop; playback never clears it); returns how many
        directions were waiting. The segment being made is not interrupted."""
        self._check_open()
        step = self._deliver(QueueCleared(reason, self._clock()))
        for event in step.events:
            if event.kind == "queue.changed" and event.data.get("change") == "cleared":
                return int(event.data.get("count") or 0)
        return 0

    def resume_queue(self, *, directed: bool = True) -> None:
        """Start a queue restored at startup (the launch calls it once everything the renders need is wired), and
        also the re-run of a direction whose render the stop cut off. Not ``directed`` (W66): only its directions typed
        as-is, up to the first that needs the director."""
        if not self._closed:
            self._deliver(QueueResumed(self._clock(), directed))

    # -- Retry -------------------------------------------------------------------------------

    def retry(self, revision: int) -> int:
        """Make a failed direction again: the same words, director setting, hold toggle and reference set, first in
        line, as a new revision; returns it. Raises ``KeyError`` (no such direction) or ``SubmissionRejected``."""
        self._check_open()
        self._check_renders()
        with self._lock:
            record = self.snapshot().record(int(revision)) or self.store.load_record(int(revision))
            if record is None:
                raise NotFound("no such direction")
            references = self._references_of(record)
            self._check_renders()
            step = self._deliver(DirectionRetried(record, references, self._clock()))
        assert step.revision is not None
        return step.revision

    # -- parts of a direction -------------------------------------------------------------------

    def split_view(self) -> dict[str, Any]:
        """The "Split directions into parts" setting."""
        with self._lock:
            enabled = self._split
            longest, predict = float(self._longest_s), self._predict_length
        # W38: the longest segment is the setting, also the fallback; with predicting off every part is that long.
        return {"enabled": enabled, "default": SPLIT_DEFAULT, "max_parts": MAX_DIRECTION_PARTS,
                "lengths": {"min_s": recipe.LENGTH_MIN_FRAMES / recipe.FPS, "max_s": longest,
                            "fallback_s": longest, "predicted": predict}}  # fmt: skip

    def set_split_directions(self, enabled: bool) -> dict[str, Any]:
        """Split later directions into parts (or not); a direction already submitted keeps how it was made."""
        if not isinstance(enabled, bool):
            raise SubmissionRejected("splitting is on or off")
        with self._lock:
            self._split = enabled
            preferences = dict(self.store.load_preferences())
            preferences[SPLIT_PREFERENCE_KEY] = enabled
            self.store.save_preferences(preferences)
        return self.split_view()

    # -- segment length (W38) -------------------------------------------------------------------

    def segment_length_view(self) -> dict[str, Any]:
        """The segment length settings: the longest segment (whole seconds) and whether lengths are predicted."""
        with self._lock:
            longest, predict = self._longest_s, self._predict_length
        return {"longest_s": longest, "predict": predict, "choices_s": list(recipe.LONGEST_CHOICES_S),
                "default_longest_s": recipe.LONGEST_DEFAULT_S, "default_predict": recipe.PREDICT_LENGTH_DEFAULT,
                "min_s": recipe.LENGTH_MIN_FRAMES / recipe.FPS, "applies_to": "the next segment",
                # W38c: a segment that continues the one before (carrying 1 s of it) is at most this long.
                "continuation_max_s": recipe.max_published(prefix=True) / recipe.FPS}  # fmt: skip

    def set_segment_length(self, *, longest_s: int | None = None, predict: bool | None = None) -> dict[str, Any]:
        """Change the longest segment and/or whether lengths are predicted; from the next segment's render (a render
        already running keeps its length). Raises ``SubmissionRejected`` for a value outside the choices."""
        if longest_s is not None:
            try:
                recipe.check_longest_s(longest_s)
            except recipe.ChoiceRejected as exc:
                raise SubmissionRejected(words_or_raise(exc)) from None
        if predict is not None and not isinstance(predict, bool):
            raise SubmissionRejected("predicting the length is on or off")
        with self._lock:
            changes: dict[str, Any] = {}
            if longest_s is not None:
                self._longest_s = changes[LONGEST_PREFERENCE_KEY] = longest_s
            if predict is not None:
                self._predict_length = changes[PREDICT_PREFERENCE_KEY] = predict
            if changes:
                self.store.save_preferences(changes)
        self._tell_director_length()
        return self.segment_length_view()

    def _length_setting(self) -> tuple[int, bool]:
        """(the longest segment's frames, whether to predict) as the settings are now."""
        with self._lock:
            return recipe.longest_frames(self._longest_s), self._predict_length

    def _tell_director_length(self) -> None:
        """The director's length context (a director without one is called exactly as before)."""
        from i_am_the_director_now.steering.director import ShotLength

        with self._lock:
            or_cannot(lambda: self.director.set_shot_length(ShotLength(self._longest_s, self._predict_length)), None)

    # -- redo a segment -----------------------------------------------------------------------

    def submit_redo(self, slot: int, text: str, *, direct: bool = False) -> int:
        """Queue a new take of segment ``slot`` of the current scene; return its revision.

        The scene's latest segment is redone freely; an earlier one keeps its start and its last frames. W41: either
        keeps the take's end keyframe (the latest renders toward it again; an earlier one's kept last frames already
        end on it). Raises ``KeyError`` for a slot that is not a segment of the current scene and
        ``SubmissionRejected`` when the redo cannot be made now.
        """
        self._check_open()
        self._check_renders()
        with self._lock:
            spec = self._redo_spec(int(slot))
            take = next((r for r in self._slots(self.snapshot().epoch) if r.slot_id == int(slot)), None)
            keyframe = self._take_keyframe(take)
            self._check_renders()
            step = self._deliver(RedoSubmitted(text, spec, self._clock(), direct, keyframe))
        assert step.revision is not None
        return step.revision

    def select_take(self, slot: int, revision: int) -> None:
        """Make take ``revision`` the active take of segment ``slot`` (raises ``KeyError`` / ``SubmissionRejected``)."""
        self._check_open()
        with self._lock:
            epoch = self.snapshot().epoch
            slots = self._slots(epoch)
            index = next((i for i, r in enumerate(slots) if r.slot_id == slot), None)
            take = self.store.load_record(int(revision))
            if index is None or take is None or take.epoch != epoch or take.slot_id != slot:
                raise NotFound("no such take of a segment of the current scene")
            if take.status is not Phase.PUBLISHED:
                raise SubmissionRejected("that take was not published")
            current = slots[index]
            anchor = self._committed_anchor(take)
            base_context = reference = note = None
            if index == len(slots) - 1:
                previous = slots[index - 1] if index > 0 else None
                base_context = self._context_before(epoch, previous)
                reference, note = self._reference_before(base_context, slots, previous)
            assert current.result.bundle_id is not None and current.result.next_anchor_sha256 is not None
            self._deliver(TakeSelected(slot, take, anchor, current.revision, current.result.bundle_id,
                                       current.result.next_anchor_sha256, base_context, reference, note,
                                       self._clock()))  # fmt: skip

    def active_takes(self, epoch: int | None = None) -> dict[int, int]:
        """Slot -> active take where it is not the slot's first revision (``None``: every scene)."""
        return self.store.active_takes(epoch)

    def _slots(self, epoch: int) -> list[SessionRecord]:
        """The epoch's committed slots in order: each one's active published take (an image-only opening included)."""
        if not epoch:
            return []
        active = self.store.active_takes(epoch)
        found = [r for r in self.store.records(epoch=epoch)
                 if r.status is Phase.PUBLISHED and r.result.bundle_id and r.revision == active.get(r.slot_id, r.slot_id)]
        return sorted(found, key=lambda r: r.slot_id)

    def _committed_anchor(self, record: SessionRecord) -> AnchorInfo:
        """A published take's anchor where it lives now, verified with its bundle (raises SubmissionRejected)."""
        result = record.result
        info = self.media.inspect_published(result.bundle_id) if result.bundle_id else None
        if info is None or not result.next_anchor_id or info.anchor_sha256 != result.next_anchor_sha256:
            raise SubmissionRejected(f"the video of direction #{record.revision} is missing or does not verify")
        match = re.fullmatch(r"anchor_(\d+)", result.next_anchor_id)
        source = "upload" if record.kind is RevisionKind.LITERAL_ANCHOR else "render_last_frame"
        return AnchorInfo(result.next_anchor_id, info.anchor_sha256, os.path.realpath(info.anchor_path),
                          int(match.group(1)) if match else record.revision, source)  # fmt: skip

    def _context_before(self, epoch: int, previous: SessionRecord | None) -> SceneContext:
        context = self.store.context_after_slot(epoch, None if previous is None else previous.slot_id,
                                                None if previous is None else previous.result.next_anchor_sha256)  # fmt: skip
        if context is None:
            raise SubmissionRejected("the scene context before this segment is not stored; it cannot be redone")
        return context

    def _reference_before(self, context: SceneContext, slots: Sequence[SessionRecord],
                          previous: SessionRecord | None) -> tuple[AnchorInfo | None, str | None]:  # fmt: skip
        """The scene reference frame as it was before a segment (the recovery rule over the active takes)."""
        if previous is None:
            return None, None  # the seeded opening renders without one
        requested = context.appearance_origin == APPEARANCE_REQUESTED and context.appearance_revision
        record = self.store.load_record(context.appearance_revision) if requested else slots[0]
        try:
            if record is None:
                raise SubmissionRejected("no record")
            anchor = self._committed_anchor(record)
        except SubmissionRejected:
            return None, "the scene's reference frame could not be restored (its media is missing or does not verify)"
        return anchor, reference_basis(anchor, None, opening=not requested)

    def _redo_spec(self, slot: int) -> RedoSpec:
        """What a redo of ``slot`` re-renders, from the stored scene (raises KeyError / SubmissionRejected)."""
        snap = self.snapshot()
        if snap.epoch_status is not EpochStatus.READY:
            raise SubmissionRejected("the scene has no committed segment to redo yet")
        slots = self._slots(snap.epoch)
        index = next((i for i, r in enumerate(slots) if r.slot_id == slot), None)
        if index is None:
            raise NotFound("that segment is not part of the current scene")
        take = slots[index]
        if take.kind is RevisionKind.LITERAL_ANCHOR:
            raise SubmissionRejected("the starting image is not a segment: it cannot be redone")
        assert take.result.bundle_id is not None
        previous = slots[index - 1] if index > 0 else None
        if previous is None and take.kind is not RevisionKind.SEEDED_OPENING:
            raise SubmissionRejected("this segment's start is not stored; it cannot be redone")
        if previous is None and (snap.preview is None or not Path(snap.preview.path).is_file()
                                 or self.media_hidden(Path(snap.preview.path).stem)):  # fmt: skip
            # W83: a continued scene's starting picture may have been reclaimed (the opening renders from it)
            raise SubmissionRejected("This scene's starting picture was removed to save space, so its first segment "
                                     "cannot be made again.")  # fmt: skip
        base = None if previous is None else self._committed_anchor(previous)
        context = self._context_before(snap.epoch, previous)
        reference, note = self._reference_before(context, slots, previous)
        position = sum(1 for r in slots[: index + 1] if r.kind is not RevisionKind.LITERAL_ANCHOR)
        common = dict(slot=slot, replaces=take.revision, replaces_bundle_id=take.result.bundle_id, position=position,
                      base=base, base_context=context, reference=reference, reference_note=note)  # fmt: skip
        if index == len(slots) - 1:
            return RedoSpec(RedoMode.LATEST, **common)
        end = self._committed_anchor(take)
        tail = os.path.realpath(Path(self.media.published_root) / take.result.bundle_id / "action.mp4")
        frames = take_frames(take)  # the take's own length (288 for a take made before D6)
        # W38c: a body redo renders its take's own length from the take's start, with the motion prefix that start
        # gives it (the same choice its render makes); a take longer than a render with a prefix may publish (19 s)
        # cannot be made again inside the model's 20 s range.
        if base is not None and frames > recipe.max_published(prefix=True) \
                and self.media.motion_prefix(Path(base.path), base.sha256).prefix is not None:  # fmt: skip
            raise SubmissionRejected(
                f"this segment is {frames / recipe.FPS:g} s long, longer than a continuing segment can be made "
                f"({recipe.max_published(prefix=True) / recipe.FPS:g} s: {recipe.CONTINUATION_CAP_REASON}), so its "
                "middle cannot be made again")  # fmt: skip
        check = self.media.redo_tail_problem
        problem = or_cannot(lambda: check(Path(tail)) if frames == recipe.SEGMENT_FRAMES else check(Path(tail), frames),
                            None)  # fmt: skip
        if problem is not None:
            raise SubmissionRejected(problem)
        return RedoSpec(RedoMode.BODY, **common, end_anchor=end, tail_path=tail, tail_frames=recipe.REDO_TAIL_FRAMES,
                        frames=frames)  # fmt: skip
