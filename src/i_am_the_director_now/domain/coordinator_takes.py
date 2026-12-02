"""Takes of a segment and deleting history: redos, the active take, and deleted scenes, segments and entries."""

from __future__ import annotations

import dataclasses

import i_am_the_director_now.domain.references as refs
from i_am_the_director_now.domain.coordinator_records import (
    MAX_TEXT_CHARS,
    SubmissionRejected,
    _reference_basis,
    _Revision,
)
from i_am_the_director_now.domain.types import (
    TERMINAL_PHASES,
    AnchorInfo,
    EpochStatus,
    HistoryDeleted,
    Phase,
    RedoMode,
    RedoSpec,
    RedoSubmitted,
    RevisionKind,
    TakeSelected,
)
from i_am_the_director_now.steering.scene_context import APPEARANCE_REQUESTED, SceneContext


class TakesMixin:
    """Keeps takes and deletes history for :class:`~.coordinator.Coordinator`."""

    # -- takes of a segment --------------------------------------------------------

    def _active_take(self, slot: int) -> int:
        return self._takes.get(slot, slot)

    def _busy(self) -> bool:
        """A GPU transaction runs or a direction waits (directing, directed, queued; anywhere in line)."""
        return (self._active is not None and not self._active.stale) or bool(self._line())

    def _check_scene_ready(self, what: str) -> None:
        if self._status is EpochStatus.NONE:
            raise SubmissionRejected("no scene yet: upload a starting image first")
        if self._status is EpochStatus.FAILED:
            raise SubmissionRejected("the scene opening failed: upload a starting image again")
        if self._status is not EpochStatus.READY:
            raise SubmissionRejected(f"the scene's opening is not committed yet: {what} once it is")

    def _on_redo(self, ev: RedoSubmitted) -> int:
        """A new take of an existing segment, queued like a direction.

        The scene's latest segment is redone freely. It runs before the waiting directions (they continue
        from its take, each directed against the scene as the redo leaves it; nothing waiting is replaced). A render in
        progress is never interrupted, so a latest redo is refused while one runs (when it publishes, the segment is no
        longer the latest), and while another redo waits. An earlier segment is redone with both ends pinned; it waits
        for nothing and replaces nothing, so it is refused while anything is queued or rendering.
        """
        spec = ev.spec
        self._check_scene_ready("redo a segment")
        text = ev.text
        if not isinstance(text, str) or not text.strip():
            raise SubmissionRejected("the redo's direction is empty")
        if len(text) > MAX_TEXT_CHARS:
            raise SubmissionRejected(f"the redo's direction is longer than {MAX_TEXT_CHARS} characters")
        if spec.mode is RedoMode.LATEST:
            if spec.slot != self._head_slot or spec.replaces != self._head_revision:
                raise SubmissionRejected("that segment is no longer the scene's latest one; reload and try again")
            if self._active is not None and not self._active.stale:
                raise SubmissionRejected("a segment is being made: redo the latest segment after it is published")
            if any(self._revisions[r].redo is not None for r in self._line()):
                raise SubmissionRejected("a redo already waits: remove it from the queue first, or wait for it")
        else:
            if spec.slot == self._head_slot:
                raise SubmissionRejected("the scene's latest segment is redone freely, not with its ends pinned")
            if spec.replaces != self._active_take(spec.slot):
                raise SubmissionRejected("that segment's active take changed; reload and try again")
            if spec.end_anchor is None or spec.tail_path is None:
                raise SubmissionRejected("an earlier segment's redo needs its pinned end")
            if self._busy():
                raise SubmissionRejected(self._waits("a direction is queued or being made: redo an earlier segment "
                                                     "after it is published", "redo an earlier segment"))  # fmt: skip
        revision = self._take_revision()
        kind = RevisionKind.SEEDED_OPENING if spec.base is None else RevisionKind.CONTINUATION
        rec = _Revision(revision, self._epoch, kind, text, Phase.RECEIVED, self._profile, ev.at)
        rec.slot, rec.redo, rec.redo_spec = spec.slot, spec.record(), spec
        # W41: a redo keeps its take's end keyframe (a latest redo renders toward it again; a body redo's pinned end
        # already ends on it, so it is recorded, never guided twice).
        rec.keyframe = None if ev.keyframe is None else dict(ev.keyframe)
        self._revisions[revision] = rec
        self._take_references(rec)
        self._set_phase(rec, Phase.RECEIVED, redo=str(spec.mode), slot=spec.slot, replaces=spec.replaces)
        ahead = len(self._directions())
        self._demote_pending()  # the waiting directions continue from the new take
        self._pending = revision
        self._set_phase(rec, Phase.QUEUED, waiting_for="GPU" if ev.direct else "director", before=ahead)
        if ev.direct:
            self._resolve_direct(rec)
        return revision

    def _on_take(self, ev: TakeSelected) -> None:
        """Switch a segment's active take; a step without a revision."""
        self._check_scene_ready("switch takes")
        if self._busy():
            raise SubmissionRejected(self._waits("a direction is queued or being made: switch takes after it is "
                                                 "published", "switch takes"))  # fmt: skip
        current = self._active_take(ev.slot)
        if ev.replaces != current:
            raise SubmissionRejected("that segment's active take changed; reload and try again")
        take = ev.take
        if (take.slot_id != ev.slot or take.status is not Phase.PUBLISHED or take.epoch != self._epoch
                or not take.result.bundle_id or take.kind is RevisionKind.LITERAL_ANCHOR):  # fmt: skip
            raise SubmissionRejected("that is not a published take of this segment")
        if take.revision == current:
            return
        latest = ev.slot == self._head_slot
        if not latest and ev.anchor.sha256 != ev.replaces_anchor_sha256:
            raise SubmissionRejected("an earlier segment can only switch between takes that end on the same frame "
                                     "(the next segment continues from it)")  # fmt: skip
        if latest and ev.base_context is None:
            raise SubmissionRejected("the scene context before this segment is not known")
        assert take.instruction is not None and take.result.bundle_id is not None
        self._takes[ev.slot] = take.revision
        self._take_changes.append((self._epoch, ev.slot, take.revision))
        if latest:
            assert ev.base_context is not None
            anchor = ev.anchor
            self._head_anchor, self._head_bundle, self._head_revision = anchor, take.result.bundle_id, take.revision
            self._context = ev.base_context.with_committed_beat(
                context_revision=self._take_context_revision(), revision=take.revision, requested=take.instruction,
                appearance=take.appearance, appearance_origin=take.appearance_origin,
                appearance_references=(take.references or {}).get("appearance_references"),
                appearance_people=take.appearance_people,
            )  # fmt: skip
            self._set_reference_after(anchor, take.kind is RevisionKind.SEEDED_OPENING, take.appearance_origin,
                                      ev.reference, ev.reference_note)  # fmt: skip
            self._commit = (anchor, take.result.bundle_id, self._context)
        else:
            self._replace_beat(current, take.revision, take.instruction)
        self._emit("take.selected", take.revision, slot=ev.slot, bundle_id=take.result.bundle_id, replaces=current,
                   replaces_bundle_id=ev.replaces_bundle_id, latest=latest)  # fmt: skip

    def _set_reference_after(self, anchor: AnchorInfo, opening: bool, appearance_origin: str | None,
                             base: AnchorInfo | None, base_note: str | None) -> None:  # fmt: skip
        """The scene reference frame once ``anchor`` is the head again (a latest redo or take switch)."""
        if opening or appearance_origin == APPEARANCE_REQUESTED:
            self._reference = anchor
            self._reference_note = _reference_basis(anchor, None, opening=opening)
        else:
            self._reference = base
            self._reference_note = base_note or ("the scene's reference frame could not be restored"
                                                 if base is None else _reference_basis(base, self._context))

    def _replace_beat(self, replaced: int, revision: int, requested: str) -> None:
        """An earlier segment's new take: its request replaces the old take's beat in the director context."""
        if any(b.revision == replaced for b in self._context.recent_beats):
            self._context = self._context.with_replaced_beat(
                context_revision=self._take_context_revision(), replaced=replaced, revision=revision,
                requested=requested,
            )  # fmt: skip
            self._context_step = self._context

    # -- deleting history ------------------------------------------------------------

    def _scene_busy(self) -> bool:
        """Anything of the live scene is queued or rendering: its opening, a direction or part, a redo, a director
        call (also a split), or a GPU transaction."""
        opening = self._rev(self._opening)
        return (self._busy() or (opening is not None and opening.phase not in TERMINAL_PHASES) or bool(self._queue)
                or (self._director is not None and not self._director.stale))  # fmt: skip

    def _scene_making(self) -> bool:
        """Something of the live scene is being made (its opening, a render, a director call for anything
        but a waiting direction); waiting directions alone are cleared by deleting the scene."""
        opening = self._rev(self._opening)
        director = self._director
        return ((self._active is not None and not self._active.stale)
                or (opening is not None and opening.phase not in TERMINAL_PHASES)
                or (director is not None and not director.stale and director.revision not in self._line()))  # fmt: skip

    def _on_deleted(self, ev: HistoryDeleted) -> None:
        d = ev.deletion
        live_epoch = self._epoch if self._status is not EpochStatus.NONE else None
        touches_live = live_epoch is not None and (live_epoch in d.epochs or d.epoch == live_epoch)
        ends_live = live_epoch is not None and live_epoch in d.epochs
        gone = set(d.revisions)
        waiting = set(self._line()) if ends_live else set()  # cleared with the scene
        if touches_live:
            whole = d.kind in ("scene", "segment", "all")
            if ends_live and self._scene_making():
                raise SubmissionRejected("something of this scene is being made: delete it after it is published or "
                                         "has failed (the waiting directions are cleared with the scene)")  # fmt: skip
            if whole and not ends_live and self._scene_busy():
                raise SubmissionRejected(self._waits("something of this scene is queued or being made: delete it "
                                                     "after it is published or has failed", "delete it"))  # fmt: skip
            live = {self._opening, self._pending, *self._queue} - waiting
            if self._head_slot not in d.slots:  # the head goes only with its whole segment (the head falls back)
                live.add(self._head_revision)
            if self._active is not None and not self._active.stale:
                live.add(self._active.job.revision)
            if self._director is not None and not self._director.stale:
                live.add(self._director.revision)
            if not ends_live and gone & live:
                raise SubmissionRejected("that is still part of the live scene's work: it cannot be deleted now")
            for revision in gone - waiting:
                rec = self._revisions.get(revision)
                if rec is not None and rec.epoch == live_epoch and rec.phase not in TERMINAL_PHASES:
                    raise SubmissionRejected("that is still queued or being made: it cannot be deleted now")
            if not ends_live and self._head_slot in d.slots and (ev.head is None or ev.head_record is None
                                                                 or ev.base_context is None):  # fmt: skip
                raise SubmissionRejected("the segment before the deleted ones is not known: nothing was deleted")
        if ends_live:
            self._clear_line("delete")  # the page says how many waiting directions went with the scene
        for revision in gone:
            self._revisions.pop(revision, None)
        self._restored_reruns = [w for w in self._restored_reruns if w.record.revision not in gone]
        if self._last_error is not None and any(self._last_error.startswith(f"revision {r} ") for r in gone):
            self._last_error = None
        commit_context = None
        if ev.head is not None and ev.head_record is not None and ev.base_context is not None and not ends_live:
            # The segment before the deleted ones is the head again, exactly as its publish left it.
            commit_context = dataclasses.replace(ev.base_context, context_revision=self._take_context_revision())
            assert ev.head_record.result.bundle_id is not None
            self._commit = (ev.head, ev.head_record.result.bundle_id, commit_context)
        if ends_live:
            self._end_scene()
        elif touches_live:
            for slot in d.slots:
                self._takes.pop(slot, None)
            if commit_context is not None and self._head_slot in d.slots:
                record = ev.head_record
                assert record is not None and ev.head is not None
                self._head_anchor, self._head_bundle, self._head_revision = ev.head, record.result.bundle_id, record.revision
                self._head_slot = record.slot_id
                self._context = commit_context
                self._reference = ev.reference
                self._reference_note = ev.reference_note or (
                    "the scene's reference frame could not be restored" if ev.reference is None
                    else _reference_basis(ev.reference, commit_context))  # fmt: skip
            self._refresh_reference_marks()
        self._deletion = dataclasses.replace(d, ends_live=ends_live)
        self._emit("history.deleted", None, epoch=d.epoch if d.epoch is not None else 0, delete=d.kind,
                   epochs=list(d.epochs), revisions=sorted(gone), slots=list(d.slots), target=d.target,
                   bundle_ids=list(d.bundle_ids), live=touches_live, ended=ends_live,
                   head_bundle_id=self._head_bundle if touches_live and not ends_live else None)  # fmt: skip

    def _end_scene(self) -> None:
        """The live scene was deleted: no scene, as before the first upload (the next upload opens the next epoch)."""
        self._epoch, self._mode, self._status, self._preview = 0, None, EpochStatus.NONE, None
        self._edited_step = 0  # W83: no scene is edited (a restart restores none)
        self._head_anchor = self._head_bundle = self._head_revision = None
        self._reference, self._reference_note = None, "no scene yet"
        self._references, self._references_last, self._bindings_last, self._views_last = (), None, None, None
        self._context = SceneContext(epoch=0)
        self._opening = self._pending = self._held = None
        self._queue = []
        self._takes, self._head_slot = {}, None
        self._profile = self.config.profile
        self._last_error = None

    def _refresh_reference_marks(self) -> None:
        """The live scene's latest remaining revision's reference fingerprints (a deleted entry no longer counts)."""
        assert self._preview is not None
        self._references_last = self._bindings_last = self._views_last = None
        for revision in sorted(self._revisions):
            rec = self._revisions[revision]
            if rec.epoch == self._epoch:
                recorded = (rec.references or {}).get("set_sha256")
                self._references_last = recorded or refs.effective_sha256((), self._preview.sha256)
                self._bindings_last = (rec.references or {}).get("lora_bindings_sha256")
                self._views_last = (rec.references or {}).get("views_sha256")

    def _redo_stale(self, spec: RedoSpec) -> str | None:
        """Why a redo can no longer publish (``None``: it still can)."""
        if spec.mode is RedoMode.LATEST:
            if self._head_revision != spec.replaces:
                return "the scene's latest segment changed since this redo was submitted"
        elif self._active_take(spec.slot) != spec.replaces:
            return "the segment's active take changed since this redo was submitted"
        return None
