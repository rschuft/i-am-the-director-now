"""The director lane: resolved, failed and split directions, obsolete proposals and director calls."""

from __future__ import annotations

from typing import Any

import i_am_the_director_now.domain.lora_bindings as bindings
import i_am_the_director_now.domain.references as refs
from i_am_the_director_now.domain.coordinator_records import (
    MAX_PROPOSAL_REDIRECTS,
    MAX_TEXT_CHARS,
    _DirectorCall,
    _Revision,
)
from i_am_the_director_now.domain.types import (
    TERMINAL_PHASES,
    DirectionFailed,
    DirectionMode,
    DirectionResolved,
    DirectionSplit,
    EpochStatus,
    Phase,
    Proposal,
    RedoSpec,
    RevisionKind,
    StartContinuationDirection,
    StartDirectionSplit,
    StartOpeningDirection,
)


def _described(rec: _Revision) -> tuple:
    """The references the director describes for ``rec`` (W17: a Face only subject as the whole person, identity hold
    keeping its face crop: ``refs.described``); the same images as the renders use otherwise."""
    return refs.described(rec.ref_set) if rec.ref_set else rec.ref_images


class DirectorLaneMixin:
    """Runs the director lane for :class:`~.coordinator.Coordinator`."""

    # -- director lane -----------------------------------------------------------------

    def _director_outcome(self, ev: DirectionResolved | DirectionFailed) -> _Revision | None:
        call = self._director
        if call is None or call.effect_id != ev.effect_id:
            self._ignored(ev)
            return None
        self._director = None
        rec = self._rev(call.revision)
        if call.stale or rec is None or rec.phase in TERMINAL_PHASES or rec.epoch != self._epoch:
            self._emit(
                "revision.proposal_discarded", call.revision, epoch=call.epoch,
                reason="superseded before GPU dispatch",
            )  # fmt: skip
            return None
        return rec

    def _on_direction_resolved(self, ev: DirectionResolved) -> None:
        rec = self._director_outcome(ev)
        if rec is None:
            return
        p = ev.proposal
        if p.original_text != rec.instruction:
            self._fail(rec, "director", "the director result does not carry the user's verbatim words")
            return
        rec.proposal = p
        rec.resolved_prompt = p.prompt
        rec.direction_mode = DirectionMode.IMAGE_GROUNDED if p.enhanced else DirectionMode.LITERAL_FALLBACK
        rec.director_failure = p.failure_reason
        rec.cpu_director_id = p.director_id
        rec.director_prompt_sha256 = p.prompt_sha256
        rec.context_revision = p.context_revision
        rec.appearance, rec.appearance_origin = p.appearance, p.appearance_origin
        rec.appearance_people = p.appearance_people
        rec.appearance_references = p.appearance_references
        rec.references = refs.with_descriptions(rec.references, p.reference_descriptions)
        if rec.references is not None and p.appearance_references:
            # The set the appearance was composed from, kept so that startup recovery commits an adopted
            # bundle's context exactly as this publish will.
            rec.references = {**rec.references, "appearance_references": p.appearance_references}
        if bindings.has_bindings(rec.references):
            # The bound subjects' triggers where the prompt names them (the LTX prompt; the
            # director's own prompt keeps its SHA-256 in the record).
            assert rec.references is not None
            prompt, report = bindings.insert_triggers(p.prompt, p.appearance, bindings.bound_slots(rec.references))
            rec.resolved_prompt = prompt
            rec.references = {**rec.references, "triggers": report}
        rec.timings["director_ms"] = p.director_ms
        rec.prompts["director_system"] = p.prompt_sha256
        if p.appearance_prompt_sha256:
            rec.prompts["appearance_request"] = p.appearance_prompt_sha256
        else:
            rec.prompts.pop("appearance_request", None)
        self._set_phase(rec, Phase.DIRECTED, direction_mode=str(rec.direction_mode), prompt_sha256=p.prompt_sha256)

    def _on_direction_failed(self, ev: DirectionFailed) -> None:
        rec = self._director_outcome(ev)
        if rec is not None:
            if rec.split_wanted:  # a failed split leaves the direction whole
                self._on_split(rec, (rec.instruction or "",), {"failure": ev.error}, ev.at)
                return
            self._fail(rec, "director", ev.error)

    def _on_direction_split(self, ev: DirectionSplit) -> None:
        rec = self._director_outcome(ev)
        if rec is not None:
            self._on_split(rec, ev.beats, ev.record, ev.at)

    def _on_split(self, rec: _Revision, beats: tuple[str, ...], record: dict[str, Any], at: float | None) -> None:
        """The direction becomes its parts. One beat (or none, or a failed split): the direction stays
        whole and goes on exactly as it always did (its instruction stays the user's words)."""
        assert rec.instruction is not None
        rec.split_wanted = False
        clean = [b.strip() for b in beats if isinstance(b, str) and b.strip()]
        limit = max(1, self.config.max_parts)
        if len(clean) > limit:  # extra beats join the last part: no requested action is dropped
            clean = [*clean[: limit - 1], ", then ".join(clean[limit - 1:])]
        if any(len(b) > MAX_TEXT_CHARS for b in clean):
            clean, record = [], {**record, "failure": "a beat is longer than the instruction limit"}
        count = len(clean) if len(clean) > 1 else 1
        split = {**record, "count": count}
        if isinstance(record.get("ms"), (int, float)):
            rec.timings["split_ms"] = float(record["ms"])
        if record.get("prompt_sha256"):
            rec.prompts["direction_split"] = str(record["prompt_sha256"])
        text = rec.instruction
        rec.part = {"direction": rec.revision, "index": 1, "count": count, "split": split}
        revisions = [rec.revision]
        if count > 1:
            rec.part["text"] = text
            rec.instruction = clean[0]
            parts = []
            for index, beat in enumerate(clean[1:], 2):
                part = _Revision(self._take_revision(), rec.epoch, RevisionKind.CONTINUATION, beat, Phase.RECEIVED,
                                 rec.profile, rec.received_at)  # fmt: skip
                part.hold_requested = rec.hold_requested  # the direction's hold toggle covers all its parts
                part.part = {"direction": rec.revision, "index": index, "count": count, "text": text}
                self._revisions[part.revision] = part
                self._inherit_references(part, rec)
                self._set_phase(part, Phase.RECEIVED, part=index, parts=count, direction=rec.revision)
                self._set_phase(part, Phase.QUEUED, waiting_for="earlier part")
                parts.append(part.revision)
                revisions.append(part.revision)
            # Right behind the direction, before every direction typed after it.
            at = self._queue.index(rec.revision) + 1 if rec.revision in self._queue else 0
            self._queue[at:at] = parts
        self._emit("direction.split", rec.revision, parts=count, revisions=revisions,
                   failure=record.get("failure"))  # fmt: skip
        active = self._active
        waiting = "active render" if active is not None and not active.stale else "director"
        if self._status is EpochStatus.INITIALIZING:
            waiting = "scene opening"
        if rec.revision != self._pending:
            waiting = "earlier work"
        self._set_phase(rec, Phase.QUEUED, waiting_for=waiting, part=1, parts=count)

    def _inherit_references(self, part: _Revision, rec: _Revision) -> None:
        """A part renders with its direction's reference set (a later change applies to later
        directions only); recorded as unchanged from the direction's."""
        assert self._preview is not None
        before = rec.references or {}
        part.ref_set, part.ref_images = rec.ref_set, rec.ref_images
        self._ref_sets_step.append((part.revision, part.ref_set))
        part.references = refs.record_for(rec.ref_set, self._preview.path, self._preview.sha256,
                                          before.get("set_sha256"), previous_bindings=before.get("lora_bindings_sha256"),
                                          loras=self._loras, previous_views=before.get("views_sha256"))  # fmt: skip

    def _drop_proposal(self, rec: _Revision, reason: str) -> None:
        rec.proposal = None
        rec.redirects += 1
        self._emit("revision.proposal_discarded", rec.revision, reason=reason)
        if rec.redirects > MAX_PROPOSAL_REDIRECTS:
            self._fail(rec, "director", f"director proposals kept going obsolete ({reason})")
        else:
            self._set_phase(rec, Phase.QUEUED, waiting_for="director", reason=reason)

    def _obsolete_opening(self, p: Proposal) -> tuple[str, str] | None:
        assert self._preview is not None
        if p.image_sha256 != self._preview.sha256:
            return "fail", "the director examined an image other than the normalized upload"
        return self._obsolete_common(p)

    def _obsolete_continuation(self, p: Proposal) -> tuple[str, str] | None:
        head = self._head_anchor
        assert head is not None
        if p.epoch != self._epoch:
            return "redirect", f"computed for epoch {p.epoch}, the scene is epoch {self._epoch}"
        if p.anchor_id != head.anchor_id:
            return "redirect", f"computed on anchor {p.anchor_id}, the committed anchor is {head.anchor_id}"
        if p.image_sha256 != head.sha256:
            return "fail", f"the image the director examined does not match committed anchor {head.anchor_id}"
        if p.context_revision != self._context.context_revision:
            return "redirect", (
                f"computed on context revision {p.context_revision}, current is {self._context.context_revision}"
            )
        return self._obsolete_common(p)

    def _obsolete_common(self, p: Proposal) -> tuple[str, str] | None:
        if p.prompt_sha256 != self._prompt_sha:
            return "redirect", "the director system prompt changed since this proposal"
        if p.director_id != self._director_id:
            return "redirect", f"computed by director {p.director_id}, the active director is {self._director_id}"
        return None

    def _dispatch_director(self) -> bool:
        if self._director is not None or self._status in (EpochStatus.NONE, EpochStatus.FAILED):
            return False
        opening = self._rev(self._opening)
        if opening is not None and opening.kind is RevisionKind.SEEDED_OPENING and opening.phase is Phase.QUEUED:
            assert self._preview is not None and opening.instruction is not None
            eid = self._effect_id()
            self._director = _DirectorCall(eid, opening.revision, self._epoch)
            self._set_phase(opening, Phase.DIRECTING, image="upload")
            self._effects.append(
                StartOpeningDirection(eid, self._epoch, opening.revision, self._preview.path, opening.instruction,
                                      self._prompt_sha, _described(opening))  # fmt: skip
            )
            return True
        rec = self._rev(self._pending)
        if rec is not None and rec.phase is Phase.QUEUED and rec.split_wanted:
            # The split reads the words only, so it runs while a render is in progress.
            assert rec.instruction is not None
            eid = self._effect_id()
            self._director = _DirectorCall(eid, rec.revision, self._epoch)
            self._set_phase(rec, Phase.DIRECTING, step="split")
            self._effects.append(StartDirectionSplit(eid, self._epoch, rec.revision, rec.instruction))
            return True
        if rec is None or rec.phase is not Phase.QUEUED or self._head_anchor is None:
            return False  # nothing to direct, or A0 is not committed yet (seeded opening)
        active = self._active
        if active is not None and not active.stale and active.job.kind is not RevisionKind.LITERAL_ANCHOR:
            return False  # a running action will move the anchor; direct against its result
        assert rec.instruction is not None
        if rec.redo_spec is not None:
            return self._direct_redo(rec, rec.redo_spec)
        eid = self._effect_id()
        self._director = _DirectorCall(eid, rec.revision, self._epoch)
        self._set_phase(rec, Phase.DIRECTING, anchor_id=self._head_anchor.anchor_id)
        # Every reference removed after the appearance was composed from references: describe the starting
        # image (the implicit reference 1) again, as the scene's opening did.
        starting = None
        if not rec.ref_images and self._context.appearance_references and self._preview is not None:
            starting = self._preview.path
        self._effects.append(
            StartContinuationDirection(eid, self._epoch, rec.revision, self._head_anchor, rec.instruction,
                                       self._context, self._prompt_sha, _described(rec), starting)  # fmt: skip
        )
        return True

    def _direct_redo(self, rec: _Revision, spec: RedoSpec) -> bool:
        """A redo's direction resolves against the segment's own start: anchor k-1 and the context after slot k-1
        (the seeded opening's: the upload, as the opening did)."""
        assert rec.instruction is not None and self._preview is not None
        eid = self._effect_id()
        self._director = _DirectorCall(eid, rec.revision, self._epoch)
        if spec.base is None:
            self._set_phase(rec, Phase.DIRECTING, image="upload")
            self._effects.append(StartOpeningDirection(eid, self._epoch, rec.revision, self._preview.path,
                                                       rec.instruction, self._prompt_sha, _described(rec)))  # fmt: skip
            return True
        self._set_phase(rec, Phase.DIRECTING, anchor_id=spec.base.anchor_id)
        context = spec.base_context
        starting = None
        if not rec.ref_images and context.appearance_references:
            starting = self._preview.path
        self._effects.append(
            StartContinuationDirection(eid, self._epoch, rec.revision, spec.base, rec.instruction, context,
                                       self._prompt_sha, _described(rec), starting)  # fmt: skip
        )
        return True

    def _obsolete_redo(self, p: Proposal, spec: RedoSpec) -> tuple[str, str] | None:
        assert self._preview is not None
        if spec.base is None:
            if p.image_sha256 != self._preview.sha256:
                return "fail", "the director examined an image other than the normalized upload"
            return self._obsolete_common(p)
        if p.epoch != self._epoch:
            return "redirect", f"computed for epoch {p.epoch}, the scene is epoch {self._epoch}"
        if p.anchor_id != spec.base.anchor_id or p.image_sha256 != spec.base.sha256:
            return "fail", f"the director examined an image other than the segment's start {spec.base.anchor_id}"
        if p.context_revision != spec.base_context.context_revision:
            return "fail", "the director used a context other than the one before this segment"
        return self._obsolete_common(p)
