"""The coordinator's limits, configuration, identifiers and per-revision records (pure, like the coordinator)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from i_am_the_director_now.domain.types import (
    AnchorInfo,
    DirectionMode,
    IdentityLora,
    JobSpec,
    Phase,
    Proposal,
    RedoSpec,
    ReferenceImage,
    RenderProfile,
    RevisionKind,
    RevisionResult,
    SessionRecord,
)
from i_am_the_director_now.domain.user_error import UserError
from i_am_the_director_now.steering.scene_context import APPEARANCE_REQUESTED, SceneContext


MAX_TEXT_CHARS = 2000  # the director's own input bound (and, below the LTX prompt bound, a direct prompt's)
MAX_PROPOSAL_REDIRECTS = 3  # obsolete proposals re-resolved per revision before giving up
_SHA_RE = re.compile(r"^[0-9a-f]{64}$")

# The direction queue. At most this many directions wait (a split direction's parts count once); the
# one being rendered is not waiting.
MAX_WAITING_DIRECTIONS = 8
QUEUE_FULL = (f"The queue is full ({MAX_WAITING_DIRECTIONS} waiting). Your words stay in the box: send them when one "
              "starts rendering, or remove one.")  # fmt: skip
REMOVED_BY_USER = "removed by you"
# Why the queue was cleared (QueueCleared reasons first: the ones a page asks for), as the page says it.
CLEAR_REASONS = {
    "stop": "Stop",
    "new_scene": "a new scene",
    "delete": "deleting the scene",
    "opening_failed": "the scene opening failed",
    "other_scene": "another scene",  # W83: the user continued another scene
}
# Only Stop clears the queue on request; playback (play from a segment, Replay,
# watching another scene) never touches generation, so it leaves the queue alone.
USER_CLEAR_REASONS = ("stop",)


def _reference_basis(anchor: AnchorInfo, context: SceneContext | None, *, opening: bool | None = None) -> str:
    """Which reference frame ``anchor`` is: the scene's opening anchor or a requested change's result."""
    if opening is None:  # restored: the context says whether a requested change set it
        opening = not (context is not None and context.appearance_origin == APPEARANCE_REQUESTED
                       and context.appearance_revision == anchor.revision)  # fmt: skip
    if opening:
        return f"the scene's opening anchor (revision {anchor.revision})"
    return f"the result of the requested appearance change at revision {anchor.revision}"


reference_basis = _reference_basis  # the runtime names a redo's reference frame the same way


class SubmissionRejected(UserError, ValueError):
    """A submission cannot be accepted in the current state (nothing changed)."""


class AppStopping(SubmissionRejected):
    """Refused because the app is closing (a job that asked is cancelled, not failed)."""


@dataclass(frozen=True)
class CoordinatorConfig:
    gpu_bundle_id: str
    director_id: str
    prompt_sha256: str
    profile: RenderProfile  # the default scene profile (a new scene may choose another size)
    # S10 restart recovery: counters continue past the persisted session and the media tree.
    first_epoch: int = 1
    first_revision: int = 1
    first_context_revision: int = 1
    max_records: int = 64
    # The render sizes a new scene may choose (the runtime passes recipe.SIZES); empty: the
    # default profile's size only.
    sizes: tuple[tuple[int, int], ...] = ()
    # The identity LoRAs this launch loaded: what a subject can be bound to.
    identity_loras: tuple[IdentityLora, ...] = ()
    # Each base bundle's per-cast bundles (``lora_bindings.CastBundles``); a render fuses the identity
    # LoRAs of its cast actors. None: every render on the base bundle (a runtime that knows no per-cast bundles).
    cast_bundles: Any = None
    # The cast's (actor_id, lora_id) pairs (a LoRA is fused only into its actor's segments); every
    # other loaded non-trained identity LoRA is fused into every render, a trained one nowhere. The runtime observes
    # changes (:class:`ActorLorasObserved`).
    actor_loras: frozenset[tuple[str, str]] = frozenset()
    # The published lengths a render may report (the runtime passes recipe.SEGMENT_LENGTHS; empty: any),
    # and the most parts one direction is split into (the runtime passes steering.split.MAX_DIRECTION_PARTS).
    segment_lengths: tuple[int, ...] = ()
    max_parts: int = 1


def anchor_id_for(revision: int) -> str:
    return f"anchor_{revision:06d}"


def job_id_for(epoch: int, revision: int, kind: RevisionKind) -> str:
    suffix = {RevisionKind.LITERAL_ANCHOR: "anchor", RevisionKind.SEEDED_OPENING: "opening"}.get(kind, "action")
    return f"e{epoch:04d}-r{revision:06d}-{suffix}"


_JOB_ID_RE = re.compile(r"^e(\d{4,})-r(\d{6,})-")


def parse_job_id(name: str) -> tuple[int, int] | None:
    """``(epoch, revision)`` of a job/bundle id made by :func:`job_id_for`, else ``None``."""
    match = _JOB_ID_RE.match(name)
    return None if match is None else (int(match.group(1)), int(match.group(2)))


def published_result(bundle_id: str, has_action: bool, anchor: AnchorInfo) -> RevisionResult:
    """The result of a revision whose bundle ``bundle_id`` was published with ``anchor``."""
    return RevisionResult(
        bundle_id=bundle_id,
        action_id=f"{bundle_id}/action.mp4" if has_action else None,
        next_anchor_id=anchor.anchor_id,
        next_anchor_sha256=anchor.sha256,
    )


@dataclass
class _Revision:
    revision: int
    epoch: int
    kind: RevisionKind
    instruction: str | None
    phase: Phase
    profile: RenderProfile
    received_at: float | None
    proposal: Proposal | None = None
    redirects: int = 0
    resolved_prompt: str | None = None
    direction_mode: DirectionMode | None = None
    director_failure: str | None = None
    gpu_bundle_id: str | None = None
    cpu_director_id: str | None = None
    director_prompt_sha256: str | None = None
    context_revision: int | None = None
    boundary_anchor_id: str | None = None
    boundary_anchor_sha256: str | None = None
    job_id: str | None = None
    result: RevisionResult = field(default_factory=RevisionResult)
    error: str | None = None
    timings: dict[str, float] = field(default_factory=dict)
    appearance: str | None = None
    appearance_origin: str | None = None
    appearance_people: int | None = None  # the appearance's typed count of people (None: unknown)
    conditioning: dict[str, Any] | None = None
    direct: bool = False  # the director is off for this submission
    prompts: dict[str, str] = field(default_factory=dict)  # prompt id -> SHA-256 of what it used
    references: dict[str, Any] | None = None  # the effective reference set as recorded
    ref_images: tuple[ReferenceImage, ...] = ()  # its usable user-supplied images (slot order)
    appearance_references: str | None = None  # the set the director composed the appearance from
    recipe: dict[str, Any] | None = None  # the render recipe record
    keyframe: dict[str, Any] | None = None  # the direction's end keyframe as submitted (W41)
    slot: int | None = None  # a redo's segment slot (None: its own slot)
    redo: dict[str, Any] | None = None  # how the redo was made (RedoSpec.record())
    redo_spec: RedoSpec | None = None  # what a live redo re-renders (not persisted)
    part: dict[str, Any] | None = None  # the direction part it is (SessionRecord.part)
    split_wanted: bool = False  # the direction is split into parts before it is directed
    # The scene's reference set when the direction was submitted (what it renders with; persisted with the
    # queue while it waits), and what the queue did with it (SessionRecord.queue).
    ref_set: tuple[ReferenceImage, ...] = ()
    queue: dict[str, Any] | None = None

    def record(self) -> SessionRecord:
        return SessionRecord(
            revision=self.revision,
            epoch=self.epoch,
            kind=self.kind,
            instruction=self.instruction,
            resolved_prompt=self.resolved_prompt,
            direction_mode=self.direction_mode,
            director_failure=self.director_failure,
            gpu_bundle_id=self.gpu_bundle_id,
            cpu_director_id=self.cpu_director_id,
            director_prompt_sha256=self.director_prompt_sha256,
            context_revision=self.context_revision,
            render_profile=self.profile,
            boundary_anchor_id=self.boundary_anchor_id,
            boundary_anchor_sha256=self.boundary_anchor_sha256,
            job_id=self.job_id,
            status=self.phase,
            result=self.result,
            error=self.error,
            timings_ms=dict(self.timings),
            appearance=self.appearance,
            appearance_origin=self.appearance_origin,
            conditioning=self.conditioning,
            prompts=dict(self.prompts) or None,
            references=self.references,
            recipe=self.recipe,
            keyframe=None if self.keyframe is None else dict(self.keyframe),
            slot=self.slot,
            redo=self.redo,
            part=self.part,
            appearance_people=self.appearance_people,
            queue=None if self.queue is None else dict(self.queue),
        )

    @classmethod
    def restored(cls, r: SessionRecord) -> _Revision:
        """A persisted (terminal) record, for history and pruning only."""
        return cls(
            r.revision, r.epoch, r.kind, r.instruction, r.status, r.render_profile, None,
            resolved_prompt=r.resolved_prompt, direction_mode=r.direction_mode, director_failure=r.director_failure,
            gpu_bundle_id=r.gpu_bundle_id, cpu_director_id=r.cpu_director_id,
            director_prompt_sha256=r.director_prompt_sha256, context_revision=r.context_revision,
            boundary_anchor_id=r.boundary_anchor_id, boundary_anchor_sha256=r.boundary_anchor_sha256,
            job_id=r.job_id, result=r.result, error=r.error, timings=dict(r.timings_ms),
            appearance=r.appearance, appearance_origin=r.appearance_origin, conditioning=r.conditioning,
            direct=r.direction_mode is DirectionMode.DIRECT, prompts=dict(r.prompts or {}), references=r.references,
            recipe=r.recipe, keyframe=r.keyframe, slot=r.slot, redo=r.redo,
            part=r.part,
            appearance_people=r.appearance_people, queue=r.queue,
        )  # fmt: skip


@dataclass
class _DirectorCall:
    effect_id: int
    revision: int
    epoch: int
    stale: bool = False


@dataclass
class _Active:
    effect_id: int  # the effect whose outcome is awaited
    job: JobSpec
    stage: str  # render | package | anchor | publish
    stale: bool = False
    staged_anchor: AnchorInfo | None = None  # the anchor the bundle will commit
    progress: dict[str, Any] | None = None  # the worker's latest progress of the current render
