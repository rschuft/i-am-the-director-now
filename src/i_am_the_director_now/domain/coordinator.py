"""The pure, single-writer scene coordinator (S06).

A deterministic state machine: :meth:`Coordinator.handle` takes one input event and returns
a :class:`~i_am_the_director_now.domain.types.Step` (effects to execute, ordered state
events, changed session records). It performs no I/O, starts no threads and reads no clock;
the runtime driver executes effects and reports their outcomes as new events.

What it owns:

* **Scene epochs.** Every starting image opens a new epoch and supersedes everything of the
  previous one: the queued opening, the waiting directions (post-S13 W2: the queue is cleared and the count
  reported), an in-flight director call and the active GPU job (it cannot be interrupted; its result is discarded
  when it arrives).
* **Seed mode.** Image only -> literal anchor: the normalized upload is committed as A0 at
  once, published as an anchor-only bundle (no video). Image + seed prompt -> seeded opening: the
  director resolves the seed prompt against the upload, the opening renders from it (frame-0
  replace), and A0 is the canonical last frame of that render - never the upload.
* **Revisions.** Monotonic across epochs; each submission gets one, with its session record.
* **Concurrency.** One GPU render transaction at a time (render -> package -> publish) and one director call at a
  time; the active transaction is never touched, so current playback is never interrupted.
* **Direction queue** (post-S13 W2, the Owner's decision "Several entered directions should queue", which replaces
  the earlier rule of one supersedable pending instruction). Directions wait first in, first out: each becomes its
  own segment, in the order typed, and none is dropped silently. The first waiting one is ``_pending`` (the one the
  director works on, or that waits for the GPU); the rest wait in ``_queue``. At most
  :data:`MAX_WAITING_DIRECTIONS` directions wait (a split direction's parts count once); a further one is refused
  and the page keeps its words. A waiting direction is directed only when it is first in line and no continuation
  renders, so it is resolved against the scene description, context and cast exactly as the directions before it
  left them, and its anchor, scene reference frame and motion prefix come from the previous segment's actual render.
  Its reference set (the cast) is the one the scene had when it was typed. The user can remove a waiting direction
  (:class:`QueuedDirectionRemoved`, phase ``removed``); Stop (:class:`QueueCleared`), a new scene and deleting the
  scene clear the queue (superseded, ``queue.cleared`` names the count); post-S13 W3: playback (play from a segment,
  Replay, watching another scene) never clears it. A direction that fails first in line while others wait HOLDS the queue (``_held``): it stays first,
  the queue does not advance past it until the user removes it (a later slice adds Retry). A latest redo runs before
  the waiting directions (they continue from its take). The queue (order, held direction, each waiting direction's
  reference set) is persisted per scene, so a restart restores it.
* **Interrupted renders and Retry** (post-S13 W3). A render cut off by a GPU worker crash (:class:`JobFailed`
  ``crashed``) or an app stop (recovery: ``RestoredScene.reruns``) has not failed: the revision ends failed (its job
  and media are never resumed or published) and a fresh render of the same direction - a NEW revision with the same
  words, director setting, hold toggle, part and reference set - goes first in line, once (an automatic re-run that is
  cut off again fails and holds the queue). A redo or an opening is not re-run. :class:`DirectionRetried` makes a
  failed direction again the same way: the one holding the queue, or any failed one while nothing waits.
* **Commit rules.** No continuation renders before A0 is published (it is queued; in literal
  mode it may already be directed against the committed A0). A director
  proposal is discarded before GPU dispatch when it was computed on an obsolete epoch,
  anchor, scene context, system prompt or director (and re-resolved), or superseded. A render
  result publishes only when its job, revision, mode, model bundle, profile and conditioning
  anchor still match; the published bundle becomes the head atomically (the driver runs the
  publish inside the coordinator's critical section). Any failure keeps the previously
  published head (the scene keeps playing).
* **Scene reference frame** (post-S13 D5c). Every continuation is also guided by the scene's
  reference frame (an out-of-clip guide, ``recipe.REFERENCE_GUIDE_*``): the committed anchor that
  opened the epoch (A0), replaced by the committed anchor of a revision that carried out a
  *requested* appearance change (``appearance_origin`` ``requested``). The revision carrying out
  such a change renders without the reference (it would pull the people back into the old look).
* **Direct prompts** (post-S13 D-ui). A submission with the director switched off is its own
  resolved prompt, as typed: it is Directed at once (``direction_mode`` ``direct``), never sent to
  the director, never checked for director obsolescence, and it writes no appearance description
  (the requested action is the user's text; there is no director-observed change). Everything else
  (one GPU transaction at a time, the queue - post-S13 W2 -, the motion prefix and the
  scene reference conditioning, the commit rules) is unchanged.
* **Scene size** (post-S13 D-ui). Each epoch has one render profile, chosen when its starting image
  is submitted (``SeedSubmitted.size``); every segment of the epoch renders at it.
* **Scene references** (post-S13 I4, :mod:`.references`). The scene's ordered reference set (user-supplied
  images with label and role) comes with the starting image or later (:class:`ReferencesChanged`). Each
  revision takes the set as it is when the revision is submitted (a later change applies from the next
  one) and records it (``SessionRecord.references``), marking a set that differs from the previous
  revision's as a user-supplied change; the director describes the references for the scene's
  appearance, and a render's job carries them for the worker request's optional ``references`` key
  (not attached to the render: no reference adapter). No references: the starting image is the implicit
  reference 1 and everything is exactly as before.
* **Identity LoRA bindings** (post-S13 I6, :mod:`.lora_bindings`). A subject reference may be bound to an
  identity LoRA the launch loaded (``CoordinatorConfig.identity_loras``); the binding is part of the
  reference set (a ``lora`` change, from the next revision) and recorded per revision. With the director
  on, the bound subjects' triggers are inserted into the director's prompt where the subjects are named
  (``resolved_prompt`` is the prompt with them; the director never sees a trigger); direct prompts are
  never changed. Without a binding the prompt, its seed and the request are exactly as before.
* **GPU bundle switch** (post-S13 I5b). :class:`GpuBundleRequested` names the bundle later renders use
  (identity hold on or off). It takes effect only while no GPU transaction is active, i.e. before the next
  render is dispatched: a transaction always renders, validates and publishes with one bundle.
* **Cast LoRAs per render** (post-S13 L1, the Owner's decision R1: "a LoRA enters a scene only with its cast
  actor"). The requested bundle is the scene's BASE bundle (no identity LoRA fused); each render's job names the
  base with the identity LoRAs of its revision's cast actors fused (``CoordinatorConfig.cast_bundles``,
  :func:`.lora_bindings.cast_lora_ids`), so an actor added to or removed from the scene changes the bundle from
  its next revision on (the GPU client switches the worker before that render). Post-S13 L1b: a loaded identity
  LoRA given to no actor (``actor_loras``, :class:`ActorLorasObserved`) is fused into every render, as before L1.
  Without ``cast_bundles`` every render uses the base bundle.
* **Takes of a segment** (post-S13 R1). A segment's slot is the revision that first published it; a redo
  (:class:`RedoSubmitted`, resolved by the runtime from the stored scene) is a new revision of that slot, queued like a
  direction and published only as a validated bundle while the take it replaces is still the slot's active take. The
  scene's latest segment is redone freely (its new anchor becomes the head; post-S13 W2: it runs before the waiting
  directions, which then continue from the new take; a running render refuses it, and so does a redo that already
  waits); an earlier one keeps its start and its last frames (``RedoMode.BODY``: its package must end on the
  segment's anchor, byte for byte; the head stays). :class:`TakeSelected` switches a slot's active take back (the latest
  segment freely, an earlier one only between takes with the same anchor). A failed or superseded redo changes nothing.
* **Parts of a direction** (post-S13 D6). With splitting on (``InstructionSubmitted.split``), a direction is first
  split by the director into its ordered beats (:class:`StartDirectionSplit`, a text-only request that does not need
  the anchor, so it runs while an earlier render is still in progress). Each beat is one PART: its own revision (its
  own segment slot, directed, rendered, published, redone and held like any direction; its ``instruction`` is the
  beat, the requested action of that part, and ``part`` records the direction's own words). The first part keeps the
  direction's revision; the others take new revisions in order and wait right behind it in the queue (before every
  later direction; ``queued_revisions``): one part is pending at a time, and the next one is directed against the
  previous part's published result. Post-S13 W2: a new direction waits behind them (a new starting image or a
  cleared queue supersedes them; removing a part removes the parts after it); a part that fails supersedes the parts
  after it. Each part renders with its direction's reference set. A direction the split leaves whole (one beat, or a
  failed split) is exactly the direction it always was. At most ``CoordinatorConfig.max_parts`` parts (extra beats
  join the last part).
* **Segment length** (post-S13 D6). A render's outcome reports its own published length, which must be one of
  ``CoordinatorConfig.segment_lengths`` (and, for a body redo, the old take's length); the revision's record carries it
  (``render_profile.frames``). The scene profile keeps the scene's size and rate.
* **Deleting history** (post-S13 X1). :class:`HistoryDeleted` carries a planned :class:`Deletion`: its records leave
  the coordinator's history. When it touches the live scene it is refused while anything of the scene is queued or
  rendering (an opening, a direction, a part, a redo, a director call); post-S13 W2: deleting the whole live scene
  only waits for what is being made (the opening, a render) and clears the waiting directions. Deleting the live scene
  ends it: no scene,
  epoch 0 and the start state, exactly as before the first upload (the next upload opens the next epoch). Deleting the
  live scene's latest segments makes the segment before them the head again exactly as its publish left it (its anchor,
  the director context committed after it, the scene reference frame it had), committed with a new context revision.
  For an earlier scene the same head fallback rewrites its stored head only.
* **Render progress and prompt revisions** (post-S13 D-ui). The worker's progress of the active
  job's render is kept on the active job and emitted as ``job.progress`` (no record changes). Each
  record lists the fingerprint of every built-in prompt it used (``prompts``).
"""

from __future__ import annotations

import dataclasses
import hashlib
import re
from dataclasses import dataclass, field
from typing import Any

import i_am_the_director_now.domain.lora_bindings as bindings
import i_am_the_director_now.domain.references as refs
from i_am_the_director_now.domain.types import (
    TERMINAL_PHASES,
    ActionPackaged,
    ActionRendered,
    ActiveJobView,
    ActorLorasObserved,
    AnchorInfo,
    AnchorStaged,
    BundlePublished,
    Deletion,
    DirectionFailed,
    DirectionMode,
    DirectionRetried,
    DirectionResolved,
    DirectionSplit,
    DirectorPromptObserved,
    DiscardStaging,
    Effect,
    EpochStart,
    EpochStatus,
    GpuBundleRequested,
    GpuWorkerObserved,
    HistoryDeleted,
    IdentityLora,
    InstructionSubmitted,
    JobFailed,
    JobSpec,
    PackageAction,
    Phase,
    Proposal,
    PublishBundle,
    QueueCleared,
    QueuedDirection,
    QueuedDirectionRemoved,
    QueueResumed,
    QueueState,
    RedoMode,
    RedoSpec,
    RedoSubmitted,
    RenderAction,
    RenderOutcome,
    RenderProfile,
    ReferenceImage,
    ReferencesChanged,
    RenderProgress,
    RestoredScene,
    RevisionKind,
    RevisionResult,
    SceneSnapshot,
    SeedMode,
    SeedSubmitted,
    SessionRecord,
    StageAnchor,
    StartContinuationDirection,
    StartDirectionSplit,
    StartOpeningDirection,
    StateEvent,
    Step,
    TakeSelected,
    UploadRef,
)
from i_am_the_director_now.steering.scene_context import APPEARANCE_REQUESTED, SceneContext

MAX_TEXT_CHARS = 2000  # the director's own input bound (and, below the LTX prompt bound, a direct prompt's)
MAX_PROPOSAL_REDIRECTS = 3  # obsolete proposals re-resolved per revision before giving up
_SHA_RE = re.compile(r"^[0-9a-f]{64}$")

# Post-S13 W2: the direction queue. At most this many directions wait (a split direction's parts count once); the
# one being rendered is not waiting.
MAX_WAITING_DIRECTIONS = 8
QUEUE_FULL = (f"The queue is full: {MAX_WAITING_DIRECTIONS} directions are waiting. Your text is kept: send it when the "
              "next one starts rendering, or remove a waiting one.")  # fmt: skip
REMOVED_BY_USER = "removed by you"
# Why the queue was cleared (QueueCleared reasons first: the ones a page asks for), as the page says it.
CLEAR_REASONS = {
    "stop": "Stop",
    "new_scene": "a new scene",
    "delete": "deleting the scene",
    "opening_failed": "the scene opening failed",
}
# Post-S13 W3 (fix-forward of W2): only Stop clears the queue on request; playback (play from a segment, Replay,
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


reference_basis = _reference_basis  # post-S13 R1: the runtime names a redo's reference frame the same way


class SubmissionRejected(ValueError):
    """A submission cannot be accepted in the current state (nothing changed)."""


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
    # Post-S13 I6: the identity LoRAs this launch loaded: what a subject can be bound to.
    identity_loras: tuple[IdentityLora, ...] = ()
    # Post-S13 L1: each base bundle's per-cast bundles (``lora_bindings.CastBundles``); a render fuses the identity
    # LoRAs of its cast actors. None: every render on the base bundle (a runtime that knows no per-cast bundles).
    cast_bundles: Any = None
    # Post-S13 L1b/L1c: the cast's (actor_id, lora_id) pairs (a LoRA is fused only into its actor's segments); every
    # other loaded non-trained identity LoRA is fused into every render, a trained one nowhere. The runtime observes
    # changes (:class:`ActorLorasObserved`).
    actor_loras: frozenset[tuple[str, str]] = frozenset()
    # Post-S13 D6: the published lengths a render may report (the runtime passes recipe.SEGMENT_LENGTHS; empty: any),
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


def job_seed(job_id: str, prompt: str | None) -> int:
    """Deterministic per-job sampling seed (same job and prompt -> same seed)."""
    return int(hashlib.sha256(f"{job_id}\n{prompt or ''}".encode()).hexdigest()[:15], 16)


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
    appearance_people: int | None = None  # post-S13 W1: the appearance's typed count of people (None: unknown)
    conditioning: dict[str, Any] | None = None
    direct: bool = False  # the director is off for this submission (post-S13 D-ui)
    prompts: dict[str, str] = field(default_factory=dict)  # prompt id -> SHA-256 of what it used
    references: dict[str, Any] | None = None  # the effective reference set as recorded (post-S13 I4)
    ref_images: tuple[ReferenceImage, ...] = ()  # its usable user-supplied images (slot order)
    appearance_references: str | None = None  # the set the director composed the appearance from
    recipe: dict[str, Any] | None = None  # the render recipe record (post-S13 I5)
    hold_requested: bool | None = None  # the direction's hold toggle as submitted (post-S13 H1)
    slot: int | None = None  # post-S13 R1: a redo's segment slot (None: its own slot)
    redo: dict[str, Any] | None = None  # post-S13 R1: how the redo was made (RedoSpec.record())
    redo_spec: RedoSpec | None = None  # post-S13 R1: what a live redo re-renders (not persisted)
    part: dict[str, Any] | None = None  # post-S13 D6: the direction part it is (SessionRecord.part)
    split_wanted: bool = False  # post-S13 D6: the direction is split into parts before it is directed
    # Post-S13 W2: the scene's reference set when the direction was submitted (what it renders with; persisted with the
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
            hold_requested=self.hold_requested,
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
            recipe=r.recipe, hold_requested=r.hold_requested, slot=r.slot, redo=r.redo, part=r.part,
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


class Coordinator:
    def __init__(self, config: CoordinatorConfig, restored: RestoredScene | None = None) -> None:
        self.config = config
        self._epoch = 0  # no epoch until the first upload (post-S13 X1: also after the live scene was deleted)
        self._next_epoch = config.first_epoch
        self._next_revision = config.first_revision
        self._next_context_revision = config.first_context_revision
        self._next_effect = 1
        self._seq = 0
        self._mode: SeedMode | None = None
        self._status = EpochStatus.NONE
        self._preview: UploadRef | None = None
        self._head_anchor: AnchorInfo | None = None
        self._head_bundle: str | None = None
        self._head_revision: int | None = None
        self._reference: AnchorInfo | None = None  # the scene's reference frame (post-S13 D5c)
        self._reference_note = "no scene yet"  # which reference it is, or why there is none
        self._references: tuple[ReferenceImage, ...] = ()  # the scene's user-supplied reference set (post-S13 I4)
        self._references_last: str | None = None  # the set fingerprint the epoch's latest revision recorded
        self._bindings_last: str | None = None  # its identity LoRA bindings' fingerprint (post-S13 I6)
        self._views_last: str | None = None  # its actors' and views' fingerprint (post-S13 L1a)
        self._loras = {lora.id: lora for lora in config.identity_loras}
        self._references_step: tuple[int, tuple[ReferenceImage, ...]] | None = None
        self._context = SceneContext(epoch=self._epoch)
        self._opening: int | None = None  # the epoch's seed revision until it is published
        self._pending: int | None = None  # the first waiting revision (directed next, or waiting for the GPU)
        self._queue: list[int] = []  # post-S13 D6 / W2: every waiting revision behind it, first in first out
        self._held: int | None = None  # post-S13 W2: the failed direction the queue waits behind
        self._queue_cleared: dict[str, Any] | None = None  # post-S13 W2: the last clear of this launch
        self._queue_saved: QueueState | None = None  # post-S13 W2: the queue as last persisted
        self._ref_sets_step: list[tuple[int, tuple[ReferenceImage, ...]]] = []  # post-S13 W3: per step
        self._restored_reruns: list[Any] = []  # post-S13 W3: interrupted directions to re-run when the queue resumes
        self._director: _DirectorCall | None = None
        self._active: _Active | None = None
        self._revisions: dict[int, _Revision] = {}
        self._prompt_sha = config.prompt_sha256
        self._profile = config.profile  # the current scene's render profile
        self._director_id = config.director_id
        self._gpu_bundle = config.gpu_bundle_id  # the scene's base bundle (no identity LoRA fused)
        self._next_gpu_bundle: str | None = None  # a requested bundle switch, applied between transactions
        self._cast_bundles = config.cast_bundles  # post-S13 L1: a render's bundle adds its cast's identity LoRAs
        self._actor_loras = frozenset(config.actor_loras)  # post-S13 L1b: the rest are fused into every render
        problem = bindings.cast_bundles_problem(self._cast_bundles, self._gpu_bundle, self._loras)
        if problem is not None:
            raise ValueError(problem)
        self._last_error: str | None = None
        self._effects: list[Effect] = []
        self._events: list[StateEvent] = []
        self._changed: dict[int, None] = {}
        self._commit: tuple[AnchorInfo, str, SceneContext] | None = None
        self._epoch_start: EpochStart | None = None
        # Post-S13 R1: the epoch's active take per slot (absent: the slot's own revision) and the head's slot; per step
        # the active-take changes, a take published without a head change, and a context committed without one.
        self._takes: dict[int, int] = {}
        self._head_slot: int | None = None
        self._take_changes: list[tuple[int, int, int]] = []
        self._take_published: tuple[str, int, int] | None = None
        self._context_step: SceneContext | None = None
        self._deletion: Deletion | None = None  # post-S13 X1: what this step deletes
        if restored is not None:
            self._restore(restored)

    def _restore(self, r: RestoredScene) -> None:
        """Resume a persisted scene: its committed head and context, never in-flight work."""
        if r.epoch >= self._next_epoch:
            raise ValueError(f"restored epoch {r.epoch} is not below the first new epoch {self._next_epoch}")
        if r.status not in (EpochStatus.READY, EpochStatus.FAILED):
            raise ValueError(f"a restored epoch is ready or failed, not {r.status}")
        if r.status is EpochStatus.READY and (r.head_anchor is None or r.head_bundle_id is None):
            raise ValueError("a ready restored epoch needs its committed head anchor and bundle")
        if r.context.epoch != r.epoch or r.context.context_revision >= self._next_context_revision:
            raise ValueError("the restored context does not belong to the restored epoch and counters")
        waiting = {w.record.revision for w in r.waiting}
        if waiting and r.status is not EpochStatus.READY:
            raise ValueError("only a ready restored epoch has waiting directions")
        for record in r.records:
            if record.revision in waiting:
                continue
            if record.status not in TERMINAL_PHASES or record.revision >= self._next_revision:
                raise ValueError(f"restored revision {record.revision} is not terminal or not below the counters")
            self._revisions[record.revision] = _Revision.restored(record)
        line = []
        for w in r.waiting:  # post-S13 W2: the queue, in order; each waits again (directed anew, as typed)
            record = w.record
            ready = Phase.DIRECTED if record.direction_mode is DirectionMode.DIRECT else Phase.QUEUED
            if (record.status is not ready or record.epoch != r.epoch or record.kind is not RevisionKind.CONTINUATION
                    or record.redo is not None or record.revision >= self._next_revision):  # fmt: skip
                raise ValueError(f"restored waiting revision {record.revision} cannot wait again")
            rec = _Revision.restored(record)
            rec.ref_set, rec.ref_images = w.entry.references, refs.usable(w.entry.references)
            rec.split_wanted = w.entry.split and not rec.direct and self.config.max_parts > 1 and rec.part is None
            self._revisions[record.revision] = rec
            line.append(record.revision)
        held = r.held_revision if line else None
        if held is not None and (self._rev(held) is None or self._revisions[held].phase is not Phase.FAILED):
            held = None  # not a failed direction of the restored history: nothing holds the queue
        self._held = held
        self._pending = line[0] if line and held is None else None
        self._queue = line[1:] if self._pending is not None else line
        self._epoch, self._mode, self._status, self._preview = r.epoch, r.mode, r.status, r.preview
        self._head_anchor, self._head_bundle, self._head_revision = r.head_anchor, r.head_bundle_id, r.head_revision
        self._context, self._last_error = r.context, r.last_error
        self._profile = r.profile or self.config.profile
        self._reference = r.reference_anchor
        self._takes = dict(r.takes)
        self._head_slot = r.head_slot if r.head_slot is not None else r.head_revision
        self._references = tuple(r.references)
        self._references_last = self._bindings_last = self._views_last = None
        for record in sorted(r.records, key=lambda rec: rec.revision):
            if record.epoch == r.epoch:
                recorded = (record.references or {}).get("set_sha256")
                # A revision of an earlier build recorded no set: it used the starting image (implicit).
                self._references_last = recorded or refs.effective_sha256((), r.preview.sha256)
                self._bindings_last = (record.references or {}).get("lora_bindings_sha256")
                self._views_last = (record.references or {}).get("views_sha256")
        self._reference_note = (
            _reference_basis(r.reference_anchor, r.context) if r.reference_anchor is not None
            else "the scene's reference frame could not be restored (its media is missing or does not verify)"
        )  # fmt: skip
        self._queue_saved = self._queue_state()  # recovery persisted the restored queue
        self._restored_reruns = list(r.reruns) if r.status is EpochStatus.READY else []

    # -- public ------------------------------------------------------------------------

    def handle(self, event: object) -> Step:
        """Apply one input event; return the effects and ordered state events it produced.

        A rejected submission raises :class:`SubmissionRejected` and changes nothing.
        """
        self._effects, self._events, self._changed, self._commit = [], [], {}, None
        self._epoch_start = None
        self._references_step = None
        self._take_changes, self._take_published, self._context_step = [], None, None
        self._deletion = None
        self._ref_sets_step = []
        status_before = (self._epoch, self._status)
        handlers = {
            SeedSubmitted: self._on_seed,
            InstructionSubmitted: self._on_instruction,
            RedoSubmitted: self._on_redo,
            TakeSelected: self._on_take,
            HistoryDeleted: self._on_deleted,
            QueuedDirectionRemoved: self._on_queue_removed,
            QueueCleared: self._on_queue_cleared,
            QueueResumed: self._on_queue_resumed,
            DirectionRetried: self._on_retry,
            ReferencesChanged: self._on_references,
            GpuBundleRequested: self._on_bundle_requested,
            GpuWorkerObserved: self._on_worker_observed,
            DirectorPromptObserved: self._on_prompt,
            ActorLorasObserved: self._on_actor_loras,
            RenderProgress: self._on_progress,
            DirectionResolved: self._on_direction_resolved,
            DirectionFailed: self._on_direction_failed,
            DirectionSplit: self._on_direction_split,
            ActionRendered: self._on_rendered,
            ActionPackaged: self._on_packaged,
            AnchorStaged: self._on_anchor_staged,
            BundlePublished: self._on_published,
            JobFailed: self._on_job_failed,
        }
        handler = handlers.get(type(event))
        if handler is None:
            raise TypeError(f"not a coordinator input event: {event!r}")
        revision = handler(event)
        self._advance()
        records = tuple(self._revisions[r].record() for r in self._changed if r in self._revisions)
        status_after = (self._epoch, self._status)
        step = Step(
            tuple(self._effects), tuple(self._events), records, revision, self._commit, self._epoch_start,
            status_after if status_after != status_before else None, self._references_step,
            tuple(self._take_changes), self._take_published, self._context_step, self._deletion,
            self._queue_changes(), reference_sets=tuple(self._ref_sets_step),
        )  # fmt: skip
        self._prune()
        return step

    def snapshot(self) -> SceneSnapshot:
        active = self._active
        return SceneSnapshot(
            seq=self._seq,
            epoch=self._epoch,
            mode=self._mode,
            epoch_status=self._status,
            preview=self._preview,
            head_anchor=self._head_anchor,
            head_bundle_id=self._head_bundle,
            head_revision=self._head_revision,
            reference_anchor=self._reference,
            active=None
            if active is None
            else ActiveJobView(
                active.job.job_id, active.job.revision, active.job.epoch, active.job.kind, active.stage, active.stale,
                None if active.progress is None else dict(active.progress),
            ),
            pending_revision=self._pending,
            director_busy=self._director is not None,
            context=self._context,
            director_prompt_sha256=self._prompt_sha,
            director_id=self._director_id,
            gpu_bundle_id=self._gpu_bundle,
            profile=self._profile,
            records=tuple(self._revisions[r].record() for r in sorted(self._revisions)),
            last_error=self._last_error,
            references=self._references,
            takes=tuple(sorted((s, r) for s, r in self._takes.items() if s != r)),
            head_slot=self._head_slot,
            queued_revisions=tuple(self._queue),
            held_revision=self._held,
            queue_cleared=None if self._queue_cleared is None else dict(self._queue_cleared),
        )

    # -- bookkeeping -------------------------------------------------------------------

    def _emit(self, event_kind: str, revision: int | None, /, *, epoch: int | None = None, **data: object) -> None:
        self._seq += 1
        if epoch is None:
            rec = self._revisions.get(revision) if revision is not None else None
            epoch = rec.epoch if rec is not None else self._epoch
        self._events.append(StateEvent(self._seq, event_kind, epoch, revision, dict(data)))

    def _set_phase(self, rec: _Revision, phase: Phase, **data: object) -> None:
        rec.phase = phase
        self._changed[rec.revision] = None
        self._emit("revision.phase", rec.revision, phase=str(phase), kind=str(rec.kind), **data)

    def _effect_id(self) -> int:
        eid = self._next_effect
        self._next_effect += 1
        return eid

    def _take_revision(self) -> int:
        revision = self._next_revision
        self._next_revision += 1
        return revision

    def _take_context_revision(self) -> int:
        revision = self._next_context_revision
        self._next_context_revision += 1
        return revision

    def _rev(self, revision: int | None) -> _Revision | None:
        return None if revision is None else self._revisions.get(revision)

    def _ignored(self, event: object) -> None:
        self._emit(
            "event.ignored", None, type=type(event).__name__, effect_id=getattr(event, "effect_id", None),
            reason="no outstanding effect with this id",
        )  # fmt: skip

    def _prune(self) -> None:
        live = {self._opening, self._pending, self._head_revision, self._held, *self._queue}
        if self._director is not None:
            live.add(self._director.revision)
        if self._active is not None:
            live.add(self._active.job.revision)
        done = [r for r, rec in sorted(self._revisions.items()) if rec.phase in TERMINAL_PHASES and r not in live]
        for r in done[: max(0, len(done) - self.config.max_records)]:
            del self._revisions[r]

    def _fail(self, rec: _Revision, stage: str, error: str) -> None:
        rec.error = error
        self._last_error = f"revision {rec.revision} {stage}: {error}"
        self._set_phase(rec, Phase.FAILED, stage=stage, error=error)
        if rec.revision == self._pending:
            self._pending = None
        if rec.part is not None and rec.part.get("count", 1) > 1:
            # Post-S13 D6: the direction's later parts would continue an action that did not happen.
            self._drop_later_parts(rec, Phase.SUPERSEDED, f"part {rec.part.get('index')} of this direction failed")
        if rec.revision == self._opening:
            # The opening could not be committed: there is no A0 to continue from, so no waiting direction can render.
            self._opening = None
            self._status = EpochStatus.FAILED
            failed = []
            for revision in self._line():
                waiting = self._revisions[revision]
                waiting.error = "the scene opening failed; upload a starting image again"
                waiting.queue = {"cleared": "opening_failed"}
                self._set_phase(waiting, Phase.FAILED, stage="opening", error=waiting.error)
                failed.append(revision)
            self._pending, self._queue, self._held = None, [], None
            if failed:
                self._queue_cleared_now("opening_failed", failed)
            return
        if rec.kind is RevisionKind.CONTINUATION and rec.redo is None and rec.epoch == self._epoch and self._directions():
            # Post-S13 W2: a direction that failed first in line holds the queue: it stays first, and nothing behind it
            # is directed or rendered until the user removes it (a later slice adds Retry).
            self._demote_pending()
            self._held = rec.revision
            rec.queue = {**(rec.queue or {}), "held": True}
            self._changed[rec.revision] = None
            self._emit("queue.changed", rec.revision, change="held", waiting=self._waiting_count())
        self._promote_next()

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
            raise SubmissionRejected(str(exc)) from None

        self._supersede_epoch("superseded by a new starting image")
        self._epoch = self._next_epoch
        self._next_epoch += 1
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
        if seed is not None:  # post-S13 H1: the opening's hold toggle is the new scene's switch
            rec.hold_requested = bool(ev.hold)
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
                                       references, bool(ev.hold))  # fmt: skip
        self._opening = revision
        self._set_phase(rec, Phase.QUEUED)
        if seed is not None and ev.direct:
            self._resolve_direct(rec)
        return revision

    def _resolve_direct(self, rec: _Revision) -> None:
        """A direct prompt resolves to itself at once: no director call, no appearance description."""
        assert rec.instruction is not None
        rec.direct = True
        rec.resolved_prompt = rec.instruction
        rec.direction_mode = DirectionMode.DIRECT
        if bindings.has_bindings(rec.references):  # post-S13 I6: typed text is never changed
            assert rec.references is not None
            hint = bindings.direct_record(bindings.bound_slots(rec.references))
            rec.references = {**rec.references, "triggers": hint}
        self._set_phase(rec, Phase.DIRECTED, direction_mode=str(DirectionMode.DIRECT))

    # -- the direction queue (post-S13 W2) ------------------------------------------------------------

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
        """The waiting parts after ``rec`` of its direction leave the queue with ``phase`` (post-S13 D6)."""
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

    def _clear_line(self, reason: str) -> int:
        """Every waiting revision leaves the queue (superseded, with why) and a failed direction no longer holds it;
        returns how many directions (and redos) were waiting."""
        line = self._line()
        label = CLEAR_REASONS.get(reason, reason)
        for revision in line:
            rec = self._revisions[revision]
            rec.queue = {"cleared": reason}
            self._set_phase(rec, Phase.SUPERSEDED, reason=f"cleared from the queue ({label})")
        self._stop_director_for(set(line))
        held, self._held = self._held, None
        self._pending, self._queue = None, []
        if line or held is not None:
            self._queue_cleared_now(reason, line)
        return self._queue_cleared["count"] if line and self._queue_cleared else 0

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

    def _on_queue_cleared(self, ev: QueueCleared) -> None:
        if ev.reason not in USER_CLEAR_REASONS:
            raise SubmissionRejected(f"unknown reason to clear the queue {ev.reason!r}")
        self._clear_line(ev.reason)

    def _on_queue_resumed(self, ev: QueueResumed) -> None:
        """The lanes are up: a restored queue starts moving (the step's scheduling). Post-S13 W3: a direction whose
        render the stop interrupted runs again first, as a fresh render (a new revision; recovery kept the interrupted
        one failed, never resumed)."""
        reruns, self._restored_reruns = self._restored_reruns, []
        for waiting in reversed(reruns):  # each goes first in line: the earliest ends up first
            record = waiting.record
            if self._status is not EpochStatus.READY or record.epoch != self._epoch:
                continue
            source = self._revisions.get(record.revision)
            if source is None:
                source = self._revisions[record.revision] = _Revision.restored(record)
            again = self._again(record.instruction, record.direction_mode is DirectionMode.DIRECT, record.hold_requested,
                                record.part, waiting.entry.references, {"rerun_of": record.revision, "auto": "restart"},
                                ev.at)  # fmt: skip
            source.queue = {**(source.queue or {}), "interrupted": "restart", "rerun_by": again.revision}
            self._changed[record.revision] = None
            self._emit("queue.changed", again.revision, change="rerun", cause="restart", of=record.revision)

    # -- interrupted renders and Retry (post-S13 W3) -------------------------------------------------------

    def _again(self, instruction: str | None, direct: bool, hold: bool | None, part: dict[str, Any] | None,
               ref_set: tuple[ReferenceImage, ...], note: dict[str, Any], at: float | None) -> _Revision:
        """A direction made again (a re-run or a Retry): a NEW revision with the same words, director setting, hold
        toggle, part and reference set, first in line (what waits keeps its order behind it)."""
        assert instruction is not None and self._preview is not None
        revision = self._take_revision()
        rec = _Revision(revision, self._epoch, RevisionKind.CONTINUATION, instruction, Phase.RECEIVED, self._profile, at)
        rec.hold_requested = hold
        rec.part = None if part is None else dict(part)
        rec.queue = dict(note)
        rec.ref_set, rec.ref_images = tuple(ref_set), refs.usable(tuple(ref_set))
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
        again = self._again(rec.instruction, rec.direct, rec.hold_requested, rec.part, rec.ref_set,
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
            raise SubmissionRejected("directions are waiting: a failed direction can be retried once nothing waits "
                                     "(or when it holds the queue)")  # fmt: skip
        if self._held == src.revision:
            self._held = None
        if source is None:
            source = self._revisions[src.revision] = _Revision.restored(src)
        again = self._again(src.instruction, src.direction_mode is DirectionMode.DIRECT, src.hold_requested, src.part,
                            ev.references, {"retry_of": src.revision}, ev.at)  # fmt: skip
        source.queue = {**(source.queue or {}), "retried_by": again.revision}
        self._changed[src.revision] = None
        self._emit("queue.changed", again.revision, change="retried", of=src.revision)
        return again.revision

    def _supersede_epoch(self, reason: str) -> None:
        self._clear_line("new_scene")
        rec = self._rev(self._opening)
        if rec is not None and rec.phase not in TERMINAL_PHASES:
            self._set_phase(rec, Phase.SUPERSEDED, reason=reason)
        self._opening = None
        if self._director is not None:
            self._director.stale = True
        if self._active is not None and not self._active.stale:
            self._active.stale = True
            rec = self._rev(self._active.job.revision)
            if rec is not None and rec.phase not in TERMINAL_PHASES:
                self._set_phase(rec, Phase.SUPERSEDED, reason=reason)

    def _on_instruction(self, ev: InstructionSubmitted) -> int:
        if self._status is EpochStatus.NONE:
            raise SubmissionRejected("no scene yet: upload a starting image first")
        if self._status is EpochStatus.FAILED:
            raise SubmissionRejected("the scene opening failed: upload a starting image again")
        text = ev.text
        if not isinstance(text, str) or not text.strip():
            raise SubmissionRejected("the instruction is empty")
        if len(text) > MAX_TEXT_CHARS:
            raise SubmissionRejected(f"the instruction is longer than {MAX_TEXT_CHARS} characters")
        if self._waiting_count() >= MAX_WAITING_DIRECTIONS:
            raise SubmissionRejected(QUEUE_FULL)
        revision = self._take_revision()
        # Post-S13 W2: the direction joins the end of the queue (first in, first out); nothing waiting is replaced
        # and the active render is untouched.
        rec = _Revision(
            revision, self._epoch, RevisionKind.CONTINUATION, text, Phase.RECEIVED, self._profile, ev.at
        )
        rec.hold_requested = None if ev.hold is None else bool(ev.hold)  # post-S13 H1
        rec.split_wanted = bool(ev.split) and not ev.direct and self.config.max_parts > 1  # post-S13 D6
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

    # -- takes of a segment (post-S13 R1) --------------------------------------------------------

    def _active_take(self, slot: int) -> int:
        return self._takes.get(slot, slot)

    def _busy(self) -> bool:
        """A GPU transaction runs or a direction waits (directing, directed, queued; post-S13 W2: anywhere in line)."""
        return (self._active is not None and not self._active.stale) or bool(self._line())

    def _check_scene_ready(self, what: str) -> None:
        if self._status is EpochStatus.NONE:
            raise SubmissionRejected("no scene yet: upload a starting image first")
        if self._status is EpochStatus.FAILED:
            raise SubmissionRejected("the scene opening failed: upload a starting image again")
        if self._status is not EpochStatus.READY:
            raise SubmissionRejected(f"the scene's opening is not committed yet: {what} once it is")

    def _on_redo(self, ev: RedoSubmitted) -> int:
        """A new take of an existing segment (post-S13 R1), queued like a direction.

        The scene's latest segment is redone freely. Post-S13 W2: it runs before the waiting directions (they continue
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
                raise SubmissionRejected("a direction is queued or being made: redo an earlier segment after it is "
                                         "published")  # fmt: skip
        revision = self._take_revision()
        kind = RevisionKind.SEEDED_OPENING if spec.base is None else RevisionKind.CONTINUATION
        rec = _Revision(revision, self._epoch, kind, text, Phase.RECEIVED, self._profile, ev.at)
        rec.slot, rec.redo, rec.redo_spec = spec.slot, spec.record(), spec
        if spec.mode is RedoMode.LATEST:  # the hold applies as to a new direction; a pinned end needs none
            rec.hold_requested = None if ev.hold is None else bool(ev.hold)
        self._revisions[revision] = rec
        self._take_references(rec)
        self._set_phase(rec, Phase.RECEIVED, redo=str(spec.mode), slot=spec.slot, replaces=spec.replaces)
        ahead = len(self._directions())
        self._demote_pending()  # post-S13 W2: the waiting directions continue from the new take
        self._pending = revision
        self._set_phase(rec, Phase.QUEUED, waiting_for="GPU" if ev.direct else "director", before=ahead)
        if ev.direct:
            self._resolve_direct(rec)
        return revision

    def _on_take(self, ev: TakeSelected) -> None:
        """Switch a segment's active take (post-S13 R1); a step without a revision."""
        self._check_scene_ready("switch takes")
        if self._busy():
            raise SubmissionRejected("a direction is queued or being made: switch takes after it is published")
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

    # -- deleting history (post-S13 X1) ------------------------------------------------------------

    def _scene_busy(self) -> bool:
        """Anything of the live scene is queued or rendering: its opening, a direction or part, a redo, a director
        call (also a split), or a GPU transaction."""
        opening = self._rev(self._opening)
        return (self._busy() or (opening is not None and opening.phase not in TERMINAL_PHASES) or bool(self._queue)
                or (self._director is not None and not self._director.stale))  # fmt: skip

    def _scene_making(self) -> bool:
        """Post-S13 W2: something of the live scene is being made (its opening, a render, a director call for anything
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
        waiting = set(self._line()) if ends_live else set()  # post-S13 W2: cleared with the scene
        if touches_live:
            whole = d.kind in ("scene", "segment", "all")
            if ends_live and self._scene_making():
                raise SubmissionRejected("something of this scene is being made: delete it after it is published or "
                                         "has failed (the waiting directions are cleared with the scene)")  # fmt: skip
            if whole and not ends_live and self._scene_busy():
                raise SubmissionRejected("something of this scene is queued or being made: delete it after it is "
                                         "published or has failed")  # fmt: skip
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

    def _take_references(self, rec: _Revision) -> None:
        """The revision uses the scene's reference set as it is now (a later change applies from the next)."""
        assert self._preview is not None
        rec.ref_set = self._references  # post-S13 W2: kept while it waits, whatever changes after it
        self._ref_sets_step.append((rec.revision, rec.ref_set))  # post-S13 W3: persisted (Retry, a re-run)
        rec.ref_images = refs.usable(self._references)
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
            raise SubmissionRejected(str(exc)) from None
        self._references = references
        self._references_step = (self._epoch, references)
        # Ids and hashes only: labels are the user's words and stay out of the event log.
        self._emit("scene.references", None, change=ev.change, count=len(references),
                   set_sha256=refs.set_sha256(refs.usable(references)) if references else None,
                   ref_ids=[r.ref_id for r in references])  # fmt: skip

    def _on_bundle_requested(self, ev: GpuBundleRequested) -> None:
        if not isinstance(ev.bundle_id, str) or not ev.bundle_id:
            raise SubmissionRejected("a GPU bundle id is required")
        loras = self._loras if ev.identity_loras is None else {lora.id: lora for lora in ev.identity_loras}
        cast_bundles = self._cast_bundles if ev.cast_bundles is None else ev.cast_bundles
        problem = bindings.cast_bundles_problem(cast_bundles, ev.bundle_id, loras)
        if problem is not None:
            raise SubmissionRejected(problem)
        self._next_gpu_bundle = ev.bundle_id
        self._loras, self._cast_bundles = loras, cast_bundles  # post-S13 L1b / L1: the models were re-selected
        self._emit("gpu.bundle_requested", None, bundle_id=ev.bundle_id, reason=ev.reason)
        self._apply_bundle()

    def _on_worker_observed(self, ev: GpuWorkerObserved) -> None:
        """Post-S13 W1: display only (the page re-reads the GPU lane's state); nothing is recorded."""
        if not isinstance(ev.state, str) or not ev.state:
            raise SubmissionRejected("a GPU worker state is required")
        self._emit("gpu.worker", None, state=ev.state)

    def _render_bundle(self, images: tuple[ReferenceImage, ...]) -> str:
        """The bundle a render with the reference set ``images`` uses: the scene's base bundle with the identity LoRAs
        of its cast actors fused, and every loaded one given to no actor (post-S13 L1, L1b; checked complete whenever
        the base or the LoRAs change)."""
        person = [lora.id for lora in self._loras.values() if lora.person]  # post-S13 L1c: never global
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
        """:meth:`_render_bundle` for the runtime (the bundle the next render of ``images`` needs, post-S13 L1)."""
        return self._render_bundle(images)

    def _apply_bundle(self) -> None:
        """Switch to the requested GPU bundle when no transaction is active (none renders with two bundles)."""
        wanted = self._next_gpu_bundle
        if wanted is None or self._active is not None:
            return
        self._next_gpu_bundle = None
        if wanted != self._gpu_bundle:
            previous, self._gpu_bundle = self._gpu_bundle, wanted
            self._emit("gpu.bundle", None, bundle_id=wanted, previous=previous)

    def _on_actor_loras(self, ev: ActorLorasObserved) -> None:
        """Post-S13 L1b: from the next job on, LoRAs given to an actor are fused only into its segments."""
        self._actor_loras = frozenset(ev.bindings)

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
        if frames is not None:  # post-S13 D6: the segment's chosen length, once known
            progress["frames"] = frames
        active.progress = progress
        self._emit("job.progress", active.job.revision, epoch=active.job.epoch, job_id=active.job.job_id,
                   stage=active.stage, **progress)  # fmt: skip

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
            # Post-S13 I6: the bound subjects' triggers where the prompt names them (the LTX prompt; the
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
            if rec.split_wanted:  # post-S13 D6: a failed split leaves the direction whole
                self._on_split(rec, (rec.instruction or "",), {"failure": ev.error}, ev.at)
                return
            self._fail(rec, "director", ev.error)

    def _on_direction_split(self, ev: DirectionSplit) -> None:
        rec = self._director_outcome(ev)
        if rec is not None:
            self._on_split(rec, ev.beats, ev.record, ev.at)

    def _on_split(self, rec: _Revision, beats: tuple[str, ...], record: dict[str, Any], at: float | None) -> None:
        """Post-S13 D6: the direction becomes its parts. One beat (or none, or a failed split): the direction stays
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
            # Post-S13 W2: right behind the direction, before every direction typed after it.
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
        """Post-S13 W2: a part renders with its direction's reference set (a later change applies to later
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
                                      self._prompt_sha, opening.ref_images)  # fmt: skip
            )
            return True
        rec = self._rev(self._pending)
        if rec is not None and rec.phase is Phase.QUEUED and rec.split_wanted:
            # Post-S13 D6: the split reads the words only, so it runs while a render is in progress.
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
                                       self._context, self._prompt_sha, rec.ref_images, starting)  # fmt: skip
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
                                                       rec.instruction, self._prompt_sha, rec.ref_images))  # fmt: skip
            return True
        self._set_phase(rec, Phase.DIRECTING, anchor_id=spec.base.anchor_id)
        context = spec.base_context
        starting = None
        if not rec.ref_images and context.appearance_references:
            starting = self._preview.path
        self._effects.append(
            StartContinuationDirection(eid, self._epoch, rec.revision, spec.base, rec.instruction, context,
                                       self._prompt_sha, rec.ref_images, starting)  # fmt: skip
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

    # -- GPU lane ----------------------------------------------------------------------

    def _job(self, rec: _Revision, render_mode: str | None, prompt: str | None, cond_path: str, cond_sha: str,
             cond_anchor: str | None, reference: AnchorInfo | None = None,
             reference_note: str | None = None) -> JobSpec:  # fmt: skip
        job_id = job_id_for(rec.epoch, rec.revision, rec.kind)
        rec.job_id = job_id
        rec.gpu_bundle_id = self._render_bundle(rec.ref_images)  # post-S13 L1: the base + its cast's identity LoRAs
        rec.boundary_anchor_id, rec.boundary_anchor_sha256 = cond_anchor, cond_sha
        return JobSpec(
            job_id, rec.epoch, rec.revision, rec.kind, render_mode, prompt, cond_path, cond_sha, cond_anchor,
            job_seed(job_id, prompt), rec.gpu_bundle_id, rec.profile, reference, reference_note, rec.ref_images,
            self._preview, rec.hold_requested, rec.redo_spec,
        )  # fmt: skip

    def _continuation_reference(self, proposal: Proposal) -> tuple[AnchorInfo | None, str]:
        """The reference frame a continuation is guided by, or ``None`` and why (post-S13 D5c)."""
        if proposal.appearance_origin == APPEARANCE_REQUESTED:
            return None, "this revision carries out a requested appearance change (the reference would undo it)"
        return self._reference, self._reference_note

    def _dispatch_gpu(self) -> bool:
        if self._active is not None:
            return False
        self._apply_bundle()  # a requested bundle switch lands between transactions (post-S13 I5b)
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
        """Render a redo from the segment's own start (post-S13 R1), while it can still publish."""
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
        self._promote_next()  # post-S13 W2: the waiting directions continue from the new take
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
        size = lambda p: (p.width, p.height, p.fps)  # noqa: E731 - post-S13 D6: the length is per segment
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
            # Post-S13 I5: identity hold attached the references to this render through the adapter.
            rec.references = {**rec.references, "attached": True, "adapter": attached.get("id")}
        problems = self._render_problems(active.job, ev.outcome)
        if problems:
            self._reject(active, rec, "render", "stale or mismatched render result: " + "; ".join(problems))
            return
        rec.profile = ev.outcome.profile  # post-S13 D6: the record carries the segment's own length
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
            # Post-S13 R1: a body redo keeps the old take's end, so it must end on exactly the segment's anchor.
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
            # of a requested appearance change (post-S13 D5c); kept in the published bundle.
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
        """A redo's take is published (post-S13 R1): it becomes its slot's active take.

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
            if ev.crashed and self._may_rerun(rec):  # post-S13 W3: cut off by a crash, not failed: run it again
                self._interrupt(active, rec, ev.error, "crash", ev.at)
            else:
                self._reject(active, rec, ev.stage, ev.error)

    # -- scheduling --------------------------------------------------------------------

    def _advance(self) -> None:
        """Start whatever the free lanes can do now (GPU first, then the director)."""
        while True:
            progressed = self._dispatch_gpu()
            progressed = self._dispatch_director() or progressed
            if not progressed:
                return
