"""Scene domain values shared by the pure coordinator and its runtime driver (S06).

Everything here is an immutable value: no I/O, no threads, no clock. Three families:

* **Input events** (:class:`SeedSubmitted`, :class:`InstructionSubmitted`, ... ) - what the
  outside world reports to the coordinator: a user submission, or the outcome of an effect
  the coordinator asked for. Outcomes name the ``effect_id`` they answer.
* **Effects** (:class:`StartOpeningDirection`, :class:`RenderAction`, ...) - what the
  coordinator asks the driver to do. Each belongs to one *lane*: ``director`` (the CPU
  director, one call at a time), ``gpu`` (one render transaction at a time: render,
  package, idle, all on the resident worker / FFmpeg), ``commit`` (the atomic publish,
  executed by the driver inside the coordinator's critical section so no event can
  interleave between the final stale check and the rename) and ``inline`` (housekeeping).
* **Outputs** - ordered :class:`StateEvent` values (for SSE), :class:`SessionRecord` (one per
  revision, the architecture's conceptual session record) and :class:`SceneSnapshot`
  (``GET /api/state``).

Revisions are monotonic across epochs; an epoch is one uploaded starting image.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Any, ClassVar

from i_am_the_director_now.steering.scene_context import SceneContext


class SeedMode(StrEnum):
    LITERAL_ANCHOR = "literal_anchor"  # image only: the normalized upload is A0
    SEEDED_OPENING = "seeded_opening"  # image + seed prompt: A0 = the opening render's last frame


class RevisionKind(StrEnum):
    LITERAL_ANCHOR = "literal_anchor"  # the upload commits as A0; one A0 idle job
    SEEDED_OPENING = "seeded_opening"  # director -> opening render from the upload -> A0 -> A0 idle
    CONTINUATION = "continuation"  # director -> action render from the head anchor -> idle


class Phase(StrEnum):
    """Revision lifecycle: Received -> Queued -> (Directing -> Directed) -> Rendering ->
    Packaged -> Validated -> Published. Directing/Directed are the CPU director step before
    GPU dispatch (a direct prompt, post-S13 D-ui, is Directed at once: no director call);
    Retired (media lifecycle) belongs to S12. Superseded and Failed are terminal."""

    RECEIVED = "received"
    QUEUED = "queued"
    DIRECTING = "directing"
    DIRECTED = "directed"
    RENDERING = "rendering"
    PACKAGED = "packaged"
    VALIDATED = "validated"
    PUBLISHED = "published"
    SUPERSEDED = "superseded"
    FAILED = "failed"


TERMINAL_PHASES = frozenset({Phase.PUBLISHED, Phase.SUPERSEDED, Phase.FAILED})


class EpochStatus(StrEnum):
    NONE = "none"  # no starting image yet
    INITIALIZING = "initializing"  # A0 and/or its idle not committed yet; continuations queue
    READY = "ready"  # A0 + idle published; continuations render
    FAILED = "failed"  # the opening could not be committed; a new upload is needed


class DirectionMode(StrEnum):
    IMAGE_GROUNDED = "image_grounded_enhancement"
    LITERAL_FALLBACK = "literal_fallback"  # the director failed; the user's literal words render
    # Post-S13 D-ui: the user switched the director off for this submission; the typed text is the
    # LTX prompt as typed (no rewrite, no appearance description), and the director never ran.
    DIRECT = "direct"


class Lane(StrEnum):
    DIRECTOR = "director"
    GPU = "gpu"
    COMMIT = "commit"
    INLINE = "inline"


@dataclass(frozen=True)
class RenderProfile:
    width: int
    height: int
    fps: int
    frames: int

    def to_json(self) -> dict[str, int]:
        return asdict(self)


@dataclass(frozen=True)
class AnchorInfo:
    """A canonical scene anchor: identity is ``sha256``; ``path`` is where it lives now."""

    anchor_id: str
    sha256: str
    path: str
    revision: int  # the revision that committed (or, while staged, produced) it
    source: str  # "upload" (literal A0) | "render_last_frame"

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class UploadRef:
    """The normalized upload (literal first frame / preview); never A0 of a seeded opening."""

    path: str
    sha256: str

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Proposal:
    """A director result as the coordinator sees it (no image bytes, no model objects)."""

    mode: str  # "seeded_opening" | "continuation"
    original_text: str  # the user's words, verbatim
    prompt: str  # the resolved render prompt (the literal text on fallback)
    enhanced: bool
    failure_reason: str | None
    image_sha256: str  # SHA-256 of the image bytes the director actually examined
    anchor_id: str | None
    epoch: int
    context_revision: int | None
    prompt_sha256: str  # director system-prompt revision
    director_id: str  # CPU director bundle id
    director_ms: float = 0.0
    appearance: str | None = None  # the scene's appearance anchor this prompt starts with (None: none)
    appearance_origin: str | None = None  # "observed" (new) | "requested" (changed) | "kept" | None
    appearance_prompt_sha256: str | None = None  # the appearance request revision sent (None: none sent)


@dataclass(frozen=True)
class JobSpec:
    """One render transaction on the GPU lane (an action + its idle, or the A0 idle alone)."""

    job_id: str
    epoch: int
    revision: int
    kind: RevisionKind
    render_mode: str | None  # "seeded_opening" | "continuation"; None for the literal A0 idle
    prompt: str | None  # the resolved action prompt; None for the literal A0 idle
    conditioning_path: str  # upload (seeded opening) or committed head anchor
    conditioning_sha256: str
    conditioning_anchor_id: str | None  # None for the seeded opening (the upload is no anchor)
    seed: int
    gpu_bundle_id: str
    profile: RenderProfile
    # Post-S13 D5c: the scene's reference frame a continuation is guided by (out of clip), or
    # None; ``reference_note`` says which reference it is, or why there is none.
    reference: AnchorInfo | None = None
    reference_note: str | None = None
    # Post-S13 D-ui: the idle prompt (text and revision) this job's idle renders with, fixed when the
    # job is created, so an edit applies to the next direction and never to a running transaction.
    # None: the shipped recipe idle prompt.
    idle_prompt: str | None = None
    idle_prompt_sha256: str | None = None

    @property
    def bundle_id(self) -> str:
        return self.job_id


@dataclass(frozen=True)
class RenderOutcome:
    """The worker's ``complete`` message reduced to what commit rules check."""

    job_id: str
    revision: int
    mode: str
    model_bundle_id: str
    profile: RenderProfile
    conditioning_sha256: str  # hash of the conditioning file as dispatched
    media_path: str
    worker_ms: float = 0.0
    # How the render was conditioned (post-S13 D5): {"mode": "motion_prefix", ...} or
    # {"mode": "first_frame", "image": "anchor"|"upload", "reason": ...}; see media/prefix.py.
    # A continuation's also holds "reference" (post-S13 D5c): see media/reference.py.
    conditioning: dict[str, Any] | None = None


# --- input events ------------------------------------------------------------------------


@dataclass(frozen=True)
class SeedSubmitted:
    """A new starting image (already normalized by the driver). Starts a new epoch.

    ``size``: the scene's render size (``recipe.SIZES``; None: the configured default), which every
    render of the new scene uses. ``direct``: the seed prompt goes to LTX as typed (no director).
    """

    image_path: str
    image_sha256: str
    seed_prompt: str | None = None  # blank or None means literal anchor
    at: float | None = None
    size: tuple[int, int] | None = None
    direct: bool = False


@dataclass(frozen=True)
class InstructionSubmitted:
    text: str
    at: float | None = None
    direct: bool = False  # post-S13 D-ui: the text is the LTX prompt as typed (no director)


@dataclass(frozen=True)
class IdlePromptObserved:
    """The driver saw the idle prompt in effect (it may have been edited); used by jobs created next."""

    sha256: str
    text: str
    at: float | None = None


@dataclass(frozen=True)
class RenderProgress:
    """The GPU worker reported progress of the effect's render (``render``: "action" or "idle")."""

    effect_id: int
    job_id: str
    render: str
    phase: str
    step: int | None = None
    steps: int | None = None
    at: float | None = None


@dataclass(frozen=True)
class DirectorPromptObserved:
    """The driver saw the active director system prompt revision (it may have been edited)."""

    sha256: str
    at: float | None = None


@dataclass(frozen=True)
class DirectionResolved:
    effect_id: int
    proposal: Proposal
    at: float | None = None


@dataclass(frozen=True)
class DirectionFailed:
    effect_id: int
    error: str
    at: float | None = None


@dataclass(frozen=True)
class ActionRendered:
    effect_id: int
    outcome: RenderOutcome
    elapsed_ms: float = 0.0
    at: float | None = None


@dataclass(frozen=True)
class ActionPackaged:
    effect_id: int
    anchor_path: str  # the staged canonical last frame
    anchor_sha256: str
    elapsed_ms: float = 0.0
    at: float | None = None


@dataclass(frozen=True)
class IdleBuilt:
    effect_id: int
    anchor_sha256: str  # the anchor the staged idle loops on
    idle_source: str  # "ltx" | "fallback_micromotion"
    elapsed_ms: float = 0.0
    at: float | None = None


@dataclass(frozen=True)
class BundlePublished:
    effect_id: int
    bundle_id: str
    kind: str  # "initial-idle" | "action+idle"
    anchor_path: str  # the published anchor.png
    anchor_sha256: str
    elapsed_ms: float = 0.0
    at: float | None = None


@dataclass(frozen=True)
class JobFailed:
    effect_id: int
    stage: str  # "render" | "package" | "idle" | "publish"
    error: str
    at: float | None = None


InputEvent = (
    SeedSubmitted
    | InstructionSubmitted
    | DirectorPromptObserved
    | IdlePromptObserved
    | RenderProgress
    | DirectionResolved
    | DirectionFailed
    | ActionRendered
    | ActionPackaged
    | IdleBuilt
    | BundlePublished
    | JobFailed
)


# --- effects -----------------------------------------------------------------------------


@dataclass(frozen=True)
class StartOpeningDirection:
    """Resolve a seed prompt against the normalized upload (no prior context)."""

    effect_id: int
    epoch: int
    revision: int
    image_path: str
    seed_prompt: str
    prompt_sha256: str
    lane: ClassVar[Lane] = Lane.DIRECTOR


@dataclass(frozen=True)
class StartContinuationDirection:
    """Resolve an instruction against the committed head anchor and the scene context."""

    effect_id: int
    epoch: int
    revision: int
    anchor: AnchorInfo
    instruction: str
    context: SceneContext
    prompt_sha256: str
    lane: ClassVar[Lane] = Lane.DIRECTOR


@dataclass(frozen=True)
class RenderAction:
    effect_id: int
    job: JobSpec
    lane: ClassVar[Lane] = Lane.GPU


@dataclass(frozen=True)
class PackageAction:
    effect_id: int
    job: JobSpec
    lane: ClassVar[Lane] = Lane.GPU


@dataclass(frozen=True)
class BuildIdle:
    """Stage the idle loop on ``anchor``: the A0 idle (``initial``) or a packaged action's idle."""

    effect_id: int
    job: JobSpec
    anchor: AnchorInfo
    initial: bool
    lane: ClassVar[Lane] = Lane.GPU


@dataclass(frozen=True)
class PublishBundle:
    effect_id: int
    job: JobSpec
    bundle_id: str
    lane: ClassVar[Lane] = Lane.COMMIT


@dataclass(frozen=True)
class DiscardStaging:
    """Remove a superseded or failed job's staging directory (never served, never leased)."""

    effect_id: int
    job_id: str
    reason: str
    lane: ClassVar[Lane] = Lane.INLINE


Effect = (
    StartOpeningDirection
    | StartContinuationDirection
    | RenderAction
    | PackageAction
    | BuildIdle
    | PublishBundle
    | DiscardStaging
)


# --- outputs -----------------------------------------------------------------------------


@dataclass(frozen=True)
class StateEvent:
    """One ordered state change (SSE payload in S07). ``seq`` is strictly increasing."""

    seq: int
    kind: str  # scene.epoch | revision.phase | revision.proposal_discarded | job.discarded |
    #            bundle.published | director.prompt | idle.prompt | job.progress | job.stage | event.ignored
    epoch: int
    revision: int | None
    data: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        return {"seq": self.seq, "kind": self.kind, "epoch": self.epoch, "revision": self.revision, "data": self.data}


@dataclass(frozen=True)
class RevisionResult:
    bundle_id: str | None = None
    action_id: str | None = None
    idle_id: str | None = None
    next_anchor_id: str | None = None
    next_anchor_sha256: str | None = None
    idle_source: str | None = None


@dataclass(frozen=True)
class SessionRecord:
    """The per-revision session record (architecture "Session record"); persisted in SQLite (S10)."""

    revision: int
    epoch: int
    kind: RevisionKind
    instruction: str | None  # verbatim user words (seed prompt or direction); None for image only
    resolved_prompt: str | None
    direction_mode: DirectionMode | None
    director_failure: str | None
    gpu_bundle_id: str | None
    cpu_director_id: str | None
    director_prompt_sha256: str | None
    context_revision: int | None
    render_profile: RenderProfile
    boundary_anchor_id: str | None  # the anchor this revision starts from (None: seeded upload)
    boundary_anchor_sha256: str | None  # anchor (or, for a seeded opening, upload) SHA-256
    job_id: str | None
    status: Phase
    result: RevisionResult
    error: str | None
    timings_ms: dict[str, float]
    appearance: str | None = None  # the appearance anchor in resolved_prompt (verbatim), if any
    appearance_origin: str | None = None  # "observed" | "requested" (written by this revision) | "kept"
    conditioning: dict[str, Any] | None = None  # how its action render was conditioned (RenderOutcome)
    # Post-S13 D-ui: SHA-256 of every built-in prompt this revision used, by prompt id
    # (steering/prompts.py): director_system, appearance_request (when a description was requested), idle.
    prompts: dict[str, str] | None = None

    def to_json(self) -> dict[str, Any]:
        data = asdict(self)
        data["kind"] = str(self.kind)
        data["status"] = str(self.status)
        data["direction_mode"] = None if self.direction_mode is None else str(self.direction_mode)
        return data


@dataclass(frozen=True)
class ActiveJobView:
    job_id: str
    revision: int
    epoch: int
    kind: RevisionKind
    stage: str  # render | package | idle | publish
    stale: bool  # superseded by a newer epoch; its result will be discarded
    # The GPU worker's latest progress of this job's current render (post-S13 D-ui):
    # {"render": "action"|"idle", "phase": ..., "step": n|None, "steps": n|None}; None before any.
    progress: dict[str, Any] | None = None


@dataclass(frozen=True)
class SceneSnapshot:
    seq: int  # last emitted StateEvent seq; SSE resumes after it
    epoch: int
    mode: SeedMode | None
    epoch_status: EpochStatus
    preview: UploadRef | None  # the normalized upload, shown until A0 is committed
    head_anchor: AnchorInfo | None  # the committed boundary anchor
    head_bundle_id: str | None  # the latest published bundle of this epoch
    head_revision: int | None
    active: ActiveJobView | None
    pending_revision: int | None
    director_busy: bool
    context: SceneContext
    director_prompt_sha256: str
    director_id: str
    gpu_bundle_id: str
    profile: RenderProfile
    records: tuple[SessionRecord, ...]  # recent revisions, oldest first
    last_error: str | None
    reference_anchor: AnchorInfo | None = None  # the scene's reference frame (post-S13 D5c)

    def record(self, revision: int) -> SessionRecord | None:
        return next((r for r in self.records if r.revision == revision), None)

    def to_json(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "epoch": self.epoch,
            "mode": None if self.mode is None else str(self.mode),
            "epoch_status": str(self.epoch_status),
            "preview": None if self.preview is None else self.preview.to_json(),
            "head_anchor": None if self.head_anchor is None else self.head_anchor.to_json(),
            "head_bundle_id": self.head_bundle_id,
            "head_revision": self.head_revision,
            "active": None if self.active is None else {**asdict(self.active), "kind": str(self.active.kind)},
            "pending_revision": self.pending_revision,
            "director_busy": self.director_busy,
            "context": asdict(self.context),
            "director_prompt_sha256": self.director_prompt_sha256,
            "director_id": self.director_id,
            "gpu_bundle_id": self.gpu_bundle_id,
            "profile": self.profile.to_json(),
            "records": [r.to_json() for r in self.records],
            "last_error": self.last_error,
            "reference_anchor": None if self.reference_anchor is None else self.reference_anchor.to_json(),
        }


@dataclass(frozen=True)
class EpochStart:
    """A new scene epoch as the store persists it (seed mode and seed prompt provenance)."""

    epoch: int
    mode: SeedMode
    revision: int  # the opening revision
    seed_prompt: str | None  # verbatim; a requested action, never an observed fact
    upload: UploadRef
    context: SceneContext  # the epoch's first context revision
    profile: RenderProfile | None = None  # the scene's render profile (its size); None: the default


@dataclass(frozen=True)
class RestoredScene:
    """The persisted scene a restarted coordinator resumes (S10 recovery).

    Only fully committed state: the latest epoch, its committed head (anchor + bundle) and
    the context rebuilt from SQLite. Every restored record is terminal - recovery has marked
    interrupted work non-publishable before the coordinator sees it.
    """

    epoch: int
    mode: SeedMode
    status: EpochStatus  # READY (head restored) or FAILED (no committed head to resume)
    preview: UploadRef
    head_anchor: AnchorInfo | None
    head_bundle_id: str | None
    head_revision: int | None
    context: SceneContext
    records: tuple[SessionRecord, ...] = ()
    last_error: str | None = None
    # The scene's reference frame (post-S13 D5c) as recovery re-verified it; None: it could not be
    # restored (its media is gone or does not verify), so continuations fall back to D5 conditioning.
    reference_anchor: AnchorInfo | None = None
    profile: RenderProfile | None = None  # the scene's render profile (post-S13 D-ui); None: the default


@dataclass(frozen=True)
class Step:
    """What one handled input event produced."""

    effects: tuple[Effect, ...]
    events: tuple[StateEvent, ...]
    records: tuple[SessionRecord, ...]  # records that changed in this step
    revision: int | None = None  # the revision a submission was assigned
    commit: tuple[AnchorInfo, str, SceneContext] | None = None  # (head anchor, bundle id, context) on publish
    epoch_start: EpochStart | None = None  # a new epoch began in this step
    epoch_status: tuple[int, EpochStatus] | None = None  # (epoch, status) when the status changed
