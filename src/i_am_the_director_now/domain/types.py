"""Scene domain values shared by the pure coordinator and its runtime driver (S06).

Everything here is an immutable value: no I/O, no threads, no clock. Three families:

* **Input events** (:class:`SeedSubmitted`, :class:`InstructionSubmitted`, ... ) - what the
  outside world reports to the coordinator: a user submission, or the outcome of an effect
  the coordinator asked for. Outcomes name the ``effect_id`` they answer.
* **Effects** (:class:`StartOpeningDirection`, :class:`RenderAction`, ...) - what the
  coordinator asks the driver to do. Each belongs to one *lane*: ``director`` (the CPU
  director, one call at a time), ``gpu`` (one render transaction at a time: render,
  package, or the opening anchor of an image-only scene), ``commit`` (the atomic publish,
  executed by the driver inside the coordinator's critical section so no event can
  interleave between the final stale check and the rename) and ``inline`` (housekeeping).
* **Outputs** - ordered :class:`StateEvent` values (for SSE), :class:`SessionRecord` (one per
  revision, the architecture's conceptual session record) and :class:`SceneSnapshot`
  (``GET /api/state``).

Revisions are monotonic across epochs; an epoch is one uploaded starting image.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Any, ClassVar

from i_am_the_director_now.domain.user_error import UserError
from i_am_the_director_now.steering.scene_context import SceneContext


class NotFound(UserError, KeyError):
    """What a request names is not there (any more); the message is user-facing."""

    def __str__(self) -> str:  # a KeyError would quote it
        return str(self.args[0]) if self.args else ""


class RuntimeClosed(RuntimeError):
    """The scene runtime (or a part of it) is closed: the app is stopping."""


class SeedMode(StrEnum):
    LITERAL_ANCHOR = "literal_anchor"  # image only: the normalized upload is A0
    SEEDED_OPENING = "seeded_opening"  # image + seed prompt: A0 = the opening render's last frame


class QueueHold(StrEnum):
    """What of a restored queue waits for the user's answer (W66): every direction in the line, or those that need the
    director."""

    ALL = "all"
    DIRECTED = "directed"


class RevisionKind(StrEnum):
    LITERAL_ANCHOR = "literal_anchor"  # the upload commits as A0 (published as an anchor-only bundle)
    SEEDED_OPENING = "seeded_opening"  # director -> opening render from the upload -> A0 = its last frame
    CONTINUATION = "continuation"  # director -> action render from the head action's tail and anchor


class Phase(StrEnum):
    """Revision lifecycle: Received -> Queued -> (Directing -> Directed) -> Rendering ->
    Packaged -> Validated -> Published. Directing/Directed are the CPU director step before
    GPU dispatch (a direct prompt, is Directed at once: no director call);
    Retired (media lifecycle) belongs to S12. Superseded, Removed and Failed are terminal. Removed is a
    waiting direction the user took out of the queue before it rendered (History: "removed by you")."""

    RECEIVED = "received"
    QUEUED = "queued"
    DIRECTING = "directing"
    DIRECTED = "directed"
    RENDERING = "rendering"
    PACKAGED = "packaged"
    VALIDATED = "validated"
    PUBLISHED = "published"
    SUPERSEDED = "superseded"
    REMOVED = "removed"
    FAILED = "failed"


TERMINAL_PHASES = frozenset({Phase.PUBLISHED, Phase.SUPERSEDED, Phase.REMOVED, Phase.FAILED})


class EpochStatus(StrEnum):
    NONE = "none"  # no starting image yet
    INITIALIZING = "initializing"  # A0 not committed yet; continuations queue
    READY = "ready"  # A0 published; continuations render
    FAILED = "failed"  # the opening could not be committed; a new upload is needed


class DirectionMode(StrEnum):
    IMAGE_GROUNDED = "image_grounded_enhancement"
    LITERAL_FALLBACK = "literal_fallback"  # the director failed; the user's literal words render
    # The user switched the director off for this submission; the typed text is the
    # LTX prompt as typed (no rewrite, no appearance description), and the director never ran.
    DIRECT = "direct"


class Lane(StrEnum):
    DIRECTOR = "director"
    GPU = "gpu"
    COMMIT = "commit"
    INLINE = "inline"


class RedoMode(StrEnum):
    """How a redo makes a new take of a segment."""

    LATEST = "latest"  # the scene's latest segment: a free new take from the same start; its anchor becomes the head
    BODY = "body"  # an earlier segment: the same start and the old take's last frames kept, so its anchor stays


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
class ReferenceView:
    """One further view of a subject filled from an actor: a cast crop, by kind, path and SHA-256."""

    kind: str  # "face" | "three_quarter" | "profile" | "full" (cast/geometry.VIEW_KINDS); an earlier build's "sheet"
    path: str
    sha256: str

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ReferenceCrop:
    """A cut of a reference picture: a managed upload of its own (``upload_<16 hex>``), and the box it was cut
    from, ``(x, y, w, h)`` in the picture's pixels."""

    ref_id: str
    path: str
    sha256: str
    width: int
    height: int
    box: tuple[int, int, int, int]

    def to_json(self) -> dict[str, Any]:
        return {"ref_id": self.ref_id, "path": self.path, "sha256": self.sha256, "width": self.width,
                "height": self.height, "box": list(self.box)}  # fmt: skip


@dataclass(frozen=True)
class ReferencePerson:
    """Who a subject's picture is for: the faces the Cast's face detector found in it, the user's pick and the
    crops the pick gives (``domain/references.py`` "Person").

    ``faces``: ``(x, y, w, h)`` per face in the picture's pixels, largest first; ``detector``: the detector's model
    id (None: none ran, ``note`` says why). ``face``: the chosen face's index (None: a drawn box, or nothing chosen
    yet). ``origin``: ``proposed`` (the only face, chosen by the app), ``user`` (picked or drawn) or ``cast`` (an
    actor's face as the Cast chose it). ``person``: the person crop (None: the whole picture is used). ``head``: the
    face widened to hold the hair, which Face only uses (None: no face is known).
    """

    faces: tuple[tuple[float, float, float, float], ...] = ()
    detector: str | None = None
    note: str | None = None
    face: int | None = None
    origin: str | None = None
    person: ReferenceCrop | None = None
    head: ReferenceCrop | None = None

    def crops(self) -> tuple[ReferenceCrop, ...]:
        return tuple(c for c in (self.person, self.head) if c is not None)

    def to_json(self) -> dict[str, Any]:
        return {"faces": [list(f) for f in self.faces], "detector": self.detector, "note": self.note,
                "face": self.face, "origin": self.origin,
                "person": None if self.person is None else self.person.to_json(),
                "head": None if self.head is None else self.head.to_json()}  # fmt: skip


@dataclass(frozen=True)
class ReferenceImage:
    """One reference slot of a scene: a user-supplied image, never a frame of the scene.

    Its slot is its 1-based position in the scene's ordered set. ``status`` is ``ok``, or why the image
    cannot be used: ``missing`` / ``altered`` (startup re-verification of its SHA-256). ``lora_id``:
    the identity LoRA bound to this subject (its LoRA slot folder name), or ``None``.
    ``actor_id`` / ``views``: the cast actor the subject was filled from and the actor's views
    (cast crops); without an actor both are empty and nothing differs from before.
    ``person``: the faces found in a subject's picture and the person picked (None: none was looked for, as before);
    ``face_only``: the subject's Face only switch (off: as before).
    """

    ref_id: str  # the managed upload id (``upload_<16 hex>``); also its media id
    role: str  # "subject" | "background"
    label: str  # the user's short label (treated like a prompt: never logged)
    path: str
    sha256: str
    width: int
    height: int
    status: str = "ok"
    lora_id: str | None = None  # the bound identity LoRA; a background is never bound
    actor_id: str | None = None  # the cast actor this subject was filled from
    views: tuple[ReferenceView, ...] = ()  # the actor's views, in VIEW_KINDS order
    person: ReferencePerson | None = None  # the faces found and the person picked
    face_only: bool = False  # describe only the face and hair

    def to_json(self) -> dict[str, Any]:
        out = asdict(self)
        if self.actor_id is None:
            del out["actor_id"]
        if not self.views:
            del out["views"]
        if self.person is None:
            del out["person"]
        else:
            out["person"] = self.person.to_json()
        if not self.face_only:
            del out["face_only"]
        return out


@dataclass(frozen=True)
class IdentityLora:
    """An identity LoRA this launch loaded and fused: what a subject can be bound to.

    ``id`` is its LoRA slot folder name, ``trigger`` the manifest's trigger as declared (``None``: none).
    Given to a cast actor, it is fused only into the renders whose cast includes that actor; L1b: given to
    no actor, into every render (``domain/lora_bindings.py``) unless it is a trained (person) LoRA (L1c: nowhere).
    """

    id: str
    trigger: str | None = None
    sha256: str | None = None
    strength: float | None = None
    # A trained (person) LoRA (``models.lora.person_lora``): never fused into every render; only into the
    # segments of the actor it is given to.
    person: bool = False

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
    appearance: str | None = None  # the scene description after this direction (None: none)
    appearance_origin: str | None = None  # "observed" (new) | "requested" (changed) | "kept" | None
    appearance_prompt_sha256: str | None = None  # the appearance request revision sent (None: none sent)
    # The reference set fingerprint the appearance was composed from (None/"": none) and
    # the SHA-256 of each reference's description by the reference image's SHA-256.
    appearance_references: str | None = None
    reference_descriptions: dict[str, str] | None = None
    # How many people that appearance describes, as the description request typed it (None: unknown).
    appearance_people: int | None = None


@dataclass(frozen=True)
class RedoSpec:
    """What a redo re-renders, resolved by the runtime from the stored scene.

    A segment's ``slot`` is the revision that first published it; its takes are that revision and every redo of it.
    ``replaces`` is the slot's active take when the redo was submitted: the redo publishes only while it still is.
    The new take starts exactly as that take did: from ``base`` (anchor k-1 as frame 0, its action's tail as the
    motion prefix; ``None``: the slot is the scene's seeded opening, which starts from the upload) with the scene
    reference frame as it was before the slot (``reference``, ``reference_note``) and the director context after
    slot k-1 (``base_context``). A body redo also keeps the old take's end: ``end_anchor`` (anchor k, kept byte for
    byte) and ``tail_path`` (the old take's published action, whose last frames it keeps).
    """

    mode: RedoMode
    slot: int
    replaces: int
    replaces_bundle_id: str
    position: int  # the segment's 1-based place in the scene (for the page)
    base: AnchorInfo | None
    base_context: SceneContext
    reference: AnchorInfo | None = None
    reference_note: str | None = None
    end_anchor: AnchorInfo | None = None
    tail_path: str | None = None
    tail_frames: int = 0  # how many of the old take's last frames a body redo keeps (recipe.REDO_TAIL_FRAMES)
    # The old take's published length (a body redo renders exactly it; 288 for a pre-D6 take); None: a
    # latest redo, whose length is chosen like a new segment's.
    frames: int | None = None

    def record(self) -> dict[str, Any]:
        """The ``redo`` part of the new take's session record (ids and hashes, no paths)."""
        out: dict[str, Any] = {
            "mode": str(self.mode), "slot": self.slot, "position": self.position, "replaces": self.replaces,
            "replaces_bundle_id": self.replaces_bundle_id,
            "start": "upload" if self.base is None else {"anchor_id": self.base.anchor_id, "sha256": self.base.sha256},
        }  # fmt: skip
        if self.end_anchor is not None:
            out["end"] = {"anchor_id": self.end_anchor.anchor_id, "sha256": self.end_anchor.sha256,
                          "kept_frames": self.tail_frames}  # fmt: skip
            if self.frames is not None:  # the segment length the take keeps
                out["end"]["segment_frames"] = self.frames
        return out


@dataclass(frozen=True)
class JobSpec:
    """One render transaction on the GPU lane (a rendered segment, or an image-only scene's A0)."""

    job_id: str
    epoch: int
    revision: int
    kind: RevisionKind
    render_mode: str | None  # "seeded_opening" | "continuation"; None for a literal A0
    prompt: str | None  # the resolved action prompt; None for a literal A0
    conditioning_path: str  # upload (seeded opening) or committed head anchor
    conditioning_sha256: str
    conditioning_anchor_id: str | None  # None for the seeded opening (the upload is no anchor)
    seed: int
    gpu_bundle_id: str
    profile: RenderProfile
    # The scene's reference frame a continuation is guided by (out of clip), or
    # None; ``reference_note`` says which reference it is, or why there is none.
    reference: AnchorInfo | None = None
    reference_note: str | None = None
    # The revision's user-supplied reference images (its effective set, slot order): their actors' identity LoRAs
    # choose the render's bundle; the images themselves are not sent to the worker (W48a removed the request's
    # ``references`` key, which the worker ignored).
    references: tuple[ReferenceImage, ...] = ()
    # A redo's new take of an existing segment (None: a new segment).
    redo: RedoSpec | None = None
    # The direction's end keyframe as the Owner approved it with the words (post-S13 W41; ``domain/keyframes.py``
    # ``request``: source, file relative to the media root, SHA-256, how it was made); None: none, renders as before.
    keyframe: dict[str, Any] | None = None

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
    # How the render was conditioned: {"mode": "motion_prefix", ...} or
    # {"mode": "first_frame", "image": "anchor"|"upload", "reason": ...}; see media/prefix.py.
    # A continuation's also holds "reference": see media/reference.py.
    conditioning: dict[str, Any] | None = None
    # The render recipe record (``scenes.recipe_json``): which reference mode ran (guide / none; an earlier build's
    # may say msr or ingredients), the length, the keyframe, the redo, a model switch.
    recipe: dict[str, Any] | None = None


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
    references: tuple[ReferenceImage, ...] = ()  # supplied with the starting image (normalized)
    keyframe: dict[str, Any] | None = None  # the opening's end keyframe (W41; a seeded opening only)
    # W66: the models the new scene starts on, when they change: accepted with the scene or refused with it.
    gpu: GpuBundleRequested | None = None
    # W66: directions queued behind the opening in the same step (its storyboard's beats), in order.
    then: tuple[InstructionSubmitted, ...] = ()


@dataclass(frozen=True)
class InstructionSubmitted:
    text: str
    at: float | None = None
    direct: bool = False  # the text is the LTX prompt as typed (no director)
    keyframe: dict[str, Any] | None = None  # the direction's end keyframe (W41; its last part's when split)
    # Split the direction into its beats first (the "Split directions into parts" setting); a direct
    # prompt is never split.
    split: bool = False


@dataclass(frozen=True)
class RedoSubmitted:
    """Make a new take of an existing segment: ``text`` is its direction (editable), ``spec`` what the
    runtime resolved from the stored scene. ``keyframe``: the replaced take's end keyframe (W41: a redo keeps it; a
    body redo's pinned end already ends on it)."""

    text: str
    spec: RedoSpec
    at: float | None = None
    direct: bool = False
    keyframe: dict[str, Any] | None = None


@dataclass(frozen=True)
class TakeSelected:
    """Make ``take`` (a published take of ``slot``) the slot's active take.

    ``replaces``: the active take the runtime saw, with its anchor's SHA-256. ``anchor`` is ``take``'s committed
    anchor where it lives now. For the scene's latest segment the head changes to it: ``base_context`` (the director
    context after the slot before) and ``reference`` / ``reference_note`` (the scene reference frame before the slot)
    rebuild what its publish committed. An earlier segment switches only between takes that end on the same anchor.
    """

    slot: int
    take: SessionRecord
    anchor: AnchorInfo
    replaces: int
    replaces_bundle_id: str
    replaces_anchor_sha256: str
    base_context: SceneContext | None = None
    reference: AnchorInfo | None = None
    reference_note: str | None = None
    at: float | None = None


@dataclass(frozen=True)
class GpuBundleRequested:
    """Render with another GPU model bundle from the next transaction on (the models were selected again: a trained
    LoRA, a strength or a pick applied).

    ``identity_loras``: the models were re-selected (a trained LoRA was added): the identity LoRAs
    subjects can be bound to from now on (None: unchanged). ``cast_bundles``: the per-cast bundles of
    each base bundle from now on (``lora_bindings.CastBundles``; None: unchanged). ``bundle_id`` is always a base
    bundle (no identity LoRA fused): each render adds its cast's LoRAs."""

    bundle_id: str
    reason: str = ""
    at: float | None = None
    identity_loras: tuple[IdentityLora, ...] | None = None
    cast_bundles: Mapping[str, Mapping[tuple[str, ...], str]] | None = None


@dataclass(frozen=True)
class ReferencesChanged:
    """The user changed the current scene's reference set: the complete new ordered set.

    ``change`` names the operation (add | label | replace | remove | reorder | lora). It applies from the next
    submitted revision, which records it as a user-supplied change.
    """

    references: tuple[ReferenceImage, ...]
    change: str
    at: float | None = None


@dataclass(frozen=True)
class QueuedDirectionRemoved:
    """The user removed a waiting direction from the queue: it never renders (History: "removed by
    you"); a part removes the direction's later parts with it. Removing the failed direction that holds the queue
    lets the queue go on (its record stays failed)."""

    revision: int
    at: float | None = None


@dataclass(frozen=True)
class QueuedDirectionEdited:
    """The user changed a waiting direction's words or end keyframe before it started (W42: a storyboard beat edited
    while it waits): a NEW revision with the new words, director setting and keyframe takes its place in line, with
    the same reference set; the old one leaves the queue (``removed``, History: "edited"). A part of a split direction
    cannot be edited (remove it instead)."""

    revision: int
    text: str
    at: float | None = None
    direct: bool = False
    keyframe: dict[str, Any] | None = None


@dataclass(frozen=True)
class QueueCleared:
    """Every waiting direction leaves the queue: ``reason`` is ``stop`` (the Stop button;
    the only one: playback never clears it). The segment being made is never interrupted. A new scene and deleting the
    scene clear the queue inside their own steps."""

    reason: str
    at: float | None = None


@dataclass(frozen=True)
class DirectionRetried:
    """The user retries a failed direction: the same words, director setting, end keyframe and reference
    set go back first in line as a NEW revision (the failed record stays as history). ``record``: the failed record;
    ``references``: the reference set it was typed with (the runtime keeps or rebuilds it). Allowed for the direction
    holding the queue, or for any failed direction of the current scene while nothing waits."""

    record: SessionRecord
    references: tuple[ReferenceImage, ...]
    at: float | None = None


@dataclass(frozen=True)
class QueueResumed:
    """A queue restored at startup goes on (nothing else changes): the runtime's lanes are up, and the user answered
    what its models asked (W66). ``directed`` False: only the directions typed as-is do; the first that needs the
    director waits, with everything behind it."""

    at: float | None = None
    directed: bool = True


@dataclass(frozen=True)
class SceneResumed:
    """W83: the user continues another scene (ADR 0032). In one step the current scene's work in progress ends as a new
    starting picture ends it (its render stops, its waiting directions are cleared, a director call is dropped when it
    answers; ``reason``: the switch's own words), the models ``gpu`` names are taken with it or both are refused, and the
    coordinator becomes ``scene``: that scene's committed state as a restart restores it (``recovery.restored_scene``,
    re-verified on disk by the runtime; never anything in flight, no waiting direction). Still one live epoch."""

    scene: RestoredScene
    reason: str
    at: float | None = None
    gpu: GpuBundleRequested | None = None


@dataclass(frozen=True)
class RenderProgress:
    """The GPU worker reported progress of the effect's render (``render``: "action")."""

    effect_id: int
    job_id: str
    render: str
    phase: str
    step: int | None = None
    steps: int | None = None
    at: float | None = None
    frames: int | None = None  # the segment's chosen length, once known (phase "length")


@dataclass(frozen=True)
class GpuWorkerObserved:
    """The GPU lane's state as the page shows it changed (switching the model early, loading the image model
    early, restarting the worker after a crash, ready). Display only: the coordinator records nothing and emits ``gpu.worker`` so the page
    re-reads the state."""

    state: str
    at: float | None = None


@dataclass(frozen=True)
class PicturesObserved:
    """W86: a scene's prepared pictures changed in its storyboard row (``scope``: ``new`` or ``scene:<epoch>``): an
    end-picture place or the next new scene's starting picture. Display only: the coordinator records nothing and emits
    ``pictures.changed``, so every open page reads its places again."""

    scope: str
    at: float | None = None


@dataclass(frozen=True)
class ActorLorasObserved:
    """The driver saw which identity LoRA each cast actor is given now (``(actor_id, lora_id)``
    pairs): a LoRA is fused only into the segments of the actor that has it; a loaded non-trained LoRA no actor has is
    fused into every render; a trained (person) LoRA no actor has, nowhere."""

    bindings: frozenset[tuple[str, str]]
    at: float | None = None


@dataclass(frozen=True)
class DirectorAdopted:
    """W17: the director started after its model was downloaded (the launch had none): its bundle id from now on."""

    director_id: str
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
class DirectionSplit:
    """The director split a direction into its ordered beats (``beats``; one beat: not split, or the
    split failed and the direction stays whole). ``record``: how (``steering/split.py`` ``SplitResult.record()``)."""

    effect_id: int
    beats: tuple[str, ...]
    record: dict[str, Any]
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
class AnchorStaged:
    """An image-only scene's opening anchor is staged (the bundle has no video)."""

    effect_id: int
    anchor_sha256: str
    elapsed_ms: float = 0.0
    at: float | None = None


@dataclass(frozen=True)
class BundlePublished:
    effect_id: int
    bundle_id: str
    kind: str  # "action" | "anchor"
    anchor_path: str  # the published anchor.png
    anchor_sha256: str
    elapsed_ms: float = 0.0
    at: float | None = None


@dataclass(frozen=True)
class JobFailed:
    effect_id: int
    stage: str  # "render" | "package" | "anchor" | "publish"
    error: str
    at: float | None = None
    # The GPU worker crashed under the job (it exited, or broke the protocol): the render was cut off, it
    # did not fail on its own; a direction is re-run once, automatically, as a fresh render.
    crashed: bool = False


# What a user can delete.
DELETE_SCENE, DELETE_SEGMENT, DELETE_ENTRY, DELETE_TAKE, DELETE_ALL = "scene", "segment", "entry", "take", "all"


@dataclass(frozen=True)
class Deletion:
    """What one user delete removes, planned from the store by the runtime.

    ``kind``: a whole scene, a segment and every later one of its scene, one history entry without published media,
    one non-active take, or every scene. ``epochs``: the scenes whose every row goes (their session rows too);
    ``revisions``: every session record that goes (for a scene, all of its records); ``slots``: the segment slots that
    go whole (every take); ``contexts``: the director-context revisions that go with them. ``assets``: the asset ids
    (``bundle:``, ``upload:``) whose media goes: their rows become ``retiring`` in the same transaction and the reclaimer
    removes the files at once, or when the lease that keeps one ends. ``bytes``: the media's size when it was planned.
    ``ends_live``: the coordinator sets it when the delete ends the live scene (the app returns to the start state).
    """

    kind: str
    epoch: int | None  # the scene it touches (None: every scene)
    epochs: tuple[int, ...] = ()
    revisions: tuple[int, ...] = ()
    slots: tuple[int, ...] = ()
    contexts: tuple[int, ...] = ()
    assets: tuple[str, ...] = ()
    description_shas: tuple[str, ...] = ()  # cached reference descriptions only these scenes' images used
    target: int | None = None  # the segment slot, or the entry / take revision
    segments: int = 0  # active segments (playable slots) that go
    takes: int = 0  # non-active takes that go
    entries: int = 0  # history entries without published media that go
    bytes: int = 0
    files: int = 0
    bundle_ids: tuple[str, ...] = ()  # the active segments' bundles that leave the scene's timeline
    ends_live: bool = False

    def counts(self) -> dict[str, Any]:
        return {"kind": self.kind, "epoch": self.epoch, "scenes": len(self.epochs), "revisions": len(self.revisions),
                "segments": self.segments, "takes": self.takes, "entries": self.entries, "files": self.files,
                "bytes": self.bytes}  # fmt: skip


@dataclass(frozen=True)
class HistoryDeleted:
    """The user deletes ``deletion``; a step without a revision.

    The live scene changes only through it: deleting the live scene ends it (no scene, the start state), and deleting
    its latest segments makes the previous segment the head again exactly as its publish left it: ``head`` is that
    take's committed anchor, ``head_record`` the take, ``base_context`` the director context committed after it and
    ``reference`` / ``reference_note`` the scene reference frame it had. For an earlier scene the same fields rewrite
    its stored head. Refused while anything of the live scene is queued or rendering, when it touches the live scene.
    """

    deletion: Deletion
    head: AnchorInfo | None = None
    head_record: SessionRecord | None = None
    base_context: SceneContext | None = None
    reference: AnchorInfo | None = None
    reference_note: str | None = None
    at: float | None = None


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
    references: tuple[ReferenceImage, ...] = ()  # described for the scene's appearance
    keyframe: dict[str, Any] | None = None  # the opening's end keyframe: the director sees it as the last frame (W41)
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
    references: tuple[ReferenceImage, ...] = ()  # the revision's user-supplied references (its Cast)
    keyframe: dict[str, Any] | None = None  # the direction's end keyframe: the director sees it as the last frame (W41)
    lane: ClassVar[Lane] = Lane.DIRECTOR


@dataclass(frozen=True)
class StartDirectionSplit:
    """Split a direction into its ordered beats (the director's text-only split request)."""

    effect_id: int
    epoch: int
    revision: int
    text: str
    lane: ClassVar[Lane] = Lane.DIRECTOR
    references: tuple[ReferenceImage, ...] = ()  # none: the split reads the words only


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
class StageAnchor:
    """Stage the opening anchor of an image-only scene (the normalized upload, as a bundle part)."""

    effect_id: int
    job: JobSpec
    anchor: AnchorInfo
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


@dataclass(frozen=True)
class StopRender:
    """Stop the render of ``job_id`` now (post-S13 W47, the Owner's decision of 2026-11-29: "I would let queued renders
    finish their work unless the task is for the current item, then interrupt it to let the replacement start"). A new
    starting picture replaced the scene whose segment this render makes. Run inline and never waits: the render ends
    early, its outcome arrives as for any render and is discarded as a superseded job's (``job.discarded``), and its
    staging goes with it. A renderer that cannot stop a render lets it run to its end (discarded the same way)."""

    effect_id: int
    job_id: str
    reason: str
    lane: ClassVar[Lane] = Lane.INLINE


Effect = (
    StartOpeningDirection
    | StartContinuationDirection
    | StartDirectionSplit
    | RenderAction
    | PackageAction
    | StageAnchor
    | PublishBundle
    | DiscardStaging
    | StopRender
)


# --- outputs -----------------------------------------------------------------------------


@dataclass(frozen=True)
class StateEvent:
    """One ordered state change (SSE payload in S07). ``seq`` is strictly increasing."""

    seq: int
    kind: str  # scene.epoch | revision.phase | revision.proposal_discarded | job.discarded |
    #            bundle.published | director.prompt | job.progress | job.stage | event.ignored
    epoch: int
    revision: int | None
    data: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        return {"seq": self.seq, "kind": self.kind, "epoch": self.epoch, "revision": self.revision, "data": self.data}


@dataclass(frozen=True)
class RevisionResult:
    bundle_id: str | None = None
    action_id: str | None = None
    next_anchor_id: str | None = None
    next_anchor_sha256: str | None = None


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
    appearance: str | None = None  # the scene description after this revision (W22: context, not in the prompt)
    appearance_origin: str | None = None  # "observed" | "requested" (written by this revision) | "kept"
    conditioning: dict[str, Any] | None = None  # how its action render was conditioned (RenderOutcome)
    # SHA-256 of every built-in prompt this revision used, by prompt id
    # (steering/prompts.py): director_system, appearance_request (when a description was requested).
    prompts: dict[str, str] | None = None
    # The revision's effective reference set (domain/references.py ``record_for``): slots with
    # role, label, SHA-256 and description fingerprint, whether the user changed it, what is unavailable;
    # also each bound slot's identity LoRA and the triggers inserted (domain/lora_bindings.py).
    references: dict[str, Any] | None = None
    # The render recipe record of its action render (RenderOutcome.recipe); None: no render, or
    # an earlier build's.
    recipe: dict[str, Any] | None = None
    # The direction's end keyframe as submitted (W41, ``scenes.keyframe_json``; ``domain/keyframes.py`` ``request``);
    # what the render did with it is ``recipe["keyframe"]``. None: none, or an earlier build's revision.
    keyframe: dict[str, Any] | None = None
    # A redo revision is a new take of an existing segment: ``slot`` is that segment's first revision
    # (None: the revision is its own slot) and ``redo`` how it was made (RedoSpec.record()).
    slot: int | None = None
    redo: dict[str, Any] | None = None
    # The direction part this revision is: {"direction": the direction's first revision, "index": k,
    # "count": n, "text": the user's words of the whole direction (n > 1), "split": how it was split (part 1)}; None:
    # a direction that was not split (splitting off, a direct prompt, a seed prompt, a redo, or an earlier build's).
    part: dict[str, Any] | None = None
    # How many people ``appearance`` describes, as the description request typed it (None: unknown, or an
    # earlier build's revision).
    appearance_people: int | None = None
    # What the direction queue did with it: {"removed": "you"} (the user removed it while it waited),
    # {"cleared": <reason>} (the queue was cleared: stop | new_scene | delete | opening_failed), {"held": true} (it
    # failed first in line and the waiting directions waited behind it); also {"interrupted": "crash" |
    # "restart", "rerun_by": n} (a GPU worker crash or an app stop cut its render off; revision n re-ran it),
    # {"rerun_of": n, "auto": cause} (an automatic re-run), {"retry_of": n} / {"retried_by": n} (a Retry); None: none of
    # these (every earlier build's revision).
    queue: dict[str, Any] | None = None

    @property
    def slot_id(self) -> int:
        """The segment slot this revision belongs to (its own revision unless it is a redo)."""
        return self.revision if self.slot is None else self.slot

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
    stage: str  # render | package | anchor | publish
    stale: bool  # superseded by a newer epoch; its result will be discarded
    # The GPU worker's latest progress of this job's current render:
    # {"render": "action", "phase": ..., "step": n|None, "steps": n|None}; None before any.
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
    reference_anchor: AnchorInfo | None = None  # the scene's reference frame
    references: tuple[ReferenceImage, ...] = ()  # the scene's current user-supplied reference set
    # The scene's active take per slot where it is not the slot's first take, and the head's slot.
    takes: tuple[tuple[int, int], ...] = ()
    head_slot: int | None = None
    # Every waiting revision behind ``pending_revision``, in queue order (a split direction's later
    # parts and the later directions; first in, first out).
    queued_revisions: tuple[int, ...] = ()
    # The failed (or interrupted) direction that holds the queue (it does not advance past it), or None;
    # and the last time this launch cleared the queue: {"count", "reason", "revisions", "seq"} or None.
    held_revision: int | None = None
    queue_cleared: dict[str, Any] | None = None
    # W66: what of the restored line waits for the user's answer (None: nothing), and the cut-off directions made again
    # first when it goes on (not in the line until then).
    queue_hold: QueueHold | None = None
    reruns: tuple[SessionRecord, ...] = ()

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
            "references": [r.to_json() for r in self.references],
            "takes": {str(slot): revision for slot, revision in self.takes},
            "head_slot": self.head_slot,
            "queued_revisions": list(self.queued_revisions),
            "held_revision": self.held_revision,
            "queue_cleared": None if self.queue_cleared is None else dict(self.queue_cleared),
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
    references: tuple[ReferenceImage, ...] = ()  # supplied with the starting image


@dataclass(frozen=True)
class QueuedDirection:
    """One waiting direction as the queue persists it (``sessions.queue_json``): its revision, the
    scene's reference set as it was when the direction was submitted (the set it renders with, whatever changed
    after it), and whether it is still to be split into parts."""

    revision: int
    references: tuple[ReferenceImage, ...] = ()
    split: bool = False


@dataclass(frozen=True)
class QueueState:
    """The scene's direction queue: the waiting directions in order (first in, first out; the one the
    director works on first; never the one rendering) and the failed direction holding them, if any."""

    epoch: int
    waiting: tuple[QueuedDirection, ...] = ()
    held: int | None = None


@dataclass(frozen=True)
class WaitingDirection:
    """A waiting direction a restart restores: its record (queued again; a direct prompt stays
    directed) and its queue entry."""

    record: SessionRecord
    entry: QueuedDirection


@dataclass(frozen=True)
class RestoredScene:
    """The persisted scene a restarted coordinator resumes (S10 recovery), or the scene the user continues (W83).

    Only fully committed state: the edited scene (W83: the stored one; before any was stored, the latest epoch), its
    committed head (anchor + bundle), the context rebuilt from SQLite and the scene's own newest records. Every restored record is terminal - recovery has marked
    interrupted work non-publishable before the coordinator sees it - except, the waiting directions
    (``waiting``, in queue order): they never reached the GPU, so they wait again (directed anew against the restored
    head); ``held_revision`` is the failed or interrupted direction that holds them.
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
    # The scene's reference frame as recovery re-verified it; None: it could not be
    # restored (its media is gone or does not verify), so continuations fall back to D5 conditioning.
    reference_anchor: AnchorInfo | None = None
    profile: RenderProfile | None = None  # the scene's render profile; None: the default
    # The scene's reference set as recovery re-verified it: an image that is missing or no
    # longer matches its SHA-256 keeps its slot with that status and is left out of every render.
    references: tuple[ReferenceImage, ...] = ()
    # The epoch's active take per slot where it is not the slot's first take, and the head's slot.
    takes: tuple[tuple[int, int], ...] = ()
    head_slot: int | None = None
    waiting: tuple[WaitingDirection, ...] = ()
    held_revision: int | None = None
    # Directions whose render the stop interrupted: each runs again first in line, as a fresh render (a
    # NEW revision; the interrupted one stays failed, as recovery marked it), when the restored queue resumes.
    reruns: tuple[WaitingDirection, ...] = ()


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
    references: tuple[int, tuple[ReferenceImage, ...]] | None = None  # (epoch, new set) when the user changed it
    # (epoch, slot, active take) per slot whose active take changed; a take published without moving the
    # head (a body redo: bundle id, epoch, revision); a new context revision committed without a head change.
    takes: tuple[tuple[int, int, int], ...] = ()
    take_published: tuple[str, int, int] | None = None
    context: SceneContext | None = None
    # What a user delete removes (applied in the same transaction, before ``commit``).
    deletion: Deletion | None = None
    # Each scene whose direction queue changed, as it is now (an earlier scene's emptied queue too).
    queue: tuple[QueueState, ...] = ()
    # (revision, reference set) of each direction created in this step: the set it renders with, kept so
    # that a Retry or a re-run after a restart uses exactly that set (``scenes.reference_set_json``).
    reference_sets: tuple[tuple[int, tuple[ReferenceImage, ...]], ...] = ()
    # W83: the scene edited from this step on, when the step changes it (a scene start, a continue, a delete that ends
    # the live scene: 0, none); saved in the step's own transaction, so that a restart resumes that scene. None: unchanged.
    edited: int | None = None
