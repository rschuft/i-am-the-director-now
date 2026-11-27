"""Runtime driver: runs the pure coordinator's effects against the real services (S06).

:class:`SceneRuntime` is the single writer around one :class:`~.coordinator.Coordinator`:
every input event is handled under one lock, in arrival order, and produces ordered
:class:`~.types.StateEvent` values (kept in a bounded log for SSE, S07) plus effects. Effects
run off the caller's thread on two lanes, each one worker thread:

* ``director`` - :class:`DirectorPort` (the resident CPU llama.cpp director);
* ``gpu`` - one render transaction step at a time: :class:`RendererPort` (the resident LTX
  worker client) and :class:`MediaPort` (FFmpeg packaging).

``commit`` effects (the atomic bundle publish) run synchronously inside the critical section,
so no event (a new upload, say) can interleave between the coordinator's last stale check and
the rename; ``inline`` housekeeping (removing a superseded or failed job's staging directory,
a few files) also runs there, before the step's state events are signalled.

Nothing here imports torch. The FastAPI app (S07) calls :meth:`SceneRuntime.submit_seed`,
:meth:`SceneRuntime.submit_instruction`, :meth:`SceneRuntime.snapshot` and
:meth:`SceneRuntime.events_after` from its worker threads, never from the event loop.

Post-S13 D-ui: the GPU worker's progress (phases and diffusion steps) is delivered to the
coordinator as :class:`~.types.RenderProgress` events (``job.progress`` on the SSE stream); a
submission carries the scene size (a new scene) and whether the director is off (a direct prompt).

Scene references (post-S13 I4): reference images come with a starting image (:meth:`SceneRuntime.submit_seed`)
or later (:meth:`SceneRuntime.add_reference` and the other reference operations). Each is normalized into
the managed uploads (no metadata, long side at most 2048, never cropped) before the coordinator sees the
change; the current set is held for the scene's life, its director descriptions are cached in SQLite, and
a render request carries the revision's set in its optional ``references`` key (verified by SHA-256 first;
not attached to the render). Nothing here logs a label.

Identity hold (post-S13 I5): a server-side preference (``preferences`` key ``identity_hold``, default
``references.IDENTITY_HOLD_DEFAULT``). The reference adapter's LoRA is fused only into the identity-hold GPU
bundle (I5b): the runtime knows both bundle ids (``hold_bundles``), switching the preference asks the
coordinator for the other bundle (applied between transactions) and the GPU client starts a worker for it
before the next render, so a change applies from the next segment and the plain bundle is exactly the one
without the adapter. When it is on and the launch loaded a usable MSR reference adapter, the request names the adapter
(``reference_adapter``), carries the references in MSR slot order (the user's usable set, else the starting
image as reference 1), its prompt gets the slot convention (``references.reference_prompt``) and a
continuation carries no scene reference guide. Every render's choice is recorded in its recipe record
(``RenderOutcome.recipe`` -> ``scenes.recipe_json``).

Identity hold mechanisms (post-S13 I7): identity hold conditions renders through ONE of two mechanisms, each fused
only into its own GPU bundle: ``ingredients`` (Lightricks' IC-LoRA Ingredients, a ``reference-sheet`` LoRA: the
revision's references, or the starting image, composed into one reference sheet, ``media/reference_sheet.py``,
named in the request's ``reference_sheet`` key, with the card's two-part prompt; the motion prefix and the scene
reference guide stay) and ``msr`` (I5's Licon MSR adapter, as above). The Owner chooses which when both are
installed (``preferences`` key ``identity_hold_mechanism``); Ingredients is preferred when it is present.

Identity LoRA bindings (post-S13 I6): ``identity_loras`` are the identity LoRAs the launch loaded;
:meth:`SceneRuntime.bind_reference_lora` binds one to a subject reference from the next revision. The
coordinator inserts the bound triggers into director prompts (``domain/lora_bindings.py``); the worker request has no
new key, and without a binding it is exactly what it was.

Cast LoRAs per segment (post-S13 L1, the Owner's decision R1 "a LoRA enters a scene only with its cast actor" and his
agreement that "the video model and lora being segment based"): an identity LoRA given to a cast actor is fused only
into the renders whose revision's reference set holds that actor (``lora_bindings.cast_lora_ids``); post-S13 L1b a
loaded one given to no actor is fused into every render, as before L1, except a trained (person) LoRA, which only its
actor's segments fuse (L1c; the actors' LoRAs are observed from the cast at each step, ``ActorLorasObserved``, so giving
a LoRA to an actor or taking it away applies from the next render). Every model selection derives, for each base bundle
(the plain one and each identity-hold one, selected without identity LoRAs), the bundle of every set of loaded identity
LoRAs (``cast_bundles``, ``resolver.with_cast``, the worker variants naming the set in ``IATDN_GPU_WORKER_CAST_LORAS``);
the coordinator names it in each job. The scene's MODEL (its base bundle, I8) still never changes inside a scene; an
actor added to or removed from a running scene changes the LoRAs from its next revision on: before that render the GPU
lane reports ``switching_model`` and switches the worker (one reload), exactly like a scene-start switch. The reason
this is safe: like MSR's per-segment switch (I5b) a transaction renders, validates and publishes with one bundle, the
switch runs between transactions (the client's job lock; never two workers), and a continuation is conditioned on
published media (the anchor and the motion prefix), never on worker state.

Hold opening look (post-S13 T1): a server-side preference (``preferences`` key ``tone_hold``, default
``tone_hold.DEFAULT``, :meth:`SceneRuntime.set_tone_hold`). Every render's tone plan (``domain/tone_hold.py``:
the scene's anchor look, from the upload or the latest requested lighting change, tracked whether the switch is
on or off) is recorded under ``recipe_json["tone_hold"]``; with the switch on, the request carries the anchor
look in its optional ``tone_hold`` key and the worker's report is recorded as ``applied``. A direction the director
marks ``lighting_requested`` is not held and re-anchors the look. Off: the request is exactly what it was.

The cast (post-S13 L1a): ``cast`` is the launch's :class:`~..cast.library.CastLibrary` (actors, photos, boxes,
crops, captions drafted by the director in the background). :meth:`SceneRuntime.add_actor_reference` (and
``submit_seed(actors=...)``) fills a subject slot from an actor: its primary crop normalized into the managed uploads,
the actor's name as the label, its crops as the slot's views (the reference sheet's panels, verified by SHA-256 at
each render; a view whose crop changed or is gone is left out) and its LoRA bound through the I6 binding when this
launch loaded it. Without actors nothing differs from before.

End-frame hold (post-S13 H1, ``domain/end_hold.py``): a per-scene "Hold" switch (``sessions.hold``, off by default,
experimental; :meth:`SceneRuntime.set_scene_hold`) and a per-direction toggle (``submit_instruction(hold=...)``,
defaulting to the switch). Inside a held direction's GPU turn, before its render, the runtime finds the scene's hold
reference (the starting image, re-based to the committed anchor of any segment that rendered unheld), asks the CPU
director for the end state (``end_state``), has :attr:`SceneRuntime.stills` (``imagegen/still.py``: FLUX.2 [klein]
beside the idle LTX worker, memory-checked) edit the reference into it, stores the still under ``<media>\\holds``
(``media/hold_stills.py``) and names it in the request's last conditioning item. Any missing piece releases the hold:
the render is exactly an unheld one and the reason is recorded under ``recipe_json["hold"]``. klein is released when
the scene ends, the switch goes off, rendering is paused for a sheet or a training, and at close.

The scene's GPU bundle (post-S13 I8, ``domain/scene_model.py``): chosen when a scene starts (:meth:`SceneRuntime
.submit_seed`) and never changed inside it. A scene that uses Ingredients (identity hold on with that mechanism) renders
on the official LTX transformer's bundle (``hold_bundles["ingredients"]``, ``resolver.select_ingredients_bundle``);
every other scene on the default bundle exactly as before (the launch's bundle, or MSR's identity-hold bundle). When
the official transformer is missing or does not verify (``official_check``), the scene starts on the default bundle
with Ingredients released and the reason recorded (``sessions.model_json``) and shown. Before the first render on
another bundle the GPU lane releases the image-edit model and switches the worker (``switch_to``: stop, then start on
the scene's bundle; never two LTX workers), reporting the ``switching_model`` progress phase.

Segment length and parts (post-S13 D6): inside a render's GPU turn, before the request is built, the runtime asks the
worker for the duration head's prediction for the exact prompt it will render (``predict_length``; the render then
reuses the prompt's encoding) and snaps it to a recipe length (``recipe.snap_length``); without a head, or when the
prediction fails, the segment renders ``recipe.LENGTH_FALLBACK_FRAMES`` and ``recipe_json["length"]`` says why. A body
redo keeps its take's length. ``fixed_length`` (tests and harnesses) renders every new segment at one length. A
server-side preference (``preferences`` key ``split_directions``, default :data:`SPLIT_DEFAULT`,
:meth:`SceneRuntime.set_split_directions`) makes each director-on direction a split request first
(``Director.split_direction``); the coordinator makes the beats parts (see ``domain/coordinator.py``).

Scene memory (S10) is SQLite (:class:`~..persistence.store.SqliteSceneStore`): every step's
changes are saved in one transaction inside the same critical section, so a publish (the
rename) is followed by its commit before any other event is handled. On construction,
:func:`~..persistence.recovery.recover` restores the last fully committed head and context
and marks interrupted work non-publishable before the lanes start.
"""

from __future__ import annotations

import dataclasses
import hashlib
import logging
import os
import queue
import re
import shutil
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import i_am_the_director_now.domain.end_hold as end_hold
import i_am_the_director_now.domain.lora_bindings as bindings
import i_am_the_director_now.domain.references as refs
import i_am_the_director_now.domain.scene_model as scene_models
import i_am_the_director_now.domain.tone_hold as tones
from i_am_the_director_now.domain.coordinator import (
    Coordinator,
    CoordinatorConfig,
    SubmissionRejected,
    reference_basis,
)
from i_am_the_director_now.domain.types import (
    DELETE_ALL,
    DELETE_ENTRY,
    DELETE_SCENE,
    DELETE_SEGMENT,
    DELETE_TAKE,
    TERMINAL_PHASES,
    ActionPackaged,
    ActionRendered,
    ActorLorasObserved,
    AnchorInfo,
    AnchorStaged,
    BundlePublished,
    Deletion,
    EpochStatus,
    HistoryDeleted,
    Phase,
    DirectionRetried,
    QueueCleared,
    QueuedDirectionRemoved,
    QueueResumed,
    RedoMode,
    RedoSpec,
    RedoSubmitted,
    RevisionKind,
    TakeSelected,
    DirectionFailed,
    DirectionMode,
    DirectionResolved,
    DirectionSplit,
    DirectorPromptObserved,
    DiscardStaging,
    Effect,
    GpuBundleRequested,
    GpuWorkerObserved,
    IdentityLora,
    InstructionSubmitted,
    JobFailed,
    Lane,
    PackageAction,
    Proposal,
    PublishBundle,
    ReferenceImage,
    ReferencesChanged,
    ReferenceView,
    RenderAction,
    RenderOutcome,
    RenderProfile,
    RenderProgress,
    SceneSnapshot,
    SeedSubmitted,
    SessionRecord,
    StageAnchor,
    StartContinuationDirection,
    StartDirectionSplit,
    StartOpeningDirection,
    StateEvent,
    Step,
)
from i_am_the_director_now.inference import recipe
from i_am_the_director_now.inference.client import WorkerCrashed
from i_am_the_director_now.media import reference_sheet as sheets
from i_am_the_director_now.inference.protocol import (
    Complete,
    LengthRequest,
    PinnedTail,
    Progress,
    ReferenceAdapterRef,
    ReferenceSheetRef,
    ReferenceInput,
    RenderRequest,
    ToneHold,
)
from i_am_the_director_now.media import tone
from i_am_the_director_now.media.anchors import AnchorError
from i_am_the_director_now.media.gc import CEILING_BYTES, Holds, MediaReclaimer, tree_bytes
from i_am_the_director_now.media.hold_stills import HoldStills
from i_am_the_director_now.media.leases import Lease, LeaseBook, asset_for_media, from_iso_utc, iso_utc
from i_am_the_director_now.media.prefix import PrefixChoice, first_frame
from i_am_the_director_now.media.stream import REMUX_DIR
from i_am_the_director_now.models.reference_adapter import UNAVAILABLE_NO_ADAPTER
from i_am_the_director_now.models.reference_sheet import UNAVAILABLE_NO_SHEET_LORA
from i_am_the_director_now.media.reference import choose_reference, no_reference
from i_am_the_director_now.persistence.recovery import RecoveryReport, ids_after_existing_media, recover
from i_am_the_director_now.persistence.store import USER_DELETED_NOTE, MediaRoots, SessionRow, SqliteSceneStore
from i_am_the_director_now.steering.director import AnchorRef, DescriptionKey, DirectorReference, DirectorResult
from i_am_the_director_now.steering.scene_context import APPEARANCE_REQUESTED, SceneContext
from i_am_the_director_now.steering.split import MAX_DIRECTION_PARTS, SplitResult

__all__ = [
    "DirectorPort",
    "FFmpegMedia",
    "MediaPort",
    "RendererPort",
    "SceneRuntime",
    "ServiceDirector",
    "SqliteSceneStore",
    "SubmissionRejected",
    "ids_after_existing_media",
    "proposal_from",
    "start_scene_runtime",
    "warm_gpu_worker",
]

DEFAULT_RENDER_TIMEOUT_S = 1800.0
# Post-S13 D6: split director-on directions into parts when the Owner turns it on. OFF by default, by D6's predeclared
# rule (dev/length_d6/RESULTS.md): on the target PC the director split both multi-beat directions into their beats, but
# it also split one single long action in two ("... leading it by its rope" / "the yak plods after her step by step").
# Off, every direction is one segment whose length still follows its action.
SPLIT_PREFERENCE_KEY = "split_directions"
# Post-S13 P2: render steps the runtime itself reports as progress phases (the worker reports its own), so the header
# names what runs between a render's start and the worker's first phase.
PROMPT_PHASE = "encoding_prompt"  # the length prediction: the worker encodes the prompt, then the duration head
END_STATE_PHASE = "end_state"  # the end-frame hold: the director writes the end state (CPU)
END_STILL_PHASE = "end_still"  # ... and the image model makes the end still
SPLIT_DEFAULT = False
EVENT_LOG_LIMIT = 2048
# The reclaimer also runs on this timer: browser leases expire and deferred (open-handle)
# removals are retried even when no publish happens. Each run scans a bounded tree (ms).
GC_INTERVAL_S = 60.0
# A normalized upload is ``<uploads_root>/<upload id>.png``; the id is also its media id (S07).
UPLOAD_ID_RE = re.compile(r"^upload_[0-9a-f]{16}$")
_STOP = object()


# --- ports -------------------------------------------------------------------------------


class DirectorPort(Protocol):
    bundle_id: str

    def current_prompt_sha(self) -> str: ...

    def resolve_opening(self, image: Path, seed_prompt: str, prompt_sha: str) -> DirectorResult: ...

    def resolve_direction(
        self, anchor: AnchorRef, instruction: str, context: SceneContext, prompt_sha: str
    ) -> DirectorResult: ...


class RendererPort(Protocol):
    def render(
        self, request: RenderRequest, *, timeout_s: float, on_progress: Callable[[Progress], None] | None = None
    ) -> Complete: ...


@dataclass(frozen=True)
class NormalizedUpload:
    path: Path
    sha256: str
    width: int = 0
    height: int = 0


@dataclass(frozen=True)
class ReferenceUpload:
    """A reference image as submitted (post-S13 I4): the received file, its label and role."""

    source: Path
    label: str
    role: str


@dataclass(frozen=True)
class StagedAnchor:
    path: Path
    sha256: str


@dataclass(frozen=True)
class Published:
    path: Path
    kind: str
    anchor_path: Path
    anchor_sha256: str
    conditioning_sha256: str | None = None  # the action's frame-0 image (None without an action)


class MediaPort(Protocol):
    uploads_root: Path
    staging_root: Path
    published_root: Path

    def normalize_upload(self, source: Path, dest: Path, *, width: int, height: int) -> NormalizedUpload:
        """Cut the starting image to ``width x height``; post-S13 U4 also takes ``framing=`` (``media/framing.py``),
        passed only when the cut is not the centred one."""
        ...

    def normalize_reference(self, source: Path, dest: Path) -> NormalizedUpload:
        """Store a reference image (post-S13 I4): no metadata, long side at most 2048, never cropped."""
        ...

    def package(self, request: RenderRequest, result: Complete, direction: DirectorResult | None) -> StagedAnchor: ...

    def stage_anchor(self, job_id: str, anchor: Path, *, width: int, height: int) -> StagedAnchor:
        """Stage an image-only scene's opening anchor (the normalized upload) as its bundle."""
        ...

    def motion_prefix(self, anchor: Path, anchor_sha256: str) -> PrefixChoice:
        """The previous action's tail before this anchor, or why the anchor alone is used."""
        ...

    def publish(self, staging_dir: Path, bundle_id: str) -> Published: ...

    def inspect_published(self, bundle_id: str) -> Published | None:
        """The published bundle if it verifies completely, else ``None`` (startup recovery)."""
        ...

    def discard(self, staging_dir: Path) -> None: ...

    def redo_tail_problem(self, action: Path) -> str | None:
        """Post-S13 R1: why a take's last frames cannot be kept bit for bit (None: they can). Optional: a media
        port without it accepts every take of this build."""
        ...


# --- real adapters -----------------------------------------------------------------------


class ServiceDirector:
    """:class:`DirectorPort` over the resident :class:`~...steering.director.DirectorService`."""

    def __init__(self, service: Any) -> None:
        self.service = service
        self.bundle_id = service.director.bundle_id

    def current_prompt_sha(self) -> str:
        return self.service.prompts.current().sha256

    def status(self) -> Any:
        """The resident director's :class:`~...steering.director.DirectorStatus` (diagnostics)."""
        return self.service.status()

    def resolve_opening(self, image: Path, seed_prompt: str, prompt_sha: str, **references: Any) -> DirectorResult:
        return self.service.director.resolve_opening(image, seed_prompt, prompt_sha, **references)

    def resolve_direction(
        self, anchor: AnchorRef, instruction: str, context: SceneContext, prompt_sha: str, **references: Any
    ) -> DirectorResult:
        return self.service.director.resolve_direction(anchor, instruction, context, prompt_sha, **references)

    def split_direction(self, text: str) -> SplitResult:
        """A direction's ordered beats (post-S13 D6), by the resident director."""
        return self.service.director.split_direction(text)

    def end_state(self, image: Path, action: str, family: str | None = None) -> Any:
        """The end state of ``action`` from ``image`` (post-S13 H1: the end-frame hold), by the resident director;
        ``family``: the image-edit model family that edits the still (its prompting guide, post-S13 PE)."""
        return self.service.director.end_state(image, action, family=family)

    def caption_image(self, image: Path, previous: str | None = None, *, note: str | None = None) -> Any:
        """A cast crop's training caption (post-S13 L1a), drafted by the resident director; ``note`` (post-S13 C2e):
        what the image is when a training job describes the image it trains."""
        return self.service.director.caption_image(image, previous, note=note)

    def caption_key(self) -> tuple[str, str]:
        """``(director id, caption request SHA-256)``: with the crop's SHA-256, a caption draft's cache key."""
        from i_am_the_director_now.steering.director import caption_request_sha256

        return self.service.director.bundle_id, caption_request_sha256()


class FFmpegMedia:
    """:class:`MediaPort` over the S04 media modules, rooted at one media directory."""

    def __init__(self, tools: Any, media_root: Path, *, timeout_s: float | None = None) -> None:
        from i_am_the_director_now.media.ffmpeg import DEFAULT_TIMEOUT_S

        self.tools = tools
        self.uploads_root = Path(media_root) / "uploads"
        self.staging_root = Path(media_root) / "staging"
        self.published_root = Path(media_root) / "published"
        for root in (self.uploads_root, self.staging_root, self.published_root):
            root.mkdir(parents=True, exist_ok=True)
        shutil.rmtree(Path(media_root) / REMUX_DIR, ignore_errors=True)  # what a stopped app left half-written
        self.timeout_s = DEFAULT_TIMEOUT_S if timeout_s is None else timeout_s
        # Post-S13 U5: bundle id -> the model picks and fallback notes a render on it records (None: nothing).
        self.model_notes: Callable[[str], dict[str, Any] | None] | None = None

    def normalize_upload(self, source: Path, dest: Path, *, width: int, height: int,
                         framing: Any = None) -> NormalizedUpload:  # fmt: skip
        from i_am_the_director_now.media.anchors import normalize_upload

        image = normalize_upload(source, dest, width=width, height=height, framing=framing)
        return NormalizedUpload(image.path, image.sha256)

    def normalize_reference(self, source: Path, dest: Path) -> NormalizedUpload:
        from i_am_the_director_now.media.anchors import normalize_reference

        image = normalize_reference(source, dest)
        return NormalizedUpload(image.path, image.sha256, image.width, image.height)

    def package(self, request: RenderRequest, result: Complete, direction: DirectorResult | None) -> StagedAnchor:
        from i_am_the_director_now.media.package import package_action

        models = self.model_notes(request.model_bundle_id) if self.model_notes is not None else None
        packed = package_action(self.tools, staging_root=self.staging_root, request=request, result=result,
                                direction=direction, timeout_s=self.timeout_s, models=models)  # fmt: skip
        return StagedAnchor(packed.anchor.path, packed.anchor.sha256)

    def stage_anchor(self, job_id: str, anchor: Path, *, width: int, height: int) -> StagedAnchor:
        from i_am_the_director_now.media.package import stage_opening_anchor

        image = stage_opening_anchor(self.staging_root, job_id, anchor, width=width, height=height)
        return StagedAnchor(image.path, image.sha256)

    def motion_prefix(self, anchor: Path, anchor_sha256: str) -> PrefixChoice:
        from i_am_the_director_now.media.prefix import choose_motion_prefix

        return choose_motion_prefix(anchor, anchor_sha256)

    def publish(self, staging_dir: Path, bundle_id: str) -> Published:
        from i_am_the_director_now.media.bundle import publish_bundle

        done = publish_bundle(staging_dir, self.published_root, bundle_id)
        anchor = done.manifest["anchor"]
        return Published(done.path, done.manifest["kind"], done.path / anchor["file"], anchor["sha256"])

    def inspect_published(self, bundle_id: str) -> Published | None:
        from i_am_the_director_now.media.bundle import inspect_published_bundle

        found = inspect_published_bundle(self.published_root, bundle_id)
        if found is None:
            return None
        return Published(found.path, found.kind, found.path / found.anchor_file, found.anchor_sha256,
                         found.conditioning_sha256)  # fmt: skip

    def discard(self, staging_dir: Path) -> None:
        if Path(staging_dir).resolve().is_relative_to(self.staging_root.resolve()):
            shutil.rmtree(staging_dir, ignore_errors=True)

    def redo_tail_problem(self, action: Path, frames: int = recipe.SEGMENT_FRAMES) -> str | None:
        """Post-S13 R1: why a published take's last frames cannot be kept by a body redo (None: they can);
        ``frames``: the take's length (post-S13 D6)."""
        from i_am_the_director_now.media.redo import tail_keyframe_problem

        return tail_keyframe_problem(self.tools, action, self.staging_root, frames=frames)


MAX_JOB_ERROR_CHARS = 4000


def take_frames(record: SessionRecord) -> int:
    """A published take's length (post-S13 D6: its record's ``render_profile.frames``; a take made before D6 has the
    fixed 288)."""
    frames = record.render_profile.frames
    return frames if frames in recipe.SEGMENT_LENGTHS else recipe.SEGMENT_FRAMES


def clip_error(text: str, limit: int = MAX_JOB_ERROR_CHARS) -> str:
    """Bound a failure text, keeping its first line (the summary) and its END (a crash report's
    exception line comes last), never just the head."""
    if len(text) <= limit:
        return text
    head = text.split("\n", 1)[0][: limit // 4]
    marker = "\n[...]\n"
    return head + marker + text[-(limit - len(head) - len(marker)) :]


def proposal_from(result: DirectorResult) -> Proposal:
    src = result.source
    return Proposal(
        mode=result.mode,
        original_text=result.original_text,
        prompt=result.prompt,
        enhanced=result.enhanced,
        failure_reason=result.failure_reason,
        image_sha256=src.image_sha256,
        anchor_id=src.anchor_id,
        epoch=src.epoch,
        context_revision=src.context_revision,
        prompt_sha256=src.system_prompt_sha256,
        director_id=src.director_bundle_id,
        director_ms=result.timings.total_ms,
        appearance=result.appearance,
        appearance_origin=result.appearance_origin,
        appearance_prompt_sha256=result.appearance_prompt_sha256,
        appearance_references=getattr(result, "appearance_references", None),
        reference_descriptions=getattr(result, "reference_descriptions", None),
        appearance_people=getattr(result, "appearance_people", None),
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _with_verified_views(image: ReferenceImage) -> ReferenceImage:
    """``image`` keeping only the views whose crop still matches its SHA-256 (post-S13 L1a); fewer than two: none.

    Post-S13 L1c: an actor's accepted reference card (view kind ``sheet``) is one view on its own: kept when its file
    still matches."""
    if not image.views:
        return image
    kept: list[ReferenceView] = []
    for view in image.views:
        try:
            if _sha256_file(Path(view.path)) == view.sha256:
                kept.append(view)
        except OSError:
            continue
    if any(v.kind == sheets.CARD for v in kept):
        return dataclasses.replace(image, views=tuple(v for v in kept if v.kind == sheets.CARD))
    if any(v.kind == sheets.CARD for v in image.views):
        return dataclasses.replace(image, views=())
    return dataclasses.replace(image, views=tuple(kept) if len(kept) >= 2 else ())


class StoreDescriptionCache:
    """The director's reference descriptions, cached in SQLite (post-S13 I4); writes go through the runtime."""

    def __init__(self, runtime: SceneRuntime) -> None:
        self._runtime = runtime

    def get(self, key: DescriptionKey) -> str | None:
        if self._runtime.closed:
            return None
        return self._runtime.store.reference_description(key.sha256, key.role, key.request_sha256, key.director_id)

    def put(self, key: DescriptionKey, text: str) -> None:
        with self._runtime._lock:
            if not self._runtime.closed:
                self._runtime.store.save_reference_description(key.sha256, key.role, key.request_sha256,
                                                               key.director_id, text)  # fmt: skip


def director_references(references: Sequence[ReferenceImage]) -> tuple[DirectorReference, ...]:
    return tuple(DirectorReference(slot, r.role, r.label, Path(r.path), r.sha256) for slot, r in enumerate(references, 1))


# --- runtime -----------------------------------------------------------------------------


class _Lane:
    """One worker thread executing one lane's effects in order."""

    def __init__(
        self,
        name: str,
        run: Callable[[Effect], None],
        on_fault: Callable[[str], None],
        on_done: Callable[[Effect], None] = lambda _: None,
    ) -> None:
        self._queue: queue.Queue[Any] = queue.Queue()
        self._run = run
        self._on_fault = on_fault
        self._on_done = on_done
        self.thread = threading.Thread(target=self._loop, name=f"scene-{name}", daemon=True)
        self.thread.start()

    def put(self, effect: Effect) -> None:
        self._queue.put(effect)

    def pending(self) -> bool:
        """True while an item waits (not the one running)."""
        return not self._queue.empty()

    def stop(self) -> None:
        self._queue.put(_STOP)

    def _loop(self) -> None:
        while True:
            item = self._queue.get()
            if item is _STOP:
                return
            try:
                self._run(item)
            except Exception as exc:  # noqa: BLE001 - a driver defect; surfaced, the lane keeps serving
                self._on_fault(f"{self.thread.name}: {type(exc).__name__}: {exc}"[:1000])
            finally:
                self._on_done(item)  # the effect no longer uses its inputs (server holds)


@dataclass
class _JobState:
    request: RenderRequest | None = None
    complete: Complete | None = None


class _RestartGpu:
    """Post-S13 W3: a GPU-lane item that starts the GPU worker again right after a crash (it warms itself after ready),
    ahead of the re-run's render."""


class _PrepareGpu:
    """Post-S13 W1: a GPU-lane item that does the outstanding early work (:meth:`SceneRuntime._run_prepare`)."""


# Post-S13 W1: what the page shows while the GPU lane works ahead (``gpu.indicator``), and its words.
GPU_WARMING, GPU_SWITCHING, GPU_LOADING_IMAGE = "warming_up", "switching", "loading_image_model"
GPU_RESTARTING = "restarting"  # post-S13 W3: the worker crashed; it is started again at once
GPU_HANDOFF_WAIT_S = 120.0  # post-S13 C2a: a bound on early GPU work in flight at a hand-off (a switch, a klein load)
GPU_LABELS = {
    GPU_WARMING: "Warming up the video model…",
    GPU_SWITCHING: "Switching the video model for the next scene…",
    GPU_LOADING_IMAGE: "Loading the image model to preserve styling…",
    GPU_RESTARTING: "Restarting the video worker…",
}


class SceneRuntime:
    def __init__(
        self,
        *,
        director: DirectorPort,
        renderer: RendererPort,
        media: MediaPort,
        gpu_bundle_id: str,
        store: SqliteSceneStore | None = None,
        profile: RenderProfile | None = None,
        render_timeout_s: float = DEFAULT_RENDER_TIMEOUT_S,
        clock: Callable[[], float] = time.perf_counter,  # monotonic, sub-ms (time.monotonic ticks ~16 ms on Windows)
        owned: Sequence[Callable[[], None]] = (),
        media_ceiling_bytes: int = CEILING_BYTES,
        wall_clock: Callable[[], float] = time.time,  # lease deadlines (durable across restarts)
        gc_interval_s: float | None = GC_INTERVAL_S,
        prompts: Any = None,
        reference_adapter: Any = None,
        reference_adapter_note: str | None = None,
        hold_bundles: Mapping[Any, str] | None = None,
        identity_loras: Sequence[IdentityLora] = (),
        reference_sheet: Any = None,
        reference_sheet_note: str | None = None,
        cast: Any = None,
        reselect: Callable[[], GpuSelection] | None = None,
        stills: Any = None,
        official_check: Callable[[str], str | None] | None = None,
        official_note: str | None = None,
        fixed_length: int | None = None,
        cast_bundles: Mapping[str, Mapping[tuple[str, ...], str]] | None = None,
    ) -> None:
        self.director = director
        # Post-S13 D6: every new segment at this published length (tests and harnesses; None: the duration head).
        self.fixed_length = None if fixed_length is None else recipe.check_segment_frames(fixed_length)
        # Post-S13 H1: the end-still maker (imagegen.still.KleinStills, or a test fake); None: holds always release.
        self.stills = stills
        self.renderer = renderer
        self.media = media
        self.prompts = prompts  # the editable prompts (steering.prompts.PromptCatalog), for Settings
        # The runtime owns its store (closed with it); without one, a private in-memory database.
        self.store = store if store is not None else SqliteSceneStore.in_memory(
            MediaRoots.of(media, None if cast is None else cast.root))  # fmt: skip
        # Post-S13 L1a: the cast (cast.library.CastLibrary built on this store, closed with the runtime) or None.
        self.cast = cast
        # Post-S13 L1b: actor LoRA training (training.jobs.TrainingRunner, set by start_scene_runtime) and what it
        # needs: the models re-selected after a LoRA was trained, and new renders refused while it trains.
        self.training: Any = None
        # Post-S13 L1c: the actors' reference sheets (imagegen.jobs.SheetRunner, set by start_scene_runtime); it pauses
        # rendering like a training does, and the two never run together.
        self.sheets: Any = None
        # Post-S13 S1: the starting image's Fit and Generate jobs (imagegen.start_jobs.StartImageRunner, set by
        # start_scene_runtime); the third GPU job of that kind: it pauses rendering and excludes the other two.
        self.start_images: Any = None
        self._reselect = reselect
        # Post-S13 U5: the plain GPU bundle now adopted (the launch's, or a later selection's: a pick applied at a scene
        # start, a LoRA trained) and what Settings > Models in use reads (domain.models_in_use.ModelsContext, set by
        # start_scene_runtime; None in test rigs).
        self._plain_bundle = gpu_bundle_id
        self.models_context: Any = None
        self._renders_paused: str | None = None
        self.render_timeout_s = render_timeout_s
        self._clock = clock
        self._owned = list(owned)
        self._lock = threading.RLock()
        self._changed = threading.Condition(self._lock)
        self._log: deque[StateEvent] = deque(maxlen=EVENT_LOG_LIMIT)
        self._prompt_sha = director.current_prompt_sha()
        profile = profile or RenderProfile(*recipe.ACTION_PROFILE)  # the default scene size
        # Post-S13 I5/I5b: the launch's usable MSR reference adapter (models.reference_adapter.ReferenceAdapterInfo)
        # or None with the plain reason, the identity-hold preference, and the GPU bundle per hold state.
        self.reference_adapter = reference_adapter
        self.reference_adapter_note = reference_adapter_note or (
            f"Reference adapter {reference_adapter.id} (Licon MSR) is loaded." if reference_adapter is not None
            else UNAVAILABLE_NO_ADAPTER
        )  # fmt: skip
        # Post-S13 I7: the launch's usable reference-sheet IC-LoRA (models.reference_sheet.ReferenceSheetInfo) or None
        # with the plain reason: identity hold's Ingredients mechanism.
        self.reference_sheet = reference_sheet
        self.reference_sheet_note = reference_sheet_note or (
            f"Reference-sheet IC-LoRA {reference_sheet.id} (Ingredients) is loaded." if reference_sheet is not None
            else UNAVAILABLE_NO_SHEET_LORA
        )  # fmt: skip
        self._sheets = sheets.SheetCache.for_media(media)
        stored_preferences = self.store.load_preferences()
        stored = stored_preferences.get(refs.IDENTITY_HOLD_KEY)
        self._identity_hold = stored if isinstance(stored, bool) else refs.IDENTITY_HOLD_DEFAULT
        stored = stored_preferences.get(refs.IDENTITY_HOLD_MECHANISM_KEY)
        self._hold_mechanism = stored if stored in refs.HOLD_MECHANISMS else None
        stored = stored_preferences.get(tones.PREFERENCE_KEY)  # post-S13 T1: hold opening look
        self._tone_hold = stored if isinstance(stored, bool) else tones.DEFAULT
        stored = stored_preferences.get(SPLIT_PREFERENCE_KEY)  # post-S13 D6: split directions into parts
        self._split = stored if isinstance(stored, bool) else SPLIT_DEFAULT
        # The GPU bundle per identity-hold state: False = off (the launch bundle), "msr" / "ingredients" = that
        # mechanism's bundle (True is accepted for "msr", the I5b form).
        self.hold_bundles = None if hold_bundles is None else {
            (refs.MECHANISM_MSR if k is True else k): v for k, v in hold_bundles.items()}
        # Post-S13 I6: the identity LoRAs this launch loaded, what subjects can be bound to.
        self.identity_loras = tuple(identity_loras)
        # Post-S13 L1: each base bundle's per-cast bundles (lora_bindings.CastBundles): a render fuses only the identity
        # LoRAs of its cast actors. None: every render on the scene's base bundle (test rigs without per-cast bundles).
        self.cast_bundles = None if cast_bundles is None else {b: dict(m) for b, m in cast_bundles.items()}
        # Post-S13 L1b: the identity LoRAs the cast's actors are given (the rest are fused into every render).
        self._actor_loras: frozenset[tuple[str, str]] = frozenset()
        self._actor_loras = self._actor_loras_now()
        # Post-S13 I8: why the official-transformer (Ingredients) bundle could not be selected at launch (None: it was,
        # or no reference-sheet LoRA is offered), the scene-start check that it still verifies (``official_check(
        # bundle_id)``: None, or why not), and the current scene's bundle choice (restored with the scene).
        self.official_note = official_note
        self._official_check = official_check
        self._scene_model: scene_models.SceneModel | None = self._restored_scene_model()
        if self.hold_bundles is not None:
            keys = set(self.hold_bundles)
            if False not in keys or not keys <= {False, *refs.HOLD_MECHANISMS} \
                    or gpu_bundle_id != self.hold_bundles[False]:
                raise ValueError("hold_bundles names the plain bundle (False, the launch bundle) and each mechanism's "
                                 "hold bundle (True or 'msr', 'ingredients')")
            gpu_bundle_id = self._scene_target()
            select = getattr(renderer, "select", None)
            if select is not None:
                select(gpu_bundle_id)  # the warm-up starts the worker the preference needs
        recovery = recover(self.store, media)  # before any lane runs: the only writer
        self.recovery: RecoveryReport = recovery.report
        self._coordinator = Coordinator(
            CoordinatorConfig(gpu_bundle_id=gpu_bundle_id, director_id=director.bundle_id,
                              prompt_sha256=self._prompt_sha, profile=profile, first_epoch=recovery.first_epoch,
                              first_revision=recovery.first_revision,
                              first_context_revision=recovery.first_context_revision, sizes=recipe.SIZES,
                              identity_loras=self.identity_loras, segment_lengths=recipe.SEGMENT_LENGTHS,
                              max_parts=MAX_DIRECTION_PARTS, cast_bundles=self.cast_bundles,
                              actor_loras=self._actor_loras),
            recovery.restored,
        )  # fmt: skip
        if self.cast_bundles:  # post-S13 L1/L1b: the warm-up starts the worker the restored scene's renders need
            target = self._render_target()
            select = getattr(renderer, "select", None)
            if select is not None and target != gpu_bundle_id:
                select(target)
        self._directions: dict[int, DirectorResult] = {}
        self._descriptions = StoreDescriptionCache(self)
        # Post-S13 H1: the current scene's "Hold" switch (persisted per scene) and where the stills are kept.
        self._hold_stills = HoldStills.for_media(media)
        restored_epoch = self._coordinator.snapshot().epoch
        row = self.store.session(restored_epoch) if restored_epoch else None
        self._scene_hold = bool(row.hold) if row is not None else end_hold.SCENE_DEFAULT
        self._jobs: dict[str, _JobState] = {}
        self._closed = False
        self.faults: list[str] = []  # driver defects caught on a lane (should stay empty)
        self.models: dict[str, Any] | None = None  # this launch's model selection (S11), read-only

        # S12: durable leases and the lease-aware reclaimer, reconciled before any lane runs.
        roots = {Path(media.uploads_root).parent, Path(media.staging_root).parent, Path(media.published_root).parent}
        if len(roots) != 1:
            raise ValueError("uploads, staging and published must share one managed media root")
        self.reclaimer = MediaReclaimer(roots.pop(), self.store, ceiling_bytes=media_ceiling_bytes)
        self.leases = LeaseBook(wall_clock)
        self._effect_inputs: dict[int, tuple[str, tuple[str, ...]]] = {}  # effect id -> (role, input paths)
        self._server_holds: tuple[tuple[str, str], ...] | None = None  # last journaled server holds
        self._gc_due: str | None = None
        self.gc_last: dict[str, Any] | None = None
        self._deleted_pending: set[str] = set()  # post-S13 X1: deleted media still kept by a lease or a running job
        self._scene_over_ceiling = False  # the last run's verdict, so the log line is written once
        now = iso_utc(wall_clock())
        pruned = self.store.prune_leases(now)
        live = self.leases.restore(
            Lease(row["holder"], row["media"], from_iso_utc(row["deadline"])) for row in self.store.browser_leases(now)
        )
        self.lease_reconciliation = {**pruned, "restored_browser": live}
        self.gc_startup = self._collect("startup", startup=True)

        # Post-S13 W1: the GPU lane's early work. ``_prepare_bundle``: (bundle id, why) the idle worker should serve
        # before the next render needs it (a scene that will use another bundle); ``_prepare_klein``: (width, height,
        # why) to load the image model for while the GPU is idle (a Hold switch turned on). Each is done once, on the
        # GPU lane, when nothing blocks it (:meth:`_prepare_blockers`), and replaced by a newer intent.
        self._prepare_bundle: tuple[str, str] | None = None
        self._prepare_klein: tuple[int, int, str] | None = None
        self._prepare_queued = False
        self._gpu_activity: str | None = None  # GPU_SWITCHING / GPU_LOADING_IMAGE while the lane does it
        self._gpu_indicator: str | None = None  # the last indicator the page was told about
        self._crash: dict[str, Any] | None = None  # post-S13 W3: the last GPU worker crash until its re-run finished
        self.prepared: list[dict[str, Any]] = []  # the early actions of this launch and their outcome (diagnostics)
        self._next_scene_hold = False  # the seed panel's Hold choice while it is open (klein for the next scene)
        self._director_lane = _Lane("director", self._run_director, self._fault, self._effect_done)
        self._gpu_lane = _Lane("gpu", self._run_gpu, self._fault, self._effect_done)
        if hasattr(renderer, "observer"):
            renderer.observer = self._worker_changed  # the worker's warm-up reports
        self._gc_stop = threading.Event()
        self._gc_thread: threading.Thread | None = None
        if gc_interval_s:
            self._gc_thread = threading.Thread(target=self._gc_loop, args=(gc_interval_s,), name="scene-gc",
                                               daemon=True)  # fmt: skip
            self._gc_thread.start()

    # -- submissions -----------------------------------------------------------------

    def submit_seed(
        self,
        image: Path,
        seed_prompt: str | None = None,
        *,
        size: tuple[int, int] | None = None,
        direct: bool = False,
        references: Sequence[ReferenceUpload] = (),
        actors: Sequence[str] = (),
        hold: bool = end_hold.SCENE_DEFAULT,
        frame: Mapping[str, Any] | None = None,
        start: Mapping[str, Any] | None = None,
        exact: bool = False,
        carried: Sequence[ReferenceImage] = (),
    ) -> int:
        """Normalize a starting image and open a new scene epoch; return its revision.

        ``exact`` (W6, :meth:`start_again`): ``image`` is already a scene's first frame at the scene's size (no cut);
        ``start`` is then that scene's framing record, kept as it was (None: none). ``carried``: reference images of an
        earlier scene, copied into the managed uploads with their actor, views and LoRA (a LoRA not loaded now drops).

        ``start`` (post-S13 S1): ``image`` is a Fit or Generate result (``imagegen/start_jobs.py``) and this is its
        record: the image must already be the scene's size (it becomes the first frame pixel for pixel: no cut), and
        the record is kept as the scene's ``framing`` (its ``mode`` says how the first frame was made).

        ``frame`` (post-S13 U4): the crop window the Owner dragged (``{x, y, w, h}`` in the image's pixels; checked,
        ``SubmissionRejected``); without it the cut is placed around the image's faces (:meth:`propose_frame`).

        Image only -> literal anchor; image + non-blank seed prompt -> seeded opening. ``size``: the
        new scene's render size (one of ``recipe.SIZES``; default the recipe default): the upload is
        normalized to it and every render of the scene uses it. ``direct``: the seed prompt is sent
        to LTX as typed (no director). ``references``: the scene's reference images in slot order (post-S13
        I4), each normalized into the managed uploads. ``actors``: cast actors filling subject slots after
        those (post-S13 L1a). ``hold``: the new scene's "Hold" switch (post-S13 H1; the opening follows it). Raises ``AnchorError`` for an unusable image, ``KeyError`` for an unknown actor and
        ``SubmissionRejected`` for an unsupported size or reference set (nothing changes).
        """
        self._check_open()
        self._check_renders()
        if len(references) + len(actors) + len(carried) > refs.MAX_REFERENCES:
            raise SubmissionRejected(f"a scene has at most {refs.MAX_REFERENCES} references")
        for item in references:
            try:
                refs.checked_label(item.label, blank=True), refs.checked_role(item.role)
            except refs.ReferenceRejected as exc:
                raise SubmissionRejected(str(exc)) from None
        if size is None:
            size = (self._coordinator.config.profile.width, self._coordinator.config.profile.height)
        try:
            width, height = recipe.check_size(*size)
        except (TypeError, ValueError) as exc:
            raise SubmissionRejected(str(exc)) from None
        dest = self.media.uploads_root / f"upload_{uuid.uuid4().hex[:16]}.png"  # see UPLOAD_ID_RE
        if start is not None or exact:
            if frame is not None:
                raise SubmissionRejected("a made starting image is not cut: it takes no frame")
            self._check_start_size(Path(image), width, height)
            framing = None
        else:
            framing = self._framing(Path(image), width, height, frame)
        extra = {} if framing is None or (framing.reason == "center" and framing.centred) else {"framing": framing}
        upload = self.media.normalize_upload(Path(image), dest, width=width, height=height, **extra)
        images: list[ReferenceImage] = []
        try:
            for item in references:
                images.append(self._normalized_reference(item.source, item.label, item.role))
            for actor_id in actors:
                images.append(self._actor_reference(actor_id))
            loaded = {lora.id for lora in self.identity_loras}
            for item in carried:  # W6: an earlier scene's images, each a new managed copy
                copy = self._normalized_reference(Path(item.path), item.label, item.role)
                images.append(dataclasses.replace(copy, actor_id=item.actor_id, views=item.views,
                                                  lora_id=item.lora_id if item.lora_id in loaded else None))  # fmt: skip
            try:
                images = list(refs.check_set(refs.labelled(images)))  # post-S13 U3: blank names filled, persons
            except refs.ReferenceRejected as exc:
                raise SubmissionRejected(str(exc)) from None
            if not isinstance(hold, bool):
                raise SubmissionRejected("the scene's Preserve styling switch is on or off")
            applied = self._apply_model_picks()  # post-S13 U5: a video-model pick applies at the scene start
            chosen = self._choose_scene_model()  # post-S13 I8: may check the official files (outside the lock)
            with self._lock:
                switch = None
                if chosen.bundle_id != self._coordinator.snapshot().gpu_bundle_id or applied:
                    switch = self._coordinator.snapshot().gpu_bundle_id
                    # Post-S13 L1: re-selected models may load other identity LoRAs (a LoRA switched off or on) with the
                    # same base bundle: the coordinator gets them and their per-cast bundles with the request.
                    self._deliver(GpuBundleRequested(
                        chosen.bundle_id, f"scene start ({chosen.model} model)", self._clock(),
                        tuple(self.identity_loras) if applied else None,
                        self._cast_bundles_now() if applied else None))  # fmt: skip
                try:
                    step = self._deliver(SeedSubmitted(os.path.realpath(upload.path), upload.sha256, seed_prompt,
                                                       self._clock(), (width, height), direct, tuple(images), hold))  # fmt: skip
                except BaseException:
                    if switch is not None:  # the scene was refused: the current scene keeps its bundle
                        self._deliver(GpuBundleRequested(switch, "scene start refused", self._clock()))
                    raise
                self._scene_hold = hold
                epoch = self._coordinator.snapshot().epoch
                self.store.set_scene_model(epoch, chosen.to_json())
                if framing is not None:  # post-S13 U4: where the starting image was cut, and why
                    self.store.set_scene_framing(epoch, framing.record())
                elif start is not None:  # post-S13 S1: how a Fit or Generate first frame was made
                    self.store.set_scene_framing(epoch, dict(start))
                self._scene_model = chosen
        except (AnchorError, SubmissionRejected, KeyError):
            # Nothing was accepted: the images normalized for this submission are not kept.
            self._drop_files([upload.path, *(r.path for r in images)] if references or actors or carried else
                             [r.path for r in images])  # fmt: skip
            raise
        assert step.revision is not None
        with self._lock:  # post-S13 W1: the next scene started; its render switches (I8) and holds as before
            preloaded_for_it = hold and self._next_scene_hold  # klein loaded early for this held scene stays
            self._next_scene_hold = False
            self._prepare_bundle = None
            self._prepare_klein = None
        if not preloaded_for_it:
            self._release_stills("the scene ended (a new starting image)")
        return step.revision

    # -- the starting image's crop (post-S13 U4) --------------------------------------------

    @staticmethod
    def _check_start_size(image: Path, width: int, height: int) -> None:
        """A made starting image (post-S13 S1) must be the scene's size already, so that the normalized upload is it
        pixel for pixel (the cover scale is then 1 and nothing is cut)."""
        from i_am_the_director_now.media.anchors import decode_upload

        decoded = decode_upload(image)
        if decoded.size != (width, height):
            raise SubmissionRejected(f"the made starting image is {decoded.width}x{decoded.height}, not the scene's "
                                     f"{width}x{height}: make it again")  # fmt: skip

    def _face_detector(self) -> Any:
        """The Cast's face detector (built on first use), or None (no cast, or no detector installed)."""
        detector = getattr(self.cast, "detector", None)
        return detector() if callable(detector) else None

    def _framing(self, image: Path, width: int, height: int, frame: Mapping[str, Any] | None) -> Any:
        """Where the starting image is cut (``media/framing.py``); None: no cast and no dragged window (a runtime
        without a cast cuts at the centre, as before U4, and records nothing)."""
        from i_am_the_director_now.media.anchors import frame_upload
        from i_am_the_director_now.media.framing import FramingRejected

        if frame is None and self.cast is None:
            return None
        try:
            framing, _ = frame_upload(image, width, height, detector=None if frame is not None else self._face_detector(),
                                      frame=None if frame is None else dict(frame))  # fmt: skip
        except FramingRejected as exc:
            raise SubmissionRejected(str(exc)) from None
        return framing

    def propose_frame(self, image: Path, size: tuple[int, int] | None = None) -> dict[str, Any]:
        """The crop the starting-image panel shows before the scene starts (``POST /api/seed/frame``): the window
        around the faces (else centred) in the image's pixels, the faces found and the scene size. Raises
        AnchorError for an unusable image and SubmissionRejected for an unsupported size."""
        from i_am_the_director_now.media.anchors import frame_upload

        if size is None:
            size = (self._coordinator.config.profile.width, self._coordinator.config.profile.height)
        try:
            width, height = recipe.check_size(*size)
        except (TypeError, ValueError) as exc:
            raise SubmissionRejected(str(exc)) from None
        framing, faces = frame_upload(Path(image), width, height, detector=self._face_detector())
        return {**framing.record(), "faces": [{"x": round(f.x, 1), "y": round(f.y, 1), "w": round(f.w, 1),
                                               "h": round(f.h, 1)} for f in faces]}  # fmt: skip

    # -- scene references (post-S13 I4) ------------------------------------------------

    def _normalized_reference(self, source: Path, label: str, role: str) -> ReferenceImage:
        """A received reference image normalized into the managed uploads (raises AnchorError)."""
        ref_id = f"upload_{uuid.uuid4().hex[:16]}"  # see UPLOAD_ID_RE: served like the starting image
        done = self.media.normalize_reference(Path(source), self.media.uploads_root / f"{ref_id}.png")
        return ReferenceImage(ref_id, refs.checked_role(role), refs.checked_label(label, blank=True),
                              os.path.realpath(done.path), done.sha256, done.width, done.height)  # fmt: skip

    @staticmethod
    def _drop_files(paths: Any) -> None:
        for path in paths:
            Path(path).unlink(missing_ok=True)

    def references(self) -> tuple[ReferenceImage, ...]:
        with self._lock:
            return self._coordinator.snapshot().references

    def _change_references(self, change: str, compute: Callable[[tuple[ReferenceImage, ...]], Any],
                           new: ReferenceImage | None = None) -> tuple[ReferenceImage, ...]:  # fmt: skip
        """Apply one reference operation to the current set (inside the single writer); returns the new set.

        Raises ``SubmissionRejected`` (a rule) or ``KeyError`` (no such reference); a new image that was
        not taken is removed again.
        """
        try:
            with self._lock:
                self._check_open()
                current = self._coordinator.snapshot().references
                try:
                    updated = tuple(compute(current))
                except refs.ReferenceRejected as exc:
                    raise SubmissionRejected(str(exc)) from None
                self._deliver(ReferencesChanged(updated, change, self._clock()))
                return updated
        except BaseException:
            if new is not None:
                self._drop_files((new.path,))
            raise

    def add_reference(self, source: Path, label: str, role: str, *, position: int | None = None) -> ReferenceImage:
        """Add a reference image to the current scene (from its next revision on)."""
        self._check_open()
        try:
            refs.checked_label(label, blank=True), refs.checked_role(role)
        except refs.ReferenceRejected as exc:
            raise SubmissionRejected(str(exc)) from None
        if len(self.references()) >= refs.MAX_REFERENCES:
            raise SubmissionRejected(f"a scene has at most {refs.MAX_REFERENCES} references")
        new = self._normalized_reference(source, label, role)
        self._change_references("add", lambda current: refs.added(current, new, position), new)
        return new

    def _actor_reference(self, actor_id: str) -> ReferenceImage:
        """A subject slot filled from a cast actor (post-S13 L1a): primary crop, name, views, loaded LoRA.

        Raises ``KeyError`` (no such actor) or ``SubmissionRejected`` (no cast, or no crop yet).
        """
        from i_am_the_director_now.cast.library import CastRejected

        if self.cast is None:
            raise SubmissionRejected("the cast is not available in this runtime")
        try:
            material = self.cast.scene_material(actor_id)
            refs.checked_label(material.name)
        except (CastRejected, refs.ReferenceRejected) as exc:
            raise SubmissionRejected(str(exc)) from None
        image = self._normalized_reference(material.primary, material.name, refs.ROLE_SUBJECT)
        loaded = {lora.id for lora in self.identity_loras}
        lora = material.lora_id if material.lora_id in loaded else None
        return dataclasses.replace(image, actor_id=material.actor_id, views=material.views, lora_id=lora)

    def add_actor_reference(self, actor_id: str, *, position: int | None = None) -> ReferenceImage:
        """Fill a subject slot of the current scene from a cast actor (from its next revision on; post-S13 L1a)."""
        self._check_open()
        if len(self.references()) >= refs.MAX_REFERENCES:
            raise SubmissionRejected(f"a scene has at most {refs.MAX_REFERENCES} references")
        if any(r.actor_id == actor_id for r in self.references()):
            raise SubmissionRejected("this actor is already in the scene; an actor appears once")
        new = self._actor_reference(actor_id)
        self._change_references("add", lambda current: refs.added(current, new, position), new)
        return new

    def cast_view(self) -> dict[str, Any] | None:
        """The Cast screen's view (post-S13 L1a), with the identity LoRAs an actor can be bound to; None: no cast."""
        if self.cast is None:
            return None
        loaded = [lora.id for lora in self.identity_loras]
        view = self.cast.view(loaded)
        view["loras"] = [{"id": lora.id, "trigger": refs.usable_trigger(lora.trigger)[0], "strength": lora.strength}
                         for lora in self.identity_loras]  # fmt: skip
        # Post-S13 L1b: the actor LoRA training (the running job, each actor's last job) and the render pause.
        view["training"] = None if self.training is None else {"available": True, **self.training.view()}
        result_view = getattr(self.training, "result_view", None)  # post-S13 C2a: what each actor's LoRA learned
        for actor in view["actors"]:
            actor["training_result"] = None if result_view is None else result_view(actor["actor_id"], actor["lora_id"])
        # Post-S13 L1c: reference sheets (the running job, the image model, and each actor's views and card).
        library = getattr(self.cast, "sheets", None)
        if self.sheets is not None and library is not None:
            view["sheets"] = self.sheets.view()
            for actor in view["actors"]:
                actor["sheet"] = library.actor_view(actor["actor_id"])
        else:
            view["sheets"] = None
        view["renders_paused"] = self.renders_paused
        # Post-S13 P3: the trained LoRAs on disk no actor is bound to (Restore actor), read from the storage each time.
        orphans = getattr(self.cast, "orphan_loras", None)
        view["orphan_loras"] = orphans() if orphans is not None else []
        return view

    def replace_reference(self, ref_id: str, source: Path) -> ReferenceImage:
        """Replace a reference's image (it keeps its slot, label and role)."""
        self._check_open()
        current = {r.ref_id: r for r in self.references()}
        if ref_id not in current:
            raise KeyError(ref_id)
        new = self._normalized_reference(source, current[ref_id].label, current[ref_id].role)
        updated = self._change_references("replace", lambda now: refs.replaced(now, ref_id, new), new)
        return next(r for r in updated if r.ref_id == new.ref_id)

    def edit_reference(self, ref_id: str, *, label: str | None = None, role: str | None = None) -> ReferenceImage:
        updated = self._change_references("label", lambda now: refs.relabelled(now, ref_id, label, role))
        return next(r for r in updated if r.ref_id == ref_id)

    def remove_reference(self, ref_id: str) -> tuple[ReferenceImage, ...]:
        return self._change_references("remove", lambda now: refs.removed(now, ref_id))

    def reorder_references(self, order: Sequence[str]) -> tuple[ReferenceImage, ...]:
        return self._change_references("reorder", lambda now: refs.reordered(now, order))

    def bind_reference_lora(self, ref_id: str, lora_id: str | None) -> ReferenceImage:
        """Bind subject ``ref_id`` to a loaded identity LoRA (``None``: unbind), from the next revision (post-S13 I6).

        With the director on a binding puts the LoRA's trigger where the prompt names that subject; post-S13 L1 an
        actor's LoRA is fused into the renders whose cast includes that actor, and (L1b) a LoRA given to no actor into
        every render (a binding on a pre-R1 photo changes neither). Since R1 a new binding is refused on a reference
        photo (a LoRA comes with its cast actor); unbinding is always allowed.
        """
        loaded = [lora.id for lora in self.identity_loras]
        updated = self._change_references("lora", lambda now: refs.bound(now, ref_id, lora_id, loaded))
        return next(r for r in updated if r.ref_id == ref_id)

    def identity_lora_view(self) -> dict[str, Any]:
        """The loaded identity LoRAs a subject can be bound to, and what binding does (the panel's note)."""
        loras = []
        for lora in self.identity_loras:
            trigger, note = refs.usable_trigger(lora.trigger)
            loras.append({"id": lora.id, "trigger": trigger, "strength": lora.strength, "note": note})
        return {"loras": loras, "note": refs.LORA_EFFECT_NOTE}

    def submit_instruction(self, text: str, *, direct: bool = False, hold: bool | None = None) -> int:
        """Queue a continuation instruction; return its revision (raises SubmissionRejected).

        ``direct``: the text is sent to LTX as typed (no director, no appearance description). ``hold``: the
        direction's hold toggle (post-S13 H1; None: the scene's "Hold" switch decides when it renders).
        """
        self._check_open()
        self._check_renders()
        if hold is not None and not isinstance(hold, bool):
            raise SubmissionRejected("a direction's Preserve styling toggle is on or off")
        with self._lock:  # post-S13 D6: only a director that can split is asked to
            split = self._split and callable(getattr(self.director, "split_direction", None))
        step = self._deliver(InstructionSubmitted(text, self._clock(), direct, hold, split))
        assert step.revision is not None
        return step.revision

    # -- the direction queue (post-S13 W2) ---------------------------------------------------------------------

    def remove_queued(self, revision: int) -> list[int]:
        """Take a waiting direction out of the queue (and a part's later parts); return the revisions removed (empty:
        it was the failed direction holding the queue, which now goes on). Raises SubmissionRejected."""
        self._check_open()
        step = self._deliver(QueuedDirectionRemoved(int(revision), self._clock()))
        for event in step.events:
            if event.kind == "queue.changed" and event.data.get("change") in ("removed", "released"):
                return list(event.data.get("revisions") or [])
        return []

    def clear_queue(self, reason: str) -> int:
        """Every waiting direction leaves the queue (Stop; post-S13 W3: playback never clears it); returns how many
        directions were waiting. The segment being made is not interrupted."""
        self._check_open()
        step = self._deliver(QueueCleared(reason, self._clock()))
        for event in step.events:
            if event.kind == "queue.changed" and event.data.get("change") == "cleared":
                return int(event.data.get("count") or 0)
        return 0

    def resume_queue(self) -> None:
        """Start a queue restored at startup (the launch calls it once everything the renders need is wired); post-S13
        W3 also the re-run of a direction whose render the stop cut off."""
        if not self._closed:
            self._deliver(QueueResumed(self._clock()))

    # -- Retry (post-S13 W3) -------------------------------------------------------------------------------

    def retry(self, revision: int) -> int:
        """Make a failed direction again: the same words, director setting, hold toggle and reference set, first in
        line, as a new revision; returns it. Raises ``KeyError`` (no such direction) or ``SubmissionRejected``."""
        self._check_open()
        self._check_renders()
        with self._lock:
            record = self._coordinator.snapshot().record(int(revision)) or self.store.load_record(int(revision))
            if record is None:
                raise KeyError(f"no direction {revision}")
            references = self._references_of(record)
            step = self._deliver(DirectionRetried(record, references, self._clock()))
        assert step.revision is not None
        return step.revision

    def start_again(self) -> int:
        """Start a scene whose opening failed again (W6; the supervisor's decision on W4: the failed scene stays failed
        and its opening revision never moves): a NEW scene (a new epoch) from the same starting image (its first frame
        as it was cut), seed prompt, director setting, Preserve styling switch, size and references. Returns the new
        opening's revision. Raises ``SubmissionRejected`` (no failed opening, or its starting image is gone)."""
        self._check_open()
        with self._lock:
            snap = self._coordinator.snapshot()
        if snap.epoch_status != EpochStatus.FAILED or snap.epoch <= 0:
            raise SubmissionRejected("only a scene whose opening failed can start again")
        session = self.store.session(snap.epoch)
        record = None if session is None else self.store.load_record(session.opening_revision)
        if session is None or record is None or record.status != Phase.FAILED:
            raise SubmissionRejected("only a scene whose opening failed can start again")
        image = Path(session.upload.path)
        if not image.is_file():
            raise SubmissionRejected("its starting image is gone: add an image again")
        size = session.size or (self._coordinator.config.profile.width, self._coordinator.config.profile.height)
        try:
            return self.submit_seed(image, session.seed_prompt, size=size,
                                    direct=record.direction_mode == DirectionMode.DIRECT, hold=bool(session.hold),
                                    start=session.framing, exact=True, carried=self.store.references(snap.epoch))  # fmt: skip
        except AnchorError as exc:
            raise SubmissionRejected(f"its starting image cannot be used again: {exc}") from None

    def _references_of(self, record: SessionRecord) -> tuple[ReferenceImage, ...]:
        """The reference set ``record`` was made with: kept with it (post-S13 W3), else none (the implicit starting
        image), else rebuilt from the scene's current images when every one it used is still there."""
        kept = self.store.reference_set(record.revision)
        if kept is not None:
            return kept
        used = record.references or {}
        if not used or used.get("source") != refs.SOURCE_USER:
            return ()
        current = {(r.ref_id, r.sha256): r for r in self._coordinator.snapshot().references}
        rebuilt = []
        for slot in used.get("slots") or ():
            found = current.get((slot.get("ref_id"), slot.get("sha256")))
            if found is None:
                raise SubmissionRejected("its reference images are no longer in the scene: type it again instead")
            rebuilt.append(found)
        return tuple(rebuilt)

    # -- a GPU worker crash (post-S13 W3) ------------------------------------------------------------------

    def recovery_view(self) -> dict[str, Any] | None:
        """After a GPU worker crash: ``phase`` restarting | loading | ready | failed, since when (wall clock), the
        crashed revision and its re-run; None when there was no crash or it is over (the re-run finished)."""
        with self._lock:
            crash = None if self._crash is None else dict(self._crash)
            activity = self._gpu_activity
        if crash is None:
            return None
        status = getattr(self.renderer, "status", None)
        state = status().state if status is not None else "ready"
        warming = getattr(self.renderer, "warming", lambda: False)()
        if activity == GPU_RESTARTING or state in ("starting", "crashed", "not_started", "stopped"):
            phase = "restarting"
        elif state == "failed":
            phase = "failed"
        elif warming:
            phase = "loading"
        else:
            phase = "ready"
        if phase == "ready" and crash.get("rerun") is None:
            return None
        return {"phase": phase, **crash}

    def _crashed(self, revision: int | None) -> None:
        """A render was cut off by a worker crash: remember it for the page and restart the worker at once (queued on
        the GPU lane BEFORE the crash is reported, so it runs ahead of the re-run's render)."""
        with self._lock:
            self._crash = {"at": time.time(), "revision": revision, "rerun": None, "ready_at": None}
        self._gpu_lane.put(_RestartGpu())

    def _crash_rerun(self, step: Step) -> None:
        rerun = next((e.revision for e in step.events if e.kind == "queue.changed" and e.data.get("change") == "rerun"),
                     None)  # fmt: skip
        with self._lock:
            if self._crash is not None:
                self._crash["rerun"] = rerun
        self._gpu_changed()

    def _run_restart(self) -> None:
        """On the GPU lane: start the worker now (it warms itself after ready), before the re-run's render."""
        start = getattr(self.renderer, "start", None)
        if start is None or self._closed:
            return
        self._set_activity(GPU_RESTARTING)
        try:
            start()
        except Exception as exc:  # noqa: BLE001 - the re-run's render starts (or reports) it again
            _startup_log.warning("GPU worker restart after a crash failed: %s", clip_error(f"{type(exc).__name__}: {exc}"))
        finally:
            with self._lock:
                if self._crash is not None:
                    self._crash["ready_at"] = time.time()
            self._set_activity(None)

    # -- parts of a direction (post-S13 D6) -------------------------------------------------------------------

    def split_view(self) -> dict[str, Any]:
        """The "Split directions into parts" setting (post-S13 D6)."""
        with self._lock:
            enabled = self._split
        return {"enabled": enabled, "default": SPLIT_DEFAULT, "max_parts": MAX_DIRECTION_PARTS,
                "lengths": {"min_s": recipe.LENGTH_MIN_FRAMES / recipe.FPS, "max_s": recipe.LENGTH_MAX_FRAMES / recipe.FPS,
                            "fallback_s": recipe.LENGTH_FALLBACK_FRAMES / recipe.FPS}}  # fmt: skip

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

    # -- redo a segment (post-S13 R1) -----------------------------------------------------------------------

    def submit_redo(self, slot: int, text: str, *, direct: bool = False, hold: bool | None = None) -> int:
        """Queue a new take of segment ``slot`` of the current scene; return its revision.

        The scene's latest segment is redone freely (``hold``: the direction's hold toggle, as for a new direction);
        an earlier one keeps its start and its last frames (its hold does not apply). Raises ``KeyError`` for a slot
        that is not a segment of the current scene and ``SubmissionRejected`` when the redo cannot be made now.
        """
        self._check_open()
        self._check_renders()
        if hold is not None and not isinstance(hold, bool):
            raise SubmissionRejected("a direction's Preserve styling toggle is on or off")
        with self._lock:
            spec = self._redo_spec(int(slot))
            if spec.mode is RedoMode.BODY:
                hold = None
            step = self._deliver(RedoSubmitted(text, spec, self._clock(), direct, hold))
        assert step.revision is not None
        return step.revision

    def select_take(self, slot: int, revision: int) -> None:
        """Make take ``revision`` the active take of segment ``slot`` (raises ``KeyError`` / ``SubmissionRejected``)."""
        self._check_open()
        with self._lock:
            epoch = self._coordinator.snapshot().epoch
            slots = self._slots(epoch)
            index = next((i for i, r in enumerate(slots) if r.slot_id == slot), None)
            take = self.store.load_record(int(revision))
            if index is None or take is None or take.epoch != epoch or take.slot_id != slot:
                raise KeyError(f"no take {revision} of segment {slot} in the current scene")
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
        snap = self._coordinator.snapshot()
        if snap.epoch_status is not EpochStatus.READY:
            raise SubmissionRejected("the scene has no committed segment to redo yet")
        slots = self._slots(snap.epoch)
        index = next((i for i, r in enumerate(slots) if r.slot_id == slot), None)
        if index is None:
            raise KeyError(f"segment {slot} is not part of the current scene")
        take = slots[index]
        if take.kind is RevisionKind.LITERAL_ANCHOR:
            raise SubmissionRejected("the starting image is not a segment: it cannot be redone")
        assert take.result.bundle_id is not None
        previous = slots[index - 1] if index > 0 else None
        if previous is None and take.kind is not RevisionKind.SEEDED_OPENING:
            raise SubmissionRejected("this segment's start is not stored; it cannot be redone")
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
        frames = take_frames(take)  # post-S13 D6: the take's own length (288 for a take made before D6)
        check = getattr(self.media, "redo_tail_problem", None)
        problem = None if check is None else (check(Path(tail)) if frames == recipe.SEGMENT_FRAMES
                                              else check(Path(tail), frames))  # fmt: skip
        if problem is not None:
            raise SubmissionRejected(problem)
        return RedoSpec(RedoMode.BODY, **common, end_anchor=end, tail_path=tail, tail_frames=recipe.REDO_TAIL_FRAMES,
                        frames=frames)  # fmt: skip

    # -- observation ----------------------------------------------------------------

    def snapshot(self) -> SceneSnapshot:
        with self._lock:
            return self._coordinator.snapshot()

    def events_after(self, seq: int, *, timeout_s: float | None = None) -> list[StateEvent]:
        """Events with ``seq`` greater than ``seq``; blocks up to ``timeout_s`` for the first one."""
        with self._changed:
            if timeout_s:
                self._changed.wait_for(lambda: self._last_seq() > seq or self._closed, timeout_s)
            return [e for e in self._log if e.seq > seq]

    def wait_until(self, predicate: Callable[[SceneSnapshot], bool], timeout_s: float) -> SceneSnapshot:
        """Block until ``predicate(snapshot)`` holds (re-checked on every state change)."""
        with self._changed:
            ok = self._changed.wait_for(lambda: predicate(self._coordinator.snapshot()), timeout_s)
            snap = self._coordinator.snapshot()
        if not ok:
            raise TimeoutError(f"scene state did not reach the expected condition in {timeout_s:g}s: {snap.to_json()}")
        return snap

    def wait_for_revision(self, revision: int, timeout_s: float) -> SessionRecord:
        """Block until ``revision`` reaches a terminal phase; return its record."""

        def done(snap: SceneSnapshot) -> bool:
            record = snap.record(revision)
            return record is None or record.status in TERMINAL_PHASES

        snap = self.wait_until(done, timeout_s)
        record = snap.record(revision) or self.store_record(revision)
        assert record is not None
        return record

    def store_record(self, revision: int) -> SessionRecord | None:
        return self.store.load_record(revision)

    # -- preferences (persisted through the single writer) ---------------------------------

    def load_preferences(self) -> dict[str, Any]:
        return self.store.load_preferences()

    def save_preferences(self, preferences: Mapping[str, Any]) -> None:
        with self._lock:
            self._check_open()
            self.store.save_preferences(preferences)

    def _last_seq(self) -> int:
        return self._log[-1].seq if self._log else 0

    # -- identity hold (post-S13 I5) --------------------------------------------------------

    def _mechanisms(self) -> list[str]:
        """The usable identity-hold mechanisms, in preference order (post-S13 I7: Ingredients first only when its
        measurement made it the preferred one, ``recipe.INGREDIENTS_PREFERRED``)."""
        found = []
        if self.reference_sheet is not None:
            found.append(refs.MECHANISM_INGREDIENTS)
        if self.reference_adapter is not None:
            found.append(refs.MECHANISM_MSR)
        if not recipe.INGREDIENTS_PREFERRED:  # its measurement decides which one is used when the Owner never chose
            found.sort(key=lambda m: m != refs.MECHANISM_MSR)
        return found

    def _mechanism(self) -> str | None:
        """The mechanism identity hold uses: the Owner's choice when it is usable, else the preferred usable one."""
        usable = self._mechanisms()
        with self._lock:
            chosen = self._hold_mechanism
        if chosen in usable:
            return chosen
        return usable[0] if usable else None

    @staticmethod
    def _experimental(mechanism: str | None) -> bool:
        return mechanism == refs.MECHANISM_INGREDIENTS and bool(recipe.INGREDIENTS_EXPERIMENTAL)

    def _mechanism_note(self, mechanism: str | None) -> str:
        if mechanism == refs.MECHANISM_INGREDIENTS:
            return self.reference_sheet_note
        if mechanism == refs.MECHANISM_MSR:
            return self.reference_adapter_note
        # None usable: the reason of the one that was installed but refused, else the MSR text (I5's wording).
        installed_but_refused = self.reference_sheet_note != UNAVAILABLE_NO_SHEET_LORA
        return self.reference_sheet_note if installed_but_refused else self.reference_adapter_note

    def _hold_bundle(self, enabled: bool) -> str:
        """The GPU bundle for identity hold ``enabled`` with the current mechanism (``hold_bundles`` set)."""
        assert self.hold_bundles is not None
        mechanism = self._mechanism() if enabled else None
        return self.hold_bundles.get(mechanism, self.hold_bundles[False]) if mechanism else self.hold_bundles[False]

    # -- the scene's GPU bundle (post-S13 I8) ----------------------------------------------------------------------

    def _default_bundle(self, enabled: bool) -> str:
        """The bundle a scene WITHOUT Ingredients renders on: the plain launch bundle, or MSR's identity-hold bundle
        (exactly the pre-I8 choice; Ingredients never starts inside a scene, so its preference maps to the plain)."""
        assert self.hold_bundles is not None
        bundle = self._hold_bundle(enabled)
        if bundle == self.hold_bundles.get(refs.MECHANISM_INGREDIENTS):
            return self.hold_bundles[False]
        return bundle

    def _scene_target(self) -> str:
        """The bundle the current scene renders on now (``hold_bundles`` set): an Ingredients scene's official bundle,
        else the default bundle for the identity-hold preference."""
        assert self.hold_bundles is not None
        model = self._scene_model
        official = self.hold_bundles.get(refs.MECHANISM_INGREDIENTS)
        if model is not None and model.ingredients and official is not None:
            return official
        return self._default_bundle(self._identity_hold)

    def _restored_scene_model(self) -> scene_models.SceneModel | None:
        """The live scene's recorded bundle choice (None: no scene, or a scene of an earlier build)."""
        live = self.store.live_epoch()  # post-S13 X1: none after the live scene was deleted
        row = None if live is None else self.store.session(live)
        return None if row is None else scene_models.SceneModel.from_json(row.model)

    def _choose_scene_model(self) -> scene_models.SceneModel:
        """The bundle a scene starting now renders on (and keeps): official when it uses Ingredients, else default."""
        with self._lock:
            enabled = self._identity_hold
            current = self._coordinator.snapshot().gpu_bundle_id
        if self.hold_bundles is None:
            return scene_models.SceneModel(self._plain_bundle or current, scene_models.DEFAULT, False)
        mechanism = self._mechanism() if enabled else None
        if mechanism != refs.MECHANISM_INGREDIENTS:
            return scene_models.SceneModel(self._default_bundle(enabled), scene_models.DEFAULT, False)
        default = self.hold_bundles[False]
        official = self.hold_bundles.get(refs.MECHANISM_INGREDIENTS)
        if official is None:
            return scene_models.released(default, self.official_note or scene_models.NOT_INSTALLED)
        if self._official_check is not None:
            try:
                problem = self._official_check(official)
            except Exception as exc:  # noqa: BLE001 - a failed check releases Ingredients, never the scene
                problem = f"{scene_models.NOT_INSTALLED} ({type(exc).__name__})"
            if problem:
                return scene_models.released(default, problem)
        return scene_models.SceneModel(official, scene_models.OFFICIAL, True, True)

    def scene_model_view(self) -> dict[str, Any] | None:
        """The current scene's bundle choice as the page shows it (None: no scene, or an earlier build's scene)."""
        with self._lock:
            if not self._coordinator.snapshot().epoch:
                return None
            return scene_models.view(self._scene_model)

    def _ingredients_waits_reason(self) -> str:
        """Why a render of this scene is not conditioned through Ingredients although it is the chosen mechanism."""
        model = self._scene_model
        if model is not None and model.wanted and model.reason:
            return f"{scene_models.RELEASED_PREFIX}: {model.reason}"
        return scene_models.NEXT_SCENE

    def _render_target(self, base: str | None = None, *, scene: bool = True) -> str:
        """The bundle the current scene's next render uses (post-S13 L1): ``base`` (default: the scene's base bundle)
        with the identity LoRAs of the current reference set's cast actors fused, and (L1b) every loaded one given to no
        actor. ``scene`` False: a new scene's opening whose cast is not known yet (only the LoRAs of no actor)."""
        actor_loras = self._actor_loras_now()
        with self._lock:
            snap = self._coordinator.snapshot()
            images = refs.usable(snap.references) if snap.epoch and scene else ()
            loaded = [lora.id for lora in self.identity_loras]
            person = [lora.id for lora in self.identity_loras if lora.person]
            cast_bundles = self.cast_bundles
        fused = bindings.fused_lora_ids(images, loaded, actor_loras, person)
        return bindings.cast_bundle(cast_bundles, base or snap.gpu_bundle_id, fused)

    def _actor_loras_now(self) -> frozenset[tuple[str, str]]:
        """The cast's ``(actor_id, lora_id)`` pairs now (post-S13 L1b/L1c; read from the cast, the last ones seen when
        it cannot be read; none without a cast)."""
        rows = getattr(getattr(self.cast, "rows", None), "actors", None)
        if rows is None:
            return frozenset()
        try:
            return frozenset((a["actor_id"], a["lora_id"]) for a in rows() if a.get("lora_id"))
        except Exception as exc:  # noqa: BLE001 - keep the last observed set
            _startup_log.warning("the actors' LoRAs could not be read (the last ones seen apply): %s", exc)
            return self._actor_loras

    def _observe_actor_loras(self) -> None:
        """Post-S13 L1b: tell the coordinator when the actors' LoRAs changed (call under the lock, like the prompt)."""
        if self.cast is None:
            return
        now = self._actor_loras_now()
        if now != self._actor_loras:
            self._actor_loras = now
            self._apply(ActorLorasObserved(now, self._clock()))

    def _switch_renderer(self, effect: Any, job: Any) -> dict[str, Any] | None:
        """Before a render on another bundle than the running worker's, when one of the two is the official
        (Ingredients) bundle (I8) or the two fuse different identity LoRAs (post-S13 L1: the segment's cast changed):
        report ``switching_model``, release the image model and switch the worker (stop it, start one on the job's
        bundle). Returns the switch's record, or None. Every other switch (MSR's identity hold on or off) stays the GPU
        client's own, inside its render, exactly as before I8."""
        serving = getattr(self.renderer, "serving", None)
        switch = getattr(self.renderer, "switch_to", None)
        official = None if self.hold_bundles is None else self.hold_bundles.get(refs.MECHANISM_INGREDIENTS)
        if serving is None or switch is None or (official is None and not self.cast_bundles):
            return None
        running = serving()
        if running is None or running == job.gpu_bundle_id:
            return None  # no worker up (the render starts the right one), or already the render's bundle
        (running_base, running_cast), (job_base, job_cast) = (bindings.cast_of(self.cast_bundles, b)
                                                              for b in (running, job.gpu_bundle_id))  # fmt: skip
        if (official is None or official not in (running_base, job_base)) and running_cast == job_cast:
            return None  # not I8's, and the same cast LoRAs: MSR's own switch
        self._progress_reporter(effect.effect_id, job.job_id, "action")(Progress(job.job_id, scene_models.SWITCHING_PHASE))
        started = self._clock()
        self._release_stills("the video model is switching")  # klein out before the worker restarts (H1)
        switch(job.gpu_bundle_id)
        return {"from": running, "to": job.gpu_bundle_id, "ms": self._elapsed(started)}

    def identity_hold_view(self) -> dict[str, Any]:
        """The identity-hold switch as Settings and the reference panel show it."""
        with self._lock:
            enabled = self._identity_hold
        mechanism = self._mechanism()
        available = mechanism is not None
        note = self._mechanism_note(mechanism)
        current = self._coordinator.snapshot().gpu_bundle_id
        bundles = self.hold_bundles
        usable = self._mechanisms()
        return {
            "enabled": enabled,
            "available": available,
            "active": enabled and available,
            "default": refs.IDENTITY_HOLD_DEFAULT,
            # Post-S13 I7: which mechanism identity hold uses, and each one's state (the Owner chooses when both load).
            "mechanism": mechanism,
            "mechanisms": [
                {"id": m, "label": refs.mechanism_label(m, self._experimental(m)), "experimental": self._experimental(m),
                 "available": m in usable,
                 "note": self._mechanism_note(m) if m in usable else (
                     self.reference_sheet_note if m == refs.MECHANISM_INGREDIENTS else self.reference_adapter_note)}
                for m in refs.HOLD_MECHANISMS
            ],  # fmt: skip
            "adapter": None if self.reference_adapter is None else self.reference_adapter.to_json(),
            "reference_sheet": None if self.reference_sheet is None else self.reference_sheet.to_json(),
            "note": note,
            # The measured limitation of the mechanism in use (post-S13 I7; None: the page's own I5 caveat).
            "caveat": recipe.INGREDIENTS_CAVEAT if self._experimental(mechanism) else None,
            "status": refs.identity_hold_status(enabled, available, note, mechanism),
            # Post-S13 I8: Ingredients (and leaving an Ingredients scene) waits for the next scene.
            "applies_to": "the next scene" if mechanism == refs.MECHANISM_INGREDIENTS or (
                self._scene_model is not None and self._scene_model.ingredients) else "the next segment",
            "official_note": self.official_note,
            # Post-S13 I5b: switching changes the GPU bundle (the mechanism's LoRA is fused only with identity hold on):
            # the next segment starts a GPU worker for it and fills its weights once.
            "bundles": None if bundles is None else {
                "off": bundles[False], "on": bundles.get(mechanism) if mechanism else None, "current": current},
            "reload_s": recipe.MEASURED_HOLD_SWITCH_S,
            "reload_note": refs.reload_note(recipe.MEASURED_HOLD_SWITCH_S),
        }

    def set_identity_hold(self, enabled: bool, mechanism: str | None = None) -> dict[str, Any]:
        """Switch identity hold and/or choose its mechanism (persisted; applies from the next dispatched render).

        Raises ``SubmissionRejected`` when it is switched on without a usable mechanism, or when ``mechanism`` is
        not one that loaded.
        """
        if not isinstance(enabled, bool):
            raise SubmissionRejected("identity hold is on or off")
        if mechanism is not None:
            if mechanism not in refs.HOLD_MECHANISMS:
                raise SubmissionRejected(f"identity hold's mechanism is one of {', '.join(refs.HOLD_MECHANISMS)}")
            if mechanism not in self._mechanisms():
                raise SubmissionRejected(self._mechanism_note(None) if not self._mechanisms() else (
                    self.reference_sheet_note if mechanism == refs.MECHANISM_INGREDIENTS else self.reference_adapter_note))
        if enabled and self._mechanism() is None and mechanism is None:
            raise SubmissionRejected(self._mechanism_note(None))
        before = self._scene_target() if self.hold_bundles is not None else None
        with self._lock:
            self._check_open()
            changes: dict[str, Any] = {refs.IDENTITY_HOLD_KEY: enabled}
            if mechanism is not None:
                changes[refs.IDENTITY_HOLD_MECHANISM_KEY] = mechanism
            self.store.save_preferences(changes)
            self._identity_hold = enabled
            if mechanism is not None:
                self._hold_mechanism = mechanism
        if self.hold_bundles is not None:
            target = self._scene_target()  # post-S13 I8: never Ingredients inside a scene, never out of one either
            if mechanism is None or target != before:
                reason = "identity hold " + ("on" if enabled else "off")
                if enabled and mechanism is not None:
                    reason += f" ({mechanism})"
                self._deliver(GpuBundleRequested(target, reason, self._clock()))
            self._intend(bundle=self._settings_intent())  # post-S13 W1: switch early for what changed
        return self.identity_hold_view()

    # -- end-frame hold (post-S13 H1) ----------------------------------------------------------------

    def hold_view(self) -> dict[str, Any]:
        """The scene's "Hold" switch and the image model's state, as the direction bar shows them."""
        with self._lock:
            enabled = self._scene_hold
            epoch = self._coordinator.snapshot().epoch
        stills = None
        if self.stills is not None:
            try:
                stills = self.stills.view()
            except Exception as exc:  # noqa: BLE001 - display only
                _log.warning("end-frame hold view: %s: %s", type(exc).__name__, exc)
                stills = {"available": False, "note": "the image-edit model could not be read (the log has the details)"}
        available = bool(stills and stills.get("available"))
        return {
            "label": end_hold.LABEL, "tooltip": end_hold.TOOLTIP, "experimental": end_hold.EXPERIMENTAL, "enabled": enabled,
            "epoch": epoch or None, "default": end_hold.SCENE_DEFAULT, "available": available,
            "note": end_hold.NOTE,
            "model_note": (stills or {}).get("note") or "This launch has no image-edit backend: styling is not preserved.",
            "model": (stills or {}).get("model"), "resident": bool((stills or {}).get("resident")),
            "last": (stills or {}).get("last"),
        }  # fmt: skip

    def set_scene_hold(self, enabled: bool) -> dict[str, Any]:
        """Switch the current scene's "Hold" (persisted with the scene; directions submitted without their own toggle
        follow it when they render). Off releases the image model."""
        if not isinstance(enabled, bool):
            raise SubmissionRejected("the scene's Preserve styling switch is on or off")
        with self._lock:
            self._check_open()
            epoch = self._coordinator.snapshot().epoch
            if not epoch or not self.store.set_scene_hold(epoch, enabled):
                raise SubmissionRejected("no scene yet: add a starting image first")
            self._scene_hold = enabled
        if not enabled:
            with self._lock:
                self._prepare_klein = None
            self._release_stills("holds were switched off")
        else:
            profile = self._coordinator.snapshot().profile
            self._intend(klein=(profile.width, profile.height, "the scene's Hold switch turned on"))  # post-S13 W1
        return self.hold_view()

    def _release_stills(self, reason: str) -> None:
        if self.stills is not None:
            try:
                self.stills.release(reason)
            except Exception as exc:  # noqa: BLE001 - a defect is surfaced, never fatal
                self._fault(f"end-still release: {type(exc).__name__}: {exc}"[:1000])

    def _hold_reference(self, job: Any) -> end_hold.HoldReference | None:
        """The render's hold reference (``end_hold.reference_for``), verified by SHA-256; None: none that verifies."""
        starting = None
        if job.starting_image is not None:
            starting = (os.path.realpath(job.starting_image.path), job.starting_image.sha256)
        opening = job.render_mode == "seeded_opening"
        previous = None
        if not opening and job.conditioning_anchor_id is not None:
            for rec in reversed(self.store.records(epoch=job.epoch)):
                if rec.revision < job.revision and rec.result.next_anchor_id == job.conditioning_anchor_id:
                    previous = rec
                    break
        ref = end_hold.reference_for(
            opening=opening, starting=starting,
            anchor=None if opening else (os.path.realpath(job.conditioning_path), job.conditioning_sha256),
            previous_kind=None if previous is None else str(previous.kind),
            previous_revision=None if previous is None else previous.revision,
            previous_hold=None if previous is None else (previous.recipe or {}).get(end_hold.RECORD_KEY),
        )  # fmt: skip
        if ref is None:
            return None
        try:
            return ref if _sha256_file(Path(ref.path)) == ref.sha256 else None
        except OSError:
            return None

    def _end_hold_plan(self, job: Any, identity_active: bool,
                       report: Callable[[str], None] | None = None) -> tuple[str | None, dict[str, Any]]:  # fmt: skip
        """The end-frame hold of one render: the still to guide its last frame (None: released) and its record.
        ``report`` (post-S13 P2): the progress phase of each step that runs (the end state, the still)."""
        from i_am_the_director_now.imagegen.still import StillFailed, StillJob, StillUnavailable

        with self._lock:
            switch = self._scene_hold
            direction = self._directions.get(job.revision)
        toggle = job.hold_requested
        wanted = end_hold.requested(toggle, switch)
        base = {"requested_hold": wanted, "scene_switch": switch, "toggle": toggle}

        def release(code: str, detail: str | None = None, **extra: Any) -> tuple[None, dict[str, Any]]:
            return None, end_hold.record(held=False, reason=code, detail=detail, **base, **extra)

        if job.redo is not None and job.redo.mode is RedoMode.BODY:  # post-S13 R1: its end is the old take's own
            return release(end_hold.PINNED_END)
        if not wanted:
            return release(end_hold.NOT_HELD)
        if direction is None:
            return release(end_hold.DIRECT_PROMPT)
        if not direction.enhanced or not (direction.action or "").strip():
            return release(end_hold.DIRECTOR_FALLBACK, direction.failure_reason)
        if getattr(direction, "appearance_people", None) == 0:
            # Post-S13 W1e: the end state is a person's final pose and the edit keeps "the same person"; in a scene
            # whose description counts nobody (after this direction: a requested newcomer counts) it would invent one.
            return release(end_hold.NO_PERSON)
        if identity_active:
            return release(end_hold.IDENTITY_HOLD)
        reference = self._hold_reference(job)
        if reference is None:
            return release(end_hold.REFERENCE_UNVERIFIED)
        if self.stills is None:
            return release(end_hold.NO_IMAGE_MODEL, "this launch has no image-edit backend")
        model, note = self.stills.model()
        if model is None:
            return release(end_hold.NO_IMAGE_MODEL, note)
        writer = getattr(self.director, "end_state", None)
        if writer is None:
            return release(end_hold.NO_END_STATE, "the director cannot write end states")
        ref_json = reference.to_json()
        if report is not None:
            report(END_STATE_PHASE)
        written = writer(Path(reference.path), direction.action, family=getattr(model, "family", None))
        timings = {"end_state_ms": written.ms}
        said = {"end_state": written.text, "end_state_request_sha256": written.request_sha256, "reference": ref_json}
        guides = tuple(getattr(written, "guides", ()) or ())
        if guides:  # post-S13 PE: recorded only when guides were composed (records without them are unchanged)
            said["end_state_guides"] = list(guides)
        if written.text is None:
            return release(end_hold.NO_END_STATE, written.failure, timings=timings, **said)
        garment = end_hold.garment_conflict(written.text, f"{direction.original_text} {direction.action}")
        if garment is not None:
            return release(end_hold.NO_END_STATE, f"the end state names '{garment}', which the direction does not change",
                           timings=timings, **said)  # fmt: skip
        clause = end_hold.end_state_clause(written.text)
        width, height = job.profile.width, job.profile.height
        started = self._clock()
        if report is not None:
            report(END_STILL_PHASE)
        try:
            work = self._hold_stills.work_dir(job.job_id)
            made = self.stills.make(StillJob(job.job_id, reference.path, clause, job.seed, width, height, work),
                                    keep_resident=switch)  # fmt: skip
        except StillUnavailable as exc:
            self._hold_stills.discard_work(job.job_id)
            return release(exc.code, str(exc), timings=timings, figures=exc.figures, **said)
        except Exception as exc:  # noqa: BLE001 - a failed still releases the hold, never the render
            self._hold_stills.discard_work(job.job_id)
            text = str(exc) if isinstance(exc, StillFailed) else f"{type(exc).__name__}: {exc}"
            return release(end_hold.STILL_FAILED, text[:500], timings=timings, **said)
        timings["still_ms"] = round((self._clock() - started) * 1000.0, 1)
        still = {"residency": made.residency, "seconds": made.seconds, "load_s": made.load_s, "wall_s": made.wall_s,
                 "model": made.model, "figures": made.figures, "seed": job.seed % 2**63,
                 "clause": clause}  # fmt: skip
        if getattr(made, "sampling", None):  # post-S13 L8: the LoRAs fused, those skipped (why), the steps
            still.update(loras=list(made.loras), loras_skipped=list(made.loras_skipped), sampling=dict(made.sampling))
        try:
            path, sha = self._hold_stills.store(job.job_id, made.output, width, height, {
                "job_id": job.job_id, "revision": job.revision, "end_state": written.text, "clause": clause,
                "director_id": written.director_id, "end_state_request_sha256": written.request_sha256,
                "reference": {"sha256": reference.sha256, "source": reference.source, "revision": reference.revision},
                "still": still, "timings": timings,
                **({"end_state_guides": list(guides)} if guides else {})})  # fmt: skip
        except Exception as exc:  # noqa: BLE001
            self._hold_stills.discard_work(job.job_id)
            _log.warning("end still not stored: %s: %s", type(exc).__name__, exc)
            return release(end_hold.STILL_FAILED, "the still could not be stored (the log has the details)",
                           timings=timings, **said)  # fmt: skip
        still.update(path=str(path), sha256=sha, width=width, height=height)
        return str(path), end_hold.record(held=True, **base, still=still, timings=timings, **said)

    # -- hold opening look (post-S13 T1) -------------------------------------------------------------

    def tone_hold_view(self) -> dict[str, Any]:
        with self._lock:
            return tones.view(self._tone_hold)

    def set_tone_hold(self, enabled: bool) -> dict[str, Any]:
        """Switch the tone hold (persisted; applies from the next dispatched render, no reload)."""
        if not isinstance(enabled, bool):
            raise SubmissionRejected("hold opening look is on or off")
        with self._lock:
            self._check_open()
            self.store.save_preferences({tones.PREFERENCE_KEY: enabled})
            self._tone_hold = enabled
        return self.tone_hold_view()

    def _tone_plan(self, job: Any, image: str) -> tones.Plan:
        """The render's tone hold (``domain/tone_hold.py``): the anchor look in force and its recipe record."""
        with self._lock:
            enabled = self._tone_hold
            direction = self._directions.get(job.revision)
        opening = job.render_mode == "seeded_opening"
        previous, previous_revision = None, None
        if not opening and job.conditioning_anchor_id is not None:
            for rec in reversed(self.store.records(epoch=job.epoch)):
                if rec.revision < job.revision and rec.result.next_anchor_id == job.conditioning_anchor_id:
                    previous_revision = rec.revision
                    previous = (rec.recipe or {}).get(tones.RECORD_KEY)
                    break
        starting = job.starting_image

        def measure_upload() -> tone.ToneStats | None:
            if starting is None:
                return None
            try:
                if _sha256_file(Path(starting.path)) != starting.sha256:
                    return None
                return tone.measure_image(Path(starting.path))
            except (OSError, ValueError):
                return None

        return tones.plan(
            enabled=enabled, opening=opening, lighting_requested=bool(getattr(direction, "lighting_requested", False)),
            previous=previous, previous_revision=previous_revision,
            measure_start=lambda: tone.measure_image(Path(image)), measure_upload=measure_upload,
        )  # fmt: skip

    def record_model_launch(self, director_bundle_id: str, gpu_bundle_id: str, report: Mapping[str, Any]) -> dict:
        """Persist this launch's model selection (S11) and keep it, with the last-known-good, for diagnostics.

        The last-known-good bundle set is the newest earlier launch whose services started.
        """
        with self._lock:
            previous = self.store.last_model_launch()
            launch_id = self.store.record_model_launch(director_bundle_id, gpu_bundle_id, report)
        lkg = None
        if previous is not None:
            lkg = {k: previous[k] for k in ("launch_id", "started_at", "director_bundle_id", "gpu_bundle_id")}
            lkg["director_changed"] = previous["director_bundle_id"] != director_bundle_id
            lkg["gpu_changed"] = previous["gpu_bundle_id"] != gpu_bundle_id
        self.models = {**report, "launch_id": launch_id, "last_known_good": lkg}
        return self.models

    @property
    def closed(self) -> bool:
        return self._closed

    # -- playback leases and media reclaim (S12; persisted through the single writer) -------

    def playback_heartbeat(self, holder: str, media: Sequence[str], ttl_s: float) -> list[Lease]:
        """Renew ``holder``'s browser leases (journaled; raises ValueError over the limits)."""
        with self._lock:
            self._check_open()
            held = self.leases.heartbeat(holder, media, ttl_s)
            self._journal_leases(holder, held)
            return held

    def playback_release(self, holder: str, media: Sequence[str] | None = None) -> list[Lease]:
        with self._lock:
            self._check_open()
            held = self.leases.release(holder, media)
            self._journal_leases(holder, held)
            if self._deleted_pending:  # post-S13 X1: deleted media a lease kept goes as soon as the lease ends
                self._collect("lease released")
                self._deleted_pending = self._still_retiring(self._deleted_pending)
            return held

    def _journal_leases(self, holder: str, held: Sequence[Lease]) -> None:
        rows = [(lease.media_id, asset_for_media(lease.media_id) or "", iso_utc(lease.deadline)) for lease in held]
        self.store.save_browser_leases(holder, rows, iso_utc(self.leases.now()))

    def media_hidden(self, media_id: str) -> bool:
        """True for media the reclaimer retired (never served, even while a removal is deferred)."""
        return media_id in self.reclaimer.hidden

    def collect_media(self, trigger: str = "manual") -> dict[str, Any] | None:
        """Run the reclaimer now (normally it runs after publishes/epoch changes and on a timer)."""
        with self._lock:
            if self._closed:
                return None
            return self._collect(trigger)

    def media_status(self) -> dict[str, Any]:
        """Diagnostics: the managed media tree, the startup reconciliation and the last run."""
        return {
            "ceiling_bytes": self.reclaimer.ceiling_bytes,
            "target_bytes": self.reclaimer.target_bytes,
            "runs": self.reclaimer.runs,
            "reclaimed_total": dict(self.reclaimer.reclaimed_total),
            "leases": {"browser_assets": len(self.leases.leased_assets()), "startup": self.lease_reconciliation},
            "startup": self.gc_startup,
            "last": self.gc_last,
            "scene": None if self.gc_last is None else self.gc_last.get("scene"),
        }

    def scene_bundle_ids(self) -> list[str]:
        """Every bundle of the current scene, oldest first: all of them stay playable."""
        with self._lock:
            epoch = self._coordinator.snapshot().epoch
            return self.store.epoch_bundles(epoch) if epoch else []

    # -- the timeline (post-S13 D7): every scene, read-only -------------------------------------

    def scene_list(self) -> list[tuple[SessionRow, str]]:
        """Every scene epoch, oldest first, with the time it started (earlier scenes are view-only)."""
        return self.store.scene_list()

    def scene_session(self, epoch: int) -> SessionRow | None:
        return self.store.session(epoch)

    def scene_records(self, epoch: int | None = None, limit: int | None = None) -> tuple[SessionRecord, ...]:
        """The session records of one scene (``None``: of every scene; the newest ``limit``), oldest first."""
        return self.store.records(epoch=epoch, limit=limit)

    # -- deleting scenes, segments and history (post-S13 X1) --------------------------------------------

    def delete_preview(self, kind: str, *, epoch: int | None = None, slot: int | None = None,
                       revision: int | None = None) -> dict[str, Any]:  # fmt: skip
        """What a delete would remove (counts, size, what is in use now); nothing changes. Raises ``KeyError`` (no such
        scene, segment or entry) or ``SubmissionRejected`` (it cannot be deleted, or not now)."""
        with self._lock:
            self._check_open()
            event = self._delete_event(kind, epoch=epoch, slot=slot, revision=revision)
            plan = event.deletion
            snap = self._coordinator.snapshot()
            live = snap.epoch if snap.epoch_status is not EpochStatus.NONE else None
            touches_live = live is not None and (live in plan.epochs or plan.epoch == live)
            ends_live = live is not None and live in plan.epochs
            blocked = None
            waiting = self._waiting(snap)
            if ends_live and self._scene_making(snap, waiting):  # post-S13 W2: the waiting directions go with it
                blocked = "Something of this scene is being made: delete it after it is published or has failed."
            elif touches_live and plan.kind in (DELETE_SCENE, DELETE_SEGMENT, DELETE_ALL) and self._scene_busy(snap):
                blocked = ("Something of this scene is queued or being made: delete it after it is published or has "
                           "failed.")  # fmt: skip
            clears = len({(r.part or {}).get("direction", r.revision) for r in snap.records if r.revision in waiting})
            held = self._in_use(plan.assets)
        sizes = self._asset_sizes(plan)
        return {**plan.counts(), "files": len(sizes), "bytes": sum(sizes.values()), "epochs": list(plan.epochs),
                "target": plan.target, "live": touches_live,
                "ends_scene": ends_live, "blocked": blocked, "clears_waiting": clears if ends_live else 0,
                "in_use": {"files": len(held), "bytes": sum(sizes.get(a, 0) for a in held)}}  # fmt: skip

    def delete(self, kind: str, *, epoch: int | None = None, slot: int | None = None,
               revision: int | None = None) -> dict[str, Any]:  # fmt: skip
        """Delete a scene, a segment (and every later one of its scene), a history entry or take, or every scene.

        One SQLite transaction removes the rows and marks the media ``retiring``; the reclaimer then removes the files
        at once, except what a lease or a running job keeps (removed as soon as that ends). Raises ``KeyError`` /
        ``SubmissionRejected`` with nothing changed. Returns what went.
        """
        with self._lock:
            self._check_open()
            event = self._delete_event(kind, epoch=epoch, slot=slot, revision=revision)
            sizes = self._asset_sizes(event.deletion)
            event = dataclasses.replace(event, deletion=dataclasses.replace(event.deletion, bytes=sum(sizes.values()),
                                                                            files=len(sizes)))  # fmt: skip
            step = self._deliver(event)  # validated, committed in one transaction, then the reclaimer runs
            deletion = step.deletion
            assert deletion is not None
            states = {row["id"]: row["state"] for row in self.store.assets() if row["id"] in set(deletion.assets)}
            deferred = {a for a, state in states.items() if state == "retiring"}
            self._deleted_pending |= deferred
            sheets = self._remove_sheets(deletion.sheet_keys)
            if deletion.ends_live:
                self._scene_model = None
                self._scene_hold = end_hold.SCENE_DEFAULT
                self._prepare_klein = None
            snap = self._coordinator.snapshot()
        if deletion.ends_live:
            self._release_stills("the scene was deleted")
        freed = [a for a in deletion.assets if a not in deferred]
        return {
            **deletion.counts(), "epochs": list(deletion.epochs), "target": deletion.target,
            "ended_scene": deletion.ends_live, "bundle_ids": list(deletion.bundle_ids),
            "head_bundle_id": snap.head_bundle_id if snap.epoch_status is not EpochStatus.NONE else None,
            "freed": {"files": len(freed) + sheets[0], "bytes": sum(sizes.get(a, 0) for a in freed) + sheets[1]},
            "deferred": {"files": len(deferred), "bytes": sum(sizes.get(a, 0) for a in deferred)},
        }  # fmt: skip

    def _scene_busy(self, snap: SceneSnapshot) -> bool:
        """Anything of the live scene is queued or rendering (the coordinator decides; this explains it first)."""
        open_records = any(r.epoch == snap.epoch and r.status not in TERMINAL_PHASES for r in snap.records)
        return snap.active is not None or snap.pending_revision is not None or snap.director_busy or open_records

    @staticmethod
    def _waiting(snap: SceneSnapshot) -> set[int]:
        """Post-S13 W2: the waiting revisions (the queue), never the one rendering."""
        return {r for r in (snap.pending_revision, *snap.queued_revisions) if r is not None}

    @staticmethod
    def _scene_making(snap: SceneSnapshot, waiting: set[int]) -> bool:
        """Post-S13 W2: something of the live scene is being made (its opening, a render); waiting directions alone
        are cleared when the whole scene is deleted (the coordinator decides; this explains it first)."""
        making = [r for r in snap.records
                  if r.epoch == snap.epoch and r.status not in TERMINAL_PHASES and r.revision not in waiting]
        return (snap.active is not None and not snap.active.stale) or bool(making)

    def _delete_event(self, kind: str, *, epoch: int | None, slot: int | None, revision: int | None) -> HistoryDeleted:
        """The planned delete (inside the lock): the rows and media it removes and, for a segment, the head it falls
        back to. Raises ``KeyError`` / ``SubmissionRejected``."""
        at = self._clock()
        if kind == DELETE_ALL:
            epochs = [row.epoch for row, _ in self.store.scene_list()]
            if not epochs:
                raise SubmissionRejected("there are no scenes to delete")
            return HistoryDeleted(self.store.plan_scenes(epochs, DELETE_ALL), at=at)
        if kind == DELETE_SCENE:
            if epoch is None:
                raise KeyError("no scene given")
            return HistoryDeleted(self.store.plan_scenes([int(epoch)]), at=at)
        if kind == DELETE_SEGMENT:
            if epoch is None or slot is None:
                raise KeyError("no segment given")
            return self._segment_event(int(epoch), int(slot), at)
        if kind in (DELETE_ENTRY, DELETE_TAKE):
            if revision is None:
                raise KeyError("no history entry given")
            return self._entry_event(int(revision), at)
        raise SubmissionRejected(f"unknown delete {kind!r}")

    def _segment_event(self, epoch: int, slot: int, at: float) -> HistoryDeleted:
        session = self.store.session(epoch)
        slots = self.store.segment_slots(epoch)
        if session is None or slot not in slots:
            raise KeyError(f"segment {slot} is not part of scene {epoch}")
        index = slots.index(slot)
        if index == 0:  # the opening segment (or the starting image): the whole scene goes
            return HistoryDeleted(dataclasses.replace(self.store.plan_scenes([epoch]), target=slot), at=at)
        plan = self.store.plan_segment(epoch, slot)
        records = self._slots(epoch)
        previous = next(r for r in records if r.slot_id == slots[index - 1])
        snap = self._coordinator.snapshot()
        live = snap.epoch_status is not EpochStatus.NONE and snap.epoch == epoch
        context = self.store.context_after_slot(epoch, previous.slot_id, previous.result.next_anchor_sha256)
        if live:
            head = self._committed_anchor(previous)  # raises SubmissionRejected when its media does not verify
            if context is None:
                raise SubmissionRejected("the director context after the previous segment is not stored: the segments "
                                         "cannot be deleted")  # fmt: skip
            reference, note = self._reference_before(context, records, previous)
        else:  # an earlier scene: its stored head is rewritten (it is never resumed; its media need not verify)
            try:
                head = self._committed_anchor(previous)
            except SubmissionRejected:
                result = previous.result
                assert result.bundle_id is not None and result.next_anchor_id and result.next_anchor_sha256
                path = os.path.realpath(Path(self.media.published_root) / result.bundle_id / "anchor.png")
                head = AnchorInfo(result.next_anchor_id, result.next_anchor_sha256, path, previous.revision,
                                  "upload" if previous.kind is RevisionKind.LITERAL_ANCHOR else "render_last_frame")
            context = context or SceneContext(epoch=epoch, anchor_revision=previous.revision)
            reference, note = None, None
        return HistoryDeleted(plan, head, previous, context, reference, note, at)

    def _entry_event(self, revision: int, at: float) -> HistoryDeleted:
        record = self.store.load_record(revision)
        session = None if record is None else self.store.session(record.epoch)
        if record is None or session is None:
            raise KeyError(f"no history entry {revision}")
        if record.status not in TERMINAL_PHASES:
            raise SubmissionRejected("this entry is still queued or being made: it can be deleted once it is "
                                     "published or has failed")  # fmt: skip
        opening = record.slot is None and record.revision == session.opening_revision
        if record.status is not Phase.PUBLISHED or not record.result.bundle_id:
            if opening:  # the scene never opened from it: deleting it deletes the scene
                return HistoryDeleted(dataclasses.replace(self.store.plan_scenes([record.epoch]), target=revision),
                                      at=at)  # fmt: skip
            return HistoryDeleted(self.store.plan_revision(revision), at=at)
        active = self.store.active_takes(record.epoch).get(record.slot_id, record.slot_id)
        if record.revision == active:
            what = "the scene" if record.slot_id == session.opening_revision else "its segment"
            raise SubmissionRejected(f"this is the take that plays: delete {what} instead (a segment goes with every "
                                     "later segment of its scene)")  # fmt: skip
        snap = self._coordinator.snapshot()
        if snap.epoch_status is not EpochStatus.NONE and snap.epoch == record.epoch:
            reference = snap.reference_anchor
            if (reference is not None and Path(reference.path).parent.name == record.result.bundle_id) or \
                    snap.context.appearance_revision == record.revision:  # fmt: skip
                raise SubmissionRejected("this take's last frame is the scene's reference frame (a requested change "
                                         "of look): it cannot be deleted while it is")  # fmt: skip
        return HistoryDeleted(self.store.plan_revision(revision), at=at)

    def _asset_sizes(self, plan: Deletion) -> dict[str, int]:
        """Bytes on disk of each asset the plan removes (with a bundle's end still); absent: not on disk."""
        rows = {row["id"]: row for row in self.store.assets() if row["id"] in set(plan.assets)}
        sizes: dict[str, int] = {}
        for asset_id, row in rows.items():
            try:
                path = self.store.roots.path(row["path"])
            except ValueError:
                continue
            if os.path.lexists(path):
                sizes[asset_id] = tree_bytes(path)
                if asset_id.startswith("bundle:"):
                    sizes[asset_id] += tree_bytes(self._hold_stills.root / asset_id.partition(":")[2])
        return sizes

    def _in_use(self, assets: Sequence[str]) -> set[str]:
        """The assets a browser lease (playing, exporting) or a running job keeps now."""
        kept = set(self.leases.leased_assets())
        for _, paths in self._effect_inputs.values():
            kept.update(a for a in (self.reclaimer.asset_of(p) for p in paths) if a is not None)
        return set(assets) & kept

    def _still_retiring(self, assets: set[str]) -> set[str]:
        return {row["id"] for row in self.store.assets("retiring") if row["id"] in assets
                and str(row.get("note") or "").startswith(USER_DELETED_NOTE)}  # fmt: skip

    def _remove_sheets(self, keys: Sequence[str]) -> tuple[int, int]:
        """Remove composed reference sheets only deleted revisions used (the media root's sheet cache); never while a
        render runs (it may read one). Returns (files, bytes)."""
        if not keys or self._coordinator.snapshot().active is not None:
            return 0, 0
        root = Path(self._sheets.root)
        files = size = 0
        for key in keys:
            if not re.fullmatch(r"[0-9a-f]{32}", key):
                continue
            path = root / f"{key}.png"
            try:
                if path.is_symlink() or not path.is_file():
                    continue
                n = path.stat().st_size
                path.unlink()
            except OSError:
                continue  # in use or gone: the cache prunes it later
            files, size = files + 1, size + n
        return files, size

    def _holds(self) -> tuple[dict[str, list[str]], set[str], list[tuple[str, str]]]:
        """Browser leases + server holds: (asset -> holders, in-flight staging, server rows)."""
        snap = self._coordinator.snapshot()
        server: list[tuple[str, str]] = []
        staging: set[str] = set()

        def hold(role: str, path_or_asset: str | None, *, asset: bool = False) -> None:
            if not path_or_asset:
                return
            asset_id = path_or_asset if asset else self.reclaimer.asset_of(path_or_asset)
            if asset_id is None:
                return
            if asset_id.startswith("staging:"):
                staging.add(asset_id.partition(":")[2])
            server.append((f"server:{role}", asset_id))

        if snap.head_bundle_id:
            hold("head", f"bundle:{snap.head_bundle_id}", asset=True)
        if snap.epoch:
            # Post-S13 E: every segment of the current scene stays, whatever it adds up to, so that
            # the scene can be replayed from its first segment (Repeat scene). Post-S13 R1: so does every other take
            # of its segments (the history lists them and can switch back to any of them).
            active = set(self.store.epoch_bundles(snap.epoch))
            for bundle_id in self.store.epoch_take_bundles(snap.epoch):
                hold("scene" if bundle_id in active else "take", f"bundle:{bundle_id}", asset=True)
        if snap.head_anchor is not None:
            hold("head-anchor", snap.head_anchor.path)
        if snap.reference_anchor is not None:
            hold("reference", snap.reference_anchor.path)  # the scene's reference frame (post-S13 D5c)
        if snap.preview is not None:
            hold("epoch-upload", snap.preview.path)  # the current epoch's starting image (preview / literal A0)
        for reference in snap.references:  # the scene's reference images, for the scene's life (post-S13 I4)
            if reference.status != refs.STATUS_MISSING:
                hold("reference-image", reference.path)
        if snap.epoch:
            opening = self.store.epoch_opening_bundle(snap.epoch)
            if opening:
                hold("a0", f"bundle:{opening}", asset=True)  # the current epoch's canonical A0 bundle
        if snap.active is not None:
            hold("job", f"staging:{snap.active.job_id}", asset=True)
        for role, paths in self._effect_inputs.values():
            for path in paths:
                hold(role, path)
        holders: dict[str, list[str]] = {}
        for asset_id, browsers in self.leases.leased_assets().items():
            holders.setdefault(asset_id, []).extend(browsers)
        for holder, asset_id in server:
            if holder not in holders.setdefault(asset_id, []):
                holders[asset_id].append(holder)
        return holders, staging, sorted(set(server))

    def _collect(self, trigger: str, *, startup: bool = False) -> dict[str, Any] | None:
        """One reclaimer run inside the critical section (the caller holds the lock)."""
        try:
            holders, staging, server = self._holds()
            if tuple(server) != self._server_holds:
                self.store.save_server_holds(server)
                self._server_holds = tuple(server)
            report = self.reclaimer.run(Holds(holders, frozenset(staging)), trigger=trigger, startup=startup)
            report["scene"] = self._scene_media()
            # Post-S13 H1: a segment's end still lives as long as its media (bundle or staging), or its job runs.
            active = self._coordinator.snapshot().active
            report["hold_stills_removed"] = len(self._hold_stills.prune(
                {*staging, *([] if active is None else [active.job_id])}))  # fmt: skip
        except Exception as exc:  # noqa: BLE001 - a reclaimer defect never stops the scene; surfaced
            self.faults.append(f"media reclaimer ({trigger}): {type(exc).__name__}: {exc}"[:1000])
            return None
        self.gc_last = report
        return report

    def _scene_media(self) -> dict[str, Any]:
        """How much the current scene holds; one above the cap stays complete and is reported."""
        bundles = self.scene_bundle_ids()
        scene_bytes = sum(tree_bytes(self.media.published_root / bundle_id) for bundle_id in bundles)
        over = scene_bytes > self.reclaimer.ceiling_bytes
        if over and not self._scene_over_ceiling:
            logging.getLogger("i_am_the_director_now.media").warning(
                "the current scene holds %d bytes in %d segments, above the %d byte media cap; "
                "every segment is kept so that the whole scene stays playable",
                scene_bytes, len(bundles), self.reclaimer.ceiling_bytes,
            )  # fmt: skip
        self._scene_over_ceiling = over
        return {"bundles": len(bundles), "bytes": scene_bytes, "ceiling_bytes": self.reclaimer.ceiling_bytes,
                "over_ceiling": over}  # fmt: skip

    def _gc_loop(self, interval_s: float) -> None:
        while not self._gc_stop.wait(interval_s):
            with self._lock:
                if self._closed:
                    return
                self._collect("timer")
                if self._deleted_pending:
                    self._deleted_pending = self._still_retiring(self._deleted_pending)

    def _hold_inputs(self, effect: Effect) -> None:
        """Server holds for what a dispatched effect reads or writes, until it is done."""
        if isinstance(effect, StartOpeningDirection):
            entry = ("director", (effect.image_path, *(r.path for r in effect.references)))
        elif isinstance(effect, StartContinuationDirection):
            starting = () if effect.starting_image is None else (effect.starting_image,)
            entry = ("director", (effect.anchor.path, *(r.path for r in effect.references), *starting))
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
            self._effect_inputs.pop(getattr(effect, "effect_id", -1), None)
        self._maybe_prepare()  # post-S13 W1: early work waits for the GPU to become idle

    # -- early GPU work (post-S13 W1) ------------------------------------------------------------------------------

    def _next_scene_bundle(self) -> str:
        """The bundle a scene started now would render on (I8's choice; the official files are checked)."""
        return self._choose_scene_model().bundle_id

    def _settings_intent(self) -> tuple[str, str] | None:
        """After an identity-hold change: the bundle the next render will need, i.e. the next scene's when the change
        applies to the next scene (Ingredients), else the current scene's (MSR: from the next segment)."""
        if self.hold_bundles is None:
            return None
        view = self.identity_hold_view()
        if view.get("applies_to") == "the next scene" or not self._coordinator.snapshot().epoch:
            return (self._render_target(self._next_scene_bundle(), scene=False),
                    "identity hold changed for the next scene")  # fmt: skip
        return self._render_target(self._scene_target()), "identity hold changed from the next segment"

    def prepare_next_scene(self, preparing: bool, *, hold: bool = False, size: tuple[int, int] | None = None
                           ) -> dict[str, Any]:  # fmt: skip
        """The page opened (``preparing``) or closed the starting-image panel: while it is open the idle worker serves
        the next scene's bundle (and klein loads when its Hold choice is on); closed without starting, the current
        scene's bundle again (and a klein loaded only for the next scene is released). Returns :meth:`gpu_view`."""
        self._check_open()
        if not isinstance(preparing, bool) or not isinstance(hold, bool):
            raise SubmissionRejected("preparing and hold are on or off")
        snap = self._coordinator.snapshot()
        if size is None:
            size = (snap.profile.width, snap.profile.height)
        width, height = recipe.check_size(*size)
        with self._lock:
            was_for_next = self._next_scene_hold
            self._next_scene_hold = preparing and hold
            scene_hold = self._scene_hold and bool(snap.epoch)
        if was_for_next and not (preparing and hold) and not scene_hold:  # a klein loaded only for the next scene
            with self._lock:
                self._prepare_klein = None
            self._release_stills("the new scene's Hold choice was withdrawn")
        if preparing:
            bundle = ((self._render_target(self._next_scene_bundle(), scene=False), "the starting-image panel is open")
                      if self.hold_bundles else None)  # fmt: skip
            self._intend(bundle=bundle, klein=(width, height, "the new scene's Hold choice is on") if hold else None)
        else:
            bundle = None
            if self.hold_bundles is not None and snap.epoch:
                bundle = (self._render_target(self._scene_target()), "the starting-image panel closed")
            self._intend(bundle=bundle)
        return self.gpu_view()

    def _intend(self, *, bundle: tuple[str, str] | None = None, klein: tuple[int, int, str] | None = None) -> None:
        """Record early work (a newer intent replaces an older one) and start it when nothing blocks it."""
        with self._lock:
            if self._closed:
                return
            if bundle is not None:
                self._prepare_bundle = bundle
            if klein is not None:
                self._prepare_klein = klein
        self._maybe_prepare()

    def _prepare_blockers(self) -> tuple[str | None, str | None]:
        """Why the outstanding bundle switch and klein preload cannot run now (None: it can, or there is none).

        Never while a GPU transaction runs or other GPU work waits, nor while renders are paused. A switch runs while
        nothing renders; to another bundle than the one new work of the current scene uses, only while nothing of it
        is in flight (never under a scene that is still rendering); never while a worker is still starting. klein
        loads only beside a ready worker that is not warming up, after any outstanding switch."""
        with self._lock:
            if self._closed:
                return "closed", "closed"
            bundle, klein, paused = self._prepare_bundle, self._prepare_klein, self._renders_paused
            snap = self._coordinator.snapshot()
        if paused:
            return "paused", "paused"
        if snap.active is not None or self._gpu_lane.pending():
            return "busy", "busy"
        status = getattr(self.renderer, "status", None)
        state = status().state if status is not None else None
        why_bundle = None
        if bundle is None:
            why_bundle = "none"
        elif state == "starting":
            why_bundle = "starting"
        elif bundle[0] != snap.gpu_bundle_id and (snap.pending_revision is not None or snap.director_busy
                                                  or snap.queued_revisions):
            why_bundle = "the scene is rendering"
        why_klein = None
        if klein is None:
            why_klein = "none"
        elif bundle is not None:
            why_klein = "a switch comes first"
        else:
            serving = getattr(self.renderer, "serving", lambda: None)()
            warming = getattr(self.renderer, "warming", lambda: False)()
            if serving is None or state == "starting":
                why_klein = "no ready worker"
            elif warming:
                why_klein = "the worker is warming up"
        return why_bundle, why_klein

    def _maybe_prepare(self) -> None:
        why_bundle, why_klein = self._prepare_blockers()
        if why_bundle is not None and why_klein is not None:
            return
        with self._lock:
            if self._prepare_queued or self._closed:
                return
            self._prepare_queued = True
        self._gpu_lane.put(_PrepareGpu())

    def _run_prepare(self) -> None:
        """On the GPU lane: the bundle switch, then klein, each if nothing blocks it (else it waits for a trigger)."""
        with self._lock:
            self._prepare_queued = False
        why_bundle, why_klein = self._prepare_blockers()
        if why_bundle is None:
            with self._lock:
                target, reason = self._prepare_bundle  # type: ignore[misc]
                self._prepare_bundle = None
            self._prepare_switch(target, reason)
            return  # klein waits for the new worker's warm-up (its report triggers the next round)
        if why_klein is None:
            with self._lock:
                width, height, reason = self._prepare_klein  # type: ignore[misc]
                self._prepare_klein = None
            self._prepare_still(width, height, reason)

    def _prepare_switch(self, target: str, reason: str) -> None:
        serving = getattr(self.renderer, "serving", lambda: None)()
        switch = getattr(self.renderer, "switch_to", None)
        official = None if self.hold_bundles is None else self.hold_bundles.get(refs.MECHANISM_INGREDIENTS)
        # Post-S13 L1: a bundle with a cast's identity LoRAs counts as its base here. Only I8's model change switches
        # early; a cast change waits for the render that needs it (the next scene's cast is not known yet).
        bases = tuple(bindings.cast_of(self.cast_bundles, b)[0] if b is not None else None for b in (serving, target))
        if serving is None or serving == target or switch is None or official not in bases:
            # Nothing to switch: a worker that is not running starts with the next render, as before, and every other
            # switch (MSR's identity hold, from the next segment) stays the GPU client's own, inside its render (I5b).
            return
        row: dict[str, Any] = {"kind": "switch", "from": serving, "to": target, "reason": reason, "at": time.time()}
        started = self._clock()
        self._set_activity(GPU_SWITCHING)
        try:
            if serving is not None:
                self._release_stills("the video model is switching")  # klein out before the worker restarts (H1)
            switch(target)
            row["ms"] = self._elapsed(started)
        except Exception as exc:  # noqa: BLE001 - the next render switches (or starts) the worker itself
            row["error"] = clip_error(f"{type(exc).__name__}: {exc}")
            _startup_log.warning("early GPU bundle switch failed (the next render switches): %s", row["error"])
        finally:
            self._set_activity(None)
        with self._lock:
            self.prepared.append(row)
        _startup_log.info("early GPU bundle switch %s -> %s (%s): %s", serving, target, reason,
                          row.get("error") or f"{row.get('ms')} ms")  # fmt: skip

    def _prepare_still(self, width: int, height: int, reason: str) -> None:
        from i_am_the_director_now.imagegen.still import StillUnavailable

        if self.stills is None or self._klein_excluded():
            return
        model, _ = self.stills.model()
        if model is None:
            return
        row: dict[str, Any] = {"kind": "klein", "reason": reason, "size": [width, height], "at": time.time()}
        job_id = f"preload_{uuid.uuid4().hex[:12]}"
        started = self._clock()
        self._set_activity(GPU_LOADING_IMAGE)
        try:
            made = self.stills.preload(width, height, self._hold_stills.work_dir(job_id))
            row.update(residency=made.residency, load_s=made.load_s, figures=made.figures, ms=self._elapsed(started))
        except StillUnavailable as exc:
            row.update(released=exc.code, detail=str(exc), figures=exc.figures)
        except Exception as exc:  # noqa: BLE001 - the held direction loads it itself (or releases the hold)
            row["error"] = clip_error(f"{type(exc).__name__}: {exc}")
        finally:
            self._hold_stills.discard_work(job_id)
            self._set_activity(None)
        with self._lock:
            self.prepared.append(row)
        _startup_log.info("early image-model load (%s): %s", reason,
                          row.get("error") or row.get("released") or row.get("residency"))  # fmt: skip

    def _klein_excluded(self) -> bool:
        """True when the scene klein would load for cannot hold (identity hold active: the holds exclude each other)."""
        with self._lock:
            for_next = self._next_scene_hold
            enabled = self._identity_hold
            model = self._scene_model
        mechanism = self._mechanism() if enabled else None
        if for_next:  # the next scene: Ingredients (its own bundle) or MSR would be active
            return mechanism is not None
        return (model is not None and model.ingredients) or mechanism == refs.MECHANISM_MSR

    def _set_activity(self, activity: str | None) -> None:
        with self._lock:
            self._gpu_activity = activity
        self._gpu_changed()

    def _worker_changed(self) -> None:
        """The GPU client's observer (its reader thread): a warm-up report arrived."""
        self._gpu_changed()
        self._maybe_prepare()

    def _gpu_indicator_now(self) -> str | None:
        with self._lock:
            activity = self._gpu_activity
        if activity is not None:
            return activity
        warming = getattr(self.renderer, "warming", None)
        return GPU_WARMING if warming is not None and warming() else None

    def _gpu_changed(self) -> None:
        """Tell the page when the indicator changes (``gpu.worker``: it re-reads the state)."""
        indicator = self._gpu_indicator_now()
        with self._lock:
            if indicator == self._gpu_indicator or self._closed:
                return
            self._gpu_indicator = indicator
        try:
            self._deliver(GpuWorkerObserved(indicator or "ready", self._clock()))
        except Exception as exc:  # noqa: BLE001 - display only
            self._fault(f"gpu indicator: {type(exc).__name__}: {exc}"[:1000])

    def wait_prepared(self, timeout_s: float) -> None:
        """Block until no early GPU work is queued or running and no bundle switch is outstanding (tests, harnesses)."""
        with self._changed:
            ok = self._changed.wait_for(lambda: self._closed or (not self._prepare_queued and self._gpu_activity is None
                                                                  and self._prepare_bundle is None), timeout_s)  # fmt: skip
        if not ok:
            raise TimeoutError(f"early GPU work still outstanding after {timeout_s:g}s: {self.gpu_view()}")

    def gpu_view(self) -> dict[str, Any]:
        """What the page shows of the GPU lane's early work (post-S13 W1): ``indicator`` (warming_up | switching |
        loading_image_model | None) and its words, the running worker's warm-up and bundle, and the last early action."""
        indicator = self._gpu_indicator_now()
        view = getattr(self.renderer, "warm_up_view", None)
        warm = view() if view is not None else None
        with self._lock:
            last = self.prepared[-1] if self.prepared else None
            outstanding = {"bundle": None if self._prepare_bundle is None else self._prepare_bundle[0],
                           "klein": self._prepare_klein is not None}  # fmt: skip
        return {"indicator": indicator, "label": GPU_LABELS.get(indicator) if indicator else None,
                "warm_up": warm, "serving": getattr(self.renderer, "serving", lambda: None)(),
                "outstanding": outstanding, "last": last,
                "recovery": self.recovery_view()}  # fmt: skip

    # -- lifecycle ------------------------------------------------------------------

    # -- actor LoRA training (post-S13 L1b): the training job's host -----------------------------------------------

    def _check_renders(self) -> None:
        with self._lock:
            paused = self._renders_paused
        if paused:
            raise SubmissionRejected(paused)

    @property
    def renders_paused(self) -> str | None:
        """Why new renders are refused now (a LoRA trains), or None."""
        with self._lock:
            return self._renders_paused

    def training_busy_reason(self) -> str | None:
        """None when a GPU job - a LoRA training or (post-S13 L1c) a reference sheet - can start now, else why not
        (user-facing). The two jobs exclude each other: each needs the GPU the worker gives up."""
        if self.training is not None and self.training.running:
            return "an actor's LoRA is training; wait for it to finish"
        if self.sheets is not None and self.sheets.running:
            return "a reference sheet is being made; wait for it to finish"
        if self.start_images is not None and self.start_images.running:  # post-S13 S1
            return "a starting image is being made; wait for it to finish"
        return self._renders_busy_reason()

    def _renders_busy_reason(self) -> str | None:
        if self._closed:
            return "the app is stopping"
        snap = self.snapshot()
        if snap.active is not None or snap.pending_revision is not None or snap.director_busy:
            return "a segment is being made; start this when it is published"
        if snap.queued_revisions:  # post-S13 W2: directions wait (behind a failed one): they would render meanwhile
            return "directions are waiting in the queue; start this when they are made, or clear the queue"
        return None

    def pause_renders(self, reason: str) -> None:
        """Refuse new scenes and directions with ``reason`` until :meth:`resume_renders` (nothing in flight; one GPU
        job at a time holds the pause)."""
        with self._lock:
            self._check_open()
            if self._renders_paused:
                raise SubmissionRejected(f"another GPU job holds the GPU: {self._renders_paused}")
            busy = self._renders_busy_reason()
            if busy:
                raise SubmissionRejected(busy)
            self._renders_paused = reason

    def resume_renders(self) -> None:
        with self._lock:
            self._renders_paused = None
        self._maybe_prepare()  # post-S13 C2a: early work recorded while paused runs now (if nothing blocks it)

    def stop_renderer(self, timeout_s: float = GPU_HANDOFF_WAIT_S) -> dict[str, Any]:
        """Hand the GPU over (post-S13 C2a, the Owner's rule): with renders paused, let early GPU work in flight (an
        I8 switch, a klein preload) end - none starts while paused - then release klein and stop the GPU worker (its
        VRAM and host RAM go to the trainer or the sheet); the next start loads it again (and warms it). Returns what
        was released."""
        with self._changed:
            idle = self._changed.wait_for(lambda: self._closed or (not self._prepare_queued and self._gpu_activity is None),
                                          timeout_s)  # fmt: skip
        resident = getattr(self.stills, "resident", False)
        klein = bool(resident() if callable(resident) else resident)
        self._release_stills("rendering is paused for a reference sheet or a training")
        serving = getattr(self.renderer, "serving", lambda: None)()
        status = getattr(self.renderer, "status", None)
        stop = getattr(self.renderer, "stop", None)
        if stop is not None:
            stop()
        state = status().state if status is not None else None
        return {"early_work_idle": idle, "klein_released": klein, "worker_bundle": serving, "worker_state": state}

    def restart_renderer(self) -> str | None:
        """Start the GPU worker again on the same models (post-S13 L1c, after a reference sheet); None, or why it did
        not start (logged; the next render starts it lazily)."""
        self._check_open()
        start = getattr(self.renderer, "start", None)
        if start is None:
            return None
        try:
            start(switch=True)
        except Exception as exc:  # noqa: BLE001 - the next render starts the worker lazily
            error = str(exc).splitlines()[0][:300] if str(exc) else type(exc).__name__
            _startup_log.warning("GPU worker restart after a reference sheet failed (the next render retries): %s", error)
            return error
        return None

    def reload_models(self) -> dict[str, Any]:
        """Re-select the GPU models (a trained LoRA joined the trained-LoRA folder) and start the worker on them.

        The coordinator gets the new bundle id and identity LoRAs (``GpuBundleRequested``: applied while nothing
        renders), the GPU client the bundle and identity-hold variants. A failed worker start is logged and reported
        (``worker_error``): the next render starts it again. Returns ``{"loaded": identity LoRA ids, "worker_error"}``.
        """
        self._check_open()
        if self._reselect is not None:
            selection = self._reselect()
            self._adopt_selection(selection, "after a LoRA trained")
            target = self._scene_target() if self.hold_bundles is not None else selection.bundle_id
            self._deliver(GpuBundleRequested(target, "models re-selected (trained LoRA)", self._clock(),
                                             tuple(self.identity_loras), self._cast_bundles_now()))  # fmt: skip
            select = getattr(self.renderer, "select", None)
            if select is not None and (self.hold_bundles is not None or self.cast_bundles):
                select(self._render_target(target))  # post-S13 L1: with the current scene's cast LoRAs
        start = getattr(self.renderer, "start", None)
        error = None
        if start is not None:
            try:
                start(switch=True)
            except Exception as exc:  # noqa: BLE001 - the next render starts the worker lazily
                error = (str(exc).splitlines()[0][:300] if str(exc) else type(exc).__name__)
                _startup_log.warning("GPU worker restart after training failed (the next render retries): %s", error)
        return {"loaded": [lora.id for lora in self.identity_loras], "worker_error": error}

    def _adopt_selection(self, selection: GpuSelection, why: str, *, keep: bool = False,
                         previous: dict[str, Any] | None = None) -> None:  # fmt: skip
        """Adopt re-selected GPU models: identity LoRAs, identity-hold options and bundles, the plain bundle, and the
        GPU client's bundle and variants (``keep``: the known variants stay known, plus ``previous`` ones, post-S13
        U5)."""
        hold = selection.hold
        with self._lock:
            self.identity_loras = tuple(selection.identity_loras)
            cast = None if hold is None else getattr(hold, "cast_bundles", None)
            if cast is not None or self.cast_bundles is not None:  # post-S13 L1: the new selection's per-cast bundles
                fresh = {b: dict(m) for b, m in (cast or {}).items()}
                self.cast_bundles = {**(self.cast_bundles or {}), **fresh} if keep else fresh
            if hold is not None:
                self.reference_adapter, self.reference_adapter_note = hold.adapter, hold.adapter_note
                self.reference_sheet, self.reference_sheet_note = hold.sheet, hold.sheet_note
                self.hold_bundles = None if hold.hold_bundles is None else dict(hold.hold_bundles)
                self.official_note = hold.official_note
            if self.models is not None and selection.report is not None:
                self.models = {**self.models, "gpu": selection.report.get("gpu"), "reloaded": why}
            self._plain_bundle = selection.bundle_id
            ctx = self.models_context
            if ctx is not None:
                ctx.remember(selection)
                ctx.plain, ctx.adopted_picks, ctx.planned = selection.bundle_id, dict(selection.picks), None
        variants = dict(hold.variants or {}) if hold is not None and hold.variants else {}
        if not variants:  # post-S13 U5: the plain bundle is a variant too, with the picks its worker selects with
            from i_am_the_director_now.models import picks as model_picks

            variants[selection.bundle_id] = ((model_picks.PICKS_ENV, model_picks.to_env(selection.picks)),)
        adopt = getattr(self.renderer, "adopt", None)
        if adopt is not None:
            if keep:
                adopt(selection.bundle_id, {**(previous or {}), **variants}, keep=True)
            else:
                adopt(selection.bundle_id, None if hold is None else hold.variants)

    def _apply_model_picks(self) -> bool:
        """Post-S13 U5: at a scene start, the video-model picks made since the last selection are adopted: the GPU
        models are selected again with them (each slot's chain: the pick, else the first usable candidate, else the
        default) and the scene starts on that bundle (the scene-start switch). A failed selection keeps the current
        models, logged and shown in Models in use. Returns whether a selection was adopted."""
        ctx = self.models_context
        if ctx is None or ctx.reselect is None or not ctx.dirty:
            return False
        previous_plain, previous_picks = self._plain_bundle, dict(ctx.adopted_picks)
        try:
            selection = ctx.reselect()
        except Exception as exc:  # noqa: BLE001 - the scene starts on the current models
            ctx.planned = None
            _startup_log.warning("model picks not applied (the current models stay): %s", str(exc).splitlines()[0][:300])
            return False
        from i_am_the_director_now.models import picks as model_picks

        # A render of the scene still running on the previous plain bundle can switch back to it (its own picks).
        previous = {previous_plain: ((model_picks.PICKS_ENV, model_picks.to_env(previous_picks)),)} \
            if previous_plain and previous_plain != selection.bundle_id else {}  # fmt: skip
        self._adopt_selection(selection, "model picks applied at a scene start", keep=True, previous=previous)
        _startup_log.info("model picks applied at a scene start: GPU bundle %s", selection.bundle_id)
        return True

    def _cast_bundles_now(self) -> dict[str, dict[tuple[str, ...], str]] | None:
        """A copy of the per-cast bundles the runtime knows (post-S13 L1), for the coordinator."""
        with self._lock:
            return None if self.cast_bundles is None else {b: dict(m) for b, m in self.cast_bundles.items()}

    # -- Settings > Models in use (post-S13 U5) ---------------------------------------------------------------------

    def model_picks(self) -> dict[str, str]:
        ctx = self.models_context
        return {} if ctx is None else ctx.picks()

    def set_model_pick(self, key: str, choice: str | None) -> dict[str, Any]:
        """Store (or clear) one pick and say when it applies; a video pick is selected at once (its files checked and
        hashed, so the panel shows the planned files and any fallback), adopted at the next scene start."""
        from i_am_the_director_now.domain import models_in_use as miu

        self._check_open()
        ctx = self.models_context
        if ctx is None:
            raise SubmissionRejected("model picks are not available in this runtime")
        try:
            miu.set_pick(ctx, key, choice)
        except miu.PickRejected as exc:
            raise SubmissionRejected(str(exc)) from None
        if miu.is_video_key(key) and ctx.reselect is not None:
            if ctx.dirty:
                try:
                    planned = ctx.reselect()
                except Exception as exc:  # noqa: BLE001 - shown; the next scene start tries again
                    planned = None
                    _startup_log.warning("model picks: the planned selection failed: %s", str(exc).splitlines()[0][:300])
                ctx.planned = planned
                if planned is not None:
                    ctx.remember(planned)
            else:
                ctx.planned = None
        if miu.is_director_key(key):
            ctx.director_planned = None
        return self.models_in_use()

    def models_in_use(self) -> dict[str, Any] | None:
        """Settings > Models in use: every model component, where it is, its source, what is loaded vs planned, and
        every refusal or fallback (``domain.models_in_use``)."""
        from i_am_the_director_now.domain import models_in_use as miu

        ctx = self.models_context
        if ctx is None:
            return None
        serving = getattr(self.renderer, "serving", None)
        loaded = serving() if serving is not None else None
        with self._lock:
            scene = self._coordinator.snapshot().gpu_bundle_id
            hold_bundles = None if self.hold_bundles is None else dict(self.hold_bundles)
        planned_selection = ctx.planned if ctx.dirty else None
        if planned_selection is not None:
            hold = planned_selection.hold
            plan_holds = None if hold is None or hold.hold_bundles is None else dict(hold.hold_bundles)
            planned_id = self._scene_bundle_with(plan_holds, planned_selection.bundle_id)
        else:
            planned_id = self._scene_bundle_with(hold_bundles, self._plain_bundle)
        # Post-S13 L1b: the planned files with the LoRAs given to no actor fused (every render carries them).
        mapping = (getattr(planned_selection.hold, "cast_bundles", None) if planned_selection is not None
                   else self.cast_bundles) or {}  # fmt: skip
        loaded_ids = [lora.id for lora in (planned_selection.identity_loras if planned_selection is not None
                                           else self.identity_loras)]  # fmt: skip
        person = [lora.id for lora in (planned_selection.identity_loras if planned_selection is not None
                                       else self.identity_loras) if lora.person]  # fmt: skip
        unbound = bindings.fused_lora_ids((), loaded_ids, self._actor_loras_now(), person)
        planned_id = mapping.get(planned_id, {}).get(unbound, planned_id) if unbound else planned_id
        planned = ctx.bundles.get(planned_id) or ctx.bundles.get(ctx.plain)
        bound = {}
        rows = getattr(getattr(self.cast, "rows", None), "actors", None)
        if rows is not None:
            try:
                bound = {a["lora_id"]: a["name"] for a in rows() if a["lora_id"]}
            except Exception:  # noqa: BLE001 - names are a convenience
                bound = {}
        groups = []
        if planned is not None:
            with self._lock:
                hold_on = self._identity_hold
            group = miu.video_group(ctx, planned=planned, loaded_id=loaded, scene_id=scene or None, bound=bound,
                                    cast_bundles=self.cast_bundles,
                                    identity_hold=(hold_on, self._mechanism()))  # W4  # fmt: skip
            if ctx.dirty and planned_selection is None:  # post-S13 A1: the Owner's picks are not in effect
                group["attention"] = [miu.PICKS_NOT_SELECTED]
            groups.append(group)
        picks = ctx.picks()
        director_plan = None
        if ctx.director is not None:
            if picks.get("director") != ctx.director.picks.get("director"):
                if ctx.director_planned is None:
                    try:
                        from i_am_the_director_now.models.resolver import select_bundle

                        ctx.director_planned = select_bundle(ctx.settings, "director", disabled=ctx.disabled,
                                                             picks=picks_subset(picks, "director"))  # fmt: skip
                    except Exception:  # noqa: BLE001 - the running one is shown
                        ctx.director_planned = None
                director_plan = ctx.director_planned
            groups.append(miu.director_group(ctx, running=ctx.director, planned=director_plan,
                                             fallback=ctx.director_fallback))  # fmt: skip
        from i_am_the_director_now.imagegen import detect

        found = detect.installed(ctx.settings)
        stills = getattr(self, "stills", None)
        klein = next((m for m in found.models if m.family == "flux2-klein"), None) if stills is not None else None
        groups.append(miu.image_group(ctx, found, miu.picks_module.subset(picks, miu.is_image_key), klein))
        groups.append(miu.helper_group(ctx))
        from i_am_the_director_now.models.overrides import unknown_entries

        unassigned = [r.to_json() for r in unknown_entries(ctx.settings.models_overrides_dir)]
        moves = miu.moves_of(groups)
        for item in (*found.models, *found.loras):  # every folder of the old layout, used or not
            entry = {"from": item.where, "to": item.move_to}
            if item.move_to and entry not in moves:
                moves.append(entry)
        return {"groups": groups, "moves": moves, "picks": picks, "order": miu.ORDER_NOTE,
                "unassigned": unassigned, "disabled": sorted(ctx.disabled)}  # fmt: skip

    def _scene_bundle_with(self, hold_bundles: Mapping[Any, str] | None, plain: str) -> str:
        """The bundle a scene started now renders on, for ``hold_bundles`` (no official-file check: the view's)."""
        if hold_bundles is None:
            return plain
        with self._lock:
            enabled = self._identity_hold
        mechanism = self._mechanism() if enabled else None
        official = hold_bundles.get(refs.MECHANISM_INGREDIENTS)
        if mechanism == refs.MECHANISM_INGREDIENTS and official is not None:
            return official
        bundle = hold_bundles.get(mechanism, hold_bundles[False]) if mechanism else hold_bundles[False]
        return hold_bundles[False] if bundle == official else bundle

    def render_model_notes(self, bundle_id: str) -> dict[str, Any] | None:
        """What a render on ``bundle_id`` records about its model selection (post-S13 U5): the picks and every
        fallback note and "move to" flag (None: nothing to record)."""
        ctx = self.models_context
        bundle = None if ctx is None else ctx.bundles.get(bundle_id)
        if bundle is None:
            return None
        return {"bundle_id": bundle_id, "picks": dict(bundle.picks), "notes": bundle.selection_notes()}

    def close(self, timeout_s: float = 60.0) -> None:
        """Stop accepting work, let each lane finish its current effect, close owned services."""
        if self.training is not None:
            self.training.close()  # a running training's process tree is killed first
        if self.sheets is not None:
            self.sheets.close()  # likewise a reference sheet's render (post-S13 L1c)
        if self.start_images is not None:
            self.start_images.close()  # and a starting image's (post-S13 S1)
        with self._changed:
            self._closed = True
            self._changed.notify_all()
        self._gc_stop.set()
        if self._gc_thread is not None:
            self._gc_thread.join(timeout_s)
        self._director_lane.stop()
        self._gpu_lane.stop()
        for lane in (self._director_lane, self._gpu_lane):
            lane.thread.join(timeout_s)
        self._release_stills("the app is stopping")
        if self.cast is not None:
            self.cast.close()  # its caption thread ends before the director it drafts with
        for close in reversed(self._owned):
            try:
                close()
            except Exception:  # noqa: BLE001 - best effort; each owner logs its own failure
                pass
        with self._lock:
            self.store.close()

    def __enter__(self) -> SceneRuntime:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _fault(self, message: str) -> None:
        with self._changed:
            self.faults.append(message)
            self._changed.notify_all()

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("the scene runtime is closed")

    # -- the single writer ----------------------------------------------------------

    def _deliver(self, event: object) -> Step:
        with self._changed:
            if self._closed and not isinstance(event, (SeedSubmitted, InstructionSubmitted, RedoSubmitted, TakeSelected)):
                return Step((), (), ())
            self._observe_prompt()
            self._observe_actor_loras()  # post-S13 L1b: a LoRA given to an actor or taken away
            step = self._apply(event)
            if self._gc_due is not None and not self._closed:
                # After the step's commit (one transaction) and inside the same critical section:
                # the head the reclaimer sees is the one just committed.
                trigger, self._gc_due = self._gc_due, None
                self._collect(trigger)
            return step

    def refresh_prompts(self) -> None:
        """Observe the editable prompts now (after a Settings change); they apply to work created next."""
        with self._changed:
            if not self._closed:
                self._observe_prompt()

    def _observe_prompt(self) -> None:
        try:
            sha = self.director.current_prompt_sha()
        except Exception:  # noqa: BLE001 - keep the last observed revision
            sha = self._prompt_sha
        if sha != self._prompt_sha:
            self._prompt_sha = sha
            self._apply(DirectorPromptObserved(sha, self._clock()))

    def _apply(self, event: object) -> Step:
        step = self._coordinator.handle(event)  # SubmissionRejected propagates, nothing changed
        for effect in step.effects:
            if effect.lane is Lane.INLINE:  # before observers see the step: no half-cleaned state
                assert isinstance(effect, DiscardStaging)
                self._run_inline(effect)
        self._absorb(step)
        for effect in step.effects:
            if effect.lane is Lane.DIRECTOR:
                self._hold_inputs(effect)
                self._director_lane.put(effect)
            elif effect.lane is Lane.GPU:
                self._hold_inputs(effect)
                self._gpu_lane.put(effect)
            elif effect.lane is Lane.COMMIT:
                assert isinstance(effect, PublishBundle)
                self._apply(self._publish(effect))  # atomic with the coordinator's checks
        return step

    def _absorb(self, step: Step) -> None:
        self._log.extend(step.events)
        # One transaction per step, inside the critical section: a published bundle's commit
        # (records + head + context) lands before any other event is handled. A crash between
        # the rename and this commit is converged by startup recovery (adopt or report).
        self.store.save_step(step)
        if step.deletion is not None:  # post-S13 X1: the deleted media goes now (what a lease keeps, when it ends)
            self._gc_due = "delete"
        elif step.commit is not None or step.take_published is not None:
            self._gc_due = "publish"
        elif step.epoch_start is not None or step.epoch_status is not None:
            self._gc_due = self._gc_due or "epoch"
        elif any(isinstance(e, DiscardStaging) for e in step.effects):
            self._gc_due = self._gc_due or "discard"
        for record in step.records:
            if record.status in TERMINAL_PHASES:
                self._directions.pop(record.revision, None)
                if record.job_id is not None:
                    self._jobs.pop(record.job_id, None)
                crash = self._crash
                if crash is not None and crash.get("rerun") == record.revision and not (record.queue or {}).get(
                        "rerun_by"):  # fmt: skip
                    self._crash = None  # post-S13 W3: the re-run finished (published, or failed and holds)
        self._changed.notify_all()

    # -- effect execution -----------------------------------------------------------

    def _run_director(self, effect: Effect) -> None:
        if isinstance(effect, StartDirectionSplit):
            self._run_split(effect)
            return
        at_start = self._clock()
        try:
            # Post-S13 I4: the reference keywords only when the revision has references (or must describe its
            # starting image again), so a scene without references calls the director exactly as before.
            extra: dict[str, Any] = {}
            if effect.references:
                extra = {"references": director_references(effect.references), "descriptions": self._descriptions}
            if isinstance(effect, StartOpeningDirection):
                image = Path(effect.image_path)
                result = self.director.resolve_opening(image, effect.seed_prompt, effect.prompt_sha256, **extra)
            else:
                assert isinstance(effect, StartContinuationDirection)
                if effect.starting_image is not None:
                    extra = {"starting_image": Path(effect.starting_image), "descriptions": self._descriptions}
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
        """Post-S13 D6: the direction's beats (a director without the request, or any failure: one beat)."""
        split = getattr(self.director, "split_direction", None)
        try:
            if split is None:
                result = SplitResult((effect.text,), "this director cannot split directions", 0.0,
                                     self.director.bundle_id, None)  # fmt: skip
            else:
                result = split(effect.text)
        except Exception as exc:  # noqa: BLE001 - the direction stays whole
            self._deliver(DirectionFailed(effect.effect_id, f"split: {type(exc).__name__}: {exc}"[:500], self._clock()))
            return
        self._deliver(DirectionSplit(effect.effect_id, tuple(result.beats), result.record(), self._clock()))

    def _staging_dir(self, job_id: str) -> Path:
        return self.media.staging_root / job_id

    def _segment_length(self, effect_id: int, job: Any, prompt: str) -> tuple[int, dict[str, Any]]:
        """Post-S13 D6: the published length of this render and its record (``recipe_json["length"]``)."""
        fps = job.profile.fps
        redo = job.redo

        def chosen(frames: int, source: str, **extra: Any) -> tuple[int, dict[str, Any]]:
            return frames, {"frames": frames, "seconds": round(frames / fps, 3), "source": source, **extra}

        if redo is not None and redo.mode is RedoMode.BODY:
            return chosen(redo.frames or recipe.SEGMENT_FRAMES, "take",
                          reason="a body redo keeps its take's length")  # fmt: skip
        if self.fixed_length is not None:
            return chosen(self.fixed_length, "fixed", reason="a fixed length (test or harness)")
        fallback = recipe.LENGTH_FALLBACK_FRAMES
        predict = getattr(self.renderer, "predict_length", None)
        if predict is None:
            return chosen(fallback, "fallback", predicted_s=None, reason="this renderer cannot predict a length")
        # Post-S13 P2: the prediction encodes the prompt on the worker (the text encoder, then the duration head); the
        # render reuses that encoding. It is most of the time between a render's start and the worker's first phase
        # (C2f: 10.2 of 10.1 s in an opening, 4.6 of 4.5 s in a direction), so the page names it.
        self._progress_reporter(effect_id, job.job_id, "action")(Progress(job.job_id, PROMPT_PHASE))
        try:
            result = predict(LengthRequest(job.job_id, job.gpu_bundle_id, prompt, fps), timeout_s=self.render_timeout_s)
        except Exception as exc:  # noqa: BLE001 - the fallback length; the render goes on
            _log.warning("length prediction failed: %s: %s", type(exc).__name__, exc)
            return chosen(fallback, "fallback", predicted_s=None,
                          reason="the prediction failed (the log has the details)")  # fmt: skip
        if result.seconds is None:
            return chosen(fallback, "fallback", predicted_s=None, reason=result.failure, head=result.head,
                          ms=round(result.ms, 1))  # fmt: skip
        try:
            frames = recipe.snap_length(result.seconds, fps)
        except ValueError as exc:
            return chosen(fallback, "fallback", predicted_s=None, reason=str(exc), head=result.head)
        return chosen(frames, "duration-head", predicted_s=round(result.seconds, 3), head=result.head,
                      ms=round(result.ms, 1))  # fmt: skip

    def _progress_reporter(self, effect_id: int, job_id: str, render: str) -> Callable[..., None]:
        """Hands the worker's progress of one render to the coordinator (``job.progress``); post-S13 D6 the runtime
        also reports the chosen length (``phase="length"``, ``frames``)."""

        def report(progress: Progress, *, phase: str | None = None, frames: int | None = None) -> None:
            try:
                self._deliver(RenderProgress(effect_id, job_id, render, phase or progress.phase, progress.step,
                                             progress.steps, self._clock(), frames))  # fmt: skip
            except Exception as exc:  # noqa: BLE001 - progress is display only; a defect never fails the render
                self._fault(f"progress: {type(exc).__name__}: {exc}"[:1000])

        return report

    def _run_gpu(self, effect: Effect) -> None:
        if isinstance(effect, _PrepareGpu):  # post-S13 W1: early work, not a coordinator effect
            try:
                self._run_prepare()
            finally:
                with self._changed:
                    self._changed.notify_all()  # wait_prepared
            return
        if isinstance(effect, _RestartGpu):  # post-S13 W3: after a crash
            self._run_restart()
            return
        started = self._clock()
        stage = {RenderAction: "render", PackageAction: "package", StageAnchor: "anchor"}[type(effect)]
        crashed = False
        try:
            event = self._gpu_step(effect, started)
        except Exception as exc:  # noqa: BLE001 - any failure of a step fails its revision
            crashed = isinstance(exc, WorkerCrashed)  # post-S13 W3: cut off, not failed
            event = JobFailed(effect.effect_id, stage, clip_error(f"{type(exc).__name__}: {exc}"), self._clock(),
                              crashed)  # fmt: skip
        if crashed:
            self._crashed(getattr(getattr(effect, "job", None), "revision", None))
        step = self._deliver(event)
        if crashed:
            self._crash_rerun(step)

    def _elapsed(self, started: float) -> float:
        return round((self._clock() - started) * 1000.0, 1)

    def _gpu_step(self, effect: Effect, started: float) -> object:
        if isinstance(effect, RenderAction):
            job = effect.job
            switched = self._switch_renderer(effect, job)  # post-S13 I8: the scene's bundle, before anything else
            out_dir = self._staging_dir(job.job_id)
            out_dir.mkdir(parents=True, exist_ok=True)
            image = os.path.realpath(job.conditioning_path)
            common = dict(job_id=job.job_id, revision=job.revision, model_bundle_id=job.gpu_bundle_id,
                          prompt=job.prompt, seed=job.seed, output_dir=os.path.realpath(out_dir),
                          width=job.profile.width, height=job.profile.height, fps=job.profile.fps)  # fmt: skip
            # Post-S13 I4: the revision's reference images (verified now) ride in the optional ``references``
            # key; without any the key is absent and the request is exactly what it was before references.
            sent, dropped = self._verified_references(job.references)
            if sent:
                common["references"] = sent
            hold, recipe_rec = self._identity_hold_plan(job, sent, dropped)
            if hold is not None:
                common.update(hold)
            # Post-S13 T1: hold opening look (the key only with the switch on; the plan is recorded either way).
            looks = self._tone_plan(job, image)
            if looks.anchor is not None:
                common["tone_hold"] = ToneHold(looks.anchor)
            recipe_rec = {**recipe_rec, tones.RECORD_KEY: dict(looks.record)}
            # Post-S13 H1: the end-frame hold (its still made now, inside this GPU turn; the record either way).
            reporter = self._progress_reporter(effect.effect_id, job.job_id, "action")
            end_still, hold_rec = self._end_hold_plan(job, identity_active=hold is not None,
                                                      report=lambda phase: reporter(Progress(job.job_id, phase)))
            recipe_rec[end_hold.RECORD_KEY] = hold_rec
            if end_still is not None:
                common["end_still_path"] = end_still
            # Post-S13 D6: the segment's length, predicted for the exact prompt this request renders.
            frames, length_rec = self._segment_length(effect.effect_id, job, common.get("prompt", job.prompt))
            recipe_rec["length"] = length_rec
            common["output_frames"] = frames
            self._progress_reporter(effect.effect_id, job.job_id, "action")(Progress(job.job_id, "accepted"),
                                                                            phase="length", frames=frames)  # fmt: skip
            redo = job.redo
            if redo is not None and redo.mode is RedoMode.BODY:
                # Post-S13 R1: the old take's last frames guide the render's end and are kept bit for bit.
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
                # Post-S13 I5: the adapter's references replace the scene reference guide; the motion prefix stays.
                choice = self.media.motion_prefix(Path(image), job.conditioning_sha256)
                reference = no_reference("replaced by the reference adapter (identity hold)")
                request = RenderRequest.continuation(anchor_path=image, prefix=choice.prefix, **common)
                record = {**choice.record, "reference": reference.record}
                recipe_rec["replaced_guide"] = job.reference is not None
            else:
                # Post-S13 D5: the previous action's tail, the frames that played just before this
                # segment (post-S13 E); without one (an image-only scene's first segment) the anchor alone.
                choice = self.media.motion_prefix(Path(image), job.conditioning_sha256)
                # Post-S13 D5c: the scene's reference frame as an out-of-clip guide, when it verifies.
                ref = job.reference
                reference = choose_reference(
                    None if ref is None else ref.path, None if ref is None else ref.sha256,
                    None if ref is None else ref.anchor_id, None if ref is None else ref.revision, job.reference_note,
                )  # fmt: skip
                request = RenderRequest.continuation(anchor_path=image, prefix=choice.prefix,
                                                     reference_path=reference.path, **common)  # fmt: skip
                record = {**choice.record, "reference": reference.record}
                if hold is None:
                    recipe_rec["reference_mode"] = reference.record.get("mode", "none")
                else:  # post-S13 I7: identity hold through the reference sheet keeps the scene reference guide
                    recipe_rec["guide_mode"] = reference.record.get("mode", "none")
            if job.references:
                kept = [r for r in job.references if r.ref_id not in {d["ref_id"] for d in dropped}]
                attached_via = refs.ADAPTER_NONE
                if hold is not None:
                    sheet_ref = hold.get("reference_sheet")
                    attached_via = sheet_ref.lora_id if sheet_ref is not None else hold["reference_adapter"].id
                record = {**record, "references": {
                    "attached": hold is not None,
                    "adapter": attached_via,
                    "sent": [{"slot": item.slot, "ref_id": r.ref_id, "sha256": r.sha256} for item, r in zip(sent, kept)],
                    "dropped": dropped,
                }}  # fmt: skip
            conditioning_sha = _sha256_file(Path(image))  # what is actually dispatched
            complete = self.renderer.render(request, timeout_s=self.render_timeout_s,
                                            on_progress=self._progress_reporter(effect.effect_id, job.job_id, "action"))  # fmt: skip
            with self._lock:
                self._jobs[job.job_id] = _JobState(request, complete)
            if complete.tone is not None:
                recipe_rec[tones.RECORD_KEY]["applied"] = complete.tone
            if complete.splice is not None and "redo" in recipe_rec:
                recipe_rec["redo"]["splice"] = complete.splice
            if switched is not None:  # post-S13 I8: recorded only when the worker switched bundles for this render
                recipe_rec["model_switch"] = switched
            # The outcome's profile holds the published length (post-S13 D6: this segment's own); the render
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

    def _identity_hold_plan(self, job: Any, sent: Sequence[ReferenceInput],
                            dropped: Sequence[dict[str, Any]]) -> tuple[dict[str, Any] | None, dict[str, Any]]:  # fmt: skip
        """Identity hold for this render: the request keywords (``None``: not active) and its recipe record."""
        with self._lock:
            enabled = self._identity_hold
        mechanism = self._mechanism()
        available = mechanism is not None
        if self.hold_bundles is not None:
            # The job's bundle decides (post-S13 I5b/I7): only a mechanism's own bundle has its LoRA fused.
            # Post-S13 L1: a bundle with a cast's identity LoRAs fused counts as its base (the hold LoRA is the base's).
            base = bindings.cast_of(self.cast_bundles, job.gpu_bundle_id)[0]
            of_job = [m for m in refs.HOLD_MECHANISMS if self.hold_bundles.get(m) == base]
            job_mechanism = of_job[0] if of_job and of_job[0] in self._mechanisms() else None
            enabled_now = job_mechanism is not None
            if enabled_now != enabled:
                reason = "identity hold changed while this render was queued; it applies from the next segment"
                if mechanism == refs.MECHANISM_INGREDIENTS and enabled:  # post-S13 I8: the scene's bundle decides
                    reason = self._ingredients_waits_reason()
                if not enabled_now:
                    return None, refs.recipe_record(mode="none", identity_hold=enabled, available=available, reason=reason)
            enabled, mechanism = enabled_now, job_mechanism
        if not (enabled and available):
            reason = None if not enabled else self._mechanism_note(None)
            return None, refs.recipe_record(mode="none", identity_hold=enabled, available=available, reason=reason)
        dropped_ids = {d["ref_id"] for d in dropped}
        user = list(zip(sent, [_with_verified_views(r) for r in job.references if r.ref_id not in dropped_ids],
                        strict=True))  # fmt: skip
        starting = None
        if not user and job.starting_image is not None:
            path = os.path.realpath(job.starting_image.path)
            try:
                if _sha256_file(Path(path)) == job.starting_image.sha256:
                    starting = (path, job.starting_image.sha256)
            except OSError:
                pass
        slots = refs.msr_slots(user, starting)
        if not slots:
            return None, refs.recipe_record(mode="none", identity_hold=True, available=True,
                                            reason="no usable reference image (the starting image does not verify)")  # fmt: skip
        if mechanism == refs.MECHANISM_INGREDIENTS:
            return self._ingredients_plan(job, slots)
        adapter = self.reference_adapter
        prompt, prefix = refs.reference_prompt(job.prompt, slots)
        references = tuple(ReferenceInput(s["path"], s["role"], s["label"], s["slot"]) for s in slots)
        record = refs.recipe_record(
            mode="msr", identity_hold=True, available=True,
            adapter={"id": adapter.id, "sha256": adapter.sha256, "method": adapter.method}, slots=slots,
            prefix=prefix, frames=recipe.MSR_REFERENCE_FRAMES, strength=recipe.MSR_GUIDE_STRENGTH,
            stage_2_sigmas=recipe.MSR_STAGE_2_SIGMAS, placement=recipe.MSR_PLACEMENT,
        )  # fmt: skip
        hold = {"references": references, "reference_adapter": ReferenceAdapterRef(adapter.id, adapter.sha256),
                "prompt": prompt}  # fmt: skip
        return hold, record

    def _ingredients_plan(self, job: Any, slots: Sequence[dict[str, Any]]) -> tuple[dict[str, Any] | None, dict[str, Any]]:
        """Identity hold through the reference-sheet IC-LoRA (post-S13 I7): the sheet, the two-part prompt, the record."""
        lora = self.reference_sheet
        sources = [sheets.SheetSource.from_slot(s) for s in slots]
        try:
            sheet = self._sheets.sheet(sources, job.profile.width, job.profile.height)
        except (OSError, ValueError) as exc:
            _log.warning("reference sheet not built: %s: %s", type(exc).__name__, exc)
            reason = "the reference sheet could not be built (the log has the details)"
            return None, refs.recipe_record(mode="none", identity_hold=True, available=True, reason=reason)
        composed = sheets.two_part_prompt(sources, job.prompt, refs.MAX_PROMPT_CHARS)
        if composed is None:
            reason = "the two-part reference-sheet prompt would exceed the prompt limit"
            return None, refs.recipe_record(mode="none", identity_hold=True, available=True, reason=reason)
        prompt, prefix = composed
        record = refs.recipe_record(
            mode=refs.MECHANISM_INGREDIENTS, identity_hold=True, available=True,
            adapter={"id": lora.id, "sha256": lora.sha256, "method": lora.method, "lora_strength": float(lora.strength)},
            slots=slots, prefix=prefix, frames=recipe.INGREDIENTS_REFERENCE_FRAMES or "render",
            strength=recipe.INGREDIENTS_STRENGTH, sheet=sheet.record(),
            prompt_convention=recipe.INGREDIENTS_PROMPT_CONVENTION,
        )  # fmt: skip
        hold = {"reference_sheet": ReferenceSheetRef(str(sheet.path), sheet.sha256, lora.id, lora.sha256), "prompt": prompt}
        return hold, record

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


_startup_log = logging.getLogger("i_am_the_director_now.startup")
_log = logging.getLogger("i_am_the_director_now.runtime")  # W4: what a plain note leaves out


def warm_gpu_worker(client: Any, *, log: logging.Logger = _startup_log) -> threading.Thread:
    """Start the GPU worker now, in the background (S13 startup warm-up).

    The worker loads the pipeline before ``ready``; nothing is rendered. A job submitted meanwhile
    waits for that start (the client starts one worker at a time). A failure is logged; the first
    job then starts the worker as before. Closing the runtime stops a worker that is still starting.
    """

    def run() -> None:
        started = time.perf_counter()
        log.info("GPU worker warm-up: loading the pipeline")
        try:
            ready = client.start()
        except Exception as exc:  # noqa: BLE001 - reported; the first job retries the start
            if client.status().state == "stopped":
                log.info("GPU worker warm-up cancelled: the app is stopping")
            else:
                log.warning("GPU worker warm-up failed (the first scene retries): %s", str(exc).splitlines()[0][:300])
            return
        log.info("GPU worker ready in %.1f s (generation %d, worker pid %d)%s", time.perf_counter() - started,
                 ready.generation, ready.worker_pid, " [FAKE pipeline]" if ready.fake else "")  # fmt: skip

    thread = threading.Thread(target=run, name="gpu-warmup", daemon=True)
    thread.start()
    return thread


@dataclass(frozen=True)
class GpuSelection:
    """The GPU models selected again during a launch (post-S13 L1b: after a LoRA was trained)."""

    bundle_id: str
    identity_loras: tuple[IdentityLora, ...]
    hold: Any  # HoldOptions
    report: dict[str, Any] | None = None  # the launch report (resolver.launch_report)
    picks: dict[str, str] = field(default_factory=dict)  # post-S13 U5: the video picks it was selected with
    bundles: dict[str, Any] = field(default_factory=dict)  # post-S13 U5: every SelectedBundle it made, by id


@dataclass(frozen=True)
class HoldOptions:
    """Identity hold's mechanisms for one launch (post-S13 I5b, I7): what loaded, the bundles, the worker variants."""

    adapter: Any  # models.reference_adapter.ReferenceAdapterInfo or None (MSR)
    adapter_note: str
    sheet: Any  # models.reference_sheet.ReferenceSheetInfo or None (Ingredients)
    sheet_note: str
    hold_bundles: dict[Any, str] | None  # False: the plain bundle; "msr" / "ingredients": that mechanism's bundle
    variants: dict[str, tuple[tuple[str, str], ...]] | None  # bundle id -> the worker environment that selects it
    official_note: str | None = None  # post-S13 I8: why the official-transformer (Ingredients) bundle is unavailable
    bundles: dict[str, Any] = field(default_factory=dict)  # post-S13 U5: the hold bundles' SelectedBundle, by id
    # Post-S13 L1: each base bundle's per-cast bundles (lora_bindings.CastBundles); empty: no identity LoRA loaded.
    cast_bundles: dict[str, dict[tuple[str, ...], str]] = field(default_factory=dict)

    def runtime_kwargs(self) -> dict[str, Any]:
        return {"reference_adapter": self.adapter, "reference_adapter_note": self.adapter_note,
                "reference_sheet": self.sheet, "reference_sheet_note": self.sheet_note,
                "hold_bundles": self.hold_bundles, "official_note": self.official_note,
                "cast_bundles": self.cast_bundles}  # fmt: skip


def picks_subset(picks: Mapping[str, str], bundle: str) -> dict[str, str]:
    """The picks one bundle's selection reads (post-S13 U5)."""
    from i_am_the_director_now.models import picks as model_picks
    from i_am_the_director_now.models.resolver import used_pick_keys

    return model_picks.subset(picks, used_pick_keys(bundle))


def identity_hold_options(settings: Any, gpu: Any, disabled: frozenset[str],
                          picks: Mapping[str, str] | None = None) -> HoldOptions:  # fmt: skip
    """Identity hold's mechanisms and bundles for a launch whose plain LTX bundle is ``gpu``.

    ``gpu`` is selected without either identity-hold LoRA (``select_bundle`` default). For each usable one (the MSR
    reference adapter, the reference-sheet IC-LoRA) its own bundle is selected too (that LoRA fused), and every
    bundle gets the worker environment that makes its worker select it. Post-S13 I8: the reference-sheet bundle is the
    official transformer's (``select_ingredients_bundle``); when it cannot be selected, Ingredients stays offered and
    every scene that wants it starts on the default bundle with ``official_note`` as the reason.
    """
    from i_am_the_director_now.inference.worker import HOLD_ENV_INGREDIENTS, HOLD_ENV_MSR, REFERENCE_ADAPTER_ENV
    from i_am_the_director_now.models.reference_adapter import find_reference_adapter
    from i_am_the_director_now.models.reference_sheet import find_reference_sheet
    from i_am_the_director_now.models.resolver import BundleUnavailableError, select_bundle, select_ingredients_bundle

    from i_am_the_director_now.models import picks as model_picks

    picks = picks_subset(picks if picks is not None else getattr(gpu, "picks", {}) or {}, "ltx")
    env = (model_picks.PICKS_ENV, model_picks.to_env(picks))  # post-S13 U5: every variant's worker selects with them
    adapter_lora = getattr(gpu, "reference_adapter", None)
    adapter, adapter_note = find_reference_adapter([adapter_lora] if adapter_lora is not None else [])
    sheet_lora = getattr(gpu, "reference_sheet", None)
    sheet, sheet_note = find_reference_sheet([sheet_lora] if sheet_lora is not None else [])
    if sheet is not None and not recipe.INGREDIENTS_OFFERED:  # withheld by its measurement (post-S13 I7)
        sheet, sheet_note = None, recipe.INGREDIENTS_WITHHELD
    if adapter is None and sheet is None:
        if not getattr(gpu, "cast_loras", ()):
            return HoldOptions(None, adapter_note, None, sheet_note, None, None, bundles={gpu.bundle_id: gpu})
        # Post-S13 L1: no identity hold, but identity LoRAs: the plain bundle and its per-cast bundles are variants.
        variants = {gpu.bundle_id: ((REFERENCE_ADAPTER_ENV, "0"), env)}
        selected = {gpu.bundle_id: gpu}
        cast_bundles = add_cast_variants(variants, selected)
        return HoldOptions(None, adapter_note, None, sheet_note, None, variants, bundles=selected,
                           cast_bundles=cast_bundles)  # fmt: skip
    hold_bundles: dict[Any, str] = {False: gpu.bundle_id}
    variants = {gpu.bundle_id: ((REFERENCE_ADAPTER_ENV, "0"), env)}
    selected = {gpu.bundle_id: gpu}
    if adapter is not None:
        on = select_bundle(settings, "ltx", disabled=disabled, reference_adapter=True, picks=picks)
        hold_bundles[refs.MECHANISM_MSR] = on.bundle_id
        variants[on.bundle_id] = ((REFERENCE_ADAPTER_ENV, HOLD_ENV_MSR), env)
        selected[on.bundle_id] = on
    official_note = None
    if sheet is not None:
        try:
            on = select_ingredients_bundle(settings, disabled=disabled, picks=picks)
        except (BundleUnavailableError, ValueError, OSError) as exc:
            official_note = official_problem(exc)
            _startup_log.warning("Ingredients scenes will start on the default bundle: %s", official_note)
        else:
            hold_bundles[refs.MECHANISM_INGREDIENTS] = on.bundle_id
            variants[on.bundle_id] = ((REFERENCE_ADAPTER_ENV, HOLD_ENV_INGREDIENTS), env)
            selected[on.bundle_id] = on
    cast_bundles = add_cast_variants(variants, selected) if getattr(gpu, "cast_loras", ()) else {}
    return HoldOptions(adapter, adapter_note, sheet, sheet_note, hold_bundles, variants, official_note, selected,
                       cast_bundles)  # fmt: skip


def add_cast_variants(variants: dict[str, tuple[tuple[str, str], ...]],
                      selected: dict[str, Any]) -> dict[str, dict[tuple[str, ...], str]]:  # fmt: skip
    """Post-S13 L1 (the Owner's decision R1): for each base bundle in ``variants`` (the plain bundle and each identity-
    hold bundle, selected without identity LoRAs) its bundle for every set of loaded identity LoRAs a segment's cast can
    carry (``resolver.with_cast``), added to ``variants`` (the worker environment names the set) and ``selected``.
    Returns base bundle id -> sorted LoRA ids -> bundle id. The bases' environment names the empty set."""
    from i_am_the_director_now.inference.worker import CAST_LORAS_ENV, cast_loras_env
    from i_am_the_director_now.models.resolver import cast_subsets, with_cast

    out: dict[str, dict[tuple[str, ...], str]] = {}
    for base_id in list(variants):
        base, env = selected[base_id], variants[base_id]
        variants[base_id] = (*env, (CAST_LORAS_ENV, ""))
        out[base_id] = {}
        for key in cast_subsets(base):
            derived = with_cast(base, key)
            variants[derived.bundle_id] = (*env, (CAST_LORAS_ENV, cast_loras_env(key)))
            selected[derived.bundle_id] = derived
            out[base_id][key] = derived.bundle_id
    return out


def official_problem(exc: BaseException) -> str:
    """The plain reason an official-transformer bundle could not be selected (post-S13 I8; no paths)."""
    first = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
    first = re.sub(r"[A-Za-z]:\\\S*|/\S+", "<path>", first)[:200]
    return f"{scene_models.NOT_INSTALLED} ({first})"


def official_checker(settings: Any, disabled: frozenset[str],
                     picks: Callable[[], Mapping[str, str]] | None = None) -> Callable[[str], str | None]:  # fmt: skip
    """The scene-start check of the official-transformer bundle (post-S13 I8): it is selected again, as the worker will
    select it, and must still be ``bundle_id``. Returns None, or why not. ``picks`` (post-S13 U5): the video picks
    adopted (the ones the bundle was selected with)."""

    def check(bundle_id: str) -> str | None:
        from i_am_the_director_now.models.resolver import BundleUnavailableError, select_ingredients_bundle

        try:
            chosen = picks_subset(picks() if picks is not None else {}, "ltx")
            again = select_ingredients_bundle(settings, disabled=disabled, picks=chosen)
        except (BundleUnavailableError, ValueError, OSError) as exc:
            return official_problem(exc)
        return None if again.bundle_id == bundle_id else scene_models.CHANGED

    return check


def identity_loras_of(gpu: Any) -> tuple[IdentityLora, ...]:
    """The identity LoRAs the launch's LTX selection loaded (post-S13 I6), in load order; post-S13 L1 each is fused only
    into the renders whose cast includes its actor (``SelectedBundle.cast_loras``).

    The reference adapter and the reference-sheet LoRA are not identity LoRAs (each is fused only into its identity-hold
    bundle); a strength-0 identity LoRA is loaded and listed, though it changes no weight.
    """
    from i_am_the_director_now.models.lora import person_lora

    return tuple(IdentityLora(lora.id, lora.trigger, lora.sha256, float(lora.strength), person_lora(lora))
                 for lora in getattr(gpu, "cast_loras", ()))  # fmt: skip


def start_cast(settings: Any, store: SqliteSceneStore, *, captioner: Any = None) -> Any:
    """The launch's cast (post-S13 L1a): the cast folder, the pinned face detector (built on first use; without it
    boxes are drawn by hand) and the director as captioner."""
    from i_am_the_director_now.cast.library import CastLibrary

    def detector() -> Any:
        from i_am_the_director_now.cast.faces import FaceDetector

        return FaceDetector(settings.face_detector_dir)

    from i_am_the_director_now.cast.lora_references import LoraStore
    from i_am_the_director_now.training import export

    settings.cast_dir.mkdir(parents=True, exist_ok=True)
    cast = CastLibrary(settings.cast_dir, store, detector_factory=detector, captioner=captioner)
    # Post-S13 P3: the LoRAs' sidecars and reference images (the trained-LoRA storage), and the actors deleted on purpose.
    cast.lora_refs = LoraStore(settings.trained_lora_dir, settings.training_dir)
    cast.removal_scheduled = lambda: export.scheduled(settings.training_dir)
    return cast


def record_lora_detections(store: SqliteSceneStore, gpu: Any) -> None:
    """Persist what the LoRA slot's header detection found (post-S13 L1a): the app never writes into the override
    folders, so detected kinds, base models and triggers live in app-owned state."""
    from i_am_the_director_now.persistence.cast import CastRows

    found = {lora.sha256: lora for lora in (*getattr(gpu, "loras", ()), *getattr(gpu, "cast_loras", ()),
                                            getattr(gpu, "reference_adapter", None),
                                            getattr(gpu, "reference_sheet", None)) if lora is not None}  # fmt: skip
    CastRows(store).save_lora_detections(lora.detection_row() for lora in found.values()
                                         if hasattr(lora, "detection_row"))  # fmt: skip


def start_scene_runtime(
    settings: Any,
    *,
    media_root: Path | None = None,
    worker_config: Any = None,
    store: SqliteSceneStore | None = None,
    warm_up: bool = False,
) -> SceneRuntime:
    """Start the resident CPU director and wire it with the GPU worker.

    Without ``warm_up`` the GPU worker starts lazily on the first job; with it (the app's
    launch) the worker starts at once in the background (:func:`warm_gpu_worker`) and, post-S13 W1, every worker
    generation warms itself right after ``ready`` (``WorkerConfig.warm_up``). Scene memory is ``settings.state_db_file``
    (``.local\\data\\state.sqlite3``) unless ``store`` is given; the runtime restores its last
    committed scene from it.
    """
    from i_am_the_director_now.inference.client import (
        BUNDLE_MISSING_MESSAGE,
        GpuWorkerClient,
        WorkerUnavailable,
        default_worker_config,
        pinned_bundle_probe,
    )
    from i_am_the_director_now.media.ffmpeg import FFmpegTools
    from i_am_the_director_now.models.overrides import DISABLE_ENV, disabled_setting, disabled_slots
    from i_am_the_director_now.models.resolver import BundleUnavailableError, launch_report, select_bundle
    from i_am_the_director_now.steering.director import start_director_service
    from i_am_the_director_now.steering.prompts import PromptCatalog

    # Model overrides are read here, once per launch (S11): every worker generation of this launch
    # gets the same pinned bundle id, and the director is selected (with its fallback) at its start.
    # IATDN_DISABLE_OVERRIDES is parsed once too (an unknown value raises OverrideSettingError) and
    # handed to the worker explicitly, so its own re-selection ignores exactly the same slots.
    disabled = disabled_slots()
    from i_am_the_director_now.training import export as trained_loras

    removed = trained_loras.purge_scheduled(settings.training_dir, settings.trained_lora_dir)  # L1b/L7: deleted actors' LoRAs, first
    if removed:
        _startup_log.info("removed %d trained LoRA folder(s) of deleted actors", len(removed))
    from i_am_the_director_now.domain.models_in_use import ModelsContext
    from i_am_the_director_now.models import picks as model_picks

    tools = FFmpegTools.from_settings(settings)
    media = FFmpegMedia(tools, media_root or settings.media_dir)
    opened = store is None
    if store is None:
        store = SqliteSceneStore.open(settings.state_db_file, MediaRoots.of(media, settings.cast_dir))
    scene_store = store

    # Post-S13 U5: the Owner's model picks (Settings > Models in use), stored with the preferences; the video ones are
    # selected with here and handed to the GPU worker (IATDN_MODEL_PICKS), the director's at its start.
    def stored_picks() -> dict[str, str]:
        return model_picks.normalized(scene_store.load_preferences().get(model_picks.PREFERENCE_KEY))

    def save_picks(picks: dict[str, str]) -> None:
        scene_store.save_preferences({model_picks.PREFERENCE_KEY: picks})

    try:
        launch_picks = stored_picks()
        video_picks = picks_subset(launch_picks, "ltx")
        try:
            gpu = select_bundle(settings, "ltx", disabled=disabled, picks=video_picks)
        except (BundleUnavailableError, ValueError, OSError) as exc:
            raise WorkerUnavailable(BUNDLE_MISSING_MESSAGE) from exc
        hold = identity_hold_options(settings, gpu, disabled, video_picks)
    except BaseException:
        if opened:
            store.close()
        raise
    identity_loras = identity_loras_of(gpu)
    try:
        # The editable prompts (post-S13 D-ui); opening them adopts an edit file that only repeats
        # its default (the pre-D-ui first-use copy of the director prompt) as unedited.
        prompts = PromptCatalog.for_settings(settings)
        worker_config = worker_config or default_worker_config(settings, warm_up=warm_up)
        worker_env = tuple((k, v) for k, v in worker_config.extra_env if k not in (DISABLE_ENV, model_picks.PICKS_ENV))
        worker_config = dataclasses.replace(worker_config, extra_env=(
            *worker_env, (DISABLE_ENV, disabled_setting(disabled)), (model_picks.PICKS_ENV, model_picks.to_env(video_picks))))
        client = GpuWorkerClient(worker_config, bundle_probe=pinned_bundle_probe(gpu.bundle_id), variants=hold.variants)
        service = start_director_service(settings, disabled=disabled, catalog=prompts,
                                         picks=picks_subset(launch_picks, "director"))  # fmt: skip
    except BaseException:
        store.close()
        raise
    director = ServiceDirector(service)

    def reselect() -> GpuSelection:
        """Post-S13 L1b: the models selected again (a trained LoRA was added), as at launch; post-S13 U5: with the
        Owner's current video picks."""
        picks = picks_subset(stored_picks(), "ltx")
        again = select_bundle(settings, "ltx", disabled=disabled, picks=picks)
        options = identity_hold_options(settings, again, disabled, picks)
        record_lora_detections(store, again)
        report = launch_report(service.selection, again, settings, director_fallback=service.fallback_reason)
        return GpuSelection(again.bundle_id, identity_loras_of(again), options, report, picks, dict(options.bundles))

    models = ModelsContext(settings, disabled, stored_picks, save_picks, service.selection, service.fallback_reason,
                           dict(hold.bundles), gpu.bundle_id, dict(video_picks), reselect)  # fmt: skip
    cast = None
    try:
        cast = start_cast(settings, store, captioner=director)
        runtime = SceneRuntime(
            director=director, renderer=client, media=media, gpu_bundle_id=gpu.bundle_id,
            store=store, owned=(service.close, client.stop), prompts=prompts, identity_loras=identity_loras,
            cast=cast, reselect=reselect, official_check=official_checker(settings, disabled, lambda: models.adopted_picks),
            **hold.runtime_kwargs(),
        )  # fmt: skip
        runtime.models_context = models
        media.model_notes = runtime.render_model_notes  # post-S13 U5: recorded with each render
        from i_am_the_director_now.training.jobs import TrainingRunner

        runtime.training = TrainingRunner(settings, store, cast, runtime)
        from i_am_the_director_now.imagegen.jobs import SheetRunner
        from i_am_the_director_now.imagegen.sheets import SheetLibrary

        cast.sheets = SheetLibrary(cast.root, store)  # post-S13 L1c: actors' reference sheets
        cast.sheets.lora_refs = cast.lora_refs  # post-S13 P3: Generate takes a LoRA's reference image without photos
        orphans = cast.orphan_loras()
        if orphans:
            _startup_log.info("%d trained LoRA(s) without an actor (the Cast offers Restore actor)", len(orphans))
        runtime.sheets = SheetRunner(settings, cast.sheets, runtime, store=store)  # post-S13 C2f: its setting
        from i_am_the_director_now.imagegen.start_jobs import ROOT_DIR, StartImageRunner

        runtime.start_images = StartImageRunner(settings, runtime, root=Path(media.uploads_root).parent / ROOT_DIR,
                                                actors=cast.sheets, store=store)  # post-S13 S1: Fit and Generate
        from i_am_the_director_now.imagegen.still import KleinStills

        from i_am_the_director_now.imagegen.jobs import image_picks

        # Post-S13 H1: the end-frame hold's end stills; post-S13 L8: with klein's LoRAs on for hold stills.
        runtime.stills = KleinStills(settings, picks=lambda: image_picks(store.load_preferences()))
    except BaseException:
        if cast is not None:
            cast.close()
        service.close()
        client.stop()
        store.close()
        raise
    try:
        report = launch_report(service.selection, gpu, settings, director_fallback=service.fallback_reason)
        runtime.record_model_launch(service.director.bundle_id, gpu.bundle_id, report)
        record_lora_detections(store, gpu)
    except BaseException:
        runtime.close()
        raise
    if warm_up:
        warm_gpu_worker(client)
    runtime.resume_queue()  # post-S13 W2/W3: a restored queue and re-runs go on (everything its renders use is set)
    return runtime
