"""What the scene runtime talks to: one declared port per collaborator, and the real director and media adapters.

Post-S13 W46a (the architecture pass's F2 (a)): every collaborator the runtime (and the server, through the runtime)
uses is declared here as a ``typing.Protocol`` listing every method and attribute it calls, and is called directly:
no ``getattr`` probe decides what a collaborator can do. A capability a port may lack is explicit: its method raises
:class:`Unsupported` (the runtime then does what it did without it), and where the runtime must know before it calls,
a declared flag says so (``RendererPort.predicts_length``, ``DirectorPort.splits_directions``, ...). The real
implementations have every capability; the test fakes declare what they cannot. ``tests/unit/test_ports.py`` checks
that the real implementations and the fakes define every member of their port.
"""

from __future__ import annotations

import shutil
import threading
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, TypeVar, runtime_checkable

from i_am_the_director_now.domain.user_error import UserError
from i_am_the_director_now.inference import recipe
from i_am_the_director_now.inference.protocol import Complete, LengthRequest, LengthResult, Progress, RenderRequest
from i_am_the_director_now.media.prefix import PrefixChoice
from i_am_the_director_now.media.stream import REMUX_DIR
from i_am_the_director_now.steering.director import AnchorRef, DirectorResult
from i_am_the_director_now.steering.scene_context import SceneContext
from i_am_the_director_now.steering.split import SplitResult

if TYPE_CHECKING:
    from i_am_the_director_now.inference.client import WorkerStatus

T = TypeVar("T")


class Unsupported(NotImplementedError):
    """A port's optional capability this implementation does not have (a test fake's explicit "cannot")."""


def or_cannot(call: Callable[[], T], cannot: T) -> T:
    """``call()``, or ``cannot`` when the port declares the capability unsupported (:class:`Unsupported`)."""
    try:
        return call()
    except Unsupported:
        return cannot


# --- ports -------------------------------------------------------------------------------


@runtime_checkable
class DirectorPort(Protocol):
    """The director (:class:`ServiceDirector` over the resident CPU director).

    Optional: ``split_direction``, ``suggest_movement``, ``describe_end_frame`` (each with its flag),
    ``set_shot_length`` (none: the director is called exactly as before W38), ``attach`` / ``stop_waiting`` (W17's
    director started after its download), ``status`` (diagnostics); each raises :class:`Unsupported` when absent."""

    bundle_id: str
    running: bool  # False: no director service runs yet (W17), so no status is asked
    splits_directions: bool
    suggests_movement: bool
    describes_end_frames: bool

    def current_prompt_sha(self) -> str: ...

    def resolve_opening(self, image: Path, seed_prompt: str, prompt_sha: str, **references: Any) -> DirectorResult: ...

    def resolve_direction(
        self, anchor: AnchorRef, instruction: str, context: SceneContext, prompt_sha: str, **references: Any
    ) -> DirectorResult: ...

    def split_direction(self, text: str) -> SplitResult: ...

    def suggest_movement(self, start: Path, end: Path) -> Any: ...

    def describe_end_frame(self, start: Path, words: str, *, scene: str | None = None) -> Any: ...

    def set_shot_length(self, length: Any) -> None: ...

    def attach(self, service: Any) -> None: ...

    def stop_waiting(self) -> None: ...

    def status(self) -> Any: ...


@runtime_checkable
class RendererPort(Protocol):
    """The GPU worker (``inference.client.GpuWorkerClient``).

    Optional: ``predict_length`` (with ``predicts_length``); ``status``, ``serving``, ``start``, ``stop``,
    ``switch_to``, ``select``, ``adopt``, ``learn`` raise :class:`Unsupported` in a renderer without a worker of its
    own;
    ``cancel`` (W47) raises it in a renderer that cannot stop a render (its renders then run to their end);
    ``retention`` and ``use_retention`` (W57) raise it in a renderer whose worker keeps nothing between renders."""

    predicts_length: bool

    def render(
        self, request: RenderRequest, *, timeout_s: float, on_progress: Callable[[Progress], None] | None = None
    ) -> Complete: ...

    def predict_length(self, request: LengthRequest, *, timeout_s: float) -> LengthResult: ...

    def status(self) -> WorkerStatus: ...

    def serving(self) -> str | None:
        """The bundle the ready worker serves (None: no worker is ready)."""
        ...

    def start(self) -> Any: ...

    def stop(self) -> None: ...

    def process_left(self) -> bool:
        """ADR 0031: whether a worker process may be there, ready or not (``stop`` tries to end it; ``serving`` only
        says whether one is ready)."""
        ...

    def switch_to(self, bundle_id: str) -> Any: ...

    def select(self, bundle_id: str) -> None: ...

    def adopt(self, bundle_id: str, variants: Mapping[str, Any] | None = None, *, keep: bool = False) -> None: ...

    def learn(self, variants: Mapping[str, Any]) -> None:
        """W66: know these bundles too (a later request may name them); what is served or started next stays."""
        ...

    def cancel(self, job_id: str) -> bool:
        """W47: stop the render of ``job_id`` without waiting (its ``render`` then raises); whether it reached a
        running render."""
        ...

    def retention(self) -> str | None:
        """W57: whether the ready worker keeps its optional parts page-locked (``host_memory.FULL``) or not
        (``LEAN``); None when no worker is ready."""
        ...

    def use_retention(self, retention: str) -> dict[str, Any] | None:
        """W57: the retention of the next worker start; ``LEAN`` with a ready full worker also drops its parts now
        (returns what it gave back; None when nothing was dropped)."""
        ...


@runtime_checkable
class StillsPort(Protocol):
    """The image model for keyframe edits (``imagegen.still.KleinStills``). Optional: ``resident``, ``preload``,
    ``offloaded``, ``small_card`` (ADR 0031: one model at a time on this card), ``loads_in_parts`` (W51),
    ``shortfall``, ``process_left`` (none, False) and ``close`` (nothing of its own to stop)."""

    def model(self) -> tuple[Any, str]: ...

    def make(self, job: Any, *, keep_resident: bool, exclusive: bool = False) -> Any: ...

    def preload(self, width: int, height: int, work_dir: Path, *, cast: Sequence[Any] | None = None) -> Any:
        """Load the model early; ``cast`` (#28): whose picture LoRAs it fuses (None: the scene's cast now)."""
        ...

    def resident(self) -> bool: ...

    def release(self, reason: str) -> None: ...

    def offloaded(self) -> bool: ...

    def small_card(self) -> bool: ...

    def loads_in_parts(self) -> bool: ...

    def shortfall(self, free_gib: float | None, avail_gib: float | None) -> Any:
        """Why the image model could not load by itself with that much free (card, RAM; None: unreadable), or None."""
        ...

    def process_left(self) -> bool:
        """ADR 0031: whether its process may be there, usable or not (``release`` tries to end it)."""
        ...

    def close(self) -> None:
        """The app is stopping: an edit or a preload in progress is cut off at once (never waited for), nothing starts
        again, and the model is released."""
        ...


@runtime_checkable
class CastPort(Protocol):
    """The cast (``cast.library.CastLibrary``) as the runtime and the server use it."""

    root: Path
    captioner: Any
    rows: Any  # the cast's rows (``persistence.cast.CastRows``): ``actors()``
    lora_refs: Any  # the LoRAs' sidecars and reference images (``cast.lora_references.LoraStore``)

    def detector(self) -> Any:
        """The face detector (built on first use), or None (none installed)."""
        ...

    def rearm_detector(self) -> None: ...

    def detect_waiting(self) -> int: ...

    def draft_waiting(self) -> int: ...

    def orphan_loras(self) -> list[Any]: ...

    def scene_material(self, actor_id: str) -> Any: ...

    def view(self, loaded: Sequence[str], *, plain: Iterable[str] = ()) -> dict[str, Any]: ...

    def close(self) -> None: ...


@runtime_checkable
class ExclusiveGpuJobs(Protocol):
    """What the GPU owner reads of a runner of jobs that take the whole GPU (a starting image, a training)."""

    @property
    def running(self) -> bool:
        """Whether one of its jobs runs. Takes no lock: each runner asks the GPU owner, which reads both, under its own."""
        ...

    def end_process(self) -> bool:
        """ADR 0031: whether none of its ended steps' processes is left (one more attempt to end one). Takes none of the
        locks its view and its cancel need: ending one can be slow."""
        ...


@runtime_checkable
class TrainingPort(ExclusiveGpuJobs, Protocol):
    """Actor LoRA training (``training.jobs.TrainingRunner``)."""

    def view(self) -> dict[str, Any]: ...

    def result_view(self, actor_id: str, lora_id: str | None) -> dict[str, Any] | None: ...

    def finish_deletes(self) -> tuple[list[str], list[str]]: ...

    def start(self, actor_id: str, *, download: bool = False, picture_only: bool = False) -> dict[str, Any]: ...

    def delete_orphan_lora(self, lora_id: str) -> tuple[list[str], list[str]]: ...

    def prepared_file(self, job_id: str, name: str) -> Path | None: ...

    def close(self) -> None: ...


@runtime_checkable
class StartImagesPort(ExclusiveGpuJobs, Protocol):
    """The starting image's Fit and Generate jobs (``imagegen.start_jobs.StartImageRunner``)."""

    def view(self) -> dict[str, Any]: ...

    def photos_view(self) -> dict[str, Any]: ...

    def set_photos_mode(self, mode: str) -> dict[str, Any]: ...

    def models_needed(self, mode: str, fit_mode: str | None = None, actors: Sequence[str] = ()) -> tuple[str, ...]: ...

    def start(self, mode: str, **job: Any) -> dict[str, Any]: ...

    def take(self, job_id: str, size: tuple[int, int]) -> tuple[Path, dict[str, Any]]: ...

    def discard(self, job_id: str) -> bool: ...

    def cancel(self) -> dict[str, Any] | None: ...

    def forget_cleared(self) -> None: ...

    def close(self) -> None: ...


@runtime_checkable
class DownloadsPort(Protocol):
    """The app's one model download service (``models.downloads.ModelDownloads``)."""

    requirements: Any

    @property
    def running(self) -> bool: ...

    def offer(self, op: str, *, names: Iterable[str] | None = None, mode: str | None = None) -> dict[str, Any] | None: ...

    def start(self, op: str, on_ready: Callable[[], None], **what: Any) -> dict[str, Any]: ...

    def decline(self, op: str) -> None: ...

    def declined(self, op: str) -> bool: ...

    def running_for(self, op: str) -> bool: ...

    def view(self) -> dict[str, Any] | None: ...

    def cancel(self) -> dict[str, Any] | None: ...

    def retry(self) -> dict[str, Any]: ...

    def close(self) -> None: ...


@runtime_checkable
class HubAccountPort(Protocol):
    """The app's Hugging Face sign-in (``models.hub_account.HubAccount``)."""

    def status(self) -> dict[str, Any]: ...

    def check_access(self, repos: Sequence[str]) -> dict[str, Any]: ...

    def sign_in(self, token: Any) -> dict[str, Any]: ...

    def sign_out(self) -> dict[str, Any]: ...


@runtime_checkable
class ModelsContextPort(Protocol):
    """What Settings > Models in use reads (``application.models_in_use.ModelsContext``)."""

    settings: Any
    disabled: frozenset[str]
    save_picks: Callable[[dict[str, str]], None]
    director: Any
    director_fallback: str | None
    director_planned: Any
    bundles: dict[str, Any]
    plain: str
    adopted_picks: dict[str, str]
    reselect: Callable[..., Any] | None
    planned: Any
    lock: Any

    def picks(self) -> dict[str, str]: ...

    def strength_picks(self) -> dict[str, str]: ...

    def remember(self, selection: Any) -> None: ...

    @property
    def dirty(self) -> bool: ...


@runtime_checkable
class PromptsPort(Protocol):
    """The editable prompts (``steering.prompts.PromptCatalog``), for Settings."""

    def view(self, prompt_id: str) -> dict[str, Any]: ...

    def views(self) -> list[dict[str, Any]]: ...

    def loader(self, prompt_id: str) -> Any: ...


# --- explicit "cannot": a base for implementations without the optional capabilities ------------------------
#
# Test fakes and measurement harnesses implement only what they exercise. They derive from these bases, which answer
# every optional member of the port with its explicit "cannot" (:class:`Unsupported`, or None where the port says
# so); a capability flag is True exactly when the subclass overrides the method behind it (or sets the flag).


def _flags(cls: type, base: type, flags: Mapping[str, str]) -> None:
    for flag, method in flags.items():
        if flag not in cls.__dict__:
            setattr(cls, flag, getattr(cls, method) is not getattr(base, method))


class RendererCannot:
    """:class:`RendererPort`'s optional members, all "cannot" (a renderer without a worker of its own)."""

    predicts_length = False

    def __init_subclass__(cls, **kw: Any) -> None:
        super().__init_subclass__(**kw)
        _flags(cls, RendererCannot, {"predicts_length": "predict_length"})

    def predict_length(self, request: LengthRequest, *, timeout_s: float) -> LengthResult:
        raise Unsupported("this renderer cannot predict a length")

    def status(self) -> WorkerStatus:
        raise Unsupported("this renderer has no worker status")

    def serving(self) -> str | None:
        raise Unsupported("this renderer cannot say what it serves")

    def start(self) -> Any:
        raise Unsupported("this renderer has no worker to start")

    def stop(self) -> None:
        raise Unsupported("this renderer has no worker to stop")

    def process_left(self) -> bool:
        raise Unsupported("this renderer has no worker of its own")

    def switch_to(self, bundle_id: str) -> Any:
        raise Unsupported("this renderer cannot switch bundles")

    def select(self, bundle_id: str) -> None:
        raise Unsupported("this renderer cannot select a bundle")

    def adopt(self, bundle_id: str, variants: Mapping[str, Any] | None = None, *, keep: bool = False) -> None:
        raise Unsupported("this renderer cannot adopt bundles")

    def learn(self, variants: Mapping[str, Any]) -> None:
        raise Unsupported("this renderer cannot learn bundles")

    def cancel(self, job_id: str) -> bool:
        raise Unsupported("this renderer cannot stop a render")

    def retention(self) -> str | None:
        raise Unsupported("this renderer keeps no weights between renders")

    def use_retention(self, retention: str) -> dict[str, Any] | None:
        raise Unsupported("this renderer keeps no weights between renders")


class DirectorCannot:
    """:class:`DirectorPort`'s optional members, all "cannot"."""

    running = True
    splits_directions = False
    suggests_movement = False
    describes_end_frames = False

    def __init_subclass__(cls, **kw: Any) -> None:
        super().__init_subclass__(**kw)
        _flags(cls, DirectorCannot, {"splits_directions": "split_direction", "suggests_movement": "suggest_movement",
                                     "describes_end_frames": "describe_end_frame"})  # fmt: skip

    def split_direction(self, text: str) -> SplitResult:
        raise Unsupported("this director cannot split directions")

    def suggest_movement(self, start: Path, end: Path) -> Any:
        raise Unsupported("this director cannot suggest the movement")

    def describe_end_frame(self, start: Path, words: str, *, scene: str | None = None) -> Any:
        raise Unsupported("this director cannot describe an end picture")

    def set_shot_length(self, length: Any) -> None:
        raise Unsupported("this director takes no length context")

    def attach(self, service: Any) -> None:
        raise Unsupported("this director cannot be started later")

    def stop_waiting(self) -> None:
        raise Unsupported("this director never waits")

    def status(self) -> Any:
        raise Unsupported("this director has no status")


class MediaCannot:
    """:class:`MediaPort`'s optional members, all "cannot"."""

    tools: Any = None
    extracts_frames = False

    def __init_subclass__(cls, **kw: Any) -> None:
        super().__init_subclass__(**kw)
        _flags(cls, MediaCannot, {"extracts_frames": "extract_frame"})

    def extract_frame(self, video: Path, index: int, dest: Path) -> Path:
        raise Unsupported("frames cannot be taken from videos here")

    def redo_tail_problem(self, action: Path, frames: int = recipe.SEGMENT_FRAMES) -> str | None:
        raise Unsupported("takes are not checked here")

    def normalize_reference(self, source: Path, dest: Path) -> NormalizedUpload:
        raise Unsupported("reference images are not stored here")


class StillsCannot:
    """:class:`StillsPort`'s optional members, all "cannot"."""

    def preload(self, width: int, height: int, work_dir: Path, *, cast: Sequence[Any] | None = None) -> Any:
        raise Unsupported("this image model is not loaded ahead")

    def resident(self) -> bool:
        raise Unsupported("this image model cannot say whether it is loaded")

    def offloaded(self) -> bool:
        raise Unsupported("this image model is never loaded offloaded")

    def small_card(self) -> bool:
        raise Unsupported("this image model does not know the card's size")

    def loads_in_parts(self) -> bool:
        raise Unsupported("this image model does not know the card's size")

    def shortfall(self, free_gib: float | None, avail_gib: float | None) -> Any:
        raise Unsupported("this image model does not know what it needs")

    def process_left(self) -> bool:
        raise Unsupported("this image model has no process of its own")

    def close(self) -> None:
        raise Unsupported("this image model has nothing of its own to stop")


class CastCannot:
    """:class:`CastPort`'s optional members: no face detection, no captions, no LoRAs, no rows."""

    root: Any = None  # a cast given to a runtime built without one (the store's roots were set without it)
    captioner: Any = None
    rows: Any = None
    lora_refs: Any = None

    def detector(self) -> Any:
        raise Unsupported("this cast finds no faces")

    def rearm_detector(self) -> None:
        pass  # nothing to build again

    def detect_waiting(self) -> int:
        return 0

    def draft_waiting(self) -> int:
        return 0

    def orphan_loras(self) -> list[Any]:
        return []

    def scene_material(self, actor_id: str) -> Any:
        raise Unsupported("this cast has no actors")

    def view(self, loaded: Sequence[str], *, plain: Iterable[str] = ()) -> dict[str, Any]:
        raise Unsupported("this cast has no view")


@dataclass(frozen=True)
class NormalizedUpload:
    path: Path
    sha256: str
    width: int = 0
    height: int = 0


@dataclass(frozen=True)
class ReferenceUpload:
    """A reference image as submitted: the received file, its label, role and Face & hair switch."""

    source: Path
    label: str
    role: str
    face_only: bool = False  # a subject's Face & hair switch, on from the scene's start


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


@runtime_checkable
class MediaPort(Protocol):
    """The media tools (:class:`FFmpegMedia`). Optional: ``extract_frame`` (with ``extracts_frames``) and
    ``redo_tail_problem`` (absent: every take of this build is accepted) raise :class:`Unsupported`; ``tools`` is
    None without FFmpeg (a scene export then says so)."""

    uploads_root: Path
    staging_root: Path
    published_root: Path
    tools: Any
    extracts_frames: bool

    def normalize_upload(self, source: Path, dest: Path, *, width: int, height: int) -> NormalizedUpload:
        """Cut the starting image to ``width x height``; also takes ``framing=`` (``media/framing.py``),
        passed only when the cut is not the centred one."""
        ...

    def normalize_reference(self, source: Path, dest: Path) -> NormalizedUpload:
        """Store a reference image: no metadata, long side at most 2048, never cropped."""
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

    def redo_tail_problem(self, action: Path, frames: int = recipe.SEGMENT_FRAMES) -> str | None:
        """Why a take's last frames cannot be kept bit for bit (None: they can). Optional: a media
        port without it accepts every take of this build."""
        ...

    def extract_frame(self, video: Path, index: int, dest: Path) -> Path: ...


# --- real adapters -----------------------------------------------------------------------


class DirectorNotDownloaded(UserError, RuntimeError):
    """W17: this launch started without the director's model; the operation that needs it asks to download it."""


# W17: the director id the coordinator holds while the launch has no director (its model is not downloaded yet).
NO_DIRECTOR_BUNDLE = "director@000000000000"
DIRECTOR_NOT_DOWNLOADED = "the director's model is not downloaded yet: the app asks to download it when it is needed"
DIRECTOR_DEFERRED = "this computer has little memory, so the director is loaded when something first needs it"


@dataclass(frozen=True)
class PlannedDirector:
    """W59 (ADR 0030): the director a launch on a small PC selected (its files checked) but did not load; its first use
    starts it."""

    selection: Any
    fallback_reason: str | None = None


class ServiceDirector:
    """:class:`DirectorPort` over the resident :class:`~...steering.director.DirectorService`.

    W17: ``service`` is None when the launch had no director model; ``prompts`` (the director's prompt loader) then
    answers the prompt revision and :meth:`attach` gives it the service started after the download. Until then a
    caption or a status raises :class:`DirectorNotDownloaded`, and a direction the coordinator dispatched anyway (one a
    restart restored) waits on the director lane for the director, its inputs still held, until :meth:`attach` (or
    :meth:`stop_waiting`, the runtime closing: then it raises).

    W59: ``planned`` (with ``service`` None) is a director that is there but not loaded. Every call that needs it goes
    through :meth:`_service`, so the first one starts it there (``start_on_demand``, the runtime's start, set when it
    is wired), on the thread that needs it, before the request's own time limit."""

    splits_directions = True
    suggests_movement = True
    describes_end_frames = True

    def __init__(self, service: Any, prompts: Any = None, *, planned: PlannedDirector | None = None) -> None:
        self.service = service
        self._prompts = prompts
        self._planned = planned
        self.start_on_demand: Callable[[], None] | None = None
        self.bundle_id = (service.director.bundle_id if service is not None else
                          planned.selection.bundle_id if planned is not None else NO_DIRECTOR_BUNDLE)  # fmt: skip
        self._ready = threading.Event()
        self._shot_length: Any = None  # W38: the length context the director's requests carry
        if service is not None:
            self._ready.set()

    def attach(self, service: Any) -> None:
        """The director started after the launch (its model was downloaded, or W59: something first needed it)."""
        self.service = service
        self.bundle_id = service.director.bundle_id
        self._tell(service)
        self._ready.set()

    @property
    def selected(self) -> Any:
        """What the launch selected (``selection``, ``fallback_reason``): the service, or W59's planned director; None
        without the director's model."""
        return self.service if self.service is not None else self._planned

    def set_shot_length(self, length: Any) -> None:
        """W38: the shot's length (``steering.director.ShotLength``) the director's requests carry from now on, also
        for a director attached later."""
        self._shot_length = length
        if self.service is not None:
            self._tell(self.service)

    def _tell(self, service: Any) -> None:
        or_cannot(lambda: service.director.set_shot_length(self._shot_length), None)

    def stop_waiting(self) -> None:
        """The runtime is closing: a direction waiting for the director fails now, and none is started (W59)."""
        self.start_on_demand = None
        self._ready.set()

    @property
    def running(self) -> bool:
        return self.service is not None

    def _service(self, wait: bool = False) -> Any:
        if self.service is None and self._planned is not None:
            start = self.start_on_demand
            if start is None:
                raise DirectorNotDownloaded("the app is closing")
            start()  # W59: attaches the service, or raises in plain words (the next need tries again)
        if self.service is None and wait:
            self._ready.wait()  # the completion signal: attach (or the runtime closing)
        if self.service is None:
            raise DirectorNotDownloaded(DIRECTOR_NOT_DOWNLOADED)
        return self.service

    def close(self) -> None:
        if self.service is not None:
            self.service.close()

    def current_prompt_sha(self) -> str:
        if self.service is None and self._prompts is not None:
            return self._prompts.current().sha256
        return self._service().prompts.current().sha256

    def status(self) -> Any:
        """The resident director's :class:`~...steering.director.DirectorStatus` (diagnostics)."""
        return self._service().status()

    def resolve_opening(self, image: Path, seed_prompt: str, prompt_sha: str, **references: Any) -> DirectorResult:
        return self._service(wait=True).director.resolve_opening(image, seed_prompt, prompt_sha, **references)

    def resolve_direction(
        self, anchor: AnchorRef, instruction: str, context: SceneContext, prompt_sha: str, **references: Any
    ) -> DirectorResult:
        return self._service(wait=True).director.resolve_direction(anchor, instruction, context, prompt_sha, **references)

    def split_direction(self, text: str) -> SplitResult:
        """A direction's ordered beats, by the resident director."""
        return self._service(wait=True).director.split_direction(text)

    def caption_image(self, image: Path, previous: str | None = None, *, note: str | None = None) -> Any:
        """A cast crop's training caption, drafted by the resident director; ``note``:
        what the image is when a training job describes the image it trains."""
        return self._service().director.caption_image(image, previous, note=note)

    def suggest_movement(self, start: Path, end: Path) -> Any:
        """W42: the resident director's movement suggestion from ``start`` to the keyframe ``end``."""
        return self._service().director.suggest_movement(start, end)

    def describe_end_frame(self, start: Path, words: str, *, scene: str | None = None) -> Any:
        """W44: the resident director's end-picture description of a storyboard beat."""
        return self._service().director.describe_end_frame(start, words, scene=scene)

    def caption_key(self) -> tuple[str, str]:
        """``(director id, caption request SHA-256)``: with the crop's SHA-256, a caption draft's cache key."""
        from i_am_the_director_now.steering.director import caption_request_sha256

        if self.service is None and self._planned is not None:
            return self.bundle_id, caption_request_sha256()  # W59: a kept draft needs no director loaded
        return self._service().director.bundle_id, caption_request_sha256()


class FFmpegMedia:
    """:class:`MediaPort` over the S04 media modules, rooted at one media directory."""

    extracts_frames = True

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
        # Bundle id -> the model picks and fallback notes a render on it records (None: nothing).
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

    def extract_frame(self, video: Path, index: int, dest: Path) -> Path:
        """Frame ``index`` (0-based) of ``video`` as a PNG at ``dest`` (W41: a keyframe picked from a segment or a
        preview); raises ``AnchorError`` for a frame the video does not have."""
        from i_am_the_director_now.media.anchors import extract_last_frame

        return extract_last_frame(self.tools, video, dest, index=index, timeout_s=self.timeout_s).path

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
        """Why a published take's last frames cannot be kept by a body redo (None: they can);
        ``frames``: the take's length."""
        from i_am_the_director_now.media.redo import tail_keyframe_problem

        return tail_keyframe_problem(self.tools, action, self.staging_root, frames=frames)
