"""What the scene runtime talks to: the director, renderer and media ports, and their real implementations."""

from __future__ import annotations

import shutil
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from i_am_the_director_now.inference import recipe
from i_am_the_director_now.inference.protocol import Complete, Progress, RenderRequest
from i_am_the_director_now.media.prefix import PrefixChoice
from i_am_the_director_now.media.stream import REMUX_DIR
from i_am_the_director_now.steering.director import AnchorRef, DirectorResult
from i_am_the_director_now.steering.scene_context import SceneContext
from i_am_the_director_now.steering.split import SplitResult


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


class MediaPort(Protocol):
    uploads_root: Path
    staging_root: Path
    published_root: Path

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

    def redo_tail_problem(self, action: Path) -> str | None:
        """Why a take's last frames cannot be kept bit for bit (None: they can). Optional: a media
        port without it accepts every take of this build."""
        ...


# --- real adapters -----------------------------------------------------------------------


class DirectorNotDownloaded(RuntimeError):
    """W17: this launch started without the director's model; the operation that needs it asks to download it."""


# W17: the director id the coordinator holds while the launch has no director (its model is not downloaded yet).
NO_DIRECTOR_BUNDLE = "director@000000000000"
DIRECTOR_NOT_DOWNLOADED = "the director's model is not downloaded yet: the app asks to download it when it is needed"


class ServiceDirector:
    """:class:`DirectorPort` over the resident :class:`~...steering.director.DirectorService`.

    W17: ``service`` is None when the launch had no director model; ``prompts`` (the director's prompt loader) then
    answers the prompt revision and :meth:`attach` gives it the service started after the download. Until then a
    caption or a status raises :class:`DirectorNotDownloaded`, and a direction the coordinator dispatched anyway (one a
    restart restored) waits on the director lane for the director, its inputs still held, until :meth:`attach` (or
    :meth:`stop_waiting`, the runtime closing: then it raises)."""

    def __init__(self, service: Any, prompts: Any = None) -> None:
        self.service = service
        self._prompts = prompts
        self.bundle_id = service.director.bundle_id if service is not None else NO_DIRECTOR_BUNDLE
        self._ready = threading.Event()
        self._shot_length: Any = None  # W38: the length context the director's requests carry
        if service is not None:
            self._ready.set()

    def attach(self, service: Any) -> None:
        """The director started after its model was downloaded (no restart)."""
        self.service = service
        self.bundle_id = service.director.bundle_id
        self._tell(service)
        self._ready.set()

    def set_shot_length(self, length: Any) -> None:
        """W38: the shot's length (``steering.director.ShotLength``) the director's requests carry from now on, also
        for a director attached later."""
        self._shot_length = length
        if self.service is not None:
            self._tell(self.service)

    def _tell(self, service: Any) -> None:
        setter = getattr(service.director, "set_shot_length", None)
        if setter is not None:
            setter(self._shot_length)

    def stop_waiting(self) -> None:
        """The runtime is closing: a direction waiting for the director fails now."""
        self._ready.set()

    @property
    def running(self) -> bool:
        return self.service is not None

    def _service(self, wait: bool = False) -> Any:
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

        return self._service().director.bundle_id, caption_request_sha256()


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
