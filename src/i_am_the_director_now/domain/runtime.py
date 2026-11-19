"""Runtime driver: runs the pure coordinator's effects against the real services (S06).

:class:`SceneRuntime` is the single writer around one :class:`~.coordinator.Coordinator`:
every input event is handled under one lock, in arrival order, and produces ordered
:class:`~.types.StateEvent` values (kept in a bounded log for SSE, S07) plus effects. Effects
run off the caller's thread on two lanes, each one worker thread:

* ``director`` - :class:`DirectorPort` (the resident CPU llama.cpp director);
* ``gpu`` - one render transaction step at a time: :class:`RendererPort` (the resident LTX
  worker client) and :class:`MediaPort` (FFmpeg packaging, idle build).

``commit`` effects (the atomic bundle publish) run synchronously inside the critical section,
so no event (a new upload, say) can interleave between the coordinator's last stale check and
the rename; ``inline`` housekeeping (removing a superseded or failed job's staging directory,
a few files) also runs there, before the step's state events are signalled.

Nothing here imports torch. The FastAPI app (S07) calls :meth:`SceneRuntime.submit_seed`,
:meth:`SceneRuntime.submit_instruction`, :meth:`SceneRuntime.snapshot` and
:meth:`SceneRuntime.events_after` from its worker threads, never from the event loop.

Post-S13 D-ui: the GPU worker's progress (phases and diffusion steps) is delivered to the
coordinator as :class:`~.types.RenderProgress` events (``job.progress`` on the SSE stream); the
editable prompts (:class:`~..steering.prompts.PromptCatalog`) are observed before every event like
the director prompt, so an edited idle prompt is fixed into the next job; a submission carries the
scene size (a new scene) and whether the director is off (a direct prompt).

Scene memory (S10) is SQLite (:class:`~..persistence.store.SqliteSceneStore`): every step's
changes are saved in one transaction inside the same critical section, so a publish (the
rename) is followed by its commit before any other event is handled. On construction,
:func:`~..persistence.recovery.recover` restores the last fully committed head and context
and marks interrupted work non-publishable before the lanes start.
"""

from __future__ import annotations

import dataclasses
import functools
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
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from i_am_the_director_now.domain.coordinator import Coordinator, CoordinatorConfig, SubmissionRejected
from i_am_the_director_now.domain.types import (
    TERMINAL_PHASES,
    ActionPackaged,
    ActionRendered,
    BuildIdle,
    BundlePublished,
    DirectionFailed,
    DirectionResolved,
    DirectorPromptObserved,
    DiscardStaging,
    Effect,
    IdleBuilt,
    IdlePromptObserved,
    InstructionSubmitted,
    JobFailed,
    Lane,
    PackageAction,
    Proposal,
    PublishBundle,
    RenderAction,
    RenderOutcome,
    RenderProfile,
    RenderProgress,
    SceneSnapshot,
    SeedSubmitted,
    SessionRecord,
    StartContinuationDirection,
    StartOpeningDirection,
    StateEvent,
    Step,
)
from i_am_the_director_now.inference import recipe
from i_am_the_director_now.inference.protocol import Complete, Progress, RenderRequest
from i_am_the_director_now.media.gc import CEILING_BYTES, Holds, MediaReclaimer
from i_am_the_director_now.media.idle import IdleRenderer
from i_am_the_director_now.media.leases import Lease, LeaseBook, asset_for_media, from_iso_utc, iso_utc
from i_am_the_director_now.media.prefix import PrefixChoice, first_frame
from i_am_the_director_now.media.reference import choose_reference
from i_am_the_director_now.persistence.recovery import RecoveryReport, ids_after_existing_media, recover
from i_am_the_director_now.persistence.store import MediaRoots, SqliteSceneStore
from i_am_the_director_now.steering.director import AnchorRef, DirectorResult
from i_am_the_director_now.steering.scene_context import SceneContext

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


@dataclass(frozen=True)
class StagedAnchor:
    path: Path
    sha256: str


@dataclass(frozen=True)
class StagedIdle:
    anchor_sha256: str
    source: str


@dataclass(frozen=True)
class Published:
    path: Path
    kind: str
    anchor_path: Path
    anchor_sha256: str
    conditioning_sha256: str | None = None  # the action's frame-0 image (None for an initial idle)


class MediaPort(Protocol):
    uploads_root: Path
    staging_root: Path
    published_root: Path

    def normalize_upload(self, source: Path, dest: Path, *, width: int, height: int) -> NormalizedUpload: ...

    def package(self, request: RenderRequest, result: Complete, direction: DirectorResult | None) -> StagedAnchor: ...

    def build_initial_idle(self, anchor: Path, staging_dir: Path, renderer: IdleRenderer) -> StagedIdle:
        """``renderer`` carries the scene's size and the job's idle prompt."""
        ...

    def build_idle(self, staging_dir: Path, anchor: Path, renderer: IdleRenderer) -> StagedIdle: ...

    def motion_prefix(self, anchor: Path, anchor_sha256: str) -> PrefixChoice:
        """The frames that played before a continuation's seam, or why the anchor alone is used."""
        ...

    def publish(self, staging_dir: Path, bundle_id: str) -> Published: ...

    def inspect_published(self, bundle_id: str) -> Published | None:
        """The published bundle if it verifies completely, else ``None`` (startup recovery)."""
        ...

    def discard(self, staging_dir: Path) -> None: ...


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

    def resolve_opening(self, image: Path, seed_prompt: str, prompt_sha: str) -> DirectorResult:
        return self.service.director.resolve_opening(image, seed_prompt, prompt_sha)

    def resolve_direction(
        self, anchor: AnchorRef, instruction: str, context: SceneContext, prompt_sha: str
    ) -> DirectorResult:
        return self.service.director.resolve_direction(anchor, instruction, context, prompt_sha)


class FFmpegMedia:
    """:class:`MediaPort` over the S04/S05 media modules, rooted at one media directory."""

    def __init__(self, tools: Any, media_root: Path, *, timeout_s: float | None = None) -> None:
        from i_am_the_director_now.media.ffmpeg import DEFAULT_TIMEOUT_S

        self.tools = tools
        self.uploads_root = Path(media_root) / "uploads"
        self.staging_root = Path(media_root) / "staging"
        self.published_root = Path(media_root) / "published"
        for root in (self.uploads_root, self.staging_root, self.published_root):
            root.mkdir(parents=True, exist_ok=True)
        self.timeout_s = DEFAULT_TIMEOUT_S if timeout_s is None else timeout_s

    def normalize_upload(self, source: Path, dest: Path, *, width: int, height: int) -> NormalizedUpload:
        from i_am_the_director_now.media.anchors import normalize_upload

        image = normalize_upload(source, dest, width=width, height=height)
        return NormalizedUpload(image.path, image.sha256)

    def package(self, request: RenderRequest, result: Complete, direction: DirectorResult | None) -> StagedAnchor:
        from i_am_the_director_now.media.package import package_action

        packed = package_action(self.tools, staging_root=self.staging_root, request=request, result=result,
                                direction=direction, timeout_s=self.timeout_s)  # fmt: skip
        return StagedAnchor(packed.anchor.path, packed.anchor.sha256)

    def build_initial_idle(self, anchor: Path, staging_dir: Path, renderer: IdleRenderer) -> StagedIdle:
        from i_am_the_director_now.media.idle import build_initial_idle_from_anchor

        built = build_initial_idle_from_anchor(self.tools, anchor, staging_dir=staging_dir, renderer=renderer,
                                               timeout_s=self.timeout_s)  # fmt: skip
        return StagedIdle(built.anchor["sha256"], built.source)

    def build_idle(self, staging_dir: Path, anchor: Path, renderer: IdleRenderer) -> StagedIdle:
        from i_am_the_director_now.media.idle import build_idle

        built = build_idle(self.tools, staging_dir, anchor, renderer=renderer, timeout_s=self.timeout_s)
        return StagedIdle(built.anchor["sha256"], built.source)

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


MAX_JOB_ERROR_CHARS = 4000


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
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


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
    ) -> None:
        self.director = director
        self.renderer = renderer
        self.media = media
        # The editable prompts (steering.prompts.PromptCatalog); None: the shipped idle prompt only.
        self.prompts = prompts
        # The runtime owns its store (closed with it); without one, a private in-memory database.
        self.store = store if store is not None else SqliteSceneStore.in_memory(MediaRoots.of(media))
        self.render_timeout_s = render_timeout_s
        self._clock = clock
        self._owned = list(owned)
        self._lock = threading.RLock()
        self._changed = threading.Condition(self._lock)
        self._log: deque[StateEvent] = deque(maxlen=EVENT_LOG_LIMIT)
        self._prompt_sha = director.current_prompt_sha()
        self._idle_prompt = self._current_idle_prompt()
        profile = profile or RenderProfile(*recipe.ACTION_PROFILE)  # the default scene size; idles use 49 frames
        recovery = recover(self.store, media)  # before any lane runs: the only writer
        self.recovery: RecoveryReport = recovery.report
        self._coordinator = Coordinator(
            CoordinatorConfig(gpu_bundle_id=gpu_bundle_id, director_id=director.bundle_id,
                              prompt_sha256=self._prompt_sha, profile=profile, first_epoch=recovery.first_epoch,
                              first_revision=recovery.first_revision,
                              first_context_revision=recovery.first_context_revision,
                              idle_prompt=self._idle_prompt, sizes=recipe.SIZES),
            recovery.restored,
        )  # fmt: skip
        self._directions: dict[int, DirectorResult] = {}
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
        now = iso_utc(wall_clock())
        pruned = self.store.prune_leases(now)
        live = self.leases.restore(
            Lease(row["holder"], row["media"], from_iso_utc(row["deadline"])) for row in self.store.browser_leases(now)
        )
        self.lease_reconciliation = {**pruned, "restored_browser": live}
        self.gc_startup = self._collect("startup", startup=True)

        self._director_lane = _Lane("director", self._run_director, self._fault, self._effect_done)
        self._gpu_lane = _Lane("gpu", self._run_gpu, self._fault, self._effect_done)
        self._gc_stop = threading.Event()
        self._gc_thread: threading.Thread | None = None
        if gc_interval_s:
            self._gc_thread = threading.Thread(target=self._gc_loop, args=(gc_interval_s,), name="scene-gc",
                                               daemon=True)  # fmt: skip
            self._gc_thread.start()

    # -- submissions -----------------------------------------------------------------

    def submit_seed(
        self, image: Path, seed_prompt: str | None = None, *, size: tuple[int, int] | None = None, direct: bool = False
    ) -> int:
        """Normalize a starting image and open a new scene epoch; return its revision.

        Image only -> literal anchor; image + non-blank seed prompt -> seeded opening. ``size``: the
        new scene's render size (one of ``recipe.SIZES``; default the recipe default): the upload is
        normalized to it and every render of the scene uses it. ``direct``: the seed prompt is sent
        to LTX as typed (no director). Raises ``AnchorError`` for an unusable image and
        ``SubmissionRejected`` for an unsupported size (nothing changes).
        """
        self._check_open()
        if size is None:
            size = (self._coordinator.config.profile.width, self._coordinator.config.profile.height)
        try:
            width, height = recipe.check_size(*size)
        except (TypeError, ValueError) as exc:
            raise SubmissionRejected(str(exc)) from None
        dest = self.media.uploads_root / f"upload_{uuid.uuid4().hex[:16]}.png"  # see UPLOAD_ID_RE
        upload = self.media.normalize_upload(Path(image), dest, width=width, height=height)
        step = self._deliver(SeedSubmitted(os.path.realpath(upload.path), upload.sha256, seed_prompt, self._clock(),
                                           (width, height), direct))  # fmt: skip
        assert step.revision is not None
        return step.revision

    def submit_instruction(self, text: str, *, direct: bool = False) -> int:
        """Queue a continuation instruction; return its revision (raises SubmissionRejected).

        ``direct``: the text is sent to LTX as typed (no director, no appearance description).
        """
        self._check_open()
        step = self._deliver(InstructionSubmitted(text, self._clock(), direct))
        assert step.revision is not None
        return step.revision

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
        }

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
        if snap.head_anchor is not None:
            hold("head-anchor", snap.head_anchor.path)
        if snap.reference_anchor is not None:
            hold("reference", snap.reference_anchor.path)  # the scene's reference frame (post-S13 D5c)
        if snap.preview is not None:
            hold("epoch-upload", snap.preview.path)  # the current epoch's starting image (preview / literal A0)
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
        except Exception as exc:  # noqa: BLE001 - a reclaimer defect never stops the scene; surfaced
            self.faults.append(f"media reclaimer ({trigger}): {type(exc).__name__}: {exc}"[:1000])
            return None
        self.gc_last = report
        return report

    def _gc_loop(self, interval_s: float) -> None:
        while not self._gc_stop.wait(interval_s):
            with self._lock:
                if self._closed:
                    return
                self._collect("timer")

    def _hold_inputs(self, effect: Effect) -> None:
        """Server holds for what a dispatched effect reads or writes, until it is done."""
        if isinstance(effect, StartOpeningDirection):
            entry = ("director", (effect.image_path,))
        elif isinstance(effect, StartContinuationDirection):
            entry = ("director", (effect.anchor.path,))
        elif isinstance(effect, RenderAction):
            reference = () if effect.job.reference is None else (effect.job.reference.path,)
            entry = ("gpu", (effect.job.conditioning_path, *reference, str(self._staging_dir(effect.job.job_id))))
        elif isinstance(effect, BuildIdle):
            entry = ("gpu", (effect.anchor.path, str(self._staging_dir(effect.job.job_id))))
        elif isinstance(effect, PackageAction):
            entry = ("gpu", (str(self._staging_dir(effect.job.job_id)),))
        else:
            return
        self._effect_inputs[effect.effect_id] = entry

    def _effect_done(self, effect: Effect) -> None:
        with self._lock:
            self._effect_inputs.pop(getattr(effect, "effect_id", -1), None)

    # -- lifecycle ------------------------------------------------------------------

    def close(self, timeout_s: float = 60.0) -> None:
        """Stop accepting work, let each lane finish its current effect, close owned services."""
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
            if self._closed and not isinstance(event, (SeedSubmitted, InstructionSubmitted)):
                return Step((), (), ())
            self._observe_prompt()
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
        idle = self._current_idle_prompt()
        if idle is not None and idle != self._idle_prompt:
            self._idle_prompt = idle
            self._apply(IdlePromptObserved(idle[1], idle[0], self._clock()))

    def _current_idle_prompt(self) -> tuple[str, str] | None:
        """(text, sha256) of the idle prompt in effect; None without a prompt catalog (the recipe's)."""
        if self.prompts is None:
            return None
        try:
            from i_am_the_director_now.steering.prompts import IDLE

            revision = self.prompts.current(IDLE)
        except Exception:  # noqa: BLE001 - keep the last observed revision
            return getattr(self, "_idle_prompt", None)
        return revision.text, revision.sha256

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
        if step.commit is not None:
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
        self._changed.notify_all()

    # -- effect execution -----------------------------------------------------------

    def _run_director(self, effect: Effect) -> None:
        at_start = self._clock()
        try:
            if isinstance(effect, StartOpeningDirection):
                image = Path(effect.image_path)
                result = self.director.resolve_opening(image, effect.seed_prompt, effect.prompt_sha256)
            else:
                assert isinstance(effect, StartContinuationDirection)
                anchor = AnchorRef(effect.anchor.anchor_id, Path(effect.anchor.path), effect.anchor.revision)
                result = self.director.resolve_direction(
                    anchor, effect.instruction, effect.context, effect.prompt_sha256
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

    def _staging_dir(self, job_id: str) -> Path:
        return self.media.staging_root / job_id

    def _idle_renderer(self, effect: BuildIdle) -> IdleRenderer:
        job = effect.job
        out = self._staging_dir(job.job_id) / "idle-raw"
        render = functools.partial(self.renderer.render, timeout_s=self.render_timeout_s,
                                   on_progress=self._progress_reporter(effect.effect_id, job.job_id, "idle"))  # fmt: skip
        return IdleRenderer(render, job.gpu_bundle_id, out, revision=job.revision,
                            prompt=job.idle_prompt or recipe.IDLE_PROMPT, width=job.profile.width,
                            height=job.profile.height)  # fmt: skip

    def _progress_reporter(self, effect_id: int, job_id: str, render: str) -> Callable[[Progress], None]:
        """Hands the worker's progress of one render to the coordinator (``job.progress``)."""

        def report(progress: Progress) -> None:
            try:
                self._deliver(RenderProgress(effect_id, job_id, render, progress.phase, progress.step, progress.steps,
                                             self._clock()))  # fmt: skip
            except Exception as exc:  # noqa: BLE001 - progress is display only; a defect never fails the render
                self._fault(f"progress: {type(exc).__name__}: {exc}"[:1000])

        return report

    def _run_gpu(self, effect: Effect) -> None:
        started = self._clock()
        stage = {RenderAction: "render", PackageAction: "package", BuildIdle: "idle"}[type(effect)]
        try:
            event = self._gpu_step(effect, started)
        except Exception as exc:  # noqa: BLE001 - any failure of a step fails its revision
            event = JobFailed(effect.effect_id, stage, clip_error(f"{type(exc).__name__}: {exc}"), self._clock())
        self._deliver(event)

    def _elapsed(self, started: float) -> float:
        return round((self._clock() - started) * 1000.0, 1)

    def _gpu_step(self, effect: Effect, started: float) -> object:
        if isinstance(effect, RenderAction):
            job = effect.job
            out_dir = self._staging_dir(job.job_id)
            out_dir.mkdir(parents=True, exist_ok=True)
            image = os.path.realpath(job.conditioning_path)
            common = dict(job_id=job.job_id, revision=job.revision, model_bundle_id=job.gpu_bundle_id,
                          prompt=job.prompt, seed=job.seed, output_dir=os.path.realpath(out_dir),
                          width=job.profile.width, height=job.profile.height, fps=job.profile.fps,
                          frames=job.profile.frames)  # fmt: skip
            if job.render_mode == "seeded_opening":
                request = RenderRequest.seeded_opening(image_path=image, **common)
                choice = first_frame("upload", "seeded opening: the upload is the literal first frame")
                record = choice.record
            else:
                # Post-S13 D5: the frames that played before the seam, when they are real scene motion.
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
            conditioning_sha = _sha256_file(Path(image))  # what is actually dispatched
            complete = self.renderer.render(request, timeout_s=self.render_timeout_s,
                                            on_progress=self._progress_reporter(effect.effect_id, job.job_id, "action"))  # fmt: skip
            with self._lock:
                self._jobs[job.job_id] = _JobState(request, complete)
            # The render profile includes a motion prefix's frames, which the produced media drops.
            rendered = complete.frames + (request.prefix.frames if request.prefix is not None else 0)
            outcome = RenderOutcome(
                complete.job_id, complete.revision, complete.mode, complete.model_bundle_id,
                RenderProfile(complete.width, complete.height, complete.fps, rendered),
                conditioning_sha, complete.media_path, float(complete.timings.get("total_ms", 0.0)), record,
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
        assert isinstance(effect, BuildIdle)
        job = effect.job
        staging = self._staging_dir(job.job_id)
        renderer = self._idle_renderer(effect)
        if effect.initial:
            built = self.media.build_initial_idle(Path(effect.anchor.path), staging, renderer)
        else:
            built = self.media.build_idle(staging, Path(effect.anchor.path), renderer)
        return IdleBuilt(effect.effect_id, built.anchor_sha256, built.source, self._elapsed(started), self._clock())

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


def warm_gpu_worker(client: Any, *, log: logging.Logger = _startup_log) -> threading.Thread:
    """Start the GPU worker now, in the background (S13 startup warm-up).

    The worker loads the pipeline and, with ``warm_idle_prompt``, encodes the fixed idle prompt
    into its prompt cache before ``ready``; nothing is rendered. A job submitted meanwhile waits
    for that start (the client starts one worker at a time). A failure is logged; the first job
    then starts the worker as before. Closing the runtime stops a worker that is still starting.
    """

    def run() -> None:
        started = time.perf_counter()
        log.info("GPU worker warm-up: loading the pipeline and pre-encoding the idle prompt")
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
    launch) the worker starts at once in the background and pre-encodes the idle prompt
    (:func:`warm_gpu_worker`). Scene memory is ``settings.state_db_file``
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
    from i_am_the_director_now.steering.prompts import IDLE, PromptCatalog

    # Model overrides are read here, once per launch (S11): every worker generation of this launch
    # gets the same pinned bundle id, and the director is selected (with its fallback) at its start.
    # IATDN_DISABLE_OVERRIDES is parsed once too (an unknown value raises OverrideSettingError) and
    # handed to the worker explicitly, so its own re-selection ignores exactly the same slots.
    disabled = disabled_slots()
    try:
        gpu = select_bundle(settings, "ltx", disabled=disabled)
    except (BundleUnavailableError, ValueError, OSError) as exc:
        raise WorkerUnavailable(BUNDLE_MISSING_MESSAGE) from exc
    tools = FFmpegTools.from_settings(settings)
    media = FFmpegMedia(tools, media_root or settings.media_dir)
    if store is None:
        store = SqliteSceneStore.open(settings.state_db_file, MediaRoots.of(media))
    try:
        # The editable prompts (post-S13 D-ui); opening them adopts an edit file that only repeats
        # its default (the pre-D-ui first-use copy of the director prompt) as unedited.
        prompts = PromptCatalog.for_settings(settings)
        worker_config = worker_config or default_worker_config(settings)
        if warm_up:
            worker_config = dataclasses.replace(worker_config, warm_idle_prompt=True,
                                                idle_prompt=lambda: prompts.current(IDLE).text)  # fmt: skip
        worker_env = tuple((k, v) for k, v in worker_config.extra_env if k != DISABLE_ENV)
        worker_config = dataclasses.replace(worker_config, extra_env=(*worker_env, (DISABLE_ENV, disabled_setting(disabled))))
        client = GpuWorkerClient(worker_config, bundle_probe=pinned_bundle_probe(gpu.bundle_id))
        service = start_director_service(settings, disabled=disabled, catalog=prompts)
    except BaseException:
        store.close()
        raise
    try:
        runtime = SceneRuntime(
            director=ServiceDirector(service), renderer=client, media=media, gpu_bundle_id=gpu.bundle_id,
            store=store, owned=(service.close, client.stop), prompts=prompts,
        )  # fmt: skip
    except BaseException:
        service.close()
        client.stop()
        store.close()
        raise
    try:
        report = launch_report(service.selection, gpu, settings, director_fallback=service.fallback_reason)
        runtime.record_model_launch(service.director.bundle_id, gpu.bundle_id, report)
    except BaseException:
        runtime.close()
        raise
    if warm_up:
        warm_gpu_worker(client)
    return runtime
