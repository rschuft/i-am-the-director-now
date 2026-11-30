"""The scene runtime: the single writer around the coordinator (see :mod:`.runtime`)."""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import i_am_the_director_now.domain.references as refs
import i_am_the_director_now.domain.runtime_support as support
import i_am_the_director_now.domain.scene_model as scene_models
import i_am_the_director_now.domain.tone_hold as tones
from i_am_the_director_now.domain.coordinator import Coordinator, CoordinatorConfig, SubmissionRejected
from i_am_the_director_now.domain.runtime_bundles import GpuSelection
from i_am_the_director_now.domain.runtime_directions import DirectionsMixin
from i_am_the_director_now.domain.runtime_downloads import DownloadsMixin
from i_am_the_director_now.domain.runtime_gpu import GpuMixin
from i_am_the_director_now.domain.runtime_history import HistoryMixin
from i_am_the_director_now.domain.runtime_holds import HoldsMixin
from i_am_the_director_now.domain.runtime_jobs import JobsMixin
from i_am_the_director_now.domain.runtime_keyframes import KeyframesMixin
from i_am_the_director_now.domain.runtime_media import MediaMixin
from i_am_the_director_now.domain.runtime_models import ModelsMixin
from i_am_the_director_now.domain.runtime_ports import DirectorPort, MediaPort, RendererPort
from i_am_the_director_now.domain.runtime_references import ReferencesMixin
from i_am_the_director_now.domain.runtime_seed import SeedMixin
from i_am_the_director_now.domain.runtime_storyboard import StoryboardMixin
from i_am_the_director_now.domain.runtime_support import (
    DEFAULT_RENDER_TIMEOUT_S,
    EVENT_LOG_LIMIT,
    GC_INTERVAL_S,
    LONGEST_PREFERENCE_KEY,
    PREDICT_PREFERENCE_KEY,
    SPLIT_DEFAULT,
    SPLIT_PREFERENCE_KEY,
    StoreDescriptionCache,
    _JobState,
    _Lane,
)
from i_am_the_director_now.domain.types import (
    TERMINAL_PHASES,
    DirectionRetried,
    DirectorPromptObserved,
    DiscardStaging,
    HistoryDeleted,
    IdentityLora,
    InstructionSubmitted,
    Lane,
    PublishBundle,
    QueuedDirectionEdited,
    QueueResumed,
    RedoSubmitted,
    ReferencesChanged,
    RenderProfile,
    SceneSnapshot,
    SeedSubmitted,
    SessionRecord,
    StateEvent,
    Step,
    TakeSelected,
)
from i_am_the_director_now.inference import recipe
from i_am_the_director_now.media import reference_sheet as sheets
from i_am_the_director_now.media.gc import CEILING_BYTES, MediaReclaimer
from i_am_the_director_now.media.hold_stills import HoldStills
from i_am_the_director_now.media.leases import Lease, LeaseBook, from_iso_utc, iso_utc
from i_am_the_director_now.models.reference_adapter import UNAVAILABLE_NO_ADAPTER
from i_am_the_director_now.persistence.recovery import RecoveryReport, recover
from i_am_the_director_now.persistence.store import MediaRoots, SqliteSceneStore
from i_am_the_director_now.steering.director import DirectorResult
from i_am_the_director_now.steering.split import MAX_DIRECTION_PARTS

# W45 (F6): the coordinator is read and changed only under the runtime lock (the single writer). The test suite turns
# this on (tests/conftest.py): every snapshot() and handle() then asserts that the calling thread holds the lock.
CHECK_COORDINATOR_LOCK = False
# W45 (F3): after a failed database write the app refuses what would start new work or change the scene (the stop and
# removal controls stay); what is on screen keeps playing; a restart's recovery brings the database and media together.
STORAGE_FAULT = ("Saving to the app's database failed ({error}), so nothing new can start: restart the app to go on. "
                 "What is already made keeps playing.")  # fmt: skip
REFUSED_IN_STORAGE_FAULT = (SeedSubmitted, InstructionSubmitted, RedoSubmitted, TakeSelected, ReferencesChanged,
                            QueuedDirectionEdited, DirectionRetried, QueueResumed, HistoryDeleted)  # fmt: skip


class _LockChecked:
    """The coordinator, asserting on each snapshot() / handle() that the runtime lock is held (tests only)."""

    def __init__(self, inner: Coordinator, lock: Any) -> None:
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_owner", lock)

    def _held(self, what: str) -> None:
        assert self._owner._is_owned(), f"Coordinator.{what}() without the runtime lock (thread {threading.current_thread().name})"

    def snapshot(self) -> SceneSnapshot:
        self._held("snapshot")
        return self._inner.snapshot()

    def handle(self, event: object) -> Step:
        self._held("handle")
        return self._inner.handle(event)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(self._inner, name, value)


class SceneRuntime(
    SeedMixin,
    ReferencesMixin,
    DirectionsMixin,
    ModelsMixin,
    HoldsMixin,
    KeyframesMixin,
    StoryboardMixin,
    MediaMixin,
    HistoryMixin,
    GpuMixin,
    JobsMixin,
    DownloadsMixin,
):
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
        cast: Any = None,
        reselect: Callable[[], GpuSelection] | None = None,
        stills: Any = None,
        fixed_length: int | None = None,
        cast_bundles: Mapping[str, Mapping[tuple[str, ...], str]] | None = None,
    ) -> None:
        self.director = director
        # Every new segment at this published length (tests and harnesses; None: the duration head).
        self.fixed_length = None if fixed_length is None else recipe.check_segment_frames(fixed_length)
        # The image editor (imagegen.still.KleinStills, or a test fake) the keyframe edits use (W41); None: none.
        self.stills = stills
        self.renderer = renderer
        self.media = media
        self.prompts = prompts  # the editable prompts (steering.prompts.PromptCatalog), for Settings
        # The runtime owns its store (closed with it); without one, a private in-memory database.
        self.store = store if store is not None else SqliteSceneStore.in_memory(
            MediaRoots.of(media, None if cast is None else cast.root))  # fmt: skip
        # The cast (cast.library.CastLibrary built on this store, closed with the runtime) or None.
        self.cast = cast
        # Actor LoRA training (training.jobs.TrainingRunner, set by start_scene_runtime) and what it
        # needs: the models re-selected after a LoRA was trained, and new renders refused while it trains.
        self.training: Any = None
        # The starting image's Fit and Generate jobs (imagegen.start_jobs.StartImageRunner, set by
        # start_scene_runtime); a GPU job like a training: it pauses rendering, and the two never run together.
        self.start_images: Any = None
        # W16: the app's model downloads (models.downloads.ModelDownloads, set by start_scene_runtime; None in rigs:
        # nothing is asked) and a No to the length model given for the next scene (its first epoch).
        self.downloads: Any = None
        self._length_next: int | None = None
        self._length_held = False  # a restored queue waits for the length question (W16b)
        # W16c: this launch started without the LTX-2.5 video model (a scene start asks to download it) and the app's
        # Hugging Face sign-in (models.hub_account.HubAccount; None in rigs).
        self.video_model_missing = False
        self.hub_account: Any = None
        # W17: this launch started without the director's model (the first operation that needs it asks to download
        # it); ``start_director`` (set by start_scene_runtime) starts the director service after the download.
        self.director_missing = False
        self.start_director: Any = None
        self._director_start = threading.Lock()  # one director start at a time
        self._reselect = reselect
        # The plain GPU bundle now adopted (the launch's, or a later selection's: a pick applied at a scene
        # start, a LoRA trained) and what Settings > Models in use reads (domain.models_in_use.ModelsContext, set by
        # start_scene_runtime; None in test rigs).
        self._plain_bundle = gpu_bundle_id
        self.models_context: Any = None
        self._renders_paused: str | None = None
        self._storage_fault: str | None = None  # W45 (F3): set by a failed database write
        self._scene_start_rows: dict[str, Any] | None = None  # W45: saved with the scene start's own step
        self.render_timeout_s = render_timeout_s
        self._clock = clock
        self._owned = list(owned)
        self._lock = threading.RLock()
        self._changed = threading.Condition(self._lock)
        self._log: deque[StateEvent] = deque(maxlen=EVENT_LOG_LIMIT)
        self._prompt_sha = director.current_prompt_sha()
        profile = profile or RenderProfile(*recipe.ACTION_PROFILE)  # the default scene size
        # The launch's usable MSR reference adapter (models.reference_adapter.ReferenceAdapterInfo)
        # or None with the plain reason, the identity-hold preference, and the GPU bundle per hold state.
        self.reference_adapter = reference_adapter
        self.reference_adapter_note = reference_adapter_note or (
            f"Reference adapter {reference_adapter.id} (Licon MSR) is loaded." if reference_adapter is not None
            else UNAVAILABLE_NO_ADAPTER
        )  # fmt: skip
        self._sheets = sheets.SheetCache.for_media(media)  # W34's face sheets
        stored_preferences = self.store.load_preferences()
        stored = stored_preferences.get(refs.IDENTITY_HOLD_KEY)
        self._identity_hold = stored if isinstance(stored, bool) else refs.IDENTITY_HOLD_DEFAULT
        stored = stored_preferences.get(tones.PREFERENCE_KEY)  # hold opening look
        self._tone_hold = stored if isinstance(stored, bool) else tones.DEFAULT
        stored = stored_preferences.get(SPLIT_PREFERENCE_KEY)  # split directions into parts
        self._split = stored if isinstance(stored, bool) else SPLIT_DEFAULT
        # W38: the segment length settings (a stored value outside the choices reads as the default).
        stored = stored_preferences.get(LONGEST_PREFERENCE_KEY)
        valid = isinstance(stored, int) and not isinstance(stored, bool) and stored in recipe.LONGEST_CHOICES_S
        self._longest_s: int = stored if valid else recipe.LONGEST_DEFAULT_S
        stored = stored_preferences.get(PREDICT_PREFERENCE_KEY)
        self._predict_length: bool = stored if isinstance(stored, bool) else recipe.PREDICT_LENGTH_DEFAULT
        # The GPU bundle per identity-hold state: False = off (the launch bundle), "msr" = the MSR identity-hold
        # bundle (True is accepted for "msr", the I5b form).
        self.hold_bundles = None if hold_bundles is None else {
            (refs.MECHANISM_MSR if k is True else k): v for k, v in hold_bundles.items()}
        # The identity LoRAs this launch loaded, what subjects can be bound to.
        self.identity_loras = tuple(identity_loras)
        # Each base bundle's per-cast bundles (lora_bindings.CastBundles): a render fuses only the identity
        # LoRAs of its cast actors. None: every render on the scene's base bundle (test rigs without per-cast bundles).
        self.cast_bundles = None if cast_bundles is None else {b: dict(m) for b, m in cast_bundles.items()}
        # The identity LoRAs the cast's actors are given (the rest are fused into every render).
        self._actor_loras: frozenset[tuple[str, str]] = frozenset()
        self._actor_loras = self._actor_loras_now()
        # The current scene's bundle record (restored with the scene).
        self._scene_model: scene_models.SceneModel | None = self._restored_scene_model()
        if self.hold_bundles is not None:
            keys = set(self.hold_bundles)
            if False not in keys or not keys <= {False, refs.MECHANISM_MSR} or gpu_bundle_id != self.hold_bundles[False]:
                raise ValueError("hold_bundles names the plain bundle (False, the launch bundle) and the identity-hold "
                                 "bundle (True or 'msr')")
            gpu_bundle_id = self._scene_target()
            select = getattr(renderer, "select", None)
            if select is not None:
                select(gpu_bundle_id)  # a worker started before the first render serves the preference's bundle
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
        if CHECK_COORDINATOR_LOCK:
            self._coordinator = _LockChecked(self._coordinator, self._lock)  # type: ignore[assignment]
        if self.cast_bundles:  # a worker started before the first render serves the restored scene's cast
            target = self._render_target()
            select = getattr(renderer, "select", None)
            if select is not None and target != gpu_bundle_id:
                select(target)
        self._directions: dict[int, DirectorResult] = {}
        self._descriptions = StoreDescriptionCache(self)
        self._tell_director_length()  # W38: the director writes for the longest segment (context)
        # Where an earlier build's end-frame hold kept its stills (H1; read and pruned only) and where keyframe
        # directions keep their keyframes, edits and previews (W41).
        self._hold_stills = HoldStills.for_media(media)
        self._init_keyframes(media)
        self._init_storyboards()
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
        # W45 (F4): what each holder's last journaled heartbeat wrote (its media ids, the earliest deadline stored).
        self._lease_journal: dict[str, tuple[frozenset[str], float]] = {}
        self._effect_inputs: dict[int, tuple[str, tuple[str, ...]]] = {}  # effect id -> (role, input paths)
        self._server_holds: tuple[tuple[str, str], ...] | None = None  # last journaled server holds
        self._gc_due: str | None = None
        self.gc_last: dict[str, Any] | None = None
        self._deleted_pending: set[str] = set()  # deleted media still kept by a lease or a running job
        # W28: submissions writing managed uploads now (a loose upload of theirs is never removed), and a database
        # compaction asked for while something rendered (the timer runs it once nothing does).
        self._upload_writers = 0
        self._writers_lock = threading.Lock()
        self._compact_pending = False
        self._scene_over_ceiling = False  # the last run's verdict, so the log line is written once
        now = iso_utc(wall_clock())
        pruned = self.store.prune_leases(now)
        live = self.leases.restore(
            Lease(row["holder"], row["media"], from_iso_utc(row["deadline"])) for row in self.store.browser_leases(now)
        )
        self.lease_reconciliation = {**pruned, "restored_browser": live}
        self.gc_startup = self._collect("startup", startup=True)

        # The GPU lane's early work: ``_prepare_klein``: (width, height, why) to load the image model for while the
        # GPU is idle (a Hold switch turned on). It is done once, on the GPU lane, when nothing blocks it
        # (:meth:`_prepare_blockers`), and replaced by a newer intent.
        self._prepare_klein: tuple[int, int, str] | None = None
        self._prepare_queued = False
        self._gpu_activity: str | None = None  # GPU_LOADING_IMAGE / GPU_RESTARTING while the lane does it
        self._gpu_indicator: str | None = None  # the last indicator the page was told about
        self._crash: dict[str, Any] | None = None  # the last GPU worker crash until its re-run finished
        # The worker generation that finished the last render (its models are loaded), and the job that already said the
        # video model loads (W18: a worker that has not rendered yet loads the model in its first render).
        self._rendered_generation: int | None = None
        self._loading_job: str | None = None
        # The device's free VRAM (GiB) at the GPU lane's hand-over to video work (None: unreadable; klein is then
        # released): ``runtime_support.device_free_gib``, looked up at each call.
        self.device_free_gib: Callable[[], float | None] = lambda: support.device_free_gib()
        self.prepared: list[dict[str, Any]] = []  # the early actions of this launch and their outcome (diagnostics)
        self._director_lane = _Lane("director", self._run_director, self._fault, self._effect_done)
        self._gpu_lane = _Lane("gpu", self._run_gpu, self._fault, self._effect_done)
        self._gc_stop = threading.Event()
        self._gc_thread: threading.Thread | None = None
        if gc_interval_s:
            self._gc_thread = threading.Thread(target=self._gc_loop, args=(gc_interval_s,), name="scene-gc",
                                               daemon=True)  # fmt: skip
            self._gc_thread.start()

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
            ok = self._changed.wait_for(lambda: predicate(self.snapshot()), timeout_s)
            snap = self.snapshot()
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

    @property
    def closed(self) -> bool:
        return self._closed

    def close(self, timeout_s: float = 60.0) -> None:
        """Stop accepting work, let each lane finish its current effect, close owned services."""
        if self.downloads is not None:
            self.downloads.close()  # a model download is stopped (nothing installed half-way, nothing runs after it)
        if self.training is not None:
            self.training.close()  # a running training's process tree is killed first
        if self.start_images is not None:
            self.start_images.close()  # and a starting image's
        with self._changed:
            self._closed = True
            self._changed.notify_all()
        self._gc_stop.set()
        if self._gc_thread is not None:
            self._gc_thread.join(timeout_s)
        stop_waiting = getattr(self.director, "stop_waiting", None)  # W17: a direction waiting for the director
        if callable(stop_waiting):
            stop_waiting()
        self._director_lane.stop()
        self._gpu_lane.stop()
        if self._gpu_lane.running is not None:
            # W45 (F9): a render (or a preview) in flight is cut off now: its worker tree is terminated at once and the
            # result is discarded (nothing is delivered after close; the next start's recovery marks it interrupted).
            stop = getattr(self.renderer, "stop", None)
            if callable(stop):
                try:
                    stop()
                except Exception as exc:  # noqa: BLE001 - best effort; the owned close stops it again
                    support._log.warning("GPU worker not stopped at close: %s: %s", type(exc).__name__, exc)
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

    @property
    def storage_fault(self) -> str | None:
        """W45 (F3): why nothing new can start after a failed database write (None: the database keeps up)."""
        return self._storage_fault

    def _storage_failed(self, exc: BaseException) -> None:
        """A step was not saved: from now on new work is refused (``REFUSED_IN_STORAGE_FAULT``) with a plain reason,
        shown in ``GET /api/state``. The step's own work still runs (its effects are already decided), playback goes
        on, and the next start's recovery converges the database and the media (S10)."""
        error = " ".join(str(exc).split())[:160] or type(exc).__name__
        if self._storage_fault is None:
            self._storage_fault = STORAGE_FAULT.format(error=error)
        support._log.error("a scene step was not saved: %s: %s", type(exc).__name__, error)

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
            if self._storage_fault is not None and isinstance(event, REFUSED_IN_STORAGE_FAULT):
                raise SubmissionRejected(self._storage_fault)
            self._observe_prompt()
            self._observe_actor_loras()  # a LoRA given to an actor or taken away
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
        scene, self._scene_start_rows = (self._scene_start_rows, None) if step.epoch_start is not None else (None, None)
        try:
            if scene is not None:  # W45: a scene start's model and framing records in the step's own transaction
                self.store.save_step(step, scene=scene)
            else:
                self.store.save_step(step)
        except Exception as exc:  # noqa: BLE001 - W45 (F3): the coordinator is ahead of the database now
            self._storage_failed(exc)
        if step.deletion is not None:  # the deleted media goes now (what a lease keeps, when it ends)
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
                    self._crash = None  # the re-run finished (published, or failed and holds)
        self._changed.notify_all()
