"""Server-side supervisor of the persistent LTX GPU worker (never imports torch).

One worker child (``python -I -m i_am_the_director_now.inference.worker``) is started via
``childproc.ManagedChild``: windowless, below-normal priority, in a kill-on-close job, with
stdin/stdout as the protocol pipes and stderr drained into a bounded log tail. The client
waits for ``ready`` within a start timeout, runs one job at a time, bounds every protocol
line, detects crashes (end of stdout / exit) and timeouts, and restarts lazily on the next
job within a restart budget. Every successful start is a new worker ``generation``; a
render never restarts the worker on its own success path.

When the LTX bundle is not installed and verified, the client does not start anything and
reports ``bundle_missing`` with an actionable message instead of failing the app.

The client starts a worker only when a job needs one (or the runtime asks after a crash); the
worker loads no model ahead of a request (post-S13 W18: W1's warm-up is gone), so the first render of a worker
generation fills its models and reports that as its ``loading`` phase.

W57 (ADR 0028): the app chooses per worker start whether the worker keeps its optional parts page-locked (full, as
before) or not (lean: ``recipe.LEAN_ENV`` in the worker's environment), and can turn a running full worker lean between
jobs (``release_parts``) instead of stopping it (:meth:`GpuWorkerClient.use_retention`).
"""

from __future__ import annotations

import logging
import os
import queue
import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any, NoReturn

from i_am_the_director_now.childproc import (
    ManagedChild,
    ProcessStuckError,
    child_environment,
    crash_excerpt,
    describe_exit_code,
    end_confirmed,
)
from i_am_the_director_now.domain.user_error import UserError
from i_am_the_director_now.host_memory import FILL_FAILED, FULL, LEAN, RETENTIONS
from i_am_the_director_now.inference import protocol, recipe
from i_am_the_director_now.page_errors import OUT_OF_MEMORY, OUT_OF_MEMORY_WORDS
from i_am_the_director_now.inference.protocol import (
    CancelRequest,
    Complete,
    ErrorMessage,
    LengthRequest,
    LengthResult,
    PartsReleased,
    Progress,
    ProtocolError,
    Ready,
    ReleasePartsRequest,
    RenderRequest,
    ShutdownRequest,
)

BUNDLE_MISSING_MESSAGE = "The LTX-2.5 video model is not downloaded or does not verify: starting a scene asks to download it"
WORKER_MODULE = "i_am_the_director_now.inference.worker"
_QUEUE_LIMIT = 256
_CANCELS_KEPT = 16  # W47: cancelled job ids kept (a render of one is refused)
_DRAIN_S = 10.0  # bound on reading a dead worker's remaining stderr
RELEASE_TIMEOUT_S = 120.0  # W57: a ceiling on the worker's answer to ``release_parts`` (not an estimate)
# User-facing: a worker process of before may still be there (ADR 0031).
NOT_STARTED = "the video model could not be unloaded, so it was not started again; restart the app"
NOT_STOPPED = "the video model could not be unloaded; restart the app"

log = logging.getLogger("i_am_the_director_now.gpu_worker_client")
_EOF = object()


class WorkerError(RuntimeError):
    """The GPU worker could not serve a request."""


class WorkerUnavailable(WorkerError):
    """No usable worker: bundle missing, start failed, or restart budget exhausted."""

    page_words = "The video worker could not start."


class WorkerBusy(WorkerError):
    """A job is already running; the coordinator sends one job at a time."""


class WorkerCrashed(WorkerError):
    """The worker process ended or broke protocol during a job."""

    page_words = "The video worker stopped unexpectedly."


class WorkerTimeout(WorkerError):
    """A job exceeded its deadline; the worker was terminated."""

    page_words = "The video worker took too long and was stopped."


class RenderCancelled(WorkerError):
    """W47: the render was stopped by :meth:`GpuWorkerClient.cancel` (in the worker at its next check point, or here
    before its request was sent); the worker keeps running with its models."""


class WorkerJobError(WorkerError):
    """The worker reported a protocol ``error`` for the job."""

    def __init__(self, message: ErrorMessage) -> None:
        super().__init__(f"{message.code}: {message.message}")
        self.code = message.code
        self.fatal = message.fatal
        self.detail = message.message
        self.page_words = OUT_OF_MEMORY_WORDS if message.code == OUT_OF_MEMORY else None


class WorkerMemoryError(WorkerJobError, UserError):
    """W56: the worker's ``HOST_MEMORY`` error: the computer's memory ran short while it filled a model's weights, and
    it exited. The message is the plain words (``host_memory.FILL_FAILED``); ``detail`` keeps the worker's own."""

    def __init__(self, message: ErrorMessage) -> None:
        super().__init__(message)
        UserError.__init__(self, FILL_FAILED)

    def __str__(self) -> str:
        return str(self.args[0])


@dataclass(frozen=True)
class WorkerConfig:
    allow_roots: tuple[Path, ...]
    cwd: Path
    python_exe: Path = field(default_factory=lambda: Path(sys.executable))
    ready_timeout_s: float = 900.0
    shutdown_timeout_s: float = 30.0
    log_file: Path | None = None
    extra_env: tuple[tuple[str, str], ...] = ()  # test harness only (e.g. the fake pipeline)
    max_restarts: int = 3
    restart_window_s: float = 600.0


@dataclass(frozen=True)
class WorkerStatus:
    state: str  # not_started | bundle_missing | starting | ready | busy | crashed | failed | stopping | stopped
    message: str
    ready: bool
    pid: int | None  # the launched child (the venv launcher on Windows)
    worker_pid: int | None  # the worker interpreter's own pid, as it reports
    generation: int
    fake: bool
    model_bundle_id: str | None
    device_name: str | None
    load_ms: float | None
    load_count: int | None
    cuda_init_count: int | None
    jobs_completed: int
    restarts: int
    last_exit_code: int | None
    last_job_id: str | None
    last_timings: dict[str, float] | None
    last_peak_vram_bytes: int | None
    last_error: str | None


def ltx_bundle_probe(settings: Any) -> Callable[[], str]:
    """Return a probe giving the effective LTX bundle id or raising ``WorkerUnavailable``.

    Each call re-reads the model overrides; the scene runtime calls it once at launch and pins
    the result (:func:`pinned_bundle_probe`), so a worker restart never adopts a replacement.
    """

    def probe() -> str:
        from i_am_the_director_now.models.resolver import BundleUnavailableError, select_bundle

        try:
            return select_bundle(settings, "ltx").bundle_id
        except (BundleUnavailableError, ValueError, OSError) as exc:
            raise WorkerUnavailable(BUNDLE_MISSING_MESSAGE) from exc

    return probe


def pinned_bundle_probe(bundle_id: str) -> Callable[[], str]:
    """A probe that always names the bundle selected at launch (every worker generation)."""
    return lambda: bundle_id


def build_worker_args(cfg: WorkerConfig, generation: int, bundle_id: str) -> list[str]:
    args = [str(cfg.python_exe), "-I", "-m", WORKER_MODULE, "--generation", str(generation), "--bundle-id", bundle_id]
    for root in cfg.allow_roots:
        args += ["--allow-root", os.path.realpath(root)]
    return args


def worker_environment(cfg: WorkerConfig) -> dict[str, str]:
    # No tokens or test switches inherited; the fake pipeline needs an explicit harness opt-in.
    return child_environment(
        drop_prefixes=("HF_", "HUGGING_FACE_", "IATDN_GPU_WORKER_", "IATDN_REFERENCE_ADAPTER"),
        drop_names=("IATDN_MODEL_PICKS",),  # post-S13 U5: only the app's own video picks reach the worker
        extra=dict(cfg.extra_env),
    )


class _Reader:
    """Reads one child's stdout into a bounded queue of parsed protocol messages."""

    def __init__(self, stream: IO[bytes]) -> None:
        self.messages: queue.Queue[Any] = queue.Queue(maxsize=_QUEUE_LIMIT)
        self._stream = stream
        self._thread = threading.Thread(target=self._run, name="gpu-worker-stdout", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        try:
            while True:
                line = self._stream.readline(protocol.MAX_LINE_BYTES + 1)
                if not line:
                    break
                if len(line) > protocol.MAX_LINE_BYTES:
                    self.messages.put(ProtocolError(f"worker line exceeds {protocol.MAX_LINE_BYTES} bytes"))
                    while (rest := self._stream.readline(protocol.MAX_LINE_BYTES)) and not rest.endswith(b"\n"):
                        pass
                    continue
                try:
                    message = protocol.decode_worker_message(line)
                except ProtocolError as exc:
                    self.messages.put(exc)
                    continue
                self.messages.put(message)
        except (OSError, ValueError):
            pass
        finally:
            self.messages.put(_EOF)


class GpuWorkerClient:
    predicts_length = True  # the scene runtime's renderer port (``application.runtime_ports.RendererPort``)

    def __init__(
        self,
        cfg: WorkerConfig,
        *,
        bundle_probe: Callable[[], str],
        spawn: Callable[..., ManagedChild] = ManagedChild,
        variants: dict[str, tuple[tuple[str, str], ...]] | None = None,
    ) -> None:
        """``variants``: bundle id -> the extra environment of a worker serving that bundle (e.g.
        the bundle with a segment cast's identity LoRAs fused). A request for another known variant than the
        running worker's makes the client shut that worker down cleanly between jobs and start one for the
        requested bundle; such a switch is not a crash restart (no restart budget is spent)."""
        self.cfg = cfg
        self._probe = bundle_probe
        self._variants = dict(variants or {})
        self._target: str | None = None  # the variant the next start uses (None: the probe's bundle)
        self.switches = 0
        self._spawn = spawn
        self._lock = threading.RLock()  # lifecycle state (held briefly)
        self._start_lock = threading.Lock()  # one start at a time
        self._job_lock = threading.Lock()  # one job at a time
        # One attempt to end a worker at a time. It can take 30 s, so it is never made, or waited for, with the
        # lifecycle lock held (cancel() takes that one under the runtime's lock).
        self._end_lock = threading.Lock()
        self._child: ManagedChild | None = None
        # ADR 0031: the child being ended, or whose exit is not confirmed. Never ready again, and never sent anything.
        self._ending: ManagedChild | None = None
        self._reader: _Reader | None = None
        self._ready: Ready | None = None
        self._state = "not_started"
        self._message = ""
        self._generation = 0
        self._starts: deque[float] = deque()
        self._restarts = 0
        self._jobs_completed = 0
        self._last_exit_code: int | None = None
        self._last: Complete | None = None
        self._last_job_id: str | None = None
        self._last_error: str | None = None
        # W45 (F9): the job whose request was sent and whose answer is awaited (None: between jobs). stop() then
        # terminates the tree at once: the worker reads its next request only after the job.
        self._in_flight: str | None = None
        # W47: the render in flight (a ``cancel`` goes to the worker only for it), and the jobs cancelled (the latest
        # few; a render of one is refused before its request is sent).
        self._rendering: str | None = None
        self._cancels: dict[str, None] = {}
        # W57: the retention the next worker start uses (FULL: the worker's environment exactly as before; LEAN:
        # ``recipe.LEAN_ENV``), and the running worker's (set at its start; LEAN after it released its parts).
        self._retention_next = FULL
        self._retention_now = FULL

    # -- lifecycle -------------------------------------------------------------------

    @property
    def generation(self) -> int:
        return self._generation

    def _alive(self) -> bool:
        child = self._child
        return child is not None and child is not self._ending and child.poll() is None and self._ready is not None

    def select(self, bundle_id: str) -> None:
        """Make ``bundle_id`` (a known variant) the bundle the next worker start serves."""
        if bundle_id not in self._variants:
            raise WorkerError(f"bundle {bundle_id} is not a variant of this client")
        with self._lock:
            self._target = bundle_id

    def adopt(self, bundle_id: str, variants: dict[str, tuple[tuple[str, str], ...]] | None = None, *,
              keep: bool = False) -> None:
        """Serve ``bundle_id`` (and ``variants``) from the next worker start on (the models were
        re-selected after a LoRA was trained, while no worker ran). A running worker is not touched.

        ``keep`` (a LoRA strength set in the app): the known variants stay known too (the new ones win),
        so a render of the scene still running on the previous bundle switches back to it rather than failing."""
        with self._lock:
            self._probe = pinned_bundle_probe(bundle_id)
            merged = dict(self._variants) if keep else {}
            merged.update(variants or {})
            self._variants = merged
            self._target = None

    def learn(self, variants: Mapping[str, tuple[tuple[str, str], ...]]) -> None:
        """Know ``variants`` too (the known ones stay known): a later request may name them. What the worker serves,
        and the bundle its next start serves, stay as they are (W66: the models planned for a scene start, which may
        still be refused)."""
        with self._lock:
            self._variants = {**self._variants, **variants}

    def serving(self) -> str | None:
        """The bundle the running, ready worker serves; None when no worker is ready."""
        with self._lock:
            return self._ready.model_bundle_id if self._alive() and self._ready is not None else None

    def switch_to(self, bundle_id: str) -> Ready:
        """Serve ``bundle_id`` (a known variant) now: the running worker is shut down cleanly between jobs and a
        worker for ``bundle_id`` is started (a segment cast's bundle, switched before its render). Never
        two workers at once; a switch is not a crash restart (no restart budget is spent)."""
        if not self._job_lock.acquire(blocking=False):
            raise WorkerBusy("a GPU job is already running")
        try:
            self.select(bundle_id)
            if self.serving() not in (None, bundle_id):
                log.info("GPU worker switching bundle %s -> %s (before a render)", self.serving(), bundle_id)
                self.stop()
                self.switches += 1
            return self.start(switch=True)
        finally:
            self._job_lock.release()

    def start(self, *, switch: bool = False) -> Ready:
        """Start a new worker generation (no-op while one is alive and ready).

        The lifecycle lock is not held while the worker loads, so ``status()`` keeps
        answering ("starting") during a long model load. ``switch``: a variant switch, not a restart.
        """
        with self._start_lock:
            with self._lock:
                if self._alive():
                    assert self._ready is not None
                    return self._ready
                left = self._child
            if not self._end(left):  # an earlier worker (ADR 0031): never two processes
                with self._lock:
                    self._state, self._message = "failed", NOT_STARTED
                raise ProcessStuckError(NOT_STARTED)
            with self._lock:
                try:
                    bundle_id = self._target or self._probe()
                except WorkerUnavailable as exc:
                    self._state, self._message = "bundle_missing", str(exc)
                    raise
                now = time.monotonic()
                while self._starts and now - self._starts[0] > self.cfg.restart_window_s:
                    self._starts.popleft()
                if len(self._starts) > self.cfg.max_restarts:
                    self._state, self._message = "failed", "GPU worker restart budget exhausted; see the worker log"
                    raise WorkerUnavailable(self._message)
                if not switch:
                    if self._starts:
                        self._restarts += 1
                    self._starts.append(now)
                generation = self._generation + 1
                env = worker_environment(self.cfg)
                env.update(dict(self._variants.get(bundle_id, ())))
                retention = self._retention_next
                if retention == LEAN:  # W57: only then; a full start's environment is what it always was
                    env[recipe.LEAN_ENV] = "1"
                child = self._spawn(
                    build_worker_args(self.cfg, generation, bundle_id),
                    env=env,
                    cwd=self.cfg.cwd,
                    log_file=self.cfg.log_file,
                    protocol_pipes=True,
                )
                reader = _Reader(child.stdout)
                self._child, self._reader = child, reader
                self._state, self._message = "starting", f"starting GPU worker generation {generation}"
            try:
                ready = self._wait_ready(child, reader, generation, bundle_id)
            except BaseException as exc:
                with self._lock:
                    mine = self._child is child  # not already reaped by stop() (an app shutting down)
                    if mine:
                        self._condemn(child, "failed", str(exc))
                if mine:
                    self._end(child)
                raise
            with self._lock:
                if self._child is not child or self._ending is child:  # stop() took it between ready and here
                    raise WorkerUnavailable("GPU worker stopped during startup")
                self._generation, self._ready = generation, ready
                self._retention_now = retention
                self._state, self._message = "ready", "GPU worker ready" + (" (FAKE pipeline)" if ready.fake else "")
            return ready

    def _wait_ready(self, child: ManagedChild, reader: _Reader, generation: int, bundle_id: str) -> Ready:
        deadline = time.monotonic() + self.cfg.ready_timeout_s
        while True:
            item = self._next(reader, deadline)
            if item is None:
                raise WorkerUnavailable(f"GPU worker not ready within {self.cfg.ready_timeout_s:g}s")
            if item is _EOF:
                try:
                    code = child.wait(10.0)
                except Exception:  # noqa: BLE001 - reported as unknown
                    code = None
                child.drain(_DRAIN_S)  # the last stderr lines (a traceback) arrive after stdout's end
                tail = crash_excerpt(child.output.lines())
                raise WorkerUnavailable(f"GPU worker exited during startup (exit {describe_exit_code(code)}):\n{tail}")
            if isinstance(item, ErrorMessage):
                raise WorkerUnavailable(f"GPU worker startup failed: {item.code}: {item.message}")
            if isinstance(item, Ready):
                if item.generation != generation or item.model_bundle_id != bundle_id:
                    raise WorkerUnavailable("GPU worker reported a different generation or bundle")
                return item
            raise WorkerUnavailable(f"unexpected message before ready: {item!r}")

    @staticmethod
    def _next(reader: _Reader, deadline: float) -> Any:
        """Next message, ``_EOF``, a ``ProtocolError`` instance, or ``None`` at the deadline."""
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        try:
            return reader.messages.get(timeout=remaining)
        except queue.Empty:
            return None

    def stop(self) -> None:
        """Ask a ready worker to shut down cleanly, then make sure its whole tree is gone.

        A worker that is still starting (initializing CUDA and its pipeline) does not read
        its stdin yet, so it is terminated at once instead of waiting out the shutdown timeout. W45 (F9): so is a
        worker with a job in flight (the app closing, or a hand-off): its result is discarded either way. W45 (F4): the
        clean shutdown is awaited outside the lifecycle lock, so ``serving()`` and ``status()`` answer meanwhile
        ("stopping", no worker serving), and so is the tree's end. Raises :class:`ProcessStuckError` when its exit is
        not confirmed (ADR 0031): the process is kept, never ready again, and the next stop or start tries again.
        """
        with self._lock:
            child = self._child
            graceful = (child is not None and child.poll() is None and self._ready is not None
                        and self._in_flight is None)  # fmt: skip
            if graceful:
                try:
                    child.stdin.write(protocol.encode(ShutdownRequest()))
                    child.stdin.flush()
                except Exception:  # noqa: BLE001 - terminated below instead
                    graceful = False
            if child is not None:
                self._ready, self._ending = None, child  # no new job goes to it; serving() says none from now on
                self._state, self._message = "stopping", "GPU worker stopping"
        if graceful:
            try:
                child.wait(self.cfg.shutdown_timeout_s)
            except Exception:  # noqa: BLE001 - terminated below
                pass
        gone = self._end(child)
        with self._lock:
            if self._child is None:  # (a worker started meanwhile keeps its own state)
                self._state, self._message = "stopped", "GPU worker stopped"
            elif self._child is child:
                self._state, self._message = "failed", NOT_STOPPED
        if not gone:
            raise ProcessStuckError(NOT_STOPPED)

    def process_left(self) -> bool:
        """Whether a worker process may be there, ready or not: ``serving()`` only says whether one is ready."""
        with self._lock:
            child = self._child
        return child is not None and not child.gone()

    def _condemn(self, child: ManagedChild | None, state: str, message: str) -> None:
        """``child`` failed (call with the lifecycle lock held; the caller ends it next, outside: :meth:`_end`). In one
        step it is never ready and never sent anything again, and the status says so: ``cancel()`` and ``status()``
        answer while it is being ended. It stays the client's worker until its exit is confirmed, so a start in between
        waits for that end (or finds it stuck) instead of starting another. A child that is no longer the client's
        worker changes nothing here."""
        if child is not None and self._child is not child:
            return  # another worker is the client's by now (this one was ended and forgotten): its state is its own
        if child is not None:
            self._ready = self._reader = None
            self._ending = child
        self._state, self._message = state, message

    def _end(self, child: ManagedChild | None) -> bool:
        """End ``child``'s tree (one bounded attempt; never with the lifecycle lock held) and forget it only once its exit
        is confirmed. From now on it is never ready. False: it may still be there. One attempt runs at a time: another
        caller's is waited for, and followed by an own one only when it was not enough. Never raises for a child that
        does not go: the caller reports its own error."""
        if child is None:
            return True
        with self._lock:
            if self._child is not child:
                return bool(child.gone())  # another thread ended it
            self._ready = self._reader = None
            self._ending = child
        with self._end_lock:
            with self._lock:
                if self._child is not child:
                    return bool(child.gone())
            gone = end_confirmed(child)
            with self._lock:
                self._last_exit_code = child.poll()
                if gone and self._child is child:
                    self._child = self._ending = None
        return gone

    def _tail(self, lines: int = 20) -> str:
        child = self._child
        return "\n".join(child.output.lines()[-lines:]) if child is not None else ""

    def log_tail(self) -> list[str]:
        child = self._child
        return child.output.lines() if child is not None else []

    # -- retention (W57) ---------------------------------------------------------------

    def retention(self) -> str | None:
        """Whether the running, ready worker keeps its optional parts page-locked (``FULL``) or not (``LEAN``); None
        when no worker is ready."""
        with self._lock:
            return self._retention_now if self._alive() else None

    def use_retention(self, retention: str) -> dict[str, Any] | None:
        """W57: the retention of the next worker start (``FULL`` or ``LEAN``). ``LEAN`` with a ready worker that keeps
        its parts: it drops them now, between jobs (``release_parts``), and runs lean until it exits; returns what it
        gave back (``freed_gib``, ``retained_gib``, ``ms``). Otherwise None (a running lean worker stays lean until its
        restart: ``FULL`` applies from the next start). A failed release stops the worker (its memory goes back that
        way) and raises :class:`WorkerError`."""
        if retention not in RETENTIONS:
            raise ValueError(f"retention must be one of {RETENTIONS}, not {retention!r}")
        with self._lock:
            self._retention_next = retention
            if retention != LEAN or not self._alive() or self._retention_now == LEAN:
                return None
        if not self._job_lock.acquire(blocking=False):
            raise WorkerBusy("a GPU job is already running")
        try:
            with self._lock:
                child, reader = self._child, self._reader
                if child is None or reader is None or not self._alive():
                    return None
                try:
                    child.stdin.write(protocol.encode(ReleasePartsRequest()))
                    child.stdin.flush()
                except OSError as exc:
                    raise WorkerError(f"the GPU worker did not take the release: {exc}") from None
            deadline = time.monotonic() + RELEASE_TIMEOUT_S
            while True:
                item = self._next(reader, deadline)
                if isinstance(item, PartsReleased):
                    with self._lock:
                        self._retention_now = LEAN
                    log.info("GPU worker released its optional parts: %d bytes dropped, %d retained, %.0f ms",
                             item.freed_bytes, item.retained_bytes, item.ms)  # fmt: skip
                    return {"freed_gib": round(item.freed_bytes / 2**30, 2),
                            "retained_gib": round(item.retained_bytes / 2**30, 2), "ms": item.ms}  # fmt: skip
                if item is None or item is _EOF or isinstance(item, (ProtocolError, ErrorMessage)):
                    why = ("no answer" if item is None else "it exited" if item is _EOF else
                           f"{item.code}: {item.message}" if isinstance(item, ErrorMessage) else str(item))  # fmt: skip
                    log.error("GPU worker release failed (%s); stopping it", why)
                    end = "it was stopped"
                    try:
                        self.stop()
                    except ProcessStuckError:
                        end = "it could not be stopped either"
                    raise WorkerError(f"the GPU worker could not release its optional parts ({why}); {end}")
        finally:
            self._job_lock.release()

    # -- jobs ------------------------------------------------------------------------

    def cancel(self, job_id: str) -> bool:
        """W47: stop the render of ``job_id``, at once and without waiting. In flight: a ``cancel`` line goes to the
        worker, which stops it at its next check point and answers ``CANCELLED`` (its :meth:`render` then raises
        :class:`RenderCancelled`); not sent yet: its :meth:`render` is refused with :class:`RenderCancelled`. The worker
        keeps its models. A worker that is being ended gets nothing. Returns whether a cancel went to a running worker.
        Never blocks on the job: the line is written under the lifecycle lock, as the shutdown line is (the worker's
        stdin thread always reads), and nothing holds that lock while it waits for a worker's end."""
        with self._lock:
            self._cancels[job_id] = None
            while len(self._cancels) > _CANCELS_KEPT:
                self._cancels.pop(next(iter(self._cancels)))
            child = self._child
            if self._rendering != job_id or child is None or child is self._ending or child.poll() is not None:
                return False
            try:
                child.stdin.write(protocol.encode(CancelRequest(job_id)))
                child.stdin.flush()
            except Exception:  # noqa: BLE001 - the worker is going away: the render ends as a crash instead
                return False
        log.info("GPU worker asked to stop %s", job_id)
        return True

    def render(
        self,
        request: RenderRequest,
        *,
        timeout_s: float,
        on_progress: Callable[[Progress], None] | None = None,
    ) -> Complete:
        if not self._job_lock.acquire(blocking=False):
            raise WorkerBusy("a GPU job is already running")
        try:
            child, ready, reader = self._worker_for(request.model_bundle_id, request.job_id)
            with self._lock:
                # W47: the request is written under the lifecycle lock, so a cancel() either finds it not sent (and the
                # render is refused here) or follows it on the pipe.
                if request.job_id in self._cancels:
                    raise RenderCancelled(f"job {request.job_id} was cancelled before it was sent")
                if self._ending is child:
                    raise WorkerUnavailable("GPU worker stopped before the job was sent")
                self._state, self._last_job_id, self._in_flight = "busy", request.job_id, request.job_id
                self._rendering = request.job_id
                try:
                    child.stdin.write(protocol.encode(request))
                    child.stdin.flush()
                    sent = True
                except OSError:
                    sent = False
            if not sent:
                self._crashed(request, "stdin closed", child)
            deadline = time.monotonic() + timeout_s
            while True:
                item = self._next(reader, deadline)
                if item is None:
                    self._timed_out(child, f"job {request.job_id} exceeded {timeout_s:g}s; worker terminated")
                if item is _EOF:
                    self._crashed(request, "worker exited", child)
                if isinstance(item, ProtocolError):
                    self._crashed(request, f"protocol violation: {item}", child, kill=True)
                if isinstance(item, Progress) and item.job_id == request.job_id:
                    if on_progress is not None:
                        on_progress(item)
                    continue
                if isinstance(item, Complete) and item.job_id == request.job_id:
                    return self._completed(request, ready, item, child)
                if isinstance(item, ErrorMessage) and item.job_id == request.job_id:
                    if item.code == "CANCELLED" and not item.fatal:
                        with self._lock:
                            self._state, self._message = "ready", f"stopped {request.job_id}"
                        raise RenderCancelled(f"{item.code}: {item.message}")
                    self._failed(item, child)
                self._crashed(request, f"unexpected {type(item).__name__} for another job", child, kill=True)
        finally:
            with self._lock:
                self._in_flight = None
                if self._rendering == request.job_id:
                    self._rendering = None
                self._cancels.pop(request.job_id, None)
            self._job_lock.release()

    def _worker_for(self, bundle_id: str, job_id: str) -> tuple[ManagedChild, Ready, _Reader]:
        """The ready worker serving ``bundle_id`` (started, or switched to another variant first); call with the job
        lock held."""
        switch = False
        if bundle_id in self._variants:
            with self._lock:
                running = self._ready.model_bundle_id if self._alive() and self._ready is not None else None
                self._target = bundle_id
            if running is not None and running != bundle_id:
                # Another variant (another cast's LoRAs, a strength or pick applied): the running worker finished its last
                # job (the job lock), so it is shut down cleanly and a worker for the requested bundle starts.
                log.info("GPU worker switching bundle %s -> %s before %s", running, bundle_id, job_id)
                self.stop()
                self.switches += 1
                switch = True
        self.start(switch=switch)
        with self._lock:
            child, ready, reader = self._child, self._ready, self._reader
            if child is None or ready is None or reader is None:
                raise WorkerUnavailable("GPU worker stopped before the job was sent")
            if bundle_id != ready.model_bundle_id:
                raise WorkerError(f"request bundle {bundle_id} != worker {ready.model_bundle_id}")
        return child, ready, reader

    def predict_length(self, request: LengthRequest, *, timeout_s: float) -> LengthResult:
        """The worker's duration-head prediction for one prompt (one ``length`` exchange, under the job
        lock, on the worker that will render it). A crash or timeout is handled as for a render."""
        if not self._job_lock.acquire(blocking=False):
            raise WorkerBusy("a GPU job is already running")
        try:
            child, ready, reader = self._worker_for(request.model_bundle_id, request.job_id)
            with self._lock:
                if self._ending is child:
                    raise WorkerUnavailable("GPU worker stopped before the job was sent")
                self._state, self._last_job_id, self._in_flight = "busy", request.job_id, request.job_id
            try:
                child.stdin.write(protocol.encode(request))
                child.stdin.flush()
            except OSError:
                self._crashed(request, "stdin closed", child)
            deadline = time.monotonic() + timeout_s
            while True:
                item = self._next(reader, deadline)
                if item is None:
                    self._timed_out(child, f"length {request.job_id} exceeded {timeout_s:g}s; worker terminated")
                if item is _EOF:
                    self._crashed(request, "worker exited", child)
                if isinstance(item, ProtocolError):
                    self._crashed(request, f"protocol violation: {item}", child, kill=True)
                if isinstance(item, LengthResult) and item.job_id == request.job_id:
                    with self._lock:
                        self._state, self._message = "ready", f"length of {request.job_id}"
                    return item
                if isinstance(item, ErrorMessage) and item.job_id == request.job_id:
                    self._failed(item, child)
                self._crashed(request, f"unexpected {type(item).__name__} for another job", child, kill=True)
        finally:
            with self._lock:
                self._in_flight = None
            self._job_lock.release()

    def _completed(self, request: RenderRequest, ready: Ready, done: Complete, child: ManagedChild) -> Complete:

        if not protocol.is_within(done.media_path, request.output_dir):
            self._crashed(request, f"media outside output_dir: {done.media_path}", child, kill=True)
        if (done.media_format == protocol.MEDIA_FORMAT_FAKE) != ready.fake:
            self._crashed(request, "media format does not match the worker kind", child, kill=True)
        with self._lock:
            self._jobs_completed += 1
            self._last = done
            self._last_error = None
            self._state, self._message = "ready", f"completed {done.job_id}"
        return done

    def _timed_out(self, child: ManagedChild, message: str) -> NoReturn:
        """No answer in time: ``child`` is ended, and ``message`` raised."""
        with self._lock:
            self._last_error = message
            self._condemn(child, "crashed", message)
        self._end(child)
        raise WorkerTimeout(message)

    def _failed(self, error: ErrorMessage, job_child: ManagedChild) -> None:
        """``error`` answered the job sent to ``job_child``: a fatal one ends that worker (never another the client has
        by then); raises."""
        with self._lock:
            self._last_error = f"{error.code}: {error.message}"
            child = job_child if error.fatal else None
            if error.fatal:
                self._condemn(child, "crashed", f"worker stopped after fatal {error.code}")
            else:
                self._state, self._message = "ready", f"job failed: {error.code}"
        if child is not None:
            if child.poll() is None:
                try:
                    child.wait(10.0)  # a fatal error is followed by the worker's own exit (W45: outside the lock)
                except Exception:  # noqa: BLE001 - terminated below either way
                    pass
            self._end(child)
        raise WorkerMemoryError(error) if error.code == "HOST_MEMORY" else WorkerJobError(error)

    def _crashed(self, request: RenderRequest | LengthRequest, why: str, child: ManagedChild | None, *,
                 kill: bool = False) -> None:  # fmt: skip
        """Record a crash or protocol break of the worker ``request`` was sent to (``child``; never another the client
        has by then), end that worker's tree, and raise.

        The raised message carries the worker's own crash report (its Python traceback, fatal
        error or faulthandler dump; else its last log lines), read after the worker exited and
        its stderr was drained, so the report is complete. The full output stays in the worker
        log (appended per generation, rotated per app run).
        """
        ending = f"GPU worker failed during {request.job_id} ({why})"  # its exit code is known once it has ended
        with self._lock:
            self._last_error = ending
            self._condemn(child, "crashed", ending)
        code = None
        if child is not None and not kill:
            try:
                code = child.wait(10.0)  # W45 (F4): outside the lock (serving() and status() answer meanwhile)
            except Exception:  # noqa: BLE001 - terminated below
                code = None
        self._end(child)  # terminates the tree and joins the output reader
        with self._lock:
            if code is None:
                code = self._last_exit_code
            self._last_exit_code = code
            report = crash_excerpt(child.output.lines()) if child is not None else ""
            message = f"GPU worker failed during {request.job_id} ({why}, exit {describe_exit_code(code)})"
            if self._message is ending:  # (a stop, or a worker started meanwhile, keeps its own state)
                self._message = message
            if code == 1 and "Traceback (most recent call last)" not in report:
                message += "; exit 1 without a Python traceback (a native exit(1) or an external termination)"
            self._last_error = message
        log.error("%s\nworker stderr:\n%s", message, report)
        raise WorkerCrashed(f"{message}\nworker stderr:\n{report}")
    # -- status ----------------------------------------------------------------------

    def status(self) -> WorkerStatus:
        with self._lock:
            if self._state in ("not_started", "bundle_missing"):
                try:
                    self._probe()
                    if self._state == "bundle_missing":
                        self._state, self._message = "not_started", "LTX bundle verified; worker not started"
                except WorkerUnavailable as exc:
                    self._state, self._message = "bundle_missing", str(exc)
            child, ready, last = self._child, self._ready, self._last
            alive = child is not None and child.poll() is None
            if not alive and self._state in ("ready", "busy"):
                self._state, self._message = "crashed", "GPU worker exited"
            return WorkerStatus(
                state=self._state,
                message=self._message,
                ready=alive and ready is not None and self._state in ("ready", "busy"),
                pid=child.pid if alive and child is not None else None,
                worker_pid=ready.worker_pid if alive and ready is not None else None,
                generation=self._generation,
                fake=bool(ready and ready.fake),
                model_bundle_id=ready.model_bundle_id if ready else None,
                device_name=ready.device.name if ready and ready.device else None,
                load_ms=ready.load_ms if ready else None,
                load_count=last.load_count if last else (ready.load_count if ready else None),
                cuda_init_count=last.cuda_init_count if last else (ready.cuda_init_count if ready else None),
                jobs_completed=self._jobs_completed,
                restarts=self._restarts,
                last_exit_code=self._last_exit_code,
                last_job_id=self._last_job_id,
                last_timings=dict(last.timings) if last else None,
                last_peak_vram_bytes=last.peak_vram_bytes if last else None,
                last_error=self._last_error,
            )


def default_worker_config(settings: Any, *, extra_roots: Sequence[Path] = ()) -> WorkerConfig:
    """The worker of ``settings``' app. An app on a state root hands it to the worker explicitly
    (``IATDN_STATE_ROOT``): the worker re-selects the models at its start, and the trained LoRAs live in the state."""
    from i_am_the_director_now.settings import STATE_ROOT_ENV

    from i_am_the_director_now.inference import vram_cap

    state_root = getattr(settings, "state_root", None)
    state = ((STATE_ROOT_ENV, str(state_root)),) if state_root is not None else ()
    return WorkerConfig(
        allow_roots=(settings.media_dir, *extra_roots),
        cwd=settings.local_dir,
        log_file=settings.gpu_worker_log,
        # W48b: the measurement-only VRAM cap reaches the worker only this way (its prefix is never inherited).
        extra_env=(*state, *vram_cap.worker_env()),
    )
