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

Post-S13 W1: with ``WorkerConfig.warm_up`` every worker generation starts with ``--warm-up`` and warms itself right
after ``ready``; its ``warm_up`` reports are taken off the protocol stream by the reader (they belong to no job) and
kept as the generation's warm-up state (:meth:`GpuWorkerClient.warm_up_view`); ``observer`` is called after each.
A job sent while the worker warms up is sent as always: the worker yields to it.
"""

from __future__ import annotations

import logging
import os
import queue
import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any

from i_am_the_director_now.childproc import ManagedChild, child_environment, crash_excerpt, describe_exit_code
from i_am_the_director_now.inference import protocol
from i_am_the_director_now.inference.protocol import (
    Complete,
    ErrorMessage,
    LengthRequest,
    LengthResult,
    Progress,
    ProtocolError,
    Ready,
    RenderRequest,
    ShutdownRequest,
    WarmUp,
)

BUNDLE_MISSING_MESSAGE = "LTX bundle not installed — run bootstrap -Models after Hugging Face access"
WORKER_MODULE = "i_am_the_director_now.inference.worker"
_QUEUE_LIMIT = 256
_DRAIN_S = 10.0  # bound on reading a dead worker's remaining stderr

log = logging.getLogger("i_am_the_director_now.gpu_worker_client")
_EOF = object()


class WorkerError(RuntimeError):
    """The GPU worker could not serve a request."""


class WorkerUnavailable(WorkerError):
    """No usable worker: bundle missing, start failed, or restart budget exhausted."""


class WorkerBusy(WorkerError):
    """A job is already running; the coordinator sends one job at a time."""


class WorkerCrashed(WorkerError):
    """The worker process ended or broke protocol during a job."""


class WorkerTimeout(WorkerError):
    """A job exceeded its deadline; the worker was terminated."""


class WorkerJobError(WorkerError):
    """The worker reported a protocol ``error`` for the job."""

    def __init__(self, message: ErrorMessage) -> None:
        super().__init__(f"{message.code}: {message.message}")
        self.code = message.code
        self.fatal = message.fatal
        self.detail = message.message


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
    warm_up: bool = False  # post-S13 W1: every generation warms itself right after ready (the app's launch config)


@dataclass(frozen=True)
class WorkerStatus:
    state: str  # not_started | bundle_missing | starting | ready | busy | crashed | failed | stopped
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
    warm_up: dict[str, Any] | None = None  # post-S13 W1: the running generation's warm-up (warm_up_view)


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
    if cfg.warm_up:
        args.append("--warm-up")
    return args


def worker_environment(cfg: WorkerConfig) -> dict[str, str]:
    # No tokens or test switches inherited; the fake pipeline needs an explicit harness opt-in.
    return child_environment(
        drop_prefixes=("HF_", "HUGGING_FACE_", "IATDN_GPU_WORKER_", "IATDN_REFERENCE_ADAPTER"),
        drop_names=("IATDN_MODEL_PICKS",),  # post-S13 U5: only the app's own video picks reach the worker
        extra=dict(cfg.extra_env),
    )


class _Reader:
    """Reads one child's stdout into a bounded queue of parsed protocol messages; ``warm_up`` reports (post-S13 W1)
    go to ``on_warm`` instead (they belong to no job)."""

    def __init__(self, stream: IO[bytes], on_warm: Callable[[WarmUp], None] | None = None) -> None:
        self.messages: queue.Queue[Any] = queue.Queue(maxsize=_QUEUE_LIMIT)
        self._stream = stream
        self._on_warm = on_warm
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
                if isinstance(message, WarmUp):
                    if self._on_warm is not None:
                        self._on_warm(message)
                    continue
                self.messages.put(message)
        except (OSError, ValueError):
            pass
        finally:
            self.messages.put(_EOF)


class GpuWorkerClient:
    def __init__(
        self,
        cfg: WorkerConfig,
        *,
        bundle_probe: Callable[[], str],
        spawn: Callable[..., ManagedChild] = ManagedChild,
        variants: dict[str, tuple[tuple[str, str], ...]] | None = None,
    ) -> None:
        """``variants`` (post-S13 I5b): bundle id -> the extra environment of a worker serving that bundle (e.g.
        identity hold's bundle with the reference adapter fused). A request for another known variant than the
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
        self._child: ManagedChild | None = None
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
        # Post-S13 W1: the warm-up of the worker generation that reported last ({"child": ..., view fields}), and who
        # to tell after each report (the scene runtime; called on the reader thread, outside the client's locks).
        self._warm: dict[str, Any] | None = None
        self.observer: Callable[[], None] | None = None

    # -- lifecycle -------------------------------------------------------------------

    @property
    def generation(self) -> int:
        return self._generation

    def _alive(self) -> bool:
        return self._child is not None and self._child.poll() is None and self._ready is not None

    def select(self, bundle_id: str) -> None:
        """Make ``bundle_id`` (a known variant) the bundle the next worker start serves (post-S13 I5b)."""
        if bundle_id not in self._variants:
            raise WorkerError(f"bundle {bundle_id} is not a variant of this client")
        with self._lock:
            self._target = bundle_id

    def adopt(self, bundle_id: str, variants: dict[str, tuple[tuple[str, str], ...]] | None = None, *,
              keep: bool = False) -> None:
        """Serve ``bundle_id`` (and ``variants``) from the next worker start on (post-S13 L1b: the models were
        re-selected after a LoRA was trained, while no worker ran). A running worker is not touched.

        ``keep`` (post-S13 U5, a pick applied at a scene start): the known variants stay known too (the new ones win),
        so a render of the scene still running on the previous bundle switches back to it rather than failing."""
        with self._lock:
            self._probe = pinned_bundle_probe(bundle_id)
            merged = dict(self._variants) if keep else {}
            merged.update(variants or {})
            self._variants = merged
            self._target = None

    def serving(self) -> str | None:
        """The bundle the running, ready worker serves; None when no worker is ready (post-S13 I8)."""
        with self._lock:
            return self._ready.model_bundle_id if self._alive() and self._ready is not None else None

    def switch_to(self, bundle_id: str) -> Ready:
        """Serve ``bundle_id`` (a known variant) now: the running worker is shut down cleanly between jobs and a
        worker for ``bundle_id`` is started (post-S13 I8: a scene's bundle, switched before its first render). Never
        two workers at once; a switch is not a crash restart (no restart budget is spent)."""
        if not self._job_lock.acquire(blocking=False):
            raise WorkerBusy("a GPU job is already running")
        try:
            self.select(bundle_id)
            if self.serving() not in (None, bundle_id):
                log.info("GPU worker switching bundle %s -> %s (scene start)", self.serving(), bundle_id)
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
                self._reap()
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
                self._state, self._message = "starting", f"starting GPU worker generation {generation}"
                env = worker_environment(self.cfg)
                env.update(dict(self._variants.get(bundle_id, ())))
                child = self._spawn(
                    build_worker_args(self.cfg, generation, bundle_id),
                    env=env,
                    cwd=self.cfg.cwd,
                    log_file=self.cfg.log_file,
                    protocol_pipes=True,
                )
                reader = _Reader(child.stdout, self._warm_reporter(child, generation, bundle_id))
                self._child, self._reader = child, reader
            try:
                ready = self._wait_ready(child, reader, generation, bundle_id)
            except BaseException as exc:
                with self._lock:
                    if self._child is child:  # not already reaped by stop() (an app shutting down)
                        self._kill()
                        self._state, self._message = "failed", str(exc)
                raise
            with self._lock:
                if self._child is not child:  # stop() reaped it between ready and here
                    raise WorkerUnavailable("GPU worker stopped during startup")
                self._generation, self._ready = generation, ready
                self._state, self._message = "ready", "GPU worker ready" + (" (FAKE pipeline)" if ready.fake else "")
            return ready

    # -- warm-up (post-S13 W1) -------------------------------------------------------

    def _warm_reporter(self, child: ManagedChild, generation: int, bundle_id: str) -> Callable[[WarmUp], None]:
        def report(message: WarmUp) -> None:
            view = {"state": message.state, "generation": generation, "bundle_id": bundle_id, "ms": message.ms,
                    "parts": message.parts, "detail": message.detail, "waited_ms": message.waited_ms,
                    "figures": message.figures, "at": time.time()}  # fmt: skip
            with self._lock:
                self._warm = {"child": child, **view}
            if message.final:
                log.info("GPU worker generation %d warm-up %s in %s ms%s", generation, message.state, message.ms,
                         f" ({message.detail})" if message.detail else "")  # fmt: skip
            observer = self.observer
            if observer is not None:
                try:
                    observer()
                except Exception:  # noqa: BLE001 - display only; never breaks the protocol reader
                    log.exception("warm-up observer failed")

        return report

    def warm_up_view(self) -> dict[str, Any] | None:
        """The running worker's warm-up: ``state`` (running | done | preempted | stopped | failed | unsupported), its
        times and figures; None when no worker of this client reported one (or that worker is gone)."""
        with self._lock:
            warm = self._warm
            if warm is None or warm["child"] is not self._child or self._child is None or self._child.poll() is not None:
                return None
            return {k: v for k, v in warm.items() if k != "child"}

    def warming(self) -> bool:
        """True while the running worker warms itself (a job sent now makes it yield)."""
        view = self.warm_up_view()
        return view is not None and view["state"] == "running"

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

        A worker that is still starting (loading, or warming its prompt cache) does not read
        its stdin yet, so it is terminated at once instead of waiting out the shutdown timeout.
        """
        with self._lock:
            child = self._child
            if child is not None and child.poll() is None and self._ready is not None:
                try:
                    child.stdin.write(protocol.encode(ShutdownRequest()))
                    child.stdin.flush()
                    child.wait(self.cfg.shutdown_timeout_s)
                except Exception:  # noqa: BLE001 - fall through to tree termination
                    pass
            self._reap()
            self._state, self._message = "stopped", "GPU worker stopped"

    def _kill(self) -> None:
        self._ready = None
        self._reap()

    def _reap(self) -> None:
        child, self._child = self._child, None
        self._ready = None
        if child is not None:
            self._last_exit_code = child.terminate_tree()
        self._reader = None

    def _tail(self, lines: int = 20) -> str:
        child = self._child
        return "\n".join(child.output.lines()[-lines:]) if child is not None else ""

    def log_tail(self) -> list[str]:
        child = self._child
        return child.output.lines() if child is not None else []

    # -- jobs ------------------------------------------------------------------------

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
                self._state, self._last_job_id = "busy", request.job_id
            try:
                child.stdin.write(protocol.encode(request))
                child.stdin.flush()
            except OSError:
                self._crashed(request, "stdin closed")
            deadline = time.monotonic() + timeout_s
            while True:
                item = self._next(reader, deadline)
                if item is None:
                    with self._lock:
                        self._kill()
                        self._state = "crashed"
                        self._last_error = self._message = f"job {request.job_id} exceeded {timeout_s:g}s; worker terminated"
                    raise WorkerTimeout(self._message)
                if item is _EOF:
                    self._crashed(request, "worker exited")
                if isinstance(item, ProtocolError):
                    self._crashed(request, f"protocol violation: {item}", kill=True)
                if isinstance(item, Progress) and item.job_id == request.job_id:
                    if on_progress is not None:
                        on_progress(item)
                    continue
                if isinstance(item, Complete) and item.job_id == request.job_id:
                    return self._completed(request, ready, item)
                if isinstance(item, ErrorMessage) and item.job_id == request.job_id:
                    self._failed(item)
                self._crashed(request, f"unexpected {type(item).__name__} for another job", kill=True)
        finally:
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
                # Post-S13 I5b: another variant (identity hold switched): the running worker finished its last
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
        """Post-S13 D6: the worker's duration-head prediction for one prompt (one ``length`` exchange, under the job
        lock, on the worker that will render it). A crash or timeout is handled as for a render."""
        if not self._job_lock.acquire(blocking=False):
            raise WorkerBusy("a GPU job is already running")
        try:
            child, ready, reader = self._worker_for(request.model_bundle_id, request.job_id)
            with self._lock:
                self._state, self._last_job_id = "busy", request.job_id
            try:
                child.stdin.write(protocol.encode(request))
                child.stdin.flush()
            except OSError:
                self._crashed(request, "stdin closed")
            deadline = time.monotonic() + timeout_s
            while True:
                item = self._next(reader, deadline)
                if item is None:
                    with self._lock:
                        self._kill()
                        self._state = "crashed"
                        self._last_error = self._message = (f"length {request.job_id} exceeded {timeout_s:g}s; "
                                                            "worker terminated")  # fmt: skip
                    raise WorkerTimeout(self._message)
                if item is _EOF:
                    self._crashed(request, "worker exited")
                if isinstance(item, ProtocolError):
                    self._crashed(request, f"protocol violation: {item}", kill=True)
                if isinstance(item, LengthResult) and item.job_id == request.job_id:
                    with self._lock:
                        self._state, self._message = "ready", f"length of {request.job_id}"
                    return item
                if isinstance(item, ErrorMessage) and item.job_id == request.job_id:
                    self._failed(item)
                self._crashed(request, f"unexpected {type(item).__name__} for another job", kill=True)
        finally:
            self._job_lock.release()

    def _completed(self, request: RenderRequest, ready: Ready, done: Complete) -> Complete:

        if not protocol.is_within(done.media_path, request.output_dir):
            self._crashed(request, f"media outside output_dir: {done.media_path}", kill=True)
        if (done.media_format == protocol.MEDIA_FORMAT_FAKE) != ready.fake:
            self._crashed(request, "media format does not match the worker kind", kill=True)
        with self._lock:
            self._jobs_completed += 1
            self._last = done
            self._last_error = None
            self._state, self._message = "ready", f"completed {done.job_id}"
        return done

    def _failed(self, error: ErrorMessage) -> None:
        with self._lock:
            self._last_error = f"{error.code}: {error.message}"
            if error.fatal:
                child = self._child
                if child is not None and child.poll() is None:
                    try:
                        child.wait(10.0)  # a fatal error is followed by the worker's own exit
                    except Exception:  # noqa: BLE001 - terminated below either way
                        pass
                self._kill()
                self._state, self._message = "crashed", f"worker stopped after fatal {error.code}"
            else:
                self._state, self._message = "ready", f"job failed: {error.code}"
        raise WorkerJobError(error)

    def _crashed(self, request: RenderRequest | LengthRequest, why: str, *, kill: bool = False) -> None:
        """Record a crash or protocol break, make sure the worker tree is gone, and raise.

        The raised message carries the worker's own crash report (its Python traceback, fatal
        error or faulthandler dump; else its last log lines), read after the worker exited and
        its stderr was drained, so the report is complete. The full output stays in the worker
        log (appended per generation, rotated per app run).
        """
        with self._lock:
            child = self._child
            code = None
            if child is not None and not kill:
                try:
                    code = child.wait(10.0)
                except Exception:  # noqa: BLE001 - terminated below
                    code = None
            self._kill()  # terminates the tree and joins the output reader
            if code is None:
                code = self._last_exit_code
            self._last_exit_code = code
            report = crash_excerpt(child.output.lines()) if child is not None else ""
            self._state = "crashed"
            self._last_error = self._message = (
                f"GPU worker failed during {request.job_id} ({why}, exit {describe_exit_code(code)})"
            )
            if code == 1 and "Traceback (most recent call last)" not in report:
                self._last_error += "; exit 1 without a Python traceback (a native exit(1) or an external termination)"
            message = self._last_error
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
                warm_up=None if self._warm is None or self._warm["child"] is not child or not alive
                else {k: v for k, v in self._warm.items() if k != "child"},
            )


def default_worker_config(settings: Any, *, extra_roots: Sequence[Path] = (), warm_up: bool = False) -> WorkerConfig:
    """The worker of ``settings``' app. Post-S13 L1b: an app on a state root hands it to the worker explicitly
    (``IATDN_STATE_ROOT``): the worker re-selects the models at its start, and the trained LoRAs live in the state.
    Post-S13 W1: ``warm_up`` (the app's launch) makes every generation warm itself right after ``ready``."""
    from i_am_the_director_now.settings import STATE_ROOT_ENV

    state_root = getattr(settings, "state_root", None)
    return WorkerConfig(
        allow_roots=(settings.media_dir, *extra_roots),
        cwd=settings.local_dir,
        log_file=settings.gpu_worker_log,
        extra_env=((STATE_ROOT_ENV, str(state_root)),) if state_root is not None else (),
        warm_up=warm_up,
    )
