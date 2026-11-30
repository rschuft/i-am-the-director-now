"""Persistent LTX GPU worker child: ``python -m i_am_the_director_now.inference.worker``.

Lifecycle: claim stdout for the protocol (any stray library output is redirected to
stderr), verify the model bundle, initialize CUDA and build the pinned DistilledPipeline
once, emit ``ready``, then serve ``render`` and ``length`` requests from stdin strictly one
at a time until ``shutdown`` or end of input. Logs go to stderr only.

Stdin is read on its own thread (:class:`Inbox`). The worker loads no model ahead of a request (post-S13 W18: W1's
warm-up is gone): its first render fills the models it uses and reports that as its ``loading`` phase.

W57: the worker starts lean when the client sets ``recipe.LEAN_ENV`` (only the transformer's weights stay page-locked);
a ``release_parts`` message between requests turns a full worker lean (:meth:`Worker.release_parts`).

A ``cancel`` (post-S13 W47) is taken off stdin by that thread at once (:meth:`Worker.intercept`), while the render it
names runs; the render's progress callback then stops it at its next check point (a finished denoising step, or the
start of its next phase, never inside a model load) with :class:`~.engine.RenderCancelled`, answered ``CANCELLED``.

Exit codes: 0 clean shutdown, 2 startup failure (bundle/device), 4 fatal CUDA failure; a native
crash exits with its NTSTATUS (the client reports it in hex) after faulthandler's stack dump.
"""

from __future__ import annotations

import argparse
import faulthandler
import logging
import os
import queue
import sys
import threading
import time
from pathlib import Path
from typing import IO, Any

from i_am_the_director_now.inference import protocol, recipe
from i_am_the_director_now.inference.engine import (
    BadRequest,
    Engine,
    RenderCancelled,
    StartupFailure,
    WorkerFailure,
    host_rss_bytes,
    io_read_bytes,
)
from i_am_the_director_now.inference.fake_pipeline import FAKE_ENV, FAKE_STARTUP_ENV, FakePipeline
from i_am_the_director_now.inference.protocol import (
    CancelRequest,
    Complete,
    ErrorMessage,
    LengthRequest,
    LengthResult,
    PartsReleased,
    ProtocolError,
    Progress,
    Ready,
    ReleasePartsRequest,
    RenderRequest,
    ShutdownRequest,
)

LTX_BUNDLE = "ltx"
# The identity LoRAs fused into the bundle this worker serves (the LoRAs of the cast actors of the segments
# that render on it), comma-separated LoRA ids, set by the client per generation; absent or empty: none. An
# IATDN_GPU_WORKER_ name: the client never passes an inherited one on (client.worker_environment), only its variant's.
CAST_LORAS_ENV = "IATDN_GPU_WORKER_CAST_LORAS"
MAX_CONDITIONING_IMAGE_BYTES = 64 << 20
MAX_CONDITIONING_VIDEO_BYTES = 256 << 20  # a motion prefix source (a published 12 s action is a few MB)

EXIT_OK = 0
EXIT_STARTUP = 2
EXIT_FATAL = 4

# W47: how many cancelled job ids the worker keeps (a cancel that arrived after its render ended is never used), and
# the progress phases at which a cancel is never honoured (inside a model fill; ``accepted`` is checked explicitly).
_CANCELS_KEPT = 16
UNCHECKED_PHASES = ("loading", "accepted")

log = logging.getLogger("i_am_the_director_now.gpu_worker")


class ProtocolOut:
    """The only writer of protocol lines (the original stdout)."""

    def __init__(self, stream: IO[bytes]) -> None:
        self._stream = stream
        self._lock = threading.Lock()

    def send(self, message: protocol.WorkerMessage) -> None:
        data = protocol.encode(message)
        with self._lock:
            self._stream.write(data)
            self._stream.flush()


def claim_stdout() -> ProtocolOut:
    """Keep a private handle on stdout for protocol lines; point fd 1 and ``sys.stdout`` at stderr."""
    sys.stdout.flush()
    proto_fd = os.dup(1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return ProtocolOut(os.fdopen(proto_fd, "wb", buffering=0))


def _real_path_within(path: str, roots: tuple[str, ...], what: str) -> Path:
    real = os.path.realpath(path)
    if os.path.normcase(real) != os.path.normcase(path):
        raise BadRequest(f"{what} is not canonical (link or alias): {path}")
    if not any(protocol.is_within(path, root) for root in roots):
        raise BadRequest(f"{what} is outside the managed media roots: {path}")
    return Path(path)


def check_request_paths(request: RenderRequest, roots: tuple[str, ...]) -> Path:
    """Filesystem checks the pure protocol cannot make; returns the output directory."""
    out = _real_path_within(request.output_dir, roots, "output_dir")
    if not out.is_dir():
        raise BadRequest(f"output_dir does not exist: {out}")
    for item in request.conditioning:
        image = _real_path_within(item.path, roots, "conditioning image")
        if not image.is_file():
            raise BadRequest(f"conditioning image does not exist: {image}")
        if image.stat().st_size > MAX_CONDITIONING_IMAGE_BYTES:
            raise BadRequest(f"conditioning image is larger than {MAX_CONDITIONING_IMAGE_BYTES} bytes: {image}")
    if request.prefix is not None:
        clip = _real_path_within(request.prefix.path, roots, "motion prefix")
        if not clip.is_file():
            raise BadRequest(f"motion prefix does not exist: {clip}")
        if clip.stat().st_size > MAX_CONDITIONING_VIDEO_BYTES:
            raise BadRequest(f"motion prefix is larger than {MAX_CONDITIONING_VIDEO_BYTES} bytes: {clip}")
    if request.tail is not None:  # the old take a body redo keeps the end of
        clip = _real_path_within(request.tail.path, roots, "pinned tail")
        if not clip.is_file():
            raise BadRequest(f"pinned tail does not exist: {clip}")
        if clip.stat().st_size > MAX_CONDITIONING_VIDEO_BYTES:
            raise BadRequest(f"pinned tail is larger than {MAX_CONDITIONING_VIDEO_BYTES} bytes: {clip}")
    return out


def cast_loras_env(lora_ids) -> str:
    """The worker environment value naming a cast's identity LoRAs (LoRA ids never hold a comma)."""
    return ",".join(sorted(set(lora_ids)))


def cast_loras_from_env(value: str | None) -> tuple[str, ...]:
    return tuple(x for x in (value or "").split(",") if x)


def verify_ltx_bundle(expected_bundle_id: str):
    """Re-resolve the effective LTX bundle and require the id the app selected at launch.

    The app reads model overrides once at launch and passes that bundle id to every worker
    generation; if the overrides (or a default file) changed since, the ids differ and the worker
    refuses to start rather than adopt a replacement between scenes.
    """
    from i_am_the_director_now.models.resolver import BundleUnavailableError, select_bundle
    from i_am_the_director_now.settings import load_settings

    settings = load_settings()
    try:
        cast = cast_loras_from_env(os.environ.get(CAST_LORAS_ENV))  # the segment cast's identity LoRAs
        bundle = select_bundle(settings, LTX_BUNDLE, cast_loras=cast)
    except BundleUnavailableError as exc:
        raise StartupFailure(str(exc), code="BUNDLE_UNAVAILABLE") from None
    if bundle.bundle_id != expected_bundle_id:
        raise StartupFailure(
            f"the LTX model files are now bundle {bundle.bundle_id}, not {expected_bundle_id} selected at launch "
            "(model overrides changed while the app was running); restart the app to adopt them",
            code="BUNDLE_UNAVAILABLE",
        )
    from i_am_the_director_now.models import layout

    models = layout.models_root(settings)
    log.info("LTX video model %s (bundle %s)", bundle.model or "as downloaded", bundle.bundle_id)
    for f in bundle.identity:
        if f.source == "override":
            log.info("LTX override in use: %s -> %s (%d bytes, sha256 %s)", f.role, f.ref, f.bytes, f.sha256)
        # Where each part is read from (the model folder it lies in; the id names only role and file).
        log.info("LTX part %s (%s) loaded from %s", f.role, f.source, layout.shown(f.path, models))
    return bundle


def load_engine(bundle_id: str) -> Engine:
    lean = os.environ.get(recipe.LEAN_ENV) == "1"  # W57: the app chose the lean retention for this start
    if lean:
        log.info("lean retention (%s): only the transformer's weights stay page-locked", recipe.RETENTION_LEAN)
    if os.environ.get(FAKE_ENV) == "1":
        log.warning("FAKE pipeline selected by %s (test harness); no model is loaded", FAKE_ENV)
        return FakePipeline(bundle_id, os.environ.get(FAKE_STARTUP_ENV), lean=lean)
    bundle = verify_ltx_bundle(bundle_id)
    from i_am_the_director_now.inference.ltx_adapter import LtxAdapter  # the only torch/LTX import path

    if lean:
        return LtxAdapter.load(bundle, duration_head=find_duration_head(), lean=True)
    return LtxAdapter.load(bundle, duration_head=find_duration_head())


def find_duration_head():
    """The verified duration head (optional; ``HeadState.path`` None says why there is none)."""
    from i_am_the_director_now.models.duration_head import HeadState, find_head
    from i_am_the_director_now.settings import load_settings

    try:
        return find_head(load_settings())
    except Exception as exc:  # noqa: BLE001 - the head is optional: the app renders the fallback length
        log.warning("duration head check failed: %s: %s", type(exc).__name__, exc)
        return HeadState(None, "the duration head could not be checked (the GPU worker log has the details)")


_EOF = object()
_TOO_LONG = object()


_READ_CHUNK = 64 * 1024


class Inbox:
    """Request lines from stdin, read on their own thread.

    Items: a line (bytes ending in a newline), :data:`_TOO_LONG` for a line over ``MAX_LINE_BYTES`` (the rest of it
    is skipped) or an unterminated last line, and :data:`_EOF` once at the end of input. The thread reads the file
    descriptor with ``os.read``, never through ``sys.stdin``'s buffered reader: a daemon thread blocked inside that
    reader holds its lock, and the interpreter's shutdown then aborts (measured: exit 0xC0000005)."""

    def __init__(self, fd: int, *, intercept: Any = None) -> None:
        self._fd = fd
        # W47: a line ``intercept`` takes (returns True: a cancel) is handled on this thread and never queued.
        self._intercept = intercept
        self._items: queue.Queue[Any] = queue.Queue()
        self._thread = threading.Thread(target=self._run, name="gpu-worker-stdin", daemon=True)
        self._thread.start()

    def _put(self, item: Any) -> None:
        self._items.put(item)

    def _run(self) -> None:
        pending = b""
        skipping = False  # inside an over-long line: everything up to its newline is dropped
        limit = protocol.MAX_LINE_BYTES
        try:
            while True:
                chunk = os.read(self._fd, _READ_CHUNK)
                if not chunk:
                    break
                pending += chunk
                while True:
                    end = pending.find(b"\n")
                    if end < 0:
                        if len(pending) > limit:
                            if not skipping:
                                self._put(_TOO_LONG)
                            skipping, pending = True, b""
                        break
                    line, pending = pending[: end + 1], pending[end + 1 :]
                    if skipping:
                        skipping = False
                    elif len(line) > limit:
                        self._put(_TOO_LONG)
                    elif self._intercept is None or not self._intercept(line):
                        self._put(line)
            if pending and not skipping:
                self._put(_TOO_LONG)  # an unterminated last line
        except OSError:
            pass
        finally:
            self._put(_EOF)

    def get(self) -> Any:
        return self._items.get()


class Worker:
    def __init__(self, engine: Engine, out: ProtocolOut, generation: int, roots: tuple[str, ...]) -> None:
        self.engine = engine
        self.out = out
        self.generation = generation
        self.roots = roots
        self.jobs_completed = 0
        # W47: the jobs a ``cancel`` named (the render in flight, or one already ended: then it is never used), the
        # latest few, filled by the stdin thread and read by the render's progress callback.
        self._cancel_lock = threading.Lock()
        self._cancelled: dict[str, None] = {}

    def intercept(self, line: bytes) -> bool:
        """On the stdin thread: a ``cancel`` line is recorded at once (True: consumed); every other line is left for
        :meth:`serve` (False), a malformed one included."""
        if b'"cancel"' not in line:
            return False
        try:
            message = protocol.decode_server_message(line)
        except ProtocolError:
            return False
        if not isinstance(message, CancelRequest):
            return False
        with self._cancel_lock:
            self._cancelled[message.job_id] = None
            while len(self._cancelled) > _CANCELS_KEPT:
                self._cancelled.pop(next(iter(self._cancelled)))
        log.info("cancel received for %s", message.job_id)
        return True

    def _check_cancel(self, job_id: str) -> None:
        with self._cancel_lock:
            cancelled = job_id in self._cancelled
        if cancelled:
            raise RenderCancelled(f"job {job_id} was cancelled")

    def ready(self) -> None:
        e = self.engine
        self.out.send(
            Ready(
                worker_pid=os.getpid(),
                generation=self.generation,
                model_bundle_id=e.model_bundle_id,
                recipe_id=recipe.RECIPE_ID,
                fake=e.fake,
                device=e.device,
                load_ms=round(e.load_ms, 3),
                load_count=e.load_count,
                cuda_init_count=e.cuda_init_count,
            )
        )

    def serve(self, inbox: Inbox) -> int:
        while True:
            line = inbox.get()
            if line is _EOF:
                log.info("stdin closed; exiting")
                return EXIT_OK
            if line is _TOO_LONG:
                self._error(None, "BAD_REQUEST", f"request line exceeds {protocol.MAX_LINE_BYTES} bytes", False)
                continue
            if not line.strip():
                continue
            try:
                message = protocol.decode_server_message(line)
            except ProtocolError as exc:
                self._error(protocol.peek_job_id(line), "BAD_REQUEST", str(exc), False)
                continue
            if isinstance(message, ShutdownRequest):
                log.info("shutdown requested")
                return EXIT_OK
            if isinstance(message, CancelRequest):  # a cancel the stdin thread did not take (no intercept): no job runs
                continue
            if isinstance(message, LengthRequest):
                code = self.length(message)
                if code is not None:
                    return code
                continue
            if isinstance(message, ReleasePartsRequest):
                self.release_parts()
                continue
            code = self.run(message)
            if code is not None:
                return code

    def run(self, request: RenderRequest) -> int | None:
        """Run one job; returns an exit code only when the worker must stop."""
        try:
            if request.model_bundle_id != self.engine.model_bundle_id:
                raise BadRequest(
                    f"request is for bundle {request.model_bundle_id}; this worker holds {self.engine.model_bundle_id}"
                )
            output_dir = check_request_paths(request, self.roots)
            self.out.send(Progress(request.job_id, "accepted"))
            self._check_cancel(request.job_id)
            read_before = io_read_bytes()
            started = time.perf_counter()
            result = self.engine.render(
                request, output_dir,
                lambda phase, step=None, steps=None: self._progress(request.job_id, phase, step, steps, check=True),
            )  # fmt: skip
            total_ms = (time.perf_counter() - started) * 1000.0
            read_bytes = max(0, io_read_bytes() - read_before)
            media = str(result.media_path)
            if not protocol.is_within(media, request.output_dir) or not result.media_path.is_file():
                raise WorkerFailure(f"engine did not produce its output inside output_dir: {media}")
        except RenderCancelled as exc:
            log.info("job %s stopped: %s", request.job_id, exc)
            self._error(request.job_id, exc.code, str(exc), False)
            return None
        except WorkerFailure as exc:
            log.error("job %s failed: %s %s", request.job_id, exc.code, exc)
            self._error(request.job_id, exc.code, str(exc), exc.fatal)
            return EXIT_FATAL if exc.fatal else None
        except Exception as exc:  # noqa: BLE001 - reported to the supervisor, the worker survives
            log.exception("job %s failed", request.job_id)
            self._error(request.job_id, "INTERNAL", f"{type(exc).__name__}: {exc}", False)
            return None
        finally:
            with self._cancel_lock:
                self._cancelled.pop(request.job_id, None)
        self.jobs_completed += 1
        e = self.engine
        self.out.send(
            Complete(
                job_id=request.job_id,
                revision=request.revision,
                mode=request.mode,
                model_bundle_id=e.model_bundle_id,
                media_path=media,
                media_format=result.media_format,
                width=result.width,
                height=result.height,
                stage1_width=result.stage1_width,
                stage1_height=result.stage1_height,
                fps=result.fps,
                frames=result.frames,
                has_audio=result.has_audio,
                audio_sample_rate=result.audio_sample_rate,
                duration_s=round(result.duration_s, 6),
                timings={
                    "conditioning_ms": round(result.conditioning_ms, 3),
                    "diffusion_ms": round(result.diffusion_ms, 3),
                    "decode_ms": round(result.decode_ms, 3),
                    "encode_ms": round(result.encode_ms, 3),
                    "total_ms": round(total_ms, 3),
                },
                peak_vram_bytes=result.peak_vram_bytes,
                peak_vram_reserved_bytes=result.peak_vram_reserved_bytes,
                vram_allocated_after_bytes=result.vram_allocated_after_bytes,
                vram_reserved_after_bytes=result.vram_reserved_after_bytes,
                host_rss_bytes=host_rss_bytes(),
                io_read_bytes=read_bytes,
                worker_pid=os.getpid(),
                load_count=e.load_count,
                cuda_init_count=e.cuda_init_count,
                jobs_completed=self.jobs_completed,
                splice=result.splice,
            )
        )
        return None

    def length(self, request: LengthRequest) -> int | None:
        """The duration head's prediction for one prompt; a failure is the answer's ``failure``, and the app then uses
        the fallback length. W56: a fatal failure (the computer's memory ran short while the prompt encoder filled its
        weights, :class:`~.engine.HostMemoryShort`) is answered as an ``error`` and the worker exits (returns its exit
        code), as after a render."""
        started = time.perf_counter()
        try:
            if request.model_bundle_id != self.engine.model_bundle_id:
                raise BadRequest(
                    f"request is for bundle {request.model_bundle_id}; this worker holds {self.engine.model_bundle_id}"
                )
            refresh = getattr(self.engine, "refresh_duration_head", None)
            if refresh is not None:  # W16: a head downloaded after this worker started is picked up here
                refresh(find_duration_head)
            predict = getattr(self.engine, "predict_length", None)
            if predict is None:
                prediction = None
                failure, head = "this engine has no duration head", None
            else:
                prediction = predict(request.prompt, request.fps)
                failure, head = prediction.failure, prediction.head
            seconds = None if prediction is None else prediction.seconds
            if seconds is not None and (seconds != seconds or seconds < 0 or seconds == float("inf")):
                seconds, failure = None, f"the duration head predicted {seconds!r}"
        except WorkerFailure as exc:
            if exc.fatal:
                log.error("length %s failed: %s %s", request.job_id, exc.code, exc)
                self._error(request.job_id, exc.code, str(exc), True)
                return EXIT_FATAL
            log.exception("length %s failed", request.job_id)
            seconds, failure, head = None, f"{type(exc).__name__}: {exc}"[:500], None
        except Exception as exc:  # noqa: BLE001 - the answer says why; the worker survives
            log.exception("length %s failed", request.job_id)
            seconds, failure, head = None, f"{type(exc).__name__}: {exc}"[:500], None
        ms = round((time.perf_counter() - started) * 1000.0, 3)
        log.info("length %s: %s in %.0f ms (%s)", request.job_id,
                 f"{seconds:.3f} s" if seconds is not None else f"none ({failure})", ms, head)  # fmt: skip
        self.out.send(LengthResult(request.job_id, seconds, None if seconds is not None else failure or "unknown",
                                   head, ms))  # fmt: skip

    def release_parts(self) -> None:
        """W57: drop the optional parts' page-locked weights and run lean from now on; answered ``parts_released``. A
        failure is answered as an ``error`` without a job (the client then stops the worker as before)."""
        started = time.perf_counter()
        try:
            freed, retained = self.engine.release_parts()
        except Exception as exc:  # noqa: BLE001 - reported; the client stops the worker instead
            log.exception("releasing the optional parts failed")
            self._error(None, "INTERNAL", f"{type(exc).__name__}: {exc}", False)
            return
        ms = round((time.perf_counter() - started) * 1000.0, 3)
        log.info("optional parts released: %d bytes dropped, %d retained, %.0f ms", freed, retained, ms)
        self.out.send(PartsReleased(int(freed), int(retained), ms))

    def _progress(self, job_id: str, phase: str, step: int | None = None, steps: int | None = None, *,
                  check: bool = False) -> None:  # fmt: skip
        """Report the phase or step. ``check`` (a render's callback): then stop the render if it was cancelled - after
        a finished step or at a phase's start, never at ``loading`` (a model unit is being filled: stopping there could
        leave it half filled)."""
        if phase in protocol.PHASES:
            try:
                message = Progress(job_id, phase, step, steps)
            except ProtocolError:  # a malformed step count is dropped; the phase itself is still reported
                message = Progress(job_id, phase)
            self.out.send(message)
        if check and phase not in UNCHECKED_PHASES:
            self._check_cancel(job_id)

    def _error(self, job_id: str | None, code: str, message: str, fatal: bool) -> None:
        self.out.send(ErrorMessage(job_id, code, message, fatal))


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="i_am_the_director_now.inference.worker")
    parser.add_argument("--generation", type=int, required=True)
    parser.add_argument("--bundle-id", required=True)
    parser.add_argument("--allow-root", action="append", required=True, help="managed media root (repeatable)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    out = claim_stdout()
    # A native crash (access violation in CUDA or a mapped buffer) leaves no Python traceback;
    # faulthandler writes the faulting exception and every thread's stack to the log (stderr).
    faulthandler.enable(file=sys.stderr, all_threads=True)
    logging.basicConfig(stream=sys.stderr, level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    roots = tuple(protocol.checked_local_path(os.path.realpath(r), "allow-root") for r in args.allow_root)
    log.info("GPU worker pid %d generation %d starting", os.getpid(), args.generation)
    try:
        engine = load_engine(args.bundle_id)
    except WorkerFailure as exc:
        log.error("startup failed: %s %s", exc.code, exc)
        out.send(ErrorMessage(None, exc.code, str(exc), True))
        return EXIT_STARTUP
    except Exception as exc:  # noqa: BLE001
        log.exception("startup failed")
        out.send(ErrorMessage(None, "INTERNAL", f"{type(exc).__name__}: {exc}", True))
        return EXIT_STARTUP
    worker = Worker(engine, out, args.generation, roots)
    inbox = Inbox(sys.stdin.fileno(), intercept=worker.intercept)
    worker.ready()
    try:
        return worker.serve(inbox)
    finally:
        engine.close()
        log.info("GPU worker pid %d exiting", os.getpid())


if __name__ == "__main__":
    sys.exit(main())
