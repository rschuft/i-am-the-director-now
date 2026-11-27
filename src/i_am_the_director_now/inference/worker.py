"""Persistent LTX GPU worker child: ``python -m i_am_the_director_now.inference.worker``.

Lifecycle: claim stdout for the protocol (any stray library output is redirected to
stderr), verify the model bundle, initialize CUDA and build the pinned DistilledPipeline
once, emit ``ready``, then serve ``render`` and ``length`` (post-S13 D6) requests from stdin strictly one
at a time until ``shutdown`` or end of input. Logs go to stderr only.

Post-S13 W1: stdin is read on its own thread (:class:`Inbox`), and a worker started with ``--warm-up`` warms itself
right after ``ready`` (``engine.warm_up``: the weights a first render would fill), reporting ``warm_up`` messages. The
warm-up yields as soon as any line is waiting (a request, ``shutdown`` or end of input), at its next step, and the
waiting request is then served exactly as without a warm-up.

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
    StartupFailure,
    WorkerFailure,
    host_rss_bytes,
    io_read_bytes,
)
from i_am_the_director_now.inference.fake_pipeline import FAKE_ENV, FAKE_STARTUP_ENV, FakePipeline
from i_am_the_director_now.inference.protocol import (
    Complete,
    ErrorMessage,
    LengthRequest,
    LengthResult,
    ProtocolError,
    Progress,
    Ready,
    RenderRequest,
    ShutdownRequest,
    WarmUp,
)

LTX_BUNDLE = "ltx"
# The identity-hold bundle this worker serves, set by the client per generation: "1" = the MSR reference adapter
# fused (post-S13 I5b), "ingredients" = the reference-sheet IC-LoRA fused (post-S13 I7), else the plain bundle.
REFERENCE_ADAPTER_ENV = "IATDN_REFERENCE_ADAPTER"
HOLD_ENV_MSR = "1"
HOLD_ENV_INGREDIENTS = "ingredients"
# Post-S13 L1: the identity LoRAs fused into the bundle this worker serves (the LoRAs of the cast actors of the segments
# that render on it), comma-separated LoRA ids, set by the client per generation; absent or empty: none. An
# IATDN_GPU_WORKER_ name: the client never passes an inherited one on (client.worker_environment), only its variant's.
CAST_LORAS_ENV = "IATDN_GPU_WORKER_CAST_LORAS"
MAX_CONDITIONING_IMAGE_BYTES = 64 << 20
MAX_CONDITIONING_VIDEO_BYTES = 256 << 20  # a motion prefix source (a published 12 s action is a few MB)

EXIT_OK = 0
EXIT_STARTUP = 2
EXIT_FATAL = 4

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
    if request.tail is not None:  # post-S13 R1: the old take a body redo keeps the end of
        clip = _real_path_within(request.tail.path, roots, "pinned tail")
        if not clip.is_file():
            raise BadRequest(f"pinned tail does not exist: {clip}")
        if clip.stat().st_size > MAX_CONDITIONING_VIDEO_BYTES:
            raise BadRequest(f"pinned tail is larger than {MAX_CONDITIONING_VIDEO_BYTES} bytes: {clip}")
    if request.reference_sheet is not None:  # post-S13 I7 (its SHA-256 is verified when the engine reads it)
        sheet = _real_path_within(request.reference_sheet.path, roots, "reference sheet")
        if not sheet.is_file():
            raise BadRequest(f"reference sheet does not exist: {sheet}")
        if sheet.stat().st_size > MAX_CONDITIONING_IMAGE_BYTES:
            raise BadRequest(f"reference sheet is larger than {MAX_CONDITIONING_IMAGE_BYTES} bytes: {sheet}")
    if request.reference_adapter is not None:  # post-S13 I5: the references are read only when they condition
        for ref in request.references or ():
            image = _real_path_within(ref.path, roots, "reference image")
            if not image.is_file():
                raise BadRequest(f"reference image does not exist: {image}")
            if image.stat().st_size > MAX_CONDITIONING_IMAGE_BYTES:
                raise BadRequest(f"reference image is larger than {MAX_CONDITIONING_IMAGE_BYTES} bytes: {image}")
    return out


def check_reference_adapter(request: RenderRequest, engine: Engine) -> None:
    """A request's reference adapter (post-S13 I5) or reference-sheet LoRA (post-S13 I7) must be exactly the one
    this worker loaded."""
    sheet = request.reference_sheet
    if sheet is not None:
        loaded = getattr(engine, "reference_sheet_lora_id", None)
        if loaded is None:
            raise BadRequest(f"request conditions through reference-sheet LoRA {sheet.lora_id}; this worker loaded none")
        if (sheet.lora_id, sheet.lora_sha256) != tuple(loaded):
            raise BadRequest(f"request conditions through reference-sheet LoRA {sheet.lora_id} "
                             f"({sheet.lora_sha256[:12]}); this worker holds {loaded[0]} ({loaded[1][:12]})")
    wanted = request.reference_adapter
    if wanted is None:
        return
    held = getattr(engine, "reference_adapter_id", None)
    if held is None:
        raise BadRequest(f"request conditions through reference adapter {wanted.id}; this worker loaded none")
    if (wanted.id, wanted.sha256) != tuple(held):
        raise BadRequest(f"request conditions through reference adapter {wanted.id} ({wanted.sha256[:12]}); "
                         f"this worker holds {held[0]} ({held[1][:12]})")


def cast_loras_env(lora_ids) -> str:
    """The worker environment value naming a cast's identity LoRAs (post-S13 L1; LoRA ids never hold a comma)."""
    return ",".join(sorted(set(lora_ids)))


def cast_loras_from_env(value: str | None) -> tuple[str, ...]:
    return tuple(x for x in (value or "").split(",") if x)


def verify_ltx_bundle(expected_bundle_id: str):
    """Re-resolve the effective LTX bundle and require the id the app selected at launch.

    The app reads model overrides once at launch and passes that bundle id to every worker
    generation; if the overrides (or a default file) changed since, the ids differ and the worker
    refuses to start rather than adopt a replacement between scenes.
    """
    from i_am_the_director_now.models.resolver import BundleUnavailableError, select_bundle, select_ingredients_bundle
    from i_am_the_director_now.settings import load_settings

    settings = load_settings()
    try:
        # Post-S13 I5b: the client says per generation whether this is the identity-hold bundle (the reference
        # adapter fused) or the plain one. Post-S13 I8: the Ingredients bundle is the official transformer's.
        hold = os.environ.get(REFERENCE_ADAPTER_ENV)
        cast = cast_loras_from_env(os.environ.get(CAST_LORAS_ENV))  # post-S13 L1: the segment cast's identity LoRAs
        if hold == HOLD_ENV_INGREDIENTS:
            bundle = select_ingredients_bundle(settings, cast_loras=cast)
        else:
            bundle = select_bundle(settings, LTX_BUNDLE, reference_adapter=hold == HOLD_ENV_MSR, cast_loras=cast)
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
        # Post-S13 L7: where each part is read from (the model folder it lies in; the id names only role and file).
        log.info("LTX part %s (%s) loaded from %s", f.role, f.source, layout.shown(f.path, models))
    return bundle


def load_engine(bundle_id: str) -> Engine:
    if os.environ.get(FAKE_ENV) == "1":
        log.warning("FAKE pipeline selected by %s (test harness); no model is loaded", FAKE_ENV)
        return FakePipeline(bundle_id, os.environ.get(FAKE_STARTUP_ENV))
    bundle = verify_ltx_bundle(bundle_id)
    from i_am_the_director_now.inference.ltx_adapter import LtxAdapter  # the only torch/LTX import path

    return LtxAdapter.load(bundle, duration_head=find_duration_head())


def find_duration_head():
    """Post-S13 D6: the verified duration head (optional; ``HeadState.path`` None says why there is none)."""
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
    """Request lines from stdin, read on their own thread (post-S13 W1), so the warm-up can see one waiting.

    Items: a line (bytes ending in a newline), :data:`_TOO_LONG` for a line over ``MAX_LINE_BYTES`` (the rest of it
    is skipped) or an unterminated last line, and :data:`_EOF` once at the end of input. :meth:`pending` is true while
    an item waits; :meth:`first_waiting` is when the oldest waiting item arrived (``time.perf_counter``). The thread
    reads the file descriptor with ``os.read``, never through ``sys.stdin``'s buffered reader: a daemon thread blocked
    inside that reader holds its lock, and the interpreter's shutdown then aborts (measured: exit 0xC0000005)."""

    def __init__(self, fd: int) -> None:
        self._fd = fd
        self._items: queue.Queue[tuple[Any, float]] = queue.Queue()
        self._thread = threading.Thread(target=self._run, name="gpu-worker-stdin", daemon=True)
        self._thread.start()

    def _put(self, item: Any) -> None:
        self._items.put((item, time.perf_counter()))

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
                    else:
                        self._put(line)
            if pending and not skipping:
                self._put(_TOO_LONG)  # an unterminated last line
        except OSError:
            pass
        finally:
            self._put(_EOF)

    def get(self) -> Any:
        return self._items.get()[0]

    def pending(self) -> bool:
        return not self._items.empty()

    def first_waiting(self) -> float | None:
        with self._items.mutex:
            return self._items.queue[0][1] if self._items.queue else None


class Worker:
    def __init__(self, engine: Engine, out: ProtocolOut, generation: int, roots: tuple[str, ...]) -> None:
        self.engine = engine
        self.out = out
        self.generation = generation
        self.roots = roots
        self.jobs_completed = 0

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

    def warm_up(self, inbox: Inbox) -> int | None:
        """Post-S13 W1: warm the engine now, yielding to the first waiting line; returns an exit code only when the
        worker must stop (a fatal device failure during the warm-up)."""
        warm = getattr(self.engine, "warm_up", None)
        if warm is None:
            return None
        self.out.send(WarmUp("running"))
        started = time.perf_counter()
        try:
            result = warm(inbox.pending)
            state, parts, detail, figures = result.state, result.parts, result.detail, result.figures
        except WorkerFailure as exc:
            log.error("warm-up failed: %s %s", exc.code, exc)
            if exc.fatal:
                self.out.send(WarmUp("failed", round((time.perf_counter() - started) * 1000.0, 3), None, str(exc)))
                self._error(None, exc.code, str(exc), True)
                return EXIT_FATAL
            state, parts, detail, figures = "failed", None, str(exc), None
        except Exception as exc:  # noqa: BLE001 - a failed warm-up only means a cold first render
            log.exception("warm-up failed")
            state, parts, detail, figures = "failed", None, f"{type(exc).__name__}: {exc}", None
        stopped = time.perf_counter()
        arrived = inbox.first_waiting()
        waited = round((stopped - arrived) * 1000.0, 3) if state == "preempted" and arrived is not None else None
        ms = round((stopped - started) * 1000.0, 3)
        log.info("warm-up %s in %.0f ms%s: %s%s", state, ms,
                 "" if waited is None else f" (a request waited {waited:.0f} ms)", parts,
                 f" ({detail})" if detail else "")  # fmt: skip
        self.out.send(WarmUp(state, ms, parts, detail, waited, figures))
        return None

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
            if isinstance(message, LengthRequest):
                self.length(message)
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
            check_reference_adapter(request, self.engine)
            output_dir = check_request_paths(request, self.roots)
            self.out.send(Progress(request.job_id, "accepted"))
            read_before = io_read_bytes()
            started = time.perf_counter()
            result = self.engine.render(
                request, output_dir, lambda phase, step=None, steps=None: self._progress(request.job_id, phase, step, steps)
            )
            total_ms = (time.perf_counter() - started) * 1000.0
            read_bytes = max(0, io_read_bytes() - read_before)
            media = str(result.media_path)
            if not protocol.is_within(media, request.output_dir) or not result.media_path.is_file():
                raise WorkerFailure(f"engine did not produce its output inside output_dir: {media}")
        except WorkerFailure as exc:
            log.error("job %s failed: %s %s", request.job_id, exc.code, exc)
            self._error(request.job_id, exc.code, str(exc), exc.fatal)
            return EXIT_FATAL if exc.fatal else None
        except Exception as exc:  # noqa: BLE001 - reported to the supervisor, the worker survives
            log.exception("job %s failed", request.job_id)
            self._error(request.job_id, "INTERNAL", f"{type(exc).__name__}: {exc}", False)
            return None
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
                tone=result.tone,
                splice=result.splice,
            )
        )
        return None

    def length(self, request: LengthRequest) -> None:
        """Post-S13 D6: the duration head's prediction for one prompt; never fails the worker (a failure is the
        answer's ``failure``, and the app then uses the fallback length)."""
        started = time.perf_counter()
        try:
            if request.model_bundle_id != self.engine.model_bundle_id:
                raise BadRequest(
                    f"request is for bundle {request.model_bundle_id}; this worker holds {self.engine.model_bundle_id}"
                )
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
        except Exception as exc:  # noqa: BLE001 - the answer says why; the worker survives
            log.exception("length %s failed", request.job_id)
            seconds, failure, head = None, f"{type(exc).__name__}: {exc}"[:500], None
        ms = round((time.perf_counter() - started) * 1000.0, 3)
        log.info("length %s: %s in %.0f ms (%s)", request.job_id,
                 f"{seconds:.3f} s" if seconds is not None else f"none ({failure})", ms, head)  # fmt: skip
        self.out.send(LengthResult(request.job_id, seconds, None if seconds is not None else failure or "unknown",
                                   head, ms))  # fmt: skip

    def _progress(self, job_id: str, phase: str, step: int | None = None, steps: int | None = None) -> None:
        if phase not in protocol.PHASES:
            return
        try:
            message = Progress(job_id, phase, step, steps)
        except ProtocolError:  # a malformed step count is dropped; the phase itself is still reported
            message = Progress(job_id, phase)
        self.out.send(message)

    def _error(self, job_id: str | None, code: str, message: str, fatal: bool) -> None:
        self.out.send(ErrorMessage(job_id, code, message, fatal))


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="i_am_the_director_now.inference.worker")
    parser.add_argument("--generation", type=int, required=True)
    parser.add_argument("--bundle-id", required=True)
    parser.add_argument("--allow-root", action="append", required=True, help="managed media root (repeatable)")
    parser.add_argument("--warm-up", action="store_true", help="warm the engine right after ready")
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
    inbox = Inbox(sys.stdin.fileno())
    worker.ready()
    try:
        if args.warm_up:
            code = worker.warm_up(inbox)
            if code is not None:
                return code
        return worker.serve(inbox)
    finally:
        engine.close()
        log.info("GPU worker pid %d exiting", os.getpid())


if __name__ == "__main__":
    sys.exit(main())
