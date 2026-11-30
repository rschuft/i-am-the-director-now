"""Test-only fake engine: the real worker process and protocol, no torch and no weights.

Selected only when the worker is started with ``IATDN_GPU_WORKER_FAKE=1`` in its
environment, which only a test harness sets (the client drops any inherited
``IATDN_GPU_WORKER_*`` variable and there is no user-facing setting). Its ``ready`` and
``complete`` messages say ``fake`` / ``fake/json`` so they can never pass for a render.

Prompt markers drive failure paths: ``[fake:oom]`` (recoverable OOM), ``[fake:fatal]``
(lost CUDA context), ``[fake:crash]`` (process dies mid-job), ``[fake:uncaught]`` (an exception
outside ``Exception`` escapes the worker: a traceback, exit 1), ``[fake:hang]`` (never
finishes), ``[fake:long]`` (W47: a long diffusion, one step every :data:`LONG_STEP_S` for up to
:data:`LONG_STEPS` steps, so a ``cancel`` stops it at a step). ``IATDN_GPU_WORKER_FAKE_STARTUP`` = ``hang`` |
``fail`` exercises startup.
Its output JSON echoes the request.
A ``length`` request is answered without a model: :func:`fake_seconds` of the prompt (deterministic:
1.5 s plus 0.3 s per word), ``[fake:nolength]`` in the prompt answers that no duration head is installed and
``[fake:lengthfail]`` that the prediction failed.
W57: ``lean`` (the worker started with ``recipe.LEAN_ENV``) and :meth:`FakePipeline.release_parts` keep no weights either;
a full fake answers a release with :data:`FAKE_OPTIONAL_BYTES` dropped and turns lean (its log says which it is).
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

from i_am_the_director_now.inference import recipe
from i_am_the_director_now.inference.engine import (
    FatalDevice,
    LengthPrediction,
    ProgressFn,
    RenderOOM,
    RenderResult,
    StartupFailure,
)
from i_am_the_director_now.inference.protocol import MEDIA_FORMAT_FAKE, RenderRequest

FAKE_ENV = "IATDN_GPU_WORKER_FAKE"
FAKE_STARTUP_ENV = "IATDN_GPU_WORKER_FAKE_STARTUP"
FAKE_OUTPUT_NAME = "fake-render.json"
FAKE_DIFFUSION_STEPS = 11  # 8 stage-1 + 3 stage-2 steps, the real distilled schedule
FAKE_HEAD = "fake-duration-head@000000000000"
LONG_STEPS = 600  # ``[fake:long]``: at most this many steps (2 minutes; within protocol.MAX_STEPS), each a step's GPU time
LONG_STEP_S = 0.2
# W57: what a full fake "drops" on a release and "keeps" (the transformer's), the measured FP8 figures in bytes.
FAKE_OPTIONAL_BYTES = int(8.48 * 2**30)
FAKE_KEPT_BYTES = int(18.12 * 2**30)


def fake_seconds(prompt: str) -> float:
    """The fake duration head: 1.5 s plus 0.3 s per word of the prompt."""
    return round(1.5 + 0.3 * len(prompt.split()), 3)


class FakeUncaught(BaseException):
    """Like a Rust panic surfacing from a native extension: not an ``Exception``."""


def _block_forever() -> None:
    threading.Event().wait()  # deliberately never set: the supervisor must kill this process


class FakePipeline:
    fake = True
    device = None
    cuda_init_count = 0

    def __init__(self, model_bundle_id: str, startup: str | None = None, *, lean: bool = False) -> None:
        started = time.perf_counter()
        if startup == "hang":
            _block_forever()
        if startup == "fail":
            raise StartupFailure("fake startup failure", code="CUDA_UNAVAILABLE")
        self.model_bundle_id = model_bundle_id
        self.load_count = 1
        self.load_ms = (time.perf_counter() - started) * 1000.0
        self.lean = lean

    def render(self, request: RenderRequest, output_dir: Path, progress: ProgressFn) -> RenderResult:
        prompt = request.prompt
        if "[fake:crash]" in prompt:
            os._exit(17)
        if "[fake:uncaught]" in prompt:
            raise FakeUncaught("fake failure the worker cannot catch")
        if "[fake:hang]" in prompt:
            _block_forever()
        if "[fake:oom]" in prompt:
            raise RenderOOM("fake CUDA out of memory", fatal=False)
        if "[fake:fatal]" in prompt:
            raise FatalDevice("fake CUDA context lost")
        # Stray output from libraries must never reach the protocol stream.
        print("fake pipeline: stray print() to stdout", flush=True)
        os.write(1, b"fake pipeline: stray write to fd 1\n")
        steps = LONG_STEPS if "[fake:long]" in prompt else FAKE_DIFFUSION_STEPS
        for phase in ("conditioning", "diffusion", "decode", "encode"):
            progress(phase)
            if phase == "diffusion":  # the distilled schedule's step count, as the real engine reports it
                for step in range(1, steps + 1):
                    if steps == LONG_STEPS:
                        threading.Event().wait(LONG_STEP_S)  # the simulated step's GPU time (never set)
                    progress(phase, step, steps)
        media = output_dir / FAKE_OUTPUT_NAME
        media.write_text(
            json.dumps({"fake": True, "note": "fake pipeline output, not media", "request": request.to_json()}),
            encoding="utf-8",
        )
        stage1_w, stage1_h = recipe.stage1_size(request.width, request.height)
        return RenderResult(
            media_path=media,
            media_format=MEDIA_FORMAT_FAKE,
            width=request.width,
            height=request.height,
            stage1_width=stage1_w,
            stage1_height=stage1_h,
            fps=request.fps,
            frames=request.output_frames,  # a motion prefix's frames are dropped, as the real engine does
            has_audio=False,
            audio_sample_rate=0,
            duration_s=request.output_frames / request.fps,
            conditioning_ms=0.0,
            diffusion_ms=0.0,
            decode_ms=0.0,
            encode_ms=0.0,
            peak_vram_bytes=0,
            peak_vram_reserved_bytes=0,
            vram_allocated_after_bytes=0,
            vram_reserved_after_bytes=0,
            # Nothing to splice; the report says so and names the frames it was given.
            splice=None if request.tail is None else {"fake": True, "guides": list(request.tail_frame_indices)},
        )

    def predict_length(self, prompt: str, fps: int) -> LengthPrediction:
        if "[fake:nolength]" in prompt:
            return LengthPrediction(None, "no duration head is installed (fake)", None)
        if "[fake:lengthfail]" in prompt:
            return LengthPrediction(None, "RuntimeError: fake prediction failure", FAKE_HEAD)
        return LengthPrediction(fake_seconds(prompt), None, FAKE_HEAD)

    def release_parts(self) -> tuple[int, int]:
        freed = 0 if self.lean else FAKE_OPTIONAL_BYTES
        self.lean = True
        return freed, FAKE_KEPT_BYTES

    def close(self) -> None:
        return None
