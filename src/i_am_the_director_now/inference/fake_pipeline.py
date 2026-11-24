"""Test-only fake engine: the real worker process and protocol, no torch and no weights.

Selected only when the worker is started with ``IATDN_GPU_WORKER_FAKE=1`` in its
environment, which only a test harness sets (the client drops any inherited
``IATDN_GPU_WORKER_*`` variable and there is no user-facing setting). Its ``ready`` and
``complete`` messages say ``fake`` / ``fake/json`` so they can never pass for a render.

Prompt markers drive failure paths: ``[fake:oom]`` (recoverable OOM), ``[fake:fatal]``
(lost CUDA context), ``[fake:crash]`` (process dies mid-job), ``[fake:uncaught]`` (an exception
outside ``Exception`` escapes the worker: a traceback, exit 1), ``[fake:hang]`` (never
finishes). ``IATDN_GPU_WORKER_FAKE_STARTUP`` = ``hang`` | ``fail`` exercises startup.
``IATDN_GPU_WORKER_FAKE_ADAPTER`` = ``<id>@<sha256>`` makes the fake hold that reference adapter (post-S13
I5), so a request with ``reference_adapter`` passes the worker's check; its output JSON echoes the request.
``IATDN_GPU_WORKER_FAKE_SHEET`` = ``<id>@<sha256>`` likewise makes it hold that reference-sheet LoRA (post-S13 I7).
Post-S13 D6: a ``length`` request is answered without a model: :func:`fake_seconds` of the prompt (deterministic:
1.5 s plus 0.3 s per word), ``[fake:nolength]`` in the prompt answers that no duration head is installed and
``[fake:lengthfail]`` that the prediction failed.
Post-S13 W1: the fake warms up in ``IATDN_GPU_WORKER_FAKE_WARM`` = ``<parts>x<ms>`` steps (default ``3x20``: three
parts of 20 ms, each checked every 5 ms for a waiting request, so a long one is preempted as the real warm-up is),
``fail`` (it raises) or ``unsupported``.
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
    WarmUpResult,
)
from i_am_the_director_now.inference.protocol import MEDIA_FORMAT_FAKE, RenderRequest

FAKE_ENV = "IATDN_GPU_WORKER_FAKE"
FAKE_STARTUP_ENV = "IATDN_GPU_WORKER_FAKE_STARTUP"
FAKE_ADAPTER_ENV = "IATDN_GPU_WORKER_FAKE_ADAPTER"
FAKE_SHEET_ENV = "IATDN_GPU_WORKER_FAKE_SHEET"
FAKE_WARM_ENV = "IATDN_GPU_WORKER_FAKE_WARM"
FAKE_WARM_DEFAULT = "3x20"
_FAKE_WARM_TICK_S = 0.005
FAKE_OUTPUT_NAME = "fake-render.json"
FAKE_DIFFUSION_STEPS = 11  # 8 stage-1 + 3 stage-2 steps, the real distilled schedule
FAKE_HEAD = "fake-duration-head@000000000000"


def fake_seconds(prompt: str) -> float:
    """The fake duration head (post-S13 D6): 1.5 s plus 0.3 s per word of the prompt."""
    return round(1.5 + 0.3 * len(prompt.split()), 3)


class FakeUncaught(BaseException):
    """Like a Rust panic surfacing from a native extension: not an ``Exception``."""


def _block_forever() -> None:
    threading.Event().wait()  # deliberately never set: the supervisor must kill this process


class FakePipeline:
    fake = True
    device = None
    cuda_init_count = 0

    def __init__(self, model_bundle_id: str, startup: str | None = None) -> None:
        started = time.perf_counter()
        if startup == "hang":
            _block_forever()
        if startup == "fail":
            raise StartupFailure("fake startup failure", code="CUDA_UNAVAILABLE")
        self.model_bundle_id = model_bundle_id
        adapter = os.environ.get(FAKE_ADAPTER_ENV, "")
        self.reference_adapter_id = tuple(adapter.split("@", 1)) if "@" in adapter else None
        sheet = os.environ.get(FAKE_SHEET_ENV, "")
        self.reference_sheet_lora_id = tuple(sheet.split("@", 1)) if "@" in sheet else None
        self.load_count = 1
        self.load_ms = (time.perf_counter() - started) * 1000.0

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
        for phase in ("conditioning", "diffusion", "decode", "encode"):
            progress(phase)
            if phase == "diffusion":  # the distilled schedule's step count, as the real engine reports it
                for step in range(1, FAKE_DIFFUSION_STEPS + 1):
                    progress(phase, step, FAKE_DIFFUSION_STEPS)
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
            # Post-S13 T1: no frames to hold; the report says so and echoes the anchor it was given.
            tone=None if request.tone_hold is None else {"fake": True, "anchor": request.tone_hold.anchor.to_json()},
            # Post-S13 R1: nothing to splice; the report says so and names the frames it was given.
            splice=None if request.tail is None else {"fake": True, "guides": list(request.tail_frame_indices)},
        )

    def predict_length(self, prompt: str, fps: int) -> LengthPrediction:
        if "[fake:nolength]" in prompt:
            return LengthPrediction(None, "no duration head is installed (fake)", None)
        if "[fake:lengthfail]" in prompt:
            return LengthPrediction(None, "RuntimeError: fake prediction failure", FAKE_HEAD)
        return LengthPrediction(fake_seconds(prompt), None, FAKE_HEAD)

    def warm_up(self, should_stop) -> WarmUpResult:  # noqa: ANN001 - Callable[[], bool]
        spec = os.environ.get(FAKE_WARM_ENV) or FAKE_WARM_DEFAULT
        if spec == "fail":
            raise RuntimeError("fake warm-up failure")
        if spec == "unsupported":
            return WarmUpResult("unsupported", {}, "the fake engine was told it cannot warm up")
        count, _, ms = spec.partition("x")
        parts: dict[str, float] = {}
        for index in range(int(count)):
            started = time.perf_counter()
            deadline = started + float(ms) / 1000.0
            while True:
                if should_stop():
                    return WarmUpResult("preempted", parts, None, {"units_filled": float(index)})
                left = deadline - time.perf_counter()
                if left <= 0:
                    break
                time.sleep(min(_FAKE_WARM_TICK_S, left))
            parts[f"part{index + 1}"] = round((time.perf_counter() - started) * 1000.0, 3)
        return WarmUpResult("done", parts, None, {"units_filled": float(int(count))})

    def close(self) -> None:
        return None
