"""The real render engine: the official pinned ``DistilledPipeline`` (the only torch/LTX importer).

Bound upstream API (LTX-2 f0f2f860 / ltx-pipelines 1.6.2, see ``recipe.py`` for shape rules):

* ``DistilledPipeline(model_paths, spatial_upsampler_path, loras, device, quantization,
  registry, compilation_config, offload_mode)`` built once from the five verified bundle
  files as a split ``ModelPaths`` (transformer, packed Gemma text encoder with embedded
  tokenizer, conv video VAE, audio VAE) plus the x2 spatial upscaler.
* ``quantization``: upstream ``fp8_cast.build_policy`` (BF16 checkpoint downcast to FP8 at
  load for the transformer-block linears, upcast at use).
* ``offload_mode``: upstream ``OffloadMode.CPU`` (the prescribed 32 GiB mode): the
  transformer blocks and the Gemma layers are RAM-streamed through small reusable GPU
  slots (``DiffusionStage.from_checkpoint`` / ``PromptEncoder`` build a ``StreamingBuilder``).
* ``registry``: upstream ``ModelRegistry`` with ``RetentionPolicy(active=pinned host)``.
  ``StreamingBuilder`` adopts each RAM-filled unit into the registry only when the policy
  places patched units somewhere (``streaming_builder.py:445-447``) and skips the refill
  when an ACTIVE entry already sits at the pinned host placement (``:104-106``);
  ``StateLoader.load_unit`` serves resident and non-streamed units from the same entries
  (``state_loader.py:139-148``) after one checkpoint read (``:149-152``). So only the first
  job reads checkpoints; later jobs stream from page-locked RAM.
* Windows compatibility shim: upstream ``host_bytes`` (``ltx_core/loader/buffers.py:15-30``)
  page-locks buffers >= 2 MiB via ``mmap.mmap(-1, n, flags=MAP_PRIVATE | MAP_ANONYMOUS)``;
  those constants do not exist on Windows. :func:`install_windows_host_bytes_shim`
  replaces it, in every module that bound the name, with the same function using
  ``mmap.mmap(-1, n)`` (anonymous, process-private, pagefile-backed on Windows), guarded by
  the ltx-core version and a hash of the upstream source.
* Each job runs ``pipeline(prompt, seed, height, width, frame_rate, images, num_frames)``
  under ``torch.inference_mode()`` and gets ``PipelineOutput(video, audio, num_frames,
  tiling_config)``; upstream ``media_io.encode_video`` writes it as one H.264/AAC MP4.
* Per-phase timings come from timing proxies around the pipeline's own blocks
  (``prompt_encoder``/``image_conditioner`` -> conditioning, ``stage``/``upsampler`` ->
  diffusion, ``video_decoder``/``audio_decoder`` -> decode); upstream documents
  substituting ``pipeline.stage`` the same way. No sampler or stage logic is replaced.
"""

from __future__ import annotations

import gc
import hashlib
import inspect
import logging
import mmap
import os
import sys
import time
import weakref
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import replace
from importlib import metadata
from pathlib import Path
from typing import Any

import torch
import ltx_core.loader.buffers as _ltx_buffers
from ltx_core.loader.placement import Placement, RetentionPolicy
from ltx_core.loader.registry import ModelRegistry
from ltx_core.quantization.fp8_cast import build_policy as build_fp8_cast_policy
from ltx_pipelines.distilled import DistilledPipeline
from ltx_pipelines.utils.media_io import encode_video
from ltx_pipelines.utils.model_paths import ModelPaths
from ltx_pipelines.utils.types import ImageConditioningInput, OffloadMode

from i_am_the_director_now.inference import recipe
from i_am_the_director_now.inference.engine import (
    FatalDevice,
    ProgressFn,
    RenderOOM,
    RenderResult,
    StartupFailure,
    WorkerFailure,
)
from i_am_the_director_now.inference.protocol import MEDIA_FORMAT_MP4, Conditioning, DeviceInfo, RenderRequest

log = logging.getLogger("i_am_the_director_now.gpu_worker.ltx")

# Bundle roles (repository paths of the verified ``ltx`` bundle, models/manifest.py).
TRANSFORMER = "diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors"
TEXT_ENCODER = "text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors"
VIDEO_VAE = "vae/ltx-2.5-video-vae-conv-bf16.safetensors"
AUDIO_VAE = "vae/ltx-2.5-audio-vae-bf16.safetensors"
SPATIAL_UPSCALER = "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors"

MEDIA_NAME = "render.mp4"
_PARTIAL_NAME = "render.partial.mp4"


def _offload_mode() -> OffloadMode:
    return OffloadMode(recipe.OFFLOAD_MODE)


def _retention_registry() -> ModelRegistry:
    if recipe.OFFLOAD_MODE == "cpu":
        # RAM streaming: keep every active (patched) unit page-locked in host RAM across builds.
        return ModelRegistry(placement_policy=RetentionPolicy(active=Placement(torch.device("cpu"), pin_memory=True)))
    # Alternative recipe ("none"): whole blocks built on the GPU per call, clean units kept pageable.
    return ModelRegistry(placement_policy=RetentionPolicy(clean=Placement(torch.device("cpu"), pin_memory=False)))


# --- Windows compatibility shim for upstream host_bytes ----------------------------------
# Upstream: ltx-core 1.6.2, packages/ltx-core/src/ltx_core/loader/buffers.py:15-30 (LTX-2
# f0f2f8607189c78a72420b2b63cb1975b5eca179). Its only Windows incompatibility is line 23,
# ``mmap.mmap(-1, nbytes, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)``. On Windows,
# ``mmap.mmap(-1, nbytes)`` is already an anonymous, process-private (unnamed),
# pagefile-backed, page-aligned mapping. Everything else is copied unchanged.
_UPSTREAM_LTX_CORE_VERSION = "1.6.2"
_UPSTREAM_HOST_BYTES_SHA256 = "ec9f6514f12195a3b5027e91e7f535b27e0c485640eb9a649fec1dfe34a99da7"
# Every module of the pinned source that binds the name (``from ltx_core.loader.buffers import host_bytes``).
HOST_BYTES_BINDERS = (
    "ltx_core.loader.buffers",
    "ltx_core.loader.registry",
    "ltx_core.loader.state_loader",
    "ltx_core.loader.streaming_builder",
)
_UPSTREAM_HOST_BYTES = _ltx_buffers.host_bytes


def check_upstream_host_bytes(source: str, version: str) -> None:
    """Fail loudly unless upstream ``host_bytes`` is exactly the code this shim was written against."""
    digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
    if version != _UPSTREAM_LTX_CORE_VERSION or digest != _UPSTREAM_HOST_BYTES_SHA256:
        raise RuntimeError(
            "ltx_core.loader.buffers.host_bytes changed "
            f"(ltx-core {version}, source sha256 {digest}); the Windows host_bytes shim was written for "
            f"ltx-core {_UPSTREAM_LTX_CORE_VERSION} sha256 {_UPSTREAM_HOST_BYTES_SHA256}. Re-review the shim."
        )


def _windows_host_bytes(nbytes: int, *, pin: bool = False) -> torch.Tensor:
    """Upstream ``host_bytes`` with the Windows anonymous mapping (see the comment above)."""
    if not pin or nbytes < _ltx_buffers._EXACT_PIN_BYTES:
        return torch.empty(nbytes, dtype=torch.uint8, pin_memory=pin)
    region = mmap.mmap(-1, nbytes)  # Windows: anonymous, private, pagefile-backed (upstream used POSIX flags)
    buffer = torch.frombuffer(region, dtype=torch.uint8)
    cudart = torch.cuda.cudart()
    if int(cudart.cudaHostRegister(buffer.data_ptr(), nbytes, 0)) != 0:
        raise RuntimeError(f"could not page-lock {nbytes} host bytes")
    # The mapping outlives every tensor view of it, so it is unregistered just before it is unmapped.
    weakref.finalize(region, cudart.cudaHostUnregister, buffer.data_ptr()).atexit = False
    return buffer


def install_windows_host_bytes_shim() -> tuple[str, ...]:
    """Patch ``host_bytes`` in every binder module on Windows; returns the patched module names."""
    if sys.platform != "win32":
        return ()
    check_upstream_host_bytes(inspect.getsource(_UPSTREAM_HOST_BYTES), metadata.version("ltx-core"))
    import importlib

    for name in HOST_BYTES_BINDERS:
        importlib.import_module(name)
    patched = []
    for name, module in list(sys.modules.items()):
        if not name.startswith(("ltx_core", "ltx_pipelines")) or module is None:
            continue
        bound = getattr(module, "host_bytes", None)
        if bound is _UPSTREAM_HOST_BYTES:
            module.host_bytes = _windows_host_bytes  # type: ignore[attr-defined]
            patched.append(name)
        elif bound is _windows_host_bytes:
            patched.append(name)
    missing = set(HOST_BYTES_BINDERS) - set(patched)
    if missing:
        raise RuntimeError(f"Windows host_bytes shim could not patch {sorted(missing)}")
    return tuple(sorted(patched))


def to_image_input(item: Conditioning) -> ImageConditioningInput:
    """Map a protocol conditioning item onto the upstream binding constructors."""
    if item.binding == "replace":
        return ImageConditioningInput.replace(item.path, item.frame_idx, float(item.strength))
    return ImageConditioningInput.guide(item.path, item.frame_idx, float(item.strength))


class _Phases:
    """Exclusive per-phase wall time (CUDA-synchronized) and first-entry progress events."""

    def __init__(self, progress: ProgressFn, device: torch.device) -> None:
        self.ms = {"conditioning": 0.0, "diffusion": 0.0, "decode": 0.0, "encode": 0.0}
        self._progress = progress
        self._device = device
        self._announced: set[str] = set()
        self._stack: list[tuple[str, float]] = []

    @contextmanager
    def timed(self, phase: str) -> Iterator[None]:
        if phase not in self._announced:
            self._announced.add(phase)
            self._progress(phase)
        torch.cuda.synchronize(self._device)
        now = time.perf_counter()
        if self._stack:  # pause the enclosing phase
            outer, since = self._stack[-1]
            self.ms[outer] += (now - since) * 1000.0
        self._stack.append((phase, now))
        try:
            yield
        finally:
            torch.cuda.synchronize(self._device)
            now = time.perf_counter()
            _, since = self._stack.pop()
            self.ms[phase] += (now - since) * 1000.0
            if self._stack:
                outer, _ = self._stack[-1]
                self._stack[-1] = (outer, now)

    def iterate(self, phase: str, items: Iterator[Any]) -> Iterator[Any]:
        iterator = iter(items)
        while True:
            with self.timed(phase):
                try:
                    item = next(iterator)
                except StopIteration:
                    return
            yield item


class _Timed:
    """Delegating proxy that attributes a pipeline block's calls to a phase."""

    def __init__(
        self,
        inner: Any,
        phase: str,
        current: Callable[[], _Phases | None],
        *,
        iterates: bool = False,
        methods: tuple[str, ...] = (),
    ) -> None:
        self._inner = inner
        self._phase = phase
        self._current = current
        self._iterates = iterates
        self._methods = methods

    def __getattr__(self, name: str) -> Any:
        value = getattr(self._inner, name)
        if name in self._methods and callable(value):
            return lambda *a, **k: self._run(value, a, k)
        return value

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._run(self._inner, args, kwargs)

    def _run(self, fn: Callable[..., Any], args: tuple, kwargs: dict) -> Any:
        phases = self._current()
        if phases is None:
            return fn(*args, **kwargs)
        with phases.timed(self._phase):
            result = fn(*args, **kwargs)
        return phases.iterate(self._phase, result) if self._iterates else result


class LtxAdapter:
    fake = False

    def __init__(self, pipeline: DistilledPipeline, device: torch.device, info: DeviceInfo, bundle_id: str) -> None:
        self.pipeline = pipeline
        self.device = info
        self._torch_device = device
        self.model_bundle_id = bundle_id
        self.load_count = 1
        self.cuda_init_count = 1
        self.load_ms = 0.0
        self._phases: _Phases | None = None
        current = lambda: self._phases  # noqa: E731
        p = pipeline
        p.prompt_encoder = _Timed(p.prompt_encoder, "conditioning", current)
        p.image_conditioner = _Timed(p.image_conditioner, "conditioning", current, methods=("load_conditionings",))
        p.stage = _Timed(p.stage, "diffusion", current)
        p.upsampler = _Timed(p.upsampler, "diffusion", current)
        p.video_decoder = _Timed(p.video_decoder, "decode", current, iterates=True)
        p.audio_decoder = _Timed(p.audio_decoder, "decode", current)

    @classmethod
    def load(cls, bundle: Any) -> LtxAdapter:
        """Initialize CUDA once and build the official pipeline from the verified bundle files."""
        started = time.perf_counter()
        if not torch.cuda.is_available():
            raise StartupFailure("CUDA is not available to the GPU worker", code="CUDA_UNAVAILABLE")
        torch.cuda.init()
        patched = install_windows_host_bytes_shim()
        if patched:
            log.info("Windows host_bytes compatibility shim installed in %s", ", ".join(patched))
        device = torch.device("cuda", 0)
        props = torch.cuda.get_device_properties(device)
        info = DeviceInfo(props.name, f"{props.major}.{props.minor}", int(props.total_memory))
        files = {role: str(bundle.files[role]) for role in (TRANSFORMER, TEXT_ENCODER, VIDEO_VAE, AUDIO_VAE, SPATIAL_UPSCALER)}
        model_paths = ModelPaths.from_split(
            transformer_path=files[TRANSFORMER],
            text_encoder_path=files[TEXT_ENCODER],
            video_vae_path=files[VIDEO_VAE],
            audio_vae_path=files[AUDIO_VAE],
            duration_head_path=None,  # every request carries an explicit frame count
        )
        log.info(
            "building DistilledPipeline on %s (%s, %.1f GiB): quantization=%s offload=%s retention=%s",
            info.name, info.capability, info.total_vram_bytes / 2**30,
            recipe.QUANTIZATION, recipe.OFFLOAD_MODE, recipe.RETENTION,
        )  # fmt: skip
        pipeline = DistilledPipeline(
            model_paths=model_paths,
            spatial_upsampler_path=files[SPATIAL_UPSCALER],
            loras=[],
            device=device,
            quantization=build_fp8_cast_policy(files[TRANSFORMER]),
            registry=_retention_registry(),
            compilation_config=None,
            offload_mode=_offload_mode(),
        )
        adapter = cls(pipeline, device, info, bundle.bundle_id)
        adapter.load_ms = (time.perf_counter() - started) * 1000.0
        log.info("pipeline ready in %.0f ms (weights load on first use, then stay in RAM)", adapter.load_ms)
        return adapter

    def render(self, request: RenderRequest, output_dir: Path, progress: ProgressFn) -> RenderResult:
        images = [to_image_input(item) for item in request.conditioning]
        device = self._torch_device
        phases = _Phases(progress, device)
        failure: tuple[str, str] | None = None
        result: RenderResult | None = None
        torch.cuda.reset_peak_memory_stats(device)
        self._phases = phases
        try:
            with torch.inference_mode():
                output = self.pipeline(
                    prompt=request.prompt,
                    seed=request.seed,
                    height=request.height,
                    width=request.width,
                    frame_rate=float(request.fps),
                    images=images,
                    num_frames=request.frames,
                )
                result = self._write(output, request, output_dir, phases)
                del output
        except torch.cuda.OutOfMemoryError as exc:
            log.error("CUDA out of memory: %s", exc)
            failure = ("OOM", str(exc)[:500])
        except WorkerFailure:
            raise
        except Exception as exc:  # noqa: BLE001 - classified after cleanup below
            log.exception("render failed")
            failure = ("INTERNAL", f"{type(exc).__name__}: {exc}"[:500])
        finally:
            self._phases = None
            (output_dir / _PARTIAL_NAME).unlink(missing_ok=True)
        # Exception frames are released here, so the cached blocks can actually be returned.
        gc.collect()
        torch.cuda.empty_cache()
        if failure is not None:
            code, message = failure
            usable = self._device_usable()
            if code == "OOM":
                raise RenderOOM(message, fatal=not usable)
            if not usable:
                raise FatalDevice(f"CUDA context unusable after: {message}")
            raise WorkerFailure(message)
        assert result is not None
        return replace(
            result,
            vram_allocated_after_bytes=int(torch.cuda.memory_allocated(device)),
            vram_reserved_after_bytes=int(torch.cuda.memory_reserved(device)),
        )

    def _write(self, output: Any, request: RenderRequest, output_dir: Path, phases: _Phases) -> RenderResult:
        batches = list(output.video)  # each (frames, height, width, 3), float RGB in [0, 1]
        frames = sum(int(b.shape[0]) for b in batches)
        height, width = int(batches[0].shape[1]), int(batches[0].shape[2])
        if (width, height, frames) != (request.width, request.height, request.frames) or output.num_frames != frames:
            raise WorkerFailure(
                f"decoded {width}x{height}x{frames} (num_frames={output.num_frames}), "
                f"expected {request.width}x{request.height}x{request.frames}"
            )
        audio = output.audio
        has_audio = audio is not None and audio.waveform.numel() > 0
        partial, media = output_dir / _PARTIAL_NAME, output_dir / MEDIA_NAME
        with phases.timed("encode"):
            encode_video(
                iter(batches),
                fps=float(request.fps),
                audio=audio if has_audio else None,
                output_path=partial,
                video_chunks_number=len(batches),
            )
        os.replace(partial, media)
        stage1_w, stage1_h = recipe.stage1_size(request.width, request.height)
        device = self._torch_device
        return RenderResult(
            media_path=media,
            media_format=MEDIA_FORMAT_MP4,
            width=width,
            height=height,
            stage1_width=stage1_w,
            stage1_height=stage1_h,
            fps=request.fps,
            frames=frames,
            has_audio=has_audio,
            audio_sample_rate=int(audio.sampling_rate) if has_audio else 0,
            duration_s=frames / request.fps,
            conditioning_ms=phases.ms["conditioning"],
            diffusion_ms=phases.ms["diffusion"],
            decode_ms=phases.ms["decode"],
            encode_ms=phases.ms["encode"],
            peak_vram_bytes=int(torch.cuda.max_memory_allocated(device)),
            peak_vram_reserved_bytes=int(torch.cuda.max_memory_reserved(device)),
            vram_allocated_after_bytes=0,
            vram_reserved_after_bytes=0,
        )

    def _device_usable(self) -> bool:
        try:
            probe = torch.ones(1, device=self._torch_device)
            probe.add_(1)
            torch.cuda.synchronize(self._torch_device)
            return float(probe.item()) == 2.0
        except Exception:  # noqa: BLE001
            log.exception("CUDA health probe failed")
            return False

    def close(self) -> None:
        self.pipeline = None  # type: ignore[assignment]
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
