"""The real render engine: the official pinned ``DistilledPipeline`` (the only torch/LTX importer).

Bound upstream API (LTX-2 f0f2f860 / ltx-pipelines 1.6.2, see ``recipe.py`` for shape rules):

* ``DistilledPipeline(model_paths, spatial_upsampler_path, loras, device, quantization,
  registry, compilation_config, offload_mode)`` built once from the five verified bundle
  files as a split ``ModelPaths`` (transformer, packed Gemma text encoder with embedded
  tokenizer, conv video VAE, audio VAE) plus the x2 spatial upscaler.
* ``quantization``: upstream ``fp8_cast.build_policy`` (BF16 checkpoint downcast to FP8 at
  load for the transformer-block linears, upcast at use).
* ``loras``: the bundle's launch-time LoRAs (I3, ``inference/lora_fuse.py``), fused by upstream
  once, at the transformer's RAM fill, into the retained weights; the policy's ``fuse_rule`` is
  then the dithered rule (``lora_fuse.DITHER_RULE``), and the fill reads each block's LoRA factors
  as it fuses that block instead of preloading all of them (W35, ``lora_fuse.StreamedFactorStateLoader``).
  No LoRA (or only strength 0): ``loras=[]`` and the unchanged recipe policy and loader, exactly as before.
* NVFP4 transformer (S14, ``inference/nvfp4.py``): its NVFP4 layers stay 4-bit in the retained host RAM and are
  expanded per layer at use (a module op appended to the same fp8-cast policy); its LoRAs, of every kind, are applied
  at run time by forward hooks (``loras=[]`` upstream, no fuse rule). Any other transformer: exactly the path above.
* ``offload_mode``: upstream ``OffloadMode.CPU`` (the prescribed 32 GiB mode): the
  transformer blocks are RAM-streamed through small reusable GPU slots
  (``DiffusionStage.from_checkpoint`` builds a ``StreamingBuilder``). The pipeline's
  ``prompt_encoder`` block is rebuilt with the same arguments but ``OffloadMode.DISK``
  (``recipe.TEXT_ENCODER_OFFLOAD_MODE``): the Gemma layers stream from the checkpoint on
  every job with a not-yet-cached prompt instead of being RAM-filled into 24 GiB of
  page-locked memory.
* ``registry``: upstream ``ModelRegistry`` whose ``PlacementPolicy`` is
  ``RetentionPolicy(active=pinned host)`` for every unit except the Gemma text encoder
  (:class:`RetainAllButCheckpoint`). ``StreamingBuilder`` adopts each RAM-filled unit into
  the registry only when the policy places patched units somewhere
  (``streaming_builder.py:445-447``) and skips the refill when an ACTIVE entry already sits
  at the pinned host placement (``:104-106``); ``StateLoader.load_unit`` serves resident and
  non-streamed units from the same entries (``state_loader.py:139-148``) after one
  checkpoint read (``:149-152``). So only the first job reads the transformer, embeddings
  processor, VAEs and upscaler; every job whose prompt is not in the prompt-encoding cache
  re-reads the text encoder (measured trade-off, ``recipe.RETENTION``). Lean (W57, ``recipe.RETENTION_LEAN``, chosen by
  the app from the computer's memory): :class:`RetainOnlyCheckpoint` keeps only the transformer's units, so the
  embeddings processor, the video encoder, the upscaler and the decoders are read from their checkpoints at each use;
  :meth:`LtxAdapter.release_parts` turns a full worker lean between requests (:func:`release_optional_parts`).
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
* Per-step diffusion progress: upstream ``denoise_chunks`` calls the stage with
  keyword ``denoiser=`` (``chunks/operators.py``), and every denoising loop calls that denoiser
  once per step (``utils/samplers.py``). :class:`_Stepped` wraps the stage and hands the loop a
  counting denoiser, so after each step's model evaluation the worker reports ``step`` of the
  distilled schedule's total (:data:`DIFFUSION_STEPS`: stage 1 plus the stage-2 refinement,
  8 + 3). A stage call without that keyword reports phases only.
* Motion prefix (video extend): a continuation with ``request.prefix`` is pinned
  at latent 0 on the previous action's tail + the anchor (:class:`MotionPrefixConditioning`, the
  upstream chunk-carry mechanism) and its first ``prefix.frames + 1`` decoded frames (the prefix
  and the anchor, which already played) are dropped: the published segment starts on the frame
  right after the anchor.
* Scene reference guide: a continuation's optional second conditioning item is
  an upstream ``ImageConditioningInput.guide`` at a negative pixel frame; ``DistilledPipeline``
  passes it through unchanged (``assert_image_frames_in_clip`` skips guides, ``images_for_chunk``
  places it in the single chunk at its true offset) as a ``VideoConditionByKeyframeIndex``.
* Redo a segment (``inference/redo_splice.py``): every segment is encoded with an IDR at
  published frame ``recipe.redo_tail_start(frames)`` (its length - 25; 263 for a 288-frame segment). A request with ``tail`` (a body redo) also passes the old take's last
  frames as upstream ``ImageConditioningInput.guide`` items at their own render frames; after the encode its frames
  from that keyframe on are replaced by the old take's packets (verified by decoding) and its audio from there on
  by the old take's audio (a short crossfade).
* Segment length: :meth:`LtxAdapter.predict_length` runs the official duration head (upstream
  ``ltx_core.duration_head``, built with upstream's loader beside the pipeline, which itself keeps
  ``duration_head_path=None``) on the prompt encoder's output for one prompt; the app snaps the seconds to a
  recipe length and sends an explicit frame count, so a render of a given length is the render it always was.
* Prompt-encoding cache (S05.1): upstream has no precomputed-embeddings input on
  ``DistilledPipeline.__call__``; ``_prepare_run`` calls its ``prompt_encoder`` block
  (``distilled.py:284-290``) and uses only the returned ``EmbeddingsProcessorOutput``. The
  block is wrapped by :class:`PromptEncodingCache`, which memoizes that call for an identical
  prompt (LRU, CPU copies), so a repeated prompt skips the Gemma disk stream.
"""

from __future__ import annotations

import gc
import hashlib
import inspect
import json
import logging
import mmap
import os
import struct
import sys
import threading
import time
import weakref
from collections import OrderedDict
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from importlib import metadata
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
import ltx_core.loader.buffers as _ltx_buffers
import ltx_core.loader.streaming_builder as _streaming_builder
import ltx_core.text_encoders.gemma.gemma_assets as _gemma_assets
import ltx_pipelines.utils.constants as _ltx_constants
from ltx_core.conditioning import ConditioningItem, VideoConditionByLatentIndex
from ltx_core.loader.placement import NO_RETENTION, Placement, RetentionPolicy
from ltx_core.loader.registry import ModelRegistry
from ltx_core.loader.units import PatchedUnitSpec, UnitSpec
from ltx_core.model.transformer.model_configurator import LTXV_MODEL_COMFY_RENAMING_MAP
from ltx_core.model.video_vae import TileSizeConfig, VideoEncoder
from ltx_core.quantization.fp8_cast import build_policy as build_fp8_cast_policy
from ltx_core.types import VIDEO_SCALE_FACTORS, Audio
from ltx_pipelines.chunks import Chunk, MakeVideoConditionings
from ltx_pipelines.distilled import DistilledPipeline
from ltx_pipelines.utils.blocks import PromptEncoder
from ltx_pipelines.utils.constants import DISTILLED_SIGMAS, STAGE_2_DISTILLED_SIGMAS
from ltx_pipelines.utils.media_io import decode_video_by_frame, encode_video, video_preprocess
from ltx_pipelines.utils.model_paths import ModelPaths
from ltx_pipelines.utils.types import ImageConditioningInput, LoadedImageConditioning, OffloadMode
from PIL import Image

from i_am_the_director_now.inference import (
    lora_fuse, nvfp4, recipe, redo_splice, vram_cap, weight_decode,
)  # fmt: skip
from i_am_the_director_now.inference.engine import (
    FatalDevice,
    HostMemoryShort,
    LengthPrediction,
    ProgressFn,
    RenderCancelled,
    RenderOOM,
    RenderResult,
    StartupFailure,
    WorkerFailure,
    host_memory,
)
from i_am_the_director_now.models import text_encoder_code
from i_am_the_director_now.models.overrides import ASSETS_NOTE
from i_am_the_director_now.models.weight_formats import kept_layers
from i_am_the_director_now.inference.protocol import (
    MEDIA_FORMAT_MP4,
    Conditioning,
    DeviceInfo,
    MotionPrefix,
    RenderRequest,
)

log = logging.getLogger("i_am_the_director_now.gpu_worker.ltx")

# Bundle roles (repository paths of the verified ``ltx`` bundle, models/manifest.py).
TRANSFORMER = "diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors"
TEXT_ENCODER = "text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors"
VIDEO_VAE = "vae/ltx-2.5-video-vae-conv-bf16.safetensors"
AUDIO_VAE = "vae/ltx-2.5-audio-vae-bf16.safetensors"
SPATIAL_UPSCALER = "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors"

MEDIA_NAME = "render.mp4"
_PARTIAL_NAME = "render.partial.mp4"
# Denoising steps of one render: DistilledPipeline.__call__'s default schedules (the adapter never
# passes others): stage 1 (len - 1 steps) and the stage-2 refinement after the x2 upsampler.
DIFFUSION_STEPS = (len(DISTILLED_SIGMAS) - 1) + (len(STAGE_2_DISTILLED_SIGMAS) - 1)


def _offload_mode() -> OffloadMode:
    return OffloadMode(recipe.OFFLOAD_MODE)


def _text_encoder_offload_mode() -> OffloadMode:
    return OffloadMode(recipe.TEXT_ENCODER_OFFLOAD_MODE)


@dataclass(frozen=True)
class RetainAllButCheckpoint:
    """Upstream ``PlacementPolicy``: ``inner`` for every unit except those read only from ``excluded``.

    Used to keep the Gemma text encoder (``excluded``) out of retention while every other
    active unit, including the embeddings processor (transformer + text-encoder files), stays
    page-locked in host RAM. See ``recipe.RETENTION`` for the measured reason.
    """

    inner: RetentionPolicy
    excluded: Path

    def __post_init__(self) -> None:
        object.__setattr__(self, "excluded", Path(self.excluded).resolve())

    def placement(self, spec: UnitSpec | PatchedUnitSpec) -> Placement:
        clean = spec.clean if isinstance(spec, PatchedUnitSpec) else spec
        paths = clean.load_mapping.paths
        if len(paths) == 1 and Path(paths[0]).resolve() == self.excluded:
            return NO_RETENTION
        return self.inner.placement(spec)


@dataclass(frozen=True)
class RetainOnlyCheckpoint:
    """Upstream ``PlacementPolicy`` of the lean retention (W57, ``recipe.RETENTION_LEAN``): ``inner`` only for the units
    read from ``kept`` alone (the transformer's), no retention for every other unit (the embeddings processor, which also
    reads the text encoder's file, the video encoder, the spatial upscaler, the video and audio decoders, the text
    encoder). Upstream then fills those from their checkpoints straight onto the GPU at each use
    (``StateLoader.load_unit``) and keeps nothing of them in host RAM."""

    inner: RetentionPolicy
    kept: Path

    def __post_init__(self) -> None:
        object.__setattr__(self, "kept", Path(self.kept).resolve())

    def placement(self, spec: UnitSpec | PatchedUnitSpec) -> Placement:
        clean = spec.clean if isinstance(spec, PatchedUnitSpec) else spec
        paths = clean.load_mapping.paths
        if len(paths) == 1 and Path(paths[0]).resolve() == self.kept:
            return self.inner.placement(spec)
        return NO_RETENTION


def _pinned_policy() -> RetentionPolicy:
    return RetentionPolicy(active=Placement(torch.device("cpu"), pin_memory=True))


def _lean_policy(transformer_path: str | Path) -> RetainOnlyCheckpoint:
    return RetainOnlyCheckpoint(_pinned_policy(), Path(transformer_path))


def _retention_registry(text_encoder_path: str | Path, transformer_path: str | Path | None = None, *,
                        lean: bool = False) -> ModelRegistry:  # fmt: skip
    if recipe.OFFLOAD_MODE == "cpu":
        # RAM streaming: keep every active (patched) unit page-locked in host RAM across builds,
        # except the text encoder, which is disk-streamed per job (recipe.RETENTION); lean (W57): only the
        # transformer's units (recipe.RETENTION_LEAN).
        if lean:
            if transformer_path is None:
                raise ValueError("the lean retention keeps the transformer's units: its path is needed")
            return ModelRegistry(placement_policy=_lean_policy(transformer_path))
        return ModelRegistry(placement_policy=RetainAllButCheckpoint(_pinned_policy(), Path(text_encoder_path)))
    # Alternative recipe ("none"): whole blocks built on the GPU per call, clean units kept pageable.
    return ModelRegistry(placement_policy=RetentionPolicy(clean=Placement(torch.device("cpu"), pin_memory=False)))


def release_optional_parts(registry: ModelRegistry, transformer_path: str | Path) -> int:
    """W57: make ``registry`` lean from now on (its placement policy, which every builder resolves at each build:
    upstream ``SimpleBuilder.resolved_placement_policy``) and drop every retained state the lean policy would not keep;
    returns the host bytes of the dropped states. Their page-locked memory goes back once nothing else holds them (the
    blocks build per call and hold nothing between renders; the caller collects)."""
    policy = _lean_policy(transformer_path)
    registry.placement_policy = policy
    with registry._lock:  # upstream-private (as the telemetry's read): the registry has no public listing of its states
        dropped = [key for key, entry in registry._states.items() if policy.placement(entry.spec).device is None]
    freed = 0
    seen: set[int] = set()
    for key in dropped:
        entry = registry.pop_state(key)
        if entry is None or entry.placement.device is None or entry.placement.device.type != "cpu":
            continue
        for tensor in [entry.buffer] if entry.buffer is not None else list(entry.tensors.values()):
            storage = tensor.untyped_storage()
            if storage.data_ptr() not in seen:
                seen.add(storage.data_ptr())
                freed += storage.nbytes()
    return freed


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


# W56: what Windows answers when the computer's memory is short. ``mmap.mmap(-1, n)`` (a page-file-backed section) fails
# with ERROR_NOT_ENOUGH_MEMORY (8), ERROR_NO_SYSTEM_RESOURCES (1450) or ERROR_COMMITMENT_LIMIT (1455, the page file is
# too small); ``cudaHostRegister`` with cudaErrorMemoryAllocation (2) when the pages cannot be locked in RAM.
_SHORT_WINERRORS = frozenset({8, 1450, 1455})
_CUDA_ERROR_MEMORY_ALLOCATION = 2


def _windows_host_bytes(nbytes: int, *, pin: bool = False) -> torch.Tensor:
    """Upstream ``host_bytes`` with the Windows anonymous mapping (see the comment above). W56: when the computer's
    memory is short, :class:`~.engine.HostMemoryShort` (the worker then exits and gives everything back)."""
    if not pin or nbytes < _ltx_buffers._EXACT_PIN_BYTES:
        return torch.empty(nbytes, dtype=torch.uint8, pin_memory=pin)
    try:
        region = mmap.mmap(-1, nbytes)  # Windows: anonymous, private, pagefile-backed (upstream used POSIX flags)
    except OSError as exc:
        if getattr(exc, "winerror", None) in _SHORT_WINERRORS:
            raise HostMemoryShort(f"Windows could not commit {nbytes} host bytes ({nbytes / 2**30:.2f} GiB) for a "
                                  f"model's weights: {exc}") from exc  # fmt: skip
        raise
    buffer = torch.frombuffer(region, dtype=torch.uint8)
    cudart = torch.cuda.cudart()
    status = int(cudart.cudaHostRegister(buffer.data_ptr(), nbytes, 0))
    if status == _CUDA_ERROR_MEMORY_ALLOCATION:
        raise HostMemoryShort(f"could not page-lock {nbytes} host bytes ({nbytes / 2**30:.2f} GiB) for a model's "
                              f"weights: cudaHostRegister error {status} (out of memory)")  # fmt: skip
    if status != 0:
        raise RuntimeError(f"could not page-lock {nbytes} host bytes (cudaHostRegister error {status})")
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


# --- Windows compatibility shim for GemmaAssets' whole-file safetensors mapping ------------------
# Upstream: ltx-core 1.6.2, packages/ltx-core/src/ltx_core/text_encoders/gemma/gemma_assets.py:104-140
# (``GemmaAssets.from_single_file``), called on every Gemma text-encoder and embeddings-processor
# shell build, i.e. twice per job. It reads the packed tokenizer and sidecars with
# ``safetensors.safe_open(path, framework="pt").get_tensor``. On Windows, safetensors 0.8.0 maps
# the whole file copy-on-write when it opens it, and the "pt" ``get_tensor`` maps it again through
# ``torch.UntypedStorage.from_file(shared=False)``. Each mapping charges the full 24.5 GiB file to
# system commit (measured: one ``GemmaAssets.load`` raised commit by 49 GiB). When that exceeds the
# commit limit, torch returns an invalid storage without raising, and safetensors' slice of it is
# an access violation (0xC0000005) in ``torch/storage.py`` ``__getitem__``. The shim rebinds the
# module's ``safetensors`` name to :class:`PositionalSafeOpen`, which serves the same three calls
# (``metadata``, ``keys``, ``get_tensor``) from the header plus positional reads (the way
# ``ltx_core.loader.raw`` reads checkpoints): nothing is mapped and nothing is charged beyond the
# bytes read.
_UPSTREAM_GEMMA_FROM_SINGLE_FILE_SHA256 = "4cdf69f7558bb9c048417626b2d75a36725fc8f12edb65ce0ea47722005a3ee8"
_MAX_SAFETENSORS_HEADER_BYTES = 100_000_000  # the safetensors format's own cap
_SAFETENSORS_DTYPES = {
    "BOOL": torch.bool, "U8": torch.uint8, "I8": torch.int8, "I16": torch.int16, "U16": torch.uint16,
    "I32": torch.int32, "U32": torch.uint32, "I64": torch.int64, "U64": torch.uint64, "F16": torch.float16,
    "BF16": torch.bfloat16, "F32": torch.float32, "F64": torch.float64,
}  # fmt: skip


class PositionalSafeOpen:
    """``safetensors.safe_open(path, framework="pt")`` for ``metadata``/``keys``/``get_tensor``, unmapped."""

    def __init__(self, filename: str | Path, framework: str = "pt", device: str = "cpu") -> None:
        if framework != "pt" or str(device) != "cpu":
            raise ValueError(f"PositionalSafeOpen serves framework='pt' on cpu only, not {framework!r}/{device!r}")
        # A GGUF transformer (ADR 0035) has no safetensors header: its metadata (the model's version, which
        # ``detect_model_version`` reads) is the default file's, as its checkpoint reader serves it (weight_decode).
        borrowed = weight_decode.gguf_metadata_source(filename)
        self._metadata_only = borrowed is not None
        self._path = Path(filename) if borrowed is None else borrowed
        size = self._path.stat().st_size
        with self._path.open("rb") as handle:
            prefix = handle.read(8)
            if len(prefix) != 8:
                raise ValueError(f"truncated safetensors header in {self._path}")
            (header_size,) = struct.unpack("<Q", prefix)
            if header_size > min(size - 8, _MAX_SAFETENSORS_HEADER_BYTES):
                raise ValueError(f"invalid safetensors header length in {self._path}")
            header = json.loads(handle.read(header_size))
        if not isinstance(header, dict):
            raise ValueError(f"safetensors header in {self._path} is not a JSON object")
        self._metadata = header.pop("__metadata__", None)
        self._entries: dict[str, dict] = header
        self._base = 8 + header_size
        self._size = size

    def __enter__(self) -> PositionalSafeOpen:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def metadata(self) -> dict[str, str] | None:
        return None if self._metadata is None else dict(self._metadata)

    def keys(self) -> list[str]:
        self._tensors_readable()
        return sorted(self._entries)

    def shape(self, key: str) -> tuple[int, ...]:
        """The tensor's shape, from the header."""
        return tuple(int(d) for d in self._entry(key)["shape"])

    def _tensors_readable(self) -> None:
        if self._metadata_only:
            raise ValueError(f"only the borrowed metadata of a GGUF is served here ({self._path} is not that file)")

    def _entry(self, key: str) -> dict:
        self._tensors_readable()
        entry = self._entries.get(key)
        if entry is None:
            raise KeyError(f"safetensors file {self._path} has no tensor {key!r}")
        return entry

    def get_tensor(self, key: str, rows: tuple[int, int] | None = None) -> torch.Tensor:
        """The tensor, or only its ``rows`` (from, to) of the first dimension (W58: a large one read a part at a time)."""
        entry = self._entry(key)
        dtype = _SAFETENSORS_DTYPES.get(entry["dtype"])
        if dtype is None:
            raise ValueError(f"tensor {key!r} has unsupported dtype {entry['dtype']!r}")
        start, end = (int(v) for v in entry["data_offsets"])
        shape = list(self.shape(key))
        if rows is not None:
            first, last = rows
            if not shape or not 0 <= first <= last <= shape[0] or (end - start) % max(1, shape[0]):
                raise ValueError(f"invalid rows {rows} of {key!r} {tuple(shape)} in {self._path}")
            row = (end - start) // max(1, shape[0])
            start, end, shape[0] = start + first * row, start + last * row, last - first
        # Explicit CPU: upstream calls this inside ``create_shell``'s ``torch.device("meta")`` context.
        tensor = torch.empty(shape, dtype=dtype, device="cpu")
        if not 0 <= start <= end or self._base + end > self._size or end - start != tensor.nbytes:
            raise ValueError(f"invalid data range for {key!r} in {self._path}")
        if tensor.nbytes:
            target = memoryview(tensor.view(-1).view(torch.uint8).numpy())
            with self._path.open("rb", buffering=0) as handle:
                handle.seek(self._base + start)
                done = 0
                while done < tensor.nbytes:
                    count = handle.readinto(target[done:])
                    if not count:
                        raise OSError(f"unexpected end of {self._path} reading {key!r}")
                    done += count
        return tensor


# --- Gemma assets of a text encoder without its own configuration ----------------
# ``GemmaAssets.from_single_file(path)`` (the pinned source above) takes the Gemma configuration from
# ``path``'s metadata, the tokenizer and processor sidecars from its packed byte tensors, and sets
# ``weight_paths = (path,)``. Every ltx-core reader of the text-encoder path goes through it
# (``get_gemma_ops``, the text-encoder and embeddings-processor configurators, ``gemma_model_type``).
# For a weights-only override (the bundle identity's ``assets_from``), this module's ``safe_open`` of
# that path reads the default text encoder instead: configuration, tokenizer and sidecars are the
# default's, ``weight_paths`` stays the override, so its weights are the ones loaded. The chat template
# is unused here: ltx-core applies it only to prompt enhancement, which the product never requests.
_GEMMA_ASSET_SOURCES: dict[str, Path] = {}


def _asset_key(path: str | Path) -> str:
    return os.path.normcase(os.path.realpath(path))


def _gemma_safe_open(filename: str | Path, framework: str = "pt", device: str = "cpu") -> PositionalSafeOpen:
    """gemma_assets' ``safetensors.safe_open``: positional reads, of the borrowed assets' file for a weights-only override."""
    source = _GEMMA_ASSET_SOURCES.get(_asset_key(filename))
    return PositionalSafeOpen(filename if source is None else source, framework, device)


_POSITIONAL_SAFETENSORS = SimpleNamespace(safe_open=_gemma_safe_open)


def gemma_asset_sources(bundle: Any) -> dict[Path, Path]:
    """Text-encoder weights file -> the file whose Gemma configuration and packed assets build it (borrowed only)."""
    return {Path(f.path): Path(f.assets_from) for f in getattr(bundle, "identity", ())
            if getattr(f, "assets_from", None) is not None}  # fmt: skip


def install_gemma_asset_sources(sources: Mapping[Path, Path]) -> None:
    """Make ltx-core read the Gemma configuration and packed assets of each weights file in ``sources`` from its
    source; fails unless the GemmaAssets shim (the only reader that honours it) is installed."""
    if not sources:
        return
    if _gemma_assets.safetensors is not _POSITIONAL_SAFETENSORS:
        raise RuntimeError("a text encoder that borrows the default's Gemma assets needs the GemmaAssets shim, "
                           "which is not installed")  # fmt: skip
    for weights, assets in sources.items():
        _GEMMA_ASSET_SOURCES[_asset_key(weights)] = Path(assets)


def check_text_encoder_code(bundle: Any) -> None:
    """Refuse to build a text encoder whose Gemma configuration or processor names classes other than the official
    file's (``models/text_encoder_code.py``), from the file it is built from (a weights-only override's borrowed
    one). The overlay refuses such a file already; this is the same check at the load."""
    path = Path(bundle.files[TEXT_ENCODER])
    key = _asset_key(path)
    assets = next((a for w, a in gemma_asset_sources(bundle).items() if _asset_key(w) == key), path)
    words = text_encoder_code.refusal(assets)
    if words is not None:
        raise StartupFailure(f"the text encoder {path.name} was not loaded: {words}", code="BUNDLE_UNAVAILABLE")


def check_upstream_gemma_assets(source: str, version: str) -> None:
    """Fail loudly unless ``GemmaAssets.from_single_file`` is exactly the code this shim was written against."""
    digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
    if version != _UPSTREAM_LTX_CORE_VERSION or digest != _UPSTREAM_GEMMA_FROM_SINGLE_FILE_SHA256:
        raise RuntimeError(
            "ltx_core GemmaAssets.from_single_file changed "
            f"(ltx-core {version}, source sha256 {digest}); the Windows GemmaAssets shim was written for "
            f"ltx-core {_UPSTREAM_LTX_CORE_VERSION} sha256 {_UPSTREAM_GEMMA_FROM_SINGLE_FILE_SHA256}. Re-review the shim."
        )


def install_windows_gemma_assets_shim() -> bool:
    """On Windows, serve gemma_assets' ``safetensors.safe_open`` by positional reads; True when installed."""
    if sys.platform != "win32":
        return False
    check_upstream_gemma_assets(inspect.getsource(_gemma_assets.GemmaAssets.from_single_file), metadata.version("ltx-core"))
    bound = _gemma_assets.safetensors
    if bound is _POSITIONAL_SAFETENSORS:
        return True
    if getattr(bound, "__name__", None) != "safetensors":
        raise RuntimeError(f"gemma_assets.safetensors is {bound!r}, not the safetensors module; re-review the shim")
    _gemma_assets.safetensors = _POSITIONAL_SAFETENSORS  # type: ignore[assignment]
    return True


# --- Windows compatibility shim for two whole-file metadata reads at the pipeline's build ----------------
# W56: two more upstream readers open a checkpoint with ``safetensors.safe_open`` only to read its header, each while
# ``DistilledPipeline`` is built (the worker's start): ltx-pipelines 1.6.2 ``utils/constants.py`` ``detect_model_version``
# (the transformer's ``model_version``, from ``distilled.py`` ``should_use_ancestral_sampler``) and ltx-core 1.6.2
# ``text_encoders/gemma/encoders/encoder_configurator.py`` ``_gemma4_unified_is_comfy_flat`` (the text encoder's key
# layout, once per prompt-encoder build). On Windows each open maps the whole file copy-on-write (the trap the GemmaAssets
# shim above describes): measured at the worker's start (W56, a 2 ms probe of the official files), the process's peak
# private bytes rose by 78.4 GiB during the 39.13 GiB transformer's open and by 49.0 GiB during the 24.46 GiB text
# encoder's, so for an instant the start needed nearly 80 GiB of commit (the reference PC's commit peak since boot
# reached 100.28 of its 100.62 GiB limit). Both readers are served from the header by :class:`PositionalSafeOpen`
# (nothing mapped); what they read is the same. Guarded by the sources' hashes like the shims above.
_UPSTREAM_LTX_PIPELINES_VERSION = "1.6.2"
_UPSTREAM_DETECT_MODEL_VERSION_SHA256 = "cf0c2b00849cd2709f1f7c6899b951fe211d6c97eb7d5440cfcd69cf7c181809"
_UPSTREAM_COMFY_FLAT_SHA256 = "f738d294b0bd0d9469d9b173c2072ae7214ed1f21d7f14432538f554dd9f1f0e"


def check_upstream_metadata_readers(detect_source: str, comfy_flat_source: str, pipelines: str, core: str) -> None:
    """Fail loudly unless both whole-file metadata readers are exactly the code this shim was written against."""
    detect = hashlib.sha256(detect_source.encode("utf-8")).hexdigest()
    flat = hashlib.sha256(comfy_flat_source.encode("utf-8")).hexdigest()
    if (pipelines, core, detect, flat) != (_UPSTREAM_LTX_PIPELINES_VERSION, _UPSTREAM_LTX_CORE_VERSION,
                                           _UPSTREAM_DETECT_MODEL_VERSION_SHA256, _UPSTREAM_COMFY_FLAT_SHA256):
        raise RuntimeError(
            f"the upstream checkpoint metadata readers changed (ltx-pipelines {pipelines} detect_model_version sha256 "
            f"{detect}; ltx-core {core} _gemma4_unified_is_comfy_flat sha256 {flat}); the Windows metadata shim was "
            "written for ltx-pipelines/ltx-core 1.6.2. Re-review the shim."
        )  # fmt: skip


def _positional_is_comfy_flat(gemma_model_path: str) -> bool:
    """Upstream ``_gemma4_unified_is_comfy_flat`` (ltx-core 1.6.2) with the header read positionally: True when the
    weights use Comfy's flattened ``model.layers.*`` LM layout."""
    from ltx_core.text_encoders.gemma.gemma_assets import resolve_gemma_weight_paths

    for path in resolve_gemma_weight_paths(gemma_model_path):
        with PositionalSafeOpen(path, framework="pt") as handle:
            keys = set(handle.keys())
        if "model.layers.0.post_feedforward_layernorm.weight" in keys:
            return True
        if any(k.startswith("model.language_model.") for k in keys):
            return False
    return False


def install_windows_metadata_shim() -> bool:
    """On Windows, serve the two whole-file metadata reads of the pipeline's build by positional reads (see above);
    True when installed."""
    if sys.platform != "win32":
        return False
    import ltx_core.text_encoders.gemma.encoders.encoder_configurator as configurator
    import ltx_pipelines.utils.constants as constants

    if constants.safe_open is PositionalSafeOpen and configurator._gemma4_unified_is_comfy_flat is _positional_is_comfy_flat:
        return True
    check_upstream_metadata_readers(inspect.getsource(constants.detect_model_version),
                                    inspect.getsource(configurator._gemma4_unified_is_comfy_flat),
                                    metadata.version("ltx-pipelines"), metadata.version("ltx-core"))  # fmt: skip
    constants.safe_open = PositionalSafeOpen  # type: ignore[assignment]
    configurator._gemma4_unified_is_comfy_flat = _positional_is_comfy_flat  # type: ignore[assignment]
    return True


# --- memory telemetry (worker log only) ------------------------------------------------------
_GiB = float(1 << 30)
SAMPLE_INTERVAL_S = 5.0


def _retained_bytes(registry: ModelRegistry | None) -> tuple[int, int]:
    """(pinned, pageable) host bytes of the unit states the upstream registry retains (read-only)."""
    if registry is None:
        return 0, 0
    seen: set[int] = set()
    pinned = pageable = 0
    with registry._lock:  # upstream-private; telemetry only
        entries = list(registry._states.values())
    for entry in entries:
        if entry.placement.device is None or entry.placement.device.type != "cpu":
            continue
        owners = [entry.buffer] if entry.buffer is not None else list(entry.tensors.values())
        for tensor in owners:
            storage = tensor.untyped_storage()
            if storage.data_ptr() in seen:
                continue
            seen.add(storage.data_ptr())
            if entry.placement.pin_memory:
                pinned += storage.nbytes()
            else:
                pageable += storage.nbytes()
    return pinned, pageable


def memory_line(device: torch.device | None, registry: ModelRegistry | None = None) -> str:
    """One log line of host, retained, pinned-allocator and VRAM numbers (GiB)."""
    h = host_memory()
    parts = [
        f"{key}={h[key] / _GiB:.2f}"
        for key in ("ws", "ws_peak", "private", "avail_phys", "commit", "commit_limit")
        if key in h
    ]
    pinned, pageable = _retained_bytes(registry)
    parts += [f"retained_pinned={pinned / _GiB:.2f}", f"retained_pageable={pageable / _GiB:.2f}"]
    if device is not None and torch.cuda.is_available():
        try:
            host_alloc = int(torch.cuda.host_memory_stats().get("allocated_bytes.current", 0))
            free, total = torch.cuda.mem_get_info(device)
            parts += [
                f"torch_pinned={host_alloc / _GiB:.2f}",
                f"vram_alloc={torch.cuda.memory_allocated(device) / _GiB:.2f}",
                f"vram_reserved={torch.cuda.memory_reserved(device) / _GiB:.2f}",
                f"vram_peak={torch.cuda.max_memory_allocated(device) / _GiB:.2f}",
                f"vram_own_view_used={(total - free) / _GiB:.2f}",  # torch's view: other processes are left out
            ]
        except Exception as exc:  # noqa: BLE001 - telemetry never fails a job
            parts.append(f"cuda_stats_error={type(exc).__name__}")
    return " ".join(parts)


class _MemorySampler:
    """Logs ``memory_line`` every few seconds while a job runs, so a crash leaves the trend in the log."""

    def __init__(self, label: str, device: torch.device, registry: ModelRegistry | None) -> None:
        self._label, self._device, self._registry = label, device, registry
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="gpu-worker-memory", daemon=True)

    def __enter__(self) -> _MemorySampler:
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._thread.join()

    def _run(self) -> None:
        while not self._stop.wait(SAMPLE_INTERVAL_S):
            log.info("mem sample %s: %s", self._label, memory_line(self._device, self._registry))


class _UpstreamMilestones(logging.Handler):
    """Logs memory after each upstream pipeline INFO record (they mark model build/free boundaries)."""

    def __init__(self, device: torch.device, registry: ModelRegistry | None) -> None:
        super().__init__(logging.INFO)
        self._device, self._registry = device, registry

    def emit(self, record: logging.LogRecord) -> None:
        log.info("mem @ %s: %s", record.getMessage()[:60], memory_line(self._device, self._registry))


def to_image_input(item: Conditioning) -> ImageConditioningInput:
    """Map a protocol conditioning item onto the upstream binding constructors."""
    if item.binding == "replace":
        return ImageConditioningInput.replace(item.path, item.frame_idx, float(item.strength))
    return ImageConditioningInput.guide(item.path, item.frame_idx, float(item.strength))


# --- motion prefix (video extend) ------------------------------------------------
# Upstream (ltx-pipelines 1.6.2) continues a clip from earlier frames inside one call: the chunk
# planner pins the previous chunk's latent tail at latent index 0 of the next chunk
# (chunks/operators.py ``_append_carry``: ``VideoConditionByLatentIndex(latent, strength=1.0,
# latent_idx=0)``) and drops the carried frames after decode (``_drop_video_overlap``). Across
# two renders the earlier frames exist only as decoded pixels, so they are encoded the way
# upstream encodes video conditioning from a file (helpers.py ``video_latent_from_file``:
# ``video_preprocess`` + ``VideoEncoder.tiled_encode(TileSizeConfig.default())``) through the
# pipeline's own ``image_conditioner`` block, at each stage's latent size, and appended to the
# conditionings ``DistilledPipeline._video_conditionings`` builds (distilled.py:346-365; the
# pipelines compose their per-chunk builders this way, chunks/conditionings.py). The prefix's
# last frame is the request's frame-0 anchor, loaded through the same upstream still path (CRF
# and crop) a frame-0 replace uses. After decoding, the prefix and the anchor are dropped
#: the published segment starts on the frame after the anchor, the true next frame.


class MotionPrefixConditioning:
    """One job's motion prefix: played frames + the anchor, pinned at latent 0 of every stage."""

    def __init__(self, prefix: MotionPrefix, played: list[torch.Tensor], seam: LoadedImageConditioning) -> None:
        if len(played) != prefix.frames:
            raise WorkerFailure(
                f"motion prefix {prefix.path} decoded {len(played)} frames from {prefix.start_frame}, "
                f"expected {prefix.frames}"
            )
        self.prefix = prefix
        self.played = played  # (1, H, W, 3) uint8 frames on the CPU, decoded once per job
        self.seam = seam
        self.latent_frames = 1 + prefix.frames // VIDEO_SCALE_FACTORS.time

    @classmethod
    def load(cls, prefix: MotionPrefix, anchor: Conditioning, image_conditioner: Any) -> MotionPrefixConditioning:
        played = list(decode_video_by_frame(prefix.path, "cpu", starting_frame=prefix.start_frame,
                                            frame_cap=prefix.frames))  # fmt: skip
        (seam,) = image_conditioner.load_conditionings([to_image_input(anchor)])
        return cls(prefix, played, seam)

    def encode(self, encoder: VideoEncoder, height: int, width: int, dtype: torch.dtype,
               device: torch.device) -> torch.Tensor:  # fmt: skip
        played = video_preprocess(iter(self.played), height, width, dtype, device)  # (1, 3, P, H, W) in [-1, 1]
        seam = self.seam.still.tensor(height, width, dtype, device)  # (1, 3, 1, H, W): the anchor
        latent = encoder.tiled_encode(torch.cat([played, seam], dim=2), TileSizeConfig.default())
        if latent.shape[2] != self.latent_frames:
            raise WorkerFailure(f"motion prefix encoded to {latent.shape[2]} latent frames, expected {self.latent_frames}")
        return latent.to(dtype=dtype)

    def item(self, chunk: Chunk, image_conditioner: Any) -> ConditioningItem:
        assert chunk.video is not None
        if chunk.layout.start_pixel_frame != 0:
            raise WorkerFailure("a motion prefix needs the single-chunk plan (the recipe renders one chunk)")
        height = chunk.video.shape[-2] * VIDEO_SCALE_FACTORS.height
        width = chunk.video.shape[-1] * VIDEO_SCALE_FACTORS.width
        latent = image_conditioner(lambda enc: self.encode(enc, height, width, chunk.video.dtype, chunk.video.device))
        return VideoConditionByLatentIndex(latent=latent, strength=float(self.prefix.strength), latent_idx=0)

    def wrap(self, upstream: Callable[[list[LoadedImageConditioning], int], MakeVideoConditionings],
             image_conditioner: Any) -> Callable[[list[LoadedImageConditioning], int], MakeVideoConditionings]:  # fmt: skip
        """``DistilledPipeline._video_conditionings`` with the prefix item in front of upstream's items."""

        def video_conditionings(images: list[LoadedImageConditioning], num_frames: int) -> MakeVideoConditionings:
            inner = upstream(images, num_frames)

            def make(chunk: Chunk) -> list[ConditioningItem]:
                items = inner(chunk)
                if chunk.video is None:
                    return items
                return [self.item(chunk, image_conditioner), *items]

            return make

        return video_conditionings


def drop_leading_frames(batches: list[torch.Tensor], count: int) -> list[torch.Tensor]:
    """Decoded video batches without their first ``count`` frames (upstream ``_drop_video_overlap``)."""
    out: list[torch.Tensor] = []
    for batch in batches:
        if count >= int(batch.shape[0]):
            count -= int(batch.shape[0])
            continue
        out.append(batch[count:] if count else batch)
        count = 0
    if count:
        raise WorkerFailure("decoded video is shorter than the motion prefix it must drop")
    return out


def drop_trailing_frames(batches: list[torch.Tensor], count: int) -> list[torch.Tensor]:
    """Decoded video batches without their last ``count`` frames."""
    out = list(batches)
    while count > 0:
        if not out:
            raise WorkerFailure("decoded video is shorter than the frames it must drop")
        last = out.pop()
        frames = int(last.shape[0])
        if frames > count:
            out.append(last[: frames - count])
        count -= frames
    return out


def frame_at(batches: list[torch.Tensor], index: int) -> torch.Tensor:
    """Decoded frame ``index`` across the batches."""
    for batch in batches:
        frames = int(batch.shape[0])
        if index < frames:
            return batch[index]
        index -= frames
    raise WorkerFailure("decoded video is shorter than the motion prefix it must drop")


def load_anchor_pixels(path: str, reference: torch.Tensor) -> torch.Tensor:
    """The anchor PNG as a float RGB frame in [0, 1], shaped and placed like ``reference``."""
    with Image.open(path) as image:
        pixels = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
    frame = torch.from_numpy(pixels).to(device=reference.device, dtype=reference.dtype) / 255.0
    if frame.shape != reference.shape:
        raise WorkerFailure(f"the anchor is {tuple(frame.shape)}, the render's frames are {tuple(reference.shape)}")
    return frame


def carry_seam_residual(batches: list[torch.Tensor], residual: torch.Tensor, frames: int) -> list[torch.Tensor]:
    """Add ``residual`` to the first ``frames`` kept frames, fading out (raised cosine) to nothing."""
    out: list[torch.Tensor] = []
    done = 0
    for batch in batches:
        count = int(batch.shape[0])
        if done >= frames:
            out.append(batch)
            done += count
            continue
        steps = torch.arange(done, min(done + count, frames), device=batch.device, dtype=batch.dtype)
        weights = 0.5 * (1.0 + torch.cos(torch.pi * (steps + 1.0) / (frames + 1.0)))
        fixed = batch.clone()
        fixed[: steps.numel()] = (fixed[: steps.numel()] + weights.view(-1, 1, 1, 1) * residual).clamp(0.0, 1.0)
        out.append(fixed)
        done += count
    return out


def _audio_axis(waveform: torch.Tensor) -> int:
    """The sample axis of a stereo ``(2, N)`` or ``(N, 2)`` waveform, as upstream accepts both."""
    return 0 if waveform.ndim == 2 and waveform.shape[1] == 2 and waveform.shape[0] != 2 else waveform.ndim - 1


# The audio head of a render can come out a few tens of milliseconds shorter than its video (the
# audio model's latent grid). A segment's audio must fill the whole segment, or the next segment's
# audio starts late, so a short tail is extended by mirroring its own last samples (continuous at
# the turn, and far shorter than anything audible as an echo). More than this is a defect.
MAX_AUDIO_TAIL_PAD_S = 0.2


def trim_audio(audio: Audio, start_s: float, duration_s: float) -> Audio:
    """Exactly ``duration_s`` of the track from ``start_s``; a short tail is mirrored (see above)."""
    waveform = audio.waveform
    axis = _audio_axis(waveform)
    total = int(waveform.shape[axis])
    start = round(start_s * audio.sampling_rate)
    want = round(duration_s * audio.sampling_rate)
    have = total - start
    if have <= 0 or want - have > round(MAX_AUDIO_TAIL_PAD_S * audio.sampling_rate):
        raise WorkerFailure(f"decoded audio holds {have} samples after the prefix, the segment needs {want}")
    if have >= want:
        return Audio(waveform=waveform.narrow(axis, start, want), sampling_rate=audio.sampling_rate)
    log.info("segment audio is %d samples short; mirroring the tail", want - have)
    kept = waveform.narrow(axis, start, have)
    mirrored = kept.narrow(axis, have - (want - have), want - have).flip(axis)
    return Audio(waveform=torch.cat((kept, mirrored), dim=axis), sampling_rate=audio.sampling_rate)


def fade_audio_edges(audio: Audio, seconds: float) -> Audio:
    """A raised-cosine fade in and out over ``seconds`` at each end of the track.

    Two segments' audio tracks are generated independently, so a join between them would otherwise
    step from one waveform to an unrelated one; the fade makes every join start and end at silence.
    """
    waveform = audio.waveform
    axis = _audio_axis(waveform)
    total = int(waveform.shape[axis])
    samples = min(round(seconds * audio.sampling_rate), total // 2)
    if samples <= 0:
        return audio
    ramp = 0.5 - 0.5 * torch.cos(torch.linspace(0.0, torch.pi, samples, device=waveform.device, dtype=waveform.dtype))
    envelope = torch.ones(total, device=waveform.device, dtype=waveform.dtype)
    envelope[:samples] = ramp
    envelope[-samples:] = ramp.flip(0)
    shape = [1] * waveform.ndim
    shape[axis] = total
    return Audio(waveform=waveform * envelope.view(shape), sampling_rate=audio.sampling_rate)


class _Phases:
    """Exclusive per-phase wall time (CUDA-synchronized), first-entry progress events and diffusion steps."""

    def __init__(self, progress: ProgressFn, device: torch.device, steps: int = DIFFUSION_STEPS) -> None:
        self.ms = {"conditioning": 0.0, "diffusion": 0.0, "decode": 0.0, "encode": 0.0}
        self._progress = progress
        self._device = device
        self._announced: set[str] = set()
        self._stack: list[tuple[str, float]] = []
        self.steps = steps
        self.steps_done = 0

    def step_done(self) -> None:
        """One denoising step's model evaluation finished on the device: report it."""
        torch.cuda.synchronize(self._device)  # the step really ran, not just queued
        self.steps_done += 1
        self.steps = max(self.steps, self.steps_done)  # a longer schedule than planned stays truthful
        self._progress("diffusion", self.steps_done, self.steps)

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


class _Stepped:
    """Delegating stage proxy: hands each denoising loop a denoiser that reports finished steps."""

    def __init__(self, inner: Any, current: Callable[[], _Phases | None]) -> None:
        self._inner = inner
        self._current = current

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        phases = self._current()
        denoiser = kwargs.get("denoiser")
        if phases is not None and denoiser is not None:
            kwargs["denoiser"] = _counting(denoiser, phases)
        return self._inner(*args, **kwargs)


def _counting(denoiser: Callable[..., Any], phases: _Phases) -> Callable[..., Any]:
    def call(*args: Any, **kwargs: Any) -> Any:
        result = denoiser(*args, **kwargs)
        phases.step_done()
        return result

    return call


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


# --- prompt-encoding cache (S05.1) -----------------------------------------------------------
# Upstream: ltx-pipelines 1.6.2, packages/ltx-pipelines/src/ltx_pipelines/utils/blocks/prompt_encoder.py
# ``PromptEncoder.__call__`` (:148-195). Its output is a list of ``EmbeddingsProcessorOutput``
# (video_encoding, audio_encoding, attention_mask) computed from the prompt texts, the Gemma text
# encoder and the embeddings processor (bundle files, fixed dtype/device). The enhance_* arguments
# are used only when ``enhance_first_prompt`` is true (:159-186); then the first prompt is rewritten
# by sampled generation conditioned on the image FILE, so those calls are never cached.
_UPSTREAM_PROMPT_ENCODER_CALL_SHA256 = "0ebe2fe75eaf61bdeea3722532caece95605003bac95eaddd3668b8927407f5f"
# About 12 MB per entry (one prompt: a padded token sequence x 4096 + 2048 BF16 channels).
PROMPT_CACHE_ENTRIES = 4


def check_upstream_prompt_encoder(source: str, version: str) -> None:
    """Fail loudly unless ``PromptEncoder.__call__`` is exactly the code the cache key was derived from."""
    digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
    if version != _UPSTREAM_LTX_CORE_VERSION or digest != _UPSTREAM_PROMPT_ENCODER_CALL_SHA256:
        raise RuntimeError(
            "ltx_pipelines PromptEncoder.__call__ changed "
            f"(ltx-pipelines {version}, source sha256 {digest}); the prompt-encoding cache was written for "
            f"{_UPSTREAM_LTX_CORE_VERSION} sha256 {_UPSTREAM_PROMPT_ENCODER_CALL_SHA256}. Re-review its key."
        )


def _map_tensors(value: Any, fn: Callable[[torch.Tensor], torch.Tensor]) -> Any:
    """Apply ``fn`` to every tensor of a (named) tuple/list structure; other leaves pass through."""
    if isinstance(value, torch.Tensor):
        return fn(value)
    if isinstance(value, tuple) and hasattr(value, "_fields"):  # NamedTuple (EmbeddingsProcessorOutput)
        return type(value)(*(_map_tensors(v, fn) for v in value))
    if isinstance(value, (tuple, list)):
        return type(value)(_map_tensors(v, fn) for v in value)
    return value


class PromptEncodingCache:
    """Memoizes the pipeline's ``prompt_encoder`` block call for identical prompts.

    Key: the model bundle id (the text-encoder and embeddings-processor files) and the exact
    prompt texts; non-enhanced calls only (see the upstream note above). Entries are CPU copies
    (a few MB each) in an LRU of ``capacity``; a hit returns fresh copies on ``device``, so the
    pipeline never shares tensors with the cache. The worker serves one job at a time, so the
    cache needs no lock. It lives in one worker process, i.e. one worker generation: a new
    generation starts empty, and :meth:`clear` empties it when the adapter closes.
    """

    def __init__(
        self,
        inner: Callable[..., Any],
        *,
        bundle_id: str,
        device: torch.device | str,
        capacity: int = PROMPT_CACHE_ENTRIES,
    ) -> None:
        if capacity < 1:
            raise ValueError("capacity must be at least 1")
        self._inner = inner
        self._bundle_id = bundle_id
        self._device = torch.device(device)
        self._capacity = capacity
        self._entries: OrderedDict[tuple[str, tuple[str, ...]], Any] = OrderedDict()
        self.hits = self.misses = self.bypassed = 0

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def __len__(self) -> int:
        return len(self._entries)

    def key(self, prompts: Sequence[str]) -> tuple[str, tuple[str, ...]]:
        return self._bundle_id, tuple(str(p) for p in prompts)

    def __call__(self, prompts: Sequence[str], *, enhance_first_prompt: bool = False, **enhance: Any) -> Any:
        if enhance_first_prompt:
            self.bypassed += 1
            log.info("prompt encoding cache bypassed (prompt enhancement requested)")
            return self._inner(prompts, enhance_first_prompt=True, **enhance)
        key = self.key(prompts)
        label = hashlib.sha256("\0".join(key[1]).encode("utf-8")).hexdigest()[:12]
        cached = self._entries.get(key)
        if cached is not None:
            self._entries.move_to_end(key)
            self.hits += 1
            log.info("prompt encoding cache hit %s (%d/%d entries)", label, len(self._entries), self._capacity)
            return _map_tensors(cached, lambda t: t.to(device=self._device, copy=True))
        result = self._inner(prompts, enhance_first_prompt=False, **enhance)
        self.misses += 1
        self._entries[key] = _map_tensors(result, lambda t: t.detach().to(device="cpu", copy=True))
        while len(self._entries) > self._capacity:
            self._entries.popitem(last=False)
        log.info("prompt encoding cache miss %s (%d/%d entries)", label, len(self._entries), self._capacity)
        return result

    def clear(self) -> None:
        self._entries.clear()


# --- the loading phase ----------------------------------------------------------------
# A render that fills a model unit (its worker's first render, after a start, a crash or a switch) reports it as
# the ``loading`` progress phase: upstream ``_fill_ram_unit`` is wrapped for the render's duration only.
_UPSTREAM_FILL_RAM_UNIT = _streaming_builder._fill_ram_unit


@contextmanager
def _fill_gate(gate: Callable[[Any], None]) -> Iterator[None]:
    """Run upstream ``_fill_ram_unit`` behind ``gate(spec)`` (called before each unit) for the duration only."""
    if _streaming_builder._fill_ram_unit is not _UPSTREAM_FILL_RAM_UNIT:
        raise RuntimeError("streaming_builder._fill_ram_unit is already wrapped")

    def gated(spec: Any, *args: Any, **kwargs: Any) -> Any:
        gate(spec)
        return _UPSTREAM_FILL_RAM_UNIT(spec, *args, **kwargs)

    _streaming_builder._fill_ram_unit = gated  # type: ignore[assignment]
    try:
        yield
    finally:
        _streaming_builder._fill_ram_unit = _UPSTREAM_FILL_RAM_UNIT  # type: ignore[assignment]


def decoded_formats(bundle: Any) -> dict[str, Any]:
    """Role -> WeightFormat of every bundle file the pipeline must decode (none for the default bundle)."""
    return {f.role: f.weight_format for f in getattr(bundle, "identity", ()) if getattr(f, "decoded", False)}


def gguf_metadata_sources(bundle: Any) -> dict[Path, Path]:
    """GGUF file -> the default file whose metadata it borrows, for every GGUF of the bundle (none for the default)."""
    return {Path(f.path): Path(f.metadata_from) for f in getattr(bundle, "identity", ())
            if getattr(f, "metadata_from", None) is not None}  # fmt: skip


def install_gguf_transformer(bundle: Any) -> dict[Path, Path]:
    """Serve the bundle's GGUF transformer (if any) to ltx-core's checkpoint reader and its version probe (ADR 0035).

    Both need their seam: the reader's guarded ``_read_header`` replacement (``weight_decode.install_gguf_sources``) and
    the metadata shim (``detect_model_version`` reads the default's version through ``PositionalSafeOpen``). Without
    either the worker refuses the bundle with the reason, before anything loads."""
    ggufs = gguf_metadata_sources(bundle)
    if not ggufs:
        return ggufs
    if _ltx_constants.safe_open is not PositionalSafeOpen:
        raise StartupFailure("a GGUF transformer needs the metadata shim, which is not installed", code="BUNDLE_UNAVAILABLE")
    try:
        weight_decode.install_gguf_sources(ggufs)
    except RuntimeError as exc:
        raise StartupFailure(str(exc), code="BUNDLE_UNAVAILABLE") from exc
    for gguf, default in ggufs.items():
        log.info("transformer %s: GGUF, read as the default's tensors (configuration and version from %s)", gguf.name,
                 default.name)  # fmt: skip
    return ggufs


class LtxAdapter:
    fake = False

    def __init__(
        self,
        pipeline: DistilledPipeline,
        device: torch.device,
        info: DeviceInfo,
        bundle_id: str,
        registry: ModelRegistry | None = None,
    ) -> None:
        self.pipeline = pipeline
        self.registry = registry
        self.device = info
        self._torch_device = device
        self.model_bundle_id = bundle_id
        self.load_count = 1
        self.cuda_init_count = 1
        self.load_ms = 0.0
        # W57: whether only the transformer's units stay page-locked (``recipe.RETENTION_LEAN``), and its file.
        self.lean = False
        self.transformer_path: Path | None = None
        # The official duration head (upstream DurationHead on the device), its identity, or why none.
        self.duration_head: Any = None
        self.duration_head_id: str | None = None
        self.duration_head_note: str = "no duration head was given to this worker"
        self._phases: _Phases | None = None
        current = lambda: self._phases  # noqa: E731
        p = pipeline
        check_upstream_prompt_encoder(inspect.getsource(PromptEncoder.__call__), metadata.version("ltx-pipelines"))
        self.prompt_cache = PromptEncodingCache(p.prompt_encoder, bundle_id=bundle_id, device=device)
        p.prompt_encoder = _Timed(self.prompt_cache, "conditioning", current)
        p.image_conditioner = _Timed(p.image_conditioner, "conditioning", current, methods=("load_conditionings",))
        p.stage = _Timed(_Stepped(p.stage, current), "diffusion", current)
        p.upsampler = _Timed(p.upsampler, "diffusion", current)
        p.video_decoder = _Timed(p.video_decoder, "decode", current, iterates=True)
        p.audio_decoder = _Timed(p.audio_decoder, "decode", current)

    @classmethod
    def load(cls, bundle: Any, duration_head: Any = None, *, lean: bool = False) -> LtxAdapter:
        """Initialize CUDA once and build the official pipeline from the verified bundle files.

        ``duration_head``: the verified duration head (``models.duration_head.HeadState``), or ``None``.
        It is built here with upstream's own loader, beside the pipeline (never part of it, nor of the bundle id).
        ``lean`` (W57): only the transformer's units are kept page-locked (``recipe.RETENTION_LEAN``)."""
        started = time.perf_counter()
        check_text_encoder_code(bundle)  # before anything of the model is built
        if not torch.cuda.is_available():
            raise StartupFailure("CUDA is not available to the GPU worker", code="CUDA_UNAVAILABLE")
        card = vram_cap.worker_card()  # W48b: measurement only (None unset); before this process's CUDA context
        torch.cuda.init()
        log.info("mem at load: %s", memory_line(None))
        patched = install_windows_host_bytes_shim()
        if patched:
            log.info("Windows host_bytes compatibility shim installed in %s", ", ".join(patched))
        if install_windows_gemma_assets_shim():
            log.info("Windows GemmaAssets compatibility shim installed (positional safetensors reads, no mapping)")
        if install_windows_metadata_shim():
            log.info("Windows metadata shim installed (the transformer's version and the text encoder's layout read "
                     "from their headers, no mapping)")
        device = torch.device("cuda", 0)
        props = torch.cuda.get_device_properties(device)
        info = DeviceInfo(props.name, f"{props.major}.{props.minor}", int(props.total_memory))
        capped = vram_cap.cap_worker(device, card)  # W48b: measurement only (IATDN_GPU_WORKER_VRAM_CAP_GIB)
        if capped is not None:
            log.info("VRAM cap (measurement only): %s", " ".join(f"{k}={v}" for k, v in capped.items()))
        files = {role: str(bundle.files[role]) for role in (TRANSFORMER, TEXT_ENCODER, VIDEO_VAE, AUDIO_VAE, SPATIAL_UPSCALER)}
        model_paths = ModelPaths.from_split(
            transformer_path=files[TRANSFORMER],
            text_encoder_path=files[TEXT_ENCODER],
            video_vae_path=files[VIDEO_VAE],
            audio_vae_path=files[AUDIO_VAE],
            duration_head_path=None,  # every request carries an explicit frame count (D6: predicted beforehand)
        )
        log.info(
            "building DistilledPipeline on %s (%s, %.1f GiB): quantization=%s offload=%s text-encoder offload=%s "
            "retention=%s",
            info.name, info.capability, info.total_vram_bytes / 2**30,
            recipe.QUANTIZATION, recipe.OFFLOAD_MODE, recipe.TEXT_ENCODER_OFFLOAD_MODE,
            recipe.RETENTION_LEAN if lean else recipe.RETENTION,
        )  # fmt: skip
        # A weights-only text-encoder override reads the default's Gemma configuration and packed
        # tokenizer/processor assets (PromptEncoder reads them as the pipeline is built, so this comes first).
        sources = gemma_asset_sources(bundle)
        install_gemma_asset_sources(sources)
        for weights, assets in sources.items():
            log.info("text encoder %s: %s (Gemma configuration and tokenizer read from %s)", weights.name, ASSETS_NOTE,
                     assets.name)  # fmt: skip
        # A GGUF transformer (ADR 0035) is served to the checkpoint reader as the default file's tensors, with the default
        # file's configuration and version (the pipeline reads them as it is built, so this comes first).
        install_gguf_transformer(bundle)
        registry = _retention_registry(files[TEXT_ENCODER], files[TRANSFORMER], lean=lean)
        loras = tuple(getattr(bundle, "loras", ()))
        # Overrides in another weight format (models/weight_formats.py) are read directly: a decode
        # stage goes in front of every builder reading such a file; default files keep today's stages.
        formats = decoded_formats(bundle)
        kept = kept_layers(formats.get(TRANSFORMER))
        if kept:
            # S14 (inference/nvfp4.py): an NVFP4 transformer stays 4-bit and is expanded per layer at use; its LoRAs
            # are applied at run time (nothing is fused into 4 bits), so the pipeline gets none.
            layers = nvfp4.model_layer_names(kept, LTXV_MODEL_COMFY_RENAMING_MAP)
            for lora in loras:
                log.info("LoRA %s (%s): %s, %d bytes, sha256 %s, strength %g, %s; applied at run time (%s)%s", lora.id,
                         lora.kind, lora.ref, lora.bytes, lora.sha256, lora.strength, lora.format.descriptor,
                         recipe.LORA_RUNTIME_RULE, "" if lora.strength else " (strength 0: loaded, not applied)")  # fmt: skip
            factors = nvfp4.load_runtime_factors(lora_fuse.active(loras))
            identity = [json.dumps(lora.identity_entry()) for lora in lora_fuse.active(loras)]
            quantization = nvfp4.policy(build_fp8_cast_policy(files[TRANSFORMER]), layers, factors, identity)
            pipeline_loras: list[Any] = []
            log.info("NVFP4 transformer: %d layers kept 4-bit and expanded at use; run-time LoRA factors for %d "
                     "Linears, %.2f GiB in pinned host RAM", len(layers), len(factors),
                     nvfp4.factor_bytes(factors) / 2**30)  # fmt: skip
        else:
            # Launch-time LoRAs (I3, inference/lora_fuse.py): upstream binds them to the transformer and
            # fuses them once, at its RAM fill, into the retained weights, with the dithered fuse rule.
            for lora in loras:
                log.info("LoRA %s (%s): %s, %d bytes, sha256 %s, strength %g, %s; fuse rule %s%s", lora.id, lora.kind,
                         lora.ref, lora.bytes, lora.sha256, lora.strength, lora.format.descriptor, lora_fuse.RULE_NAME,
                         "" if lora.strength else " (strength 0: loaded, nothing fused)")  # fmt: skip
            if lora_fuse.active(loras) and lora_fuse.install_streamed_factors():
                # W35: the RAM fill reads each block's LoRA factors as it fuses that block (none preloaded).
                log.info("LoRA factors streamed block by block during the RAM fill (%s)", lora_fuse.__name__)
            quantization = lora_fuse.policy(build_fp8_cast_policy(files[TRANSFORMER]), loras)
            pipeline_loras = lora_fuse.requests(loras)
        pipeline = DistilledPipeline(
            model_paths=model_paths,
            spatial_upsampler_path=files[SPATIAL_UPSCALER],
            loras=pipeline_loras,
            device=device,
            quantization=quantization,
            registry=registry,
            compilation_config=None,
            offload_mode=_offload_mode(),
        )
        if _text_encoder_offload_mode() is not _offload_mode():
            # The pipeline's own block, rebuilt with the same arguments DistilledPipeline passes
            # (distilled.py: PromptEncoder(model_paths, dtype, device, registry, offload_mode, ...))
            # except the offload mode; upstream blocks are plain attributes of the pipeline.
            pipeline.prompt_encoder = PromptEncoder(
                model_paths, pipeline.dtype, device, registry=registry, offload_mode=_text_encoder_offload_mode()
            )
        for role, fmt in formats.items():
            log.info("weight format of %s: %s (decoder %s)", role, fmt.descriptor, weight_decode.DECODER_VERSION)
        changed = weight_decode.install(pipeline, {Path(files[role]): fmt for role, fmt in formats.items()})
        for builder, stage in changed.items():
            log.info("decode stage %s prepended to %s", stage, builder)
        adapter = cls(pipeline, device, info, bundle.bundle_id, registry)
        adapter.lean = lean and recipe.OFFLOAD_MODE == "cpu"
        adapter.transformer_path = Path(files[TRANSFORMER])
        adapter.attach_duration_head(duration_head, device, pipeline.dtype)
        adapter.load_ms = (time.perf_counter() - started) * 1000.0
        log.info("pipeline ready in %.0f ms (weights load on first use, then stay in RAM)", adapter.load_ms)
        log.info("mem ready: %s", memory_line(device, registry))
        return adapter

    def attach_duration_head(self, state: Any, device: torch.device, dtype: torch.dtype) -> None:
        """Build the official duration head exactly as upstream ``DurationPredictor.from_checkpoint``
        does (its key ops, configurator and ``SimpleBuilder``), on the device; a missing or unusable head is only
        noted (every length request then answers why, and the app renders the fallback length)."""
        path = getattr(state, "path", None)
        if path is None:
            self.duration_head_note = getattr(state, "reason", None) or self.duration_head_note
            log.info("no duration head: %s", self.duration_head_note)
            return
        try:
            from ltx_core.duration_head import DURATION_HEAD_KEY_OPS, DurationHeadConfigurator
            from ltx_core.loader.mapping import build_mapping
            from ltx_core.loader.simple_builder import SimpleBuilder

            mapping = build_mapping((Path(path),), (DURATION_HEAD_KEY_OPS,))
            if not mapping.tensor_mapping.destination_metadata:
                raise ValueError("the file holds no DurationHead weights")
            head = SimpleBuilder(DurationHeadConfigurator, (Path(path),), (DURATION_HEAD_KEY_OPS,))
            self.duration_head = head.build(device=device, dtype=dtype).eval()
            self.duration_head_id = state.id
            self.duration_head_note = ""
            log.info("duration head %s loaded on %s", self.duration_head_id, device)
        except Exception as exc:  # noqa: BLE001 - a broken head only disables the prediction
            self.duration_head = None
            self.duration_head_note = "the duration head could not be loaded (the GPU worker log has the details)"
            log.exception("duration head not usable")

    def release_parts(self) -> tuple[int, int]:
        """W57: drop the optional parts' page-locked weights (the embeddings processor, the video encoder, the spatial
        upscaler, the video and audio decoders) and run lean from now on (:func:`release_optional_parts`); the next
        render reads them from their checkpoints when it uses them. Returns the host bytes dropped and those still
        retained (the transformer's). Called between requests only (the worker serves one at a time)."""
        before = time.perf_counter()
        freed = 0
        if self.registry is not None and self.transformer_path is not None and recipe.OFFLOAD_MODE == "cpu":
            freed = release_optional_parts(self.registry, self.transformer_path)
        self.lean = True
        gc.collect()
        torch.cuda.empty_cache()
        pinned, _ = _retained_bytes(self.registry)
        log.info("optional parts released (%s): %.2f GiB of page-locked weights dropped in %.0f ms; mem: %s",
                 recipe.RETENTION_LEAN, freed / _GiB, (time.perf_counter() - before) * 1000.0,
                 memory_line(self._torch_device, self.registry))  # fmt: skip
        return freed, pinned

    def refresh_duration_head(self, find: Callable[[], Any]) -> None:
        """W16: a worker that started without the duration head picks it up once it is installed (the app downloaded
        it after asking): ``find()`` is the verified head's state; built exactly as at load, on the same device and
        dtype. Nothing changes while a head is loaded or none verifies."""
        if self.duration_head is not None or self.pipeline is None:
            return
        state = find()
        if getattr(state, "path", None) is None:
            return
        self.attach_duration_head(state, self._torch_device, self.pipeline.dtype)

    def predict_length(self, prompt: str, fps: int) -> LengthPrediction:
        """The duration head's raw prediction (seconds) for ``prompt``.

        The prompt is encoded through the same cached ``prompt_encoder`` block a render uses (non-enhanced, so the key
        is the prompt alone): the render of the same prompt that follows reuses the encoding (a cache hit). The head
        reads the video and audio connector outputs (upstream ``resolve_num_frames``); its raw seconds are returned
        unclamped: the app snaps them to the recipe's lengths."""
        started = time.perf_counter()
        if self.duration_head is None:
            return LengthPrediction(None, self.duration_head_note or "no duration head is loaded", None)
        try:
            with torch.inference_mode():
                (ctx,) = self.prompt_cache([prompt], enhance_first_prompt=False)
                seconds_t = self.duration_head(ctx.video_encoding, ctx.audio_encoding)
                if tuple(seconds_t.shape) != (1,):
                    raise ValueError(f"the head returned shape {tuple(seconds_t.shape)}")
                seconds = float(seconds_t.float().item())
                del ctx, seconds_t
        except torch.cuda.OutOfMemoryError as exc:
            return LengthPrediction(None, f"CUDA out of memory: {exc}"[:500], self.duration_head_id,
                                    (time.perf_counter() - started) * 1000.0)  # fmt: skip
        except HostMemoryShort:
            raise  # W56: the worker exits (the prompt encoder's fill ran out of the computer's memory)
        except Exception as exc:  # noqa: BLE001 - the answer says why; the app falls back
            log.exception("duration prediction failed")
            return LengthPrediction(None, f"{type(exc).__name__}: {exc}"[:500], self.duration_head_id,
                                    (time.perf_counter() - started) * 1000.0)  # fmt: skip
        finally:
            gc.collect()
            torch.cuda.empty_cache()
        return LengthPrediction(seconds, None, self.duration_head_id, (time.perf_counter() - started) * 1000.0)

    def render(self, request: RenderRequest, output_dir: Path, progress: ProgressFn) -> RenderResult:
        images = [to_image_input(item) for item in request.conditioning]
        device = self._torch_device
        registry = self.registry

        last = {"phase": None}

        def announce(phase: str, step: int | None = None, steps: int | None = None) -> None:
            last["phase"] = phase
            if step is None:
                log.info("mem %s %s: %s", request.job_id, phase, memory_line(device, registry))
            progress(phase, step, steps)

        def loading(spec: Any) -> None:
            # A model unit is being filled (a cold load inside this render): the page shows "Loading the
            # video model" until the next phase or step (one event per stretch of filling, never per unit).
            if last["phase"] != "loading":
                announce("loading")

        phases = _Phases(announce, device)
        failure: tuple[str, str] | None = None
        result: RenderResult | None = None
        torch.cuda.reset_peak_memory_stats(device)
        self._phases = phases
        upstream_log = logging.getLogger("ltx_pipelines")
        milestones = _UpstreamMilestones(device, registry)
        upstream_log.addHandler(milestones)
        pipeline = self.pipeline
        try:
            with torch.inference_mode(), _MemorySampler(request.job_id, device, registry):
                if request.prefix is not None:
                    # The anchor is the prefix's last frame (MotionPrefixConditioning), so it is not
                    # also a separate frame-0 replace: both would pin latent 0. A reference guide
                    # stays an upstream image input: the wrapped factory keeps
                    # upstream's items after the prefix item.
                    with phases.timed("conditioning"):
                        motion = MotionPrefixConditioning.load(request.prefix, request.conditioning[0],
                                                               pipeline.image_conditioner)  # fmt: skip
                    images = images[1:]
                    pipeline._video_conditionings = motion.wrap(pipeline._video_conditionings, pipeline.image_conditioner)
                    log.info("job %s: motion prefix %d frames from %s (frame %d on) + anchor, pinned at latent 0",
                             request.job_id, request.prefix.frames, request.prefix.path, request.prefix.start_frame)
                reference = request.reference
                if reference is not None:
                    log.info("job %s: scene reference %s guides at pixel frame %d (strength %.2f, out of clip)",
                             request.job_id, reference.path, reference.frame_idx, float(reference.strength))
                if request.tail is not None:
                    # A body redo's pinned end, the old take's last frames as guides at their own frames.
                    tail = request.tail
                    tail_dir = output_dir / redo_splice.TAIL_GUIDES_DIR
                    with phases.timed("conditioning"):
                        stills = redo_splice.write_tail_guides(Path(tail.path), tail.start_frame, tail.frames, tail_dir)
                    indices = request.tail_frame_indices
                    images += [ImageConditioningInput.guide(str(p), idx, float(tail.strength))
                               for p, idx in zip(stills, indices, strict=True)]  # fmt: skip
                    log.info("job %s: pinned tail %s frames %d..%d guide render frames %d..%d (strength %.2f)",
                             request.job_id, tail.path, tail.start_frame, tail.start_frame + tail.frames - 1,
                             indices[0], indices[-1], float(tail.strength))  # fmt: skip
                with _fill_gate(loading):  # report a cold model load as its own phase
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
        except RenderCancelled as exc:
            # W47: stopped by a cancel between two steps or at a phase's start (the worker's progress callback):
            # upstream unwinds its stage (the streaming model closes its scheduler); the cleanup below frees the memory.
            log.info("render %s stopped: %s", request.job_id, exc)
            failure = ("CANCELLED", str(exc)[:500])
        except WorkerFailure:
            raise
        except Exception as exc:  # noqa: BLE001 - classified after cleanup below
            log.exception("render failed")
            failure = ("INTERNAL", f"{type(exc).__name__}: {exc}"[:500])
        finally:
            self._phases = None
            pipeline.__dict__.pop("_video_conditionings", None)  # back to the upstream method
            upstream_log.removeHandler(milestones)
            (output_dir / _PARTIAL_NAME).unlink(missing_ok=True)
            redo_splice.remove_tail_guides(output_dir / redo_splice.TAIL_GUIDES_DIR)
        # Exception frames are released here, so the cached blocks can actually be returned.
        gc.collect()
        torch.cuda.empty_cache()
        log.info("mem %s done: %s", request.job_id, memory_line(device, registry))
        if failure is not None:
            code, message = failure
            if code == "CANCELLED":
                raise RenderCancelled(message)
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
        # The prefix and the anchor reproduce frames that already played; the output
        # starts on the frame after the anchor. Without a prefix the render's last frame is dropped:
        # every new segment publishes exactly its chosen length (request.output_frames).
        dropped = request.frames - request.output_frames
        lead = dropped if request.prefix is not None else 0
        residual = None
        if lead:
            # What the render's reconstruction of the anchor lost: carried into the first new frames.
            rebuilt = frame_at(batches, lead - 1)
            residual = load_anchor_pixels(request.conditioning[0].path, rebuilt) - rebuilt
        batches = drop_leading_frames(batches, lead) if lead else drop_trailing_frames(batches, dropped)
        if residual is not None:
            batches = carry_seam_residual(batches, residual, recipe.SEAM_RESIDUAL_FRAMES)
        frames = sum(int(b.shape[0]) for b in batches)
        if frames != request.output_frames:
            raise WorkerFailure(f"kept {frames} frames of the render, expected {request.output_frames}")
        if has_audio:
            audio = fade_audio_edges(trim_audio(audio, lead / request.fps, frames / request.fps),
                                     recipe.AUDIO_EDGE_FADE_S)  # fmt: skip
            if request.tail is not None:  # the old take's audio from the kept tail on
                audio = redo_splice.splice_audio(audio, Path(request.tail.path), request.tail.start_frame / request.fps,
                                                 recipe.REDO_AUDIO_CROSSFADE_S)  # fmt: skip
        partial, media = output_dir / _PARTIAL_NAME, output_dir / MEDIA_NAME
        # Every segment codes a keyframe where a later body redo's kept tail would begin (
        # its own length's, recipe.redo_tail_start; 263 for a 288-frame segment, as before).
        keyframe = recipe.redo_tail_start(frames) if frames in recipe.SEGMENT_LENGTHS else None
        with phases.timed("encode"), redo_splice.keyframe_at(keyframe):
            encode_video(
                iter(batches),
                fps=float(request.fps),
                audio=audio if has_audio else None,
                output_path=partial,
                video_chunks_number=len(batches),
            )
        os.replace(partial, media)
        splice = None
        if request.tail is not None:
            with phases.timed("encode"):
                splice = redo_splice.splice_tail(media, Path(request.tail.path), partial, request.tail.start_frame)
            os.replace(partial, media)
            log.info("job %s: kept the old take's last %d frames bit for bit (%d + %d packets)", request.job_id,
                     splice["tail_frames"], splice["body_packets"], splice["tail_packets"])  # fmt: skip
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
            splice=splice,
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
        self.prompt_cache.clear()
        self.pipeline = None  # type: ignore[assignment]
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
