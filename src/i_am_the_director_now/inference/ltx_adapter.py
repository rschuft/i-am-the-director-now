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
  then the dithered rule (``lora_fuse.DITHER_RULE``). No LoRA (or only strength 0): ``loras=[]``
  and the unchanged recipe policy, exactly as before.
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
  re-reads the text encoder (measured trade-off, ``recipe.RETENTION``).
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
* MSR references (identity hold): a request with ``reference_adapter`` names the loaded
  Licon MSR reference adapter; its references are VAE-encoded at each stage's size, given their learned
  slot embedding and appended after the clip as clean keyframe tokens at the plugin's negative positions
  (``inference/msr.py``, wrapping ``_video_conditionings`` like the motion prefix, after it). Such a
  continuation carries no scene reference guide (the protocol forbids both).
* Reference sheet (identity hold through the IC-LoRA Ingredients): a request with ``reference_sheet``
  names the loaded reference-sheet LoRA and a composite sheet; the sheet, looped as a static video over the render,
  is appended in every stage through upstream's IC-LoRA reference path (``inference/ingredients.py``, wrapping
  ``_video_conditionings`` after the motion prefix). The motion prefix, the scene reference guide and the seam
  residual are unchanged.
* Hold opening look: a request with ``tone_hold`` has its kept frames held to the scene's anchor
  look before the encode (``inference/tone_hold.py``: one global tone/colour map per frame, smoothly weighted
  from the first frame to the last, bounded); without it the frames are encoded as decoded.
* Redo a segment (``inference/redo_splice.py``): every segment is encoded with an IDR at
  published frame ``recipe.redo_tail_start(frames)`` (its length - 25; 263 for a 288-frame segment). A request with ``tail`` (a body redo) also passes the old take's last
  frames as upstream ``ImageConditioningInput.guide`` items at their own render frames; after the encode its frames
  from that keyframe on are replaced by the old take's packets (verified by decoding) and its audio from there on
  by the old take's audio (a short crossfade).
* Segment length: :meth:`LtxAdapter.predict_length` runs the official duration head (upstream
  ``ltx_core.duration_head``, built with upstream's loader beside the pipeline, which itself keeps
  ``duration_head_path=None``) on the prompt encoder's output for one prompt; the app snaps the seconds to a
  recipe length and sends an explicit frame count, so a render of a given length is the render it always was.
* Warm-up (:meth:`LtxAdapter.warm_up`): upstream exposes no load call (pinned 1.6.2: each block builds
  its model inside its own call and the registry's retention policy keeps what a build filled), so the warm-up runs
  exactly those builds without running a model: the stage's own transformer build context
  (``DiffusionStage._transformer_ctx``: the streaming build's RAM fill, unit by unit, and the residents), then one
  build of the embeddings processor, the video encoder, the spatial upsampler, the video decoder and the audio
  decoder + vocoder, each with the arguments its block's call uses, freed at once. The text encoder stays
  disk-streamed per job. While the warm-up's transformer build runs, upstream ``_fill_ram_unit`` is wrapped by a gate
  that stops it before the next unit when a request is waiting or RAM would fall below the warm-up floor
  (``recipe.WARM_UP_*``); every unit filled before stays in the registry (``_fill_ram_unit`` adopts each unit as it
  fills it), so the request's own build fills only the rest. All of it is guarded by the hash of the upstream sources
  it relies on (:func:`check_upstream_warm_up`); a mismatch makes the warm-up ``unsupported``, never the worker.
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
from ltx_core.conditioning import ConditioningItem, VideoConditionByLatentIndex
from ltx_core.loader.placement import NO_RETENTION, Placement, RetentionPolicy
from ltx_core.loader.registry import ModelRegistry
from ltx_core.loader.units import PatchedUnitSpec, UnitSpec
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

from i_am_the_director_now.inference import ingredients, lora_fuse, msr, recipe, redo_splice, tone_hold, weight_decode
from i_am_the_director_now.inference.engine import (
    FatalDevice,
    LengthPrediction,
    ProgressFn,
    RenderOOM,
    RenderResult,
    StartupFailure,
    WarmUpResult,
    WorkerFailure,
    host_memory,
)
from i_am_the_director_now.models.overrides import ASSETS_NOTE
from i_am_the_director_now.models.reference_adapter import find_reference_adapter
from i_am_the_director_now.models.reference_sheet import ReferenceSheetInfo, find_reference_sheet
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


def _retention_registry(text_encoder_path: str | Path) -> ModelRegistry:
    if recipe.OFFLOAD_MODE == "cpu":
        # RAM streaming: keep every active (patched) unit page-locked in host RAM across builds,
        # except the text encoder, which is disk-streamed per job (recipe.RETENTION).
        pinned = RetentionPolicy(active=Placement(torch.device("cpu"), pin_memory=True))
        return ModelRegistry(placement_policy=RetainAllButCheckpoint(pinned, Path(text_encoder_path)))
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
        self._path = Path(filename)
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
        return sorted(self._entries)

    def get_tensor(self, key: str) -> torch.Tensor:
        entry = self._entries.get(key)
        if entry is None:
            raise KeyError(f"safetensors file {self._path} has no tensor {key!r}")
        dtype = _SAFETENSORS_DTYPES.get(entry["dtype"])
        if dtype is None:
            raise ValueError(f"tensor {key!r} has unsupported dtype {entry['dtype']!r}")
        start, end = (int(v) for v in entry["data_offsets"])
        # Explicit CPU: upstream calls this inside ``create_shell``'s ``torch.device("meta")`` context.
        tensor = torch.empty([int(d) for d in entry["shape"]], dtype=dtype, device="cpu")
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
                f"vram_device_used={(total - free) / _GiB:.2f}",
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


# --- warm-up ----------------------------------------------------------------------
# The upstream code the warm-up relies on (ltx-pipelines / ltx-core 1.6.2): the stage's build context, the streaming
# build and its per-unit RAM fill (the gate), and every other block's call (the warm-up builds what each call builds,
# with the same arguments). The hash covers their sources in this order.
_WARM_UP_SOURCES: tuple[tuple[str, str], ...] = (
    ("ltx_pipelines.utils.blocks.diffusion_stage", "DiffusionStage._transformer_ctx"),
    ("ltx_pipelines.utils.blocks.diffusion_stage", "DiffusionStage._streaming_transformer_ctx"),
    ("ltx_pipelines.utils.blocks.diffusion_stage", "DiffusionStage._prepared_builder"),
    ("ltx_core.loader.streaming_builder", "StreamingBuilder.build"),
    ("ltx_core.loader.streaming_builder", "_fill_ram_unit"),
    ("ltx_pipelines.utils.blocks.prompt_encoder", "PromptEncoder._build_embeddings_processor"),
    ("ltx_pipelines.utils.blocks.prompt_encoder", "PromptEncoder.__call__"),
    ("ltx_pipelines.utils.blocks.image_conditioner", "ImageConditioner.__call__"),
    ("ltx_pipelines.utils.blocks.image_conditioner", "ImageConditioner._build_encoder"),
    ("ltx_pipelines.utils.blocks.video_upsampler", "VideoUpsampler.__call__"),
    ("ltx_pipelines.utils.blocks.video_decoder", "VideoDecoder.__call__"),
    ("ltx_pipelines.utils.blocks.audio_decoder", "AudioDecoder.__call__"),
)
_UPSTREAM_WARM_UP_SHA256 = "d602db308349c6d71913c21829846aed5fa7e1f744cc9bcaf7bc6077b5a5ed34"
WARM_UP_PARTS = ("transformer", "embeddings_processor", "video_encoder", "upsampler", "video_decoder", "audio_decoder")


def warm_up_sources_digest() -> str:
    """SHA-256 of the upstream sources the warm-up relies on (:data:`_WARM_UP_SOURCES`, in order)."""
    import importlib

    digest = hashlib.sha256()
    for module_name, qualname in _WARM_UP_SOURCES:
        obj: Any = importlib.import_module(module_name)
        for part in qualname.split("."):
            obj = getattr(obj, part)
        digest.update(f"{module_name}:{qualname}\n".encode("utf-8"))
        digest.update(inspect.getsource(obj).encode("utf-8"))
    return digest.hexdigest()


def check_upstream_warm_up(digest: str, version: str) -> str | None:
    """None when the upstream sources are exactly those the warm-up was written against, else why not."""
    if version != _UPSTREAM_LTX_CORE_VERSION or digest != _UPSTREAM_WARM_UP_SHA256:
        return (f"the upstream build code changed (ltx-pipelines {version}, sha256 {digest[:12]}); the warm-up was "
                f"written for {_UPSTREAM_LTX_CORE_VERSION} sha256 {_UPSTREAM_WARM_UP_SHA256[:12]}")  # fmt: skip
    return None


class _WarmUpStop(BaseException):
    """Ends the warm-up from inside an upstream build (a BaseException: no upstream ``except Exception`` keeps it)."""

    def __init__(self, state: str, detail: str | None = None) -> None:
        super().__init__(detail or state)
        self.state = state
        self.detail = detail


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


def _unwrapped(block: Any) -> Any:
    """The pipeline's own block under this adapter's timing / caching proxies."""
    while isinstance(block, (_Timed, _Stepped, PromptEncodingCache)):
        block = block._inner
    return block


def decoded_formats(bundle: Any) -> dict[str, Any]:
    """Role -> WeightFormat of every bundle file the pipeline must decode (none for the default bundle)."""
    return {f.role: f.weight_format for f in getattr(bundle, "identity", ()) if getattr(f, "decoded", False)}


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
        # Launch-time LoRAs (I3): a reference adapter's extra non-LoRA tensors, by LoRA id, on the CPU.
        self.lora_extras: dict[str, dict[str, torch.Tensor]] = {}
        # The MSR reference adapter built from them (its slot embedding), or None.
        self.reference_adapter: msr.MsrAdapter | None = None
        # The reference-sheet IC-LoRA fused into this bundle (identity hold, Ingredients), or None.
        self.reference_sheet_lora: ReferenceSheetInfo | None = None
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

    @property
    def reference_adapter_id(self) -> tuple[str, str] | None:
        """(LoRA id, SHA-256) of the loaded MSR reference adapter, or None (the worker's request check)."""
        adapter = self.reference_adapter
        return None if adapter is None else (adapter.info.id, adapter.info.sha256)

    @property
    def reference_sheet_lora_id(self) -> tuple[str, str] | None:
        """(LoRA id, SHA-256) of the fused reference-sheet IC-LoRA, or None (the worker's request check)."""
        lora = self.reference_sheet_lora
        return None if lora is None else (lora.id, lora.sha256)

    @classmethod
    def load(cls, bundle: Any, duration_head: Any = None) -> LtxAdapter:
        """Initialize CUDA once and build the official pipeline from the verified bundle files.

        ``duration_head``: the verified duration head (``models.duration_head.HeadState``), or ``None``.
        It is built here with upstream's own loader, beside the pipeline (never part of it, nor of the bundle id)."""
        started = time.perf_counter()
        if not torch.cuda.is_available():
            raise StartupFailure("CUDA is not available to the GPU worker", code="CUDA_UNAVAILABLE")
        torch.cuda.init()
        log.info("mem at load: %s", memory_line(None))
        patched = install_windows_host_bytes_shim()
        if patched:
            log.info("Windows host_bytes compatibility shim installed in %s", ", ".join(patched))
        if install_windows_gemma_assets_shim():
            log.info("Windows GemmaAssets compatibility shim installed (positional safetensors reads, no mapping)")
        device = torch.device("cuda", 0)
        props = torch.cuda.get_device_properties(device)
        info = DeviceInfo(props.name, f"{props.major}.{props.minor}", int(props.total_memory))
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
            recipe.QUANTIZATION, recipe.OFFLOAD_MODE, recipe.TEXT_ENCODER_OFFLOAD_MODE, recipe.RETENTION,
        )  # fmt: skip
        # A weights-only text-encoder override reads the default's Gemma configuration and packed
        # tokenizer/processor assets (PromptEncoder reads them as the pipeline is built, so this comes first).
        sources = gemma_asset_sources(bundle)
        install_gemma_asset_sources(sources)
        for weights, assets in sources.items():
            log.info("text encoder %s: %s (Gemma configuration and tokenizer read from %s)", weights.name, ASSETS_NOTE,
                     assets.name)  # fmt: skip
        registry = _retention_registry(files[TEXT_ENCODER])
        # Launch-time LoRAs (I3, inference/lora_fuse.py): upstream binds them to the transformer and
        # fuses them once, at its RAM fill, into the retained weights, with the dithered fuse rule.
        loras = tuple(getattr(bundle, "loras", ()))
        for lora in loras:
            log.info("LoRA %s (%s): %s, %d bytes, sha256 %s, strength %g, %s; fuse rule %s%s", lora.id, lora.kind,
                     lora.ref, lora.bytes, lora.sha256, lora.strength, lora.format.descriptor, lora_fuse.RULE_NAME,
                     "" if lora.strength else " (strength 0: loaded, nothing fused)")  # fmt: skip
        pipeline = DistilledPipeline(
            model_paths=model_paths,
            spatial_upsampler_path=files[SPATIAL_UPSCALER],
            loras=lora_fuse.requests(loras),
            device=device,
            quantization=lora_fuse.policy(build_fp8_cast_policy(files[TRANSFORMER]), loras),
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
        # Overrides in another weight format (models/weight_formats.py) are read directly: a decode
        # stage goes in front of every builder reading such a file; default files keep today's stages.
        formats = decoded_formats(bundle)
        for role, fmt in formats.items():
            log.info("weight format of %s: %s (decoder %s)", role, fmt.descriptor, weight_decode.DECODER_VERSION)
        changed = weight_decode.install(pipeline, {Path(files[role]): fmt for role, fmt in formats.items()})
        for builder, stage in changed.items():
            log.info("decode stage %s prepended to %s", stage, builder)
        adapter = cls(pipeline, device, info, bundle.bundle_id, registry)
        for lora in loras:
            if lora.format.extras:
                adapter.lora_extras[lora.id] = lora_fuse.load_extras(Path(lora.path), lora.format.extras)
                log.info("LoRA %s: %d extra tensors loaded: %s", lora.id, len(lora.format.extras),
                         ", ".join(f"{n} {list(t.shape)}" for n, t in adapter.lora_extras[lora.id].items()))  # fmt: skip
        info, note = find_reference_adapter(loras)
        if info is not None:
            adapter.reference_adapter = msr.MsrAdapter(info, msr.slot_state(info, adapter.lora_extras[info.id]))
            log.info("reference adapter %s (%s): MSR slot embedding dim %d, %d frequencies; references %d frames, "
                     "strength %g", info.id, info.sha256[:12], info.embedding_dim, info.frequencies,
                     msr.REFERENCE_FRAMES, msr.GUIDE_STRENGTH)  # fmt: skip
        elif any(lora.kind == "reference-adapter" for lora in loras):
            log.warning("reference adapter not usable for identity hold: %s", note)
        sheet_lora, sheet_note = find_reference_sheet(loras)
        if sheet_lora is not None:
            adapter.reference_sheet_lora = sheet_lora
            log.info("reference-sheet IC-LoRA %s (%s): reference sheet strength %g, frames %s, both stages",
                     sheet_lora.id, sheet_lora.sha256[:12], recipe.INGREDIENTS_STRENGTH,
                     recipe.INGREDIENTS_REFERENCE_FRAMES or "the whole render")  # fmt: skip
        elif any(lora.kind == "reference-sheet" for lora in loras):
            log.warning("reference-sheet LoRA not usable for identity hold: %s", sheet_note)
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
                if request.reference_adapter is not None:
                    held = self.reference_adapter
                    if held is None or (held.info.id, held.info.sha256) != (request.reference_adapter.id,
                                                                            request.reference_adapter.sha256):
                        raise WorkerFailure(f"job {request.job_id}: reference adapter {request.reference_adapter.id} "
                                            "is not the one this worker loaded")
                    with phases.timed("conditioning"):
                        references = msr.MsrReferences.load(
                            held, [(r.path, r.role == "background") for r in request.references or ()])
                    pipeline._video_conditionings = references.wrap(pipeline._video_conditionings,
                                                                    pipeline.image_conditioner)
                    log.info("job %s: %d MSR references through %s (slots %s), %d frames each, negative offsets %s",
                             request.job_id, len(references.slots), held.info.id,
                             ", ".join(f"{s.slot}{'=background' if s.background else ''}" for s in references.slots),
                             msr.REFERENCE_FRAMES,
                             [msr.frame_offset(i, len(references.slots)) for i in range(len(references.slots))])
                if request.reference_sheet is not None:
                    wanted = request.reference_sheet
                    if self.reference_sheet_lora_id != (wanted.lora_id, wanted.lora_sha256):
                        raise WorkerFailure(f"job {request.job_id}: reference-sheet LoRA {wanted.lora_id} "
                                            "is not the one this worker loaded")
                    with phases.timed("conditioning"):
                        sheet = ingredients.ReferenceSheetConditioning.load(wanted)
                    pipeline._video_conditionings = sheet.wrap(pipeline._video_conditionings, pipeline.image_conditioner)
                    log.info("job %s: reference sheet %s (%s) through %s, %dx%d, strength %g, frames %s, both stages",
                             request.job_id, wanted.path, wanted.sha256[:12], wanted.lora_id,
                             int(sheet.still.shape[2]), int(sheet.still.shape[1]), recipe.INGREDIENTS_STRENGTH,
                             recipe.INGREDIENTS_REFERENCE_FRAMES or "the whole render")  # fmt: skip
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
        tone_report = None
        if request.tone_hold is not None:
            # After the seam residual (the first frame keeps the previous segment's held tail).
            with phases.timed("decode"):
                tone_report = tone_hold.hold(batches, request.tone_hold.anchor, self._torch_device)
            log.info("job %s: tone hold %s in %.0f ms", request.job_id, json.dumps(tone_report["params"]),
                     tone_report["ms"])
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
            tone=tone_report,
            splice=splice,
        )

    # -- warm-up -----------------------------------------------------------------------------------

    def _warm_parts(self) -> list[tuple[str, Callable[[], None]]]:
        """(part, build) in order; each build is what the block's own call builds (see the module), freed at once."""
        from ltx_pipelines.utils.gpu_model import gpu_model

        p = self.pipeline
        stage, prompt = _unwrapped(p.stage), _unwrapped(p.prompt_encoder)
        images, up = _unwrapped(p.image_conditioner), _unwrapped(p.upsampler)
        decoder, audio = _unwrapped(p.video_decoder), _unwrapped(p.audio_decoder)

        def freed(block: Any, model: Any) -> None:
            with gpu_model(model, alloc_trim_strategy=block._alloc_trim_strategy):
                pass

        def transformer() -> None:
            with stage._transformer_ctx():
                pass

        def upsampler() -> None:
            freed(up, up._encoder_builder.build(device=up._device, dtype=up._dtype).eval())
            freed(up, up._upsampler_builder.build(device=up._device, dtype=up._dtype).eval())

        def audio_decoder() -> None:
            freed(audio, audio._decoder_builder.build(device=audio._device, dtype=audio._dtype).eval())
            vocoder = torch.float32 if audio._device.type == "mps" else audio._dtype  # as AudioDecoder.__call__
            freed(audio, audio._vocoder_builder.build(device=audio._device, dtype=vocoder).eval())

        return [
            ("transformer", transformer),
            ("embeddings_processor", lambda: freed(prompt, prompt._build_embeddings_processor())),
            ("video_encoder", lambda: images(lambda encoder: None)),
            ("upsampler", upsampler),
            ("video_decoder",
             lambda: freed(decoder, decoder._prepared_builder().build(device=decoder._device, dtype=decoder._dtype).eval())),
            ("audio_decoder", audio_decoder),
        ]  # fmt: skip

    def warm_up(self, should_stop: Callable[[], bool]) -> WarmUpResult:
        """Fill now what a first render would fill (see the module), yielding when ``should_stop()`` turns true."""
        problem = check_upstream_warm_up(warm_up_sources_digest(), metadata.version("ltx-pipelines"))
        if problem is not None:
            log.warning("warm-up unsupported: %s", problem)
            return WarmUpResult("unsupported", {}, problem)
        if recipe.OFFLOAD_MODE != "cpu":
            return WarmUpResult("unsupported", {}, f"the warm-up fills a RAM-streamed transformer (offload {recipe.OFFLOAD_MODE})")
        device = self._torch_device
        floor = recipe.WARM_UP_HOST_FLOOR_GIB
        figures: dict[str, float] = {"units_filled": 0.0}
        parts: dict[str, float] = {}

        def host_avail() -> float | None:
            avail = host_memory().get("avail_phys")
            if avail is None:
                return None
            gib = avail / _GiB
            figures["host_avail_min_gib"] = round(min(figures.get("host_avail_min_gib", gib), gib), 3)
            return gib

        def vram_free() -> float:
            free, _ = torch.cuda.mem_get_info(device)
            gib = free / _GiB
            figures["vram_free_min_gib"] = round(min(figures.get("vram_free_min_gib", gib), gib), 3)
            return gib

        def check(next_bytes: int = 0) -> None:
            if should_stop():
                raise _WarmUpStop("preempted")
            avail = host_avail()
            if avail is not None and avail - next_bytes / _GiB < floor:
                raise _WarmUpStop("stopped", f"host RAM: {avail:.1f} GiB available; the warm-up keeps {floor:g} GiB")

        def gate(spec: Any) -> None:
            from ltx_core.loader.streaming_delivery import active_nbytes

            check(int(active_nbytes(spec)))
            figures["units_filled"] += 1

        need = recipe.WARM_UP_VRAM_NEED_GIB + recipe.WARM_UP_VRAM_HEADROOM_GIB
        free = vram_free()
        if free < need:
            return WarmUpResult("stopped", parts, f"VRAM: {free:.1f} GiB free; the warm-up needs {need:g} GiB", figures)
        log.info("warm-up: %s", memory_line(device, self.registry))
        state, detail = "done", None
        failure: BaseException | None = None
        try:
            with torch.inference_mode():
                for name, build in self._warm_parts():
                    check()
                    started = time.perf_counter()
                    if name == "transformer":
                        with _fill_gate(gate):
                            build()
                    else:
                        build()
                    torch.cuda.synchronize(device)
                    parts[name] = round((time.perf_counter() - started) * 1000.0, 3)
                    vram_free()
                    log.info("warm-up %s in %.0f ms: %s", name, parts[name], memory_line(device, self.registry))
        except _WarmUpStop as stop:
            state, detail = stop.state, stop.detail
        except torch.cuda.OutOfMemoryError as exc:
            failure = exc
        except Exception as exc:  # noqa: BLE001 - classified after cleanup below
            log.exception("warm-up failed")
            failure = exc
        gc.collect()
        torch.cuda.empty_cache()
        log.info("warm-up %s: %s", state if failure is None else "failed", memory_line(device, self.registry))
        if failure is not None:
            if not self._device_usable():
                raise FatalDevice(f"CUDA context unusable after the warm-up: {failure}"[:500])
            raise WorkerFailure(f"{type(failure).__name__}: {failure}"[:500], code="OOM" if isinstance(
                failure, torch.cuda.OutOfMemoryError) else "INTERNAL")  # fmt: skip
        return WarmUpResult(state, parts, detail, figures)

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
