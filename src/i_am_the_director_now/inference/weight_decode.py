"""Run the weight decoders of :mod:`..models.weight_formats` inside the pinned ltx-core loader.

The seam is the loader's own: one ``SDOps`` stage of ``KeyValueOperation`` s, placed FIRST in a
builder's chain so it sees checkpoint names and every later stage (key renames, the recipe's
fp8-cast fold and downcast) sees exactly the default component's tensors. ltx-core 1.6.2:

* ``loader/sd_ops.py:73-125``: a value operation reads a primary tensor plus companions named by
  ``(KeyMatching, KeyReplacement)`` (``auxiliary_key_specs``), emits outputs, and provides a meta
  implementation for projection (``apply_abstract``); one operation per primary suffix here, each
  passing every tensor it does not decode through unchanged (as ``quantization/nvfp4/unit.py``
  ``convert_stage`` does).
* ``SDOps`` are identified by ``name`` alone (registry mapping cache, ``loader/registry.py:219-230``),
  so the stage name carries the decoder version and a digest of the decode plan.
* ``preserve_output_device``: in a disk-streamed build (the Gemma text encoder,
  ``loader/streaming_builder.py:76`` / ``:376-381``) streamed units then cross to the GPU as
  stored bytes and decode there (``streaming_delivery.fill_device``); elsewhere the operation runs
  where the loader puts its inputs (``mapping.transform_group``: on a CUDA target on the GPU,
  for the RAM-filled transformer on the host).

An NVFP4 layer (S14) is the exception to decoding: the stage passes it on 4-bit (``inference.nvfp4.kept_tensors``) and
the recipe policy gets the module op that expands it at use (``nvfp4.policy``, in ``ltx_adapter``).

A builder that reads no decoded file keeps exactly its upstream stages (:func:`with_decode_stage`
returns it unchanged), so the default bundle loads as before.
"""

from __future__ import annotations

import hashlib
import inspect
import os
import threading
from collections.abc import Mapping, Sequence
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any

import torch
from ltx_core.loader import checkpoint as _ltx_checkpoint
from ltx_core.loader.sd_ops import KeyMatching, KeyReplacement, KeyValueOperation, SDOps
from ltx_core.loader.simple_builder import SimpleBuilder
from ltx_core.loader.streaming_builder import StreamingBuilder
from ltx_pipelines.utils.blocks.diffusion_stage import DiffusionStage
from ltx_pipelines.utils.blocks.prompt_encoder import PromptEncoder

from i_am_the_director_now.inference import gguf_decode, nvfp4
from i_am_the_director_now.models import comfy_int8, gguf_checkpoint
from i_am_the_director_now.models.formats import read_gguf_header, read_safetensors_header
from i_am_the_director_now.models.weight_formats import (
    AUXILIARY,
    CAST,
    DECODER_VERSION,
    GGUF,
    INT8,
    LEGACY_MARKER,
    SCALED,
    W4A8,
    TensorDecode,
    WeightFormat,
    primary_suffix,
)

STAGE_PREFIX = "iatdn-weight-decode"
TORCH_DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "F64": torch.float64}

# The upstream attributes this module rebinds (ltx-pipelines 1.6.2): DiffusionStage keeps its
# builder in ``_transformer_builder`` (replaced through the public ``with_builder``); PromptEncoder
# keeps four builders as plain attributes set in ``__init__``. Guarded by source hash.
_UPSTREAM_PROMPT_ENCODER_INIT_SHA256 = "58a4ac7be630ece63ab5808653095ea3e2525663725c49494d284e8b8a70fcc0"
_UPSTREAM_DIFFUSION_STAGE_INIT_SHA256 = "3b6ca21ed99f8e97897ffefa242a3d7801d3f8c2e1821fa495340b9215e45c39"
_PROMPT_ENCODER_BUILDERS = (
    "_text_encoder_builder",
    "_streaming_text_encoder_builder",
    "_enhancer_text_encoder_builder",
    "_embeddings_processor_builder",
)


def decode_tensor(decode: TensorDecode, inputs: Mapping[str, torch.Tensor]) -> torch.Tensor:
    """One default tensor from its stored tensors, on their device, in float32 math."""
    dtype = TORCH_DTYPES[decode.dtype]
    stored = inputs[decode.name]
    if decode.kind == CAST:
        return stored.to(dtype)
    if decode.kind == GGUF:  # its GGUF blocks, read as U8 bytes (the header served by _read_gguf_header)
        return gguf_decode.decode_bytes(decode.gguf_type, stored, decode.shape, dtype)
    scale = inputs[decode.scale]
    if decode.kind == SCALED:
        return (stored.to(torch.float32) * scale.to(device=stored.device, dtype=torch.float32)).to(dtype)
    if decode.kind == INT8:
        return comfy_int8.dequantize(stored, scale, decode.int8, dtype)
    if decode.kind == W4A8:
        codebook = inputs[decode.codebook] if decode.codebook is not None else None
        return comfy_int8.dequantize_w4a8(stored, scale, inputs[decode.channel_scale], codebook, decode.int8, dtype)
    raise ValueError(f"unknown decode kind {decode.kind!r}")


def _decode(table: Mapping[str, TensorDecode], key: str, inputs: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    decode = table.get(key)
    if decode is None:
        return {key: inputs[key]}
    if decode.kept:  # NVFP4 (S14): passed on 4-bit under names no recipe stage touches (inference/nvfp4.py)
        return nvfp4.kept_tensors(key.removesuffix(".weight"), inputs[key], inputs[decode.scale], inputs[decode.scale_2])
    return {key: decode_tensor(decode, inputs)}


def _decode_abstract(
    table: Mapping[str, TensorDecode], key: str, inputs: Mapping[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    decode = table.get(key)
    if decode is None:
        return {key: inputs[key]}
    if decode.kept:
        return nvfp4.kept_meta(key.removesuffix(".weight"), *decode.shape)
    return {key: torch.empty(decode.shape, dtype=TORCH_DTYPES[decode.dtype], device="meta")}


def _drop(_key: str, _inputs: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {}


def stage_name(formats: Sequence[WeightFormat]) -> str:
    digest = hashlib.sha256("\0".join(sorted(f.digest() for f in formats)).encode("utf-8")).hexdigest()[:12]
    return f"{STAGE_PREFIX}:v{DECODER_VERSION}:{digest}"


def decode_stage(formats: Sequence[WeightFormat]) -> SDOps | None:
    """The loader stage decoding ``formats`` (the decoded files one builder reads), or ``None``."""
    decoded = [f for f in formats if not f.native]
    if not decoded:
        return None
    table: dict[str, TensorDecode] = {}
    markers: set[str] = set()
    for fmt in decoded:
        overlap = table.keys() & fmt.decodes.keys()
        if overlap:
            raise ValueError(f"two decoded files of one builder both hold {sorted(overlap)[0]}")
        table.update(fmt.decodes)
        markers |= fmt.markers
    if not table and not markers:  # a GGUF stored in the default's own dtypes: its header is served, nothing decoded
        return None
    by_suffix: dict[str, dict[str, TensorDecode]] = {}
    for name, decode in table.items():
        by_suffix.setdefault(primary_suffix(name), {})[name] = decode
    stage = SDOps(stage_name(decoded))  # no key matcher: every key is kept
    for suffix, sub in sorted(by_suffix.items()):
        companions = tuple((KeyMatching(suffix=suffix), KeyReplacement(suffix, aux)) for aux in AUXILIARY.get(suffix, ()))
        operation = KeyValueOperation(
            partial(_decode, sub), partial(_decode_abstract, sub), companions, preserve_output_device=True
        )
        stage = stage.with_kv_operation(operation, key_suffix=suffix)
    if markers:
        stage = stage.with_kv_operation(KeyValueOperation(_drop, _drop), key_suffix=LEGACY_MARKER)
    return stage


def with_decode_stage(builder: Any, formats_by_path: Mapping[Path, WeightFormat]) -> Any:
    """``builder`` with the decode stage of the decoded files it reads prepended; unchanged otherwise."""
    if isinstance(builder, StreamingBuilder):
        base = with_decode_stage(builder.base, formats_by_path)
        return builder if base is builder.base else replace(builder, base=base)
    if not isinstance(builder, SimpleBuilder):
        raise TypeError(f"cannot add a decode stage to {type(builder).__name__}")
    read = {Path(p).resolve() for p in builder.paths}
    stage = decode_stage([fmt for path, fmt in formats_by_path.items() if Path(path).resolve() in read])
    return builder if stage is None else replace(builder, sd_ops=(stage, *builder.sd_ops))


def _source_sha256(obj: Any) -> str:
    return hashlib.sha256(inspect.getsource(obj).encode("utf-8")).hexdigest()


def check_upstream_builders() -> None:
    """Fail loudly unless the builder attributes rebound here are the pinned upstream's."""
    for obj, want in ((PromptEncoder.__init__, _UPSTREAM_PROMPT_ENCODER_INIT_SHA256),
                      (DiffusionStage.__init__, _UPSTREAM_DIFFUSION_STAGE_INIT_SHA256)):  # fmt: skip
        got = _source_sha256(obj)
        if got != want:
            raise RuntimeError(
                f"ltx-pipelines {obj.__qualname__} changed (source sha256 {got}); the weight decode stage was "
                f"written for sha256 {want}. Re-review inference/weight_decode.py."
            )


def install(pipeline: Any, formats_by_path: Mapping[Path, WeightFormat]) -> dict[str, str]:
    """Prepend decode stages to every pipeline builder that reads a decoded file.

    ``pipeline`` is the pinned ``DistilledPipeline`` (``stage`` and ``prompt_encoder``). Returns
    builder attribute -> stage name for the builders changed; with no decoded file it changes
    nothing and returns ``{}``.
    """
    decoded = {Path(p).resolve(): f for p, f in formats_by_path.items() if not f.native}
    if not decoded:
        return {}
    check_upstream_builders()
    changed: dict[str, str] = {}
    stage = pipeline.stage
    builder = with_decode_stage(stage._transformer_builder, decoded)
    if builder is not stage._transformer_builder:
        pipeline.stage = stage.with_builder(builder)
        changed["stage._transformer_builder"] = _first_stage_name(builder)
    encoder = pipeline.prompt_encoder
    old = {name: getattr(encoder, name) for name in _PROMPT_ENCODER_BUILDERS}
    new: dict[str, Any] = {}
    for name, value in old.items():
        if value is None:
            continue
        # Keep upstream's sharing: the enhancer aliases the encode builder, the streaming builder wraps it.
        alias = next((other for other in new if old[other] is value), None)
        if alias is not None:
            new[name] = new[alias]
        elif name == "_streaming_text_encoder_builder" and value.base is old["_text_encoder_builder"]:
            base = new["_text_encoder_builder"]
            new[name] = value if base is value.base else replace(value, base=base)
        else:
            new[name] = with_decode_stage(value, decoded)
    for name, value in new.items():
        if value is not old[name]:
            setattr(encoder, name, value)
            changed[f"prompt_encoder.{name}"] = _first_stage_name(value)
    return changed


def _first_stage_name(builder: Any) -> str:
    base = builder.base if isinstance(builder, StreamingBuilder) else builder
    return base.sd_ops[0].name


# --- a GGUF transformer served to the pinned checkpoint reader (models/gguf_checkpoint.py, ADR 0035) ----------------
# ltx-core 1.6.2 ``loader/checkpoint.py`` ``_read_header(path)`` is its only header parser: ``CheckpointReader._header``
# calls it by its module-global name for ``scan``, ``source_offsets``, ``read_checkpoint_metadata`` and ``read``, and every
# later read is positional by path, offset, shape and dtype (``loader/raw.py``). The replacement below answers for the
# registered GGUF files only (their tensors under the default's names, borrowed ``__metadata__``) and calls upstream's for
# every other file, so a bundle without a GGUF reads exactly as before. Guarded by ltx-core's version and the bytes of
# ``loader/checkpoint.py`` (``gguf_checkpoint.loader_refusal``; the overlay refuses a GGUF on the same guard).
_UPSTREAM_READ_HEADER = _ltx_checkpoint._read_header
_GGUF_SOURCES: dict[str, Path] = {}  # GGUF file -> the default file whose __metadata__ it borrows
_GGUF_ENTRIES: dict[tuple[str, int, int], tuple[dict[str, dict], int]] = {}
_GGUF_LOCK = threading.Lock()


def _source_key(path: str | Path) -> str:
    return os.path.normcase(os.path.realpath(path))


def gguf_metadata_source(path: str | Path) -> Path | None:
    """The default file a registered GGUF borrows its ``__metadata__`` from (``None``: not a registered GGUF)."""
    return _GGUF_SOURCES.get(_source_key(path))


def gguf_checkpoint_header(path: str | Path, default: str | Path) -> tuple[dict[str, dict], int]:
    """What ``_read_header`` answers for the GGUF ``path``: entries by the default's names and the data's start."""
    header = read_gguf_header(Path(path))
    default_header = read_safetensors_header(Path(default))
    names = gguf_checkpoint.default_names(header, default_header.tensors)
    return gguf_checkpoint.checkpoint_entries(header, names, default_header.metadata)


def _read_gguf_header(path: Path) -> tuple[dict[str, dict], int]:
    """ltx-core's ``_read_header``, answered for a registered GGUF; upstream's own for every other file."""
    key = _source_key(path)
    default = _GGUF_SOURCES.get(key)
    if default is None:
        return _UPSTREAM_READ_HEADER(path)
    stat = os.stat(path)
    with _GGUF_LOCK:  # read once per file state (several readers open the transformer while it is built)
        cached = _GGUF_ENTRIES.get((key, stat.st_size, stat.st_mtime_ns))
        if cached is None:
            cached = _GGUF_ENTRIES[(key, stat.st_size, stat.st_mtime_ns)] = gguf_checkpoint_header(path, default)
    return cached


def install_gguf_sources(sources: Mapping[Path, Path]) -> bool:
    """Serve each GGUF of ``sources`` (GGUF file -> the default file it stands for) to ltx-core's checkpoint reader; with
    none, nothing changes and False is returned. Fails loudly unless the reader is the pinned one."""
    if not sources:
        return False
    refusal = gguf_checkpoint.loader_refusal()
    if refusal is not None:
        raise RuntimeError(f"{refusal}. Re-review inference/weight_decode.py _read_gguf_header.")
    bound = _ltx_checkpoint._read_header
    if bound is not _UPSTREAM_READ_HEADER and bound is not _read_gguf_header:
        raise RuntimeError(f"ltx_core.loader.checkpoint._read_header is {bound!r}, not upstream's; re-review the shim")
    with _GGUF_LOCK:
        for gguf, default in sources.items():
            _GGUF_SOURCES[_source_key(gguf)] = Path(default)
    _ltx_checkpoint._read_header = _read_gguf_header  # type: ignore[assignment]
    return True
