"""ComfyUI INT8 checkpoints (``int8_tensorwise``, optionally ConvRot; ``asym_w4a8_int8``): dequantization.

A ComfyUI INT8 checkpoint keeps the tensor names of the original model, but each quantized
Linear ``X`` stores

* ``X.weight``       I8  ``[out, in]``    the integer codes,
* ``X.weight_scale`` F32 ``[out, 1]``     one scale per output row (or a scalar),
* ``X.comfy_quant``  U8  ``[n]``          a UTF-8 JSON layer config, e.g.
  ``{"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256}``.

Everything else (norms, biases, embeddings, unquantized projections) is stored as usual.

The format, as ComfyUI's loader and comfy-kitchen's reference code read it (the files below were read to describe it;
this module's code is written for this app and copies no ComfyUI code):

* ComfyUI ``comfy/ops.py`` (commit 491bf3b928db565328292f83268d00af57867786) reads
  ``comfy_quant``; for ``int8_tensorwise`` it takes ``weight_scale`` as the scale and
  ``convrot`` / ``convrot_groupsize`` (default 256) from the layer config or its ``params``.
* comfy-kitchen (Comfy-Org/comfy-kitchen, commit a0fd1b8497867730f791aff998fb6f2520b3e45b)
  ``comfy_kitchen/tensor/int8.py`` ``TensorWiseINT8Layout.dequantize`` and
  ``comfy_kitchen/backends/eager/quantization.py``:
  ``dequantize_int8_simple(q, s) = q.float() * s`` and
  ``dequantize_int8_convrot_weight(q, s, g) = _rotate_weight(q.float() * s, H_g, g)``;
  ``comfy_kitchen/tensor/int8_utils.py``: ``_rotate_weight(W, H, g)`` reshapes ``W [out, in]`` to
  ``[out, in/g, g]`` (contiguous groups along the input axis) and returns ``W_g @ H^T``;
  ``_build_hadamard(g)`` is the *regular* Hadamard ``H4^(kron log4 g) / sqrt(g)`` with
  ``H4 = [[1,1,1,-1],[1,1,-1,1],[1,-1,1,1],[-1,1,1,1]]`` (no random signs, no seed).
  The writer (``quantize_int8_convrot_weight``) stores ``rowwise_int8(W_g @ H^T)``. ``H`` is
  symmetric and orthogonal, so ``H^T H^T = I`` and the same rotation un-rotates.

So, per row ``r`` and input group ``k``: ``W[r, k*g:(k+1)*g] = (q[r, k*g:(k+1)*g] * s[r]) @ H^T``
(float32), without ConvRot simply ``W = q * s``.

Without ConvRot, ``int8_tensorwise`` is ``dequantize_int8_simple`` alone (the same reading).

ComfyUI's writer may add ``orig_dtype`` (the dtype it quantized from, e.g. ``"torch.bfloat16"``) and
``per_row`` (one scale per output row) to an ``int8_tensorwise`` config; ComfyUI's reader does not
read either (comfy/ops.py @ 1f13e29b267f051b84e5c5476ee7a65badb28288 takes the compute dtype and the
scale's own shape), so neither changes the math. They are accepted when well formed, and ``per_row``
must agree with the stored scale (checked in :mod:`.weight_formats`).

``asym_w4a8_int8`` (ComfyUI comfy/ops.py ``_GROUPED_INT8_FORMATS`` at 4 bits, layout
``AsymW4A8Int8Layout``; comfy-kitchen @ 6022b48b7e39fdd31f0124de268a8267af46d4e0
``backends/eager/w4a8_int8.py`` ``dequantize_w4a8_int8_weight`` and ``tensor/w4a8_packed.py``
``_unpack_codes``) stores, for a Linear ``X`` of real shape ``[N, K]``:

* ``X.weight``           I8      ``[N, K/2]``   4-bit codes, two per byte: column ``2j`` is the low
  nibble of byte ``j``, column ``2j+1`` the high nibble (read as uint8),
* ``X.weight_codebook``  F32     ``[16]``       the level of each code (absent: uniform ``code - 8``),
* ``X.weight_s_rel``     F8_E4M3 ``[N, K/16]``  one relative scale per row and group of 16 columns,
* ``X.weight_s_channel`` F32     ``[N]``        one scale per output row,
* ``X.comfy_quant``      ``{"format": "asym_w4a8_int8", "group_size": 16, "convrot_groupsize": 256}``.

Dequantization (float32): ``i8 = round(level[code] * s_rel).clamp(-127, 127)`` (the INT8 grid the
GEMM consumes, round half to even), ``Wr = i8 * s_channel``, then the same ConvRot un-rotation
``W[r, k*256:(k+1)*256] = Wr[r, k*256:(k+1)*256] @ H^T``. ComfyUI's loader reads no ``correction``
tensor for this format, so there is none. comfy-kitchen's eager dequantize casts ``Wr`` to the
output dtype before rotating; here the rotation stays in float32 and the result is rounded once.

File detection lives in :mod:`.weight_formats`; :func:`dequantize` and :func:`dequantize_w4a8` need
torch (imported lazily) and work on any device (torch ops only).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

from i_am_the_director_now.domain.user_error import UserError

if TYPE_CHECKING:  # torch is imported lazily: detection runs in processes without torch
    import torch

FORMAT_INT8_TENSORWISE = "int8_tensorwise"
FORMAT_ASYM_W4A8 = "asym_w4a8_int8"
CONVROT_GROUP_SIZE = 256  # the only ConvRot group size accepted
W4A8_GROUP_SIZE = 16  # the only asym_w4a8_int8 scale group accepted (comfy/ops.py default)
W4A8_LEVELS = 16
# Layer-config keys ComfyUI's int8_tensorwise reader honours (comfy/ops.py), plus the writer's
# ``orig_dtype`` / ``per_row`` (validated, not read); anything else is refused rather than ignored.
# ``full_precision_matrix_mult`` only selects the matmul path at inference.
_KNOWN_KEYS = {"format", "convrot", "convrot_groupsize", "params", "full_precision_matrix_mult", "orig_dtype", "per_row"}
_W4A8_KEYS = {"format", "group_size", "convrot_groupsize", "params", "full_precision_matrix_mult"}
_ORIG_DTYPES = {"torch.bfloat16", "torch.float16", "torch.float32"}
WRITER_ONLY_KEYS = frozenset({"orig_dtype", "per_row"})  # written by ComfyUI's quantizer, read by no ComfyUI loader
_CHUNK_ELEMENTS = 16 << 20  # float32 working set per dequantization step: 64 MiB


class ComfyQuantRefused(UserError, ValueError):
    """The checkpoint uses a ComfyUI quantization this module does not (or cannot) dequantize."""


@dataclass(frozen=True)
class QuantSpec:
    """One layer's decoded ``comfy_quant`` config."""

    format: str
    convrot: bool
    group_size: int | None  # the ConvRot group size, None without ConvRot
    scale_group: int | None = None  # asym_w4a8_int8: columns per s_rel scale
    per_row: bool | None = None  # int8_tensorwise: the writer's per_row flag, if it gave one

    def describe(self) -> str:
        if self.format == FORMAT_ASYM_W4A8:
            return f"{self.format} g{self.scale_group} convrot g{self.group_size}"
        return f"{self.format} convrot g{self.group_size}" if self.convrot else self.format


def decode_config(blob: bytes, *, layer: str) -> dict:
    """A ``comfy_quant`` blob as the JSON object ComfyUI reads (``json.loads(blob)``, comfy/ops.py)."""
    try:
        conf = json.loads(blob.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise ComfyQuantRefused(f"{layer}: comfy_quant is not a JSON layer config") from None
    if not isinstance(conf, dict):
        raise ComfyQuantRefused(f"{layer}: comfy_quant is not a JSON object")
    return conf


def parse_comfy_quant(blob: bytes, *, layer: str) -> QuantSpec:
    """Decode one ``comfy_quant`` layer config, refusing anything but INT8 tensorwise (ConvRot g256)."""
    return int8_spec(decode_config(blob, layer=layer), layer=layer)


def int8_spec(conf: dict, *, layer: str) -> QuantSpec:
    """The INT8 layer config ``conf``, refusing anything but INT8 tensorwise (optionally ConvRot g256)."""
    fmt = conf.get("format")
    if fmt != FORMAT_INT8_TENSORWISE:
        raise ComfyQuantRefused(
            f"{layer}: ComfyUI quantization format {fmt!r} is not supported; only "
            f"{FORMAT_INT8_TENSORWISE!r} (optionally with ConvRot, group size {CONVROT_GROUP_SIZE}) can be read"
        )
    unknown = sorted(set(conf) - _KNOWN_KEYS)
    params = conf.get("params", {})
    if not isinstance(params, dict):
        raise ComfyQuantRefused(f"{layer}: comfy_quant params is not an object")
    unknown += sorted(f"params.{k}" for k in set(params) - _KNOWN_KEYS)
    if unknown:
        raise ComfyQuantRefused(f"{layer}: comfy_quant has unsupported key(s) {', '.join(unknown)}")
    if "orig_dtype" in conf and conf["orig_dtype"] not in _ORIG_DTYPES:
        raise ComfyQuantRefused(f"{layer}: comfy_quant orig_dtype {conf['orig_dtype']!r} is not one of {sorted(_ORIG_DTYPES)}")
    per_row = conf.get("per_row")
    if per_row is not None and not isinstance(per_row, bool):
        raise ComfyQuantRefused(f"{layer}: comfy_quant per_row must be true or false, not {per_row!r}")
    # comfy/ops.py: layer_conf.get("convrot", params.get("convrot", False)), same for the group size.
    convrot = conf.get("convrot", params.get("convrot", False))
    if not isinstance(convrot, bool):
        raise ComfyQuantRefused(f"{layer}: comfy_quant convrot must be true or false, not {convrot!r}")
    if not convrot:
        return QuantSpec(FORMAT_INT8_TENSORWISE, False, None, per_row=per_row)
    _convrot_group(conf, params, layer)
    return QuantSpec(FORMAT_INT8_TENSORWISE, True, CONVROT_GROUP_SIZE, per_row=per_row)


def _convrot_group(conf: dict, params: dict, layer: str) -> int:
    group = conf.get("convrot_groupsize", params.get("convrot_groupsize", CONVROT_GROUP_SIZE))
    if group != CONVROT_GROUP_SIZE or isinstance(group, bool):
        raise ComfyQuantRefused(
            f"{layer}: ConvRot group size {group!r} is not supported; only {CONVROT_GROUP_SIZE} can be read"
        )
    return CONVROT_GROUP_SIZE


def w4a8_spec(conf: dict, *, layer: str) -> QuantSpec:
    """The ``asym_w4a8_int8`` layer config ``conf`` (scale group 16, ConvRot g256), refusing anything else."""
    if conf.get("format") != FORMAT_ASYM_W4A8:
        raise ComfyQuantRefused(f"{layer}: ComfyUI quantization format {conf.get('format')!r} is not {FORMAT_ASYM_W4A8!r}")
    params = conf.get("params", {})
    if not isinstance(params, dict):
        raise ComfyQuantRefused(f"{layer}: comfy_quant params is not an object")
    unknown = sorted(set(conf) - _W4A8_KEYS) + sorted(f"params.{k}" for k in set(params) - _W4A8_KEYS)
    if unknown:
        raise ComfyQuantRefused(f"{layer}: comfy_quant has unsupported key(s) {', '.join(unknown)}")
    # comfy/ops.py: int(layer_conf.get("group_size", params_conf.get("group_size", 16))).
    group = conf.get("group_size", params.get("group_size", W4A8_GROUP_SIZE))
    if group != W4A8_GROUP_SIZE or isinstance(group, bool):
        raise ComfyQuantRefused(
            f"{layer}: {FORMAT_ASYM_W4A8} group size {group!r} is not supported; only {W4A8_GROUP_SIZE} can be read"
        )
    return QuantSpec(FORMAT_ASYM_W4A8, True, _convrot_group(conf, params, layer), scale_group=W4A8_GROUP_SIZE)


def hadamard(size: int, *, device: torch.device | str | None = None, dtype: torch.dtype | None = None) -> torch.Tensor:
    """comfy-kitchen's ConvRot matrix: the regular Hadamard ``H4^(kron log4 size) / sqrt(size)``."""
    import torch

    exponent = round(math.log(size, 4)) if size >= 4 else 0
    if size < 4 or 4**exponent != size:
        raise ValueError(f"a regular Hadamard size must be a power of 4, got {size}")
    h4 = torch.tensor([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]], dtype=torch.float32, device=device)
    h = h4
    for _ in range(exponent - 1):
        h = torch.kron(h, h4)
    h = h / math.sqrt(size)
    return h if dtype is None else h.to(dtype)


def dequantize(
    weight: torch.Tensor, scale: torch.Tensor, spec: QuantSpec, dtype: torch.dtype, *, chunk_elements: int = _CHUNK_ELEMENTS
) -> torch.Tensor:
    """The real weight ``[out, in]`` of one quantized layer, as ``dtype``, on ``weight``'s device.

    Float32 math as in comfy-kitchen: ``q * s``, then for ConvRot ``@ H^T`` per input group. Rows
    are independent, so the work runs in row chunks of about ``chunk_elements`` values to bound
    the float32 temporaries; the result is allocated once in ``dtype``.
    """
    import torch

    if weight.dtype != torch.int8 or weight.dim() != 2:
        raise ValueError(f"expected an int8 [out, in] weight, got {weight.dtype} {list(weight.shape)}")
    out_features, in_features = weight.shape
    if scale.numel() == 1:
        row_scale = None
        flat_scale = scale.reshape(()).to(device=weight.device, dtype=torch.float32)
    elif tuple(scale.shape) in ((out_features, 1), (out_features,)):
        row_scale = scale.reshape(out_features, 1).to(device=weight.device, dtype=torch.float32)
        flat_scale = None
    else:
        raise ValueError(f"scale {list(scale.shape)} does not fit a weight {list(weight.shape)}")
    group = spec.group_size if spec.convrot else None
    if group is not None and in_features % group:
        raise ValueError(f"{in_features} input features are not a multiple of the ConvRot group size {group}")
    h_t = hadamard(group, device=weight.device).T if group is not None else None
    result = torch.empty((out_features, in_features), dtype=dtype, device=weight.device)
    rows = max(1, chunk_elements // max(1, in_features))
    for start in range(0, out_features, rows):
        stop = min(out_features, start + rows)
        block = weight[start:stop].to(torch.float32)
        block.mul_(row_scale[start:stop] if row_scale is not None else flat_scale)
        if h_t is not None:
            block = torch.matmul(block.view(stop - start, in_features // group, group), h_t).view(stop - start, in_features)
        result[start:stop].copy_(block)
    return result


def dequantize_w4a8(
    weight: torch.Tensor,
    s_rel: torch.Tensor,
    s_channel: torch.Tensor,
    codebook: torch.Tensor | None,
    spec: QuantSpec,
    dtype: torch.dtype,
    *,
    chunk_elements: int = _CHUNK_ELEMENTS,
) -> torch.Tensor:
    """The real weight ``[N, K]`` of one ``asym_w4a8_int8`` layer, as ``dtype``, on ``weight``'s device.

    comfy-kitchen's ``dequantize_w4a8_int8_weight`` at 4 bits without ``correction``: unpack the
    nibbles, look the codes up in ``codebook`` (uniform ``code - 8`` without one), multiply by
    ``s_rel`` per group of ``spec.scale_group`` columns, round to the INT8 grid, multiply by
    ``s_channel`` per row, un-rotate per ConvRot group. Float32 math in row chunks.
    """
    import torch

    if spec.format != FORMAT_ASYM_W4A8 or spec.scale_group is None or spec.group_size is None:
        raise ValueError(f"not an {FORMAT_ASYM_W4A8} spec: {spec}")
    if weight.dtype != torch.int8 or weight.dim() != 2:
        raise ValueError(f"expected packed int8 [N, K/2] codes, got {weight.dtype} {list(weight.shape)}")
    n, cols = weight.shape
    k = cols * 2
    group, rot = spec.scale_group, spec.group_size
    if tuple(s_rel.shape) != (n, k // group) or k % group or k % rot:
        raise ValueError(f"s_rel {list(s_rel.shape)} does not fit {n} rows of {k} columns in groups of {group} (ConvRot {rot})")
    if tuple(s_channel.shape) != (n,):
        raise ValueError(f"s_channel {list(s_channel.shape)} does not fit {n} rows")
    if codebook is not None and tuple(codebook.shape) != (W4A8_LEVELS,):
        raise ValueError(f"a 4-bit codebook has {W4A8_LEVELS} levels, not {list(codebook.shape)}")
    device = weight.device
    levels = (
        codebook.to(device=device, dtype=torch.float32)
        if codebook is not None
        else torch.arange(W4A8_LEVELS, device=device, dtype=torch.float32) - W4A8_LEVELS // 2
    )
    shifts = torch.tensor([0, 4], device=device, dtype=torch.int32)
    h_t = hadamard(rot, device=device).T
    result = torch.empty((n, k), dtype=dtype, device=device)
    rows = max(1, chunk_elements // max(1, k))
    for start in range(0, n, rows):
        stop = min(n, start + rows)
        r = stop - start
        packed = weight[start:stop].view(torch.uint8).to(torch.int32)
        codes = (packed.unsqueeze(-1) >> shifts).bitwise_and_(15).reshape(r, k)
        block = levels[codes].view(r, k // group, group)
        block.mul_(s_rel[start:stop].to(device=device, dtype=torch.float32).unsqueeze(-1))
        block = block.view(r, k).round_().clamp_(-127, 127)
        block.mul_(s_channel[start:stop].to(device=device, dtype=torch.float32).view(r, 1))
        block = torch.matmul(block.view(r, k // rot, rot), h_t).view(r, k)
        result[start:stop].copy_(block)
    return result
