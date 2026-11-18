"""ComfyUI INT8 checkpoints (``int8_tensorwise``, optionally ConvRot): detection and dequantization.

A ComfyUI INT8 checkpoint keeps the tensor names of the original model, but each quantized
Linear ``X`` stores

* ``X.weight``       I8  ``[out, in]``    the integer codes,
* ``X.weight_scale`` F32 ``[out, 1]``     one scale per output row (or a scalar),
* ``X.comfy_quant``  U8  ``[n]``          a UTF-8 JSON layer config, e.g.
  ``{"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256}``.

Everything else (norms, biases, embeddings, unquantized projections) is stored as usual.

The definition below is ComfyUI's own reader, not a reconstruction:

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

Without ConvRot, ``int8_tensorwise`` is ``dequantize_int8_simple`` alone (the same reader).

File detection lives in :mod:`.weight_formats`; :func:`dequantize` needs torch (imported lazily) and
works on any device (torch ops only).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # torch is imported lazily: detection runs in processes without torch
    import torch

FORMAT_INT8_TENSORWISE = "int8_tensorwise"
CONVROT_GROUP_SIZE = 256  # the only ConvRot group size accepted
# Layer-config keys ComfyUI's int8_tensorwise reader honours (comfy/ops.py); anything else is refused
# rather than ignored. ``full_precision_matrix_mult`` only selects the matmul path at inference.
_KNOWN_KEYS = {"format", "convrot", "convrot_groupsize", "params", "full_precision_matrix_mult"}
_CHUNK_ELEMENTS = 16 << 20  # float32 working set per dequantization step: 64 MiB


class ComfyQuantRefused(ValueError):
    """The checkpoint uses a ComfyUI quantization this module does not (or cannot) dequantize."""


@dataclass(frozen=True)
class QuantSpec:
    """One layer's decoded ``comfy_quant`` config."""

    format: str
    convrot: bool
    group_size: int | None  # the ConvRot group size, None without ConvRot

    def describe(self) -> str:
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
    # comfy/ops.py: layer_conf.get("convrot", params.get("convrot", False)), same for the group size.
    convrot = conf.get("convrot", params.get("convrot", False))
    if not isinstance(convrot, bool):
        raise ComfyQuantRefused(f"{layer}: comfy_quant convrot must be true or false, not {convrot!r}")
    if not convrot:
        return QuantSpec(FORMAT_INT8_TENSORWISE, False, None)
    group = conf.get("convrot_groupsize", params.get("convrot_groupsize", CONVROT_GROUP_SIZE))
    if group != CONVROT_GROUP_SIZE or isinstance(group, bool):
        raise ComfyQuantRefused(
            f"{layer}: ConvRot group size {group!r} is not supported; only {CONVROT_GROUP_SIZE} can be read"
        )
    return QuantSpec(FORMAT_INT8_TENSORWISE, True, CONVROT_GROUP_SIZE)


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
