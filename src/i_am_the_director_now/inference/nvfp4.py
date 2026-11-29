"""NVFP4 transformers kept 4-bit (S14): dequantize at use, and LoRAs applied at run time instead of fused.

The Owner (2026-11-28): "We don't want to convert anything, but supporting nvfp4 seems wise if we want efficient memory
usage to be an option." and "I'm ok with sacrificing speed for smaller memory footprint." So an NVFP4 transformer
(``models.weight_formats``: Lightricks' official file or a ComfyUI ``nvfp4`` one) is read as stored and never written
anywhere else:

* **Kept 4-bit.** The decode stage (``inference.weight_decode``, first in the transformer builder's chain) passes each
  NVFP4 layer ``X`` on as ``X.packed_weight`` (U8 ``[N, K/2]``, as stored), ``X.block_scale`` (F8_E4M3 ``[N, K/16]``:
  the stored cuBLAS 128x4 tiles laid out row by row, the padding dropped; the bytes are the stored ones) and
  ``X.tensor_scale`` (the F32 per-tensor scale), names no recipe stage touches. The recipe's fp8-cast policy applies
  unchanged to everything else (the BF16 layers of the file are downcast to FP8 as today), and the RAM fill keeps the
  packed layers in pinned host RAM and streams them to the GPU block by block as it does every block.
* **Dequantized at use.** :class:`Nvfp4Linear` replaces those Linears in the shell (a ``ModuleOps`` appended to the
  recipe's policy, after its fp8 upcast op, so the layer's bias keeps exactly the dtype the recipe gives it); its
  forward expands the weight (:func:`dequantize`, float32 math ``e2m1 * (tensor_scale * block_scale)``, the order of
  ltx-kernels' reference ``dequantize_nvfp4``), multiplies with the existing matmul and drops it: an expanded weight
  lives only while its layer runs. No FP4 matmul: torch's FP4 ``scaled_mm`` multiplies two FP4 operands, so it would
  also round every activation to 4 bits (our own activation quantizer and a second loss); the activations stay BF16.
* **LoRAs at run time.** Upstream's NVFP4 fuse rule re-quantizes ``W + delta`` to 4 bits, which loses most LoRA
  deltas. On an NVFP4 transformer nothing is fused: the pipeline gets no LoRAs, and every LoRA of the bundle (plain,
  an actor's, the MSR reference adapter's) is applied at run time: :func:`load_runtime_factors` reads each file's factor
  pairs as upstream's key stage does (``lora_fuse.key_stage``: ``diffusion_model.`` dropped, ``lora_down``/``lora_up``
  -> ``lora_A``/``lora_B``, ``alpha / rank`` folded into B) with the strength folded into B, concatenates the pairs of
  one Linear along the rank (``B_1 A_1 + B_2 A_2 = [B_1 B_2] [A_1; A_2]``), keeps them in pinned host RAM, and a
  forward hook on each targeted Linear adds ``(x A^T) B^T`` to its output (``W x + B A x``, the fused value without
  rounding it into the weight). A LoRA target the transformer does not have is skipped, as upstream's binder skips it.

The FP8 path never reaches this module: a bundle without an NVFP4 transformer loads exactly as before.
"""

from __future__ import annotations

import dataclasses
import hashlib
import logging
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from ltx_core.loader.module_ops import ModuleOps
from ltx_core.quantization.policy import QuantizationPolicy

from i_am_the_director_now.models.lora import ALPHA, FACTOR_A, FACTOR_B, FACTOR_SUFFIXES, KEY_RENAMES
from i_am_the_director_now.models.weight_formats import NVFP4_BLOCK

log = logging.getLogger("i_am_the_director_now.gpu_worker.nvfp4")

PACKED, BLOCK_SCALE, TENSOR_SCALE = ".packed_weight", ".block_scale", ".tensor_scale"
KEPT_OP = "iatdn-nvfp4-kept:v1"
LORA_OP = "iatdn-runtime-lora:v1"
E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
_CHUNK_ELEMENTS = 16 << 20  # float32 working set per dequantization step: 64 MiB
_LUTS: dict[torch.device, torch.Tensor] = {}


# --- the layout ----------------------------------------------------------------------------------


def _pair_lut(device: torch.device) -> torch.Tensor:
    """Byte -> its two E2M1 values, element ``2j`` (the HIGH nibble) first: ``[256, 2]`` float32."""
    lut = _LUTS.get(device)
    if lut is None:
        values = torch.tensor(E2M1_VALUES, dtype=torch.float32)
        byte = torch.arange(256)
        lut = torch.stack([values[byte >> 4], values[byte & 15]], dim=-1).to(device)
        _LUTS[device] = lut
    return lut


def unswizzle(scale: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    """The stored ``[roundup(rows, 128), roundup(cols, 4)]`` cuBLAS 128x4-tiled block scales as ``[rows, cols]``.

    Tiled byte offset of (row, col) (ltx-kernels docs/NVFP4.md): ``tile*512 + (row%32)*16 + ((row%128)//32)*4 + col%4``
    with ``tile = (row//128) * (padded_cols/4) + col//4``. A byte copy (the values are not touched)."""
    padded_rows, padded_cols = (rows + 127) // 128 * 128, (cols + 3) // 4 * 4
    if tuple(scale.shape) != (padded_rows, padded_cols):
        raise ValueError(f"block scales {list(scale.shape)} are not the tiles of {rows} rows x {cols} blocks")
    raw = scale.view(torch.uint8) if scale.dtype != torch.uint8 else scale
    tiles = raw.reshape(padded_rows // 128, padded_cols // 4, 32, 4, 4)  # [row tile, col tile, row%32, row%128//32, col%4]
    plain = tiles.permute(0, 3, 2, 1, 4).reshape(padded_rows, padded_cols)[:rows, :cols].contiguous()
    return plain.view(scale.dtype) if scale.dtype != torch.uint8 else plain


def dequantize(packed: torch.Tensor, block_scale: torch.Tensor, tensor_scale: torch.Tensor, dtype: torch.dtype, *,
               chunk_elements: int = _CHUNK_ELEMENTS) -> torch.Tensor:  # fmt: skip
    """The real ``[N, K]`` weight of one NVFP4 layer, as ``dtype``, on ``packed``'s device.

    ``packed``: U8 ``[N, K/2]`` (element ``2j`` in the high nibble); ``block_scale``: E4M3 ``[N, K/16]`` (laid out row by
    row, :func:`unswizzle`); ``tensor_scale``: one F32. Float32 ``e2m1 * (tensor_scale * block)``, rounded once to
    ``dtype``; rows in chunks of about ``chunk_elements`` values to bound the temporaries."""
    if packed.dtype != torch.uint8 or packed.dim() != 2:
        raise ValueError(f"expected packed U8 [N, K/2] NVFP4 codes, got {packed.dtype} {list(packed.shape)}")
    n, half = packed.shape
    k = half * 2
    if k % NVFP4_BLOCK or tuple(block_scale.shape) != (n, k // NVFP4_BLOCK):
        raise ValueError(f"block scales {list(block_scale.shape)} do not fit {n} rows of {k} values")
    device = packed.device
    lut = _pair_lut(device)
    total = tensor_scale.to(device=device, dtype=torch.float32).reshape(())
    result = torch.empty((n, k), dtype=dtype, device=device)
    rows = max(1, chunk_elements // max(1, k))
    for start in range(0, n, rows):
        stop = min(n, start + rows)
        r = stop - start
        values = F.embedding(packed[start:stop].to(torch.int32), lut).view(r, k // NVFP4_BLOCK, NVFP4_BLOCK)
        scale = block_scale[start:stop].to(device=device, dtype=torch.float32).mul_(total)
        values.mul_(scale.unsqueeze(-1))
        result[start:stop].copy_(values.view(r, k))
    return result


# --- the kept layers -----------------------------------------------------------------------------


def kept_tensors(stem: str, packed: torch.Tensor, scale: torch.Tensor, scale_2: torch.Tensor) -> dict[str, torch.Tensor]:
    """What the decode stage passes on for the stored NVFP4 layer ``stem`` (see the module)."""
    n, half = packed.shape
    return {stem + PACKED: packed, stem + BLOCK_SCALE: unswizzle(scale, n, half * 2 // NVFP4_BLOCK),
            stem + TENSOR_SCALE: scale_2.to(torch.float32).reshape(())}  # fmt: skip


def kept_meta(stem: str, rows: int, k: int) -> dict[str, torch.Tensor]:
    """:func:`kept_tensors` as meta tensors (the stage's projection)."""
    return {stem + PACKED: torch.empty((rows, k // 2), dtype=torch.uint8, device="meta"),
            stem + BLOCK_SCALE: torch.empty((rows, k // NVFP4_BLOCK), dtype=torch.float8_e4m3fn, device="meta"),
            stem + TENSOR_SCALE: torch.empty((), dtype=torch.float32, device="meta")}  # fmt: skip


class Nvfp4Linear(nn.Module):
    """A Linear whose weight stays NVFP4 (``packed_weight`` / ``block_scale`` / ``tensor_scale``) and is expanded per
    forward. Not an ``nn.Linear``: no recipe op retypes it. The bias is the replaced Linear's own parameter."""

    def __init__(self, in_features: int, out_features: int, bias: nn.Parameter | None,
                 device: torch.device | str | None = None) -> None:  # fmt: skip
        super().__init__()
        if in_features % NVFP4_BLOCK:
            raise ValueError(f"an NVFP4 Linear needs input features in blocks of {NVFP4_BLOCK}, not {in_features}")
        self.in_features, self.out_features = in_features, out_features
        self.packed_weight = nn.Parameter(torch.empty(out_features, in_features // 2, dtype=torch.uint8, device=device),
                                          requires_grad=False)  # fmt: skip
        self.block_scale = nn.Parameter(torch.empty(out_features, in_features // NVFP4_BLOCK, dtype=torch.float8_e4m3fn,
                                                    device=device), requires_grad=False)  # fmt: skip
        self.tensor_scale = nn.Parameter(torch.empty((), dtype=torch.float32, device=device), requires_grad=False)
        if bias is None:
            self.register_parameter("bias", None)
        else:
            self.bias = bias

    def weight(self, dtype: torch.dtype) -> torch.Tensor:
        return dequantize(self.packed_weight, self.block_scale, self.tensor_scale, dtype)

    def forward(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        weight = self.weight(input.dtype)
        bias = None if self.bias is None else self.bias.to(input.dtype)
        out = F.linear(input, weight, bias)
        del weight
        return out


def model_layer_names(stored: Iterable[str], key_ops: Any) -> tuple[str, ...]:
    """The model module names of the stored NVFP4 layers (``stem``s), through the transformer's key stage."""
    names = []
    for stem in stored:
        key = key_ops.apply_to_key(stem + ".weight")
        if key is None or not key.endswith(".weight"):
            raise ValueError(f"the transformer's key stage drops the NVFP4 layer {stem}")
        names.append(key.removesuffix(".weight"))
    return tuple(sorted(names))


def _digest(items: Iterable[str]) -> str:
    return hashlib.sha256("\0".join(items).encode("utf-8")).hexdigest()[:12]


def kept_layers_op(layers: Sequence[str]) -> ModuleOps:
    """Replace the transformer's Linears named ``layers`` with :class:`Nvfp4Linear` shells (same bias parameter)."""
    wanted = tuple(sorted(layers))

    def swap(model: nn.Module) -> nn.Module:
        for name in wanted:
            parent_name, _, attribute = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            old = getattr(parent, attribute)
            if not isinstance(old, nn.Linear):
                raise TypeError(f"NVFP4 layer {name} is a {type(old).__name__}, not a Linear")
            setattr(parent, attribute, Nvfp4Linear(old.in_features, old.out_features, old.bias, old.weight.device))
        return model

    return ModuleOps(f"{KEPT_OP}:{_digest(wanted)}", matcher=lambda model: hasattr(model, "transformer_blocks"),
                     mutator=swap)  # fmt: skip


# --- LoRAs at run time ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RuntimeFactors:
    """One Linear's LoRA pairs together: ``a`` ``[rank, K]`` and ``b`` ``[N, rank]`` (strengths and alpha in ``b``)."""

    a: torch.Tensor
    b: torch.Tensor


def _renamed(key: str) -> str:
    for old, new in KEY_RENAMES:
        key = key.replace(old, new)
    return key


def lora_pairs(path: Path, strength: float, dtype: torch.dtype = torch.float32) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """One LoRA file's pairs by model Linear name: ``(A, B * strength * alpha / rank)``, the scale applied in float32
    one pair at a time, kept in ``dtype`` (CPU): a rank-768 file is never held in float32 as a whole."""
    from i_am_the_director_now.inference.ltx_adapter import PositionalSafeOpen

    with PositionalSafeOpen(path) as handle:
        keys = {_renamed(k): k for k in handle.keys() if k.endswith(FACTOR_SUFFIXES)}
        out = {}
        for key, raw in keys.items():
            if not key.endswith(FACTOR_A):
                continue
            stem = key.removesuffix(FACTOR_A)
            raw_b = keys.get(stem + FACTOR_B)
            if raw_b is None:
                raise ValueError(f"{path.name}: {raw} has no {FACTOR_B} pair")
            a = handle.get_tensor(raw).to(torch.float32)
            b = handle.get_tensor(raw_b).to(torch.float32)
            raw_alpha = keys.get(stem + ALPHA)
            scale = float(strength)
            if raw_alpha is not None:
                scale *= float(handle.get_tensor(raw_alpha).to(torch.float32).reshape(-1)[0]) / b.shape[1]
            out[stem] = (a.to(dtype), (b * scale).to(dtype))
        missing_a = sorted(k for k in keys if k.endswith(FACTOR_B) and k.removesuffix(FACTOR_B) not in out)
        if missing_a:
            raise ValueError(f"{path.name}: {keys[missing_a[0]]} has no {FACTOR_A} pair")
    return out


def load_runtime_factors(loras: Sequence[Any], *, dtype: torch.dtype = torch.bfloat16,
                         pin: bool = True) -> dict[str, RuntimeFactors]:  # fmt: skip
    """The bundle's active LoRAs (``.path``, ``.strength``; strength 0 is left out) as one factor pair per Linear,
    the pairs of several LoRAs on one Linear concatenated along the rank, in ``dtype`` (pinned host RAM: ``pin``)."""
    per: dict[str, list[tuple[torch.Tensor, torch.Tensor]]] = {}
    for lora in loras:
        if not lora.strength:
            continue
        for name, pair in lora_pairs(Path(lora.path), lora.strength, dtype).items():
            per.setdefault(name, []).append(pair)
    out = {}
    for name in list(per):
        pairs = per.pop(name)  # each Linear's pieces go as soon as its pinned pair is made
        a = torch.cat([p[0] for p in pairs], dim=0).to(dtype)
        b = torch.cat([p[1] for p in pairs], dim=1).to(dtype)
        if pin:
            a, b = a.pin_memory(), b.pin_memory()
        out[name] = RuntimeFactors(a, b)
    return out


def factor_bytes(factors: Mapping[str, RuntimeFactors]) -> int:
    return sum(f.a.numel() * f.a.element_size() + f.b.numel() * f.b.element_size() for f in factors.values())


class RuntimeLora:
    """A forward hook adding ``(x A^T) B^T`` to a Linear's output (the factors move to the input's device per call)."""

    def __init__(self, factors: RuntimeFactors) -> None:
        self.factors = factors

    def delta(self, x: torch.Tensor) -> torch.Tensor:
        a = self.factors.a.to(device=x.device, dtype=x.dtype, non_blocking=True)
        b = self.factors.b.to(device=x.device, dtype=x.dtype, non_blocking=True)
        return F.linear(F.linear(x, a), b)

    def __call__(self, _module: nn.Module, args: tuple[Any, ...], output: torch.Tensor) -> torch.Tensor:
        return output + self.delta(args[0])


def runtime_lora_op(factors: Mapping[str, RuntimeFactors], identity: Sequence[str]) -> ModuleOps:
    """Hook :class:`RuntimeLora` on every Linear of the transformer a factor pair targets (``identity``: what names the
    LoRA set: ids, hashes, strengths). A target the model does not have is skipped (upstream's binder skips it too)."""
    items = dict(sorted(factors.items()))

    def attach(model: nn.Module) -> nn.Module:
        modules = dict(model.named_modules())
        attached = skipped = 0
        for name, pair in items.items():
            module = modules.get(name)
            if module is None:
                skipped += 1
                continue
            if not isinstance(module, (nn.Linear, Nvfp4Linear)):
                raise TypeError(f"a LoRA targets {name}, a {type(module).__name__}; run-time LoRAs apply to Linears only")
            if pair.a.shape[1] != module.in_features or pair.b.shape[0] != module.out_features:
                raise ValueError(f"LoRA factors {list(pair.b.shape)} x {list(pair.a.shape)} do not fit {name} "
                                 f"[{module.out_features}, {module.in_features}]")  # fmt: skip
            if any(isinstance(hook, RuntimeLora) for hook in module._forward_hooks.values()):
                continue  # a shell is mutated once; never stack a second delta on a module
            module.register_forward_hook(RuntimeLora(pair))
            attached += 1
        log.info("run-time LoRAs: %d Linears hooked, %d targets not in the transformer", attached, skipped)
        return model

    return ModuleOps(f"{LORA_OP}:{_digest(identity)}", matcher=lambda model: hasattr(model, "transformer_blocks"),
                     mutator=attach)  # fmt: skip


def policy(base: QuantizationPolicy, layers: Sequence[str], factors: Mapping[str, RuntimeFactors] | None = None,
           identity: Sequence[str] = ()) -> QuantizationPolicy:  # fmt: skip
    """``base`` (the recipe's policy) with the kept layers swapped in after its own ops, then the run-time LoRAs."""
    ops = [kept_layers_op(layers)]
    if factors:
        ops.append(runtime_lora_op(factors, identity))
    return dataclasses.replace(base, module_ops=(*base.module_ops, *ops))
