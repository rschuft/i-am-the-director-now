"""Decode GGUF tensor blocks to FP32 values, chunk by chunk, in the GPU worker's process (torch).

The block layouts and the formulas are in :mod:`..models.gguf_blocks`; this module computes them with torch, in the
reference's order of float operations (the ``gguf`` package 0.19.0 ``quants.py`` ``dequantize_blocks``), so each value
is bit-identical to the reference's in FP32. Integer parts are exact in int32; every scale is an f16 widened to FP32;
each product and sum is one FP32 operation, as in the reference (never a fused multiply-add).

:func:`decode_tensor` reads one tensor's data in chunks of whole blocks (``gguf_blocks.chunks``) into the finished
tensor, so no more than one chunk of the file is held at a time. It reads the tensor infos and the data's start only;
key/value metadata never builds or chooses anything. :func:`decode_bytes` decodes, chunk by chunk too, a tensor's bytes
that the pinned ltx-core loader has already read: a GGUF video transformer's decode stage (``inference.weight_decode``,
``models.gguf_checkpoint``). :func:`decode_pieces` reads one tensor made of tensors or row runs of the file, onto any
device: a GGUF image transformer's load (``imagegen.driver``, ``imagegen.gguf_transformer``).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import BinaryIO

import torch

from i_am_the_director_now.models.formats import GGML_TYPES, FormatError, GgufHeader, GgufTensor
from i_am_the_director_now.models.gguf_blocks import DEFAULT_CHUNK_ELEMENTS, check_decodable, chunks, decoded_shape


def _f16(blocks: torch.Tensor, at: int) -> torch.Tensor:
    """The little-endian half at byte ``at`` of each block, as FP32 ``[n, 1]``."""
    return blocks[:, at : at + 2].contiguous().view(torch.float16).to(torch.float32)


def _u32(blocks: torch.Tensor, at: int) -> torch.Tensor:
    """The little-endian u32 at byte ``at`` of each block, ``[n, 1]`` (int64)."""
    b = blocks[:, at : at + 4].to(torch.int64)
    return (b[:, 0:1] | (b[:, 1:2] << 8) | (b[:, 2:3] << 16) | (b[:, 3:4] << 24))


def _shifted(data: torch.Tensor, run: int, shifts: tuple[int, ...]) -> torch.Tensor:
    """``data`` ``[n, k * run]`` (int32) -> ``[n, k * len(shifts) * run]``: each run of ``run`` bytes once per shift,
    shifted right by it (the reference's ``reshape(n, -1, 1, run) >> shifts``)."""
    n = data.shape[0]
    by = torch.tensor(shifts, dtype=torch.int32, device=data.device).reshape(1, 1, len(shifts), 1)
    return (data.reshape(n, -1, 1, run) >> by).reshape(n, -1)


def _nibbles(data: torch.Tensor, run: int) -> torch.Tensor:
    """Each run of ``run`` bytes as its low nibbles, then its high nibbles."""
    return _shifted(data, run, (0, 4)) & 0x0F


def _bits(qh: torch.Tensor, count: int) -> torch.Tensor:
    """``[n, 1]`` -> ``[n, count]``: bit ``j`` of each value."""
    return (qh >> torch.arange(count, dtype=qh.dtype, device=qh.device).reshape(1, count)) & 1


def _q8_0(b: torch.Tensor) -> torch.Tensor:
    x = b[:, 2:34].view(torch.int8).to(torch.float32)
    return x * _f16(b, 0)


def _q4_0(b: torch.Tensor) -> torch.Tensor:
    q = _nibbles(b[:, 2:18].to(torch.int32), 16) - 8
    return _f16(b, 0) * q.to(torch.float32)


def _q4_1(b: torch.Tensor) -> torch.Tensor:
    q = _nibbles(b[:, 4:20].to(torch.int32), 16).to(torch.float32)
    return (_f16(b, 0) * q) + _f16(b, 2)


def _q5(b: torch.Tensor, at: int) -> torch.Tensor:
    """The 5-bit codes of a Q5_0 / Q5_1 block whose ``qh`` starts at byte ``at``."""
    high = _bits(_u32(b, at), 32).to(torch.int32)
    return _nibbles(b[:, at + 4 : at + 20].to(torch.int32), 16) | (high << 4)


def _q5_0(b: torch.Tensor) -> torch.Tensor:
    return _f16(b, 0) * (_q5(b, 2) - 16).to(torch.float32)


def _q5_1(b: torch.Tensor) -> torch.Tensor:
    return (_f16(b, 0) * _q5(b, 4).to(torch.float32)) + _f16(b, 2)


def _q2_k(b: torch.Tensor) -> torch.Tensor:
    n = b.shape[0]
    scales = b[:, 0:16].to(torch.int32)
    dl = (_f16(b, 80) * (scales & 0x0F).to(torch.float32)).reshape(n, 16, 1)
    ml = (_f16(b, 82) * (scales >> 4).to(torch.float32)).reshape(n, 16, 1)
    q = (_shifted(b[:, 16:80].to(torch.int32), 32, (0, 2, 4, 6)) & 3).reshape(n, 16, 16).to(torch.float32)
    return (dl * q - ml).reshape(n, 256)


def _q3_k(b: torch.Tensor) -> torch.Tensor:
    n = b.shape[0]
    raw = b[:, 96:108].to(torch.int32)
    low = _shifted(raw[:, 0:8], 8, (0, 4))  # scale j's low four bits: byte j % 8, nibble j // 8
    high = _shifted(raw[:, 8:12], 4, (0, 2, 4, 6))  # its high two bits: byte 8 + j % 4, pair j // 4
    sc = ((low & 0x0F) | ((high & 3) << 4)) - 32
    dl = (_f16(b, 108) * sc.to(torch.float32)).reshape(n, 16, 1)
    ql = (_shifted(b[:, 32:96].to(torch.int32), 32, (0, 2, 4, 6)) & 3).reshape(n, 16, 16)
    hbit = (_shifted(b[:, 0:32].to(torch.int32), 32, tuple(range(8))) & 1).reshape(n, 16, 16)
    q = (ql - ((hbit ^ 1) << 2)).to(torch.float32)
    return (dl * q).reshape(n, 256)


def _scale_min_k4(b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The 8 6-bit scales and 8 6-bit mins of a Q4_K / Q5_K block (bytes 4..15), ``[n, 8]`` each."""
    s = b[:, 4:16].to(torch.int32)
    d, m, md = s[:, 0:4], s[:, 4:8], s[:, 8:12]
    sc = torch.cat((d & 0x3F, (md & 0x0F) | ((d >> 2) & 0x30)), dim=1)
    mn = torch.cat((m & 0x3F, (md >> 4) | ((m >> 2) & 0x30)), dim=1)
    return sc, mn


def _k4_k5(b: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    n = b.shape[0]
    sc, mn = _scale_min_k4(b)
    d = (_f16(b, 0) * sc.to(torch.float32)).reshape(n, 8, 1)
    dm = (_f16(b, 2) * mn.to(torch.float32)).reshape(n, 8, 1)
    return (d * q.reshape(n, 8, 32).to(torch.float32) - dm).reshape(n, 256)


def _q4_k(b: torch.Tensor) -> torch.Tensor:
    return _k4_k5(b, _nibbles(b[:, 16:144].to(torch.int32), 32))


def _q5_k(b: torch.Tensor) -> torch.Tensor:
    high = _shifted(b[:, 16:48].to(torch.int32), 32, tuple(range(8))) & 1
    return _k4_k5(b, _nibbles(b[:, 48:176].to(torch.int32), 32) | (high << 4))


def _q6_k(b: torch.Tensor) -> torch.Tensor:
    n = b.shape[0]
    d = (_f16(b, 208) * b[:, 192:208].view(torch.int8).to(torch.float32)).reshape(n, 16, 1)
    low = _nibbles(b[:, 0:128].to(torch.int32), 64)
    high = _shifted(b[:, 128:192].to(torch.int32), 32, (0, 2, 4, 6)) & 3
    q = ((low | (high << 4)) - 32).reshape(n, 16, 16).to(torch.float32)
    return (d * q).reshape(n, 256)


def _f32(raw: torch.Tensor) -> torch.Tensor:
    return raw.view(torch.float32).clone()


def _f16_values(raw: torch.Tensor) -> torch.Tensor:
    return raw.view(torch.float16).to(torch.float32)


def _bf16(raw: torch.Tensor) -> torch.Tensor:
    return (raw.view(torch.int16).to(torch.int32) << 16).view(torch.float32)


# Block type -> (bytes per block, decoder of [n, bytes] uint8 blocks to [n, values] FP32). The unblocked float types
# take the flat bytes.
_FLOATS: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {"F32": _f32, "F16": _f16_values, "BF16": _bf16}
_BLOCKS: dict[str, tuple[int, Callable[[torch.Tensor], torch.Tensor]]] = {
    "Q8_0": (34, _q8_0), "Q4_0": (18, _q4_0), "Q4_1": (20, _q4_1), "Q5_0": (22, _q5_0), "Q5_1": (24, _q5_1),
    "Q2_K": (84, _q2_k), "Q3_K": (110, _q3_k), "Q4_K": (144, _q4_k), "Q5_K": (176, _q5_k), "Q6_K": (210, _q6_k),
}  # fmt: skip


def dequantize(type_name: str, raw: torch.Tensor) -> torch.Tensor:
    """Whole blocks of ``type_name`` (flat uint8 bytes, on any device) -> their values, flat FP32."""
    if raw.dtype != torch.uint8 or raw.dim() != 1:
        raise ValueError(f"expected flat uint8 bytes, not {raw.dtype} {list(raw.shape)}")
    if type_name in _FLOATS:
        return _FLOATS[type_name](raw)
    size, decode = _BLOCKS[type_name]
    if raw.numel() % size:
        raise ValueError(f"{raw.numel()} bytes are not whole {type_name} blocks of {size}")
    return decode(raw.reshape(-1, size)).reshape(-1)


def decode_bytes(
    type_name: str,
    raw: torch.Tensor,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    *,
    max_elements: int = DEFAULT_CHUNK_ELEMENTS,
) -> torch.Tensor:
    """One tensor's bytes as the loader read them (flat uint8, ``type_name`` blocks) -> the decoded tensor of ``shape``
    (outermost first) and ``dtype``, on the bytes' device, decoded in chunks of whole blocks (each chunk in FP32, then
    stored as ``dtype``): no more than one chunk's FP32 values are held beside the result."""
    number = next(n for n, (name, _, _) in GGML_TYPES.items() if name == type_name)
    tensor = GgufTensor("", tuple(reversed(shape)), number, 0)
    if raw.dtype != torch.uint8 or raw.dim() != 1 or raw.numel() != tensor.nbytes:
        raise ValueError(f"{type_name} {list(shape)} takes {tensor.nbytes} bytes, not {raw.dtype} {list(raw.shape)}")
    out = torch.empty(math.prod(shape), dtype=dtype, device=raw.device)
    for chunk in chunks(tensor, max_elements):
        values = dequantize(type_name, raw[chunk.byte_start : chunk.byte_start + chunk.byte_count])
        out[chunk.element_start : chunk.element_start + chunk.element_count] = values
    return out.reshape(shape)


def decode_tensor(
    handle: BinaryIO,
    header: GgufHeader,
    tensor: GgufTensor,
    *,
    dtype: torch.dtype = torch.float32,
    max_elements: int = DEFAULT_CHUNK_ELEMENTS,
) -> torch.Tensor:
    """One tensor of the GGUF file open as ``handle`` (read with ``header``), decoded in chunks of whole blocks.

    Each chunk is decoded in FP32 and then stored as ``dtype`` (a cast of the finished values). Raises
    ``UnsupportedFormat`` for a block type the app does not decode, before reading any data.
    """
    return decode_pieces(handle, header, (tensor,), decoded_shape(tensor), dtype=dtype, max_elements=max_elements)


def decode_pieces(
    handle: BinaryIO,
    header: GgufHeader,
    pieces: tuple[GgufTensor, ...],
    shape: tuple[int, ...],
    *,
    dtype: torch.dtype,
    device: torch.device | str = "cpu",
    max_elements: int = DEFAULT_CHUNK_ELEMENTS,
) -> torch.Tensor:
    """One tensor of ``shape`` (outermost first) and ``dtype`` on ``device``, made of ``pieces`` one after the other
    along its outermost dim: tensors of the GGUF file open as ``handle``, or runs of their rows
    (``gguf_blocks.row_slice``; a GGUF image transformer's fused projections cut as diffusers cuts them,
    ``imagegen.gguf_transformer``).

    Read in chunks of whole blocks: each chunk's bytes go to ``device`` and are decoded there in FP32, then stored as
    ``dtype``, so the host holds one chunk of the file at a time and ``device`` one chunk's FP32 values beside the
    result. Raises ``UnsupportedFormat`` for a block type the app does not decode, before reading any data, and
    ``ValueError`` when the pieces do not make ``shape``."""
    names = [check_decodable(piece) for piece in pieces]
    if sum(math.prod(piece.dims) for piece in pieces) != math.prod(shape):
        raise ValueError(f"{[p.name for p in pieces]} hold {sum(math.prod(p.dims) for p in pieces)} values, not {list(shape)}")
    out = torch.empty(math.prod(shape), dtype=dtype, device=device)
    buffer = bytearray()
    at = 0
    for name, piece in zip(names, pieces, strict=True):
        start = header.data_offset + piece.offset
        for chunk in chunks(piece, max_elements):
            if len(buffer) < chunk.byte_count:
                buffer = bytearray(chunk.byte_count)
            handle.seek(start + chunk.byte_start)
            view = memoryview(buffer)[: chunk.byte_count]
            if handle.readinto(view) != chunk.byte_count:
                raise FormatError(f"truncated: the data of tensor {piece.name!r} ends early")
            raw = torch.frombuffer(buffer, dtype=torch.uint8, count=chunk.byte_count).to(out.device)
            first = at + chunk.element_start
            out[first : first + chunk.element_count] = dequantize(name, raw)
        at += math.prod(piece.dims)
    return out.reshape(shape)
