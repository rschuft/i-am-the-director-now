"""Header-only readers for the two model file formats the resolver validates (stdlib and the words of errors only).

* **safetensors** (the LTX components): an 8-byte little-endian header length, a JSON header
  mapping tensor names to ``dtype`` / ``shape`` / ``data_offsets`` (plus optional
  ``__metadata__`` strings), then one contiguous byte buffer that the offsets must index
  exactly - no holes, no overlap, no trailing bytes.
* **GGUF** v2/v3 (the CPU director model and its projector): magic ``GGUF``, version, tensor and
  key/value counts, typed key/values, tensor infos (name, dims, ggml type, offset), then the
  tensor data at ``general.alignment``.

Nothing here loads weights: a reader parses the header and checks that the file is long enough
for every tensor the header describes (a truncated or partial download fails here); a GGUF tensor's row is a whole
number of its type's blocks, its data starts at a multiple of ``general.alignment`` and lies inside the file, and no two
tensors share a name or a byte. Large GGUF arrays (the tokenizer vocabulary, merges) are skipped and kept only as their
element type and length.
"""

from __future__ import annotations

import json
import logging
import math
import os
import struct
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO

from i_am_the_director_now.domain.user_error import UserError, words_or_none

GGUF_MAGIC = b"GGUF"
SAFETENSORS_MAX_HEADER = 100 * 1024 * 1024  # the safetensors format limit
_MAX_STRING = 16 * 1024 * 1024
_MAX_COUNT = 10_000_000
_SMALL_ARRAY = 64  # GGUF arrays up to this length are kept; longer ones only as (type, length)


_log = logging.getLogger("i_am_the_director_now.models")
UNREADABLE = "its files could not be read"  # user-facing


def refusal(exc: BaseException) -> str:
    """Why a model file is refused, for the page: the error's words for the user; any other error is for the log."""
    words = words_or_none(exc)
    if words is None:
        _log.warning("a model file was not read: %s", exc)
    return words or UNREADABLE


def toml_refusal(name: str, exc: Exception) -> str:
    """Why the TOML file ``name`` is refused, for the page: where its text is wrong, or that it cannot be read."""
    if isinstance(exc, tomllib.TOMLDecodeError):
        # What is wrong and where are only in the parser's message: on Python 3.12 its error has no other data.
        return f"{name} is not valid TOML: {exc}"
    _log.warning("%s was not read: %s", name, exc)
    return f"{name} could not be read; save it as UTF-8 text and close other programs that use it"


class FormatError(UserError, ValueError):
    """The file is not a well-formed, complete instance of the expected format."""


def sniff(path: Path) -> str:
    """``"gguf"``, ``"safetensors"`` (plausible header length + JSON start) or ``"unknown"``."""
    with open(path, "rb") as handle:
        head = handle.read(9)
    if head[:4] == GGUF_MAGIC:
        return "gguf"
    if len(head) == 9:
        (length,) = struct.unpack("<Q", head[:8])
        if 2 <= length <= SAFETENSORS_MAX_HEADER and head[8:9] == b"{":
            return "safetensors"
    return "unknown"


# --- safetensors -----------------------------------------------------------------------------

SAFETENSORS_DTYPE_BYTES = {
    "BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1, "F8_E8M0": 1,
    "U16": 2, "I16": 2, "F16": 2, "BF16": 2,
    "U32": 4, "I32": 4, "F32": 4,
    "U64": 8, "I64": 8, "F64": 8,
}  # fmt: skip


@dataclass(frozen=True)
class SafeTensor:
    dtype: str
    shape: tuple[int, ...]
    start: int
    end: int


@dataclass(frozen=True)
class SafetensorsHeader:
    tensors: dict[str, SafeTensor]
    metadata: dict[str, str]
    header_bytes: int
    file_bytes: int

    def structure(self) -> dict[str, tuple[str, tuple[int, ...]]]:
        """Tensor name -> (dtype, shape): what a recipe-compatible replacement must reproduce."""
        return {name: (t.dtype, t.shape) for name, t in self.tensors.items()}


def read_safetensors_header(path: Path) -> SafetensorsHeader:
    size = os.stat(path).st_size
    with open(path, "rb") as handle:
        raw = handle.read(8)
        if len(raw) < 8:
            raise FormatError(f"{size} bytes is too short for a safetensors file")
        (length,) = struct.unpack("<Q", raw)
        if not 2 <= length <= SAFETENSORS_MAX_HEADER:
            raise FormatError(f"implausible safetensors header length {length}")
        if 8 + length > size:
            raise FormatError(f"truncated: the file has {size} bytes, its header alone needs {8 + length}")
        text = handle.read(length)
    try:
        header = json.loads(text.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise FormatError("the safetensors header is not valid JSON") from exc
    if not isinstance(header, dict):
        raise FormatError("the safetensors header is not a JSON object")
    metadata = header.pop("__metadata__", None) or {}
    if not isinstance(metadata, dict) or not all(isinstance(v, str) for v in metadata.values()):
        raise FormatError("__metadata__ must map names to strings")
    tensors: dict[str, SafeTensor] = {}
    for name, info in header.items():
        try:
            dtype, shape, (start, end) = info["dtype"], tuple(info["shape"]), info["data_offsets"]
        except (TypeError, KeyError, ValueError):
            raise FormatError(f"tensor {name!r} has a malformed header entry") from None
        if dtype not in SAFETENSORS_DTYPE_BYTES:
            raise FormatError(f"tensor {name!r} has an unknown dtype {dtype!r}")
        if not all(isinstance(d, int) and d >= 0 for d in shape) or not all(isinstance(o, int) for o in (start, end)):
            raise FormatError(f"tensor {name!r} has a malformed shape or offsets")
        if end - start != math.prod(shape) * SAFETENSORS_DTYPE_BYTES[dtype] or start < 0:
            raise FormatError(f"tensor {name!r}: offsets {start}..{end} do not match {dtype}{list(shape)}")
        tensors[name] = SafeTensor(dtype, shape, start, end)
    position = 0
    for name, t in sorted(tensors.items(), key=lambda item: (item[1].start, item[1].end)):
        if t.start != position:
            raise FormatError(f"tensor {name!r} leaves a hole or overlaps in the data buffer")
        position = t.end
    expected = 8 + length + position
    if size < expected:
        raise FormatError(f"truncated or partial: the file has {size} bytes, its header describes {expected}")
    if size > expected:
        raise FormatError(f"the file has {size - expected} bytes after the data its header describes")
    return SafetensorsHeader(tensors, dict(metadata), length, size)


# --- GGUF ------------------------------------------------------------------------------------

# ggml tensor type -> (name, block size in elements, bytes per block) (ggml.c type_traits). NVFP4 (40: 64 values, 4
# E4M3 scale bytes + 32 bytes of 4-bit codes), Q1_0 (41: 128 values, an f16 scale + 16 bytes of bits) and Q2_0 (42: 64
# values, an f16 scale + 16 bytes of 2-bit codes) are from ggml-common.h at the pinned llama.cpp commit
# (components.lock.toml); known by name so that they are refused by name.
GGML_TYPES: dict[int, tuple[str, int, int]] = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292), 16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98), 19: ("IQ1_S", 256, 50), 20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136), 24: ("I8", 1, 1), 25: ("I16", 1, 2),
    26: ("I32", 1, 4), 27: ("I64", 1, 8), 28: ("F64", 1, 8), 29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2), 34: ("TQ1_0", 256, 54), 35: ("TQ2_0", 256, 66), 39: ("MXFP4", 32, 17),
    40: ("NVFP4", 64, 36), 41: ("Q1_0", 128, 18), 42: ("Q2_0", 64, 18),
}  # fmt: skip
GGUF_DEFAULT_ALIGNMENT = 32  # ggml's, when the file has no general.alignment

# GGUF key/value types.
_SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
_STRING, _ARRAY = 8, 9


@dataclass(frozen=True)
class GgufArray:
    """A GGUF array value: its element type, length and (for short arrays) the values."""

    item_type: int
    length: int
    values: tuple[Any, ...] | None = None


@dataclass(frozen=True)
class GgufTensor:
    name: str
    dims: tuple[int, ...]
    ggml_type: int
    offset: int

    @property
    def nbytes(self) -> int:
        _, block, size = GGML_TYPES[self.ggml_type]
        elements = math.prod(self.dims)
        return elements // block * size


@dataclass(frozen=True)
class GgufHeader:
    version: int
    kv: dict[str, Any]
    tensors: tuple[GgufTensor, ...]
    data_offset: int
    file_bytes: int
    type_counts: dict[str, int] = field(default_factory=dict)

    def get(self, key: str, default: Any = None) -> Any:
        return self.kv.get(key, default)

    def array_length(self, key: str) -> int | None:
        value = self.kv.get(key)
        return value.length if isinstance(value, GgufArray) else None


class _Reader:
    def __init__(self, handle: BinaryIO) -> None:
        self.handle = handle

    def take(self, count: int) -> bytes:
        data = self.handle.read(count)
        if len(data) != count:
            raise FormatError("truncated: the GGUF header ends early")
        return data

    def unpack(self, fmt: str) -> Any:
        return struct.unpack(fmt, self.take(struct.calcsize(fmt)))[0]

    def string(self) -> str:
        length = self.unpack("<Q")
        if length > _MAX_STRING:
            raise FormatError(f"implausible GGUF string length {length}")
        return self.take(length).decode("utf-8", errors="replace")

    def value(self, kind: int) -> Any:
        if kind in _SCALARS:
            return self.unpack(_SCALARS[kind])
        if kind == _STRING:
            return self.string()
        if kind == _ARRAY:
            item = self.unpack("<I")
            length = self.unpack("<Q")
            if length > _MAX_COUNT or item == _ARRAY:
                raise FormatError(f"implausible GGUF array (type {item}, length {length})")
            if length <= _SMALL_ARRAY:
                return GgufArray(item, length, tuple(self.value(item) for _ in range(length)))
            if item in _SCALARS:
                self.handle.seek(struct.calcsize(_SCALARS[item]) * length, os.SEEK_CUR)
            elif item == _STRING:
                for _ in range(length):
                    self.handle.seek(self.unpack("<Q"), os.SEEK_CUR)
            else:
                raise FormatError(f"unknown GGUF array element type {item}")
            return GgufArray(item, length)
        raise FormatError(f"unknown GGUF value type {kind}")


def read_gguf_header(path: Path) -> GgufHeader:
    size = os.stat(path).st_size
    with open(path, "rb") as handle:
        reader = _Reader(handle)
        if reader.take(4) != GGUF_MAGIC:
            raise FormatError("not a GGUF file (bad magic)")
        version = reader.unpack("<I")
        if version not in (2, 3):
            raise FormatError(f"unsupported GGUF version {version}")
        n_tensors, n_kv = reader.unpack("<Q"), reader.unpack("<Q")
        if n_tensors > _MAX_COUNT or n_kv > _MAX_COUNT:
            raise FormatError("implausible GGUF tensor or key/value count")
        kv: dict[str, Any] = {}
        for _ in range(n_kv):
            key = reader.string()
            kv[key] = reader.value(reader.unpack("<I"))
        tensors = []
        for _ in range(n_tensors):
            name = reader.string()
            n_dims = reader.unpack("<I")
            if not 1 <= n_dims <= 8:
                raise FormatError(f"tensor {name!r} has {n_dims} dimensions")
            dims = tuple(reader.unpack("<Q") for _ in range(n_dims))
            ggml_type, offset = reader.unpack("<I"), reader.unpack("<Q")
            if ggml_type not in GGML_TYPES:
                raise FormatError(f"tensor {name!r} has ggml type {ggml_type}, unknown to this validator")
            if dims[0] % GGML_TYPES[ggml_type][1]:
                raise FormatError(f"tensor {name!r}: row of {dims[0]} is not a whole number of blocks")
            tensors.append(GgufTensor(name, dims, ggml_type, offset))
        header_end = handle.tell()
    alignment = kv.get("general.alignment", GGUF_DEFAULT_ALIGNMENT)
    if not isinstance(alignment, int) or alignment <= 0 or alignment & (alignment - 1):
        raise FormatError(f"invalid general.alignment {alignment!r} (ggml requires a power of two)")
    # ggml places each tensor's data at a multiple of the alignment from the data's start, and refuses any other.
    for t in tensors:
        if t.offset % alignment:
            raise FormatError(
                f"tensor {t.name!r}: its data offset {t.offset} is not a multiple of the alignment {alignment}"
            )
    data_offset = (header_end + alignment - 1) // alignment * alignment
    extent = data_offset + max((t.offset + t.nbytes for t in tensors), default=0)
    if size < extent:
        raise FormatError(f"truncated or partial: the file has {size} bytes, its tensors need {extent}")
    # Each tensor's data is its own (as ggml's loader requires): a decoder reads it by offset, never twice.
    names: set[str] = set()
    end, previous = 0, ""
    for t in sorted(tensors, key=lambda t: (t.offset, t.nbytes)):
        if t.name in names:
            raise FormatError(f"tensor {t.name!r} is listed twice")
        names.add(t.name)
        if t.offset < end:
            raise FormatError(f"tensor {t.name!r} overlaps tensor {previous!r} in the data")
        if t.nbytes:
            end, previous = t.offset + t.nbytes, t.name
    counts: dict[str, int] = {}
    for t in tensors:
        name = GGML_TYPES[t.ggml_type][0]
        counts[name] = counts.get(name, 0) + 1
    return GgufHeader(version, kv, tuple(tensors), data_offset, size, counts)
