"""GGUF tensor blocks the app decodes itself: which block types, their layouts, chunks of whole blocks (stdlib only).

A GGUF transformer (a file the user places in the overlay) is decoded while the model loads, into the default file's
names, shapes and dtypes, as every other format except NVFP4 is (ADR 0015). This module holds what the app process
needs to know about a GGUF tensor without torch: whether its block type is one the app decodes (any other is refused by
name), the shape the decoded tensor has, and how to cut its data into chunks of whole blocks so that a large file is
never read at once. The numbers themselves are decoded in the GPU worker's process by ``inference.gguf_decode``.

The header (``models.formats.read_gguf_header``) has already checked each tensor: a known block type, a row of whole
blocks, its data inside the file and overlapping no other tensor. Only the tensor infos (name, dims, block type,
offset) and the data's start are read here; key/value metadata never builds or chooses anything.

Block layouts (ggml ``ggml-common.h``, the ``gguf`` Python package 0.19.0 ``quants.py``; both MIT; every number is
little-endian, ``f16`` an IEEE half): ``d``/``m``/``dmin`` are f16 scales, ``qs`` packed codes, ``qh`` high bits.

=======  =====  =====  ================================================================================================
Type     Elems  Bytes  Layout -> value
=======  =====  =====  ================================================================================================
F32      1      4      the float
F16      1      2      the half, widened
BF16     1      2      the top 16 bits of a float (the rest zero)
Q8_0     32     34     ``d``, 32 int8 ``q``: ``q * d``
Q4_0     32     18     ``d``, 16 bytes: element ``j`` is the low nibble of byte ``j``, ``j + 16`` its high nibble;
                       ``d * (q - 8)``
Q4_1     32     20     ``d``, ``m``, 16 bytes as Q4_0: ``d * q + m``
Q5_0     32     22     ``d``, ``qh`` (u32: bit ``j`` is element ``j``'s fifth bit), 16 bytes as Q4_0: ``d * (q - 16)``
Q5_1     32     24     ``d``, ``m``, ``qh``, 16 bytes as Q5_0: ``d * q + m``
Q2_K     256    84     16 scale bytes (low nibble a scale, high nibble a min, one per 16 elements), 64 bytes of 2-bit
                       codes, ``d``, ``dmin``: ``(d * sc) * q - (dmin * mn)``
Q3_K     256    110    32 bytes ``hmask``, 64 bytes of 2-bit codes, 12 bytes of 16 6-bit scales, ``d``:
                       ``(d * (sc - 32)) * (q - 4 * (1 - hbit))``
Q4_K     256    144    ``d``, ``dmin``, 12 bytes of 8 6-bit scales and 8 6-bit mins, 128 bytes of nibbles (32 bytes per
                       pair of 32-element groups, low nibbles first): ``(d * sc) * q - (dmin * mn)``
Q5_K     256    176    ``d``, ``dmin``, the Q4_K scales, 32 bytes ``qh`` (bit ``g`` of byte ``l`` is the fifth bit of
                       element ``32 g + l``), 128 bytes of nibbles as Q4_K: ``(d * sc) * q - (dmin * mn)``
Q6_K     256    210    128 bytes of low nibbles, 64 bytes of high 2-bit pairs, 16 int8 scales, ``d``:
                       ``(d * sc) * (q - 32)``
=======  =====  =====  ================================================================================================

The order of the float operations is the reference's, so the decoded values are bit-identical to it in FP32
(``tests/unit/test_gguf_decode.py`` against golden vectors from the ``gguf`` package).
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

from i_am_the_director_now.models.formats import GGML_TYPES, GgufTensor
from i_am_the_director_now.models.weight_formats import UnsupportedFormat

# The GGUF block types the app decodes, in the order they are named to the user.
DECODABLE = ("F32", "F16", "BF16", "Q8_0", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K")
DEFAULT_CHUNK_ELEMENTS = 1 << 22  # values decoded per step: 16 MiB of FP32 (a whole tensor is never read at once)


def type_name(tensor: GgufTensor) -> str:
    """The tensor's block type by name (``Q4_K``); the header refused any number it does not know."""
    return GGML_TYPES[tensor.ggml_type][0]


def check_decodable(tensor: GgufTensor) -> str:
    """The tensor's block type, if the app decodes it; otherwise :class:`UnsupportedFormat` naming the type."""
    name = type_name(tensor)
    if name not in DECODABLE:
        raise UnsupportedFormat(
            f"{tensor.name} is stored as {name}, a GGUF type this app cannot decode; it decodes "
            f"{', '.join(DECODABLE[:-1])} and {DECODABLE[-1]}"
        )
    return name


def block_layout(tensor: GgufTensor) -> tuple[int, int]:
    """(values per block, bytes per block) of the tensor's block type."""
    _, elements, size = GGML_TYPES[tensor.ggml_type]
    return elements, size


def decoded_shape(tensor: GgufTensor) -> tuple[int, ...]:
    """The decoded tensor's shape, outermost first (GGUF lists its dims innermost first: a ``[out, in]`` weight is
    stored as dims ``(in, out)``)."""
    return tuple(reversed(tensor.dims))


def row_slice(tensor: GgufTensor, first: int, last: int) -> GgufTensor:
    """Rows ``first`` to ``last`` (exclusive) of the tensor's outermost decoded dim, as a tensor of their own: the same
    block type, its data a run of whole blocks inside the tensor's (a row of a 2-D or larger tensor is whole blocks: the
    header checked its innermost dim). A 1-D tensor's rows are its values, so a cut must fall between blocks; else
    :class:`UnsupportedFormat`."""
    rows = tensor.dims[-1]
    if not 0 <= first <= last <= rows:
        raise ValueError(f"rows {first}:{last} are outside {tensor.name}'s {rows}")
    elements, size = block_layout(tensor)
    if len(tensor.dims) == 1:
        if first % elements or last % elements:
            raise UnsupportedFormat(f"{tensor.name} would be cut inside a {type_name(tensor)} block of {elements} values")
        return GgufTensor(tensor.name, (last - first,), tensor.ggml_type, tensor.offset + first // elements * size)
    row_bytes = GgufTensor(tensor.name, (*tensor.dims[:-1], 1), tensor.ggml_type, 0).nbytes
    return GgufTensor(tensor.name, (*tensor.dims[:-1], last - first), tensor.ggml_type, tensor.offset + first * row_bytes)


@dataclass(frozen=True)
class Chunk:
    """A run of whole blocks of one tensor: its bytes from the tensor's start, and the values they decode to."""

    byte_start: int
    byte_count: int
    element_start: int
    element_count: int


def chunks(tensor: GgufTensor, max_elements: int = DEFAULT_CHUNK_ELEMENTS) -> Iterator[Chunk]:
    """The tensor's data in runs of whole blocks, each at most ``max_elements`` values (at least one block)."""
    elements, size = block_layout(tensor)
    total = tensor.nbytes // size  # blocks
    per = max(1, max_elements // elements)
    for first in range(0, total, per):
        count = min(per, total - first)
        yield Chunk(first * size, count * size, first * elements, count * elements)
