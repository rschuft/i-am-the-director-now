"""GGUF tensor blocks (``models/gguf_blocks.py``) and the header's bounds for them (``models/formats.py``): which block
types are decoded (any other is refused by name), the decoded shape, chunks of whole blocks, and a refusal per broken
bound. Tiny made-up files and the golden files in ``tests/fixtures/gguf/``. No torch: this is what the app process
reads."""

from __future__ import annotations

import struct
import subprocess
import sys
from pathlib import Path

import pytest

from i_am_the_director_now.domain.user_error import words_or_none
from i_am_the_director_now.models import gguf_blocks as gb
from i_am_the_director_now.models.formats import GGML_TYPES, FormatError, GgufTensor, read_gguf_header
from i_am_the_director_now.models.weight_formats import UnsupportedFormat

GOLDEN = Path(__file__).resolve().parents[1] / "fixtures" / "gguf"
TYPE_NUMBER = {name: number for number, (name, _, _) in GGML_TYPES.items()}


def _string(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def gguf_file(path: Path, tensors: list[tuple[str, tuple[int, ...], int, int]], *, data: int | None = None,
              kv: dict[str, str] | None = None, alignment: int | None = None) -> Path:  # fmt: skip
    """A GGUF v3 file: ``tensors`` are (name, dims, ggml type, offset) exactly as given; string key/values ``kv``;
    ``general.alignment`` (a u32) when ``alignment`` is given (else ggml's default, 32); a data section of ``data``
    bytes (default: up to the furthest tensor's end), filled with a byte pattern."""
    kv = kv or {}
    out = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv) + (alignment is not None))
    for key, value in kv.items():
        out += _string(key) + struct.pack("<I", 8) + _string(value)
    if alignment is not None:
        out += _string("general.alignment") + struct.pack("<II", 4, alignment)
    for name, dims, ggml_type, offset in tensors:
        out += _string(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
        out += struct.pack("<IQ", ggml_type, offset)
    out += b"\0" * (-len(out) % (alignment or 32))
    if data is None:
        data = max((t.offset + t.nbytes for t in (GgufTensor(*spec) for spec in tensors)), default=0)
    path.write_bytes(out + bytes(i * 7 % 251 for i in range(data)))
    return path


# --- the golden files: read by the app's own header reader -------------------------------------------------------


@pytest.mark.parametrize("name", gb.DECODABLE)
def test_each_golden_file_holds_its_type_s_blocks_and_their_expected_values(name) -> None:
    header = read_gguf_header(GOLDEN / f"{name.lower()}.gguf")
    tensors = {t.name: t for t in header.tensors}
    assert set(tensors) == {"blocks", "expected"}
    assert gb.check_decodable(tensors["blocks"]) == name and gb.type_name(tensors["expected"]) == "F32"
    assert tensors["blocks"].dims == tensors["expected"].dims == (256, 4)
    assert gb.decoded_shape(tensors["blocks"]) == (4, 256)  # GGUF lists dims innermost first


def test_the_golden_files_are_exactly_the_decoded_types() -> None:
    assert sorted(p.name for p in GOLDEN.glob("*.gguf")) == sorted(f"{n.lower()}.gguf" for n in gb.DECODABLE)


# --- decodable types, refused types ------------------------------------------------------------------------------


def _tensor(name: str) -> GgufTensor:
    _, block, _ = GGML_TYPES[TYPE_NUMBER[name]]
    return GgufTensor("blk.0.attn_q.weight", (block * 2, 3), TYPE_NUMBER[name], 0)


def test_the_decoded_types_are_exactly_the_thirteen_named() -> None:
    assert gb.DECODABLE == ("F32", "F16", "BF16", "Q8_0", "Q4_0", "Q4_1", "Q5_0", "Q5_1",
                            "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K")  # fmt: skip
    for name in gb.DECODABLE:
        assert gb.check_decodable(_tensor(name)) == name


@pytest.mark.parametrize("name", sorted(set(TYPE_NUMBER) - set(gb.DECODABLE)))
def test_any_other_type_is_refused_by_name_with_a_plain_reason(name) -> None:
    with pytest.raises(UnsupportedFormat) as refused:
        gb.check_decodable(_tensor(name))
    words = words_or_none(refused.value)
    assert words == (f"blk.0.attn_q.weight is stored as {name}, a GGUF type this app cannot decode; it decodes "
                     "F32, F16, BF16, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q2_K, Q3_K, Q4_K, Q5_K and Q6_K")  # fmt: skip


def test_a_type_number_the_app_does_not_know_is_refused_when_the_header_is_read(tmp_path) -> None:
    path = gguf_file(tmp_path / "m.gguf", [("w", (64, 2), 43, 0)], data=64)
    with pytest.raises(FormatError, match="has ggml type 43, unknown"):
        read_gguf_header(path)


# ggml-common.h at the pinned llama.cpp commit: block_nvfp4 is 4 E4M3 scale bytes + 32 bytes for 64 values; block_q1_0
# an f16 scale + 16 bytes of bits for 128 values; block_q2_0 an f16 scale + 16 bytes of 2-bit codes for 64 values
# (QK2_0 64, ggml.h GGML_TYPE_Q2_0 = 42).
@pytest.mark.parametrize(("number", "name", "values", "size"),
                         [(40, "NVFP4", 64, 36), (41, "Q1_0", 128, 18), (42, "Q2_0", 64, 18)])  # fmt: skip
def test_the_newer_ggml_types_are_known_by_name_with_ggml_s_block_sizes_and_refused_by_name(
    tmp_path, number, name, values, size
) -> None:
    assert GGML_TYPES[number] == (name, values, size)
    path = gguf_file(tmp_path / "m.gguf", [("blk.0.attn_q.weight", (values * 2, 3), number, 0)], data=6 * size)
    header = read_gguf_header(path)
    (tensor,) = header.tensors
    assert tensor.nbytes == 6 * size and header.file_bytes == header.data_offset + 6 * size
    assert header.type_counts == {name: 1}
    with pytest.raises(UnsupportedFormat) as refused:
        gb.check_decodable(tensor)
    assert words_or_none(refused.value).startswith(f"blk.0.attn_q.weight is stored as {name}, a GGUF type this app "
                                                   "cannot decode; it decodes F32, F16, BF16")  # fmt: skip


# --- the header's bounds: one refusal each ------------------------------------------------------------------------

Q4_0, Q4_K, F32 = TYPE_NUMBER["Q4_0"], TYPE_NUMBER["Q4_K"], TYPE_NUMBER["F32"]


def test_tensors_side_by_side_are_read(tmp_path) -> None:
    # two Q4_0 rows of 64 values: 2 blocks of 18 bytes each = 36 bytes per tensor, the second right after the first
    path = gguf_file(tmp_path / "m.gguf", [("a", (64,), Q4_0, 0), ("b", (64,), Q4_0, 36), ("c", (4,), F32, 72)],
                     alignment=4)  # fmt: skip
    header = read_gguf_header(path)
    assert [(t.name, t.offset, t.nbytes) for t in header.tensors] == [("a", 0, 36), ("b", 36, 36), ("c", 72, 16)]


def test_tensor_data_past_the_end_of_the_file_is_refused(tmp_path) -> None:
    path = gguf_file(tmp_path / "m.gguf", [("a", (64,), Q4_0, 0), ("b", (64,), Q4_0, 36)], data=71, alignment=4)
    with pytest.raises(FormatError, match="truncated or partial: the file has .* bytes, its tensors need"):
        read_gguf_header(path)


def test_tensors_at_the_default_alignment_of_32_are_read(tmp_path) -> None:
    path = gguf_file(tmp_path / "m.gguf", [("a", (64,), Q4_0, 0), ("b", (64,), Q4_0, 64)])
    assert [t.offset for t in read_gguf_header(path).tensors] == [0, 64]


@pytest.mark.parametrize(("offset", "alignment"), [(36, None), (16, None), (36, 8), (66, 64)])
def test_a_tensor_whose_data_offset_is_not_a_multiple_of_the_alignment_is_refused(tmp_path, offset, alignment) -> None:
    path = gguf_file(tmp_path / "m.gguf", [("a", (64,), Q4_0, 0), ("b", (64,), Q4_0, offset)], data=offset + 36,
                     alignment=alignment)  # fmt: skip
    with pytest.raises(FormatError) as refused:
        read_gguf_header(path)
    assert words_or_none(refused.value) == (f"tensor 'b': its data offset {offset} is not a multiple of the alignment "
                                            f"{alignment or 32}")  # fmt: skip


@pytest.mark.parametrize("alignment", [0, 3, 48])
def test_an_alignment_that_is_not_a_power_of_two_is_refused(tmp_path, alignment) -> None:
    path = gguf_file(tmp_path / "m.gguf", [("a", (64,), Q4_0, 0)], alignment=alignment)
    with pytest.raises(FormatError, match=f"invalid general.alignment {alignment} \\(ggml requires a power of two\\)"):
        read_gguf_header(path)


def test_an_offset_beyond_the_file_is_refused(tmp_path) -> None:
    path = gguf_file(tmp_path / "m.gguf", [("a", (64,), Q4_0, 1 << 40)], data=64)
    with pytest.raises(FormatError, match="truncated or partial"):
        read_gguf_header(path)


@pytest.mark.parametrize("second", [0, 18, 35], ids=["same-start", "inside", "last-byte"])
def test_tensors_that_share_a_byte_are_refused(tmp_path, second) -> None:
    path = gguf_file(tmp_path / "m.gguf", [("a", (64,), Q4_0, 0), ("b", (64,), Q4_0, second)], data=128, alignment=1)
    with pytest.raises(FormatError, match="overlaps tensor"):
        read_gguf_header(path)


def test_a_tensor_listed_twice_is_refused(tmp_path) -> None:
    path = gguf_file(tmp_path / "m.gguf", [("a", (64,), Q4_0, 0), ("a", (64,), Q4_0, 64)])
    with pytest.raises(FormatError, match="'a' is listed twice"):
        read_gguf_header(path)


def test_a_row_that_is_not_a_whole_number_of_blocks_is_refused(tmp_path) -> None:
    path = gguf_file(tmp_path / "m.gguf", [("a", (128, 2), Q4_K, 0)], data=512)
    with pytest.raises(FormatError, match="row of 128 is not a whole number of blocks"):
        read_gguf_header(path)


# --- chunks of whole blocks -------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", gb.DECODABLE)
@pytest.mark.parametrize("most", [1, 300, 1024, 1 << 22])
def test_chunks_cover_the_tensor_in_whole_blocks_and_never_more_than_asked(name, most) -> None:
    tensor = GgufTensor("w", (256, 4), TYPE_NUMBER[name], 0)
    block, size = gb.block_layout(tensor)
    found = list(gb.chunks(tensor, most))
    assert found[0].byte_start == found[0].element_start == 0
    for before, after in zip(found, found[1:]):
        assert after.byte_start == before.byte_start + before.byte_count
        assert after.element_start == before.element_start + before.element_count
    assert sum(c.element_count for c in found) == 1024 and sum(c.byte_count for c in found) == tensor.nbytes
    for chunk in found:
        assert chunk.element_count % block == 0 and chunk.byte_count == chunk.element_count // block * size
        assert chunk.element_count <= max(most, block)  # at least one block, else no more than asked


def test_the_app_process_reads_gguf_blocks_without_torch() -> None:
    code = "import sys, i_am_the_director_now.models.gguf_blocks; print('torch' in sys.modules)"
    out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, check=True,
                         creationflags=0x08000000)  # fmt: skip
    assert out.stdout.strip() == "False"
