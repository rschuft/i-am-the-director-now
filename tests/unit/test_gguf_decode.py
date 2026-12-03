"""GGUF blocks decoded to FP32 (``inference/gguf_decode.py``): bit-identical to the reference's golden vectors
(``tests/fixtures/gguf/``, made by ``tests/make_gguf_golden.py`` with the ``gguf`` package 0.19.0), the same in chunks
as at once, a refused type refused before any data is read, and the key/value metadata never read. CPU only."""

from __future__ import annotations

import dataclasses
import io
from pathlib import Path

import pytest
import torch

from i_am_the_director_now.inference import gguf_decode as gd
from i_am_the_director_now.models import gguf_blocks as gb
from i_am_the_director_now.models.formats import GGML_TYPES, FormatError, GgufHeader, GgufTensor, read_gguf_header
from i_am_the_director_now.models.weight_formats import UnsupportedFormat
from tests.unit.test_gguf_blocks import GOLDEN, TYPE_NUMBER, gguf_file


def golden(name: str) -> tuple[Path, GgufHeader, GgufTensor, torch.Tensor]:
    """The golden file of block type ``name``: its header, its ``blocks`` tensor and the reference's values."""
    path = GOLDEN / f"{name.lower()}.gguf"
    header = read_gguf_header(path)
    tensors = {t.name: t for t in header.tensors}
    expected = tensors["expected"]
    data = path.read_bytes()
    start = header.data_offset + expected.offset
    values = torch.frombuffer(bytearray(data[start : start + expected.nbytes]), dtype=torch.float32)
    return path, header, tensors["blocks"], values.reshape(gb.decoded_shape(expected))


def bits(values: torch.Tensor) -> torch.Tensor:
    """The FP32 values' bit patterns: equal bits, not merely equal numbers (signed zeros, NaN)."""
    return values.contiguous().view(torch.int32)


def decode(path: Path, header: GgufHeader, tensor: GgufTensor, **options) -> torch.Tensor:
    with open(path, "rb") as handle:
        return gd.decode_tensor(handle, header, tensor, **options)


@pytest.mark.parametrize("name", gb.DECODABLE)
def test_each_type_decodes_bit_identically_to_the_reference(name) -> None:
    path, header, blocks, expected = golden(name)
    decoded = decode(path, header, blocks)
    assert decoded.dtype == torch.float32 and decoded.shape == (4, 256)
    assert torch.equal(bits(decoded), bits(expected)), name


@pytest.mark.parametrize("name", gb.DECODABLE)
def test_the_golden_values_are_not_trivial(name) -> None:
    """Many different values of both signs (a decoder that wrote zeros could not pass the test above)."""
    _, _, _, expected = golden(name)
    finite = expected[torch.isfinite(expected)]
    assert finite.unique().numel() > 100 and (finite > 0).any() and (finite < 0).any()


class Reads(io.FileIO):
    """A file that records the size of every read."""

    def __init__(self, path: Path) -> None:
        super().__init__(path, "rb")
        self.sizes: list[int] = []

    def readinto(self, buffer) -> int:  # noqa: ANN001
        count = super().readinto(buffer)
        self.sizes.append(count)
        return count


@pytest.mark.parametrize("name", gb.DECODABLE)
def test_chunked_decoding_equals_one_shot_and_reads_one_chunk_at_a_time(name) -> None:
    path, header, blocks, _ = golden(name)
    once = decode(path, header, blocks, max_elements=1 << 30)
    block, size = gb.block_layout(blocks)
    for most in (1, 3 * block, 500):
        with Reads(path) as handle:
            chunked = gd.decode_tensor(handle, header, blocks, max_elements=most)
        assert torch.equal(bits(chunked), bits(once)), (name, most)
        per = max(1, most // block) * size
        assert max(handle.sizes) == per and sum(handle.sizes) == blocks.nbytes, (name, most)


def test_a_cast_stores_the_decoded_values_in_the_asked_dtype() -> None:
    path, header, blocks, expected = golden("Q4_K")
    decoded = decode(path, header, blocks, dtype=torch.bfloat16, max_elements=256)
    assert decoded.dtype == torch.bfloat16 and torch.equal(decoded, expected.to(torch.bfloat16))


class Unread(io.RawIOBase):
    def readinto(self, buffer) -> int:  # noqa: ANN001
        raise AssertionError("no data may be read")

    def seek(self, *_args) -> int:
        raise AssertionError("no data may be read")


def test_a_refused_type_is_refused_by_name_before_any_data_is_read(tmp_path) -> None:
    path = gguf_file(tmp_path / "m.gguf", [("blk.0.ffn_up.weight", (256, 2), TYPE_NUMBER["IQ2_XXS"], 0)])
    header = read_gguf_header(path)
    with pytest.raises(UnsupportedFormat, match="blk.0.ffn_up.weight is stored as IQ2_XXS, a GGUF type this app "):
        gd.decode_tensor(Unread(), header, header.tensors[0])


class Forbidden(dict):
    """Key/value metadata that may not be read."""

    def _refuse(self, *_args, **_kwargs):  # noqa: ANN202
        raise AssertionError("the key/value metadata was read")

    __getitem__ = __contains__ = __iter__ = __len__ = get = keys = values = items = _refuse


@pytest.mark.parametrize("name", ["Q6_K", "BF16"])
def test_key_value_metadata_never_builds_or_chooses_anything(name) -> None:
    path, header, blocks, expected = golden(name)
    blind = dataclasses.replace(header, kv=Forbidden())
    assert torch.equal(bits(decode(path, blind, blocks, max_elements=512)), bits(expected))


def test_data_that_ends_early_is_refused(tmp_path) -> None:
    path, header, blocks, _ = golden("Q5_K")
    short = tmp_path / "short.gguf"
    short.write_bytes(path.read_bytes()[: header.data_offset + blocks.offset + blocks.nbytes - 1])
    with open(short, "rb") as handle, pytest.raises(FormatError, match="data of tensor 'blocks' ends early"):
        gd.decode_tensor(handle, header, blocks, max_elements=256)


def test_dequantize_takes_only_flat_bytes_of_whole_blocks() -> None:
    with pytest.raises(ValueError, match="not whole Q4_K blocks of 144"):
        gd.dequantize("Q4_K", torch.zeros(143, dtype=torch.uint8))
    with pytest.raises(ValueError, match="flat uint8"):
        gd.dequantize("Q8_0", torch.zeros(2, 34, dtype=torch.uint8))


def test_a_hand_made_q4_0_block_reads_low_nibbles_first() -> None:
    """One block worked by hand: d = 0.5 (f16 0x3800), byte j = j + 16 * (15 - j): element j is the low nibble
    (j), element j + 16 the high nibble (15 - j); each value is d * (q - 8)."""
    raw = torch.tensor([0x00, 0x38] + [j + 16 * (15 - j) for j in range(16)], dtype=torch.uint8)
    values = gd.dequantize("Q4_0", raw)
    want = [0.5 * (j - 8) for j in range(16)] + [0.5 * (15 - j - 8) for j in range(16)]
    assert values.tolist() == want


# --- bytes the loader already read (a GGUF transformer's decode stage, models/gguf_checkpoint.py) -----------------------


@pytest.mark.parametrize("name", [n for n in gb.DECODABLE if n not in ("F32", "F16", "BF16")])
@pytest.mark.parametrize("most", [1, 300, 1 << 22])
def test_bytes_read_by_the_loader_decode_like_the_file_in_any_chunk_size(name, most) -> None:
    path, header, blocks, expected = golden(name)
    start = header.data_offset + blocks.offset
    raw = torch.frombuffer(bytearray(path.read_bytes()[start : start + blocks.nbytes]), dtype=torch.uint8)
    decoded = gd.decode_bytes(name, raw, (4, 256), torch.float32, max_elements=most)
    assert decoded.shape == (4, 256) and torch.equal(bits(decoded), bits(expected)), (name, most)
    as_bf16 = gd.decode_bytes(name, raw, (4, 256), torch.bfloat16, max_elements=most)
    assert as_bf16.dtype == torch.bfloat16 and torch.equal(as_bf16, expected.to(torch.bfloat16))


def test_bytes_of_another_length_than_the_shape_needs_are_refused() -> None:
    with pytest.raises(ValueError, match=r"Q4_K \[4, 256\] takes 576 bytes, not torch.uint8 \[575\]"):
        gd.decode_bytes("Q4_K", torch.zeros(575, dtype=torch.uint8), (4, 256), torch.float32)


@pytest.mark.parametrize("name", [n for n in gb.DECODABLE if n not in ("F32", "F16", "BF16")])
def test_bytes_on_another_device_decode_on_that_device(name) -> None:
    """The loader moves a GGUF tensor's bytes to the card before the decode stage (the embeddings processor is built
    there): every constant the decoder makes is made on the bytes' device. The meta device shows it without a card."""
    _, per, size = next(v for v in GGML_TYPES.values() if v[0] == name)
    raw = torch.zeros(4 * 256 // per * size, dtype=torch.uint8, device="meta")
    decoded = gd.decode_bytes(name, raw, (4, 256), torch.bfloat16, max_elements=256)
    assert decoded.device.type == "meta" and decoded.shape == (4, 256) and decoded.dtype == torch.bfloat16
