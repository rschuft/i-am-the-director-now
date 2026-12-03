"""Write the GGUF golden vectors in ``tests/fixtures/gguf/``: random blocks of each decoded type and the reference's
FP32 values for them (``tests/unit/test_gguf_decode.py`` decodes the blocks and compares bit for bit).

The reference is the ``gguf`` Python package 0.19.0 (MIT, pure Python; from llama.cpp's ``gguf-py``), its
``gguf.quants.dequantize`` and its ``GGUFWriter``. It is NOT a dependency of the app and is never installed in the
app's ``.venv`` or ``uv.lock``: it is downloaded only into a throwaway venv, to re-make these files. Its wheel:

    gguf-0.19.0-py3-none-any.whl  118,475 bytes
    sha256 70bcd10edfe697fb2dad6e40af2234b9d8ece9a41a99761405121ebda1c3c1cd  (PyPI's metadata, the bytes checked by pip)

How to re-run it (Windows, from the repository; ``<tmp>`` is a scratch folder, never the app's ``.venv``)::

    .venv\\Scripts\\python.exe -I -m venv <tmp>\\refvenv
    (file <tmp>\\gguf-requirements.txt holds the line:
     gguf==0.19.0 --hash=sha256:70bcd10edfe697fb2dad6e40af2234b9d8ece9a41a99761405121ebda1c3c1cd)
    <tmp>\\refvenv\\Scripts\\python.exe -I -m pip install --isolated --no-deps --require-hashes --only-binary=:all:
        --disable-pip-version-check --no-cache-dir -r <tmp>\\gguf-requirements.txt
    (gguf needs numpy, pyyaml, tqdm and requests at import; nothing else is downloaded: a one-line
     <tmp>\\refvenv\\Lib\\site-packages\\app_packages.pth names the app's .venv\\Lib\\site-packages, read only)
    <tmp>\\refvenv\\Scripts\\python.exe -I tests\\make_gguf_golden.py

Each file ``<type>.gguf`` holds two tensors, ``blocks`` (1024 values of the type: numpy shape ``[4, 256]``, GGUF dims
``(256, 4)``) and ``expected`` (F32, the same shape: the reference's values). The blocks are random bytes from a seed
fixed per type; each f16 scale in a block is a random finite half (subnormals included), so no reference value is NaN
or infinite. The unblocked float types are random finite values plus the special ones (signed zeros, infinities,
subnormals, the largest finite value, a quiet NaN; BF16 also a signalling NaN, which it only shifts). Running the
script again writes the same bytes.
"""

from __future__ import annotations

import importlib.metadata
import sys
from pathlib import Path

import numpy as np
from gguf import GGMLQuantizationType as T
from gguf import GGUFWriter
from gguf.constants import GGML_QUANT_SIZES
from gguf.quants import dequantize

VERSION = "0.19.0"
SHAPE = (4, 256)
# Byte offsets of the f16 scales in each block (ggml-common.h ``block_q*``): each is set to a finite half.
HALF_SCALES = {T.Q8_0: (0,), T.Q4_0: (0,), T.Q4_1: (0, 2), T.Q5_0: (0,), T.Q5_1: (0, 2), T.Q2_K: (80, 82),
               T.Q3_K: (108,), T.Q4_K: (0, 2), T.Q5_K: (0, 2), T.Q6_K: (208,)}  # fmt: skip
F32_SPECIAL = (0x00000000, 0x80000000, 0x7F800000, 0xFF800000, 0x00000001, 0x807FFFFF, 0x7F7FFFFF, 0x7FC00000)
F16_SPECIAL = (0x0000, 0x8000, 0x7C00, 0xFC00, 0x0001, 0x83FF, 0x7BFF, 0x7E00)
BF16_SPECIAL = (0x0000, 0x8000, 0x7F80, 0xFF80, 0x0001, 0x807F, 0x7F7F, 0x7FC0, 0x7F81)


def finite_halves(rng: np.random.Generator, count: int) -> np.ndarray:
    """``count`` random f16 bit patterns whose exponent is not all ones (finite; zeros and subnormals included)."""
    bits = rng.integers(0, 1 << 16, size=count, dtype=np.uint16)
    while (bad := (bits & 0x7C00) == 0x7C00).any():
        bits[bad] = rng.integers(0, 1 << 16, size=int(bad.sum()), dtype=np.uint16)
    return bits


def float_bits(rng: np.random.Generator, qtype: T) -> np.ndarray:
    """F32 / F16 / BF16 values as their bit patterns: random finite ones, then the special ones."""
    count = SHAPE[0] * SHAPE[1]
    if qtype == T.F32:
        bits = rng.integers(0, 1 << 32, size=count, dtype=np.uint32)
        exponent, special, dtype = 0x7F800000, F32_SPECIAL, np.uint32
    else:
        bits = rng.integers(0, 1 << 16, size=count, dtype=np.uint16)
        exponent = 0x7C00 if qtype == T.F16 else 0x7F80
        special, dtype = (F16_SPECIAL if qtype == T.F16 else BF16_SPECIAL), np.uint16
    while (bad := (bits & exponent) == exponent).any():
        bits[bad] = rng.integers(0, 1 << (32 if dtype == np.uint32 else 16), size=int(bad.sum()), dtype=dtype)
    bits[: len(special)] = np.array(special, dtype=dtype)
    return bits


def blocks_for(qtype: T) -> np.ndarray:
    """The stored bytes of a ``SHAPE`` tensor of ``qtype``, ``[rows, bytes per row]`` uint8."""
    rng = np.random.default_rng([94, int(qtype)])
    if qtype in (T.F32, T.F16, T.BF16):
        return float_bits(rng, qtype).view(np.uint8).reshape(SHAPE[0], -1)
    block, size = GGML_QUANT_SIZES[qtype]
    n_blocks = SHAPE[0] * SHAPE[1] // block
    raw = rng.integers(0, 256, size=(n_blocks, size), dtype=np.uint8)
    for at in HALF_SCALES[qtype]:
        raw[:, at : at + 2] = finite_halves(rng, n_blocks).view(np.uint8).reshape(n_blocks, 2)
    return raw.reshape(SHAPE[0], -1)


TYPES = (T.F32, T.F16, T.BF16, T.Q8_0, T.Q4_0, T.Q4_1, T.Q5_0, T.Q5_1, T.Q2_K, T.Q3_K, T.Q4_K, T.Q5_K, T.Q6_K)


def main() -> int:
    found = importlib.metadata.version("gguf")
    if found != VERSION:
        print(f"this needs gguf {VERSION}, found {found}", file=sys.stderr)
        return 1
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "fixtures" / "gguf"
    out.mkdir(parents=True, exist_ok=True)
    for qtype in TYPES:
        raw = blocks_for(qtype)
        expected = dequantize(raw, qtype)
        assert expected.dtype == np.float32 and expected.shape == SHAPE, (qtype.name, expected.dtype, expected.shape)
        if qtype not in (T.F32, T.F16, T.BF16):  # a block type's values are all finite (its scales are)
            assert np.isfinite(expected).all(), qtype.name
        path = out / f"{qtype.name.lower()}.gguf"
        writer = GGUFWriter(path, "golden")
        writer.add_string("golden.reference", f"gguf {VERSION} gguf.quants.dequantize")
        if qtype == T.F32:
            writer.add_tensor("blocks", raw.view(np.float32))
        elif qtype == T.F16:
            writer.add_tensor("blocks", raw.view(np.float16))
        else:
            writer.add_tensor("blocks", raw, raw_dtype=qtype)
        writer.add_tensor("expected", np.ascontiguousarray(expected, dtype=np.float32))
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        print(f"{path.name}: {path.stat().st_size} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
