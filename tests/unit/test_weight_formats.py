"""Weight-format detection (header + comfy_quant blobs): the decoder table, its descriptors and refusals.

Tiny synthetic safetensors files; values are irrelevant here (the decoders' arithmetic is tested in
test_comfy_int8.py and tests/contract/test_weight_decode_loader.py).
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest
import torch

from i_am_the_director_now.models import weight_formats as wf
from i_am_the_director_now.models.formats import read_safetensors_header

ST_DTYPES = {torch.int8: "I8", torch.uint8: "U8", torch.float32: "F32", torch.bfloat16: "BF16", torch.float16: "F16",
             torch.float8_e4m3fn: "F8_E4M3", torch.float8_e5m2: "F8_E5M2"}  # fmt: skip
DEFAULT = {
    "blocks.0.q.weight": ("BF16", (4, 256)),
    "blocks.0.q.bias": ("BF16", (4,)),
    "blocks.0.k.weight": ("BF16", (4, 256)),
    "norm.scale_shift_table": ("F32", (2, 4)),
}
INT8 = {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256}


def blob(conf) -> torch.Tensor:
    return torch.tensor(list(json.dumps(conf).encode("utf-8")), dtype=torch.uint8)


def write(path: Path, tensors: dict[str, torch.Tensor], metadata: dict[str, str] | None = None) -> Path:
    header: dict = {"__metadata__": metadata or {"format": "pt"}}
    data = bytearray()
    for name, t in tensors.items():
        raw = t.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes() if t.numel() else b""
        header[name] = {"dtype": ST_DTYPES[t.dtype], "shape": list(t.shape), "data_offsets": [len(data), len(data) + len(raw)]}
        data += raw
    text = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(text)) + text + bytes(data))
    return path


def native(**changes: torch.Tensor) -> dict[str, torch.Tensor]:
    out = {name: torch.zeros(shape, dtype={"BF16": torch.bfloat16, "F32": torch.float32}[dtype])
           for name, (dtype, shape) in DEFAULT.items()}  # fmt: skip
    out.update(changes)
    return out


def detect(tmp_path: Path, tensors: dict[str, torch.Tensor], **kw) -> wf.WeightFormat:
    path = write(tmp_path / "w.safetensors", tensors, **kw)
    found = wf.detect_file(path, DEFAULT)
    assert found.structure() == DEFAULT  # every supported format decodes to the default structure
    return found


def f8(shape, dtype=torch.float8_e4m3fn) -> torch.Tensor:
    return torch.zeros(shape, dtype=dtype)


def test_the_default_dtypes_are_native(tmp_path: Path) -> None:
    found = detect(tmp_path, native())
    assert found.native and found.descriptor == "native BF16/F32" and not found.decodes


def test_comfy_int8_layers(tmp_path: Path) -> None:
    found = detect(tmp_path, native(**{
        "blocks.0.q.weight": torch.zeros(4, 256, dtype=torch.int8), "blocks.0.q.weight_scale": torch.ones(4, 1),
        "blocks.0.q.comfy_quant": blob(INT8)}))  # fmt: skip
    assert found.descriptor == "comfy int8_tensorwise convrot g256" and not found.native
    d = found.decodes["blocks.0.q.weight"]
    assert (d.kind, d.stored_dtype, d.dtype, d.scale, d.int8.convrot) == (wf.INT8, "I8", "BF16", "blocks.0.q.weight_scale", True)
    assert found.auxiliary == {"blocks.0.q.weight_scale", "blocks.0.q.comfy_quant"}


def test_comfy_fp8_layers_drop_their_activation_scale(tmp_path: Path) -> None:
    found = detect(tmp_path, native(**{
        "blocks.0.q.weight": f8((4, 256)), "blocks.0.q.weight_scale": torch.tensor(0.5),
        "blocks.0.q.input_scale": torch.tensor(1.0), "blocks.0.q.comfy_quant": blob({"format": "float8_e4m3fn"}),
        "blocks.0.k.weight": f8((4, 256), torch.float8_e5m2), "blocks.0.k.weight_scale": torch.tensor([2.0]),
        "blocks.0.k.comfy_quant": blob({"format": "float8_e5m2", "full_precision_matrix_mult": True})}))  # fmt: skip
    assert found.descriptor == "comfy float8_e4m3fn + comfy float8_e5m2"
    assert {d.kind for d in found.decodes.values()} == {wf.SCALED}
    assert "blocks.0.q.input_scale" in found.auxiliary


def test_comfy_legacy_scaled_fp8(tmp_path: Path) -> None:
    found = detect(tmp_path, native(**{
        "scaled_fp8": torch.zeros(2, dtype=torch.float8_e4m3fn),
        "blocks.0.q.weight": f8((4, 256)), "blocks.0.q.scale_weight": torch.tensor(0.25),
        "blocks.0.q.scale_input": torch.tensor(1.0)}))  # fmt: skip
    assert found.descriptor == "comfy scaled_fp8"
    assert found.decodes["blocks.0.q.weight"].scale == "blocks.0.q.scale_weight"
    assert found.markers == {"scaled_fp8"} and "blocks.0.q.scale_input" in found.auxiliary


def test_ltx_prequant_scaled_fp8(tmp_path: Path) -> None:
    found = detect(tmp_path, native(**{
        "blocks.0.q.weight": f8((4, 256)), "blocks.0.q.weight_scale": torch.tensor(0.5),
        "blocks.0.q.bias": f8((4,)), "blocks.0.q.bias_scale": torch.tensor(0.1),
        "blocks.0.q.input_scale": torch.tensor(1.0)}))  # fmt: skip
    assert found.descriptor == "prequant scaled fp8"
    assert found.decodes["blocks.0.q.bias"].scale == "blocks.0.q.bias_scale"


def test_plain_fp8_and_float_casts(tmp_path: Path) -> None:
    found = detect(tmp_path, native(**{
        "blocks.0.q.weight": f8((4, 256)), "blocks.0.k.weight": torch.zeros(4, 256, dtype=torch.float16),
        "norm.scale_shift_table": torch.zeros(2, 4, dtype=torch.bfloat16)}))  # fmt: skip
    assert found.descriptor == "BF16 cast to F32 + F16 cast to BF16 + plain F8_E4M3"
    assert {d.kind for d in found.decodes.values()} == {wf.CAST}


def test_digest_names_the_plan(tmp_path: Path) -> None:
    a = detect(tmp_path, native(**{"blocks.0.q.weight": f8((4, 256))}))
    b = detect(tmp_path, native(**{"blocks.0.k.weight": f8((4, 256))}))
    assert a.digest() == detect(tmp_path, native(**{"blocks.0.q.weight": f8((4, 256))})).digest()
    assert a.digest() != b.digest() and a.descriptor == b.descriptor


@pytest.mark.parametrize(
    ("tensors", "metadata", "message"),
    [
        ({"blocks.0.q.weight": torch.zeros(4, 128, dtype=torch.uint8), "blocks.0.q.weight_scale": torch.ones(1),
          "blocks.0.q.comfy_quant": blob({"format": "nvfp4"})}, None, "ComfyUI quantization format 'nvfp4' is not supported"),
        ({}, {"_quantization_metadata": "{}"}, "_quantization_metadata"),
        ({"blocks.0.q.weight": f8((4, 256)), "blocks.0.q.weight_scale": torch.ones(4, 1),
          "blocks.0.q.comfy_quant": blob({"format": "float8_e4m3fn"})}, None, "one float scale per tensor"),
        ({"blocks.0.q.weight": f8((4, 256), torch.float8_e5m2), "blocks.0.q.weight_scale": torch.tensor(1.0),
          "blocks.0.q.comfy_quant": blob({"format": "float8_e4m3fn"})}, None, "stored as F8_E4M3, not F8_E5M2"),
        ({"scaled_fp8": f8((2,)), "blocks.0.q.weight": f8((4, 256), torch.float8_e5m2),
          "blocks.0.q.scale_weight": torch.tensor(1.0)}, None, "stored as F8_E4M3, not F8_E5M2"),
        ({"scaled_fp8": f8((2,)), "blocks.0.q.weight": torch.zeros(4, 256, dtype=torch.int8),
          "blocks.0.q.weight_scale": torch.ones(4, 1), "blocks.0.q.comfy_quant": blob(INT8)}, None, "mixes"),
        ({"blocks.0.q.weight": torch.zeros(4, 256, dtype=torch.int8), "blocks.0.q.weight_scale": torch.ones(4, 1),
          "blocks.0.q.comfy_quant": blob(INT8), "blocks.0.q.input_scale": torch.ones(())}, None,
         "activation scale blocks.0.q.input_scale without a scaled FP8 weight"),
        ({"blocks.0.q.weight": f8((4, 256)), "blocks.0.q.weight_scale": torch.ones(1)}, None, "one float scale per tensor"),
        ({"blocks.0.q.foo_scale": torch.ones(())}, None, "of no supported format, e.g. blocks.0.q.foo_scale"),
        ({"blocks.0.q.weight": torch.zeros(4, 256, dtype=torch.int8), "blocks.0.q.weight_scale": torch.ones(4, 1),
          "blocks.0.q.comfy_quant": blob({**INT8, "convrot_groupsize": 64})}, None, "group size 64 is not supported"),
    ],  # fmt: skip
)
def test_formats_outside_the_table_are_refused_by_name(tmp_path: Path, tensors, metadata, message) -> None:
    path = write(tmp_path / "w.safetensors", native(**tensors), metadata)
    with pytest.raises(wf.UnsupportedFormat) as caught:
        wf.detect_file(path, DEFAULT)
    assert message in str(caught.value)


def test_integer_tensors_without_a_layer_config_stay_visible_to_the_structure_check(tmp_path: Path) -> None:
    path = write(tmp_path / "w.safetensors", native(**{"blocks.0.q.weight": torch.zeros(4, 256, dtype=torch.int8)}))
    found = wf.detect_file(path, DEFAULT, read_safetensors_header(path))
    assert found.structure()["blocks.0.q.weight"] == ("I8", (4, 256))  # overrides rejects it with the dtypes named
