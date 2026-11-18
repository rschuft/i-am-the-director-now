"""ComfyUI INT8 (int8_tensorwise / ConvRot) checkpoints: detection, refusal, dequantization.

Tiny synthetic tensors only. The reference quantizer below transcribes comfy-kitchen's writer
(``quantize_int8_convrot_weight``: rotate ``W_g @ H^T``, then row-wise absmax/127 INT8) so the
round trip checks the reader against the format's own definition.
"""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path

import pytest
import torch

from i_am_the_director_now.models import comfy_int8 as ci
from i_am_the_director_now.models.formats import read_safetensors_header

H4 = torch.tensor([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]], dtype=torch.float32)
CONVROT = {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256}
DTYPES = {torch.int8: "I8", torch.uint8: "U8", torch.float32: "F32", torch.bfloat16: "BF16"}


def regular_hadamard(size: int) -> torch.Tensor:
    h = H4
    while h.shape[0] < size:
        h = torch.kron(h, H4)
    return h / math.sqrt(size)


def reference_quantize(w: torch.Tensor, group: int = 256) -> tuple[torch.Tensor, torch.Tensor]:
    out_f, in_f = w.shape
    rot = (w.reshape(out_f, in_f // group, group) @ regular_hadamard(group).T).reshape(out_f, in_f)
    scale = (rot.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-30)
    return (rot / scale).round().clamp(-128, 127).to(torch.int8), scale


def blob(conf: dict) -> torch.Tensor:
    return torch.tensor(list(json.dumps(conf).encode("utf-8")), dtype=torch.uint8)


def write_safetensors(path: Path, tensors: dict[str, torch.Tensor], metadata: dict[str, str] | None = None) -> Path:
    header: dict = {"__metadata__": metadata} if metadata else {}
    data = bytearray()
    for name, t in tensors.items():
        raw = t.contiguous().view(torch.uint8).numpy().tobytes() if t.numel() else b""
        header[name] = {"dtype": DTYPES[t.dtype], "shape": list(t.shape), "data_offsets": [len(data), len(data) + len(raw)]}
        data += raw
    text = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(text)) + text + bytes(data))
    return path


def read_tensor(path: Path, name: str) -> torch.Tensor:
    header = read_safetensors_header(path)
    info = header.tensors[name]
    with open(path, "rb") as handle:
        handle.seek(8 + header.header_bytes + info.start)
        raw = bytearray(handle.read(info.end - info.start))
    dtype = {v: k for k, v in DTYPES.items()}[info.dtype]
    return torch.frombuffer(raw, dtype=dtype).reshape(info.shape)


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return torch.nn.functional.cosine_similarity(a.flatten().double(), b.flatten().double(), dim=0).item()


@pytest.fixture
def weights() -> torch.Tensor:
    return torch.randn(37, 512, generator=torch.Generator().manual_seed(7))


def quantized_checkpoint(path: Path, w: torch.Tensor, conf: dict | None = None) -> Path:
    q, s = reference_quantize(w)
    return write_safetensors(
        path,
        {
            "emb.weight": torch.arange(80, dtype=torch.float32).reshape(10, 8).to(torch.bfloat16),
            "a.weight": q,
            "a.weight_scale": s,
            "a.comfy_quant": blob(conf or CONVROT),
            "a.bias": torch.ones(w.shape[0], dtype=torch.bfloat16),
            "norm.weight": torch.ones(w.shape[1]),
        },
        {"format": "pt"},
    )


DEFAULT_STRUCTURE = {
    "emb.weight": ("BF16", (10, 8)),
    "a.weight": ("BF16", (37, 512)),
    "a.bias": ("BF16", (37,)),
    "norm.weight": ("F32", (512,)),
}


# --- the rotation -----------------------------------------------------------------------------


def test_hadamard_is_comfy_kitchens_regular_matrix() -> None:
    assert torch.equal(ci.hadamard(16), torch.kron(H4, H4) / 4)
    h = ci.hadamard(256)
    assert torch.equal(h, h.T)  # symmetric: the writer's rotation is its own inverse
    assert torch.allclose(h @ h.T, torch.eye(256), atol=1e-6)
    assert set(h.abs().unique().tolist()) == {1 / 16}
    for size in (2, 8, 32, 128, 255):
        with pytest.raises(ValueError, match="power of 4"):
            ci.hadamard(size)


def test_convrot_round_trip_matches_the_original_within_int8_error(weights: torch.Tensor) -> None:
    q, s = reference_quantize(weights)
    spec = ci.QuantSpec("int8_tensorwise", True, 256)
    got = ci.dequantize(q, s, spec, torch.float32)
    assert got.shape == weights.shape and got.dtype == torch.float32
    # Rounding error is at most s/2 per rotated element; H is orthogonal, so per row
    # ||W_hat - W|| <= sqrt(in) * s / 2.
    row_error = (got - weights).norm(dim=1)
    assert torch.all(row_error <= math.sqrt(weights.shape[1]) * s.squeeze(1) / 2 * (1 + 1e-5))
    assert cosine(got, weights) > 0.9999
    # The rotation is what makes it right: plain q*s or a Sylvester Hadamard decorrelates.
    assert abs(cosine(q.float() * s, weights)) < 0.2
    sylvester = torch.tensor([[1.0]])
    while sylvester.shape[0] < 256:
        sylvester = torch.kron(sylvester, torch.tensor([[1.0, 1.0], [1.0, -1.0]]))
    wrong = ((q.float() * s).reshape(37, 2, 256) @ (sylvester / 16).T).reshape(37, 512)
    assert abs(cosine(wrong, weights)) < 0.2


def test_dequantize_chunks_dtype_and_scalar_scale(weights: torch.Tensor) -> None:
    q, s = reference_quantize(weights)
    spec = ci.QuantSpec("int8_tensorwise", True, 256)
    whole = ci.dequantize(q, s, spec, torch.float32)
    chunked = ci.dequantize(q, s, spec, torch.float32, chunk_elements=3 * 512)
    assert torch.allclose(whole, chunked, rtol=1e-5, atol=1e-5)  # BLAS blocking differs per chunk shape
    assert torch.allclose(ci.dequantize(q, s.squeeze(1), spec, torch.float32), whole, rtol=1e-5, atol=1e-5)
    bf16 = ci.dequantize(q, s, spec, torch.bfloat16)
    assert bf16.dtype == torch.bfloat16 and torch.equal(bf16, whole.to(torch.bfloat16))
    plain = ci.QuantSpec("int8_tensorwise", False, None)
    assert torch.equal(ci.dequantize(q, torch.tensor(0.5), plain, torch.float32), q.float() * 0.5)
    with pytest.raises(ValueError, match="int8"):
        ci.dequantize(q.float(), s, spec, torch.float32)
    with pytest.raises(ValueError, match="does not fit"):
        ci.dequantize(q, s[:5], spec, torch.float32)
    with pytest.raises(ValueError, match="group size"):
        ci.dequantize(q[:, :300], s, spec, torch.float32)


# --- detection and the default structure -----------------------------------------------------------


def test_detect_reads_layers_and_maps_to_the_default_structure(tmp_path: Path, weights: torch.Tensor) -> None:
    path = quantized_checkpoint(tmp_path / "int8.safetensors", weights)
    found = ci.detect(path)
    assert found is not None
    assert set(found.quantized) == {"a.weight"}
    layer = found.quantized["a.weight"]
    assert (layer.scale, layer.config, layer.spec) == ("a.weight_scale", "a.comfy_quant", ci.QuantSpec("int8_tensorwise", True, 256))
    assert found.auxiliary == {"a.weight_scale", "a.comfy_quant"}
    assert set(found.model_names()) == set(DEFAULT_STRUCTURE)
    assert found.formats == ("int8_tensorwise convrot g256",)
    assert found.structure_diff(DEFAULT_STRUCTURE) == ""
    # The stored tensors dequantize to the original weight.
    got = ci.dequantize(read_tensor(path, "a.weight"), read_tensor(path, "a.weight_scale"), layer.spec, torch.bfloat16)
    assert cosine(got.float(), weights) > 0.9999


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"norm.weight": ("BF16", (512,))}, "norm.weight has dtype F32 where the default has BF16"),
        ({"a.bias": ("BF16", (36,))}, "another shape, e.g. a.bias"),
        ({"extra.weight": ("BF16", (1,))}, "1 expected tensor(s) missing (e.g. extra.weight)"),
        ({"a.weight": ("I32", (37, 512))}, "a.weight is quantized, but the default stores it as I32"),
    ],
)
def test_structure_diff_names_the_mismatch(tmp_path: Path, weights: torch.Tensor, change: dict, message: str) -> None:
    found = ci.detect(quantized_checkpoint(tmp_path / "int8.safetensors", weights))
    assert found is not None
    assert message in found.structure_diff({**DEFAULT_STRUCTURE, **change})


def test_plain_checkpoint_is_not_comfy_int8(tmp_path: Path) -> None:
    path = write_safetensors(tmp_path / "plain.safetensors", {"a.weight": torch.zeros(4, 4, dtype=torch.bfloat16)})
    assert ci.detect(path) is None


def test_params_nested_config_and_plain_int8_are_read() -> None:
    nested = {"format": "int8_tensorwise", "params": {"convrot": True, "convrot_groupsize": 256}}
    assert ci.parse_comfy_quant(json.dumps(nested).encode(), layer="x") == ci.QuantSpec("int8_tensorwise", True, 256)
    plain = {"format": "int8_tensorwise", "full_precision_matrix_mult": False}
    assert ci.parse_comfy_quant(json.dumps(plain).encode(), layer="x") == ci.QuantSpec("int8_tensorwise", False, None)


# --- refusal ------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("conf", "message"),
    [
        ({"format": "float8_e4m3fn"}, "format 'float8_e4m3fn' is not supported"),
        ({"format": "convrot_w4a4", "convrot_groupsize": 256}, "format 'convrot_w4a4' is not supported"),
        ({**CONVROT, "convrot_groupsize": 64}, "group size 64 is not supported"),
        ({**CONVROT, "orig_dtype": "bfloat16"}, "unsupported key(s) orig_dtype"),
        ({**CONVROT, "convrot": "yes"}, "convrot must be true or false"),
        ([1, 2], "not a JSON object"),
    ],
)
def test_other_comfy_quant_configs_are_refused(tmp_path: Path, weights: torch.Tensor, conf, message: str) -> None:
    path = quantized_checkpoint(tmp_path / "x.safetensors", weights, conf)
    with pytest.raises(ci.ComfyQuantRefused, match="a: ") as caught:
        ci.detect(path)
    assert message in str(caught.value)


def test_not_json_is_refused() -> None:
    with pytest.raises(ci.ComfyQuantRefused, match="not a JSON layer config"):
        ci.parse_comfy_quant(b"\xff{", layer="a")


@pytest.mark.parametrize(
    ("tensors", "message"),
    [
        ({"a.weight": torch.zeros(4, 256, dtype=torch.bfloat16), "a.weight_scale": torch.ones(4, 1)}, "I8 [out, in]"),
        ({"a.weight": torch.zeros(4, 256, dtype=torch.int8), "a.weight_scale": torch.ones(4)}, "[4, 1] or scalar scale"),
        ({"a.weight": torch.zeros(4, 300, dtype=torch.int8), "a.weight_scale": torch.ones(4, 1)}, "not a multiple of the ConvRot group size"),
        ({"a.weight": torch.zeros(4, 256, dtype=torch.int8)}, "without .weight and .weight_scale"),
        ({"a.weight": torch.zeros(4, 256, dtype=torch.int8), "a.weight_scale": torch.ones(4, 1),
          "b.weight": torch.zeros(2, 2, dtype=torch.int8)}, "without a comfy_quant config, e.g. b.weight"),
    ],
)  # fmt: skip
def test_malformed_quantized_layers_are_refused(tmp_path: Path, tensors: dict, message: str) -> None:
    path = write_safetensors(tmp_path / "x.safetensors", {**tensors, "a.comfy_quant": blob(CONVROT)})
    with pytest.raises(ci.ComfyQuantRefused) as caught:
        ci.detect(path)
    assert message in str(caught.value)
