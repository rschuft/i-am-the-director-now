"""ComfyUI INT8 (int8_tensorwise / ConvRot): the rotation, dequantization and layer configs.

Tiny synthetic tensors only. The reference quantizer below transcribes comfy-kitchen's writer
(``quantize_int8_convrot_weight``: rotate ``W_g @ H^T``, then row-wise absmax/127 INT8) so the
round trip checks the reader against the format's own definition.
"""

from __future__ import annotations

import json
import math

import pytest
import torch

from i_am_the_director_now.models import comfy_int8 as ci

H4 = torch.tensor([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]], dtype=torch.float32)
CONVROT = {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256}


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


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return torch.nn.functional.cosine_similarity(a.flatten().double(), b.flatten().double(), dim=0).item()


@pytest.fixture
def weights() -> torch.Tensor:
    return torch.randn(37, 512, generator=torch.Generator().manual_seed(7))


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


# --- layer configs ------------------------------------------------------------------------------


def test_params_nested_config_and_plain_int8_are_read() -> None:
    nested = {"format": "int8_tensorwise", "params": {"convrot": True, "convrot_groupsize": 256}}
    assert ci.parse_comfy_quant(json.dumps(nested).encode(), layer="x") == ci.QuantSpec("int8_tensorwise", True, 256)
    plain = {"format": "int8_tensorwise", "full_precision_matrix_mult": False}
    assert ci.parse_comfy_quant(json.dumps(plain).encode(), layer="x") == ci.QuantSpec("int8_tensorwise", False, None)


# --- refusal ------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("conf", "message"),
    [
        ({"format": "float8_e4m3fn"}, "format 'float8_e4m3fn' is not supported"),  # an FP8 layer is not INT8
        ({"format": "convrot_w4a4", "convrot_groupsize": 256}, "format 'convrot_w4a4' is not supported"),
        ({**CONVROT, "convrot_groupsize": 64}, "group size 64 is not supported"),
        ({**CONVROT, "orig_dtype": "bfloat16"}, "unsupported key(s) orig_dtype"),
        ({**CONVROT, "convrot": "yes"}, "convrot must be true or false"),
        ([1, 2], "not a JSON object"),
    ],
)
def test_other_comfy_quant_configs_are_refused(conf, message: str) -> None:
    with pytest.raises(ci.ComfyQuantRefused, match="a: ") as caught:
        ci.parse_comfy_quant(json.dumps(conf).encode(), layer="a")
    assert message in str(caught.value)


def test_not_json_is_refused() -> None:
    with pytest.raises(ci.ComfyQuantRefused, match="not a JSON layer config"):
        ci.parse_comfy_quant(bytes([0xFF]) + b"{", layer="a")
