"""ComfyUI INT8 (int8_tensorwise / ConvRot): the rotation, dequantization and layer configs.

Tiny synthetic tensors only. The reference quantizer below transcribes comfy-kitchen's writer
(``quantize_int8_convrot_weight``: rotate ``W_g @ H^T``, then row-wise absmax/127 INT8) so the
round trip checks the reader against the format's own definition.

Attribution: ``reference_quantize`` / ``regular_hadamard`` and the ``up_*`` functions with ``FIXED_LUT`` below are
transcribed from comfy-kitchen (https://github.com/Comfy-Org/comfy-kitchen), Copyright (c) 2025 Comfy Org, licensed
under the Apache License, Version 2.0 (a copy: ``docs/licenses/Apache-2.0.txt``): ``comfy_kitchen/tensor/int8_utils.py``
and ``backends/eager/quantization.py`` @ a0fd1b8497867730f791aff998fb6f2520b3e45b, ``tensor/w4a8_packed.py`` and
``backends/eager/w4a8_int8.py`` @ 6022b48b7e39fdd31f0124de268a8267af46d4e0. Changes: only the 4-bit path without
``correction`` is kept, the operand validation and the Hadamard cache are left out, the functions are renamed
(``up_`` prefix) and shortened, and the writer rounds to nearest (no stochastic rounding). Test code only; the app
does not import it (see THIRD_PARTY.md).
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


def test_the_writers_orig_dtype_and_per_row_are_read_but_change_nothing() -> None:
    """ComfyUI's quantizer writes them (the Owner's text encoder); no ComfyUI loader reads them."""
    conf = {**CONVROT, "orig_dtype": "torch.bfloat16", "per_row": True}
    spec = ci.parse_comfy_quant(json.dumps(conf).encode(), layer="x")
    assert spec == ci.QuantSpec("int8_tensorwise", True, 256, per_row=True)
    assert spec.describe() == ci.QuantSpec("int8_tensorwise", True, 256).describe()  # same plan, same identity


# --- refusal ------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("conf", "message"),
    [
        ({"format": "float8_e4m3fn"}, "format 'float8_e4m3fn' is not supported"),  # an FP8 layer is not INT8
        ({"format": "convrot_w4a4", "convrot_groupsize": 256}, "format 'convrot_w4a4' is not supported"),
        ({**CONVROT, "convrot_groupsize": 64}, "group size 64 is not supported"),
        ({**CONVROT, "orig_dtype": "bfloat16"}, "orig_dtype 'bfloat16' is not one of"),
        ({**CONVROT, "per_row": 1}, "per_row must be true or false"),
        ({**CONVROT, "per_tensor": True}, "unsupported key(s) per_tensor"),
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


# --- asym_w4a8_int8 -----------------------------------------------------------------------------
# An independent transcription of comfy-kitchen @ 6022b48b7e39fdd31f0124de268a8267af46d4e0, structure
# kept: tensor/w4a8_packed.py ``_FIXED_LUT`` / ``_unplane`` / ``_unpack_codes`` (4 bits) and
# backends/eager/w4a8_int8.py ``_dequant_int4_grouped_to_int8`` / ``_dequantize_w4a8_int8_weight_from_int8``
# / ``dequantize_w4a8_int8_weight`` (no correction), with tensor/int8_utils.py ``_build_hadamard`` /
# ``_rotate_weight`` as ``rotate_int8_convrot_weight`` calls them (Hadamard in the weight's dtype).

W4A8 = {"format": "asym_w4a8_int8", "group_size": 16, "convrot_groupsize": 256}
W4A8_SPEC = ci.QuantSpec("asym_w4a8_int8", True, 256, scale_group=16)
FIXED_LUT = (
    -0.980602, -0.794529, -0.638165, -0.500986, -0.377321, -0.263187, -0.155210, -0.050720,
    0.052541, 0.156985, 0.265284, 0.379533, 0.502636, 0.638953, 0.794876, 0.980671,
)  # fmt: skip


def up_unplane(packed: torch.Tensor, n: int, k: int, width: int) -> torch.Tensor:
    shifts = torch.arange(0, 8, width, device=packed.device, dtype=torch.int32)
    return (packed.unsqueeze(-1) >> shifts).bitwise_and_((1 << width) - 1).reshape(n, k)


def up_unpack_codes(qdata: torch.Tensor, k: int) -> torch.Tensor:
    n = qdata.shape[0]
    packed = qdata.view(torch.uint8).to(torch.int32)
    return up_unplane(packed[:, : k // 2], n, k, 4)


def up_dequant_int4_grouped_to_int8(qdata, s_rel, codebook, group_size) -> torch.Tensor:
    n = qdata.shape[0]
    k = s_rel.shape[1] * group_size
    groups = k // group_size
    quantized = up_unpack_codes(qdata, k)
    if codebook is not None:
        values = codebook.to(device=qdata.device, dtype=torch.float32)[quantized]
    else:
        values = quantized.float() - float(1 << (4 - 1))
    values = values.view(n, groups, group_size) * s_rel.float().unsqueeze(-1)
    return values.view(n, k).round().clamp_(-127, 127).to(torch.int8)


def up_build_hadamard(size: int, dtype: torch.dtype) -> torch.Tensor:
    h4 = torch.tensor([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]], dtype=dtype)
    h, current = h4, 4
    while current < size:
        h = torch.kron(h, h4)
        current *= 4
    return h / (size**0.5)


def up_rotate_weight(weight: torch.Tensor, h: torch.Tensor, group_size: int) -> torch.Tensor:
    out_f, in_f = weight.shape
    weight_grouped = weight.reshape(out_f, in_f // group_size, group_size)
    return torch.matmul(weight_grouped, h.T.to(dtype=weight.dtype, device=weight.device)).reshape(out_f, in_f)


def upstream_w4a8_dequantize(qdata, s_rel, s_channel, codebook, output_dtype, group_size=16, convrot_groupsize=256):
    int8_weight = up_dequant_int4_grouped_to_int8(qdata, s_rel, codebook, group_size)
    n, k = int8_weight.shape
    weight_rotated = int8_weight.float().view(n, k // group_size, group_size) * s_channel.float().view(n, 1, 1)
    weight_rotated = weight_rotated.view(n, k).to(output_dtype)
    h = up_build_hadamard(convrot_groupsize, dtype=weight_rotated.dtype)
    return up_rotate_weight(weight_rotated, h, convrot_groupsize).to(output_dtype)


@pytest.fixture
def w4a8_layer() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Packed codes [N, K/2], FP8 s_rel [N, K/16], s_channel [N], codebook [16] in the file's ranges."""
    g = torch.Generator().manual_seed(11)
    n, k = 40, 768
    qdata = torch.randint(-128, 128, (n, k // 2), generator=g, dtype=torch.int8)
    s_rel = (torch.rand(n, k // 16, generator=g) * 120 + 8).to(torch.float8_e4m3fn)
    s_channel = torch.rand(n, generator=g) * 2e-4 + 1e-5
    return qdata, s_rel, s_channel, torch.tensor(FIXED_LUT)


@pytest.mark.parametrize("with_codebook", [True, False])
def test_w4a8_float32_decode_is_upstreams_bit_for_bit(w4a8_layer, with_codebook: bool) -> None:
    qdata, s_rel, s_channel, codebook = w4a8_layer
    codebook = codebook if with_codebook else None
    want = upstream_w4a8_dequantize(qdata, s_rel, s_channel, codebook, torch.float32)
    got = ci.dequantize_w4a8(qdata, s_rel, s_channel, codebook, W4A8_SPEC, torch.float32)
    assert got.shape == (40, 768) and got.dtype == torch.float32
    assert torch.equal(got, want)
    chunked = ci.dequantize_w4a8(qdata, s_rel, s_channel, codebook, W4A8_SPEC, torch.float32, chunk_elements=7 * 768)
    assert torch.allclose(chunked, want, rtol=1e-6, atol=1e-9)  # rows are independent; BLAS blocking may differ


def test_w4a8_bf16_decode_rounds_once_and_stays_within_upstreams_bf16_error(w4a8_layer) -> None:
    """Upstream's eager bf16 dequantize rounds the rotated weight to bf16 BEFORE the un-rotation; the
    decoder rotates in float32 and rounds once. So it equals the float32 result rounded to bf16, and
    upstream's bf16 result differs from that by at most upstream's own extra rounding: per element
    |e| <= 2^-9 * ||W_rotated group||_2 (bf16 relative rounding of the input, preserved in L2 norm by the
    orthogonal H) plus one bf16 rounding of the output (2^-8 relative)."""
    qdata, s_rel, s_channel, codebook = w4a8_layer
    exact = upstream_w4a8_dequantize(qdata, s_rel, s_channel, codebook, torch.float32)
    got = ci.dequantize_w4a8(qdata, s_rel, s_channel, codebook, W4A8_SPEC, torch.bfloat16)
    assert got.dtype == torch.bfloat16 and torch.equal(got, exact.to(torch.bfloat16))
    upstream = upstream_w4a8_dequantize(qdata, s_rel, s_channel, codebook, torch.bfloat16)
    rotated = up_dequant_int4_grouped_to_int8(qdata, s_rel, codebook, 16).float() * s_channel.view(40, 1)
    group_norm = rotated.view(40, 3, 256).norm(dim=-1, keepdim=True).expand(40, 3, 256).reshape(40, 768)
    bound = 2**-9 * group_norm + 2**-8 * exact.abs()
    assert torch.all((upstream.float() - exact).abs() <= bound)
    assert torch.all((got.float() - exact).abs() <= 2**-8 * exact.abs())


def test_w4a8_nibbles_codes_and_scales_land_where_comfy_kitchen_puts_them() -> None:
    """Byte j holds column 2j in its low nibble and 2j+1 in its high nibble; un-rotating the decode
    (``W @ H``, H orthogonal and symmetric) gives back ``round(level * s_rel) * s_channel``."""
    qdata = torch.zeros(2, 128, dtype=torch.int8)
    qdata[0, 0] = 0x21  # codes 1, 2 -> uniform levels -7, -6
    qdata[1, 5] = -16  # byte 0xF0: codes 0, 15 at columns 10, 11 -> levels -8, 7
    s_rel = torch.full((2, 16), 2.0).to(torch.float8_e4m3fn)
    s_rel[1, 0] = 0.5  # columns 0..15 of row 1: code 8 -> 0, codes 0/15 -> round(-4), round(3.5) = -4, 4
    s_channel = torch.tensor([0.25, 1.0])
    got = ci.dequantize_w4a8(qdata, s_rel, s_channel, None, W4A8_SPEC, torch.float32)
    rotated = (got.view(2, 1, 256) @ ci.hadamard(256)).view(2, 256)
    want = torch.full((2, 256), -16.0)  # code 0 everywhere else: (0 - 8) * 2.0
    want[0, :2] = torch.tensor([-14.0, -12.0])
    want[0] *= 0.25
    want[1, :16] = -4.0  # code 0 at 0.5: round(-4.0)
    want[1, 10:12] = torch.tensor([-4.0, 4.0])  # round(-8 * 0.5), round(7 * 0.5) = round(3.5) -> 4 (half to even)
    assert torch.allclose(rotated, want, atol=1e-4)


def test_w4a8_round_trip_with_a_simple_writer_recovers_the_weight() -> None:
    """Quantize like comfy-kitchen's writer (rotate per 256 group, group-of-16 absmax over the codebook,
    s_channel = row absmax / 127, FP8 s_rel, nearest level), then decode: the original comes back to
    4-bit accuracy, and only with the rotation and the documented nibble order."""
    g = torch.Generator().manual_seed(5)
    n, k = 24, 512
    w = torch.randn(n, k, generator=g) * 0.02
    rotated = (w.view(n, 2, 256) @ ci.hadamard(256).T).view(n, k)
    group_scale = rotated.view(n, 32, 16).abs().amax(-1)
    s_channel = (group_scale.amax(-1) / 127.0).float()
    s_rel = (group_scale / s_channel.unsqueeze(1)).to(torch.float8_e4m3fn)
    lut = torch.tensor(FIXED_LUT)
    scale = (s_rel.float() * s_channel.unsqueeze(1)).unsqueeze(-1)
    codes = ((rotated.view(n, 32, 16) / scale).unsqueeze(-1) - lut).abs().argmin(-1).view(n, k)
    packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).to(torch.uint8).view(torch.int8)
    got = ci.dequantize_w4a8(packed, s_rel, s_channel, lut, W4A8_SPEC, torch.float32)
    assert cosine(got, w) > 0.99
    swapped = (codes[:, 1::2] | (codes[:, 0::2] << 4)).to(torch.uint8).view(torch.int8)
    assert cosine(ci.dequantize_w4a8(swapped, s_rel, s_channel, lut, W4A8_SPEC, torch.float32), w) < 0.5
    unrotated = (got.view(n, 2, 256) @ ci.hadamard(256)).view(n, k)  # the stored basis, not the weight's
    assert abs(cosine(unrotated, w)) < 0.2


def test_w4a8_decode_refuses_operands_that_do_not_fit(w4a8_layer) -> None:
    qdata, s_rel, s_channel, codebook = w4a8_layer
    with pytest.raises(ValueError, match="s_rel"):
        ci.dequantize_w4a8(qdata, s_rel[:, :10], s_channel, codebook, W4A8_SPEC, torch.float32)
    with pytest.raises(ValueError, match="s_channel"):
        ci.dequantize_w4a8(qdata, s_rel, s_channel[:5], codebook, W4A8_SPEC, torch.float32)
    with pytest.raises(ValueError, match="16 levels"):
        ci.dequantize_w4a8(qdata, s_rel, s_channel, codebook[:8], W4A8_SPEC, torch.float32)
    with pytest.raises(ValueError, match="packed int8"):
        ci.dequantize_w4a8(qdata.float(), s_rel, s_channel, codebook, W4A8_SPEC, torch.float32)
    with pytest.raises(ValueError, match="not an asym_w4a8_int8 spec"):
        ci.dequantize_w4a8(qdata, s_rel, s_channel, codebook, ci.QuantSpec("int8_tensorwise", True, 256), torch.float32)


def test_w4a8_layer_configs() -> None:
    assert ci.w4a8_spec(W4A8, layer="x") == W4A8_SPEC
    assert W4A8_SPEC.describe() == "asym_w4a8_int8 g16 convrot g256"
    nested = {"format": "asym_w4a8_int8", "params": {"group_size": 16, "convrot_groupsize": 256}}
    assert ci.w4a8_spec(nested, layer="x") == W4A8_SPEC
    assert ci.w4a8_spec({"format": "asym_w4a8_int8"}, layer="x") == W4A8_SPEC  # comfy/ops.py defaults 16 / 256
    for conf, message in (
        ({**W4A8, "group_size": 32}, "group size 32 is not supported"),
        ({**W4A8, "convrot_groupsize": 64}, "ConvRot group size 64 is not supported"),
        ({**W4A8, "group_size": True}, "group size True is not supported"),
        ({**W4A8, "convrot": True}, "unsupported key(s) convrot"),
        ({**W4A8, "params": []}, "params is not an object"),
        ({"format": "w6a8_int8"}, "is not 'asym_w4a8_int8'"),
    ):
        with pytest.raises(ci.ComfyQuantRefused, match="a: ") as caught:
            ci.w4a8_spec(conf, layer="a")
        assert message in str(caught.value)
