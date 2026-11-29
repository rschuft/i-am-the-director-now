"""S14: NVFP4 detection (both layouts seen on this machine), dequantization against the layout's definition, and
LoRAs applied at run time equal to the dequantized weight plus the LoRA delta. Tiny synthetic files and tensors."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from i_am_the_director_now.inference import nvfp4
from i_am_the_director_now.models import weight_formats as wf
from tests.unit import nvfp4_writer as writer
from tests.unit.test_weight_formats import DEFAULT, INT8, blob, f8, native, write


def nvfp4_layer(stem: str = "blocks.0.q", *, n: int = 4, k: int = 256, comfy: bool = True, input_scale: bool = False,
                scale_shape=None, scale_dtype=torch.float8_e4m3fn) -> dict[str, torch.Tensor]:  # fmt: skip
    rows, cols = wf.nvfp4_scale_shape(n, k)
    out = {f"{stem}.weight": torch.zeros(n, k // 2, dtype=torch.uint8),
           f"{stem}.weight_scale": torch.zeros(scale_shape or (rows, cols), dtype=scale_dtype),
           f"{stem}.weight_scale_2": torch.tensor(1.0)}  # fmt: skip
    if comfy:
        out[f"{stem}.comfy_quant"] = blob({"format": "nvfp4"})
    if input_scale:
        out[f"{stem}.input_scale"] = torch.tensor(1.0)
    return out


def detect(tmp_path: Path, tensors, metadata=None) -> wf.WeightFormat:
    found = wf.detect_file(write(tmp_path / "w.safetensors", native(**tensors), metadata), DEFAULT)
    assert found.structure() == DEFAULT  # an NVFP4 layer still stands for the default's tensor
    return found


# --- detection -------------------------------------------------------------------------------------


def test_comfy_nvfp4_layers_are_kept(tmp_path: Path) -> None:
    """The Owner's ComfyUI file: comfy_quant blobs; here mixed with an INT8 layer as his file is."""
    found = detect(tmp_path, {**nvfp4_layer(), "blocks.0.k.weight": torch.zeros(4, 256, dtype=torch.int8),
                              "blocks.0.k.weight_scale": torch.ones(4, 1), "blocks.0.k.comfy_quant": blob(INT8)})
    assert found.descriptor == "comfy int8_tensorwise convrot g256 + comfy nvfp4"
    d = found.decodes["blocks.0.q.weight"]
    assert (d.kind, d.kept, d.stored_dtype, d.dtype, d.shape) == (wf.NVFP4, True, "U8", "BF16", (4, 256))
    assert (d.scale, d.scale_2) == ("blocks.0.q.weight_scale", "blocks.0.q.weight_scale_2")
    assert found.kept == ("blocks.0.q.weight",) and wf.kept_layers(found) == ("blocks.0.q",)
    assert {"blocks.0.q.weight_scale", "blocks.0.q.weight_scale_2", "blocks.0.q.comfy_quant"} <= found.auxiliary
    assert wf.plain_words(found.descriptor) == ("INT8 (ComfyUI int8_tensorwise), expanded at load + NVFP4 4-bit "
                                                "(ComfyUI nvfp4), kept 4-bit in memory")  # fmt: skip


def test_the_official_layout_configured_in_the_header_alone(tmp_path: Path) -> None:
    """Lightricks' file: no blobs, ``_quantization_metadata`` names every layer, a calibrated input_scale each."""
    header = {"format_version": "1.0", "layers": {"blocks.0.q": {"format": "nvfp4"}, "blocks.0.k": {"format": "nvfp4"}}}
    found = detect(tmp_path, {**nvfp4_layer(comfy=False, input_scale=True),
                              **nvfp4_layer("blocks.0.k", comfy=False, input_scale=True)},
                   {"_quantization_metadata": json.dumps(header)})  # fmt: skip
    assert found.descriptor == "comfy nvfp4 (header config)"
    assert wf.kept_layers(found) == ("blocks.0.k", "blocks.0.q")
    assert {"blocks.0.q.input_scale", "blocks.0.k.input_scale"} <= found.auxiliary  # activations stay BF16
    assert "Lightricks' official file" in wf.plain_words(found.descriptor)


def test_the_ltx_core_prequant_layout_without_any_config(tmp_path: Path) -> None:
    found = detect(tmp_path, nvfp4_layer(comfy=False, input_scale=True))
    assert found.descriptor == "prequant nvfp4" and found.kept == ("blocks.0.q.weight",)


def test_a_header_only_config_reads_like_comfyui_for_int8_too(tmp_path: Path) -> None:
    header = {"format_version": "1.0", "layers": {"blocks.0.q": INT8}}
    found = detect(tmp_path, {"blocks.0.q.weight": torch.zeros(4, 256, dtype=torch.int8),
                              "blocks.0.q.weight_scale": torch.ones(4, 1)}, {"_quantization_metadata": json.dumps(header)})
    assert found.descriptor == "comfy int8_tensorwise convrot g256" and found.kept == ()


def test_the_scale_shape_follows_the_tiles() -> None:
    assert wf.nvfp4_scale_shape(4, 256) == (128, 16)
    assert wf.nvfp4_scale_shape(16384, 4096) == (16384, 256)
    assert wf.nvfp4_scale_shape(40, 48) == (128, 4)


@pytest.mark.parametrize(
    ("tensors", "message"),
    [
        (nvfp4_layer(scale_shape=(4, 16)), "expected F8_E4M3 [128, 16]"),
        (nvfp4_layer(scale_dtype=torch.uint8), "expected F8_E4M3 [128, 16]"),
        ({**nvfp4_layer(), "blocks.0.q.weight_scale_2": torch.ones(4)}, "one F32 per-tensor scale"),
        ({**nvfp4_layer(), "blocks.0.q.weight": torch.zeros(4, 128, dtype=torch.int8)}, "weights are U8 [out, in/2]"),
        ({k: v for k, v in nvfp4_layer().items() if not k.endswith("scale_2")}, "needs blocks.0.q.weight"),
        ({**nvfp4_layer(), "blocks.0.q.comfy_quant": blob({"format": "nvfp4", "block": 32})}, "unsupported key(s) block"),
        ({**nvfp4_layer(), "blocks.0.q.input_scale": torch.ones(2)}, "is not one float"),
        ({"blocks.0.k.weight_scale_2": torch.tensor(1.0)}, "blocks.0.k: prequant nvfp4 needs blocks.0.k.weight"),
    ],  # fmt: skip
)
def test_nvfp4_layers_outside_the_layout_are_refused_by_name(tmp_path: Path, tensors, message) -> None:
    with pytest.raises(wf.UnsupportedFormat) as caught:
        wf.detect_file(write(tmp_path / "w.safetensors", native(**tensors)), DEFAULT)
    assert message in str(caught.value)


def test_other_formats_keep_their_descriptors_and_plan(tmp_path: Path) -> None:
    """Adding NVFP4 changed no other format's plan (its digest names the loader stage)."""
    found = detect(tmp_path, {"blocks.0.q.weight": f8((4, 256)), "blocks.0.q.weight_scale": torch.tensor(0.5)})
    assert found.descriptor == "prequant scaled fp8" and found.kept == ()
    assert wf.DECODER_VERSION == "1"
    assert wf.plain_words("native BF16/F32") == "read as stored (BF16/F32)"
    assert wf.plain_words("plain F8_E4M3") == "FP8 e4m3"


# --- dequantization ---------------------------------------------------------------------------------


@pytest.mark.parametrize(("n", "k"), [(4, 32), (40, 48), (130, 64)])
def test_dequantize_matches_the_layout_definition(n: int, k: int) -> None:
    g = torch.Generator().manual_seed(n * 1000 + k)
    w = torch.randn(n, k, generator=g) * torch.logspace(-3, 0, n).unsqueeze(1)  # rows of very different sizes
    packed, tiled, ts = writer.quantize(w)
    want = writer.reference_dequantize(packed, tiled, ts)
    plain = nvfp4.unswizzle(tiled, n, k // 16)
    got = nvfp4.dequantize(packed, plain, ts, torch.float32, chunk_elements=k * 3)  # several chunks
    assert torch.equal(got, want)
    assert torch.equal(nvfp4.dequantize(packed, plain, ts, torch.bfloat16), want.to(torch.bfloat16))
    rel = float((want - w).norm() / w.norm())
    assert rel < 0.2  # an NVFP4 round trip, not noise


def test_unswizzle_inverts_the_tiles_and_refuses_other_shapes() -> None:
    plain = torch.arange(40 * 3, dtype=torch.uint8).view(40, 3).view(torch.float8_e4m3fn)
    tiled = writer.swizzle(plain)
    assert torch.equal(nvfp4.unswizzle(tiled, 40, 3).view(torch.uint8), plain.view(torch.uint8))
    with pytest.raises(ValueError, match="not the tiles"):
        nvfp4.unswizzle(plain, 40, 3)


def test_kept_tensors_and_their_projection_agree() -> None:
    packed, tiled, ts = writer.quantize(torch.randn(8, 64, generator=torch.Generator().manual_seed(2)))
    got = nvfp4.kept_tensors("x", packed, tiled, ts)
    meta = nvfp4.kept_meta("x", 8, 64)
    assert {k: (v.dtype, tuple(v.shape)) for k, v in got.items()} == {k: (v.dtype, tuple(v.shape)) for k, v in meta.items()}
    assert got["x.packed_weight"] is packed  # the stored bytes, as stored


def test_the_linear_expands_its_weight_at_use() -> None:
    g = torch.Generator().manual_seed(5)
    w, bias = torch.randn(8, 64, generator=g), torch.randn(8, generator=g)
    packed, tiled, ts = writer.quantize(w)
    layer = nvfp4.Nvfp4Linear(64, 8, torch.nn.Parameter(bias, requires_grad=False))
    with torch.no_grad():
        layer.packed_weight.copy_(packed)
        layer.block_scale.copy_(nvfp4.unswizzle(tiled, 8, 4))
        layer.tensor_scale.copy_(ts)
    x = torch.randn(3, 64, generator=g)
    want = torch.nn.functional.linear(x, writer.reference_dequantize(packed, tiled, ts), bias)
    assert torch.allclose(layer(x), want, atol=1e-6)
    assert not isinstance(layer, torch.nn.Linear)  # no recipe op retypes it


# --- LoRAs at run time ------------------------------------------------------------------------------


def lora_file(path: Path, layers: dict[str, tuple[int, int]], rank: int, seed: int, *, alpha: float | None = None,
              comfy_names: bool = False) -> Path:  # fmt: skip
    g = torch.Generator().manual_seed(seed)
    tensors = {}
    for name, (n, k) in layers.items():
        down, up = (".lora_down.weight", ".lora_up.weight") if comfy_names else (".lora_A.weight", ".lora_B.weight")
        tensors[f"diffusion_model.{name}{down}"] = torch.randn(rank, k, generator=g).to(torch.bfloat16)
        tensors[f"diffusion_model.{name}{up}"] = torch.randn(n, rank, generator=g).to(torch.bfloat16)
        if alpha is not None:
            tensors[f"diffusion_model.{name}.alpha"] = torch.tensor(alpha)
    return write(path, tensors, {"format": "pt"})


def test_runtime_lora_equals_the_dequantized_weight_plus_the_delta(tmp_path: Path) -> None:
    g = torch.Generator().manual_seed(7)
    w = torch.randn(16, 64, generator=g)
    packed, tiled, ts = writer.quantize(w)
    a = lora_file(tmp_path / "a.safetensors", {"blocks.0.q": (16, 64)}, 4, 1, alpha=2.0)
    b = lora_file(tmp_path / "b.safetensors", {"blocks.0.q": (16, 64), "elsewhere.x": (16, 64)}, 2, 2, comfy_names=True)
    loras = [SimpleNamespace(path=a, strength=0.75), SimpleNamespace(path=b, strength=1.5),
             SimpleNamespace(path=b, strength=0)]  # strength 0: left out
    factors = nvfp4.load_runtime_factors(loras, dtype=torch.float32, pin=False)
    assert set(factors) == {"blocks.0.q", "elsewhere.x"} and factors["blocks.0.q"].a.shape == (6, 64)

    model = torch.nn.Module()
    model.transformer_blocks = torch.nn.ModuleList()
    model.blocks = torch.nn.ModuleList([torch.nn.Module()])
    model.blocks[0].q = nvfp4.Nvfp4Linear(64, 16, None)
    with torch.no_grad():
        model.blocks[0].q.packed_weight.copy_(packed)
        model.blocks[0].q.block_scale.copy_(nvfp4.unswizzle(tiled, 16, 4))
        model.blocks[0].q.tensor_scale.copy_(ts)
    op = nvfp4.runtime_lora_op(factors, ["a", "b"])
    assert op.matcher(model)
    op.mutator(model)  # "elsewhere.x" is not in the model: skipped, as upstream's binder skips it

    # The fused value upstream's fuser would compute: sum of (B * strength) @ A, alpha / rank folded into B.
    pa, pb = nvfp4.lora_pairs(a, 1.0)["blocks.0.q"], nvfp4.lora_pairs(b, 1.0)["blocks.0.q"]
    delta = (pa[1] * 0.75) @ pa[0] + (pb[1] * 1.5) @ pb[0]
    ref_a = lora_file(tmp_path / "ref.safetensors", {"blocks.0.q": (16, 64)}, 4, 1)  # same draws, no alpha
    assert torch.allclose(nvfp4.lora_pairs(ref_a, 1.0)["blocks.0.q"][1] * (2.0 / 4), pa[1])  # alpha / rank folded
    x = torch.randn(5, 64, generator=g)
    want = torch.nn.functional.linear(x, writer.reference_dequantize(packed, tiled, ts) + delta)
    assert torch.allclose(model.blocks[0].q(x), want, rtol=1e-4, atol=1e-4)


def test_runtime_lora_refuses_factors_that_do_not_fit(tmp_path: Path) -> None:
    path = lora_file(tmp_path / "a.safetensors", {"blocks.0.q": (16, 32)}, 2, 1)
    factors = nvfp4.load_runtime_factors([SimpleNamespace(path=path, strength=1.0)], pin=False)
    model = torch.nn.Module()
    model.transformer_blocks = torch.nn.ModuleList()
    model.blocks = torch.nn.ModuleList([torch.nn.Module()])
    model.blocks[0].q = torch.nn.Linear(64, 16)
    with pytest.raises(ValueError, match="do not fit blocks.0.q"):
        nvfp4.runtime_lora_op(factors, ["a"]).mutator(model)


def test_the_kept_op_swaps_linears_keeping_their_bias() -> None:
    model = torch.nn.Module()
    model.transformer_blocks = torch.nn.ModuleList([torch.nn.Module()])
    model.transformer_blocks[0].q = torch.nn.Linear(64, 16)
    bias = model.transformer_blocks[0].q.bias
    op = nvfp4.kept_layers_op(["transformer_blocks.0.q"])
    assert op.name.startswith(nvfp4.KEPT_OP) and op.name != nvfp4.kept_layers_op(["transformer_blocks.0.k"]).name
    op.mutator(model)
    swapped = model.transformer_blocks[0].q
    assert isinstance(swapped, nvfp4.Nvfp4Linear) and swapped.bias is bias
    assert {n: (p.dtype, tuple(p.shape)) for n, p in swapped.named_parameters()} == {
        "packed_weight": (torch.uint8, (16, 32)), "block_scale": (torch.float8_e4m3fn, (16, 4)),
        "tensor_scale": (torch.float32, ()), "bias": (torch.float32, (16,))}  # fmt: skip
