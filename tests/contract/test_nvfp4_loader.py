"""S14: an NVFP4 checkpoint through the REAL pinned ltx-core loader on CPU (tiny synthetic checkpoints).

The decode stage passes the NVFP4 layers on 4-bit, the recipe's fp8-cast policy applies to everything else, the kept
layers become ``Nvfp4Linear`` (bias as the recipe makes it), a RAM-streamed build serves the same blocks, and run-time
LoRAs add exactly their delta.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

weight_decode = pytest.importorskip("i_am_the_director_now.inference.weight_decode")

import torch  # noqa: E402
from ltx_core.loader.registry import ModelRegistry  # noqa: E402
from ltx_core.loader.simple_builder import SimpleBuilder  # noqa: E402
from ltx_core.loader.streaming_builder import StreamingBuilder, StreamingConfig  # noqa: E402
from ltx_core.quantization.fp8_cast import Fp8CastLinear, build_policy  # noqa: E402
from ltx_core.quantization.policy import compose_quantization  # noqa: E402

from i_am_the_director_now.inference import nvfp4  # noqa: E402
from i_am_the_director_now.models import weight_formats  # noqa: E402
from i_am_the_director_now.models.formats import read_safetensors_header  # noqa: E402
from tests.contract.test_weight_decode_loader import PREFIX, RENAME, Tiny, TinyConfigurator, blob, write  # noqa: E402
from tests.unit import nvfp4_writer as writer  # noqa: E402

KEPT = ("transformer_blocks.0.attn1.to_q", "transformer_blocks.1.attn1.to_q", "transformer_blocks.1.attn1.to_v")


@pytest.fixture
def files(tmp_path: Path):
    """(default BF16 file holding the NVFP4 layers' exact values, NVFP4 file, its format, the exact values)."""
    g = torch.Generator().manual_seed(11)
    model = {name: torch.randn(p.shape, generator=g) * 0.05 for name, p in Tiny().state_dict().items()}
    quant, decoded = {}, {}
    for name, w in model.items():
        layer = name.removesuffix(".weight")
        if layer in KEPT and name.endswith(".weight"):
            packed, tiled, ts = writer.quantize(w)
            quant |= {name: packed, f"{layer}.weight_scale": tiled, f"{layer}.weight_scale_2": ts,
                      f"{layer}.comfy_quant": blob({"format": "nvfp4"})}  # fmt: skip
            decoded[name] = writer.reference_dequantize(packed, tiled, ts).to(torch.bfloat16)
        else:
            quant[name] = decoded[name] = w.to(torch.bfloat16)
    default = write(tmp_path / "default.safetensors", {PREFIX + k: v for k, v in decoded.items()})
    quantized = write(tmp_path / "nvfp4.safetensors", {PREFIX + k: v for k, v in quant.items()})
    fmt = weight_formats.detect_file(quantized, read_safetensors_header(default).structure())
    return default, quantized, fmt, decoded


def _builder(path: Path, fmt, policy):
    stages = (weight_decode.decode_stage([fmt]), RENAME) if fmt is not None else (RENAME,)
    return compose_quantization(SimpleBuilder(TinyConfigurator, (path,), stages, registry=ModelRegistry()), policy)


def _kept_policy(path: Path, fmt, factors=None):
    layers = nvfp4.model_layer_names(weight_formats.kept_layers(fmt), RENAME)
    return nvfp4.policy(build_policy(path), layers, factors, ["test"])


def test_kept_layers_stay_4_bit_and_expand_to_the_exact_values(files) -> None:
    default, quantized, fmt, decoded = files
    assert fmt.descriptor == "comfy nvfp4" and nvfp4.model_layer_names(weight_formats.kept_layers(fmt), RENAME) == KEPT
    want = _builder(default, None, build_policy(default)).build(device=torch.device("cpu"), dtype=torch.bfloat16)
    got = _builder(quantized, fmt, _kept_policy(quantized, fmt)).build(device=torch.device("cpu"), dtype=torch.bfloat16)
    x = torch.randn(3, 512, generator=torch.Generator().manual_seed(1), dtype=torch.bfloat16)
    for name, module in got.named_modules():
        if name in KEPT:
            assert isinstance(module, nvfp4.Nvfp4Linear)
            assert module.packed_weight.dtype == torch.uint8 and module.block_scale.dtype == torch.float8_e4m3fn
            assert module.bias.dtype == torch.float8_e4m3fn  # the recipe's fp8 cast, as for its default layer
            assert torch.equal(module.weight(torch.bfloat16), decoded[name + ".weight"])
            ref = torch.nn.functional.linear(x, decoded[name + ".weight"], module.bias.to(torch.bfloat16))
            assert torch.equal(module(x), ref)
    want_sd, got_sd = want.state_dict(), got.state_dict()
    for name, value in want_sd.items():  # every other tensor exactly as the recipe loads the default
        if name.removesuffix(".weight") in KEPT:
            continue
        assert torch.equal(got_sd[name].view(torch.uint8), value.view(torch.uint8)), name
    assert isinstance(got.transformer_blocks[0].attn1.to_k, Fp8CastLinear)


def test_a_ram_streamed_build_serves_the_kept_blocks(files) -> None:
    """The transformer's mode: blocks RAM-filled into host buffers and streamed (OffloadMode.CPU)."""
    _, quantized, fmt, _ = files
    x = torch.randn(3, 512, generator=torch.Generator().manual_seed(2), dtype=torch.bfloat16)
    plain = _builder(quantized, fmt, _kept_policy(quantized, fmt)).build(device=torch.device("cpu"), dtype=torch.bfloat16)
    want = torch.stack([block(x) for block in plain.transformer_blocks])
    base = _builder(quantized, fmt, _kept_policy(quantized, fmt))
    model = StreamingBuilder(base, StreamingConfig("transformer_blocks", "cpu")).build(
        device=torch.device("cpu"), dtype=torch.bfloat16
    )
    try:
        got = torch.stack([block(x) for block in model.transformer_blocks])
    finally:
        model.close()
    assert torch.equal(want, got)


def test_runtime_loras_add_their_delta_on_kept_and_fp8_layers(files, tmp_path: Path) -> None:
    _, quantized, fmt, decoded = files
    g = torch.Generator().manual_seed(4)
    targets = {"transformer_blocks.0.attn1.to_q": (256, 512), "transformer_blocks.0.attn1.to_k": (256, 512)}
    lora = {}
    for name, (n, k) in targets.items():
        lora[f"diffusion_model.{name}.lora_A.weight"] = (torch.randn(8, k, generator=g) * 0.02).to(torch.bfloat16)
        lora[f"diffusion_model.{name}.lora_B.weight"] = (torch.randn(n, 8, generator=g) * 0.02).to(torch.bfloat16)
    path = write(tmp_path / "lora.safetensors", lora)
    factors = nvfp4.load_runtime_factors([SimpleNamespace(path=path, strength=0.5)], dtype=torch.float32, pin=False)
    model = _builder(quantized, fmt, _kept_policy(quantized, fmt, factors)).build(device=torch.device("cpu"),
                                                                                  dtype=torch.bfloat16)  # fmt: skip
    x = torch.randn(3, 512, generator=torch.Generator().manual_seed(5), dtype=torch.bfloat16)
    attn = model.transformer_blocks[0].attn1
    for name, module in (("transformer_blocks.0.attn1.to_q", attn.to_q), ("transformer_blocks.0.attn1.to_k", attn.to_k)):
        a = lora[f"diffusion_model.{name}.lora_A.weight"].float()
        b = lora[f"diffusion_model.{name}.lora_B.weight"].float() * 0.5
        base = module.weight(torch.float32) if isinstance(module, nvfp4.Nvfp4Linear) else module.weight.float()
        want = torch.nn.functional.linear(x.float(), base + b @ a, module.bias.float())
        assert torch.allclose(module(x).float(), want, rtol=2e-2, atol=2e-2), name
    untouched = model.transformer_blocks[1].attn1.to_q
    assert not untouched._forward_hooks  # only the targeted Linears are hooked
