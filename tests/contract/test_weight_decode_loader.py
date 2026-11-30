"""Weight decoders through the REAL pinned ltx-core loader on CPU (tiny synthetic checkpoints).

A quantized checkpoint, built with the decode stage first, must load exactly like the default
checkpoint holding the decoded tensors, also with the recipe's fp8-cast policy stages after it
(the transformer's real chain); a default checkpoint gets no stage at all.
"""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from types import SimpleNamespace

import pytest

weight_decode = pytest.importorskip("i_am_the_director_now.inference.weight_decode")

import torch  # noqa: E402
from ltx_core.loader.registry import ModelRegistry  # noqa: E402
from ltx_core.loader.sd_ops import SDOps  # noqa: E402
from ltx_core.loader.simple_builder import SimpleBuilder  # noqa: E402
from ltx_core.loader.streaming_builder import StreamingBuilder, StreamingConfig  # noqa: E402
from ltx_core.quantization.fp8_cast import build_policy  # noqa: E402
from ltx_core.quantization.policy import compose_quantization  # noqa: E402
from ltx_pipelines.utils.blocks.diffusion_stage import DiffusionStage  # noqa: E402
from ltx_pipelines.utils.blocks.prompt_encoder import PromptEncoder  # noqa: E402

from i_am_the_director_now.models import comfy_int8, weight_formats  # noqa: E402
from i_am_the_director_now.models.formats import read_safetensors_header  # noqa: E402

ST = {torch.int8: "I8", torch.uint8: "U8", torch.float32: "F32", torch.bfloat16: "BF16", torch.float16: "F16",
      torch.float8_e4m3fn: "F8_E4M3", torch.float8_e5m2: "F8_E5M2"}  # fmt: skip
PREFIX = "model.diffusion_model."
RENAME = SDOps("TEST_COMFY_PREFIX").with_matching(prefix=PREFIX).with_replacement(PREFIX, "")
H4 = torch.tensor([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]], dtype=torch.float32)


class Attention(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.to_q = torch.nn.Linear(512, 256)
        self.to_k = torch.nn.Linear(512, 256)
        self.to_v = torch.nn.Linear(512, 256)
        self.to_out = torch.nn.ModuleList([torch.nn.Linear(256, 512)])


class Block(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.attn1 = Attention()
        self.scale_shift_table = torch.nn.Parameter(torch.empty(2, 512))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.attn1.to_q(x) + self.attn1.to_k(x) + self.attn1.to_v(x)


class Tiny(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.transformer_blocks = torch.nn.ModuleList([Block(), Block()])
        self.proj_out = torch.nn.Linear(512, 8)


class TinyConfigurator:
    @classmethod
    def from_metadata(cls, metadata: dict) -> Tiny:
        return Tiny()


def write(path: Path, tensors: dict[str, torch.Tensor]) -> Path:
    header: dict = {"__metadata__": {"config": "{}"}}
    data = bytearray()
    for name, t in tensors.items():
        raw = t.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
        header[name] = {"dtype": ST[t.dtype], "shape": list(t.shape), "data_offsets": [len(data), len(data) + len(raw)]}
        data += raw
    text = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(text)) + text + bytes(data))
    return path


def int8_convrot(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """comfy-kitchen's writer (quantize_int8_convrot_weight), transcribed: rotate per 256 group, row-wise INT8.

    Transcribed from comfy-kitchen @ a0fd1b8497867730f791aff998fb6f2520b3e45b (``backends/eager/quantization.py``,
    ``tensor/int8_utils.py``), Copyright (c) 2025 Comfy Org, Apache License 2.0 (``docs/licenses/Apache-2.0.txt``);
    shortened to the g256 case, nearest rounding.
    """
    h = H4
    while h.shape[0] < 256:
        h = torch.kron(h, H4)
    h = h / math.sqrt(256)
    out_f, in_f = w.shape
    rot = (w.reshape(out_f, in_f // 256, 256) @ h.T).reshape(out_f, in_f)
    scale = (rot.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-30)
    return (rot / scale).round().clamp(-128, 127).to(torch.int8), scale


def blob(conf: dict) -> torch.Tensor:
    return torch.tensor(list(json.dumps(conf).encode("utf-8")), dtype=torch.uint8)


def w4a8_layer(layer: str, w: torch.Tensor) -> dict[str, torch.Tensor]:
    """A simple asym_w4a8_int8 writer (rotate per 256, group-of-16 absmax over a 16-level codebook)."""
    h = H4
    while h.shape[0] < 256:
        h = torch.kron(h, H4)
    out_f, in_f = w.shape
    rot = (w.reshape(out_f, in_f // 256, 256) @ (h / 16).T).reshape(out_f, in_f // 16, 16)
    codebook = torch.linspace(-1, 1, 16)
    group = rot.abs().amax(-1)
    s_channel = group.amax(-1) / 127.0
    s_rel = (group / s_channel.unsqueeze(1)).to(torch.float8_e4m3fn)
    codes = ((rot / (s_rel.float() * s_channel.unsqueeze(1)).unsqueeze(-1)).unsqueeze(-1) - codebook).abs().argmin(-1)
    codes = codes.reshape(out_f, in_f)
    packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).to(torch.uint8).view(torch.int8)
    return {f"{layer}.weight": packed, f"{layer}.weight_s_rel": s_rel, f"{layer}.weight_s_channel": s_channel,
            f"{layer}.weight_codebook": codebook,
            f"{layer}.comfy_quant": blob({"format": "asym_w4a8_int8", "group_size": 16, "convrot_groupsize": 256})}  # fmt: skip


@pytest.fixture
def checkpoints(tmp_path: Path):
    """(default BF16 file holding the decoded values, quantized file): every decoder kind, one file."""
    g = torch.Generator().manual_seed(3)
    model = {name: torch.randn(p.shape, generator=g) * 0.05 for name, p in Tiny().state_dict().items()}
    quant: dict[str, torch.Tensor] = {}
    decoded: dict[str, torch.Tensor] = {}
    for name, w in model.items():
        layer = name.removesuffix(".weight")
        if name == "transformer_blocks.1.attn1.to_q.weight":  # ComfyUI asym_w4a8_int8 (4-bit codes, FP8 group scales)
            quant |= w4a8_layer(layer, w)
            spec = comfy_int8.QuantSpec("asym_w4a8_int8", True, 256, scale_group=16)
            decoded[name] = comfy_int8.dequantize_w4a8(quant[name], quant[f"{layer}.weight_s_rel"],
                                                       quant[f"{layer}.weight_s_channel"],
                                                       quant[f"{layer}.weight_codebook"], spec, torch.bfloat16)  # fmt: skip
        elif name.endswith("attn1.to_q.weight"):  # ComfyUI INT8 ConvRot
            q, s = int8_convrot(w)
            quant |= {name: q, f"{layer}.weight_scale": s,
                      f"{layer}.comfy_quant": blob({"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256})}  # fmt: skip
            spec = comfy_int8.QuantSpec("int8_tensorwise", True, 256)
            decoded[name] = comfy_int8.dequantize(q, s, spec, torch.bfloat16)
        elif name.endswith("attn1.to_k.weight"):  # ComfyUI float8_e4m3fn + activation scale
            s = torch.tensor(w.abs().max().item() / 448.0)
            q = (w / s).to(torch.float8_e4m3fn)
            quant |= {name: q, f"{layer}.weight_scale": s, f"{layer}.input_scale": torch.tensor(1.0),
                      f"{layer}.comfy_quant": blob({"format": "float8_e4m3fn"})}  # fmt: skip
            decoded[name] = (q.float() * s).to(torch.bfloat16)
        elif name.endswith("attn1.to_out.0.weight"):  # ltx-core prequant convention (0-dim scale)
            s = torch.tensor(w.abs().max().item() / 448.0)
            q = (w / s).to(torch.float8_e4m3fn)
            quant |= {name: q, f"{layer}.weight_scale": s, f"{layer}.input_scale": torch.tensor(1.0)}
            decoded[name] = (q.float() * s).to(torch.bfloat16)
        elif name.endswith("attn1.to_v.weight"):  # plain FP8
            quant[name] = w.to(torch.float8_e4m3fn)
            decoded[name] = quant[name].to(torch.bfloat16)
        elif name == "proj_out.weight":  # F32 where the default is BF16
            quant[name] = w
            decoded[name] = w.to(torch.bfloat16)
        else:  # stored like the default
            quant[name] = w.to(torch.bfloat16)
            decoded[name] = quant[name]
    default = write(tmp_path / "default.safetensors", {PREFIX + k: v for k, v in decoded.items()})
    quantized = write(tmp_path / "quantized.safetensors", {PREFIX + k: v for k, v in quant.items()})
    fmt = weight_formats.detect_file(quantized, read_safetensors_header(default).structure())
    return default, quantized, fmt, decoded


def build(path: Path, stages: tuple[SDOps, ...], policy=None):
    builder = SimpleBuilder(TinyConfigurator, (path,), stages, registry=ModelRegistry())
    if policy is not None:
        builder = compose_quantization(builder, policy)
    return builder.build(device=torch.device("cpu"), dtype=torch.bfloat16).state_dict()


def test_every_decoder_loads_like_the_default_checkpoint(checkpoints) -> None:
    default, quantized, fmt, decoded = checkpoints
    assert fmt.descriptor == ("F32 cast to BF16 + comfy asym_w4a8_int8 g16 convrot g256 + comfy float8_e4m3fn "
                              "+ comfy int8_tensorwise convrot g256 + plain F8_E4M3 + prequant scaled fp8")  # fmt: skip
    stage = weight_decode.decode_stage([fmt])
    want = build(default, (RENAME,))
    got = build(quantized, (stage, RENAME))
    assert want.keys() == got.keys() == decoded.keys()
    for name, value in want.items():
        assert got[name].dtype == value.dtype and torch.equal(got[name], value), name
        assert torch.equal(value, decoded[name]), name


def test_decoding_precedes_the_recipes_fp8_cast_stages(checkpoints) -> None:
    default, quantized, fmt, _ = checkpoints
    stage = weight_decode.decode_stage([fmt])
    want = build(default, (RENAME,), build_policy(default))
    got = build(quantized, (stage, RENAME), build_policy(quantized))  # no weight_scale reaches the fold stage
    assert want.keys() == got.keys()
    for name, value in want.items():
        assert got[name].dtype == value.dtype and torch.equal(got[name].view(torch.uint8), value.view(torch.uint8)), name
    assert got["transformer_blocks.0.attn1.to_q.weight"].dtype == torch.float8_e4m3fn  # the recipe's cast applied


def test_ram_streamed_build_decodes_on_the_host(checkpoints) -> None:
    """The transformer's mode: blocks RAM-filled into host buffers through the decode stage (OffloadMode.CPU)."""
    default, quantized, fmt, _ = checkpoints

    def streamed(path: Path, stages: tuple[SDOps, ...]) -> torch.Tensor:
        base = SimpleBuilder(TinyConfigurator, (path,), stages, registry=ModelRegistry())
        model = StreamingBuilder(base, StreamingConfig("transformer_blocks", "cpu")).build(
            device=torch.device("cpu"), dtype=torch.bfloat16
        )
        try:
            x = torch.randn(3, 512, generator=torch.Generator().manual_seed(1), dtype=torch.bfloat16)
            return torch.stack([block(x) for block in model.transformer_blocks])
        finally:
            model.close()

    want = streamed(default, (RENAME,))
    got = streamed(quantized, (weight_decode.decode_stage([fmt]), RENAME))
    assert torch.equal(want, got)


def test_a_default_file_gets_no_stage_and_builders_stay_the_same_objects(checkpoints, tmp_path: Path) -> None:
    default, quantized, fmt, _ = checkpoints
    native = weight_formats.detect_file(default, read_safetensors_header(default).structure())
    assert native.native and weight_decode.decode_stage([native]) is None
    builder = SimpleBuilder(TinyConfigurator, (default,), (RENAME,))
    assert weight_decode.with_decode_stage(builder, {default: native}) is builder
    assert weight_decode.with_decode_stage(builder, {quantized: fmt}) is builder  # it does not read that file
    pipeline = SimpleNamespace(stage=object(), prompt_encoder=object())
    assert weight_decode.install(pipeline, {default: native}) == {}  # nothing is even inspected


def _encoder(te: Path, transformer: Path) -> PromptEncoder:
    """A PromptEncoder holding upstream's four builders as PromptEncoder.__init__ wires them (DISK mode)."""
    encoder = object.__new__(PromptEncoder)
    text = SimpleBuilder(TinyConfigurator, (te,), (RENAME,))
    encoder._text_encoder_builder = text
    encoder._streaming_text_encoder_builder = StreamingBuilder(text, StreamingConfig("transformer_blocks", "disk"))
    encoder._enhancer_text_encoder_builder = text
    encoder._embeddings_processor_builder = SimpleBuilder(TinyConfigurator, (transformer, te), (RENAME,))
    return encoder


def test_install_prepends_the_stage_to_every_builder_reading_a_decoded_file(checkpoints) -> None:
    default, quantized, fmt, _ = checkpoints
    transformer = SimpleBuilder(TinyConfigurator, (quantized,), (RENAME,))
    stage = DiffusionStage(StreamingBuilder(transformer, StreamingConfig("transformer_blocks", "cpu")),
                           torch.bfloat16, torch.device("cpu"))  # fmt: skip
    encoder = _encoder(default, quantized)  # here the "text encoder" is a default file
    pipeline = SimpleNamespace(stage=stage, prompt_encoder=encoder)
    changed = weight_decode.install(pipeline, {quantized: fmt})
    name = weight_decode.stage_name([fmt])
    assert changed == {"stage._transformer_builder": name, "prompt_encoder._embeddings_processor_builder": name}
    assert pipeline.stage is not stage and isinstance(pipeline.stage._transformer_builder, StreamingBuilder)
    assert [op.name for op in pipeline.stage._transformer_builder.base.sd_ops] == [name, RENAME.name]
    assert encoder._text_encoder_builder.sd_ops == (RENAME,)  # the default text encoder keeps today's stages
    assert encoder._embeddings_processor_builder.sd_ops[0].name == name

    encoder = _encoder(quantized, default)  # a decoded text encoder: the streamed/enhancer aliases follow it
    weight_decode.install(SimpleNamespace(stage=DiffusionStage(SimpleBuilder(TinyConfigurator, (default,), (RENAME,)),
                                                               torch.bfloat16, torch.device("cpu")),
                                          prompt_encoder=encoder), {quantized: fmt})  # fmt: skip
    assert encoder._text_encoder_builder.sd_ops[0].name == name
    assert encoder._enhancer_text_encoder_builder is encoder._text_encoder_builder
    assert encoder._streaming_text_encoder_builder.base is encoder._text_encoder_builder


def test_disk_streaming_projects_the_decode_on_the_device(checkpoints) -> None:
    """``preserve_output_device`` makes a disk-streamed build ship stored bytes and decode on the GPU."""
    from ltx_core.loader.streaming_builder import _projects_on_device

    _, _, fmt, _ = checkpoints
    assert _projects_on_device((weight_decode.decode_stage([fmt]),))
    assert not _projects_on_device((RENAME,))


def test_the_builder_attributes_are_the_pinned_upstreams() -> None:
    weight_decode.check_upstream_builders()


def test_the_adapter_decodes_only_files_the_bundle_identity_marks_decoded(checkpoints) -> None:
    from i_am_the_director_now.inference.ltx_adapter import decoded_formats
    from i_am_the_director_now.models.overrides import FileIdentity

    default, quantized, fmt, _ = checkpoints
    native = weight_formats.detect_file(default, read_safetensors_header(default).structure())
    identity = (
        FileIdentity("t", "override", "overrides/transformer/q", quantized, 1, "0" * 64, fmt.descriptor, fmt),
        FileIdentity("e", "override", "overrides/text_encoder/n", default, 1, "1" * 64, native.descriptor, native),
        FileIdentity("v", "default", "downloaded/ltx/v", default, 1, "2" * 64),
    )
    assert decoded_formats(SimpleNamespace(identity=identity)) == {"t": fmt}
    assert decoded_formats(SimpleNamespace(files={})) == {}  # a bundle without identity (tests, fakes)
