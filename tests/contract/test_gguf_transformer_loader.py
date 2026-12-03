"""A GGUF video transformer through the REAL pinned ltx-core loader on CPU (ADR 0035; tiny synthetic files).

The GGUF's header is served to ltx-core's checkpoint reader as the default file's tensors (``inference/weight_decode.py``
``_read_gguf_header``, ``models/gguf_checkpoint.py``) and its blocks are decoded by the decode stage: it must load exactly
like the default checkpoint holding the decoded values, also through the recipe's fp8-cast stages and the RAM-streamed
build, with the default file's configuration and version; the replacement is guarded by the pinned reader's bytes.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from types import SimpleNamespace

import pytest

weight_decode = pytest.importorskip("i_am_the_director_now.inference.weight_decode")

import torch  # noqa: E402
from ltx_core.loader import checkpoint as ltx_checkpoint  # noqa: E402
from ltx_core.loader.checkpoint import CheckpointReader  # noqa: E402
from ltx_core.loader.registry import ModelRegistry  # noqa: E402
from ltx_core.loader.sd_ops import SDOps  # noqa: E402
from ltx_core.loader.simple_builder import SimpleBuilder  # noqa: E402
from ltx_core.loader.streaming_builder import StreamingBuilder, StreamingConfig  # noqa: E402
from ltx_core.quantization.fp8_cast import build_policy  # noqa: E402
from ltx_core.quantization.policy import compose_quantization  # noqa: E402

from i_am_the_director_now.inference import gguf_decode  # noqa: E402
from i_am_the_director_now.models import gguf_checkpoint, weight_formats  # noqa: E402
from i_am_the_director_now.models.formats import GGML_TYPES, read_gguf_header, read_safetensors_header  # noqa: E402

PREFIX = "model.diffusion_model."
RENAME = SDOps("TEST_COMFY_PREFIX").with_matching(prefix=PREFIX).with_replacement(PREFIX, "")
NUMBER = {name: number for number, (name, _, _) in GGML_TYPES.items()}
# The f16 scale fields of each block type (byte offsets in a block): set to small finite values, the rest random.
SCALES = {"Q8_0": (0,), "Q4_0": (0,), "Q4_1": (0, 2), "Q5_0": (0,), "Q5_1": (0, 2), "Q2_K": (80, 82), "Q3_K": (108,),
          "Q4_K": (0, 2), "Q5_K": (0, 2), "Q6_K": (208,)}  # fmt: skip
# Stored type of each tensor of the tiny model (the rest BF16, as the default): every block type, a cast or two.
STORED = {
    "transformer_blocks.0.attn1.to_q.weight": "Q4_K", "transformer_blocks.0.attn1.to_k.weight": "Q8_0",
    "transformer_blocks.0.attn1.to_v.weight": "Q6_K", "transformer_blocks.1.attn1.to_q.weight": "Q5_0",
    "transformer_blocks.1.attn1.to_k.weight": "Q2_K", "transformer_blocks.1.attn1.to_v.weight": "Q3_K",
    "transformer_blocks.0.attn1.to_out.0.weight": "Q5_K", "transformer_blocks.1.attn1.to_out.0.weight": "Q4_1",
    "proj_out.weight": "Q5_1", "transformer_blocks.0.scale_shift_table": "F16",
}  # fmt: skip
DEFAULT_METADATA = {"config": "{}", "model_version": "2.5.0"}
PINNED = gguf_checkpoint.CHECKPOINT_SOURCE_SHA256  # the pinned reader's bytes, restored after a test breaks them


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
    seen: list[dict] = []

    @classmethod
    def from_metadata(cls, metadata: dict) -> Tiny:
        cls.seen.append(dict(metadata))
        return Tiny()


def write_safetensors(path: Path, tensors: dict[str, torch.Tensor], metadata: dict[str, str]) -> Path:
    header: dict = {"__metadata__": metadata}
    data = bytearray()
    for name, t in tensors.items():
        raw = t.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
        header[name] = {"dtype": {torch.bfloat16: "BF16", torch.float32: "F32"}[t.dtype], "shape": list(t.shape),
                        "data_offsets": [len(data), len(data) + len(raw)]}  # fmt: skip
        data += raw
    text = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(text)) + text + bytes(data))
    return path


def _string(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def write_gguf(path: Path, tensors: list[tuple[str, tuple[int, ...], str, bytes]], kv: dict[str, str]) -> Path:
    """A GGUF v3 file: (name, dims innermost first, type, data) laid out at 32-byte multiples; string key/values."""
    out = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv))
    for key, value in kv.items():
        out += _string(key) + struct.pack("<I", 8) + _string(value)
    data = bytearray()
    for name, dims, kind, raw in tensors:
        data += b"\0" * (-len(data) % 32)
        out += _string(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
        out += struct.pack("<IQ", NUMBER[kind], len(data))
        data += raw
    out += b"\0" * (-len(out) % 32)
    path.write_bytes(out + bytes(data))
    return path


def blocks(kind: str, values: int, g: torch.Generator) -> torch.Tensor:
    """Random whole blocks of ``kind`` for ``values`` values, with small finite f16 scales."""
    _, per, size = GGML_TYPES[NUMBER[kind]]
    raw = torch.randint(0, 256, (values // per, size), generator=g, dtype=torch.uint8)
    for at in SCALES[kind]:
        scale = (torch.rand(values // per, generator=g) * 0.01 + 0.001).to(torch.float16)
        raw[:, at : at + 2] = scale.view(torch.uint8).reshape(-1, 2)
    return raw.reshape(-1)


@pytest.fixture
def files(tmp_path: Path):
    """(default BF16 file holding the decoded values, the GGUF, the decoded values by name)."""
    g = torch.Generator().manual_seed(5)
    gguf_tensors, decoded = [], {}
    for name, p in Tiny().state_dict().items():
        kind = STORED.get(name, "F32" if name.endswith(".bias") else "BF16")
        dims = tuple(reversed(p.shape))
        if kind in SCALES:
            raw = blocks(kind, p.numel(), g)
            value = gguf_decode.dequantize(kind, raw).reshape(p.shape)
            stored = raw.numpy().tobytes()
        else:
            value = torch.randn(p.shape, generator=g) * 0.05
            dtype = {"F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16}[kind]
            stored = value.to(dtype).contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
            value = value.to(dtype)
        decoded[name] = value.to(torch.bfloat16)
        gguf_tensors.append((name, dims, kind, stored))
    default = write_safetensors(tmp_path / "default.safetensors", {PREFIX + k: v for k, v in decoded.items()},
                                DEFAULT_METADATA)  # fmt: skip
    # Key/value metadata that would build another model and version if it were read: it never is.
    gguf = write_gguf(tmp_path / "tiny.gguf", gguf_tensors, {"config": '{"other": 1}', "model_version": "9.9.9"})
    return default, gguf, decoded


@pytest.fixture
def served(monkeypatch):
    """The reader replacement installed for this test only (upstream's restored after it)."""
    monkeypatch.setattr(ltx_checkpoint, "_read_header", ltx_checkpoint._read_header)
    monkeypatch.setattr(weight_decode, "_GGUF_SOURCES", {})
    monkeypatch.setattr(weight_decode, "_GGUF_ENTRIES", {})


def plan(default: Path, gguf: Path) -> weight_formats.WeightFormat:
    fmt = gguf_checkpoint.detect(read_gguf_header(gguf), read_safetensors_header(default).structure())
    assert fmt.structure() == read_safetensors_header(default).structure()
    return fmt


def build(path: Path, stages: tuple[SDOps, ...], policy=None):
    builder = SimpleBuilder(TinyConfigurator, (path,), stages, registry=ModelRegistry())
    if policy is not None:
        builder = compose_quantization(builder, policy)
    return builder.build(device=torch.device("cpu"), dtype=torch.bfloat16).state_dict()


def test_a_gguf_loads_like_the_default_checkpoint_with_the_defaults_configuration(files, served) -> None:
    default, gguf, decoded = files
    fmt = plan(default, gguf)
    assert fmt.descriptor == "gguf Q2_K/Q3_K/Q4_K/Q4_1/Q5_0/Q5_K/Q5_1/Q6_K/Q8_0/BF16/F16/F32"
    assert {d.kind for d in fmt.decodes.values()} == {"gguf", "cast"} and not fmt.native
    assert weight_decode.install_gguf_sources({gguf: default}) is True
    TinyConfigurator.seen.clear()
    want = build(default, (RENAME,))
    got = build(gguf, (weight_decode.decode_stage([fmt]), RENAME))
    assert want.keys() == got.keys() == decoded.keys()
    for name, value in want.items():
        assert got[name].dtype == value.dtype and torch.equal(got[name], value), name
        assert torch.equal(value, decoded[name]), name
    assert TinyConfigurator.seen == [{"config": {}, "model_version": "2.5.0"}] * 2  # the default's, never the GGUF's


def test_decoding_precedes_the_recipes_fp8_cast_stages(files, served) -> None:
    default, gguf, _ = files
    fmt = plan(default, gguf)
    weight_decode.install_gguf_sources({gguf: default})
    want = build(default, (RENAME,), build_policy(default))
    got = build(gguf, (weight_decode.decode_stage([fmt]), RENAME), build_policy(gguf))
    assert want.keys() == got.keys()
    for name, value in want.items():
        assert got[name].dtype == value.dtype and torch.equal(got[name].view(torch.uint8), value.view(torch.uint8)), name
    assert got["transformer_blocks.0.attn1.to_q.weight"].dtype == torch.float8_e4m3fn  # the recipe's cast applied


def test_ram_streamed_build_decodes_the_gguf_on_the_host(files, served) -> None:
    """The transformer's mode: blocks RAM-filled into host buffers through the decode stage (OffloadMode.CPU)."""
    default, gguf, _ = files
    fmt = plan(default, gguf)
    weight_decode.install_gguf_sources({gguf: default})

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

    assert torch.equal(streamed(default, (RENAME,)), streamed(gguf, (weight_decode.decode_stage([fmt]), RENAME)))


def test_the_reader_serves_the_gguf_under_the_defaults_names_and_every_other_file_as_upstream(files, served) -> None:
    default, gguf, _ = files
    upstream = ltx_checkpoint._read_header
    weight_decode.install_gguf_sources({gguf: default})
    assert ltx_checkpoint._read_header is weight_decode._read_gguf_header
    assert weight_decode._read_gguf_header(default) == upstream(default)  # a safetensors file: upstream's answer
    with CheckpointReader.open((gguf,)) as reader:
        sources, metadata = reader.scan()
        assert reader.read_checkpoint_metadata() == {"config": {}, "model_version": "2.5.0"}
        offsets = reader.source_offsets()
        raw = reader.read(gguf, PREFIX + "proj_out.weight")
    default_names = set(read_safetensors_header(default).tensors)
    assert set(sources) == default_names and set(sources.values()) == {gguf}
    header = read_gguf_header(gguf)
    q = next(t for t in header.tensors if t.name == "proj_out.weight")
    assert metadata[PREFIX + "proj_out.weight"] == (torch.Size([q.nbytes]), torch.uint8)  # its blocks, as bytes
    assert metadata[PREFIX + "transformer_blocks.0.scale_shift_table"] == (torch.Size([2, 512]), torch.float16)
    assert offsets[PREFIX + "proj_out.weight"] == header.data_offset + q.offset
    data = gguf.read_bytes()
    assert raw.numpy().tobytes() == data[header.data_offset + q.offset : header.data_offset + q.offset + q.nbytes]
    other = gguf.with_name("other.gguf")
    other.write_bytes(data)  # a GGUF nobody registered: upstream's reader, which refuses it as before
    with pytest.raises(ValueError, match="safetensors header"):
        ltx_checkpoint._read_header(other)


def test_the_replacement_is_guarded_by_the_pinned_readers_version_and_bytes(files, served, monkeypatch) -> None:
    default, gguf, _ = files
    assert gguf_checkpoint.loader_refusal() is None  # this checkout's ltx-core is the one the reader was written for
    assert weight_decode.install_gguf_sources({}) is False  # a bundle without a GGUF changes nothing
    assert ltx_checkpoint._read_header is weight_decode._UPSTREAM_READ_HEADER
    monkeypatch.setattr(gguf_checkpoint, "CHECKPOINT_SOURCE_SHA256", "0" * 64)  # a re-pinned reader
    refusal = gguf_checkpoint.loader_refusal()
    assert refusal == ("a GGUF cannot be read: this app reads GGUF through the video model loader ltx-core 1.6.2 as it "
                       "was pinned, and the installed one (ltx-core 1.6.2) differs")  # fmt: skip
    with pytest.raises(RuntimeError, match="Re-review inference/weight_decode.py"):
        weight_decode.install_gguf_sources({gguf: default})
    assert ltx_checkpoint._read_header is weight_decode._UPSTREAM_READ_HEADER  # nothing was replaced
    monkeypatch.setattr(gguf_checkpoint, "CHECKPOINT_SOURCE_SHA256", PINNED)
    monkeypatch.setattr(gguf_checkpoint, "LTX_CORE_VERSION", "1.6.3")
    assert "ltx-core 1.6.3 as it was pinned, and the installed one (ltx-core 1.6.2)" in gguf_checkpoint.loader_refusal()
    monkeypatch.setattr(gguf_checkpoint, "LTX_CORE_VERSION", "1.6.2")
    assert gguf_checkpoint.loader_refusal() is None


def test_the_transformers_version_is_read_from_the_default_file(files, served, monkeypatch) -> None:
    """``detect_model_version`` (the pipeline's build) reads the version through the metadata shim: for a GGUF the
    default file's, as its checkpoint reader serves it; nothing else of the default is served under the GGUF's name."""
    import ltx_pipelines.utils.constants as constants

    from i_am_the_director_now.inference import ltx_adapter

    default, gguf, _ = files
    monkeypatch.setattr(constants, "safe_open", ltx_adapter.PositionalSafeOpen)
    assert constants.detect_model_version(str(gguf)) == ()  # unregistered: unreadable, as upstream would find it
    weight_decode.install_gguf_sources({gguf: default})
    assert constants.detect_model_version(str(gguf)) == (2, 5, 0) == constants.detect_model_version(str(default))
    with ltx_adapter.PositionalSafeOpen(gguf) as handle:
        assert handle.metadata() == DEFAULT_METADATA
        with pytest.raises(ValueError, match="only the borrowed metadata of a GGUF"):
            handle.keys()
        with pytest.raises(ValueError, match="only the borrowed metadata of a GGUF"):
            handle.get_tensor(PREFIX + "proj_out.weight")
    with ltx_adapter.PositionalSafeOpen(default) as handle:  # the default itself: read as before
        assert PREFIX + "proj_out.weight" in handle.keys()


def test_the_adapter_serves_only_the_ggufs_of_the_bundle_identity(files) -> None:
    from i_am_the_director_now.inference.ltx_adapter import decoded_formats, gguf_metadata_sources
    from i_am_the_director_now.models.overrides import FileIdentity

    default, gguf, _ = files
    fmt = plan(default, gguf)
    identity = (
        FileIdentity("t", "override", "overrides/transformer/tiny.gguf", gguf, 1, "0" * 64, fmt.descriptor, fmt,
                     metadata_from=default),
        FileIdentity("v", "default", "downloaded/ltx/v", default, 1, "2" * 64),
    )  # fmt: skip
    assert gguf_metadata_sources(SimpleNamespace(identity=identity)) == {gguf: default}
    assert decoded_formats(SimpleNamespace(identity=identity)) == {"t": fmt}
    assert gguf_metadata_sources(SimpleNamespace(identity=identity[1:])) == {}  # the default bundle: none
    assert gguf_metadata_sources(SimpleNamespace(files={})) == {}



def test_the_worker_installs_a_bundles_gguf_only_with_both_seams_in_place(files, served, monkeypatch) -> None:
    """``LtxAdapter.load``'s first step for a GGUF: the metadata shim and the pinned reader, else a plain refusal."""
    import ltx_pipelines.utils.constants as constants

    from i_am_the_director_now.inference.ltx_adapter import PositionalSafeOpen, StartupFailure, install_gguf_transformer
    from i_am_the_director_now.models.overrides import FileIdentity

    default, gguf, _ = files
    fmt = plan(default, gguf)
    bundle = SimpleNamespace(identity=(FileIdentity("t", "override", "o/tiny.gguf", gguf, 1, "0" * 64, fmt.descriptor,
                                                    fmt, metadata_from=default),))  # fmt: skip
    upstream = ltx_checkpoint._read_header
    assert install_gguf_transformer(SimpleNamespace(identity=())) == {}
    assert ltx_checkpoint._read_header is upstream  # the default bundle: nothing replaced, whatever the shim
    monkeypatch.setattr(constants, "safe_open", object())
    with pytest.raises(StartupFailure, match="a GGUF transformer needs the metadata shim"):
        install_gguf_transformer(bundle)
    monkeypatch.setattr(constants, "safe_open", PositionalSafeOpen)
    monkeypatch.setattr(ltx_checkpoint, "_read_header", lambda path: ({}, 8))  # someone else's replacement
    with pytest.raises(StartupFailure, match="not upstream's; re-review the shim"):
        install_gguf_transformer(bundle)
    monkeypatch.setattr(ltx_checkpoint, "_read_header", upstream)
    monkeypatch.setattr(gguf_checkpoint, "CHECKPOINT_SOURCE_SHA256", "0" * 64)
    with pytest.raises(StartupFailure, match="a GGUF cannot be read: this app reads GGUF through"):
        install_gguf_transformer(bundle)
    assert ltx_checkpoint._read_header is upstream
    monkeypatch.setattr(gguf_checkpoint, "CHECKPOINT_SOURCE_SHA256", PINNED)
    assert install_gguf_transformer(bundle) == {gguf: default}
    assert ltx_checkpoint._read_header is weight_decode._read_gguf_header
