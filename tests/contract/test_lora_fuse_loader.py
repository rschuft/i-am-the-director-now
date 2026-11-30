"""Launch-time LoRAs (I3) through the REAL pinned ltx-core loader on CPU (tiny synthetic checkpoints).

The transformer's product path: a RAM-streamed build (``StreamingBuilder`` mode "cpu") with the
recipe's fp8-cast policy, its fuse rule swapped for :data:`lora_fuse.DITHER_RULE`, the adapter's
key stage, a retention registry keeping active states, and - for the decoded-override path - the
weight decode stage first. The fused delta must be in the RETAINED state, once, reproducibly, with
no extra retained bytes; upstream's round-to-nearest rule is the control that loses small deltas.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

lora_fuse = pytest.importorskip("i_am_the_director_now.inference.lora_fuse")

import torch  # noqa: E402
from ltx_core.loader.lora import bind_lora_factors  # noqa: E402
from ltx_core.loader.placement import Placement, RetentionPolicy  # noqa: E402
from ltx_core.loader.registry import ModelRegistry  # noqa: E402
from ltx_core.loader.simple_builder import LoRARequest, SimpleBuilder  # noqa: E402
from ltx_core.loader.state_entry import FusedKey  # noqa: E402
from ltx_core.loader.streaming_builder import StreamingBuilder, StreamingConfig  # noqa: E402
from ltx_core.quantization.fp8_cast import build_policy  # noqa: E402
from ltx_core.quantization.policy import compose_quantization  # noqa: E402

from i_am_the_director_now.inference import weight_decode  # noqa: E402
from i_am_the_director_now.models import lora as lora_slot  # noqa: E402
from i_am_the_director_now.models.formats import read_safetensors_header  # noqa: E402


def _load_sibling(name: str):
    path = Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"_iatdn_{name}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


wd = _load_sibling("test_weight_decode_loader")  # Tiny model, writer, INT8 ConvRot quantizer, RENAME stage
checkpoints = wd.checkpoints  # fixture: (default BF16 file, quantized file, its format, decoded tensors)

TARGETS = ("transformer_blocks.0.attn1.to_q.weight", "transformer_blocks.1.attn1.to_v.weight",
           "transformer_blocks.1.attn1.to_out.0.weight", "proj_out.weight")  # fmt: skip  # 3 FP8 + 1 BF16
RANK = 4


def _stages(path: Path, fmt) -> tuple:
    stage = weight_decode.decode_stage([fmt]) if fmt is not None else None
    return (stage, wd.RENAME) if stage is not None else (wd.RENAME,)


def retained(path: Path, fmt=None, loras: tuple[LoRARequest, ...] = (), rule=None) -> dict[str, torch.Tensor]:
    """Build the transformer as the worker does (RAM-streamed, fp8-cast, retention) and return the RETAINED state."""
    registry = ModelRegistry(placement_policy=RetentionPolicy(active=Placement(torch.device("cpu"))))
    base = SimpleBuilder(wd.TinyConfigurator, (path,), _stages(path, fmt), loras=loras, registry=registry)
    policy = build_policy(path)
    if rule is not None:
        policy = __import__("dataclasses").replace(policy, fuse_rule=rule)
    elif loras:
        policy = lora_fuse.policy(policy, [type("L", (), {"strength": r.strength})() for r in loras])
    builder = StreamingBuilder(compose_quantization(base, policy), StreamingConfig("transformer_blocks", "cpu"))
    model = builder.build(device=torch.device("cpu"), dtype=torch.bfloat16)
    try:
        out: dict[str, torch.Tensor] = {}
        for entry in registry._states.values():  # upstream-private; the test inspects what is retained
            for name, value in entry.tensors.items():
                out[name] = value.clone()
        # Residents (outside transformer_blocks) are bound on the model; take them from there.
        for name, value in model.state_dict().items():
            if not name.startswith("transformer_blocks.") and name not in out:
                out[name] = value.detach().clone()
        out["__retained_bytes__"] = torch.tensor(sum(
            (e.buffer.numel() if e.buffer is not None else sum(t.numel() * t.element_size() for t in e.tensors.values()))
            for e in registry._states.values()
        ))  # fmt: skip
        out["__fused_keys__"] = torch.tensor(sum(
            1 for k in registry._states if isinstance(k, FusedKey) and k.adapters
        ))  # fmt: skip
        return out
    finally:
        model.close()


def write_lora(path: Path, base: dict[str, torch.Tensor], ratio: float, *, strength: float = 1.0, style: str = "A/B",
               seed: int = 7, extras: dict[str, torch.Tensor] | None = None) -> Path:
    """Gaussian rank-4 factors whose delta (at ``strength``) is ``ratio`` of each base weight's norm."""
    g = torch.Generator().manual_seed(seed)
    tensors: dict[str, torch.Tensor] = {}
    for key in TARGETS:
        w = base[key].float()
        a = torch.randn(RANK, w.shape[1], generator=g)
        b = torch.randn(w.shape[0], RANK, generator=g)
        b *= ratio * w.norm() / (b @ a).norm() / strength
        module = key.removesuffix(".weight")
        if style == "A/B":
            tensors |= {f"{module}.lora_A.weight": a, f"{module}.lora_B.weight": b}
        else:  # kohya-style names with the ComfyUI prefix and an alpha that halves B
            tensors |= {f"diffusion_model.{module}.lora_down.weight": a, f"diffusion_model.{module}.lora_up.weight": b * 2,
                        f"diffusion_model.{module}.alpha": torch.tensor(RANK / 2)}  # fmt: skip
    tensors |= extras or {}
    return wd.write(path, tensors)


def request(path: Path, strength: float = 1.0) -> LoRARequest:
    return LoRARequest((path,), strength, (lora_fuse.key_stage(),))


def intended(lora: Path, key: str, strength: float = 1.0) -> torch.Tensor:
    t = {k: v for k, v in _read(lora).items()}
    module = key.removesuffix(".weight")
    return strength * (t[f"{module}.lora_B.weight"].double() @ t[f"{module}.lora_A.weight"].double())


def _read(path: Path) -> dict[str, torch.Tensor]:
    from safetensors.torch import load_file

    return load_file(str(path))


def projection(fused: torch.Tensor, base: torch.Tensor, delta: torch.Tensor) -> float:
    change = fused.double() - base.double()
    return float((change * delta).sum() / (delta * delta).sum())


@pytest.mark.parametrize("path_kind", ["official", "int8-decoded"])
@pytest.mark.parametrize("ratio", [0.01, 0.03, 0.10])
def test_the_retained_weights_carry_the_delta_with_dither_and_lose_it_to_nearest(checkpoints, tmp_path, path_kind, ratio) -> None:
    default, quantized, fmt, _ = checkpoints
    path, f = (default, None) if path_kind == "official" else (quantized, fmt)
    base = retained(path, f)
    assert base["transformer_blocks.0.attn1.to_q.weight"].dtype == torch.float8_e4m3fn  # the recipe's FP8 cast
    lora = write_lora(tmp_path / "id.safetensors", base, ratio)
    dither = retained(path, f, (request(lora),))
    nearest = retained(path, f, (request(lora),), rule=lora_fuse.round_to_nearest_rule())
    for key in TARGETS:
        delta = intended(lora, key)
        p_dither = projection(dither[key], base[key], delta)
        p_nearest = projection(nearest[key], base[key], delta)
        assert p_dither >= 0.95, (key, p_dither)
        assert dither[key].dtype == base[key].dtype
        if base[key].dtype == torch.float8_e4m3fn and ratio == 0.01:
            assert p_nearest < 0.5, (key, p_nearest)  # the control: round-to-nearest drops most of a 1% delta
    untouched = "transformer_blocks.0.attn1.to_k.weight"
    assert torch.equal(dither[untouched].view(torch.uint8), base[untouched].view(torch.uint8))
    assert int(dither["__fused_keys__"]) > 0 and int(base["__fused_keys__"]) == 0
    assert int(dither["__retained_bytes__"]) == int(base["__retained_bytes__"])  # the fused state replaces the clean one


def test_a_fill_is_reproducible_and_conventions_are_equivalent(checkpoints, tmp_path) -> None:
    default, _, _, _ = checkpoints
    base = retained(default)
    ab = write_lora(tmp_path / "ab.safetensors", base, 0.03)
    kohya = write_lora(tmp_path / "kohya.safetensors", base, 0.03, style="kohya")
    first = retained(default, None, (request(ab),))
    again = retained(default, None, (request(ab),))
    converted = retained(default, None, (request(kohya),))
    for key in TARGETS:
        assert torch.equal(first[key].view(torch.uint8), again[key].view(torch.uint8)), key
        assert torch.equal(first[key].view(torch.uint8), converted[key].view(torch.uint8)), key


def test_strength_scales_and_zero_is_the_clean_model(checkpoints, tmp_path) -> None:
    default, _, _, _ = checkpoints
    base = retained(default)
    lora = write_lora(tmp_path / "id.safetensors", base, 0.03)
    half = retained(default, None, (request(lora, 0.5),))
    for key in TARGETS:
        assert projection(half[key], base[key], intended(lora, key, 0.5)) >= 0.95
    zero = retained(default, None, (request(lora, 0.0),))  # upstream skips a strength-0 request
    for key in TARGETS:
        assert torch.equal(zero[key].view(torch.uint8), base[key].view(torch.uint8)), key
    assert int(zero["__fused_keys__"]) == 0
    assert lora_fuse.requests([type("L", (), {"strength": 0.0, "path": lora})()]) == []


def test_the_header_check_binds_exactly_what_upstream_binds(checkpoints, tmp_path) -> None:
    default, _, _, _ = checkpoints
    base = retained(default)
    kohya = write_lora(tmp_path / "kohya.safetensors", base, 0.03, style="kohya",
                       extras={"reference_slot_embedding.weight": torch.ones(2, 8)})  # fmt: skip
    plain = write_lora(tmp_path / "plain.safetensors", base, 0.03, style="kohya")
    model = lora_slot.transformer_model_keys(read_safetensors_header(default))
    # W49: the header check refuses extra tensors (the MSR adapter's are gone); the key stage still drops them.
    with pytest.raises(lora_slot.LoraRejected, match="non-LoRA tensor"):
        lora_slot.inspect_file(read_safetensors_header(kohya), model, lora_slot.IDENTITY)
    fmt = lora_slot.inspect_file(read_safetensors_header(plain), model, lora_slot.IDENTITY)
    registry = ModelRegistry()
    model_metadata = registry.mapping((default,), (wd.RENAME,)).tensor_mapping.destination_metadata
    assert set(model) == set(model_metadata)
    mapping = registry.mapping((kohya,), (lora_fuse.key_stage(),))
    assert set(bind_lora_factors(mapping, model_metadata)) == set(fmt.targets) == set(TARGETS)
    assert fmt.alpha and fmt.convention == "lora_down/lora_up"
    assert not any("reference_slot" in k for k in mapping.tensor_mapping.destination_metadata)  # never a factor
    stage = lora_fuse.key_stage()
    for raw in read_safetensors_header(kohya).tensors:
        if raw.endswith(lora_slot.FACTOR_SUFFIXES):
            assert stage.apply_to_key(raw) == lora_slot.normalize_key(raw), raw


def test_the_policy_changes_only_with_a_fusing_lora() -> None:
    base = build_policy("x.safetensors")
    lora = type("L", (), {"strength": 0.0})()
    assert lora_fuse.policy(base, []) is base and lora_fuse.policy(base, [lora]) is base
    lora.strength = 0.7
    swapped = lora_fuse.policy(base, [lora])
    assert swapped.fuse_rule is lora_fuse.DITHER_RULE and swapped.sd_ops == base.sd_ops
    assert swapped.module_ops == base.module_ops
    assert lora_fuse.RULE_NAME.startswith("iatdn-dither-v1:seed=")


def test_the_upstream_lora_code_is_the_pinned_one() -> None:
    lora_fuse.check_upstream()


# --- W35: LoRA factors streamed block by block during the RAM fill --------------------------------------------------

from ltx_core.loader import streaming_builder  # noqa: E402
from ltx_core.loader.checkpoint import CheckpointReader  # noqa: E402
from ltx_core.loader.lora import LoRAFuser, whole_adapter_spec  # noqa: E402
from ltx_core.loader.state_loader import StateLoader  # noqa: E402


def _two_loras(tmp_path: Path, base: dict[str, torch.Tensor]) -> tuple[LoRARequest, ...]:
    """Two adapters on the same weights: one A/B, one kohya-style with an alpha folded by the key stage."""
    ab = write_lora(tmp_path / "ab.safetensors", base, 0.03)
    kohya = write_lora(tmp_path / "kohya.safetensors", base, 0.02, style="kohya", seed=11)
    return request(ab), request(kohya, 0.7)


def _same(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.dtype != b.dtype or a.shape != b.shape or a.is_meta != b.is_meta:
        return False
    return a.is_meta or torch.equal(a.reshape(-1).view(torch.uint8), b.reshape(-1).view(torch.uint8))  # meta: unbound


@pytest.mark.parametrize("path_kind", ["official", "int8-decoded"])
def test_streamed_factors_fill_bit_for_bit_what_the_preloaded_factors_fill(checkpoints, tmp_path, monkeypatch,
                                                                            path_kind) -> None:
    default, quantized, fmt, _ = checkpoints
    path, f = (default, None) if path_kind == "official" else (quantized, fmt)
    base = retained(path, f)
    loras = _two_loras(tmp_path, base)
    assert streaming_builder.StateLoader is StateLoader  # upstream's preload
    preloaded = retained(path, f, loras)
    monkeypatch.setattr(streaming_builder, "StateLoader", lora_fuse.StreamedFactorStateLoader)
    streamed = retained(path, f, loras)
    assert preloaded.keys() == streamed.keys()
    for key in preloaded:
        assert _same(preloaded[key], streamed[key]), key
    for key in TARGETS:  # the LoRAs really fused (not two equally clean fills)
        assert not _same(streamed[key], base[key]), key


def test_the_fill_reads_each_blocks_factors_once_in_fill_order_and_never_preloads(checkpoints, tmp_path,
                                                                                 monkeypatch) -> None:
    default = checkpoints[0]
    loras = _two_loras(tmp_path, retained(default))
    made: list[lora_fuse.StreamedFactors] = []

    class Recording(lora_fuse.StreamedFactors):
        def __init__(self, adapter) -> None:  # noqa: ANN001
            super().__init__(adapter)
            made.append(self)

        def _read(self, group: str) -> dict[str, torch.Tensor]:
            assert self._current is None  # the previous block's factors are released before the next block's read
            return super()._read(group)

    def preload(*args, **kwargs):  # noqa: ANN002, ANN003
        raise AssertionError("LoRA factors were preloaded")

    monkeypatch.setattr(lora_fuse, "StreamedFactors", Recording)
    monkeypatch.setattr(StateLoader, "load_factors", preload)
    monkeypatch.setattr(streaming_builder, "StateLoader", lora_fuse.StreamedFactorStateLoader)
    retained(default, None, loras)
    assert len(made) == 2
    for factors in made:  # streamed blocks first (the RAM fill), then the residents (proj_out)
        assert factors.reads == ["transformer_blocks.0", "transformer_blocks.1", ""], factors.reads


def test_streamed_factors_are_upstreams_factors_and_read_nothing_until_asked(checkpoints, tmp_path) -> None:
    default = checkpoints[0]
    lora = write_lora(tmp_path / "kohya.safetensors", retained(default), 0.03, style="kohya")
    registry = ModelRegistry()
    model_metadata = registry.mapping((default,), (wd.RENAME,)).tensor_mapping.destination_metadata
    mapping = registry.mapping((lora,), (lora_fuse.key_stage(),))
    adapter = whole_adapter_spec(mapping, bind_lora_factors(mapping, model_metadata), "kohya", strength=1.0)
    factors = lora_fuse.StreamedFactors(adapter)
    assert len(factors) == 2 * len(TARGETS) and set(factors) == set(adapter.unit.metadata)
    first = adapter.bindings["transformer_blocks.1.attn1.to_v.weight"].b
    assert first in factors and "transformer_blocks.1.attn1.to_v.weight" not in factors
    assert factors.reads == []  # membership, iteration and length never read
    loader = StateLoader(LoRAFuser(), registry, RetentionPolicy())
    with CheckpointReader.open(mapping.paths) as reader:
        (upstream,) = loader.load_factors((adapter,), torch.device("cpu"), reader)
    assert _same(factors[first], upstream.tensors[first])
    assert factors.reads == ["transformer_blocks.1"]
    for key in adapter.unit.metadata:
        assert _same(factors[key], upstream.tensors[key]), key  # the folded alpha included
    assert factors[first].dtype == torch.float32  # the key stage's alpha fold, exactly as upstream stores it


def test_factor_groups_follow_the_streamed_blocks() -> None:
    assert lora_fuse.factor_group("transformer_blocks.12.attn1.to_q.weight") == "transformer_blocks.12"
    assert lora_fuse.factor_group("transformer_blocks.0.ff.net.0.proj.weight") == "transformer_blocks.0"
    assert lora_fuse.factor_group("proj_out.weight") == ""


def test_the_streamed_factors_install_only_over_the_pinned_upstream(monkeypatch) -> None:
    lora_fuse.check_upstream_streaming()
    monkeypatch.setattr(streaming_builder, "StateLoader", StateLoader)
    assert lora_fuse.install_streamed_factors()
    assert streaming_builder.StateLoader is lora_fuse.StreamedFactorStateLoader
    assert lora_fuse.install_streamed_factors()  # idempotent
    monkeypatch.setattr(streaming_builder, "StateLoader", type("Other", (), {}))
    with pytest.raises(RuntimeError, match="not upstream"):
        lora_fuse.install_streamed_factors()
