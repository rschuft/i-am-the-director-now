"""Launch-time LoRAs (I3) inside the pinned ltx-core loader: key stage, fuse rule, extra tensors.

The LoRAs of the effective bundle (``models/lora.py``, validated from headers at launch) go to the
pinned ``DistilledPipeline(loras=...)`` unchanged in kind: upstream binds each adapter's factor
pairs to the transformer weights (``loader/lora.py`` ``bind_lora_factors``), and when the
transformer is RAM-filled (``streaming_builder.py`` ``_fill_ram_unit`` ->
``_fill_patched_host_unit``) it computes every bound weight's delta ``(B * strength) @ A`` on the
GPU (``LoRAFuser._delta``) and hands it to the stage's fuse rule; the fused unit is the one the
registry retains (``RetentionPolicy.active``, page-locked host RAM), keyed by its adapters and
strengths (``state_entry.FusedKey``). Later builds find it there: the LoRA is fused once per
worker, the retained bytes are those of the clean model, and nothing is fused per step.

Ours are only the two seams upstream offers for this:

* :func:`key_stage`: the adapter's ``SDOps`` (``LoraPathStrengthAndSDOps.sd_ops``). It keeps only
  factor and ``.alpha`` tensors, renames them as :data:`..models.lora.KEY_RENAMES` says (drop the
  ``diffusion_model.`` prefix, ``lora_down``/``lora_up`` -> ``lora_A``/``lora_B``) and folds
  ``alpha / rank`` into B. A reference adapter's other tensors never reach the binder; they are
  read separately (:func:`load_extras`) and exposed to the worker.
* :data:`DITHER_RULE`: the ``QuantizationPolicy.fuse_rule`` (``compose_quantization`` puts it on
  the builder). Upstream's fp8-cast rule adds a BF16 delta and rounds to FP8 to nearest (its
  stochastic Triton kernel does not exist on Windows), which drops most deltas below half an FP8
  step: e4m3 keeps 3 mantissa bits. This rule aggregates the delta in float32 and rounds
  ``weight + delta`` to the stored dtype (FP8 or BF16) STOCHASTICALLY, so the expected stored
  value is exactly ``weight + delta``. The random draw of each weight comes from a generator seeded
  by (``recipe.LORA_DITHER_SEED``, the weight's key): a fill is reproducible bit for bit on the
  same GPU and torch build, whatever the fill order.

The recipe's quantization path is the same for the official BF16 checkpoint and a decoded
override (``inference.weight_decode`` runs FIRST in the transformer builder's stages): both reach
the fuse rule as the retained FP8 (block linears) or BF16 (other) weights.

The factors are read block by block while the RAM fill visits the blocks (W35,
:class:`StreamedFactorStateLoader`), not preloaded for the whole fill: see the note above it.
"""

from __future__ import annotations

import dataclasses
import hashlib
import inspect
import math
import threading
import weakref
from collections.abc import Iterator, Mapping, Sequence
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import torch
import ltx_core.loader.state_loader as _state_loader
import ltx_core.loader.streaming_builder as _streaming_builder
from ltx_core.loader.checkpoint import CheckpointReader
from ltx_core.loader.lora import FLOAT_FUSE_RULE, LoRAFuser
from ltx_core.loader.lora_request import LoraPathStrengthAndSDOps
from ltx_core.loader.mapping import file_read_parts, fill_from_source
from ltx_core.loader.placement import Placement
from ltx_core.loader.sd_ops import KeyMatching, KeyReplacement, KeyValueOperation, SDOps
from ltx_core.loader.simple_builder import SimpleBuilder
from ltx_core.loader.state_entry import SourceKey
from ltx_core.loader.state_loader import StateLoader
from ltx_core.loader.units import (
    MPS_HOST_FUSED_FP8,
    FuseRule,
    LoRAUnitSpec,
    MetadataUnit,
    PatchedUnitSpec,
    TensorsUnit,
    lora_target,
)
from ltx_core.quantization.policy import QuantizationPolicy

from i_am_the_director_now.inference import recipe
from i_am_the_director_now.models.lora import ALPHA, FACTOR_B, FACTOR_SUFFIXES, KEY_RENAMES

KEY_STAGE_NAME = "iatdn-lora-keys:v1"
RULE_NAME = f"{recipe.LORA_FUSE_RULE}:seed={recipe.LORA_DITHER_SEED}"

# The upstream code this module relies on (ltx-core 1.6.2), guarded by source hash: the delta
# product and its strength, the binder's factor names, and the skipping of strength-0 requests.
_UPSTREAM_SHA256 = {
    "LoRAFuser._delta": "65f21333a00a7d56a8f4875a8d7fd653b7a3dbafb1bdbef473690168a40788a1",
    "lora_target": "5ff4358923d43ff143cc93f2014663281ae509f3526f8c8633b299f2616bac91",
    "SimpleBuilder._adapters": "6e5891239ab4194eaf4ddc0ad0a04cbb164aa9cccff3af6c504fa9080e3e7683",
}


def _source_sha256(obj: Any) -> str:
    return hashlib.sha256(inspect.getsource(obj).encode("utf-8")).hexdigest()


def check_upstream() -> None:
    """Fail loudly unless the upstream LoRA code this module was written against is unchanged."""
    for name, obj in (("LoRAFuser._delta", LoRAFuser._delta), ("lora_target", lora_target),
                      ("SimpleBuilder._adapters", SimpleBuilder._adapters)):  # fmt: skip
        got, want = _source_sha256(obj), _UPSTREAM_SHA256[name]
        if got != want:
            raise RuntimeError(
                f"ltx-core {name} changed (source sha256 {got}); inference/lora_fuse.py was written for {want}. "
                "Re-review the launch-time LoRA path."
            )


# --- the adapter's key stage ----------------------------------------------------------------------


def _fold_alpha(key: str, inputs: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    b = inputs[key]
    alpha_key = key.replace(FACTOR_B, ALPHA)
    if alpha_key not in inputs:
        return {key: b}
    alpha = float(inputs[alpha_key].float().reshape(-1)[0])
    return {key: b.float() * (alpha / b.shape[1])}


def _fold_alpha_abstract(key: str, inputs: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    b = inputs[key]
    if key.replace(FACTOR_B, ALPHA) not in inputs:
        return {key: b}
    return {key: torch.empty(b.shape, dtype=torch.float32, device="meta")}


def key_stage() -> SDOps:
    """The adapter stage: keep factors (+ alpha), rename to lora_A/lora_B model keys, fold alpha into B."""
    stage = SDOps(KEY_STAGE_NAME)
    for suffix in FACTOR_SUFFIXES:
        stage = stage.with_matching(suffix=suffix)
    for old, new in KEY_RENAMES:
        stage = stage.with_replacement(old, new)
    fold = KeyValueOperation(
        _fold_alpha, _fold_alpha_abstract, ((KeyMatching(suffix=FACTOR_B), KeyReplacement(FACTOR_B, ALPHA)),)
    )
    return stage.with_kv_operation(fold, key_suffix=FACTOR_B)


# --- the fuse rule --------------------------------------------------------------------------------

_MANTISSA_BITS = {torch.float8_e4m3fn: 3, torch.float8_e5m2: 2, torch.bfloat16: 7, torch.float16: 10}


def key_seed(key: str, seed: int = recipe.LORA_DITHER_SEED) -> int:
    """The dither generator seed of one weight: fixed per (recipe seed, weight key)."""
    return int.from_bytes(hashlib.sha256(f"{seed}:{key}".encode()).digest()[:8], "little") & ((1 << 63) - 1)


def stochastic_round(x: torch.Tensor, dtype: torch.dtype, generator: torch.Generator) -> torch.Tensor:
    """``x`` (float32) rounded to ``dtype`` stochastically: up with probability = the fraction of a step.

    Exact on the target grid (normal and subnormal), saturating at the dtype's finite maximum, so
    ``E[result] = x`` for every ``|x| <= max``.
    """
    info = torch.finfo(dtype)
    mantissa = _MANTISSA_BITS[dtype]
    min_exponent = int(math.log2(info.smallest_normal))
    x = x.clamp(-info.max, info.max)
    _, exponent = torch.frexp(x)  # x = m * 2**e, 0.5 <= |m| < 1: floor(log2 |x|) = e - 1
    step = torch.ldexp(torch.ones_like(x), torch.clamp(exponent - 1, min=min_exponent) - mantissa)
    scaled = x / step  # exact: a power-of-two scale
    low = torch.floor(scaled)
    up = torch.rand(x.shape, generator=generator, device=x.device, dtype=torch.float32) < (scaled - low)
    return ((low + up) * step).clamp(-info.max, info.max).to(dtype)


def _dither_patch(
    key: str, weight: torch.Tensor, delta: torch.Tensor, _clean: Mapping[str, torch.Tensor]
) -> Mapping[str, torch.Tensor]:
    if not weight.is_floating_point():
        raise ValueError(f"{key!r} is {weight.dtype}; launch-time LoRAs fuse into float weights only")
    total = weight.float() + delta.float()
    if weight.dtype not in _MANTISSA_BITS:  # float32/float64: the sum is the stored value
        return {key: total.to(weight.dtype)}
    generator = torch.Generator(device=weight.device)
    generator.manual_seed(key_seed(key))
    return {key: stochastic_round(total, weight.dtype, generator)}


DITHER_RULE = FuseRule(RULE_NAME, torch.float32, _dither_patch, host_fused_dtypes=MPS_HOST_FUSED_FP8)


def round_to_nearest_rule() -> FuseRule:
    """Upstream's fp8-cast rule (the comparison control): BF16 delta, round-to-nearest without Triton."""
    from ltx_core.quantization.fp8_cast import FP8_CAST_UNIT_FUSE_RULE

    return FP8_CAST_UNIT_FUSE_RULE


# --- the bundle's LoRAs -------------------------------------------------------------------------


def active(loras: Sequence[Any]) -> tuple[Any, ...]:
    """The LoRAs that change weights (strength 0 is loaded and reported, but fuses nothing)."""
    return tuple(lora for lora in loras if lora.strength != 0)


def requests(loras: Sequence[Any]) -> list[LoraPathStrengthAndSDOps]:
    """``DistilledPipeline(loras=...)`` for the bundle's LoRAs, in load order (strength 0 left out)."""
    stage = key_stage()
    return [LoraPathStrengthAndSDOps(str(lora.path), float(lora.strength), stage) for lora in active(loras)]


def policy(base: QuantizationPolicy, loras: Sequence[Any]) -> QuantizationPolicy:
    """The recipe's quantization policy, with :data:`DITHER_RULE` when a LoRA fuses (unchanged otherwise)."""
    if not active(loras):
        return base
    check_upstream()
    return dataclasses.replace(base, fuse_rule=DITHER_RULE)


# --- streamed factors (W35) -----------------------------------------------------------------------
# Upstream (ltx-core 1.6.2) ``StreamingBuilder.build`` (streaming_builder.py:88-131) loads EVERY LoRA's factors once,
# before the RAM fill, with ``StateLoader.load_factors`` (state_loader.py:211-247). A factor unit the placement
# policy does not retain (ours retains active units only) goes to ``LoRAFuser.factor_loading_placement``: for a fuse
# on CUDA page-locked host RAM. Those factors stay allocated until the build returns, i.e. across the whole fill,
# while the retained FP8 transformer grows beside them. Measured (W35, the app's bundles): 11.4 GiB of page-locked
# factors with identity hold off (two plain LoRAs, ranks 128 + 768), 13.4 GiB with the MSR reference adapter;
# the worker's working set peaked at retained + factors (39.2 / 41.6 GiB) at the end of the fill.
#
# The fuser reads a bound weight's two factors only when it fuses that weight (``LoRAFuser._delta`` via ``_fused``),
# and the RAM fill visits the transformer one streamed unit (block) at a time. The streaming builder's
# ``StateLoader`` becomes :class:`StreamedFactorStateLoader`: for exactly the factor units upstream would load into
# unretained storage it returns a :class:`StreamedFactors` mapping, which reads the factors binding ONE block's
# weights from the LoRA file when the fuser first asks for one of them, with upstream's own reader, key stage and
# storage (``file_read_parts`` + ``fill_from_source`` into ``_unit_storage``, as ``load_factors`` does, on the host
# without pinning), and lets them go when the fuser asks for another block's. Same bytes, same key stage, same
# dtypes and the same device arithmetic: the deltas, hence the fill, are bit for bit the preloaded ones; only the
# factors' residency changes (one block's instead of all of them). Factor units the registry holds or the policy
# retains keep upstream's path.
_STREAMING_UPSTREAM_SHA256 = {
    "StateLoader.load_factors": "8b26483a7041cd8a8812d87372417407094c5123b89799c089700c2e34f2bbdf",
    "StreamingBuilder.build": "e9ad6740d00b6ce912ac0ad906b40eb3267cce3216349882fa46465812d4685c",
    "state_loader._unit_storage": "195b2457ac6fc62f4685594ec832d290de153023a19ac04b465ab1f6efa7b346",
    "LoRAFuser._fused": "f2d8779ca3a4294be9fc009d42a3eca21b0e9a3615a07b810e7408d83f8be093",
}
_HOST = Placement(torch.device("cpu"))


def check_upstream_streaming() -> None:
    """Fail loudly unless the upstream factor loading this module streams is the code it was written against."""
    for name, obj in (("StateLoader.load_factors", StateLoader.load_factors),
                      ("StreamingBuilder.build", _streaming_builder.StreamingBuilder.build),
                      ("state_loader._unit_storage", _state_loader._unit_storage),
                      ("LoRAFuser._fused", LoRAFuser._fused)):  # fmt: skip
        got, want = _source_sha256(obj), _STREAMING_UPSTREAM_SHA256[name]
        if got != want:
            raise RuntimeError(
                f"ltx-core {name} changed (source sha256 {got}); the streamed LoRA factors were written for {want}. "
                "Re-review inference/lora_fuse.py."
            )


def factor_group(model_key: str) -> str:
    """The streamed unit a model weight belongs to: its key up to the first block index ("" outside the blocks)."""
    parts = model_key.split(".")
    for index, part in enumerate(parts):
        if part.isdecimal():
            return ".".join(parts[: index + 1])
    return ""


class StreamedFactors(Mapping[str, torch.Tensor]):
    """One LoRA's factor tensors, read from its file a block at a time when the fuser asks for them.

    Keys and metadata are the adapter's selected factors (``adapter.unit``). Reading one key reads every factor
    binding a weight of the same block (:func:`factor_group`) into fresh host storage and releases the block read
    before; membership, iteration and length never read. The mapping owns its own checkpoint reader (closed when the
    mapping is collected), so it stays usable outside the build that created it.
    """

    def __init__(self, adapter: LoRAUnitSpec) -> None:
        self._adapter = adapter
        self._metadata = adapter.unit.metadata
        aliases = adapter.load_mapping.tensor_mapping.destination_aliases
        if any(key in aliases for key in self._metadata):
            raise ValueError(f"LoRA factors of {adapter.unit.unit_id!r} share storage; they cannot be streamed")
        group_of: dict[str, str] = {}
        for model_key, pair in adapter.bindings.items():
            group = factor_group(model_key)
            for key in (pair.a, pair.b):
                group_of.setdefault(key, group)
        self._group_of = {key: group_of.get(key, "") for key in self._metadata}
        self._groups: dict[str, list[str]] = {}
        for key, group in self._group_of.items():
            self._groups.setdefault(group, []).append(key)
        self._stack = ExitStack()
        self._reader = CheckpointReader(adapter.load_mapping.paths, self._stack)
        weakref.finalize(self, self._stack.close)
        self._lock = threading.Lock()
        self._current: tuple[str, dict[str, torch.Tensor]] | None = None
        self.reads: list[str] = []  # the groups read, in order (evidence and tests)

    def __getitem__(self, key: str) -> torch.Tensor:
        group = self._group_of[key]
        with self._lock:
            if self._current is None or self._current[0] != group:
                self._current = None  # the previous block's factors go before the next block's are read
                self._current = (group, self._read(group))
            return self._current[1][key]

    def __contains__(self, key: object) -> bool:
        return key in self._metadata

    def __iter__(self) -> Iterator[str]:
        return iter(self._metadata)

    def __len__(self) -> int:
        return len(self._metadata)

    def _read(self, group: str) -> dict[str, torch.Tensor]:
        adapter = self._adapter
        unit = MetadataUnit(f"{adapter.unit.unit_id}@{group or 'rest'}",
                            {key: self._metadata[key] for key in self._groups[group]})  # fmt: skip
        selection = dataclasses.replace(adapter, unit=unit)
        tensors = adapter.load_mapping.tensor_mapping
        _, values, _ = _state_loader._unit_storage(unit.metadata, _HOST, tensors.destination_strides,
                                                   tensors.destination_aliases)  # fmt: skip
        fill_from_source(file_read_parts(PatchedUnitSpec(selection, FLOAT_FUSE_RULE)), self._reader,
                         destination=values, device=_HOST.device)  # fmt: skip
        self.reads.append(group)
        return values


@dataclasses.dataclass(frozen=True, slots=True)
class StreamedFactorStateLoader(StateLoader):
    """Upstream ``StateLoader`` whose unretained LoRA factor units are :class:`StreamedFactors` (see the note above)."""

    def load_factors(self, loras: Sequence[LoRAUnitSpec], device: torch.device, source: Any) -> tuple[TensorsUnit, ...]:
        supplied: list[TensorsUnit] = []
        loaded: dict[SourceKey, TensorsUnit] = {}
        for adapter in loras:
            key = SourceKey.from_unit_spec(adapter)
            if key not in loaded:
                if self.placement_policy.placement(adapter).device is None and self.registry.get_state(key) is None:
                    loaded[key] = TensorsUnit(adapter.unit.unit_id, StreamedFactors(adapter))
                else:  # held by the registry or retained by the policy: upstream's path, unchanged
                    (loaded[key],) = StateLoader.load_factors(self, (adapter,), device, source)
            supplied.append(loaded[key])
        return tuple(supplied)


def install_streamed_factors() -> bool:
    """Make the streaming builder (the transformer's RAM fill) stream LoRA factors; True when (already) installed."""
    bound = _streaming_builder.StateLoader
    if bound is StreamedFactorStateLoader:
        return True
    check_upstream_streaming()
    if bound is not StateLoader:
        raise RuntimeError(f"streaming_builder.StateLoader is {bound!r}, not upstream's; re-review the streamed factors")
    _streaming_builder.StateLoader = StreamedFactorStateLoader  # type: ignore[misc]
    return True


def load_extras(path: Path, names: Sequence[str]) -> dict[str, torch.Tensor]:
    """A reference adapter's non-LoRA tensors (CPU), read by position from the file (no file mapping)."""
    if not names:
        return {}
    from i_am_the_director_now.inference.ltx_adapter import PositionalSafeOpen

    with PositionalSafeOpen(path) as handle:
        return {name: handle.get_tensor(name) for name in names}
