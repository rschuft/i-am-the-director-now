"""The GPU bundles a scene runtime is started with: the selection, the hold options and their checks."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

import i_am_the_director_now.domain.references as refs
from i_am_the_director_now.application.runtime_support import _startup_log
from i_am_the_director_now.domain.types import IdentityLora


@dataclass(frozen=True)
class GpuSelection:
    """The GPU models selected again during a launch (after a LoRA was trained)."""

    bundle_id: str
    identity_loras: tuple[IdentityLora, ...]
    hold: Any  # HoldOptions
    report: dict[str, Any] | None = None  # the launch report (resolver.launch_report)
    picks: dict[str, str] = field(default_factory=dict)  # the video picks it was selected with
    bundles: dict[str, Any] = field(default_factory=dict)  # every SelectedBundle it made, by id


@dataclass(frozen=True)
class HoldOptions:
    """Identity hold for one launch: what loaded, the bundles, the worker variants."""

    adapter: Any  # models.reference_adapter.ReferenceAdapterInfo or None (MSR)
    adapter_note: str
    hold_bundles: dict[Any, str] | None  # False: the plain bundle; "msr": the MSR identity-hold bundle
    variants: dict[str, tuple[tuple[str, str], ...]] | None  # bundle id -> the worker environment that selects it
    bundles: dict[str, Any] = field(default_factory=dict)  # the hold bundles' SelectedBundle, by id
    # Each base bundle's per-cast bundles (lora_bindings.CastBundles); empty: no identity LoRA loaded.
    cast_bundles: dict[str, dict[tuple[str, ...], str]] = field(default_factory=dict)

    def runtime_kwargs(self) -> dict[str, Any]:
        return {"reference_adapter": self.adapter, "reference_adapter_note": self.adapter_note,
                "hold_bundles": self.hold_bundles, "cast_bundles": self.cast_bundles}  # fmt: skip


def picks_subset(picks: Mapping[str, str], bundle: str) -> dict[str, str]:
    """The picks one bundle's selection reads."""
    from i_am_the_director_now.models import picks as model_picks
    from i_am_the_director_now.models.resolver import used_pick_keys

    return model_picks.subset(picks, used_pick_keys(bundle))


def video_selection_picks(stored: Mapping[str, str], actor_loras: Iterable[tuple[str, str]] = ()) -> dict[str, str]:
    """The picks the GPU models are selected with (by the app and, through ``IATDN_MODEL_PICKS``, by the GPU worker):
    the stored video picks, with each actor's LoRA strength (W12, kept by actor) written as the strength of the LoRA
    that actor has now (``actor_loras``: ``(actor id, LoRA id)`` pairs)."""
    from i_am_the_director_now.models import layout
    from i_am_the_director_now.models import picks as model_picks

    return model_picks.with_actor_strengths(picks_subset(stored, "ltx"), stored, actor_loras, layout.LTX_BASE)


def actor_lora_pairs(store: Any) -> list[tuple[str, str]]:
    """The cast's ``(actor id, LoRA id)`` pairs, read from the store (none when it holds no cast)."""
    from i_am_the_director_now.persistence.cast import CastRows

    try:
        return [(a["actor_id"], a["lora_id"]) for a in CastRows(store).actors() if a.get("lora_id")]
    except Exception as exc:  # noqa: BLE001 - a store without the cast's tables: no actor strengths
        _startup_log.warning("the actors' LoRAs could not be read for their strengths: %s", exc)
        return []


def identity_hold_options(settings: Any, gpu: Any, disabled: frozenset[str],
                          picks: Mapping[str, str] | None = None) -> HoldOptions:  # fmt: skip
    """Identity hold's bundles for a launch whose plain LTX bundle is ``gpu``.

    ``gpu`` is selected without the identity-hold LoRA (``select_bundle`` default). With a usable MSR reference adapter
    its own bundle is selected too (the adapter fused), and every bundle gets the worker environment that makes its
    worker select it.
    """
    from i_am_the_director_now.inference.worker import HOLD_ENV_MSR, REFERENCE_ADAPTER_ENV
    from i_am_the_director_now.models.reference_adapter import find_reference_adapter
    from i_am_the_director_now.models.resolver import select_bundle

    from i_am_the_director_now.models import picks as model_picks

    picks = picks_subset(picks if picks is not None else getattr(gpu, "picks", {}) or {}, "ltx")
    env = (model_picks.PICKS_ENV, model_picks.to_env(picks))  # every variant's worker selects with them
    adapter_lora = getattr(gpu, "reference_adapter", None)
    adapter, adapter_note = find_reference_adapter([adapter_lora] if adapter_lora is not None else [])
    if adapter is None:
        if not getattr(gpu, "cast_loras", ()):
            return HoldOptions(None, adapter_note, None, None, bundles={gpu.bundle_id: gpu})
        # No identity hold, but identity LoRAs: the plain bundle and its per-cast bundles are variants.
        variants = {gpu.bundle_id: ((REFERENCE_ADAPTER_ENV, "0"), env)}
        selected = {gpu.bundle_id: gpu}
        cast_bundles = add_cast_variants(variants, selected)
        return HoldOptions(None, adapter_note, None, variants, bundles=selected, cast_bundles=cast_bundles)
    hold_bundles: dict[Any, str] = {False: gpu.bundle_id}
    variants = {gpu.bundle_id: ((REFERENCE_ADAPTER_ENV, "0"), env)}
    selected = {gpu.bundle_id: gpu}
    on = select_bundle(settings, "ltx", disabled=disabled, reference_adapter=True, picks=picks)
    hold_bundles[refs.MECHANISM_MSR] = on.bundle_id
    variants[on.bundle_id] = ((REFERENCE_ADAPTER_ENV, HOLD_ENV_MSR), env)
    selected[on.bundle_id] = on
    cast_bundles = add_cast_variants(variants, selected) if getattr(gpu, "cast_loras", ()) else {}
    return HoldOptions(adapter, adapter_note, hold_bundles, variants, selected, cast_bundles)


def add_cast_variants(variants: dict[str, tuple[tuple[str, str], ...]],
                      selected: dict[str, Any]) -> dict[str, dict[tuple[str, ...], str]]:  # fmt: skip
    """For each base bundle in ``variants`` (the plain bundle and each identity-
    hold bundle, selected without identity LoRAs) its bundle for every set of loaded identity LoRAs a segment's cast can
    carry (``resolver.with_cast``), added to ``variants`` (the worker environment names the set) and ``selected``.
    Returns base bundle id -> sorted LoRA ids -> bundle id. The bases' environment names the empty set."""
    from i_am_the_director_now.inference.worker import CAST_LORAS_ENV, cast_loras_env
    from i_am_the_director_now.models.resolver import cast_subsets, with_cast

    out: dict[str, dict[tuple[str, ...], str]] = {}
    for base_id in list(variants):
        base, env = selected[base_id], variants[base_id]
        variants[base_id] = (*env, (CAST_LORAS_ENV, ""))
        out[base_id] = {}
        for key in cast_subsets(base):
            derived = with_cast(base, key)
            variants[derived.bundle_id] = (*env, (CAST_LORAS_ENV, cast_loras_env(key)))
            selected[derived.bundle_id] = derived
            out[base_id][key] = derived.bundle_id
    return out


def identity_loras_of(gpu: Any) -> tuple[IdentityLora, ...]:
    """The identity LoRAs the launch's LTX selection loaded, in load order; each is fused only
    into the renders whose cast includes its actor (``SelectedBundle.cast_loras``).

    The reference adapter is no identity LoRA (it is fused only into its identity-hold bundle); a strength-0 identity
    LoRA is loaded and listed, though it changes no weight.
    """
    from i_am_the_director_now.models.lora import person_lora

    return tuple(IdentityLora(lora.id, lora.trigger, lora.sha256, float(lora.strength), person_lora(lora))
                 for lora in getattr(gpu, "cast_loras", ()))  # fmt: skip
