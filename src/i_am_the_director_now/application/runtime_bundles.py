"""The GPU bundles a scene runtime is started with: the selection, its per-cast bundles and their worker variants."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from i_am_the_director_now.application.runtime_support import _startup_log
from i_am_the_director_now.domain.types import IdentityLora


@dataclass(frozen=True)
class GpuSelection:
    """The GPU models selected again during a launch (after a LoRA was trained)."""

    bundle_id: str
    identity_loras: tuple[IdentityLora, ...]
    options: Any  # BundleOptions
    report: dict[str, Any] | None = None  # the launch report (resolver.launch_report)
    picks: dict[str, str] = field(default_factory=dict)  # the video picks it was selected with
    bundles: dict[str, Any] = field(default_factory=dict)  # every SelectedBundle it made, by id


@dataclass(frozen=True)
class BundleOptions:
    """The bundles of one selection: the worker variants, every bundle made, the per-cast bundles."""

    variants: dict[str, tuple[tuple[str, str], ...]] | None  # bundle id -> the worker environment that selects it
    bundles: dict[str, Any] = field(default_factory=dict)  # every SelectedBundle made, by id
    # Each base bundle's per-cast bundles (lora_bindings.CastBundles); empty: no identity LoRA loaded.
    cast_bundles: dict[str, dict[tuple[str, ...], str]] = field(default_factory=dict)

    def runtime_kwargs(self) -> dict[str, Any]:
        return {"cast_bundles": self.cast_bundles}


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


def actor_picture_members(store: Any) -> list[Any]:
    """W87: the actors with a picture LoRA (``actor_loras.CastMember``s), read from the store (none without a cast)."""
    from i_am_the_director_now.imagegen.actor_loras import members
    from i_am_the_director_now.persistence.cast import CastRows

    try:
        return [m for m in members(CastRows(store).actors()) if m.lora_id]
    except Exception as exc:  # noqa: BLE001 - a store without the cast's tables: no picture LoRAs shown
        _startup_log.warning("the actors' picture LoRAs could not be read: %s", exc)
        return []


def bundle_options(gpu: Any, picks: Mapping[str, str] | None = None) -> BundleOptions:
    """The bundles of a selection whose plain LTX bundle is ``gpu``: with identity LoRAs loaded, the plain bundle and its
    per-cast bundles are worker variants, each with the worker environment that makes its worker select it; without,
    the plain bundle alone (no variants). (W49 removed identity hold's bundle with the MSR reference adapter fused.)
    """
    from i_am_the_director_now.models import picks as model_picks

    if not getattr(gpu, "cast_loras", ()):
        return BundleOptions(None, bundles={gpu.bundle_id: gpu})
    picks = picks_subset(picks if picks is not None else getattr(gpu, "picks", {}) or {}, "ltx")
    variants = {gpu.bundle_id: ((model_picks.PICKS_ENV, model_picks.to_env(picks)),)}  # every variant selects with them
    selected = {gpu.bundle_id: gpu}
    cast_bundles = add_cast_variants(variants, selected)
    return BundleOptions(variants, bundles=selected, cast_bundles=cast_bundles)


def add_cast_variants(variants: dict[str, tuple[tuple[str, str], ...]],
                      selected: dict[str, Any]) -> dict[str, dict[tuple[str, ...], str]]:  # fmt: skip
    """For each base bundle in ``variants`` (the plain bundle, selected without identity LoRAs) its bundle for every set of loaded identity LoRAs a segment's cast can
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

    A strength-0 identity LoRA is loaded and listed, though it changes no weight.
    """
    from i_am_the_director_now.models.lora import person_lora

    return tuple(IdentityLora(lora.id, lora.trigger, lora.sha256, float(lora.strength), person_lora(lora))
                 for lora in getattr(gpu, "cast_loras", ()))  # fmt: skip
