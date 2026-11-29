"""Resolve the model bundles the runtime uses.

:func:`resolve_bundle` returns a verified DOWNLOADED bundle (``.local/models/bundles.json``,
written by ``python -m i_am_the_director_now.models fetch``); the application never downloads at
startup. :func:`select_bundle` (S11) returns the EFFECTIVE bundle for a launch: the downloaded
defaults plus every file-drop override in ``.local/models/overrides/<slot>/`` that passes its
checks (:mod:`.overrides`), with its immutable identity and bundle id. Overrides are read only
here, once per launch; the GPU worker re-resolves at its own start only to prove it still sees
the same bundle id.
"""

from __future__ import annotations

import tomllib
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from i_am_the_director_now.inference import recipe
from i_am_the_director_now.models.formats import read_safetensors_header
from i_am_the_director_now.models.manifest import BUNDLE_SPECS, local_file, read_bundle_manifest
from i_am_the_director_now.models import layout
from i_am_the_director_now.models import picks as picks_module
from i_am_the_director_now.models.overrides import (
    DEFAULT,
    DIRECTOR_SLOT,
    LTX_SLOTS,
    TRAINED_SLOT,
    disabled_slots,
    FileIdentity,
    HashCache,
    SelectedBundle,
    compute_bundle_id,
    select_language,
    select_lora_slot,
    select_video,
    unknown_entries,
)
from i_am_the_director_now.settings import Settings
from i_am_the_director_now.models.lora import REFERENCE_ADAPTER, REFERENCE_SHEET, actor_lora
from i_am_the_director_now.models.weight_formats import kept_layers

TRANSFORMER_SLOT = "transformer"  # the override slot an Ingredients scene does without


class BundleUnavailableError(RuntimeError):
    pass


@dataclass(frozen=True)
class ResolvedBundle:
    name: str
    bundle_id: str
    revision: str
    files: dict[str, Path]  # repository path -> verified local file


def resolve_bundle(settings: Settings, name: str) -> ResolvedBundle:
    if name not in BUNDLE_SPECS:
        raise KeyError(name)
    entry = read_bundle_manifest(settings.bundle_manifest_file).get(name)
    if entry is None:
        raise BundleUnavailableError(
            f"Model bundle {name!r} is not installed and verified. Run: pwsh -NoProfile -File "
            f'"{settings.repo_root / "scripts" / "bootstrap.ps1"}" -Models'
        )
    spec = BUNDLE_SPECS[name]
    # Each file where the layout puts it (downloaded/video/ltx-2.5/<slot>/, downloaded/language/
    # gemma-4-E2B/), else where the manifest recorded it, else U5's folder (an old layout that keeps working).
    files = {f["path"]: local_file(settings.models_downloaded_dir, spec, f["path"], f) for f in entry["files"]}
    if tuple(files) != spec.files:
        raise BundleUnavailableError(f"Model bundle {name!r} in the manifest does not match the required files.")
    missing = [p for p, local in files.items() if not local.is_file()]
    if missing:
        raise BundleUnavailableError(f"Model bundle {name!r} is missing {', '.join(missing)}; rerun bootstrap -Models.")
    return ResolvedBundle(name, entry["bundle_id"], entry["revision"], files)


def hash_cache_file(settings: Settings) -> Path:
    return settings.cache_dir / "model-hashes.json"


def identity_inputs(settings: Settings, name: str) -> dict[str, str]:
    """Non-file identity inputs: LTX upstream commit, recipe id and quantization (GPU), llama.cpp build (director)."""
    try:
        lock = tomllib.loads(settings.components_lock_file.read_text(encoding="utf-8"))
        if name == "ltx":
            return {"ltx_upstream": lock["ltx"]["commit"], "recipe_id": recipe.RECIPE_ID,
                    "quantization": recipe.QUANTIZATION}  # fmt: skip
        return {"llama_cpp": lock["llama_cpp"]["binary_build_tag"]}
    except (OSError, KeyError, tomllib.TOMLDecodeError) as exc:
        raise BundleUnavailableError(f"cannot read the component pins for bundle identity: {exc}") from None


def _default_identities(settings: Settings, name: str, base: ResolvedBundle) -> dict[str, FileIdentity]:
    entry = read_bundle_manifest(settings.bundle_manifest_file)[name]
    identities = {}
    for record in entry["files"]:
        local = base.files[record["path"]]
        size = local.stat().st_size
        if size != record["bytes"]:
            raise BundleUnavailableError(
                f"{record['path']} is {size} bytes, the verified file was {record['bytes']}; rerun bootstrap -Models"
            )
        identities[record["path"]] = FileIdentity(
            record["path"], DEFAULT, f"downloaded/{name}/{record['path']}", local, size, record["sha256"]
        )
    return identities


def select_bundle(
    settings: Settings, name: str, *, use_overrides: bool = True, disabled: frozenset[str] | None = None,
    reference_adapter: bool = False, reference_sheet: bool = False, official_transformer: bool = False,
    picks: dict[str, str] | None = None, cast_loras: Iterable[str] = (),
) -> SelectedBundle:
    """The effective bundle ``name`` for this launch (defaults + validated overrides).

    ``disabled`` are the override slots to ignore; ``None`` reads ``IATDN_DISABLE_OVERRIDES``
    (:func:`~.overrides.disabled_slots`, which raises on an unknown value).

    ``reference_adapter``: fuse the LoRA slot's reference-adapter LoRA too (the identity-hold
    bundle). Without it the adapter is only recorded (``SelectedBundle.reference_adapter``): neither fused nor
    part of the bundle id, so with identity hold off the bundle is exactly the one without the adapter folder.
    The Owner's decision: identity LoRAs are loaded (``SelectedBundle.cast_loras``) but fused only
    when named in ``cast_loras`` (the identity LoRAs of a segment's cast actors, :func:`with_cast`); without it the
    bundle has none, and its id is exactly that of a selection without identity LoRAs. A plain video LoRA (W23,
    ``models.lora.plain_lora``: no role declared, not trained) is no identity LoRA: it is fused into every bundle.

    ``reference_sheet``: the same for the slot's reference-sheet IC-LoRA (the Ingredients
    identity-hold bundle); recorded as ``SelectedBundle.reference_sheet`` either way. At most one of the two
    identity-hold LoRAs is fused into a bundle.

    ``official_transformer``: the downloaded (official) transformer instead of a transformer override,
    every other slot as usual (the scene bundle of an Ingredients scene: :func:`select_ingredients_bundle`).

    ``picks``: the Owner's picks (picker key -> candidate name, :mod:`.picks`); ``None`` reads
    ``IATDN_MODEL_PICKS`` (how the GPU worker gets the app's). Each slot's chain: the pick, else the first usable
    candidate, else the default.
    """
    if reference_adapter and reference_sheet:
        raise ValueError("an identity-hold bundle fuses the reference adapter or the reference-sheet LoRA, not both")
    if disabled is None:
        disabled = disabled_slots()
    picks = picks_module.normalized(picks_module.from_env() if picks is None else picks)
    if official_transformer:
        if name != "ltx":
            raise ValueError("only the LTX bundle has a transformer")
        disabled = frozenset(disabled) | {TRANSFORMER_SLOT}
    base = resolve_bundle(settings, name)
    files = _default_identities(settings, name, base)
    reports: tuple = ()
    loras: tuple = ()
    chosen_model: str | None = None
    catalog: tuple = ()
    if use_overrides:
        hashes = HashCache(hash_cache_file(settings))
        defaults = {role: f.path for role, f in files.items()}
        models = layout.models_root(settings)
        if name == "ltx":  # the video model (models/containment.py), its parts overlaid
            choice = select_video(models, dict(files), hashes, disabled, picks)
        else:
            choice = select_language(models, dict(files), hashes, disabled, picks)
        adopted, reports, catalog = dict(choice.files), choice.reports, choice.catalog
        chosen_model = None if choice.model is None else choice.model.name
        for role, f in adopted.items():  # borrowed Gemma assets are part of the identity
            if f.assets_from is not None:
                adopted[role] = replace(f, assets_sha256=files[role].sha256)
        if name == "ltx":
            from i_am_the_director_now.imagegen.detect import foreign_to_ltx

            transformer = BUNDLE_SPECS[name].files[0]
            model = choice.model if choice.model is not None else next(
                (m for m in catalog if m.name == layout.SYSTEM_VIDEO_MODEL), None)  # fmt: skip
            loras, lora_reports = select_lora_slot(
                settings.models_overrides_dir, lambda: read_safetensors_header(defaults[transformer]), hashes, disabled,
                trained=None if TRAINED_SLOT in disabled else trained_sources(catalog, settings), picks=picks,
                foreign=foreign_to_ltx,
                folders=None if model is None else list(model.loras),
                family=(model.family if model is not None and model.family else layout.LTX_FAMILY),
            )
            reports = (*reports, *lora_reports)
        files.update(adopted)
        hashes.save()
    if name == "ltx" and kept_layers(files[BUNDLE_SPECS[name].files[0]].weight_format):
        # S14: an NVFP4 transformer applies its LoRAs at run time (inference/nvfp4.py): their identity says so.
        loras = tuple(replace(lora, fuse_rule=recipe.LORA_RUNTIME_RULE) for lora in loras)
    adapters = [lora for lora in loras if lora.kind == REFERENCE_ADAPTER]
    sheets = [lora for lora in loras if lora.kind == REFERENCE_SHEET]
    # The actors' LoRAs are fused per segment cast (with_cast); a plain video LoRA (W23: no role declared) is fused into
    # every bundle like the model's other video LoRAs.
    cast = tuple(lora for lora in loras if actor_lora(lora))
    loras = tuple(lora for lora in loras if not actor_lora(lora))
    if not reference_adapter:
        loras = tuple(lora for lora in loras if lora.kind != REFERENCE_ADAPTER)
    if not reference_sheet:
        loras = tuple(lora for lora in loras if lora.kind != REFERENCE_SHEET)
    label = BUNDLE_SPECS[name].label
    extra = identity_inputs(settings, name)
    identity = tuple(files[role] for role in BUNDLE_SPECS[name].files)
    selected = SelectedBundle(
        name=name,
        label=label,
        bundle_id=compute_bundle_id(label, base.revision, identity, extra, loras),
        base_bundle_id=base.bundle_id,
        revision=base.revision,
        files={f.role: f.path for f in identity},
        identity=identity,
        slots=reports,
        identity_extra=extra,
        loras=loras,
        reference_adapter=adapters[0] if adapters else None,
        reference_sheet=sheets[0] if sheets else None,
        picks=picks_module.subset(picks, used_pick_keys(name)),
        model=chosen_model,
        catalog=catalog,
        cast_loras=cast,
    )
    return with_cast(selected, cast_loras) if cast_loras else selected


def with_cast(bundle: SelectedBundle, lora_ids: Iterable[str]) -> SelectedBundle:
    """``bundle`` (selected without identity LoRAs) with the identity LoRAs ``lora_ids`` fused: the bundle a segment
    whose cast actors carry those LoRAs renders on (the Owner's decision: "a LoRA enters a scene only
    with its cast actor").

    Pure: the fused LoRAs are the bundle's own (its identity-hold LoRA, if any) followed by the chosen identity LoRAs in
    load order (``bundle.cast_loras``), and the id is computed from them as for any bundle, so the app (deriving every
    cast's bundle once per selection) and the GPU worker (``select_bundle(cast_loras=...)``) arrive at the same id.
    No id: ``bundle`` itself. An id the selection did not load raises :class:`BundleUnavailableError`.
    """
    wanted = set(lora_ids)
    if not wanted:
        return bundle
    if any(actor_lora(lora) for lora in bundle.loras):
        raise ValueError("with_cast starts from a bundle without identity LoRAs")
    loaded = {lora.id for lora in bundle.cast_loras}
    missing = sorted(wanted - loaded)
    if missing:
        raise BundleUnavailableError(f"identity LoRA(s) {', '.join(missing)} are not loaded by this selection")
    chosen = tuple(lora for lora in bundle.cast_loras if lora.id in wanted)
    fused = (*bundle.loras, *chosen)
    return replace(bundle, loras=fused, bundle_id=compute_bundle_id(bundle.label, bundle.revision, bundle.identity,
                                                                     bundle.identity_extra, fused))  # fmt: skip


def cast_key(lora_ids: Iterable[str]) -> tuple[str, ...]:
    """The canonical key of a cast's identity LoRAs (sorted ids)."""
    return tuple(sorted(set(lora_ids)))


def cast_subsets(bundle: SelectedBundle) -> list[tuple[str, ...]]:
    """Every non-empty set of the selection's identity LoRAs a segment's cast can carry (at most 2 load: 3 sets)."""
    ids = [lora.id for lora in bundle.cast_loras]
    out: list[tuple[str, ...]] = []
    for mask in range(1, 1 << len(ids)):
        out.append(cast_key(ids[i] for i in range(len(ids)) if mask >> i & 1))
    return out


def trained_sources(catalog: tuple, settings: Any) -> list[tuple[str, Path, str | None]]:
    """Every video model's trained LoRA folder with that model's family: the actors' LoRAs live under the
    model they were trained on (``Settings.trained_models_root``: the models root, or a test's state root); the
    selection offers them for a model of the same family."""
    root = getattr(settings, "trained_models_root", None) or layout.models_root(settings)
    return [(m.name, layout.trained_dir(Path(root), m.name), m.family) for m in catalog]


def used_pick_keys(name: str) -> Callable[[str], bool]:
    """The picker keys a bundle's selection reads."""
    if name == "director":
        return lambda key: key == DIRECTOR_SLOT
    ltx_switch = f"{picks_module.LORA_ON_PREFIX}{layout.LTX_BASE}:"
    ltx_strength = picks_module.strength_key(layout.LTX_BASE, "")  # W12: a strength set in the app
    return lambda key: key in LTX_SLOTS or key == picks_module.VIDEO_MODEL or key.startswith(
        (picks_module.LORA_KIND_PREFIX, ltx_switch, ltx_strength))  # fmt: skip


def select_ingredients_bundle(settings: Settings, *, disabled: frozenset[str] | None = None,
                              picks: dict[str, str] | None = None, cast_loras: Iterable[str] = ()) -> SelectedBundle:
    """The GPU bundle a scene that uses Ingredients renders on (Owner decision 2026-11-23).

    The official (downloaded) LTX transformer, because Ingredients works only there (X5: the remix transformer pastes
    the sheet's face panel in as an inset); every other slot exactly as :func:`select_bundle` adopts it (the text
    encoder override included); the reference-sheet IC-LoRA fused. The app and the worker both select it here.
    ``cast_loras``: the identity LoRAs of the segment's cast actors, fused too (:func:`with_cast`).
    """
    return select_bundle(settings, "ltx", disabled=disabled, reference_sheet=True, official_transformer=True,
                         picks=picks, cast_loras=cast_loras)  # fmt: skip


def launch_report(
    director: SelectedBundle, gpu: SelectedBundle, settings: Settings, *, director_fallback: str | None = None
) -> dict[str, Any]:
    """The model selection of one launch, JSON-ready (relative refs only; persisted and served)."""
    return {
        "overrides_read": ("at launch; a pick in Settings applies at the next scene (the director's at the next "
                           "launch); replacing a model file takes an app restart"),
        "director": {**director.to_json(), "fallback_reason": director_fallback},
        "gpu": gpu.to_json(),
        "unassigned": [r.to_json() for r in unknown_entries(settings.models_overrides_dir)],
    }
