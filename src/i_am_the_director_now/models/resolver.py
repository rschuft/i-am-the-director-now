"""Resolve the model bundles the runtime uses.

:func:`resolve_bundle` returns a verified DOWNLOADED bundle (``.local/models/bundles.json``,
written by ``python -m i_am_the_director_now.models fetch``); the application never downloads at
startup. :func:`select_bundle` (S11) returns the EFFECTIVE bundle for a launch: the downloaded
defaults plus every file-drop override in ``.local/models/overrides/<slot>/`` that passes its
checks (:mod:`.overrides`), with its immutable identity and bundle id. The transformer override is
opt-in (Owner decision 2026-11-23): without ``IATDN_USE_TRANSFORMER_OVERRIDE=1`` every LTX bundle
renders on the official (downloaded) transformer. Overrides are read only
here, once per launch; the GPU worker re-resolves at its own start only to prove it still sees
the same bundle id.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from i_am_the_director_now.inference import recipe
from i_am_the_director_now.models.formats import read_safetensors_header
from i_am_the_director_now.models.manifest import BUNDLE_SPECS, read_bundle_manifest
from i_am_the_director_now.models.overrides import (
    DEFAULT,
    NOT_OPTED_IN_REASON,
    OFFICIAL_REASON,
    disabled_slots,
    FileIdentity,
    HashCache,
    SelectedBundle,
    compute_bundle_id,
    select_director_override,
    select_lora_slot,
    select_ltx_overrides,
    transformer_override_opted_in,
    unknown_entries,
)
from i_am_the_director_now.settings import Settings
from i_am_the_director_now.models.lora import REFERENCE_ADAPTER, REFERENCE_SHEET

TRANSFORMER_SLOT = "transformer"  # the override slot an Ingredients scene does without (post-S13 I8)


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
    files = {f["path"]: Path(f["local_path"]) for f in entry["files"]}
    if tuple(files) != BUNDLE_SPECS[name].files:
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
    transformer_override: bool | None = None,
) -> SelectedBundle:
    """The effective bundle ``name`` for this launch (defaults + validated overrides).

    ``disabled`` are the override slots to ignore; ``None`` reads ``IATDN_DISABLE_OVERRIDES``
    (:func:`~.overrides.disabled_slots`, which raises on an unknown value).

    ``reference_adapter`` (post-S13 I5b): fuse the LoRA slot's reference-adapter LoRA too (the identity-hold
    bundle). Without it the adapter is only recorded (``SelectedBundle.reference_adapter``): neither fused nor
    part of the bundle id, so with identity hold off the bundle is exactly the one without the adapter folder.
    Identity LoRAs are fused either way (I3).

    ``reference_sheet`` (post-S13 I7): the same for the slot's reference-sheet IC-LoRA (the Ingredients
    identity-hold bundle); recorded as ``SelectedBundle.reference_sheet`` either way. At most one of the two
    identity-hold LoRAs is fused into a bundle.

    ``official_transformer`` (post-S13 I8): the downloaded (official) transformer instead of a transformer override,
    every other slot as usual (the scene bundle of an Ingredients scene: :func:`select_ingredients_bundle`).

    ``transformer_override`` (Owner decision 2026-11-23): whether the ``transformer`` slot's override may be adopted at
    all; ``None`` reads ``IATDN_USE_TRANSFORMER_OVERRIDE`` (:func:`~.overrides.transformer_override_opted_in`, off
    by default). Off, the slot is reported ``disabled`` (``NOT_OPTED_IN_REASON``), never opened or hashed, and the
    bundle renders on the official transformer: then the default bundle and an Ingredients bundle differ only in the
    fused reference-sheet LoRA.
    """
    if reference_adapter and reference_sheet:
        raise ValueError("an identity-hold bundle fuses the reference adapter or the reference-sheet LoRA, not both")
    if disabled is None:
        disabled = disabled_slots()
    disabled = frozenset(disabled)
    reasons: dict[str, str] = {}
    if official_transformer:
        if name != "ltx":
            raise ValueError("only the LTX bundle has a transformer")
        if TRANSFORMER_SLOT not in disabled:
            reasons[TRANSFORMER_SLOT] = OFFICIAL_REASON
        disabled = disabled | {TRANSFORMER_SLOT}
    if name == "ltx" and TRANSFORMER_SLOT not in disabled:
        if transformer_override is None:
            transformer_override = transformer_override_opted_in()
        if not transformer_override:
            reasons[TRANSFORMER_SLOT] = NOT_OPTED_IN_REASON
            disabled = disabled | {TRANSFORMER_SLOT}
    base = resolve_bundle(settings, name)
    files = _default_identities(settings, name, base)
    reports: tuple = ()
    loras: tuple = ()
    if use_overrides:
        hashes = HashCache(hash_cache_file(settings))
        defaults = {role: f.path for role, f in files.items()}
        if name == "ltx":
            adopted, reports = select_ltx_overrides(settings.models_overrides_dir, defaults, hashes, disabled, reasons)
        else:
            adopted, reports = select_director_override(settings.models_overrides_dir, defaults, hashes, disabled)
        if name == "ltx":
            transformer = BUNDLE_SPECS[name].files[0]
            loras, lora_reports = select_lora_slot(
                settings.models_overrides_dir, lambda: read_safetensors_header(defaults[transformer]), hashes, disabled,
                trained=getattr(settings, "trained_lora_dir", None),
            )
            reports = (*reports, *lora_reports)
        files.update(adopted)
        hashes.save()
    adapters = [lora for lora in loras if lora.kind == REFERENCE_ADAPTER]
    sheets = [lora for lora in loras if lora.kind == REFERENCE_SHEET]
    if not reference_adapter:
        loras = tuple(lora for lora in loras if lora.kind != REFERENCE_ADAPTER)
    if not reference_sheet:
        loras = tuple(lora for lora in loras if lora.kind != REFERENCE_SHEET)
    label = BUNDLE_SPECS[name].label
    extra = identity_inputs(settings, name)
    identity = tuple(files[role] for role in BUNDLE_SPECS[name].files)
    return SelectedBundle(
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
    )


def select_ingredients_bundle(settings: Settings, *, disabled: frozenset[str] | None = None) -> SelectedBundle:
    """The GPU bundle a scene that uses Ingredients renders on (post-S13 I8, Owner decision 2026-11-23).

    The official (downloaded) LTX transformer, because Ingredients works only there (X5: the remix transformer pastes
    the sheet's face panel in as an inset); every other slot exactly as :func:`select_bundle` adopts it (the text
    encoder override included); the reference-sheet IC-LoRA fused. The app and the worker both select it here. Since
    the official transformer is every scene's default (Owner decision 2026-11-23), this is the default bundle plus the
    fused reference-sheet LoRA, unless the launch opted into the transformer override.
    """
    return select_bundle(settings, "ltx", disabled=disabled, reference_sheet=True, official_transformer=True)


def launch_report(
    director: SelectedBundle, gpu: SelectedBundle, settings: Settings, *, director_fallback: str | None = None
) -> dict[str, Any]:
    """The model selection of one launch, JSON-ready (relative refs only; persisted and served)."""
    return {
        "overrides_read": "at launch only; replacing a model takes an app restart",
        "director": {**director.to_json(), "fallback_reason": director_fallback},
        "gpu": gpu.to_json(),
        "unassigned": [r.to_json() for r in unknown_entries(settings.models_overrides_dir)],
    }
