"""The model folder layout (post-S13 U5; stdlib only, no I/O but small folder reads).

The Owner's requests of 2026-11-24: "the image editing models have lora folders present... that may need a
reorganization where lora might need lora\\model_name\\lora_name to support the specificity of lora. it's also the
case that the image models and their lora appear to be installed in the override folder", and "Go ahead and move
existing files if they belong in the non-override directories, and fix layout issues."

``.local\\models\\``:

======================  ===============================================================================================
``downloaded\\``         what the app fetched (the LTX bundle, the director, the duration head, BiRefNet, YuNet, ...)
``overrides\\``          only replacements for the app's own parts: ``transformer\\``, ``text_encoder\\``,
                        ``video_vae\\``, ``audio_vae\\``, ``spatial_upscaler\\``, ``director\\`` (:mod:`.overrides`)
``image\\``              image-edit models, one folder each: ``image\\<model>\\`` (``imagegen/detect.py``)
``lora\\``               LoRAs grouped by the base model they are for: ``lora\\<base>\\<lora name>\\``; the base
                        folder names are the stable ids of :data:`BASES` (``ltx-2.5``, ``qwen-image-edit-2511``,
                        ``flux2-klein-4b``)
======================  ===============================================================================================

**The folder names the base.** A LoRA's family is still detected from its header and checked against its base folder;
a mismatch is not used and the reason is shown.

**The old layout keeps working.** Image models and their LoRAs in ``overrides\\image\\`` and LTX LoRAs in
``overrides\\lora\\`` are used as before, each flagged "move to <new path>" (:func:`legacy_lora_destination`,
:func:`image_destination`). The actors' trained LoRAs stay in the app's own ``training\\loras\\`` (state, not a model
folder).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

OVERRIDES, IMAGE, LORA = "overrides", "image", "lora"
LTX_FAMILY = "ltx"
LTX_BASE = "ltx-2.5"


@dataclass(frozen=True)
class Base:
    """A base-model folder of ``lora\\``: its stable id, the family the app detects for it, a label."""

    id: str
    family: str  # LTX_FAMILY or an imagegen.detect family id
    label: str


BASES: dict[str, Base] = {
    b.id: b
    for b in (
        Base(LTX_BASE, LTX_FAMILY, "LTX-2.5"),
        Base("qwen-image-edit-2511", "qwen-image-edit", "Qwen-Image-Edit 2511"),
        Base("flux2-klein-4b", "flux2-klein", "FLUX.2 [klein] 4B"),
    )
}
IMAGE_BASES = tuple(b for b in BASES if BASES[b].family != LTX_FAMILY)


def base_for_family(family: str | None) -> str | None:
    """The base folder of a detected family (the first base of that family), or None."""
    return next((b.id for b in BASES.values() if b.family == family), None)


def models_root(settings: Any) -> Path:
    """``.local\\models`` (the parent of the overrides folder, so test rigs that only name that folder work)."""
    return Path(settings.models_overrides_dir).parent


def image_root(models: Path) -> Path:
    return Path(models) / IMAGE


def lora_root(models: Path) -> Path:
    return Path(models) / LORA


def lora_base_dir(models: Path, base: str) -> Path:
    return Path(models) / LORA / base


def legacy_image_root(overrides: Path) -> Path:
    """The old ``overrides\\image\\`` (``overrides``: the overrides folder, ``Settings.models_overrides_dir``)."""
    return Path(overrides) / IMAGE


def legacy_lora_root(overrides: Path) -> Path:
    """The old ``overrides\\lora\\``."""
    return Path(overrides) / LORA


def shown(path: Path | str, models: Path) -> str:
    """``path`` as the page shows it: relative to the clone (``.local\\models\\...``), backslashes."""
    try:
        rel = Path(path).relative_to(Path(models))
    except ValueError:
        return str(path)
    return "\\".join((".local", "models", *rel.parts))


def shown_ref(ref: str) -> str:
    """A bundle identity ref (``overrides/transformer/x``, ``downloaded/ltx/...``) as a clone-relative path."""
    return "\\".join((".local", "models", *PurePosixPath(ref).parts))


def lora_name(folder: str, base: str) -> str:
    """The LoRA's folder name in its base folder: the old name without the base prefix and a ``-lora`` suffix
    (``qwen-image-edit-2511-lightning-lora`` -> ``lightning``); the old name when nothing is left."""
    name = folder
    if name.lower().startswith(base.lower()) and len(name) > len(base) + 1 and name[len(base)] in "-_ .":
        name = name[len(base) + 1:]
    for suffix in ("-lora", "_lora", " lora", ".lora"):
        if name.lower().endswith(suffix) and len(name) > len(suffix):
            name = name[: -len(suffix)]
    return name or folder


def legacy_lora_destination(models: Path, base: str, folder: str) -> str:
    """Where a LoRA folder of the old layout belongs (shown, never moved by the app)."""
    return shown(lora_base_dir(models, base) / lora_name(folder, base), models)


def image_destination(models: Path, folder: str) -> str:
    """Where an image model of the old layout belongs."""
    return shown(image_root(models) / folder, models)


def move_note(destination: str) -> str:
    return f"move to {destination}"
