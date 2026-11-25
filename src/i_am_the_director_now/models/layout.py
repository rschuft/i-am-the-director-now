"""The model folder layout (post-S13 U5; image models rebuilt in L6; stdlib only, no I/O but small folder reads).

The Owner's words of 2026-11-25 (L6): "If the system loads it, it doesn't go in the overrides directory. If I load it
outside of system configuration/download it goes in overrides, otherwise the two get into contention. ... Overrides
should act like an overlay/replacement when available." and "I'm just wondering if lora belong as subfolders of the
models, if I could still override those it would keep everything for a given model contained".

``.local\\models\\`` holds two trees of the same shape, classified by **provenance**, not by kind:

==========================================  =========================================================================
``downloaded\\``                             the system tree: only what the app's own downloader fetched (the LTX
                                            bundle, the director, the duration head, BiRefNet, YuNet; an image-edit
                                            model at ``downloaded\\image\\<model>\\`` when the app ever fetches one)
``overrides\\``                              the overlay: everything the Owner loads by hand
``overrides\\transformer\\`` ... ``director\\``  replacements of the video model's and the director's parts
                                            (:mod:`.overrides`)
``<tree>\\image\\<model>\\``                  an image-edit model (a diffusers folder or one transformer file)
``<tree>\\image\\<model>\\lora\\<name>\\``     that model's LoRAs, inside the model they are for
``lora\\ltx-2.5\\<name>\\``                   the video model's (LTX-2.5) LoRAs, as U5 placed them (the old
                                            ``overrides\\lora\\<name>\\`` is still read, flagged); a later slice (L7)
                                            contains the video model's parts and LoRAs the same way
==========================================  =========================================================================

**Overlay (image models).** ``overrides\\image\\<model>\\`` overlays ``downloaded\\image\\<model>\\`` part by part
(``imagegen/detect.py``): each diffusers component folder (``transformer``, ``text_encoder``, ``vae``, ...),
``model_index.json`` and each ``lora\\<name>\\`` replaces the system one of the same name; missing parts come from the
system copy. An override folder holding only some parts (or only ``lora\\``) merges with a system model of its name;
with none it must be complete. Override entries come first, so "the first found" prefers an override.

**The model folder names the base.** A LoRA's family is still detected from its header and checked against its
model (an LTX LoRA against ``lora\\ltx-2.5\\``); a mismatch is not used and the reason is shown.

**Old layouts keep working, flagged** "move to <new path>" (:func:`image_lora_destination`,
:func:`image_destination`, :func:`legacy_lora_destination`): the U5 top-level ``image\\<model>\\`` and
``lora\\<image base>\\<name>\\``, ``overrides\\lora\\<image base>\\<name>\\``, a LoRA folder directly in an ``image\\``
folder, and the LTX LoRAs in ``overrides\\lora\\<name>\\``. The actors' trained LoRAs stay in the app's own
``training\\loras\\`` (state, not a model folder).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

DOWNLOADED, OVERRIDES, IMAGE, LORA = "downloaded", "overrides", "image", "lora"
SYSTEM, OVERRIDE = "system", "override"  # an entry's source: the system tree or the overlay (post-S13 L6)
LTX_FAMILY = "ltx"
LTX_BASE = "ltx-2.5"


@dataclass(frozen=True)
class Base:
    """A base model a LoRA is for: its stable id (an image model's folder name, or ``ltx-2.5``), the family the app
    detects for it, a label."""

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
    """The base id of a detected family (the first base of that family), or None."""
    return next((b.id for b in BASES.values() if b.family == family), None)


def models_root(settings: Any) -> Path:
    """``.local\\models`` (the parent of the overrides folder, so test rigs that only name that folder work)."""
    return Path(settings.models_overrides_dir).parent


def overrides_root(models: Path) -> Path:
    return Path(models) / OVERRIDES


def system_root(models: Path) -> Path:
    return Path(models) / DOWNLOADED


def tree_root(models: Path, source: str) -> Path:
    return overrides_root(models) if source == OVERRIDE else system_root(models)


def image_root(tree: Path) -> Path:
    """A tree's image-model folder (``tree``: ``overrides\\`` or ``downloaded\\``)."""
    return Path(tree) / IMAGE


def lora_root(models: Path) -> Path:
    """The top-level ``lora\\`` (the LTX LoRAs' ``lora\\ltx-2.5\\``; U5's image LoRA folders, now an old layout)."""
    return Path(models) / LORA


def lora_base_dir(models: Path, base: str) -> Path:
    return Path(models) / LORA / base


def legacy_image_root(models: Path) -> Path:
    """The U5 top-level ``image\\`` (old layout since L6)."""
    return Path(models) / IMAGE


def legacy_overrides_lora_root(models: Path) -> Path:
    """``overrides\\lora\\``: the old place of the LTX LoRAs, and (old layout) of an image base's LoRA folders."""
    return overrides_root(models) / LORA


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
    """The LoRA's folder name in its base: the old name without the base prefix and a ``-lora`` suffix
    (``qwen-image-edit-2511-lightning-lora`` -> ``lightning``); the old name when nothing is left."""
    name = folder
    if name.lower().startswith(base.lower()) and len(name) > len(base) + 1 and name[len(base)] in "-_ .":
        name = name[len(base) + 1:]
    for suffix in ("-lora", "_lora", " lora", ".lora"):
        if name.lower().endswith(suffix) and len(name) > len(suffix):
            name = name[: -len(suffix)]
    return name or folder


def legacy_lora_destination(models: Path, base: str, folder: str) -> str:
    """Where an LTX LoRA folder of the old ``overrides\\lora\\`` belongs (shown, never moved by the app); an image
    base's LoRA goes into its model (:func:`image_lora_destination`)."""
    if base != LTX_BASE:
        return image_lora_destination(models, base, folder)
    return shown(lora_base_dir(models, base) / lora_name(folder, base), models)


def image_lora_dir(models: Path, model: str, name: str, source: str = OVERRIDE) -> Path:
    """An image model's LoRA folder: ``<tree>\\image\\<model>\\lora\\<name>`` (post-S13 L6)."""
    return image_root(tree_root(models, source)) / model / LORA / name


def image_lora_destination(models: Path, model: str, folder: str, source: str = OVERRIDE) -> str:
    """Where an image LoRA folder of an old layout belongs: inside its model (shown, never moved by the app)."""
    return shown(image_lora_dir(models, model, lora_name(folder, model), source), models)


def image_destination(models: Path, folder: str) -> str:
    """Where an image model of the old top-level ``image\\`` belongs: ``overrides\\image\\<folder>``."""
    return shown(image_root(overrides_root(models)) / folder, models)


def move_note(destination: str) -> str:
    return f"move to {destination}"
