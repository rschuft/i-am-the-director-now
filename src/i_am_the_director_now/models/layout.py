"""The model folder layout (image models rebuilt in L6; video and language models contained in L7; stdlib
only, no I/O).

The Owner's words of 2026-11-25 (L6): "If the system loads it, it doesn't go in the overrides directory. If I load it
outside of system configuration/download it goes in overrides, otherwise the two get into contention. ... Overrides
should act like an overlay/replacement when available." and "I'm just wondering if lora belong as subfolders of the
models, if I could still override those it would keep everything for a given model contained". L7 (same day): video
"should be handled the same way so we could offer more than one contained video model"; the director is a role, not a
model name.

``.local\\models\\`` holds two trees of the same shape, classified by **provenance**, not by kind:

=====================================================  ==============================================================
``downloaded\\``                                        the system tree: what the app's downloader (or its maintainers,
                                                       recorded in ``models.lock.json``) fetched
``overrides\\``                                         the overlay: everything the user loads by hand
``<tree>\\video\\<model>\\<part>\\``                     a video model's parts: ``transformer``, ``text_encoder``,
                                                       ``video_vae``, ``audio_vae``, ``spatial_upscaler`` (the LTX
                                                       loader's component slots), each a folder of files
``<tree>\\video\\<model>\\lora\\<name>\\``                that model's LoRAs
``overrides\\video\\<model>\\trained\\<actor-n>\\``        the actors' LoRAs the app trained on that model (its
                                                       ``retired\\`` and ``.staging\\`` inside)
``<tree>\\video\\<model>\\video-model.toml``              optional: ``base`` (the model it inherits missing parts from),
                                                       ``family``
``downloaded\\video\\<model>\\training\\``                the checkpoint the trainer starts from for that model
                                                       (``ltx-2.5``'s dev transformer, ``diffusion_models\\...``,
                                                       verified by ``models/training_assets.py``); training only:
                                                       never a render part, never a LoRA, not in a bundle's identity
``<tree>\\language\\<model>\\``                          a language model (the director): its GGUF and its vision
                                                       projector (mmproj), original file names, told apart by header
``<tree>\\image\\<model>\\`` (``lora\\<name>\\`` inside)  an image-edit model and its LoRAs (L6)
``overrides\\image\\<model>\\trained\\<actor-n>\\``        the actors' picture LoRAs the app trained on that image model
                                                       (W87); never a model part or a plain LoRA of the overlay
``downloaded\\image\\<model>\\training\\``                the base transformer the picture trainer starts from for that
                                                       image model (``flux2-klein-4b``: the klein base 4B); training
                                                       only, like the video model's
=====================================================  ==============================================================

The system video model is ``ltx-2.5`` (LTX-2.5 distilled), the system language model ``gemma-4-E2B``.

**Overlay.** ``overrides\\<kind>\\<model>\\`` overlays ``downloaded\\<kind>\\<model>\\`` part by part (a part folder, a
file of the same name, a ``lora\\<name>\\``); missing parts come from the system copy; an override folder without a
system counterpart must be complete (or name its ``base``). Override entries come first ("the first found").

**Old layouts keep working, flagged** "move to <new path>": ``downloaded\\ltx\\`` and ``downloaded\\director\\`` (the
lock's files where U5 put them), ``overrides\\{transformer, text_encoder, video_vae, audio_vae, spatial_upscaler,
director, lora}\\``, ``lora\\ltx-2.5\\``, and (L6) the top-level ``image\\``, ``lora\\<image base>\\``,
``overrides\\lora\\<image base>\\`` and a LoRA folder directly in ``image\\``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

DOWNLOADED, OVERRIDES, IMAGE, LORA = "downloaded", "overrides", "image", "lora"
VIDEO, LANGUAGE = "video", "language"  # the kinds a model folder lives under
TRAINED = "trained"  # overrides\{video,image}\<model>\trained\<actor-n>\
TRAINED_RETIRED, TRAINED_STAGING = "retired", ".staging"  # inside trained\: never LoRAs themselves
TRAINING = "training"  # downloaded\{video,image}\<model>\training\, the trainer's base checkpoint (not a part)
SYSTEM, OVERRIDE = "system", "override"  # an entry's source: the system tree or the overlay
LTX_FAMILY = "ltx"
LTX_BASE = "ltx-2.5"
SYSTEM_VIDEO_MODEL = LTX_BASE  # the system LTX model's folder name
SYSTEM_LANGUAGE_MODEL = "gemma-4-E2B"  # the system director model's folder name
TRAINING_BASE = LTX_BASE  # the video model the trainer trains for (LTX-2.5 dev, recipe.BASE_MODEL_LABEL)
PICTURE_TRAINING_BASE = "flux2-klein-4b"  # the image model the actors' picture LoRAs are trained for (W87)
# The LTX loader's component slots (models.overrides.LTX_SLOTS), as a video model's part folders.
VIDEO_PARTS = ("transformer", "text_encoder", "video_vae", "audio_vae", "spatial_upscaler")
VIDEO_MANIFEST = "video-model.toml"
LEGACY_DIRECTOR = "director"  # the old overrides\director\ and downloaded\director\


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


def kind_root(models: Path, source: str, kind: str) -> Path:
    """``<tree>\\<kind>\\`` (kind ``video``, ``language`` or ``image``)."""
    return tree_root(models, source) / kind


def model_dir(models: Path, source: str, kind: str, name: str) -> Path:
    """``<tree>\\<kind>\\<model>\\``."""
    return kind_root(models, source, kind) / name


def video_part_dir(models: Path, source: str, model: str, part: str) -> Path:
    return model_dir(models, source, VIDEO, model) / part


def video_lora_dir(models: Path, source: str, model: str) -> Path:
    return model_dir(models, source, VIDEO, model) / LORA


def trained_dir(models: Path, model: str = TRAINING_BASE) -> Path:
    """Where the actors' LoRAs trained on ``model`` live (Owner decision 2026-11-25): an override, since
    the user made them; never ``downloaded\\``."""
    return model_dir(models, OVERRIDE, VIDEO, model) / TRAINED


# Post-S13 W23: the trained LoRAs whose deletion was asked for but waits for their files to be let go (a render or a
# GPU worker still holds one), ``<trained>\.staging\pending-delete.json`` (``training/export.py`` writes it): hidden
# from every listing of the trained folder until they are gone.
PENDING_DELETES = "pending-delete.json"


def pending_deletes(trained: Path) -> frozenset[str]:
    """The names of the LoRA folders of ``trained`` whose deletion is pending (lower case; none when unreadable)."""
    import json

    try:
        data = json.loads((Path(trained) / TRAINED_STAGING / PENDING_DELETES).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return frozenset()
    entries = data.get("pending") if isinstance(data, dict) else None
    return frozenset(str(e).lower() for e in entries or () if isinstance(e, str) and "/" not in e and "\\" not in e)


def training_dir(models: Path, model: str = TRAINING_BASE) -> Path:
    """The training-only checkpoint folder of video model ``model`` (Owner decision 2026-11-25:
    ``.local\\models\\training-dev\\`` moved into the system model): ``downloaded\\video\\<model>\\training\\``. A system
    asset (pinned by the app, placed like the downloaded files), read only by the trainer; the model folder scan
    (``models/containment.py``) reads named part folders only, so it is never a render part or a LoRA."""
    return model_dir(models, SYSTEM, VIDEO, model) / TRAINING


def image_trained_dir(models: Path, model: str = PICTURE_TRAINING_BASE) -> Path:
    """Where the actors' picture LoRAs trained for image model ``model`` live: ``overrides\\image\\<model>\\trained\\``
    (an override, since the user made them, like :func:`trained_dir`). The image overlay scan never reads it
    (``imagegen/detect.py``)."""
    return model_dir(models, OVERRIDE, IMAGE, model) / TRAINED


def image_training_dir(models: Path, model: str = PICTURE_TRAINING_BASE) -> Path:
    """The training-only base transformer of image model ``model``: ``downloaded\\image\\<model>\\training\\`` (a
    system asset read only by the picture trainer; the installed model's index never names it, so it is no part)."""
    return model_dir(models, SYSTEM, IMAGE, model) / TRAINING


def lora_root(models: Path) -> Path:
    """The top-level ``lora\\`` (U5's LoRA place; an old layout since L6 for image bases, since L7 for LTX)."""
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


def place(source: str, *parts: str) -> str:
    """A folder of the layout as the page shows it, without a models root (what a user-facing text names
    as the place for something, derived from these constants, never typed by hand): ``place(OVERRIDE, VIDEO, LTX_BASE,
    LORA)`` is ``.local\\models\\overrides\\video\\ltx-2.5\\lora\\``."""
    return "\\".join((".local", "models", OVERRIDES if source == OVERRIDE else DOWNLOADED, *parts)) + "\\"


def lora_name(folder: str, base: str) -> str:
    """The LoRA's folder name in its base: the old name without the base prefix and a ``-lora`` suffix
    (``flux2-klein-4b-outpaint-lora`` -> ``outpaint``); the old name when nothing is left."""
    name = folder
    if name.lower().startswith(base.lower()) and len(name) > len(base) + 1 and name[len(base)] in "-_ .":
        name = name[len(base) + 1:]
    for suffix in ("-lora", "_lora", " lora", ".lora"):
        if name.lower().endswith(suffix) and len(name) > len(suffix):
            name = name[: -len(suffix)]
    return name or folder


def legacy_lora_destination(models: Path, base: str, folder: str, source: str = OVERRIDE) -> str:
    """Where a LoRA folder of an old layout belongs (shown, never moved by the app): an LTX LoRA in its video model's
    ``lora\\`` (``source``: the system tree for one the app fetched), an image base's in its model."""
    if base != LTX_BASE:
        return image_lora_destination(models, base, folder)
    return shown(video_lora_dir(models, source, base) / lora_name(folder, base), models)


def video_part_destination(models: Path, part: str, source: str = OVERRIDE, model: str = SYSTEM_VIDEO_MODEL) -> str:
    """Where an old LTX slot folder's files belong: ``<tree>\\video\\ltx-2.5\\<part>\\``."""
    return shown(video_part_dir(models, source, model, part), models)


def language_destination(models: Path, model: str = SYSTEM_LANGUAGE_MODEL, source: str = OVERRIDE) -> str:
    """Where an old director folder's files belong: ``<tree>\\language\\<model>\\``."""
    return shown(model_dir(models, source, LANGUAGE, model), models)


def image_lora_dir(models: Path, model: str, name: str, source: str = OVERRIDE) -> Path:
    """An image model's LoRA folder: ``<tree>\\image\\<model>\\lora\\<name>``."""
    return image_root(tree_root(models, source)) / model / LORA / name


def image_lora_destination(models: Path, model: str, folder: str, source: str = OVERRIDE) -> str:
    """Where an image LoRA folder of an old layout belongs: inside its model (shown, never moved by the app)."""
    return shown(image_lora_dir(models, model, lora_name(folder, model), source), models)


def image_destination(models: Path, folder: str) -> str:
    """Where an image model of the old top-level ``image\\`` belongs: ``overrides\\image\\<folder>``."""
    return shown(image_root(overrides_root(models)) / folder, models)


