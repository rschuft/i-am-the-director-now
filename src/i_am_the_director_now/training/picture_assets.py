"""What an actor's picture LoRA training needs on disk (W87; no torch): the pinned FLUX.2 [klein] base 4B transformer, the
pinned trainer script and the installed image model.

* **The base transformer** (``models.lock.json`` ``flux2-klein-4b-base-transformer``, ``manifest.FLUX2_KLEIN_BASE_TRANSFORMER``:
  ``transformer\\config.json`` and ``transformer\\diffusion_pytorch_model.safetensors``, 7.75 GB) in
  ``.local\\models\\downloaded\\image\\flux2-klein-4b\\training\\`` (:attr:`Settings.picture_training_models_dir`).
  :func:`verified_base` hashes every file against the lock **before each training** (the 7.75 GB file takes seconds);
  each result is remembered beside the dev transformer's (``models/training_assets.py``'s record, keyed by path, size
  and modification time), so that a file which did not match is asked for again (:func:`base_status`). The doctor
  reports it from sizes and that record, never hashing it (``models.picture-training``).
* **The trainer script** (``components.lock.toml`` ``[picture_trainer]``, ``picture_recipe.script_pin``) in
  ``.local\\tools\\picture-trainer\\<commit>\\`` (:func:`script_file`); 87 KB, hashed whenever it is looked at (the
  picture driver checks it again before it runs it).
* **The installed image model** (``downloaded\\image\\flux2-klein-4b``): its text encoder, VAE, tokenizer and scheduler
  are the training's (``picture_recipe``); its files' sizes are the download's check (``models.downloads``).

Every refusal here is plain words (:class:`~..models.training_assets.TrainingAssetUnavailable`): what is missing and
that training again asks to download it.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from i_am_the_director_now.models import layout
from i_am_the_director_now.models.training_assets import TrainingAssetUnavailable, remember, remembered, sha256_file
from i_am_the_director_now.training import picture_recipe

BASE_LABEL = "the FLUX.2 [klein] base 4B transformer"
AGAIN = "train it again: the app asks to download it"  # user-facing


@dataclass(frozen=True)
class PictureAssets:
    """The verified files a picture LoRA training reads."""

    model: Path  # the installed image model's folder (downloaded\image\flux2-klein-4b)
    base_transformer: Path  # the base transformer's folder (downloaded\image\flux2-klein-4b\training\transformer)
    script: Path  # the pinned trainer script


def _locked_base(settings: Any) -> Any:
    from i_am_the_director_now.models.manifest import FLUX2_KLEIN_BASE_TRANSFORMER, ModelLock

    locked = ModelLock.load(Path(settings.models_lock_file)).bundles.get(FLUX2_KLEIN_BASE_TRANSFORMER.name)
    if locked is None:
        raise TrainingAssetUnavailable(f"{BASE_LABEL} has no pin in models.lock.json; restore it from Git")
    return locked


def base_dir(settings: Any) -> Path:
    """The base transformer's folder (its config and weights)."""
    return Path(settings.picture_training_models_dir) / "transformer"


def base_files(settings: Any) -> list[tuple[Any, Path]]:
    """Each pinned file of the base (``LockedFile``) with its place on this PC."""
    locked = _locked_base(settings)
    root = Path(settings.picture_training_models_dir)
    return [(item, root.joinpath(*item.path.split("/"))) for item in locked.files]


def base_status(settings: Any) -> dict[str, Any]:
    """The base's state without hashing: ``missing``, ``wrong-size``, ``mismatch`` (a file's remembered hash is not its
    pin), ``verified`` (every file's remembered hash is) or ``unverified``; ``bytes``: what a download fetches."""
    try:
        files = base_files(settings)
    except (TrainingAssetUnavailable, OSError, ValueError):
        return {"state": "missing", "path": str(base_dir(settings)), "bytes": None}
    states = []
    for item, path in files:
        try:
            st = os.stat(path)
        except OSError:
            states.append("missing")
            continue
        if st.st_size != item.bytes:
            states.append("wrong-size")
            continue
        known = remembered(settings, path, st)
        states.append("unverified" if known is None else "verified" if known == item.sha256 else "mismatch")
    for state in ("missing", "wrong-size", "mismatch", "unverified"):
        if state in states:
            return {"state": state, "path": str(base_dir(settings)), "bytes": sum(i.bytes for i, _ in files)}
    return {"state": "verified", "path": str(base_dir(settings)), "bytes": sum(i.bytes for i, _ in files)}


def base_needed(settings: Any) -> bool:
    """Whether a training must download the base first (missing, incomplete, or known not to match its pin)."""
    return base_status(settings)["state"] in ("missing", "wrong-size", "mismatch")


def verified_base(settings: Any, *, hasher: Callable[[Path], str] = sha256_file) -> Path:
    """The base transformer's folder once every file's size and SHA-256 match the lock, hashed now (each training);
    else :class:`TrainingAssetUnavailable`. Each hash is remembered (:func:`base_status`)."""
    for item, path in base_files(settings):
        try:
            st = os.stat(path)
        except OSError:
            raise TrainingAssetUnavailable(f"training the picture LoRA needs {BASE_LABEL}, which is not downloaded: "
                                           f"{AGAIN} (about 7.8 GB)") from None  # fmt: skip
        if st.st_size != item.bytes:
            raise TrainingAssetUnavailable(f"{BASE_LABEL} that the picture LoRA trains on is not complete: {AGAIN} "
                                           "again")  # fmt: skip
        found = hasher(path)
        remember(settings, path, st, found)
        if found != item.sha256:
            raise TrainingAssetUnavailable(f"{BASE_LABEL} that the picture LoRA trains on does not match the file the "
                                           f"app expects: {AGAIN} again")  # fmt: skip
    return base_dir(settings)


def script_file(settings: Any) -> Path:
    """Where the pinned trainer script is kept in this checkout (``.local\\tools\\picture-trainer\\<commit>\\``)."""
    pin = picture_recipe.script_pin(Path(settings.components_lock_file))
    return Path(settings.tools_dir) / "picture-trainer" / pin.commit / pin.file_name


def script_status(settings: Any) -> str:
    """``missing``, ``mismatch`` or ``verified`` (the script is hashed: 87 KB); ``missing`` without its pin."""
    try:
        pin = picture_recipe.script_pin(Path(settings.components_lock_file))
    except (OSError, KeyError, ValueError):
        return "missing"
    path = script_file(settings)
    try:
        if path.stat().st_size != pin.bytes:
            return "mismatch"
    except OSError:
        return "missing"
    return "verified" if sha256_file(path) == pin.sha256 else "mismatch"


def script_needed(settings: Any) -> bool:
    return script_status(settings) != "verified"


def model_dir(settings: Any) -> Path:
    """The installed (downloaded) image model the picture LoRA is trained for and rendered with."""
    return layout.model_dir(Path(settings.models_downloaded_dir).parent, layout.SYSTEM, layout.IMAGE,
                            layout.PICTURE_TRAINING_BASE)  # fmt: skip


def verified(settings: Any, *, hasher: Callable[[Path], str] = sha256_file) -> PictureAssets:
    """Everything a picture training reads, checked now (raises :class:`TrainingAssetUnavailable`)."""
    from i_am_the_director_now.models.downloads import bundle_missing
    from i_am_the_director_now.models.manifest import FLUX2_KLEIN

    if bundle_missing(settings, FLUX2_KLEIN):
        raise TrainingAssetUnavailable(f"training the picture LoRA needs the FLUX.2 [klein] 4B image model, which is "
                                       f"not downloaded: {AGAIN}")  # fmt: skip
    if script_needed(settings):
        raise TrainingAssetUnavailable(f"the picture LoRA's trainer is not downloaded or not the pinned one: {AGAIN}")
    base = verified_base(settings, hasher=hasher)
    return PictureAssets(model_dir(settings), base, script_file(settings))
