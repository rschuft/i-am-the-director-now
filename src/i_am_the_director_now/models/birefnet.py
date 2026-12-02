"""BiRefNet, the person segmentation of the LoRA training's background step: pinned, optional.

* **Model.** ``model.safetensors`` of ZhengPeng7/BiRefNet at revision ``e2bf8e4`` (:data:`~.manifest.BIREFNET`, the
  published "General" model: Swin-L backbone, 1024x1024 input, FP16 weights), 444,473,596 bytes, SHA-256 from the Hub's
  LFS record (``models.lock.json`` ``birefnet``, verified against the bytes). MIT licence. Ungated.
* **Code.** The repository's own model code (``trust_remote_code``) is never executed: a reviewed copy of its
  inference path is vendored as :mod:`i_am_the_director_now.vendored.birefnet` (no network, no file access, no
  ``eval``). :func:`load_model` builds it empty and assigns every tensor from the file (``safetensors``, a strict
  load: every tensor of the model must come from the file and the file must hold nothing else).
* **Location.** ``.local\\models\\downloaded\\birefnet\\`` (``python -m i_am_the_director_now.models fetch``,
  ``bootstrap.ps1 -Models``; after an update that changes its pin the app asks for it again when it is needed).
  Never an override slot.
* **Optional.** Without it (or with a file that does not match its pin) a training keeps the photos' backgrounds and
  records why (:func:`find_model`); the doctor reports it as a WARN (``models.birefnet``).
"""

from __future__ import annotations

import hashlib
import logging
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from i_am_the_director_now.models.manifest import BIREFNET, ModelLock, ModelLockError

BUNDLE = BIREFNET.name  # the fetch CLI's --bundle name and the folder under .local/models/downloaded/
MODEL_FILE = BIREFNET.files[0]
INPUT_SIZE = (1024, 1024)  # the General model's training resolution (width, height)
MEAN = (0.485, 0.456, 0.406)  # ImageNet normalization, as upstream's preprocessing
STD = (0.229, 0.224, 0.225)
# What a page-facing reason says (W16: the app downloads it, after asking, when an operation needs it; the doctor keeps
# the fetch command as a fallback).
FETCH_HINT = "the app asks to download it when something needs it"


@dataclass(frozen=True)
class ModelState:
    """BiRefNet as the app finds it: ``path`` when it verifies, else ``None`` and ``reason`` (user-facing)."""

    path: Path | None
    reason: str | None
    sha256: str | None = None
    bytes: int | None = None

    @property
    def id(self) -> str | None:
        """``birefnet@<sha256[:12]>`` of a verified model (recorded with each training job)."""
        return None if self.path is None or self.sha256 is None else f"birefnet@{self.sha256[:12]}"


def model_path(settings: Any) -> Path:
    return Path(settings.models_downloaded_dir) / BUNDLE / Path(*MODEL_FILE.split("/"))


def pinned(settings: Any) -> tuple[int, str] | None:
    """(bytes, sha256) of the model as ``models.lock.json`` pins it, or ``None`` when the lock has no entry."""
    try:
        lock = ModelLock.load(Path(settings.models_lock_file))
    except (OSError, ValueError, ModelLockError):
        return None
    bundle = lock.bundles.get(BUNDLE)
    if bundle is None or bundle.revision != BIREFNET.revision:
        return None
    entry = next((f for f in bundle.files if f.path == MODEL_FILE), None)
    return None if entry is None else (entry.bytes, entry.sha256)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


_verified: dict[tuple[str, int, int], str] = {}
_lock = threading.Lock()


def find_model(settings: Any) -> ModelState:
    """The verified BiRefNet weights, or why there are none (hashed once per process for an unchanged file)."""
    pin = pinned(settings)
    if pin is None:
        return ModelState(None, "models.lock.json pins no background-removal model")
    size, sha = pin
    path = model_path(settings)
    try:
        st = os.stat(path)
    except OSError:
        return ModelState(None, f"the background-removal model (BiRefNet) is not installed; {FETCH_HINT}")
    if st.st_size != size:
        return ModelState(None, f"the background-removal model is {st.st_size} bytes, not {size}; {FETCH_HINT}")
    key = (os.path.normcase(str(path)), st.st_size, st.st_mtime_ns)
    with _lock:
        known = _verified.get(key)
    if known is None:
        try:
            known = _sha256(path)
        except OSError as exc:
            logging.getLogger(__name__).warning("background-removal model: %s: %s", type(exc).__name__, exc)
            return ModelState(None, "the background-removal model could not be read")
        with _lock:
            _verified[key] = known
    if known != sha:
        return ModelState(None, f"the background-removal model does not match its pinned SHA-256 {sha[:12]}; {FETCH_HINT}")
    return ModelState(path, None, sha, size)


def load_model(path: Path, device: Any = "cpu", dtype: Any = None) -> Any:
    """The vendored BiRefNet with every tensor from ``path`` (strict), in eval mode on ``device`` / ``dtype``.

    Built on the meta device (no initialization, no memory) and filled by assignment, so each tensor is exactly the
    file's; a missing or unexpected tensor raises ``ValueError``. Needs torch, torchvision and einops (the app's)."""
    import torch
    from safetensors.torch import load_file

    from i_am_the_director_now.vendored.birefnet import BiRefNet

    state = load_file(str(path), device="cpu")
    with torch.device("meta"):
        model = BiRefNet()
    expected = set(model.state_dict())
    missing, extra = sorted(expected - set(state)), sorted(set(state) - expected)
    if missing or extra:
        raise ValueError(f"{Path(path).name} does not match BiRefNet: missing {missing[:5]}, unexpected {extra[:5]}")
    model.load_state_dict(state, strict=True, assign=True)
    leftovers = [n for n, v in (*model.named_parameters(), *model.named_buffers()) if v.device.type == "meta"]
    if leftovers:
        raise ValueError(f"BiRefNet tensors left unloaded: {leftovers[:5]}")
    model.eval()
    # Module.to casts floating-point tensors only: the integer buffers (indices, BatchNorm counters) keep their dtype.
    model.to(device=device, dtype=dtype if dtype is not None else torch.float32)
    model.requires_grad_(False)
    return model
