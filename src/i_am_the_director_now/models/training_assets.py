"""Training-only model assets: the LTX-2.5 dev transformer actor LoRAs are trained on.

* **Asset.** ``diffusion_models/ltx-2.5-22b-dev-transformer-bf16.safetensors`` of Lightricks/LTX-2.5 at the revision of
  the app's LTX bundle (``models.lock.json`` ``ltx``), 42,018,190,584 bytes, SHA-256 from the Hub's LFS record
  (verified against the bytes on the target machine, 2026-11-22). Gated like the rest of LTX-2.5 (the LTX-2 Community
  License). The app renders with the distilled transformer; LoRAs are trained on the dev model, as upstream does.
* **Location.** ``.local\\models\\downloaded\\video\\ltx-2.5\\training\\diffusion_models\\``
  (:attr:`Settings.training_models_dir`, ``models.layout.training_dir``; the Owner's decision of
  2026-11-25: contained in the system video model it trains for, before T1 ``.local\\models\\training-dev\\``, which is
  no longer read), never the override folders and never a render part. Since W10 a system download fetched only on
  request (``models fetch --bundle ltx-dev-transformer``, ``manifest.LTX_DEV_TRANSFORMER``); a file placed by hand is the
  same file. Since W11 the Cast downloads it when a training needs it, after asking (``training/downloads.py``).
  The text encoder and the video VAE the trainer
  also needs are the downloaded LTX bundle's own (``.local\\models\\downloaded\\video\\ltx-2.5``), read-only.
* **Verification.** :func:`verified_transformer` checks size and SHA-256 before a training uses the file; the 42 GB
  hash (about 40 s) is done once and remembered in ``.local\\cache\\training-assets.json`` keyed by path, size and
  modification time, so a changed file is hashed again. The doctor reports the asset (``models.training``) from that
  record without hashing (a WARN when missing: only actor LoRA training needs it).
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from i_am_the_director_now.domain.user_error import UserError

REPOSITORY = "Lightricks/LTX-2.5"
STAMP_FILE = "training-assets.json"


@dataclass(frozen=True)
class TrainingAsset:
    name: str
    path: str  # repository path, also the path under the training models folder
    revision: str
    size: int
    sha256: str
    license: str

    @property
    def url(self) -> str:
        return f"https://huggingface.co/{REPOSITORY}/blob/{self.revision}/{self.path}"


DEV_TRANSFORMER = TrainingAsset(
    name="ltx-2.5-22b-dev-transformer",
    path="diffusion_models/ltx-2.5-22b-dev-transformer-bf16.safetensors",
    revision="49b093a39c19169a8a81721dcc541e07e945232f",
    size=42018190584,
    sha256="792a2bad501ca03262c0bc2ce7a2949e85b142ce18e30894aad5bc849c8e7584",
    license="LTX-2 Community License (gated)",
)


class TrainingAssetUnavailable(UserError, RuntimeError):
    """A training asset is missing or does not match its pin; the message is user-facing."""


def asset_path(settings: Any, asset: TrainingAsset = DEV_TRANSFORMER) -> Path:
    return Path(settings.training_models_dir).joinpath(*asset.path.split("/"))


def _stamp_file(settings: Any) -> Path:
    return Path(settings.cache_dir) / STAMP_FILE


def _key(path: Path, st: os.stat_result) -> str:
    return f"{os.path.normcase(str(path))}|{st.st_size}|{st.st_mtime_ns}"


def _read_stamps(settings: Any) -> dict[str, Any]:
    try:
        data = json.loads(_stamp_file(settings).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


_lock = threading.Lock()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb", buffering=0) as fh:
        for block in iter(lambda: fh.read(16 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def remembered(settings: Any, path: Path, st: os.stat_result) -> str | None:
    """The SHA-256 recorded for ``path`` at this size and modification time, or None (W87: the picture base's files
    share this record)."""
    found = _read_stamps(settings).get(_key(Path(path), st))
    return found if isinstance(found, str) else None


def remember(settings: Any, path: Path, st: os.stat_result, sha256: str) -> None:
    """Record ``path``'s SHA-256 at this size and modification time (an earlier record of it is replaced)."""
    key = _key(Path(path), st)
    with _lock:
        stamps = {k: v for k, v in _read_stamps(settings).items()
                  if not k.startswith(os.path.normcase(str(path)) + "|")}  # fmt: skip
        stamps[key] = sha256
        target = _stamp_file(settings)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(target.name + ".tmp")
        tmp.write_text(json.dumps(stamps, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, target)


def status(settings: Any, asset: TrainingAsset = DEV_TRANSFORMER) -> dict[str, Any]:
    """The asset's state without hashing: ``missing``, ``wrong-size``, ``verified`` (a matching record) or ``unverified``."""
    path = asset_path(settings, asset)
    try:
        st = os.stat(path)
    except OSError:
        return {"state": "missing", "path": str(path)}
    if st.st_size != asset.size:
        return {"state": "wrong-size", "path": str(path), "bytes": st.st_size}
    record = _read_stamps(settings).get(_key(path, st))
    if record == asset.sha256:
        return {"state": "verified", "path": str(path)}
    if record is not None:
        return {"state": "mismatch", "path": str(path)}
    return {"state": "unverified", "path": str(path)}


def verified_transformer(settings: Any, asset: TrainingAsset = DEV_TRANSFORMER, *,
                         hasher: Callable[[Path], str] = sha256_file) -> Path:  # fmt: skip
    """The asset's path when it matches its pin (hashed once per unchanged file), else :class:`TrainingAssetUnavailable`."""
    path = asset_path(settings, asset)
    hint = "press Train again: it asks to download it (about 42 GB)"
    try:
        st = os.stat(path)
    except OSError:
        raise TrainingAssetUnavailable(f"training needs the LTX-2.5 dev transformer, which is not downloaded: "
                                       f"{hint}") from None  # fmt: skip
    if st.st_size != asset.size:
        raise TrainingAssetUnavailable(f"the LTX-2.5 dev transformer that training needs is not complete: {hint}")
    key = _key(path, st)
    with _lock:
        stamps = _read_stamps(settings)
        known = stamps.get(key)
        if known is None:
            known = hasher(path)
            stamps = {k: v for k, v in stamps.items() if not k.startswith(os.path.normcase(str(path)) + "|")}
            stamps[key] = known
            target = _stamp_file(settings)
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_name(target.name + ".tmp")
            tmp.write_text(json.dumps(stamps, indent=1, sort_keys=True) + "\n", encoding="utf-8")
            os.replace(tmp, target)
    if known != asset.sha256:
        raise TrainingAssetUnavailable(f"the LTX-2.5 dev transformer that training needs does not match the file "
                                       f"the app expects: {hint}")  # fmt: skip
    return path
