"""The official LTX-2.5 duration head: pinned, fetched with the other bundles, optional.

* **Model.** ``model_patches/ltx-2.5-duration-head-bf16.safetensors`` of Lightricks/LTX-2.5 at the LTX bundle's
  revision ``49b093a`` (:data:`~.manifest.DURATION_HEAD`), 3,843,690 bytes, SHA-256 from the Hub's LFS record
  (``models.lock.json`` ``duration-head``, verified against the bytes). Gated like the rest of LTX-2.5 (the LTX-2.x
  Community License). Upstream ``ltx_core.duration_head.DurationHead`` reads it: a small regression head that
  predicts a shot's length in seconds from the prompt encoder's (video and audio connector) output.
* **Location.** ``.local\\models\\downloaded\\duration-head\\model_patches\\`` (the repository layout under its bundle
  folder), fetched by ``python -m i_am_the_director_now.models fetch`` (``bootstrap.ps1 -Models``; after an
  update that changes its pin the app asks for it again when it is needed). Never an override slot.
* **Optional.** Without it (or with a file that does not match its pin) every segment renders the fallback length,
  the longest segment (a setting since W38, 20 s by default), and its record says why (:func:`find_head`). The
  doctor reports it as a WARN (``models.duration-head``). It is not part of any LTX bundle identity: a segment's length is recorded with the
  segment (its ``recipe["length"]``), and the render of a given length is exactly the render it always was.
* **Verification.** :func:`find_head` returns the path only when the file matches the lock's size and SHA-256 (hashed
  once per process for an unchanged file: 3.8 MB, a few milliseconds).
"""

from __future__ import annotations

import hashlib
import logging
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from i_am_the_director_now.models.manifest import DURATION_HEAD, ModelLock, ModelLockError

BUNDLE = DURATION_HEAD.name  # the fetch CLI's --bundle name and the folder under .local/models/downloaded/
HEAD_FILE = DURATION_HEAD.files[0]


@dataclass(frozen=True)
class HeadState:
    """The duration head as the app finds it: ``path`` when it verifies, else ``None`` and ``reason``."""

    path: Path | None
    reason: str | None
    sha256: str | None = None
    bytes: int | None = None

    @property
    def id(self) -> str | None:
        """``ltx-2.5-duration-head@<sha256[:12]>`` of a verified head (recorded per segment)."""
        return None if self.path is None or self.sha256 is None else f"ltx-2.5-duration-head@{self.sha256[:12]}"


def head_path(settings: Any) -> Path:
    return Path(settings.models_downloaded_dir) / BUNDLE / Path(*HEAD_FILE.split("/"))


def pinned(settings: Any) -> tuple[int, str] | None:
    """(bytes, sha256) of the head as ``models.lock.json`` pins it, or ``None`` when the lock has no entry."""
    try:
        lock = ModelLock.load(Path(settings.models_lock_file))
    except (OSError, ValueError, ModelLockError):
        return None
    bundle = lock.bundles.get(BUNDLE)
    if bundle is None or bundle.revision != DURATION_HEAD.revision:
        return None
    entry = next((f for f in bundle.files if f.path == HEAD_FILE), None)
    return None if entry is None else (entry.bytes, entry.sha256)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


_verified: dict[tuple[str, int, int], str] = {}
_lock = threading.Lock()
# What a page-facing reason says (W16: the app downloads it, after asking, when an operation needs it; the doctor keeps
# the fetch command as a fallback).
FETCH_HINT = "the app asks to download it when something needs it"


def find_head(settings: Any) -> HeadState:
    """The verified duration head, or why there is none (the reason is user-facing and recorded per segment)."""
    pin = pinned(settings)
    if pin is None:
        return HeadState(None, "models.lock.json pins no duration head")
    size, sha = pin
    path = head_path(settings)
    try:
        st = os.stat(path)
    except OSError:
        return HeadState(None, f"the duration head is not installed; {FETCH_HINT}")
    if st.st_size != size:
        return HeadState(None, f"the duration head is {st.st_size} bytes, not {size}; {FETCH_HINT}")
    key = (os.path.normcase(str(path)), st.st_size, st.st_mtime_ns)
    with _lock:
        known = _verified.get(key)
    if known is None:
        try:
            known = _sha256(path)
        except OSError as exc:
            logging.getLogger(__name__).warning("duration head: %s: %s", type(exc).__name__, exc)
            return HeadState(None, "the duration head could not be read")
        with _lock:
            _verified[key] = known
    if known != sha:
        return HeadState(None, f"the duration head does not match its pinned SHA-256 {sha[:12]}; {FETCH_HINT}")
    return HeadState(path, None, sha, size)
