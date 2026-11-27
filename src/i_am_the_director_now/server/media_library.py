"""Published media and uploads by id: their manifests, files, URLs and segment views."""

from __future__ import annotations

import json
import os
import re
import threading
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

from i_am_the_director_now.domain.runtime import UPLOAD_ID_RE
from i_am_the_director_now.domain.types import UploadRef
from i_am_the_director_now.media import cache_policy
from i_am_the_director_now.media.anchors import sha256_file
from i_am_the_director_now.media.bundle import BundleError, read_published_bundle
from i_am_the_director_now.media.stream import STREAM_FILE


MANIFEST_CACHE = 256


_BUNDLE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")  # media.bundle publish rule
_FILE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
UPLOAD_FILE = "image.png"
ACTION_FILE = "action.mp4"
CONTENT_TYPES = {".mp4": "video/mp4", ".png": "image/png"}


def media_url(media_id: str, file_name: str, sha256: str) -> str:
    """The URL of a media file whose bytes have the SHA-256 ``sha256`` (it carries their content tag;
    ``action.fmp4``: the tag of ``action.mp4``, the bytes it is remuxed from)."""
    return f"/media/{media_id}/{cache_policy.tag(sha256)}/{file_name}"


# --- media resolution --------------------------------------------------------------------


@dataclass(frozen=True)
class ResolvedMedia:
    path: Path
    sha256: str
    content_type: str


class MediaLibrary:
    """Resolves ``/media/{id}/{file}`` by id: published bundles and normalized uploads only.

    A bundle is served only after its ready manifest and every listed file verify
    (:func:`read_published_bundle`, once per bundle; published bundles are immutable), and
    only the file names that manifest lists. An upload id is ``upload_<16 hex>`` with the
    single file :data:`UPLOAD_FILE`. Anything else - other names, traversal, ids of staging
    directories - does not resolve.
    """

    def __init__(
        self, uploads_root: Path, published_root: Path, hidden: Callable[[str], bool] = lambda _: False
    ) -> None:
        self.uploads_root = Path(uploads_root)
        self.published_root = Path(published_root)
        self.hidden = hidden  # S12: media the reclaimer retired never resolve, even mid-removal
        self._lock = threading.Lock()
        self._manifests: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._upload_sha: OrderedDict[str, str] = OrderedDict()
        self._timing: OrderedDict[str, tuple[int, int]] = OrderedDict()

    def manifest(self, bundle_id: str) -> dict[str, Any] | None:
        if not _BUNDLE_ID_RE.match(bundle_id) or UPLOAD_ID_RE.match(bundle_id):
            return None
        with self._lock:
            cached = self._manifests.get(bundle_id)
        directory = self.published_root / bundle_id
        if cached is not None:
            return cached if directory.is_dir() else self._forget(bundle_id)
        if not directory.is_dir():
            return None
        try:
            manifest = read_published_bundle(directory)
        except BundleError:
            return None
        with self._lock:
            self._manifests[bundle_id] = manifest
            while len(self._manifests) > MANIFEST_CACHE:
                self._manifests.popitem(last=False)
        return manifest

    def _forget(self, bundle_id: str) -> None:
        with self._lock:
            self._manifests.pop(bundle_id, None)
        return None

    def resolve(self, media_id: str, file_name: str) -> ResolvedMedia | None:
        if not _FILE_RE.match(file_name) or self.hidden(media_id):
            return None
        if UPLOAD_ID_RE.match(media_id):
            return self._resolve_upload(media_id, file_name)
        manifest = self.manifest(media_id)
        if manifest is None:
            return None
        record = manifest["files"].get(file_name)
        if record is None:
            return None
        root = self.published_root / media_id
        return self._inside(root, root / file_name, record["sha256"])

    def _resolve_upload(self, upload_id: str, file_name: str, sha256: str | None = None) -> ResolvedMedia | None:
        if file_name != UPLOAD_FILE:
            return None
        path = self.uploads_root / f"{upload_id}.png"
        if not path.is_file():
            return None
        with self._lock:
            sha256 = sha256 or self._upload_sha.get(upload_id)
        if sha256 is None:
            sha256 = sha256_file(path)  # normalized uploads are written once and never rewritten
        with self._lock:
            self._upload_sha[upload_id] = sha256
            while len(self._upload_sha) > MANIFEST_CACHE:
                self._upload_sha.popitem(last=False)
        return self._inside(self.uploads_root, path, sha256)

    def _inside(self, root: Path, path: Path, sha256: str) -> ResolvedMedia | None:
        real_root, real = os.path.realpath(root), os.path.realpath(path)
        if os.path.dirname(real) != real_root or not os.path.isfile(real):
            return None
        content_type = CONTENT_TYPES.get(Path(real).suffix.lower(), "application/octet-stream")
        return ResolvedMedia(Path(real), sha256, content_type)

    def known(self, media: str) -> bool:
        media_id, slash, file_name = media.partition("/")
        return bool(slash) and self.resolve(media_id, file_name) is not None

    # -- views ---------------------------------------------------------------------------

    def bundle_view(self, bundle_id: str | None) -> dict[str, Any] | None:
        """URLs of a published bundle's action (if any) and canonical anchor."""
        if bundle_id is None or self.hidden(bundle_id):
            return None
        manifest = self.manifest(bundle_id)
        if manifest is None:
            return None
        files = manifest["files"]
        by_role = {record.get("role"): name for name, record in files.items()}
        action = by_role.get("action_video")
        anchor = manifest["anchor"]
        return {
            "bundle_id": bundle_id,
            "kind": manifest["kind"],
            "action_url": media_url(bundle_id, action, files[action]["sha256"]) if action else None,
            "anchor_url": media_url(bundle_id, anchor["file"], anchor["sha256"]),
            "anchor_sha256": anchor["sha256"],
        }

    def segment_view(self, bundle_id: str, revision: int | None = None) -> dict[str, Any] | None:
        """One playable segment of the scene (its action; a bundle without one is none), or ``None``."""
        view = self.bundle_view(bundle_id)
        if view is None or view["action_url"] is None:
            return None
        timing = self._action_timing(bundle_id)
        manifest = self.manifest(bundle_id)
        if timing is None or manifest is None:
            return None
        frames, fps = timing
        # The fragmented MP4 is remuxed from the action file, so its URL carries that file's content tag.
        action_sha = next(r["sha256"] for r in manifest["files"].values() if r.get("role") == "action_video")
        return {"bundle_id": bundle_id, "revision": revision, "action_url": view["action_url"],
                "stream_url": media_url(bundle_id, STREAM_FILE, action_sha), "frames": frames, "fps": fps,
                "duration_s": frames / fps}  # fmt: skip

    def segment_timing(self, bundle_id: str) -> tuple[int, int] | None:
        """A cheap availability check for lists: ``(frames, fps)`` of a bundle whose action file is
        still there and not retired, without verifying its hashes (a scene's detail and its export verify)."""
        if not _BUNDLE_ID_RE.match(bundle_id) or self.hidden(bundle_id):
            return None
        if not (self.published_root / bundle_id / ACTION_FILE).is_file():
            return None
        return self._action_timing(bundle_id)

    def _action_timing(self, bundle_id: str) -> tuple[int, int] | None:
        """The action's decoded frame count and rate, as its (verified) part manifest recorded them."""
        with self._lock:
            cached = self._timing.get(bundle_id)
        if cached is not None:
            return cached
        try:
            part = json.loads((self.published_root / bundle_id / "action.part.json").read_text(encoding="utf-8"))
            video = part["media"]["action"]["video"]
            timing = (int(video["frames"]), int(Fraction(str(video["frame_rate"]))))
        except (OSError, ValueError, KeyError, TypeError, ZeroDivisionError):
            return None
        if timing[0] <= 0 or timing[1] <= 0:
            return None
        with self._lock:
            self._timing[bundle_id] = timing
            while len(self._timing) > MANIFEST_CACHE:
                self._timing.popitem(last=False)
        return timing

    def upload_view(self, preview: UploadRef | None) -> dict[str, Any] | None:
        if preview is None:
            return None
        upload_id = Path(preview.path).stem
        if not UPLOAD_ID_RE.match(upload_id) or Path(preview.path).name != f"{upload_id}.png":
            return None
        # The record's hash only names the URL; what is served under it is hashed from the file itself
        # (once per upload, :meth:`_resolve_upload`), so an upload that no longer has that hash is not served there.
        return {"id": upload_id, "url": media_url(upload_id, UPLOAD_FILE, preview.sha256), "sha256": preview.sha256}
