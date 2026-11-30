"""Checksummed staging manifests and the atomic bundle publish primitive.

Layout (one same-volume directory per job; the media root holds both trees)::

    .local/media/staging/<job_id>/       never served; may be partial at any moment
        action.mp4  anchor.png  action.part.json     (a rendered segment: action + its last frame)
        anchor.png  anchor.part.json                 (an image-only scene's opening anchor)
        manifest.json                                (publish: ready manifest, written last)
    .local/media/published/<bundle_id>/  immutable, complete bundles only

A *part manifest* records one producer's files (bytes + SHA-256), its anchor reference,
ffprobe metrics, timings and provenance. Each part manifest is written only after its
files are complete and fsynced, so a part either has a manifest that verifies or does not
exist. A part is published only by :func:`publish_bundle` (owned by the coordinator, S06):

1. the part verifies (self-checksum, every listed file's size and SHA-256) and the directory
   holds nothing that is not listed (no partials, no stray worker files);
2. the ready ``manifest.json`` is written last (temp file, fsync, replace);
3. the staging directory is renamed into ``published/<bundle_id>`` - one same-volume
   directory rename, atomic on NTFS - retrying briefly while another process (a virus
   scanner, the search indexer, a not-yet-released player handle) holds a file open.

A crash before step 3 leaves nothing under ``published``; a crash during it leaves either
the old or the new name. A published bundle is never overwritten.

Bundles written by earlier builds (kinds :data:`LEGACY_KINDS`, with an idle loop beside the action)
stay readable: verification goes by the parts their manifest lists, and playback uses their action.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from i_am_the_director_now.media.anchors import sha256_file

PART_SCHEMA = "iatdn.media.part/1"
BUNDLE_SCHEMA = "iatdn.media.bundle/1"
READY_MANIFEST = "manifest.json"
PARTS = ("action", "anchor")
KIND_ACTION = "action"  # action.mp4 + anchor.png: a rendered segment
KIND_ANCHOR = "anchor"  # anchor.png alone: the opening of an image-only scene
LEGACY_KINDS = ("action+idle", "initial-idle")  # earlier builds; read and played, never written
SEMANTIC_NOTICE = (
    "FFmpeg packaging validates codecs, timing, synchronization and the exact boundary frame; "
    "it does not establish semantic or visual continuity between scenes."
)

_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_FILE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
# Windows errors that mean "someone else has it open right now", worth a bounded retry.
_TRANSIENT_WINERRORS = frozenset({5, 32, 33})  # ACCESS_DENIED, SHARING_VIOLATION, LOCK_VIOLATION


class BundleError(RuntimeError):
    """A staging part or bundle is malformed, does not verify, or cannot be published."""


class BundleIncomplete(BundleError):
    """No part is staged yet; nothing was published."""


def part_manifest_name(part: str) -> str:
    return f"{part}.part.json"


def canonical_json(data: Any) -> bytes:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("ascii")


def _sealed(body: dict[str, Any]) -> dict[str, Any]:
    """``body`` plus ``manifest_sha256``: the SHA-256 of its canonical JSON without that key."""
    data = {k: v for k, v in body.items() if k != "manifest_sha256"}
    data["manifest_sha256"] = hashlib.sha256(canonical_json(data)).hexdigest()
    return data


def _check_seal(data: Any, where: Path) -> dict[str, Any]:
    if not isinstance(data, dict) or not isinstance(data.get("manifest_sha256"), str):
        raise BundleError(f"{where} is not a sealed manifest")
    if _sealed(data)["manifest_sha256"] != data["manifest_sha256"]:
        raise BundleError(f"{where} fails its manifest_sha256 self-check")
    return data


def write_json_atomic(path: Path, data: Mapping[str, Any], *, retry: RetryPolicy | None = None) -> None:
    """Write ``data`` to ``path`` via a fsynced temp file and one replace."""
    partial = path.with_name(path.name + ".partial")
    try:
        with open(partial, "wb") as fh:
            fh.write(json.dumps(data, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False).encode("ascii"))
            fh.write(b"\n")
            fh.flush()
            os.fsync(fh.fileno())
        (retry or RetryPolicy()).run(lambda: os.replace(partial, path), f"replace {path.name}")
    finally:
        partial.unlink(missing_ok=True)


@dataclass(frozen=True)
class StagedFile:
    name: str
    bytes: int
    sha256: str
    role: str

    def to_json(self) -> dict[str, Any]:
        return {"bytes": self.bytes, "sha256": self.sha256, "role": self.role}


def stage_file_record(path: Path, role: str) -> StagedFile:
    if not _FILE_RE.match(path.name):
        raise BundleError(f"staged file name {path.name!r} is not a plain file name")
    return StagedFile(path.name, path.stat().st_size, sha256_file(path), role)


def write_part_manifest(
    staging_dir: Path,
    part: str,
    *,
    files: Iterable[StagedFile],
    anchor: Mapping[str, Any],
    body: Mapping[str, Any],
) -> dict[str, Any]:
    """Seal and write ``<part>.part.json`` LAST, after every listed file is complete.

    ``anchor`` must name the bundle's canonical anchor (``file``, ``sha256``); exactly one
    part of a bundle lists that file among its own ``files``. Refuses to replace an
    existing part manifest (parts are write-once).
    """
    if part not in PARTS:
        raise BundleError(f"part must be one of {PARTS}")
    target = Path(staging_dir) / part_manifest_name(part)
    if target.exists():
        raise BundleError(f"{target} already exists; a staged part is written once")
    records = {f.name: f.to_json() for f in files}
    if not records:
        raise BundleError(f"{part} part lists no files")
    for name, record in records.items():
        actual = Path(staging_dir) / name
        if not actual.is_file() or actual.stat().st_size != record["bytes"]:
            raise BundleError(f"{part} part file {name} is missing or incomplete")
    if not isinstance(anchor.get("file"), str) or not isinstance(anchor.get("sha256"), str):
        raise BundleError(f"{part} part must reference its anchor file and sha256")
    manifest = _sealed(
        {
            **dict(body),
            "schema": PART_SCHEMA,
            "part": part,
            "status": "packaged",
            "publishable": False,  # a part is published only through publish_bundle
            "files": records,
            "anchor": dict(anchor),
            "notice": SEMANTIC_NOTICE,
        }
    )
    write_json_atomic(target, manifest)
    return manifest


def read_part_manifest(staging_dir: Path, part: str, *, verify: bool = True) -> dict[str, Any] | None:
    """The verified part manifest, or ``None`` if the part is not staged (yet). ``verify`` False (W45): its seal and
    schema only; the caller verifies the files it lists (a published bundle's ready manifest lists them all)."""
    path = Path(staging_dir) / part_manifest_name(part)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="ascii"))
    except (OSError, ValueError) as exc:
        raise BundleError(f"{path} is unreadable: {exc}") from None
    data = _check_seal(data, path)
    if data.get("schema") != PART_SCHEMA or data.get("part") != part:
        raise BundleError(f"{path} is not a {part} part manifest")
    if verify:
        verify_files(Path(staging_dir), data.get("files"), path)
    return data


def verify_files(directory: Path, files: Any, where: Path) -> None:
    if not isinstance(files, dict) or not files:
        raise BundleError(f"{where} lists no files")
    for name, record in files.items():
        if not isinstance(name, str) or not _FILE_RE.match(name) or not isinstance(record, dict):
            raise BundleError(f"{where} lists an invalid file entry {name!r}")
        path = directory / name
        if not path.is_file():
            raise BundleError(f"{where}: {name} is missing")
        if path.stat().st_size != record.get("bytes") or sha256_file(path) != record.get("sha256"):
            raise BundleError(f"{where}: {name} does not match its recorded size/sha256")


# --- Windows lock retry ------------------------------------------------------------------


def is_transient_lock(exc: BaseException) -> bool:
    return isinstance(exc, PermissionError) and getattr(exc, "winerror", None) in _TRANSIENT_WINERRORS


@dataclass(frozen=True)
class RetryPolicy:
    """Bounded backoff for a file operation blocked by another process's open handle.

    There is no completion signal for a foreign handle (scanner, indexer) to wait on, so a
    short capped backoff is the honest policy; it gives up after ``attempts`` tries and
    re-raises. ``sleep`` is injectable so tests can release the lock deterministically.
    """

    attempts: int = 12
    first_delay_s: float = 0.025
    max_delay_s: float = 0.5
    sleep: Callable[[float], None] = time.sleep

    def run(self, op: Callable[[], Any], what: str) -> int:
        """Run ``op``; return the number of attempts it took."""
        delay = self.first_delay_s
        for attempt in range(1, self.attempts + 1):
            try:
                op()
                return attempt
            except OSError as exc:
                if not is_transient_lock(exc) or attempt == self.attempts:
                    raise
            self.sleep(delay)
            delay = min(delay * 2, self.max_delay_s)
        raise AssertionError("unreachable")  # pragma: no cover


# --- publish ------------------------------------------------------------------------------


@dataclass(frozen=True)
class PublishedBundle:
    bundle_id: str
    path: Path
    manifest: dict[str, Any]
    publish_ms: float
    rename_attempts: int


def _same_volume(a: Path, b: Path) -> bool:
    return os.stat(a).st_dev == os.stat(b).st_dev


def publish_bundle(
    staging_dir: Path,
    published_root: Path,
    bundle_id: str,
    *,
    retry: RetryPolicy | None = None,
) -> PublishedBundle:
    """Atomically publish a staged segment (action + anchor) or an opening anchor.

    Raises :class:`BundleIncomplete` without a staged part and :class:`BundleError` for
    anything that does not verify; in every failure case ``published_root`` is unchanged.
    """
    started = time.perf_counter()
    retry = retry or RetryPolicy()
    staging_dir, published_root = Path(staging_dir), Path(published_root)
    if not _ID_RE.match(bundle_id):
        raise BundleError(f"bundle_id must match {_ID_RE.pattern}")
    if not staging_dir.is_dir():
        raise BundleError(f"staging directory {staging_dir} does not exist")
    target = published_root / bundle_id
    if target.exists():
        raise BundleError(f"bundle {bundle_id} is already published; published bundles are immutable")

    parts = {part: read_part_manifest(staging_dir, part) for part in PARTS}
    action = parts["action"]
    present = {name: data for name, data in parts.items() if data is not None}
    if not present:
        raise BundleIncomplete(f"{staging_dir.name}: nothing is staged; a bundle needs an action or an opening anchor")
    if len(present) > 1:
        raise BundleError(f"{staging_dir.name}: an action part and an opening anchor part cannot share a bundle")

    anchor = next(iter(present.values()))["anchor"]
    files: dict[str, dict[str, Any]] = {}
    for name, data in present.items():
        for file_name, record in data["files"].items():
            if file_name in files:
                raise BundleError(f"{file_name} is claimed by more than one part")
            files[file_name] = {**record, "part": name}
    if anchor["file"] not in files or files[anchor["file"]]["sha256"] != anchor["sha256"]:
        raise BundleError(f"anchor {anchor['file']} is not a staged file of this bundle")

    allowed = set(files) | {part_manifest_name(p) for p in present} | {READY_MANIFEST}
    extras = sorted(entry.name for entry in os.scandir(staging_dir) if entry.name not in allowed)
    if extras:
        raise BundleError(f"{staging_dir.name} holds unlisted entries {extras}; refusing to publish a partial dir")

    published_root.mkdir(parents=True, exist_ok=True)
    if not _same_volume(staging_dir, published_root):
        raise BundleError(f"{staging_dir} and {published_root} are on different volumes; publish needs one rename")

    manifest = _sealed(
        {
            "schema": BUNDLE_SCHEMA,
            "bundle_id": bundle_id,
            "ready": True,
            "kind": KIND_ACTION if action is not None else KIND_ANCHOR,
            "parts": {
                name: {"manifest": part_manifest_name(name), "manifest_sha256": data["manifest_sha256"]}
                for name, data in present.items()
            },
            "files": files,
            "anchor": anchor,
            "notice": SEMANTIC_NOTICE,
        }
    )
    write_json_atomic(staging_dir / READY_MANIFEST, manifest, retry=retry)  # the ready manifest, last
    attempts = retry.run(lambda: os.rename(staging_dir, target), f"publish {bundle_id}")
    return PublishedBundle(bundle_id, target, manifest, (time.perf_counter() - started) * 1000.0, attempts)


def read_published_bundle(path: Path) -> dict[str, Any]:
    """Load and fully verify a published bundle (manifest seal, parts, every file)."""
    path = Path(path)
    manifest_path = path / READY_MANIFEST
    try:
        data = json.loads(manifest_path.read_text(encoding="ascii"))
    except (OSError, ValueError) as exc:
        raise BundleError(f"{manifest_path} is unreadable: {exc}") from None
    data = _check_seal(data, manifest_path)
    if data.get("schema") != BUNDLE_SCHEMA or data.get("ready") is not True or data.get("bundle_id") != path.name:
        raise BundleError(f"{manifest_path} is not a ready manifest for {path.name}")
    listed = {k: {"bytes": v["bytes"], "sha256": v["sha256"]} for k, v in data["files"].items()}
    for name, ref in data["parts"].items():
        part = read_part_manifest(path, name, verify=False)
        if part is None or part["manifest_sha256"] != ref["manifest_sha256"]:
            raise BundleError(f"{path.name}: {name} part does not match the ready manifest")
        # W45 (F7): a part's files are among the ready manifest's, with the same size and hash; each file is then
        # hashed once (below), not once for its part and again for the bundle.
        files = part.get("files")
        if not isinstance(files, dict) or not files:
            raise BundleError(f"{path.name}: {name} part lists no files")
        for file_name, record in files.items():
            mine = listed.get(file_name) if isinstance(record, dict) else None
            if mine is None or mine != {"bytes": record.get("bytes"), "sha256": record.get("sha256")}:
                raise BundleError(f"{path.name}: {name} part's {file_name!r} is not the ready manifest's")
    verify_files(path, listed, manifest_path)
    return data


@dataclass(frozen=True)
class PublishedSummary:
    """A fully verified published bundle as startup recovery needs it (S10)."""

    bundle_id: str
    path: Path
    kind: str  # KIND_ACTION | KIND_ANCHOR (LEGACY_KINDS for a bundle of an earlier build)
    anchor_file: str
    anchor_sha256: str
    conditioning_sha256: str | None  # the action's frame-0 image as dispatched; None without an action


def inspect_published_bundle(published_root: Path, bundle_id: str) -> PublishedSummary | None:
    """Verify ``published/<bundle_id>`` completely; ``None`` if it is missing or does not verify."""
    if not _ID_RE.match(bundle_id):
        return None
    path = Path(published_root) / bundle_id
    if not path.is_dir():
        return None
    try:
        manifest = read_published_bundle(path)
        conditioning = None
        if "action" in manifest["parts"]:
            action = read_part_manifest(path, "action")
            items = ((action or {}).get("provenance") or {}).get("conditioning") or []
            first = next((c for c in items if c.get("frame_idx", 0) == 0), None)
            conditioning = first.get("sha256") if isinstance(first, dict) else None
            if not isinstance(conditioning, str):
                return None  # an action whose conditioning image cannot be established
    except (BundleError, OSError, KeyError, TypeError, AttributeError):
        return None
    anchor = manifest["anchor"]
    return PublishedSummary(bundle_id, path, manifest["kind"], anchor["file"], anchor["sha256"], conditioning)
