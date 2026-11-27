"""Hash-verified retrieval of the named model files from the Hugging Face Hub.

``huggingface_hub`` does the transfer into a staging folder inside the bundle's folder (``.cache/staging``): a file
is verified there and only then moved into its place (one rename), so a partial or wrong file is never at the place a
model is read from. This module decides which files to fetch, prechecks disk
space, verifies size and SHA-256 of the actual bytes and records the outcome in the lock.

Token custody: the Hub library resolves any token by its own defaults. This module never
reads, prints or stores a token, and never changes ``HF_HOME`` (the token location); only
the download caches are redirected into the clone.
"""

from __future__ import annotations

import errno
import hashlib
import os
import shutil
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

from i_am_the_director_now.models.manifest import (
    METADATA_ONLY,
    SHA256_RE,
    VERIFIED,
    BundleSpec,
    LockedBundle,
    LockedFile,
    ModelLock,
    local_file,
    read_bundle_manifest,
    resolved_entry,
    write_bundle_manifest,
)

DISK_MARGIN_BYTES = 1 << 30  # keep 1 GiB free beyond the bytes still to download
EXIT_OK = 0
EXIT_FAILED = 1
EXIT_ACCESS_REQUIRED = 3


class ModelAssetError(Exception):
    """A bundle could not be resolved, fetched or verified. ``kind`` says which way, for a caller that words it."""

    exit_code = EXIT_FAILED
    kind = "failed"


class ModelAccessError(ModelAssetError):
    """The Hub refused access (gated repository without accepted license or login)."""

    exit_code = EXIT_ACCESS_REQUIRED
    kind = "access"


class ModelNetworkError(ModelAssetError):
    """The Hub could not be reached, or the transfer broke off."""

    kind = "network"


class DownloadMismatchError(ModelAssetError):
    """The downloaded bytes do not match the pin (removed, never placed)."""

    kind = "mismatch"


class InsufficientDiskSpaceError(ModelAssetError):
    """Not enough free space before the download, or the disk filled up during it."""

    kind = "space"


def access_message(repo_id: str, status: int | None, repo_root: Path) -> str:
    hf_exe = repo_root / ".venv" / "Scripts" / "hf.exe"
    bootstrap = repo_root / "scripts" / "bootstrap.ps1"
    http = f"HTTP {status}" if status else "access refused"
    return (
        f"Hugging Face refused access to the gated model {repo_id} ({http}). "
        f"To fix: sign in at https://huggingface.co and accept the license on "
        f"https://huggingface.co/{repo_id}, then authenticate this machine by running "
        f'"{hf_exe}" auth login and rerun: pwsh -NoProfile -File "{bootstrap}" -Models'
    )


def configure_hub_environment(hub_cache_root: Path) -> None:
    """Keep Hub download caches inside the clone. Call before importing huggingface_hub.

    ``HF_HOME`` is deliberately left alone so the standard login (token) location is used.
    """
    os.environ["HF_HUB_CACHE"] = str(hub_cache_root / "hub")
    os.environ["HF_XET_CACHE"] = str(hub_cache_root / "xet")
    # Files land directly in the bundle folder; a Xet chunk cache would duplicate them.
    os.environ["HF_XET_CHUNK_CACHE_SIZE_BYTES"] = "0"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"


@dataclass(frozen=True)
class RemoteFile:
    bytes: int
    sha256: str


@dataclass(frozen=True)
class RemoteBundle:
    revision: str
    files: dict[str, RemoteFile]


class HubClient(Protocol):
    def resolve(self, spec: BundleSpec, revision: str | None) -> RemoteBundle: ...

    def check_access(self, spec: BundleSpec) -> None: ...

    def download(self, spec: BundleSpec, revision: str, path: str, local_dir: Path) -> None: ...


class HfHubClient:
    """``HubClient`` backed by ``huggingface_hub`` (imported lazily, after env setup)."""

    def __init__(self, repo_root: Path) -> None:
        from huggingface_hub import HfApi

        self._api = HfApi()
        self._repo_root = repo_root

    @contextmanager
    def _translated(self, spec: BundleSpec, what: str) -> Iterator[None]:
        import httpx
        from huggingface_hub.errors import (
            EntryNotFoundError,
            GatedRepoError,
            HfHubHTTPError,
            LocalEntryNotFoundError,
            RepositoryNotFoundError,
            RevisionNotFoundError,
        )

        def status(exc: HfHubHTTPError) -> int | None:
            response = getattr(exc, "response", None)
            return getattr(response, "status_code", None)

        try:
            yield
        except GatedRepoError as exc:
            raise ModelAccessError(access_message(spec.repo_id, status(exc), self._repo_root)) from None
        except LocalEntryNotFoundError:  # the metadata request did not get through
            raise ModelNetworkError(f"{spec.repo_id}: {what} failed: the Hub could not be reached") from None
        except (RevisionNotFoundError, EntryNotFoundError) as exc:
            raise ModelAssetError(f"{spec.repo_id}: {what} failed: {type(exc).__name__}") from None
        except RepositoryNotFoundError as exc:
            if spec.gated and status(exc) in (401, 403):
                raise ModelAccessError(access_message(spec.repo_id, status(exc), self._repo_root)) from None
            raise ModelAssetError(f"{spec.repo_id}: repository not found ({what})") from None
        except HfHubHTTPError as exc:
            if status(exc) in (401, 403):
                raise ModelAccessError(access_message(spec.repo_id, status(exc), self._repo_root)) from None
            raise ModelNetworkError(f"{spec.repo_id}: {what} failed (HTTP {status(exc)})") from None
        except OSError as exc:
            if exc.errno == errno.ENOSPC:  # Windows' ERROR_DISK_FULL maps to it as well
                raise InsufficientDiskSpaceError(f"{spec.repo_id}: {what} failed: the disk is full") from None
            raise ModelNetworkError(f"{spec.repo_id}: {what} failed: {type(exc).__name__}: {exc}") from None
        except httpx.HTTPError as exc:
            raise ModelNetworkError(f"{spec.repo_id}: {what} failed: {type(exc).__name__}: {exc}") from None

    def resolve(self, spec: BundleSpec, revision: str | None) -> RemoteBundle:
        with self._translated(spec, "metadata lookup"):
            info = self._api.model_info(spec.repo_id, revision=revision, files_metadata=True)
        siblings = {s.rfilename: s for s in info.siblings or ()}
        files: dict[str, RemoteFile] = {}
        for path in spec.files:
            sibling = siblings.get(path)
            if sibling is None:
                raise ModelAssetError(f"{spec.repo_id}@{info.sha}: required file {path} does not exist")
            lfs = sibling.lfs
            if lfs is None or not SHA256_RE.match(str(lfs.sha256)):
                raise ModelAssetError(f"{spec.repo_id}@{info.sha}: {path} has no LFS SHA-256 in Hub metadata")
            if sibling.size is not None and sibling.size != lfs.size:
                raise ModelAssetError(f"{spec.repo_id}@{info.sha}: {path} size metadata is inconsistent")
            files[path] = RemoteFile(bytes=int(lfs.size), sha256=str(lfs.sha256))
        return RemoteBundle(revision=str(info.sha), files=files)

    def check_access(self, spec: BundleSpec) -> None:
        with self._translated(spec, "access check"):
            self._api.auth_check(spec.repo_id)

    def download(self, spec: BundleSpec, revision: str, path: str, local_dir: Path) -> None:
        from huggingface_hub import hf_hub_download

        with self._translated(spec, f"download of {path}"):
            hf_hub_download(spec.repo_id, path, revision=revision, local_dir=local_dir)


def sha256_file(path: Path) -> str:
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def local_path(bundle_dir: Path, item: LockedFile, spec: BundleSpec | None = None) -> Path:
    """Where ``item`` goes in ``bundle_dir`` (its placement, e.g. a video model's part folder)."""
    rel = spec.local(item.path) if spec is not None else item.path
    return bundle_dir.joinpath(*rel.split("/"))


STAGING = ".cache/staging"  # inside a bundle's folder (same volume: the move into place is a rename)


def staging_dir(bundle_dir: Path) -> Path:
    """Where a bundle's files are downloaded and verified before they are moved into their places."""
    return bundle_dir.joinpath(*STAGING.split("/"))


def clear_staging(bundle_dir: Path) -> None:
    """Remove a download's leftovers (a partial file of a stopped download is never reused)."""
    staging = staging_dir(bundle_dir)
    shutil.rmtree(staging, ignore_errors=True)
    if staging.parent.is_dir() and not any(staging.parent.iterdir()):
        staging.parent.rmdir()


def place_verified(staged: Path, target: Path) -> None:
    """Move a verified file from the staging folder to its place (one rename on the same volume)."""
    target.parent.mkdir(parents=True, exist_ok=True)
    os.replace(staged, target)


def check_file(path: Path, item: LockedFile) -> str | None:
    """None when the bytes match; otherwise a short description of the problem."""
    if not path.is_file():
        return "absent"
    size = path.stat().st_size
    if size != item.bytes:
        return f"size {size} != {item.bytes}"
    actual = sha256_file(path)
    if actual != item.sha256:
        return f"sha256 {actual} != {item.sha256}"
    return None


def lock_from_remote(spec: BundleSpec, remote: RemoteBundle, previous: LockedBundle | None) -> LockedBundle:
    """A lock entry from Hub metadata; ``verified`` survives only for identical bytes."""
    if spec.revision is not None and remote.revision != spec.revision:
        raise ModelAssetError(f"{spec.repo_id}: Hub resolved {remote.revision}, pinned {spec.revision}")
    files = []
    for path in spec.files:
        meta = remote.files[path]
        verification = METADATA_ONLY
        if previous is not None and previous.revision == remote.revision:
            old = next((f for f in previous.files if f.path == path), None)
            if old is not None and (old.bytes, old.sha256, old.verification) == (meta.bytes, meta.sha256, VERIFIED):
                verification = VERIFIED
        files.append(LockedFile(path, meta.bytes, meta.sha256, verification))
    return LockedBundle(spec.label, spec.repo_id, remote.revision, spec.gated, tuple(files))


@dataclass
class BundleResult:
    bundle: LockedBundle
    fetched: list[str] = field(default_factory=list)
    fetched_bytes: int = 0
    places: dict[str, Path] = field(default_factory=dict)  # where each file was verified


def _gb(n: int) -> str:
    return f"{n / 1e9:.2f} GB"


def fetch_bundle(
    spec: BundleSpec,
    lock: ModelLock,
    save_lock: Callable[[], object],
    bundle_dir: Path,
    hub: HubClient,
    *,
    log: Callable[[str], None] = print,
    disk_free: Callable[[Path], int] = lambda p: shutil.disk_usage(p).free,
    found: Callable[[LockedFile], Path] | None = None,
    progress: Callable[[dict], None] | None = None,
) -> BundleResult:
    """Make ``bundle_dir`` hold exactly-verified bytes for every file of ``spec``. ``found``: where a
    file is now (its place in the layout, or an old layout's); a missing file is fetched into its place.
    ``progress``: told when a file starts downloading (with its staging folder), is verified and is in place."""
    locked = lock.bundles.get(spec.name)
    if locked is None or not locked.covers(spec):
        revision = spec.revision
        if revision is None and locked is not None and locked.repository == spec.repo_id:
            revision = locked.revision
        remote = hub.resolve(spec, revision)
        locked = lock_from_remote(spec, remote, locked)
        lock.bundles[spec.name] = locked
        save_lock()
        log(f"[models] {spec.name}: resolved {spec.repo_id}@{locked.revision} from Hub metadata")

    def mark_verified(item: LockedFile) -> None:
        nonlocal locked
        if item.verification != VERIFIED:
            locked = locked.with_verified(item.path)
            lock.bundles[spec.name] = locked
            save_lock()

    bundle_dir.mkdir(parents=True, exist_ok=True)
    to_fetch: list[LockedFile] = []
    result_places: dict[str, Path] = {}
    for item in locked.files:
        # A file verified where an earlier layout put it is kept there (never fetched again, never moved).
        path = found(item) if found is not None else local_path(bundle_dir, item, spec)
        problem = check_file(path, item)
        if problem is None:
            log(f"[models] {spec.name}: {item.path} verified ({item.bytes} bytes)")
            mark_verified(item)
            result_places[item.path] = path
            continue
        if problem != "absent":
            log(f"[models] {spec.name}: {item.path} is corrupt ({problem}); removing it")
            path.unlink()
        to_fetch.append(item)

    result = BundleResult(locked, places=result_places)
    if not to_fetch:
        return result

    if spec.gated:
        hub.check_access(spec)
    needed = sum(item.bytes for item in to_fetch)  # a stopped download's partial file is never reused
    free = disk_free(bundle_dir)
    if free < needed + DISK_MARGIN_BYTES:
        raise InsufficientDiskSpaceError(
            f"not enough free disk space in {bundle_dir}: {_gb(needed)} still to download plus a "
            f"{_gb(DISK_MARGIN_BYTES)} margin, but only {_gb(free)} free. Free space and rerun."
        )

    staging = staging_dir(bundle_dir)
    for item in to_fetch:
        log(f"[models] {spec.name}: downloading {item.path} ({_gb(item.bytes)})")
        clear_staging(bundle_dir)
        staged = local_path(staging, item)  # the Hub library writes the repository path under its local folder
        if progress is not None:
            progress({"event": "downloading", "bundle": spec.name, "path": item.path, "bytes": item.bytes,
                      "staging": str(staging)})  # fmt: skip
        try:
            hub.download(spec, locked.revision, item.path, staging)
        except ModelAssetError:
            clear_staging(bundle_dir)
            raise
        except OSError as exc:  # a hub client that does not translate its errors
            clear_staging(bundle_dir)
            if exc.errno == errno.ENOSPC:
                raise InsufficientDiskSpaceError(f"{spec.repo_id}/{item.path}: the disk filled up") from None
            raise ModelNetworkError(f"{spec.repo_id}/{item.path}: {type(exc).__name__}: {exc}") from None
        if progress is not None:
            progress({"event": "verifying", "bundle": spec.name, "path": item.path, "bytes": item.bytes})
        problem = check_file(staged, item)
        if problem is not None:
            clear_staging(bundle_dir)
            raise DownloadMismatchError(
                f"{spec.repo_id}/{item.path}: downloaded bytes do not match Hub metadata ({problem}); "
                "the file was removed, rerun to fetch it again."
            )
        path = local_path(bundle_dir, item, spec)
        place_verified(staged, path)
        clear_staging(bundle_dir)
        log(f"[models] {spec.name}: {item.path} downloaded and verified")
        if progress is not None:
            progress({"event": "verified", "bundle": spec.name, "path": item.path, "bytes": item.bytes})
        mark_verified(item)
        result.places[item.path] = path
        result.fetched.append(item.path)
        result.fetched_bytes += item.bytes
    result.bundle = locked
    return result


def run_fetch(
    specs: list[BundleSpec],
    *,
    lock_path: Path,
    downloaded_root: Path,
    manifest_path: Path,
    hub: HubClient,
    log: Callable[[str], None] = print,
    error: Callable[[str], None] = print,
    disk_free: Callable[[Path], int] = lambda p: shutil.disk_usage(p).free,
    required: bool = False,
    progress: Callable[[dict], None] | None = None,
    failed: Callable[[BundleSpec, ModelAssetError], None] | None = None,
) -> int:
    """Fetch and verify each bundle independently; a failing bundle never blocks another. An optional bundle's
    failure (the duration head) is reported as a warning and does not change the exit code, unless ``required``
    (an operation that needs every named bundle: the Cast's training). ``progress``: :func:`fetch_bundle`'s;
    ``failed``: told each bundle's failure."""
    lock = ModelLock.load(lock_path)
    manifest = read_bundle_manifest(manifest_path)
    codes: list[int] = []
    for spec in specs:
        bundle_dir = downloaded_root.joinpath(*spec.directory.split("/"))  # a target folder
        records = {f.get("path"): f for f in (manifest.get(spec.name) or {}).get("files", [])}

        def found(item: LockedFile, spec: BundleSpec = spec, records: dict = records) -> Path:
            return local_file(downloaded_root, spec, item.path, records.get(item.path))

        try:
            result = fetch_bundle(spec, lock, lambda: lock.save(lock_path), bundle_dir, hub, log=log,
                                  disk_free=disk_free, found=found, progress=progress)  # fmt: skip
        except ModelAssetError as exc:
            manifest.pop(spec.name, None)
            if failed is not None:
                failed(spec, exc)
            if spec.optional and not required:  # reported, but the app runs without it (its documented fallback)
                error(f"[models] {spec.name}: WARNING (optional, the app runs without it): {exc}")
                continue
            error(f"[models] {spec.name}: ERROR: {exc}")
            codes.append(exc.exit_code)
            continue
        bundle = result.bundle
        stamp = datetime.now(UTC).isoformat(timespec="seconds")
        manifest[spec.name] = resolved_entry(spec.name, bundle, bundle_dir, stamp, result.places)
        total = sum(f.bytes for f in bundle.files)
        log(
            f"[models] {spec.name}: bundle {bundle.bundle_id} verified ({len(bundle.files)} files, "
            f"{total} bytes); downloaded {len(result.fetched)} files ({result.fetched_bytes} bytes)"
        )
    write_bundle_manifest(manifest_path, manifest)
    return max(codes, default=EXIT_OK)
