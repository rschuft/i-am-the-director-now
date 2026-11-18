"""Resolve verified model bundles for the runtime (S01 scope: downloaded bundles only).

The application never downloads at startup; it only reads the resolved manifest written
by ``python -m i_am_the_director_now.models fetch``. File-drop overrides arrive in S11.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from i_am_the_director_now.models.manifest import BUNDLE_SPECS, read_bundle_manifest
from i_am_the_director_now.settings import Settings


class BundleUnavailableError(RuntimeError):
    pass


@dataclass(frozen=True)
class ResolvedBundle:
    name: str
    bundle_id: str
    revision: str
    files: dict[str, Path]  # repository path -> verified local file


def resolve_bundle(settings: Settings, name: str) -> ResolvedBundle:
    if name not in BUNDLE_SPECS:
        raise KeyError(name)
    entry = read_bundle_manifest(settings.bundle_manifest_file).get(name)
    if entry is None:
        raise BundleUnavailableError(
            f"Model bundle {name!r} is not installed and verified. Run: pwsh -NoProfile -File "
            f'"{settings.repo_root / "scripts" / "bootstrap.ps1"}" -Models'
        )
    files = {f["path"]: Path(f["local_path"]) for f in entry["files"]}
    if tuple(files) != BUNDLE_SPECS[name].files:
        raise BundleUnavailableError(f"Model bundle {name!r} in the manifest does not match the required files.")
    missing = [p for p, local in files.items() if not local.is_file()]
    if missing:
        raise BundleUnavailableError(f"Model bundle {name!r} is missing {', '.join(missing)}; rerun bootstrap -Models.")
    return ResolvedBundle(name, entry["bundle_id"], entry["revision"], files)
