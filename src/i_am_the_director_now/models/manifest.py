"""Model bundle specifications, the tracked ``models.lock.json`` and the resolved manifest.

Two bundles stay distinct: the GPU LTX bundle and the CPU director bundle. Each names
exactly the files the application needs (``docs/dependency-pins.json`` "weights").

``models.lock.json`` (tracked) records, per bundle, the Hugging Face repository, the full
commit revision and per-file bytes and SHA-256 from Hub metadata. A file's
``verification`` is ``verified`` only after those values were confirmed against the
downloaded bytes; until then it is ``metadata-only``.

The resolved bundle manifest (``.local/models/bundles.json``, read-only, never tracked)
lists only bundles whose every file was verified on this machine.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from typing import Any

LOCK_SCHEMA = "i-am-the-director-now.models.v1"
MANIFEST_SCHEMA = "i-am-the-director-now.bundles.v1"
VERIFIED = "verified"
METADATA_ONLY = "metadata-only"
VERIFICATION_LEGEND = {
    VERIFIED: "Hub metadata bytes and SHA-256 were confirmed against the downloaded bytes.",
    METADATA_ONLY: "Values come from Hub metadata only; the bytes have not been verified.",
}

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")


class ModelLockError(ValueError):
    """``models.lock.json`` is malformed or inconsistent."""


@dataclass(frozen=True)
class BundleSpec:
    """One model bundle: an exact set of files from one Hugging Face repository."""

    name: str  # lock key and directory under .local/models/downloaded/
    label: str  # bundle identity prefix
    repo_id: str
    revision: str | None  # pinned full commit, or None: resolve once, then the lock pins it
    files: tuple[str, ...]
    gated: bool = False
    # Post-S13 D6: an optional bundle is fetched like the others, but the app runs without it (a documented fallback);
    # the doctor reports it as a WARN, never a FAIL.
    optional: bool = False

    def __post_init__(self) -> None:
        if self.revision is not None and not COMMIT_RE.match(self.revision):
            raise ValueError(f"{self.name}: revision must be a full commit SHA: {self.revision}")
        if not self.files or len(set(self.files)) != len(self.files):
            raise ValueError(f"{self.name}: files must be a non-empty set")
        for path in self.files:
            pure = PurePosixPath(path)
            if pure.is_absolute() or "\\" in path or path != pure.as_posix() or ".." in pure.parts:
                raise ValueError(f"{self.name}: unsafe repository path {path!r}")

    @property
    def url(self) -> str:
        return f"https://huggingface.co/{self.repo_id}"


DIRECTOR = BundleSpec(
    name="director",
    label="director",
    repo_id="unsloth/gemma-4-E2B-it-GGUF",
    revision="0314792d7f1f7e229411f620751375812bb9faf2",
    files=("gemma-4-E2B-it-UD-Q4_K_XL.gguf", "mmproj-F16.gguf"),
)

LTX = BundleSpec(
    name="ltx",
    label="ltx25-distilled",
    repo_id="Lightricks/LTX-2.5",
    revision=None,
    files=(
        "diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors",
        "text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors",
        "vae/ltx-2.5-video-vae-conv-bf16.safetensors",
        "vae/ltx-2.5-audio-vae-bf16.safetensors",
        "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors",
    ),
    gated=True,
)

# Post-S13 D6: the official LTX-2.5 duration head (upstream ``ltx_core.duration_head``), a 3.8 MB model patch of the
# LTX bundle's own revision that predicts a segment's length from its encoded prompt. Optional: without it every
# segment renders the fallback length (``recipe.LENGTH_FALLBACK_FRAMES``) and records why. Its own bundle (not a sixth
# LTX file) so that the LTX bundle, its identity and every scene's bundle id stay exactly as they were.
DURATION_HEAD = BundleSpec(
    name="duration-head",
    label="ltx25-duration-head",
    repo_id="Lightricks/LTX-2.5",
    revision="49b093a39c19169a8a81721dcc541e07e945232f",
    files=("model_patches/ltx-2.5-duration-head-bf16.safetensors",),
    gated=True,
    optional=True,
)

# Post-S13 C2c: BiRefNet (ZhengPeng7/BiRefNet, MIT), the person segmentation of the LoRA training's background step
# (``models/birefnet.py``, ``training/backgrounds.py``). Only the weights are fetched: the repository's own model code
# is not executed; a reviewed copy is vendored (``vendored/birefnet.py``). Optional: without it a training keeps the
# photos' backgrounds and records why.
BIREFNET = BundleSpec(
    name="birefnet",
    label="birefnet",
    repo_id="ZhengPeng7/BiRefNet",
    revision="e2bf8e4460fc8fa32bba5ea4d94b3233d367b0e4",
    files=("model.safetensors",),
    optional=True,
)

# Processing order: the small, ungated director bundle first.
BUNDLE_SPECS: dict[str, BundleSpec] = {spec.name: spec for spec in (DIRECTOR, LTX, DURATION_HEAD, BIREFNET)}


def bundle_id(label: str, revision: str) -> str:
    return f"{label}@{revision[:12]}"


@dataclass(frozen=True)
class LockedFile:
    path: str
    bytes: int
    sha256: str
    verification: str = METADATA_ONLY

    def to_json(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "bytes": self.bytes,
            "sha256": self.sha256,
            "verification": self.verification,
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> LockedFile:
        try:
            item = cls(str(data["path"]), data["bytes"], str(data["sha256"]), str(data["verification"]))
        except KeyError as exc:
            raise ModelLockError(f"lock file entry lacks {exc}") from None
        if not isinstance(item.bytes, int) or isinstance(item.bytes, bool) or item.bytes <= 0:
            raise ModelLockError(f"{item.path}: bytes must be a positive integer")
        if not SHA256_RE.match(item.sha256):
            raise ModelLockError(f"{item.path}: sha256 must be 64 lowercase hex digits")
        if item.verification not in VERIFICATION_LEGEND:
            raise ModelLockError(f"{item.path}: unknown verification {item.verification!r}")
        return item


@dataclass(frozen=True)
class LockedBundle:
    label: str
    repository: str
    revision: str
    gated: bool
    files: tuple[LockedFile, ...]

    @property
    def bundle_id(self) -> str:
        return bundle_id(self.label, self.revision)

    @property
    def fully_verified(self) -> bool:
        return all(f.verification == VERIFIED for f in self.files)

    def covers(self, spec: BundleSpec) -> bool:
        """True when this entry pins exactly the spec's repository, revision and files."""
        return (
            self.repository == spec.repo_id
            and self.label == spec.label
            and spec.revision in (None, self.revision)
            and tuple(f.path for f in self.files) == spec.files
        )

    def with_verified(self, path: str) -> LockedBundle:
        files = tuple(replace(f, verification=VERIFIED) if f.path == path else f for f in self.files)
        return replace(self, files=files)

    def to_json(self) -> dict[str, Any]:
        return {
            "bundle_id": self.bundle_id,
            "label": self.label,
            "repository": self.repository,
            "revision": self.revision,
            "gated": self.gated,
            "files": [f.to_json() for f in self.files],
        }

    @classmethod
    def from_json(cls, name: str, data: dict[str, Any]) -> LockedBundle:
        try:
            bundle = cls(
                label=str(data["label"]),
                repository=str(data["repository"]),
                revision=str(data["revision"]),
                gated=bool(data["gated"]),
                files=tuple(LockedFile.from_json(f) for f in data["files"]),
            )
        except KeyError as exc:
            raise ModelLockError(f"lock bundle {name!r} lacks {exc}") from None
        if not COMMIT_RE.match(bundle.revision):
            raise ModelLockError(f"lock bundle {name!r}: revision must be a full commit SHA")
        if data.get("bundle_id") not in (None, bundle.bundle_id):
            raise ModelLockError(f"lock bundle {name!r}: bundle_id does not match label@revision")
        return bundle


@dataclass
class ModelLock:
    bundles: dict[str, LockedBundle]

    @classmethod
    def load(cls, path: Path) -> ModelLock:
        if not path.is_file():
            return cls({})
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("schema") != LOCK_SCHEMA:
            raise ModelLockError(f"{path}: schema must be {LOCK_SCHEMA!r}")
        return cls({name: LockedBundle.from_json(name, b) for name, b in data.get("bundles", {}).items()})

    def render(self) -> str:
        ordered = [n for n in BUNDLE_SPECS if n in self.bundles] + sorted(
            n for n in self.bundles if n not in BUNDLE_SPECS
        )
        data = {
            "schema": LOCK_SCHEMA,
            "verification_legend": VERIFICATION_LEGEND,
            "bundles": {name: self.bundles[name].to_json() for name in ordered},
        }
        return json.dumps(data, indent=2) + "\n"

    def save(self, path: Path) -> bool:
        """Write the lock if its content changed; returns whether it was written."""
        text = self.render()
        if path.is_file() and path.read_text(encoding="utf-8") == text:
            return False
        tmp = path.with_name(path.name + ".tmp")
        with open(tmp, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
        os.replace(tmp, path)
        return True


def files_digest(files: tuple[LockedFile, ...]) -> str:
    canonical = json.dumps([[f.path, f.bytes, f.sha256] for f in files], separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def resolved_entry(name: str, bundle: LockedBundle, root: Path, verified_at: str) -> dict[str, Any]:
    """One bundle's record in the resolved manifest; every file must be verified."""
    if not bundle.fully_verified:
        raise ValueError(f"bundle {name!r} has unverified files")
    return {
        "bundle_id": bundle.bundle_id,
        "label": bundle.label,
        "repository": bundle.repository,
        "revision": bundle.revision,
        "root": str(root),
        "files_digest": files_digest(bundle.files),
        "verified_at": verified_at,
        "files": [
            {"path": f.path, "local_path": str(root.joinpath(*f.path.split("/"))), "bytes": f.bytes, "sha256": f.sha256}
            for f in bundle.files
        ],
    }


def read_bundle_manifest(path: Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema") != MANIFEST_SCHEMA:
        raise ValueError(f"{path}: schema must be {MANIFEST_SCHEMA!r}")
    return dict(data.get("bundles", {}))


def write_bundle_manifest(path: Path, bundles: dict[str, dict[str, Any]]) -> None:
    """Atomically replace the manifest and leave it read-only."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps({"schema": MANIFEST_SCHEMA, "bundles": bundles}, indent=2) + "\n"
    tmp = path.with_name(path.name + ".tmp")
    if tmp.exists():
        os.chmod(tmp, stat.S_IREAD | stat.S_IWRITE)
    with open(tmp, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    if path.exists():
        os.chmod(path, stat.S_IREAD | stat.S_IWRITE)
    os.replace(tmp, path)
    os.chmod(path, stat.S_IREAD)
