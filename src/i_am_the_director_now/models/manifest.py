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

from i_am_the_director_now.models import layout, training_assets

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
    # An optional bundle is fetched like the others, but the app runs without it (a documented fallback);
    # the doctor reports it as a WARN, never a FAIL.
    optional: bool = False
    # Its folder under .local/models/downloaded/ when not its name (the system image models and their
    # LoRAs live in image/<model>/ and image/<model>/lora/<name>/, models/layout.py), and whether it is fetched only
    # when named (``models fetch --bundle <name>``): large image-edit models are not part of a default fetch.
    target: str | None = None
    on_request: bool = False
    # Where a repository file goes inside ``directory`` when not at its repository path (a video model's
    # part folders: ``diffusion_models/x`` -> ``transformer/x``), and the folder U5 kept the bundle in (read as an old
    # layout, never fetched into again).
    placement: tuple[tuple[str, str], ...] = ()
    legacy: str | None = None

    def __post_init__(self) -> None:
        if self.revision is not None and not COMMIT_RE.match(self.revision):
            raise ValueError(f"{self.name}: revision must be a full commit SHA: {self.revision}")
        if not self.files or len(set(self.files)) != len(self.files):
            raise ValueError(f"{self.name}: files must be a non-empty set")
        for path in self.files:
            pure = PurePosixPath(path)
            if pure.is_absolute() or "\\" in path or path != pure.as_posix() or ".." in pure.parts:
                raise ValueError(f"{self.name}: unsafe repository path {path!r}")
        if self.target is not None:
            pure = PurePosixPath(self.target)
            if pure.is_absolute() or "\\" in self.target or self.target != pure.as_posix() or ".." in pure.parts:
                raise ValueError(f"{self.name}: unsafe target folder {self.target!r}")
        for source, local in self.placement:
            pure = PurePosixPath(local)
            if source not in self.files or pure.is_absolute() or "\\" in local or ".." in pure.parts:
                raise ValueError(f"{self.name}: bad placement {source!r} -> {local!r}")

    def local(self, path: str) -> str:
        """Where repository file ``path`` lives inside :attr:`directory` (POSIX)."""
        return dict(self.placement).get(path, path)

    @property
    def directory(self) -> str:
        """Its folder under ``.local/models/downloaded/`` (POSIX)."""
        return self.target or self.name

    @property
    def url(self) -> str:
        return f"https://huggingface.co/{self.repo_id}"


DIRECTOR = BundleSpec(
    name="director",
    label="director",
    repo_id="unsloth/gemma-4-E2B-it-GGUF",
    revision="0314792d7f1f7e229411f620751375812bb9faf2",
    files=("gemma-4-E2B-it-UD-Q4_K_XL.gguf", "mmproj-F16.gguf"),
    target="language/gemma-4-E2B",  # the system language model, original file names
    legacy="director",
)

_LTX_FILES = (
    "diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors",
    "text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors",
    "vae/ltx-2.5-video-vae-conv-bf16.safetensors",
    "vae/ltx-2.5-audio-vae-bf16.safetensors",
    "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors",
)
# The system video model is contained in downloaded/video/ltx-2.5/, one folder per loader slot (each
# repository file is exactly one part: the "with-proj" text encoder is the text_encoder slot's single checkpoint).
VIDEO_PART_SLOTS = ("transformer", "text_encoder", "video_vae", "audio_vae", "spatial_upscaler")
LTX = BundleSpec(
    name="ltx",
    label="ltx25-distilled",
    repo_id="Lightricks/LTX-2.5",
    revision=None,
    files=_LTX_FILES,
    gated=True,
    target="video/ltx-2.5",
    placement=tuple((f, f"{slot}/{PurePosixPath(f).name}") for f, slot in zip(_LTX_FILES, VIDEO_PART_SLOTS, strict=True)),
    legacy="ltx",
)

# The official LTX-2.5 duration head (upstream ``ltx_core.duration_head``), a 3.8 MB model patch of the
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

# BiRefNet (ZhengPeng7/BiRefNet, MIT), the person segmentation of the LoRA training's background step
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

# The image-edit models and LoRAs the app's maintainers fetched for the Cast's reference sheets and the
# starting images (Owner-approved; THIRD_PARTY.md), recorded here as the app's own: they live in the system tree
# (``downloaded/image/<model>/``, their LoRAs in ``lora/<name>/`` inside), never in the overrides folder. Optional and
# fetched only on request (tens of GB). Files: every file of the download but the repository's .gitattributes.
_KLEIN_FILES = (
    "LICENSE.md", "README.md", "model_index.json", "scheduler/scheduler_config.json", "text_encoder/config.json",
    "text_encoder/generation_config.json", "text_encoder/model-00001-of-00002.safetensors",
    "text_encoder/model-00002-of-00002.safetensors", "text_encoder/model.safetensors.index.json",
    "tokenizer/added_tokens.json", "tokenizer/chat_template.jinja", "tokenizer/merges.txt",
    "tokenizer/special_tokens_map.json", "tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json",
    "tokenizer/vocab.json", "transformer/config.json", "transformer/diffusion_pytorch_model.safetensors",
    "vae/config.json", "vae/diffusion_pytorch_model.safetensors",
)  # fmt: skip
_QWEN_EDIT_FILES = (
    "README.md", "model_index.json", "processor/added_tokens.json", "processor/chat_template.jinja",
    "processor/merges.txt", "processor/preprocessor_config.json", "processor/special_tokens_map.json",
    "processor/tokenizer.json", "processor/tokenizer_config.json", "processor/video_preprocessor_config.json",
    "processor/vocab.json", "scheduler/scheduler_config.json", "text_encoder/config.json",
    "text_encoder/generation_config.json", *(f"text_encoder/model-0000{i}-of-00004.safetensors" for i in range(1, 5)),
    "text_encoder/model.safetensors.index.json", "tokenizer/added_tokens.json", "tokenizer/chat_template.jinja",
    "tokenizer/merges.txt", "tokenizer/special_tokens_map.json", "tokenizer/tokenizer_config.json",
    "tokenizer/vocab.json", "transformer/config.json",
    *(f"transformer/diffusion_pytorch_model-0000{i}-of-00005.safetensors" for i in range(1, 6)),
    "transformer/diffusion_pytorch_model.safetensors.index.json", "vae/config.json",
    "vae/diffusion_pytorch_model.safetensors",
)  # fmt: skip
FLUX2_KLEIN = BundleSpec(
    name="flux2-klein-4b", label="flux2-klein-4b", repo_id="black-forest-labs/FLUX.2-klein-4B",
    revision="e7b7dc27f91deacad38e78976d1f2b499d76a294", files=_KLEIN_FILES, optional=True,
    target="image/flux2-klein-4b", on_request=True,
)  # fmt: skip
QWEN_IMAGE_EDIT = BundleSpec(
    name="qwen-image-edit-2511", label="qwen-image-edit-2511", repo_id="Qwen/Qwen-Image-Edit-2511",
    revision="6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9", files=_QWEN_EDIT_FILES, optional=True,
    target="image/qwen-image-edit-2511", on_request=True,
)  # fmt: skip
QWEN_MULTIPLE_ANGLES = BundleSpec(
    name="qwen-image-edit-2511-multiple-angles", label="qwen-image-edit-2511-multiple-angles",
    repo_id="fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA", revision="e3066224ab74263f4a5b6179cd1a3b0a15577e44",
    files=("README.md", "qwen-image-edit-2511-multiple-angles-lora.safetensors"), optional=True,
    target="image/qwen-image-edit-2511/lora/multiple-angles", on_request=True,
)  # fmt: skip
QWEN_LIGHTNING = BundleSpec(
    name="qwen-image-edit-2511-lightning", label="qwen-image-edit-2511-lightning",
    repo_id="lightx2v/Qwen-Image-Edit-2511-Lightning", revision="107d238d68b8387e32843d0b4a2e24ceb0d3ad86",
    files=("Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors",
           "Qwen-Image-Edit-2511-Lightning-8steps-V1.0-bf16.safetensors", "README.md"), optional=True,
    target="image/qwen-image-edit-2511/lora/lightning", on_request=True,
)  # fmt: skip
# (Owner-approved 2026-11-25, Apache-2.0): fal's green-border outpainting LoRA for FLUX.2 [klein] 4B, Fit's
# outpaint path (``imagegen/start_jobs.py``). Only the weights file: the repository's README is a plain Git file (no
# LFS SHA-256 to verify it by). Its role (outpaint) is read from its file name (``imagegen/detect.py`` OUTPAINT_NAME).
FLUX2_KLEIN_OUTPAINT = BundleSpec(
    name="flux2-klein-4b-outpaint", label="flux2-klein-4b-outpaint", repo_id="fal/flux-2-klein-4B-outpaint-lora",
    revision="b11770ac6a3cf9325dcf81742c12b1c4e257880f", files=("flux-outpaint-lora.safetensors",), optional=True,
    target="image/flux2-klein-4b/lora/outpaint", on_request=True,
)  # fmt: skip
IMAGE_SPECS = (FLUX2_KLEIN, QWEN_IMAGE_EDIT, QWEN_MULTIPLE_ANGLES, QWEN_LIGHTNING, FLUX2_KLEIN_OUTPAINT)

# The system video model's LoRAs the maintainers fetched (Owner-approved, THIRD_PARTY.md), recorded as the
# app's own in downloaded/video/ltx-2.5/lora/<name>/: Ingredients (I7, reference sheet) and Licon MSR V2 (I5, reference
# adapter). Optional and fetched only on request; their kind is read from the file's header (models/lora.py).
LTX_INGREDIENTS = BundleSpec(
    name="ic-lora-ingredients", label="ltx25-ic-lora-ingredients", repo_id="Lightricks/LTX-2.5-22b-IC-LoRA-Ingredients",
    revision="5f83f6f7e5e6cd6eadfade02a57f03b9212d6434", files=("ltx-2.5-22b-ic-lora-ingredients-0.9.safetensors",),
    gated=True, optional=True, target="video/ltx-2.5/lora/ic-lora-ingredients", on_request=True,
)  # fmt: skip
LTX_LICON = BundleSpec(
    name="licon-msr-v2", label="ltx25-licon-msr-v2", repo_id="LiconStudio/LTX-2.5-Multiple-Subject-Reference",
    revision="aa19b48f845995525d8ace60cdc89b842e951ce6", files=("LTX-2.5-Licon-MSR-V2.safetensors",), optional=True,
    target="video/ltx-2.5/lora/licon-msr-v2", on_request=True,
)  # fmt: skip
VIDEO_LORA_SPECS = (LTX_INGREDIENTS, LTX_LICON)

# The LTX-2.5 dev transformer the Cast trains actor LoRAs from (``models/training_assets.py`` pins it and verifies it
# before a training): 42 GB, gated like LTX-2.5, fetched only on request into the system video model's training folder
# (``layout.training_dir``), never a render part. Before W10 it was placed by hand; the file, revision, size and
# SHA-256 are the training pin's, so a file placed by hand is the same file.
LTX_DEV_TRANSFORMER = BundleSpec(
    name="ltx-dev-transformer", label="ltx25-dev-transformer", repo_id=training_assets.REPOSITORY,
    revision=training_assets.DEV_TRANSFORMER.revision, files=(training_assets.DEV_TRANSFORMER.path,), gated=True,
    optional=True, target=f"{layout.VIDEO}/{layout.TRAINING_BASE}/{layout.TRAINING}", on_request=True,
)  # fmt: skip
TRAINING_SPECS = (LTX_DEV_TRANSFORMER,)

# S14 (the Owner, 2026-11-28: "supporting nvfp4 seems wise if we want efficient memory usage to be an option"; he
# approved downloading it through the app): the official distilled transformer in NVFP4, 18.7 GB, from the LTX bundle's
# own revision. Optional and fetched only when the Owner asks for it in Settings > Models; it lands in the system
# model's transformer folder beside the BF16 file, so the transformer's picker offers it. Never the default: the BF16
# file stays first among the system files, and nothing downloads it on its own. Kept 4-bit in memory and dequantized
# at use (``inference/nvfp4.py``). No dev NVFP4 file exists: training keeps its dev transformer.
LTX_NVFP4_TRANSFORMER_FILE = "diffusion_models/ltx-2.5-22b-distilled-transformer-nvfp4.safetensors"
LTX_NVFP4_TRANSFORMER = BundleSpec(
    name="ltx-nvfp4-transformer", label="ltx25-distilled-nvfp4", repo_id="Lightricks/LTX-2.5",
    revision="49b093a39c19169a8a81721dcc541e07e945232f", files=(LTX_NVFP4_TRANSFORMER_FILE,), gated=True,
    optional=True, target="video/ltx-2.5", on_request=True,
    placement=((LTX_NVFP4_TRANSFORMER_FILE, f"transformer/{PurePosixPath(LTX_NVFP4_TRANSFORMER_FILE).name}"),),
)  # fmt: skip
VIDEO_OPTION_SPECS = (LTX_NVFP4_TRANSFORMER,)

# Processing order: the small, ungated director bundle first.
BUNDLE_SPECS: dict[str, BundleSpec] = {
    spec.name: spec
    for spec in (DIRECTOR, LTX, DURATION_HEAD, BIREFNET, *IMAGE_SPECS, *VIDEO_LORA_SPECS, *TRAINING_SPECS,
                 *VIDEO_OPTION_SPECS)
}

# How a user-facing text says a missing system model is fetched (the app's own bundle, never a file the
# Owner places by hand; the app never downloads at runtime).
FETCH_COMMAND = ".venv\\Scripts\\python.exe -I -m i_am_the_director_now.models fetch"
GATED_NOTE = "gated: accept its license on Hugging Face and log in with hf auth login first"


def fetch_command(*specs: BundleSpec) -> str:
    """The fetch CLI naming ``specs`` (``--bundle`` is repeatable)."""
    return " ".join((FETCH_COMMAND, *(f"--bundle {spec.name}" for spec in specs)))


def downloaded_place(spec: BundleSpec) -> str:
    """Where ``spec``'s files go, as the page shows it (``.local\\models\\downloaded\\<its folder>\\``)."""
    return layout.place(layout.SYSTEM, *spec.directory.split("/"))


def system_download_note(label: str, spec: BundleSpec) -> str:
    """``<label> is a system download: fetch it with <command> (it goes into <folder>)``."""
    gated = f" ({GATED_NOTE})" if spec.gated else ""
    return (f"{label} is a system download{gated}: fetch it with {fetch_command(spec)} "
            f"(it goes into {downloaded_place(spec)})")


def local_file(downloaded_root: Path, spec: BundleSpec, path: str, record: dict[str, Any] | None = None) -> Path:
    """Where repository file ``path`` of ``spec`` is on this machine: its place in the layout, else the
    place the verified manifest recorded, else U5's folder (``downloaded/<name>/<path>``, an old layout that keeps
    working); the layout's place when it is nowhere."""
    canonical = Path(downloaded_root).joinpath(*spec.directory.split("/"), *spec.local(path).split("/"))
    candidates = [canonical]
    if record is not None and record.get("local_path"):
        candidates.append(Path(record["local_path"]))
    if spec.legacy is not None:
        candidates.append(Path(downloaded_root).joinpath(spec.legacy, *path.split("/")))
    return next((c for c in candidates if c.is_file()), canonical)


def legacy_place(downloaded_root: Path, spec: BundleSpec, local: Path) -> bool:
    """Whether ``local`` is a file of ``spec`` in U5's old folder (flagged "move to")."""
    if spec.legacy is None:
        return False
    try:
        Path(local).relative_to(Path(downloaded_root) / spec.legacy)
    except ValueError:
        return False
    return True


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
            "bundles": {name: _with_places(name, self.bundles[name].to_json()) for name in ordered},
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


def _with_places(name: str, data: dict[str, Any]) -> dict[str, Any]:
    """A lock entry with where its files live under ``.local/models/downloaded/`` (``target`` and each
    file's ``local``; informational, derived from :data:`BUNDLE_SPECS`)."""
    spec = BUNDLE_SPECS.get(name)
    if spec is None or spec.target is None:
        return data
    files = [{**f, "local": spec.local(f["path"])} if spec.local(f["path"]) != f["path"] else f for f in data["files"]]
    head = {k: v for k, v in data.items() if k != "files"}
    return {**head, "target": spec.target, "files": files}


def files_digest(files: tuple[LockedFile, ...]) -> str:
    canonical = json.dumps([[f.path, f.bytes, f.sha256] for f in files], separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def resolved_entry(name: str, bundle: LockedBundle, root: Path, verified_at: str,
                   locals_: dict[str, Path] | None = None) -> dict[str, Any]:  # fmt: skip
    """One bundle's record in the resolved manifest; every file must be verified. ``locals_``: where a
    file was verified when not at its place in the layout (an old layout kept as it is)."""
    locals_ = locals_ or {}
    if not bundle.fully_verified:
        raise ValueError(f"bundle {name!r} has unverified files")
    spec = BUNDLE_SPECS.get(name)
    place = (lambda p: root.joinpath(*spec.local(p).split("/"))) if spec is not None else \
        (lambda p: root.joinpath(*p.split("/")))  # fmt: skip
    return {
        "bundle_id": bundle.bundle_id,
        "label": bundle.label,
        "repository": bundle.repository,
        "revision": bundle.revision,
        "root": str(root),
        "files_digest": files_digest(bundle.files),
        "verified_at": verified_at,
        "files": [
            {"path": f.path, "local_path": str(locals_.get(f.path) or place(f.path)), "bytes": f.bytes, "sha256": f.sha256}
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
