"""File-drop model overrides (S11): slots, header-only validation, file identity and bundle ids.

Layout: ``.local\\models\\overrides\\<slot>\\``; the folder name is the slot's role.

======================  =====================================================================
Slot                    Holds
======================  =====================================================================
``director\\``           ``model.gguf`` + ``mmproj.gguf`` (+ optional ``manifest.toml``): a Gemma 4
                        E2B-compatible multimodal GGUF and its matching vision projector
``transformer\\``        one LTX-2.5 distilled transformer ``.safetensors`` (+ optional manifest)
``text_encoder\\``       one LTX-2.5 Gemma text encoder ``.safetensors`` (+ optional manifest)
``video_vae\\``          one LTX-2.5 video VAE ``.safetensors`` (+ optional manifest)
``audio_vae\\``          one LTX-2.5 audio VAE ``.safetensors`` (+ optional manifest)
``spatial_upscaler\\``   one LTX-2.5 x2 latent spatial upscaler ``.safetensors`` (+ optional manifest)
``lora\\``               launch-time LoRAs (I3): one folder per LoRA, ``lora\\<id>\\`` with one
                        ``.safetensors`` + ``manifest.toml``; validated here (:mod:`.lora`) and
                        fused into the transformer at its RAM fill (``inference.lora_fuse``)
``image\\``              post-S13 L1c: image-edit models for the Cast's reference sheets, one
                        folder each, detected by ``imagegen.detect`` (in no bundle; nothing
                        is adopted here)
======================  =====================================================================

Rules. Overrides are read once, at launch (:func:`select_bundle`); nothing reloads them while the
app runs. A slot adopts its override only when it holds exactly the files above and every check
passes; otherwise the slot is ``rejected`` with a reason and keeps the verified downloaded
default (``.local\\models\\downloaded``, never modified). An empty or absent slot folder means
"use the default".

* LTX slots: the file must be a complete safetensors checkpoint that DECODES to the default
  component's tensor names, shapes and dtypes (read from both headers plus the tiny ComfyUI
  ``comfy_quant`` configs; no weights are loaded). The ``transformer\\`` and ``text_encoder\\``
  slots accept every format of the decoder table in :mod:`.weight_formats` (native, float casts,
  plain/scaled FP8, ComfyUI INT8), which the pipeline reads directly through a decode stage
  (``inference.weight_decode``); the other LTX slots take the default's own dtypes only. A
  wrong-role file (an audio VAE in ``video_vae\\``), a GGUF (deferred), a format outside the table
  and a truncated/partial file are refused; the slot report names the detected format.
* Director slot: both files must be complete GGUF; ``model.gguf`` must have the default's
  architecture and structure (``gemma4``: block count, embedding width, attention heads,
  per-layer input width, shared KV layers), the same tokenizer model and vocabulary size and a
  chat template; ``mmproj.gguf`` must be a CLIP vision projector of the default's projector type
  whose projection width equals the model's embedding width. The final word is the director's
  real image-grounded startup probe (``steering.director.start_director_service``): if it fails,
  the director starts on the default instead.
* ``IATDN_DISABLE_OVERRIDES`` (:func:`disabled_slots`) makes a launch ignore override slots while
  their files stay in place (testing against the defaults): ``1``/``true``/``all`` ignores every
  slot, a comma-separated list of slot names (``director``, ``transformer,text_encoder``) only
  those; unset, empty, ``0`` or ``false`` is normal behaviour, anything else a startup error. An
  ignored slot is reported ``disabled`` and its files are neither hashed nor opened: the bundle
  id is exactly the one of an empty slot.
* The ``transformer`` slot is opt-in (the Owner's decision of 2026-11-23: the official LTX transformer
  is the default video transformer for every scene). Its override is adopted only when the launch
  sets ``IATDN_USE_TRANSFORMER_OVERRIDE=1`` ("use my transformer override",
  :func:`transformer_override_opted_in`); otherwise the slot is reported ``disabled`` with
  :data:`NOT_OPTED_IN_REASON`, never hashed or opened, and the bundle uses the downloaded
  transformer. Every other slot (the text encoder included) is adopted as before.
* ``manifest.toml`` is optional provenance. It is validated when present (unknown keys, a wrong
  family/format or another recipe id reject the slot) and can never make a structurally
  different file acceptable.

Identity. Each effective bundle id is ``<label>@<12 hex>``: the SHA-256 of a canonical JSON
identity - every selected file's role, source (default/override), relative path, byte size and
SHA-256 (and, for a file decoded at load, its format descriptor and the decoder version), plus
the LTX upstream commit, recipe id and quantization policy (GPU) or the llama.cpp build
(director). A file read as it is stored adds nothing, so default bundle ids do not change. Each
loaded LoRA (I3) adds its folder id, relative path, byte size, SHA-256, strength, kind, format and
fuse-rule id; with no LoRA loaded nothing is added, so the ids stay those of an empty LoRA slot.
Default files use the SHA-256 verified at download; override files
are hashed once and cached by (path, size, mtime) in ``.local\\cache\\model-hashes.json``, so a
restart does not rehash them.
"""

from __future__ import annotations

import hashlib
import json
import os
import tomllib
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from i_am_the_director_now.inference import recipe
from i_am_the_director_now.models.formats import (
    FormatError,
    GgufHeader,
    SafetensorsHeader,
    read_gguf_header,
    read_safetensors_header,
    sniff,
)
from i_am_the_director_now.models.lora import (
    LORA_DIR_ENV,
    LORA_SLOT,
    LoraIdentity,
    lora_dir,
    select_loras,
    transformer_model_keys,
)
from i_am_the_director_now.models.manifest import DIRECTOR, LTX
from i_am_the_director_now.models.weight_formats import DECODER_VERSION, UnsupportedFormat, WeightFormat, detect_file

DIRECTOR_SLOT = "director"
# LTX slot -> the default component's repository path (manifest.LTX.files order).
LTX_SLOTS: dict[str, str] = dict(
    zip(("transformer", "text_encoder", "video_vae", "audio_vae", "spatial_upscaler"), LTX.files, strict=True)
)
SLOTS = (DIRECTOR_SLOT, *LTX_SLOTS, LORA_SLOT)
# Post-S13 L1c: the image-edit models for the Cast's reference sheets (``imagegen/detect.py``). Not part of any
# bundle and never adopted here: known, so it is not reported as an unknown folder.
IMAGE_SLOT = "image"
KNOWN_FOLDERS = (*SLOTS, IMAGE_SLOT)
DECODED_SLOTS = ("transformer", "text_encoder")  # slots whose override may be decoded at load
NATIVE_FORMAT = "native"
DIRECTOR_MODEL_NAME = "model.gguf"
DIRECTOR_MMPROJ_NAME = "mmproj.gguf"
DIRECTOR_PARTS = {DIRECTOR_MODEL_NAME: DIRECTOR.files[0], DIRECTOR_MMPROJ_NAME: DIRECTOR.files[1]}
MANIFEST_NAME = "manifest.toml"
PARTIAL_SUFFIXES = (".part", ".partial", ".tmp", ".crdownload", ".download", ".incomplete", ".aria2")

SELECTED, REJECTED, DISABLED = "selected", "rejected", "disabled"
DISABLE_ENV = "IATDN_DISABLE_OVERRIDES"
DISABLED_REASON = f"disabled by {DISABLE_ENV}"
_DISABLE_ALL = ("1", "true", "all")
_DISABLE_NONE = ("", "0", "false")
# Post-S13 (Owner decision 2026-11-23): the transformer override is used only when the launch opts in.
TRANSFORMER_OPT_IN_ENV = "IATDN_USE_TRANSFORMER_OVERRIDE"
OPT_IN_SLOT = "transformer"
NOT_OPTED_IN_REASON = ("not used: the official LTX transformer is the default; to use my transformer override, set "
                       f"{TRANSFORMER_OPT_IN_ENV}=1 before starting the app")  # fmt: skip
OFFICIAL_REASON = "not used in this bundle: it renders on the official LTX transformer (Ingredients)"
_ON, _OFF = ("1", "true", "yes", "on"), ("", "0", "false", "no", "off")
DEFAULT, OVERRIDE = "default", "override"

HASH_CACHE_SCHEMA = "i-am-the-director-now.model-hashes.v1"
_BLOCK = 8 << 20

# Director structure keys that must equal the default model's (``<arch>.`` prefixed).
_DIRECTOR_STRUCTURE = (
    "block_count",
    "embedding_length",
    "attention.head_count",
    "attention.head_count_kv",
    "embedding_length_per_layer_input",
    "attention.shared_kv_layers",
)
_PROJECTOR_STRUCTURE = (
    "clip.vision.projector_type",
    "clip.vision.projection_dim",
    "clip.vision.embedding_length",
    "clip.vision.block_count",
    "clip.vision.patch_size",
)
_LTX_MANIFEST_KEYS = {"base_model", "recipe_id", "source", "notes"}
_DIRECTOR_MANIFEST_KEYS = {"family", "base_model", "model_format", "modalities", "projector_source", "quantization",
                           "source", "notes"}  # fmt: skip
DIRECTOR_FAMILY = "gemma4-e2b"


class SlotRejected(ValueError):
    """An override slot cannot be adopted; the message is the user-facing reason."""


class OverrideSettingError(ValueError):
    """``IATDN_DISABLE_OVERRIDES`` holds a value that names no slot (a startup error, never ignored)."""


def disabled_slots(environ: Any = None) -> frozenset[str]:
    """The override slots this launch ignores, from ``IATDN_DISABLE_OVERRIDES`` (default: ``os.environ``).

    Raises :class:`OverrideSettingError` for an unknown slot name or value: a mistyped test switch
    must not silently run with other models than intended.
    """
    raw = (os.environ if environ is None else environ).get(DISABLE_ENV, "")
    value = raw.strip().lower()
    if value in _DISABLE_NONE:
        return frozenset()
    if value in _DISABLE_ALL:
        return frozenset(SLOTS)
    names = [part.strip() for part in value.split(",")]
    unknown = [n for n in names if n not in SLOTS]
    if unknown or not any(names):
        bad = ", ".join(repr(n) for n in unknown) or repr(raw)
        raise OverrideSettingError(
            f"{DISABLE_ENV}={raw!r}: unknown slot or value {bad}. Use 1, true or all (every slot), "
            f"0, false or empty (none), or a comma-separated list of slots: {', '.join(SLOTS)}"
        )
    return frozenset(names)


def transformer_override_opted_in(environ: Any = None) -> bool:
    """Whether this launch uses the ``transformer`` slot's override (``IATDN_USE_TRANSFORMER_OVERRIDE``; default:
    ``os.environ``). Unset, empty, ``0``/``false``/``no``/``off``: no (the official transformer); ``1``/``true``/``yes``/
    ``on``: yes. Anything else raises :class:`OverrideSettingError` (a startup error, never ignored)."""
    raw = (os.environ if environ is None else environ).get(TRANSFORMER_OPT_IN_ENV, "")
    value = raw.strip().lower()
    if value in _ON:
        return True
    if value in _OFF:
        return False
    raise OverrideSettingError(f"{TRANSFORMER_OPT_IN_ENV}={raw!r}: use 1 (use my transformer override) or 0 / empty "
                               "(the official transformer, the default)")  # fmt: skip


def opt_in_setting(opted_in: bool) -> str:
    """The canonical ``IATDN_USE_TRANSFORMER_OVERRIDE`` value for a child process."""
    return "1" if opted_in else "0"


def disabled_setting(slots: frozenset[str]) -> str:
    """The canonical ``IATDN_DISABLE_OVERRIDES`` value for ``slots`` ("" = none), e.g. for a child process."""
    return ",".join(s for s in SLOTS if s in slots)


# --- reports -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class FileIdentity:
    role: str  # the default component's repository path this file serves as
    source: str  # "default" | "override"
    ref: str  # relative display path: downloaded/<bundle>/<repo path> or overrides/<slot>/<name>
    path: Path
    bytes: int
    sha256: str
    format: str = NATIVE_FORMAT  # weight-format descriptor (weight_formats); a default file is native
    weight_format: WeightFormat | None = field(default=None, compare=False, repr=False)

    @property
    def decoded(self) -> bool:
        """Whether the pipeline decodes this file at load (it is not read as stored)."""
        return self.weight_format is not None and not self.weight_format.native

    def identity_entry(self) -> list[Any]:
        entry: list[Any] = [self.role, self.source, self.ref, self.bytes, self.sha256]
        return [*entry, self.format, f"decoder {DECODER_VERSION}"] if self.decoded else entry

    def to_json(self) -> dict[str, Any]:
        data = {"role": self.role, "source": self.source, "ref": self.ref, "bytes": self.bytes, "sha256": self.sha256,
                "format": self.format}  # fmt: skip
        if self.decoded:
            data["decoder"] = DECODER_VERSION
        return data


@dataclass(frozen=True)
class SlotReport:
    slot: str
    status: str  # "selected" | "rejected" | "disabled" (IATDN_DISABLE_OVERRIDES)
    files: tuple[str, ...]
    reason: str | None = None
    manifest: dict[str, Any] | None = None
    problems: tuple[str, ...] = ()  # extra findings (none since I3; kept for the report shape)
    format: str | None = None  # the weight format of a selected LTX override

    def to_json(self) -> dict[str, Any]:
        data: dict[str, Any] = {"slot": self.slot, "status": self.status, "files": list(self.files), "reason": self.reason}
        if self.format is not None:
            data["format"] = self.format
        if self.manifest is not None:
            data["manifest"] = self.manifest
        if self.problems:
            data["problems"] = list(self.problems)
        return data


@dataclass(frozen=True)
class SelectedBundle:
    """One effective bundle: verified defaults with any adopted overrides, and its identity."""

    name: str  # "director" | "ltx"
    label: str
    bundle_id: str
    base_bundle_id: str  # the downloaded default bundle (label@revision)
    revision: str
    files: dict[str, Path]  # role (default repository path) -> local file
    identity: tuple[FileIdentity, ...]
    slots: tuple[SlotReport, ...] = ()
    identity_extra: dict[str, str] = field(default_factory=dict)
    loras: tuple[LoraIdentity, ...] = ()  # launch-time LoRAs (I3) FUSED into this bundle, in load order
    # Post-S13 I5b: the slot's reference adapter, fused only into the identity-hold bundle
    # (select_bundle(reference_adapter=True)); listed here in both, so the app knows it can offer it.
    reference_adapter: LoraIdentity | None = None
    # Post-S13 I7: the slot's reference-sheet IC-LoRA, fused only into the Ingredients identity-hold bundle
    # (select_bundle(reference_sheet=True)); listed in every bundle, like the reference adapter.
    reference_sheet: LoraIdentity | None = None

    @property
    def overridden(self) -> bool:
        return any(f.source == OVERRIDE for f in self.identity)

    @property
    def source(self) -> str:
        return OVERRIDE if self.overridden else DEFAULT

    def to_json(self) -> dict[str, Any]:
        return {
            "bundle_id": self.bundle_id,
            "base_bundle_id": self.base_bundle_id,
            "source": self.source,
            "identity": dict(self.identity_extra),
            "files": [f.to_json() for f in self.identity],
            "loras": [lora.to_json() for lora in self.loras],
            "reference_adapter": None if self.reference_adapter is None else {
                **self.reference_adapter.to_json(),
                "fused": any(lora is self.reference_adapter for lora in self.loras)},
            "reference_sheet": None if self.reference_sheet is None else {
                **self.reference_sheet.to_json(),
                "fused": any(lora is self.reference_sheet for lora in self.loras)},
            "slots": [s.to_json() for s in self.slots],
        }


def compute_bundle_id(
    label: str, revision: str, files: Iterable[FileIdentity], extra: dict[str, str], loras: Iterable[LoraIdentity] = ()
) -> str:
    identity: dict[str, Any] = {"label": label, "base_revision": revision, **extra,
                                "files": sorted(f.identity_entry() for f in files)}  # fmt: skip
    lora_entries = [lora.identity_entry() for lora in loras]  # load order matters (fuse order)
    if lora_entries:
        identity["loras"] = lora_entries
    canonical = json.dumps(identity, sort_keys=True, separators=(",", ":"))
    return f"{label}@{hashlib.sha256(canonical.encode('utf-8')).hexdigest()[:12]}"


# --- hash cache --------------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(_BLOCK), b""):
            digest.update(block)
    return digest.hexdigest()


class HashCache:
    """SHA-256 of override files, keyed by real path and valid while (size, mtime) are unchanged."""

    def __init__(self, path: Path, hasher: Callable[[Path], str] | None = None) -> None:
        self.path = path
        self._hasher = hasher or sha256_file
        self._entries: dict[str, dict[str, Any]] = {}
        self._dirty = False
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if data.get("schema") == HASH_CACHE_SCHEMA and isinstance(data.get("files"), dict):
                self._entries = data["files"]
        except (OSError, ValueError):
            pass  # absent or unreadable: rebuilt

    @staticmethod
    def _key(path: Path) -> str:
        return os.path.normcase(os.path.realpath(path))

    def sha256(self, path: Path) -> str:
        st = os.stat(path)
        key = self._key(path)
        entry = self._entries.get(key)
        if entry and entry.get("bytes") == st.st_size and entry.get("mtime_ns") == st.st_mtime_ns:
            return str(entry["sha256"])
        digest = self._hasher(path)
        self._entries[key] = {"bytes": st.st_size, "mtime_ns": st.st_mtime_ns, "sha256": digest}
        self._dirty = True
        return digest

    def save(self) -> None:
        if not self._dirty:
            return
        live = {k: v for k, v in self._entries.items() if os.path.exists(k)}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(f"{self.path.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps({"schema": HASH_CACHE_SCHEMA, "files": live}, indent=1, sort_keys=True), "utf-8")
        os.replace(tmp, self.path)
        self._dirty = False


# --- slot scanning ------------------------------------------------------------------------------


@dataclass(frozen=True)
class SlotContents:
    slot: str
    directory: Path
    files: tuple[Path, ...]  # model candidates (everything except manifest.toml)
    manifest: Path | None
    names: tuple[str, ...]  # every entry, for the report


def scan_slot(root: Path, slot: str) -> SlotContents | None:
    """The slot's entries, or ``None`` when the folder is absent or empty (= use the default)."""
    directory = root / slot
    if not directory.is_dir():
        return None
    entries = sorted(directory.iterdir(), key=lambda p: p.name.lower())
    if not entries:
        return None
    names = tuple(e.name + ("\\" if e.is_dir() else "") for e in entries)
    folders = [e.name for e in entries if e.is_dir()]
    if folders:
        raise SlotRejected(f"contains folder(s) {', '.join(folders)}; a slot holds files only")
    manifest = [e for e in entries if e.name.lower() == MANIFEST_NAME]
    files = tuple(e for e in entries if e.name.lower() != MANIFEST_NAME)
    for f in files:
        if f.name.lower().endswith(PARTIAL_SUFFIXES):
            raise SlotRejected(f"{f.name} looks like an unfinished download")
    return SlotContents(slot, directory, files, manifest[0] if manifest else None, names)


def unknown_entries(root: Path) -> tuple[SlotReport, ...]:
    """Entries of the overrides root that are not a known slot folder (never adopted)."""
    if not root.is_dir():
        return ()
    reports = []
    for entry in sorted(root.iterdir(), key=lambda p: p.name.lower()):
        if entry.is_dir() and entry.name.lower() in KNOWN_FOLDERS:
            continue
        what = f"unknown slot folder {entry.name!r}" if entry.is_dir() else f"file {entry.name!r} outside a slot folder"
        reports.append(SlotReport(entry.name, REJECTED, (entry.name,), f"{what}; known slots: {', '.join(KNOWN_FOLDERS)}"))
    return tuple(reports)


def read_manifest(path: Path, allowed: set[str]) -> dict[str, Any]:
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise SlotRejected(f"manifest.toml is not valid TOML: {exc}") from None
    unknown = sorted(set(data) - allowed)
    if unknown:
        raise SlotRejected(f"manifest.toml has unknown key(s) {', '.join(unknown)}; allowed: {', '.join(sorted(allowed))}")
    return data


# --- LTX slots ------------------------------------------------------------------------------------


def _structure_diff(want: dict[str, tuple[str, tuple[int, ...]]], got: dict[str, tuple[str, tuple[int, ...]]]) -> str:
    missing = sorted(set(want) - set(got))
    extra = sorted(set(got) - set(want))
    if missing or extra:
        parts = []
        if missing:
            parts.append(f"{len(missing)} expected tensor(s) missing (e.g. {missing[0]})")
        if extra:
            parts.append(f"{len(extra)} unexpected tensor(s) (e.g. {extra[0]})")
        return "; ".join(parts)
    dtype = sorted(n for n in want if want[n][0] != got[n][0])
    if dtype:
        kinds = sorted({got[n][0] for n in dtype})
        hint = ""
        if any(k in ("I8", "U8") for k in kinds):
            hint = " (integer tensors without a ComfyUI comfy_quant layer config)"
        return (
            f"{len(dtype)} tensor(s) have dtype {'/'.join(kinds)} where the recipe's checkpoint has "
            f"{want[dtype[0]][0]}{hint}, e.g. {dtype[0]}"
        )
    shape = sorted(n for n in want if want[n][1] != got[n][1])
    if shape:
        n = shape[0]
        return f"{len(shape)} tensor(s) have another shape, e.g. {n}: {list(got[n][1])} instead of {list(want[n][1])}"
    return ""


def validate_ltx_file(
    slot: str, path: Path, defaults: dict[str, Callable[[], SafetensorsHeader]], manifest: Path | None
) -> tuple[dict[str, Any] | None, WeightFormat]:
    """Header-only checks of one LTX override against the default components; returns its manifest and format."""
    kind = sniff(path)
    if kind == "gguf":
        raise SlotRejected(
            f"{path.name} is a GGUF file; LTX slots take a safetensors checkpoint (GGUF weights are not "
            "supported yet, and an ordinary Gemma GGUF cannot occupy an LTX slot)"
        )
    if kind != "safetensors":
        raise SlotRejected(f"{path.name} is not a safetensors checkpoint")
    try:
        header = read_safetensors_header(path)
    except FormatError as exc:
        raise SlotRejected(f"{path.name}: {exc}") from None
    want = defaults[slot]().structure()
    try:
        fmt = detect_file(path, want, header)
    except UnsupportedFormat as exc:
        raise SlotRejected(f"{path.name} uses an unsupported weight format: {exc}") from None
    diff = _structure_diff(want, fmt.structure())
    if diff:
        got = header.structure()
        for other, load in defaults.items():
            if other != slot and not _structure_diff(load().structure(), got):
                raise SlotRejected(f"{path.name} belongs in the {other} slot (its tensors match the default {other}), not {slot}")
        raise SlotRejected(
            f"{path.name} ({fmt.descriptor}) does not match the {slot.replace('_', ' ')} of the locked recipe: {diff}"
        )
    if not fmt.native and slot not in DECODED_SLOTS:
        raise SlotRejected(
            f"{path.name} is {fmt.descriptor}; the {slot.replace('_', ' ')} slot takes the default's own dtypes "
            f"(decoded formats are read in the {' and '.join(DECODED_SLOTS)} slots only)"
        )
    data = None
    if manifest is not None:
        data = read_manifest(manifest, _LTX_MANIFEST_KEYS)
        if "recipe_id" in data and data["recipe_id"] != recipe.RECIPE_ID:
            raise SlotRejected(f"manifest.toml declares recipe {data['recipe_id']!r}; the locked recipe is {recipe.RECIPE_ID}")
    return data, fmt


TRAINED_REF_ROOT = "training/loras"  # how a trained LoRA's file is shown (post-S13 L1b)


def select_lora_slot(
    root: Path, transformer: Callable[[], SafetensorsHeader], hashes: HashCache, disabled: frozenset[str] = frozenset(),
    environ: Any = None, trained: Path | None = None,
) -> tuple[tuple[LoraIdentity, ...], tuple[SlotReport, ...]]:
    """The launch-time LoRAs (I3) and one report per entry of the LoRA slot (``lora_dir``).

    ``transformer()`` is the default transformer's header: every transformer override decodes to
    its exact names and shapes, so LoRA targets bind the same way on either.

    ``trained`` (post-S13 L1b): the app's trained identity LoRAs (``Settings.trained_lora_dir``, one folder each), read
    after the override slot with the same checks and within the same limits; ``IATDN_DISABLE_OVERRIDES=lora`` disables
    the override slot only. Reported as ``trained/<folder>``.
    """
    directory = lora_dir(root, environ)
    model = lambda: transformer_model_keys(transformer())  # noqa: E731
    loras: tuple[LoraIdentity, ...] = ()
    reports: tuple[SlotReport, ...] = ()
    if LORA_SLOT in disabled:
        names = _names(directory)
        reports = (SlotReport(LORA_SLOT, DISABLED, names, DISABLED_REASON),) if names else ()
    else:
        custom = directory != root / LORA_SLOT
        ref_root = LORA_DIR_ENV if custom else f"overrides/{LORA_SLOT}"
        try:
            loras, entries = select_loras(directory, model, hashes.sha256, ref_root)
            reports = tuple(
                SlotReport(f"{LORA_SLOT}/{e.name}", SELECTED if e.status == "selected" else REJECTED, e.files, e.reason,
                           e.manifest, format=e.format)
                for e in entries
            )  # fmt: skip
        except OSError as exc:
            reports = (SlotReport(LORA_SLOT, REJECTED, _names(directory), f"unreadable: {exc}"),)
    if trained is not None:
        try:
            more, entries = select_loras(Path(trained), model, hashes.sha256, TRAINED_REF_ROOT, already=loras)
        except OSError as exc:
            return loras, (*reports, SlotReport("trained", REJECTED, _names(Path(trained)), f"unreadable: {exc}"))
        loras = (*loras, *more)
        reports = (*reports, *(
            SlotReport(f"trained/{e.name}", SELECTED if e.status == "selected" else REJECTED, e.files, e.reason,
                       e.manifest, format=e.format)
            for e in entries
        ))  # fmt: skip
    return loras, reports


# --- director slot --------------------------------------------------------------------------------


def _arch_key(header: GgufHeader, key: str) -> Any:
    return header.get(f"{header.get('general.architecture')}.{key}")


def validate_director_pair(
    model: Path, mmproj: Path, default_model: Callable[[], GgufHeader], default_mmproj: Callable[[], GgufHeader]
) -> None:
    """GGUF header checks of a director override pair against the default pair."""
    headers = {}
    for path in (model, mmproj):
        if sniff(path) != "gguf":
            raise SlotRejected(f"{path.name} is not a GGUF file")
        try:
            headers[path] = read_gguf_header(path)
        except FormatError as exc:
            raise SlotRejected(f"{path.name}: {exc}") from None
    m, p = headers[model], headers[mmproj]
    dm, dp = default_model(), default_mmproj()
    arch = m.get("general.architecture")
    want_arch = dm.get("general.architecture")
    if arch == "clip" or m.get("general.type") == "mmproj":
        raise SlotRejected(f"{model.name} is a projector (mmproj), not a language model")
    if arch != want_arch:
        raise SlotRejected(f"{model.name} has architecture {arch!r}; the director needs {want_arch!r} (Gemma 4 E2B)")
    for key in _DIRECTOR_STRUCTURE:
        if _arch_key(m, key) != _arch_key(dm, key):
            raise SlotRejected(
                f"{model.name} is not E2B-compatible: {arch}.{key} is {_arch_key(m, key)!r}, expected {_arch_key(dm, key)!r}"
            )
    if m.get("tokenizer.ggml.model") != dm.get("tokenizer.ggml.model"):
        raise SlotRejected(f"{model.name} uses tokenizer {m.get('tokenizer.ggml.model')!r}, not {dm.get('tokenizer.ggml.model')!r}")
    if m.array_length("tokenizer.ggml.tokens") != dm.array_length("tokenizer.ggml.tokens"):
        raise SlotRejected(
            f"{model.name} has a vocabulary of {m.array_length('tokenizer.ggml.tokens')} tokens, "
            f"expected {dm.array_length('tokenizer.ggml.tokens')}"
        )
    template = m.get("tokenizer.chat_template")
    if not isinstance(template, str) or not template.strip():
        raise SlotRejected(f"{model.name} has no chat template (tokenizer.chat_template)")
    if p.get("general.architecture") != "clip" or p.get("general.type") not in (None, "mmproj"):
        raise SlotRejected(f"{mmproj.name} is not a multimodal projector (architecture {p.get('general.architecture')!r})")
    if p.get("clip.has_vision_encoder") is not True:
        raise SlotRejected(f"{mmproj.name} has no vision encoder; a text-only director cannot see the scene")
    if p.get("clip.vision.projection_dim") != _arch_key(m, "embedding_length"):
        raise SlotRejected(
            f"{mmproj.name} projects to width {p.get('clip.vision.projection_dim')!r}; {model.name} embeds "
            f"{_arch_key(m, 'embedding_length')!r} (projector and model do not match)"
        )
    for key in _PROJECTOR_STRUCTURE:
        if p.get(key) != dp.get(key):
            raise SlotRejected(f"{mmproj.name} does not match the E2B vision projector: {key} is {p.get(key)!r}, expected {dp.get(key)!r}")


def validate_director_manifest(path: Path) -> dict[str, Any]:
    data = read_manifest(path, _DIRECTOR_MANIFEST_KEYS)
    if "family" in data and data["family"] != DIRECTOR_FAMILY:
        raise SlotRejected(f"manifest.toml family {data['family']!r} is not {DIRECTOR_FAMILY!r}")
    if "model_format" in data and data["model_format"] != "gguf":
        raise SlotRejected(f"manifest.toml model_format {data['model_format']!r} is not 'gguf'")
    modalities = data.get("modalities")
    if modalities is not None and (not isinstance(modalities, list) or not {"text", "image"} <= set(modalities)):
        raise SlotRejected("manifest.toml modalities must include 'text' and 'image'")
    return data


# --- selection ------------------------------------------------------------------------------------


def _lazy(read: Callable[[Path], Any], path: Path) -> Callable[[], Any]:
    cache: list[Any] = []

    def get() -> Any:
        if not cache:
            cache.append(read(path))
        return cache[0]

    return get


def _override_identity(
    role: str, slot: str, path: Path, hashes: HashCache, fmt: WeightFormat | None = None
) -> FileIdentity:
    ref = f"overrides/{slot}/{path.name}"
    descriptor = fmt.descriptor if fmt is not None else NATIVE_FORMAT
    return FileIdentity(role, OVERRIDE, ref, path, os.stat(path).st_size, hashes.sha256(path), descriptor, fmt)


def _disabled_report(root: Path, slot: str, reason: str = DISABLED_REASON) -> SlotReport | None:
    """The report of a slot this launch ignores (``IATDN_DISABLE_OVERRIDES``, or ``reason``): its entry names only
    (nothing is opened or hashed); ``None`` when the slot is empty anyway."""
    names = _names(root / slot)
    return SlotReport(slot, DISABLED, names, reason) if names else None


def select_ltx_overrides(
    root: Path, defaults: dict[str, Path], hashes: HashCache, disabled: frozenset[str] = frozenset(),
    reasons: dict[str, str] | None = None,
) -> tuple[dict[str, FileIdentity], tuple[SlotReport, ...]]:
    """Adopted LTX overrides by role, and a report for every non-empty LTX slot (LoRAs: :func:`select_lora_slot`).
    ``reasons``: why a slot in ``disabled`` is ignored, when not ``IATDN_DISABLE_OVERRIDES``."""
    headers = {slot: _lazy(read_safetensors_header, defaults[role]) for slot, role in LTX_SLOTS.items()}
    adopted: dict[str, FileIdentity] = {}
    reports: list[SlotReport] = []
    for slot, role in LTX_SLOTS.items():
        if slot in disabled:
            if (report := _disabled_report(root, slot, (reasons or {}).get(slot, DISABLED_REASON))) is not None:
                reports.append(report)
            continue
        try:
            contents = scan_slot(root, slot)
            if contents is None:
                continue
            if len(contents.files) != 1:
                what = "no model file (only manifest.toml)" if not contents.files else f"{len(contents.files)} model files"
                raise SlotRejected(f"ambiguous: {what}; keep exactly one checkpoint plus an optional manifest.toml")
            manifest, fmt = validate_ltx_file(slot, contents.files[0], headers, contents.manifest)
            adopted[role] = _override_identity(role, slot, contents.files[0], hashes, fmt)
            reports.append(SlotReport(slot, SELECTED, contents.names, None, manifest, format=fmt.descriptor))
        except SlotRejected as exc:
            reports.append(SlotReport(slot, REJECTED, _names(root / slot), str(exc)))
        except OSError as exc:
            reports.append(SlotReport(slot, REJECTED, _names(root / slot), f"unreadable: {exc}"))
    return adopted, tuple(reports)


def select_director_override(
    root: Path, defaults: dict[str, Path], hashes: HashCache, disabled: frozenset[str] = frozenset()
) -> tuple[dict[str, FileIdentity], tuple[SlotReport, ...]]:
    """The director pair (by role) when ``overrides\\director\\`` passes every header check."""
    if DIRECTOR_SLOT in disabled:
        report = _disabled_report(root, DIRECTOR_SLOT)
        return {}, (report,) if report is not None else ()
    try:
        contents = scan_slot(root, DIRECTOR_SLOT)
        if contents is None:
            return {}, ()
        by_name = {f.name.lower(): f for f in contents.files}
        unexpected = sorted(set(by_name) - set(DIRECTOR_PARTS))
        if unexpected:
            raise SlotRejected(
                f"unexpected file(s) {', '.join(unexpected)}; the director slot holds exactly "
                f"{DIRECTOR_MODEL_NAME} + {DIRECTOR_MMPROJ_NAME} (+ optional {MANIFEST_NAME})"
            )
        missing = [name for name in DIRECTOR_PARTS if name not in by_name]
        if missing:
            raise SlotRejected(
                f"partial: {', '.join(missing)} missing; the director needs a model and its matching vision "
                "projector (a text-only model cannot see the scene)"
            )
        model, mmproj = by_name[DIRECTOR_MODEL_NAME], by_name[DIRECTOR_MMPROJ_NAME]
        validate_director_pair(
            model,
            mmproj,
            _lazy(read_gguf_header, defaults[DIRECTOR_PARTS[DIRECTOR_MODEL_NAME]]),
            _lazy(read_gguf_header, defaults[DIRECTOR_PARTS[DIRECTOR_MMPROJ_NAME]]),
        )
        manifest = validate_director_manifest(contents.manifest) if contents.manifest is not None else None
        adopted = {role: _override_identity(role, DIRECTOR_SLOT, by_name[name], hashes) for name, role in DIRECTOR_PARTS.items()}
        return adopted, (SlotReport(DIRECTOR_SLOT, SELECTED, contents.names, None, manifest),)
    except SlotRejected as exc:
        return {}, (SlotReport(DIRECTOR_SLOT, REJECTED, _names(root / DIRECTOR_SLOT), str(exc)),)
    except OSError as exc:
        return {}, (SlotReport(DIRECTOR_SLOT, REJECTED, _names(root / DIRECTOR_SLOT), f"unreadable: {exc}"),)


def _names(directory: Path) -> tuple[str, ...]:
    try:
        return tuple(sorted((e.name + ("\\" if e.is_dir() else "") for e in directory.iterdir()), key=str.lower))
    except OSError:
        return ()


def rejected_by_validation(slot: SlotReport, reason: str) -> SlotReport:
    """``slot`` (selected by its header checks) rejected by a later real validation."""
    return SlotReport(slot.slot, REJECTED, slot.files, reason, slot.manifest, slot.problems, slot.format)
