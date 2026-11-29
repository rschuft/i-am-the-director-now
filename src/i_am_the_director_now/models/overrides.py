"""Model overrides (S11; contained per model): header-only validation, file identity and bundle ids.

(the Owner's decisions of 2026-11-25; ``models/layout.py``, ``models/containment.py``): a video model is
``<tree>\\video\\<model>\\<slot>\\`` and a language model ``<tree>\\language\\<model>\\``, the overrides tree overlaying the
system tree part by part (:func:`select_video`, :func:`select_language`); its LoRAs are in its ``lora\\<name>\\`` and the
actors' trained LoRAs in ``overrides\\video\\<model>\\trained\\`` (:func:`select_lora_slot`). The S11 slot folders below are
the old layout, still read as the override of the system models ``ltx-2.5`` and ``gemma-4-E2B`` and flagged "move to".

Old layout: ``.local\\models\\overrides\\<slot>\\``; the folder name is the slot's role.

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
======================  =====================================================================

(the Owner's requests of 2026-11-24, :mod:`.layout`): the LTX LoRAs moved to
``.local\\models\\lora\\ltx-2.5\\`` from ``overrides\\lora\\`` (launch-time LoRAs, I3: validated in :mod:`.lora` and
fused into the transformer at its RAM fill); they now live in their video model's ``lora\\``
(``<tree>\\video\\ltx-2.5\\lora\\``, :mod:`.containment`), and both earlier places keep working, flagged "move to <new
path>". Image-edit models live in
``overrides\\image\\<model>\\`` (by hand) overlaid on ``downloaded\\image\\<model>\\`` (the app's), their LoRAs inside
them (detected by ``imagegen.detect``, never adopted here).

**Candidates and picks (U5).** An LTX slot may hold several checkpoints, and the director slot several pairs (each in
its own subfolder, ``director\\<name>\\model.gguf`` + ``mmproj.gguf``, or the one pair directly in ``director\\``).
Each is a candidate; the Owner's pick (:mod:`.picks`) is tried first, then every other candidate in case-insensitive
name order, and the first that passes every check is adopted; with none usable the slot keeps the default. Every step
of that chain is a note of the slot's report.

Rules. Overrides are read at launch (:func:`select_bundle`) and, since U5, again when the Owner picks another
candidate (applied at the next scene); a changed file is never adopted silently (the GPU worker refuses a bundle
id other than the app's). A candidate is adopted only when it holds exactly the files above and every check passes;
otherwise it is refused with a reason, and a slot with nothing usable keeps the verified downloaded default
(``.local\\models\\downloaded``, never modified). An empty or absent slot folder means "use the default".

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
  override slot (:data:`OVERRIDE_SLOTS`) and the whole image overlay (``image``: the image-edit
  models and their LoRAs under ``overrides\\image\\`` and in the old places; the system's ``downloaded\\image\\`` stays);
  the LTX LoRAs stay on (``lora\\ltx-2.5\\`` is no override folder; L7 contains the video model's LoRAs). A
  comma-separated list of names (``director``, ``transformer,text_encoder``, ``image``) ignores only those (``lora``
  still names the LTX LoRAs explicitly); unset, empty, ``0`` or ``false`` is normal behaviour, anything else a startup
  error. An ignored slot is reported ``disabled`` and its files are neither hashed nor opened: the bundle
  id is exactly the one of an empty slot.
* ``manifest.toml`` is optional provenance. It is validated when present (unknown keys, a wrong
  family/format or another recipe id reject the slot) and can never make a structurally
  different file acceptable.

Identity. Each effective bundle id is ``<label>@<12 hex>``: the SHA-256 of a canonical JSON
identity - every selected file's role, source (default/override), name (:func:`part_ref`: the lock's
``downloaded/<bundle>/<repository path>``, else ``<tree>/<slot>/<file name>``, never the folder it is in), byte size and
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
from dataclasses import dataclass, field, replace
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
from i_am_the_director_now.models import layout
from i_am_the_director_now.models import picks as picks_module
from i_am_the_director_now.models.lora import (
    LORA_DIR_ENV,
    LORA_SLOT,
    REFERENCE_ADAPTER,
    TRAINED_SIDECAR_FILES,
    LoraCandidate,
    LoraIdentity,
    apply_limits,
    collect_loras,
    lora_dir,
    plain_lora,
    transformer_model_keys,
    with_strength,
)
from i_am_the_director_now.models.manifest import DIRECTOR, LTX
from i_am_the_director_now.models.picks import LORA_KIND_PREFIX
from i_am_the_director_now.models.weight_formats import (
    DECODER_VERSION, UnsupportedFormat, WeightFormat, detect_file, plain_words, short_words,
)  # fmt: skip

DIRECTOR_SLOT = "director"
# LTX slot -> the default component's repository path (manifest.LTX.files order).
LTX_SLOTS: dict[str, str] = dict(
    zip(("transformer", "text_encoder", "video_vae", "audio_vae", "spatial_upscaler"), LTX.files, strict=True)
)
OVERRIDE_SLOTS = (DIRECTOR_SLOT, *LTX_SLOTS)  # the override slots of the bundles
SLOTS = (*OVERRIDE_SLOTS, LORA_SLOT)
# The image-edit models for the starting images and the end-frame hold (``imagegen/detect.py``). Not part of any
# bundle and never adopted here: known, so it is not reported as an unknown folder.
IMAGE_SLOT = "image"
TRAINED_SLOT = "trained"  # the actors' trained LoRAs (overrides\video\<model>\trained\)
OVERRIDE_LORA = "overrides-lora"  # the LoRAs under overrides\ (a video model's lora\, the old overrides\lora)
KNOWN_FOLDERS = (*SLOTS, IMAGE_SLOT, layout.VIDEO, layout.LANGUAGE)  # + video, language
# Every name IATDN_DISABLE_OVERRIDES accepts (+ image; L7: + trained, overrides-lora).
DISABLE_NAMES = (*SLOTS, IMAGE_SLOT, TRAINED_SLOT, OVERRIDE_LORA)
# What IATDN_DISABLE_OVERRIDES=1 ignores: the whole overlay (the Owner's brief: video, image, language and
# the LoRAs under overrides\, the trained ones included); the system tree's LoRAs and U5's lora\ltx-2.5\ stay.
DISABLE_ALL = (*OVERRIDE_SLOTS, IMAGE_SLOT, TRAINED_SLOT, OVERRIDE_LORA)
DECODED_SLOTS = ("transformer", "text_encoder")  # slots whose override may be decoded at load
# ltx-core 1.6.2 builds the Gemma text encoder from the configuration in its own file's metadata
# (text_encoders/gemma/gemma_assets.py GemmaAssets.from_single_file, GEMMA_CONFIG_METADATA_KEY).
GEMMA_CONFIG_KEY = "gemma_config"
ASSETS_FROM_DEFAULT = "default"
ASSETS_NOTE = "weights: override; config and tokenizer: default (override has none)"
NATIVE_FORMAT = "native"
DIRECTOR_MODEL_NAME = "model.gguf"
DIRECTOR_MMPROJ_NAME = "mmproj.gguf"
DIRECTOR_PARTS = {DIRECTOR_MODEL_NAME: DIRECTOR.files[0], DIRECTOR_MMPROJ_NAME: DIRECTOR.files[1]}
MANIFEST_NAME = "manifest.toml"
PARTIAL_SUFFIXES = (".part", ".partial", ".tmp", ".crdownload", ".download", ".incomplete", ".aria2")

SELECTED, REJECTED, DISABLED = "selected", "rejected", "disabled"
OFF = "off"  # a LoRA the Owner switched off (Settings > Models in use)
SWITCHED_OFF = "switched off in Settings → Models → Models in use"
SWITCHED_OFF_DEFAULT = "off by default (a system LoRA of no known role): switch it on in Settings → Models"
DISABLE_ENV = "IATDN_DISABLE_OVERRIDES"
DISABLED_REASON = f"disabled by {DISABLE_ENV}"
_DISABLE_ALL = ("1", "true", "all")
_DISABLE_NONE = ("", "0", "false")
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
        return frozenset(DISABLE_ALL)
    names = [part.strip() for part in value.split(",")]
    unknown = [n for n in names if n not in DISABLE_NAMES]
    if unknown or not any(names):
        bad = ", ".join(repr(n) for n in unknown) or repr(raw)
        raise OverrideSettingError(
            f"{DISABLE_ENV}={raw!r}: unknown slot or value {bad}. Use 1, true or all (every slot), "
            f"0, false or empty (none), or a comma-separated list of slots: {', '.join(DISABLE_NAMES)}"
        )
    return frozenset(names)


def disabled_setting(slots: frozenset[str]) -> str:
    """The canonical ``IATDN_DISABLE_OVERRIDES`` value for ``slots`` ("" = none), e.g. for a child process."""
    return ",".join(s for s in DISABLE_NAMES if s in slots)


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
    # A text encoder without its own Gemma configuration is built from the default text encoder's
    # configuration and packed tokenizer/processor assets (this file, whose sha256 joins the identity).
    assets_from: Path | None = None
    assets_sha256: str | None = None

    @property
    def decoded(self) -> bool:
        """Whether the pipeline decodes this file at load (it is not read as stored)."""
        return self.weight_format is not None and not self.weight_format.native

    def identity_entry(self) -> list[Any]:
        entry: list[Any] = [self.role, self.source, self.ref, self.bytes, self.sha256]
        if self.decoded:
            entry += [self.format, f"decoder {DECODER_VERSION}"]
        if self.assets_from is not None:
            entry += [f"assets {ASSETS_FROM_DEFAULT}", self.assets_sha256 or ""]
        return entry

    def to_json(self) -> dict[str, Any]:
        data = {"role": self.role, "source": self.source, "ref": self.ref, "bytes": self.bytes, "sha256": self.sha256,
                "format": self.format}  # fmt: skip
        if self.decoded:
            data["decoder"] = DECODER_VERSION
        if self.assets_from is not None:
            data["assets"] = ASSETS_NOTE
            data["assets_sha256"] = self.assets_sha256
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
    # The slot's candidates (case-insensitive name order), the Owner's pick, the one adopted and the notes
    # of its fallback chain (picks.run_chain); a LoRA's kind (when its header told it) and where an entry of the old
    # layout belongs.
    candidates: tuple[str, ...] = ()
    picked: str | None = None
    chosen: str | None = None
    notes: tuple[str, ...] = ()
    kind: str | None = None
    plain: bool = False  # W23: a plain video LoRA (models.lora.plain_lora): no role declared, never an actor's
    move_to: str | None = None
    # The folder of the entry used as the page shows it, its source (system | override | lora | trained) and
    # each candidate (name, shown path, source) a picker offers.
    where: str | None = None
    source: str | None = None
    options: tuple[tuple[str, str, str], ...] = ()
    # S14: each candidate's detected weight format in plain words (or why it is refused), for Settings > Models.
    formats: tuple[tuple[str, str], ...] = ()
    # W39 (Settings > Models simplified): the candidates that pass every check (a picker lists only these), each
    # candidate's short format words and file size, and the human text of the chosen file's ``__metadata__``
    # (:func:`file_notes`: the creator's words, never interpreted).
    usable: tuple[str, ...] = ()
    short_formats: tuple[tuple[str, str], ...] = ()
    sizes: tuple[tuple[str, int], ...] = ()
    file_notes: tuple[tuple[str, str], ...] = ()

    def to_json(self) -> dict[str, Any]:
        data: dict[str, Any] = {"slot": self.slot, "status": self.status, "files": list(self.files), "reason": self.reason}
        if self.where is not None:
            data["where"] = self.where
        if self.source is not None:
            data["source"] = self.source
        if self.format is not None:
            data["format"] = self.format
        if self.manifest is not None:
            data["manifest"] = self.manifest
        if self.problems:
            data["problems"] = list(self.problems)
        if self.candidates:
            data.update(candidates=list(self.candidates), picked=self.picked, chosen=self.chosen)
        if self.options:
            data["options"] = [list(o) for o in self.options]
        if self.notes:
            data["notes"] = list(self.notes)
        if self.kind is not None:
            data["kind"] = self.kind
        if self.plain:
            data["plain"] = True
        if self.move_to is not None:
            data["move_to"] = self.move_to
        if self.formats:
            data["formats"] = dict(self.formats)
        if self.usable:
            data["usable"] = list(self.usable)
        if self.sizes:
            data["sizes"] = dict(self.sizes)
        if self.file_notes:
            data["file_notes"] = dict(self.file_notes)
        return data


# W39: the human text of a model file's ``__metadata__`` (the creator's words, shown verbatim in Settings > Models).
# Machine keys stay out: ComfyUI's layer configs, the safetensors ``format``, any key naming a quantization config, and
# any value that is a JSON object or array (a config blob); a long value is cut at FILE_NOTE_MAX characters.
FILE_NOTE_MACHINE_KEYS = frozenset({"_quantization_metadata", "format"})
FILE_NOTE_MAX = 2048


def file_notes(metadata: dict[str, str] | None) -> tuple[tuple[str, str], ...]:
    """The ``(key, text)`` pairs of ``metadata`` that are human text (see :data:`FILE_NOTE_MACHINE_KEYS`), in the
    file's order; each value as written, cut with "…" past :data:`FILE_NOTE_MAX` characters."""
    out = []
    for key, value in (metadata or {}).items():
        if not isinstance(value, str) or key in FILE_NOTE_MACHINE_KEYS or "quant" in key.lower():
            continue
        text = value.strip()
        if not text:
            continue
        if text[0] in "[{":
            try:
                if isinstance(json.loads(text), (dict, list)):
                    continue
            except ValueError:
                pass
        out.append((key, text if len(text) <= FILE_NOTE_MAX else text[:FILE_NOTE_MAX].rstrip() + "…"))
    return tuple(out)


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
    loras: tuple[LoraIdentity, ...] = ()  # the LoRAs FUSED into this bundle (I3); see ``cast_loras`` for the order
    # The slot's reference adapter, fused only into the identity-hold bundle
    # (select_bundle(reference_adapter=True)); listed here in both, so the app knows it can offer it.
    reference_adapter: LoraIdentity | None = None
    # The Owner's picks this bundle was selected with (picker key -> candidate name; part of no id).
    picks: dict[str, str] = field(default_factory=dict)
    # The video or language model folder it was selected from (None: the system default as downloaded,
    # every model refused) and every model found (models.containment; part of no id).
    model: str | None = None
    catalog: tuple[Any, ...] = field(default=(), compare=False, repr=False)
    # The Owner's decision "a LoRA enters a scene only with its cast actor": every identity LoRA the
    # selection loaded, in load order. Only the ones in ``loras`` are fused into this bundle (those of the actors of the
    # segments that render on it and, L1b, those given to no actor; ``resolver.with_cast``); the others are part of no
    # id.
    cast_loras: tuple[LoraIdentity, ...] = ()

    def selection_notes(self) -> list[str]:
        """Every fallback/pick note and "move to" flag of this selection (recorded with each render)."""
        notes = []
        for s in self.slots:
            notes += [f"{s.slot}: {n}" for n in s.notes]
            if s.move_to is not None:
                notes.append(f"{s.slot}: move to {s.move_to}")
        return notes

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
            "slots": [s.to_json() for s in self.slots],
            **({"cast_loras": [lora.to_json() for lora in self.cast_loras]} if self.cast_loras else {}),
            **({"picks": dict(self.picks)} if self.picks else {}),
            **({"model": self.model} if self.model is not None else {}),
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

    def forget(self, paths: Iterable[Path]) -> int:
        """Drop the entries of ``paths`` (post-S13 W37b: the retired models' files) and save; returns how many."""
        keys = {self._key(Path(p)) for p in paths}
        gone = [k for k in self._entries if k in keys]
        for key in gone:
            del self._entries[key]
        if gone:
            self._dirty = True
            self.save()
        return len(gone)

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
        reports.append(SlotReport(entry.name, REJECTED, (entry.name,), f"{what}; known folders: {', '.join(KNOWN_FOLDERS)}"))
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
) -> tuple[dict[str, Any] | None, WeightFormat, bool]:
    """Header-only checks of one LTX override against the default components.

    Returns its manifest, its weight format and whether it borrows the default's Gemma configuration and packed
    tokenizer/processor assets (a text encoder without its own ``gemma_config``): then only its weights
    are compared, and they must equal the default's weight structure exactly (names, shapes, decoded dtypes).
    """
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
    borrow = slot == "text_encoder" and GEMMA_CONFIG_KEY in defaults[slot]().metadata and GEMMA_CONFIG_KEY not in header.metadata
    if borrow:
        packed = packed_asset_names(want)
        bad = sorted(n for n in packed if n in header.tensors and not _packed(header.tensors[n].dtype, header.tensors[n].shape))
        if bad:
            raise SlotRejected(f"{path.name}: {bad[0]} is not a packed byte asset like the default's")
        diff = _structure_diff({n: v for n, v in want.items() if n not in packed},
                               {n: v for n, v in fmt.structure().items() if n not in packed})  # fmt: skip
        if diff:
            raise SlotRejected(
                f"{path.name} has no {GEMMA_CONFIG_KEY} metadata of its own, and its weights do not match the "
                f"default text encoder's Gemma configuration exactly: {diff}"
            )
    diff = "" if borrow else _structure_diff(want, fmt.structure())
    if diff:
        got = header.structure()
        for other, load in defaults.items():
            if other != slot and not _structure_diff(load().structure(), got):
                raise SlotRejected(f"{path.name} belongs in the {other} slot (its tensors match the default {other}), not {slot}")
        raise SlotRejected(
            f"{path.name} ({fmt.descriptor}) does not match the {slot.replace('_', ' ')} of the locked recipe: {diff}"
        )
    if fmt.kept and slot != "transformer":
        raise SlotRejected(
            f"{path.name} is {plain_words(fmt.descriptor)}; NVFP4 layers are read in the transformer slot only"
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
    return data, fmt, borrow


def _packed(dtype: str, shape: tuple[int, ...]) -> bool:
    return dtype == "U8" and len(shape) == 1


def packed_asset_names(default: dict[str, tuple[str, tuple[int, ...]]]) -> frozenset[str]:
    """The default text encoder's packed assets: its 1-D U8 tensors (the tokenizer JSON and the processor/tokenizer
    sidecars ltx-core packs into a single-file text encoder, ``gemma_assets.py``); they are bytes, not weights."""
    return frozenset(n for n, (dtype, shape) in default.items() if _packed(dtype, tuple(shape)))


TRAINED_REF_ROOT = "training/loras"  # how a trained LoRA's file was shown in older records
LORA_PICK_KINDS = (REFERENCE_ADAPTER,)  # the LTX LoRA kinds that load once: the Owner can pick (U5)
REPLACED = "replaced"  # a LoRA whose name a higher folder of the model has too (that one is used)
TRAINED_SKIP = frozenset({layout.TRAINED_RETIRED, layout.TRAINED_STAGING})
TRAINED_FAMILY_KEY = "iatdn.family"  # written by training/export.py
TRAINED_BASE_KEY = "iatdn.base_video_model"


def lora_pick_key(kind: str) -> str:
    return f"{LORA_KIND_PREFIX}{kind}"


def default_on(kind: str | None, source: str) -> bool:
    """Whether an LTX LoRA nobody switched loads (L6's rule): one of a known role (MSR: its role
    decides when it is used) and one under overrides\\ (the overlay is used when it is there); a system LoRA of no
    known role stays off until switched on. U5's lora\\ltx-2.5\\ (an old layout) keeps its U5 default: on."""
    return kind in LORA_PICK_KINDS or source != layout.SYSTEM


def legacy_lora_move(models: Path, folder: Any, name: str, kind: str | None) -> str | None:
    """Where an LTX LoRA of an old place belongs: one of a known role (the maintainers' MSR) in the system
    model's lora\\, any other in the override's."""
    if folder.legacy is None:
        return None
    source = layout.SYSTEM if folder.legacy == "lora-root" and kind in LORA_PICK_KINDS else layout.OVERRIDE
    return layout.legacy_lora_destination(models, layout.LTX_BASE, name, source)


def ltx_lora_folders(root: Path, environ: Any = None) -> list[Any]:
    """The LTX LoRA folders of the system video model ``ltx-2.5`` in reading order, as :func:`select_lora_slot` reads
    them without a model scan (``root``: the overrides folder). ``IATDN_LORA_DIR`` (a test seam) replaces them all."""
    from i_am_the_director_now.models.containment import LoraFolder

    if (environ if environ is not None else os.environ).get(LORA_DIR_ENV, "").strip():
        return [LoraFolder(lora_dir(root, environ), LORA_DIR_ENV, LORA_SLOT, layout.OVERRIDE, layout.LTX_BASE)]
    models = Path(root).parent
    ref = f"{layout.LORA}/{layout.LTX_BASE}"
    system = layout.video_lora_dir(models, layout.SYSTEM, layout.SYSTEM_VIDEO_MODEL)
    override = layout.video_lora_dir(models, layout.OVERRIDE, layout.SYSTEM_VIDEO_MODEL)
    return [LoraFolder(override, ref, ref, layout.OVERRIDE, layout.LTX_BASE),
            LoraFolder(Path(root) / LORA_SLOT, f"overrides/{LORA_SLOT}", LORA_SLOT, layout.OVERRIDE, layout.LTX_BASE,
                       "overrides-lora", frozenset(b.lower() for b in layout.IMAGE_BASES)),
            LoraFolder(layout.lora_base_dir(models, layout.LTX_BASE), ref, ref, "lora", layout.LTX_BASE, "lora-root"),
            LoraFolder(system, ref, ref, layout.SYSTEM, layout.LTX_BASE)]  # fmt: skip


def select_lora_slot(
    root: Path, transformer: Callable[[], SafetensorsHeader], hashes: HashCache, disabled: frozenset[str] = frozenset(),
    environ: Any = None, trained: Path | Iterable[tuple[str, Path, str | None]] | None = None,
    picks: dict[str, str] | None = None, foreign: Callable[[SafetensorsHeader], str | None] | None = None,
    folders: list[Any] | None = None, family: str = layout.LTX_FAMILY,
) -> tuple[tuple[LoraIdentity, ...], tuple[SlotReport, ...]]:
    """The launch-time LoRAs (I3) of the selected video model and one report per entry of its LoRA folders.

    ``transformer()`` is the default transformer's header: every transformer override decodes to its exact names and
    shapes, so LoRA targets bind the same way on either.

    ``folders`` (``models.containment.VideoModel.loras``): the model's LoRA folders in reading order (its
    override's ``lora\\``, the old places, its system copy's, its base's); without one, the system model's
    (:func:`ltx_lora_folders`). A LoRA name a higher folder has too is ``replaced``. ``picks`` (``lora:<kind>`` -> name)
    chooses among the kinds that load once; ``lora-on:ltx-2.5:<name>`` switches a LoRA on or off (default:
    :func:`default_on`). ``foreign`` names the base folder of a LoRA for another model (a family mismatch is not used).

    ``trained``: the actors' trained LoRAs, ``(video model, its trained\\ folder, that model's family)`` each
    (a bare folder: the training base's), read after the LoRA folders with the same checks and within the same
    limits, offered only when trained on a model of ``family``; ``IATDN_DISABLE_OVERRIDES`` with ``lora`` disables the
    LoRA folders, ``trained`` the trained LoRAs (never listed then).
    """
    models = Path(root).parent
    model = lambda: transformer_model_keys(transformer())  # noqa: E731
    if folders is None or (environ if environ is not None else os.environ).get(LORA_DIR_ENV, "").strip():
        folders = ltx_lora_folders(root, environ)
    kind_picks = {kind: name for kind in LORA_PICK_KINDS if (name := (picks or {}).get(lora_pick_key(kind)))}
    switched = picks_module.switches(picks or {}, layout.LTX_BASE)  # on/off by hand (L7: one key per LTX LoRA name)
    reports: list[SlotReport] = []
    loras: tuple[LoraIdentity, ...] = ()
    if LORA_SLOT in disabled:
        for folder in folders:
            names = tuple(n for n in _names(folder.path) if n.rstrip("\\").lower() not in folder.skip)
            if names:
                reports.append(SlotReport(folder.group, DISABLED, names, DISABLED_REASON,
                                          where=layout.shown(folder.path, models)))  # fmt: skip
    else:
        candidates: list[LoraCandidate] = []
        where: dict[int, Any] = {}
        held: dict[str, tuple[int, str]] = {}  # LoRA name -> (the folder's index, where) that has it
        for index, folder in enumerate(folders):
            try:
                found = collect_loras(folder.path, model, hashes.sha256, folder.ref_root, group=folder.group,
                                      foreign=foreign, skip=folder.skip)  # fmt: skip
            except OSError as exc:
                reports.append(SlotReport(folder.group, REJECTED, _names(folder.path), f"unreadable: {exc}",
                                          where=layout.shown(folder.path, models)))  # fmt: skip
                continue
            for c in found:
                spot = layout.shown(folder.path / c.name, models)
                key = c.name.lower().removesuffix(".safetensors")
                if key in held and held[key][0] != index:
                    reports.append(SlotReport(f"{c.group}/{c.name}", REPLACED, c.files,
                                              f"{held[key][1]} has a LoRA of that name too; that one is used",
                                              kind=None if c.lora is None else c.lora.kind, where=spot))  # fmt: skip
                    continue
                held.setdefault(key, (index, spot))
                where[id(c)] = folder
                candidates.append(c)
        off = []
        for c in candidates:
            if c.lora is None:
                continue
            folder = where[id(c)]
            # W39: the reference adapter has no switch of its own (identity hold is its control): a stored
            # lora-on: value for it is ignored, so it can never silently turn identity hold off.
            wanted = None if c.lora.kind == REFERENCE_ADAPTER else switched.get(c.name)
            if wanted is False or (wanted is None and not default_on(c.lora.kind, folder.source)):
                off.append(c)
        candidates = [c for c in candidates if c not in off]
        for c in off:
            folder = where[id(c)]
            by_default = switched.get(c.name) is None
            reports.append(SlotReport(f"{c.group}/{c.name}", OFF, c.files,
                                      SWITCHED_OFF_DEFAULT if by_default else SWITCHED_OFF,
                                      {"strength": c.lora.file_strength},  # type: ignore[union-attr]  # W12: its file's
                                      kind=c.lora.kind, plain=plain_lora(c.lora),  # type: ignore[union-attr]
                                      move_to=legacy_lora_move(models, folder, c.name, c.lora.kind),  # type: ignore[union-attr]
                                      where=layout.shown(folder.path / c.name, models), source=folder.source))  # fmt: skip
        loras, entries = apply_limits(candidates, (), kind_picks)
        for candidate, e in entries:
            folder = where[id(candidate)]
            reports.append(SlotReport(f"{candidate.group}/{e.name}", SELECTED if e.status == "selected" else REJECTED,
                                      e.files, e.reason, e.manifest, format=e.format, kind=e.kind, plain=e.plain,
                                      move_to=legacy_lora_move(models, folder, candidate.name, e.kind),
                                      where=layout.shown(folder.path / candidate.name, models),
                                      source=folder.source))  # fmt: skip
        reports += _pick_reports(candidates, loras, kind_picks)
    if trained is not None and TRAINED_SLOT not in disabled:
        if isinstance(trained, (str, Path)):
            trained = [(layout.TRAINING_BASE, Path(trained), layout.LTX_FAMILY)]
        more: list[LoraCandidate] = []
        # W4: where each trained LoRA really is (its model's trained\<id>\), for the page; the slot name alone says
        # nothing about the folder (the page showed an older folder for a refused one).
        trained_where: dict[int, str] = {}
        for base, folder, its_family in trained:
            try:
                # W23: a LoRA whose deletion waits for its files to be let go is not offered (hidden at once).
                found = collect_loras(Path(folder), model, hashes.sha256, f"overrides/video/{base}/{layout.TRAINED}",
                                      group="trained", skip=TRAINED_SKIP | layout.pending_deletes(Path(folder)),
                                      extra_ok=TRAINED_SIDECAR_FILES)  # its actor and reference image  # fmt: skip
            except OSError as exc:
                reports.append(SlotReport("trained", REJECTED, (), f"unreadable: {exc}",
                                          where=_trained_spot(Path(folder), models)))  # fmt: skip
                continue
            for c in found:
                spot = _trained_spot(Path(folder) / c.name, models)
                reason = _trained_family_problem(c, base, its_family, family)
                if reason is not None:
                    reports.append(SlotReport(f"trained/{c.name}", REJECTED, c.files, reason,
                                              kind=None if c.lora is None else c.lora.kind, where=spot))  # fmt: skip
                    continue
                trained_where[id(c)] = spot
                more.append(c)
        added, entries = apply_limits(more, loras)
        loras = (*loras, *added)
        reports += [SlotReport(f"trained/{e.name}", SELECTED if e.status == "selected" else REJECTED, e.files, e.reason,
                               e.manifest, format=e.format, kind=e.kind, plain=e.plain, source=TRAINED_SLOT,
                               where=trained_where.get(id(c))) for c, e in entries]  # fmt: skip
    # W12: a strength set in the app (``lora-strength:ltx-2.5:<id>``; an actor's under ``<id>@actor``) wins over the
    # file's; the GPU worker selects with the same picks, so it fuses exactly that value.
    # W23b: an actor's strength (``...@actor``) applies to an actor LoRA only; a plain video LoRA's comes from Settings.
    chosen = picks_module.strengths(picks or {}, layout.LTX_BASE)
    loras = tuple(with_strength(lora, chosen.get(lora.id) if plain_lora(lora) else chosen.get(
        f"{lora.id}{picks_module.ACTOR_MARK}", chosen.get(lora.id))) for lora in loras)  # fmt: skip
    return loras, tuple(reports)


def _trained_spot(path: Path, models: Path) -> str:
    """A trained LoRA's folder as the page shows it (W4): under the models root ``.local\\models\\overrides\\video\\
    <model>\\trained\\<id>``; under a state root (``Settings.trained_models_root``) the same place below
    ``<state>\\models`` (relative refs only, as every other entry)."""
    shown = layout.shown(path, models)
    if shown != str(path):
        return shown
    parts = path.parts
    at = max((i for i, part in enumerate(parts) if part.lower() == layout.OVERRIDES), default=None)
    return "\\".join(("<state>", "models", *parts[at:])) if at is not None else path.name


def _trained_family_problem(c: LoraCandidate, base: str, its_family: str | None, family: str) -> str | None:
    """Why a trained LoRA is not offered for a model of ``family`` (the family it was trained on, from its
    own header, else from the model folder it lives in), or None."""
    recorded = None
    if c.lora is not None:
        try:
            meta = read_safetensors_header(c.lora.path).metadata
        except (FormatError, OSError):
            meta = {}
        recorded = meta.get(TRAINED_FAMILY_KEY) or None
    trained_on = recorded or its_family
    if trained_on is None:
        return f"trained on {base}, whose family is not known: offered for no video model"
    if trained_on != family:
        return f"trained on {base} ({trained_on} family): offered only for a video model of that family"
    return None


def _pick_reports(candidates: list[LoraCandidate], loaded: tuple[LoraIdentity, ...],
                  kind_picks: dict[str, str]) -> list[SlotReport]:  # fmt: skip
    """One report per LoRA kind that loads once: its candidates, the pick, the one loaded and the notes
    of the chain (the pick gone or refused: the first found)."""
    reports = []
    for kind in LORA_PICK_KINDS:
        usable = [c for c in candidates if c.lora is not None and c.lora.kind == kind]
        picked = kind_picks.get(kind)
        if not usable and picked is None:
            continue
        chosen = next((lora for lora in loaded if lora.kind == kind), None)
        names = picks_module.order(c.name for c in usable)
        notes: list[str] = []
        if picked is not None and chosen is not None and chosen.id != picked:
            refused = next((c for c in candidates if c.name == picked), None)
            why = "it is not there any more" if refused is None else (refused.reason or f"it is no {kind} LoRA")
            notes.append(f"the picked {picked} is not used ({why}); using {chosen.id}, the first usable one found")
        elif picked is not None and chosen is None:
            notes.append(f"the picked {picked} is not usable and no other {kind} LoRA is: none loads")
        reports.append(SlotReport(lora_pick_key(kind), SELECTED if chosen is not None else REJECTED, tuple(names),
                                  None if chosen is not None else f"no usable {kind} LoRA", candidates=tuple(names),
                                  picked=picked, chosen=None if chosen is None else chosen.id, notes=tuple(notes),
                                  kind=kind))  # fmt: skip
    return reports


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


def part_ref(source: str, slot: str, name: str) -> str:
    """A part file's name in a bundle's identity: its tree, its role's slot and its file name - never the
    model folder it is in, so moving a model's files between layouts or model folders keeps its bundle id (the
    S11-U5 refs ``overrides/<slot>/<file>`` are exactly these)."""
    return f"{'overrides' if source == layout.OVERRIDE else 'downloaded'}/{slot}/{name}"


def _part_identity(role: str, slot: str, part: Any, hashes: HashCache, fmt: WeightFormat | None = None,
                   assets_from: Path | None = None) -> FileIdentity:  # fmt: skip
    descriptor = fmt.descriptor if fmt is not None else NATIVE_FORMAT
    source = OVERRIDE if part.source == layout.OVERRIDE else DEFAULT
    return FileIdentity(role, source, part_ref(part.source, slot, part.name), part.path, os.stat(part.path).st_size,
                        hashes.sha256(part.path), descriptor, fmt, assets_from=assets_from)  # fmt: skip


def _plain_format(validated: Any, default_header: Callable[[], SafetensorsHeader]) -> str:
    """A candidate's format in plain words: what it was detected as, or why it is refused; ``None``: the default's
    own file (read as stored)."""
    if isinstance(validated, BaseException):
        return f"refused: {_refusal(validated)}"
    if validated is None:
        dtypes = "/".join(sorted({t.dtype for t in default_header().tensors.values()}))
        return plain_words(f"native {dtypes}")
    return plain_words(validated[1].descriptor)


def _short_format(validated: Any, default_header: Callable[[], SafetensorsHeader]) -> str:
    """W39: a usable candidate's format in a few words (:func:`~.weight_formats.short_words`)."""
    if validated is None:
        return short_words("native " + "/".join(sorted({t.dtype for t in default_header().tensors.values()})))
    return short_words(validated[1].descriptor)


def _size(path: Path) -> int:
    try:
        return os.stat(path).st_size
    except OSError:
        return 0


def _chosen_notes(part: Any, default_header: Callable[[], SafetensorsHeader]) -> tuple[tuple[str, str], ...]:
    """W39: the human text in the ``__metadata__`` of the file a slot uses (the header its check read)."""
    try:
        header = default_header() if part.lock else read_safetensors_header(part.path)
    except (OSError, FormatError):
        return ()
    return file_notes(header.metadata)


def _refusal(exc: BaseException) -> str:
    return f"unreadable: {exc}" if isinstance(exc, OSError) else str(exc)


def _chain_reason(outcome: picks_module.Outcome[Any]) -> str:
    """Why a slot with candidates adopted none: the one candidate's reason, or each one's."""
    if len(outcome.refused) == 1:
        return outcome.refused[0][1]
    return "no candidate passed its checks: " + "; ".join(f"{name}: {why}" for name, why in outcome.refused)


def _options(parts: Iterable[Any]) -> tuple[tuple[str, str, str], ...]:
    return tuple((p.name, f"{p.where}\\{p.name}", p.source) for p in parts)


@dataclass(frozen=True)
class ModelChoice:
    """What a video or language model selection chose: the files by role, the reports, the model's name
    (None: every candidate refused, the system default) and every model found (for Settings > Models)."""

    files: dict[str, FileIdentity]
    reports: tuple[SlotReport, ...]
    model: Any
    catalog: tuple[Any, ...]


def select_video(
    models: Path, lock: dict[str, FileIdentity], hashes: HashCache, disabled: frozenset[str] = frozenset(),
    picks: dict[str, str] | None = None,
) -> ModelChoice:
    """The video model and its part files (``models/containment.py``).

    ``lock``: role -> the system ``ltx-2.5`` model's verified file. The model: the Owner's pick (``video-model``), else
    the first found (override models first), else the next usable one, else the system default (the lock's files).
    Each part: its candidates top first (override files, then system files, the lock's first); ``picks[slot]`` first;
    the first that passes every header check (:func:`validate_ltx_file`, against the lock's components) is adopted; a
    model whose part has no usable candidate is refused as a whole."""
    from i_am_the_director_now.models import containment

    picks = picks or {}
    slot_lock = {slot: lock[role].path for slot, role in LTX_SLOTS.items()}
    catalog = tuple(containment.scan_video(models, slot_lock, disabled))
    headers = {slot: _lazy(read_safetensors_header, lock[role].path) for slot, role in LTX_SLOTS.items()}
    by_name = {m.name: m for m in catalog}

    def attempt(name: str) -> tuple[dict[str, FileIdentity], list[SlotReport]]:
        model = by_name[name]
        if model.refused:
            raise SlotRejected(model.refused)
        files: dict[str, FileIdentity] = {}
        reports: list[SlotReport] = []
        for slot, names in model.disabled:
            reports.append(SlotReport(slot, DISABLED, names, DISABLED_REASON))
        for where, problem in model.problems:
            slot = where.rsplit("\\", 1)[-1]
            reports.append(SlotReport(slot, REJECTED, (), problem, where=where))
        for slot, role in LTX_SLOTS.items():
            cands = model.parts[slot]
            if all(p.lock for p in cands):
                files[role] = lock[role]
                continue
            # The lock's file is a candidate only beside another system file (the per-slot picker chooses between them);
            # otherwise it is the chain's end, the shipped default (as before L7).
            beside = any(p.source == layout.SYSTEM and not p.lock for p in cands)
            offered = [p for p in cands if beside or not p.lock]
            by = {p.name: p for p in offered}
            lock_part = next((p for p in cands if p.lock), None)

            # S14: every candidate's format is detected first (header only; nothing is hashed), so each one is shown
            # in plain words and the fallback tries the kept-4-bit (NVFP4) ones last: without a pick the slot keeps
            # what it used before NVFP4 was readable (a pick chooses NVFP4).
            validated: dict[str, Any] = {}
            for n, part in by.items():
                if part.lock:
                    continue
                manifest_path = part.path.parent / MANIFEST_NAME
                try:
                    validated[n] = validate_ltx_file(slot, part.path, headers,
                                                     manifest_path if manifest_path.is_file() else None)  # fmt: skip
                except (SlotRejected, OSError) as exc:
                    validated[n] = exc
            # W39 (the Owner: every usable candidate, the official file included): beside a usable file of yours the
            # lock's file is a choice too, tried last (after the 4-bit ones), exactly where the chain ended before: a
            # selection without a pick is unchanged; with none of yours usable it stays the chain's end.
            lock_last = None
            if lock_part is not None and not beside and any(not isinstance(v, BaseException) for v in validated.values()):
                offered = [*offered, lock_part]
                by = {p.name: p for p in offered}
                lock_last = lock_part.name
            kept_4bit = {n for n, v in validated.items() if not isinstance(v, BaseException) and v[1].kept}
            order = [n for n in by if n not in kept_4bit and n != lock_last] + [n for n in by if n in kept_4bit]
            order += [lock_last] if lock_last is not None else []

            def check(n: str, slot: str = slot, role: str = role, by: dict = by,
                      validated: dict = validated) -> tuple[FileIdentity, Any]:  # fmt: skip
                part = by[n]
                if part.lock:
                    return lock[role], None
                if isinstance(validated[n], BaseException):
                    raise validated[n]
                manifest, fmt, borrow = validated[n]
                return _part_identity(role, slot, part, hashes, fmt, lock[role].path if borrow else None), manifest

            formats = tuple((n, _plain_format(validated.get(n), headers[slot]) if not by[n].lock
                             else _plain_format(None, headers[slot])) for n in by)  # fmt: skip
            outcome = picks_module.run_chain(order, picks.get(slot), check, (SlotRejected, OSError), reason=_refusal,
                                             keep_order=True)  # fmt: skip
            several = len(by) > 1 or outcome.picked is not None
            chain = dict(candidates=outcome.candidates, picked=outcome.picked, chosen=outcome.name,
                         notes=outcome.notes, options=_options(offered)) if several else {}  # fmt: skip
            if outcome.name is None and lock_part is None:
                raise SlotRejected(f"{slot}: {_chain_reason(outcome)}")
            identity, manifest = outcome.value if outcome.name is not None else (lock[role], None)
            files[role] = identity
            chosen = by[outcome.name] if outcome.name is not None else lock_part
            refused_override = any(by[n].source == layout.OVERRIDE for n, _ in outcome.refused)
            status = REJECTED if refused_override and chosen.source != layout.OVERRIDE else SELECTED
            reason = _chain_reason(outcome) if status == REJECTED else None
            usable = tuple(n for n in by if by[n].lock or not isinstance(validated.get(n), BaseException))
            short = tuple((n, _short_format(validated.get(n), headers[slot]) if not by[n].lock
                           else _short_format(None, headers[slot])) for n in usable)  # fmt: skip
            reports.append(SlotReport(slot, status, tuple(by), reason, manifest,
                                      format=identity.format, move_to=chosen.move_to, where=chosen.where,
                                      source=chosen.source, formats=formats, usable=usable, short_formats=short,
                                      sizes=tuple((n, _size(by[n].path)) for n in usable),
                                      file_notes=_chosen_notes(chosen, headers[slot]), **chain))  # fmt: skip
        return files, reports

    names = [m.name for m in catalog]
    outcome = picks_module.run_chain(names, picks.get(picks_module.VIDEO_MODEL), attempt, (SlotRejected, OSError),
                                     reason=_refusal, keep_order=True,
                                     default=f"the system video model {layout.SYSTEM_VIDEO_MODEL} as downloaded")  # fmt: skip
    reports: list[SlotReport] = []
    if outcome.name is None:
        files = dict(lock)
        chosen = None
    else:
        files, reports = outcome.value
        chosen = by_name[outcome.name]
    if len(names) > 1 or outcome.picked is not None or outcome.refused:
        reports.insert(0, SlotReport(picks_module.VIDEO_MODEL, SELECTED if chosen is not None else REJECTED,
                                     tuple(names), None if chosen is not None else _chain_reason(outcome),
                                     candidates=tuple(names), picked=outcome.picked, chosen=outcome.name,
                                     notes=outcome.notes, options=tuple((m.name, m.where, m.source) for m in catalog)))  # fmt: skip
    return ModelChoice(files, tuple(reports), chosen, catalog)


def select_language(
    models: Path, lock: dict[str, FileIdentity], hashes: HashCache, disabled: frozenset[str] = frozenset(),
    picks: dict[str, str] | None = None,
) -> ModelChoice:
    """The language model the director runs and its two files: the Owner's pick (``director``), else the
    first found (override models first), else the next usable one, else the system default (the lock's pair). A pair
    other than the lock's passes :func:`validate_director_pair` against it; the director's startup probe has the last
    word (``steering.director.start_director_service``)."""
    from i_am_the_director_now.models import containment

    model_role, mmproj_role = DIRECTOR.files
    roles = {containment.MODEL_PART: model_role, containment.MMPROJ_PART: mmproj_role}
    catalog = tuple(containment.scan_language(models, {p: lock[r].path for p, r in roles.items()}, disabled))
    by_name = {m.name: m for m in catalog}
    default_model = _lazy(read_gguf_header, lock[model_role].path)
    default_mmproj = _lazy(read_gguf_header, lock[mmproj_role].path)

    def attempt(name: str) -> tuple[dict[str, FileIdentity], dict[str, Any] | None]:
        model = by_name[name]
        if model.refused:
            raise SlotRejected(model.refused)
        parts = model.parts
        if all(p.lock for p in parts.values()):
            return {r: lock[r] for r in roles.values()}, None
        validate_director_pair(parts[containment.MODEL_PART].path, parts[containment.MMPROJ_PART].path, default_model,
                               default_mmproj)  # fmt: skip
        manifest_path = parts[containment.MODEL_PART].path.parent / MANIFEST_NAME
        manifest = validate_director_manifest(manifest_path) if manifest_path.is_file() else None
        files = {}
        for part, role in roles.items():
            p = parts[part]
            files[role] = lock[role] if p.lock else FileIdentity(
                role, OVERRIDE if p.source == layout.OVERRIDE else DEFAULT, part_ref(p.source, DIRECTOR_SLOT, p.name),
                p.path, os.stat(p.path).st_size, hashes.sha256(p.path))  # fmt: skip
        return files, manifest

    names = [m.name for m in catalog]
    outcome = picks_module.run_chain(names, picks.get(DIRECTOR_SLOT), attempt, (SlotRejected, OSError), reason=_refusal,
                                     keep_order=True)  # fmt: skip
    if DIRECTOR_SLOT in disabled:  # the overrides are not read: their entry names only
        ignored = _names(layout.overrides_root(models) / DIRECTOR_SLOT) + tuple(
            n for d in containment._subdirs(layout.kind_root(models, layout.OVERRIDE, layout.LANGUAGE))
            for n in _names(d))  # fmt: skip
        if ignored:
            return ModelChoice({r: lock[r] for r in roles.values()},
                               (SlotReport(DIRECTOR_SLOT, DISABLED, ignored, DISABLED_REASON),), None, catalog)
    chosen = by_name.get(outcome.name) if outcome.name is not None else None
    files, manifest = outcome.value if outcome.value is not None else ({r: lock[r] for r in roles.values()}, None)
    overridden = [m for m in catalog if m.source == layout.OVERRIDE]
    reports: tuple[SlotReport, ...] = ()
    if overridden or len(names) > 1 or outcome.picked is not None or outcome.refused:
        own = chosen is not None and chosen.source == layout.OVERRIDE
        status = SELECTED if own or not outcome.refused else REJECTED
        moved = chosen.move_to if chosen is not None else None
        file_names = tuple(p.name for p in chosen.parts.values()) if chosen is not None else ()
        reports = (SlotReport(DIRECTOR_SLOT, status, file_names, None if status == SELECTED else _chain_reason(outcome),
                              manifest, candidates=tuple(names), picked=outcome.picked, chosen=outcome.name,
                              notes=outcome.notes, move_to=moved, where=None if chosen is None else chosen.where,
                              source=None if chosen is None else chosen.source,
                              options=tuple((m.name, m.where, m.source) for m in catalog)),)  # fmt: skip
    return ModelChoice(files, reports, chosen, catalog)


def _disabled_report(root: Path, slot: str) -> SlotReport | None:
    """The report of a slot ignored by ``IATDN_DISABLE_OVERRIDES``: its entry names only (nothing is
    opened or hashed); ``None`` when the slot is empty anyway."""
    names = _names(root / slot)
    return SlotReport(slot, DISABLED, names, DISABLED_REASON) if names else None


def _names(directory: Path) -> tuple[str, ...]:
    try:
        return tuple(sorted((e.name + ("\\" if e.is_dir() else "") for e in directory.iterdir()), key=str.lower))
    except OSError:
        return ()


def rejected_by_validation(slot: SlotReport, reason: str) -> SlotReport:
    """``slot`` (selected by its header checks) rejected by a later real validation."""
    notes = (*slot.notes, f"{slot.chosen or slot.slot} failed its startup check: using the shipped default")
    return replace(slot, status=REJECTED, reason=reason, notes=notes if slot.candidates else slot.notes)
