"""Video and language models contained in their folders (stdlib only, header reads only, no hashing).

The project owner's decisions of 2026-11-25: what the system installed lives in ``.local\\models\\downloaded\\``, what the
user loads by hand in ``.local\\models\\overrides\\``, the same shape; "Overrides should act like an overlay/replacement when
available"; "Everything for a model is contained in its folder"; video "should be handled the same way so we could offer
more than one contained video model"; the director is a role, not a model name. The layout: :mod:`.layout`.

**A video model** is ``<tree>\\video\\<model>\\`` with one folder per LTX loader slot (:data:`.layout.VIDEO_PARTS`), its
LoRAs in ``lora\\<name>\\`` and (overrides only) the actors' trained LoRAs in ``trained\\<actor-n>\\``. A part folder holds
one checkpoint or several (the U5 per-slot picker chooses; with no pick the first found). The scan reads exactly those
sub-paths of a model folder and never lists the model folder itself (``trained\\`` is the user's private cast data: it is
read only by the LoRA selection, and not at all when ``IATDN_DISABLE_OVERRIDES`` names ``trained``). The system model's
``training\\`` (the trainer's dev transformer, :func:`.layout.training_dir`) is not read here either: it is
no render part, no LoRA and no part of a bundle's identity.

* **Overlay** (as the image models, L6): ``overrides\\video\\<model>\\`` overlays ``downloaded\\video\\<model>\\`` part by
  part: a part's candidates are the override's files first (case-insensitive name order), then the system's (the
  lock's verified file first); a file of the same name in the override replaces the system one. A part the override
  does not have is the system copy's. Each candidate is checked when the bundle is selected (``models/overrides.py``);
  one that fails falls back to the next, the lock's file last.
* **Several models.** Another folder ``<tree>\\video\\<other>\\`` is complete, or names its base in
  ``video-model.toml`` (``base = "ltx-2.5"``; optional ``family``) and inherits every part it lacks (and its LoRAs) from
  the base as the base resolves (overlay included). An incomplete folder without a base is shown, never used.
* **Family.** ``video-model.toml`` ``family``, else the base's, else ``ltx`` for the system model, else read from its
  transformer's header (:data:`VIDEO_FAMILIES` markers). The app runs the LTX family only: a model of another family is
  shown "family not supported yet" and never loaded (engine and training adapters for other families do not exist).

**A language model** (the director) is ``<tree>\\language\\<model>\\`` holding its GGUF and its vision projector under their
original file names; which is which is read from the GGUF header (a projector has architecture ``clip`` or type
``mmproj``); when the header cannot tell, of two files the smaller is the projector; anything else is ambiguous (shown,
never used). The override overlays the system copy part by part (model, projector).

**Old layouts** keep working, flagged "move to <new path>": the lock's files in ``downloaded\\ltx\\`` and
``downloaded\\director\\``, the slot folders ``overrides\\{transformer, text_encoder, video_vae, audio_vae,
spatial_upscaler}\\`` (parts of ``ltx-2.5``), ``overrides\\director\\`` (a pair directly in it: the override of
``gemma-4-E2B``; a pair per subfolder: a model of that name), and the old LTX LoRA places
``overrides\\lora\\<name>\\`` (I3) and ``lora\\ltx-2.5\\<name>\\`` (U5), whose LoRAs now belong in
``overrides\\video\\ltx-2.5\\lora\\<name>\\`` (the user's).
"""

from __future__ import annotations

import tomllib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from i_am_the_director_now.domain.user_error import UserError
from i_am_the_director_now.models import layout
from i_am_the_director_now.models.formats import (
    FormatError,
    read_gguf_header,
    read_safetensors_header,
    refusal,
    sniff,
    toml_refusal,
)

PARTIAL_SUFFIXES = (".part", ".partial", ".tmp", ".crdownload", ".download", ".incomplete", ".aria2")
IGNORED = frozenset({".cache", ".gitattributes", "readme.md", "license.md", "license", "license.txt", "manifest.toml"})
VIDEO_MANIFEST_KEYS = frozenset({"base", "family", "source", "notes"})
SUPPORTED_VIDEO_FAMILIES = (layout.LTX_FAMILY,)
# Tensor-name markers of a video transformer's family (read in this order; the first family with a marker wins).
VIDEO_FAMILIES: dict[str, tuple[str, ...]] = {
    "wan": ("patch_embedding.weight", ".self_attn.q.weight", ".cross_attn.k_img.weight", "text_embedding.0.weight"),
    "hunyuan-video": ("double_blocks.0.img_attn_qkv.weight", "txt_in.individual_token_refiner"),
    "mochi": ("t5_y_embedder", "joint_blocks"),
    "cogvideox": ("patch_embed.text_proj", "transformer_blocks.0.norm1.linear"),
    layout.LTX_FAMILY: ("audio_attn", "video_to_audio", "audio_to_video", "adaln_single", ".attn1.", "scale_shift_table"),
}
FAMILY_LABELS = {layout.LTX_FAMILY: "LTX", "wan": "Wan", "hunyuan-video": "HunyuanVideo", "mochi": "Mochi",
                 "cogvideox": "CogVideoX"}  # fmt: skip
MODEL_PART, MMPROJ_PART = "model", "mmproj"  # a language model's parts
LANGUAGE_PARTS = (MODEL_PART, MMPROJ_PART)
OVERLAY_OFF = "overrides-lora"  # the disable name of the LoRAs under overrides\ (models.overrides.DISABLE_NAMES)


class ModelRefused(UserError, ValueError):
    """A model folder the app cannot use; the message is user-facing."""


@dataclass(frozen=True)
class PartFile:
    """One candidate file of a part."""

    name: str  # its file name (the picker's name)
    path: Path
    source: str  # layout.SYSTEM | layout.OVERRIDE
    where: str  # its folder as the page shows it
    move_to: str | None = None  # an old layout: the folder it belongs in
    lock: bool = False  # the lock's verified file (models.lock.json): trusted, never re-checked or hashed here

    def to_json(self) -> dict[str, Any]:
        return {"name": self.name, "path": f"{self.where}\\{self.name}", "source": self.source, "move_to": self.move_to,
                "lock": self.lock}  # fmt: skip


@dataclass(frozen=True)
class LoraFolder:
    """One folder of LoRA folders a video model reads, in reading order."""

    path: Path
    ref_root: str  # how its files are named in a bundle's identity (lora/<model>, the old overrides/lora)
    group: str  # its reports' prefix (lora/<model>; lora for the old overrides\lora)
    source: str  # layout.SYSTEM | layout.OVERRIDE | LEGACY_LORA (U5's lora\ltx-2.5\, on by default as before)
    model: str  # the video model it belongs to
    legacy: str | None = None  # an old layout: "overrides-lora" | "lora-root"
    skip: frozenset[str] = frozenset()  # entry names (lower case) that are no LTX LoRA (an image base's old folder)


LEGACY_LORA = "lora"  # U5's lora\ltx-2.5\: neither tree; read as before (on by default), flagged "move to"


@dataclass(frozen=True)
class VideoModel:
    name: str
    family: str | None
    family_evidence: str
    base: str | None
    source: str  # OVERRIDE when any of its own parts or LoRA folders comes from the overrides tree
    where: str  # its folder as the page shows it (the override's when it has one)
    parts: dict[str, tuple[PartFile, ...]]  # slot -> candidates, top first (inherited parts appended)
    inherited: tuple[str, ...] = ()  # the slots it takes from its base
    loras: tuple[LoraFolder, ...] = ()
    refused: str | None = None
    notes: tuple[str, ...] = ()
    problems: tuple[tuple[str, str], ...] = ()  # (part folder shown, why it is not read)
    disabled: tuple[tuple[str, tuple[str, ...]], ...] = ()  # (slot, names) ignored by IATDN_DISABLE_OVERRIDES
    move_to: str | None = None

    def to_json(self) -> dict[str, Any]:
        return {"name": self.name, "family": self.family, "family_evidence": self.family_evidence, "base": self.base,
                "source": self.source, "where": self.where, "refused": self.refused, "notes": list(self.notes),
                "inherited": list(self.inherited), "move_to": self.move_to,
                "parts": {slot: [p.to_json() for p in files] for slot, files in self.parts.items()},
                "problems": [list(p) for p in self.problems]}  # fmt: skip


@dataclass(frozen=True)
class LanguageModel:
    name: str
    source: str
    where: str
    parts: dict[str, PartFile]  # MODEL_PART / MMPROJ_PART -> the file (after the overlay)
    evidence: dict[str, str] = field(default_factory=dict)  # part -> how it was told apart (header | size)
    refused: str | None = None
    move_to: str | None = None

    def to_json(self) -> dict[str, Any]:
        return {"name": self.name, "source": self.source, "where": self.where, "refused": self.refused,
                "move_to": self.move_to, "parts": {k: v.to_json() for k, v in self.parts.items()},
                "evidence": dict(self.evidence)}  # fmt: skip


# --- helpers ----------------------------------------------------------------------------------------------------


def order(names: Iterable[str]) -> list[str]:
    return sorted(names, key=lambda n: (n.lower(), n))


def _subdirs(folder: Path) -> list[Path]:
    """The model folders of a kind folder (``<tree>\\video\\``): only names are read."""
    try:
        return sorted((p for p in folder.iterdir() if p.is_dir()), key=lambda p: (p.name.lower(), p.name))
    except OSError:
        return []


def part_files(folder: Path) -> tuple[list[Path], str | None]:
    """The files of one part folder, and why it cannot be read (a subfolder, an unfinished download), if so."""
    try:
        entries = sorted(folder.iterdir(), key=lambda p: (p.name.lower(), p.name))
    except OSError:
        return [], None
    dirs = [e.name for e in entries if e.is_dir() and e.name.lower() not in IGNORED]
    if dirs:
        return [], f"contains folder(s) {', '.join(dirs)}; a part folder holds files only"
    files = [e for e in entries if e.is_file() and e.name.lower() not in IGNORED]
    partial = [f.name for f in files if f.name.lower().endswith(PARTIAL_SUFFIXES)]
    if partial:
        return [], f"{partial[0]} looks like an unfinished download"
    if not files and any(e.name.lower() == "manifest.toml" for e in entries):
        return [], ("ambiguous: no model file (only manifest.toml); keep one checkpoint or more plus an optional "
                    "manifest.toml")  # fmt: skip
    return files, None


def read_video_manifest(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise ModelRefused(toml_refusal(layout.VIDEO_MANIFEST, exc)) from None
    unknown = sorted(set(data) - VIDEO_MANIFEST_KEYS)
    if unknown:
        raise ModelRefused(f"{layout.VIDEO_MANIFEST} has unknown key(s) {', '.join(unknown)}; allowed: "
                           f"{', '.join(sorted(VIDEO_MANIFEST_KEYS))}")  # fmt: skip
    for key in ("base", "family"):
        if key in data and (not isinstance(data[key], str) or not data[key].strip()):
            raise ModelRefused(f"{layout.VIDEO_MANIFEST} {key} is a non-empty string")
    return data


def video_family_of(path: Path) -> str | None:
    """A video transformer's family from its header's tensor names (:data:`VIDEO_FAMILIES`), or None. A GGUF's names
    are its tensor infos' (ADR 0035; its key/value metadata is not read)."""
    try:
        kind = sniff(path)
        if kind == "gguf":
            names = [t.name for t in read_gguf_header(path).tensors]
        elif kind == "safetensors":
            names = list(read_safetensors_header(path).tensors)
        else:
            return None
    except (FormatError, OSError):
        return None
    for family, markers in VIDEO_FAMILIES.items():
        if any(marker in name for name in names for marker in markers):
            return family
    return None


# --- video ------------------------------------------------------------------------------------------------------


@dataclass
class _Own:
    """What one video model's own folders hold (before its base)."""

    name: str
    folders: list[tuple[str, Path]] = field(default_factory=list)  # (source, model folder)
    parts: dict[str, list[PartFile]] = field(default_factory=dict)
    manifest: dict[str, Any] = field(default_factory=dict)
    loras: list[LoraFolder] = field(default_factory=list)
    problems: list[tuple[str, str]] = field(default_factory=list)
    disabled: dict[str, tuple[str, ...]] = field(default_factory=dict)
    error: str | None = None
    override: bool = False
    legacy: bool = False  # anything of it was found in an old layout


def _add(own: _Own, slot: str, files: list[PartFile]) -> None:
    have = {p.name.lower() for p in own.parts.setdefault(slot, [])}
    own.parts[slot] += [p for p in files if p.name.lower() not in have]


def scan_video(models: Path, lock: Mapping[str, Path] | None = None, disabled: Iterable[str] = ()) -> list[VideoModel]:
    """Every video model installed, in "first found" order (override models first, then case-insensitive name order).

    ``lock``: slot -> the system ``ltx-2.5`` model's verified file (``models.resolver.resolve_bundle``), wherever it is
    (its place in the layout, or ``downloaded\\ltx\\``). ``disabled``: ``IATDN_DISABLE_OVERRIDES`` (a slot name skips
    that part's override folders; ``overrides-lora`` the LoRAs under overrides; ``lora`` every LoRA folder but the
    trained ones, which the selection reports as disabled)."""
    models = Path(models)
    disabled = frozenset(disabled)
    all_off = set(layout.VIDEO_PARTS) <= disabled and OVERLAY_OFF in disabled
    lock = dict(lock or {})
    owns: dict[str, _Own] = {}

    def own_of(name: str) -> _Own:
        key = name.lower()
        if key not in owns:
            owns[key] = _Own(name)
        return owns[key]

    show = lambda p: layout.shown(p, models)  # noqa: E731
    trees = [(layout.OVERRIDE, layout.kind_root(models, layout.OVERRIDE, layout.VIDEO)),
             (layout.SYSTEM, layout.kind_root(models, layout.SYSTEM, layout.VIDEO))]
    for source, root in trees:
        for folder in _subdirs(root):
            own = own_of(folder.name)
            own.folders.append((source, folder))
    if lock:
        own_of(layout.SYSTEM_VIDEO_MODEL)
    legacy_slots = {slot: layout.overrides_root(models) / slot for slot in layout.VIDEO_PARTS}
    if any(p.is_dir() and _has_entries(p) for p in legacy_slots.values()):
        own_of(layout.SYSTEM_VIDEO_MODEL)
    if all_off:  # IATDN_DISABLE_OVERRIDES=1: a model only the overrides hold is not there (never read further)
        owns = {k: o for k, o in owns.items() if k == layout.SYSTEM_VIDEO_MODEL.lower() or layout.SYSTEM in dict(o.folders)}
    for own in owns.values():
        sources = dict(own.folders)
        for source in (layout.OVERRIDE, layout.SYSTEM):
            folder = sources.get(source)
            if folder is None:
                continue
            try:
                for key, value in read_video_manifest(folder / layout.VIDEO_MANIFEST).items():
                    own.manifest.setdefault(key, value)  # the override's first
            except ModelRefused as exc:
                own.error = own.error or refusal(exc)
        for slot in layout.VIDEO_PARTS:
            layers: list[tuple[str, Path, str | None]] = []  # (source, part folder, move_to)
            if layout.OVERRIDE in sources:
                layers.append((layout.OVERRIDE, sources[layout.OVERRIDE] / slot, None))
            if own.name.lower() == layout.SYSTEM_VIDEO_MODEL.lower():
                layers.append((layout.OVERRIDE, legacy_slots[slot], layout.video_part_destination(models, slot)))
            if layout.SYSTEM in sources:
                layers.append((layout.SYSTEM, sources[layout.SYSTEM] / slot, None))
            for source, folder, move_to in layers:
                if not folder.is_dir():
                    continue
                if source == layout.OVERRIDE and slot in disabled:
                    names = tuple(p.name for p in sorted(folder.iterdir(), key=lambda p: p.name.lower()))
                    if names:
                        own.disabled[slot] = (*own.disabled.get(slot, ()), *names)
                    continue
                files, problem = part_files(folder)
                if problem is not None:
                    own.problems.append((show(folder), problem))
                    continue
                if move_to is not None and files:
                    own.legacy = True
                if source == layout.OVERRIDE and files:
                    own.override = True
                lock_path = lock.get(slot) if own.name.lower() == layout.SYSTEM_VIDEO_MODEL.lower() else None
                entries = [PartFile(f.name, f, source, show(folder), move_to,
                                    lock_path is not None and _same(f, lock_path)) for f in files]  # fmt: skip
                if source == layout.SYSTEM:  # the lock's file first among the system's
                    entries.sort(key=lambda p: (not p.lock, p.name.lower(), p.name))
                _add(own, slot, entries)
            lock_path = lock.get(slot) if own.name.lower() == layout.SYSTEM_VIDEO_MODEL.lower() else None
            if lock_path is not None and not any(p.lock for p in own.parts.get(slot, ())):
                canonical = layout.video_part_dir(models, layout.SYSTEM, layout.SYSTEM_VIDEO_MODEL, slot)
                legacy = not _inside(lock_path, canonical)
                own.legacy = own.legacy or legacy
                _add(own, slot, [PartFile(lock_path.name, lock_path, layout.SYSTEM, show(lock_path.parent),
                                          show(canonical) if legacy else None, True)])  # fmt: skip
        own.loras = _video_lora_folders(models, own, sources, disabled)
        if any(f.source == layout.OVERRIDE for f in own.loras):
            own.override = own.override or any(f.path.is_dir() and _has_entries(f.path) for f in own.loras
                                               if f.source == layout.OVERRIDE)  # fmt: skip
    resolved: dict[str, VideoModel] = {}
    for key in owns:
        _resolve(key, owns, resolved, models, ())
    return sorted(resolved.values(), key=lambda m: (m.source != layout.OVERRIDE, m.name.lower(), m.name))


def _has_entries(folder: Path) -> bool:
    try:
        return any(True for _ in folder.iterdir())
    except OSError:
        return False


def _same(a: Path, b: Path) -> bool:
    import os

    return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def _inside(path: Path, folder: Path) -> bool:
    import os

    return os.path.normcase(os.path.abspath(Path(path).parent)) == os.path.normcase(os.path.abspath(folder))


def _video_lora_folders(models: Path, own: _Own, sources: Mapping[str, Path], disabled: frozenset[str]) -> list[LoraFolder]:
    """A model's own LoRA folders in reading order: the override's, the old places (``ltx-2.5`` only), the system's."""
    name = own.name
    system = name.lower() == layout.SYSTEM_VIDEO_MODEL.lower()
    out: list[LoraFolder] = []
    ref = f"{layout.LORA}/{name}"
    if layout.OVERRIDE in sources and OVERLAY_OFF not in disabled:
        out.append(LoraFolder(sources[layout.OVERRIDE] / layout.LORA, ref, ref, layout.OVERRIDE, name))
    if system:
        if OVERLAY_OFF not in disabled:
            out.append(LoraFolder(layout.legacy_overrides_lora_root(models), f"overrides/{layout.LORA}", layout.LORA,
                                  layout.OVERRIDE, name, "overrides-lora",
                                  frozenset(b.lower() for b in layout.IMAGE_BASES)))  # fmt: skip
        out.append(LoraFolder(layout.lora_base_dir(models, layout.LTX_BASE), f"{layout.LORA}/{layout.LTX_BASE}",
                              f"{layout.LORA}/{layout.LTX_BASE}", LEGACY_LORA, name, "lora-root"))  # fmt: skip
    if layout.SYSTEM in sources:
        out.append(LoraFolder(sources[layout.SYSTEM] / layout.LORA, ref, ref, layout.SYSTEM, name))
    return out


def _resolve(key: str, owns: dict[str, _Own], resolved: dict[str, VideoModel], models: Path,
             seen: tuple[str, ...]) -> VideoModel | None:  # fmt: skip
    if key in resolved:
        return resolved[key]
    own = owns[key]
    sources = dict(own.folders)
    where_folder = sources.get(layout.OVERRIDE) or sources.get(layout.SYSTEM)
    where = layout.shown(where_folder, models) if where_folder is not None else \
        layout.shown(layout.model_dir(models, layout.SYSTEM, layout.VIDEO, own.name), models)  # fmt: skip
    source = layout.OVERRIDE if own.override else layout.SYSTEM
    move_to = layout.shown(layout.model_dir(models, layout.SYSTEM, layout.VIDEO, own.name), models) if own.legacy \
        and layout.SYSTEM not in sources else None  # fmt: skip
    common = dict(name=own.name, source=source, where=where, problems=tuple(own.problems),
                  disabled=tuple(own.disabled.items()), move_to=move_to)  # fmt: skip
    parts = {slot: tuple(own.parts.get(slot, ())) for slot in layout.VIDEO_PARTS}
    if own.error is not None:
        model = VideoModel(family=None, family_evidence="", base=None, parts=parts, loras=tuple(own.loras),
                           refused=own.error, **common)  # fmt: skip
        resolved[key] = model
        return model
    base_name = own.manifest.get("base")
    base: VideoModel | None = None
    notes: list[str] = []
    refused = None
    if base_name is not None:
        base_key = str(base_name).lower()
        if base_key == key or base_key in seen:
            refused = f"{layout.VIDEO_MANIFEST} names base {base_name!r}, which leads back to this model"
        elif base_key not in owns:
            refused = f"its base {base_name!r} ({layout.VIDEO_MANIFEST}) is not installed"
        else:
            base = _resolve(base_key, owns, resolved, models, (*seen, key))
            if base is not None and base.refused:
                refused = f"its base {base.name} is not usable: {base.refused}"
    family, evidence = None, ""
    if "family" in own.manifest:
        family, evidence = str(own.manifest["family"]).strip().lower(), f"{layout.VIDEO_MANIFEST} family"
    elif base is not None and base.family is not None:
        family, evidence = base.family, f"its base {base.name}"
    elif key == layout.SYSTEM_VIDEO_MODEL.lower():
        family, evidence = layout.LTX_FAMILY, "the system LTX-2.5 model, pinned in models.lock.json"
    elif parts["transformer"]:
        found = video_family_of(parts["transformer"][0].path)
        if found is not None:
            family, evidence = found, f"the tensor names of {parts['transformer'][0].name}"
    if base is not None and base.family is not None and family is not None and family != base.family:
        refused = refused or f"its family {family} is not its base {base.name}'s ({base.family})"
    inherited: list[str] = []
    if base is not None and refused is None:
        for slot in layout.VIDEO_PARTS:
            if not parts[slot]:
                inherited.append(slot)
            have = {p.name.lower() for p in parts[slot]}
            parts[slot] = (*parts[slot], *(p for p in base.parts[slot] if p.name.lower() not in have))
    loras = (*own.loras, *(base.loras if base is not None and refused is None else ()))
    if refused is None and family is not None and family not in SUPPORTED_VIDEO_FAMILIES:
        label = FAMILY_LABELS.get(family, family)
        refused = f"family {label} not supported yet (it is shown, never loaded: the app runs LTX models only)"
    missing = [slot for slot in layout.VIDEO_PARTS if not parts[slot]]
    if refused is None and missing:
        why = "and no base named in video-model.toml" if base is None else f"and its base {base.name} has none"
        if all(slot in dict(own.disabled) for slot in missing):
            why = "its override parts are ignored by IATDN_DISABLE_OVERRIDES"
        refused = f"incomplete: no {', '.join(missing)} ({why})"
    if inherited:
        notes.append(f"{', '.join(inherited)} from its base {base.name}")  # type: ignore[union-attr]
    model = VideoModel(family=family, family_evidence=evidence, base=base.name if base is not None else None,
                       parts=parts, inherited=tuple(inherited), loras=tuple(loras), refused=refused, notes=tuple(notes),
                       **common)  # fmt: skip
    resolved[key] = model
    return model


# --- language ---------------------------------------------------------------------------------------------------


def classify_gguf(files: list[Path]) -> tuple[dict[str, Path], dict[str, str]]:
    """Which GGUF of a folder is the model and which the projector (by header; of two files the smaller is the
    projector when a header cannot tell). Raises :class:`ModelRefused` when it is ambiguous."""
    roles: dict[Path, str | None] = {}
    for f in files:
        try:
            if sniff(f) != "gguf":
                raise ModelRefused(f"{f.name} is not a GGUF file")
            header = read_gguf_header(f)
        except (FormatError, OSError) as exc:
            raise ModelRefused(f"{f.name}: {refusal(exc)}") from None
        arch, kind = header.get("general.architecture"), header.get("general.type")
        if arch == "clip" or kind == "mmproj":
            roles[f] = MMPROJ_PART
        elif isinstance(arch, str) and arch:
            roles[f] = MODEL_PART
        else:
            roles[f] = None
    names = ", ".join(f.name for f in files)
    by_role = {role: [f for f, r in roles.items() if r == role] for role in LANGUAGE_PARTS}
    if any(len(v) > 1 for v in by_role.values()) or len(files) > 2:
        raise ModelRefused(f"ambiguous: {names} - a language model folder holds one model GGUF and its vision "
                           "projector (mmproj)")  # fmt: skip
    if all(r is not None for r in roles.values()):
        return {r: f for f, r in roles.items() if r is not None}, {r: "header" for r in roles.values() if r}  # type: ignore[misc]
    if len(files) == 2:
        small, large = sorted(files, key=lambda f: f.stat().st_size)
        if small.stat().st_size == large.stat().st_size:
            raise ModelRefused(f"ambiguous: {names} - their headers do not say which is the projector and they are the "
                               "same size")  # fmt: skip
        known = {f: r for f, r in roles.items() if r is not None}
        if any(known.get(f) not in (None, role) for f, role in ((small, MMPROJ_PART), (large, MODEL_PART))):
            raise ModelRefused(f"ambiguous: {names} - the header of one contradicts the size rule")
        return {MMPROJ_PART: small, MODEL_PART: large}, {MMPROJ_PART: "size (the smaller file)",
                                                         MODEL_PART: "size (the larger file)"}  # fmt: skip
    raise ModelRefused(f"ambiguous: the header of {names} does not say whether it is the model or the projector")


def _gguf_files(folder: Path) -> tuple[list[Path], str | None]:
    files, problem = part_files(folder) if folder.is_dir() else ([], None)
    if problem is not None and "folder(s)" in problem:
        files, problem = [p for p in folder.iterdir() if p.is_file() and p.name.lower() not in IGNORED], None
    return [f for f in files if f.suffix.lower() == ".gguf"], problem


def scan_language(models: Path, lock: Mapping[str, Path] | None = None, disabled: Iterable[str] = (),
                  director_slot: str = layout.LEGACY_DIRECTOR) -> list[LanguageModel]:  # fmt: skip
    """Every language model installed, in "first found" order (override models first, then name order). ``lock``:
    part (``model`` / ``mmproj``) -> the system ``gemma-4-E2B`` model's verified file. ``disabled`` with ``director``:
    the overrides (new and old places) are not read."""
    models = Path(models)
    use_overrides = director_slot not in frozenset(disabled)
    show = lambda p: layout.shown(p, models)  # noqa: E731
    lock = dict(lock or {})
    # name (lower) -> list of layers (source, folder, move_to), top first
    layers: dict[str, tuple[str, list[tuple[str, Path, str | None]]]] = {}

    def add(name: str, source: str, folder: Path, move_to: str | None) -> None:
        entry = layers.setdefault(name.lower(), (name, []))
        entry[1].append((source, folder, move_to))

    if use_overrides:
        for folder in _subdirs(layout.kind_root(models, layout.OVERRIDE, layout.LANGUAGE)):
            add(folder.name, layout.OVERRIDE, folder, None)
        old = layout.overrides_root(models) / director_slot
        if old.is_dir():
            if any(p.is_file() and p.suffix.lower() == ".gguf" for p in old.iterdir()):
                add(layout.SYSTEM_LANGUAGE_MODEL, layout.OVERRIDE, old, layout.language_destination(models))
            for sub in _subdirs(old):
                add(sub.name, layout.OVERRIDE, sub, layout.language_destination(models, sub.name))
    for folder in _subdirs(layout.kind_root(models, layout.SYSTEM, layout.LANGUAGE)):
        add(folder.name, layout.SYSTEM, folder, None)
    if lock:
        layers.setdefault(layout.SYSTEM_LANGUAGE_MODEL.lower(), (layout.SYSTEM_LANGUAGE_MODEL, []))
    found: list[LanguageModel] = []
    for key, (name, stack) in layers.items():
        stack.sort(key=lambda layer: layer[0] != layout.OVERRIDE)  # overrides first (stable: new place first)
        parts: dict[str, PartFile] = {}
        evidence: dict[str, str] = {}
        refused = None
        move_to = None
        override = False
        system_lock = key == layout.SYSTEM_LANGUAGE_MODEL.lower()
        for source, folder, dest in stack:
            files, problem = _gguf_files(folder)
            if problem is not None:
                refused = refused or f"{show(folder)}: {problem}"
                continue
            if not files:
                continue
            locked = {role: p for role, p in lock.items() if system_lock and source == layout.SYSTEM
                      and any(_same(f, p) for f in files)}  # fmt: skip
            try:
                if locked and len(files) == len(locked):
                    roles, how = {role: p for role, p in locked.items()}, {r: "models.lock.json" for r in locked}
                else:
                    roles, how = classify_gguf(files)
            except ModelRefused as exc:
                refused = refused or f"{show(folder)}: {refusal(exc)}"
                continue
            for role, path in roles.items():
                if role in parts:
                    continue
                is_lock = system_lock and role in lock and _same(path, lock[role])
                parts[role] = PartFile(path.name, path, source, show(folder), dest, is_lock)
                evidence[role] = how[role]
                override = override or source == layout.OVERRIDE
                move_to = move_to or dest
        if system_lock:
            canonical = layout.model_dir(models, layout.SYSTEM, layout.LANGUAGE, layout.SYSTEM_LANGUAGE_MODEL)
            for role, path in lock.items():
                if role not in parts:
                    legacy = not _inside(path, canonical)
                    parts[role] = PartFile(path.name, path, layout.SYSTEM, show(path.parent),
                                           show(canonical) if legacy else None, True)  # fmt: skip
                    evidence[role] = "models.lock.json"
                    move_to = move_to or (show(canonical) if legacy else None)
        missing = [p for p in LANGUAGE_PARTS if p not in parts]
        if refused is None and missing:
            refused = (f"incomplete: no {' or '.join('vision projector (mmproj)' if p == MMPROJ_PART else 'model GGUF' for p in missing)}"
                       f" (and no system model named {name} to take it from)")  # fmt: skip
        top = stack[0][1] if stack else None
        where = show(top) if top is not None else show(layout.model_dir(models, layout.SYSTEM, layout.LANGUAGE, name))
        found.append(LanguageModel(name, layout.OVERRIDE if override else layout.SYSTEM, where, parts, evidence, refused,
                                   move_to))  # fmt: skip
    return sorted(found, key=lambda m: (m.source != layout.OVERRIDE, m.name.lower(), m.name))

