"""Launch-time LoRAs (I3): the LoRA slot, header-only validation and identity (stdlib only).

Layout: one folder per LoRA, ``.local\\models\\overrides\\lora\\<id>\\`` holding exactly one
``.safetensors`` file and a ``manifest.toml``::

    base_model = "LTX-2.5 distilled"   # required: reported as declared, never verified
    strength = 0.8                       # required: the total multiplier, -2..2 (0 = loaded, no effect)
    kind = "identity"                    # required: "identity" | "reference-adapter" | "reference-sheet"
    trigger = "ohwx man"                 # optional: the word the LoRA was trained on
    source = "https://..."               # optional provenance
    notes = "..."                        # optional

At most :data:`~..inference.recipe.LORA_MAX` LoRAs load: one reference adapter, one reference-sheet IC-LoRA
(post-S13 I7, ``models/reference_sheet.py``) and two identity LoRAs (``recipe.LORA_MAX_PER_KIND``). Folders
are taken in name order; one over a limit, or one that fails a check, is refused with its reason and the app
starts without it. A reference-sheet LoRA is an ordinary factor-pair file (no extra tensors); like a reference
adapter it is fused only into the identity-hold bundle that uses it (``resolver.select_bundle``).

Formats (decided from the safetensors header; no weights are read):

* Factor pairs ``<module>.lora_A.weight`` / ``.lora_B.weight`` or ``.lora_down.weight`` /
  ``.lora_up.weight``, with or without a ``diffusion_model.`` prefix, plus an optional scalar
  ``<module>.alpha`` that is folded as ``B * alpha / rank``. The effective weight change is
  ``strength * (alpha / rank) * B @ A``.
* Refused by name: LoKr (``lokr_*``), LoHa (``hada_*``), DoRA (``dora_scale``, magnitude vectors),
  full-weight / difference patches (``.diff``, ``.diff_b``, ``.set_weight``, or a tensor named like
  a transformer weight), kohya flattened names (``lora_unet_*``), text-encoder keys and VAE keys.
* A ``reference-adapter`` may carry extra non-LoRA tensors (e.g. ``reference_slot_embedding.*``):
  they are loaded by the GPU worker and exposed to it, unused for now. An ``identity`` LoRA may not.

Checks (header only): every factor pair is complete; 100% of its targets bind to a weight of the
transformer (``model.diffusion_model.<module>.weight`` of the transformer checkpoint, minus the
embeddings connectors the embeddings processor owns); factor shapes match the weight (A
``[rank, in]``, B ``[out, rank]``); factors are float. ``base_model`` is reported as declared:
LTX-2.3 and LTX-2.5 share every shape, so a header cannot tell them apart.

The key normalization here (:data:`KEY_RENAMES`, applied with ``str.replace`` in order, exactly as
the loader stage in ``inference.lora_fuse`` applies it) is the single source of both.
"""

from __future__ import annotations

import json
import math
import os
import re
import tomllib
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from i_am_the_director_now.inference import recipe
from i_am_the_director_now.models.formats import FormatError, SafetensorsHeader, read_safetensors_header, sniff

LORA_SLOT = "lora"
LORA_DIR_ENV = "IATDN_LORA_DIR"  # test seam: a LoRA slot folder elsewhere than overrides\lora
MANIFEST_NAME = "manifest.toml"
IDENTITY, REFERENCE_ADAPTER, REFERENCE_SHEET = "identity", "reference-adapter", "reference-sheet"
KINDS = (IDENTITY, REFERENCE_ADAPTER, REFERENCE_SHEET)
_REQUIRED = ("base_model", "strength", "kind")
_ALLOWED = {*_REQUIRED, "trigger", "source", "notes"}
_PARTIAL = (".part", ".partial", ".tmp", ".crdownload", ".download", ".incomplete", ".aria2")
_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._ -]{0,63}$")

# Transformer checkpoint -> model keys (ltx-core LTXV_MODEL_COMFY_RENAMING_MAP and
# transformer_checkpoint_selection_ops, model_configurator.py:218-233).
MODEL_PREFIX = "model.diffusion_model."
CONNECTOR_PREFIXES = ("video_embeddings_connector.", "audio_embeddings_connector.")

# LoRA checkpoint -> factor keys the upstream binder understands (``<module>.lora_A.weight`` /
# ``.lora_B.weight``, ltx_core/loader/units.py lora_target), in this order.
KEY_RENAMES: tuple[tuple[str, str], ...] = (
    ("diffusion_model.", ""),
    (".lora_down.weight", ".lora_A.weight"),
    (".lora_up.weight", ".lora_B.weight"),
)
FACTOR_A, FACTOR_B, ALPHA = ".lora_A.weight", ".lora_B.weight", ".alpha"
# Raw suffixes the loader stage keeps (everything else is not read as a factor).
FACTOR_SUFFIXES = (".lora_A.weight", ".lora_B.weight", ".lora_down.weight", ".lora_up.weight", ALPHA)
FLOAT_DTYPES = ("BF16", "F16", "F32")

# Refused families, matched on the raw tensor name (lower case).
_REFUSED: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"lokr_"), "a LoKr adapter (lokr_* tensors)"),
    (re.compile(r"hada_"), "a LoHa adapter (hada_* tensors)"),
    (re.compile(r"dora_scale|magnitude_vector|\.magnitude$"), "a DoRA adapter (weight-decomposed magnitudes)"),
    (re.compile(r"\.(diff|diff_b|set_weight)$"), "a full-weight / difference patch (.diff, .diff_b, .set_weight)"),
    (re.compile(r"^lora_unet_"), "kohya flattened names (lora_unet_*); use diffusion_model.<module>.lora_A/lora_B"),
    (re.compile(r"(^|[._])(text_encoders?|text_model|cond_stage_model|text_embedding_projection|gemma|t5|clip_[lg])[._]"
                r"|^lora_te\d?_|^te\d?\.|^conditioner\."), "text-encoder tensors (only the transformer takes LoRAs)"),
    (re.compile(r"(^|\.)(vae|video_vae|audio_vae|first_stage_model|vocoder)\."), "VAE tensors (only the transformer takes LoRAs)"),
)


class LoraRejected(ValueError):
    """A LoRA folder cannot be loaded; the message is the user-facing reason."""


def normalize_key(name: str) -> str:
    """A LoRA tensor name as the loader stage renames it (``str.replace`` of every :data:`KEY_RENAMES`)."""
    for old, new in KEY_RENAMES:
        name = name.replace(old, new)
    return name


def transformer_model_keys(header: SafetensorsHeader) -> dict[str, tuple[str, tuple[int, ...]]]:
    """Model key -> (dtype, shape) of the transformer the diffusion stage builds from ``header``."""
    try:
        config = json.loads(header.metadata.get("config", "{}"))
    except json.JSONDecodeError:
        config = {}
    connectors = bool(config.get("transformer", {}).get("use_embeddings_connector", False))
    keys = {}
    for name, (dtype, shape) in header.structure().items():
        if not name.startswith(MODEL_PREFIX):
            continue
        key = name.replace(MODEL_PREFIX, "")
        if connectors and key.startswith(CONNECTOR_PREFIXES):
            continue
        keys[key] = (dtype, shape)
    return keys


def lora_dir(overrides_root: Path, environ: Any = None) -> Path:
    """The LoRA slot folder: ``<overrides>\\lora``, or ``IATDN_LORA_DIR`` (a test seam) when set."""
    value = (os.environ if environ is None else environ).get(LORA_DIR_ENV, "").strip()
    return Path(value) if value else overrides_root / LORA_SLOT


# --- the file ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class LoraFormat:
    """What a LoRA file holds, from its header: conventions, ranks, targets and extra tensors."""

    convention: str  # "lora_A/lora_B" | "lora_down/lora_up"
    prefixed: bool  # names carry the "diffusion_model." prefix
    alpha: bool  # .alpha tensors are folded
    ranks: tuple[int, ...]  # distinct ranks
    dtypes: tuple[str, ...]  # factor dtypes
    targets: tuple[str, ...]  # bound transformer weight keys
    extras: tuple[str, ...] = ()  # non-LoRA tensors (reference adapter only)

    @property
    def descriptor(self) -> str:
        rank = str(self.ranks[0]) if len(self.ranks) == 1 else f"{min(self.ranks)}-{max(self.ranks)}"
        parts = [self.convention + (" (diffusion_model. prefix)" if self.prefixed else ""),
                 "alpha folded" if self.alpha else "no alpha", f"rank {rank}", "/".join(self.dtypes),
                 f"{len(self.targets)} target{'s' if len(self.targets) != 1 else ''}"]  # fmt: skip
        if self.extras:
            parts.append(f"{len(self.extras)} extra tensors")
        return ", ".join(parts)


def inspect_file(header: SafetensorsHeader, model: dict[str, tuple[str, tuple[int, ...]]], kind: str) -> LoraFormat:
    """Header-only validation of one LoRA file against the transformer model keys ``model``."""
    factors: dict[str, dict[str, tuple[str, str, tuple[int, ...]]]] = {}  # target -> A/B/alpha -> (raw, dtype, shape)
    extras: list[str] = []
    conventions: set[str] = set()
    prefixed = unprefixed = 0
    for raw, tensor in header.tensors.items():
        low = raw.lower()
        for pattern, what in _REFUSED:
            if pattern.search(low):
                raise LoraRejected(f"is {what}, e.g. {raw}; not supported")
        if raw.endswith(FACTOR_SUFFIXES):
            if "lora_down" in raw or "lora_up" in raw:
                conventions.add("lora_down/lora_up")
            elif not raw.endswith(ALPHA):
                conventions.add("lora_A/lora_B")
            key = normalize_key(raw)
            if raw.startswith("diffusion_model."):
                prefixed += 1
            else:
                unprefixed += 1
            part, suffix = ("A", FACTOR_A) if key.endswith(FACTOR_A) else ("B", FACTOR_B) if key.endswith(FACTOR_B) else ("alpha", ALPHA)
            target = key.removesuffix(suffix) + ".weight"
            slot = factors.setdefault(target, {})
            if part in slot:
                raise LoraRejected(f"has two {part} factors for {target} ({slot[part][0]} and {raw})")
            slot[part] = (raw, tensor.dtype, tensor.shape)
            continue
        if normalize_key(raw) in model:
            raise LoraRejected(f"is a full-weight patch: {raw} replaces a transformer weight; not supported")
        extras.append(raw)
    if extras and kind != REFERENCE_ADAPTER:
        raise LoraRejected(
            f"has {len(extras)} non-LoRA tensor(s) (e.g. {extras[0]}); only a reference-adapter may carry extra tensors"
        )
    if not factors:
        raise LoraRejected("has no LoRA factor pairs (<module>.lora_A/lora_B or lora_down/lora_up)")
    if len(conventions) > 1:
        raise LoraRejected("mixes lora_A/lora_B and lora_down/lora_up names")
    unbound: list[str] = []
    ranks: set[int] = set()
    dtypes: set[str] = set()
    for target, parts in sorted(factors.items()):
        missing = [p for p in ("A", "B") if p not in parts]
        if missing:
            have = next(iter(parts.values()))[0]
            raise LoraRejected(f"has an incomplete pair: {have} without its {' and '.join(missing)} factor")
        (_, a_dtype, a_shape), (_, b_dtype, b_shape) = parts["A"], parts["B"]
        for raw, dtype, _shape in (parts["A"], parts["B"]):
            if dtype not in FLOAT_DTYPES:
                raise LoraRejected(f"stores {raw} as {dtype}; LoRA factors must be {'/'.join(FLOAT_DTYPES)}")
            dtypes.add(dtype)
        if "alpha" in parts:
            raw, dtype, shape = parts["alpha"]
            if dtype not in FLOAT_DTYPES or math.prod(shape) != 1:
                raise LoraRejected(f"stores {raw} as {dtype}{list(shape)}; an alpha must be one float value")
        if target not in model:
            unbound.append(target)
            continue
        w_dtype, w_shape = model[target]
        if len(a_shape) != 2 or len(b_shape) != 2 or len(w_shape) != 2:
            raise LoraRejected(
                f"has factors {list(a_shape)} / {list(b_shape)} for {target} {list(w_shape)}; only 2-D (linear) LoRA "
                "pairs are supported"
            )
        rank = a_shape[0]
        if rank < 1 or b_shape[1] != rank or a_shape[1] != w_shape[1] or b_shape[0] != w_shape[0]:
            raise LoraRejected(
                f"does not fit the transformer: {target} is {list(w_shape)}, its A is {list(a_shape)} and B "
                f"{list(b_shape)} (expected A [rank, in], B [out, rank])"
            )
        ranks.add(rank)
    if unbound:
        hint = ""
        if any(t.startswith(CONNECTOR_PREFIXES) for t in unbound):
            hint = " (the embeddings connectors belong to the text-conditioning path, not the transformer)"
        raise LoraRejected(
            f"has {len(unbound)} of {len(factors)} targets that do not bind to a transformer weight, e.g. "
            f"{unbound[0]}{hint}; a LoRA must patch only the LTX-2.5 transformer"
        )
    return LoraFormat(
        convention=next(iter(conventions)),
        prefixed=prefixed > 0,
        alpha=any("alpha" in p for p in factors.values()),
        ranks=tuple(sorted(ranks)),
        dtypes=tuple(sorted(dtypes)),
        targets=tuple(sorted(factors)),
        extras=tuple(sorted(extras)),
    )


# --- the manifest -------------------------------------------------------------------------------


def read_lora_manifest(path: Path) -> dict[str, Any]:
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise LoraRejected(f"manifest.toml is not valid TOML: {exc}") from None
    unknown = sorted(set(data) - _ALLOWED)
    if unknown:
        raise LoraRejected(f"manifest.toml has unknown key(s) {', '.join(unknown)}; allowed: {', '.join(sorted(_ALLOWED))}")
    missing = [k for k in _REQUIRED if k not in data]
    if missing:
        raise LoraRejected(f"manifest.toml lacks {', '.join(missing)} (required: {', '.join(_REQUIRED)})")
    if not isinstance(data["base_model"], str) or not data["base_model"].strip():
        raise LoraRejected("manifest.toml base_model must be a non-empty string")
    strength = data["strength"]
    low, high = recipe.LORA_STRENGTH_RANGE
    if isinstance(strength, bool) or not isinstance(strength, int | float) or not math.isfinite(strength):
        raise LoraRejected(f"manifest.toml strength must be a number in {low:g}..{high:g}, not {strength!r}")
    if not low <= strength <= high:
        raise LoraRejected(f"manifest.toml strength {strength:g} is outside {low:g}..{high:g}")
    if data["kind"] not in KINDS:
        raise LoraRejected(f"manifest.toml kind {data['kind']!r} is not one of {', '.join(KINDS)}")
    for key in ("trigger", "source", "notes"):
        if key in data and not isinstance(data[key], str):
            raise LoraRejected(f"manifest.toml {key} must be a string")
    return data


# --- identity -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class LoraIdentity:
    """One loaded LoRA: its file identity, manifest values and format, as the GPU worker applies it."""

    id: str  # the folder name
    ref: str  # relative display path: overrides/lora/<id>/<file>
    path: Path
    bytes: int
    sha256: str
    strength: float
    kind: str
    base_model: str  # as declared (not verifiable from the header)
    trigger: str | None
    format: LoraFormat = field(compare=False)
    fuse_rule: str = recipe.LORA_FUSE_RULE

    def identity_entry(self) -> list[Any]:
        return [self.id, self.ref, self.bytes, self.sha256, float(self.strength), self.kind, self.format.descriptor,
                self.fuse_rule]  # fmt: skip

    def to_json(self) -> dict[str, Any]:
        return {"id": self.id, "ref": self.ref, "bytes": self.bytes, "sha256": self.sha256,
                "strength": float(self.strength), "kind": self.kind, "base_model": self.base_model,
                "base_model_verified": False, "trigger": self.trigger, "format": self.format.descriptor,
                "fuse_rule": self.fuse_rule, "dither_seed": recipe.LORA_DITHER_SEED,
                "extras": list(self.format.extras)}  # fmt: skip


# --- the slot -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class LoraReport:
    """One entry of the LoRA slot: a loaded LoRA folder or the reason it was refused."""

    name: str  # folder (or stray file) name
    status: str  # "selected" | "rejected"
    files: tuple[str, ...]
    reason: str | None = None
    manifest: dict[str, Any] | None = None
    format: str | None = None


def _entries(directory: Path) -> list[Path]:
    return sorted(directory.iterdir(), key=lambda p: p.name.lower())


def _validate_folder(
    folder: Path, model: Callable[[], dict[str, tuple[str, tuple[int, ...]]]], sha256: Callable[[Path], str], ref_root: str
) -> LoraIdentity:
    if not _ID_RE.match(folder.name):
        raise LoraRejected("the folder name must be 1-64 letters, digits, spaces, '.', '_' or '-'")
    entries = _entries(folder)
    folders = [e.name for e in entries if e.is_dir()]
    if folders:
        raise LoraRejected(f"contains folder(s) {', '.join(folders)}; a LoRA folder holds files only")
    for e in entries:
        if e.name.lower().endswith(_PARTIAL):
            raise LoraRejected(f"{e.name} looks like an unfinished download")
    manifest = [e for e in entries if e.name.lower() == MANIFEST_NAME]
    models = [e for e in entries if e.name.lower().endswith(".safetensors")]
    other = [e.name for e in entries if e not in manifest and e not in models]
    if other:
        raise LoraRejected(f"unexpected file(s) {', '.join(other)}; a LoRA folder holds one .safetensors + manifest.toml")
    if len(models) != 1:
        raise LoraRejected(f"expected exactly one .safetensors file, found {len(models)}")
    if not manifest:
        raise LoraRejected("manifest.toml is missing (required: base_model, strength, kind)")
    data = read_lora_manifest(manifest[0])
    path = models[0]
    if sniff(path) != "safetensors":
        raise LoraRejected(f"{path.name} is not a safetensors file")
    try:
        header = read_safetensors_header(path)
    except FormatError as exc:
        raise LoraRejected(f"{path.name}: {exc}") from None
    try:
        fmt = inspect_file(header, model(), data["kind"])
    except LoraRejected as exc:
        raise LoraRejected(f"{path.name} {exc}") from None
    return LoraIdentity(
        id=folder.name, ref=f"{ref_root}/{folder.name}/{path.name}", path=path, bytes=os.stat(path).st_size,
        sha256=sha256(path), strength=float(data["strength"]), kind=data["kind"], base_model=data["base_model"],
        trigger=data.get("trigger"), format=fmt,
    )  # fmt: skip


def select_loras(
    directory: Path, model: Callable[[], dict[str, tuple[str, tuple[int, ...]]]], sha256: Callable[[Path], str],
    ref_root: str = "overrides/lora",
) -> tuple[tuple[LoraIdentity, ...], tuple[LoraReport, ...]]:
    """The LoRAs this launch loads (folder-name order, within the limits) and a report per slot entry.

    ``model()`` returns the transformer model keys (:func:`transformer_model_keys`); ``sha256``
    hashes a file (cached by the caller). An absent or empty folder loads nothing.
    """
    if not directory.is_dir():
        return (), ()
    selected: list[LoraIdentity] = []
    reports: list[LoraReport] = []
    for entry in _entries(directory):
        if not entry.is_dir():
            reports.append(LoraReport(entry.name, "rejected", (entry.name,),
                                      f"file {entry.name!r} outside a LoRA folder; put each LoRA in its own folder: "
                                      "lora\\<name>\\<file>.safetensors + manifest.toml"))  # fmt: skip
            continue
        try:
            names = tuple(e.name for e in _entries(entry))
        except OSError:
            names = ()
        try:
            lora = _validate_folder(entry, model, sha256, ref_root)
            same_kind = sum(1 for s in selected if s.kind == lora.kind)
            if len(selected) >= recipe.LORA_MAX or same_kind >= recipe.LORA_MAX_PER_KIND[lora.kind]:
                raise LoraRejected(
                    f"over the limit: at most {recipe.LORA_MAX} LoRAs load ("
                    + ", ".join(f"{n} {k}" for k, n in recipe.LORA_MAX_PER_KIND.items())
                    + f"), taken in folder-name order; {len(selected)} already loaded, {same_kind} of kind {lora.kind}"
                )
        except LoraRejected as exc:
            reports.append(LoraReport(entry.name, "rejected", names, str(exc)))
            continue
        except OSError as exc:
            reports.append(LoraReport(entry.name, "rejected", names, f"unreadable: {exc}"))
            continue
        selected.append(lora)
        manifest = {k: v for k, v in (("base_model", lora.base_model), ("strength", lora.strength), ("kind", lora.kind),
                                      ("trigger", lora.trigger)) if v is not None}  # fmt: skip
        reports.append(LoraReport(entry.name, "selected", names, None, manifest, lora.format.descriptor))
    return tuple(selected), tuple(reports)
