"""Launch-time LoRAs (I3): the LoRA slot, header-only validation and identity (stdlib only).

Layout: one folder per LoRA in its video model's ``lora\\`` (:mod:`.layout`, :mod:`.containment`):
``.local\\models\\overrides\\video\\ltx-2.5\\lora\\<id>\\`` for the Owner's,
``.local\\models\\downloaded\\video\\ltx-2.5\\lora\\<id>\\`` for the app's own system download (Licon MSR
V2); the earlier places, U5's
``.local\\models\\lora\\ltx-2.5\\<id>\\`` and I3's ``.local\\models\\overrides\\lora\\<id>\\``, keep working, flagged
"move to". A folder holds exactly one
``.safetensors`` file and optionally a ``manifest.toml``, or a ``.safetensors`` file put directly
in the folder (its id is the file name without the extension)::

    base_model = "LTX-2.5 distilled"   # reported as declared, never verified
    strength = 0.8                       # the total multiplier, -10..10 (0 = loaded, no effect)
    kind = "identity"                    # "identity" | "reference-adapter"
    trigger = "ohwx man"                 # the word the LoRA was trained on
    source = "https://..."               # provenance
    notes = "..."                        # free text

**Detection** (the manifest became optional, :func:`detect`). Every value the manifest does not give
is read from the file's safetensors header: the ``kind`` (``reference-adapter`` when it carries the MSR
``reference_slot_embedding`` tensors; otherwise ``identity`` when it holds LoRA factor pairs only: without a manifest ``kind`` and
not trained, a plain video LoRA, :func:`plain_lora`), the ``base_model`` (metadata
``iatdn.base_model``, ``modelspec.architecture``, ``ss_base_model_version``, ``model_version``,
``ss_sd_model_name``; else "not declared") and the ``trigger`` (``iatdn.trigger``, ``modelspec.trigger_phrase``,
the most frequent tag of kohya's ``ss_tag_frequency``, or kohya's ``<repeats>_<trigger>`` dataset folder in
``ss_dataset_dirs``); ``strength`` defaults to 1.0. A manifest value always wins. A file whose kind cannot be told
(non-LoRA tensors that are not an MSR slot embedding, or no LoRA factor pairs) is refused with a message naming
the file and what is missing. The app never writes into the override folders: what was detected is reported with
its evidence (:attr:`LoraIdentity.detected`) and recorded in the app's own database (``lora_detections``).

At most :data:`~..inference.recipe.LORA_MAX` LoRAs load: one reference adapter and two actor (identity) LoRAs
(``recipe.LORA_MAX_PER_KIND``); a plain video LoRA counts only towards the total. Folders
are taken in name order; one over a limit, or one that fails a check, is refused with its reason and the app
starts without it.

**An IC-LoRA reference sheet** (Lightricks' Ingredients: metadata ``reference_downscale_factor``, or a manifest
``kind = "reference-sheet"``) is refused with :data:`RETIRED_IC_LORA` since post-S13 W37 removed it from identity hold:
it is never loaded, so never fused into every render as a plain video LoRA would be.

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
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from i_am_the_director_now.inference import recipe
from i_am_the_director_now.models.formats import FormatError, SafetensorsHeader, read_safetensors_header, sniff

LORA_SLOT = "lora"
TRAINED_DIR = "trained"  # models.layout.TRAINED: overrides\video\<model>\trained\<actor-n>\
LORA_DIR_ENV = "IATDN_LORA_DIR"  # test seam: one LTX LoRA folder in place of all (overrides.ltx_lora_folders)
MANIFEST_NAME = "manifest.toml"
IDENTITY, REFERENCE_ADAPTER = "identity", "reference-adapter"
KINDS = (IDENTITY, REFERENCE_ADAPTER)
RETIRED_SHEET_KIND = "reference-sheet"  # an IC-LoRA reference sheet (Ingredients): refused since W37
RETIRED_IC_LORA = ("is an IC-LoRA reference sheet (Lightricks' Ingredients), which the app no longer uses (removed on "
                   "2026-11-29: identity hold uses the MSR reference adapter): it is not loaded; delete its folder")
_REQUIRED = ("base_model", "strength", "kind")  # required in older manifests; now detected when absent
_ALLOWED = {*_REQUIRED, "trigger", "source", "notes"}
DEFAULT_STRENGTH = 1.0
NOT_DECLARED = "not declared (its factors fit the LTX-2.5 transformer)"
MSR_SLOT_MARK = "reference_slot_embedding."
SHEET_METADATA = "reference_downscale_factor"
LORA_SUFFIX = ".safetensors"
_PARTIAL = (".part", ".partial", ".tmp", ".crdownload", ".download", ".incomplete", ".aria2")
_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._ -]{0,63}$")
# The files a TRAINED LoRA's folder may hold beside its .safetensors (``cast/lora_references.py``): the
# sidecar describing its actor and the reference image with its crop. Only the trained folder accepts them.
TRAINED_SIDECAR_FILES = frozenset({"actor.json", "reference.png", "reference-crop.png"})
TRAINED_ACTOR_KEY = "iatdn.actor_id"  # a trained LoRA's header names the actor it was trained for


def person_lora(lora: Any) -> bool:
    """A trained (person) LoRA: it lies in a trained folder, its header names its actor, or its folder
    holds the P3 sidecar (``actor.json``). Such a LoRA is fused only into the segments of the actor it is given to,
    never into every render, whether or not an actor has it now."""
    ref = str(getattr(lora, "ref", "") or "")
    if f"/{TRAINED_DIR}/" in f"/{ref}" or ref.startswith("training/"):
        return True
    path = getattr(lora, "path", None)
    if path is None:
        return False
    path = Path(path)
    try:
        if read_safetensors_header(path).metadata.get(TRAINED_ACTOR_KEY):
            return True
    except (OSError, FormatError):
        pass
    lora_id = getattr(lora, "id", None)
    return path.parent.name == lora_id and (path.parent / "actor.json").is_file()


def plain_lora(lora: Any) -> bool:
    """A plain video LoRA (post-S13 W23, the Owner: "It isn't in training, it's a video lora like the others"): factor
    pairs whose role nothing declares - no manifest ``kind`` (its detection defaulted to ``identity``) and not a trained
    (person) LoRA. It is fused into every render like the model's other video LoRAs, is never an actor's (the Cast
    and the reference slots do not offer it) and does not take an actor LoRA's place in the limits. Its ``kind`` stays
    ``identity`` (what the detection records; nothing on disk changes). A LoRA whose detection evidence is unknown
    (built without one) is not plain."""
    if getattr(lora, "kind", None) != IDENTITY:
        return False
    source = dict(getattr(lora, "detected", ()) or ()).get("kind")
    return source is not None and source != "manifest.toml" and not person_lora(lora)


def actor_lora(lora: Any) -> bool:
    """An actor (identity) LoRA: a trained one, or one whose manifest.toml declares ``kind = "identity"`` (fused only
    into the segments of the actor it is given to; given to none, into every render unless it is trained)."""
    return getattr(lora, "kind", None) == IDENTITY and not plain_lora(lora)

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
    """The manifest's values, checked; a key it leaves out is detected from the header."""
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise LoraRejected(f"manifest.toml is not valid TOML: {exc}") from None
    unknown = sorted(set(data) - _ALLOWED)
    if unknown:
        raise LoraRejected(f"manifest.toml has unknown key(s) {', '.join(unknown)}; allowed: {', '.join(sorted(_ALLOWED))}")
    if "base_model" in data and (not isinstance(data["base_model"], str) or not data["base_model"].strip()):
        raise LoraRejected("manifest.toml base_model must be a non-empty string")
    low, high = recipe.LORA_STRENGTH_RANGE
    if "strength" in data:
        strength = data["strength"]
        if isinstance(strength, bool) or not isinstance(strength, int | float) or not math.isfinite(strength):
            raise LoraRejected(f"manifest.toml strength must be a number in {low:g}..{high:g}, not {strength!r}")
        if not low <= strength <= high:
            raise LoraRejected(f"manifest.toml strength {strength:g} is outside {low:g}..{high:g}")
    if data.get("kind") == RETIRED_SHEET_KIND:
        raise LoraRejected(RETIRED_IC_LORA)
    if "kind" in data and data["kind"] not in KINDS:
        raise LoraRejected(f"manifest.toml kind {data['kind']!r} is not one of {', '.join(KINDS)}")
    for key in ("trigger", "source", "notes"):
        if key in data and not isinstance(data[key], str):
            raise LoraRejected(f"manifest.toml {key} must be a string")
    return data




# --- detection ---------------------------------------------------------------------


@dataclass(frozen=True)
class Detected:
    """A LoRA's effective kind, base model, trigger and strength, and where each value came from."""

    kind: str
    base_model: str
    trigger: str | None
    strength: float
    evidence: dict[str, str]  # field -> "manifest.toml" | the header evidence | "default"


def _metadata_text(metadata: dict[str, Any], key: str) -> str | None:
    value = metadata.get(key)
    if value is None:
        return None
    text = " ".join(str(value).split())
    return text or None


def _kohya_tags(metadata: dict[str, Any]) -> tuple[str, str] | None:
    """The most frequent caption tag of kohya's ``ss_tag_frequency`` (``(tag, evidence)``), or None."""
    raw = metadata.get("ss_tag_frequency")
    if not raw:
        return None
    try:
        data = json.loads(raw) if isinstance(raw, str) else raw
    except (TypeError, ValueError):
        return None
    counts: dict[str, int] = {}
    order: list[str] = []
    for tags in data.values() if isinstance(data, dict) else ():
        for tag, count in tags.items() if isinstance(tags, dict) else ():
            name = " ".join(str(tag).split())
            if not name or not isinstance(count, int | float):
                continue
            if name not in counts:
                order.append(name)
            counts[name] = counts.get(name, 0) + int(count)
    if not counts:
        return None
    best = max(order, key=lambda t: (counts[t], -order.index(t)))  # the first-written on a tie (kohya: the trigger)
    total = sum(counts.values())
    return best, f"header ss_tag_frequency (the most frequent tag: {counts[best]} of {total} tag uses)"


def _kohya_folder(metadata: dict[str, Any]) -> tuple[str, str] | None:
    """kohya's ``<repeats>_<trigger>`` dataset folder name in ``ss_dataset_dirs``, or None."""
    raw = metadata.get("ss_dataset_dirs")
    try:
        data = json.loads(raw) if isinstance(raw, str) else raw
    except (TypeError, ValueError):
        return None
    for name in data if isinstance(data, dict) else ():
        match = re.match(r"^\d+_(.+)$", str(name).strip())
        if match and match.group(1).strip():
            return " ".join(match.group(1).split()), "header ss_dataset_dirs (kohya's <repeats>_<trigger> folder)"
    return None


def detect(header: SafetensorsHeader, manifest: dict[str, Any] | None = None) -> Detected:
    """The effective values of a LoRA file: the manifest's where given, else detected from ``header``.

    Raises :class:`LoraRejected` naming what is missing when the kind cannot be told.
    """
    manifest = manifest or {}
    metadata = header.metadata
    evidence: dict[str, str] = {}
    names = list(header.tensors)
    slot = [n for n in names if MSR_SLOT_MARK in n]
    extras = [n for n in names if not n.endswith(FACTOR_SUFFIXES)]
    if manifest.get("kind") == RETIRED_SHEET_KIND:
        raise LoraRejected(RETIRED_IC_LORA)
    if "kind" in manifest:
        kind, evidence["kind"] = manifest["kind"], "manifest.toml"
    elif not any(n.endswith(FACTOR_SUFFIXES) for n in names):
        raise LoraRejected("is not recognised as a LoRA: it has no LoRA factor pairs (<module>.lora_A/lora_B or "
                           "lora_down/lora_up)")  # fmt: skip
    elif slot:
        kind, evidence["kind"] = REFERENCE_ADAPTER, f"{len(slot)} reference_slot_embedding tensors (an MSR reference adapter)"
    elif SHEET_METADATA in metadata:
        raise LoraRejected(RETIRED_IC_LORA)
    elif extras:
        raise LoraRejected(
            f"has {len(extras)} non-LoRA tensor(s) (e.g. {extras[0]}) but no reference_slot_embedding tensors, so its "
            "kind cannot be told; add a manifest.toml with kind = \"identity\" | \"reference-adapter\""
        )
    else:
        kind, evidence["kind"] = IDENTITY, "LoRA factor pairs only, no reference metadata, no role declared"
    if "base_model" in manifest:
        base_model, evidence["base_model"] = manifest["base_model"], "manifest.toml"
    else:
        base_model = None
        for key in ("iatdn.base_model", "modelspec.architecture", "ss_base_model_version", "model_version",
                    "ss_sd_model_name"):  # fmt: skip
            value = _metadata_text(metadata, key)
            if value:
                base_model = f"LTX-{value}" if key == "model_version" and re.match(r"^\d+(\.\d+)*$", value) else value
                evidence["base_model"] = f"header metadata {key}"
                break
        if base_model is None:
            base_model, evidence["base_model"] = NOT_DECLARED, "default"
    if "trigger" in manifest:
        trigger, evidence["trigger"] = manifest["trigger"], "manifest.toml"
    else:
        trigger = None
        for key in ("iatdn.trigger", "modelspec.trigger_phrase"):
            value = _metadata_text(metadata, key)
            if value:
                trigger, evidence["trigger"] = value, f"header metadata {key}"
                break
        if trigger is None:
            found = _kohya_tags(metadata) or _kohya_folder(metadata)
            if found is not None:
                trigger, evidence["trigger"] = found
        if trigger is None:
            evidence["trigger"] = "none found (no manifest trigger, iatdn.trigger, modelspec.trigger_phrase or kohya tags)"
    if "strength" in manifest:
        strength, evidence["strength"] = float(manifest["strength"]), "manifest.toml"
    else:
        strength, evidence["strength"] = DEFAULT_STRENGTH, "default"
    return Detected(kind, base_model, trigger, strength, evidence)


# --- identity -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class LoraIdentity:
    """One loaded LoRA: its file identity, manifest values and format, as the GPU worker applies it."""

    id: str  # the folder name (or, for a file put directly in the slot, its name without .safetensors)
    ref: str  # relative display path: lora/ltx-2.5/<id>/<file> (or overrides/lora/<id>/<file>, the old layout)
    path: Path
    bytes: int
    sha256: str
    strength: float
    kind: str
    base_model: str  # as declared or detected (not verifiable from the header)
    trigger: str | None
    format: LoraFormat = field(compare=False)
    fuse_rule: str = recipe.LORA_FUSE_RULE
    detected: tuple[tuple[str, str], ...] = field(default=(), compare=False)  # field -> evidence
    # W12: the strength its file gives (its manifest.toml's; None: the file gives none, DEFAULT_STRENGTH), and whether
    # ``strength`` is the app's setting instead (:func:`with_strength`).
    file_strength: float | None = field(default=None, compare=False)
    strength_set: bool = field(default=False, compare=False)

    @property
    def strength_from(self) -> str:
        """Where its strength comes from: "app" (set in the app), "file" (its manifest.toml), or "default"."""
        return "app" if self.strength_set else "file" if self.file_strength is not None else "default"

    def identity_entry(self) -> list[Any]:
        return [self.id, self.ref, self.bytes, self.sha256, float(self.strength), self.kind, self.format.descriptor,
                self.fuse_rule]  # fmt: skip

    def to_json(self) -> dict[str, Any]:
        data = {"id": self.id, "ref": self.ref, "bytes": self.bytes, "sha256": self.sha256,
                "strength": float(self.strength), "strength_from": self.strength_from,
                "kind": self.kind, "base_model": self.base_model,
                "base_model_verified": False, "trigger": self.trigger, "format": self.format.descriptor,
                "fuse_rule": self.fuse_rule, "dither_seed": recipe.LORA_DITHER_SEED,
                "extras": list(self.format.extras)}  # fmt: skip
        if any(source != "manifest.toml" for _, source in self.detected):
            data["detected"] = dict(self.detected)
        return data

    def detection_row(self) -> dict[str, Any]:
        """What the app records about this file in its own state (``lora_detections``)."""
        return {"sha256": self.sha256, "id": self.id, "ref": self.ref, "kind": self.kind, "base_model": self.base_model,
                "trigger": self.trigger, "evidence": dict(self.detected)}  # fmt: skip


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
    kind: str | None = None  # known when the header checks passed (also for one over a limit)
    plain: bool = False  # W23: a plain video LoRA (:func:`plain_lora`)


@dataclass(frozen=True)
class LoraCandidate:
    """One entry of a LoRA folder after its header checks: the LoRA, or why it is refused."""

    name: str
    files: tuple[str, ...]
    lora: LoraIdentity | None
    reason: str | None = None
    group: str = ""  # which folder it came from (a caller's label; reports are keyed by it)


def _entries(directory: Path) -> list[Path]:
    return sorted(directory.iterdir(), key=lambda p: p.name.lower())


Foreign = Callable[[SafetensorsHeader], "str | None"]


def _identity(lora_id: str, path: Path, manifest: dict[str, Any] | None,
              model: Callable[[], dict[str, tuple[str, tuple[int, ...]]]], sha256: Callable[[Path], str],
              ref: str, foreign: Foreign | None = None) -> LoraIdentity:  # fmt: skip
    """Header checks and detection of one LoRA file (``manifest``: its folder's manifest.toml values, if any).

    ``foreign``: names the base folder of a LoRA for another model family (checked before the LTX
    binding, so a Qwen LoRA in ``lora\\ltx-2.5\\`` says where it belongs instead of listing unbound targets)."""
    if sniff(path) != "safetensors":
        raise LoraRejected(f"{path.name} is not a safetensors file")
    try:
        header = read_safetensors_header(path)
    except FormatError as exc:
        raise LoraRejected(f"{path.name}: {exc}") from None
    mismatch = foreign(header) if foreign is not None else None
    if mismatch:
        raise LoraRejected(f"{path.name} {mismatch}")
    try:
        found = detect(header, manifest)
        fmt = inspect_file(header, model(), found.kind)
    except LoraRejected as exc:
        raise LoraRejected(f"{path.name} {exc}") from None
    return LoraIdentity(
        id=lora_id, ref=ref, path=path, bytes=os.stat(path).st_size, sha256=sha256(path), strength=found.strength,
        kind=found.kind, base_model=found.base_model, trigger=found.trigger, format=fmt,
        detected=tuple(sorted(found.evidence.items())),
        file_strength=float(manifest["strength"]) if manifest and "strength" in manifest else None,
    )  # fmt: skip


def with_strength(lora: LoraIdentity, strength: float | None) -> LoraIdentity:
    """``lora`` at the strength set in the app (W12; None: its file's, else the default). The strength is part of
    the bundle id (:meth:`LoraIdentity.identity_entry`), so a change selects another bundle."""
    if strength is None:
        if not lora.strength_set:
            return lora
        file = lora.file_strength
        return replace(lora, strength=DEFAULT_STRENGTH if file is None else file, strength_set=False)
    return replace(lora, strength=float(strength), strength_set=True)


def _validate_folder(
    folder: Path, model: Callable[[], dict[str, tuple[str, tuple[int, ...]]]], sha256: Callable[[Path], str], ref_root: str,
    foreign: Foreign | None = None, extra_ok: frozenset[str] = frozenset(),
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
    models = [e for e in entries if e.name.lower().endswith(LORA_SUFFIX)]
    other = [e.name for e in entries if e not in manifest and e not in models and e.name.lower() not in extra_ok]
    if other:
        raise LoraRejected(f"unexpected file(s) {', '.join(other)}; a LoRA folder holds one .safetensors "
                           "(+ an optional manifest.toml)")  # fmt: skip
    if len(models) != 1:
        raise LoraRejected(f"expected exactly one .safetensors file, found {len(models)}")
    data = read_lora_manifest(manifest[0]) if manifest else None
    path = models[0]
    return _identity(folder.name, path, data, model, sha256, f"{ref_root}/{folder.name}/{path.name}", foreign)


def _validate_file(
    path: Path, model: Callable[[], dict[str, tuple[str, tuple[int, ...]]]], sha256: Callable[[Path], str], ref_root: str,
    folders: set[str], foreign: Foreign | None = None,
) -> LoraIdentity:
    """A ``.safetensors`` put directly in the slot: its name is its id; everything is detected."""
    lora_id = path.name[: -len(LORA_SUFFIX)]
    if not _ID_RE.match(lora_id):
        raise LoraRejected("the file name (without .safetensors) must be 1-64 letters, digits, spaces, '.', '_' or '-'")
    if lora_id.lower() in folders:
        raise LoraRejected(f"a LoRA folder {lora_id!r} exists too; keep one of them")
    return _identity(lora_id, path, None, model, sha256, f"{ref_root}/{path.name}", foreign)


def collect_loras(
    directory: Path, model: Callable[[], dict[str, tuple[str, tuple[int, ...]]]], sha256: Callable[[Path], str],
    ref_root: str = "overrides/lora", *, group: str = "", foreign: Foreign | None = None,
    skip: frozenset[str] = frozenset(), extra_ok: frozenset[str] = frozenset(),
) -> list[LoraCandidate]:
    """Every entry of a LoRA folder with its header checks (no limits applied). An absent folder: none.
    ``skip``: entry names (lower case) that are not LoRAs of this folder (an image base's old folder in
    overrides\\lora\\, reported by the image detection; a trained\\ folder's retired\\ and .staging\\)."""
    if not directory.is_dir():
        return []
    found: list[LoraCandidate] = []
    entries = [e for e in _entries(directory) if e.name.lower() not in skip]
    folders = {e.name.lower() for e in entries if e.is_dir()}
    for entry in entries:
        loose = not entry.is_dir()
        if loose and not entry.name.lower().endswith(LORA_SUFFIX):
            what = "looks like an unfinished download" if entry.name.lower().endswith(_PARTIAL) else "is not a LoRA"
            found.append(LoraCandidate(entry.name, (entry.name,), None,
                                       f"file {entry.name!r} {what}; put a .safetensors LoRA directly here or in its own "
                                       "folder (<name>\\<file>.safetensors, optionally with a manifest.toml)", group))  # fmt: skip
            continue
        try:
            names = (entry.name,) if loose else tuple(e.name for e in _entries(entry))
        except OSError:
            names = ()
        try:
            lora = _validate_file(entry, model, sha256, ref_root, folders, foreign) if loose else \
                _validate_folder(entry, model, sha256, ref_root, foreign, extra_ok)  # fmt: skip
        except LoraRejected as exc:
            found.append(LoraCandidate(entry.name, names, None, str(exc), group))
            continue
        except OSError as exc:
            found.append(LoraCandidate(entry.name, names, None, f"unreadable: {exc}", group))
            continue
        found.append(LoraCandidate(entry.name, names, lora, None, group))
    return found


def apply_limits(
    candidates: list[LoraCandidate], already: tuple[LoraIdentity, ...] = (), picks: dict[str, str] | None = None,
) -> tuple[tuple[LoraIdentity, ...], list[tuple[LoraCandidate, LoraReport]]]:
    """The LoRAs that load from ``candidates`` (in their order) within the limits, and a report per candidate.

    ``already``: LoRAs loaded first elsewhere (they count towards the limits; their ids cannot be taken again).
    ``picks``: kind -> the candidate name the Owner picked for a kind that loads once (the reference
    adapter): it takes the kind's place when it passed its checks; otherwise, and with no
    pick, the first found (the candidates' order) does. The LoRAs load in the candidates' order either way.
    """
    picks = dict(picks or {})
    usable = [(i, c) for i, c in enumerate(candidates) if c.lora is not None]
    priority = sorted(usable, key=lambda ic: (picks.get(ic[1].lora.kind) != ic[1].name, ic[0]))  # type: ignore[union-attr]
    taken: list[LoraIdentity] = list(already)
    accepted: dict[int, LoraIdentity] = {}
    refused: dict[int, str] = {}
    for index, candidate in priority:
        lora = candidate.lora
        assert lora is not None
        same_id = next((s for s in taken if s.id.lower() == lora.id.lower()), None)
        if same_id is not None:
            refused[index] = f"the id {lora.id!r} is taken by the LoRA {same_id.ref}"
            continue
        # W23: a plain video LoRA counts only towards the total; the identity limit is the actors' LoRAs'.
        plain = plain_lora(lora)
        same_kind = sum(1 for s in taken if s.kind == lora.kind and plain_lora(s) == plain)
        cap = None if plain else recipe.LORA_MAX_PER_KIND[lora.kind]
        if len(taken) >= recipe.LORA_MAX or (cap is not None and same_kind >= cap):
            what = "plain video LoRAs" if plain else f"of kind {lora.kind}"
            refused[index] = (
                f"over the limit: at most {recipe.LORA_MAX} LoRAs load ("
                + ", ".join(f"{n} {k}" for k, n in recipe.LORA_MAX_PER_KIND.items())
                + f"; plain video LoRAs count only towards the {recipe.LORA_MAX}), taken in name order; "
                + f"{len(taken)} already loaded, {same_kind} {what}"
            )
            continue
        taken.append(lora)
        accepted[index] = lora
    reports: list[tuple[LoraCandidate, LoraReport]] = []
    for index, candidate in enumerate(candidates):
        lora = candidate.lora
        if lora is None:
            reports.append((candidate, LoraReport(candidate.name, "rejected", candidate.files, candidate.reason)))
        elif index in refused:
            reports.append((candidate, LoraReport(candidate.name, "rejected", candidate.files, refused[index],
                                                  kind=lora.kind, plain=plain_lora(lora))))  # fmt: skip
        else:
            manifest = {k: v for k, v in (("base_model", lora.base_model), ("strength", lora.strength),
                                          ("kind", lora.kind), ("trigger", lora.trigger)) if v is not None}  # fmt: skip
            detected = {k: v for k, v in lora.detected if v != "manifest.toml"}
            if detected:
                manifest["detected"] = detected
            reports.append((candidate, LoraReport(candidate.name, "selected", candidate.files, None, manifest,
                                                  lora.format.descriptor, lora.kind, plain_lora(lora))))  # fmt: skip
    return tuple(accepted[i] for i in sorted(accepted)), reports


def select_loras(
    directory: Path, model: Callable[[], dict[str, tuple[str, tuple[int, ...]]]], sha256: Callable[[Path], str],
    ref_root: str = "overrides/lora", already: tuple[LoraIdentity, ...] = (),
) -> tuple[tuple[LoraIdentity, ...], tuple[LoraReport, ...]]:
    """The LoRAs this launch loads (name order, within the limits) and a report per slot entry.

    ``model()`` returns the transformer model keys (:func:`transformer_model_keys`); ``sha256``
    hashes a file (cached by the caller). An absent or empty folder loads nothing. ``already``: LoRAs another folder
    loaded first (the override slot before the trained LoRAs); they count towards the limits and their
    ids cannot be taken again.
    """
    loras, reports = apply_limits(collect_loras(directory, model, sha256, ref_root), already)
    return loras, tuple(r for _, r in reports)
