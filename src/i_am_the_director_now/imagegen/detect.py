"""The image-edit models the user installed for reference sheets (post-S13 L1c; stdlib only, header reads only).

The app ships no image model. The user drops one into ``.local\\models\\image\\<id>\\`` and its LoRAs into
``.local\\models\\lora\\<base>\\<name>\\`` (post-S13 U5, ``models/layout.py``: the base folder names the model the
LoRA is for, ``qwen-image-edit-2511`` or ``flux2-klein-4b``; a LoRA whose detected family is another one is not used,
with the reason shown), and the app detects what each is; nothing is ever written into those folders. Before U5 both
lived in ``.local\\models\\overrides\\image\\``, which keeps working: what is found there is used as before and
flagged "move to <new path>" (:func:`scan_installed`).

* **A diffusers folder** (``model_index.json``): its family from ``_class_name`` (:data:`FAMILIES`), its parts from
  the folder (a ``transformer`` with ``config.json`` and weights, ``vae``, ``text_encoder``, ``scheduler``).
* **A single ``.safetensors`` file** (alone in its folder, a README and Hugging Face's ``.cache`` aside), read by
  its header only:

  - a **transformer** (its keys, after a ``model.diffusion_model.`` / ``diffusion_model.`` prefix, match a family's
    signature): it needs a diffusers folder of the same family for its text encoder, VAE and scheduler, and is
    paired with the first one whose transformer has the same block count and width (:class:`ImageModel` ``pairs``);
  - a **LoRA** (every key ends in ``lora_A`` / ``lora_B`` (PEFT, the diffusers format) or ``lora_down`` /
    ``lora_up`` / ``alpha`` on the transformer's own module names, the format Lightning's LoRAs ship in): its family
    from the modules it targets. Its *role*: a **camera-angle** LoRA by its model card's YAML tags (``camera-angles``
    / ``multi-angle``; its ``<sks> <azimuth> <elevation> <distance>`` prompts the Qwen recipe uses,
    ``imagegen/recipe.py``), or a **fast-sampling** (step-distilled) LoRA with its step count: from its header
    metadata where present (``steps`` / ``num_inference_steps`` / ``distill_steps``), else by the file-name rule
    :data:`FAST_NAME` (post-S13 L2): the name contains Lightning, Turbo, Hyper or LCM **and** ``<N>steps`` /
    ``<N>-step`` gives N. Any other LoRA is reported and not used. A LoRA folder may hold several LoRA files (each is
    one LoRA, its id ``<folder>/<file stem>``).

* ``image-model.toml`` (optional) overrides what was detected: ``family``, ``kind`` (``model`` | ``lora``),
  ``role`` (a LoRA's), ``steps`` (a fast-sampling LoRA's), ``components`` (the folder a single file pairs with),
  ``strength`` (a LoRA's); in a folder of several LoRA files it applies to each. It never makes a file of another
  structure acceptable.

The revision is read from Hugging Face's own download record when the folder has one
(``.cache\\huggingface\\download\\<file>.metadata``: the commit, then the ETag, which for a Git LFS file is its
SHA-256). Nothing is hashed here: the folders are large and read-only, and a render records what it used.
"""

from __future__ import annotations

import json
import re
import tomllib
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from i_am_the_director_now.models.formats import FormatError, read_safetensors_header
from i_am_the_director_now.models import layout

LTX_FAMILY = layout.LTX_FAMILY

IMAGE_SLOT = "image"
MANIFEST_NAME = "image-model.toml"
MANIFEST_KEYS = frozenset({"family", "kind", "role", "components", "strength", "steps"})
HF_CACHE = Path(".cache") / "huggingface" / "download"
IGNORED_NAMES = frozenset({".cache", ".gitattributes", "readme.md", "license.md", "license", "license.txt", MANIFEST_NAME})
MODEL_PREFIXES = ("model.diffusion_model.", "diffusion_model.")
LORA_PREFIXES = ("transformer.", "diffusion_model.", "base_model.model.")
DIFFUSERS, SINGLE_FILE = "diffusers", "single-file"
CAMERA_ANGLES, FAST_SAMPLING, OTHER_ROLE = "camera-angles", "fast-sampling", "other"
# The file-name rule for a step-distilled LoRA without step metadata (post-S13 L2, predeclared in
# dev/cast_l2/PREDECLARED.md): a distillation word, and the step count before "step(s)".
FAST_NAME = re.compile(r"(?i)(lightning|turbo|hyper|lcm)")
FAST_STEPS = re.compile(r"(?i)(\d+)[-_ ]?steps?\b")
STEP_METADATA = ("steps", "num_inference_steps", "distill_steps")
FLOAT_DTYPES = frozenset({"BF16", "F16", "F32"})
IMAGE_MODEL_PICK = "image-model"  # the picker keys (models/picks.py)
LTX_LORA_MARKERS = (".attn1.", ".attn2.", "audio_attn", "audio_ff", "video_to_audio", "audio_to_video")


def lora_pick_key(family: str, role: str) -> str:
    return f"image-lora:{family}:{role}"


_LORA_SUFFIX = re.compile(r"\.(lora_A|lora_B|lora_down|lora_up)(\.[A-Za-z0-9_]+)?\.weight$|\.alpha$")
_SHA_RE = re.compile(r"^[0-9a-f]{64}$")
_COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")


@dataclass(frozen=True)
class Family:
    """An image-edit model family the app can run (``imagegen/driver.py`` has its loader, ``recipe.py`` its recipe)."""

    id: str
    label: str
    pipelines: tuple[str, ...]  # diffusers pipeline classes (model_index.json _class_name)
    transformer: str  # its diffusers transformer class
    signatures: tuple[tuple[str, ...], ...]  # key sets (any one) that identify a single transformer file
    block_patterns: tuple[str, ...]  # regexes counting the transformer's blocks in a single file (by layout)
    width_keys: tuple[str, ...]  # a key whose shape[0] is the transformer's inner width (by layout)
    lora_markers: tuple[str, ...]  # module-name parts only this family's transformer has
    min_diffusers: str  # the diffusers release that first runs this family as the app does


FAMILIES: dict[str, Family] = {
    f.id: f
    for f in (
        Family(
            "qwen-image-edit", "Qwen-Image-Edit (2509 / 2511)", ("QwenImageEditPlusPipeline",),
            "QwenImageTransformer2DModel",
            (("transformer_blocks.0.img_mod.1.weight", "txt_norm.weight", "img_in.weight"),),
            (r"^transformer_blocks\.(\d+)\.",), ("transformer_blocks.0.attn.to_q.weight",),
            ("img_mod", "txt_mod", "img_mlp", "txt_mlp"), "0.37.0",
        ),
        Family(
            "flux2-klein", "FLUX.2 [klein]", ("Flux2KleinPipeline",), "Flux2Transformer2DModel",
            (("double_stream_modulation_img.linear.weight", "single_transformer_blocks.0.attn.to_qkv_mlp_proj.weight"),
             ("double_stream_modulation_img.lin.weight", "single_blocks.0.linear1.weight")),
            (r"^transformer_blocks\.(\d+)\.", r"^double_blocks\.(\d+)\."),
            ("transformer_blocks.0.attn.to_q.weight", "double_blocks.0.img_attn.qkv.weight"),
            ("single_transformer_blocks", "to_qkv_mlp_proj", "double_stream_modulation", "single_blocks", "linear1"),
            "0.37.0",
        ),
    )
}  # fmt: skip
PIPELINE_FAMILY = {p: f.id for f in FAMILIES.values() for p in f.pipelines}


class ImageModelRejected(ValueError):
    """A folder in the image slot the app cannot use; the message is user-facing."""


@dataclass(frozen=True)
class ImageModel:
    """A usable image-edit model: a diffusers folder, or a single transformer file paired with one."""

    id: str  # its folder name
    family: str
    layout: str  # DIFFUSERS | SINGLE_FILE
    path: str  # the diffusers folder, or the single file
    components: str  # the diffusers folder its text encoder / VAE / scheduler come from (itself for DIFFUSERS)
    pipeline: str  # the diffusers pipeline class
    revision: str | None  # the Hugging Face commit, when the download recorded one
    bytes: int
    evidence: str  # how it was recognized (plain words)
    pairs: str | None = None  # SINGLE_FILE: the id of the diffusers folder it pairs with
    where: str = ""  # post-S13 U5: its folder as the page shows it (.local\models\image\<id>)
    move_to: str | None = None  # post-S13 U5: where it belongs when it was found in the old layout

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ImageLora:
    """A LoRA in the image slot, for one family."""

    id: str
    family: str
    role: str  # CAMERA_ANGLES | FAST_SAMPLING | OTHER_ROLE
    path: str
    sha256: str | None  # recorded by the Hugging Face download (its LFS ETag), not re-hashed
    revision: str | None
    bytes: int
    rank: int
    alpha: float | None
    strength: float | None  # the manifest's, else None (the recipe's)
    evidence: str
    steps: int | None = None  # FAST_SAMPLING: the step count it was distilled for
    where: str = ""  # post-S13 U5: its folder as the page shows it (.local\models\lora\<base>\<name>)
    move_to: str | None = None  # post-S13 U5: where it belongs when it was found in the old layout

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Chosen:
    """What a sheet uses: the model, its camera-angle LoRA and its fast-sampling LoRA (each optional)."""

    model: ImageModel
    angle: ImageLora | None = None
    fast: ImageLora | None = None
    notes: tuple[str, ...] = ()  # post-S13 U5: what the Owner's picks changed (a pick gone: the first found)
    extra: tuple[ImageLora, ...] = ()  # post-S13 U5: LoRAs of no known role the Owner switched on (default off)


@dataclass(frozen=True)
class Rejected:
    id: str
    reason: str
    where: str = ""  # post-S13 U5: the folder as the page shows it

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ImageModels:
    """What the image slot holds: usable models, LoRAs and what was refused (and why)."""

    root: str
    models: tuple[ImageModel, ...] = ()
    loras: tuple[ImageLora, ...] = ()
    rejected: tuple[Rejected, ...] = ()
    note: str | None = None  # e.g. the slot is absent or disabled

    def to_json(self) -> dict[str, Any]:
        return {"root": self.root, "models": [m.to_json() for m in self.models], "loras": [x.to_json() for x in self.loras],
                "rejected": [r.to_json() for r in self.rejected], "note": self.note}  # fmt: skip

    def ranked_models(self, order: Iterable[str]) -> list[ImageModel]:
        """The usable models in "first found" order: the families in ``order`` (the recipe's preference), then any
        other, each family's models in case-insensitive name order (post-S13 U5)."""
        order = list(order)
        ranked = order + sorted(f for f in FAMILIES if f not in order)
        return sorted(self.models, key=lambda m: (ranked.index(m.family) if m.family in ranked else len(ranked),
                                                  m.id.lower(), m.id))  # fmt: skip

    def switched(self, picks: Mapping[str, str] | None, lora: ImageLora) -> bool | None:
        """The Owner's on/off switch of ``lora`` (post-S13 U5), or None when he never switched it."""
        base = layout.base_for_family(lora.family)
        value = (picks or {}).get(f"lora-on:{base}:{lora.id}")
        return None if value not in ("on", "off") else value == "on"

    def lora_candidates(self, family: str, role: str, fast_steps: Iterable[int] = (),
                        picks: Mapping[str, str] | None = None) -> list[ImageLora]:  # fmt: skip
        """A family's LoRAs of one role in "first found" order: a fast-sampling LoRA by the recipe's step order
        (``fast_steps``; others after), then case-insensitive name order (post-S13 U5). One the Owner switched off is
        no candidate."""
        steps = list(fast_steps)
        found = [x for x in self.loras if x.family == family and x.role == role and self.switched(picks, x) is not False]
        if role == FAST_SAMPLING:
            found = [x for x in found if x.steps in steps]  # none in the recipe's steps (or no steps): full steps
        return sorted(found, key=lambda x: (steps.index(x.steps) if x.steps in steps else len(steps), x.id.lower(), x.id))

    def choose(self, order: Iterable[str], fast_steps: Iterable[int] = (),
               picks: Mapping[str, str] | None = None) -> Chosen | None:  # fmt: skip
        """What a sheet uses: the first installed family in ``order`` (then any), its camera-angle LoRA, and the
        first installed fast-sampling LoRA of that family whose step count is in ``fast_steps`` (in that order).

        ``picks`` (post-S13 U5, ``models/picks.py``): the Owner's image model (``image-model``) and LoRA of a role
        (``image-lora:<family>:<role>``) replace the first found while they are installed and usable; a pick that is
        gone (or of another family than the model) falls back to the first found, with a note."""
        picks = picks or {}
        ranked = self.ranked_models(order)
        if not ranked:
            return None
        notes: list[str] = []
        model = ranked[0]
        wanted = picks.get(IMAGE_MODEL_PICK)
        if wanted is not None and wanted != model.id:
            found = next((m for m in ranked if m.id == wanted), None)
            if found is not None:
                model = found
            else:
                why = next((r.reason for r in self.rejected if r.id == wanted), "it is not installed any more")
                notes.append(f"the picked image model {wanted} is not usable ({why}); using {model.id}, the first found")
        chosen: dict[str, ImageLora | None] = {}
        for role in (CAMERA_ANGLES, FAST_SAMPLING):
            options = self.lora_candidates(model.family, role, fast_steps if role == FAST_SAMPLING else (), picks)
            pick = picks.get(lora_pick_key(model.family, role))
            lora = options[0] if options else None
            if pick is not None and (lora is None or pick != lora.id):
                found_lora = next((x for x in options if x.id == pick), None)
                if found_lora is not None:
                    lora = found_lora
                else:
                    notes.append(f"the picked {role} LoRA {pick} is not usable with {model.id}; "
                                 + (f"using {lora.id}, the first found" if lora is not None else "none is used"))
            chosen[role] = lora
        extra = tuple(x for x in sorted(self.loras, key=lambda x: (x.id.lower(), x.id))
                      if x.family == model.family and x.role == OTHER_ROLE and self.switched(picks, x) is True)  # fmt: skip
        return Chosen(model, chosen[CAMERA_ANGLES], chosen[FAST_SAMPLING], tuple(notes), extra)


def _entries(folder: Path) -> list[Path]:
    return sorted((p for p in folder.iterdir() if p.name.lower() not in IGNORED_NAMES), key=lambda p: p.name.lower())


def _size(folder: Path) -> int:
    total = 0
    for path in folder.rglob("*"):
        if HF_CACHE.parts[0] in path.relative_to(folder).parts:
            continue
        if path.is_file():
            total += path.stat().st_size
    return total


def hf_record(folder: Path, relative: str) -> tuple[str | None, str | None]:
    """(commit, sha256) from Hugging Face's download record of ``relative`` in ``folder`` (``None`` where absent)."""
    record = folder / HF_CACHE / f"{relative}.metadata"
    try:
        lines = record.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError):
        return None, None
    commit = lines[0].strip() if lines and _COMMIT_RE.match(lines[0].strip()) else None
    etag = lines[1].strip().strip('"') if len(lines) > 1 else ""
    return commit, etag if _SHA_RE.match(etag) else None


def read_manifest(folder: Path) -> dict[str, Any]:
    path = folder / MANIFEST_NAME
    if not path.is_file():
        return {}
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise ImageModelRejected(f"{MANIFEST_NAME} is not valid TOML: {exc}") from None
    unknown = sorted(set(data) - MANIFEST_KEYS)
    if unknown:
        raise ImageModelRejected(f"{MANIFEST_NAME} has unknown key(s) {', '.join(unknown)}; allowed: "
                                 f"{', '.join(sorted(MANIFEST_KEYS))}")  # fmt: skip
    if "family" in data and data["family"] not in FAMILIES:
        raise ImageModelRejected(f"{MANIFEST_NAME} names family {data['family']!r}; known: {', '.join(FAMILIES)}")
    if data.get("kind", "model") not in ("model", "lora"):
        raise ImageModelRejected(f"{MANIFEST_NAME} kind is 'model' or 'lora'")
    if "strength" in data and not isinstance(data["strength"], (int, float)):
        raise ImageModelRejected(f"{MANIFEST_NAME} strength is a number")
    return data


def _json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise ImageModelRejected(f"{path.name} cannot be read: {exc}") from None
    if not isinstance(data, dict):
        raise ImageModelRejected(f"{path.name} is not a JSON object")
    return data


def _strip(key: str, prefixes: tuple[str, ...]) -> str:
    for prefix in prefixes:
        if key.startswith(prefix):
            return key[len(prefix):]
    return key


# --- diffusers folders -----------------------------------------------------------------------------


def transformer_shape(folder: Path) -> tuple[int, int]:
    """(blocks, inner width) of a diffusers folder's transformer, from its config."""
    config = _json(folder / "transformer" / "config.json")
    try:
        blocks = int(config["num_layers"])
        width = int(config["num_attention_heads"]) * int(config["attention_head_dim"])
    except (KeyError, TypeError, ValueError):
        raise ImageModelRejected("transformer/config.json lacks num_layers / num_attention_heads / attention_head_dim") from None
    return blocks, width


def detect_diffusers(folder: Path, manifest: Mapping[str, Any]) -> ImageModel:
    index = _json(folder / "model_index.json")
    pipeline = str(index.get("_class_name", ""))
    family = manifest.get("family") or PIPELINE_FAMILY.get(pipeline)
    if family is None:
        raise ImageModelRejected(f"its pipeline {pipeline or 'unknown'} is not one the app can run for reference sheets "
                                 f"(supported: {', '.join(PIPELINE_FAMILY)})")  # fmt: skip
    fam = FAMILIES[family]
    if pipeline not in fam.pipelines:
        raise ImageModelRejected(f"its pipeline {pipeline} is not a {fam.label} pipeline")
    for part in ("transformer", "vae", "text_encoder", "scheduler"):
        if not isinstance(index.get(part), list) or not (folder / part).is_dir():
            raise ImageModelRejected(f"the diffusers folder has no {part}")
    transformer = folder / "transformer"
    if not any(p.suffix == ".safetensors" for p in transformer.iterdir()):
        raise ImageModelRejected("transformer/ holds no .safetensors weights")
    if str(index["transformer"][-1]) != fam.transformer:
        raise ImageModelRejected(f"its transformer is {index['transformer'][-1]}, not {fam.transformer}")
    transformer_shape(folder)
    partial = [p.name for p in folder.rglob("*") if p.suffix in (".part", ".incomplete", ".tmp", ".partial")
               and HF_CACHE.parts[0] not in p.relative_to(folder).parts]  # fmt: skip
    if partial:
        raise ImageModelRejected(f"it holds an unfinished download ({partial[0]})")
    commit, _ = hf_record(folder, "model_index.json")
    how = (f"model_index.json _class_name {pipeline}" if "family" not in manifest
           else f"{MANIFEST_NAME} family {family} (model_index.json: {pipeline})")  # fmt: skip
    return ImageModel(folder.name, family, DIFFUSERS, str(folder), str(folder), pipeline, commit, _size(folder), how)


# --- single files ----------------------------------------------------------------------------------


def _family_of_keys(keys: set[str]) -> str | None:
    for fam in FAMILIES.values():
        if any(all(k in keys for k in signature) for signature in fam.signatures):
            return fam.id
    return None


def _shape_of_file(fam: Family, tensors: Mapping[str, Any]) -> tuple[int, int] | None:
    for pattern, width_key in zip(fam.block_patterns, fam.width_keys, strict=True):
        if width_key not in tensors:
            continue
        indices = {int(m.group(1)) for k in tensors if (m := re.match(pattern, k))}
        return (max(indices) + 1 if indices else 0), int(tensors[width_key].shape[0])
    return None


def _lora_info(keys: Iterable[str], tensors: Mapping[str, Any], metadata: Mapping[str, str]) -> tuple[int, float | None]:
    ranks = sorted({int(tensors[k].shape[0]) for k in keys if ".lora_A" in k or ".lora_down" in k})
    rank = ranks[-1] if ranks else 0
    alpha = None
    raw = metadata.get("lora_adapter_metadata")
    if raw:
        try:
            for name, value in json.loads(raw).items():
                if name.endswith("lora_alpha") and isinstance(value, (int, float)):
                    alpha = float(value)
        except ValueError:
            pass
    return rank, alpha


def fast_steps_of(file: Path, metadata: Mapping[str, str]) -> tuple[int | None, str]:
    """A fast-sampling LoRA's step count and where it came from: header metadata, else :data:`FAST_NAME`'s rule."""
    for key in STEP_METADATA:
        value = metadata.get(key)
        if value is not None and str(value).strip().isdigit():
            return int(str(value).strip()), f"header metadata {key}"
    match = FAST_STEPS.search(file.stem)
    if FAST_NAME.search(file.stem) and match:
        return int(match.group(1)), "file name"
    return None, ""


def card_role(folder: Path) -> str:
    """A LoRA's role from its model card's YAML front matter tags (``README.md``), else :data:`OTHER_ROLE`."""
    for name in ("README.md", "readme.md"):
        path = folder / name
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return OTHER_ROLE
        if not text.startswith("---"):
            return OTHER_ROLE
        front = text.split("---", 2)[1] if text.count("---") >= 2 else ""
        tags = {line.strip()[2:].strip().lower() for line in front.splitlines() if line.strip().startswith("- ")}
        return CAMERA_ANGLES if tags & {"camera-angles", "multi-angle", "multiple-angles"} else OTHER_ROLE
    return OTHER_ROLE


def detect_single(folder: Path, file: Path, manifest: Mapping[str, Any], many: int = 1) -> ImageModel | ImageLora:
    try:
        header = read_safetensors_header(file)
    except (FormatError, OSError) as exc:
        raise ImageModelRejected(f"{file.name} is not a complete safetensors file: {exc}") from None
    keys = set(header.tensors)
    commit, sha = hf_record(folder, file.name)
    lora_keys = [k for k in keys if _LORA_SUFFIX.search(k)]
    kind = manifest.get("kind") or ("lora" if lora_keys and len(lora_keys) == len(keys) else "model")
    if kind == "lora":
        if not lora_keys:
            raise ImageModelRejected(f"{MANIFEST_NAME} says lora, but {file.name} has no LoRA tensors")
        modules = {_strip(k, LORA_PREFIXES) for k in lora_keys}
        family = manifest.get("family") or next(
            (f.id for f in FAMILIES.values() if any(marker in m for m in modules for marker in f.lora_markers)), None)
        if family is None:
            if lora_family(lora_keys) == LTX_FAMILY:
                raise ImageModelRejected(f"{file.name} is an LTX-2.5 LoRA, not an image-edit one: it belongs in "
                                         f"lora\\{layout.LTX_BASE}\\")  # fmt: skip
            raise ImageModelRejected(f"{file.name} is a LoRA for no family the app runs")
        peft = all(".lora_A" in k or ".lora_B" in k for k in lora_keys)
        named = all(re.match(r"^[a-z_]+\.\d+\.", _strip(k, LORA_PREFIXES)) for k in lora_keys)  # module paths, not kohya
        if not peft and not (named and all(".lora_down" in k or ".lora_up" in k or k.endswith(".alpha") for k in lora_keys)):
            raise ImageModelRejected(f"{file.name} is a {FAMILIES[family].label} LoRA in a format the app does not fuse "
                                     "(supported: diffusers/PEFT lora_A / lora_B, or lora_down / lora_up / alpha on the "
                                     "transformer's own module names)")  # fmt: skip
        rank, alpha = _lora_info(lora_keys, header.tensors, header.metadata)
        steps, source = fast_steps_of(file, header.metadata)
        if "steps" in manifest:
            steps, source = int(manifest["steps"]), MANIFEST_NAME
        role = manifest.get("role") or (FAST_SAMPLING if steps else card_role(folder))
        how = f"LoRA tensors (rank {rank}) targeting {FAMILIES[family].label} modules; role {role}"
        if role == FAST_SAMPLING:
            how += f", {steps} steps (from the {source})"
        strength = float(manifest["strength"]) if "strength" in manifest else None
        lora_id = folder.name if many == 1 else f"{folder.name}/{file.stem}"
        return ImageLora(lora_id, family, role, str(file), sha, commit, header.file_bytes, rank, alpha, strength, how,
                         steps if role == FAST_SAMPLING else None)  # fmt: skip
    stripped = {_strip(k, MODEL_PREFIXES): v for k, v in header.tensors.items()}
    family = manifest.get("family") or _family_of_keys(set(stripped))
    if family is None:
        raise ImageModelRejected(f"{file.name} is not a transformer of a family the app runs "
                                 f"({', '.join(f.label for f in FAMILIES.values())})")  # fmt: skip
    dtypes = {t.dtype for t in stripped.values()}
    if not dtypes <= FLOAT_DTYPES:
        raise ImageModelRejected(f"{file.name} holds {', '.join(sorted(dtypes - FLOAT_DTYPES))} weights; the app reads "
                                 "BF16/FP16/FP32 transformer files only")  # fmt: skip
    fam = FAMILIES[family]
    shape = _shape_of_file(fam, stripped)
    if shape is None:
        raise ImageModelRejected(f"{file.name} has no {fam.label} block structure the app can read")
    how = f"header keys match the {fam.label} transformer ({shape[0]} blocks, width {shape[1]})"
    return ImageModel(folder.name, family, SINGLE_FILE, str(file), "", "", commit, header.file_bytes, how,
                      pairs=manifest.get("components"))  # fmt: skip


def lora_family(keys: Iterable[str]) -> str | None:
    """The model family a LoRA's tensor names target (post-S13 U5): an image family (:data:`FAMILIES` markers),
    ``ltx`` (LTX-2.5's attention module names), or None."""
    lora_keys = [k for k in keys if _LORA_SUFFIX.search(k)]
    modules = {_strip(k, LORA_PREFIXES) for k in lora_keys}
    for fam in FAMILIES.values():
        if any(marker in m for m in modules for marker in fam.lora_markers):
            return fam.id
    if any(marker in m for m in modules for marker in LTX_LORA_MARKERS):
        return LTX_FAMILY
    return None


def foreign_to_ltx(header: Any) -> str | None:
    """Why a LoRA in an LTX LoRA folder is not used when it is an image-edit model's LoRA (post-S13 U5: its base
    folder names another model), else None."""
    family = lora_family(header.tensors)
    if family is None or family == LTX_FAMILY:
        return None
    base = layout.base_for_family(family)
    where = f"lora\\{base}\\" if base else "an image-edit model's LoRA folder"
    return f"is a {FAMILIES[family].label} LoRA, not an LTX-2.5 one: it belongs in {where}"


def _pair(model: ImageModel, folders: Mapping[str, ImageModel]) -> ImageModel:
    """A single transformer file with the diffusers folder of its family it takes its other parts from."""
    fam = FAMILIES[model.family]
    header = read_safetensors_header(Path(model.path))
    stripped = {_strip(k, MODEL_PREFIXES): v for k, v in header.tensors.items()}
    shape = _shape_of_file(fam, stripped)
    if model.pairs and (model.pairs not in folders or folders[model.pairs].family != model.family):
        raise ImageModelRejected(f"{MANIFEST_NAME} components {model.pairs!r} is not a {fam.label} diffusers folder here")
    candidates = [folders[model.pairs]] if model.pairs else [m for m in folders.values() if m.family == model.family]
    for folder in candidates:
        if transformer_shape(Path(folder.path)) == shape:
            return ImageModel(model.id, model.family, SINGLE_FILE, model.path, folder.path, folder.pipeline, model.revision,
                              model.bytes, f"{model.evidence}; encoders, VAE and scheduler from {folder.id}", folder.id)  # fmt: skip
    if not candidates:
        raise ImageModelRejected(f"a single {fam.label} transformer file needs a {fam.label} diffusers folder in the image "
                                 "slot for its text encoder and VAE")  # fmt: skip
    raise ImageModelRejected(f"no {fam.label} diffusers folder here has a transformer of its size "
                             f"({shape[0]} blocks, width {shape[1]})")  # fmt: skip


def scan(root: Path, *, models_root: Path | None = None, legacy: bool = False) -> ImageModels:
    """Detect everything in one image-model folder ``root`` (``.local\\models\\image``).

    Post-S13 U5: with ``models_root`` each model and LoRA records where it is (``where``) and, where it does not belong,
    where to move it (``move_to``): a LoRA folder belongs in ``lora\\<base>\\<name>\\``; with ``legacy`` (the old
    ``overrides\\image\\``) a model belongs in ``image\\<id>\\``."""
    root = Path(root)
    if not root.is_dir():
        return ImageModels(str(root), note="no image model is installed")
    shown = (lambda p: layout.shown(p, models_root)) if models_root is not None else (lambda p: "")  # noqa: E731
    folders: dict[str, ImageModel] = {}
    singles: list[ImageModel] = []
    loras: list[ImageLora] = []
    rejected: list[Rejected] = []
    for entry in sorted(root.iterdir(), key=lambda p: p.name.lower()):
        if not entry.is_dir():
            rejected.append(Rejected(entry.name, "put each model in its own folder: image\\<name>\\", shown(entry)))
            continue
        try:
            manifest = read_manifest(entry)
            if (entry / "model_index.json").is_file():
                folders[entry.name] = _placed(detect_diffusers(entry, manifest), entry, models_root, legacy)
                continue
            files = [p for p in _entries(entry) if p.is_file()]
            weights = [p for p in files if p.suffix.lower() == ".safetensors"]
            if not weights or len(weights) != len(files):
                raise ImageModelRejected("a model folder holds a diffusers layout (model_index.json), one .safetensors "
                                         "file, or several LoRA files (a README and the manifest aside)")  # fmt: skip
            found_all = [detect_single(entry, w, manifest, len(weights)) for w in weights]
            if len(found_all) > 1 and not all(isinstance(f, ImageLora) for f in found_all):
                raise ImageModelRejected("a folder of several .safetensors files must hold LoRAs only (a model "
                                         "file needs a folder of its own)")  # fmt: skip
            for found in found_all:
                placed = _placed(found, entry, models_root, legacy)
                (loras if isinstance(found, ImageLora) else singles).append(placed)  # type: ignore[arg-type]
        except (ImageModelRejected, OSError) as exc:
            rejected.append(Rejected(entry.name, str(exc), shown(entry)))
    paired: list[ImageModel] = []
    for model in singles:
        try:
            paired.append(_pair(model, folders))
        except (ImageModelRejected, FormatError, OSError) as exc:
            rejected.append(Rejected(model.id, str(exc), model.where))
    models = tuple(sorted([*folders.values(), *paired], key=lambda m: m.id.lower()))
    note = None if models else "no usable image model is installed"
    return ImageModels(str(root), models, tuple(loras), tuple(rejected), note)


def _placed(found: Any, entry: Path, models_root: Path | None, legacy: bool) -> Any:
    """``found`` with its folder (``where``) and, in the wrong place, where it belongs (``move_to``; post-S13 U5)."""
    if models_root is None:
        return found
    move_to = None
    if isinstance(found, ImageLora):
        base = layout.base_for_family(found.family)
        if base is not None:
            move_to = layout.legacy_lora_destination(models_root, base, entry.name)
    elif legacy:
        move_to = layout.image_destination(models_root, entry.name)
    return replace(found, where=layout.shown(entry, models_root), move_to=move_to)


def scan_lora_bases(models_root: Path) -> tuple[list[ImageLora], list[Rejected]]:
    """The image-edit LoRAs of ``lora\\<base>\\<name>\\`` (post-S13 U5). The base folder names the model: a LoRA
    whose detected family is another one is refused with the reason; ``lora\\ltx-2.5\\`` is the LTX LoRAs' (read by
    the LTX selection, ``models/overrides.py``)."""
    root = layout.lora_root(models_root)
    if not root.is_dir():
        return [], []
    loras: list[ImageLora] = []
    rejected: list[Rejected] = []
    known = ", ".join(layout.BASES)
    for base_dir in sorted(root.iterdir(), key=lambda p: p.name.lower()):
        where = layout.shown(base_dir, models_root)
        if not base_dir.is_dir():
            rejected.append(Rejected(base_dir.name, f"a file outside a base folder; LoRAs go in lora\\<base>\\<name>\\ "
                                                    f"(bases: {known})", where))  # fmt: skip
            continue
        base = layout.BASES.get(base_dir.name)
        if base is None:
            rejected.append(Rejected(base_dir.name, f"unknown base folder {base_dir.name!r}; the bases are {known}", where))
            continue
        if base.family == LTX_FAMILY:
            continue
        for entry in sorted(base_dir.iterdir(), key=lambda p: p.name.lower()):
            spot = layout.shown(entry, models_root)
            if not entry.is_dir():
                rejected.append(Rejected(entry.name, f"put each LoRA in its own folder: lora\\{base.id}\\<name>\\", spot))
                continue
            try:
                manifest = read_manifest(entry)
                files = [p for p in _entries(entry) if p.is_file()]
                weights = [p for p in files if p.suffix.lower() == ".safetensors"]
                if not weights or len(weights) != len(files):
                    raise ImageModelRejected("a LoRA folder holds one or more .safetensors LoRA files (a README and the "
                                             "manifest aside)")  # fmt: skip
                found_all = [detect_single(entry, w, manifest, len(weights)) for w in weights]
                for found in found_all:
                    if isinstance(found, ImageModel):
                        raise ImageModelRejected(f"{Path(found.path).name} is an image model, not a LoRA: it belongs in "
                                                 f"image\\{entry.name}\\")  # fmt: skip
                    if found.family != base.family:
                        other = layout.base_for_family(found.family)
                        raise ImageModelRejected(
                            f"{Path(found.path).name} is a {FAMILIES[found.family].label} LoRA, but this folder is for "
                            f"{base.label}: it is not used (it belongs in lora\\{other}\\)")  # fmt: skip
                loras += [replace(found, where=spot) for found in found_all]  # type: ignore[misc]
            except (ImageModelRejected, OSError) as exc:
                rejected.append(Rejected(entry.name, str(exc), spot))
    return loras, rejected


def scan_installed(models_root: Path, overrides: Path | None = None) -> ImageModels:
    """Every image-edit model and image LoRA installed (post-S13 U5): ``image\\``, the LoRA base folders, and the old
    ``overrides\\image\\`` (used as before, flagged "move to"; ``overrides``: the overrides folder, by default
    ``<models_root>\\overrides``). A model name found twice is used once (the new place)."""
    models_root = Path(models_root)
    overrides = Path(overrides) if overrides is not None else models_root / layout.OVERRIDES
    new = scan(layout.image_root(models_root), models_root=models_root)
    old = scan(layout.legacy_image_root(overrides), models_root=models_root, legacy=True)
    based, based_rejected = scan_lora_bases(models_root)
    models = list(new.models)
    rejected = [*new.rejected, *based_rejected, *old.rejected]
    for model in old.models:
        if any(m.id.lower() == model.id.lower() for m in models):
            rejected.append(Rejected(model.id, f"an image model named {model.id} is in image\\ too; that one is used",
                                     model.where))  # fmt: skip
        else:
            models.append(model)
    loras = [*based, *new.loras, *old.loras]
    models_sorted = tuple(sorted(models, key=lambda m: (m.id.lower(), m.id)))
    note = None if models_sorted else "no usable image model is installed"
    return ImageModels(layout.shown(layout.image_root(models_root), models_root), models_sorted, tuple(loras),
                       tuple(rejected), note)  # fmt: skip


def installed(settings: Any) -> ImageModels:
    """:func:`scan_installed` for the app's settings (``.local\\models``)."""
    return scan_installed(layout.models_root(settings), Path(settings.models_overrides_dir))


def summary(found: ImageModels) -> str:
    """One plain line for the doctor and the Cast screen."""
    parts = [f"{m.id} ({FAMILIES[m.family].label}, {m.layout}{', rev ' + m.revision[:8] if m.revision else ''})"
             for m in found.models]  # fmt: skip
    parts += [f"LoRA {x.id} ({FAMILIES[x.family].label}, {x.role}{f', {x.steps} steps' if x.steps else ''})"
              for x in found.loras]
    text = "; ".join(parts) if parts else (found.note or "nothing installed")
    if found.rejected:
        text += "; not usable: " + "; ".join(f"{r.id}: {r.reason}" for r in found.rejected[:3])
    return text

