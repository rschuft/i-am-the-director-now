"""The image models installed for the starting images and the end-frame hold (stdlib only, header reads only).

The layout (``models/layout.py``): an image-edit model lives in ``<tree>\\image\\<model>\\`` and its LoRAs inside it,
in ``<tree>\\image\\<model>\\lora\\<name>\\`` (the model folder names the model the LoRA is for; a LoRA whose detected
family is another one is not used, with the reason shown). The tree is ``downloaded\\`` for what the app (or its
maintainers, recorded in ``models.lock.json``) fetched and ``overrides\\`` for what the user loads by hand.
``overrides\\image\\<model>\\`` overlays ``downloaded\\image\\<model>\\`` part by part (:func:`scan_installed`): each
component folder, ``model_index.json`` and each ``lora\\<name>\\`` the override has replaces the system one, the rest
is the system copy's; an override folder of a model the system does not have must be complete. The app detects what
each is; nothing is ever written into those folders. The old places (U5's top-level ``image\\`` and
``lora\\<base>\\<name>\\``, ``overrides\\lora\\<base>\\<name>\\``, a LoRA folder directly in ``image\\``) are read as
override folders and flagged "move to <new path>".

* **A diffusers folder** (``model_index.json``): its family from ``_class_name`` (:data:`FAMILIES`), its parts from
  the folder (a ``transformer`` with ``config.json`` and weights, ``vae``, ``text_encoder``, ``scheduler``). A model
  folder can only name the classes the app uses: each component in ``model_index.json`` names the class the app loads
  it with, and the text encoder's ``config.json`` its model type (:attr:`Family.components`); a folder that names any
  other code is refused (:func:`check_code`), and the image driver checks it again before it imports anything.
* **A single ``.safetensors`` file** (alone in its folder, a README and Hugging Face's ``.cache`` aside), read by
  its header only:

  - a **transformer** (its keys, after a ``model.diffusion_model.`` / ``diffusion_model.`` prefix, match a family's
    signature): it needs a diffusers folder of the same family for its text encoder, VAE and scheduler, and is
    paired with the first one whose transformer has the same block count and width (:class:`ImageModel` ``pairs``);
  - a **LoRA** (every key ends in ``lora_A`` / ``lora_B`` (PEFT, the diffusers format) or ``lora_down`` /
    ``lora_up`` / ``alpha`` on the transformer's own module names): its family from the modules it targets. Its
    *role*: an **outpaint** LoRA, by its card's tags (``outpainting``) or, without a card, its file name
    (:data:`OUTPAINT_NAME`), applied only by Fit's outpaint path, never by a switch. Any other LoRA is reported and
    used only where it is switched on. A LoRA folder may hold several LoRA files (each is one LoRA, its id
    ``<folder>/<file stem>``).

* ``image-model.toml`` (optional) overrides what was detected: ``family``, ``kind`` (``model`` | ``lora``),
  ``role`` (a LoRA's), ``components`` (the folder a single file pairs with), ``strength`` (a LoRA's); in a folder of
  several LoRA files it applies to each. It never makes a file of another structure acceptable.

The one image family is FLUX.2 [klein] (:data:`FAMILIES`; W52, the project owner's decision of 2026-11-30, removed the
other one): a model or LoRA of another family is refused like any file the app cannot run.

The revision is read from Hugging Face's own download record when the folder has one
(``.cache\\huggingface\\download\\<file>.metadata``: the commit, then the ETag, which for a Git LFS file is its
SHA-256). Nothing is hashed here: the folders are large and read-only, and a render records what it used.
"""

from __future__ import annotations

import json
import re
import tomllib
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

from i_am_the_director_now.domain.user_error import UserError, words_or_raise
from i_am_the_director_now.imagegen import gguf_transformer
from i_am_the_director_now.models.formats import (
    FormatError,
    read_gguf_header,
    read_safetensors_header,
    refusal,
    toml_refusal,
)
from i_am_the_director_now.models import layout
from i_am_the_director_now.models.gguf_checkpoint import descriptor as gguf_descriptor
from i_am_the_director_now.models.manifest import FLUX2_KLEIN
from i_am_the_director_now.models.weight_formats import UnsupportedFormat, plain_words

LTX_FAMILY = layout.LTX_FAMILY
# Where the user puts a LoRA or image model by hand, as the messages name it (from the layout, never
# the old places), and how a missing system image model is fetched (a system download, never placed by hand).
LTX_LORA_PLACE = layout.place(layout.OVERRIDE, layout.VIDEO, layout.LTX_BASE, layout.LORA)
IMAGE_LORA_PLACE = layout.place(layout.OVERRIDE, layout.IMAGE, "<model>", layout.LORA, "<name>")
OWN_IMAGE_MODEL_PLACE = layout.place(layout.OVERRIDE, layout.IMAGE, "<name>")
KLEIN_LABEL = layout.BASES[FLUX2_KLEIN.name].label
# W16: the app downloads a missing system model, after asking, when an operation needs it (no terminal command).
KLEIN_DOWNLOAD = f"the app downloads {KLEIN_LABEL}, after asking, when something needs it"

IMAGE_SLOT = "image"
MANIFEST_NAME = "image-model.toml"
MANIFEST_KEYS = frozenset({"family", "kind", "role", "components", "strength"})
HF_CACHE = Path(".cache") / "huggingface" / "download"
NOT_PARTS = frozenset({".cache", layout.LORA})  # a model folder's subfolders that are no pipeline component (L6)
REPLACED = "replaced"  # a Rejected's state: another folder's entry of the same name is used
IGNORED_NAMES = frozenset({".cache", ".gitattributes", "readme.md", "license.md", "license", "license.txt", MANIFEST_NAME})
MODEL_PREFIXES = ("model.diffusion_model.", "diffusion_model.")
LORA_PREFIXES = ("transformer.", "diffusion_model.", "base_model.model.")
DIFFUSERS, SINGLE_FILE = "diffusers", "single-file"
GGUF_SUFFIX = ".gguf"  # a GGUF transformer: a model folder's single file (ADR 0035)
GGUF_PLACE = f"a GGUF is read only as an image model's transformer, the one file of its model folder ({OWN_IMAGE_MODEL_PLACE})"
OTHER_ROLE = "other"
# A green-border outpainting LoRA (fal's flux-2-klein-4B-outpaint-lora): applied by Fit's outpaint path
# only, automatically, never by a switch (:func:`default_use`, :meth:`ImageModels.use_on`). Its role from its model
# card's tags (``outpainting``) or, without a card, its file name (:data:`OUTPAINT_NAME`: the system download keeps
# the repository's file name, ``flux-outpaint-lora.safetensors``, and no README).
OUTPAINT = "outpaint"
OUTPAINT_NAME = re.compile(r"(?i)outpaint")
OUTPAINT_TAGS = frozenset({"outpainting", "outpaint"})
FLOAT_DTYPES = frozenset({"BF16", "F16", "F32"})
IMAGE_MODEL_PICK = "image-model"  # the picker keys (models/picks.py)
LTX_LORA_MARKERS = (".attn1.", ".attn2.", "audio_attn", "audio_ff", "video_to_audio", "audio_to_video")


# The Owner's decisions of 2026-11-25: "pick use cases for lora in the settings, so we can toggle them on
# or off as needed"; a user's LoRA of no known role "can go on every request unless performing outpaint"; "Maybe Fit
# defaults to loras off but allows the user to toggle it on". An image LoRA is switched per use (USES), each switch a
# preference ``lora-use:<model>:<name>:<use>`` (:func:`use_key`); with none stored, the LoRA's old single switch
# ``lora-on:<model>:<name>`` (U5/L6) stands for every use but Fit (NOT_CARRIED, Fit starts with its
# default, look-changing LoRAs off, as the Owner decided), and with neither the default of its role and source
# (:func:`default_use`).
# Post-S13 W37 removed the reference sheets' use ("sheets"): a stored switch for it is dropped by migration 24.
GENERATE, FIT, STILLS = "generate", "fit", "stills"  # GENERATE / FIT: start_jobs' modes
USES = (GENERATE, FIT, STILLS)
USE_LABELS = {GENERATE: "Generate", FIT: "Fit", STILLS: "End pictures"}  # W41: the use key stays "stills"
# The uses the old single switch is NOT carried to (read or written): Fit keeps its
# default (:func:`default_use`) until a ``lora-use:...:fit`` switch is set.
NOT_CARRIED = frozenset({FIT})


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
    # The pipeline's components and the classes the app loads each with: (name, ((library, class), ...)). The driver
    # imports exactly these (``imagegen/driver.py`` ``component_classes``); a model_index.json naming anything else
    # is refused before anything is imported (:func:`index_refusal`).
    components: tuple[tuple[str, tuple[tuple[str, str], ...]], ...] = ()
    text_encoder_types: tuple[str, ...] = ()  # the text encoder's config.json model_type


FAMILIES: dict[str, Family] = {
    f.id: f
    for f in (
        Family(
            "flux2-klein", "FLUX.2 [klein]", ("Flux2KleinPipeline",), "Flux2Transformer2DModel",
            (("double_stream_modulation_img.linear.weight", "single_transformer_blocks.0.attn.to_qkv_mlp_proj.weight"),
             ("double_stream_modulation_img.lin.weight", "single_blocks.0.linear1.weight")),
            (r"^transformer_blocks\.(\d+)\.", r"^double_blocks\.(\d+)\."),
            ("transformer_blocks.0.attn.to_q.weight", "double_blocks.0.img_attn.qkv.weight"),
            ("single_transformer_blocks", "to_qkv_mlp_proj", "double_stream_modulation", "single_blocks", "linear1",
             "double_blocks"),
            "0.37.0",
            # The official files name Qwen2TokenizerFast; transformers 5 saves the same class as Qwen2Tokenizer.
            (("scheduler", (("diffusers", "FlowMatchEulerDiscreteScheduler"),)),
             ("text_encoder", (("transformers", "Qwen3ForCausalLM"),)),
             ("tokenizer", (("transformers", "Qwen2TokenizerFast"), ("transformers", "Qwen2Tokenizer"))),
             ("transformer", (("diffusers", "Flux2Transformer2DModel"),)),
             ("vae", (("diffusers", "AutoencoderKLFlux2"),))),
            ("qwen3",),
        ),
    )
}  # fmt: skip
PIPELINE_FAMILY = {p: f.id for f in FAMILIES.values() for p in f.pipelines}
KLEIN_FAMILY = "flux2-klein"


def lora_family_of_modules(modules: Iterable[str]) -> str | None:
    """The image family a LoRA's module names target (its :class:`Family` ``lora_markers``), or None."""
    modules = list(modules)
    for family in FAMILIES:
        if any(marker in m for m in modules for marker in FAMILIES[family].lora_markers):
            return family
    return None


class ImageModelRejected(UserError, ValueError):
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
    where: str = ""  # its folder as the page shows it (.local\models\<tree>\image\<id>)
    move_to: str | None = None  # where it belongs when it was found in the old layout
    # "override" when any of its parts comes from the overrides folder, else "system"; each part
    # (model_index.json and the component folders the index names) as (name, path, source).
    source: str = layout.OVERRIDE
    parts: tuple[tuple[str, str, str], ...] = ()

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ImageLora:
    """A LoRA in the image slot, for one family."""

    id: str
    family: str
    role: str  # OTHER_ROLE | OUTPAINT (an image-model.toml may name another, which no use applies)
    path: str
    # Recorded by the Hugging Face download (its LFS ETag), not re-hashed; an actor's picture LoRA's is its file's,
    # from the model files' hash cache when a job uses it (``actor_loras.with_cast``, #74).
    sha256: str | None
    revision: str | None
    bytes: int
    rank: int
    alpha: float | None
    strength: float | None  # the manifest's, else None (the recipe's)
    evidence: str
    where: str = ""  # its folder as the page shows it (.local\models\<tree>\image\<model>\lora\<name>)
    move_to: str | None = None  # where it belongs when it was found in the old layout
    source: str = layout.OVERRIDE  # "override" or "system"
    model: str = ""  # the model folder it is for (the base); an old layout's: its base folder

    @property
    def base(self) -> str:
        """Its model (the switch key's base); a LoRA read without a model: its family's base id."""
        return self.model or layout.base_for_family(self.family) or self.family

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Chosen:
    """What an image job uses: the model and its LoRAs."""

    model: ImageModel
    notes: tuple[str, ...] = ()  # what the user's picks changed (a pick gone: the first found)
    extra: tuple[ImageLora, ...] = ()  # LoRAs of no known role that are on (L8: for ``use``)
    use: str = FIT  # the use the LoRAs were chosen for
    skipped: tuple[tuple[str, str], ...] = ()  # (id, why) of every LoRA of the model not used
    outpaint: ImageLora | None = None  # Fit's outpaint LoRA (start_jobs.choose_for only)
    # W87: the actors' picture LoRAs fused after the others (``actor_loras.with_cast``: Generate's actors, a scene's
    # cast for an edit), each an ``actor_loras.ActorLora``; those not used are in ``skipped``.
    cast: tuple[Any, ...] = ()

    @property
    def applied(self) -> tuple[ImageLora, ...]:
        return tuple(x for x in (*self.extra, self.outpaint) if x is not None)


@dataclass(frozen=True)
class Rejected:
    id: str
    reason: str
    where: str = ""  # the folder as the page shows it
    state: str = "refused"  # or REPLACED (an entry of the same name in a higher folder is used)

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

    def ranked_models(self) -> list[ImageModel]:
        """The usable models in "first found" order: override models first, then case-insensitive name order."""
        return sorted(self.models, key=lambda m: (m.source != layout.OVERRIDE, m.id.lower(), m.id))

    @staticmethod
    def switched(picks: Mapping[str, str] | None, lora: ImageLora, use: str) -> tuple[bool | None, str | None]:
        """The user's switch of ``lora`` for ``use`` and where it comes from: ``(on, "set")`` from its
        ``lora-use:`` key, ``(on, "carried")`` from the old single ``lora-on:`` key (read for every use that has no
        ``lora-use:`` key, except :data:`NOT_CARRIED`: Fit), ``(None, None)`` when the user never switched it."""
        picks = picks or {}
        value = picks.get(use_key(lora, use))
        if value in ("on", "off"):
            return value == "on", "set"
        if use in NOT_CARRIED:
            return None, None
        value = picks.get(switch_key(lora))
        if value in ("on", "off"):
            return value == "on", "carried"
        return None, None

    def use_on(self, picks: Mapping[str, str] | None, lora: ImageLora, use: str) -> bool:
        """Whether ``lora`` is on for ``use``: the user's switch (:meth:`switched`), else :func:`default_use`. An
        outpaint LoRA is never on by a switch (Fit's outpaint path applies it itself, :func:`outpaint_loras`)."""
        if lora.role == OUTPAINT:
            return False
        switched, _ = self.switched(picks, lora, use)
        return default_use(lora, use)[0] if switched is None else switched

    def off_reason(self, picks: Mapping[str, str] | None, lora: ImageLora, use: str) -> str:
        """Why ``lora`` is off for ``use`` (plain words; call only when it is)."""
        if lora.role == OUTPAINT:
            return default_use(lora, use)[1]
        switched, how = self.switched(picks, lora, use)
        label = USE_LABELS[use]
        if how == "set":
            return f"switched off for {label}"
        if how == "carried":
            return "switched off (the earlier single switch, for every use but Fit)"
        return f"off for {label} by default: {default_use(lora, use)[1]}"

    def loras_of(self, model: ImageModel) -> list[ImageLora]:
        """The LoRAs of ``model`` (in its folder; a single file's also those of the folder it pairs
        with)."""
        names = {model.id.lower(), (model.pairs or "").lower()} - {""}
        return [x for x in self.loras if x.family == model.family and x.base.lower() in names]

    def outpaint_loras(self, model: ImageModel) -> list[ImageLora]:
        """The outpaint LoRAs of ``model`` in "first found" order: override first, then name order."""
        found = [x for x in self.loras_of(model) if x.role == OUTPAINT]
        return sorted(found, key=lambda x: (x.source != layout.OVERRIDE, x.id.lower(), x.id))

    def choose(self, picks: Mapping[str, str] | None = None, use: str = FIT) -> Chosen | None:
        """What a job of ``use`` uses (Fit by default): the first model found (:meth:`ranked_models`) and the
        model's LoRAs of no known role, each only when it is on for ``use``
        (:meth:`use_on`); every other LoRA of the model is in ``skipped`` with the reason.

        ``picks`` (``models/picks.py``): the user's image model (``image-model``) replaces the first found while it is
        installed and usable; a pick that is gone falls back to the first found, with a note."""
        picks = picks or {}
        ranked = self.ranked_models()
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
        own = sorted(self.loras_of(model), key=lambda x: (x.source != layout.OVERRIDE, x.id.lower(), x.id))
        extra = tuple(x for x in own if x.role == OTHER_ROLE and self.use_on(picks, x, use))
        used = {id(x) for x in extra}
        skipped = []
        for x in own:
            if id(x) in used:
                continue
            if not self.use_on(picks, x, use):
                why = self.off_reason(picks, x, use)
            else:  # switched on, of a role its image-model.toml names that no use applies
                why = f"a LoRA of the role {x.role!r}, which no image job applies"
            skipped.append((x.id, why))
        return Chosen(model, tuple(notes), tuple(with_app_strength(x, picks) for x in extra), use,
                      tuple(skipped))  # fmt: skip


def with_app_strength(lora: ImageLora | None, picks: Mapping[str, str] | None) -> ImageLora | None:
    """``lora`` at the strength set in the app (W12: ``lora-strength:<model>:<id>``), which wins over its
    ``image-model.toml`` strength and its role's recipe strength; unchanged without one. A job reads the stored picks
    when it starts, so a change applies from the next image job."""
    from i_am_the_director_now.models import picks as picks_module

    if lora is None:
        return None
    value = picks_module.strength_value((picks or {}).get(picks_module.strength_key(lora.base, lora.id)))
    return lora if value is None else replace(lora, strength=value)


def switch_key(lora: ImageLora) -> str:
    """An image LoRA's old single on/off switch (``models/picks.py``): ``lora-on:<model>:<id>``. Since
    only read (for every use without a per-use switch, :meth:`ImageModels.switched`)."""
    return f"lora-on:{lora.base}:{lora.id}"


def use_key(lora: ImageLora, use: str) -> str:
    """An image LoRA's switch for one use: ``lora-use:<model>:<id>:<use>``."""
    if use not in USES:
        raise ValueError(f"a LoRA use is one of {', '.join(USES)}")
    return f"lora-use:{lora.base}:{lora.id}:{use}"


def default_use(lora: ImageLora, use: str) -> tuple[bool, str]:
    """Whether a LoRA nobody switched is on for ``use``, and why (the Owner's decisions of 2026-11-25).

    * no known role, an override (the user's own): on for every use but Fit ("can go on every request unless
      performing outpaint"; "Fit defaults to loras off but allows the user to toggle it on");
    * no known role, a system LoRA: off everywhere until switched on;
    * outpaint: off for every use and never switched; Fit's outpaint path applies it itself."""
    if lora.role == OUTPAINT:
        return False, OUTPAINT_WHY
    if lora.role == OTHER_ROLE:
        if lora.source != layout.OVERRIDE:
            return False, "a system LoRA of no known role"
        if use == FIT:
            return False, "Fit keeps the photo's look, so a LoRA that changes the look is off for Fit"
        return True, "the user's own (override) LoRA goes on every request but Fit"
    return False, "a LoRA of no known role"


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
        raise ImageModelRejected(toml_refusal(MANIFEST_NAME, exc)) from None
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
        raise ImageModelRejected(f"{path.name} cannot be read as JSON") from exc
    if not isinstance(data, dict):
        raise ImageModelRejected(f"{path.name} is not a JSON object")
    return data


def _strip(key: str, prefixes: tuple[str, ...]) -> str:
    for prefix in prefixes:
        if key.startswith(prefix):
            return key[len(prefix):]
    return key


# --- diffusers folders -----------------------------------------------------------------------------


def transformer_dir_shape(transformer: Path) -> tuple[int, int]:
    """(blocks, inner width) of a diffusers transformer folder, from its config."""
    config = _json(Path(transformer) / "config.json")
    try:
        blocks = int(config["num_layers"])
        width = int(config["num_attention_heads"]) * int(config["attention_head_dim"])
    except (KeyError, TypeError, ValueError):
        raise ImageModelRejected("transformer/config.json lacks num_layers / num_attention_heads / attention_head_dim") from None
    return blocks, width


def _named(value: Any) -> str:
    """A model_index.json entry as the refusal shows it (short)."""
    if isinstance(value, list) and len(value) == 2 and all(isinstance(v, str) for v in value):
        return f"{value[0]}.{value[1]}"
    return value[:80] if isinstance(value, str) else json.dumps(value)[:80]


def index_refusal(fam: Family, index: Mapping[str, Any]) -> str | None:
    """Why the app does not load a model whose ``model_index.json`` is ``index``, or None: each component of ``fam``
    must name one of the classes the app loads it with (:attr:`Family.components`), and no other entry may name a
    class (``[null, null]``, an absent optional part, names none). Nothing is imported here or before this check."""
    allowed = dict(fam.components)
    for name, classes in fam.components:
        spec = index.get(name)
        if not (isinstance(spec, list) and tuple(spec) in classes):
            want = " or ".join(f"{lib}.{cls}" for lib, cls in classes)
            said = "nothing" if spec is None else _named(spec)
            return (f"its model_index.json names {said} for the {name}; a {fam.label} model uses {want} there, and "
                    "the app loads no other code")  # fmt: skip
    for name, spec in index.items():
        if name in allowed or name.startswith("_") or not isinstance(spec, list) or spec == [None, None]:
            continue
        return (f"its model_index.json names {_named(spec)} for a part {fam.label} does not have ({name}); the app "
                f"loads only {', '.join(allowed)}")  # fmt: skip
    return None


def text_encoder_refusal(fam: Family, folder: Path) -> str | None:
    """Why the app does not load the text encoder in ``folder``, or None: its ``config.json`` must name the model type
    the app builds (:attr:`Family.text_encoder_types`) and no code of its own (``auto_map``)."""
    if not (Path(folder) / "config.json").is_file():
        return "its text_encoder folder has no config.json"
    config = _json(Path(folder) / "config.json")
    model_type = config.get("model_type")
    if model_type not in fam.text_encoder_types:
        return (f"its text_encoder/config.json names the model type {_named(model_type)}; a {fam.label} text encoder is "
                f"{' or '.join(fam.text_encoder_types)}, and the app loads no other code")  # fmt: skip
    if "auto_map" in config:
        return "its text_encoder/config.json names code of its own (auto_map), which the app never loads"
    return None


def check_code(fam: Family, index_path: Path, text_encoder: Path) -> None:
    """Refuse (:class:`ImageModelRejected`) a model whose ``model_index.json`` or text encoder names code the app does
    not load (:func:`index_refusal`, :func:`text_encoder_refusal`). The image driver calls it before it imports or
    loads anything of the model, so a folder changed after its detection is refused too."""
    words = index_refusal(fam, _json(Path(index_path))) or text_encoder_refusal(fam, Path(text_encoder))
    if words is not None:
        raise ImageModelRejected(words)


def part_path(model: ImageModel | Mapping[str, Any], name: str) -> Path:
    """Where one part (``transformer``, ``vae``, ..., ``model_index.json``) of a model is: its overlay ``parts``,
    else the folder its components come from."""
    parts = model.parts if isinstance(model, ImageModel) else model.get("parts") or ()
    for entry in parts:
        if entry[0] == name:
            return Path(entry[1])
    components = model.components if isinstance(model, ImageModel) else model["components"]
    return Path(components) / name


def diffusers_model(name: str, index: tuple[Path, str] | None, parts: Mapping[str, tuple[Path, str]],
                    manifest: Mapping[str, Any], *, hint: str = "") -> ImageModel:  # fmt: skip
    """A diffusers model from its ``model_index.json`` and its component folders, each ``(path, source)``: one
    folder's own, or the overlay of an override folder on a system folder of the same name. ``hint``
    follows a refusal for a missing part (e.g. that there was no system model to take it from)."""
    if index is None:
        raise ImageModelRejected(f"it has no model_index.json{hint}")
    index_path, index_source = index
    data = _json(index_path)
    pipeline = str(data.get("_class_name", ""))
    family = manifest.get("family") or PIPELINE_FAMILY.get(pipeline)
    if family is None:
        raise ImageModelRejected(f"its pipeline {pipeline or 'unknown'} is not one the app can run "
                                 f"(supported: {', '.join(PIPELINE_FAMILY)})")  # fmt: skip
    fam = FAMILIES[family]
    if pipeline not in fam.pipelines:
        raise ImageModelRejected(f"its pipeline {pipeline} is not a {fam.label} pipeline")
    for part in ("transformer", "vae", "text_encoder", "scheduler"):
        if not isinstance(data.get(part), list) or part not in parts:
            raise ImageModelRejected(f"the diffusers folder has no {part}{hint}")
    transformer = parts["transformer"][0]
    if not any(p.suffix == ".safetensors" for p in transformer.iterdir()):
        raise ImageModelRejected("transformer/ holds no .safetensors weights")
    if str(data["transformer"][-1]) != fam.transformer:
        raise ImageModelRejected(f"its transformer is {data['transformer'][-1]}, not {fam.transformer}")
    words = index_refusal(fam, data) or text_encoder_refusal(fam, parts["text_encoder"][0])
    if words is not None:
        raise ImageModelRejected(words)
    transformer_dir_shape(transformer)
    used = {k: v for k, v in parts.items() if isinstance(data.get(k), list)}  # the components the index names
    stray = sorted(p.name for folder, _ in used.values() for p in folder.iterdir() if is_gguf(p))
    if stray:
        raise ImageModelRejected(f"{stray[0]}: {GGUF_PLACE}, not in a part folder")
    partial = [p.name for folder, _ in used.values() for p in folder.rglob("*")
               if p.suffix in (".part", ".incomplete", ".tmp", ".partial")
               and HF_CACHE.parts[0] not in p.relative_to(folder).parts]  # fmt: skip
    if partial:
        raise ImageModelRejected(f"it holds an unfinished download ({partial[0]})")
    commit, _ = hf_record(index_path.parent, "model_index.json")
    how = (f"model_index.json _class_name {pipeline}" if "family" not in manifest
           else f"{MANIFEST_NAME} family {family} (model_index.json: {pipeline})")  # fmt: skip
    entries = (("model_index.json", str(index_path), index_source),
               *((k, str(path), source) for k, (path, source) in sorted(used.items())))  # fmt: skip
    sources = {source for *_, source in entries}
    if len(sources) > 1:
        mine = [k for k, _, source in entries if source == layout.OVERRIDE]
        how += f"; overlay: {', '.join(mine)} from the override, the rest from the system copy"
    source = layout.OVERRIDE if layout.OVERRIDE in sources else layout.SYSTEM
    size = index_path.stat().st_size + sum(_size(path) for path, _ in used.values())
    folder = str(index_path.parent)
    return ImageModel(name, family, DIFFUSERS, folder, folder, pipeline, commit, size, how, source=source, parts=entries)


def detect_diffusers(folder: Path, manifest: Mapping[str, Any], source: str = layout.OVERRIDE) -> ImageModel:
    """One complete diffusers folder (``model_index.json`` and its component folders)."""
    parts = {p.name: (p, source) for p in folder.iterdir() if p.is_dir() and p.name.lower() not in NOT_PARTS}
    return diffusers_model(folder.name, (folder / "model_index.json", source), parts, manifest)


# --- single files ----------------------------------------------------------------------------------


def _family_of_keys(keys: set[str]) -> str | None:
    for fam in FAMILIES.values():
        if any(all(k in keys for k in signature) for signature in fam.signatures):
            return fam.id
    return None


def _shape_of_file(fam: Family, shapes: Mapping[str, tuple[int, ...]]) -> tuple[int, int] | None:
    """(blocks, width) of a single transformer file from its tensor names and shapes."""
    for pattern, width_key in zip(fam.block_patterns, fam.width_keys, strict=True):
        if width_key not in shapes:
            continue
        indices = {int(m.group(1)) for k in shapes if (m := re.match(pattern, k))}
        return (max(indices) + 1 if indices else 0), int(shapes[width_key][0])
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


OUTPAINT_WHY = "applied automatically by Fit's outpaint only (green borders), never by a switch"


def card_role(folder: Path) -> str:
    """A LoRA's role from its model card's YAML front matter tags (``README.md``): outpaint, else :data:`OTHER_ROLE`
    (a camera-angle card's LoRA, the reference sheets' role until W37, is one of no known role)."""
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
        return OUTPAINT if tags & OUTPAINT_TAGS else OTHER_ROLE
    return OTHER_ROLE


def detect_single(folder: Path, file: Path, manifest: Mapping[str, Any], many: int = 1) -> ImageModel | ImageLora:
    try:
        header = read_safetensors_header(file)
    except FormatError as exc:
        raise ImageModelRejected(f"{file.name} is not a complete safetensors file: {refusal(exc)}") from None
    except OSError as exc:
        raise ImageModelRejected(f"{file.name}: {refusal(exc)}") from None
    keys = set(header.tensors)
    commit, sha = hf_record(folder, file.name)
    lora_keys = [k for k in keys if _LORA_SUFFIX.search(k)]
    kind = manifest.get("kind") or ("lora" if lora_keys and len(lora_keys) == len(keys) else "model")
    if kind == "lora":
        if not lora_keys:
            raise ImageModelRejected(f"{MANIFEST_NAME} says lora, but {file.name} has no LoRA tensors")
        modules = {_strip(k, LORA_PREFIXES) for k in lora_keys}
        family = manifest.get("family") or lora_family_of_modules(modules)
        if family is None:
            if lora_family(lora_keys) == LTX_FAMILY:
                raise ImageModelRejected(f"{file.name} is an LTX-2.5 LoRA, not an image-edit one: it belongs in "
                                         f"{LTX_LORA_PLACE}")  # fmt: skip
            raise ImageModelRejected(f"{file.name} is a LoRA for no family the app runs")
        peft = all(".lora_A" in k or ".lora_B" in k for k in lora_keys)
        named = all(re.match(r"^[a-z_]+\.\d+\.", _strip(k, LORA_PREFIXES)) for k in lora_keys)  # module paths, not kohya
        if not peft and not (named and all(".lora_down" in k or ".lora_up" in k or k.endswith(".alpha") for k in lora_keys)):
            raise ImageModelRejected(f"{file.name} is a {FAMILIES[family].label} LoRA in a format the app does not fuse "
                                     "(supported: diffusers/PEFT lora_A / lora_B, or lora_down / lora_up / alpha on the "
                                     "transformer's own module names)")  # fmt: skip
        rank, alpha = _lora_info(lora_keys, header.tensors, header.metadata)
        role = manifest.get("role") or card_role(folder)
        if role == OTHER_ROLE and "role" not in manifest and OUTPAINT_NAME.search(file.stem):
            role = OUTPAINT  # no card (the system download has none), the file name says outpaint
        how = f"LoRA tensors (rank {rank}) targeting {FAMILIES[family].label} modules; role {role}"
        strength = float(manifest["strength"]) if "strength" in manifest else None
        lora_id = folder.name if many == 1 else f"{folder.name}/{file.stem}"
        return ImageLora(lora_id, family, role, str(file), sha, commit, header.file_bytes, rank, alpha, strength, how)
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
    shape = _shape_of_file(fam, {k: tuple(v.shape) for k, v in stripped.items()})
    if shape is None:
        raise ImageModelRejected(f"{file.name} has no {fam.label} block structure the app can read")
    how = f"header keys match the {fam.label} transformer ({shape[0]} blocks, width {shape[1]})"
    return ImageModel(folder.name, family, SINGLE_FILE, str(file), "", "", commit, header.file_bytes, how,
                      pairs=manifest.get("components"))  # fmt: skip


def is_gguf(path: Path) -> bool:
    """Whether a file in an image folder is offered as a GGUF (its name; its header then decides what it is)."""
    return path.suffix.lower() == GGUF_SUFFIX


def gguf_plan(file: Path, model_names: Iterable[str] = ()) -> tuple[Any, dict[str, gguf_transformer.Target]]:
    """The GGUF transformer ``file``'s header and its plan onto a model of ``model_names``
    (:func:`.gguf_transformer.plan`); a file the app cannot read is :class:`ImageModelRejected` with the reason."""
    try:
        header = read_gguf_header(file)
    except FormatError as exc:
        raise ImageModelRejected(f"{file.name} is not a complete GGUF file: {refusal(exc)}") from None
    except OSError as exc:
        raise ImageModelRejected(f"{file.name}: {refusal(exc)}") from None
    try:
        return header, gguf_transformer.plan(header, set(model_names))
    except UnsupportedFormat as exc:
        raise ImageModelRejected(f"{file.name} cannot be read as a transformer: {refusal(exc)}") from None


def detect_gguf(folder: Path, file: Path, manifest: Mapping[str, Any]) -> ImageModel:
    """A GGUF transformer alone in its model folder (ADR 0035): an image model's single file, by its header's tensor
    infos only (never its key/value metadata). Its tensors as diffusers converts them must be a family's transformer;
    whether they are exactly the one it pairs with is :func:`_pair`'s check."""
    if manifest.get("kind") == "lora":
        raise ImageModelRejected(f"{MANIFEST_NAME} says lora, but {file.name} is a GGUF: a GGUF is read as an image "
                                 "model's transformer only")  # fmt: skip
    header, targets = gguf_plan(file)
    family = manifest.get("family") or _family_of_keys({t.name for t in header.tensors})
    if family is None:
        raise ImageModelRejected(f"{file.name} is not a transformer of a family the app runs "
                                 f"({', '.join(f.label for f in FAMILIES.values())})")  # fmt: skip
    fam = FAMILIES[family]
    shape = _shape_of_file(fam, gguf_transformer.structure(targets))
    if shape is None:
        raise ImageModelRejected(f"{file.name} has no {fam.label} block structure the app can read")
    commit, _ = hf_record(folder, file.name)
    how = (f"{plain_words(gguf_descriptor(header))}: the tensors of a {fam.label} transformer ({shape[0]} blocks, "
           f"width {shape[1]})")  # fmt: skip
    return ImageModel(folder.name, family, SINGLE_FILE, str(file), "", "", commit, header.file_bytes, how,
                      pairs=manifest.get("components"))  # fmt: skip


def transformer_structure(transformer: Path) -> dict[str, tuple[int, ...]]:
    """Name -> shape of every tensor of a diffusers transformer folder's ``.safetensors`` files (headers only)."""
    shapes: dict[str, tuple[int, ...]] = {}
    for path in sorted(Path(transformer).glob("*.safetensors")):
        shapes.update({n: tuple(t.shape) for n, t in read_safetensors_header(path).tensors.items()})
    return shapes


def lora_family(keys: Iterable[str]) -> str | None:
    """The model family a LoRA's tensor names target: an image family (:data:`FAMILIES` markers),
    ``ltx`` (LTX-2.5's attention module names), or None."""
    lora_keys = [k for k in keys if _LORA_SUFFIX.search(k)]
    modules = {_strip(k, LORA_PREFIXES) for k in lora_keys}
    family = lora_family_of_modules(modules)
    if family is not None:
        return family
    if any(marker in m for m in modules for marker in LTX_LORA_MARKERS):
        return LTX_FAMILY
    return None


def foreign_to_ltx(header: Any) -> str | None:
    """Why a LoRA in an LTX LoRA folder is not used when it is an image-edit model's LoRA (its base
    folder names another model), else None."""
    family = lora_family(header.tensors)
    if family is None or family == LTX_FAMILY:
        return None
    base = layout.base_for_family(family)
    where = f"image\\{base}\\lora\\ (of overrides\\ or downloaded\\)" if base else "an image-edit model's lora\\ folder"
    return f"is a {FAMILIES[family].label} LoRA, not an LTX-2.5 one: it belongs in {where}"


def _pair(model: ImageModel, folders: Mapping[str, ImageModel], own: ImageModel | None = None) -> ImageModel:
    """A single transformer file with the diffusers model of its family it takes its other parts from: the folder its
    manifest names, else the model of its own name below it (``own``: a single file in ``overrides\\image\\<model>\\``
    replaces the transformer of the system's ``<model>``), else the first of its family whose transformer has its size.
    A GGUF (ADR 0035) pairs only where its tensors, as diffusers converts them, are exactly that transformer's names and
    shapes; it is refused with the difference otherwise."""
    fam = FAMILIES[model.family]
    path = Path(model.path)
    header = None
    if is_gguf(path):
        header, targets = gguf_plan(path)
        shape = _shape_of_file(fam, gguf_transformer.structure(targets))
    else:
        stripped = {_strip(k, MODEL_PREFIXES): v for k, v in read_safetensors_header(path).tensors.items()}
        shape = _shape_of_file(fam, {k: tuple(v.shape) for k, v in stripped.items()})
    if shape is None:
        raise ImageModelRejected(f"{path.name} has no {fam.label} block structure the app can read")
    if model.pairs and (model.pairs not in folders or folders[model.pairs].family != model.family):
        raise ImageModelRejected(f"{MANIFEST_NAME} components {model.pairs!r} is not a {fam.label} diffusers folder here")
    if model.pairs:
        candidates = [folders[model.pairs]]
    elif own is not None and own.family == model.family:
        candidates = [own]
    else:
        candidates = [m for m in folders.values() if m.family == model.family]
    mismatch: tuple[str, str] | None = None
    for folder in candidates:
        transformer = part_path(folder, "transformer")
        if transformer_dir_shape(transformer) != shape:
            continue
        if header is None:
            return replace(model, components=folder.components, pipeline=folder.pipeline, pairs=folder.id,
                           parts=folder.parts, evidence=f"{model.evidence}; encoders, VAE and scheduler from {folder.id}")  # fmt: skip
        want = transformer_structure(transformer)
        diff = gguf_transformer.structure_diff(want, gguf_transformer.structure(gguf_plan(path, want)[1]))
        if diff:
            mismatch = mismatch or (folder.id, diff)
            continue
        return replace(model, components=folder.components, pipeline=folder.pipeline, pairs=folder.id,
                       parts=folder.parts, evidence=f"{model.evidence}; its configuration, text encoder, VAE, tokenizer "
                                                    f"and scheduler from {folder.id}")  # fmt: skip
    if mismatch is not None:
        raise ImageModelRejected(f"{path.name} does not map onto the {fam.label} transformer of {mismatch[0]} exactly: "
                                 f"{mismatch[1]}")  # fmt: skip
    if not candidates:
        raise ImageModelRejected(f"a single {fam.label} transformer file needs a {fam.label} diffusers folder in the image "
                                 "slot for its text encoder and VAE")  # fmt: skip
    raise ImageModelRejected(f"no {fam.label} diffusers folder here has a transformer of its size "
                             f"({shape[0]} blocks, width {shape[1]})")  # fmt: skip
# --- the trees -----------------------------------------------------------------------


@dataclass
class _Entry:
    """One model folder of one image folder, read but not yet merged with the same name elsewhere."""

    name: str
    folder: Path
    source: str  # layout.OVERRIDE | layout.SYSTEM
    where: str
    move_to: str | None  # an old layout: where the folder belongs
    manifest: dict[str, Any]
    index: Path | None = None
    parts: dict[str, Path] = field(default_factory=dict)
    single: ImageModel | None = None

    @property
    def has_model(self) -> bool:
        return self.single is not None or self.index is not None or bool(self.parts)


@dataclass
class _Layer:
    """One image folder read: its model folders by name (lower case), its LoRAs, what it refused."""

    source: str
    entries: dict[str, _Entry] = field(default_factory=dict)
    loras: list[ImageLora] = field(default_factory=list)  # in its models' lora\ folders
    loose: list[ImageLora] = field(default_factory=list)  # LoRA folders directly in the image folder (old layout)
    rejected: list[Rejected] = field(default_factory=list)


def _lora_folder(folder: Path, manifest: Mapping[str, Any]) -> list[ImageLora]:
    """Every LoRA file of one LoRA folder (a README and the manifest aside)."""
    files = [p for p in _entries(folder) if p.is_file()]
    weights = [p for p in files if p.suffix.lower() == ".safetensors"]
    gguf = next((p for p in files if is_gguf(p)), None)
    if gguf is not None:
        raise ImageModelRejected(f"{gguf.name}: {GGUF_PLACE}, never as a LoRA")
    if not weights or len(weights) != len(files):
        raise ImageModelRejected("a LoRA folder holds one or more .safetensors LoRA files (a README and the manifest aside)")
    found_all = [detect_single(folder, w, manifest, len(weights)) for w in weights]
    for found in found_all:
        if isinstance(found, ImageModel):
            raise ImageModelRejected(f"{Path(found.path).name} is an image model, not a LoRA: it belongs in its own "
                                     "folder of image\\")  # fmt: skip
    return found_all  # type: ignore[return-value]


def _model_loras(lora_dir: Path, model: str, source: str, show: Any) -> tuple[list[ImageLora], list[Rejected]]:
    """The LoRAs of one model folder's ``lora\\<name>\\`` folders."""
    loras: list[ImageLora] = []
    rejected: list[Rejected] = []
    for entry in sorted(lora_dir.iterdir(), key=lambda p: p.name.lower()):
        if not entry.is_dir():
            rejected.append(Rejected(entry.name, "put each LoRA in its own folder: lora\\<name>\\", show(entry)))
            continue
        try:
            found = _lora_folder(entry, read_manifest(entry))
        except (ImageModelRejected, OSError) as exc:
            rejected.append(Rejected(entry.name, refusal(exc), show(entry)))
            continue
        loras += [replace(x, model=model, source=source, where=show(entry)) for x in found]
    return loras, rejected


def _seen(entry: Path, trained: bool) -> list[Path]:
    """What the scan sees of the model folder ``entry``: its entries, without ``trained\\`` (the actors' picture LoRAs,
    W87) when ``trained`` (in ``overrides\\image\\``). Decided by name: nothing in ``trained\\`` is listed, stat-ed or
    opened here (it is read only by the actors' LoRA selection)."""
    return [p for p in entry.iterdir() if not (trained and p.name.lower() == layout.TRAINED)]


def _only_trained(entry: Path) -> bool:
    """Whether the model folder ``entry`` of ``overrides\\image\\`` holds ``trained\\`` and nothing else: the folder the
    app made for the actors' picture LoRAs, which the scan treats as absent (it is no model folder of the user's)."""
    names = [p.name.lower() for p in entry.iterdir()]
    return names == [layout.TRAINED]


def _read_entry(entry: Path, source: str, show: Any,
                trained: bool = False) -> tuple[_Entry, list[ImageLora], list[ImageLora], list[Rejected]]:  # fmt: skip
    """One folder of an image folder: (the model folder, its LoRAs, the LoRAs it is itself (an old layout), refused).
    ``trained``: the folder is in ``overrides\\image\\``, whose ``trained\\`` the scan never reads (:func:`_seen`)."""
    manifest = read_manifest(entry)
    seen = _seen(entry, trained)
    subdirs = [p for p in seen if p.is_dir() and p.name.lower() != HF_CACHE.parts[0]]
    lora_dir = next((p for p in subdirs if p.name.lower() == layout.LORA), None)
    parts = {p.name: p for p in subdirs if p is not lora_dir}
    index = entry / "model_index.json" if (entry / "model_index.json").is_file() else None
    found = _Entry(entry.name, entry, source, show(entry), None, manifest, index, parts)
    loose: list[ImageLora] = []
    if index is None and not parts:
        files = sorted((p for p in seen if p.name.lower() not in IGNORED_NAMES and p.is_file()), key=lambda p: p.name.lower())
        weights = [p for p in files if p.suffix.lower() == ".safetensors"]
        ggufs = [p for p in files if is_gguf(p)]
        if ggufs:  # ADR 0035: a GGUF transformer, alone in its folder (a README, the manifest and lora aside)
            if len(files) != 1:
                others = [p.name for p in files if p != ggufs[0]]
                raise ImageModelRejected(f"{ggufs[0].name}: {GGUF_PLACE}, alone there (beside it: {others[0]})")
            found.single = detect_gguf(entry, ggufs[0], manifest)
        elif weights:
            if len(weights) != len(files):
                raise ImageModelRejected("a model folder holds a diffusers layout (model_index.json), one .safetensors "
                                         "file, or several LoRA files (a README and the manifest aside)")  # fmt: skip
            found_all = [detect_single(entry, w, manifest, len(weights)) for w in weights]
            if all(isinstance(f, ImageLora) for f in found_all):
                loose = found_all  # type: ignore[assignment]
            elif len(found_all) > 1:
                raise ImageModelRejected("a folder of several .safetensors files must hold LoRAs only (a model "
                                         "file needs a folder of its own)")  # fmt: skip
            else:
                found.single = found_all[0]  # type: ignore[assignment]
        elif lora_dir is None:
            raise ImageModelRejected("the folder is empty: a model folder holds a diffusers layout (model_index.json and "
                                     "its component folders) or one transformer file (.safetensors or .gguf), and optionally "
                                     "its LoRAs in lora\\<name>\\")  # fmt: skip
    loras, rejected = _model_loras(lora_dir, entry.name, source, show) if lora_dir is not None else ([], [])
    return found, loras, loose, rejected


def _read_layer(root: Path, source: str, models_root: Path | None, *, legacy: bool = False,
                trained: bool = False) -> _Layer:  # fmt: skip
    """Every folder of one image folder (``<tree>\\image\\`` or the old top-level ``image\\``). ``trained``: the folder
    is ``overrides\\image\\``, where each model folder's ``trained\\`` is never read and a model folder holding only it
    is not seen (W87)."""
    layer = _Layer(source)
    show = (lambda p: layout.shown(p, models_root)) if models_root is not None else (lambda p: "")  # noqa: E731
    if not root.is_dir():
        return layer
    for entry in sorted(root.iterdir(), key=lambda p: p.name.lower()):
        if not entry.is_dir():
            layer.rejected.append(Rejected(entry.name, "put each model in its own folder: image\\<name>\\", show(entry)))
            continue
        try:
            if trained and _only_trained(entry):
                continue
            found, loras, loose, rejected = _read_entry(entry, source, show, trained)
        except (ImageModelRejected, OSError) as exc:
            layer.rejected.append(Rejected(entry.name, refusal(exc), show(entry)))
            continue
        layer.rejected += rejected
        if legacy and models_root is not None:
            found.move_to = layout.image_destination(models_root, entry.name)
        for x in loose:  # a LoRA folder directly in image\: it belongs in its model's lora\ folder
            base = layout.base_for_family(x.family) or x.family
            move_to = None
            if models_root is not None:
                move_to = layout.image_lora_destination(models_root, base, entry.name,
                                                        layout.OVERRIDE if legacy else source)  # fmt: skip
            layer.loose.append(replace(x, model=base, source=source, where=show(entry), move_to=move_to))
        if found.has_model or loras or not loose:
            layer.entries.setdefault(entry.name.lower(), found)
            layer.loras += [replace(x, move_to=None) for x in loras]
    return layer


def _based_loras(root: Path, models_root: Path, *, ltx_slot: bool) -> tuple[list[ImageLora], list[Rejected]]:
    """The U5 layout ``lora\\<base>\\<name>\\`` (``root``: the top-level ``lora\\``, or ``overrides\\lora\\`` when
    ``ltx_slot``, whose other folders are the LTX LoRAs'): read, each flagged "move to" its model's ``lora\\``."""
    if not root.is_dir():
        return [], []
    loras: list[ImageLora] = []
    rejected: list[Rejected] = []
    known = ", ".join(layout.BASES)
    for base_dir in sorted(root.iterdir(), key=lambda p: p.name.lower()):
        where = layout.shown(base_dir, models_root)
        base = layout.BASES.get(base_dir.name)
        if ltx_slot and (base is None or base.family == LTX_FAMILY):
            continue  # the LTX LoRA slot's own entries (models/overrides.py)
        if not base_dir.is_dir():
            rejected.append(Rejected(base_dir.name, f"a file outside a base folder; an image LoRA goes in "
                                                    f"{IMAGE_LORA_PLACE}, an LTX-2.5 one in {LTX_LORA_PLACE}",
                                     where))  # fmt: skip
            continue
        if base is None:
            rejected.append(Rejected(base_dir.name, f"unknown base folder {base_dir.name!r}; the bases are {known}", where))
            continue
        if base.family == LTX_FAMILY:
            continue
        for entry in sorted(base_dir.iterdir(), key=lambda p: p.name.lower()):
            spot = layout.shown(entry, models_root)
            if not entry.is_dir():
                rejected.append(Rejected(entry.name, f"put each LoRA in its own folder: lora\\<name>\\ of its model",
                                         spot))  # fmt: skip
                continue
            try:
                found = _lora_folder(entry, read_manifest(entry))
            except (ImageModelRejected, OSError) as exc:
                rejected.append(Rejected(entry.name, refusal(exc), spot))
                continue
            move_to = layout.image_lora_destination(models_root, base.id, entry.name)
            loras += [replace(x, model=base.id, source=layout.OVERRIDE, where=spot, move_to=move_to) for x in found]
    return loras, rejected


def _lora_key(x: ImageLora) -> tuple[str, str]:
    """A LoRA's place in its model: (model, LoRA folder name), case-insensitive (an old layout's name as it belongs)."""
    folder = x.id.split("/", 1)[0]
    return x.model.lower(), layout.lora_name(folder, x.model).lower()


def _merge_model(name: str, stack: list[_Entry]) -> ImageModel | None:
    """The model of one name from its folders, top first (the override, an old override place, the system copy):
    the first folder with a model file decides a single-file model; a diffusers model takes each part, and
    ``model_index.json``, from the first folder that has it. None when no folder holds any model part."""
    content = [e for e in stack if e.has_model]
    if not content:
        return None
    top = content[0]
    if top.single is not None:
        return replace(top.single, source=top.source, where=top.where, move_to=top.move_to)
    manifest: dict[str, Any] = {}
    for e in reversed(content):
        manifest.update(e.manifest)
    diffusers = [e for e in content if e.single is None]
    index = next(((e.index, e.source) for e in diffusers if e.index is not None), None)
    parts: dict[str, tuple[Path, str]] = {}
    for e in diffusers:
        for part, path in e.parts.items():
            parts.setdefault(part, (path, e.source))
    system = any(e.source == layout.SYSTEM for e in stack)
    hint = "" if system or len(diffusers) > 1 else f" (and no system model named {name} to take the missing parts from)"
    try:
        model = diffusers_model(top.name, index, parts, manifest, hint=hint)
    except ImageModelRejected as exc:
        words = words_or_raise(exc)
        raise ImageModelRejected(f"incomplete: {words}" if hint else words) from None
    move_to = next((e.move_to for e in diffusers if e.move_to), None)
    return replace(model, where=top.where, move_to=move_to)


def _below(name: str, stack: list[_Entry]) -> ImageModel | None:
    """The diffusers model of ``name`` that the folders under a single file's folder make (the system copy a single file
    in ``overrides\\image\\<model>\\`` pairs with), or None: there is none, or it is not usable."""
    rest = [e for e in stack[1:] if e.single is None]
    try:
        model = _merge_model(name, rest) if rest else None
    except (ImageModelRejected, OSError):
        return None
    return model if model is not None and model.layout == DIFFUSERS else None


def _assemble(layers: list[_Layer], based: list[ImageLora], root: str, models_root: Path | None,
              extra_rejected: list[Rejected], note: str | None = None) -> ImageModels:  # fmt: skip
    """The models and LoRAs of the image folders ``layers`` (top first): one model per name, its
    parts overlaid; the LoRAs of a model and LoRA name from the top folder that has them."""
    rejected = [r for layer in layers for r in layer.rejected] + list(extra_rejected)
    names: list[str] = []
    for layer in layers:
        names += [n for n in layer.entries if n not in names]
    folders: dict[str, ImageModel] = {}
    singles: list[tuple[ImageModel, ImageModel | None]] = []  # each with the diffusers model of its name below it
    for name in names:
        stack = [layer.entries[name] for layer in layers if name in layer.entries]
        try:
            model = _merge_model(name, stack)
        except (ImageModelRejected, OSError) as exc:
            rejected.append(Rejected(stack[0].name, refusal(exc), stack[0].where))
            continue
        if model is None:
            if not any(x.model.lower() == name for layer in layers for x in layer.loras):
                continue
            rejected.append(Rejected(stack[0].name, f"holds LoRAs but no model, and no model named {stack[0].name} is "
                                                    "installed (an override folder adds to the system model of its name)",
                                     stack[0].where))  # fmt: skip
            continue
        if model.layout == SINGLE_FILE:
            singles.append((model, _below(name, stack)))
        else:
            folders[model.id] = model
    paired: list[ImageModel] = []
    for model, own in singles:
        try:
            paired.append(_pair(model, folders, own))
        except (ImageModelRejected, FormatError, OSError) as exc:
            rejected.append(Rejected(model.id, refusal(exc), model.where))
    models = sorted([*folders.values(), *paired], key=lambda m: (m.source != layout.OVERRIDE, m.id.lower(), m.id))
    # The LoRAs, top first: the override models' own, then the old override places, then the system's.
    groups: list[list[ImageLora]] = []
    for layer in layers:
        if layer.source == layout.OVERRIDE:
            groups.append(layer.loras)
    groups.append([*based, *(x for layer in layers if layer.source == layout.OVERRIDE for x in layer.loose)])
    for layer in layers:
        if layer.source == layout.SYSTEM:
            groups.append([*layer.loras, *layer.loose])
    owner: dict[tuple[str, str], tuple[int, ImageLora]] = {}
    loras: list[ImageLora] = []
    for g, group in enumerate(groups):
        for x in group:
            key = _lora_key(x)
            held = owner.get(key)
            if held is not None and held[0] != g:
                winner = held[1]
                why = (f"replaced by the override {winner.where}" if x.source == layout.SYSTEM
                       and winner.source == layout.OVERRIDE else f"{winner.where} has a LoRA of that name too; that one "
                       "is used")  # fmt: skip
                rejected.append(Rejected(x.id, why, x.where, REPLACED))
                continue
            owner.setdefault(key, (g, x))
            loras.append(x)
    if note is None and not models:
        note = "no usable image model is installed"
    return ImageModels(root, tuple(models), tuple(loras), tuple(rejected), note)


def scan(root: Path, *, models_root: Path | None = None, legacy: bool = False) -> ImageModels:
    """Detect everything in one image folder ``root`` (its models, their ``lora\\`` folders, and LoRA folders put
    directly in it, an old layout). With ``models_root`` each entry records where it is (``where``) and, where it
    does not belong, where to move it (``move_to``); with ``legacy`` (the old top-level ``image\\``) a model belongs in
    ``overrides\\image\\<id>\\``."""
    root = Path(root)
    if not root.is_dir():
        return ImageModels(str(root), note="no image model is installed")
    layer = _read_layer(root, layout.OVERRIDE, models_root, legacy=legacy)
    return _assemble([layer], [], str(root), models_root, [])


def _holds_overrides(root: Path, *, trained: bool = False) -> bool:
    """Whether the image folder ``root`` holds anything of the user's (``trained``: a model folder of
    ``overrides\\image\\`` holding only the actors' picture LoRAs is not the user's; its ``trained\\`` is not read)."""
    if not root.is_dir():
        return False
    return any(not (trained and p.is_dir() and _only_trained(p)) for p in root.iterdir())


def scan_installed(models_root: Path, overrides: Path | None = None, *, disabled: Iterable[str] = ()) -> ImageModels:
    """Every image-edit model and image LoRA installed: ``overrides\\image\\`` overlaid on
    ``downloaded\\image\\`` (:mod:`i_am_the_director_now.models.layout`), and the old places, read as override folders
    and flagged "move to": the top-level ``image\\`` (U5) and the U5 LoRA folders ``lora\\<base>\\<name>\\`` and
    ``overrides\\lora\\<base>\\<name>\\``. ``disabled`` (``IATDN_DISABLE_OVERRIDES``): with ``image`` in it, nothing
    under the overrides folder nor in the old places is read. ``overrides\\image\\<model>\\trained\\`` (the actors'
    picture LoRAs, W87) is never read here, whatever ``disabled`` holds."""
    models_root = Path(models_root)
    overrides = Path(overrides) if overrides is not None else layout.overrides_root(models_root)
    use_overlay = IMAGE_SLOT not in set(disabled)
    layers: list[_Layer] = []
    based: list[ImageLora] = []
    rejected: list[Rejected] = []
    note = None
    overlay_roots = (layout.image_root(overrides), layout.legacy_image_root(models_root))
    if use_overlay:
        layers.append(_read_layer(overlay_roots[0], layout.OVERRIDE, models_root, trained=True))
        layers.append(_read_layer(overlay_roots[1], layout.OVERRIDE, models_root, legacy=True))
        for root, ltx_slot in ((layout.lora_root(models_root), False), (overrides / layout.LORA, True)):
            found, refused = _based_loras(root, models_root, ltx_slot=ltx_slot)
            based += found
            rejected += refused
    elif _holds_overrides(overlay_roots[0], trained=True) or _holds_overrides(overlay_roots[1]):
        note = "the image overrides are ignored (IATDN_DISABLE_OVERRIDES)"
    layers.append(_read_layer(layout.image_root(layout.system_root(models_root)), layout.SYSTEM, models_root))
    return _assemble(layers, based, layout.shown(layout.image_root(overrides), models_root), models_root, rejected, note)


def installed(settings: Any) -> ImageModels:
    """:func:`scan_installed` for the app's settings (``.local\\models``; ``IATDN_DISABLE_OVERRIDES`` read here)."""
    from i_am_the_director_now.models.overrides import disabled_slots

    return scan_installed(layout.models_root(settings), Path(settings.models_overrides_dir), disabled=disabled_slots())


def summary(found: ImageModels) -> str:
    """One plain line for the doctor and the Cast screen."""
    parts = [f"{m.id} ({FAMILIES[m.family].label}, {m.layout}, {m.source}{', rev ' + m.revision[:8] if m.revision else ''})"
             for m in found.models]  # fmt: skip
    parts += [f"LoRA {x.id} of {x.model} ({FAMILIES[x.family].label}, {x.role}, "
              f"{x.source})" for x in found.loras]  # fmt: skip
    text = "; ".join(parts) if parts else (found.note or "nothing installed")
    refused = [r for r in found.rejected if r.state != REPLACED]
    if refused:
        text += "; not usable: " + "; ".join(f"{r.id}: {r.reason}" for r in refused[:3])
    return text
