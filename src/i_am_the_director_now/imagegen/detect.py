"""The image-edit models the user installed for reference sheets (stdlib only, header reads only).

The layout (``models/layout.py``): an image-edit model lives in ``<tree>\\image\\<model>\\`` and its LoRAs inside it,
in ``<tree>\\image\\<model>\\lora\\<name>\\`` (the model folder names the model the LoRA is for; a LoRA whose detected
family is another one is not used, with the reason shown). The tree is ``downloaded\\`` for what the app (or its
maintainers, recorded in ``models.lock.json``) fetched and ``overrides\\`` for what the Owner loads by hand.
``overrides\\image\\<model>\\`` overlays ``downloaded\\image\\<model>\\`` part by part (:func:`scan_installed`): each
component folder, ``model_index.json`` and each ``lora\\<name>\\`` the override has replaces the system one, the rest
is the system copy's; an override folder of a model the system does not have must be complete. The app detects what
each is; nothing is ever written into those folders. The old places (U5's top-level ``image\\`` and
``lora\\<base>\\<name>\\``, ``overrides\\lora\\<base>\\<name>\\``, a LoRA folder directly in ``image\\``) are read as
override folders and flagged "move to <new path>".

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
    :data:`FAST_NAME`: the name contains Lightning, Turbo, Hyper or LCM **and** ``<N>steps`` /
    ``<N>-step`` gives N; or an **outpaint** LoRA, by its card's tags (``outpainting``) or, without a
    card, its file name (:data:`OUTPAINT_NAME`), applied only by Fit's outpaint path, never by a switch. Any other
    LoRA is reported and used only where it is switched on. A LoRA folder may hold several LoRA files (each is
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
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

from i_am_the_director_now.models.formats import FormatError, read_safetensors_header
from i_am_the_director_now.models import layout
from i_am_the_director_now.models.manifest import FLUX2_KLEIN, QWEN_IMAGE_EDIT

LTX_FAMILY = layout.LTX_FAMILY
# Where the Owner puts a LoRA or image model by hand, as the messages name it (from the layout, never
# the old places), and how a missing system image model is fetched (a system download, never placed by hand).
LTX_LORA_PLACE = layout.place(layout.OVERRIDE, layout.VIDEO, layout.LTX_BASE, layout.LORA)
IMAGE_LORA_PLACE = layout.place(layout.OVERRIDE, layout.IMAGE, "<model>", layout.LORA, "<name>")
OWN_IMAGE_MODEL_PLACE = layout.place(layout.OVERRIDE, layout.IMAGE, "<name>")
KLEIN_LABEL = layout.BASES[FLUX2_KLEIN.name].label
QWEN_EDIT_LABEL = layout.BASES[QWEN_IMAGE_EDIT.name].label
# W16: the app downloads a missing system model, after asking, when an operation needs it (no terminal command).
KLEIN_DOWNLOAD = f"the app downloads {KLEIN_LABEL}, after asking, when something needs it"
IMAGE_MODEL_DOWNLOADS = (
    f"the app downloads {KLEIN_LABEL}, after asking, when something needs an image model (it goes into "
    f"{layout.place(layout.SYSTEM, layout.IMAGE, '<model>')}); your own image-edit model (a diffusers folder) goes in "
    f"{OWN_IMAGE_MODEL_PLACE}"
)

IMAGE_SLOT = "image"
MANIFEST_NAME = "image-model.toml"
MANIFEST_KEYS = frozenset({"family", "kind", "role", "components", "strength", "steps"})
HF_CACHE = Path(".cache") / "huggingface" / "download"
NOT_PARTS = frozenset({".cache", layout.LORA})  # a model folder's subfolders that are no pipeline component (L6)
REPLACED = "replaced"  # a Rejected's state: another folder's entry of the same name is used
IGNORED_NAMES = frozenset({".cache", ".gitattributes", "readme.md", "license.md", "license", "license.txt", MANIFEST_NAME})
MODEL_PREFIXES = ("model.diffusion_model.", "diffusion_model.")
LORA_PREFIXES = ("transformer.", "diffusion_model.", "base_model.model.")
DIFFUSERS, SINGLE_FILE = "diffusers", "single-file"
CAMERA_ANGLES, FAST_SAMPLING, OTHER_ROLE = "camera-angles", "fast-sampling", "other"
# A green-border outpainting LoRA (fal's flux-2-klein-4B-outpaint-lora): applied by Fit's outpaint path
# only, automatically, never by a switch (:func:`default_use`, :meth:`ImageModels.use_on`). Its role from its model
# card's tags (``outpainting``) or, without a card, its file name (:data:`OUTPAINT_NAME`: the system download keeps
# the repository's file name, ``flux-outpaint-lora.safetensors``, and no README).
OUTPAINT = "outpaint"
OUTPAINT_NAME = re.compile(r"(?i)outpaint")
OUTPAINT_TAGS = frozenset({"outpainting", "outpaint"})
# The file-name rule for a step-distilled LoRA without step metadata (predeclared in
# dev/cast_l2/PREDECLARED.md): a distillation word, and the step count before "step(s)".
FAST_NAME = re.compile(r"(?i)(lightning|turbo|hyper|lcm)")
FAST_STEPS = re.compile(r"(?i)(\d+)[-_ ]?steps?\b")
STEP_METADATA = ("steps", "num_inference_steps", "distill_steps")
FLOAT_DTYPES = frozenset({"BF16", "F16", "F32"})
IMAGE_MODEL_PICK = "image-model"  # the picker keys (models/picks.py)
LTX_LORA_MARKERS = (".attn1.", ".attn2.", "audio_attn", "audio_ff", "video_to_audio", "audio_to_video")


def lora_pick_key(family: str, role: str) -> str:
    return f"image-lora:{family}:{role}"


# The Owner's decisions of 2026-11-25: "pick use cases for lora in the settings, so we can toggle them on
# or off as needed"; his LoRA of no known role "can go on every request unless performing outpaint"; "Maybe Fit
# defaults to loras off but allows the user to toggle it on". An image LoRA is switched per use (USES), each switch a
# preference ``lora-use:<model>:<name>:<use>`` (:func:`use_key`); with none stored, the LoRA's old single switch
# ``lora-on:<model>:<name>`` (U5/L6) stands for every use but Fit (NOT_CARRIED, Fit starts with its
# default, look-changing LoRAs off, as the Owner decided), and with neither the default of its role and source
# (:func:`default_use`).
SHEETS, GENERATE, FIT, STILLS = "sheets", "generate", "fit", "stills"  # GENERATE / FIT: start_jobs' modes
USES = (SHEETS, GENERATE, FIT, STILLS)
USE_LABELS = {SHEETS: "Reference sheets", GENERATE: "Generate", FIT: "Fit", STILLS: "Hold stills"}
# The families whose job serves a use: the sheets and Fit take either (recipe.PREFERRED_FAMILIES /
# start_jobs.FIT_FAMILIES), Generate only a family that makes a picture from words (start_jobs.T2I_FAMILIES), the
# end-frame hold's stills only FLUX.2 [klein] (imagegen/still.py: Qwen does not fit beside the LTX worker).
USE_FAMILIES = {SHEETS: ("qwen-image-edit", "flux2-klein"), GENERATE: ("flux2-klein",),
                FIT: ("qwen-image-edit", "flux2-klein"), STILLS: ("flux2-klein",)}  # fmt: skip
# The uses the old single switch is NOT carried to (read or written): Fit keeps its
# default (:func:`default_use`) until a ``lora-use:...:fit`` switch is set.
NOT_CARRIED = frozenset({FIT})
NOT_SERVED = {GENERATE: "Generate makes the picture from words with FLUX.2 [klein] only (Qwen-Image-Edit only edits)",
              STILLS: "the end-frame hold's stills are made by FLUX.2 [klein] only"}  # fmt: skip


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
            ("single_transformer_blocks", "to_qkv_mlp_proj", "double_stream_modulation", "single_blocks", "linear1",
             "double_blocks"),
            "0.37.0",
        ),
    )
}  # fmt: skip
PIPELINE_FAMILY = {p: f.id for f in FAMILIES.values() for p in f.pipelines}
# The order a LoRA's family is read in. FLUX.2 [klein] first: its original naming (ai-toolkit, BFL:
# ``double_blocks.N.img_mlp.0``, ``txt_mlp``) contains Qwen-Image-Edit's ``img_mlp`` / ``txt_mlp`` markers, while none
# of klein's markers occurs in Qwen's module names (``transformer_blocks.N.img_mod.1``, ``img_mlp.net.2``, ``attn.to_q``).
LORA_FAMILY_ORDER = ("flux2-klein", "qwen-image-edit")


def lora_family_of_modules(modules: Iterable[str]) -> str | None:
    """The image family a LoRA's module names target (:data:`LORA_FAMILY_ORDER`), or None."""
    modules = list(modules)
    for family in (*LORA_FAMILY_ORDER, *(f for f in FAMILIES if f not in LORA_FAMILY_ORDER)):
        if any(marker in m for m in modules for marker in FAMILIES[family].lora_markers):
            return family
    return None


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
    """What a sheet uses: the model, its camera-angle LoRA and its fast-sampling LoRA (each optional)."""

    model: ImageModel
    angle: ImageLora | None = None
    fast: ImageLora | None = None
    notes: tuple[str, ...] = ()  # what the Owner's picks changed (a pick gone: the first found)
    extra: tuple[ImageLora, ...] = ()  # LoRAs of no known role that are on (L8: for ``use``)
    use: str = SHEETS  # the use the LoRAs were chosen for
    skipped: tuple[tuple[str, str], ...] = ()  # (id, why) of every LoRA of the model not used
    outpaint: ImageLora | None = None  # Fit's outpaint LoRA (start_jobs.choose_for only)

    @property
    def applied(self) -> tuple[ImageLora, ...]:
        return tuple(x for x in (self.angle, self.fast, *self.extra, self.outpaint) if x is not None)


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

    def ranked_models(self, order: Iterable[str]) -> list[ImageModel]:
        """The usable models in "first found" order: override models first, then the families in
        ``order`` (the recipe's preference), then any other, each family's models in case-insensitive name order."""
        order = list(order)
        ranked = order + sorted(f for f in FAMILIES if f not in order)
        return sorted(self.models, key=lambda m: (m.source != layout.OVERRIDE,
                                                  ranked.index(m.family) if m.family in ranked else len(ranked),
                                                  m.id.lower(), m.id))  # fmt: skip

    @staticmethod
    def switched(picks: Mapping[str, str] | None, lora: ImageLora, use: str) -> tuple[bool | None, str | None]:
        """The Owner's switch of ``lora`` for ``use`` and where it comes from: ``(on, "set")`` from its
        ``lora-use:`` key, ``(on, "carried")`` from the old single ``lora-on:`` key (read for every use that has no
        ``lora-use:`` key, except :data:`NOT_CARRIED`: Fit), ``(None, None)`` when he never switched it."""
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
        """Whether ``lora`` is on for ``use``: never where its family cannot serve the use; else the Owner's switch
        (:meth:`switched`), else :func:`default_use`. An outpaint LoRA is never on by a switch (Fit's
        outpaint path applies it itself, :func:`outpaint_loras`)."""
        if serves(lora.family, use) is not None or lora.role == OUTPAINT:
            return False
        switched, _ = self.switched(picks, lora, use)
        return default_use(lora, use)[0] if switched is None else switched

    def off_reason(self, picks: Mapping[str, str] | None, lora: ImageLora, use: str) -> str:
        """Why ``lora`` is off for ``use`` (plain words; call only when it is)."""
        cannot = serves(lora.family, use)
        if cannot is not None:
            return cannot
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

    def lora_candidates(self, family: str, role: str, fast_steps: Iterable[int] = (),
                        picks: Mapping[str, str] | None = None, model: ImageModel | None = None,
                        use: str = SHEETS) -> list[ImageLora]:  # fmt: skip
        """A family's (or ``model``'s) LoRAs of one role in "first found" order: override LoRAs first,
        a fast-sampling LoRA by the recipe's step order (``fast_steps``; others after), then case-insensitive name
        order. One that is off for ``use`` (:meth:`use_on`) is no candidate."""
        steps = list(fast_steps)
        pool = self.loras_of(model) if model is not None else [x for x in self.loras if x.family == family]
        found = [x for x in pool if x.role == role and self.use_on(picks, x, use)]
        if role == FAST_SAMPLING:
            found = [x for x in found if x.steps in steps]  # none in the recipe's steps (or no steps): full steps
        return sorted(found, key=lambda x: (x.source != layout.OVERRIDE, steps.index(x.steps) if x.steps in steps
                                            else len(steps), x.id.lower(), x.id))  # fmt: skip

    def choose(self, order: Iterable[str], fast_steps: Iterable[int] = (),
               picks: Mapping[str, str] | None = None, use: str = SHEETS) -> Chosen | None:  # fmt: skip
        """What a job of ``use`` uses (a sheet by default): the first installed family in ``order``
        (then any), its camera-angle LoRA, the first installed fast-sampling LoRA of that family whose step count is
        in ``fast_steps`` (in that order) and its LoRAs of no known role, each only when it is on for ``use``
        (:meth:`use_on`); every other LoRA of the model is in ``skipped`` with the reason.

        ``picks`` (``models/picks.py``): the Owner's image model (``image-model``) and LoRA of a role
        (``image-lora:<family>:<role>``) replace the first found while they are installed and usable; a pick that is
        gone (or of another family than the model) falls back to the first found, with a note."""
        picks = picks or {}
        fast_steps = list(fast_steps)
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
            options = self.lora_candidates(model.family, role, fast_steps if role == FAST_SAMPLING else (), picks, model,
                                           use)  # fmt: skip
            pick = picks.get(lora_pick_key(model.family, role))
            lora = options[0] if options else None
            if pick is not None and (lora is None or pick != lora.id):
                found_lora = next((x for x in options if x.id == pick), None)
                if found_lora is not None:
                    lora = found_lora
                elif any(x.id == pick and x.role == role for x in self.loras_of(model)):
                    pass  # the pick is off for this use (in ``skipped``), not gone
                else:
                    notes.append(f"the picked {role} LoRA {pick} is not usable with {model.id}; "
                                 + (f"using {lora.id}, the first found" if lora is not None else "none is used"))
            chosen[role] = lora
        own = sorted(self.loras_of(model), key=lambda x: (x.source != layout.OVERRIDE, x.id.lower(), x.id))
        extra = tuple(x for x in own if x.role == OTHER_ROLE and self.use_on(picks, x, use))
        used = {id(x) for x in (chosen[CAMERA_ANGLES], chosen[FAST_SAMPLING], *extra) if x is not None}
        skipped = []
        for x in own:
            if id(x) in used:
                continue
            if not self.use_on(picks, x, use):
                why = self.off_reason(picks, x, use)
            elif x.role == FAST_SAMPLING and x.steps not in fast_steps:
                why = (f"a {x.steps}-step LoRA: not one of the recipe's step counts "
                       f"({', '.join(map(str, fast_steps)) or 'none for this use'})")  # fmt: skip
            else:
                other = chosen.get(x.role)
                why = f"another {ROLE_WORDS.get(x.role, x.role)} LoRA is used ({other.id if other else 'none'})"
            skipped.append((x.id, why))
        return Chosen(model, with_app_strength(chosen[CAMERA_ANGLES], picks),
                      with_app_strength(chosen[FAST_SAMPLING], picks), tuple(notes),
                      tuple(with_app_strength(x, picks) for x in extra), use, tuple(skipped))  # fmt: skip


ROLE_WORDS = {CAMERA_ANGLES: "camera-angle", FAST_SAMPLING: "fast-sampling", OTHER_ROLE: "other", OUTPAINT: "outpaint"}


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


def serves(family: str, use: str) -> str | None:
    """None when a model of ``family`` can serve ``use``; else why not (plain words)."""
    return None if family in USE_FAMILIES[use] else NOT_SERVED.get(use, f"no {use} job runs this model")


def default_use(lora: ImageLora, use: str) -> tuple[bool, str]:
    """Whether a LoRA nobody switched is on for ``use``, and why (the Owner's decisions of 2026-11-25).

    * no known role, an override (the Owner's own): on for every use but Fit ("can go on every request unless
      performing outpaint"; "Fit defaults to loras off but allows the user to toggle it on");
    * no known role, a system LoRA: off everywhere until switched on;
    * camera-angle: the reference sheets' views only (it turns the view; Fit keeps the photo's);
    * fast-sampling: where the recipe used it before L8, the reference sheets and Fit (Lightning-8 with Qwen); the
      steps follow the LoRA actually applied (``recipe.sampling``);
    * outpaint: off for every use and never switched; Fit's outpaint path applies it itself."""
    if lora.role == OUTPAINT:
        return False, OUTPAINT_WHY
    if lora.role == OTHER_ROLE:
        if lora.source != layout.OVERRIDE:
            return False, "a system LoRA of no known role"
        if use == FIT:
            return False, "Fit keeps the photo's look, so a LoRA that changes the look is off for Fit"
        return True, "the Owner's own (override) LoRA goes on every request but Fit"
    if lora.role == CAMERA_ANGLES:
        return (use == SHEETS), ("it turns the view for the reference sheets' views" if use == SHEETS else
                                 "it turns the view: used for the reference sheets' views only")  # fmt: skip
    if lora.role == FAST_SAMPLING:
        return (use in (SHEETS, FIT)), ("fast sampling, as the recipe runs this use" if use in (SHEETS, FIT) else
                                        "this use runs at the model's full steps")  # fmt: skip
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


def transformer_dir_shape(transformer: Path) -> tuple[int, int]:
    """(blocks, inner width) of a diffusers transformer folder, from its config."""
    config = _json(Path(transformer) / "config.json")
    try:
        blocks = int(config["num_layers"])
        width = int(config["num_attention_heads"]) * int(config["attention_head_dim"])
    except (KeyError, TypeError, ValueError):
        raise ImageModelRejected("transformer/config.json lacks num_layers / num_attention_heads / attention_head_dim") from None
    return blocks, width


def transformer_shape(folder: Path) -> tuple[int, int]:
    """(blocks, inner width) of a diffusers folder's transformer, from its config."""
    return transformer_dir_shape(Path(folder) / "transformer")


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
        raise ImageModelRejected(f"its pipeline {pipeline or 'unknown'} is not one the app can run for reference sheets "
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
    transformer_dir_shape(transformer)
    used = {k: v for k, v in parts.items() if isinstance(data.get(k), list)}  # the components the index names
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


OUTPAINT_WHY = "applied automatically by Fit's outpaint only (green borders), never by a switch"


def card_role(folder: Path) -> str:
    """A LoRA's role from its model card's YAML front matter tags (``README.md``): camera-angle, or
    outpaint; else :data:`OTHER_ROLE`."""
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
        if tags & {"camera-angles", "multi-angle", "multiple-angles"}:
            return CAMERA_ANGLES
        return OUTPAINT if tags & OUTPAINT_TAGS else OTHER_ROLE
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
        steps, source = fast_steps_of(file, header.metadata)
        if "steps" in manifest:
            steps, source = int(manifest["steps"]), MANIFEST_NAME
        role = manifest.get("role") or (FAST_SAMPLING if steps else card_role(folder))
        if role == OTHER_ROLE and "role" not in manifest and OUTPAINT_NAME.search(file.stem):
            role = OUTPAINT  # no card (the system download has none), the file name says outpaint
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


def _pair(model: ImageModel, folders: Mapping[str, ImageModel]) -> ImageModel:
    """A single transformer file with the diffusers model of its family it takes its other parts from."""
    fam = FAMILIES[model.family]
    header = read_safetensors_header(Path(model.path))
    stripped = {_strip(k, MODEL_PREFIXES): v for k, v in header.tensors.items()}
    shape = _shape_of_file(fam, stripped)
    if model.pairs and (model.pairs not in folders or folders[model.pairs].family != model.family):
        raise ImageModelRejected(f"{MANIFEST_NAME} components {model.pairs!r} is not a {fam.label} diffusers folder here")
    candidates = [folders[model.pairs]] if model.pairs else [m for m in folders.values() if m.family == model.family]
    for folder in candidates:
        if transformer_dir_shape(part_path(folder, "transformer")) == shape:
            return replace(model, components=folder.components, pipeline=folder.pipeline, pairs=folder.id,
                           parts=folder.parts, evidence=f"{model.evidence}; encoders, VAE and scheduler from {folder.id}")  # fmt: skip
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
            rejected.append(Rejected(entry.name, str(exc), show(entry)))
            continue
        loras += [replace(x, model=model, source=source, where=show(entry)) for x in found]
    return loras, rejected


def _read_entry(entry: Path, source: str, show: Any) -> tuple[_Entry, list[ImageLora], list[ImageLora], list[Rejected]]:
    """One folder of an image folder: (the model folder, its LoRAs, the LoRAs it is itself (an old layout), refused)."""
    manifest = read_manifest(entry)
    subdirs = [p for p in entry.iterdir() if p.is_dir() and p.name.lower() != HF_CACHE.parts[0]]
    lora_dir = next((p for p in subdirs if p.name.lower() == layout.LORA), None)
    parts = {p.name: p for p in subdirs if p is not lora_dir}
    index = entry / "model_index.json" if (entry / "model_index.json").is_file() else None
    found = _Entry(entry.name, entry, source, show(entry), None, manifest, index, parts)
    loose: list[ImageLora] = []
    if index is None and not parts:
        files = [p for p in _entries(entry) if p.is_file()]
        weights = [p for p in files if p.suffix.lower() == ".safetensors"]
        if weights:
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
                                     "its component folders) or one transformer .safetensors file, and optionally "
                                     "its LoRAs in lora\\<name>\\")  # fmt: skip
    loras, rejected = _model_loras(lora_dir, entry.name, source, show) if lora_dir is not None else ([], [])
    return found, loras, loose, rejected


def _read_layer(root: Path, source: str, models_root: Path | None, *, legacy: bool = False) -> _Layer:
    """Every folder of one image folder (``<tree>\\image\\`` or the old top-level ``image\\``)."""
    layer = _Layer(source)
    show = (lambda p: layout.shown(p, models_root)) if models_root is not None else (lambda p: "")  # noqa: E731
    if not root.is_dir():
        return layer
    for entry in sorted(root.iterdir(), key=lambda p: p.name.lower()):
        if not entry.is_dir():
            layer.rejected.append(Rejected(entry.name, "put each model in its own folder: image\\<name>\\", show(entry)))
            continue
        try:
            found, loras, loose, rejected = _read_entry(entry, source, show)
        except (ImageModelRejected, OSError) as exc:
            layer.rejected.append(Rejected(entry.name, str(exc), show(entry)))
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
                rejected.append(Rejected(entry.name, str(exc), spot))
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
        raise ImageModelRejected(f"incomplete: {exc}" if hint else str(exc)) from None
    move_to = next((e.move_to for e in diffusers if e.move_to), None)
    return replace(model, where=top.where, move_to=move_to)


def _assemble(layers: list[_Layer], based: list[ImageLora], root: str, models_root: Path | None,
              extra_rejected: list[Rejected], note: str | None = None) -> ImageModels:  # fmt: skip
    """The models and LoRAs of the image folders ``layers`` (top first): one model per name, its
    parts overlaid; the LoRAs of a model and LoRA name from the top folder that has them."""
    rejected = [r for layer in layers for r in layer.rejected] + list(extra_rejected)
    names: list[str] = []
    for layer in layers:
        names += [n for n in layer.entries if n not in names]
    folders: dict[str, ImageModel] = {}
    singles: list[ImageModel] = []
    for name in names:
        stack = [layer.entries[name] for layer in layers if name in layer.entries]
        try:
            model = _merge_model(name, stack)
        except (ImageModelRejected, OSError) as exc:
            rejected.append(Rejected(stack[0].name, str(exc), stack[0].where))
            continue
        if model is None:
            if not any(x.model.lower() == name for layer in layers for x in layer.loras):
                continue
            rejected.append(Rejected(stack[0].name, f"holds LoRAs but no model, and no model named {stack[0].name} is "
                                                    "installed (an override folder adds to the system model of its name)",
                                     stack[0].where))  # fmt: skip
            continue
        if model.layout == SINGLE_FILE:
            singles.append(model)
        else:
            folders[model.id] = model
    paired: list[ImageModel] = []
    for model in singles:
        try:
            paired.append(_pair(model, folders))
        except (ImageModelRejected, FormatError, OSError) as exc:
            rejected.append(Rejected(model.id, str(exc), model.where))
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
    by_id = {m.id.lower(): m for m in models}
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
            model = by_id.get(x.model.lower())
            family = model.family if model is not None else (layout.BASES[x.model].family if x.model in layout.BASES
                                                             else None)  # fmt: skip
            if family is not None and family != x.family and family != LTX_FAMILY:
                other = layout.base_for_family(x.family)
                label = model.id if model is not None else layout.BASES[x.model].label
                dest = layout.image_lora_destination(models_root, other, x.id.split("/")[0]) if models_root and other \
                    else f"image\\{other}\\lora\\"  # fmt: skip
                rejected.append(Rejected(x.id, f"{Path(x.path).name} is a {FAMILIES[x.family].label} LoRA, but this "
                                               f"folder is for {label}: it is not used (it belongs in {dest})", x.where))  # fmt: skip
                continue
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


def scan_installed(models_root: Path, overrides: Path | None = None, *, disabled: Iterable[str] = ()) -> ImageModels:
    """Every image-edit model and image LoRA installed: ``overrides\\image\\`` overlaid on
    ``downloaded\\image\\`` (:mod:`i_am_the_director_now.models.layout`), and the old places, read as override folders
    and flagged "move to": the top-level ``image\\`` (U5) and the U5 LoRA folders ``lora\\<base>\\<name>\\`` and
    ``overrides\\lora\\<base>\\<name>\\``. ``disabled`` (``IATDN_DISABLE_OVERRIDES``): with ``image`` in it, nothing
    under the overrides folder nor in the old places is read."""
    models_root = Path(models_root)
    overrides = Path(overrides) if overrides is not None else layout.overrides_root(models_root)
    use_overlay = IMAGE_SLOT not in set(disabled)
    layers: list[_Layer] = []
    based: list[ImageLora] = []
    rejected: list[Rejected] = []
    note = None
    overlay_roots = (layout.image_root(overrides), layout.legacy_image_root(models_root))
    if use_overlay:
        layers.append(_read_layer(overlay_roots[0], layout.OVERRIDE, models_root))
        layers.append(_read_layer(overlay_roots[1], layout.OVERRIDE, models_root, legacy=True))
        for root, ltx_slot in ((layout.lora_root(models_root), False), (overrides / layout.LORA, True)):
            found, refused = _based_loras(root, models_root, ltx_slot=ltx_slot)
            based += found
            rejected += refused
    elif any(p.is_dir() and any(p.iterdir()) for p in overlay_roots):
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
    parts += [f"LoRA {x.id} of {x.model} ({FAMILIES[x.family].label}, {x.role}{f', {x.steps} steps' if x.steps else ''}, "
              f"{x.source})" for x in found.loras]  # fmt: skip
    text = "; ".join(parts) if parts else (found.note or "nothing installed")
    refused = [r for r in found.rejected if r.state != REPLACED]
    if refused:
        text += "; not usable: " + "; ".join(f"{r.id}: {r.reason}" for r in refused[:3])
    return text
