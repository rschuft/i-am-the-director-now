"""The reference sheet recipe (post-S13 L1c; stdlib only): the views, and one fixed recipe per model family.

A sheet is five views of the actor, each rendered by the installed image-edit model from the actor's photos chosen for
that view (post-S13 C2b, ``imagegen/sources.py``: the best face photo, then the best outfit photo, each scaled to a
fixed face size) and a prompt, each on a plain light-grey studio background:

======================  ===============================================================================
``face``                a face close-up (head and shoulders, facing the camera), the sheet's first panel
``front``               the whole body, facing the camera
``three_quarter``       the whole body, turned about 45 degrees
``side``                the whole body in profile
``back``                the whole body from behind
======================  ===============================================================================

Per family, one recipe, chosen on the families' own documentation (no tuning runs):

* **qwen-image-edit** (Qwen-Image-Edit 2509/2511, ``QwenImageEditPlusPipeline``): the card's settings (40 steps,
  ``true_cfg_scale`` 4.0, negative prompt ``" "``). With a camera-angle LoRA installed (fal's
  Qwen-Image-Edit-2511-Multiple-Angles LoRA), the view's angle is the LoRA's own prompt
  (``<sks> <azimuth> <elevation> <distance>``, strength 0.9, its card's starting value) and no pose guide is sent:
  that LoRA was trained on single-image inputs. Without one, the pose guide (``imagegen/poses.py``) is sent as the
  last picture and the prompt asks for its pose. The pipeline names the inputs "Picture 1", "Picture 2", ...
* **flux2-klein** (FLUX.2 [klein], ``Flux2KleinPipeline``, distilled): the card's settings (4 steps, guidance 1.0);
  the pose guide is always sent as the last reference image (multi-reference editing); the prompt names the
  inputs "image 1", "image 2", ...

**Fast sampling (post-S13 L2).** With a step-distilled LoRA installed for the family (``detect.FAST_SAMPLING``: the
lightx2v Qwen-Image-Edit-2511-Lightning LoRAs), the view is rendered the way its authors run it
(ModelTC/Qwen-Image-Lightning ``generate_with_diffusers.py``, read 2026-11-23): its own step count (``steps``),
``true_cfg_scale`` 1.0 (so no negative pass), the LoRA at strength 1.0 (``load_lora_weights`` without a scale; the
file's own ``alpha / rank`` applies), and the scheduler config :data:`LIGHTNING_SCHEDULER` ("we use shift=3 in
distillation"). The camera-angle LoRA, prompts, sizes and seeds are unchanged; both LoRAs are fused. Which step count
the app picks, when several are installed, is :data:`FAST_STEPS` (set by L2's predeclared rule; empty: full steps).

Seeds: a view's first render uses ``BASE_SEED + its index``; each redo adds ``REDO_STRIDE`` (recorded with the view).

**Prompts (post-S13 C2b).** The words are editable files, ``config/guidance/tasks/sheet-views.md`` (the template every
view uses) and ``sheet-views.<view>.md`` (what each view shows), which the Owner can override
(``imagegen/sheet_prompts.py``); the camera-angle LoRA's own words (:data:`ANGLE_PROMPTS`) come first when it is fused.

**Outfit (post-S13 C2g).** A sheet may be made with an outfit text ("black running jacket and grey leggings"): the
template's ``[new-outfit]`` lines dress every view in it, keeping the face, hair, skin tone, age and build; whether
the outfit picture is still sent then is :data:`OUTFIT_PHOTO_WITH_TEXT`. Blank: the photos' clothes, as before.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from i_am_the_director_now.imagegen import sheet_prompts

RECIPE_ID = "iatdn-sheet-views-v2"  # v2 (C2b): chosen and scaled source photos, the prompt from files
FACE, FRONT, THREE_QUARTER, SIDE, BACK = "face", "front", "three_quarter", "side", "back"
VIEWS = (FACE, FRONT, THREE_QUARTER, SIDE, BACK)  # sheet order: the face close-up first
VIEW_LABELS = {FACE: "Face close-up", FRONT: "Front", THREE_QUARTER: "Three-quarter", SIDE: "Side", BACK: "Back"}
FACE_VISIBLE = (FACE, FRONT, THREE_QUARTER)  # the views whose face the identity check reads
BODY_VIEWS = (FRONT, THREE_QUARTER, SIDE, BACK)
# Render sizes (multiples of 32; about one megapixel, the families' native area). Portrait, as the panels are.
SIZES = {FACE: (896, 1152), FRONT: (704, 1408), THREE_QUARTER: (704, 1408), SIDE: (704, 1408), BACK: (704, 1408)}
BASE_SEED = 20261123
REDO_STRIDE = 7919
MAX_IDENTITY_IMAGES = 2  # the actor's pictures sent per view: the face picture and the outfit picture (sources.py)
# Post-S13 C2g: the sheet panel's Outfit box. OUTFIT_OFFERED: the box is shown and an outfit text accepted (C2g's
# gate: the requested outfit in 5 of 5 views on all 4 sheets; dev/sheets_c2g/RESULTS.md). OUTFIT_PHOTO_WITH_TEXT:
# whether the outfit picture (the full-body photo of the photos' clothes) is still sent beside the face picture with
# an outfit text. The supervisor's correction after C2g's rule (RESULTS.md): False - sent, it kept the photos' hiking
# boots (old footwear) in 2-3 views of every sheet and their outdoor light; omitted, nothing of the old outfit stayed,
# at an equal S on the shared views (0.526 vs 0.530) and ~9 s less per view. Without an outfit text the outfit
# picture is always sent.
OUTFIT_OFFERED = True
OUTFIT_PHOTO_WITH_TEXT = False
BACKGROUND = (214, 214, 214)  # the studio grey the prompts ask for and the pose guides are drawn on
# The family a sheet uses when several are installed, by L1c's selection rule as amended (addendum A1,
# dev/cast_l1c/RESULTS.md): Qwen-Image-Edit with the camera-angle LoRA keeps the same garments, hair and colours in 4
# of 5 views, FLUX.2 [klein] in none (both: every pose right, clean backgrounds, S >= T on 2 of 3 face-visible views).
# Render time is not a criterion (Owner rule). FLUX.2 [klein] is used when it is the only one installed.
PREFERRED_FAMILIES = ("qwen-image-edit", "flux2-klein")
# Fast-sampling LoRA step counts the app uses, in order of preference, when installed (post-S13 L2,
# dev/cast_l2/RESULTS.md). The predeclared rule picked Lightning-4 at the deciding seed; the supervisor chose
# Lightning-8: at the second seed Lightning-4's face close-up was unmeasurable and it lost the hood at both, while
# Lightning-8 kept 5/5 consistency and a face close-up >= T at both, for ~28 s more a sheet. Lightning-4 when only it
# is installed; neither: the family's full-step recipe.
FAST_STEPS: tuple[int, ...] = (8, 4)
FAST_LORA_STRENGTH = 1.0
LIGHTNING_SCHEDULER = {
    "base_image_seq_len": 256, "base_shift": 1.0986122886681098, "invert_sigmas": False, "max_image_seq_len": 8192,
    "max_shift": 1.0986122886681098, "num_train_timesteps": 1000, "shift": 1.0, "shift_terminal": None,
    "stochastic_sampling": False, "time_shift_type": "exponential", "use_beta_sigmas": False,
    "use_dynamic_shifting": True, "use_exponential_sigmas": False, "use_karras_sigmas": False,
}  # ln(3) = 1.0986...: ModelTC/Qwen-Image-Lightning generate_with_diffusers.py, verbatim  # fmt: skip

# The camera-angle LoRA's own prompt per view (its card: "<sks> [azimuth] [elevation] [distance]").
ANGLE_PROMPTS = {
    FACE: "<sks> front view eye-level shot close-up",
    FRONT: "<sks> front view eye-level shot wide shot",
    THREE_QUARTER: "<sks> front-right quarter view eye-level shot wide shot",
    SIDE: "<sks> right side view eye-level shot wide shot",
    BACK: "<sks> back view eye-level shot wide shot",
}


@dataclass(frozen=True)
class FamilyRecipe:
    family: str
    steps: int
    true_cfg: float | None  # Qwen's true CFG scale (with ``negative``), else None
    guidance: float | None  # FLUX.2 [klein]'s guidance scale, else None
    negative: str | None
    lora_strength: float  # a camera-angle LoRA's strength (the manifest's, when it sets one, wins)
    picture_word: str  # how the pipeline's prompt names the inputs ("Picture" / "image")
    guide_with_lora: bool  # send the pose guide too when a camera-angle LoRA is fused


FAMILY_RECIPES = {
    "qwen-image-edit": FamilyRecipe("qwen-image-edit", 40, 4.0, None, " ", 0.9, "Picture", False),
    "flux2-klein": FamilyRecipe("flux2-klein", 4, None, 1.0, None, 0.0, "image", True),
}
# Post-S13 L8: where each family's full-step settings come from (the model cards in the downloaded folders,
# ``downloaded\\image\\<model>\\README.md``, read 2026-11-25). Qwen's ``guidance_scale`` 1.0 is not passed: its
# transformer has no guidance embedding, so diffusers ignores it (only ``true_cfg_scale`` with a negative prompt guides).
FULL_STEP_SOURCES = {
    "qwen-image-edit": "Qwen/Qwen-Image-Edit-2511 model card (README.md, Quick Start): num_inference_steps 40, "
                       "true_cfg_scale 4.0, negative_prompt ' ', guidance_scale 1.0; the scheduler is the model "
                       "folder's own (scheduler/scheduler_config.json)",
    "flux2-klein": "black-forest-labs/FLUX.2-klein-4B model card (README.md): num_inference_steps 4, guidance_scale 1.0; "
                   "the scheduler is the model folder's own (scheduler/scheduler_config.json)",
}  # fmt: skip
FAST_SOURCE = ("ModelTC/Qwen-Image-Lightning generate_with_diffusers.py: the LoRA's own step count, true_cfg_scale 1.0 "
               "(no negative pass), the scheduler LIGHTNING_SCHEDULER")  # fmt: skip
# Post-S13 U5 (moved here from jobs.py in L8): a LoRA of no known role that is on is fused at full strength (its
# image-model.toml strength when it gives one).
EXTRA_LORA_STRENGTH = 1.0
# Post-S13 F3: Fit's outpaint LoRA (fal/flux-2-klein-4B-outpaint-lora, ``detect.OUTPAINT``), as its model card runs it
# (README.md at b11770ac, read 2026-11-25): the photo on a canvas whose margins are pure green #00FF00 (5-25 % of each
# side in training), the plain FLUX.2 [klein] edit pipeline with that canvas as the one reference picture, its
# instance prompt and the LoRA at scale 1.1. The card names no steps or guidance (its fal endpoint is klein BASE); on
# the installed step-distilled klein the family's own recipe applies (4 steps, guidance 1.0: FAMILY_RECIPES).
OUTPAINT_PROMPT = "Fill the green spaces according to the image"
OUTPAINT_LORA_STRENGTH = 1.1
OUTPAINT_FILL = (0, 255, 0)
OUTPAINT_SOURCE = ("fal/flux-2-klein-4B-outpaint-lora model card (README.md, b11770ac): green #00FF00 borders, the "
                   "prompt 'Fill the green spaces according to the image', LoRA scale 1.1; steps and guidance are the "
                   "installed distilled klein's own (4, 1.0)")  # fmt: skip


def sampling(family: str, fast_steps: int | None = None) -> dict[str, Any]:
    """A job's sampling settings (post-S13 L8): with a fast-sampling LoRA applied (``fast_steps``: its step count) the
    LoRA's steps, true CFG 1.0 (no negative pass) and :data:`LIGHTNING_SCHEDULER`; without one the family's full-step
    recipe (:data:`FAMILY_RECIPES`, :data:`FULL_STEP_SOURCES`) with the model folder's scheduler (``scheduler`` None)."""
    recipe = FAMILY_RECIPES[family]
    if fast_steps:
        return {"steps": int(fast_steps), "true_cfg": 1.0 if recipe.true_cfg is not None else None,
                "guidance": recipe.guidance, "negative": None, "scheduler": LIGHTNING_SCHEDULER,
                "scheduler_from": "fast-sampling LoRA (Lightning)", "source": FAST_SOURCE}  # fmt: skip
    return {"steps": recipe.steps, "true_cfg": recipe.true_cfg, "guidance": recipe.guidance, "negative": recipe.negative,
            "scheduler": None, "scheduler_from": "the model folder", "source": FULL_STEP_SOURCES[family]}  # fmt: skip


def job_loras(chosen: Any) -> list[dict[str, object]]:
    """The driver job's LoRAs of a ``detect.Chosen`` (post-S13 L8: one place for the sheets, the starting images and
    the hold stills): its camera-angle LoRA at the family's strength, its fast-sampling LoRA at
    :data:`FAST_LORA_STRENGTH`, its LoRAs of no known role at :data:`EXTRA_LORA_STRENGTH`, its outpaint LoRA (post-S13
    F3, Fit's outpaint path) at :data:`OUTPAINT_LORA_STRENGTH` (an ``image-model.toml`` strength wins), each with the use
    it was chosen for."""
    family = FAMILY_RECIPES[chosen.model.family]
    out: list[dict[str, object]] = []
    for item, role_strength in ((chosen.angle, family.lora_strength), (chosen.fast, FAST_LORA_STRENGTH),
                                *((x, EXTRA_LORA_STRENGTH) for x in chosen.extra),
                                (getattr(chosen, "outpaint", None), OUTPAINT_LORA_STRENGTH)):  # fmt: skip
        if item is not None:
            strength = item.strength if item.strength is not None else role_strength
            out.append({"id": item.id, "role": item.role, "path": item.path, "strength": strength, "alpha": item.alpha,
                        "steps": item.steps, "sha256": item.sha256, "revision": item.revision,
                        "use": chosen.use})  # fmt: skip
    return out


def lora_record(loras: Sequence[dict[str, object]]) -> list[dict[str, object]]:
    """What a record keeps of the job's LoRAs (post-S13 L8: with the use each was applied for)."""
    return [{k: x.get(k) for k in ("id", "role", "strength", "steps", "sha256", "revision", "use")} for x in loras]


def skipped_record(chosen: Any) -> list[dict[str, str]]:
    """The model's LoRAs a job did not use, each with why (post-S13 L8)."""
    return [{"id": lora_id, "reason": why} for lora_id, why in chosen.skipped]


@dataclass(frozen=True)
class ViewPlan:
    """One view's render: what the driver needs (``imagegen/driver.py``) and what the sheet records."""

    kind: str
    seed: int
    prompt: str
    width: int
    height: int
    steps: int
    true_cfg: float | None
    guidance: float | None
    negative: str | None
    identity: tuple[str, ...]  # the actor's pictures, in prompt order (the face picture, then the outfit picture)
    guide: str | None  # the pose guide file (last input) or None

    def to_json(self) -> dict[str, object]:
        return {"kind": self.kind, "seed": self.seed, "prompt": self.prompt, "width": self.width, "height": self.height,
                "steps": self.steps, "true_cfg": self.true_cfg, "guidance": self.guidance, "negative": self.negative,
                "identity": list(self.identity), "guide": self.guide}  # fmt: skip


def seed_for(kind: str, attempt: int = 0) -> int:
    return (BASE_SEED + VIEWS.index(kind) + REDO_STRIDE * attempt) % 2**31


def prompt_for(kind: str, family: str, identity_count: int, *, with_guide: bool, angle_lora: bool,
               templates: sheet_prompts.Templates | None = None, new_outfit: str | None = None) -> str:  # fmt: skip
    """The view's prompt (see the module): ``templates`` (default: the shipped files) filled in for ``identity_count``
    pictures of the actor (with two, the second is the outfit picture); ``new_outfit`` (post-S13 C2g): the outfit
    text the person is dressed in, None for the photos' clothes."""
    templates = templates or sheet_prompts.shipped()
    return sheet_prompts.render(templates, kind, word=FAMILY_RECIPES[family].picture_word, pictures=identity_count,
                                outfit=identity_count > 1, guide=with_guide,
                                angle=ANGLE_PROMPTS[kind] if angle_lora else None, new_outfit=new_outfit)  # fmt: skip


def plan_view(kind: str, family: str, identity: Sequence[str], guide: str, *, angle_lora: bool,
              attempt: int = 0, fast_steps: int | None = None,
              templates: sheet_prompts.Templates | None = None, new_outfit: str | None = None) -> ViewPlan:  # fmt: skip
    """The render plan of one view for ``family`` (``identity``: the actor's pictures, the face picture first;
    ``guide``: its pose guide; ``fast_steps``: a fast-sampling LoRA's step count, which replaces the steps and drops
    true CFG; ``templates``: the sheet prompts, default the shipped files; ``new_outfit``: post-S13 C2g, the outfit
    text, None for the photos' clothes)."""
    if kind not in VIEWS:
        raise ValueError(f"a view is one of {', '.join(VIEWS)}")
    recipe = FAMILY_RECIPES[family]
    images = tuple(identity[:MAX_IDENTITY_IMAGES])
    if not images:
        raise ValueError("a view needs at least one of the actor's crops")
    with_guide = recipe.guide_with_lora or not angle_lora
    width, height = SIZES[kind]
    prompt = prompt_for(kind, family, len(images), with_guide=with_guide, angle_lora=angle_lora, templates=templates,
                        new_outfit=new_outfit)  # fmt: skip
    sample = sampling(family, fast_steps)
    return ViewPlan(kind, seed_for(kind, attempt), prompt, width, height, sample["steps"], sample["true_cfg"],
                    sample["guidance"], sample["negative"], images, guide if with_guide else None)  # fmt: skip


def recipe_summary(family: str, angle_lora: bool, fast_steps: int | None = None) -> dict[str, object]:
    recipe = FAMILY_RECIPES[family]
    fast = bool(fast_steps)
    sample = sampling(family, fast_steps)
    return {"id": RECIPE_ID, "family": family, "steps": sample["steps"], "true_cfg": sample["true_cfg"],
            "guidance": sample["guidance"], "negative": sample["negative"],
            "fast_sampling": {"steps": fast_steps, "lora_strength": FAST_LORA_STRENGTH, "scheduler": LIGHTNING_SCHEDULER}
            if fast else None, "sampling_source": sample["source"],
            "lora_strength": recipe.lora_strength if angle_lora else None,
            "pose_guide": recipe.guide_with_lora or not angle_lora, "sizes": {k: list(v) for k, v in SIZES.items()},
            "base_seed": BASE_SEED, "redo_stride": REDO_STRIDE}  # fmt: skip
