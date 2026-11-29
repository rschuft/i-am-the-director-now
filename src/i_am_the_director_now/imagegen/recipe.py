"""The image jobs' recipes (stdlib only): one fixed recipe per model family, its fast sampling and its LoRAs.

Per family, one recipe, chosen on the families' own documentation (no tuning runs):

* **qwen-image-edit** (Qwen-Image-Edit 2509/2511, ``QwenImageEditPlusPipeline``; an Owner's own model since W37): the
  card's settings (40 steps, ``true_cfg_scale`` 4.0, negative prompt ``" "``). The pipeline names the inputs
  "Picture 1", "Picture 2", ...
* **flux2-klein** (FLUX.2 [klein], ``Flux2KleinPipeline``, distilled): the card's settings (4 steps, guidance 1.0);
  the prompt names the inputs "image 1", "image 2", ...

**Fast sampling.** With a step-distilled LoRA installed for the family (``detect.FAST_SAMPLING``: e.g. the lightx2v
Qwen-Image-Edit-2511-Lightning LoRAs), a job is rendered the way its authors run it (ModelTC/Qwen-Image-Lightning
``generate_with_diffusers.py``, read 2026-11-23): its own step count (``steps``), ``true_cfg_scale`` 1.0 (so no
negative pass), the LoRA at strength 1.0 (``load_lora_weights`` without a scale; the file's own ``alpha / rank``
applies), and the scheduler config :data:`LIGHTNING_SCHEDULER` ("we use shift=3 in distillation"). Which step count
the app picks, when several are installed, is :data:`FAST_STEPS` (set by L2's predeclared rule; empty: full steps).

Post-S13 W37: the reference sheet's views (their sizes, seeds, prompts, pose guides and camera-angle LoRA) were removed
with the sheet maker.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

# Fast-sampling LoRA step counts the app uses, in order of preference, when installed (
# dev/cast_l2/RESULTS.md, measured on reference sheets): Lightning-8, then Lightning-4; neither: the family's
# full-step recipe.
FAST_STEPS: tuple[int, ...] = (8, 4)
FAST_LORA_STRENGTH = 1.0
LIGHTNING_SCHEDULER = {
    "base_image_seq_len": 256, "base_shift": 1.0986122886681098, "invert_sigmas": False, "max_image_seq_len": 8192,
    "max_shift": 1.0986122886681098, "num_train_timesteps": 1000, "shift": 1.0, "shift_terminal": None,
    "stochastic_sampling": False, "time_shift_type": "exponential", "use_beta_sigmas": False,
    "use_dynamic_shifting": True, "use_exponential_sigmas": False, "use_karras_sigmas": False,
}  # ln(3) = 1.0986...: ModelTC/Qwen-Image-Lightning generate_with_diffusers.py, verbatim  # fmt: skip


@dataclass(frozen=True)
class FamilyRecipe:
    family: str
    steps: int
    true_cfg: float | None  # Qwen's true CFG scale (with ``negative``), else None
    guidance: float | None  # FLUX.2 [klein]'s guidance scale, else None
    negative: str | None
    picture_word: str  # how the pipeline's prompt names the inputs ("Picture" / "image")


FAMILY_RECIPES = {
    "qwen-image-edit": FamilyRecipe("qwen-image-edit", 40, 4.0, None, " ", "Picture"),
    "flux2-klein": FamilyRecipe("flux2-klein", 4, None, 1.0, None, "image"),
}
# Where each family's full-step settings come from (the model cards in the downloaded folders,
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
# A LoRA of no known role that is on is fused at full strength (its
# image-model.toml strength when it gives one).
EXTRA_LORA_STRENGTH = 1.0
# Fit's outpaint LoRA (fal/flux-2-klein-4B-outpaint-lora, ``detect.OUTPAINT``), as its model card runs it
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
    """A job's sampling settings: with a fast-sampling LoRA applied (``fast_steps``: its step count) the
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
    """The driver job's LoRAs of a ``detect.Chosen`` (one place for the starting images and the hold stills): its
    fast-sampling LoRA at :data:`FAST_LORA_STRENGTH`, its LoRAs of no known role at :data:`EXTRA_LORA_STRENGTH`, its
    outpaint LoRA (Fit's outpaint path) at :data:`OUTPAINT_LORA_STRENGTH` (an ``image-model.toml`` strength wins), each
    with the use it was chosen for."""
    out: list[dict[str, object]] = []
    for item, role_strength in ((chosen.fast, FAST_LORA_STRENGTH),
                                *((x, EXTRA_LORA_STRENGTH) for x in chosen.extra),
                                (getattr(chosen, "outpaint", None), OUTPAINT_LORA_STRENGTH)):  # fmt: skip
        if item is not None:
            strength = item.strength if item.strength is not None else role_strength
            out.append({"id": item.id, "role": item.role, "path": item.path, "strength": strength, "alpha": item.alpha,
                        "steps": item.steps, "sha256": item.sha256, "revision": item.revision,
                        "use": chosen.use})  # fmt: skip
    return out


def lora_record(loras: Sequence[dict[str, object]]) -> list[dict[str, object]]:
    """What a record keeps of the job's LoRAs (with the use each was applied for)."""
    return [{k: x.get(k) for k in ("id", "role", "strength", "steps", "sha256", "revision", "use")} for x in loras]


def skipped_record(chosen: Any) -> list[dict[str, str]]:
    """The model's LoRAs a job did not use, each with why."""
    return [{"id": lora_id, "reason": why} for lora_id, why in chosen.skipped]
