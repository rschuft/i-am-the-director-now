"""The image jobs' recipe (stdlib only): the image family's fixed recipe and its LoRAs.

* **flux2-klein** (FLUX.2 [klein], ``Flux2KleinPipeline``, distilled): the card's settings (4 steps, guidance 1.0);
  the prompt names the inputs "image 1", "image 2", ...

Post-S13 W37: the reference sheet's views (their sizes, seeds, prompts, pose guides and camera-angle LoRA) were removed
with the sheet maker. W52 removed the other image family with its fast-sampling (step-distilled) LoRAs and their
scheduler.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class FamilyRecipe:
    family: str
    steps: int
    guidance: float | None  # FLUX.2 [klein]'s guidance scale
    picture_word: str  # how the pipeline's prompt names the inputs ("image")


FAMILY_RECIPES = {
    "flux2-klein": FamilyRecipe("flux2-klein", 4, 1.0, "image"),
}
# Where the family's settings come from (the model card in the downloaded folder,
# ``downloaded\\image\\<model>\\README.md``, read 2026-11-25).
FULL_STEP_SOURCES = {
    "flux2-klein": "black-forest-labs/FLUX.2-klein-4B model card (README.md): num_inference_steps 4, guidance_scale 1.0; "
                   "the scheduler is the model folder's own (scheduler/scheduler_config.json)",
}  # fmt: skip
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


def sampling(family: str) -> dict[str, Any]:
    """A job's sampling settings: the family's recipe (:data:`FAMILY_RECIPES`, :data:`FULL_STEP_SOURCES`) with the
    model folder's scheduler. ``true_cfg``, ``negative`` and ``scheduler`` are always None: the image child reads none
    of them (W52 removed the family and the LoRAs that set them), and they stay in the job file so that a klein
    request is byte for byte the earlier one."""
    recipe = FAMILY_RECIPES[family]
    return {"steps": recipe.steps, "true_cfg": None, "guidance": recipe.guidance, "negative": None,
            "scheduler": None, "scheduler_from": "the model folder", "source": FULL_STEP_SOURCES[family]}  # fmt: skip


def job_loras(chosen: Any) -> list[dict[str, object]]:
    """The driver job's LoRAs of a ``detect.Chosen`` (one place for the starting images and the keyframe edits): its
    LoRAs of no known role at :data:`EXTRA_LORA_STRENGTH`, its outpaint LoRA (Fit's outpaint path) at
    :data:`OUTPAINT_LORA_STRENGTH` (an ``image-model.toml`` strength wins), each with the use it was chosen for.
    ``steps`` is always None (kept in the job file, like :func:`sampling`'s None keys)."""
    out: list[dict[str, object]] = []
    for item, role_strength in (*((x, EXTRA_LORA_STRENGTH) for x in chosen.extra),
                                (getattr(chosen, "outpaint", None), OUTPAINT_LORA_STRENGTH)):  # fmt: skip
        if item is not None:
            strength = item.strength if item.strength is not None else role_strength
            out.append({"id": item.id, "role": item.role, "path": item.path, "strength": strength, "alpha": item.alpha,
                        "steps": None, "sha256": item.sha256, "revision": item.revision,
                        "use": chosen.use})  # fmt: skip
    return out


def lora_record(loras: Sequence[dict[str, object]]) -> list[dict[str, object]]:
    """What a record keeps of the job's LoRAs (with the use each was applied for)."""
    return [{k: x.get(k) for k in ("id", "role", "strength", "steps", "sha256", "revision", "use")} for x in loras]


def skipped_record(chosen: Any) -> list[dict[str, str]]:
    """The model's LoRAs a job did not use, each with why."""
    return [{"id": lora_id, "reason": why} for lora_id, why in chosen.skipped]
