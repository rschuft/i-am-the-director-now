"""The identity LoRA training recipe: one recipe, the trainer's configuration built from it.

Pure values and functions (no I/O, no torch). The trainer is Lightricks' ``ltx-trainer`` ``flexible`` strategy in LoRA
mode on stills: every training item is one cropped photo (a one-frame clip) at one of the Cast's two buckets, 768x448
or 448x768 (``cast/geometry.py``); the actor's trigger is prepended to every caption during preprocessing
(``data.lora_trigger``), so the trainer sees exactly the Cast's ``training_caption`` (``"<trigger> " + caption``).
With stills only there is no first-frame conditioning (a one-frame clip would have nothing left to learn).

Recipe ``identity-v1`` (the L0 starting point; no search): video self- and cross-attention projections
(``attn1``/``attn2`` ``to_q``/``to_k``/``to_v``/``to_out.0``), rank 32, alpha = rank (scale 1, which is what the app's
loader applies to a file without alpha tensors), int8-quanto base, AdamW at 1e-4 with a linear decay, gradient
checkpointing, 1500 steps at batch 1 (two buckets need batch 1), a checkpoint every 250 steps, BF16 weights, seed 42.
Base model: the LTX-2.5 **dev** transformer (``models/training_assets.py``), the model LoRAs are trained on; the app
renders with the distilled one (and the user's INT8 remix of it).

**Result samples.** The trainer's own validation sampling renders one short silent clip
(:data:`SAMPLE_SIZE`, :data:`SAMPLE_SEED`, :func:`sample_prompt`: the trigger in a fixed neutral sentence) at step 0
and every :data:`VALIDATION_EVERY` steps, with upstream's sampling defaults (30 steps, CFG 3, STG on block 28) on the
model being trained. Step 0 is the base model exactly (a fresh LoRA's B factors are zero), the last step the trained
LoRA: the same prompt and seed, the with/without pair of the Cast's result view. The result is saved with the LoRA.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

RECIPE_ID = "identity-v1"
BASE_MODEL_LABEL = "LTX-2.5 dev"  # iatdn.base_model of every trained LoRA
TARGET_MODULES = ("attn1.to_k", "attn1.to_q", "attn1.to_v", "attn1.to_out.0",
                  "attn2.to_k", "attn2.to_q", "attn2.to_v", "attn2.to_out.0")  # fmt: skip
RANK = 32
ALPHA = RANK
LEARNING_RATE = 1e-4
STEPS = 1500
CHECKPOINT_EVERY = 250
SEED = 42
QUANTIZATION = "int8-quanto"
BUCKETS = ((768, 448, 1), (448, 768, 1))  # [width, height, frames], as the trainer's YAML takes them
MIN_PHOTOS = 8  # cropped + captioned photos needed to train
# Measured on the target machine (RTX 5090): seconds per optimization step at the recipe's buckets and
# the fixed cost of one job (preparing, encoding, loading, saving, restarting the renderer); the UI's estimate only.
MEASURED_STEP_S = 0.625  # 0.60 s per step + a checkpoint every 250 (proof, steps 501-1500)
MEASURED_OVERHEAD_S = 80.0  # preparing, encoding, loading, saving, restarting: 71 s measured (+43 s the very first time)
GOOD_PHOTOS = 15  # below this the UI warns: identity learned from few photos is weaker
LATENTS_DIR = "latents"
# The result samples (see the module): every VALIDATION_EVERY steps and at step 0, one clip.
VALIDATION_EVERY = 500
SAMPLE_SIZE = (576, 320, 25)  # width, height, frames (1 s at 24 fps; divisible by 32, frames % 8 == 1)
SAMPLE_SEED = 42
SAMPLE_FPS = 24
SAMPLE_PROMPT = ("{trigger}, a person, looks into the camera, smiles and slowly turns their head to the side. Soft "
                 "window light, a medium close-up, the camera is still.")  # fmt: skip
# The Owner's rule ("before training, unload VRAM where possible"): what must be free when the trainer's
# process starts a phase (training/handoff.py, driver.check_handoff). VRAM: the encoding step's measured peak with the
# lean caption encoding (C2a R0b: 27.5 GiB reserved) + its CUDA context (~0.5 GiB); the training step's (L1b: 25.5 GiB
# reserved) is lower. Host RAM: the 6 GiB floor + the trainer's working set (L1b: 2.6 GiB peak), rounded up.
HANDOFF_VRAM_FREE_GIB = 28.0
HANDOFF_HOST_FREE_GIB = 9.0
# What Windows must still be able to commit (RAM plus the page file) when the trainer's process starts a phase (#72).
# DERIVED, NOT MEASURED for this trainer: Windows charges a process's card memory to commit too, so the rise is taken as
# the card memory above (28.0) plus the trainer's host working set (2.6), 30.6 GiB, with host_memory's margin and the
# 6 GiB floor. (The picture trainer, whose rise was measured, rose by 28.0 GiB against its 17.4 of card memory and
# 10.0 of working set: the same sum, within 0.6 GiB.)
HANDOFF_COMMIT_FREE_GIB = 37.3


@dataclass(frozen=True)
class Paths:
    """Where one job's training files live (its work folder under the state's ``training\\jobs``)."""

    job_dir: Path
    model_path: Path  # the dev transformer
    text_encoder_path: Path  # the packed Gemma text encoder (with the projection)
    video_vae_path: Path  # the conv video VAE (holds the encoder)

    @property
    def dataset_file(self) -> Path:
        return self.job_dir / "dataset.json"

    @property
    def precomputed_dir(self) -> Path:
        return self.job_dir / "precomputed"

    @property
    def output_dir(self) -> Path:
        return self.job_dir / "out"

    @property
    def config_file(self) -> Path:
        return self.job_dir / "config.json"

    @property
    def events_file(self) -> Path:
        return self.job_dir / "events.jsonl"


def recipe_summary(steps: int = STEPS) -> dict[str, Any]:
    """The recipe as recorded in a trained LoRA's metadata and the job record."""
    return {"id": RECIPE_ID, "rank": RANK, "alpha": ALPHA, "targets": list(TARGET_MODULES), "lr": LEARNING_RATE,
            "scheduler": "linear", "optimizer": "adamw", "quantization": QUANTIZATION, "steps": steps,
            "batch_size": 1, "seed": SEED, "buckets": [list(b) for b in BUCKETS]}  # fmt: skip


def trainer_config(paths: Paths, trigger: str, *, steps: int = STEPS, checkpoint_every: int = CHECKPOINT_EVERY) -> dict[str, Any]:
    """The ``LtxTrainerConfig`` dict (the trainer's YAML layout) for one job."""
    if not trigger.strip():
        raise ValueError("a trigger is required")
    if steps < 1 or checkpoint_every < 1:
        raise ValueError("steps and the checkpoint interval are positive")
    return {
        "training_strategy": {
            "name": "flexible",
            "model": {
                "model_path": str(paths.model_path),
                "text_encoder_path": str(paths.text_encoder_path),
                "video_vae_path": str(paths.video_vae_path),
                "load_text_encoder_in_8bit": False,  # bitsandbytes is Linux-only
            },
            "training_mode": "lora",
            "lora": {"rank": RANK, "alpha": ALPHA, "dropout": 0.0, "target_modules": list(TARGET_MODULES)},
            "quantization": QUANTIZATION,
            "data": {
                "dataset_file": str(paths.dataset_file),
                "preprocessed_data_root": str(paths.precomputed_dir),
                "resolution_buckets": [list(b) for b in BUCKETS],
                "lora_trigger": trigger,
                "num_dataloader_workers": 0,  # Windows: no worker processes
                "encode_num_workers": 0,
                "skip_audio": True,
            },
            "video": {"is_generated": True, "latents_dir": LATENTS_DIR, "conditions": []},
            "optimizer": {"learning_rate": LEARNING_RATE, "optimizer_type": "adamw", "scheduler_type": "linear",
                          "scheduler_params": {}, "gradient_checkpointing": True},  # fmt: skip
            "validation": {
                "samples": [{"prompt": sample_prompt(trigger)}],
                "video_dims": list(SAMPLE_SIZE),
                "frame_rate": float(SAMPLE_FPS),
                "seed": SAMPLE_SEED,
                "generate_audio": False,
            },
        },
        "optimization": {"steps": steps, "batch_size": 1, "gradient_accumulation_steps": 1, "max_grad_norm": 1.0,
                         "mixed_precision_mode": "bf16"},  # fmt: skip
        "validation": {"interval": min(VALIDATION_EVERY, steps), "skip_initial_validation": False},
        "checkpoints": {"interval": checkpoint_every, "keep_last_n": -1, "precision": "bfloat16",
                        "save_training_state": "off"},  # fmt: skip
        "wandb": {"enabled": False},
        "seed": SEED,
        "output_dir": str(paths.output_dir),
    }


def sample_prompt(trigger: str) -> str:
    """The result samples' prompt for an actor's trigger."""
    return SAMPLE_PROMPT.format(trigger=trigger.strip())


def dataset_rows(items: list[tuple[str, str]]) -> list[dict[str, str]]:
    """The trainer's dataset.json rows: ``video`` (a still's path) and ``caption`` (without the trigger)."""
    return [{"video": path, "caption": caption} for path, caption in items]
