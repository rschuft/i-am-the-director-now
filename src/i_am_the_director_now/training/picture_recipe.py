"""The picture LoRA recipe (W87): an actor's identity LoRA for the image model, FLUX.2 [klein] 4B. Pure values and
functions (no I/O but reading the components lock, no torch).

**The trainer.** diffusers' ``examples/dreambooth/train_dreambooth_lora_flux2_klein.py`` at the commit of
``components.lock.toml`` ``[picture_trainer]`` (:func:`script_pin`), run unchanged in the training venv by
``training/picture_driver.py``. It trains on the klein **base** 4B transformer (``downloaded\\image\\flux2-klein-4b\\
training\\transformer``, ``models.layout.image_training_dir``); the app renders with the installed distilled model, whose
text encoder, VAE, tokenizer and scheduler the training also uses (the same files as the base repository's).

**Recipe** ``picture-identity-v1`` (one recipe, no search): the script's default LoRA targets (its single-block targets
name blocks 0-23; klein 4B has 20, and PEFT leaves the absent names out), rank 32, alpha 32, AdamW at 1e-4 with a
constant schedule, batch 1, BF16, gradient checkpointing, cached latents, 1000 steps, seed 42, and the two buckets of one
megapixel the training pictures are cut at (1344x784 and 784x1344, height,width in the script's own order). Each picture
has its own caption, ``"<trigger> " + caption``. Never ``--push_to_hub``, no hub token or repository, no validation by
the script (:func:`script_args`; the driver refuses any of them again).

**Needs.** The picture trainer's own, measured (:data:`HANDOFF_VRAM_FREE_GIB`, :data:`HANDOFF_HOST_FREE_GIB`): less card
memory than the video part (18 GiB against 28), more host RAM (17 GiB against 9).
"""

from __future__ import annotations

import json
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

RECIPE_ID = "picture-identity-v1"
BASE_MODEL_LABEL = "FLUX.2 [klein] base 4B"  # iatdn.base_model of every trained picture LoRA
RANK = 32
ALPHA = 32
LEARNING_RATE = 1e-4
SCHEDULER = "constant"
STEPS = 1000
SEED = 42
BATCH_SIZE = 1
PRECISION = "bf16"
SIZES = ((1344, 784), (784, 1344))  # width, height: one megapixel, the 12:7 of the Cast's crops
IMAGE_COLUMN, CAPTION_COLUMN = "image", "text"  # the pictures file's columns (the driver's ``datasets`` stand-in)
# The script's arguments that reach the Hugging Face Hub or validate inside the script: never given (the driver also
# refuses a parse that sets any of them).
HUB_ARGUMENTS = ("--push_to_hub", "--hub_token", "--hub_model_id")
VALIDATION_ARGUMENTS = ("--validation_prompt", "--final_validation_prompt")
# What must be free when the picture trainer's process starts (the driver's hand-off check, before anything loads),
# measured on the RTX 5090 for the whole recipe (1000 steps, the two buckets, cached latents, 10 pictures). VRAM: the
# card's device-wide peak less what was in use before (19,256 - 1,427 MiB = 17.4 GiB: torch's 16.8 GiB reserved plus
# its CUDA context), rounded up. Host RAM: the 6 GiB floor + the largest fall in RAM available during the run
# (45.1 -> 34.2 GiB; the process's working set peaked at 10.0 GiB), rounded up. Commit (#72): it rose by 28.0 GiB at its
# peak (Windows charges card memory to commit too): that with host_memory's margin (28.7) and the 6 GiB floor.
HANDOFF_VRAM_FREE_GIB = 18.0
HANDOFF_HOST_FREE_GIB = 17.0
HANDOFF_COMMIT_FREE_GIB = 34.7
# The paused note's estimate only (RTX 5090): the median step of the whole recipe (1.234 s), and the rest of the part:
# the trainer's own start and save (18 s in the 1252 s run) plus the background step, the probe and the pair's two
# pictures (each loads the image model), about a minute; not a measured sum.
MEASURED_STEP_S = 1.234
MEASURED_OVERHEAD_S = 90.0


@dataclass(frozen=True)
class ScriptPin:
    """The trainer script's pin (``components.lock.toml`` ``[picture_trainer]``)."""

    repository: str
    commit: str
    path: str
    bytes: int
    sha256: str
    install_dir: str

    @property
    def url(self) -> str:
        """Where the pinned bytes are fetched from (GitHub's raw file at the commit)."""
        owner_repo = self.repository.removeprefix("https://github.com/").removesuffix(".git")
        return f"https://raw.githubusercontent.com/{owner_repo}/{self.commit}/{self.path}"

    @property
    def file_name(self) -> str:
        return self.path.rsplit("/", 1)[-1]


def script_pin(components_lock: Path) -> ScriptPin:
    """The trainer script's pin from the components lock (``KeyError`` / ``ValueError`` when it is incomplete)."""
    lock = tomllib.loads(Path(components_lock).read_text(encoding="utf-8"))
    pin = lock["picture_trainer"]
    found = ScriptPin(str(pin["repository"]), str(pin["commit"]), str(pin["path"]), int(pin["bytes"]),
                      str(pin["sha256"]).lower(), str(pin["install_dir"]))  # fmt: skip
    if len(found.commit) != 40 or len(found.sha256) != 64:
        raise ValueError("the picture trainer's pin needs a full commit and a SHA-256")
    return found


def trainer_label(pin: ScriptPin) -> str:
    """``iatdn.trainer`` of a picture LoRA: the script and its commit."""
    return f"diffusers {pin.path} @ {pin.commit[:12]}"


def script_file(repo_root: Path, pin: ScriptPin) -> Path:
    """Where the pinned script is kept in a checkout: ``<install_dir>\\<commit>\\<file name>``."""
    return Path(repo_root).joinpath(*pin.install_dir.split("/"), pin.commit, pin.file_name)


def buckets_argument() -> str:
    """The script's ``--aspect_ratio_buckets``: ``height,width`` pairs joined by ``;``."""
    return ";".join(f"{h},{w}" for w, h in SIZES)


def pictures_rows(items: Sequence[tuple[str, str]], trigger: str) -> list[dict[str, str]]:
    """The pictures file's rows: each picture's path and its caption with the actor's trigger first."""
    if not trigger.strip():
        raise ValueError("a trigger is required")
    return [{IMAGE_COLUMN: str(path), CAPTION_COLUMN: f"{trigger.strip()} {caption.strip()}".strip()}
            for path, caption in items]  # fmt: skip


def script_args(*, model: Path, pictures: Path, output_dir: Path, trigger: str, steps: int = STEPS) -> list[str]:
    """The script's command line for one job: the installed model folder (tokenizer, scheduler, VAE, text encoder; the
    driver loads the base transformer in place of the installed one), the pictures file, the recipe."""
    if steps < 1:
        raise ValueError("steps are positive")
    if not trigger.strip():
        raise ValueError("a trigger is required")
    return [
        "--pretrained_model_name_or_path", str(model),
        "--dataset_name", str(pictures),
        "--image_column", IMAGE_COLUMN,
        "--caption_column", CAPTION_COLUMN,
        "--instance_prompt", trigger.strip(),  # a picture without a caption gets the trigger alone
        "--output_dir", str(output_dir),
        "--rank", str(RANK),
        "--lora_alpha", str(ALPHA),
        "--learning_rate", repr(LEARNING_RATE),
        "--lr_scheduler", SCHEDULER,  # constant: diffusers' get_scheduler ignores the script's warm-up steps for it
        "--optimizer", "AdamW",
        "--train_batch_size", str(BATCH_SIZE),
        "--gradient_accumulation_steps", "1",
        "--mixed_precision", PRECISION,
        "--gradient_checkpointing",
        "--cache_latents",
        "--max_train_steps", str(steps),
        "--checkpointing_steps", str(steps + 1),  # no intermediate state is saved
        "--seed", str(SEED),
        "--use_aspect_ratio_buckets",
        "--aspect_ratio_buckets", buckets_argument(),
        "--dataloader_num_workers", "0",  # Windows: no worker processes
    ]


def recipe_summary(steps: int = STEPS) -> dict[str, Any]:
    """The recipe as recorded in a trained picture LoRA's metadata and the job record."""
    return {"id": RECIPE_ID, "rank": RANK, "alpha": ALPHA, "targets": "the script's default", "lr": LEARNING_RATE,
            "scheduler": SCHEDULER, "optimizer": "adamw", "precision": PRECISION, "steps": steps,
            "batch_size": BATCH_SIZE, "seed": SEED, "sizes": [list(s) for s in SIZES]}  # fmt: skip


def write_job(folder: Path, *, script: Path, model: Path, base_transformer: Path, items: Sequence[tuple[str, str]],
              trigger: str, steps: int = STEPS) -> Path:  # fmt: skip
    """Write one job's ``pictures.json`` and ``config.json`` (what the driver's ``train`` reads) into ``folder``;
    returns the config file."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    pictures = folder / "pictures.json"
    pictures.write_text(json.dumps({"rows": pictures_rows(items, trigger)}, indent=1) + "\n", encoding="utf-8")
    config = {"script": str(script), "model": str(model), "base_transformer": str(base_transformer),
              "args": script_args(model=model, pictures=pictures, output_dir=folder / "out", trigger=trigger,
                                  steps=steps)}  # fmt: skip
    path = folder / "config.json"
    path.write_text(json.dumps(config, indent=1) + "\n", encoding="utf-8")
    return path


def read_pictures(path: Path) -> list[Mapping[str, str]]:
    """The rows of a pictures file (:func:`write_job`)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = data.get("rows") if isinstance(data, dict) else None
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{Path(path).name} holds no pictures")
    return rows
