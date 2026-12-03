"""The picture LoRA part's fakes (W87, #26): the picture driver's and the image driver's processes as
``training_fakes.FakeChild`` scripts, and the part's tools (``jobs.PictureTools``) without a model, a GPU or a download.
No relative imports: the browser contract loads this file by path."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from i_am_the_director_now.models.formats import read_safetensors_header
from i_am_the_director_now.training import jobs, picture_assets

try:  # in the unit tests' package, or loaded by path beside it (the browser contract loads training_fakes first)
    from .training_fakes import train_ok, write_safetensors
except ImportError:
    from training_fakes import train_ok, write_safetensors  # type: ignore[no-redef]

PICTURE_TARGETS = ("single_transformer_blocks.0.attn.to_q", "single_transformer_blocks.0.attn.to_k")
SHAPE = (20, 3072)  # klein 4B's (blocks, width), as its config says
PAIR_SHADES = {"without": (90, 90, 90), "with": (200, 120, 80)}


def _arg(args: list[str], name: str) -> str:
    return args[args.index(name) + 1]


def picture_tensors(rank: int = 2) -> dict[str, tuple[str, tuple[int, ...]]]:
    out = {}
    for t in PICTURE_TARGETS:
        out[f"transformer.{t}.lora_A.weight"] = ("BF16", (rank, 8))
        out[f"transformer.{t}.lora_B.weight"] = ("BF16", (8, rank))
    return out


def picture_train(child: Any, *, every_step: Any = None) -> None:
    """The picture driver's ``train``: its hand-off check, the start of training, each step (``every_step(child, step)``
    first), the LoRA file the script saves, ``done``."""
    args = list(child.config["args"])
    total = int(_arg(args, "--max_train_steps"))
    child.emit("handoff", phase="train", vram_free_gib=30.4, vram_total_gib=31.8, host_avail_gib=39.8,
               commit_avail_gib=80.0, need_vram_gib=18.0, need_host_gib=17.0, need_commit_gib=34.7, ok=True)  # fmt: skip
    child.emit("phase", phase="load", host_avail_gib=39.5)
    child.emit("phase", phase="train", total=total, vram_peak_gib=16.6)
    for step in range(1, total + 1):
        if every_step is not None:
            every_step(child, step)
        child.emit("step", step=step, total=total, loss=0.6 - step / 1000, step_s=1.2)
    weights = Path(_arg(args, "--output_dir")) / "pytorch_lora_weights.safetensors"
    write_safetensors(weights, picture_tensors())
    child.emit("done", checkpoint=str(weights), step=total)
    child.exit(0)


def render(child: Any, *, fail: bool = False) -> None:
    """The image driver's ``render``: each view's picture at its size (a flat shade: with the LoRA another one)."""
    from PIL import Image

    if fail:
        child.exit(1)
        return
    shade = PAIR_SHADES["with" if child.config.get("loras") else "without"]
    for view in child.config["views"]:
        Image.new("RGB", (int(view["width"]), int(view["height"])), shade).save(view["output"], format="PNG")
        child.emit("view_done", view=view["kind"], seed=view["seed"])
    child.emit("done", s=1.0)
    child.exit(0)


def is_picture_train(child: Any) -> bool:
    return child.command == "train" and "args" in child.config


def is_render(child: Any) -> bool:
    return child.command == "render"


def train_both(child: Any) -> None:
    """Every driver command of a press: the video LoRA's (``training_fakes.train_ok``), the picture LoRA's, the pair."""
    if is_picture_train(child):
        picture_train(child)
    elif is_render(child):
        render(child)
    else:
        train_ok(child)


def tools(root: Path, *, calls: list[str] | None = None) -> jobs.PictureTools:
    """The picture part's tools on files under ``root``: the assets (each call recorded as ``assets``), the export's check
    by the LoRA's header (as ``imagegen/actor_loras.read`` reads it), the image model's stand-in, the shape."""
    root = Path(root)
    seen = calls if calls is not None else []
    model = root / "downloaded" / "image" / "flux2-klein-4b"
    base = model / "training" / "transformer"
    script = root / "tools" / "picture-trainer" / ("0" * 40) / "train_dreambooth_lora_flux2_klein.py"

    def assets(settings: Any) -> picture_assets.PictureAssets:
        seen.append("assets")
        return picture_assets.PictureAssets(model, base, script)

    def check(settings: Any, folder: Path, actor_id: str, name: str, lora_id: str) -> dict[str, Any]:
        file = Path(folder) / lora_id / f"{lora_id}.safetensors"
        meta = read_safetensors_header(file).metadata
        if meta.get("iatdn.kind") != "identity" or meta.get("iatdn.actor_id") != actor_id:
            raise jobs.TrainingFailed("the saved picture LoRA did not pass the app's checks (made up); train it again")
        return {"id": lora_id, "role": "identity", "path": str(file), "strength": 1.0, "alpha": 2.0, "sha256": None,
                "revision": None, "use": "generate"}  # fmt: skip

    def image_model(settings: Any) -> tuple[dict[str, Any], dict[str, Any]]:
        return ({"id": "flux2-klein-4b", "family": "flux2-klein", "layout": "diffusers", "path": str(model)},
                {"steps": 4, "guidance": 1.0, "scheduler_from": "the model folder"})  # fmt: skip

    return jobs.PictureTools(assets, check, image_model, lambda path: SHAPE)


def result(settings: Any, lora_id: str) -> dict[str, Any] | None:
    path = Path(settings.training_dir) / "results" / lora_id / "result.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
