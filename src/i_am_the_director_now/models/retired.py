"""Retired model files the app deletes at its start (post-S13 W37), at their exact known places only (stdlib only).

The Owner, 2026-11-29: "Remove ingredients and the reference sheet maker, if Qwen image-edit isn't used any more that
can also be removed". The models only those features used are no longer part of the app: the three Qwen-Image-Edit
downloads (the model, its Multiple-Angles camera LoRA and its Lightning LoRAs: the reference sheet maker's) and
Lightricks' LTX-2.5 IC-LoRA Ingredients (identity hold's second mechanism, I7). Their files are recorded here, each by
its exact place under ``.local\\models`` and its exact size, as ``models.lock.json`` had them at e756056 (the Qwen
bundles' and the Ingredients download's targets under ``downloaded\\``), plus the place I7 installed the Ingredients
LoRA by hand (``overrides\\lora\\ic-lora-ingredients\\``, U5's layout; L7 moved it into the downloaded tree).

**The rule** (:func:`remove_retired`): a file is deleted only when it is at that exact place, a plain file (no link, no
junction on the way) and exactly that size; a file of another size is kept, a missing one is nothing to do. Then the
folders those downloads made are removed, deepest first, each by a plain ``rmdir`` that fails when the folder is not
empty (it is then kept). Nothing is ever listed, globbed or walked, and nothing else under ``.local\\models`` is
touched: what the Owner put there himself, a Hugging Face download record beside a file, or any other model stays.

The result is one log line at the start and a note in Settings > Storage (:func:`notices`) naming what was removed and
what was kept, and why.
"""

from __future__ import annotations

import os
import stat
from dataclasses import dataclass, field
from pathlib import Path

QWEN = "downloaded/image/qwen-image-edit-2511"
QWEN_ANGLES = f"{QWEN}/lora/multiple-angles"
QWEN_LIGHTNING = f"{QWEN}/lora/lightning"
INGREDIENTS = "downloaded/video/ltx-2.5/lora/ic-lora-ingredients"
INGREDIENTS_I7 = "overrides/lora/ic-lora-ingredients"  # where I7 installed it by hand (the old LoRA slot layout)
INGREDIENTS_FILE = "ltx-2.5-22b-ic-lora-ingredients-0.9.safetensors"

# (place relative to .local\models, exact size in bytes): models.lock.json at e756056.
RETIRED_FILES: tuple[tuple[str, int], ...] = (
    (f"{QWEN}/README.md", 7179),
    (f"{QWEN}/model_index.json", 516),
    (f"{QWEN}/processor/added_tokens.json", 605),
    (f"{QWEN}/processor/chat_template.jinja", 1017),
    (f"{QWEN}/processor/merges.txt", 1671853),
    (f"{QWEN}/processor/preprocessor_config.json", 826),
    (f"{QWEN}/processor/special_tokens_map.json", 613),
    (f"{QWEN}/processor/tokenizer.json", 11421896),
    (f"{QWEN}/processor/tokenizer_config.json", 4727),
    (f"{QWEN}/processor/video_preprocessor_config.json", 910),
    (f"{QWEN}/processor/vocab.json", 2776833),
    (f"{QWEN}/scheduler/scheduler_config.json", 485),
    (f"{QWEN}/text_encoder/config.json", 3146),
    (f"{QWEN}/text_encoder/generation_config.json", 244),
    (f"{QWEN}/text_encoder/model-00001-of-00004.safetensors", 4968243304),
    (f"{QWEN}/text_encoder/model-00002-of-00004.safetensors", 4991495816),
    (f"{QWEN}/text_encoder/model-00003-of-00004.safetensors", 4932751040),
    (f"{QWEN}/text_encoder/model-00004-of-00004.safetensors", 1691924384),
    (f"{QWEN}/text_encoder/model.safetensors.index.json", 57655),
    (f"{QWEN}/tokenizer/added_tokens.json", 605),
    (f"{QWEN}/tokenizer/chat_template.jinja", 2427),
    (f"{QWEN}/tokenizer/merges.txt", 1671853),
    (f"{QWEN}/tokenizer/special_tokens_map.json", 613),
    (f"{QWEN}/tokenizer/tokenizer_config.json", 4686),
    (f"{QWEN}/tokenizer/vocab.json", 3383407),
    (f"{QWEN}/transformer/config.json", 362),
    (f"{QWEN}/transformer/diffusion_pytorch_model-00001-of-00005.safetensors", 9973578592),
    (f"{QWEN}/transformer/diffusion_pytorch_model-00002-of-00005.safetensors", 9987326072),
    (f"{QWEN}/transformer/diffusion_pytorch_model-00003-of-00005.safetensors", 9987307440),
    (f"{QWEN}/transformer/diffusion_pytorch_model-00004-of-00005.safetensors", 9930685712),
    (f"{QWEN}/transformer/diffusion_pytorch_model-00005-of-00005.safetensors", 982130472),
    (f"{QWEN}/transformer/diffusion_pytorch_model.safetensors.index.json", 198887),
    (f"{QWEN}/vae/config.json", 730),
    (f"{QWEN}/vae/diffusion_pytorch_model.safetensors", 253806966),
    (f"{QWEN_ANGLES}/README.md", 11343),
    (f"{QWEN_ANGLES}/qwen-image-edit-2511-multiple-angles-lora.safetensors", 295140688),
    (f"{QWEN_LIGHTNING}/Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors", 849608296),
    (f"{QWEN_LIGHTNING}/Qwen-Image-Edit-2511-Lightning-8steps-V1.0-bf16.safetensors", 849608296),
    (f"{QWEN_LIGHTNING}/README.md", 2679),
    (f"{INGREDIENTS}/{INGREDIENTS_FILE}", 1308787472),
    (f"{INGREDIENTS_I7}/{INGREDIENTS_FILE}", 1308787472),
)
# The folders those downloads made, deepest first (a parent after its children). Never a folder another model shares
# (``downloaded\video\ltx-2.5\lora\``, ``overrides\lora\``).
RETIRED_FOLDERS: tuple[str, ...] = (
    QWEN_ANGLES, QWEN_LIGHTNING, f"{QWEN}/lora", f"{QWEN}/processor", f"{QWEN}/scheduler", f"{QWEN}/text_encoder",
    f"{QWEN}/tokenizer", f"{QWEN}/transformer", f"{QWEN}/vae", QWEN, INGREDIENTS, INGREDIENTS_I7,
)  # fmt: skip


@dataclass
class Removal:
    """What :func:`remove_retired` did (places relative to ``.local\\models``, as the Owner sees them)."""

    removed: list[tuple[str, int]] = field(default_factory=list)  # (place, bytes)
    kept: list[tuple[str, str]] = field(default_factory=list)  # (place, why): a file not removed
    folders_removed: list[str] = field(default_factory=list)
    folders_kept: list[str] = field(default_factory=list)  # a folder that was not empty (or could not be removed)

    @property
    def freed(self) -> int:
        return sum(size for _, size in self.removed)

    def summary(self) -> str:
        """The one plain line for the log and Settings > Storage; empty when nothing was removed or kept (every start
        after the one that removed them: a folder left over is mentioned only with the removal itself)."""
        if not (self.removed or self.kept or self.folders_removed):
            return ""
        parts = []
        if self.removed:
            parts.append(f"removed {len(self.removed)} retired model file(s), {_gib(self.freed)}: "
                         + ", ".join(shown(p) for p, _ in self.removed))  # fmt: skip
        if self.folders_removed:
            parts.append("removed the emptied folder(s) " + ", ".join(shown(p) for p in self.folders_removed))
        if self.kept:
            parts.append("kept " + "; ".join(f"{shown(p)} ({why})" for p, why in self.kept))
        if self.folders_kept:
            parts.append("kept the folder(s) " + ", ".join(shown(p) for p in self.folders_kept)
                         + " (not empty: something else is in them)")  # fmt: skip
        return ("Ingredients and the Qwen image-edit models were removed from the app: " + "; ".join(parts) + "."
                if parts else "")  # fmt: skip


def shown(place: str) -> str:
    return ".local\\models\\" + place.replace("/", "\\")


def _gib(n: int) -> str:
    return f"{n / 2**30:.1f} GiB" if n >= 2**30 / 10 else f"{n} bytes"


def _plain_dirs_on_the_way(root: Path, place: str) -> bool:
    """Every folder from ``root`` down to ``place``'s parent is a plain folder (no link, no junction): stat-ed one by
    one, never listed. False when one is missing, a link or a junction (nothing is then deleted there)."""
    here = Path(root)
    for part in Path(place).parts[:-1]:
        here = here / part
        try:
            info = os.lstat(here)
        except OSError:
            return False
        if stat.S_ISLNK(info.st_mode) or here.is_junction() or not stat.S_ISDIR(info.st_mode):
            return False
    return True


def remove_retired(models_root: Path) -> Removal:
    """Delete the retired model files at their exact places and the emptied folders (see the module). ``models_root``:
    ``.local\\models`` (``models.layout.models_root``)."""
    root = Path(models_root)
    out = Removal()
    for place, size in RETIRED_FILES:
        path = root / place
        try:
            info = os.lstat(path)
        except FileNotFoundError:
            continue  # nothing to do
        except OSError as exc:
            out.kept.append((place, f"it could not be read: {type(exc).__name__}"))
            continue
        if not stat.S_ISREG(info.st_mode) or path.is_junction():
            out.kept.append((place, "not a plain file"))
            continue
        if info.st_size != size:
            out.kept.append((place, f"{info.st_size} bytes, not the retired file's {size}"))
            continue
        if not _plain_dirs_on_the_way(root, place):
            out.kept.append((place, "a folder on the way is a link or a junction"))
            continue
        try:
            path.unlink()
        except OSError as exc:
            out.kept.append((place, f"it could not be deleted: {type(exc).__name__}"))
            continue
        out.removed.append((place, size))
    for place in RETIRED_FOLDERS:
        path = root / place
        try:
            info = os.lstat(path)
        except OSError:
            continue  # no such folder: nothing to do
        if not stat.S_ISDIR(info.st_mode) or stat.S_ISLNK(info.st_mode) or path.is_junction():
            continue  # never the app's folder
        if not _plain_dirs_on_the_way(root, place):
            continue
        try:
            os.rmdir(path)  # fails when it is not empty: nothing is listed to find out
        except OSError:
            out.folders_kept.append(place)
            continue
        out.folders_removed.append(place)
    return out


_last: list[str] = []  # this process's notes for Settings > Storage


def remember(note: str) -> None:
    """Keep ``note`` (a removal's :meth:`Removal.summary`) for Settings > Storage for this launch."""
    if note and note not in _last:
        _last.append(note)


def notices() -> list[str]:
    """What this launch's start removed (or kept) of the retired files: Settings > Storage's notes."""
    return list(_last)
