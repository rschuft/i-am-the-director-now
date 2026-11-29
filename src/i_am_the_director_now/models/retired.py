"""Retired model files the app deletes at its start (post-S13 W37, W37b), at their exact known places only.

The Owner, 2026-11-29: "Remove ingredients and the reference sheet maker, if Qwen image-edit isn't used any more that
can also be removed". The models only those features used are no longer part of the app: the three Qwen-Image-Edit
downloads (the model, its Multiple-Angles camera LoRA and its Lightning LoRAs: the reference sheet maker's) and
Lightricks' LTX-2.5 IC-LoRA Ingredients (identity hold's second mechanism, I7). After the app's next start nothing of
them is left: no file, no download record, no folder, no Settings row.

**What is known, by exact name.** Each retired download's folder under ``.local\\models`` (``downloaded\\`` as
``models.lock.json`` placed them at e756056, plus the place I7 installed the Ingredients LoRA by hand:
``overrides\\lora\\ic-lora-ingredients\\``, U5's layout) and, in it, every file of that repository at its pinned
revision with its size (the Hub's file listing at that revision, recorded below: the lock's files and the rest a
whole-repository download places, such as ``.gitattributes``). Beside them (W37b), the records others wrote there:

* the Hugging Face library's local-folder records (``huggingface_hub`` 1.33.0 ``_local_folder.py``, used when the app
  downloaded into the folder itself, before W11 put a staging folder in between): per file
  ``.cache/huggingface/download/<file>.metadata`` (``get_local_download_paths``: three lines, the commit, the etag,
  a time) and its ``.lock`` (``metadata_path.with_suffix(".lock")``, empty), and per folder
  ``.cache/huggingface/.gitignore`` (``*``), ``.cache/huggingface/CACHEDIR.TAG`` (any file whose first line is the
  cache directory tag signature: the library writes ``CACHEDIR_TAG_CONTENT`` in text mode, so on Windows with CRLF,
  W37c), ``.cache/huggingface/.gitignore.lock`` (empty) and ``.cache/huggingface/trees/<revision>.json``
  (``_tree_cache.py``, a ``snapshot_download`` there: the repository's tree listing at the pinned revision, W37c);
  the app's own staging folder ``.cache/staging`` (``downloader.STAGING``, emptied by every download). Not known by
  name, so kept (and their folder named): an interrupted download's ``<hash>.<etag>.<random>.incomplete``, the
  library's ``tmp_<uuid>`` probe and a ``trees/tmp*.tmp``, all random names the library deletes itself;
* the ``manifest.toml`` I7 wrote beside the Ingredients LoRA (``kind = "reference-sheet"``, ``base_model``,
  ``strength``): deleted only when it parses and declares that kind with no key but the LoRA manifest's;
* outside the folders (:func:`forget_records`): the retired bundles' entries in ``.local\\models\\bundles.json``
  (rewritten by ``manifest.write_bundle_manifest``, the downloader's own writer; a file an entry recorded at another
  place is deleted there too, by that exact path and size) and their files' entries in ``.local\\cache\\
  model-hashes.json`` (``overrides.HashCache.forget``).

**The rule** (:func:`remove_retired`): a file is deleted only when it is at that exact place, a plain file (no link,
no junction on the way) and exactly that size (a record: exactly that form); anything else is kept and named. A
download record goes only once its file is gone. Then the folders, deepest first, each by a plain ``rmdir`` that fails
when the folder is not empty: a folder holding something the app does not know is kept and named. Nothing is ever
listed, globbed or walked, nothing else under ``.local\\models`` is touched, and a later start finishes what an
earlier one left (the big files gone, the records still there).

One log line at the start and a note in Settings > Storage (:func:`notices`) say what was removed and what was kept;
what is kept is named only on a start that removed something, so a later start with nothing to remove says nothing.
"""

from __future__ import annotations

import json
import os
import re
import stat
import tomllib
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

QWEN = "downloaded/image/qwen-image-edit-2511"
QWEN_ANGLES = f"{QWEN}/lora/multiple-angles"
QWEN_LIGHTNING = f"{QWEN}/lora/lightning"
INGREDIENTS = "downloaded/video/ltx-2.5/lora/ic-lora-ingredients"
INGREDIENTS_I7 = "overrides/lora/ic-lora-ingredients"  # where I7 installed it by hand (the old LoRA slot layout)
INGREDIENTS_FILE = "ltx-2.5-22b-ic-lora-ingredients-0.9.safetensors"
RETIRED_BUNDLES = ("qwen-image-edit-2511", "qwen-image-edit-2511-multiple-angles", "qwen-image-edit-2511-lightning",
                   "ic-lora-ingredients")  # fmt: skip  # their models.lock.json / bundles.json names at e756056

HUB_DIR = ".cache/huggingface"  # huggingface_hub _local_folder._huggingface_dir
HUB_DOWNLOAD = f"{HUB_DIR}/download"
HUB_GITIGNORE = f"{HUB_DIR}/.gitignore"  # _huggingface_dir: write_text("*")
HUB_CACHEDIR_TAG = f"{HUB_DIR}/CACHEDIR.TAG"  # _create_cachedir_tag: write_text(CACHEDIR_TAG_CONTENT), text mode
CACHEDIR_SIGNATURE = b"Signature: 8a477f597d28d172789f06886806bc55"  # the cache directory tagging spec's first line
HUB_TREES = f"{HUB_DIR}/trees"  # _tree_cache._tree_cache_path: trees/<commit>.json (snapshot_download, W37c)
HUB_EMPTY = (f"{HUB_DIR}/.gitignore.lock",)
STAGING = ".cache/staging"  # models.downloader.STAGING
LORA_MANIFEST = "manifest.toml"
LORA_MANIFEST_KEYS = frozenset({"kind", "base_model", "strength", "trigger", "source", "notes"})
RETIRED_KIND = "reference-sheet"
_RECORD_MAX = 4096  # a download record, a cache directory tag or the I7 manifest is a few lines
_TREE_MAX = 256 * 1024  # a tree listing: one JSON entry per repository file (the Lightning repository's 72: ~25 KB)
_METADATA = re.compile(rb"\A[0-9a-f]{40}\r?\n[^\r\n]+\r?\n[0-9]+(\.[0-9]+)?\r?\n?\Z")
_TREE_KEYS = frozenset({"size", "blob_id", "lfs_sha256", "lfs_size", "xet_hash"})  # _tree_cache.TreeCacheEntry.to_json

# The four repositories' files at their pinned revisions, with their sizes: the Hub's listing at that revision
# (``/api/models/<repo>/revision/<sha>?blobs=true``, read 2026-11-29; the lock's files and sizes are among them).
QWEN_REPO: tuple[tuple[str, int], ...] = (  # Qwen/Qwen-Image-Edit-2511 @ 6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9
    (".gitattributes", 1580),
    ("README.md", 7179),
    ("model_index.json", 516),
    ("processor/added_tokens.json", 605),
    ("processor/chat_template.jinja", 1017),
    ("processor/merges.txt", 1671853),
    ("processor/preprocessor_config.json", 826),
    ("processor/special_tokens_map.json", 613),
    ("processor/tokenizer.json", 11421896),
    ("processor/tokenizer_config.json", 4727),
    ("processor/video_preprocessor_config.json", 910),
    ("processor/vocab.json", 2776833),
    ("scheduler/scheduler_config.json", 485),
    ("text_encoder/config.json", 3146),
    ("text_encoder/generation_config.json", 244),
    ("text_encoder/model-00001-of-00004.safetensors", 4968243304),
    ("text_encoder/model-00002-of-00004.safetensors", 4991495816),
    ("text_encoder/model-00003-of-00004.safetensors", 4932751040),
    ("text_encoder/model-00004-of-00004.safetensors", 1691924384),
    ("text_encoder/model.safetensors.index.json", 57655),
    ("tokenizer/added_tokens.json", 605),
    ("tokenizer/chat_template.jinja", 2427),
    ("tokenizer/merges.txt", 1671853),
    ("tokenizer/special_tokens_map.json", 613),
    ("tokenizer/tokenizer_config.json", 4686),
    ("tokenizer/vocab.json", 3383407),
    ("transformer/config.json", 362),
    ("transformer/diffusion_pytorch_model-00001-of-00005.safetensors", 9973578592),
    ("transformer/diffusion_pytorch_model-00002-of-00005.safetensors", 9987326072),
    ("transformer/diffusion_pytorch_model-00003-of-00005.safetensors", 9987307440),
    ("transformer/diffusion_pytorch_model-00004-of-00005.safetensors", 9930685712),
    ("transformer/diffusion_pytorch_model-00005-of-00005.safetensors", 982130472),
    ("transformer/diffusion_pytorch_model.safetensors.index.json", 198887),
    ("vae/config.json", 730),
    ("vae/diffusion_pytorch_model.safetensors", 253806966),
)
ANGLES_REPO: tuple[tuple[str, int], ...] = (  # fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA @ e3066224ab74263f4a5b6179cd1a3b0a15577e44
    (".gitattributes", 1710),
    ("README.md", 11343),
    ("all_animations_combined.gif", 35748830),
    ("comfyui-workflow-multiple-angles.json", 28086),
    ("poses_96_animated.gif", 2912944),
    ("poses_96_distance_comparison.png", 618628),
    ("qwen-image-edit-2511-multiple-angles-lora.safetensors", 295140688),
)
LIGHTNING_REPO: tuple[tuple[str, int], ...] = (  # lightx2v/Qwen-Image-Edit-2511-Lightning @ 107d238d68b8387e32843d0b4a2e24ceb0d3ad86
    (".gitattributes", 1519),
    ("Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors", 849608296),
    ("Qwen-Image-Edit-2511-Lightning-4steps-V1.0-fp32.safetensors", 1698951104),
    ("Qwen-Image-Edit-2511-Lightning-8steps-V1.0-bf16.safetensors", 849608296),
    ("Qwen-Image-Edit-2511-Lightning-8steps-V1.0-fp32.safetensors", 1698951104),
    ("README.md", 2679),
    ("qwen_image_edit_2511_fp8_e4m3fn_scaled.safetensors", 20487870224),
    ("qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_4steps_v1.0.safetensors", 20580040288),
    ("qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_8steps_v1.0.safetensors", 20487870224),
    ("qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_comfyui_4steps_v1.0.safetensors", 20447469486),
    ("qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_split/block_0.safetensors", 340298792),
    ("qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_split/block_1.safetensors", 340298792),
    ("qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_split/block_10.safetensors", 340298832),
    ("qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_split/block_11.safetensors", 340298832),
    ("qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_split/block_12.safetensors", 340298832),
    ("qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_split/block_13.safetensors", 340298832),
    ("qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_split/block_14.safetensors", 340298832),
    ("qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_split/block_15.safetensors", 340298832),
    ("qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_split/block_16.safetensors", 340298832),
    ("qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_split/block_17.safetensors", 340298832),
    ("qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_split/block_18.safetensors", 340298832),
    ("qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_split/block_19.safetensors", 340298832),
    ("qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_split/block_2.safetensors", 340298792),
    ("qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_split/block_20.safetensors", 340298832),
    ("qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_split/block_21.safetensors", 340298832),
    ("qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_split/block_22.safetensors", 340298832),
    ("qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_split/block_23.safetensors", 340298832),
    ("qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_split/block_24.safetensors", 340298832),
    ("qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_split/block_25.safetensors", 340298832),
    ("qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_split/block_26.safetensors", 340298832),
    ("qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_split/block_27.safetensors", 340298832),
    ("qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_split/block_28.safetensors", 340298832),
    ("qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_split/block_29.safetensors", 340298832),
    ("qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_split/block_3.safetensors", 340298792),
    ("qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_split/block_30.safetensors", 340298832),
    ("qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_split/block_31.safetensors", 340298832),
    ("qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_split/block_32.safetensors", 340298832),
    ("qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_split/block_33.safetensors", 340298832),
    ("qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_split/block_34.safetensors", 340298832),
    ("qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_split/block_35.safetensors", 340298832),
    ("qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_split/block_36.safetensors", 340298832),
    ("qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_split/block_37.safetensors", 340298832),
    ("qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_split/block_38.safetensors", 340298832),
    ("qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_split/block_39.safetensors", 340298832),
    ("qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_split/block_4.safetensors", 340298792),
    ("qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_split/block_40.safetensors", 340298832),
    ("qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_split/block_41.safetensors", 340298832),
    ("qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_split/block_42.safetensors", 340298832),
    ("qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_split/block_43.safetensors", 340298832),
    ("qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_split/block_44.safetensors", 340298832),
    ("qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_split/block_45.safetensors", 340298832),
    ("qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_split/block_46.safetensors", 340298832),
    ("qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_split/block_47.safetensors", 340298832),
    ("qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_split/block_48.safetensors", 340298832),
    ("qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_split/block_49.safetensors", 340298832),
    ("qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_split/block_5.safetensors", 340298792),
    ("qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_split/block_50.safetensors", 340298832),
    ("qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_split/block_51.safetensors", 340298832),
    ("qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_split/block_52.safetensors", 340298832),
    ("qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_split/block_53.safetensors", 340298832),
    ("qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_split/block_54.safetensors", 340298832),
    ("qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_split/block_55.safetensors", 340298832),
    ("qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_split/block_56.safetensors", 340298832),
    ("qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_split/block_57.safetensors", 340298832),
    ("qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_split/block_58.safetensors", 340298832),
    ("qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_split/block_59.safetensors", 340298832),
    ("qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_split/block_6.safetensors", 340298792),
    ("qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_split/block_7.safetensors", 340298792),
    ("qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_split/block_8.safetensors", 340298792),
    ("qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_split/block_9.safetensors", 340298792),
    ("qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_split/diffusion_pytorch_model.safetensors.index.json", 207389),
    ("qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_split/non_block.safetensors", 162094552),
)
INGREDIENTS_REPO: tuple[tuple[str, int], ...] = (  # Lightricks/LTX-2.5-22b-IC-LoRA-Ingredients @ 5f83f6f7e5e6cd6eadfade02a57f03b9212d6434
    (".gitattributes", 1927),
    ("README.md", 25645),
    ("examples/ingredients_lora_1.mp4", 7995820),
    ("examples/ingredients_lora_2.mp4", 4431934),
    ("examples/ingredients_lora_3.mp4", 5451915),
    ("examples/ingredients_lora_4.mp4", 4972166),
    ("examples/ingredients_lora_5.mp4", 8624392),
    ("examples/ingredients_lora_6.mp4", 12795121),
    ("ltx-2.5-22b-ic-lora-ingredients-0.9.safetensors", 1308787472),
)


# Each retired download's folder (relative to .local\models) and its repository's files at the pinned revision.
RETIRED_REPOS: tuple[tuple[str, tuple[tuple[str, int], ...]], ...] = (
    (QWEN, QWEN_REPO), (QWEN_ANGLES, ANGLES_REPO), (QWEN_LIGHTNING, LIGHTNING_REPO), (INGREDIENTS, INGREDIENTS_REPO),
    (INGREDIENTS_I7, INGREDIENTS_REPO),
)  # fmt: skip
# Each folder's pinned revision (the tables' revisions above): the name of the library's tree listing there.
RETIRED_REVISIONS: dict[str, str] = {
    QWEN: "6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9", QWEN_ANGLES: "e3066224ab74263f4a5b6179cd1a3b0a15577e44",
    QWEN_LIGHTNING: "107d238d68b8387e32843d0b4a2e24ceb0d3ad86", INGREDIENTS: "5f83f6f7e5e6cd6eadfade02a57f03b9212d6434",
    INGREDIENTS_I7: "5f83f6f7e5e6cd6eadfade02a57f03b9212d6434",
}  # fmt: skip
# The files models.lock.json had for the four bundles at e756056 (each one of the repositories' files above).
LOCKED = frozenset({
    *(f"{QWEN}/{name}" for name, _ in QWEN_REPO if name != ".gitattributes"),
    f"{QWEN_ANGLES}/README.md", f"{QWEN_ANGLES}/qwen-image-edit-2511-multiple-angles-lora.safetensors",
    f"{QWEN_LIGHTNING}/Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors",
    f"{QWEN_LIGHTNING}/Qwen-Image-Edit-2511-Lightning-8steps-V1.0-bf16.safetensors", f"{QWEN_LIGHTNING}/README.md",
    f"{INGREDIENTS}/{INGREDIENTS_FILE}",
})  # fmt: skip
# (place relative to .local\models, exact size in bytes): every retired file the app may find.
RETIRED_FILES: tuple[tuple[str, int], ...] = tuple((f"{folder}/{name}", size) for folder, files in RETIRED_REPOS
                                                   for name, size in files)  # fmt: skip


def _folders() -> tuple[str, ...]:
    """The folders the retired downloads and their records made, deepest first (a parent after its children). Never
    a folder another model shares (``downloaded\\image\\``, ``downloaded\\video\\ltx-2.5\\lora\\``, ``overrides\\
    lora\\``)."""
    found: set[str] = {f"{QWEN}/lora"}
    for folder, files in RETIRED_REPOS:
        found |= {folder, f"{folder}/.cache", f"{folder}/{HUB_DIR}", f"{folder}/{HUB_DOWNLOAD}",
                  f"{folder}/{HUB_TREES}", f"{folder}/{STAGING}"}  # fmt: skip
        for name, _ in files:
            parts = name.split("/")[:-1]
            for i in range(1, len(parts) + 1):
                found |= {f"{folder}/{'/'.join(parts[:i])}", f"{folder}/{HUB_DOWNLOAD}/{'/'.join(parts[:i])}"}
    return tuple(sorted(found, key=lambda p: (-p.count("/"), p)))


RETIRED_FOLDERS: tuple[str, ...] = _folders()


@dataclass
class Removal:
    """What :func:`remove_retired` did (places relative to ``.local\\models``, as the Owner sees them)."""

    removed: list[tuple[str, int]] = field(default_factory=list)  # (place, bytes): a retired model file
    records: list[str] = field(default_factory=list)  # a download record, the I7 manifest, a bundles.json entry
    kept: list[tuple[str, str]] = field(default_factory=list)  # (place, why): a file not removed
    folders_removed: list[str] = field(default_factory=list)
    folders_kept: list[str] = field(default_factory=list)  # not empty (or could not be removed)

    @property
    def freed(self) -> int:
        return sum(size for _, size in self.removed)

    def summary(self) -> str:
        """The one plain line for the log and Settings > Storage; empty when this start removed nothing. What is kept
        (a file, a record, a folder) is named only beside a removal: the start that first finds the retired
        downloads names everything it left, and a later start that finds only the same kept items says nothing
        (W37c; before, every start repeated them)."""
        if not (self.removed or self.records or self.folders_removed):
            return ""
        parts = []
        if self.removed:
            parts.append(f"removed {len(self.removed)} retired model file(s), {_gib(self.freed)}, from "
                         + ", ".join(shown(p) for p in _tops(p for p, _ in self.removed)))  # fmt: skip
        if self.records:
            parts.append(f"removed {len(self.records)} download record(s) of them")
        if self.folders_removed:
            parts.append(f"removed {len(self.folders_removed)} emptied folder(s), among them "
                         + ", ".join(shown(p) for p in _tops(self.folders_removed)))  # fmt: skip
        if self.kept:
            parts.append("kept " + "; ".join(f"{shown(p)} ({why})" for p, why in self.kept))
        if self.folders_kept:
            parts.append("kept the folder(s) " + ", ".join(shown(p) for p in self.folders_kept)
                         + " (not empty: something the app does not know is in them)")  # fmt: skip
        return "Ingredients and the Qwen image-edit models were removed from the app: " + "; ".join(parts) + "."


def _tops(places: Iterable[str]) -> list[str]:
    """The retired download folders the places are in, in table order (a short line instead of every file)."""
    places = list(places)
    out = []
    for folder in (f for f, _ in RETIRED_REPOS):
        if any(p == folder or p.startswith(folder + "/") for p in places) and folder not in out:
            out.append(folder)
    return out or places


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


def _plain_file(root: Path, place: str) -> tuple[os.stat_result | None, str | None]:
    """(its stat, None) for a plain file at ``place`` with plain folders on the way; (None, None) when nothing is
    there; (None, why) when something is there that is not one."""
    path = root / place
    try:
        info = os.lstat(path)
    except FileNotFoundError:
        return None, None
    except OSError as exc:
        return None, f"it could not be read: {type(exc).__name__}"
    if not stat.S_ISREG(info.st_mode) or path.is_junction():
        return None, "not a plain file"
    if not _plain_dirs_on_the_way(root, place):
        return None, "a folder on the way is a link or a junction"
    return info, None


def _delete(root: Path, place: str, out: Removal, why_kept: str | None = None) -> bool:
    if why_kept is not None:
        out.kept.append((place, why_kept))
        return False
    try:
        (root / place).unlink()
    except OSError as exc:
        out.kept.append((place, f"it could not be deleted: {type(exc).__name__}"))
        return False
    return True


def _remove_file(root: Path, place: str, size: int, out: Removal) -> bool:
    """A retired model file; True when it is gone (deleted now, or not there)."""
    info, why = _plain_file(root, place)
    if info is None:
        if why is not None:
            out.kept.append((place, why))
        return why is None
    if info.st_size != size:
        out.kept.append((place, f"{info.st_size} bytes, not the retired file's {size}"))
        return False
    if _delete(root, place, out):
        out.removed.append((place, size))
        return True
    return False


def _read_small(root: Path, place: str, bound: int = _RECORD_MAX) -> bytes | None:
    try:
        with open(root / place, "rb") as handle:
            return handle.read(bound + 1)
    except OSError:
        return None


def _remove_record(root: Path, place: str, out: Removal, accept, bound: int = _RECORD_MAX) -> None:  # noqa: ANN001
    """A record at ``place``: deleted when it is at most ``bound`` bytes and ``accept(its bytes)`` says it is the
    record named (else kept and named)."""
    info, why = _plain_file(root, place)
    if info is None:
        if why is not None:
            out.kept.append((place, why))
        return
    data = _read_small(root, place, bound) if info.st_size <= bound else None
    if data is None or not accept(data):
        out.kept.append((place, "not the record the app knows by that name"))
        return
    if _delete(root, place, out):
        out.records.append(place)


def _is_metadata(data: bytes) -> bool:
    return bool(_METADATA.match(data))


def _is_empty(data: bytes) -> bool:
    return data == b""


def is_gitignore(data: bytes) -> bool:
    """The library's ``.cache/huggingface/.gitignore``: ``*`` (``write_text("*")``), or that line with a line end."""
    return data in (b"*", b"*\n", b"*\r\n")


def is_cachedir_tag(data: bytes) -> bool:
    """A cache directory tag (https://bford.info/cachedir/): its first line is the spec's signature, whatever
    follows (the library writes it in text mode: on Windows with CRLF line ends, 195 bytes, not the constant's 191).
    The size bound is :func:`_remove_record`'s."""
    first = data.split(b"\n", 1)[0]
    return first.removesuffix(b"\r") == CACHEDIR_SIGNATURE


def is_tree_listing(data: bytes, files: Iterable[tuple[str, int]]) -> bool:
    """The library's tree listing of a repository at a commit (``_tree_cache.write_tree_cache``, written by
    ``snapshot_download`` into ``<local_dir>/.cache/huggingface/trees/<commit>.json``): JSON with exactly
    ``format_version`` 1 and ``files``, at least one entry, each a file of ``files`` (that repository at its pinned
    revision) with its size, and no key but a tree entry's."""
    try:
        parsed = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return False
    if not isinstance(parsed, dict) or set(parsed) != {"format_version", "files"}:
        return False
    if type(parsed["format_version"]) is not int or parsed["format_version"] != 1:  # not True either
        return False
    entries, sizes = parsed["files"], dict(files)
    if not isinstance(entries, dict) or not entries:
        return False
    for name, info in entries.items():
        if not isinstance(info, dict) or not {"size", "blob_id"} <= set(info) <= _TREE_KEYS:
            return False
        size = info["size"]
        if not isinstance(size, int) or isinstance(size, bool) or sizes.get(name) != size:
            return False
    return True


def is_retired_manifest(data: bytes) -> bool:
    """I7's ``manifest.toml``: TOML declaring ``kind = "reference-sheet"`` with only the LoRA manifest's keys."""
    try:
        parsed = tomllib.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, tomllib.TOMLDecodeError):
        return False
    return parsed.get("kind") == RETIRED_KIND and set(parsed) <= LORA_MANIFEST_KEYS


def remove_retired(models_root: Path, elsewhere: Iterable[tuple[str, int]] = ()) -> Removal:
    """Delete the retired model files, their records and the emptied folders (see the module). ``models_root``:
    ``.local\\models`` (``models.layout.models_root``); ``elsewhere``: further places (relative to it) where
    ``bundles.json`` recorded a retired file, with its size (:func:`recorded_places`)."""
    root = Path(models_root)
    out = Removal()
    for folder, files in RETIRED_REPOS:
        for name, size in files:
            if _remove_file(root, f"{folder}/{name}", size, out):  # its record goes once the file is gone
                _remove_record(root, f"{folder}/{HUB_DOWNLOAD}/{name}.metadata", out, _is_metadata)
                _remove_record(root, f"{folder}/{HUB_DOWNLOAD}/{name}.lock", out, _is_empty)
        _remove_record(root, f"{folder}/{HUB_GITIGNORE}", out, is_gitignore)
        _remove_record(root, f"{folder}/{HUB_CACHEDIR_TAG}", out, is_cachedir_tag)
        for place in HUB_EMPTY:
            _remove_record(root, f"{folder}/{place}", out, _is_empty)
        revision = RETIRED_REVISIONS.get(folder)
        if revision is not None:
            _remove_record(root, f"{folder}/{HUB_TREES}/{revision}.json", out,
                           lambda data, files=files: is_tree_listing(data, files), _TREE_MAX)  # fmt: skip
    for folder in (INGREDIENTS, INGREDIENTS_I7):
        _remove_record(root, f"{folder}/{LORA_MANIFEST}", out, is_retired_manifest)
    known = {p for p, _ in RETIRED_FILES}
    for place, size in elsewhere:
        if place not in known:
            _remove_file(root, place, size, out)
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
    if out.folders_kept:  # name only the outermost kept folders (a parent of a kept folder is kept too)
        out.folders_kept = [p for p in out.folders_kept
                            if not any(p.startswith(q + "/") for q in out.folders_kept)]  # fmt: skip
    return out


def recorded_places(models_root: Path, bundle_manifest: dict[str, dict[str, Any]]) -> list[tuple[str, int]]:
    """The places (relative to ``models_root``) where ``bundles.json`` recorded a retired bundle's file, with the
    retired file's size: only a recorded size equal to that file's, and only inside ``models_root`` (compared as
    written, never resolved)."""
    base = os.path.abspath(models_root)
    root = os.path.normcase(base)
    sizes: dict[str, set[int]] = {}
    for _, files in RETIRED_REPOS:
        for name, size in files:
            sizes.setdefault(name, set()).add(size)
    out: list[tuple[str, int]] = []
    for bundle in RETIRED_BUNDLES:
        entry = bundle_manifest.get(bundle)
        for item in (entry or {}).get("files", []) if isinstance(entry, dict) else []:
            local, name, size = item.get("local_path"), item.get("path"), item.get("bytes")
            if not (isinstance(local, str) and isinstance(name, str) and isinstance(size, int)):
                continue
            if size not in sizes.get(name, ()):
                continue
            written = os.path.abspath(local)
            where = os.path.normcase(written)
            try:
                inside = os.path.commonpath([where, root]) == root and where != root
            except ValueError:  # another drive
                inside = False
            if inside:
                out.append((Path(os.path.relpath(written, base)).as_posix(), size))
    return out


def forget_records(models_root: Path, bundle_manifest_file: Path, hash_cache_file: Path) -> tuple[list[str], list[tuple[str, int]]]:
    """The retired bundles' records outside their folders, through the app's own writers: their ``bundles.json``
    entries (``manifest.write_bundle_manifest``) and their files' ``model-hashes.json`` entries
    (``overrides.HashCache.forget``). Returns (what was forgotten, the places ``bundles.json`` recorded for their
    files: :func:`remove_retired`'s ``elsewhere``)."""
    from i_am_the_director_now.models.manifest import read_bundle_manifest, write_bundle_manifest
    from i_am_the_director_now.models.overrides import HashCache

    done: list[str] = []
    elsewhere: list[tuple[str, int]] = []
    try:
        manifest = read_bundle_manifest(bundle_manifest_file)
    except (OSError, ValueError):
        manifest = None  # unreadable: left as it is (the downloader rewrites it on its next run)
    if manifest:
        elsewhere = recorded_places(models_root, manifest)
        gone = [name for name in RETIRED_BUNDLES if name in manifest]
        if gone:
            for name in gone:
                manifest.pop(name)
            write_bundle_manifest(bundle_manifest_file, manifest)
            done += [f"bundles.json entry {name}" for name in gone]
    root = Path(models_root)
    paths = [root / place for place, _ in (*RETIRED_FILES, *elsewhere)]
    forgotten = HashCache(hash_cache_file).forget(paths)
    if forgotten:
        done.append(f"{forgotten} model-hashes.json entr{'y' if forgotten == 1 else 'ies'}")
    return done, elsewhere


_last: list[str] = []  # this process's notes for Settings > Storage


def remember(note: str) -> None:
    """Keep ``note`` (a removal's :meth:`Removal.summary`) for Settings > Storage for this launch."""
    if note and note not in _last:
        _last.append(note)


def notices() -> list[str]:
    """What this launch's start removed (or kept) of the retired files: Settings > Storage's notes."""
    return list(_last)
