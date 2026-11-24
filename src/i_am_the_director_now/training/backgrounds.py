"""The training photos' backgrounds (post-S13 C2c): keep them, or replace them before the LoRA trains.

The Owner (2026-11-24): "Often training prep will strip the background to make the LoRA more effective." C2a showed
why: a LoRA trained on one photo's framings learned the person *and* the photo's room. The setting
(:data:`PREFERENCE_KEY`, one of :data:`MODES`) decides what a job does with each cropped photo before the trainer
encodes it:

* ``keep``: the crop as it is (the L1b behaviour: the same files, the same captions);
* ``grey``: the person cut out (BiRefNet, ``models/birefnet.py``) and put on one plain neutral grey studio background;
* ``varied``: cut out and put on a plain background whose colour varies from photo to photo (:data:`PALETTE`);
* ``mask`` (post-S13 C2d): the crops and captions as they are, but the trainer's loss counts only the person's tokens
  (:func:`token_mask`, :func:`loss_mask_record`; the training driver's :func:`~.driver.use_loss_masks`). The Owner
  (2026-11-24): "The masking is what I was after, not literally repainting the background."

**Where it runs.** Inside the training job (``training/jobs.py``), after the GPU hand-off (the LTX worker stopped,
klein released) and before the trainer's encoding: one windowless child process, the training driver's ``backgrounds``
command (:func:`run_request`), loads BiRefNet on the GPU, prepares every photo and exits, so the GPU is free again
before the trainer loads. Each photo: the model's foreground probability at its 1024x1024 input, resized to the crop,
the subject's own colours at soft edges estimated by blur fusion (``vendored/foreground.py``), composited over the
plain colour; same size as the crop (the trainer's bucket), PNG.

**Captions.** A replaced background must not be described by the caption: :func:`training_caption` removes the
sentences about the background and the phrases that place the subject somewhere (:func:`strip_setting`), then names
the new background ("Plain neutral grey studio background."). ``keep`` leaves the caption exactly as it is.

**Captions of what is trained (post-S13 C2e).** The Owner: "The director categorizes and describes the source, not the
resulting masked image, so some descriptions may bleed through." The Cast drafts each caption from the crop as it is,
before any job; the job's prepared images only exist after this step. So, after the step, the job has the director
describe what the trainer learns (``training/jobs.py``), each image with a note that says what it is
(:func:`caption_note`): ``grey`` / ``varied``: the prepared image, the person on its plain colour; ``mask``: the person
cut out onto a plain neutral background (:data:`PERSON_BACKGROUND`, written by this step next to the overlay as
``<photo id>.person.png``, :func:`masked_outputs`) with the note that only the person is described. The description
then goes through the same caption rule (:func:`described_caption`: the place removed; for ``grey`` / ``varied`` the
new background named). The crop's pixels the trainer gets are unchanged (``mask``) or the prepared image
(``grey`` / ``varied``). A caption the user wrote is kept (with today's rule), and so is the Cast's caption of a photo
the director could not describe; ``keep``, and any job whose backgrounds were kept (no model, a failed step), trains
today's captions, and the job records why.

**The loss mask (``mask``, post-S13 C2d).** The background step computes the same foreground probability for each
crop and turns it into one boolean per latent token (the VAE's 32x32-pixel cell of a one-frame clip), by the
predeclared rule (``dev/train_c2d/PREDECLARED.md``): the probability dilated by :data:`MASK_DILATE_PX` pixels (a grey
max filter: hair wisps and the soft edge the matte under-calls), averaged per cell, a cell is the person's when the
average is at least :data:`MASK_TOKEN_COVERAGE` (upstream's own mask preprocessing averages the same way but keeps a
cell only above 0.5, which drops edge and hair cells). **Coverage guard:** a crop whose person cells are fewer than
:data:`MASK_MIN_FRACTION` of its cells trains unmasked (all cells), recorded (``guarded``): the trainer normalizes
each sample's loss by its masked fraction, so a few cells would carry that photo's whole weight. The step writes
:data:`LOSS_MASKS_FILE` (every training image's grid, keyed by its ``dataset.json`` path) and, as the prepared image,
the crop with the cells outside the loss dimmed and tinted (a guarded crop: the crop as it is). The pixels and the
captions are not changed.

**Optional.** Without a verified model, a job keeps the backgrounds (``mask``: trains unmasked) and records why; a
failed background step does the same. Its files - ``prepared\\<photo id>.png`` and ``prepared.json`` (what was asked,
what was used and why, the model, the time; ``mask``: also :data:`LOSS_MASKS_FILE`) - live in the job's folder with
the copied crops and are removed with it.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

KEEP = "keep"
GREY = "grey"
VARIED = "varied"
MASK = "mask"  # post-S13 C2d: the loss counts only the person's tokens
MODES = (KEEP, GREY, VARIED, MASK)
REPLACING = (GREY, VARIED)  # the modes that change the pixels (and the captions)
LABELS = {
    KEEP: "Keep the photos' backgrounds",
    GREY: "Plain grey studio background",
    VARIED: "Varied plain backgrounds",
    MASK: "Mask (learn the person only)",
}
# The default (post-S13 C2d-default, 2026-11-24): mask, on the Owner's instruction ("Expect masking to be the default
# unless it doesn't work"), decided by the supervisor after the C2d rule (dev/train_c2d/RESULTS.md, "Supervisor
# decision"): the predeclared rule failed, but measured against the Owner's words the masked training works (no scene
# leakage, identity not lower, it trains, binds and renders). It applies to trainings that start without a stored
# setting: the setting is one app-wide preference (PREFERENCE_KEY); a stored choice always wins and is never
# rewritten, and finished jobs and trained LoRAs are not touched. Without BiRefNet a masked training trains unmasked
# and says why. (Before: keep, by the C2c measurement.)
DEFAULT_MODE = MASK
PREFERENCE_KEY = "training_backgrounds"
PREPARED_DIR = "prepared"
PREPARED_FILE = "prepared.json"
REQUEST_FILE = "backgrounds.json"
PREPARED_SCHEMA = "iatdn-training-backgrounds.v1"

GREY_BACKGROUND = ("neutral grey", (128, 128, 128))
PERSON_BACKGROUND = GREY_BACKGROUND  # post-S13 C2e: what a masked crop's person is shown on to be described
PERSON_SUFFIX = ".person.png"
CAPTION_NOTE_PLAIN = (  # post-S13 C2e: the describer's note for a prepared (grey / varied) training image
    "This training image is the photo's person cut out and put on a plain {background} studio background, exactly as "
    "the model learns it. Describe the person as the task asks; of the background say only that it is a plain "
    "{background} studio background."
)
CAPTION_NOTE_PERSON = (  # post-S13 C2e: ... and for a masked crop's person, shown cut out on a plain background
    "This image shows only the photo's person, cut out and put on a plain neutral background so that you see the "
    "person alone: the model learns the person and nothing of the photo's background. Describe the person as the "
    "task asks and leave out the background, the place and the setting entirely: say nothing about where the photo "
    "was taken or what is behind the person, and do not mention the plain background either."
)
PALETTE = (  # VARIED: (name used in the caption, sRGB), one per photo in the training set's order, repeating
    ("light grey", (200, 200, 200)),
    ("warm beige", (214, 196, 168)),
    ("pale blue", (168, 190, 214)),
    ("sage green", (166, 184, 158)),
    ("dusty pink", (212, 174, 174)),
    ("charcoal grey", (66, 66, 70)),
    ("off-white", (236, 232, 222)),
    ("muted teal", (92, 138, 138)),
)
NEED_VRAM_GIB = 6.0  # what the background step's process needs free on the GPU (C2c: 2.9 GiB reserved, + margin)

# Post-S13 C2d, the loss mask (predeclared in dev/train_c2d/PREDECLARED.md before any GPU run; see the module).
MASK_BLOCK_PX = 32  # one latent token of a still: the video VAE's spatial factor (the driver checks the latent grid)
MASK_DILATE_PX = 8  # the foreground probability's grey dilation radius (a 17x17 max filter)
MASK_TOKEN_COVERAGE = 0.10  # a cell is the person's when its mean dilated probability reaches this
MASK_MIN_FRACTION = 0.05  # the coverage guard: fewer person cells than this fraction -> the crop trains unmasked
LOSS_MASKS_FILE = "loss_masks.json"
LOSS_MASKS_SCHEMA = "iatdn-training-loss-masks.v1"
MASK_DIM = 0.35  # the prepared image: cells outside the loss at this brightness ...
MASK_TINT = (170, 60, 200)  # ... blended with this colour
MASK_TINT_SHARE = 0.35


def normalized_mode(value: Any) -> str:
    """A stored or requested mode; anything else is the default."""
    return value if value in MODES else DEFAULT_MODE


def replaces(mode: str) -> bool:
    """Whether ``mode`` changes the photos' pixels (and captions): grey and varied; keep and mask do not."""
    return mode in REPLACING


def background_for(mode: str, index: int) -> tuple[str, tuple[int, int, int]]:
    """The plain background of the training set's ``index``-th photo: (its caption name, sRGB)."""
    if mode == GREY:
        return GREY_BACKGROUND
    if mode == VARIED:
        return PALETTE[index % len(PALETTE)]
    raise ValueError(f"{mode!r} replaces no background")


# --- the caption rule --------------------------------------------------------------------------------------------

# A sentence about the background (dropped whole). "behind" only with the person as its object ("hands behind her
# back" is a pose).
_BACKGROUND_SENTENCE = re.compile(
    r"\b(?:background|backgrounds|backdrop|surroundings|scenery|environment|behind (?:her|him|them|the (?:woman|man|"
    r"person|subject|girl|boy))(?!\s+(?:back|head|neck|ears?|shoulders?)\b))\b", re.IGNORECASE)  # fmt: skip
_PLACES = (
    "trail|trails|path|paths|footpath|road|roads|street|streets|sidewalk|pavement|alley|lane|restaurant|restaurants|"
    "cafe|café|bar|pub|kitchen|room|rooms|office|hallway|corridor|lobby|building|buildings|house|houses|wall|walls|"
    "window|windows|door|doorway|field|fields|meadow|forest|forests|woods|woodland|tree|trees|pines|bushes|shrubs|"
    "foliage|greenery|vegetation|leaves|grass|lawn|garden|gardens|park|mountain|mountains|hill|hills|hillside|valley|"
    "slope|slopes|ridge|cliff|cliffs|rock|rocks|boulder|boulders|lake|river|stream|sea|ocean|beach|shore|coast|sand|"
    "dunes|sky|clouds|city|town|village|square|plaza|market|shop|store|stage|yard|backyard|porch|balcony|terrace|"
    "patio|camp|campsite|countryside|desert|snow|bridge|station|platform|landscape|scene|setting|nature|outdoors|"
    "interior|exterior|location"
)  # fmt: skip
_PREPOSITIONS = (r"on|in|at|along|beside|near|by|against|under|among|amid|amidst|across|inside|outside|within|"
                 r"through|over|around|before|from|in front of|next to|on top of|surrounded by|framed by")  # fmt: skip
# A phrase that places the subject somewhere: a preposition, up to six words, a place noun, then the end of a clause.
_PLACE_PHRASE = re.compile(
    rf"\s*\b(?:{_PREPOSITIONS})\s+(?:[\w'-]+\s+){{0,6}}?(?:{_PLACES})\b"
    r"(?:\s+(?:on|to|at)\s+(?:the\s+)?(?:left|right|far left|far right)(?:\s+side)?)?"
    r"(?=\s*(?:[,.;:!?)]|$|\b(?:and|with|while|as|under|looking|facing|smiling)\b))",
    re.IGNORECASE)  # fmt: skip
# Post-S13 C2f: a phrase that puts the person in front of a background ("stands against a plain grey studio
# background", ", set against a beige backdrop"). C2e's note asks the director to name the plain background, and it
# often does so inside the sentence that describes the person: that phrase is removed, not the whole sentence (which
# would drop who is trained). The words in between are not prepositions, so a phrase never starts earlier in the
# sentence ("a braid on her shoulder against a grey background" keeps "on her shoulder").
_BACKGROUND_PHRASE = re.compile(
    r"\s*,?\s*\b(?:(?:set|posed|placed|isolated)\s+)?"
    r"(?:against|in front of|on|before|over)\s+"
    r"(?:(?!(?:on|in|at|against|over|before|with|of|and|while)\b)[\w'-]+\s+){0,6}?(?:backgrounds?|backdrops?)\b"
    r"(?=\s*(?:[,.;:!?)]|$|\b(?:and|with|while|as|looking|facing|smiling)\b))",
    re.IGNORECASE)  # fmt: skip
# ... and the verb such a phrase leaves behind at the end of a clause ("... and is [set against a grey background].").
_DANGLING_VERB = re.compile(r"(?:,\s*|\s+)(?:and\s+)?(?:is|are|was|were|being)\s*(?=[,.;:!?]|$)", re.IGNORECASE)
_LOOSE_WORDS = re.compile(r"\s*\b(?:outdoors|indoors|outside|in the open air|in nature)\b(?!\s+of)", re.IGNORECASE)
_CLAUSES = re.compile(r",\s*(?:and|while|with|but)\s+|;\s*|,\s+(?=the background\b)", re.IGNORECASE)
_SENTENCES = re.compile(r"(?<=[.!?;])\s+")  # a ";" part is judged on its own ("Soft daylight; the background is ...")


def strip_setting(caption: str) -> str:
    """``caption`` without what it says about the place: background phrases inside a sentence (post-S13 C2f), then
    background sentences and place phrases (see the module)."""
    kept = []
    for sentence in _SENTENCES.split(" ".join(caption.split())):
        if not sentence:
            continue
        shorter = _BACKGROUND_PHRASE.sub("", sentence)  # post-S13 C2f: "... against a plain grey background."
        if shorter != sentence:
            sentence = _DANGLING_VERB.sub("", shorter)
        if _BACKGROUND_SENTENCE.search(sentence):  # keep only its clauses that say nothing about the background
            clauses = _CLAUSES.split(sentence.rstrip(".!?;"))
            if _BACKGROUND_SENTENCE.search(clauses[0]):
                continue
            sentence = ", ".join(c for c in clauses if not _BACKGROUND_SENTENCE.search(c))
        text = sentence
        while True:
            shorter = _PLACE_PHRASE.sub("", text)
            shorter = _LOOSE_WORDS.sub("", shorter)
            if shorter == text:
                break
            text = shorter
        text = _tidy(text)
        if text and re.search(r"[A-Za-z]{2,}", text):
            kept.append(text)
    return " ".join(kept)


def _tidy(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    text = re.sub(r",\s*(?=[,.;:!?])", "", text)  # ", ." -> "."
    text = re.sub(r"\b(and|with|while|as)\s*([.;:!?])", r"\2", text, flags=re.IGNORECASE)  # a clause left empty
    text = re.sub(r",\s*$", "", text).strip(" ,;:")
    if not text:
        return ""
    if text[-1] not in ".!?":
        text += "."
    return text[0].upper() + text[1:]


def background_sentence(mode: str, index: int) -> str:
    name, _rgb = background_for(mode, index)
    return f"Plain {name} studio background."


def training_caption(caption: str, mode: str, index: int) -> str:
    """The caption the trainer gets for the training set's ``index``-th photo (without the trigger, which the trainer
    prepends): unchanged for ``keep``; otherwise the place removed and the new background named."""
    text = " ".join(caption.split())
    if not replaces(mode):  # keep and mask (post-S13 C2d): the caption as it is
        return text
    stripped = strip_setting(text)
    return f"{stripped} {background_sentence(mode, index)}".strip()


def caption_note(mode: str, index: int) -> str:
    """What the describer is told about the training set's ``index``-th image (post-S13 C2e; ``mode`` replaces or
    masks the background)."""
    if mode == MASK:
        return CAPTION_NOTE_PERSON
    name, _rgb = background_for(mode, index)
    return CAPTION_NOTE_PLAIN.format(background=name)


def described_caption(description: str, mode: str, index: int) -> str:
    """The trainer's caption (without the trigger) from the director's description of what is trained (post-S13
    C2e): ``mask``: the description without the place; ``grey`` / ``varied``: the caption rule (the new background
    named). Empty when nothing about the person is left."""
    if mode == MASK:
        return strip_setting(description)
    return training_caption(description, mode, index) if strip_setting(description) else ""


def person_file(dest: str | Path) -> Path:
    """Where the background step puts a masked crop's person cut out for the describer (post-S13 C2e)."""
    dest = Path(dest)
    return dest.with_name(dest.stem + PERSON_SUFFIX)


# --- the prepared images ------------------------------------------------------------------------------------------


def composite(image: Any, alpha: Any, color: tuple[int, int, int]) -> Any:
    """``image`` HxWx3 uint8 and ``alpha`` HxW float in [0, 1] -> HxWx3 uint8: the subject's estimated foreground
    colours over the plain ``color``."""
    import numpy as np

    from i_am_the_director_now.vendored.foreground import estimate_foreground

    rgb = np.asarray(image, dtype=np.float64) / 255.0
    a = np.clip(np.asarray(alpha, dtype=np.float64), 0.0, 1.0)
    fg = estimate_foreground(rgb, a)
    bg = np.asarray(color, dtype=np.float64)[None, None, :] / 255.0
    out = fg * a[:, :, None] + bg * (1.0 - a[:, :, None])
    return (np.clip(out, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


# --- the loss mask (post-S13 C2d) ---------------------------------------------------------------------------------


def _dilate(alpha: Any, radius: int) -> Any:
    """A grey dilation of ``alpha`` (HxW float): the maximum over a (2 * radius + 1)-pixel square (separable)."""
    import numpy as np

    out = np.asarray(alpha, dtype=np.float32)
    if radius <= 0:
        return out.copy()
    for axis in (0, 1):
        n = out.shape[axis]
        padded = np.pad(out, [(radius, radius) if a == axis else (0, 0) for a in (0, 1)], mode="edge")
        best = padded.take(range(0, n), axis=axis)
        for shift in range(1, 2 * radius + 1):
            best = np.maximum(best, padded.take(range(shift, shift + n), axis=axis))
        out = best
    return out


def token_mask(alpha: Any, *, block: int = MASK_BLOCK_PX, dilate_px: int = MASK_DILATE_PX,
               coverage: float = MASK_TOKEN_COVERAGE) -> tuple[Any, Any]:  # fmt: skip
    """``alpha`` HxW float in [0, 1] (the person's probability at the crop's size; H and W multiples of ``block``) ->
    (the person cells, a (H/block)x(W/block) bool array; each cell's mean dilated probability)."""
    import numpy as np

    a = np.clip(np.asarray(alpha, dtype=np.float32), 0.0, 1.0)
    h, w = a.shape
    if h % block or w % block:
        raise ValueError(f"a {w}x{h} mask is not a whole number of {block}-pixel tokens")
    cells = _dilate(a, dilate_px).reshape(h // block, block, w // block, block).mean(axis=(1, 3))
    return cells >= coverage, cells


def grid_rows(grid: Any) -> list[str]:
    """A bool grid as rows of "0"/"1" (the masks file's form)."""
    return ["".join("1" if v else "0" for v in row) for row in grid]


def loss_mask_record(alpha: Any, **rule: Any) -> dict[str, Any]:
    """One crop's loss mask by the rule and the coverage guard: ``rows`` (what the trainer uses: the person cells, or
    every cell when guarded), ``person_rows`` (the person cells), counts, the person fraction and ``guarded``."""
    import numpy as np

    grid, _cells = token_mask(alpha, **rule)
    tokens, person = int(grid.size), int(grid.sum())
    fraction = person / tokens
    guarded = fraction < MASK_MIN_FRACTION
    used = np.ones_like(grid) if guarded else grid
    return {"rows": grid_rows(used), "person_rows": grid_rows(grid), "tokens": tokens, "person_tokens": person,
            "fraction": round(fraction, 4), "loss_tokens": int(used.sum()), "guarded": guarded}  # fmt: skip


def masked_outputs(image: Any, alpha: Any) -> tuple[dict[str, Any], Any, Any]:
    """One masked crop's outputs (post-S13 C2d/C2e): ``image`` HxWx3 uint8, ``alpha`` HxW in [0, 1] -> (the loss-mask
    record, the prepared image: the overlay, or the crop as it is when guarded; the person cut out onto
    :data:`PERSON_BACKGROUND`, what the director describes)."""
    import numpy as np

    rgb = np.asarray(image, dtype=np.uint8)
    record = loss_mask_record(alpha)
    out = rgb if record["guarded"] else mask_overlay(rgb, record["rows"])
    return record, out, composite(rgb, alpha, PERSON_BACKGROUND[1])


def parse_rows(rows: Any, height: int, width: int) -> list[list[bool]]:
    """The masks file's rows for a ``width`` x ``height`` latent grid (raises ValueError when they do not fit)."""
    if not isinstance(rows, list) or len(rows) != height:
        raise ValueError(f"a loss mask has {len(rows) if isinstance(rows, list) else 'no'} rows, not {height}")
    out = []
    for row in rows:
        if not isinstance(row, str) or len(row) != width or set(row) - {"0", "1"}:
            raise ValueError(f"a loss mask row is not {width} cells of 0/1")
        out.append([c == "1" for c in row])
    if not any(any(r) for r in out):
        raise ValueError("a loss mask without a single cell would train on nothing")
    return out


def mask_overlay(image: Any, rows: list[str], block: int = MASK_BLOCK_PX) -> Any:
    """The prepared image of a masked crop: ``image`` HxWx3 uint8 with the cells outside the loss (``rows``: "0")
    dimmed and tinted; the cells the loss counts unchanged."""
    import numpy as np

    rgb = np.asarray(image, dtype=np.float32)
    off = np.array([[c == "0" for c in row] for row in rows], dtype=bool)
    off = np.repeat(np.repeat(off, block, axis=0), block, axis=1)[: rgb.shape[0], : rgb.shape[1]]
    tint = np.asarray(MASK_TINT, dtype=np.float32)[None, :]
    shaded = rgb[off] * MASK_DIM * (1.0 - MASK_TINT_SHARE) + tint * MASK_TINT_SHARE
    out = rgb.copy()
    out[off] = shaded
    return (np.clip(out, 0.0, 255.0) + 0.5).astype(np.uint8)


# --- the background step ------------------------------------------------------------------------------------------


def request_for(job_dir: Path, items: list[dict[str, Any]], mode: str, model: Path, model_sha256: str) -> dict[str, Any]:
    """The background step's request (``backgrounds.json``): ``items`` are ``{photo_id, src, media}`` (absolute paths
    of the job's copied crops; ``media``: the crop's path in ``dataset.json``), in the training set's order. ``mask``
    (post-S13 C2d): no background colour; the step also writes the loss masks (``masks_file``)."""
    rows = []
    for index, item in enumerate(items):
        row = {"photo_id": item["photo_id"], "src": str(item["src"]),
               "dest": str(Path(job_dir) / PREPARED_DIR / f"{item['photo_id']}.png")}  # fmt: skip
        if mode == MASK:
            row["media"] = item["media"]
            row["person"] = str(person_file(row["dest"]))  # post-S13 C2e: the person for the describer
        else:
            name, rgb = background_for(mode, index)
            row.update(background=name, color=list(rgb))
        rows.append(row)
    request = {"schema": PREPARED_SCHEMA, "mode": mode, "model": str(model), "model_sha256": model_sha256,
               "need_vram_gib": NEED_VRAM_GIB, "items": rows}  # fmt: skip
    if mode == MASK:
        request["masks_file"] = str(Path(job_dir) / LOSS_MASKS_FILE)
        request["rule"] = mask_rule()
    return request


def mask_rule() -> dict[str, Any]:
    """The loss mask's rule as recorded with every masks file and job (post-S13 C2d)."""
    return {"block_px": MASK_BLOCK_PX, "dilate_px": MASK_DILATE_PX, "token_coverage": MASK_TOKEN_COVERAGE,
            "min_fraction": MASK_MIN_FRACTION}  # fmt: skip


def _save_png(array: Any, dest: Path) -> None:
    from PIL import Image

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".tmp")
    Image.fromarray(array, mode="RGB").save(tmp, format="PNG")
    tmp.replace(dest)


def run_request(request_path: Path, events: Any) -> None:
    """The driver's ``backgrounds`` command: every item's prepared image (see the module); ``mask`` (post-S13 C2d):
    every item's loss mask and its overlay (post-S13 C2e: and its person cut out, for the describer). Runs in its own
    process."""
    import numpy as np
    import torch
    from PIL import Image

    from i_am_the_director_now.models import birefnet

    request = json.loads(Path(request_path).read_text(encoding="utf-8"))
    masking = request.get("mode") == MASK
    if not torch.cuda.is_available():
        raise RuntimeError("no CUDA device for the background step")
    free, total = torch.cuda.mem_get_info()
    need = float(request.get("need_vram_gib") or NEED_VRAM_GIB)
    events.emit("backgrounds_check", vram_free_gib=round(free / 2**30, 2), vram_total_gib=round(total / 2**30, 2),
                need_vram_gib=need)  # fmt: skip
    if free / 2**30 < need:
        raise RuntimeError(f"the GPU has {free / 2**30:.1f} GiB free; the background step needs {need:.0f} GiB")
    started = time.perf_counter()
    model = birefnet.load_model(Path(request["model"]), "cuda", torch.float16)
    events.emit("backgrounds_loaded", s=round(time.perf_counter() - started, 2), items=len(request["items"]))
    mean = torch.tensor(birefnet.MEAN, device="cuda").view(1, 3, 1, 1)
    std = torch.tensor(birefnet.STD, device="cuda").view(1, 3, 1, 1)
    masks = []
    for index, item in enumerate(request["items"]):
        t = time.perf_counter()
        with Image.open(item["src"]) as opened:
            image = opened.convert("RGB")
        resized = image.resize(birefnet.INPUT_SIZE, Image.BILINEAR)
        x = torch.from_numpy(np.asarray(resized, dtype=np.float32) / 255.0).permute(2, 0, 1)[None].to("cuda")
        x = ((x - mean) / std).to(torch.float16)
        with torch.no_grad():
            logits = model(x)[-1]
        probability = logits.float().sigmoid()[0, 0].cpu().numpy()
        alpha = np.asarray(Image.fromarray(probability.astype(np.float32), mode="F").resize(image.size, Image.BILINEAR))
        extra: dict[str, Any] = {}
        if masking:
            record, out, person = masked_outputs(np.asarray(image), alpha)
            if item.get("person"):
                _save_png(person, Path(item["person"]))
            masks.append({"photo_id": item["photo_id"], "media": item["media"], "width": image.size[0],
                          "height": image.size[1], **record})  # fmt: skip
            extra = {"person_fraction": record["fraction"], "guarded": record["guarded"]}
        else:
            out = composite(np.asarray(image), alpha, tuple(item["color"]))
        _save_png(out, Path(item["dest"]))
        events.emit("matte", index=index + 1, total=len(request["items"]), photo_id=item["photo_id"],
                    s=round(time.perf_counter() - t, 3), foreground=round(float(alpha.mean()), 4),
                    vram_peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2),
                    vram_reserved_gib=round(torch.cuda.max_memory_reserved() / 2**30, 2), **extra)  # fmt: skip
    del model
    torch.cuda.empty_cache()
    if masking:
        write_masks(Path(request["masks_file"]), masks)
    events.emit("done", s=round(time.perf_counter() - started, 2), items=len(request["items"]))


def write_masks(path: Path, items: list[dict[str, Any]]) -> None:
    """The loss masks file (atomic): the rule and every training image's grid (post-S13 C2d)."""
    data = {"schema": LOSS_MASKS_SCHEMA, "rule": mask_rule(), "items": items}
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_masks(path: Path) -> dict[str, Any]:
    """The loss masks file, checked (schema, one entry per training image path); raises ValueError."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema") != LOSS_MASKS_SCHEMA or not isinstance(data.get("items"), list):
        raise ValueError("not a loss masks file")
    media = [i.get("media") for i in data["items"]]
    if len(set(media)) != len(media) or not all(isinstance(m, str) and m for m in media):
        raise ValueError("a loss masks file names each training image once")
    return data
