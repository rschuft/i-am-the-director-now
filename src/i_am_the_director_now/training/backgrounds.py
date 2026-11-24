"""The training photos' backgrounds (post-S13 C2c): keep them, or replace them before the LoRA trains.

The Owner (2026-11-24): "Often training prep will strip the background to make the LoRA more effective." C2a showed
why: a LoRA trained on one photo's framings learned the person *and* the photo's room. The setting
(:data:`PREFERENCE_KEY`, one of :data:`MODES`) decides what a job does with each cropped photo before the trainer
encodes it:

* ``keep``: the crop as it is (the L1b behaviour: the same files, the same captions);
* ``grey``: the person cut out (BiRefNet, ``models/birefnet.py``) and put on one plain neutral grey studio background;
* ``varied``: cut out and put on a plain background whose colour varies from photo to photo (:data:`PALETTE`).

**Where it runs.** Inside the training job (``training/jobs.py``), after the GPU hand-off (the LTX worker stopped,
klein released) and before the trainer's encoding: one windowless child process, the training driver's ``backgrounds``
command (:func:`run_request`), loads BiRefNet on the GPU, prepares every photo and exits, so the GPU is free again
before the trainer loads. Each photo: the model's foreground probability at its 1024x1024 input, resized to the crop,
the subject's own colours at soft edges estimated by blur fusion (``vendored/foreground.py``), composited over the
plain colour; same size as the crop (the trainer's bucket), PNG.

**Captions.** A replaced background must not be described by the caption: :func:`training_caption` removes the
sentences about the background and the phrases that place the subject somewhere (:func:`strip_setting`), then names
the new background ("Plain neutral grey studio background."). ``keep`` leaves the caption exactly as it is.

**Optional.** Without a verified model, a job keeps the backgrounds and records why; a failed background step does the
same. Its files - ``prepared\\<photo id>.png`` and ``prepared.json`` (what was asked, what was used and why, the
model, the time) - live in the job's folder with the copied crops and are removed with it.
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
MODES = (KEEP, GREY, VARIED)
LABELS = {
    KEEP: "Keep the photos' backgrounds",
    GREY: "Plain grey studio background",
    VARIED: "Varied plain backgrounds",
}
# The default: decided by the post-S13 C2c measurement (dev/train_c2c/RESULTS.md): no arm reduced the background
# leakage of scenes (none leaked in 18 seeded openings), so keep stays the default and the option ships off.
DEFAULT_MODE = KEEP
PREFERENCE_KEY = "training_backgrounds"
PREPARED_DIR = "prepared"
PREPARED_FILE = "prepared.json"
REQUEST_FILE = "backgrounds.json"
PREPARED_SCHEMA = "iatdn-training-backgrounds.v1"

GREY_BACKGROUND = ("neutral grey", (128, 128, 128))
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


def normalized_mode(value: Any) -> str:
    """A stored or requested mode; anything else is the default."""
    return value if value in MODES else DEFAULT_MODE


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
_LOOSE_WORDS = re.compile(r"\s*\b(?:outdoors|indoors|outside|in the open air|in nature)\b(?!\s+of)", re.IGNORECASE)
_CLAUSES = re.compile(r",\s*(?:and|while|with|but)\s+|;\s*|,\s+(?=the background\b)", re.IGNORECASE)
_SENTENCES = re.compile(r"(?<=[.!?;])\s+")  # a ";" part is judged on its own ("Soft daylight; the background is ...")


def strip_setting(caption: str) -> str:
    """``caption`` without what it says about the place: background sentences and place phrases (see the module)."""
    kept = []
    for sentence in _SENTENCES.split(" ".join(caption.split())):
        if not sentence:
            continue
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
    if mode == KEEP:
        return text
    stripped = strip_setting(text)
    return f"{stripped} {background_sentence(mode, index)}".strip()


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


def request_for(job_dir: Path, items: list[dict[str, Any]], mode: str, model: Path, model_sha256: str) -> dict[str, Any]:
    """The background step's request (``backgrounds.json``): ``items`` are ``{photo_id, src}`` (absolute paths of the
    job's copied crops), in the training set's order."""
    rows = []
    for index, item in enumerate(items):
        name, rgb = background_for(mode, index)
        rows.append({"photo_id": item["photo_id"], "src": str(item["src"]),
                     "dest": str(Path(job_dir) / PREPARED_DIR / f"{item['photo_id']}.png"), "background": name,
                     "color": list(rgb)})  # fmt: skip
    return {"schema": PREPARED_SCHEMA, "mode": mode, "model": str(model), "model_sha256": model_sha256,
            "need_vram_gib": NEED_VRAM_GIB, "items": rows}  # fmt: skip


def run_request(request_path: Path, events: Any) -> None:
    """The driver's ``backgrounds`` command: every item's prepared image (see the module). Runs in its own process."""
    import numpy as np
    import torch
    from PIL import Image

    from i_am_the_director_now.models import birefnet

    request = json.loads(Path(request_path).read_text(encoding="utf-8"))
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
        out = composite(np.asarray(image), alpha, tuple(item["color"]))
        dest = Path(item["dest"])
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".tmp")
        Image.fromarray(out, mode="RGB").save(tmp, format="PNG")
        tmp.replace(dest)
        events.emit("matte", index=index + 1, total=len(request["items"]), photo_id=item["photo_id"],
                    s=round(time.perf_counter() - t, 3), foreground=round(float(alpha.mean()), 4),
                    vram_peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2),
                    vram_reserved_gib=round(torch.cuda.max_memory_reserved() / 2**30, 2))  # fmt: skip
    del model
    torch.cuda.empty_cache()
    events.emit("done", s=round(time.perf_counter() - started, 2), items=len(request["items"]))
