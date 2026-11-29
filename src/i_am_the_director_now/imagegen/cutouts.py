"""The actors' photos Generate sends, as they are or cut out.

Generate with cast actors (``imagegen/start_jobs.py``) sends each actor's best face picture, cut from the ORIGINAL
photo inside its subject box and scaled to one face size (``imagegen/sources.py``). Whatever the photo shows around the
person - a trail, a room - comes along. The setting (:data:`PREFERENCE_KEY`, one of :data:`MODES`, one app-wide
preference like the training photos' backgrounds) decides what the image model gets:

* ``original``: the photos as they are;
* ``cutout``: each chosen photo replaced by its person cut out (BiRefNet, ``models/birefnet.py``) and composited on
  the studio grey :data:`~.sources.BACKGROUND`, then scaled and placed exactly as ``original`` (the same photos, the
  same face size and place: only the pixels around the person differ).

**Where it runs.** Inside the job, after the GPU hand-off (the LTX worker stopped) and before the image model loads:
one windowless child process, the driver's ``cutout`` command, runs the training's background step
(``training/backgrounds.run_request``: BiRefNet on the GPU, the subject's colours at soft edges by blur fusion, the
plain colour behind) on each chosen photo's subject box (:func:`write_inputs`: the box of the original photo, at the
photo's own resolution) and exits. The job then pastes each cut-out box onto a studio-grey copy of the photo
(:func:`cut_photo`) and prepares the picture from it. When the step fails, the job uses the original photos, says so
in its result and records why (``sources_mode``: what was used; ``sources_reason``).

The default is the measured one, ``cutout`` (``dev/sheets_c2f/RESULTS.md``). The setting was made for the reference
sheet's views (C2f) and is kept since W37 for Generate, which read it from the start; its key keeps its first name.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image

from i_am_the_director_now.imagegen import sources

ORIGINAL = "original"
CUTOUT = "cutout"
MODES = (ORIGINAL, CUTOUT)
LABELS = {ORIGINAL: "Original photos", CUTOUT: "Cut out (the person on plain grey)"}
# The default: cutout, by the predeclared measurement (dev/sheets_c2f/RESULTS.md: mean S 0.603 vs 0.550,
# one halo view per sheet, outfit/build/age/skin kept 40/40 vs 38/40). It applies where the preference is not stored;
# a stored choice wins. Without BiRefNet a job uses the original photos and says why.
DEFAULT_MODE = CUTOUT
PREFERENCE_KEY = "sheet_sources"  # named for the reference sheet that first used it (removed in W37)
CUT_DIR = "cutouts"
REQUEST_FILE = "cutouts.json"
EVENTS_FILE = "cutouts.events.jsonl"
BACKGROUND_NAME = "studio grey"
NEED_VRAM_GIB = 6.0  # as the training's background step (C2c: 2.9 GiB reserved, + margin)


def normalized_mode(value: Any) -> str:
    """A stored or requested mode; anything else is the default."""
    return value if value in MODES else DEFAULT_MODE


def photos_view(stored: Any, installed: bool) -> dict[str, Any]:
    """The Cast's "Actors' photos for Generate" choice: the setting, its choices and whether BiRefNet looks installed
    (its size only here; a job verifies the hash). ``stored``: the app's preferences."""
    note = None if installed else ("The background-removal model is not downloaded yet: Generate with actors and cut-out "
                                   "photos asks to download it first.")  # fmt: skip
    return {"mode": normalized_mode((stored or {}).get(PREFERENCE_KEY)), "default": DEFAULT_MODE, "available": installed,
            "note": note, "modes": [{"id": m, "label": LABELS[m]} for m in MODES]}  # fmt: skip


def region(photo: sources.SourcePhoto, size: tuple[int, int]) -> tuple[int, int, int, int]:
    """The photo's subject box inside the photo (``size``: width, height): left, top, right, bottom."""
    box = photo.box
    left, top = max(0, int(box.x)), max(0, int(box.y))
    right, bottom = min(int(size[0]), int(box.x + box.w)), min(int(size[1]), int(box.y + box.h))
    if right <= left or bottom <= top:
        raise ValueError("the subject box lies outside the photo")
    return left, top, right, bottom


def write_inputs(folder: Path, photos: list[sources.SourcePhoto]) -> list[dict[str, Any]]:
    """Each photo's subject box cut from the original photo into ``folder`` (PNG); the background step's items
    (``training/backgrounds.run_request``: ``photo_id``, ``src``, ``dest``, the background's name and colour)."""
    folder.mkdir(parents=True, exist_ok=True)
    items = []
    for photo in photos:
        with Image.open(photo.photo) as opened:
            rgb = opened.convert("RGB")
        src = folder / f"{photo.photo_id}.box.png"
        rgb.crop(region(photo, rgb.size)).save(src, format="PNG")
        items.append({"photo_id": photo.photo_id, "src": str(src), "dest": str(folder / f"{photo.photo_id}.png"),
                      "background": BACKGROUND_NAME, "color": list(sources.BACKGROUND)})  # fmt: skip
    return items


def request_for(items: list[dict[str, Any]], model: Path, model_sha256: str) -> dict[str, Any]:
    """The ``cutout`` command's request: the training background step's (one plain colour per item)."""
    return {"schema": "iatdn-sheet-cutouts.v1", "mode": CUTOUT, "model": str(model), "model_sha256": model_sha256,
            "need_vram_gib": NEED_VRAM_GIB, "items": items}  # fmt: skip


def cut_photo(photo: sources.SourcePhoto, cut_box: Path) -> Image.Image:
    """The photo with its subject box replaced by the cut-out (``cut_box``, the step's output) and everything else
    the studio grey; the photo's size, so the subject box and the face keep their coordinates."""
    with Image.open(photo.photo) as opened:
        size = opened.size
    left, top, right, bottom = region(photo, size)
    with Image.open(cut_box) as opened:
        cut = opened.convert("RGB")
    if cut.size != (right - left, bottom - top):
        raise ValueError(f"the cut-out is {cut.size[0]}x{cut.size[1]}, not the box's {right - left}x{bottom - top}")
    out = Image.new("RGB", size, sources.BACKGROUND)
    out.paste(cut, (left, top))
    return out


def run(request_path: Path, events: Any) -> None:
    """The driver's ``cutout`` command (its own process, on the GPU): the training's background step."""
    from i_am_the_director_now.training import backgrounds

    backgrounds.run_request(request_path, events)
