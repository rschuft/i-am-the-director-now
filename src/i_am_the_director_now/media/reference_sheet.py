"""The reference sheet identity hold's Ingredients mechanism conditions on (post-S13 I7; Pillow, no torch).

Lightricks' IC-LoRA Ingredients reads ONE composite image: a clean panel per visual element on a black
background with no text (per character a face close-up and a body view, one location panel), supplied at the
output size. This module composes that sheet from the references identity hold sends
(``domain/references.py`` ``msr_slots``: the user's usable subjects in slot order, then the background; with
none, the starting image as the one subject):

* **Panels.** Per subject: a face close-up, then the whole image; the background: the whole image. The face
  close-up is a deterministic crop (the app runs no face detector): a square of side
  ``recipe.SHEET_FACE_CROP_FRACTION`` of the image height (at most its width), horizontally centred, from the
  top edge, where a reference photo of a person usually has the head.
* **Layout.** The panels keep reading order (left to right, top to bottom) in a justified grid on a black
  canvas of the output size: every row count from 1 to the number of panels is tried, panels split evenly over
  the rows in order, each row scaled to the canvas width, the whole scaled down to fit the height; the layout
  with the most panel area wins (the card: "bigger panels carry over better"), fewer rows on a tie. Each panel
  is resized (Lanczos) into its box with its own aspect ratio; nothing is cropped beyond the face close-up and
  nothing is written on the sheet.
* **Identity.** The sheet is a pure function of the panel images' SHA-256, their roles and slots, the size and
  :data:`SHEET_VERSION`. :class:`SheetCache` stores it as ``<media root>\\sheets\\<key>.png`` (PNG, no metadata)
  and reuses it for every segment with the same inputs; it keeps the :data:`CACHE_ENTRIES` most recent sheets
  and deletes older ones when it writes a new one (the GPU lane renders one job at a time, so no other render
  uses them).

:func:`sheet_description` is the ``Reference sheet:`` part of the prompt: the panels in reading order, named by
the reference labels (the implicit starting image is "the main character").
"""

from __future__ import annotations

import hashlib
import io
import json
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

from i_am_the_director_now.inference import recipe

SHEET_VERSION = "iatdn-sheet-v1"
SHEETS_DIR = "sheets"
CACHE_ENTRIES = 8
MARGIN_FRACTION = 0.02  # of the canvas' short side: the outer margin and the gap between panels
FACE, FULL = "face", "full"
IMPLICIT_SUBJECT = "the main character"


@dataclass(frozen=True)
class SheetSource:
    """One reference as the sheet uses it (from a ``msr_slots`` entry)."""

    slot: int
    role: str  # "subject" | "background"
    source: str  # "user" | "implicit"
    label: str
    path: str
    sha256: str

    @classmethod
    def from_slot(cls, slot: dict[str, Any]) -> SheetSource:
        return cls(int(slot["slot"]), str(slot["role"]), str(slot["source"]), str(slot["label"]), str(slot["path"]),
                   str(slot["sha256"]))  # fmt: skip


@dataclass(frozen=True)
class Panel:
    slot: int
    kind: str  # FACE | FULL
    box: tuple[int, int, int, int]  # left, top, width, height on the canvas


@dataclass(frozen=True)
class Sheet:
    """A composed sheet on disk: its file, the file's SHA-256 and what it holds."""

    path: Path
    sha256: str
    key: str
    width: int
    height: int
    panels: tuple[Panel, ...]
    reused: bool

    def record(self) -> dict[str, Any]:
        return {"sha256": self.sha256, "key": self.key, "version": SHEET_VERSION, "width": self.width,
                "height": self.height, "reused": self.reused,
                "panels": [{"slot": p.slot, "kind": p.kind, "box": list(p.box)} for p in self.panels]}  # fmt: skip


def panel_order(sources: Sequence[SheetSource]) -> list[tuple[SheetSource, str]]:
    """The panels in reading order: subjects (face, then whole image) as given, then the background."""
    subjects = [s for s in sources if s.role != "background"]
    backgrounds = [s for s in sources if s.role == "background"]
    return [(s, kind) for s in subjects for kind in (FACE, FULL)] + [(s, FULL) for s in backgrounds]


def face_crop_box(width: int, height: int, fraction: float = recipe.SHEET_FACE_CROP_FRACTION) -> tuple[int, int, int, int]:
    """(left, top, right, bottom) of the deterministic face close-up of a ``width`` x ``height`` image."""
    side = max(1, min(width, round(fraction * height)))
    left = (width - side) // 2
    return left, 0, left + side, side


def layout(aspects: Sequence[float], width: int, height: int) -> list[tuple[int, int, int, int]]:
    """Boxes (left, top, width, height) for panels of the given aspect ratios, in order (see the module doc)."""
    n = len(aspects)
    if n == 0:
        return []
    margin = max(1, round(MARGIN_FRACTION * min(width, height)))
    inner_w, inner_h = width - 2 * margin, height - 2 * margin
    best: tuple[float, int, float, list[list[int]]] | None = None
    for rows in range(1, n + 1):
        base, extra = divmod(n, rows)
        groups, start = [], 0
        for r in range(rows):
            count = base + (1 if r < extra else 0)
            groups.append(list(range(start, start + count)))
            start += count
        heights = [(inner_w - margin * (len(g) - 1)) / sum(aspects[i] for i in g) for g in groups]
        total = sum(heights) + margin * (rows - 1)
        scale = min(1.0, (inner_h - margin * (rows - 1)) / (total - margin * (rows - 1)))
        area = sum(aspects[i] * (h * scale) ** 2 for g, h in zip(groups, heights) for i in g)
        if best is None or area > best[0] + 1e-6:
            best = (area, rows, scale, groups)
    assert best is not None
    _, rows, scale, groups = best
    heights = [(inner_w - margin * (len(g) - 1)) / sum(aspects[i] for i in g) * scale for g in groups]
    used_h = sum(heights) + margin * (rows - 1)
    top = margin + (inner_h - used_h) / 2
    boxes: dict[int, tuple[int, int, int, int]] = {}
    for g, h in zip(groups, heights):
        widths = [aspects[i] * h for i in g]
        used_w = sum(widths) + margin * (len(g) - 1)
        left = margin + (inner_w - used_w) / 2
        for i, w in zip(g, widths):
            boxes[i] = (round(left), round(top), max(1, round(w)), max(1, round(h)))
            left += w + margin
        top += h + margin
    return [boxes[i] for i in range(n)]


def _load(path: str) -> Image.Image:
    with Image.open(path) as opened:
        return ImageOps.exif_transpose(opened).convert("RGB")


def compose(sources: Sequence[SheetSource], width: int, height: int) -> tuple[Image.Image, tuple[Panel, ...]]:
    """The sheet image (RGB, ``width`` x ``height``) and its panels."""
    if not sources:
        raise ValueError("a reference sheet needs at least one reference")
    images = {s.slot: _load(s.path) for s in sources}
    order = panel_order(sources)
    crops: list[Image.Image] = []
    for source, kind in order:
        image = images[source.slot]
        crops.append(image.crop(face_crop_box(*image.size)) if kind == FACE else image)
    boxes = layout([c.width / c.height for c in crops], width, height)
    canvas = Image.new("RGB", (width, height), (0, 0, 0))
    panels = []
    for (source, kind), crop, (left, top, w, h) in zip(order, crops, boxes):
        canvas.paste(crop.resize((w, h), Image.Resampling.LANCZOS), (left, top))
        panels.append(Panel(source.slot, kind, (left, top, w, h)))
    return canvas, tuple(panels)


def sheet_key(sources: Sequence[SheetSource], width: int, height: int) -> str:
    """The content key of the sheet ``compose`` makes from these inputs."""
    identity = {"version": SHEET_VERSION, "size": [width, height], "face_crop": recipe.SHEET_FACE_CROP_FRACTION,
                "panels": [[s.slot, s.role, s.sha256] for s in sources]}  # fmt: skip
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode("utf-8")).hexdigest()[:32]


def png_bytes(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")  # no metadata; Pillow's PNG encoder is deterministic
    return buffer.getvalue()


def sheet_description(sources: Sequence[SheetSource]) -> str:
    """The ``Reference sheet:`` text: each panel in reading order, by the reference's label."""
    parts = []
    for number, (source, kind) in enumerate(panel_order(sources), 1):
        name = IMPLICIT_SUBJECT if source.source == "implicit" else source.label
        if source.role == "background":
            parts.append(f"Panel {number}: the location, {name}.")
        elif kind == FACE:
            parts.append(f"Panel {number}: {name}, a close-up of the face.")
        else:
            parts.append(f"Panel {number}: {name}, full view.")
    return "Black background, no text. " + " ".join(parts)


def two_part_prompt(sources: Sequence[SheetSource], prompt: str, max_chars: int) -> tuple[str, str] | None:
    """``(prompt, prefix)``: the card's two-part prompt, or ``None`` if it would exceed ``max_chars``."""
    prefix = f"Reference sheet: {sheet_description(sources)}"
    composed = f"{prefix} Generated video: {prompt}"
    if len(composed) <= max_chars:
        return composed, prefix
    prefix = "Reference sheet: the characters and the setting shown on the sheet."
    composed = f"{prefix} Generated video: {prompt}"
    return (composed, prefix) if len(composed) <= max_chars else None


class SheetCache:
    """Composed sheets by content key under ``<media root>\\sheets`` (see the module doc)."""

    def __init__(self, root: Path, entries: int = CACHE_ENTRIES) -> None:
        self.root = Path(root)
        self.entries = entries

    @classmethod
    def for_media(cls, media: Any) -> SheetCache:
        return cls(Path(media.uploads_root).parent / SHEETS_DIR)

    def sheet(self, sources: Sequence[SheetSource], width: int, height: int) -> Sheet:
        key = sheet_key(sources, width, height)
        path = self.root / f"{key}.png"
        if path.is_file():
            data = path.read_bytes()
            reused = True
            _, panels = _panels_only(sources, width, height)
        else:
            image, panels = compose(sources, width, height)
            data = png_bytes(image)
            self.root.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f"{key}.{os.getpid()}.tmp")
            tmp.write_bytes(data)
            os.replace(tmp, path)
            reused = False
            self._prune(keep=path)
        os.utime(path)  # most recently used
        sha = hashlib.sha256(data).hexdigest()
        return Sheet(Path(os.path.realpath(path)), sha, key, width, height, panels, reused)

    def _prune(self, keep: Path) -> None:
        sheets = sorted((p for p in self.root.glob("*.png") if p != keep), key=lambda p: p.stat().st_mtime_ns,
                        reverse=True)  # fmt: skip
        for old in sheets[self.entries - 1 :]:
            try:
                old.unlink()
            except OSError:
                pass  # retried at the next write


def _panels_only(sources: Sequence[SheetSource], width: int, height: int) -> tuple[None, tuple[Panel, ...]]:
    """The panels of a cached sheet (the layout from the images' sizes, without composing)."""
    order = panel_order(sources)
    sizes = {}
    for s in sources:
        with Image.open(s.path) as opened:
            sizes[s.slot] = ImageOps.exif_transpose(opened).size
    aspects = []
    for source, kind in order:
        w, h = sizes[source.slot]
        if kind == FACE:
            left, top, right, bottom = face_crop_box(w, h)
            w, h = right - left, bottom - top
        aspects.append(w / h)
    boxes = layout(aspects, width, height)
    return None, tuple(Panel(s.slot, kind, box) for (s, kind), box in zip(order, boxes))
