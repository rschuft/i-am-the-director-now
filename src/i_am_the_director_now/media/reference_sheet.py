"""The reference sheet identity hold's Ingredients mechanism conditions on (Pillow, no torch).

Lightricks' IC-LoRA Ingredients reads ONE composite image: a clean panel per visual element on a black
background with no text (per character a face close-up and a body turnaround, one location panel), supplied at the
output size. This module composes that sheet from the references identity hold sends
(``domain/references.py`` ``msr_slots``: the user's usable subjects in slot order, then the background; with
none, the starting image as the one subject):

* **Panels.** A subject with several views (:class:`SheetView`, supplied by the caller: a face close-up, a
  three-quarter view, a profile, a full-body view) gets one panel per view, in that order (:data:`VIEW_KINDS`),
  whatever order they were given in. A subject with one image (every reference today: a *single-view sheet*) gets
  a face close-up cut from it and the whole image. The face close-up is then a deterministic crop (the app runs no
  face detector): a square of side ``recipe.SHEET_FACE_CROP_FRACTION`` of the image height (at most its width),
  horizontally centred, from the top edge, where a reference photo of a person usually has the head. The
  background is one panel (its whole image).
* **Layout.** The panels keep reading order (left to right, top to bottom) in a justified grid on a black
  canvas of the output size: every row count from 1 to the number of panels is tried, panels split evenly over
  the rows in order, each row scaled to the canvas width, the whole scaled down to fit the height; the layout
  with the most panel area wins (the card: "bigger panels carry over better"), fewer rows on a tie. Each panel
  is resized (Lanczos) into its box with its own aspect ratio; nothing is cropped beyond the face close-up and
  nothing is written on the sheet.
* **Identity.** The sheet is a pure function of the images' SHA-256, their roles, slots and view kinds, the size
  and :data:`SHEET_VERSION` (a single-view subject's key is the one it had before views existed).
  :class:`SheetCache` stores it as ``<media root>\\sheets\\<key>.png`` (PNG, no metadata) and reuses it for every
  segment with the same inputs; it keeps the :data:`CACHE_ENTRIES` most recent sheets and deletes older ones when
  it writes a new one (the GPU lane renders one job at a time, so no other render uses them).

:func:`sheet_description` is the ``Reference sheet:`` part of the prompt: the panels in reading order, named by
the reference labels (the implicit starting image is "the main character").

**Face sheets** (W34, identity hold through the MSR adapter): a Face & hair subject reaches the adapter as ONE face
sheet per person (:func:`compose_face_sheet`, :meth:`SheetCache.face_sheet`), not as its tight face-and-hair crop: the
crop alone, fitted to the render frame, filled the frame height and the renders copied that framing (a giant head).
The sheet is the render's size, white (the plugin pads with white; its validation sheets sit on a light studio
background), the person's face-and-hair crops (at most ``recipe.MSR_FACE_SHEET_VIEWS``: the photos' faces, an actor's
head views) side by side in one row, each panel ``recipe.MSR_FACE_SHEET_HEAD_FRACTION`` of the height (scaled down
only when the row would not fit the width), centred, with the sheet's margin between them. Its key is the crops'
SHA-256, the size, the fraction and :data:`FACE_SHEET_VERSION`; it shares the cache below.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

from i_am_the_director_now.inference import recipe

SHEET_VERSION = "iatdn-sheet-v1"
FACE_SHEET_VERSION = "iatdn-face-sheet-v1"  # W34: MSR's sheet of a Face & hair person
FACE_SHEET_BACKGROUND = (255, 255, 255)
SHEETS_DIR = "sheets"
CACHE_ENTRIES = 8
MARGIN_FRACTION = 0.02  # of the canvas' short side: the outer margin and the gap between panels
FACE, FULL = "face", "full"
THREE_QUARTER, PROFILE = "three_quarter", "profile"
VIEW_KINDS = (FACE, THREE_QUARTER, PROFILE, FULL)  # a subject's views, in sheet order
CARD = "sheet"  # an actor's accepted reference card (imagegen/sheet.py), the subject's one panel
_VIEW_WORDS = {FACE: "a close-up of the face", THREE_QUARTER: "three-quarter view", PROFILE: "profile view",
               FULL: "full view", CARD: ("a reference card: a face close-up and front, three-quarter, side and back "
                                         "full-body views")}  # fmt: skip
IMPLICIT_SUBJECT = "the main character"


@dataclass(frozen=True)
class SheetView:
    """One supplied view of a subject (the Cast slice supplies these)."""

    kind: str  # one of VIEW_KINDS
    path: str
    sha256: str

    def __post_init__(self) -> None:
        if self.kind not in VIEW_KINDS and self.kind != CARD:
            raise ValueError(f"a sheet view is one of {', '.join(VIEW_KINDS)} or {CARD}, not {self.kind!r}")


@dataclass(frozen=True)
class SheetSource:
    """One reference as the sheet uses it (from a ``msr_slots`` entry)."""

    slot: int
    role: str  # "subject" | "background"
    source: str  # "user" | "implicit"
    label: str
    path: str
    sha256: str
    views: tuple[SheetView, ...] = ()  # several views of a subject; empty: the one image above (single-view)

    def __post_init__(self) -> None:
        if self.views and self.role == "background":
            raise ValueError("a background is one panel; only a subject has views")
        kinds = [v.kind for v in self.views]
        if len(set(kinds)) != len(kinds):
            raise ValueError("a subject has at most one view of each kind")
        if CARD in kinds and len(kinds) != 1:
            raise ValueError("a subject with a reference card has no other views")

    @property
    def ordered_views(self) -> tuple[SheetView, ...]:
        return tuple(sorted(self.views, key=lambda v: (VIEW_KINDS + (CARD,)).index(v.kind)))

    @classmethod
    def from_slot(cls, slot: dict[str, Any]) -> SheetSource:
        views = tuple(SheetView(str(v["kind"]), str(v["path"]), str(v["sha256"])) for v in slot.get("views", ()))
        return cls(int(slot["slot"]), str(slot["role"]), str(slot["source"]), str(slot["label"]), str(slot["path"]),
                   str(slot["sha256"]), views)  # fmt: skip


@dataclass(frozen=True)
class Panel:
    slot: int
    kind: str  # one of VIEW_KINDS
    box: tuple[int, int, int, int]  # left, top, width, height on the canvas
    supplied: bool = False  # a supplied view (else cut from / the whole of the single image)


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
    version: str = SHEET_VERSION

    def record(self) -> dict[str, Any]:
        record = {"sha256": self.sha256, "key": self.key, "version": self.version, "width": self.width,
                  "height": self.height, "reused": self.reused,
                  "panels": [{"slot": p.slot, "kind": p.kind, "box": list(p.box)} for p in self.panels]}  # fmt: skip
        if any(p.supplied for p in self.panels):
            record["views"] = "multi"
        return record


# (source, kind, the image path the panel shows, whether it is cut to the face close-up, supplied view)
_PanelSpec = tuple[SheetSource, str, str, bool, bool]


def panel_specs(sources: Sequence[SheetSource]) -> list[_PanelSpec]:
    """The panels in reading order: subjects (their views, else face crop then whole image) as given, then the background."""
    specs: list[_PanelSpec] = []
    for s in sources:
        if s.role == "background":
            continue
        if s.views:
            specs += [(s, v.kind, v.path, False, True) for v in s.ordered_views]
        else:
            specs += [(s, FACE, s.path, True, False), (s, FULL, s.path, False, False)]
    specs += [(s, FULL, s.path, False, False) for s in sources if s.role == "background"]
    return specs


def panel_order(sources: Sequence[SheetSource]) -> list[tuple[SheetSource, str]]:
    """The panels in reading order as (source, kind)."""
    return [(s, kind) for s, kind, _, _, _ in panel_specs(sources)]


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
    specs = panel_specs(sources)
    images: dict[str, Image.Image] = {}
    crops: list[Image.Image] = []
    for _, _, path, cut, _ in specs:
        if path not in images:
            images[path] = _load(path)
        image = images[path]
        crops.append(image.crop(face_crop_box(*image.size)) if cut else image)
    boxes = layout([c.width / c.height for c in crops], width, height)
    canvas = Image.new("RGB", (width, height), (0, 0, 0))
    panels = []
    for (source, kind, _, _, supplied), crop, (left, top, w, h) in zip(specs, crops, boxes):
        canvas.paste(crop.resize((w, h), Image.Resampling.LANCZOS), (left, top))
        panels.append(Panel(source.slot, kind, (left, top, w, h), supplied))
    return canvas, tuple(panels)


def sheet_key(sources: Sequence[SheetSource], width: int, height: int) -> str:
    """The content key of the sheet ``compose`` makes from these inputs."""
    panels: list[list[Any]] = []
    for s in sources:
        entry: list[Any] = [s.slot, s.role, s.sha256]
        if s.views:  # absent for a single-view subject: its key is the one it had before views existed
            entry.append([[v.kind, v.sha256] for v in s.ordered_views])
        panels.append(entry)
    identity = {"version": SHEET_VERSION, "size": [width, height], "face_crop": recipe.SHEET_FACE_CROP_FRACTION,
                "panels": panels}  # fmt: skip
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode("utf-8")).hexdigest()[:32]


def face_sheet_layout(aspects: Sequence[float], width: int, height: int,
                      fraction: float = recipe.MSR_FACE_SHEET_HEAD_FRACTION) -> list[tuple[int, int, int, int]]:  # fmt: skip
    """Boxes (left, top, width, height) of a face sheet's panels (see the module doc): one centred row, each panel
    ``fraction`` of the canvas height, the row scaled down only when it would not fit inside the margins."""
    if not aspects:
        return []
    margin = max(1, round(MARGIN_FRACTION * min(width, height)))
    panel_h = fraction * height
    gaps = margin * (len(aspects) - 1)
    row_w = sum(aspects) * panel_h + gaps
    inner_w, inner_h = width - 2 * margin, height - 2 * margin
    scale = min(1.0, (inner_w - gaps) / (row_w - gaps), inner_h / panel_h)
    panel_h *= scale
    widths = [a * panel_h for a in aspects]
    left = (width - (sum(widths) + gaps)) / 2
    top = round((height - panel_h) / 2)
    boxes = []
    for w in widths:
        boxes.append((round(left), top, max(1, round(w)), max(1, round(panel_h))))
        left += w + margin
    return boxes


def compose_face_sheet(heads: Sequence[str], width: int, height: int, slot: int = 1
                       ) -> tuple[Image.Image, tuple[Panel, ...]]:  # fmt: skip
    """A face sheet (RGB, ``width`` x ``height``, white) of the face-and-hair crops ``heads`` (paths, in order)."""
    if not heads:
        raise ValueError("a face sheet needs at least one face")
    images = [_load(path) for path in heads]
    boxes = face_sheet_layout([im.width / im.height for im in images], width, height)
    canvas = Image.new("RGB", (width, height), FACE_SHEET_BACKGROUND)
    for image, (left, top, w, h) in zip(images, boxes, strict=True):
        canvas.paste(image.resize((w, h), Image.Resampling.LANCZOS), (left, top))
    return canvas, tuple(Panel(slot, FACE, box) for box in boxes)


def face_sheet_key(shas: Sequence[str], width: int, height: int) -> str:
    """The content key of the face sheet :func:`compose_face_sheet` makes from these crops."""
    identity = {"version": FACE_SHEET_VERSION, "size": [width, height], "fraction": recipe.MSR_FACE_SHEET_HEAD_FRACTION,
                "faces": list(shas)}  # fmt: skip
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
        else:
            parts.append(f"Panel {number}: {name}, {_VIEW_WORDS[kind]}.")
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
        return self._stored(sheet_key(sources, width, height), width, height, lambda: _panels_only(sources, width, height),
                            lambda: compose(sources, width, height), SHEET_VERSION)  # fmt: skip

    def face_sheet(self, heads: Sequence[tuple[str, str]], width: int, height: int, slot: int = 1) -> Sheet:
        """W34: the face sheet of one person's face-and-hair crops ``heads`` (``(path, sha256)``, in order)."""
        paths = [path for path, _ in heads]

        def panels() -> tuple[Panel, ...]:
            sizes = []
            for path in paths:
                with Image.open(path) as opened:
                    sizes.append(ImageOps.exif_transpose(opened).size)
            boxes = face_sheet_layout([w / h for w, h in sizes], width, height)
            return tuple(Panel(slot, FACE, box) for box in boxes)

        return self._stored(face_sheet_key([sha for _, sha in heads], width, height), width, height, panels,
                            lambda: compose_face_sheet(paths, width, height, slot), FACE_SHEET_VERSION)  # fmt: skip

    def _stored(self, key: str, width: int, height: int, panels_only: Callable[[], tuple[Panel, ...]],
                make: Callable[[], tuple[Image.Image, tuple[Panel, ...]]], version: str) -> Sheet:
        path = self.root / f"{key}.png"
        if path.is_file():
            data = path.read_bytes()
            reused = True
            panels = panels_only()
        else:
            image, panels = make()
            data = png_bytes(image)
            self.root.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f"{key}.{os.getpid()}.tmp")
            tmp.write_bytes(data)
            os.replace(tmp, path)
            reused = False
            self._prune(keep=path)
        os.utime(path)  # most recently used
        sha = hashlib.sha256(data).hexdigest()
        return Sheet(Path(os.path.realpath(path)), sha, key, width, height, panels, reused, version)

    def _prune(self, keep: Path) -> None:
        sheets = sorted((p for p in self.root.glob("*.png") if p != keep), key=lambda p: p.stat().st_mtime_ns,
                        reverse=True)  # fmt: skip
        for old in sheets[self.entries - 1 :]:
            try:
                old.unlink()
            except OSError:
                pass  # retried at the next write


def _panels_only(sources: Sequence[SheetSource], width: int, height: int) -> tuple[Panel, ...]:
    """The panels of a cached sheet (the layout from the images' sizes, without composing)."""
    specs = panel_specs(sources)
    sizes: dict[str, tuple[int, int]] = {}
    aspects = []
    for _, _, path, cut, _ in specs:
        if path not in sizes:
            with Image.open(path) as opened:
                sizes[path] = ImageOps.exif_transpose(opened).size
        w, h = sizes[path]
        if cut:
            left, top, right, bottom = face_crop_box(w, h)
            w, h = right - left, bottom - top
        aspects.append(w / h)
    boxes = layout(aspects, width, height)
    return tuple(Panel(s.slot, kind, box, supplied) for (s, kind, _, _, supplied), box in zip(specs, boxes))
