"""The face sheets identity hold's MSR adapter reads (Pillow, no torch).

**Face sheets** (W34, identity hold through the MSR adapter): a Face & hair subject reaches the adapter as ONE face
sheet per person (:func:`compose_face_sheet`, :meth:`SheetCache.face_sheet`), not as its tight face-and-hair crop: the
crop alone, fitted to the render frame, filled the frame height and the renders copied that framing (a giant head).
The sheet is the render's size, white (the plugin pads with white; its validation sheets sit on a light studio
background), the person's face-and-hair crops (at most ``recipe.MSR_FACE_SHEET_VIEWS``: the photos' faces, an actor's
head views) side by side in one row, each panel ``recipe.MSR_FACE_SHEET_HEAD_FRACTION`` of the height (scaled down
only when the row would not fit the width), centred, with the sheet's margin between them. Its key is the crops'
SHA-256, the size, the fraction and :data:`FACE_SHEET_VERSION`.

**The cache.** :class:`SheetCache` stores a sheet as ``<media root>\\sheets\\<key>.png`` (PNG, no metadata) and reuses it
for every segment with the same inputs; it keeps the :data:`CACHE_ENTRIES` most recent sheets and deletes older ones
when it writes a new one (the GPU lane renders one job at a time, so no other render uses them).

Post-S13 W37 removed the Ingredients reference sheet (I7: every reference composed into one sheet on black for the
IC-LoRA, with its two-part prompt). Sheets it left in the cache folder go as the cache rotates, or with the history
that used them (``persistence/store.py`` reads their keys from the old recipes).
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

FACE_SHEET_VERSION = "iatdn-face-sheet-v1"  # W34: MSR's sheet of a Face & hair person
FACE_SHEET_BACKGROUND = (255, 255, 255)
SHEETS_DIR = "sheets"
CACHE_ENTRIES = 8
MARGIN_FRACTION = 0.02  # of the canvas' short side: the outer margin and the gap between panels
FACE = "face"  # a face sheet's panel kind


@dataclass(frozen=True)
class Panel:
    slot: int
    kind: str  # FACE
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
    version: str = FACE_SHEET_VERSION

    def record(self) -> dict[str, Any]:
        return {"sha256": self.sha256, "key": self.key, "version": self.version, "width": self.width,
                "height": self.height, "reused": self.reused,
                "panels": [{"slot": p.slot, "kind": p.kind, "box": list(p.box)} for p in self.panels]}  # fmt: skip


def _load(path: str) -> Image.Image:
    with Image.open(path) as opened:
        return ImageOps.exif_transpose(opened).convert("RGB")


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


class SheetCache:
    """Composed sheets by content key under ``<media root>\\sheets`` (see the module doc)."""

    def __init__(self, root: Path, entries: int = CACHE_ENTRIES) -> None:
        self.root = Path(root)
        self.entries = entries

    @classmethod
    def for_media(cls, media: Any) -> SheetCache:
        return cls(Path(media.uploads_root).parent / SHEETS_DIR)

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

