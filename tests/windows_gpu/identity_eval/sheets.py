"""Contact sheets: labelled grids of frames and aligned faces (PNG, Pillow)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

LABEL_H = 16


def grid(rows: list[tuple[str, list[tuple[str, np.ndarray | None]]]], tile: tuple[int, int], path: Path, row_label_w: int = 150) -> Path:
    """``rows``: (row label, [(tile label, RGB image or None)]); every image is resized to ``tile``."""
    tw, th = tile
    cols = max((len(cells) for _, cells in rows), default=1)
    canvas = Image.new("RGB", (row_label_w + cols * tw, len(rows) * (th + LABEL_H)), (18, 18, 18))
    draw = ImageDraw.Draw(canvas)
    for r, (row_label, cells) in enumerate(rows):
        y = r * (th + LABEL_H)
        draw.text((4, y + LABEL_H + 4), row_label, fill=(235, 235, 235))
        for c, (label, image) in enumerate(cells):
            x = row_label_w + c * tw
            if image is not None:
                canvas.paste(Image.fromarray(np.ascontiguousarray(image)).resize((tw, th), Image.LANCZOS), (x, y + LABEL_H))
            draw.text((x + 3, y + 2), label, fill=(235, 235, 235))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)
    return path
