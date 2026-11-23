"""The actor's reference card (post-S13 L1c; Pillow + numpy): the five views laid out the way the Ingredients card's
own example sheet is (Lightricks' ComfyUI-LTXVideo ``example_workflows/assets/ingredients_input.jpg``): clean panels on
a plain light-grey studio background, separated by black gutters inside a black frame, no text.

* **Layout.** One row, in ``recipe.VIEWS`` order: the face close-up first (a portrait panel half as wide as it is
  tall), then the four full-body views (front, three-quarter, side, back), which share the rest of the width equally.
* **Size.** :data:`CARD_SIZE` 1536x896 (12:7): twice the product's default render size 768x448, the same aspect. The
  Ingredients path conditions on the sheet at the render size (``media/reference_sheet.py`` fits it into the output
  canvas; X5's sizing rule: the workflow stretches the sheet to the latent canvas without cropping), so a 12:7 card
  is never distorted at 768x448 and only scaled down.
* **Panels.** Each view's figure is found against its own studio background (per row, from the row's two edges, so a
  gradient or vignette is not the figure; pixels differing by more than :data:`FOREGROUND_DELTA` in any channel). A body view's figure box (with a small margin) is
  fitted whole into its panel, standing on a common floor line; the face close-up fills its panel (cover), centred on
  the figure and keeping the top of the head. The panel's free area is the view's own background colour.

The card is a pure function of the five view files (:func:`compose`); :func:`png_bytes` writes it without metadata.
"""

from __future__ import annotations

import io
from collections.abc import Mapping
from pathlib import Path

import numpy as np
from PIL import Image

from i_am_the_director_now.imagegen import recipe

CARD_SIZE = (1536, 896)
FRAME = 8  # black frame, pixels at CARD_SIZE
GUTTER = 8  # black gutter between panels
FACE_PANEL_ASPECT = 0.5  # width / height of the face close-up panel
FOREGROUND_DELTA = 28  # 0..255: a pixel this far from the background is the figure
EDGE_FRACTION = 0.03  # of the width: each row's background is read from this much at either edge
BODY_MARGIN = 0.04  # of the panel height: space above the head and below the feet
LAYOUT_VERSION = "iatdn-card-v1"


def background_colour(image: Image.Image) -> tuple[int, int, int]:
    """The median colour of the image's one-pixel border (the studio background)."""
    a = np.asarray(image.convert("RGB"))
    border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    return tuple(int(v) for v in np.median(border, axis=0))  # type: ignore[return-value]


def figure_box(image: Image.Image, colour: tuple[int, int, int] | None = None) -> tuple[int, int, int, int]:
    """(left, top, right, bottom) of what differs from the studio background; the whole image when nothing does.

    The background is modelled per row, from that row's left and right edges (:data:`EDGE_FRACTION` of the width
    each, medians) and interpolated across it, so a studio sweep's vertical gradient and a side vignette are not
    taken for the figure; ``colour`` (a flat background) replaces the model when given."""
    a = np.asarray(image.convert("RGB")).astype(np.float32)
    h, w = a.shape[:2]
    if colour is not None:
        background = np.broadcast_to(np.array(colour, dtype=np.float32), a.shape)
    else:
        edge = max(1, round(EDGE_FRACTION * w))
        left = np.median(a[:, :edge], axis=1)  # (h, 3)
        right = np.median(a[:, -edge:], axis=1)
        t = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :, None]
        background = left[:, None, :] * (1 - t) + right[:, None, :] * t
    mask = np.abs(a - background).max(axis=2) > FOREGROUND_DELTA
    rows = np.flatnonzero(mask.sum(axis=1) > max(2, w // 200))
    cols = np.flatnonzero(mask.sum(axis=0) > max(2, h // 200))
    if rows.size == 0 or cols.size == 0:
        return 0, 0, w, h
    return int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1


def panel_boxes(size: tuple[int, int] = CARD_SIZE) -> dict[str, tuple[int, int, int, int]]:
    """kind -> (left, top, width, height) of each panel on the card."""
    width, height = size
    inner_h = height - 2 * FRAME
    face_w = round(FACE_PANEL_ASPECT * inner_h)
    rest = width - 2 * FRAME - face_w - GUTTER * len(recipe.VIEWS[1:])
    body_w = rest / len(recipe.BODY_VIEWS)
    boxes = {recipe.FACE: (FRAME, FRAME, face_w, inner_h)}
    left = FRAME + face_w + GUTTER
    for i, kind in enumerate(recipe.BODY_VIEWS):
        right = FRAME + face_w + GUTTER + round((i + 1) * body_w + i * GUTTER)
        boxes[kind] = (round(left), FRAME, right - round(left), inner_h)
        left = right + GUTTER
    return boxes


def _face_panel(image: Image.Image, w: int, h: int) -> Image.Image:
    colour = background_colour(image)
    left, top, right, _ = figure_box(image)
    scale = max(w / image.width, h / image.height)
    scaled = image.resize((max(w, round(image.width * scale)), max(h, round(image.height * scale))), Image.Resampling.LANCZOS)
    cx = (left + right) / 2 * scale
    x = int(min(max(0, round(cx - w / 2)), scaled.width - w))
    y = int(min(max(0, round(top * scale - 0.06 * h)), scaled.height - h))
    return scaled.crop((x, y, x + w, y + h))


def _body_panel(image: Image.Image, w: int, h: int) -> Image.Image:
    colour = background_colour(image)
    left, top, right, bottom = figure_box(image)
    pad = round(0.02 * image.height)
    box = (max(0, left - pad), max(0, top - pad), min(image.width, right + pad), min(image.height, bottom + pad))
    figure = image.crop(box)
    usable_h = h * (1 - 2 * BODY_MARGIN)
    scale = min(usable_h / figure.height, (w * 0.96) / figure.width)
    fitted = figure.resize((max(1, round(figure.width * scale)), max(1, round(figure.height * scale))),
                           Image.Resampling.LANCZOS)  # fmt: skip
    panel = Image.new("RGB", (w, h), colour)
    panel.paste(fitted, ((w - fitted.width) // 2, round(h * (1 - BODY_MARGIN)) - fitted.height))
    return panel


def compose(views: Mapping[str, str | Path], size: tuple[int, int] = CARD_SIZE) -> tuple[Image.Image, dict[str, list[int]]]:
    """The card (RGB) from one image per view kind, and each panel's box ``[left, top, width, height]``."""
    missing = [k for k in recipe.VIEWS if k not in views]
    if missing:
        raise ValueError(f"a reference card needs every view; missing: {', '.join(missing)}")
    card = Image.new("RGB", size, (0, 0, 0))
    boxes = panel_boxes(size)
    for kind in recipe.VIEWS:
        left, top, w, h = boxes[kind]
        with Image.open(views[kind]) as opened:
            image = opened.convert("RGB")
        panel = _face_panel(image, w, h) if kind == recipe.FACE else _body_panel(image, w, h)
        card.paste(panel, (left, top))
    return card, {k: list(v) for k, v in boxes.items()}


def png_bytes(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()
