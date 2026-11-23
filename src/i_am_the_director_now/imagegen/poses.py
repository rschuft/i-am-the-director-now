"""Canonical pose guides for the sheet's views (post-S13 L1c; Pillow only, drawn here, never downloaded).

Each guide is a plain grey mannequin on the studio grey the views are rendered on (``recipe.BACKGROUND``), at the
view's render size: a face close-up framing (head and shoulders, facing the camera) and four standing full-body
poses (front, three-quarter, side, back) with the arms relaxed. The face direction is marked (eyes and nose on the
front, shifted on the three-quarter, a nose profile on the side, none on the back, where the head is the darker
hair shade); limbs on the far side of the body are drawn darker. Proportions: eight head heights, the figure filling
90 % of the image height. A guide is a pure function of its kind and size; :func:`write_guides` stores them as PNG
(no metadata) for a render.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

from i_am_the_director_now.imagegen import recipe

FIGURE = (150, 150, 150)
FAR = (118, 118, 118)  # limbs on the far side
HAIR = (96, 96, 96)
MARK = (60, 60, 60)  # eyes and nose


def _limb(draw: ImageDraw.ImageDraw, points: list[tuple[float, float]], width: float, colour: tuple[int, int, int]) -> None:
    pts = [(round(x), round(y)) for x, y in points]
    draw.line(pts, fill=colour, width=max(1, round(width)), joint="curve")
    r = width / 2
    for x, y in pts:
        draw.ellipse((x - r, y - r, x + r, y + r), fill=colour)


def _body(kind: str, size: tuple[int, int]) -> Image.Image:
    w, h = size
    image = Image.new("RGB", size, recipe.BACKGROUND)
    draw = ImageDraw.Draw(image)
    unit = 0.90 * h / 8  # one head height
    top = 0.05 * h
    cx = w / 2

    def y(heads: float) -> float:
        return top + heads * unit

    # widths (half, in head units) and the profile offset by view
    shoulders = {recipe.FRONT: 0.95, recipe.BACK: 0.95, recipe.THREE_QUARTER: 0.72, recipe.SIDE: 0.32}[kind]
    hips = {recipe.FRONT: 0.62, recipe.BACK: 0.62, recipe.THREE_QUARTER: 0.5, recipe.SIDE: 0.3}[kind]
    limb = 0.36 * unit
    leg = 0.44 * unit
    turned = kind in (recipe.THREE_QUARTER, recipe.SIDE)
    sway = {recipe.THREE_QUARTER: -0.12, recipe.SIDE: -0.05}.get(kind, 0.0) * unit  # the facing side is image-left

    def arm(side: int, colour: tuple[int, int, int]) -> None:
        sx = cx + side * shoulders * unit
        out = 0.18 if not turned else 0.08
        _limb(draw, [(sx, y(1.55)), (sx + side * out * unit, y(2.9)), (sx + side * (out + 0.05) * unit, y(3.95))],
              limb, colour)  # fmt: skip
        hx, hy = sx + side * (out + 0.05) * unit, y(4.25)
        draw.ellipse((hx - 0.17 * unit, hy - 0.3 * unit, hx + 0.17 * unit, hy + 0.3 * unit), fill=colour)

    def legs(side: int, colour: tuple[int, int, int], forward: float = 0.0) -> None:
        hx = cx + side * hips * 0.62 * unit
        ankle = (cx + side * 0.28 * unit + forward * unit, y(7.75))
        _limb(draw, [(hx, y(4.0)), (hx + forward * 0.5 * unit + side * 0.04 * unit, y(5.95)), ankle], leg, colour)
        toe = -0.42 if kind in (recipe.SIDE, recipe.THREE_QUARTER) else 0.0
        fx, fy = ankle[0] + toe * unit, y(7.95)
        draw.ellipse((fx - 0.26 * unit, fy - 0.13 * unit, fx + 0.26 * unit, fy + 0.13 * unit), fill=colour)

    # far limbs first (darker), then the torso, then near limbs
    if kind == recipe.SIDE:
        arm(1, FAR)
        legs(1, FAR, forward=0.12)
    elif kind == recipe.THREE_QUARTER:
        arm(1, FAR)
        legs(1, FAR)
    torso = [(cx - shoulders * unit + sway, y(1.45)), (cx + shoulders * unit + sway, y(1.45)),
             (cx + hips * unit, y(4.1)), (cx - hips * unit, y(4.1))]  # fmt: skip
    draw.polygon([(round(a), round(b)) for a, b in torso], fill=FIGURE)
    draw.rounded_rectangle((round(cx - 0.2 * unit + sway), round(y(0.95)), round(cx + 0.2 * unit + sway), round(y(1.6))),
                           radius=round(0.1 * unit), fill=FIGURE)  # neck  # fmt: skip
    if kind in (recipe.FRONT, recipe.BACK):
        arm(-1, FIGURE)
        arm(1, FIGURE)
        legs(-1, FIGURE)
        legs(1, FIGURE)
    else:
        legs(-1, FIGURE, forward=-0.08 if kind == recipe.SIDE else 0.0)
        arm(-1 if kind == recipe.THREE_QUARTER else 0, FIGURE)
    _head(draw, kind, cx + sway * 1.6, y(0.5), 0.36 * unit, 0.5 * unit)
    return image


def _head(draw: ImageDraw.ImageDraw, kind: str, x: float, y: float, rx: float, ry: float) -> None:
    fill = HAIR if kind == recipe.BACK else FIGURE
    draw.ellipse((round(x - rx), round(y - ry), round(x + rx), round(y + ry)), fill=fill)
    if kind == recipe.BACK:
        return
    eye = max(2, round(0.1 * rx))
    if kind in (recipe.FRONT, recipe.FACE):
        for side in (-1, 1):
            ex = x + side * 0.38 * rx
            draw.ellipse((round(ex - eye), round(y - 0.1 * ry - eye), round(ex + eye), round(y - 0.1 * ry + eye)), fill=MARK)
        draw.line([(round(x), round(y - 0.02 * ry)), (round(x), round(y + 0.25 * ry))], fill=MARK, width=max(1, eye))
        draw.line([(round(x - 0.25 * rx), round(y + 0.5 * ry)), (round(x + 0.25 * rx), round(y + 0.5 * ry))], fill=MARK,
                  width=max(1, eye))  # fmt: skip
        draw.chord((round(x - rx), round(y - ry), round(x + rx), round(y + ry)), 200, 340, fill=HAIR)
    elif kind == recipe.THREE_QUARTER:
        for ex in (x - 0.55 * rx, x - 0.05 * rx):
            draw.ellipse((round(ex - eye), round(y - 0.1 * ry - eye), round(ex + eye), round(y - 0.1 * ry + eye)), fill=MARK)
        draw.polygon([(round(x - 0.45 * rx), round(y)), (round(x - 0.72 * rx), round(y + 0.25 * ry)),
                      (round(x - 0.4 * rx), round(y + 0.25 * ry))], fill=MARK)  # fmt: skip
        draw.pieslice((round(x - 0.6 * rx), round(y - ry), round(x + rx), round(y + 0.9 * ry)), 250, 100, fill=HAIR)
    elif kind == recipe.SIDE:
        draw.polygon([(round(x - 0.9 * rx), round(y - 0.05 * ry)), (round(x - 1.18 * rx), round(y + 0.22 * ry)),
                      (round(x - 0.88 * rx), round(y + 0.3 * ry))], fill=FIGURE)  # nose  # fmt: skip
        ex = x - 0.62 * rx
        draw.ellipse((round(ex - eye), round(y - 0.1 * ry - eye), round(ex + eye), round(y - 0.1 * ry + eye)), fill=MARK)
        draw.pieslice((round(x - 0.3 * rx), round(y - ry), round(x + rx), round(y + 0.95 * ry)), 260, 110, fill=HAIR)


def _face(size: tuple[int, int]) -> Image.Image:
    w, h = size
    image = Image.new("RGB", size, recipe.BACKGROUND)
    draw = ImageDraw.Draw(image)
    cx = w / 2
    rx, ry = 0.21 * w, 0.215 * h
    cy = 0.4 * h
    draw.rounded_rectangle((round(cx - 0.11 * w), round(cy + 0.7 * ry), round(cx + 0.11 * w), round(cy + 1.45 * ry)),
                           radius=round(0.05 * w), fill=FIGURE)  # neck  # fmt: skip
    draw.polygon([(round(cx - 0.18 * w), round(cy + 1.3 * ry)), (round(cx + 0.18 * w), round(cy + 1.3 * ry)),
                  (round(w * 0.97), round(h * 1.0)), (round(w * 0.03), round(h * 1.0))], fill=FIGURE)  # shoulders  # fmt: skip
    _head(draw, recipe.FACE, cx, cy, rx, ry)
    return image


def pose_guide(kind: str, size: tuple[int, int] | None = None) -> Image.Image:
    """The guide image of a view (``recipe.SIZES[kind]`` unless ``size`` is given)."""
    if kind not in recipe.VIEWS:
        raise ValueError(f"a pose guide is one of {', '.join(recipe.VIEWS)}")
    size = size or recipe.SIZES[kind]
    return _face(size) if kind == recipe.FACE else _body(kind, size)


def write_guides(folder: Path, kinds: tuple[str, ...] = recipe.VIEWS) -> dict[str, Path]:
    """Write each kind's guide as ``pose-<kind>.png`` in ``folder``; returns kind -> path."""
    folder.mkdir(parents=True, exist_ok=True)
    out = {}
    for kind in kinds:
        path = folder / f"pose-{kind}.png"
        pose_guide(kind).save(path, format="PNG")
        out[kind] = path
    return out
