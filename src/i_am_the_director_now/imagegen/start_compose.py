"""The pixels of a Fit or Generate start (post-S13 S1): what the image model is given, and the first frame it becomes.

**Fit** (``media/fitting.py`` places the photo):

* *Original pixels* (:func:`original_pixels`): the upload decoded exactly as a Fill start decodes it
  (``anchors.decode_upload``: orientation, sRGB, RGB) and scaled to its fitted box with the same antialiased Lanczos
  filter. These are the photo's pixels in the first frame, bit for bit.
* *The model's canvas* (:func:`model_canvas`): the scene's shape at the edit size (``imagegen/still.edit_size``, about
  one megapixel), plain :data:`FILL` grey, with the photo scaled into the same box (``FitBox.scaled``). The prompt asks
  the model to fill the grey margins (``config/guidance/tasks/start-fit.md``).
* *The margin fill* (post-S13 F1, the Owner's diagnosis of 2026-11-25: "blank or noise ... sometimes noise with the
  colors from the original palette"): the inpainting pipelines read the whole canvas, margins included, as their
  reference picture (``dev/start_s1/PREDECLARED.md``, addendum F1), so what the margins hold may steer what the model
  paints there. :data:`MARGIN_FILLS` names the choices (:func:`margin_filled`); :data:`GREY` (S1's plain grey) is the
  default and the only one the edit path takes (its prompt names the grey bands). Every fill leaves the photo's box
  exactly as the grey canvas has it.
* *The inpainting mask* (:func:`inpaint_mask`, post-S13 S1b): with an inpainting pipeline (``imagegen/driver.py``) the
  model repaints only the canvas's margins plus :data:`INPAINT_OVERLAP_PX` pixels into the photo next to each, and
  keeps the rest of the photo's latents at every step; the masked part starts from noise (``start_jobs``'s strength),
  not from the grey.
* *The composite* (:func:`composite`): the model's output scaled to the scene's size, then the original pixels pasted
  back over their box, exactly. The model redraws the photo too, slightly differently; so that its margins meet the
  original pixels without a step, a narrow seam blend works **inside the margins only** (never over an original pixel):
  along each edge of the box, the difference between the original pixels and the model's own rendition of them (each
  edge pixel's difference, averaged over :data:`SMOOTH_PX` pixels along the edge) is added to the model's margin pixels,
  fully next to the edge and fading linearly to nothing :data:`FEATHER_PX` pixels into the margin. Farther out the
  margin is the model's output unchanged.

**Generate**: the model's picture at the edit size, scaled to cover the scene and cut in the middle
(:func:`generated`; the edit size has the scene's shape within the rounding to multiples of 16).

PIL and numpy only (no torch); nothing here logs a name or a path.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFilter, ImageOps

from i_am_the_director_now.media import anchors
from i_am_the_director_now.media.fitting import FitBox, fit_box

FILL = (128, 128, 128)  # the empty margins on the model's canvas: plain mid grey
FEATHER_PX = 8  # scene pixels into a margin over which the seam blend fades out
SMOOTH_PX = 9  # the edge difference is averaged over this many pixels along the edge (odd)
INPAINT_OVERLAP_PX = 16  # S1b: canvas pixels the inpainting mask reaches into the photo along each margin (<= 16)

# Post-S13 F1: what the inpainting canvas's margins hold (see the module; :func:`margin_filled`).
GREY = "grey"  # S1's plain FILL grey (the default; the edit path's only fill)
BLANK = "blank"  # BLANK_RGB everywhere: the empty canvas, no colour of the photo's
NOISE = "noise"  # uniform RGB noise: every channel of every pixel drawn from 0..255 (FILL_SEED)
PALETTE = "palette"  # each pixel one of the photo's own pixels (whole RGB triples), drawn uniformly (FILL_SEED)
EDGE = "edge"  # the photo's outermost columns / rows stretched outward, then a Gaussian blur of EDGE_BLUR_PX
MARGIN_FILLS = (GREY, BLANK, NOISE, PALETTE, EDGE)
BLANK_RGB = (0, 0, 0)
FILL_SEED = 20261125  # the noise of NOISE and PALETTE (fixed: the same margins for every attempt)
EDGE_BLUR_PX = 24  # canvas pixels: the Gaussian's standard deviation (PIL's GaussianBlur radius)


def decoded(source: Path) -> Image.Image:
    """The upload as every start decodes it (raises ``anchors.AnchorError``)."""
    return anchors.decode_upload(Path(source))


def fitted(image: Image.Image, width: int, height: int) -> FitBox:
    return fit_box(image.width, image.height, width, height)


def original_pixels(image: Image.Image, fit: FitBox) -> Image.Image:
    """The photo's pixels in the first frame: the decoded upload scaled to its fitted box (see the module)."""
    if (image.width, image.height) != (fit.src_w, fit.src_h):
        raise ValueError("the fit is for another image")
    return image.resize((fit.w, fit.h), Image.Resampling.LANCZOS)


def model_canvas(image: Image.Image, fit: FitBox, size: tuple[int, int], fill: str = GREY, *,
                 seed: int = FILL_SEED) -> Image.Image:  # fmt: skip
    """The model's input picture: ``size`` (the scene's shape, larger), the photo in its box, the margins
    :data:`FILL` grey or, post-S13 F1, another of :data:`MARGIN_FILLS` (:func:`margin_filled`)."""
    if fill not in MARGIN_FILLS:
        raise ValueError(f"no margin fill {fill!r}")
    left, top, right, bottom = fit.scaled(*size)
    photo = image.resize((right - left, bottom - top), Image.Resampling.LANCZOS)
    if fill != GREY:
        return margin_filled(photo, (left, top, right, bottom), size, fill, seed=seed)
    canvas = Image.new("RGB", size, FILL)
    canvas.paste(photo, (left, top))
    return canvas


def margin_filled(photo: Image.Image, box: tuple[int, int, int, int], size: tuple[int, int], fill: str, *,
                  seed: int = FILL_SEED) -> Image.Image:  # fmt: skip
    """A canvas of ``size`` with ``photo`` (already scaled to ``box``: left, top, right, bottom) in its box and the
    margins filled by ``fill`` (post-S13 F1; see :data:`MARGIN_FILLS`). The box holds ``photo``'s pixels exactly; the
    same ``seed`` gives the same margins."""
    left, top, right, bottom = box
    width, height = size
    pixels = np.asarray(photo.convert("RGB"), dtype=np.uint8)
    if pixels.shape[:2] != (bottom - top, right - left) or left < 0 or top < 0 or right > width or bottom > height:
        raise ValueError("the photo is not its box's size, or the box is not inside the canvas")
    rng = np.random.default_rng(seed)
    if fill == GREY:
        out = np.empty((height, width, 3), dtype=np.uint8)
        out[...] = FILL
    elif fill == BLANK:
        out = np.empty((height, width, 3), dtype=np.uint8)
        out[...] = BLANK_RGB
    elif fill == NOISE:
        out = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
    elif fill == PALETTE:
        flat = pixels.reshape(-1, 3)
        out = flat[rng.integers(0, flat.shape[0], (height, width))]
    elif fill == EDGE:
        stretched = np.pad(pixels, ((top, height - bottom), (left, width - right), (0, 0)), mode="edge")
        blurred = Image.fromarray(stretched, "RGB").filter(ImageFilter.GaussianBlur(EDGE_BLUR_PX))
        out = np.array(blurred, dtype=np.uint8)
    else:
        raise ValueError(f"no margin fill {fill!r}")
    out = np.ascontiguousarray(out)
    out[top:bottom, left:right] = pixels  # the photo's box, exactly
    return Image.fromarray(out, "RGB")


def fill_record(fill: str) -> dict[str, Any]:
    """What a Fit record says about a margin fill other than :data:`GREY` (post-S13 F1)."""
    if fill not in MARGIN_FILLS:
        raise ValueError(f"no margin fill {fill!r}")
    out: dict[str, Any] = {"kind": fill}
    if fill == BLANK:
        out["rgb"] = list(BLANK_RGB)
    if fill in (NOISE, PALETTE):
        out["seed"] = FILL_SEED
    if fill == EDGE:
        out["blur_px"] = EDGE_BLUR_PX
    return out


def inpaint_mask(fit: FitBox, size: tuple[int, int], overlap: int = INPAINT_OVERLAP_PX) -> Image.Image:
    """The inpainting mask of the model's canvas (post-S13 S1b): ``size``, mode ``L``, 255 (paint) over the margins and
    ``overlap`` canvas pixels into the photo next to each margin, so that the model blends across the edge; 0 (keep)
    over the rest of the photo. Only the free axis's edges overlap (the photo spans the canvas along the other)."""
    if fit.exact:
        raise ValueError("an exact fit has no margins to paint")
    if overlap < 0:
        raise ValueError("the overlap is not negative")
    left, top, right, bottom = fit.scaled(*size)
    if fit.axis == "x":
        room = max(0, (right - left - 1) // 2)
        keep = (left + min(overlap, room) if left > 0 else left, top,
                right - min(overlap, room) if right < size[0] else right, bottom)  # fmt: skip
    else:
        room = max(0, (bottom - top - 1) // 2)
        keep = (left, top + min(overlap, room) if top > 0 else top, right,
                bottom - min(overlap, room) if bottom < size[1] else bottom)  # fmt: skip
    mask = Image.new("L", size, 255)
    mask.paste(0, keep)
    return mask


def _smoothed(edge: np.ndarray, k: int = SMOOTH_PX) -> np.ndarray:
    """``edge`` (n, 3) averaged over ``k`` neighbours along the edge (the ends repeat their last value)."""
    if k <= 1 or edge.shape[0] < 2:
        return edge
    pad = k // 2
    padded = np.concatenate([np.repeat(edge[:1], pad, axis=0), edge, np.repeat(edge[-1:], pad, axis=0)])
    kernel = np.ones(k) / k
    return np.stack([np.convolve(padded[:, c], kernel, mode="valid") for c in range(edge.shape[1])], axis=1)


def seam_weight(distance: int, feather: int = FEATHER_PX) -> float:
    """How much of the edge difference a margin pixel ``distance`` pixels from the box gets (1 = next to it)."""
    if distance < 1 or distance > feather:
        return 0.0
    return (feather + 1 - distance) / (feather + 1)


def composite(model_out: Image.Image, original: Image.Image, fit: FitBox, *, feather: int = FEATHER_PX,
              smooth: int = SMOOTH_PX) -> tuple[Image.Image, dict[str, Any]]:  # fmt: skip
    """The first frame of a Fit start (see the module) and what the blend did."""
    size = (fit.width, fit.height)
    scene = model_out.convert("RGB")
    if scene.size != size:
        scene = scene.resize(size, Image.Resampling.LANCZOS)
    base = np.asarray(scene, dtype=np.float64)
    out = base.copy()
    orig = np.asarray(original.convert("RGB"), dtype=np.float64)
    if orig.shape[:2] != (fit.h, fit.w):
        raise ValueError("the original pixels are not the fitted box's size")
    x, y, w, h = fit.x, fit.y, fit.w, fit.h
    diffs: list[float] = []
    if fit.axis == "x":
        for edge_col, inner, step, room in ((x, 0, -1, x), (x + w - 1, w - 1, 1, fit.width - x - w)):
            if room <= 0:
                continue
            diff = _smoothed(orig[:, inner] - base[y:y + h, edge_col], smooth)
            diffs.append(float(np.abs(diff).mean()))
            for d in range(1, min(feather, room) + 1):
                out[y:y + h, edge_col + step * d] += seam_weight(d, feather) * diff
    elif fit.axis == "y":
        for edge_row, inner, step, room in ((y, 0, -1, y), (y + h - 1, h - 1, 1, fit.height - y - h)):
            if room <= 0:
                continue
            diff = _smoothed(orig[inner, :] - base[edge_row, x:x + w], smooth)
            diffs.append(float(np.abs(diff).mean()))
            for d in range(1, min(feather, room) + 1):
                out[edge_row + step * d, x:x + w] += seam_weight(d, feather) * diff
    pixels = np.clip(np.rint(out), 0, 255).astype(np.uint8)
    pixels[y:y + h, x:x + w] = np.asarray(original.convert("RGB"), dtype=np.uint8)  # the original pixels, exactly
    info = {"feather_px": feather, "smooth_px": smooth,
            "edge_difference": None if not diffs else round(float(np.mean(diffs)), 2)}  # fmt: skip
    return Image.fromarray(pixels, "RGB"), info


def generated(model_out: Image.Image, width: int, height: int) -> Image.Image:
    """The first frame of a Generate start: the model's picture scaled to cover ``width x height``, cut centred."""
    return ImageOps.fit(model_out.convert("RGB"), (width, height), Image.Resampling.LANCZOS, centering=(0.5, 0.5))


def box_sha256(image: Image.Image, box: tuple[int, int, int, int]) -> str:
    """SHA-256 of the raw RGB bytes inside ``box`` (left, top, right, bottom): the original pixels' check value."""
    return hashlib.sha256(image.convert("RGB").crop(box).tobytes()).hexdigest()


def save_png(image: Image.Image, dest: Path) -> Path:
    """Write a metadata-free RGB PNG (fresh from pixels), atomically."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fresh = Image.frombytes("RGB", image.size, image.convert("RGB").tobytes())
    tmp = dest.with_name(dest.name + ".tmp")
    fresh.save(tmp, format="PNG")
    tmp.replace(dest)
    return dest
