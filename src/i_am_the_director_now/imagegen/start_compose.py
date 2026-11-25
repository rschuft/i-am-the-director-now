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

**Fit with blurred sides** (post-S13 F2, the Owner's decision of 2026-11-25: "allow Fit to be set to blurred sides or
attempt the outpaint"; the default Fit mode, ``start_jobs.BLURRED``): no model and no GPU (:func:`blurred_sides`). The
photo's original pixels in their box exactly as above; the margins are the same photo scaled to COVER the scene (cut
centred, the same Lanczos filter), darkened by :data:`BLURRED_DARKEN` so that the photo reads as the subject, then
blurred with a Gaussian of :func:`blurred_sigma` (PIL's ``GaussianBlur``: three box passes, no ringing; darkened
first, so the blur also smooths the darkening's rounding). The edge between the photo and its sides is hard, by intent.

**Fit's outpaint with the green-border LoRA** (post-S13 F3; ``start_jobs`` ``fit_green``): the photo on a canvas whose
margins are pure green (``recipe.OUTPAINT_FILL``), :func:`green_canvas`, at :func:`green_size` (at most one megapixel,
multiples of 16, so that FLUX.2 [klein] takes the canvas as its reference without resizing it and its output lines up
with it). Margins wider than the LoRA was trained on can be grown in passes (:func:`outpaint_passes`: each pass's
margins at most ``max_margin`` of its canvas along the free axis; pass k + 1's inner picture is pass k's output). The
composite is the blend band's (:func:`composite` with ``band``). Post-S13 F3b: the LoRA re-tones the whole picture, the
photo included, so the restored photo read as a column of another tone; before the composite, the model's output
(scaled to the scene) can be matched to the photo with the photo's box as the reference (:func:`tone_match`,
:data:`TONE_MODES`), the margins getting the same correction (:func:`green_composite`).

**Generate**: the model's picture at the edit size, scaled to cover the scene and cut in the middle
(:func:`generated`; the edit size has the scene's shape within the rounding to multiples of 16).

PIL and numpy only (no torch); nothing here logs a name or a path.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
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

# Post-S13 F1b part C (the Owner, 2026-11-25: "you need to show the model some of the other part or it won't know what to
# blend to"): a blend band. The inpainting mask reaches ``blend`` canvas pixels into the photo along each side with a
# margin, and the composite keeps the original pixels exactly only in the photo's box minus that band; inside the band
# (:func:`band_px` scene pixels) it cross-fades from the original (inner edge) to the model's pixels (the photo's edge)
# with :func:`band_ramp`, and the margins are the model's output unchanged (no seam blend). 0: S1's hard edge.
BLEND_PX = 0  # canvas pixels; 0 = today's composite (original box exact, seam blend in the margins)
RAMP = "cosine"  # the model's weight across the band: 0.5 - 0.5 * cos(pi * (i + 0.5) / n), i = 0 at the inner edge
EDGE_BLUR_PX = 24  # canvas pixels: the Gaussian's standard deviation (PIL's GaussianBlur radius)

# Post-S13 F2: Fit's blurred sides (:func:`blurred_sides`).
BLURRED_DARKEN = 0.8  # the sides' brightness: each channel times 0.8 (20 % darker than the photo)
BLURRED_SIGMA_DIVISOR = 32  # the Gaussian's standard deviation: the scene's longer side / 32 (24 px at 768x448)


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


def blurred_sigma(width: int, height: int) -> float:
    """The blurred sides' Gaussian standard deviation in scene pixels (post-S13 F2): the longer side / 32."""
    return max(width, height) / BLURRED_SIGMA_DIVISOR


def blurred_sides(image: Image.Image, fit: FitBox) -> Image.Image:
    """The first frame of a Fit with blurred sides (post-S13 F2; see the module): the scene's size, the photo's original
    pixels (:func:`original_pixels`) in its box exactly, the margins a darkened, blurred, cover-scaled copy of the
    photo. Deterministic (no randomness): the same photo and fit give the same bytes."""
    original = original_pixels(image, fit)  # checks the fit is for this image
    size = (fit.width, fit.height)
    cover = np.asarray(ImageOps.fit(image.convert("RGB"), size, Image.Resampling.LANCZOS, centering=(0.5, 0.5)),
                       dtype=np.float64)  # fmt: skip
    darker = Image.fromarray(np.clip(np.rint(cover * BLURRED_DARKEN), 0, 255).astype(np.uint8), "RGB")
    out = np.array(darker.filter(ImageFilter.GaussianBlur(blurred_sigma(*size))), dtype=np.uint8)
    out[fit.y:fit.y + fit.h, fit.x:fit.x + fit.w] = np.asarray(original, dtype=np.uint8)  # the original pixels, exactly
    return Image.fromarray(out, "RGB")


def blurred_record(fit: FitBox) -> dict[str, Any]:
    """What a Fit record says about its blurred sides (post-S13 F2)."""
    return {"cover": "centred", "darken": BLURRED_DARKEN, "blur": "gaussian",
            "sigma_px": round(blurred_sigma(fit.width, fit.height), 3)}  # fmt: skip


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


def band_px(fit: FitBox, canvas_size: tuple[int, int], blend: int) -> int:
    """The blend band in scene pixels: ``blend`` canvas pixels along the free axis, rounded down (so the band lies inside
    what the mask let the model repaint), at most half the box (post-S13 F1b)."""
    if blend <= 0 or fit.axis is None:
        return 0
    if fit.axis == "x":
        return min(blend * fit.width // canvas_size[0], fit.w // 2)
    return min(blend * fit.height // canvas_size[1], fit.h // 2)


def band_ramp(n: int) -> np.ndarray:
    """The model's weight across a band of ``n`` pixels, from the inner edge (index 0) to the photo's edge: a raised
    cosine, ``0.5 - 0.5 * cos(pi * (i + 0.5) / n)`` (:data:`RAMP`; never exactly 0 or 1)."""
    return 0.5 - 0.5 * np.cos(np.pi * (np.arange(n) + 0.5) / n)


def band_sides(fit: FitBox) -> list[tuple[str, int]]:
    """The box's sides that have a margin, as (side, the box's own index of its outermost row / column)."""
    out = []
    if fit.axis == "x":
        out += [("left", 0)] if fit.x > 0 else []
        out += [("right", fit.w - 1)] if fit.width - fit.x - fit.w > 0 else []
    elif fit.axis == "y":
        out += [("top", 0)] if fit.y > 0 else []
        out += [("bottom", fit.h - 1)] if fit.height - fit.y - fit.h > 0 else []
    return out


def band_weights(fit: FitBox, band: int) -> np.ndarray:
    """The model's weight over the photo's box (``h x w``): 0 inside, :func:`band_ramp` across the band along each side
    with a margin (post-S13 F1b)."""
    weights = np.zeros((fit.h, fit.w), dtype=np.float64)
    if band <= 0:
        return weights
    ramp = band_ramp(band)  # index 0 = the inner edge
    for side, _ in band_sides(fit):
        if side == "left":
            weights[:, :band] = np.maximum(weights[:, :band], ramp[::-1][None, :])
        elif side == "right":
            weights[:, fit.w - band:] = np.maximum(weights[:, fit.w - band:], ramp[None, :])
        elif side == "top":
            weights[:band, :] = np.maximum(weights[:band, :], ramp[::-1][:, None])
        else:
            weights[fit.h - band:, :] = np.maximum(weights[fit.h - band:, :], ramp[:, None])
    return weights


def composite(model_out: Image.Image, original: Image.Image, fit: FitBox, *, feather: int = FEATHER_PX,
              smooth: int = SMOOTH_PX, band: int = 0) -> tuple[Image.Image, dict[str, Any]]:  # fmt: skip
    """The first frame of a Fit start (see the module) and what the blend did. ``band`` > 0 (scene pixels, post-S13
    F1b): the blend band instead of the seam blend (see :data:`BLEND_PX`)."""
    if band > 0:
        return _band_composite(model_out, original, fit, band)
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


def _band_composite(model_out: Image.Image, original: Image.Image, fit: FitBox,
                    band: int) -> tuple[Image.Image, dict[str, Any]]:  # fmt: skip
    """The blend-band composite (post-S13 F1b part C): the model's output scaled to the scene; in the photo's box
    ``rint((1 - w) * original + w * model)`` with ``w`` = :func:`band_weights` (0: the original pixels exactly)."""
    size = (fit.width, fit.height)
    scene = model_out.convert("RGB")
    if scene.size != size:
        scene = scene.resize(size, Image.Resampling.LANCZOS)
    pixels = np.array(scene, dtype=np.uint8)
    orig = np.asarray(original.convert("RGB"), dtype=np.uint8)
    if orig.shape[:2] != (fit.h, fit.w):
        raise ValueError("the original pixels are not the fitted box's size")
    x, y, w, h = fit.x, fit.y, fit.w, fit.h
    weights = band_weights(fit, band)[..., None]
    model_box = pixels[y:y + h, x:x + w].astype(np.float64)
    mixed = np.clip(np.rint((1 - weights) * orig + weights * model_box), 0, 255).astype(np.uint8)
    mixed[weights[..., 0] == 0] = orig[weights[..., 0] == 0]  # outside the band: the original pixels, exactly
    pixels[y:y + h, x:x + w] = mixed
    diffs = [float(np.abs(orig[:, i] - model_box[:, i]).mean()) if s in ("left", "right") else
             float(np.abs(orig[i, :] - model_box[i, :]).mean()) for s, i in band_sides(fit)]  # fmt: skip
    info = {"band_px": band, "ramp": RAMP, "sides": [s for s, _ in band_sides(fit)],
            "edge_difference": None if not diffs else round(float(np.mean(diffs)), 2)}  # fmt: skip
    return Image.fromarray(pixels, "RGB"), info


GREEN_AREA = 1024 * 1024  # FLUX.2 [klein] resizes a reference picture above this area (Flux2KleinPipeline)
GREEN_MULTIPLE = 16  # the pipeline's own multiple (vae_scale_factor * 2)


def green_size(width: int, height: int) -> tuple[int, int]:
    """The outpaint canvas for a region of ``width x height`` scene pixels (post-S13 F3): its shape, scaled to at most
    :data:`GREEN_AREA` pixels, each side rounded DOWN to a multiple of 16 (never resized by the pipeline)."""
    scale = math.sqrt(GREEN_AREA / (width * height))
    return (max(GREEN_MULTIPLE, math.floor(width * scale / GREEN_MULTIPLE) * GREEN_MULTIPLE),
            max(GREEN_MULTIPLE, math.floor(height * scale / GREEN_MULTIPLE) * GREEN_MULTIPLE))  # fmt: skip


@dataclass(frozen=True)
class OutpaintPass:
    """One outpaint pass (post-S13 F3), in scene pixels: the region it paints (``outer``) around the picture it keeps
    (``inner``: the photo's box, or the previous pass's region), both (left, top, right, bottom)."""

    outer: tuple[int, int, int, int]
    inner: tuple[int, int, int, int]

    @property
    def canvas(self) -> tuple[int, int]:
        left, top, right, bottom = self.outer
        return green_size(right - left, bottom - top)

    def canvas_box(self) -> tuple[int, int, int, int]:
        """The inner picture's box on this pass's canvas."""
        (ol, ot, orr, ob), (il, it, ir, ib) = self.outer, self.inner
        cw, ch = self.canvas
        sx, sy = cw / (orr - ol), ch / (ob - ot)
        return round((il - ol) * sx), round((it - ot) * sy), round((ir - ol) * sx), round((ib - ot) * sy)

    def margin_fraction(self) -> float:
        """The wider margin of this pass as a fraction of its region along the free axis."""
        (ol, ot, orr, ob), (il, it, ir, ib) = self.outer, self.inner
        if (ol, orr) != (il, ir):
            return max(il - ol, orr - ir) / (orr - ol)
        return max(it - ot, ob - ib) / (ob - ot)

    def record(self) -> dict[str, Any]:
        return {"outer": list(self.outer), "inner": list(self.inner), "canvas": list(self.canvas),
                "canvas_box": list(self.canvas_box()), "margin_fraction": round(self.margin_fraction(), 4)}  # fmt: skip


def outpaint_passes(fit: FitBox, max_margin: float | None = None) -> list[OutpaintPass]:
    """The passes of a Fit's outpaint (post-S13 F3): one pass from the photo's box to the scene (``max_margin`` None),
    or, while the margins would be wider than ``max_margin`` of the region along the free axis, an intermediate region
    centred in the scene, ``floor(inner / (1 - 2 * max_margin))`` wide (so its margins are at most ``max_margin``),
    until the scene's own margins are at most ``max_margin``."""
    if fit.exact:
        raise ValueError("an exact fit has no margins to paint")
    if max_margin is not None and not 0 < max_margin < 0.5:
        raise ValueError("max_margin is between 0 and 0.5")
    total = fit.width if fit.axis == "x" else fit.height
    inner = fit.box()
    passes: list[OutpaintPass] = []
    while True:
        size = inner[2] - inner[0] if fit.axis == "x" else inner[3] - inner[1]
        nxt = total
        if max_margin is not None and (total - size) / 2 > max_margin * total:
            nxt = min(total, math.floor(size / (1 - 2 * max_margin)))
        if nxt <= size:
            nxt = total
        start = (total - nxt) // 2
        outer = (start, 0, start + nxt, fit.height) if fit.axis == "x" else (0, start, fit.width, start + nxt)
        passes.append(OutpaintPass(outer, inner))
        if nxt == total:
            return passes
        inner = outer


# Post-S13 F3b: matching the model's output to the photo before it is restored (:func:`tone_match`).
GLOBAL, LOWFREQ = "global", "lowfreq"
TONE_MODES = (GLOBAL, LOWFREQ)
TONE_SIGMA_PX = 24  # LOWFREQ: the Gaussian's standard deviation in scene pixels (PIL GaussianBlur radius)


def _gaussian(arr: np.ndarray, sigma: float) -> np.ndarray:
    """Each channel of a float picture blurred by PIL's Gaussian (on 8-bit planes; deterministic)."""
    planes = [np.asarray(Image.fromarray(np.clip(np.rint(arr[..., c]), 0, 255).astype(np.uint8), "L")
                         .filter(ImageFilter.GaussianBlur(sigma)), dtype=np.float64) for c in range(arr.shape[2])]  # fmt: skip
    return np.stack(planes, axis=2)


def tone_match(scene: Image.Image, original: Image.Image, fit: FitBox, mode: str) -> tuple[Image.Image, dict[str, Any]]:
    """The model's output at the scene's size (``scene``) matched to the photo (post-S13 F3b), the photo's box the
    reference (the model's rendition there against ``original``), the whole picture corrected alike:

    * :data:`GLOBAL`: per channel ``rint(clip(a * model + b))`` with ``a``, ``b`` the least-squares fit of
      ``original ~ a * model + b`` over every pixel of the box;
    * :data:`LOWFREQ`: per channel ``rint(clip(model + D))``, ``D`` the low-frequency difference
      ``G(original) - G(model's box)`` (:func:`_gaussian`, sigma :data:`TONE_SIGMA_PX`, each blurred alone), extended
      outward along the free axis by repeating its outermost column (row): the margins take the correction of the
      photo's edge at the same height (width).

    Returns the matched picture and what was done (the fit's parameters, the box's mean difference before and after)."""
    if mode not in TONE_MODES:
        raise ValueError(f"no tone match {mode!r}")
    model = np.asarray(scene.convert("RGB"), dtype=np.float64)
    orig = np.asarray(original.convert("RGB"), dtype=np.float64)
    if model.shape[:2] != (fit.height, fit.width) or orig.shape[:2] != (fit.h, fit.w):
        raise ValueError("the pictures are not the scene's and the box's sizes")
    x, y, w, h = fit.x, fit.y, fit.w, fit.h
    box = model[y:y + h, x:x + w]
    info: dict[str, Any] = {"mode": mode, "box_mean_abs_before": round(float(np.abs(box - orig).mean()), 3)}
    if mode == GLOBAL:
        params = []
        out = np.empty_like(model)
        for c in range(3):
            m, o = box[..., c].ravel(), orig[..., c].ravel()
            var = float(m.var())
            a = float(((m - m.mean()) * (o - o.mean())).mean() / var) if var > 0 else 1.0
            b = float(o.mean() - a * m.mean())
            out[..., c] = a * model[..., c] + b
            params.append([round(a, 6), round(b, 4)])
        info["gain_offset"] = params
    else:
        diff = _gaussian(orig, TONE_SIGMA_PX) - _gaussian(box, TONE_SIGMA_PX)
        pad = ((y, fit.height - y - h), (x, fit.width - x - w), (0, 0))
        out = model + np.pad(diff, pad, mode="edge")
        info["sigma_px"] = TONE_SIGMA_PX
        info["offset_range"] = [round(float(diff.min()), 2), round(float(diff.max()), 2)]
    matched = np.clip(np.rint(out), 0, 255).astype(np.uint8)
    info["box_mean_abs_after"] = round(float(np.abs(matched[y:y + h, x:x + w].astype(np.float64) - orig).mean()), 3)
    return Image.fromarray(matched, "RGB"), info


def green_composite(model_out: Image.Image, original: Image.Image, fit: FitBox, blend_px: int,
                    tone: str | None = None) -> tuple[Image.Image, dict[str, Any]]:  # fmt: skip
    """The first frame of Fit's green-border outpaint (post-S13 F3/F3b): the last pass's output scaled to the scene
    (Lanczos), matched to the photo when ``tone`` names a mode (:func:`tone_match`), then the blend-band composite of
    ``blend_px`` canvas pixels of that output's canvas (:func:`band_px`, :func:`composite`)."""
    band = band_px(fit, (model_out.width, model_out.height), blend_px)
    scene = model_out.convert("RGB")
    if scene.size != (fit.width, fit.height):
        scene = scene.resize((fit.width, fit.height), Image.Resampling.LANCZOS)
    info: dict[str, Any] = {"band": band}
    if tone is not None:
        scene, info["tone"] = tone_match(scene, original, fit, tone)
    final, info["seam"] = composite(scene, original, fit, band=band)
    return final, info


def green_canvas(source: Image.Image, size: tuple[int, int], box: tuple[int, int, int, int],
                 fill: tuple[int, int, int] = (0, 255, 0)) -> Image.Image:  # fmt: skip
    """An outpaint pass's input (post-S13 F3): ``size``, plain ``fill`` (pure green), ``source`` scaled (Lanczos) into
    ``box`` (left, top, right, bottom)."""
    left, top, right, bottom = box
    if left < 0 or top < 0 or right > size[0] or bottom > size[1] or right <= left or bottom <= top:
        raise ValueError("the box is not inside the canvas")
    canvas = Image.new("RGB", size, tuple(fill))
    canvas.paste(source.convert("RGB").resize((right - left, bottom - top), Image.Resampling.LANCZOS), (left, top))
    return canvas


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
