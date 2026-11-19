"""Licon MSR reference conditioning for the pinned LTX pipeline (post-S13 I5; GPU worker only).

Port of the "ComfyUI-LTX2.5-MSR Multi-Reference Guide" of the Licon MSR plugin:

    ComfyUI-LTX2.5-MSR, https://github.com/liconstudio/ComfyUI-LTX2.5-MSR, ``nodes.py`` at commit
    03061c18f8a79d26f3c63931dd8e28f5e5d872a6. Copyright LiconStudio. Licensed under the Apache License,
    Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0). The plugin ships no NOTICE file.
    Modified: re-expressed against the pinned ltx-core/ltx-pipelines API instead of ComfyUI nodes
    (every change is listed below). The plugin's license: docs/licenses/ComfyUI-LTX2.5-MSR.LICENSE.txt;
    attribution: THIRD_PARTY.md "Ported source".

The plugin calls ComfyUI (GPL-3.0) for positions and resizing; nothing of ComfyUI is reproduced here (post-S13
I5b). Positions come from the pinned upstream ``get_pixel_coords`` (ltx-core, Apache-2.0), resizing from torch's
``interpolate`` and torchvision's ``center_crop`` (BSD-3-Clause): the behaviour the plugin specifies (a centre
crop to the target aspect, then a bilinear resize; causal-fixed latent-to-pixel coordinates). The weights are
the Apache-2.0 Licon MSR V2 LoRA (``models/reference_adapter.py``).

What the guide does, per reference, and where it is here (``nodes.py:<line>``):

1. **Order and slots.** ``pic1..pic4`` then ``background``, missing ones skipped, slot ids 1..N in that
   order (``:621-638``, ``:686-689``, ``:775-776``): :func:`ordered_references` (subjects in the user's
   order, then the background).
2. **Frames.** The still is repeated ``reference_frames`` times (``:777``; the sample workflow's guides,
   nodes 108 and 169, use 33, the default ``:606``) and cropped to the causal grid
   ``((n - 1) // 8) * 8 + 1`` (``:1006-1007``): 33 frames, 5 latent frames (:data:`REFERENCE_FRAMES`).
3. **Size.** Encoded at the latent being sampled: ``latent_width * 32 / downscale`` x
   ``latent_height * 32 / downscale`` (``:1008-1009``, downscale 1 for V2), i.e. at each stage's size:
   stage 1 (half size) and, re-attached by the workflow's second guide (node 169 on the x2-upscaled
   latent), stage 2 (full size). Resizing is ``_resize_reference`` (``:1022-1081``), reproduced in
   :func:`resize_reference`; its bilinear resize with an optional centre crop to the target aspect is
   :func:`bilinear_resize` (torch / torchvision primitives).
4. **Encode.** One plain VAE encode of the (1, 3, 33, H, W) clip in [-1, 1] (``:1019``; ComfyUI's
   ``VAE.encode`` scales [0, 1] pixels to [-1, 1]): the pipeline's own ``VideoEncoder`` (not tiled,
   ``use_tiled_encode`` is false in the workflow).
5. **Slot embedding.** ``_slot_embedding`` (``:155-168``, :func:`slot_embedding`): Fourier features of
   ``slot / 16`` through the learned two-layer SiLU MLP, broadcast-added to every latent element of the
   reference (``:793-807``).
6. **Position.** ``append_keyframe(..., frame_offset, ..., causal_fix=True)`` with
   ``frame_offset = -(num_slots - slot_index)`` (``:835``, ``:847-859``): the reference tokens are
   APPENDED after the clip's tokens (keyframe tokens), with causal-fixed pixel-time coordinates (upstream
   ``get_pixel_coords(causal_fix=True)``) shifted by the offset, pic1 earliest; the time axis is divided by
   the frame rate like every other token. This is :class:`MsrReferenceCondition`. A 33-frame reference then
   spans pixel times ``offset .. offset + 32``, i.e. it overlaps the clip's first frames. Placement
   ``before-clip`` (post-S13 I5b, :data:`recipe.MSR_PLACEMENT`, candidate C3) keeps the plugin's order and
   per-reference extent but gives each slot its own 33-frame window ending before the clip,
   ``frame_offset = -(num_slots - slot_index) * 33``: the last reference covers -33 .. -1 and nothing
   overlaps the motion prefix or the clip (the layout the same checkpoint's audio references use,
   ``:275``: consecutive per-slot windows, pic1 earliest, all before the target). :func:`frame_offset`. Upstream's own ``VideoConditionByKeyframeIndex`` applies the causal fix
   only at ``frame_idx == 0``, so it cannot place these tokens; the custom item does, and is otherwise the
   upstream item (same token, mask and state construction; guarded by a source hash).
7. **Strength.** ``strength`` 1 (workflow): denoise mask ``1 - strength`` = 0, clean tokens, and no
   attention mask (ComfyUI builds one only for a strength != 1 or a spatial mask, ``model.py:1257-1263``).
   The tokens are cropped after each stage (``LTXVCropGuides``; upstream clears conditioning tokens).
"""

from __future__ import annotations

import hashlib
import inspect
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from ltx_core.components.patchifiers import get_pixel_coords
from ltx_core.conditioning import ConditioningItem, VideoConditionByKeyframeIndex
from ltx_core.conditioning.mask_utils import extend_keyframes_mask, update_attention_mask
from ltx_core.tools import VideoLatentTools
from ltx_core.types import VIDEO_SCALE_FACTORS, DenoiseMask, LatentState, VideoLatentShape
from ltx_pipelines.chunks import Chunk, MakeVideoConditionings
from ltx_pipelines.utils.types import LoadedImageConditioning
from PIL import Image, ImageOps
from torchvision.transforms.v2.functional import center_crop

from i_am_the_director_now.inference import recipe
from i_am_the_director_now.inference.engine import WorkerFailure
from i_am_the_director_now.models.reference_adapter import SLOT_TENSORS, ReferenceAdapterInfo

log = logging.getLogger("i_am_the_director_now.gpu_worker.msr")

REFERENCE_FRAMES = recipe.MSR_REFERENCE_FRAMES  # nodes.py:606 default; the workflow's guides (nodes 108, 169): "33"
GUIDE_STRENGTH = recipe.MSR_GUIDE_STRENGTH  # the workflow's guides (strength widget 1.0); nodes.py:605
SLOT_SCALE = 16.0  # nodes.py:158

# The upstream code the custom item mirrors (ltx-core 1.6.2), guarded by source hash.
_UPSTREAM_KEYFRAME_APPLY_SHA256 = "b458dd0abacb4a41b449f11976caf254ba402f4cdb1f904a05550df909463ed8"
_UPSTREAM_PIXEL_COORDS_SHA256 = "c931ae3d990b50cb24e301daa68085bea1615328fcc9114e204d1974bb37a4b2"


def check_upstream() -> None:
    """Fail loudly if the upstream code the custom item mirrors changed."""
    for fn, expected in ((VideoConditionByKeyframeIndex.apply_to, _UPSTREAM_KEYFRAME_APPLY_SHA256),
                         (get_pixel_coords, _UPSTREAM_PIXEL_COORDS_SHA256)):  # fmt: skip
        digest = hashlib.sha256(inspect.getsource(fn).encode("utf-8")).hexdigest()
        if digest != expected:
            raise RuntimeError(f"upstream {fn.__qualname__} changed (sha256 {digest}); re-review inference/msr.py")


# --- slot embedding (nodes.py:155-168) -------------------------------------------------------------


def slot_embedding(slot_id: int, state: Mapping[str, torch.Tensor], device: torch.device | str,
                   dtype: torch.dtype) -> torch.Tensor:  # fmt: skip
    """The learned embedding of reference slot ``slot_id`` (1-based), as ``_slot_embedding`` computes it."""
    frequencies = state["frequencies"].to(device=device, dtype=torch.float32)
    slot_value = torch.tensor(float(slot_id), device=device, dtype=torch.float32)
    scaled = slot_value / SLOT_SCALE
    phases = scaled * frequencies
    features = torch.cat((scaled.reshape(1), torch.sin(phases), torch.cos(phases)))
    weight0 = state["net.0.weight"].to(device=device, dtype=torch.float32)
    bias0 = state["net.0.bias"].to(device=device, dtype=torch.float32)
    hidden = torch.nn.functional.silu(torch.nn.functional.linear(features, weight0, bias0))
    weight2 = state["net.2.weight"].to(device=device, dtype=torch.float32)
    bias2 = state["net.2.bias"].to(device=device, dtype=torch.float32)
    return torch.nn.functional.linear(hidden, weight2, bias2).to(dtype=dtype)


def slot_state(info: ReferenceAdapterInfo, extras: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The five slot-embedding tensors of ``info`` from the LoRA's loaded extra tensors (CPU)."""
    state = {name: extras[raw].detach().cpu() for name, raw in info.embedding_keys}
    if tuple(state) != SLOT_TENSORS:
        raise WorkerFailure(f"reference adapter {info.id}: slot embedding tensors missing")
    return state


# --- order, offsets and frames -----------------------------------------------------------------------


@dataclass(frozen=True)
class ReferenceSlot:
    slot: int  # 1-based MSR slot id (the "Image N" of the prompt)
    path: str
    background: bool


def ordered_references(items: Sequence[tuple[str, bool]]) -> list[ReferenceSlot]:
    """``(path, is_background)`` items in MSR slot order: subjects as given, then the background (nodes.py:621-638)."""
    subjects = [path for path, background in items if not background]
    backgrounds = [path for path, background in items if background]
    if len(backgrounds) > 1:
        raise WorkerFailure("MSR takes at most one background reference")
    ordered = [(p, False) for p in subjects] + [(p, True) for p in backgrounds]
    if not 1 <= len(ordered) <= 5:
        raise WorkerFailure(f"MSR requires 1-5 references, got {len(ordered)}")  # nodes.py:687-689
    return [ReferenceSlot(i, path, background) for i, (path, background) in enumerate(ordered, 1)]


PLACEMENTS = ("plugin", "before-clip")


def frame_offset(slot_index: int, num_slots: int, placement: str | None = None) -> int:
    """Pixel-frame offset of the 0-based ``slot_index`` of ``num_slots``.

    ``plugin``: ``-(num_slots - slot_index)`` (nodes.py:835). ``before-clip`` (I5b): the same order with one
    whole reference window (:data:`REFERENCE_FRAMES` pixel frames) per slot, the last ending at pixel time 0.
    """
    placement = placement or recipe.MSR_PLACEMENT
    if placement == "plugin":
        return -(num_slots - slot_index)
    if placement == "before-clip":
        return -(num_slots - slot_index) * kept_frames(REFERENCE_FRAMES)
    raise WorkerFailure(f"unknown MSR placement {placement!r}")


def kept_frames(frames: int, time_scale: int = VIDEO_SCALE_FACTORS.time) -> int:
    """Frames kept on the causal grid (nodes.py:1006): ``((frames - 1) // t) * t + 1``."""
    return ((frames - 1) // time_scale) * time_scale + 1


# --- resizing (nodes.py:1022-1081) -------------------------------------------------------------------


def aspect_crop_size(height: int, width: int, target_height: int, target_width: int) -> tuple[int, int]:
    """The centred ``(height, width)`` region of a ``height x width`` image with the target's aspect ratio.

    The excess along the long axis is removed in two equal whole-pixel margins, ``round(excess / 2)`` each, so
    torchvision's ``center_crop`` (which centres the region it is given) cuts exactly that much from each side.
    """
    aspect, target = width / height, target_width / target_height
    if aspect > target:  # wider than the target: trim left and right
        margin = round((width - height * target) / 2)
        return height, width - 2 * margin
    if aspect < target:  # taller: trim top and bottom
        margin = round((height - width / target) / 2)
        return height - 2 * margin, width
    return height, width


def bilinear_resize(samples: torch.Tensor, width: int, height: int, *, crop_to_aspect: bool) -> torch.Tensor:
    """(N, C, H, W) -> (N, C, height, width), bilinear; ``crop_to_aspect``: first the centred region with the
    target's aspect ratio (torchvision ``center_crop``), so nothing is distorted."""
    if crop_to_aspect:
        size = aspect_crop_size(int(samples.shape[-2]), int(samples.shape[-1]), height, width)
        if size != (int(samples.shape[-2]), int(samples.shape[-1])):
            samples = center_crop(samples, list(size))
    return torch.nn.functional.interpolate(samples, size=(height, width), mode="bilinear")


def _aspect_family(width: int, height: int) -> str:
    ratio = width / height
    if ratio >= 1.25:
        return "landscape"
    if ratio <= 0.8:
        return "portrait"
    return "square"


def resize_reference(images: torch.Tensor, width: int, height: int, background: bool) -> torch.Tensor:
    """``_resize_reference`` (nodes.py:1022-1081): (N, H, W, C) float images in [0, 1] -> (N, height, width, C)."""
    if background:
        return bilinear_resize(images.movedim(-1, 1), width, height, crop_to_aspect=True).movedim(1, -1)
    source_height, source_width = images.shape[1:3]
    if source_width == width and source_height == height:
        return images
    same_family = _aspect_family(source_width, source_height) == _aspect_family(width, height)
    source_is_smaller = source_width <= width and source_height <= height
    if same_family and not source_is_smaller:  # cover and centre-crop
        return bilinear_resize(images.movedim(-1, 1), width, height, crop_to_aspect=True).movedim(1, -1)
    scale = min(width / source_width, height / source_height)  # contain, white padding
    resized_width = max(1, min(width, round(source_width * scale)))
    resized_height = max(1, min(height, round(source_height * scale)))
    resized = bilinear_resize(images.movedim(-1, 1), resized_width, resized_height, crop_to_aspect=False).movedim(1, -1)
    canvas = torch.ones((images.shape[0], height, width, images.shape[-1]), dtype=images.dtype, device=images.device)
    left = (width - resized_width) // 2
    top = (height - resized_height) // 2
    canvas[:, top : top + resized_height, left : left + resized_width] = resized
    return canvas


def load_still(path: str) -> torch.Tensor:
    """A still as ComfyUI's LoadImage yields it: EXIF-transposed RGB, float32 in [0, 1], (1, H, W, 3)."""
    with Image.open(path) as opened:
        image = ImageOps.exif_transpose(opened).convert("RGB")
        pixels = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(pixels.copy()).unsqueeze(0)


# --- the conditioning item ---------------------------------------------------------------------------


class MsrReferenceCondition(ConditioningItem):
    """One MSR reference: clean keyframe tokens appended after the clip at the plugin's positions.

    Upstream ``VideoConditionByKeyframeIndex.apply_to`` (ltx-core 1.6.2) except the temporal positions:
    ``get_pixel_coords(causal_fix=True)`` always (ComfyUI ``append_keyframe(..., causal_fix=True)``,
    nodes.py:858), then ``+ frame_idx`` and ``/ fps``; the reference's 33 pixel frames keep their
    VAE-scaled temporal extent (no single-frame narrowing). Tokens are never keyframe-marked.
    """

    def __init__(self, latent: torch.Tensor, frame_idx: int, strength: float = GUIDE_STRENGTH) -> None:
        self.latent = latent
        self.frame_idx = int(frame_idx)
        self.strength = float(strength)

    def positions(self, latent_tools: VideoLatentTools) -> torch.Tensor:
        latent_coords = latent_tools.patchifier.get_patch_grid_bounds(
            output_shape=VideoLatentShape.from_torch_shape(self.latent.shape), device=self.latent.device
        )
        positions = get_pixel_coords(latent_coords=latent_coords, scale_factors=latent_tools.scale_factors,
                                     causal_fix=True)  # fmt: skip
        positions[:, 0, ...] += self.frame_idx
        positions = positions.to(dtype=torch.float32)
        positions[:, 0, ...] /= latent_tools.fps
        return positions

    def apply_to(self, latent_state: LatentState, latent_tools: VideoLatentTools) -> LatentState:
        tokens = latent_tools.patchifier.patchify(self.latent)
        positions = self.positions(latent_tools)
        denoise_mask = torch.full(size=(*tokens.shape[:2], 1), fill_value=1.0 - self.strength, device="cpu",
                                  dtype=self.latent.dtype)  # fmt: skip
        new_attention_mask = update_attention_mask(
            latent_state=latent_state, attention_mask=None, num_noisy_tokens=latent_tools.target_shape.token_count(),
            num_new_tokens=tokens.shape[1], batch_size=tokens.shape[0], device=self.latent.device,
            dtype=self.latent.dtype,
        )  # fmt: skip
        return LatentState(
            latent=torch.cat([latent_state.latent, torch.zeros_like(tokens)], dim=1),
            denoise_mask=DenoiseMask(torch.cat([latent_state.denoise_mask.tensor, denoise_mask], dim=1)),
            positions=torch.cat([latent_state.positions, positions], dim=2),
            clean_latent=torch.cat([latent_state.clean_latent, tokens], dim=1),
            attention_mask=new_attention_mask,
            keyframes_mask=extend_keyframes_mask(latent_state, tokens.shape[1], marked=False),
            generated_keyframe_layout=latent_state.generated_keyframe_layout,
            generated_keyframes=latent_state.generated_keyframes,
            frozen=latent_state.frozen,
        )


# --- one job's references ----------------------------------------------------------------------------


class MsrAdapter:
    """The loaded adapter: its identity and slot-embedding tensors (CPU)."""

    def __init__(self, info: ReferenceAdapterInfo, state: Mapping[str, torch.Tensor]) -> None:
        check_upstream()
        self.info = info
        self.state = dict(state)


class MsrReferences:
    """One job's references (slot order) as stills, conditioned into every stage at that stage's size."""

    def __init__(self, adapter: MsrAdapter, slots: Sequence[ReferenceSlot], stills: Sequence[torch.Tensor]) -> None:
        self.adapter = adapter
        self.slots = list(slots)
        self.stills = list(stills)  # (1, H, W, 3) float32 in [0, 1], CPU
        self.encoded: list[dict[str, Any]] = []  # per stage: size and per-slot latent shape (log/evidence)
        self.placement = recipe.MSR_PLACEMENT

    @classmethod
    def load(cls, adapter: MsrAdapter, items: Sequence[tuple[str, bool]]) -> MsrReferences:
        slots = ordered_references(items)
        return cls(adapter, slots, [load_still(s.path) for s in slots])

    def encode(self, encoder: Any, height: int, width: int, dtype: torch.dtype, device: torch.device) -> list[MsrReferenceCondition]:
        frames = kept_frames(REFERENCE_FRAMES)
        items: list[MsrReferenceCondition] = []
        shapes = []
        for index, (slot, still) in enumerate(zip(self.slots, self.stills, strict=True)):
            # Resizing is per frame, so resizing the still once and repeating it equals the plugin's
            # repeat-then-resize (nodes.py:777, :1010-1012).
            pixels = resize_reference(still.to(device), width, height, slot.background)[..., :3]
            clip = pixels.repeat(frames, 1, 1, 1)  # (F, H, W, 3)
            sample = (clip.permute(3, 0, 1, 2).unsqueeze(0) * 2.0 - 1.0).to(dtype=dtype)  # (1, 3, F, H, W)
            latent = encoder(sample)
            embedding = slot_embedding(slot.slot, self.adapter.state, latent.device, torch.float32)
            if embedding.numel() != latent.shape[1]:
                raise WorkerFailure(f"slot embedding dim {embedding.numel()} != latent channels {latent.shape[1]}")
            latent = (latent.float() + embedding.view(1, -1, 1, 1, 1)).to(dtype=dtype)  # nodes.py:807
            items.append(MsrReferenceCondition(latent, frame_offset(index, len(self.slots), self.placement)))
            shapes.append(list(latent.shape))
        self.encoded.append({"width": width, "height": height, "latents": shapes})
        log.info("MSR references at %dx%d: %s", width, height,
                 ", ".join(f"slot {s.slot}{' (background)' if s.background else ''} -> offset {i.frame_idx}"
                           for s, i in zip(self.slots, items, strict=True)))  # fmt: skip
        return items

    def items(self, chunk: Chunk, image_conditioner: Any) -> list[ConditioningItem]:
        assert chunk.video is not None
        height = chunk.video.shape[-2] * VIDEO_SCALE_FACTORS.height
        width = chunk.video.shape[-1] * VIDEO_SCALE_FACTORS.width
        return image_conditioner(lambda enc: self.encode(enc, height, width, chunk.video.dtype, chunk.video.device))

    def wrap(self, upstream: Callable[[list[LoadedImageConditioning], int], MakeVideoConditionings],
             image_conditioner: Any) -> Callable[[list[LoadedImageConditioning], int], MakeVideoConditionings]:  # fmt: skip
        """The pipeline's ``_video_conditionings`` with the references appended after its items, every stage."""

        def video_conditionings(images: list[LoadedImageConditioning], num_frames: int) -> MakeVideoConditionings:
            inner = upstream(images, num_frames)

            def make(chunk: Chunk) -> list[ConditioningItem]:
                items = inner(chunk)
                if chunk.video is None:
                    return items
                return [*items, *self.items(chunk, image_conditioner)]

            return make

        return video_conditionings
