"""Hold opening look on the GPU (post-S13 T1): ``media/tone.py``'s map applied to a render's published frames.

The worker calls :func:`hold` on the decoded frames it keeps (after the motion prefix is dropped and the seam
residual carried), before the encode, only for a request with ``tone_hold``. The statistics and the map come
from ``media/tone.py`` (numpy, the reference): the frames are reduced by block averaging on the GPU and measured
there; the map is applied per pixel here in float32, chunk by chunk, in place, following ``tone.apply_lab``
(the sRGB <-> CIELAB conversions use the same constants). Nothing else of the render changes.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from i_am_the_director_now.media import tone

CHUNK_FRAMES = 16  # frames converted at once (16 x 768 x 448 x 3 float32: about 66 MB per intermediate)


def _constants(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    to_xyz = torch.tensor(tone.RGB_TO_XYZ, dtype=torch.float32, device=device)
    to_rgb = torch.tensor(tone.XYZ_TO_RGB, dtype=torch.float32, device=device)
    white = torch.tensor(tone.WHITE, dtype=torch.float32, device=device)
    return to_xyz, to_rgb, white


def srgb_to_lab(rgb: torch.Tensor, to_xyz: torch.Tensor, white: torch.Tensor) -> torch.Tensor:
    c = rgb.clamp(0.0, 1.0)
    linear = torch.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    xyz = (linear @ to_xyz.T) / white
    f = torch.where(xyz > tone.LAB_EPS, xyz.clamp_min(0.0) ** (1.0 / 3.0), (tone.LAB_KAPPA * xyz + 16.0) / 116.0)
    return torch.stack(
        (116.0 * f[..., 1] - 16.0, 500.0 * (f[..., 0] - f[..., 1]), 200.0 * (f[..., 1] - f[..., 2])), dim=-1
    )


def lab_to_srgb(lab: torch.Tensor, to_rgb: torch.Tensor, white: torch.Tensor) -> torch.Tensor:
    fy = (lab[..., 0] + 16.0) / 116.0
    f = torch.stack((fy + lab[..., 1] / 500.0, fy, fy - lab[..., 2] / 200.0), dim=-1)
    cube = f**3
    xyz = torch.where(cube > tone.LAB_EPS, cube, (116.0 * f - 16.0) / tone.LAB_KAPPA) * white
    linear = (xyz @ to_rgb.T).clamp(0.0, 1.0)
    return torch.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1.0 / 2.4) - 0.055)


def curve(L: torch.Tensor, params: tone.HoldParams) -> torch.Tensor:
    """The L* tone curve at full weight (``tone.curve``)."""
    out = torch.empty_like(L)
    for x0, y0, slope, start in params.segments():
        piece = y0 + slope * (L - x0)
        out = piece if start == -float("inf") else torch.where(L >= start, piece, out)
    return out


def apply(lab: torch.Tensor, params: tone.HoldParams, weight: torch.Tensor) -> torch.Tensor:
    """``tone.apply_lab`` with a per-frame ``weight`` of shape ``(frames, 1, 1)``."""
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    L2 = L + weight * (curve(L, params) - L)
    a2 = a + weight * ((params.scale[0] - 1.0) * (a - params.pivot[0]) + params.shift[0])
    b2 = b + weight * ((params.scale[1] - 1.0) * (b - params.pivot[1]) + params.shift[1])
    return torch.stack((L2, a2, b2), dim=-1)


def reduced(batches: list[torch.Tensor], device: torch.device) -> np.ndarray:
    """Every frame averaged over ``tone.MEASURE_BLOCK`` blocks, ``(frames, h, w, 3)`` float64 on the host."""
    out = []
    for batch in batches:
        for start in range(0, int(batch.shape[0]), CHUNK_FRAMES):
            x = batch[start : start + CHUNK_FRAMES].to(device=device, dtype=torch.float32)
            pooled = F.avg_pool2d(x.permute(0, 3, 1, 2), tone.MEASURE_BLOCK).permute(0, 2, 3, 1)
            out.append(pooled.double().cpu().numpy())
    return np.concatenate(out, axis=0)


def hold(batches: list[torch.Tensor], anchor: tone.ToneStats, device: torch.device) -> dict[str, Any]:
    """Hold ``batches`` (float RGB in [0, 1], ``(frames, h, w, 3)`` each) to ``anchor``, IN PLACE; the report."""
    started = time.perf_counter()
    before = tone.stats_of_reduced(reduced(batches, device))
    frames = len(before)
    tail = tone.mean_stats(before[-tone.TAIL_FRAMES :])
    params = tone.hold_params(anchor, tail)
    w = tone.weights(frames)
    to_xyz, to_rgb, white = _constants(device)
    done = 0
    for batch in batches:
        count = int(batch.shape[0])
        for start in range(0, count, CHUNK_FRAMES):
            stop = min(start + CHUNK_FRAMES, count)
            x = batch[start:stop].to(device=device, dtype=torch.float32)
            weight = torch.tensor(w[done + start : done + stop], dtype=torch.float32, device=device).view(-1, 1, 1)
            held = lab_to_srgb(apply(srgb_to_lab(x, to_xyz, white), params, weight), to_rgb, white)
            batch[start:stop] = held.to(device=batch.device, dtype=batch.dtype)
        done += count
    after = tone.stats_of_reduced(reduced(batches, device)[-tone.TAIL_FRAMES :])
    return {
        "anchor": anchor.to_json(),
        "params": params.to_json(),
        "frames": frames,
        "head": before[0].to_json(),
        "tail": tail.to_json(),
        "tail_held": tone.mean_stats(after).to_json(),
        "ms": round((time.perf_counter() - started) * 1000.0, 1),
    }
