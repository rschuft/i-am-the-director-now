"""Latent hand-off statistics and the continuity what-if maps (post-S13 H1; evaluation tooling, torch only).

A continuation pins the previous segment's tail at latent frames ``0 .. P-1`` (``P = 1 + prefix frames / 8``:
4 for the 24-frame prefix plus the anchor). For one stage's denoised latent ``(1, C, F, H, W)`` this module
computes the per-channel statistics of the pinned frames ``1 .. P-1`` (frame 0 is the causal VAE's single-frame
cell and is left out) and of the first generated frames ``P .. P+2``, and the one affine map per channel that
makes the second set match the first; :func:`apply` maps every generated frame ``P .. F-1`` through it and copies
the pinned frames unchanged. The reference is the frames just played, never the scene's first frame.

H1's decode-only what-ifs (``worker_hook.py``, ``IATDN_H1_WHATIF=1``) decode a render's stage latents mapped
through each form and measure the join with ``join_probe.py``; ``worker_hook.py`` also records every stage's
:meth:`Affine.summary` (``<job>.latents.json``). The forms (:data:`FORMS`):

* ``mean``: per-channel offset only (gain 1): matches the channel means.
* ``pooled``: one gain for all channels (the root of the pooled variance ratio) plus a per-channel offset:
  matches the channel means and the pooled spread.
* ``channel``: a gain and an offset per channel: matches every channel's mean and variance.

H1 measured that none of them makes the decoded join meet the predeclared thresholds on the census joins, so the
product has no such correction (docs/build-provenance.md "Hand-off continuity (post-S13 H1)").
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

FORMS = ("mean", "pooled", "channel")
PROBE_FRAMES = 3  # generated latent frames whose statistics are matched (P .. P+2)
_EPS = 1e-12


@dataclass(frozen=True)
class Affine:
    """``x' = gain * x + offset`` per channel (float32 vectors of length C), with the statistics behind it."""

    gain: torch.Tensor
    offset: torch.Tensor
    pooled_gain: float  # sqrt(mean pinned variance / mean generated variance): the contrast step
    mean_shift: float  # RMS over channels of (generated mean - pinned mean) / pinned std: the tone step

    def summary(self) -> dict[str, float]:
        return {"pooled_gain": round(self.pooled_gain, 5), "mean_shift": round(self.mean_shift, 5),
                "gain_min": round(float(self.gain.min()), 5), "gain_max": round(float(self.gain.max()), 5)}  # fmt: skip


def moments(latent: torch.Tensor, start: int, stop: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-channel mean and (population) variance of latent frames ``start .. stop-1``, in float32."""
    if latent.ndim != 5:
        raise ValueError(f"expected a (B, C, F, H, W) video latent, got shape {tuple(latent.shape)}")
    if not 0 <= start < stop <= latent.shape[2]:
        raise ValueError(f"frames {start}..{stop - 1} are outside the latent's {latent.shape[2]} frames")
    x = latent[:, :, start:stop].to(torch.float32).transpose(0, 1).reshape(latent.shape[1], -1)
    mean = x.mean(dim=1)
    var = (x - mean[:, None]).square().mean(dim=1)
    return mean, var


def fit(latent: torch.Tensor, pinned_frames: int, form: str) -> Affine:
    """The affine map that makes generated frames ``P .. P+2`` match pinned frames ``1 .. P-1`` (``P = pinned_frames``)."""
    if form not in FORMS:
        raise ValueError(f"unknown continuity form {form!r}; the forms are {FORMS}")
    if pinned_frames < 2 or latent.shape[2] < pinned_frames + PROBE_FRAMES:
        raise ValueError(f"a {latent.shape[2]}-frame latent with {pinned_frames} pinned frames has no hand-off to match")
    mp, vp = moments(latent, 1, pinned_frames)
    mg, vg = moments(latent, pinned_frames, pinned_frames + PROBE_FRAMES)
    pooled = float(torch.sqrt(vp.mean() / vg.mean().clamp_min(_EPS)))
    shift = float(torch.sqrt(((mg - mp).square() / vp.clamp_min(_EPS)).mean()))
    if form == "mean":
        gain = torch.ones_like(mp)
    elif form == "pooled":
        gain = torch.full_like(mp, pooled)
    else:
        gain = torch.sqrt(vp / vg.clamp_min(_EPS))
    return Affine(gain, mp - gain * mg, pooled, shift)


def apply(latent: torch.Tensor, affine: Affine, pinned_frames: int) -> torch.Tensor:
    """A copy of ``latent`` whose frames ``P ..`` are mapped through ``affine`` (in float32, then the latent's
    dtype); frames ``0 .. P-1`` are copied unchanged."""
    out = latent.clone()
    shape = (1, latent.shape[1], 1, 1, 1)
    gain = affine.gain.to(device=latent.device).view(shape)
    offset = affine.offset.to(device=latent.device).view(shape)
    out[:, :, pinned_frames:] = (latent[:, :, pinned_frames:].to(torch.float32) * gain + offset).to(latent.dtype)
    return out
