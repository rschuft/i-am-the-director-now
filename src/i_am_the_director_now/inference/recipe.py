"""The one locked LTX render recipe (torch-free; shared by server, client, worker and adapter).

Every recipe constant lives here. ``components.lock.toml`` ``[recipe]`` mirrors the shape
values and a unit test keeps the two in agreement.

Upstream facts this recipe relies on (pinned LTX-2 f0f2f860, ltx-pipelines 1.6.2):

* ``DistilledPipeline`` takes the FINAL decoded ``height``/``width`` and derives stage 1
  itself as ``width // 2`` x ``height // 2`` (``distilled.py`` ``_prepare_run``), then
  upsamples x2 with the spatial upscaler. Requests therefore carry 576x320 and the
  worker never doubles them; stage 1 is 288x160.
* Two-stage sizes must be multiples of 64 (``helpers.assert_resolution``); frame counts
  must sit on the causal grid ``8k + 1`` (``helpers.snap_frames_to_grid``): 49 = 8*6 + 1.
* The distilled sigma schedules are fixed inside the pipeline (8 stage-1 steps, then the
  stage-2 refinement schedule); there is no step parameter to tune.
* ``ImageConditioningInput.replace`` must target pixel frame 0 or ``1 + 8k``;
  ``ImageConditioningInput.guide`` accepts any pixel frame. The last frame of a 49-frame
  clip (48) is therefore guide-only.
"""

from __future__ import annotations

RECIPE_ID = "distilled-2.5-two-stage"
PIPELINE = "ltx_pipelines.distilled.DistilledPipeline"

# Final decoded output (what every request's width/height mean).
WIDTH = 576
HEIGHT = 320
FPS = 24
FRAMES = 49  # 8 * 6 + 1, about 2.04 s at 24 FPS

# Stage 1 as upstream derives it (width // 2, height // 2); recorded, never requested.
STAGE1_WIDTH = WIDTH // 2
STAGE1_HEIGHT = HEIGHT // 2

# Image conditioning strengths (recipe-locked; requests must carry exactly these).
# Continuation and idle start: the committed anchor replaces latent frame 0.
ANCHOR_REPLACE_STRENGTH = 1.0
# Reference bootstrap: the uploaded reference guides frame 0 instead of replacing it, so
# the seed prompt can move/alter the scene. Identity transfer is best-effort.
# What strength means upstream (ltx-core VideoConditionByKeyframeIndex, GaussianNoiser,
# ltx-pipelines helpers.post_process_latent/timesteps_from_mask): the guide is appended as
# extra tokens at RoPE time frame_idx (0, the same time as the output's first frame) with
# denoise mask 1 - strength. They start as lerp(reference, noise, 1 - strength), are
# denoised at timestep sigma * (1 - strength), and every step's prediction is pulled back
# to strength * reference + (1 - strength) * prediction. At 0.8 (the upstream example for
# a LATER keyframe, docs/conditioning.md) the guide stays an almost-clean copy of the
# reference at time 0. The model then continues it like an image-to-video first frame: the
# S03b render (2026-11-17) kept the portrait's face, framing and grey backdrop and showed no
# space station. S03c chose 0.5: the guide starts half-noised and each prediction is pulled
# only halfway back, so the prompt should be able to move the time-0 keyframe. Measured
# (S03c, 2026-11-17, docs/build-provenance.md): 0.5 and one further trial at 0.3 both still
# reproduced the reference's layout.
# S03d (2026-11-17) traced it and found the strength intact: the same 0.5 reaches stage 1 AND
# stage 2 (DistilledPipeline stamps one conditioning factory on each chunk;
# spatially_upsample_chunks passes it through and denoise_chunks re-encodes the guide at the
# stage-2 size with the same strength; tests/contract/test_ltx_adapter_binding.py pins this).
# What it cannot change is WHERE the guide sits: frame_idx=0 puts its tokens on exactly the
# RoPE time and spatial grid of output latent frame 0. The model treats that as the clip's
# first frame and copies the guide's composition. Two real renders with the whole portrait
# fitted into the canvas (blurred fill, then flat grey fill) reproduced the fitted still,
# fill bars included, in all 49 frames, and no space station appeared. So the earlier reading
# "the center crop, not the strength, keeps the setting" was wrong: the crop only sets WHICH
# composition gets copied. Upstream's center crop stays (it yields a full-frame A0 with no
# invented bars). 0.5 is kept: lowering it changed nothing visible.
# Measured limitation: a frame-0 guide gives "this image, animated", not "this subject in a
# new setting".
BOOTSTRAP_GUIDE_STRENGTH = 0.5
# Anchor-matched idle (S05): the same anchor also guides the final frame so the clip can
# return to its start pose. 1.0 matches the upstream keyframe-interpolation CLI examples.
IDLE_END_GUIDE_STRENGTH = 1.0

# Weight policy: BF16 checkpoint, upstream fp8-cast on load (transformer block linears).
QUANTIZATION = "fp8-cast"
# Upstream OffloadMode value: "cpu" is the prescribed 32 GiB mode (dependency-pins.json
# recipe.offload): transformer blocks and Gemma layers stream from page-locked RAM through
# small GPU slots. It needs the Windows host_bytes shim in ltx_adapter.py.
OFFLOAD_MODE = "cpu"
# Upstream OffloadMode for the Gemma text encoder alone (upstream PromptEncoder block):
# "disk" streams its layers from the checkpoint through small pinned buffers on every job.
TEXT_ENCODER_OFFLOAD_MODE = "disk"
# Retention (upstream PlacementPolicy): every active unit stays page-locked in host RAM across
# builds EXCEPT the Gemma text encoder, which is re-read (disk-streamed) once per job.
# Measured S03 part B, 2026-11-17 (61.6 GiB RAM, 47.5 GiB available at worker start): retaining
# everything needs about 51 GiB page-locked (Gemma 24.2, embeddings processor 5.9, FP8
# transformer about 18.5, VAEs/upscaler about 2.6) and failed with "could not page-lock" at
# 1.3 GiB available. In OffloadMode.CPU the text encoder is RAM-filled (24 GiB pinned) even
# without retention, so it is disk-streamed instead. Cost: about 24.5 GB read per job.
RETENTION = "active-units-in-pinned-host-ram-except-text-encoder"
# Alternative (not selected): OFFLOAD_MODE = "none" with RETENTION = "clean-units-in-host-ram"
# builds whole blocks on the GPU per call from pageable RAM; ltx_adapter maps both.

RENDER_PROFILES: frozenset[tuple[int, int, int, int]] = frozenset({(WIDTH, HEIGHT, FPS, FRAMES)})


def assert_profile(width: int, height: int, fps: int, frames: int) -> None:
    if (width, height, fps, frames) not in RENDER_PROFILES:
        raise ValueError(
            f"unsupported render profile {width}x{height} {fps} FPS {frames} frames; "
            f"the locked recipe is {WIDTH}x{HEIGHT} {FPS} FPS {FRAMES} frames"
        )


def stage1_size(width: int, height: int) -> tuple[int, int]:
    """Stage-1 canvas exactly as ``DistilledPipeline._prepare_run`` derives it."""
    return width // 2, height // 2
