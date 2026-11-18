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
# the seed prompt can move/alter the scene. 0.8 is the guide strength of the upstream
# conditioning example (ltx-pipelines docs/conditioning.md); provisional until the real
# smoke (S03 part B) has looked at an actual result. Identity transfer is best-effort.
BOOTSTRAP_GUIDE_STRENGTH = 0.8
# Anchor-matched idle (S05): the same anchor also guides the final frame so the clip can
# return to its start pose. 1.0 matches the upstream keyframe-interpolation CLI examples.
IDLE_END_GUIDE_STRENGTH = 1.0

# Weight policy: BF16 checkpoint, upstream fp8-cast on load (transformer block linears).
QUANTIZATION = "fp8-cast"
# Upstream OffloadMode value. "none" builds each block on the GPU when it runs and frees it
# after; reuse across jobs comes from host-RAM retention in the upstream ModelRegistry.
# (Upstream "cpu"/"disk" streaming page-locks >= 2 MiB host buffers through mmap.MAP_PRIVATE,
# which does not exist on Windows; see ltx_adapter.py.)
OFFLOAD_MODE = "none"
# Upstream RetentionPolicy for clean (checkpoint-projected) unit states: system RAM,
# pageable (pinned placement would take the same Windows-incompatible path).
RETENTION = "clean-units-in-host-ram"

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
