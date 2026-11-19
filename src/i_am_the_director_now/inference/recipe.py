"""The one locked LTX render recipe (torch-free; shared by server, client, worker and adapter).

Every recipe constant lives here. ``components.lock.toml`` ``[recipe]`` mirrors the shape
values and a unit test keeps the two in agreement.

Upstream facts this recipe relies on (pinned LTX-2 f0f2f860, ltx-pipelines 1.6.2):

* ``DistilledPipeline`` takes the FINAL decoded ``height``/``width`` and derives stage 1
  itself as ``width // 2`` x ``height // 2`` (``distilled.py`` ``_prepare_run``), then
  upsamples x2 with the spatial upscaler. Requests therefore carry the final size (576x320
  by default) and the worker never doubles them; stage 1 is 288x160 at the default size.
* Two-stage sizes must be multiples of 64 (``helpers.assert_resolution``); frame counts
  must sit on the causal grid ``8k + 1`` (``helpers.snap_frames_to_grid``): 241 = 8*30 + 1
  (actions), 49 = 8*6 + 1 (idle).
* With no chunk configuration the pipeline renders the whole clip as one chunk
  (``distilled.py:302-303``); 241 frames decode in 80-frame temporal VAE tiles (24 overlap).
* The distilled sigma schedules are fixed inside the pipeline (8 stage-1 steps, then the
  stage-2 refinement schedule); there is no step parameter to tune.
* ``ImageConditioningInput.replace`` must target pixel frame 0 or ``1 + 8k``;
  ``ImageConditioningInput.guide`` accepts any pixel frame. The last frame of a 49-frame
  idle (48) is therefore guide-only.
"""

from __future__ import annotations

RECIPE_ID = "distilled-2.5-two-stage"
PIPELINE = "ltx_pipelines.distilled.DistilledPipeline"

# Final decoded output (what every request's width/height mean). WIDTH x HEIGHT is the default
# size; a scene may render at any of SIZES (below), chosen for the next new scene.
WIDTH = 576
HEIGHT = 320
FPS = 24
# Owner-selectable render sizes (post-S13 D-ui), each a two-stage size (multiples of 64, stage 1
# half of it), with the measured warm action and idle render time on the target PC
# (docs/build-provenance.md "Identity drift diagnosis (post-S13 D5d)", H4: medians of 2 x 10
# directions per size, rounded; VRAM peak about 8.2 GiB allocated / 9.0 GiB reserved at every size).
# Every opening, action and idle of one scene renders at that scene's size.
SIZES: tuple[tuple[int, int], ...] = ((576, 320), (768, 448), (1024, 576))
DEFAULT_SIZE: tuple[int, int] = (WIDTH, HEIGHT)
MEASURED_ACTION_S: dict[tuple[int, int], float] = {(576, 320): 15.0, (768, 448): 21.0, (1024, 576): 32.0}
# Owner requirement R1 (2026-11-17, supersedes the original 49-frame action): action segments
# (seeded opening and continuation) last about 10 s; the idle loop stays about 2 s. Basis:
# docs/build-provenance.md "R1 measurement (10 s segments)" (241 frames at 576x320: warm render
# about 22.7 s with a new prompt; 448x256 saved about 2 s and was visibly softer, so rejected).
ACTION_FRAMES = 241  # 8 * 30 + 1, about 10.04 s at 24 FPS
IDLE_FRAMES = 49  # 8 * 6 + 1, about 2.04 s at 24 FPS
ACTION_MODES = ("seeded_opening", "continuation")
IDLE_MODE = "idle"

# Stage 1 as upstream derives it (width // 2, height // 2); recorded, never requested.
STAGE1_WIDTH = WIDTH // 2
STAGE1_HEIGHT = HEIGHT // 2

# --- Text the GPU worker receives ----------------------------------------------------------------
# An LTX prompt (a director result, a direct prompt or the idle prompt) is at most this long; the
# worker protocol enforces the same bound (protocol.MAX_PROMPT_CHARS).
MAX_LTX_PROMPT_CHARS = 4000

# Image conditioning strengths (recipe-locked; requests must carry exactly these).
# Seeded opening, continuation and idle start: the normalized upload or the committed anchor
# replaces latent frame 0, so it is the literal first frame.
ANCHOR_REPLACE_STRENGTH = 1.0
# There is no soft frame-0 guide mode. Measured (S03b-S03d, docs/build-provenance.md): a
# frame-0 ImageGuide at any strength tried (0.8, 0.5, 0.3) reproduces the image as the
# opening frame; the pinned model cannot place the image's subject in a new setting. A seed
# prompt therefore describes motion that starts from the image (S03e).
# Anchor-matched idle (S05): the same anchor also guides the final frame so the clip can
# return to its start pose. 1.0 matches the upstream keyframe-interpolation CLI examples.
IDLE_END_GUIDE_STRENGTH = 1.0

# --- Motion prefix (post-S13 D5, video extend) ---------------------------------------------
# A continuation is conditioned on the frames that actually played just before its seam, not
# on the anchor still alone. The player always reaches the seam at the end of the head bundle's
# idle loop (an action is followed by its own idle; a successor starts only at an idle seam), so
# the prefix is the idle loop's last MOTION_PREFIX_FRAMES presented frames, followed by the
# anchor itself (the seam frame, the frame the idle would show next). That pixel clip
# (MOTION_PREFIX_FRAMES + 1 frames, on the causal grid) is VAE-encoded and pinned at latent 0
# with VideoConditionByLatentIndex, exactly as upstream's chunk carry pins the previous chunk's
# tail (ltx_pipelines/chunks/operators.py _append_carry, strength 1.0). After decoding, the first
# MOTION_PREFIX_FRAMES frames (they reproduce frames that already played) are dropped, as
# upstream drops a chunk's carried frames (_drop_video_overlap): the published action starts on
# the anchor and runs ACTION_FRAMES - MOTION_PREFIX_FRAMES frames. Only an LTX idle is a prefix
# source; a fallback (zoom) idle, a missing idle or a seeded opening uses the anchor alone.
# Basis for the length: docs/build-provenance.md "Motion prefix (post-S13 D5)".
MOTION_PREFIX_FRAMES = 24  # 1 s of played frames; a multiple of 8 so prefix + anchor = 8k + 1 frames
MOTION_PREFIX_STRENGTH = 1.0  # upstream chunk carry strength (frozen latents)
MOTION_PREFIX_MAX_FRAMES = 48  # the idle loop presents 48 frames; a prefix never wraps around it

# --- Scene reference guide (post-S13 D5c) ----------------------------------------------------
# A continuation also sees the scene's REFERENCE FRAME (the anchor that opened the scene, or the
# anchor of the revision that carried out the latest requested appearance change) as an
# out-of-clip upstream ImageGuide: ImageConditioningInput.guide(reference, frame_idx < 0). Upstream
# skips guides in its in-clip check (chunks/conditionings.py assert_image_frames_in_clip: "their
# index only sets the keyframe's RoPE time, so it may sit before frame 0 (e.g. -1 for a look still
# just before the shot)") and lowers it to VideoConditionByKeyframeIndex: one latent frame of
# extra clean tokens the clip attends to, never an output frame. Without it a continuation sees
# only the previous clip's tail, so small appearance deviations compound along the chain.
# Basis for the values: docs/build-provenance.md "Scene reference guide (post-S13 D5c)".
REFERENCE_GUIDE_FRAME_IDX = -121  # 5 s before the clip (RoPE time only): "the scene earlier", not the next frame
REFERENCE_GUIDE_STRENGTH = 1.0  # clean keyframe tokens (denoise mask 1 - strength = 0)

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

# --- Animated idle loop (S05) ------------------------------------------------------------
# The shipped idle prompt (the default of the editable idle prompt, post-S13 D-ui: an edit lives in
# .local/config/idle.prompt.md, see steering/prompt_loader.py). Never derived from user text. It asks for visible
# but small natural motion that settles back into the opening pose, in the director's LTX
# prompt form (present tense, an action verb per sentence, "static frame", a closing lingering
# shot). A first wording that stressed stillness ("stays exactly as it appears", "holds the
# same pose", "unchanged scene") rendered near-still clips (S05 run 1, build-provenance.md).
IDLE_PROMPT = (
    "The scene keeps the framing, lighting and objects of the first frame. "
    "The people in the frame breathe slowly and visibly, their chests and shoulders gently rising and "
    "falling, and they blink naturally. "
    "They make small, relaxed movements, such as a slight tilt or turn of the head and a gentle shift of "
    "weight, and then settle back into the pose of the first frame. "
    "Hair and loose fabric stir softly, and the light shifts subtly across the background. "
    "Nobody speaks, and no new people or objects appear. "
    "The camera holds a static frame. "
    "Quiet, steady room tone fills the space. "
    "A lingering shot holds on the scene as it settles back into its opening pose."
)
# The LTX idle renders IDLE_FRAMES (49) frames; its terminal frame 48 is guided back to the anchor,
# i.e. it stands for frame 0 of the next cycle, so the loop presents frames 0..47 only.
IDLE_LOOP_FRAMES = IDLE_FRAMES - 1
# The guided end returns to the anchor's content but not to frame 0's exact VAE texture:
# measured (S05 run 1) the raw wrap step 47 -> 0 is 1.5-3.6 mean luma levels against typical
# steps of 0.07-0.5. The last IDLE_TAIL_DISSOLVE_FRAMES presented frames are therefore
# cross-dissolved toward frame 0 (frame 47 - K + j gets weight j / (K + 1) of frame 0), one
# latent frame's span (8 pixel frames, 1/3 s), so the sequence really returns to its start.
IDLE_TAIL_DISSOLVE_FRAMES = 8
# Fallback (an image transform, never character motion): a cosine zoom ping-pong about the
# canvas centre, scale 1 -> 1 + amplitude -> 1, frame 0 = the exact anchor pixels, the
# terminal (= frame 0) source frame omitted. Four seconds at 2 % keeps it calm.
FALLBACK_LOOP_FRAMES = 96
FALLBACK_ZOOM_AMPLITUDE = 0.02
# Idle audio is digital silence (AAC LC, the action audio's layout): a loop of a few seconds
# repeats any non-silent content audibly, and silence can never repeat dialogue or effects.
IDLE_AUDIO_SAMPLE_RATE = 48000
IDLE_AUDIO_CHANNELS = 2
IDLE_AUDIO_MAX_PEAK_DBFS = -60.0

# Loop validation (S05). Seam and motion metrics are on the H.264-DECODED loop (BT.709 tv ->
# full RGB, the anchor decode path) against the immutable lossless anchor; luma is BT.709 Y in
# 0..255. Basis: docs/build-provenance.md S05 (real LTX idles of three anchors; CPU encodes of
# static clips and of the fallback).
# First AND last presented frame vs the anchor. Frame 0 of an LTX render is the VAE
# reconstruction of the replaced anchor, so its distance is content dependent (measured raw:
# 26.7 dB / SSIM 0.84 for the detailed table photo, 30.9 / 0.92 and 34.7 / 0.95 for the
# others; S03e opening 33.1 dB); the same loss applies to every action's frame 0.
IDLE_SEAM_MIN_PSNR_DB = 24.0
IDLE_SEAM_MIN_SSIM = 0.80
# The render's own terminal frame (the guided return, before dissolve) vs the anchor may be
# at most this much worse than its frame 0 (measured 0.4-0.6 dB) and above the minimum.
IDLE_SEAM_MAX_END_DROP_DB = 3.0
# Visible motion: p90 over the loop of the mean |L(n) - mean_t L| on 16x16-block luma with
# each frame's global brightness removed. Fine-texture shimmer averages out; a moving body or
# head does not. Measured on decoded loops: static clips 0.001; near-still LTX idles (texture
# shimmer only, no structural motion in f0/f24 diffs) 0.37-0.40; LTX idles with a visible body
# or head movement 0.76-2.38; fallback loops 1.9-2.4.
IDLE_MOTION_BLOCK = 16
IDLE_MOTION_FLOOR = 0.6
IDLE_MAX_ANCHOR_MAD = 20.0  # calm: no presented frame's mean |Y - Y(anchor)| may exceed this
# Continuity on repeat: the wrap step (mean |Y(first) - Y(last)|) may be at most
# max(ratio * the loop's 90th-percentile step, codec allowance). The allowance covers the
# H.264 step alone: the first presented frame opens a GOP, the last ends its prediction chain,
# and their independent coding errors add up. Measured with the idle encode (media/idle.py,
# constant QP 16): six loops whose SOURCE wrap is 0.06-0.45 decode to a wrap of 0.76-1.49
# (static clips 0.01-0.03); a raw LTX end without the tail dissolve is 1.5-3.6.
IDLE_SEAM_MAX_STEP_RATIO = 2.0
IDLE_SEAM_CODEC_ALLOWANCE = 2.0

# Default-size profiles (a scene at another size uses profile_for(mode, width, height)).
ACTION_PROFILE: tuple[int, int, int, int] = (WIDTH, HEIGHT, FPS, ACTION_FRAMES)
IDLE_PROFILE: tuple[int, int, int, int] = (WIDTH, HEIGHT, FPS, IDLE_FRAMES)


def check_size(width: int, height: int) -> tuple[int, int]:
    """``(width, height)`` if it is one of :data:`SIZES`, else ``ValueError``."""
    if isinstance(width, bool) or isinstance(height, bool) or (width, height) not in SIZES:
        choices = ", ".join(f"{w}x{h}" for w, h in SIZES)
        raise ValueError(f"unsupported render size {width}x{height}; the sizes are {choices}")
    return width, height


def profile_for(mode: str, width: int = WIDTH, height: int = HEIGHT) -> tuple[int, int, int, int]:
    """The locked (width, height, fps, frames) of a render mode at a supported size."""
    check_size(width, height)
    if mode in ACTION_MODES:
        return (width, height, FPS, ACTION_FRAMES)
    if mode == IDLE_MODE:
        return (width, height, FPS, IDLE_FRAMES)
    raise ValueError(f"unknown render mode {mode!r}")


def assert_profile(mode: str, width: int, height: int, fps: int, frames: int) -> None:
    """The size must be one of :data:`SIZES`; FPS and frame count are locked per mode."""
    check_size(width, height)
    expected = profile_for(mode, width, height)
    if (width, height, fps, frames) != expected:
        w, h, f, n = expected
        raise ValueError(
            f"unsupported {mode} render profile {width}x{height} {fps} FPS {frames} frames; "
            f"the locked recipe is {w}x{h} {f} FPS {n} frames"
        )


def check_motion_prefix_frames(frames: int, render_frames: int) -> None:
    """A motion prefix length must be 8k (prefix + anchor on the causal grid) and leave new frames."""
    if isinstance(frames, bool) or not isinstance(frames, int):
        raise ValueError("motion prefix frames must be an integer")
    if frames < 8 or frames % 8 or frames > MOTION_PREFIX_MAX_FRAMES or frames >= render_frames - 1:
        raise ValueError(
            f"motion prefix frames must be a multiple of 8 in 8..{MOTION_PREFIX_MAX_FRAMES} "
            f"and shorter than the {render_frames}-frame render, got {frames}"
        )


def stage1_size(width: int, height: int) -> tuple[int, int]:
    """Stage-1 canvas exactly as ``DistilledPipeline._prepare_run`` derives it."""
    return width // 2, height // 2
