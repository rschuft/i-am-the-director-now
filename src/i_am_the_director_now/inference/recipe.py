"""The one locked LTX render recipe (torch-free; shared by server, client, worker and adapter).

Every recipe constant lives here. ``components.lock.toml`` ``[recipe]`` mirrors the shape
values and a unit test keeps the two in agreement.

Upstream facts this recipe relies on (pinned LTX-2 f0f2f860, ltx-pipelines 1.6.2):

* ``DistilledPipeline`` takes the FINAL decoded ``height``/``width`` and derives stage 1
  itself as ``width // 2`` x ``height // 2`` (``distilled.py`` ``_prepare_run``), then
  upsamples x2 with the spatial upscaler. Requests therefore carry the final size (768x448
  by default) and the worker never doubles them; stage 1 is 384x224 at the default size.
* Two-stage sizes must be multiples of 64 (``helpers.assert_resolution``); frame counts
  must sit on the causal grid ``8k + 1`` (``helpers.snap_frames_to_grid``): 289 = 8*36 + 1
  (a segment without a motion prefix) and 313 = 8*39 + 1 (a continuation with one).
* With no chunk configuration the pipeline renders the whole clip as one chunk
  (``distilled.py:302-303``); long clips decode in 80-frame temporal VAE tiles (24 overlap).
* ``DistilledPipeline.__call__`` takes the denoising schedules as ``stage_1_sigmas`` /
  ``stage_2_sigmas`` (defaults ``DISTILLED_SIGMAS``: 8 stage-1 steps, ``STAGE_2_DISTILLED_SIGMAS``:
  the 3-step stage-2 refinement). The recipe locks those defaults: the adapter never passes other
  schedules (``ltx_adapter.DIFFUSION_STEPS`` counts them).
* ``ImageConditioningInput.replace`` must target pixel frame 0 or ``1 + 8k``;
  ``ImageConditioningInput.guide`` accepts any pixel frame.
"""

from __future__ import annotations

RECIPE_ID = "distilled-2.5-two-stage"
PIPELINE = "ltx_pipelines.distilled.DistilledPipeline"

# Final decoded output (what every request's width/height mean). WIDTH x HEIGHT is the default
# size; a scene may render at any of SIZES (below), chosen for the next new scene.
WIDTH = 768
HEIGHT = 448
FPS = 24
# Owner-selectable render sizes, each a two-stage size (multiples of 64, stage 1
# half of it). MEASURED_ACTION_S: the measured warm render time of one 12 s segment (a 313-frame
# continuation) on the target PC (docs/build-provenance.md "Seamless segments").
# Every segment of one scene renders at that scene's size. Adds 1280x704 and 1536x896:
# offered because the whole I1 chain rendered at each with at least 16 GiB of VRAM headroom and at
# least 16 GiB of RAM available (the times: the chain's median warm continuation, docs/build-provenance.md
# "Higher-resolution renders").
SIZES: tuple[tuple[int, int], ...] = ((576, 320), (768, 448), (1024, 576), (1280, 704), (1536, 896))
DEFAULT_SIZE: tuple[int, int] = (WIDTH, HEIGHT)
MEASURED_ACTION_S: dict[tuple[int, int], float] = {
    (576, 320): 18.0,
    (768, 448): 27.0,
    (1024, 576): 42.0,
    (1280, 704): 64.0,
    (1536, 896): 110.0,
}
# Owner decision (supersedes R1's 241-frame action and the idle loop): a published
# segment is exactly 12 s at 24 FPS. A continuation renders 313 frames = 24 prefix frames + the
# anchor + 288 new frames; the worker drops the 25 regenerated prefix frames, so the published
# segment starts on the frame that truly follows the previous segment's last frame. A segment with
# no motion prefix (a seeded opening, or the first continuation of an image-only scene) renders the
# nearest valid grid length above 12 s, 289 frames, and drops its last decoded frame.
SEGMENT_FRAMES = 288  # the PRE-D6 fixed length (12.000 s at 24 FPS): every segment made before D6 has it
OPENING_RENDER_FRAMES = 289  # 8 * 36 + 1: a 288-frame segment without a motion prefix
CONTINUATION_RENDER_FRAMES = 313  # 8 * 39 + 1: 24 prefix frames + the anchor + 288 new frames
ACTION_MODES = ("seeded_opening", "continuation")

# --- Segment length ---------------------------------------------------------------------------
# Owner decision (2026-11-18): a segment's length follows its action. The length is predicted per part (one segment)
# by the official LTX-2.5 duration head (``ltx_core.duration_head``, the optional ``duration-head`` model bundle) from
# the part's encoded LTX prompt, and snapped to the nearest valid published length from LENGTH_MIN_FRAMES up to the
# longest segment. Valid published lengths are multiples of LENGTH_STEP_FRAMES: a render must sit on the causal grid
# 8k + 1, and it is the published frames + 1 (the frame an opening drops) or + MOTION_PREFIX_FRAMES + 1 (the prefix and
# the anchor a continuation drops), both 8k + 1 exactly when the published length is 8k. Post-S13 W38 (the Owner,
# 2026-11-29: "Just switch. Ideally the limit is a setting as is the use of the predictor."): the longest segment is a
# setting of whole seconds, LONGEST_CHOICES_S (2-20 s, 24 frames each, so on the 8-frame grid), 20 s by default; it
# replaced D6's fixed 10 s cap. Every published length up to LENGTH_MAX_FRAMES (20 s) is valid in a request, whatever
# the setting is now, so a segment made under another setting (or 288 frames, 12 s, before D6) stays valid.
# Basis: docs/architecture.html "Segment length and parts (D6)".
LENGTH_STEP_FRAMES = 8
LENGTH_MIN_FRAMES = 48  # 2 s
LENGTH_MAX_FRAMES = 480  # 20 s: the longest the setting offers (W38; D6 capped every segment at 240, 10 s)
LONGEST_CHOICES_S: tuple[int, ...] = tuple(range(2, 21))  # the longest-segment setting, whole seconds (W38)
LONGEST_DEFAULT_S = 20
PREDICT_LENGTH_DEFAULT = True  # predict each segment's length from its prompt (off: every segment is the longest)
LENGTHS: tuple[int, ...] = tuple(range(LENGTH_MIN_FRAMES, LENGTH_MAX_FRAMES + 1, LENGTH_STEP_FRAMES))
SEGMENT_LENGTHS: tuple[int, ...] = LENGTHS  # every published length a request may carry (the pre-D6 288 among them)
LENGTH_HEAD = "ltx-2.5-duration-head"  # the upstream head the prediction comes from (recorded per segment)
# Post-S13 W38c (the supervisor's decision: stay inside the trained range, never extrapolate): no render exceeds 481
# frames (8 * 60 + 1). LTX-2.5's temporal RoPE positions are seconds (pixel frame / fps, ltx_core/tools.py:168-173)
# divided by ``positional_embedding_max_pos[0]`` = 20 (the checkpoint config; upstream's default,
# ltx_core/model/transformer/model.py:101-102, rope.py:138-146 and 150-164): a 481-frame render's last latent sits at
# 19.875 s, a 505-frame one at 20.875 s (beyond). Upstream's own longest shot is 20 s
# (ltx_pipelines/utils/blocks/duration_predictor.py:74-75). An opening publishes up to 480 frames (481 - 1); a
# continuation that carries the 24-frame motion prefix and its anchor publishes up to 456 (481 - 25, 19 s).
MAX_RENDER_FRAMES = 481
CONTINUATION_CAP_REASON = "the model's 20 s range includes the 1 s a continuation carries over"


def max_published(*, prefix: bool, prefix_frames: int | None = None) -> int:
    """The longest published length a render may have (W38c): :data:`MAX_RENDER_FRAMES` less what it drops (the
    motion prefix and its anchor, or the frame an opening drops)."""
    lead = (MOTION_PREFIX_FRAMES if prefix_frames is None else prefix_frames) + 1 if prefix else 1
    return MAX_RENDER_FRAMES - lead


def check_segment_frames(frames: int) -> int:
    """``frames`` if it is a valid published segment length (:data:`SEGMENT_LENGTHS`), else ``ValueError``."""
    if isinstance(frames, bool) or not isinstance(frames, int) or frames not in SEGMENT_LENGTHS:
        raise ValueError(f"a segment publishes {LENGTH_MIN_FRAMES}..{LENGTH_MAX_FRAMES} frames in steps of "
                         f"{LENGTH_STEP_FRAMES}, got {frames!r}")
    return frames


def check_longest_s(seconds: int) -> int:
    """``seconds`` if it is a longest-segment setting (:data:`LONGEST_CHOICES_S`), else ``ValueError``."""
    if isinstance(seconds, bool) or not isinstance(seconds, int) or seconds not in LONGEST_CHOICES_S:
        raise ValueError(f"the longest segment is a whole number of seconds from {LONGEST_CHOICES_S[0]} to "
                         f"{LONGEST_CHOICES_S[-1]}, got {seconds!r}")
    return seconds


def longest_frames(seconds: int = LONGEST_DEFAULT_S, fps: int = FPS) -> int:
    """The published length of the longest segment ``seconds`` (a :data:`LONGEST_CHOICES_S` value) at ``fps``."""
    return check_segment_frames(check_longest_s(seconds) * fps)


def length_limit(longest: int = LENGTH_MAX_FRAMES, *, prefix: bool = False) -> int:
    """The longest a new segment may publish: the longest-segment setting (``longest`` frames, a valid length),
    capped at :func:`max_published` for a render with (``prefix``) or without a motion prefix (W38c)."""
    return min(check_segment_frames(longest), max_published(prefix=prefix))


def snap_length(seconds: float, fps: int = FPS, *, longest: int = LENGTH_MAX_FRAMES, prefix: bool = False) -> int:
    """The valid published length (:data:`LENGTHS`) nearest to ``seconds``, clamped to 2 s .. ``longest`` frames (a
    valid length; the longest-segment setting) and, W38c, to what a render with (``prefix``) or without a motion
    prefix may publish (:func:`length_limit`); ties round up."""
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or seconds != seconds or seconds < 0:
        raise ValueError(f"a predicted length is a non-negative number of seconds, got {seconds!r}")
    limit = length_limit(longest, prefix=prefix)
    steps = int(seconds * fps / LENGTH_STEP_FRAMES + 0.5) if seconds != float("inf") else limit
    return min(limit, max(LENGTH_MIN_FRAMES, steps * LENGTH_STEP_FRAMES))


def redo_tail_start(output_frames: int) -> int:
    """The first frame a body redo keeps of a segment of ``output_frames`` (and where every render codes an IDR)."""
    return check_segment_frames(output_frames) - REDO_TAIL_FRAMES

# Stage 1 as upstream derives it (width // 2, height // 2); recorded, never requested.
STAGE1_WIDTH = WIDTH // 2
STAGE1_HEIGHT = HEIGHT // 2

# --- Text the GPU worker receives ----------------------------------------------------------------
# An LTX prompt (a director result or a direct prompt) is at most this long; the worker protocol
# enforces the same bound (protocol.MAX_PROMPT_CHARS).
MAX_LTX_PROMPT_CHARS = 4000

# Image conditioning strengths (recipe-locked; requests must carry exactly these).
# Seeded opening and continuation start: the normalized upload or the committed anchor replaces
# latent frame 0, so it is the literal first frame.
ANCHOR_REPLACE_STRENGTH = 1.0
# There is no soft frame-0 guide mode. Measured (S03b-S03d, docs/build-provenance.md): a
# frame-0 ImageGuide at any strength tried (0.8, 0.5, 0.3) reproduces the image as the
# opening frame; the pinned model cannot place the image's subject in a new setting. A seed
# prompt therefore describes motion that starts from the image (S03e).

# --- Motion prefix (video extend; the previous action's tail) ---------
# A continuation is conditioned on the frames that actually played just before its first frame:
# the last MOTION_PREFIX_FRAMES + 1 published frames of the previous segment's ACTION, the last of
# which is the committed anchor (the action's exact last frame). That pixel clip (25 frames, on the
# causal grid: latent frames 0..3) is VAE-encoded and pinned at latent 0 with
# VideoConditionByLatentIndex, exactly as upstream's chunk carry pins the previous chunk's tail
# (ltx_pipelines/chunks/operators.py _append_carry, strength 1.0). After decoding, the first
# MOTION_PREFIX_FRAMES + 1 frames reproduce frames that already played and are dropped, video and
# audio, as upstream drops a chunk's carried frames (_drop_video_overlap): the published segment's
# first frame is pixel frame 25 of the render, the frame that follows the anchor, so no frame
# repeats and none is skipped. A source without a usable action tail (an image-only scene's first
# segment, or a scene whose previous action is unreadable) uses the anchor alone as frame 0.
# Basis: docs/build-provenance.md "Motion prefix" and "Seamless segments".
MOTION_PREFIX_FRAMES = 24  # 1 s of played frames; a multiple of 8 so prefix + anchor = 8k + 1 frames
MOTION_PREFIX_STRENGTH = 1.0  # upstream chunk carry strength (frozen latents)
MOTION_PREFIX_MAX_FRAMES = 48
# The audio of every segment is faded in and out over this long (raised cosine, inside the worker,
# before the AAC encode), so joining two independently generated tracks can never click.
AUDIO_EDGE_FADE_S = 0.008
# The render reproduces its prefix through the VAE, so its copy of the anchor (pixel frame 24) differs
# slightly from the anchor that actually played (about 31-33 dB). That difference, added to the
# first new frames and faded out over this many frames (raised cosine), carries the picture across the
# join: the first published frame continues from the real anchor, and the correction is gone 1/3 s later.
# Basis: docs/build-provenance.md "Seamless segments".
SEAM_RESIDUAL_FRAMES = 8

# --- Scene reference guide ----------------------------------------------------
# A continuation also sees the scene's REFERENCE FRAME (the anchor that opened the scene, or the
# anchor of the revision that carried out the latest requested appearance change) as an
# out-of-clip upstream ImageGuide: ImageConditioningInput.guide(reference, frame_idx < 0). Upstream
# skips guides in its in-clip check (chunks/conditionings.py assert_image_frames_in_clip: "their
# index only sets the keyframe's RoPE time, so it may sit before frame 0 (e.g. -1 for a look still
# just before the shot)") and lowers it to VideoConditionByKeyframeIndex: one latent frame of
# extra clean tokens the clip attends to, never an output frame. Without it a continuation sees
# only the previous clip's tail, so small appearance deviations compound along the chain.
# Basis for the values: docs/build-provenance.md "Scene reference guide".
REFERENCE_GUIDE_FRAME_IDX = -121  # 5 s before the clip (RoPE time only): "the scene earlier", not the next frame
REFERENCE_GUIDE_STRENGTH = 1.0  # clean keyframe tokens (denoise mask 1 - strength = 0)

# --- End-frame hold ------------------------------------------------------------------
# A held direction's render carries one more upstream image input after the others: the direction's END STILL (an
# image edit of the scene's hold reference into the end state the director wrote, imagegen/still.py) as an
# ImageConditioningInput.guide at the LAST render frame (frames - 1), strength 1.0. In a continuation with a motion
# prefix (313 frames) that is the last published frame; in a render without one (289 frames) it is the frame the
# segment drops. It is a guide target only: the canonical anchor is still the packaged action's exact last frame.
# Basis: DC arm CK2a (dev/darkness_dc/RESULTS.md: it stops within-segment darkening and identity loss on stay-put
# scenes) with FLUX.2 [klein] (dev/anchor_am/RESULTS.md); the binding and strength are DK's / DC's
# (upstream's keyframe example strength). Absent (the default): the request is exactly what it always was.
HOLD_GUIDE_STRENGTH = 1.0


def hold_guide_frame_idx(frames: int) -> int:
    """The pixel frame a held render's end still guides: the render's last frame."""
    return frames - 1


# --- Redo a segment ------------------------------------------------------------------------
# A BODY REDO re-renders an earlier segment k with both ends pinned: it starts exactly as the old take did (anchor
# k-1 as frame 0, the same motion prefix, the scene reference guide) and is end-conditioned on the OLD take's last
# REDO_TAIL_FRAMES published frames, each an upstream ImageConditioningInput.guide at its own render frame, strength
# REDO_TAIL_STRENGTH (H1's guide item, repeated). The published take is the new render's first REDO_TAIL_START frames
# followed by the old take's last REDO_TAIL_FRAMES frames reused bit for bit (their H.264 packets copied), so the
# anchor k and every later segment stay exactly as they were; the only new seam is body -> tail inside the segment.
# One predeclared configuration: the tail is as long as the motion prefix plus its anchor (25 frames), never swept.
# The packet copy needs a closed GOP at the tail: every render therefore encodes an IDR at published frame
# REDO_TAIL_START (one extra keyframe, the picture is unchanged). A take made before that has none and can only be
# redone while it is the scene's latest segment (a latest redo replaces the whole segment and pins nothing).
# Basis: docs/build-provenance.md "Redo a segment".
REDO_TAIL_FRAMES = MOTION_PREFIX_FRAMES + 1  # 25: the motion prefix's 24 frames + its anchor
REDO_TAIL_STRENGTH = 1.0  # H1's guide strength (clean keyframe tokens)
# 263: the first kept frame of a pre-D6 (288-frame) segment; every length has its own (redo_tail_start).
REDO_TAIL_START = SEGMENT_FRAMES - REDO_TAIL_FRAMES
# The body's audio crosses into the old take's audio over this long (raised cosine) at the splice.
REDO_AUDIO_CROSSFADE_S = AUDIO_EDGE_FADE_S
# Post-measurement switch (docs/build-provenance.md): the body redo of an earlier segment is offered as experimental
# (labelled, with the limitation shown) when its predeclared seam rule did not pass on every measured take.
REDO_BODY_EXPERIMENTAL = True
REDO_BODY_NOTE = ("The start and the end of this segment stay exactly as they are (the next segment still joins it "
                  "frame for frame); only the middle is made again, so the new action must end where the old one "
                  "ended.")


def redo_tail_frame_indices(render_frames: int, prefix_frames: int | None) -> tuple[int, ...]:
    """The render frames a body redo's tail guides sit at: the old take's last published frames, in place.

    ``prefix_frames``: the request's motion prefix length (its frames + the anchor are dropped before the published
    frames), or ``None`` for a render without one (published frame ``i`` is render frame ``i``).
    """
    lead = 0 if prefix_frames is None else prefix_frames + 1
    output = render_frames - (lead if prefix_frames is not None else 1)  # the published frames
    if output not in SEGMENT_LENGTHS:
        raise ValueError(f"a {render_frames}-frame render does not publish a valid segment length")
    first = lead + output - REDO_TAIL_FRAMES
    if first + REDO_TAIL_FRAMES > render_frames:
        raise ValueError(f"a {render_frames}-frame render has no room for the {REDO_TAIL_FRAMES}-frame pinned tail")
    return tuple(range(first, first + REDO_TAIL_FRAMES))

# --- Identity hold: MSR reference conditioning ---------------------------------------
# With identity hold on and the Licon MSR reference adapter loaded (models/reference_adapter.py), the
# revision's references are VAE-encoded at each stage's size, given their learned slot embedding and
# appended as clean keyframe tokens just before the clip (inference/msr.py, a port of the plugin's
# Multi-Reference Guide). That replaces the scene reference guide above; the motion prefix is unchanged.
# Values: the plugin's sample workflow (LTX2.5-MSR-sample-workflow-V2.json, guide nodes 108 and 169).
MSR_REFERENCE_FRAMES = 33  # each still repeated to 33 frames (5 latent frames)
MSR_GUIDE_STRENGTH = 1.0  # clean reference tokens
# Stage-2 sigmas with identity hold: None = upstream's STAGE_2_DISTILLED_SIGMAS (0.909375 start). The
# workflow's refiner starts at 0.85; the I5 measurement kept upstream's (docs/build-provenance.md).
MSR_STAGE_2_SIGMAS: tuple[float, ...] | None = None
# Where the reference tokens sit in time (inference/msr.py frame_offset). "plugin": the plugin's -(N - i) pixel
# frames, which overlap the clip's first frames (I5's C1: broken first frames and cuts at the seams).
# "before-clip" (candidate C3): one 33-frame window per slot, the last ending at pixel time 0.
MSR_PLACEMENT = "before-clip"
# W34: a Face & hair reference reaches the adapter as a face sheet (media/reference_sheet.py compose_face_sheet), one
# per person: the face-and-hair crops on a white canvas at the render's size, each panel this fraction of the canvas
# height (the head about half the frame height, like the face panel of the plugin's validation sheets), at most this
# many head views side by side. The tight crop alone filled the frame and the renders copied that framing.
MSR_FACE_SHEET_HEAD_FRACTION = 0.5
MSR_FACE_SHEET_VIEWS = 3
# The reference adapter's LoRA is fused only into the identity-hold bundle, so switching identity
# hold starts a GPU worker for the other bundle before the next segment (its RAM fill included). Measured extra
# time of that next segment over a warm one (docs/build-provenance.md "Identity hold").
MEASURED_HOLD_SWITCH_S = 60

# --- Hold opening look ----------------------------------------------------------------------
# A request's optional ``tone_hold`` names the scene's anchor look (media/tone.py: global CIELAB statistics of the
# upload, or of the last frame of the latest segment that carried out a requested lighting change); the worker maps
# each published frame by one global tone curve on L* (through the 5/50/95 % quantiles) and one affine map on a*
# and b* (mean and deviation), weighted smoothly from 0 (first frame) to 1 (last frame), that brings the segment's
# last TONE_HOLD_TAIL_FRAMES toward the anchor look within the bounds below.
# Basis: docs/build-provenance.md "Hold opening look".
TONE_HOLD_MEASURE_BLOCK = 8  # statistics on the frame averaged over 8x8 pixel blocks (global, no detail)
TONE_HOLD_QUANTILES = (0.05, 0.50, 0.95)  # the L* tone curve's knots: shadows, mid-tones, highlights
TONE_HOLD_TAIL_FRAMES = 24  # the segment's last 1 s defines the correction at full weight
TONE_HOLD_MAX_SHIFT_L = 6.0  # no L* knot moves by more than this per segment
TONE_HOLD_MAX_SLOPE = 1.5  # the L* curve's slope (contrast) stays within 1/1.5 .. 1.5
TONE_HOLD_MAX_SHIFT_AB = 4.0  # a*, b* means move by at most this per segment
TONE_HOLD_MAX_SCALE_AB = 1.25  # a*, b* deviations (colourfulness) change by at most x1.25 (or /1.25) per segment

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

# --- Launch-time LoRAs (I3) -----------------------------------------------------------------
# LoRAs from the LoRA slot (models/lora.py) are fused ONCE, when the transformer is RAM-filled,
# into the retained (page-locked) weights, through upstream's own LoRA path (DistilledPipeline
# loras= -> LoRAFuser, product (B * strength) @ A). The fuse rule is ours: the delta is
# aggregated in float32 and the sum weight + delta is rounded to the stored dtype (FP8 e4m3 for
# the fp8-cast block linears, BF16 elsewhere) by DITHERED (stochastic) rounding, with a fixed
# seed per weight key so every fill is reproducible. Plain round-to-nearest (upstream's FP8 path
# without Triton) loses most of a small delta: FP8 e4m3 keeps 3 mantissa bits.
# Basis: docs/build-provenance.md "Launch-time LoRAs (I3)".
LORA_FUSE_RULE = "iatdn-dither-v1"
LORA_DITHER_SEED = 20261119
# S14: on an NVFP4 transformer (kept 4-bit, inference/nvfp4.py) nothing is fused: every LoRA is applied at run time,
# W x + B A x, by a forward hook on each Linear it targets. Its identity entry says so (a bundle id of its own).
LORA_RUNTIME_RULE = "iatdn-runtime-v1"
# At most 4 LoRAs load: one reference adapter and two identity LoRAs; plain video LoRAs count only towards the 4. (The
# 4 once counted a reference-sheet IC-LoRA too, Ingredients, removed in post-S13 W37; the total was kept.)
LORA_MAX = 4
LORA_MAX_PER_KIND = {"reference-adapter": 1, "identity": 2}
LORA_STRENGTH_RANGE = (-10.0, 10.0)  # W12b: a manifest.toml strength, as the app's (models/picks.py)

# Default-size profile (a scene at another size uses profile_for(mode, width, height)).
ACTION_PROFILE: tuple[int, int, int, int] = (WIDTH, HEIGHT, FPS, SEGMENT_FRAMES)


def check_size(width: int, height: int) -> tuple[int, int]:
    """``(width, height)`` if it is one of :data:`SIZES`, else ``ValueError``."""
    if isinstance(width, bool) or isinstance(height, bool) or (width, height) not in SIZES:
        choices = ", ".join(f"{w}x{h}" for w, h in SIZES)
        raise ValueError(f"unsupported render size {width}x{height}; the sizes are {choices}")
    return width, height


def render_frames(*, prefix: bool, output_frames: int = SEGMENT_FRAMES, prefix_frames: int = MOTION_PREFIX_FRAMES) -> int:
    """How many frames a segment of ``output_frames`` published frames renders: with a motion prefix (its frames and
    the anchor are dropped), or without one (the last decoded frame is dropped). Per segment; never more than
    :data:`MAX_RENDER_FRAMES` (W38c: ``ValueError``)."""
    check_segment_frames(output_frames)
    frames = output_frames + (prefix_frames + 1 if prefix else 1)
    if frames > MAX_RENDER_FRAMES:
        raise ValueError(f"a {output_frames}-frame segment would render {frames} frames, more than the "
                         f"{MAX_RENDER_FRAMES} the model's 20 s range holds")
    return frames


def output_frames_of(render: int, *, prefix: bool, prefix_frames: int = MOTION_PREFIX_FRAMES) -> int:
    """The published frames of a ``render``-frame render (the inverse of :func:`render_frames`)."""
    return render - (prefix_frames + 1 if prefix else 1)


def profile_for(mode: str, width: int = WIDTH, height: int = HEIGHT, *, prefix: bool = False,
                output_frames: int = SEGMENT_FRAMES,
                prefix_frames: int = MOTION_PREFIX_FRAMES) -> tuple[int, int, int, int]:  # fmt: skip
    """The locked (width, height, fps, render frames) of a segment of ``output_frames`` at a supported size."""
    check_size(width, height)
    if mode not in ACTION_MODES:
        raise ValueError(f"unknown render mode {mode!r}")
    if prefix and mode != "continuation":
        raise ValueError(f"only a continuation carries a motion prefix, not {mode}")
    return (width, height, FPS, render_frames(prefix=prefix, output_frames=output_frames, prefix_frames=prefix_frames))


def assert_profile(mode: str, width: int, height: int, fps: int, frames: int, *, prefix: bool = False,
                   prefix_frames: int = MOTION_PREFIX_FRAMES) -> None:
    """The size must be one of :data:`SIZES`; FPS is locked; the render must publish a valid segment length
    (:data:`SEGMENT_LENGTHS`, so the render length is 8k + 1 for the mode and prefix)."""
    check_size(width, height)
    valid = isinstance(frames, int) and not isinstance(frames, bool)
    output = output_frames_of(frames, prefix=prefix, prefix_frames=prefix_frames) if valid else -1
    if valid and frames > MAX_RENDER_FRAMES:  # W38c: inside the model's 20 s position range
        raise ValueError(f"unsupported {mode} render of {frames} frames: at most {MAX_RENDER_FRAMES} (the model's "
                         f"20 s range)")
    if output not in SEGMENT_LENGTHS or fps != FPS:
        raise ValueError(
            f"unsupported {mode} render profile {width}x{height} {fps} FPS {frames} frames; the locked recipe is "
            f"{FPS} FPS and a render that publishes {LENGTH_MIN_FRAMES}..{LENGTH_MAX_FRAMES} frames in steps of "
            f"{LENGTH_STEP_FRAMES} after dropping "
            f"{prefix_frames + 1 if prefix else 1} frame(s)"
        )
    profile_for(mode, width, height, prefix=prefix, output_frames=output, prefix_frames=prefix_frames)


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
