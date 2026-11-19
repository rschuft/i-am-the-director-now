"""Canonical animated idle loops (S05): anchor A -> subtle motion -> A, encoded once, validated decoded.

Two entry points, both staging ``idle.mp4`` + ``idle.part.json`` (sealed, written last) in
the bundle's staging directory, ready for :func:`~i_am_the_director_now.media.bundle.publish_bundle`:

* :func:`build_initial_idle_from_anchor` - the opening anchor A0 (a normalized upload in
  literal-anchor mode, the seeded opening's canonical last frame in seeded-opening mode).
  The idle part owns ``anchor.png`` (an idle-only ``initial-idle`` bundle).
* :func:`build_idle` - a packaged action's settled end anchor. The action part owns
  ``anchor.png``; the idle part references the same file and SHA-256.

Either way the anchor PNG that conditions the idle is the same immutable file (same SHA-256)
that the successor action's frame-0 conditioning uses.

Primary source (``idle_source: "ltx"``): one render on the resident GPU worker in mode
``idle`` - the anchor replaces frame 0 and guides frame 48 - with the recipe-locked
:data:`~i_am_the_director_now.inference.recipe.IDLE_PROMPT` (the shipped default; post-S13 D-ui the
idle prompt is editable and each job carries the revision in effect, :attr:`IdleRenderer.prompt`).
Every idle renders at its scene's size (:attr:`IdleRenderer.width` x ``height``, one of
``recipe.SIZES``), which is also its anchor's size. The loop presents source frames
0..47: frame 48 is the guided return to the anchor, i.e. the next cycle's frame 0, so it
is dropped and playback never shows the seam frame twice. The guided end matches the
anchor's content but not frame 0's exact VAE texture, so the last
:data:`~i_am_the_director_now.inference.recipe.IDLE_TAIL_DISSOLVE_FRAMES` presented frames
are cross-dissolved toward frame 0. The decoded render frames are encoded once (libx264, the
packaging settings); the render's own audio is replaced by digital silence.

Fallback (``idle_source: "fallback_micromotion"``), when the LTX idle is unavailable or fails
validation: a deterministic cosine zoom ping-pong of the anchor image (Pillow resampling,
frame 0 = the exact anchor pixels, the terminal = frame-0 frame omitted), encoded once by
FFmpeg. It animates the image, not the character, and says so in the manifest.

Validation decodes the encoded loop (never bitwise) and checks, against the lossless anchor:
first and last presented frames (PSNR and luma SSIM), the render's own terminal frame (it must
return to the anchor about as closely as its frame 0), visible structural motion (block luma
with brightness removed, so texture shimmer does not count), calm amplitude, a wrap step
(last -> first) no larger than the loop's own motion or the codec's GOP step, the exact loop
frame count and silent audio. A loop that
fails is never staged; if both sources fail, :class:`IdleBuildError` is raised and the caller
keeps the labeled still (nothing is claimed as a moving loop).
"""

from __future__ import annotations

import hashlib
import math
import os
import shutil
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from i_am_the_director_now.inference import recipe
from i_am_the_director_now.inference.client import WorkerError
from i_am_the_director_now.inference.protocol import MEDIA_FORMAT_MP4, Complete, ProtocolError, RenderRequest
from i_am_the_director_now.media import anchors
from i_am_the_director_now.media.bundle import (
    BundleError,
    part_manifest_name,
    read_part_manifest,
    stage_file_record,
    write_part_manifest,
)
from i_am_the_director_now.media.ffmpeg import (
    DEFAULT_TIMEOUT_S,
    FFmpegError,
    FFmpegTools,
    MediaProbe,
    ffmpeg_args,
    probe,
    run_tool,
)
from i_am_the_director_now.media.package import (
    AAC_BITRATE,
    ANCHOR_FILE,
    ENCODE_PRESET,
    MediaSpec,
    MediaValidationError,
    validate_browser_mp4,
)

IDLE_FILE = "idle.mp4"
SOURCE_LTX = "ltx"
SOURCE_FALLBACK = "fallback_micromotion"
_JOB_ID_MAX = 64
_SSIM_WINDOW = 7
_EPS = 1e-9
# One constant quantizer for every frame type (I/P/B ratios 1.0). With CRF, x264 codes the IDR
# that opens each cycle sharper than the P frames that end it, and the loop "pops" at the seam;
# measured on the real S05 idles: decoded wrap step 1.1-2.5 at crf 19 vs 0.8-1.2 here, with
# the seam frames 43-48 dB from their source. Files stay small (about 60-260 KB per 2 s).
IDLE_X264_RATE = ("-qp", "16", "-x264-params", "ipratio=1.0:pbratio=1.0")


class IdleBuildError(RuntimeError):
    """No idle loop could be validated; nothing was staged. ``diagnostics`` says why."""

    def __init__(self, message: str, diagnostics: list[dict[str, Any]]) -> None:
        super().__init__(message)
        self.diagnostics = diagnostics


@dataclass(frozen=True)
class IdleRenderer:
    """How to ask the resident GPU worker for one idle render.

    ``render`` sends one request and returns its ``complete`` message (for example
    ``functools.partial(client.render, timeout_s=...)``). ``output_dir`` is where the worker
    writes its raw MP4; it must lie inside the worker's allow roots. When it lies inside the
    staging directory the raw file (and that directory, if left empty) is removed after the
    build; otherwise it is left for diagnosis. ``seed`` defaults to one derived from the
    anchor's SHA-256, so an anchor always gets the same idle (for the same idle prompt).
    ``prompt`` is the idle prompt of the job (default: the shipped one); ``width`` x ``height`` is
    the scene's size.
    """

    render: Callable[[RenderRequest], Complete]
    model_bundle_id: str
    output_dir: Path
    revision: int = 0
    seed: int | None = None
    prompt: str = recipe.IDLE_PROMPT
    width: int = recipe.WIDTH
    height: int = recipe.HEIGHT


@dataclass(frozen=True)
class LoopMetrics:
    frames: int
    first_psnr_db: float  # decoded first presented frame vs the lossless anchor
    first_ssim: float
    last_psnr_db: float  # decoded last presented frame vs the lossless anchor
    last_ssim: float
    wrap_psnr_db: float  # last vs first presented frame (the seam the player crosses)
    wrap_mad: float  # mean |Y(first) - Y(last)|
    step_mad_mean: float  # mean |Y(n+1) - Y(n)| over the loop: the motion metric
    step_mad_p90: float
    step_mad_max: float
    seam_step_ratio: float  # wrap_mad / step_mad_p90
    max_anchor_mad: float  # largest mean |Y(n) - Y(anchor)|: calm bound
    motion_amplitude: float  # structural motion (block luma, brightness removed): the motion metric
    audio_peak_dbfs: float  # -inf for digital silence
    # The source sequence before encoding (and before the tail dissolve): its frame 0 and its
    # terminal frame (the one the loop omits) vs the anchor, and terminal vs frame 0.
    source_start_psnr_db: float
    source_end_psnr_db: float
    source_end_mad: float

    def to_json(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key, value in self.__dict__.items():
            if isinstance(value, float):
                out[key] = None if not math.isfinite(value) else round(value, 4)
            else:
                out[key] = value
        return out


def thresholds_json() -> dict[str, float]:
    return {
        "seam_min_psnr_db": recipe.IDLE_SEAM_MIN_PSNR_DB,
        "seam_min_ssim": recipe.IDLE_SEAM_MIN_SSIM,
        "seam_max_end_drop_db": recipe.IDLE_SEAM_MAX_END_DROP_DB,
        "motion_floor": recipe.IDLE_MOTION_FLOOR,
        "motion_block": recipe.IDLE_MOTION_BLOCK,
        "max_anchor_mad": recipe.IDLE_MAX_ANCHOR_MAD,
        "seam_max_step_ratio": recipe.IDLE_SEAM_MAX_STEP_RATIO,
        "seam_codec_allowance": recipe.IDLE_SEAM_CODEC_ALLOWANCE,
        "audio_max_peak_dbfs": recipe.IDLE_AUDIO_MAX_PEAK_DBFS,
    }


def loop_problems(metrics: LoopMetrics, expected_frames: int) -> list[str]:
    """Every way ``metrics`` violates the idle-loop contract (empty: the loop validates)."""
    m, problems = metrics, []
    if m.frames != expected_frames:
        problems.append(f"loop decodes to {m.frames} frames, expected {expected_frames} (terminal seam frame dropped)")
    for name, psnr, ssim in (("first", m.first_psnr_db, m.first_ssim), ("last", m.last_psnr_db, m.last_ssim)):
        if psnr < recipe.IDLE_SEAM_MIN_PSNR_DB or ssim < recipe.IDLE_SEAM_MIN_SSIM:
            problems.append(
                f"{name} presented frame vs anchor: PSNR {psnr:.2f} dB / SSIM {ssim:.4f} "
                f"(minimum {recipe.IDLE_SEAM_MIN_PSNR_DB} dB / {recipe.IDLE_SEAM_MIN_SSIM})"
            )
    end_floor = max(recipe.IDLE_SEAM_MIN_PSNR_DB, m.source_start_psnr_db - recipe.IDLE_SEAM_MAX_END_DROP_DB)
    if m.source_end_psnr_db < end_floor:
        problems.append(
            f"the render does not return to the anchor: terminal frame {m.source_end_psnr_db:.2f} dB vs frame 0 "
            f"{m.source_start_psnr_db:.2f} dB (minimum {end_floor:.2f} dB)"
        )
    if m.motion_amplitude < recipe.IDLE_MOTION_FLOOR:
        problems.append(
            f"static clip: structural motion {m.motion_amplitude:.3f} < {recipe.IDLE_MOTION_FLOOR} "
            f"(mean inter-frame difference {m.step_mad_mean:.4f})"
        )
    if m.max_anchor_mad > recipe.IDLE_MAX_ANCHOR_MAD:
        problems.append(f"not calm: a frame departs {m.max_anchor_mad:.2f} from the anchor (> {recipe.IDLE_MAX_ANCHOR_MAD})")
    wrap_limit = max(recipe.IDLE_SEAM_MAX_STEP_RATIO * m.step_mad_p90, recipe.IDLE_SEAM_CODEC_ALLOWANCE)
    if m.wrap_mad > wrap_limit:
        problems.append(
            f"visible seam: wrap step {m.wrap_mad:.3f} exceeds {wrap_limit:.3f} "
            f"(max of {recipe.IDLE_SEAM_MAX_STEP_RATIO}x the loop's p90 step, codec allowance "
            f"{recipe.IDLE_SEAM_CODEC_ALLOWANCE})"
        )
    if m.audio_peak_dbfs > recipe.IDLE_AUDIO_MAX_PEAK_DBFS:
        problems.append(f"idle audio peaks at {m.audio_peak_dbfs:.1f} dBFS (> {recipe.IDLE_AUDIO_MAX_PEAK_DBFS})")
    return problems


# --- decoded measurement ----------------------------------------------------------------


def _luma(rgb: np.ndarray) -> np.ndarray:
    rgb = rgb.astype(np.float64)
    return 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]


def psnr_db(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return math.inf if mse == 0 else 10.0 * math.log10(255.0**2 / mse)


def _box_mean(x: np.ndarray, k: int) -> np.ndarray:
    """Mean over every k x k window (valid positions only), via a summed-area table."""
    s = np.pad(x, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    return (s[k:, k:] - s[:-k, k:] - s[k:, :-k] + s[:-k, :-k]) / (k * k)


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    """Mean SSIM of two luma planes (0..255) with a uniform 7x7 window (Wang et al. 2004)."""
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    k = _SSIM_WINDOW
    mu_a, mu_b = _box_mean(a, k), _box_mean(b, k)
    var_a = _box_mean(a * a, k) - mu_a**2
    var_b = _box_mean(b * b, k) - mu_b**2
    cov = _box_mean(a * b, k) - mu_a * mu_b
    num = (2 * mu_a * mu_b + c1) * (2 * cov + c2)
    den = (mu_a**2 + mu_b**2 + c1) * (var_a + var_b + c2)
    return float(np.mean(num / den))


def decode_rgb_frames(tools: FFmpegTools, video: Path, info: MediaProbe, *, timeout_s: float) -> np.ndarray:
    """Every presented frame of ``video`` as (n, h, w, 3) uint8, decoded like the anchors are."""
    assert info.video is not None
    v = info.video
    raw = video.with_name(f".{video.name}.frames.partial")
    try:
        run_tool(
            ffmpeg_args(
                tools, "-y", "-i", str(video), "-map", "0:v:0", "-an", "-sn", "-dn", "-fps_mode", "passthrough",
                "-vf", anchors.rgb24_filter(v.color_space), "-f", "rawvideo", "-pix_fmt", "rgb24", str(raw),
            ),
            cwd=video.parent,
            timeout_s=timeout_s,
        )  # fmt: skip
        data = np.fromfile(raw, dtype=np.uint8) if raw.exists() else np.zeros(0, np.uint8)
    finally:
        raw.unlink(missing_ok=True)
    frame = v.width * v.height * 3
    if data.size == 0 or data.size % frame:
        raise MediaValidationError(f"{video.name}: decoded {data.size} bytes, not whole {v.width}x{v.height} frames")
    return data.reshape(-1, v.height, v.width, 3)


def audio_peak_dbfs(tools: FFmpegTools, video: Path, *, timeout_s: float) -> float:
    raw = video.with_name(f".{video.name}.audio.partial")
    try:
        run_tool(
            ffmpeg_args(tools, "-y", "-i", str(video), "-map", "0:a:0", "-vn", "-f", "s16le", "-acodec", "pcm_s16le",
                        str(raw)),
            cwd=video.parent,
            timeout_s=timeout_s,
        )  # fmt: skip
        samples = np.fromfile(raw, dtype="<i2") if raw.exists() else np.zeros(0, "<i2")
    finally:
        raw.unlink(missing_ok=True)
    peak = int(np.max(np.abs(samples.astype(np.int32)))) if samples.size else 0
    return -math.inf if peak == 0 else 20.0 * math.log10(peak / 32768.0)


def motion_amplitude(luma: list[np.ndarray], block: int) -> float:
    """p90 over frames of mean |L(n) - mean_t L|: L = block-mean luma minus its own frame mean.

    Block averaging removes fine-texture shimmer and subtracting each frame's mean removes a
    global brightness change; what is left is structural motion (a body, a head, a zoom).
    """
    h, w = luma[0].shape
    hb, wb = h // block, w // block
    blocks = np.stack([y[: hb * block, : wb * block].reshape(hb, block, wb, block).mean((1, 3)) for y in luma])
    blocks -= blocks.mean((1, 2), keepdims=True)
    deviation = np.abs(blocks - blocks.mean(0)).mean((1, 2))
    return float(np.percentile(deviation, 90))


def measure_frames(frames: np.ndarray, anchor_rgb: np.ndarray) -> dict[str, float]:
    """Seam and motion metrics of decoded loop ``frames`` against the anchor (video only)."""
    luma = [_luma(f) for f in frames]
    anchor_y = _luma(anchor_rgb)
    steps = np.array([np.mean(np.abs(luma[i + 1] - luma[i])) for i in range(len(luma) - 1)] or [0.0])
    wrap = float(np.mean(np.abs(luma[0] - luma[-1])))
    p90 = float(np.percentile(steps, 90))
    return {
        "frames": len(frames),
        "first_psnr_db": psnr_db(frames[0], anchor_rgb),
        "first_ssim": ssim(luma[0], anchor_y),
        "last_psnr_db": psnr_db(frames[-1], anchor_rgb),
        "last_ssim": ssim(luma[-1], anchor_y),
        "wrap_psnr_db": psnr_db(frames[-1], frames[0]),
        "wrap_mad": wrap,
        "step_mad_mean": float(np.mean(steps)),
        "step_mad_p90": p90,
        "step_mad_max": float(np.max(steps)),
        "seam_step_ratio": wrap / max(p90, _EPS),
        "max_anchor_mad": max(float(np.mean(np.abs(y - anchor_y))) for y in luma),
        "motion_amplitude": motion_amplitude(luma, recipe.IDLE_MOTION_BLOCK),
    }


def source_metrics(start: np.ndarray, end: np.ndarray, anchor_rgb: np.ndarray) -> dict[str, float]:
    """The source sequence's frame 0 and omitted terminal frame vs the anchor (pre-encode)."""
    return {
        "source_start_psnr_db": psnr_db(start, anchor_rgb),
        "source_end_psnr_db": psnr_db(end, anchor_rgb),
        "source_end_mad": float(np.mean(np.abs(_luma(end) - _luma(start)))),
    }


def load_anchor_rgb(anchor_png: Path) -> np.ndarray:
    with Image.open(anchor_png) as image:
        return np.asarray(image.convert("RGB"))


def measure_loop(
    tools: FFmpegTools,
    video: Path,
    anchor_png: Path,
    *,
    info: MediaProbe,
    source: dict[str, float],
    timeout_s: float = DEFAULT_TIMEOUT_S,
) -> LoopMetrics:
    """Decode ``video`` and measure it against the lossless ``anchor_png``."""
    frames = decode_rgb_frames(tools, video, info, timeout_s=timeout_s)
    anchor_rgb = load_anchor_rgb(anchor_png)
    if anchor_rgb.shape != frames.shape[1:]:
        raise MediaValidationError(f"anchor is {anchor_rgb.shape}, loop frames are {frames.shape[1:]}")
    video_metrics = measure_frames(frames, anchor_rgb)
    return LoopMetrics(
        **video_metrics, **source, audio_peak_dbfs=audio_peak_dbfs(tools, video, timeout_s=timeout_s)
    )


# --- encoding ---------------------------------------------------------------------------


def _silence_input(frames: int) -> list[str]:
    layout = "stereo" if recipe.IDLE_AUDIO_CHANNELS == 2 else "mono"
    return [
        "-f", "lavfi", "-t", f"{frames / recipe.FPS:.6f}",
        "-i", f"anullsrc=r={recipe.IDLE_AUDIO_SAMPLE_RATE}:cl={layout}",
    ]  # fmt: skip


def _encode_tail(frames: int, output: Path, video_filter: str) -> list[str]:
    return [
        "-map", "0:v:0", "-map", "1:a:0", "-map_metadata", "-1", "-map_chapters", "-1",
        "-frames:v", str(frames), "-fps_mode", "passthrough", "-vf", video_filter,
        "-c:v", "libx264", "-preset", ENCODE_PRESET, *IDLE_X264_RATE, "-profile:v", "high",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
        "-c:a", "aac", "-b:a", AAC_BITRATE, "-shortest",
        "-movflags", "+faststart", "-f", "mp4", str(output),
    ]  # fmt: skip


def encode_rgb_loop(
    tools: FFmpegTools, frames: Iterable[bytes], count: int, size: tuple[int, int], output: Path, *, timeout_s: float
) -> float:
    """Encode ``count`` raw RGB24 frames once (libx264, BT.709 tv) with a silent AAC track."""
    width, height = size
    raw = output.with_name(f".{output.name}.rgb.partial")
    try:
        with open(raw, "wb") as fh:
            for frame in frames:
                fh.write(frame)
        vf = "scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int,format=yuv420p"
        args = [
            "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(recipe.FPS),
            "-i", str(raw), *_silence_input(count), *_encode_tail(count, output, vf),
        ]  # fmt: skip
        return run_tool(ffmpeg_args(tools, *args), cwd=output.parent, timeout_s=timeout_s).elapsed_ms
    finally:
        raw.unlink(missing_ok=True)


def ltx_loop_frames(source: np.ndarray, dissolve: int) -> np.ndarray:
    """Presented loop frames from a rendered idle: source frames 0..n-2, tail dissolved to frame 0.

    The terminal source frame (the guided return to the anchor) stands for the next cycle's
    frame 0 and is omitted. Frame ``n - 1 - dissolve + j`` (j = 1..dissolve) becomes
    ``(1 - w) * frame + w * frame0`` with ``w = j / (dissolve + 1)``.
    """
    loop = source[:-1].astype(np.float64)
    count = len(loop)
    dissolve = min(dissolve, count - 1)
    for j in range(1, dissolve + 1):
        k = count - 1 - dissolve + j
        w = j / (dissolve + 1)
        loop[k] = (1.0 - w) * loop[k] + w * loop[0]
    return np.clip(np.rint(loop), 0, 255).astype(np.uint8)


def micromotion_frames(anchor: Image.Image, frames: int, amplitude: float) -> Iterator[bytes]:
    """The fallback's source frames 0..frames-1: a cosine zoom ping-pong about the centre.

    ``scale(k) = 1 + amplitude * (1 - cos(2 pi k / frames)) / 2``, so ``scale(k) ==
    scale(frames - k)`` (it reverses exactly) and frame ``frames`` would equal frame 0, which
    is therefore never produced. Frame 0 is the anchor's own pixels; scale >= 1 never exposes
    a border.
    """
    rgb = anchor.convert("RGB")
    cx, cy = rgb.width / 2.0, rgb.height / 2.0
    for k in range(frames):
        scale = 1.0 + amplitude * (1.0 - math.cos(2.0 * math.pi * k / frames)) / 2.0
        if k == 0:
            yield rgb.tobytes()
            continue
        inv = 1.0 / scale
        coeffs = (inv, 0.0, cx * (1.0 - inv), 0.0, inv, cy * (1.0 - inv))
        yield rgb.transform(rgb.size, Image.Transform.AFFINE, coeffs, resample=Image.Resampling.BICUBIC).tobytes()


def encode_micromotion_loop(tools: FFmpegTools, anchor_png: Path, output: Path, *, timeout_s: float) -> float:
    count = recipe.FALLBACK_LOOP_FRAMES
    with Image.open(anchor_png) as image:
        frames = micromotion_frames(image, count, recipe.FALLBACK_ZOOM_AMPLITUDE)
        return encode_rgb_loop(tools, frames, count, image.size, output, timeout_s=timeout_s)


# --- building ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BuiltIdle:
    staging_dir: Path
    idle_path: Path
    anchor: dict[str, Any]  # the bundle's anchor reference (file, sha256, ...)
    manifest_path: Path
    manifest: dict[str, Any]
    source: str  # SOURCE_LTX | SOURCE_FALLBACK
    metrics: LoopMetrics
    diagnostics: list[dict[str, Any]]


@dataclass
class _Attempt:
    source: str
    ok: bool
    problems: list[str]
    metrics: LoopMetrics | None = None
    info: MediaProbe | None = None
    encode_ms: float = 0.0
    validate_ms: float = 0.0
    provenance: dict[str, Any] | None = None

    def diagnostic(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "accepted": self.ok,
            "problems": list(self.problems),
            "metrics": None if self.metrics is None else self.metrics.to_json(),
            "provenance": self.provenance,
        }


def _validate(
    tools: FFmpegTools,
    partial: Path,
    anchor_png: Path,
    frames: int,
    source: dict[str, float],
    attempt: _Attempt,
    timeout_s: float,
    size: tuple[int, int],
) -> None:
    started = time.perf_counter()
    try:
        info = probe(tools, partial, timeout_s=timeout_s)
        validate_browser_mp4(info, MediaSpec(size[0], size[1], recipe.FPS, frames))
        metrics = measure_loop(tools, partial, anchor_png, info=info, source=source, timeout_s=timeout_s)
    except (FFmpegError, MediaValidationError) as exc:
        attempt.problems.append(f"encoded loop is invalid: {exc}")
        return
    finally:
        attempt.validate_ms = (time.perf_counter() - started) * 1000.0
    attempt.info, attempt.metrics = info, metrics
    attempt.problems.extend(loop_problems(metrics, frames))
    attempt.ok = not attempt.problems


def _anchor_seed(sha256: str) -> int:
    return int(sha256[:15], 16)


def _inside(path: Path, directory: Path) -> bool:
    try:
        return path.resolve().is_relative_to(directory.resolve())
    except OSError:
        return False


def _ltx_attempt(
    tools: FFmpegTools,
    renderer: IdleRenderer,
    anchor_png: Path,
    anchor_sha: str,
    job_id: str,
    staging_dir: Path,
    partial: Path,
    timeout_s: float,
    size: tuple[int, int],
) -> _Attempt:
    attempt = _Attempt(SOURCE_LTX, False, [])
    width, height = size
    output_dir = Path(renderer.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    seed = renderer.seed if renderer.seed is not None else _anchor_seed(anchor_sha)
    try:
        request = RenderRequest.idle(
            anchor_path=os.path.realpath(anchor_png),
            job_id=job_id,
            revision=renderer.revision,
            model_bundle_id=renderer.model_bundle_id,
            prompt=renderer.prompt,
            seed=seed,
            output_dir=os.path.realpath(output_dir),
            width=width,
            height=height,
        )
    except ProtocolError as exc:
        attempt.problems.append(f"idle request rejected: {exc}")
        return attempt
    attempt.provenance = {
        "job_id": job_id,
        "mode": request.mode,
        "model_bundle_id": request.model_bundle_id,
        "prompt": request.prompt,
        "prompt_sha256": hashlib.sha256(request.prompt.encode("utf-8")).hexdigest(),
        "seed": seed,
        "revision": request.revision,
        "profile": {"width": request.width, "height": request.height, "fps": request.fps, "frames": request.frames},
        "conditioning": [{**c.to_json(), "sha256": anchor_sha} for c in request.conditioning],
    }
    try:
        done = renderer.render(request)
    except WorkerError as exc:
        attempt.problems.append(f"LTX idle render failed: {type(exc).__name__}: {exc}")
        return attempt
    source = Path(done.media_path)
    attempt.provenance["worker"] = {
        "media_format": done.media_format,
        "worker_pid": done.worker_pid,
        "timings": dict(done.timings),
        "peak_vram_bytes": done.peak_vram_bytes,
        "load_count": done.load_count,
        "cuda_init_count": done.cuda_init_count,
        "source_file": source.name,
    }
    try:
        if (done.job_id, done.mode, done.media_format) != (job_id, "idle", MEDIA_FORMAT_MP4):
            attempt.problems.append(f"worker result {done.job_id}/{done.mode}/{done.media_format} is not this idle MP4")
            return attempt
        try:
            info = probe(tools, source, timeout_s=timeout_s)
        except FFmpegError as exc:
            attempt.problems.append(f"LTX idle media unreadable: {exc}")
            return attempt
        v = info.video
        if v is None or (v.width, v.height, v.frames) != (width, height, recipe.IDLE_FRAMES):
            got = None if v is None else (v.width, v.height, v.frames)
            attempt.problems.append(f"LTX idle source is {got}, expected {width}x{height}x{recipe.IDLE_FRAMES}")
            return attempt
        attempt.provenance["source_media"] = info.to_json()
        attempt.provenance["tail_dissolve_frames"] = recipe.IDLE_TAIL_DISSOLVE_FRAMES
        try:
            rendered = decode_rgb_frames(tools, source, info, timeout_s=timeout_s)
            if len(rendered) != recipe.IDLE_FRAMES:
                attempt.problems.append(f"LTX idle source decodes to {len(rendered)} frames, expected {recipe.IDLE_FRAMES}")
                return attempt
            measured = source_metrics(rendered[0], rendered[-1], load_anchor_rgb(anchor_png))
            loop = ltx_loop_frames(rendered, recipe.IDLE_TAIL_DISSOLVE_FRAMES)
            del rendered
            attempt.encode_ms = encode_rgb_loop(
                tools, (f.tobytes() for f in loop), len(loop), (width, height), partial,
                timeout_s=timeout_s,
            )  # fmt: skip
        except (FFmpegError, MediaValidationError) as exc:
            attempt.problems.append(f"loop construction failed: {exc}")
            return attempt
        _validate(tools, partial, anchor_png, recipe.IDLE_LOOP_FRAMES, measured, attempt, timeout_s, size)
        return attempt
    finally:
        if _inside(source, staging_dir):
            source.unlink(missing_ok=True)
            if _inside(output_dir, staging_dir) and output_dir.resolve() != staging_dir.resolve():
                try:
                    output_dir.rmdir()
                except OSError:
                    pass


def _fallback_attempt(
    tools: FFmpegTools, anchor_png: Path, partial: Path, timeout_s: float, size: tuple[int, int]
) -> _Attempt:
    attempt = _Attempt(
        SOURCE_FALLBACK,
        False,
        [],
        provenance={
            "transform": "cosine zoom ping-pong about the canvas centre (Pillow bicubic), encoded by FFmpeg",
            "zoom_amplitude": recipe.FALLBACK_ZOOM_AMPLITUDE,
            "period_frames": recipe.FALLBACK_LOOP_FRAMES,
            "animates": "the anchor image (geometric transform); this is not character motion",
        },
    )
    try:
        attempt.encode_ms = encode_micromotion_loop(tools, anchor_png, partial, timeout_s=timeout_s)
    except (FFmpegError, OSError) as exc:
        attempt.problems.append(f"fallback encode failed: {exc}")
        return attempt
    # By construction the sequence starts at the exact anchor and its omitted terminal frame is
    # frame 0 again (scale(n) == scale(0) == 1).
    exact = {"source_start_psnr_db": math.inf, "source_end_psnr_db": math.inf, "source_end_mad": 0.0}
    _validate(tools, partial, anchor_png, recipe.FALLBACK_LOOP_FRAMES, exact, attempt, timeout_s, size)
    return attempt


def _build(
    tools: FFmpegTools,
    *,
    staging_dir: Path,
    anchor_ref: dict[str, Any],
    owns_anchor: bool,
    renderer: IdleRenderer | None,
    job_id: str,
    kind: str,
    timeout_s: float,
    size: tuple[int, int],
) -> BuiltIdle:
    started = time.perf_counter()
    anchor_png = staging_dir / anchor_ref["file"]
    idle_path = staging_dir / IDLE_FILE
    manifest_path = staging_dir / part_manifest_name("idle")
    if idle_path.exists() or manifest_path.exists():
        raise BundleError(f"{staging_dir} already holds an idle part; staging is write-once")
    anchors.verify_anchor(anchor_png, anchor_ref["sha256"], *size)  # the anchor is at the scene's size
    partial = staging_dir / (IDLE_FILE + ".partial")
    attempts: list[_Attempt] = []
    try:
        if renderer is not None:
            partial.unlink(missing_ok=True)
            attempts.append(
                _ltx_attempt(tools, renderer, anchor_png, anchor_ref["sha256"], job_id, staging_dir, partial, timeout_s,
                             size)  # fmt: skip
            )
        else:
            attempts.append(_Attempt(SOURCE_LTX, False, ["no GPU idle renderer available"]))
        if not attempts[-1].ok:
            partial.unlink(missing_ok=True)
            attempts.append(_fallback_attempt(tools, anchor_png, partial, timeout_s, size))
        chosen = attempts[-1]
        diagnostics = [a.diagnostic() for a in attempts]
        if not chosen.ok:
            raise IdleBuildError(
                f"{staging_dir.name}: no idle loop validated; keep the labeled still. "
                + " | ".join(f"{a.source}: {'; '.join(a.problems)}" for a in attempts),
                diagnostics,
            )
        assert chosen.metrics is not None and chosen.info is not None
        os.replace(partial, idle_path)
        anchors.verify_anchor(anchor_png, anchor_ref["sha256"], *size)  # still immutable
        files = [stage_file_record(idle_path, "idle_video")]
        if owns_anchor:
            files.append(stage_file_record(anchor_png, "canonical_anchor"))
        loop_frames = chosen.metrics.frames
        body = {
            "job_id": job_id,
            "kind": kind,
            "idle_source": chosen.source,
            "motion": (
                "LTX image-conditioned scene motion (the job's idle prompt)"
                if chosen.source == SOURCE_LTX
                else "deterministic geometric micro-motion of the anchor image; not character motion"
            ),
            "loop": {
                "frames": loop_frames,
                "source_frames": loop_frames + 1,
                "duplicate_terminal_frame_dropped": True,
                "tail_dissolve_frames": recipe.IDLE_TAIL_DISSOLVE_FRAMES if chosen.source == SOURCE_LTX else 0,
                "fps": recipe.FPS,
                "duration_s": loop_frames / recipe.FPS,
                "seam": "last presented frame -> first presented frame (= the anchor)",
            },
            "audio": {
                "kind": "silence",
                "sample_rate": recipe.IDLE_AUDIO_SAMPLE_RATE,
                "channels": recipe.IDLE_AUDIO_CHANNELS,
                "reason": "a short repeating loop must not repeat dialogue or effects",
            },
            "conditioning_anchor": {"file": anchor_ref["file"], "sha256": anchor_ref["sha256"]},
            "media": {"idle": {**chosen.info.to_json(), "faststart": True}},
            "metrics": {
                **chosen.metrics.to_json(),
                "encode_ms": round(chosen.encode_ms, 3),
                "validate_ms": round(chosen.validate_ms, 3),
                "build_ms": round((time.perf_counter() - started) * 1000.0, 3),
                "output_bytes": sum(f.bytes for f in files),
            },
            "thresholds": thresholds_json(),
            "provenance": chosen.provenance,
            "diagnostics": diagnostics,
            "packaging": {"ffmpeg": tools.version_line, "video": "libx264", "audio": "aac"},
        }
        manifest = write_part_manifest(staging_dir, "idle", files=files, anchor=anchor_ref, body=body)
    except BaseException:
        partial.unlink(missing_ok=True)
        if not manifest_path.exists():
            idle_path.unlink(missing_ok=True)
        raise
    return BuiltIdle(staging_dir, idle_path, anchor_ref, manifest_path, manifest, chosen.source, chosen.metrics,
                     diagnostics)  # fmt: skip


def _idle_job_id(staging_dir: Path) -> str:
    return f"{staging_dir.name[: _JOB_ID_MAX - 5]}-idle"


def _scene_size(size: tuple[int, int] | None, renderer: IdleRenderer | None) -> tuple[int, int]:
    """The idle's size: ``size``, else the renderer's, else the default; they must agree and be supported."""
    chosen = size if size is not None else (renderer.width, renderer.height) if renderer is not None else recipe.DEFAULT_SIZE
    if renderer is not None and (renderer.width, renderer.height) != tuple(chosen):
        raise BundleError(f"idle size {chosen} differs from the renderer's {renderer.width}x{renderer.height}")
    return recipe.check_size(*chosen)


def build_initial_idle_from_anchor(
    tools: FFmpegTools,
    anchor_image: anchors.AnchorImage | Path,
    *,
    staging_dir: Path,
    renderer: IdleRenderer | None = None,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    size: tuple[int, int] | None = None,
) -> BuiltIdle:
    """Stage the A0 idle (A0 -> motion -> A0) as an idle-only part that owns ``anchor.png``.

    ``anchor_image`` is the committed opening anchor: the normalized upload (literal anchor)
    or the seeded opening's canonical last frame. If it is not already
    ``staging_dir/anchor.png`` it is copied there byte for byte (same SHA-256). ``size``: the
    scene's size (default: the renderer's, else the recipe default); the anchor must have it.
    """
    staging_dir = Path(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)
    width, height = _scene_size(size, renderer)
    if isinstance(anchor_image, anchors.AnchorImage):
        src, ref = anchor_image.path, anchor_image.to_json()
    else:
        src = Path(anchor_image)
        ref = {"sha256": anchors.sha256_file(src), "width": width, "height": height,
               "bytes": src.stat().st_size, "source": None, "frame_index": None, "format": "png/rgb24"}  # fmt: skip
    anchors.verify_anchor(src, ref["sha256"], width, height)
    target = staging_dir / ANCHOR_FILE
    if src.resolve() != target.resolve():
        if target.exists():
            raise BundleError(f"{target} already exists; anchors are written once")
        shutil.copyfile(src, target)
        if anchors.sha256_file(target) != ref["sha256"]:
            target.unlink(missing_ok=True)
            raise BundleError(f"copying {src} changed its bytes")
    ref = {**ref, "file": ANCHOR_FILE}
    return _build(tools, staging_dir=staging_dir, anchor_ref=ref, owns_anchor=True, renderer=renderer,
                  job_id=_idle_job_id(staging_dir), kind="initial-idle", timeout_s=timeout_s,
                  size=(width, height))  # fmt: skip


def build_idle(
    tools: FFmpegTools,
    action: Any,
    anchor: anchors.AnchorImage | Path,
    *,
    renderer: IdleRenderer | None = None,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    size: tuple[int, int] | None = None,
) -> BuiltIdle:
    """Stage the idle (A1 -> motion -> A1) for a packaged action, next to it.

    ``action`` is the action's staging directory or a
    :class:`~i_am_the_director_now.media.package.PackagedAction`; ``anchor`` must be that
    action's staged anchor (the same file and SHA-256 the action part manifest names).
    """
    staging_dir = Path(getattr(action, "staging_dir", action))
    manifest = read_part_manifest(staging_dir, "action")
    if manifest is None:
        raise BundleError(f"{staging_dir} holds no packaged action part")
    ref = dict(manifest["anchor"])
    anchor_path = Path(anchor.path if isinstance(anchor, anchors.AnchorImage) else anchor)
    if anchor_path.resolve() != (staging_dir / ref["file"]).resolve():
        raise BundleError(f"{anchor_path} is not the action's staged anchor {ref['file']}")
    if anchors.sha256_file(anchor_path) != ref["sha256"]:
        raise BundleError(f"{anchor_path} does not match the action's anchor sha256")
    return _build(tools, staging_dir=staging_dir, anchor_ref=ref, owns_anchor=False, renderer=renderer,
                  job_id=_idle_job_id(staging_dir), kind="action-idle", timeout_s=timeout_s,
                  size=_scene_size(size, renderer))  # fmt: skip
