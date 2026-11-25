"""Package one rendered action into a browser-ready staged part with its canonical next anchor.

Input: the worker's ``complete`` message (one synchronized H.264/AAC MP4 written by
upstream ``media_io.encode_video``), the ``render`` request that produced it (mode, prompt,
image conditioning) and, when a director resolved the prompt, its result (original user
text, system-prompt SHA, director bundle, source attribution).

Output, in ``.local/media/staging/<job_id>/`` (same volume as ``published``):

* ``action.mp4`` - browser H.264 (yuv420p, Baseline/Main/High) + AAC, ``+faststart``.
  When the worker file already satisfies the browser contract (the normal case: upstream
  writes libx264 High yuv420p + AAC) it is only REMUXED - streams copied bit-for-bit, moov
  moved to the front. Only a stream that is not browser-safe is encoded, once (libx264
  ``crf 19``/``veryfast`` like upstream, AAC). Never an intermediate re-encode.
* ``anchor.png`` - the exact last presentation frame of ``action.mp4`` (see anchors.py).
* ``action.part.json`` - sealed part manifest, written last: files with bytes/SHA-256,
  ffprobe metrics, ``encode_ms``/``output_bytes`` and the job's provenance;
  :func:`~i_am_the_director_now.media.bundle.publish_bundle` (S06) publishes it atomically.

:func:`stage_opening_anchor` stages the anchor of an image-only scene: the normalized upload
itself, copied byte for byte, as the anchor part of a bundle with no video.

Validation is ffprobe-based and strict: H.264/AAC codecs, pixel format, exact output
dimensions, exact decoded frame count and frame rate, video duration within one frame of
``frames / fps``, audio present and its duration within :data:`AUDIO_SYNC_TOLERANCE_S` of
the video. A source with the wrong geometry, frame count or no audio is rejected rather
than "repaired": that would hide a renderer defect.
"""

from __future__ import annotations

import dataclasses
import hashlib
import os
import shutil
import time
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Any

from i_am_the_director_now.inference.protocol import MEDIA_FORMAT_MP4, Complete, RenderRequest
from i_am_the_director_now.media import anchors
from i_am_the_director_now.media.bundle import (
    BundleError,
    part_manifest_name,
    stage_file_record,
    write_part_manifest,
)
from i_am_the_director_now.media.ffmpeg import (
    DEFAULT_TIMEOUT_S,
    FFmpegError,
    FFmpegTools,
    MediaProbe,
    ffmpeg_args,
    is_faststart,
    probe,
    run_tool,
)

if TYPE_CHECKING:
    from i_am_the_director_now.steering.director import DirectorResult

ACTION_FILE = "action.mp4"
ANCHOR_FILE = "anchor.png"

BROWSER_H264_PROFILES = frozenset({"Constrained Baseline", "Baseline", "Main", "High"})
MAX_H264_LEVEL = 51  # 5.1
BROWSER_PIX_FMT = "yuv420p"
BROWSER_AAC_PROFILES = frozenset({"LC", "HE-AAC", "HE-AACv2"})
# Same bound the S03 real-GPU smoke asserts for upstream's encode_video output.
AUDIO_SYNC_TOLERANCE_S = 0.15
MAX_AUDIO_CHANNELS = 2
# Encode settings for the (exceptional) non-browser input: upstream encode_video's SDR values.
ENCODE_CRF = 19
ENCODE_PRESET = "veryfast"
AAC_BITRATE = "192k"


class MediaValidationError(ValueError):
    """A worker file or packaged output violates the browser media contract."""


@dataclass(frozen=True)
class MediaSpec:
    width: int
    height: int
    fps: int
    frames: int

    @property
    def duration_s(self) -> float:
        return self.frames / self.fps

    @classmethod
    def of(cls, request: RenderRequest) -> MediaSpec:
        """The produced media: a motion prefix's frames are not part of it (``output_frames``)."""
        return cls(request.width, request.height, request.fps, request.output_frames)


@dataclass(frozen=True)
class SourceAssessment:
    copy_video: bool
    copy_audio: bool
    reasons: tuple[str, ...]  # why a stream must be encoded (empty for a pure remux)


def check_timing(info: MediaProbe, spec: MediaSpec) -> list[str]:
    """Hard requirements no re-encode may paper over: geometry, frames, rate, A/V sync."""
    problems: list[str] = []
    v, a = info.video, info.audio
    if v is None:
        return ["no video stream"]
    if (v.width, v.height) != (spec.width, spec.height):
        problems.append(f"video is {v.width}x{v.height}, expected {spec.width}x{spec.height}")
    if v.frames != spec.frames:
        problems.append(f"video decodes to {v.frames} frames, expected {spec.frames}")
    if v.frame_rate != Fraction(spec.fps):
        problems.append(f"video frame rate is {v.frame_rate}, expected {spec.fps}")
    if abs(v.duration_s - spec.duration_s) > 1.0 / spec.fps:
        problems.append(f"video lasts {v.duration_s:.4f} s, expected {spec.duration_s:.4f} s (+-1 frame)")
    if a is None:
        problems.append("no audio stream; an action must carry synchronized audio")
    else:
        if a.duration_s <= 0 or abs(a.duration_s - v.duration_s) > AUDIO_SYNC_TOLERANCE_S:
            problems.append(
                f"audio lasts {a.duration_s:.4f} s vs video {v.duration_s:.4f} s (tolerance {AUDIO_SYNC_TOLERANCE_S} s)"
            )
        if not 1 <= a.channels <= MAX_AUDIO_CHANNELS or a.sample_rate <= 0:
            problems.append(f"audio has {a.channels} channels at {a.sample_rate} Hz")
    return problems


def video_browser_problems(info: MediaProbe) -> list[str]:
    v = info.video
    if v is None:
        return ["no video stream"]
    problems = []
    if v.codec != "h264":
        problems.append(f"video codec {v.codec} is not h264")
    if v.profile not in BROWSER_H264_PROFILES:
        problems.append(f"H.264 profile {v.profile!r} is not browser-safe")
    if not 0 < v.level <= MAX_H264_LEVEL:
        problems.append(f"H.264 level {v.level} exceeds {MAX_H264_LEVEL}")
    if v.pix_fmt != BROWSER_PIX_FMT:
        problems.append(f"pixel format {v.pix_fmt} is not {BROWSER_PIX_FMT}")
    if v.sample_aspect_ratio not in ("1:1", "0:1", "N/A", ""):
        problems.append(f"sample aspect ratio {v.sample_aspect_ratio} is not square")
    return problems


def audio_browser_problems(info: MediaProbe) -> list[str]:
    a = info.audio
    if a is None:
        return ["no audio stream"]
    problems = []
    if a.codec != "aac":
        problems.append(f"audio codec {a.codec} is not aac")
    elif a.profile not in BROWSER_AAC_PROFILES:
        problems.append(f"AAC profile {a.profile!r} is not browser-safe")
    return problems


def assess_source(info: MediaProbe, spec: MediaSpec) -> SourceAssessment:
    """Reject sources that violate hard requirements; decide copy vs encode per stream."""
    problems = check_timing(info, spec)
    if problems:
        raise MediaValidationError(f"{info.path.name}: " + "; ".join(problems))
    video, audio = video_browser_problems(info), audio_browser_problems(info)
    return SourceAssessment(not video, not audio, tuple(video + audio))


def validate_browser_mp4(info: MediaProbe, spec: MediaSpec) -> None:
    """The packaged-output contract: browser codecs, exact timing, one A and one V stream, faststart."""
    problems = check_timing(info, spec) + video_browser_problems(info) + audio_browser_problems(info)
    if "mp4" not in info.format_name.split(","):
        problems.append(f"container {info.format_name} is not MP4")
    if (info.video_streams, info.audio_streams, info.other_streams) != (1, 1, 0):
        problems.append(
            f"expected exactly one video and one audio stream, found "
            f"{info.video_streams}/{info.audio_streams}/{info.other_streams} (video/audio/other)"
        )
    if not is_faststart(info.path):
        problems.append("moov does not precede mdat (+faststart missing)")
    if problems:
        raise MediaValidationError(f"{info.path.name}: " + "; ".join(problems))


def _package_args(tools: FFmpegTools, source: Path, output: Path, plan: SourceAssessment) -> list[str]:
    args = ["-y", "-i", str(source), "-map", "0:v:0", "-map", "0:a:0", "-map_metadata", "-1", "-map_chapters", "-1"]
    if plan.copy_video:
        args += ["-c:v", "copy"]
    else:
        args += [
            "-c:v", "libx264", "-preset", ENCODE_PRESET, "-crf", str(ENCODE_CRF), "-profile:v", "high",
            "-vf", "scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int,format=yuv420p",
            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
            "-fps_mode", "passthrough",
        ]  # fmt: skip
    args += ["-c:a", "copy"] if plan.copy_audio else ["-c:a", "aac", "-b:a", AAC_BITRATE]
    args += ["-movflags", "+faststart", "-f", "mp4", str(output)]
    return ffmpeg_args(tools, *args)


# --- provenance ----------------------------------------------------------------------------


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def action_provenance(request: RenderRequest, result: Complete, direction: DirectorResult | None,
                      models: dict[str, Any] | None = None) -> dict[str, Any]:  # fmt: skip
    """What produced this action: request, worker, conditioning images and the director; ``models`` (post-S13 U5):
    the model picks and every fallback note of the bundle it rendered on."""
    conditioning = []
    for item in request.conditioning:
        entry: dict[str, Any] = item.to_json()
        try:
            entry["sha256"] = anchors.sha256_file(Path(item.path))
        except OSError:
            entry["sha256"] = None  # recorded as missing; the path is still the provenance
        conditioning.append(entry)
    director: dict[str, Any] | None = None
    if direction is not None:
        director = {
            "mode": direction.mode,
            "original_text": direction.original_text,  # verbatim user words
            "resolved_prompt": direction.prompt,
            "resolved_prompt_sha256": _sha256_text(direction.prompt),
            "enhanced": direction.enhanced,
            "diagnostic": direction.diagnostic,
            "failure_reason": direction.failure_reason,
            "system_prompt_sha256": direction.source.system_prompt_sha256,
            "director_bundle_id": direction.source.director_bundle_id,
            "source": dataclasses.asdict(direction.source),
            "render_prompt_matches": direction.prompt == request.prompt,
        }
    extra = {} if models is None else {"models": models}
    return {
        **extra,
        "job_id": request.job_id,
        "revision": request.revision,
        "mode": request.mode,
        "model_bundle_id": request.model_bundle_id,
        "prompt": request.prompt,
        "prompt_sha256": _sha256_text(request.prompt),
        "seed": request.seed,
        "profile": {"width": request.width, "height": request.height, "fps": request.fps, "frames": request.frames},
        "conditioning": conditioning,
        # Post-S13 D5: the played frames that preceded the seam (None: the frame-0 image alone).
        "prefix": _prefix_provenance(request),
        "output_frames": request.output_frames,
        "director": director,
        "worker": {
            "media_format": result.media_format,
            "worker_pid": result.worker_pid,
            "timings": dict(result.timings),
            "peak_vram_bytes": result.peak_vram_bytes,
            "stage1": [result.stage1_width, result.stage1_height],
            "load_count": result.load_count,
            "cuda_init_count": result.cuda_init_count,
        },
    }


def _prefix_provenance(request: RenderRequest) -> dict[str, Any] | None:
    if request.prefix is None:
        return None
    # The prefix frames and the anchor after them are all dropped from the produced media.
    entry: dict[str, Any] = {**request.prefix.to_json(), "dropped_frames": request.frames - request.output_frames}
    try:
        entry["sha256"] = anchors.sha256_file(Path(request.prefix.path))
    except OSError:
        entry["sha256"] = None
    return entry


def _check_result_matches(request: RenderRequest, result: Complete) -> None:
    pairs = {
        "job_id": (request.job_id, result.job_id),
        "revision": (request.revision, result.revision),
        "mode": (request.mode, result.mode),
        "model_bundle_id": (request.model_bundle_id, result.model_bundle_id),
        "geometry": ((request.width, request.height, request.fps, request.output_frames),
                     (result.width, result.height, result.fps, result.frames)),
    }  # fmt: skip
    mismatched = [k for k, (want, got) in pairs.items() if want != got]
    if mismatched:
        raise MediaValidationError(f"worker result does not belong to this request: {mismatched}")
    if result.media_format != MEDIA_FORMAT_MP4:
        raise MediaValidationError(f"worker media format {result.media_format!r} is not {MEDIA_FORMAT_MP4!r}")
    if not result.has_audio:
        raise MediaValidationError("worker reported no audio; an action must carry synchronized audio")


# --- packaging -----------------------------------------------------------------------------


def stage_opening_anchor(staging_root: Path, job_id: str, anchor_path: Path, *, width: int, height: int) -> anchors.AnchorImage:
    """Stage the opening of an image-only scene: the normalized upload as ``anchor.png``, alone."""
    staging_dir = Path(staging_root) / job_id
    staging_dir.mkdir(parents=True, exist_ok=True)
    target = staging_dir / ANCHOR_FILE
    if target.exists() or (staging_dir / part_manifest_name("anchor")).exists():
        raise BundleError(f"{staging_dir} already holds an opening anchor; staging is write-once")
    sha256 = anchors.sha256_file(anchor_path)
    anchors.verify_anchor(anchor_path, sha256, width, height)
    shutil.copyfile(anchor_path, target)
    if anchors.sha256_file(target) != sha256:
        target.unlink(missing_ok=True)
        raise BundleError(f"copying {anchor_path} changed its bytes")
    image = anchors.AnchorImage(target, sha256, width, height, target.stat().st_size, "upload", None, 0.0)
    write_part_manifest(
        staging_dir,
        "anchor",
        files=(stage_file_record(target, "next_anchor"),),
        anchor={**image.to_json(), "file": ANCHOR_FILE},
        body={"job_id": job_id},
    )
    return image


@dataclass(frozen=True)
class PackagedAction:
    staging_dir: Path
    action_path: Path
    anchor: anchors.AnchorImage
    manifest_path: Path
    manifest: dict[str, Any]
    remuxed: bool  # True: streams copied, nothing re-encoded


def package_action(
    tools: FFmpegTools,
    *,
    staging_root: Path,
    request: RenderRequest,
    result: Complete,
    direction: DirectorResult | None = None,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    models: dict[str, Any] | None = None,
) -> PackagedAction:
    """Stage ``action.mp4`` + ``anchor.png`` + ``action.part.json`` for ``request.job_id``.

    On any failure the files this call created are removed and the worker's source file is
    left in place for diagnosis; the part manifest exists only after full success. When
    the source lies inside the job's staging directory it is removed after success (it is
    not part of the bundle and must not be published).
    """
    started = time.perf_counter()
    _check_result_matches(request, result)
    spec = MediaSpec.of(request)
    source = Path(result.media_path)
    staging_root = Path(staging_root)
    staging_dir = staging_root / request.job_id
    staging_dir.mkdir(parents=True, exist_ok=True)
    action_path, anchor_path = staging_dir / ACTION_FILE, staging_dir / ANCHOR_FILE
    manifest_path = staging_dir / part_manifest_name("action")
    if manifest_path.exists() or action_path.exists() or anchor_path.exists():
        raise BundleError(f"{staging_dir} already holds a packaged action; staging is write-once")
    if not source.is_file():
        raise MediaValidationError(f"worker media {source} does not exist")
    if source.resolve() in (action_path.resolve(), anchor_path.resolve()):
        raise MediaValidationError(f"worker media {source} collides with a packaged file name")

    partial = staging_dir / (ACTION_FILE + ".partial")
    created: list[Path] = []
    try:
        try:
            source_info = probe(tools, source, timeout_s=timeout_s)
        except FFmpegError as exc:
            raise MediaValidationError(f"{source.name} is not readable media: {exc}") from None
        plan = assess_source(source_info, spec)

        partial.unlink(missing_ok=True)
        created.append(partial)
        encode = run_tool(_package_args(tools, source, partial, plan), cwd=staging_dir, timeout_s=timeout_s)
        output_info = probe(tools, partial, timeout_s=timeout_s)
        validate_browser_mp4(output_info, spec)
        os.replace(partial, action_path)
        created.append(action_path)

        assert output_info.video is not None
        created.append(anchor_path)
        anchor = anchors.extract_last_frame(
            tools,
            action_path,
            anchor_path,
            frames=output_info.video.frames,
            width=output_info.video.width,
            height=output_info.video.height,
            color_space=output_info.video.color_space,
            timeout_s=timeout_s,
        )
        action_record = stage_file_record(action_path, "action_video")
        anchor_record = stage_file_record(anchor_path, "next_anchor")
        if anchor_record.sha256 != anchor.sha256:
            raise BundleError("anchor changed between extraction and staging")
        output_json = output_info.to_json()
        output_json["faststart"] = True
        body = {
            "job_id": request.job_id,
            "media": {"action": output_json, "source": source_info.to_json()},
            "packaging": {
                "video": "copy" if plan.copy_video else "libx264",
                "audio": "copy" if plan.copy_audio else "aac",
                "remuxed": plan.copy_video and plan.copy_audio,
                "encode_reasons": list(plan.reasons),
                "ffmpeg": tools.version_line,
            },
            "metrics": {
                "probe_ms": round(source_info.probe_ms + output_info.probe_ms, 3),
                "encode_ms": round(encode.elapsed_ms, 3),  # the one remux/encode
                "anchor_ms": round(anchor.extract_ms, 3),
                "package_ms": round((time.perf_counter() - started) * 1000.0, 3),
                "output_bytes": action_record.bytes + anchor_record.bytes,
            },
            "provenance": action_provenance(request, result, direction, models),
        }
        manifest = write_part_manifest(
            staging_dir,
            "action",
            files=(action_record, anchor_record),
            anchor={**anchor.to_json(), "file": ANCHOR_FILE},
            body=body,
        )
    except BaseException:
        for path in created:
            path.unlink(missing_ok=True)
        raise
    if _is_inside(source, staging_dir):
        source.unlink(missing_ok=True)
    remuxed = plan.copy_video and plan.copy_audio
    return PackagedAction(staging_dir, action_path, anchor, manifest_path, manifest, remuxed)


def _is_inside(path: Path, directory: Path) -> bool:
    try:
        return path.resolve().is_relative_to(directory.resolve())
    except OSError:
        return False
