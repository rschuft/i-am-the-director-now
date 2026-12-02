"""Scene export: one MP4 joined from a scene's segments, exactly as the player joins them.

The player (``web/src/playback/stream.ts``) appends each segment's fragmented MP4 behind the previous one on
one Media Source Extensions timeline: segment ``k`` starts at ``sum(frames_j / fps for j < k)``, every one of
its published frames is shown (the motion prefix was already dropped when it was packaged, so consecutive
segments do not overlap) and its append window ``[start, start + frames / fps)`` cuts its audio to the
length of its video. The export reproduces that timeline, frame for frame:

* **video** - every frame of every segment, in order, at the scene's frame rate. When every clip has the
  same H.264 stream parameters (codec, profile, level, size, pixel format, rate, time base and the
  SPS/PPS extradata) the video is **stream-copied** through FFmpeg's concat demuxer, each clip placed at
  exactly ``frames / fps`` after the one before it (the ``duration`` directive); otherwise it is the
  smallest correct re-encode (each clip's first ``frames`` frames, scaled to the first clip's size, the
  packaging encoder settings).
* **audio** - each clip's audio cut (or padded with silence) to exactly ``frames / fps`` seconds, like the
  append window, then joined and encoded once as AAC. A stream copy cannot do this: every AAC clip starts
  with its own encoder priming, which only an edit list at the very start of a file can hide.
* **checked** - the output's video packets must equal the expected frames (the sum of the segments' frame
  counts, the same numbers the player's timeline uses) or the export fails; nothing partial is offered.

The file is temporary: it is written under the media root's ``exports/`` directory (outside the reclaimer's
managed areas), removed after its download, when a new export replaces it, at shutdown, and in any case at
the next start (:class:`ExportJobs` clears the directory). It is capped below 2 GiB (:data:`MAX_EXPORT_BYTES`).
While an export reads them, its clips are held by playback leases (``export-<id>-<n>`` holders), so the
reclaimer never retires a segment that is being joined; the published files are only ever read. Deleting
a scene (or a segment of it) removes its export file (:meth:`ExportJobs.discard_epochs`, state ``deleted``); one still
running is removed when it ends, and its leases keep its clips until then.
"""

from __future__ import annotations

import json
import logging
import os
import secrets
import shutil
import threading
import time
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from i_am_the_director_now import page_errors
from i_am_the_director_now.domain.user_error import UserError
from i_am_the_director_now.media.ffmpeg import FFmpegError, FFmpegTools, ffmpeg_args, run_tool
from i_am_the_director_now.media.package import AAC_BITRATE, ENCODE_CRF, ENCODE_PRESET

_log = logging.getLogger("i_am_the_director_now.export")

EXPORT_FAILED = ("the segments could not be joined into one video; try again, and restart the app if it fails again")
EXPORT_DIR = "exports"
MAX_EXPORT_BYTES = 2 * 1024**3 - 1  # strictly under 2 GiB
DEFAULT_SAMPLE_RATE = 48000
LEASE_TTL_S = 300.0  # media.leases.MAX_TTL_S: renewed well before it runs out
LEASE_RENEW_S = 60.0
LEASES_PER_HOLDER = 32  # media.leases.MAX_MEDIA_PER_HOLDER
ACTION_FILE = "action.mp4"
_COPY_TIMEOUT_S = 60.0
_COPY_TIMEOUT_PER_CLIP_S = 2.0
_ENCODE_TIMEOUT_PER_SECOND_S = 3.0
_PROBE_TIMEOUT_S = 60.0


class ExportError(UserError, RuntimeError):
    """The scene could not be exported (the message is plain text for the page)."""


class ExportBusy(ExportError):
    """Another export is still running."""


@dataclass(frozen=True)
class ExportClip:
    """One segment to join: its published action file and its frame count (the player's numbers)."""

    bundle_id: str
    revision: int | None
    path: Path
    frames: int
    fps: int
    bytes: int = 0

    @property
    def duration_s(self) -> float:
        return self.frames / self.fps


@dataclass(frozen=True)
class MissingClip:
    """A published segment of the scene whose video is gone from the media folder: it cannot be in the export."""

    bundle_id: str
    revision: int | None
    reason: str = "its video file is missing"

    def to_json(self) -> dict[str, Any]:
        return {"bundle_id": self.bundle_id, "revision": self.revision, "reason": self.reason}


@dataclass(frozen=True)
class ClipStreams:
    """What ffprobe reports about one clip (packets are counted, nothing is decoded)."""

    video_key: tuple[str, ...]  # every parameter a stream copy must keep identical across clips
    video_id: str  # the container's id of the video stream (the concat script selects it alone)
    video_packets: int
    width: int
    height: int
    has_audio: bool
    sample_rate: int
    audio_duration_s: float
    video_duration_s: float


@dataclass(frozen=True)
class JoinResult:
    frames: int
    bytes: int
    video: str  # "copy" | "encode"
    audio: str  # always "aac" (each clip cut to its video length)
    audio_duration_s: float
    elapsed_ms: float


# --- ffprobe --------------------------------------------------------------------------------

_VIDEO_KEYS = ("codec_name", "profile", "level", "width", "height", "pix_fmt", "r_frame_rate", "time_base",
               "sample_aspect_ratio", "color_space", "color_range", "extradata_hash", "id")  # fmt: skip


def probe_streams(tools: FFmpegTools, media: Path, work_dir: Path, *, timeout_s: float = _PROBE_TIMEOUT_S) -> ClipStreams:
    """Count ``media``'s packets and read its stream parameters (with the SHA-256 of the extradata)."""
    work_dir = Path(os.path.abspath(work_dir))
    report = work_dir / f"probe-{secrets.token_hex(6)}.json"
    try:
        run_tool(
            [
                str(tools.ffprobe), "-hide_banner", "-v", "error", "-count_packets", "-show_data_hash", "sha256",
                "-show_streams", "-of", "json", "-o", str(report), str(media),
            ],
            cwd=Path(work_dir),
            timeout_s=timeout_s,
        )  # fmt: skip
        try:
            data = json.loads(report.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise FFmpegError(f"ffprobe produced no readable report for {Path(media).name}: {exc}") from None
    finally:
        report.unlink(missing_ok=True)
    streams = data.get("streams") or []
    videos = [s for s in streams if s.get("codec_type") == "video"]
    audios = [s for s in streams if s.get("codec_type") == "audio"]
    if not videos:
        raise FFmpegError(f"{Path(media).name} has no video stream")
    v = videos[0]
    a = audios[0] if audios else {}

    def num(value: Any, kind: type, default: Any) -> Any:
        try:
            return kind(value)
        except (TypeError, ValueError):
            return default

    return ClipStreams(
        video_key=tuple(str(v.get(k, "")) for k in _VIDEO_KEYS),
        video_id=str(v.get("id", "")),
        video_packets=num(v.get("nb_read_packets"), int, 0),
        width=num(v.get("width"), int, 0),
        height=num(v.get("height"), int, 0),
        has_audio=bool(audios),
        sample_rate=num(a.get("sample_rate"), int, 0),
        audio_duration_s=num(a.get("duration"), float, 0.0),
        video_duration_s=num(v.get("duration"), float, 0.0),
    )


# --- the FFmpeg command -------------------------------------------------------------------------


def copy_compatible(streams: Sequence[ClipStreams]) -> bool:
    """True when the video can be stream-copied: every clip's H.264 parameters and extradata are identical."""
    return bool(streams) and all(s.video_key == streams[0].video_key and s.video_key[0] == "h264" for s in streams)


def _ffconcat_path(path: Path) -> str:
    return "'" + Path(path).as_posix().replace("'", "'\\''") + "'"


def concat_list(clips: Sequence[ExportClip], video_id: str) -> str:
    """The concat demuxer script: only the video stream (``video_id``), each clip placed exactly ``frames / fps``
    after the previous one.

    Only the video is declared: with each clip's audio in it too, the virtual file would start at the audio's
    negative priming time and FFmpeg would shift the copied video that much later than the joined audio.
    """
    lines = ["ffconcat version 1.0", "stream", f"exact_stream_id {video_id}"]
    for clip in clips:
        lines += [f"file {_ffconcat_path(clip.path)}", f"duration {clip.frames / clip.fps:.6f}"]
    return "\n".join(lines) + "\n"


def _samples(clip: ExportClip, sample_rate: int) -> int:
    """Audio samples of a clip's ``frames / fps`` seconds (what its append window lets through)."""
    return round(clip.frames * sample_rate / clip.fps)


def join_args(
    tools: FFmpegTools,
    clips: Sequence[ExportClip],
    streams: Sequence[ClipStreams],
    list_file: Path,
    output: Path,
    *,
    copy_video: bool,
    cap_bytes: int = MAX_EXPORT_BYTES,
) -> list[str]:
    """The one FFmpeg run that joins ``clips`` into ``output`` (see the module docstring)."""
    if not clips or len(clips) != len(streams):
        raise ValueError("one probe per clip is required")
    fps = clips[0].fps
    rate = next((s.sample_rate for s in streams if s.has_audio and s.sample_rate > 0), DEFAULT_SAMPLE_RATE)
    width, height = streams[0].width, streams[0].height
    args = ["-y"]
    first_clip_input = 0
    if copy_video:
        args += ["-f", "concat", "-safe", "0", "-i", str(list_file)]
        first_clip_input = 1
    for clip in clips:
        args += ["-i", str(clip.path)]
    parts: list[str] = []
    labels: list[str] = []
    for k, (clip, info) in enumerate(zip(clips, streams)):
        n = first_clip_input + k
        samples = _samples(clip, rate)
        if info.has_audio:
            audio = (f"[{n}:a:0]aformat=sample_fmts=fltp:sample_rates={rate}:channel_layouts=stereo,"
                     f"atrim=end_sample={samples},asetpts=N/SR/TB,apad=whole_len={samples}[a{k}]")  # fmt: skip
        else:
            audio = f"anullsrc=r={rate}:cl=stereo,atrim=end_sample={samples}[a{k}]"
        parts.append(audio)
        if copy_video:
            labels.append(f"[a{k}]")
        else:
            parts.append(
                f"[{n}:v:0]trim=end_frame={clip.frames},setpts=N/({fps}*TB),"
                f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
                f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,setsar=1,format=yuv420p[v{k}]"
            )
            labels.append(f"[v{k}][a{k}]")
    if copy_video:
        parts.append("".join(labels) + f"concat=n={len(clips)}:v=0:a=1[aout]")
        args += ["-filter_complex", ";".join(parts), "-map", "0:v:0", "-map", "[aout]", "-c:v", "copy"]
    else:
        parts.append("".join(labels) + f"concat=n={len(clips)}:v=1:a=1[vout][aout]")
        args += [
            "-filter_complex", ";".join(parts), "-map", "[vout]", "-map", "[aout]",
            "-c:v", "libx264", "-preset", ENCODE_PRESET, "-crf", str(ENCODE_CRF), "-profile:v", "high",
            "-pix_fmt", "yuv420p", "-r", str(fps), "-fps_mode", "cfr",
        ]  # fmt: skip
    args += [
        "-c:a", "aac", "-b:a", AAC_BITRATE, "-map_metadata", "-1", "-map_chapters", "-1",
        "-fs", str(int(cap_bytes)), "-movflags", "+faststart", "-f", "mp4", str(output),
    ]  # fmt: skip
    return ffmpeg_args(tools, *args)


def join_clips(
    tools: FFmpegTools,
    clips: Sequence[ExportClip],
    output: Path,
    *,
    cap_bytes: int = MAX_EXPORT_BYTES,
    force_encode: bool = False,
) -> JoinResult:
    """Join ``clips`` into ``output`` and verify it frame for frame; raise :class:`ExportError` otherwise."""
    if not clips:
        raise ExportError("there is nothing to export")
    if len({clip.fps for clip in clips}) != 1:
        raise ExportError("the segments do not share one frame rate")
    started = time.perf_counter()
    output = Path(os.path.abspath(output))
    work = output.parent
    expected = sum(clip.frames for clip in clips)
    streams = [probe_streams(tools, clip.path, work) for clip in clips]
    for place, (clip, info) in enumerate(zip(clips, streams), start=1):
        if info.video_packets != clip.frames:
            said = f"segment {place} holds {info.video_packets} frames, not the {clip.frames} the scene recorded"
            raise ExportError(said, f"{said} (bundle {clip.bundle_id})")  # the page's words name no bundle id
    copy_video = copy_compatible(streams) and not force_encode
    if copy_video and sum(clip.bytes for clip in clips) > cap_bytes:
        raise ExportError(too_large_text(sum(clip.bytes for clip in clips), cap_bytes))
    list_file = work / f"{output.stem}.ffconcat"
    partial = output.with_name(f"{output.stem}.part.mp4")
    try:
        list_file.write_text(concat_list(clips, streams[0].video_id), encoding="utf-8")
        seconds = expected / clips[0].fps
        timeout = (_COPY_TIMEOUT_S + _COPY_TIMEOUT_PER_CLIP_S * len(clips) if copy_video
                   else _COPY_TIMEOUT_S + _ENCODE_TIMEOUT_PER_SECOND_S * seconds)  # fmt: skip
        run_tool(join_args(tools, clips, streams, list_file, partial, copy_video=copy_video, cap_bytes=cap_bytes),
                 cwd=work, timeout_s=timeout)  # fmt: skip
        size = partial.stat().st_size
        if size >= cap_bytes:
            raise ExportError(too_large_text(size, cap_bytes))
        result = probe_streams(tools, partial, work)
        if result.video_packets != expected:
            raise ExportError(f"the joined file holds {result.video_packets} frames, expected {expected}")
        os.replace(partial, output)
    finally:
        list_file.unlink(missing_ok=True)
        partial.unlink(missing_ok=True)
    return JoinResult(expected, size, "copy" if copy_video else "encode", "aac", result.audio_duration_s,
                      (time.perf_counter() - started) * 1000.0)  # fmt: skip


def too_large_text(size: int, cap_bytes: int) -> str:
    return (f"This scene is too long to export as one file: about {size / 1024**3:.1f} GiB "
            f"(the limit is {(cap_bytes + 1) / 1024**3:.0f} GiB).")  # fmt: skip


# --- jobs -------------------------------------------------------------------------------------

Join = Callable[[Sequence[ExportClip], Path], JoinResult]
Hold = Callable[[str, Sequence[str]], None]
Release = Callable[[str], None]


@dataclass
class ExportJob:
    id: str
    epoch: int
    clips: tuple[ExportClip, ...]
    missing: tuple[MissingClip, ...]
    path: Path
    state: str = "running"  # running | done | failed | downloaded | discarded | deleted
    result: JoinResult | None = None
    error: str | None = None
    holders: tuple[str, ...] = ()
    done: threading.Event = field(default_factory=threading.Event)
    deleted: bool = False  # its scene was deleted while it ran: removed when it ends

    @property
    def expected_frames(self) -> int:
        return sum(clip.frames for clip in self.clips)

    @property
    def fps(self) -> int:
        return self.clips[0].fps if self.clips else 0

    def view(self) -> dict[str, Any]:
        r = self.result
        fps = self.fps
        return {
            "id": self.id,
            "epoch": self.epoch,
            "state": self.state,
            "segments": len(self.clips),
            "segment_revisions": [clip.revision for clip in self.clips],
            "missing": [m.to_json() for m in sorted(self.missing, key=lambda m: m.revision or 0)],
            "expected_frames": self.expected_frames,  # the player's timeline: the sum of the segments' frames
            "frames": None if r is None else r.frames,  # what the joined file holds (verified equal)
            "fps": fps,
            "duration_s": None if not fps else self.expected_frames / fps,
            "bytes": None if r is None else r.bytes,
            "video": None if r is None else r.video,
            "audio": None if r is None else r.audio,
            "error": self.error,
            "file_name": f"scene-{self.epoch}.mp4",
            "url": f"/api/exports/{self.id}/file" if self.state == "done" else None,
        }


class ExportJobs:
    """At most one export at a time; its file lives until it is downloaded or replaced (see the module docstring)."""

    def __init__(self, root: Path, join: Join, hold: Hold, release: Release) -> None:
        self.root = Path(root)
        shutil.rmtree(self.root, ignore_errors=True)  # what an earlier launch left (never downloaded)
        self.root.mkdir(parents=True, exist_ok=True)
        self._join, self._hold, self._release = join, hold, release
        self._lock = threading.Lock()
        self._jobs: dict[str, ExportJob] = {}
        self._closed = False
        self.on_start: Callable[[ExportJob], None] | None = None  # test seam: runs on the job's thread first

    def start(self, epoch: int, clips: Sequence[ExportClip], missing: Sequence[MissingClip]) -> ExportJob:
        """Lease ``clips`` and join them on a background thread; ``missing`` is reported with the result."""
        if not clips:
            raise ExportError("Nothing to export: none of this scene's segments has its video any more."
                              if missing else "Nothing to export: this scene has no segments yet.")  # fmt: skip
        with self._lock:
            if self._closed:
                raise ExportError("the app is stopping")
            if any(job.state == "running" for job in self._jobs.values()):
                raise ExportBusy("An export is already running; wait for it to finish.")
            for old in [job for job in self._jobs.values() if job.state == "done"]:
                self._discard(old, "discarded")  # one temporary file at a time: a new export replaces it
            job_id = secrets.token_hex(16)
            holders = tuple(f"export-{job_id[:12]}-{n}" for n in range(0, len(clips), LEASES_PER_HOLDER))
            job = ExportJob(job_id, epoch, tuple(clips), tuple(missing), self.root / f"{job_id}.mp4", holders=holders)
            self._jobs = {k: v for k, v in self._jobs.items() if v.state in ("running", "done")}
            self._jobs[job_id] = job
        try:
            for n, holder in enumerate(holders):
                chunk = clips[n * LEASES_PER_HOLDER : (n + 1) * LEASES_PER_HOLDER]
                self._hold(holder, [f"{clip.bundle_id}/{ACTION_FILE}" for clip in chunk])
        except Exception as exc:  # noqa: BLE001 - a refused lease is a plain failure, never a partial export
            page_errors.log_failure(_log, "the segments could not be held for the export", exc)
            self._finish(job, None, page_errors.page_text(exc, EXPORT_FAILED))
            return job
        threading.Thread(target=self._run, args=(job,), name=f"export-{job_id[:8]}", daemon=True).start()
        return job

    def get(self, job_id: str) -> ExportJob | None:
        with self._lock:
            return self._jobs.get(job_id)

    @property
    def running(self) -> bool:
        """An export is being made now (its clips are leased until it ends)."""
        with self._lock:
            return any(job.state == "running" for job in self._jobs.values())

    def download_path(self, job_id: str) -> Path | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.path if job is not None and job.state == "done" and job.path.is_file() else None

    def downloaded(self, job_id: str) -> None:
        """The file was sent completely: it is removed (a temporary file, not a library)."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is not None and job.state == "done":
                self._discard(job, "downloaded")

    def epoch_files(self, epochs: Collection[int] | None) -> tuple[int, int]:
        """(files, bytes) of the finished export files of these scenes (``None``: every scene)."""
        with self._lock:
            jobs = [j for j in self._jobs.values() if j.state == "done" and (epochs is None or j.epoch in epochs)]
        sizes = []
        for job in jobs:
            try:
                sizes.append(job.path.stat().st_size)
            except OSError:
                continue
        return len(sizes), sum(sizes)

    def discard_epochs(self, epochs: Collection[int] | None) -> tuple[int, int]:
        """The scenes ``epochs`` (``None``: every scene) were deleted or changed: remove their export files
        (state ``deleted``); a running export is removed when it ends. Returns the (files, bytes) removed now."""
        files = size = 0
        with self._lock:
            for job in self._jobs.values():
                if epochs is not None and job.epoch not in epochs:
                    continue
                if job.state == "running":
                    job.deleted = True
                elif job.state == "done":
                    try:
                        n = job.path.stat().st_size
                    except OSError:
                        n = 0
                    self._discard(job, "deleted")
                    if not job.path.exists():
                        files, size = files + 1, size + n
        return files, size

    def close(self) -> None:
        with self._lock:
            self._closed = True
            for job in self._jobs.values():
                if job.state == "done":
                    self._discard(job, "discarded")

    def _discard(self, job: ExportJob, state: str) -> None:
        job.state = state
        try:
            job.path.unlink(missing_ok=True)
        except OSError:
            pass  # still open (a download in progress): the next start removes it

    def _run(self, job: ExportJob) -> None:
        renew = threading.Thread(target=self._renew, args=(job,), name=f"export-lease-{job.id[:8]}", daemon=True)
        renew.start()
        result, error = None, None
        try:
            if self.on_start is not None:
                self.on_start(job)
            # A clip removed between the scene's listing and its lease is reported like any other missing one.
            gone = [clip for clip in job.clips if not clip.path.is_file()]
            if gone:
                with self._lock:
                    job.clips = tuple(clip for clip in job.clips if clip not in gone)
                    job.missing = job.missing + tuple(MissingClip(c.bundle_id, c.revision) for c in gone)
            if not job.clips:
                raise ExportError("Nothing to export: none of this scene's segments has its video any more.")
            result = self._join(job.clips, job.path)
        except Exception as exc:  # noqa: BLE001 - reported on the page; the job never hangs in "running"
            page_errors.log_failure(_log, "the export failed", exc)
            error = page_errors.page_text(exc, EXPORT_FAILED)
        self._finish(job, result, error)

    def _renew(self, job: ExportJob) -> None:
        while not job.done.wait(LEASE_RENEW_S):  # renew while the join runs (completion-signalled, not a sleep)
            for n, holder in enumerate(job.holders):
                chunk = job.clips[n * LEASES_PER_HOLDER : (n + 1) * LEASES_PER_HOLDER]
                try:
                    self._hold(holder, [f"{clip.bundle_id}/{ACTION_FILE}" for clip in chunk])
                except Exception:  # noqa: BLE001 - the runtime closed: the join ends with it
                    return

    def _finish(self, job: ExportJob, result: JoinResult | None, error: str | None) -> None:
        for holder in job.holders:
            try:
                self._release(holder)
            except Exception:  # noqa: BLE001 - a closed runtime has no leases left to release
                pass
        with self._lock:
            job.result = result
            job.error = error
            if error is not None or result is None:
                job.state = "failed"
                job.error = error or "the export failed"
                job.path.unlink(missing_ok=True)
            elif self._closed:
                self._discard(job, "discarded")
            elif job.deleted:  # its scene was deleted meanwhile
                self._discard(job, "deleted")
            else:
                job.state = "done"
        job.done.set()
