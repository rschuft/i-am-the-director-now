"""FFmpeg/ffprobe adapter: the bootstrap-resolved tools, run as private windowless children.

The tool paths come from ``.local/config/ffmpeg.json`` (written by ``bootstrap.ps1``);
nothing here hardcodes an installation folder. Every invocation goes through
:class:`~i_am_the_director_now.childproc.ManagedChild` (``CREATE_NO_WINDOW``, kill-on-close
job object, bounded output drain) and is bounded by a timeout, after which the whole
process tree is killed. ffprobe writes its JSON report to a file (``-o``), never to a pipe,
so the drained output stays a short diagnostic tail.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

from i_am_the_director_now.childproc import ManagedChild, child_environment
from i_am_the_director_now.settings import Settings

DEFAULT_TIMEOUT_S = 120.0
_TAIL_LINES = 60


class FFmpegError(RuntimeError):
    """FFmpeg/ffprobe could not be resolved, failed, or timed out."""


@dataclass(frozen=True)
class FFmpegTools:
    ffmpeg: Path
    ffprobe: Path
    version_line: str = ""

    @classmethod
    def from_settings(cls, settings: Settings) -> FFmpegTools:
        """The FFmpeg build bootstrap resolved and recorded for this clone; without a record, the pinned build bootstrap
        downloads into ``.local\\tools\\ffmpeg`` when it is there (W17)."""
        record_file = settings.ffmpeg_config_file
        try:
            record = json.loads(record_file.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError) as exc:
            from i_am_the_director_now.media.ffmpeg_setup import installed_tools

            found = installed_tools(settings.repo_root)
            if found is not None and not record_file.exists():
                return cls(found[0], found[1])
            raise FFmpegError(f"FFmpeg is not resolved ({record_file}: {exc}); run scripts\\bootstrap.ps1") from None
        tools = cls(Path(record["ffmpeg"]), Path(record["ffprobe"]), str(record.get("version_line", "")))
        for exe in (tools.ffmpeg, tools.ffprobe):
            if not exe.is_file():
                raise FFmpegError(f"{exe} recorded in {record_file} does not exist; rerun scripts\\bootstrap.ps1")
        return tools


@dataclass(frozen=True)
class ToolRun:
    returncode: int
    output_tail: tuple[str, ...]
    elapsed_ms: float


def run_tool(args: list[str], *, cwd: Path, timeout_s: float = DEFAULT_TIMEOUT_S, check: bool = True) -> ToolRun:
    """Run one FFmpeg-family child to completion (or kill its tree at ``timeout_s``)."""
    started = time.perf_counter()
    child = ManagedChild(args, env=child_environment(), cwd=cwd, tail_lines=_TAIL_LINES)
    timed_out = False
    try:
        child.wait(timeout_s)
    except subprocess.TimeoutExpired:
        timed_out = True
    finally:
        # Kills the tree if it is still running (timeout, interrupt), then joins the drain
        # and closes the pipes and the job handle; for an exited child it only cleans up.
        code = child.terminate_tree()
    tail = tuple(child.output.lines())
    name = Path(args[0]).name
    if timed_out:
        raise FFmpegError(f"{name} timed out after {timeout_s:.0f} s and was killed: {_last(tail)}")
    if code is None or (check and code != 0):
        raise FFmpegError(f"{name} exited with {code}: {_last(tail)}")
    return ToolRun(code, tail, (time.perf_counter() - started) * 1000.0)


def _last(tail: tuple[str, ...]) -> str:
    return " | ".join(line for line in tail[-6:] if line.strip()) or "(no output)"


def ffmpeg_args(tools: FFmpegTools, *args: str) -> list[str]:
    """Common non-interactive prefix: no stdin, no banner, errors only."""
    return [str(tools.ffmpeg), "-nostdin", "-hide_banner", "-loglevel", "error", *args]


# --- ffprobe ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VideoStream:
    codec: str
    profile: str
    level: int
    pix_fmt: str
    width: int
    height: int
    sample_aspect_ratio: str
    frame_rate: Fraction  # avg_frame_rate
    frames: int  # decoded frames (ffprobe -count_frames)
    duration_s: float
    color_space: str
    color_range: str
    bit_rate: int

    def to_json(self) -> dict[str, Any]:
        return {
            "codec": self.codec,
            "profile": self.profile,
            "level": self.level,
            "pix_fmt": self.pix_fmt,
            "width": self.width,
            "height": self.height,
            "sample_aspect_ratio": self.sample_aspect_ratio,
            "frame_rate": f"{self.frame_rate.numerator}/{self.frame_rate.denominator}",
            "frames": self.frames,
            "duration_s": round(self.duration_s, 6),
            "color_space": self.color_space,
            "color_range": self.color_range,
            "bit_rate": self.bit_rate,
        }


@dataclass(frozen=True)
class AudioStream:
    codec: str
    profile: str
    sample_rate: int
    channels: int
    duration_s: float
    bit_rate: int

    def to_json(self) -> dict[str, Any]:
        return {
            "codec": self.codec,
            "profile": self.profile,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "duration_s": round(self.duration_s, 6),
            "bit_rate": self.bit_rate,
        }


@dataclass(frozen=True)
class MediaProbe:
    path: Path
    format_name: str
    duration_s: float
    size_bytes: int
    video: VideoStream | None
    audio: AudioStream | None
    video_streams: int
    audio_streams: int
    other_streams: int
    probe_ms: float

    def to_json(self) -> dict[str, Any]:
        return {
            "format": self.format_name,
            "duration_s": round(self.duration_s, 6),
            "size_bytes": self.size_bytes,
            "video": None if self.video is None else self.video.to_json(),
            "audio": None if self.audio is None else self.audio.to_json(),
            "streams": {"video": self.video_streams, "audio": self.audio_streams, "other": self.other_streams},
        }


def _num(value: Any, kind: type, default: Any) -> Any:
    try:
        return kind(value)
    except (TypeError, ValueError):
        return default


def _fraction(value: Any) -> Fraction:
    try:
        num, _, den = str(value).partition("/")
        return Fraction(int(num), int(den or 1))
    except (ValueError, ZeroDivisionError):
        return Fraction(0)


def probe(tools: FFmpegTools, media: Path, *, timeout_s: float = DEFAULT_TIMEOUT_S) -> MediaProbe:
    """ffprobe ``media`` (decoding every frame to count them) into a typed summary.

    Raises :class:`FFmpegError` when ffprobe cannot read the file at all (missing moov,
    not a media file, ...). The JSON report is written next to ``media`` and removed.
    """
    media = Path(media)
    report = media.with_name(f".{media.name}.{os.getpid()}.{time.perf_counter_ns()}.probe.json")
    try:
        run = run_tool(
            [
                str(tools.ffprobe), "-hide_banner", "-v", "error", "-count_frames",
                "-show_streams", "-show_format", "-of", "json", "-o", str(report), str(media),
            ],
            cwd=media.parent,
            timeout_s=timeout_s,
        )  # fmt: skip
        try:
            data = json.loads(report.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise FFmpegError(f"ffprobe produced no readable report for {media}: {exc}") from None
    finally:
        report.unlink(missing_ok=True)
    streams = data.get("streams") or []
    fmt = data.get("format") or {}
    if not streams or not fmt:
        raise FFmpegError(f"ffprobe found no media streams in {media}")
    videos = [s for s in streams if s.get("codec_type") == "video"]
    audios = [s for s in streams if s.get("codec_type") == "audio"]
    video = audio = None
    if videos:
        v = videos[0]
        video = VideoStream(
            codec=str(v.get("codec_name", "")),
            profile=str(v.get("profile", "")),
            level=_num(v.get("level"), int, -1),
            pix_fmt=str(v.get("pix_fmt", "")),
            width=_num(v.get("width"), int, 0),
            height=_num(v.get("height"), int, 0),
            sample_aspect_ratio=str(v.get("sample_aspect_ratio", "")),
            frame_rate=_fraction(v.get("avg_frame_rate")),
            frames=_num(v.get("nb_read_frames"), int, 0),
            duration_s=_num(v.get("duration"), float, 0.0),
            color_space=str(v.get("color_space", "")),
            color_range=str(v.get("color_range", "")),
            bit_rate=_num(v.get("bit_rate"), int, 0),
        )
    if audios:
        a = audios[0]
        audio = AudioStream(
            codec=str(a.get("codec_name", "")),
            profile=str(a.get("profile", "")),
            sample_rate=_num(a.get("sample_rate"), int, 0),
            channels=_num(a.get("channels"), int, 0),
            duration_s=_num(a.get("duration"), float, 0.0),
            bit_rate=_num(a.get("bit_rate"), int, 0),
        )
    return MediaProbe(
        path=media,
        format_name=str(fmt.get("format_name", "")),
        duration_s=_num(fmt.get("duration"), float, 0.0),
        size_bytes=_num(fmt.get("size"), int, 0),
        video=video,
        audio=audio,
        video_streams=len(videos),
        audio_streams=len(audios),
        other_streams=len(streams) - len(videos) - len(audios),
        probe_ms=run.elapsed_ms,
    )


def top_level_boxes(path: Path, limit: int = 64) -> list[str]:
    """The ISO-BMFF top-level box types in file order (``ftyp``, ``moov``, ``mdat`` ...)."""
    boxes: list[str] = []
    with open(path, "rb") as fh:
        size_total = os.fstat(fh.fileno()).st_size
        offset = 0
        while offset + 8 <= size_total and len(boxes) < limit:
            fh.seek(offset)
            header = fh.read(16)
            size = int.from_bytes(header[0:4], "big")
            kind = header[4:8].decode("latin-1")
            if size == 1 and len(header) == 16:
                size = int.from_bytes(header[8:16], "big")
            elif size == 0:
                size = size_total - offset
            if size < 8:
                break
            boxes.append(kind)
            offset += size
    return boxes


def is_faststart(path: Path) -> bool:
    """Whether the ``moov`` index precedes the media data (progressive browser playback)."""
    boxes = top_level_boxes(path)
    return "moov" in boxes and "mdat" in boxes and boxes.index("moov") < boxes.index("mdat")
