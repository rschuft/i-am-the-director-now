"""Fragmented-MP4 view of a published action, for gapless playback (post-S13 E).

The player appends each segment to one Media Source Extensions buffer, which needs fragmented MP4
(a browser cannot append a progressive ``moov``-first file). The published ``action.mp4`` stays the
bundle's one video file: this module remuxes it on request, the streams copied bit for bit, with
``negative_cts_offsets`` so that frame 0 of every segment has presentation time 0 (the player places
each segment on one continuous timeline from there). It is written under the media root's
``remux/`` scratch directory, read back and removed.
"""

from __future__ import annotations

import uuid
from pathlib import Path

from i_am_the_director_now.media.ffmpeg import FFmpegTools, ffmpeg_args, run_tool

STREAM_FILE = "action.fmp4"
REMUX_DIR = "remux"
_REMUX_TIMEOUT_S = 60.0


def fragmented_mp4(tools: FFmpegTools, source: Path, media_root: Path, *, timeout_s: float = _REMUX_TIMEOUT_S) -> bytes:
    """The fragmented MP4 bytes of ``source`` (video and audio copied, nothing re-encoded)."""
    scratch = Path(media_root) / REMUX_DIR
    scratch.mkdir(parents=True, exist_ok=True)
    output = scratch / f"{uuid.uuid4().hex}.fmp4"
    try:
        run_tool(
            ffmpeg_args(
                tools, "-y", "-i", str(source), "-map", "0:v:0", "-map", "0:a:0", "-c", "copy",
                "-movflags", "+frag_keyframe+empty_moov+default_base_moof+negative_cts_offsets",
                "-f", "mp4", str(output),
            ),
            cwd=scratch,
            timeout_s=timeout_s,
        )  # fmt: skip
        return output.read_bytes()
    finally:
        output.unlink(missing_ok=True)
