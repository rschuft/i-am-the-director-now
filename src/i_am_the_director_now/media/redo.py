"""Redo a segment (post-S13 R1), the server's media check: can a take's tail be kept bit for bit?

A body redo keeps the old take's last ``recipe.REDO_TAIL_FRAMES`` frames as its own coded packets
(``inference/redo_splice.py``), which needs a keyframe exactly where they begin
(``recipe.REDO_TAIL_START``). Every take this build renders has one; a take of an earlier build may not, and is
then redone only while it is the scene's latest segment. :func:`tail_keyframe_problem` reads the packet flags of a
published action with ffprobe (no decode) before a body redo is accepted.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

from i_am_the_director_now.inference import recipe
from i_am_the_director_now.media.ffmpeg import FFmpegError, FFmpegTools, run_tool

PROBE_TIMEOUT_S = 60.0
LEGACY_TAKE = ("this segment was made before redo support (it has no keyframe where its last frames begin), so it "
               "can only be redone while it is the scene's latest segment")


def tail_keyframe_problem(tools: FFmpegTools, action: Path, report_dir: Path, *,
                          start: int = recipe.REDO_TAIL_START,
                          frames: int = recipe.SEGMENT_FRAMES) -> str | None:  # fmt: skip
    """``None`` when ``action`` holds ``frames`` video packets and the one shown at ``start`` is a keyframe; else
    why its tail cannot be kept. The ffprobe report is written to ``report_dir`` (never next to a published file)
    and removed."""
    report = Path(report_dir) / f".redo-probe-{os.getpid()}-{time.perf_counter_ns()}.json"
    try:
        run_tool(
            [str(tools.ffprobe), "-hide_banner", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "packet=pts,flags", "-of", "json", "-o", str(report), str(action)],
            cwd=Path(report_dir), timeout_s=PROBE_TIMEOUT_S,
        )  # fmt: skip
        packets = json.loads(report.read_text(encoding="utf-8")).get("packets") or []
    except (FFmpegError, OSError, ValueError) as exc:
        return f"the segment's video could not be read: {type(exc).__name__}"
    finally:
        report.unlink(missing_ok=True)
    try:
        shown = sorted((int(p["pts"]), "K" in str(p.get("flags", ""))) for p in packets)
    except (KeyError, TypeError, ValueError):
        return "the segment's video has packets without timestamps"
    if len(shown) != frames:
        return f"the segment's video holds {len(shown)} frames, not {frames}"
    return None if shown[start][1] else LEGACY_TAKE
