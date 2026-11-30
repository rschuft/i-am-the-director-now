"""FFmpeg decode helpers for the yardstick: the clone's recorded FFmpeg, no window, RGB uint8."""

from __future__ import annotations

import json
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[3]
FFMPEG_CONFIG = REPO / ".local" / "config" / "ffmpeg.json"  # what bootstrap recorded (tool paths only)
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


@lru_cache(maxsize=1)
def tools() -> tuple[str, str]:
    """``(ffmpeg, ffprobe)`` as bootstrap recorded them."""
    recorded = json.loads(FFMPEG_CONFIG.read_text(encoding="utf-8"))
    return recorded["ffmpeg"], recorded["ffprobe"]


def video_size(path: Path) -> tuple[int, int]:
    _, ffprobe = tools()
    info = subprocess.run(
        [ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "json", str(path)],
        capture_output=True, check=True, creationflags=NO_WINDOW,
    )  # fmt: skip
    stream = json.loads(info.stdout)["streams"][0]
    return int(stream["width"]), int(stream["height"])


def decode_frames(path: Path) -> np.ndarray:
    """Every frame of the first video stream, ``(n, h, w, 3)`` uint8 RGB (BT.709, as the app's anchors)."""
    ffmpeg, _ = tools()
    w, h = video_size(path)
    raw = subprocess.run(
        [ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(path), "-map", "0:v:0", "-f", "rawvideo",
         "-pix_fmt", "rgb24", "-fps_mode", "passthrough", "pipe:1"],
        capture_output=True, check=True, creationflags=NO_WINDOW,
    ).stdout  # fmt: skip
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)


def decode_audio(path: Path, rate: int = 48000) -> np.ndarray:
    """The first audio stream as ``(samples, 2)`` float64 at ``rate``."""
    ffmpeg, _ = tools()
    raw = subprocess.run(
        [ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(path), "-map", "0:a:0", "-ac", "2", "-ar", str(rate),
         "-f", "f32le", "pipe:1"],
        capture_output=True, check=True, creationflags=NO_WINDOW,
    ).stdout  # fmt: skip
    return np.frombuffer(raw, np.float32).reshape(-1, 2).astype(np.float64)


def load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))
