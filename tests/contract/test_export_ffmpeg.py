"""Real FFmpeg contract of the scene export (post-S13 D7): frame counts and seams.

The player places segment ``k`` at ``sum(frames_j / fps for j < k)`` on one timeline and shows every one of its
frames; its append window cuts the segment's audio at ``frames / fps``. The joined MP4 must hold exactly those
frames, in that order, at those times, with audio exactly as long as the video and no gap at a seam.

The clips are synthetic H.264/AAC made with the recorded FFmpeg: every frame carries its own number as a 16-bit
bar code (clip ``k`` frame ``n`` shows ``1000 * k + n``), so the frame on each side of every seam is read back
from the decoded picture; the audio is one 480 Hz tone (a whole number of cycles per clip), so a gap at a seam
shows as a silent block. ``IATDN_EVIDENCE_DIR=<folder>`` saves the measurements.
"""

import importlib.util
import json
import os
import struct
import subprocess
from pathlib import Path

import pytest

from i_am_the_director_now.domain.user_error import words_or_none
from i_am_the_director_now.media import export as ex
from i_am_the_director_now.media.ffmpeg import ffmpeg_args, run_tool

FPS = 24
W, H = 320, 192
BITS = 16
RATE = 48000
TONE_HZ = 480  # 20 whole cycles per 1/24 s frame: a seam between whole-frame clips is inaudible in the source
NO_WINDOW = 0x08000000

_checkout_spec = importlib.util.spec_from_file_location("iatdn_tests_checkout", Path(__file__).parents[1] / "checkout.py")
checkout = importlib.util.module_from_spec(_checkout_spec)
_checkout_spec.loader.exec_module(checkout)
TOOLS = checkout.ffmpeg_tools()  # this checkout's FFmpeg (never PATH); without one the module is skipped, saying why


def _barcode(base: int) -> str:
    """A luma expression drawing ``base + N`` (N: the frame number) as 16 vertical bars, most significant left."""
    bit = f"({BITS - 1}-floor(X*{BITS}/W))"
    return f"geq=lum='if(eq(mod(floor(({base}+N)/pow(2,{bit})),2),1),235,16)':cb=128:cr=128"


def _clip(path: Path, k: int, frames: int, *, x264: str = "") -> ex.ExportClip:
    tone = f"aevalsrc=0.25*sin(2*PI*{TONE_HZ}*t):s={RATE}:c=stereo:d={frames / FPS}"
    args = [
        "-y", "-f", "lavfi", "-i", f"color=c=black:s={W}x{H}:r={FPS}", "-f", "lavfi", "-i", tone,
        "-frames:v", str(frames), "-vf", f"format=yuv420p,{_barcode(1000 * k)}", "-c:v", "libx264",
        "-preset", "veryfast", "-crf", "16", "-pix_fmt", "yuv420p", "-profile:v", "high",
        *(["-x264-params", x264] if x264 else []),
        "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", str(path),
    ]  # fmt: skip
    run_tool(ffmpeg_args(TOOLS, *args), cwd=path.parent)
    return ex.ExportClip(f"e1-r{k:06d}-action", k, path, frames, FPS, path.stat().st_size)


def _gray_frames(path: Path) -> list[bytes]:
    raw = subprocess.run(
        [str(TOOLS.ffmpeg), "-nostdin", "-v", "error", "-i", str(path), "-map", "0:v:0", "-f", "rawvideo",
         "-pix_fmt", "gray", "-"],
        capture_output=True, check=True, creationflags=NO_WINDOW,
    ).stdout  # fmt: skip
    size = W * H
    assert len(raw) % size == 0
    return [raw[i : i + size] for i in range(0, len(raw), size)]


def _code(frame: bytes) -> int:
    row = H // 2
    value = 0
    for b in range(BITS):
        x = int((b + 0.5) * W / BITS)
        value = value * 2 + (1 if frame[row * W + x] > 128 else 0)
    return value


def _frame_times(path: Path) -> list[float]:
    out = subprocess.run(
        [str(TOOLS.ffprobe), "-v", "error", "-select_streams", "v:0", "-show_entries", "frame=pts_time", "-of", "csv=p=0",
         str(path)],
        capture_output=True, text=True, check=True, creationflags=NO_WINDOW,
    ).stdout  # fmt: skip
    return [float(line.split(",")[0]) for line in out.split() if line.strip()]


def _audio(path: Path) -> list[float]:
    raw = subprocess.run(
        [str(TOOLS.ffmpeg), "-nostdin", "-v", "error", "-i", str(path), "-map", "0:a:0", "-f", "s16le", "-ac", "1",
         "-ar", str(RATE), "-"],
        capture_output=True, check=True, creationflags=NO_WINDOW,
    ).stdout  # fmt: skip
    return [v / 32768 for v in struct.unpack(f"<{len(raw) // 2}h", raw)]


def _framemd5(path: Path) -> list[str]:
    out = subprocess.run(
        [str(TOOLS.ffmpeg), "-nostdin", "-v", "error", "-i", str(path), "-map", "0:v:0", "-f", "framemd5", "-"],
        capture_output=True, text=True, check=True, creationflags=NO_WINDOW,
    ).stdout  # fmt: skip
    return [line.rsplit(",", 1)[1].strip() for line in out.splitlines() if line and not line.startswith("#")]


def _evidence(name: str, data: dict) -> None:
    folder = os.environ.get("IATDN_EVIDENCE_DIR")
    if folder:
        (Path(folder) / f"{name}.json").write_text(json.dumps(data, indent=1), encoding="utf-8")


def _check_join(clips: list[ex.ExportClip], output: Path, result: ex.JoinResult) -> dict:
    """The joined file against the player's timeline: frames, order, times, audio length and seams."""
    expected = sum(c.frames for c in clips)
    frames = _gray_frames(output)
    codes = [_code(f) for f in frames]
    want = [1000 * c.revision + n for c in clips for n in range(c.frames)]
    assert result.frames == expected == len(frames)  # player frames == exported frames
    assert codes == want  # every frame of every segment, in order: no dropped, doubled or overlapped frame
    times = _frame_times(output)
    assert len(times) == expected
    assert max(abs(t - i / FPS) for i, t in enumerate(times)) < 1e-3  # frame i at i / fps: the player's timeline
    starts = [sum(c.frames for c in clips[:k]) for k in range(len(clips))]
    seams = []
    for k in range(1, len(clips)):
        at = starts[k]
        seams.append({"at_frame": at, "at_s": round(at / FPS, 6), "last_before": codes[at - 1], "first_after": codes[at],
                      "time_before_s": round(times[at - 1], 6), "time_after_s": round(times[at], 6)})  # fmt: skip
        assert codes[at - 1] == 1000 * clips[k - 1].revision + clips[k - 1].frames - 1
        assert codes[at] == 1000 * clips[k].revision
        assert abs(times[at] - times[at - 1] - 1 / FPS) < 1e-3
    audio = _audio(output)
    want_samples = sum(round(c.frames * RATE / c.fps) for c in clips)
    # The container's audio is exactly as long as the video (its edit list); a plain decode also returns the
    # encoder's padding of the last AAC frame (fewer than 1024 samples), which the edit list excludes.
    stream = ex.probe_streams(TOOLS, output, output.parent)
    assert abs(stream.audio_duration_s - expected / FPS) < 1e-3 and abs(stream.video_duration_s - expected / FPS) < 1e-3
    assert want_samples <= len(audio) < want_samples + 1024
    block = 1024
    peaks = [max(abs(v) for v in audio[i : i + block]) for i in range(0, len(audio) - block, block)]
    seam_blocks = [round(s * RATE / FPS) // block for s in starts[1:]]
    assert min(peaks) > 0.1, "a silent block: the audio has a gap"
    return {"expected_frames": expected, "exported_frames": len(frames), "video": result.video, "bytes": result.bytes,
            "audio_duration_s": stream.audio_duration_s, "video_duration_s": stream.video_duration_s,
            "audio_samples": len(audio), "expected_audio_samples": want_samples, "seams": seams,
            "min_block_peak": round(min(peaks), 4),
            "seam_block_peaks": [round(peaks[b], 4) for b in seam_blocks if b < len(peaks)]}  # fmt: skip


def test_identical_clips_are_stream_copied_frame_for_frame(tmp_path) -> None:
    clips = [_clip(tmp_path / f"c{k}.mp4", k, frames) for k, frames in ((1, 48), (2, 48), (3, 30))]
    output = tmp_path / "scene.mp4"
    result = ex.join_clips(TOOLS, clips, output)
    assert result.video == "copy"
    evidence = _check_join(clips, output, result)
    # A stream copy: every decoded picture is bit-identical to the segment's own.
    assert _framemd5(output) == [h for c in clips for h in _framemd5(c.path)]
    _evidence("export-copy", evidence)


def test_clips_with_other_stream_parameters_are_re_encoded_with_the_same_frames(tmp_path) -> None:
    clips = [_clip(tmp_path / "c1.mp4", 1, 48), _clip(tmp_path / "c2.mp4", 2, 48, x264="ref=1:bframes=0")]
    streams = [ex.probe_streams(TOOLS, c.path, tmp_path) for c in clips]
    assert not ex.copy_compatible(streams)  # another encoder setting: other SPS/PPS
    output = tmp_path / "scene.mp4"
    result = ex.join_clips(TOOLS, clips, output)
    assert result.video == "encode"
    _evidence("export-encode", _check_join(clips, output, result))


def test_a_clip_that_does_not_hold_its_recorded_frames_fails_the_export(tmp_path) -> None:
    clip = _clip(tmp_path / "c1.mp4", 1, 48)
    wrong = ex.ExportClip(clip.bundle_id, 1, clip.path, 50, FPS, clip.bytes)
    with pytest.raises(ex.ExportError, match="holds 48 frames, not the 50") as refused:
        ex.join_clips(TOOLS, [wrong], tmp_path / "scene.mp4")
    assert not (tmp_path / "scene.mp4").exists() and not (tmp_path / "scene.part.mp4").exists()
    # The page's words name the segment by its place in the scene, never its bundle id (the log has that).
    assert words_or_none(refused.value) == "segment 1 holds 48 frames, not the 50 the scene recorded"
    assert clip.bundle_id in str(refused.value)


def test_the_size_cap_refuses_an_oversized_export(tmp_path) -> None:
    clips = [_clip(tmp_path / f"c{k}.mp4", k, 24) for k in (1, 2)]
    with pytest.raises(ex.ExportError, match="too long to export"):
        ex.join_clips(TOOLS, clips, tmp_path / "scene.mp4", cap_bytes=sum(c.bytes for c in clips) - 1)
    with pytest.raises(ex.ExportError, match="too long to export"):  # the encoder's output, capped by -fs too
        ex.join_clips(TOOLS, clips, tmp_path / "scene.mp4", cap_bytes=4096, force_encode=True)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["c1.mp4", "c2.mp4"]
