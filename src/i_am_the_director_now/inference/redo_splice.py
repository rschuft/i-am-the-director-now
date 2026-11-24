"""Redo a segment (post-S13 R1), the worker's part: the tail keyframe every render gets, and a body redo's splice.

A body redo keeps the old take's last ``recipe.REDO_TAIL_FRAMES`` published frames bit for bit. Lossy H.264 cannot
re-encode decoded frames back to the same pixels, so the frames are kept as the old take's own coded packets: every
render this build makes encodes an IDR (a closed GOP) at published frame ``recipe.REDO_TAIL_START``
(:func:`keyframe_at`, around upstream ``encode_video``), and :func:`splice_tail` writes the new render's packets
before that frame followed by the old take's packets from it, into one MP4 (stream copy; the two takes come from
the same encoder settings, so their decoder configuration is identical, which is checked). The splice is verified
by decoding: its body must be the new render's frames and its tail the old take's frames, exactly.

The tail's audio cannot be packet-copied mid-track (AAC priming), and is not part of the pixel contract: the old
take's decoded audio from the same instant replaces the new audio there, through a short raised-cosine crossfade
(:func:`splice_audio`), and the whole track is encoded once with the video.

Also here: :func:`write_tail_guides` decodes the old take's tail frames into PNG stills that upstream's image
conditioner reads as guides (H1's guide item, one per frame, at its own render frame).
"""

from __future__ import annotations

import hashlib
import math
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import av
import numpy as np
import torch
from ltx_core.types import Audio
from ltx_pipelines.utils.media_io import video_stream as _video_stream
from PIL import Image

from i_am_the_director_now.inference.engine import WorkerFailure

TAIL_GUIDES_DIR = "redo-tail"  # inside the job's output directory; removed after the render


class SpliceError(WorkerFailure):
    """The pinned tail cannot be kept exactly (no keyframe there, other encoder settings, or a decode mismatch)."""


# --- the tail keyframe of every render ------------------------------------------------------------------------


@contextmanager
def keyframe_at(index: int | None) -> Iterator[None]:
    """While active, upstream's H.264 stream codes frame ``index`` (counted over the whole encode) as a keyframe.

    libx264 through libavcodec turns a frame whose ``pict_type`` is I into ``X264_TYPE_KEYFRAME``, an IDR with
    x264's default closed GOP: the frames from it on decode without anything before it. ``None``: no change.
    """
    if index is None:
        yield
        return
    spec = _video_stream.H264StreamSpec
    original = spec.frames
    count = [0]

    def frames(self: Any, payload: Any) -> Iterator[av.VideoFrame]:
        for frame in original(self, payload):
            if count[0] == index:
                frame.pict_type = av.video.frame.PictureType.I
            count[0] += 1
            yield frame

    spec.frames = frames  # type: ignore[method-assign]
    try:
        yield
    finally:
        spec.frames = original  # type: ignore[method-assign]


# --- reading an MP4 -------------------------------------------------------------------------------------------


def _video_packets(path: Path) -> tuple[list[av.Packet], av.VideoStream, Any]:
    container = av.open(str(path))
    stream = container.streams.video[0]
    packets = [p for p in container.demux(stream) if p.dts is not None]
    return packets, stream, container


def keyframe_indices(path: Path) -> list[int]:
    """Display-order indices of the video's keyframes."""
    packets, _, container = _video_packets(path)
    try:
        order = sorted(p.pts for p in packets)
        index = {pts: i for i, pts in enumerate(order)}
        return sorted(index[p.pts] for p in packets if p.is_keyframe)
    finally:
        container.close()


def _decoded(path: Path) -> list[np.ndarray]:
    """Every decoded video frame in its own pixel format (planes as one array)."""
    with av.open(str(path)) as container:
        return [frame.to_ndarray() for frame in container.decode(video=0)]


def write_tail_guides(path: Path, start: int, count: int, directory: Path) -> list[Path]:
    """The old take's frames ``start .. start + count - 1`` as RGB PNG stills (the tail's guide images)."""
    directory.mkdir(parents=True, exist_ok=False)
    out: list[Path] = []
    with av.open(str(path)) as container:
        for index, frame in enumerate(container.decode(video=0)):
            if index < start:
                continue
            target = directory / f"tail_{index:04d}.png"
            Image.fromarray(frame.to_rgb().to_ndarray()).save(target)
            out.append(target)
            if len(out) == count:
                break
    if len(out) != count:
        raise SpliceError(f"the old take {path.name} decoded {len(out)} tail frames from {start}, expected {count}")
    return out


def remove_tail_guides(directory: Path) -> None:
    shutil.rmtree(directory, ignore_errors=True)


# --- audio --------------------------------------------------------------------------------------------------------


def decode_audio(path: Path) -> tuple[np.ndarray, int]:
    """The file's first audio track as float32 ``(channels, samples)`` and its sample rate."""
    chunks: list[np.ndarray] = []
    rate = 0
    with av.open(str(path)) as container:
        if not container.streams.audio:
            raise SpliceError(f"the old take {path.name} has no audio track")
        stream = container.streams.audio[0]
        rate = int(stream.codec_context.sample_rate)
        for frame in container.decode(stream):
            data = frame.to_ndarray().astype(np.float32)
            if not frame.format.is_planar:  # packed: (1, samples * channels)
                data = data.reshape(-1, len(frame.layout.channels)).T
            chunks.append(data)
    if not chunks:
        raise SpliceError(f"the old take {path.name} decoded no audio")
    return np.concatenate(chunks, axis=1), rate


def _channels_first(waveform: torch.Tensor) -> tuple[torch.Tensor, bool]:
    """``(channels, samples)`` and whether the input was ``(samples, channels)`` (as upstream accepts both)."""
    if waveform.ndim == 2 and waveform.shape[1] == 2 and waveform.shape[0] != 2:
        return waveform.T, True
    return waveform, False


def splice_audio(audio: Audio, old_path: Path, start_s: float, crossfade_s: float) -> Audio:
    """``audio`` up to ``start_s``, then the old take's decoded audio from the same instant (raised-cosine crossfade)."""
    waveform, transposed = _channels_first(audio.waveform)
    old, rate = decode_audio(old_path)
    if rate != audio.sampling_rate:
        raise SpliceError(f"the old take's audio is {rate} Hz, the render's {audio.sampling_rate} Hz")
    channels, total = int(waveform.shape[0]), int(waveform.shape[1])
    if old.shape[0] != channels:
        old = np.repeat(old[:1], channels, axis=0) if old.shape[0] == 1 else old[:channels]
    old_t = torch.from_numpy(np.ascontiguousarray(old)).to(device=waveform.device, dtype=waveform.dtype)
    cut = round(start_s * rate)
    half = max(1, round(crossfade_s * rate) // 2)
    first, last = max(0, cut - half), min(total, cut + half)
    if last > int(old_t.shape[1]) or cut >= total:
        raise SpliceError(f"the old take's audio ({old_t.shape[1]} samples) does not reach the splice at {cut}")
    tail = old_t[:, first:total]
    if int(tail.shape[1]) < total - first:  # a few samples short at the very end: hold the old track's last value
        tail = torch.cat([tail, tail[:, -1:].expand(-1, total - first - int(tail.shape[1]))], dim=1)
    steps = torch.arange(last - first, device=waveform.device, dtype=waveform.dtype)
    weight = 0.5 - 0.5 * torch.cos(math.pi * (steps + 0.5) / (last - first))
    blended = waveform[:, first:last] * (1.0 - weight) + tail[:, : last - first] * weight
    spliced = torch.cat([waveform[:, :first], blended, tail[:, last - first :]], dim=1)
    return Audio(waveform=spliced.T.contiguous() if transposed else spliced, sampling_rate=audio.sampling_rate)


# --- the video splice ---------------------------------------------------------------------------------------------


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def splice_tail(new_path: Path, old_path: Path, out_path: Path, start: int) -> dict[str, Any]:
    """Write ``out_path``: ``new_path``'s video before frame ``start`` + ``old_path``'s video from it, + new audio.

    Both files must code a keyframe at ``start`` and share the decoder configuration, frame size and time base;
    the result is verified frame by frame (body = new, tail = old). Returns the splice report.
    """
    new_packets, new_video, new_c = _video_packets(new_path)
    old_packets, old_video, old_c = _video_packets(old_path)
    try:
        problems = []
        if new_video.codec_context.extradata != old_video.codec_context.extradata:
            problems.append("the two takes were coded with different decoder configurations (SPS/PPS)")
        if (new_video.codec_context.width, new_video.codec_context.height) != (
                old_video.codec_context.width, old_video.codec_context.height):  # fmt: skip
            problems.append("the two takes differ in size")
        if new_video.time_base != old_video.time_base:
            problems.append(f"time bases differ ({new_video.time_base} vs {old_video.time_base})")
        new_order, old_order = sorted(p.pts for p in new_packets), sorted(p.pts for p in old_packets)
        if len(new_order) != len(old_order) or new_order != old_order:
            problems.append(f"the takes' frame timestamps differ ({len(new_order)} vs {len(old_order)} frames)")
        if problems:
            raise SpliceError("the pinned tail cannot be kept: " + "; ".join(problems))
        cut = new_order[start]
        for name, packets in (("new render", new_packets), ("old take", old_packets)):
            key = next((p for p in packets if p.pts == cut), None)
            if key is None or not key.is_keyframe:
                raise SpliceError(f"the {name} has no keyframe at frame {start} (a take made before redo support)")
        old_dts = min(p.dts for p in old_packets if p.pts >= cut)
        if max(p.dts for p in new_packets if p.pts < cut) >= old_dts:
            raise SpliceError(f"the new render's frames before {start} are not decoded before its keyframe")
        audio_packets: list[av.Packet] = []
        audio_stream = None
        if new_c.streams.audio:
            audio_stream = new_c.streams.audio[0]
            new_c.seek(0)
            audio_packets = [p for p in new_c.demux(audio_stream) if p.dts is not None]
        with av.open(str(out_path), "w", format="mp4") as out:
            video_out = out.add_stream_from_template(new_video)
            audio_out = None if audio_stream is None else out.add_stream_from_template(audio_stream)
            body = [p for p in new_packets if p.pts < cut]
            tail = [p for p in old_packets if p.pts >= cut]
            for packet in body + tail:
                packet.stream = video_out
                out.mux(packet)
            for packet in audio_packets:
                packet.stream = audio_out
                out.mux(packet)
    finally:
        new_c.close()
        old_c.close()
    spliced, new_frames, old_frames = _decoded(out_path), _decoded(new_path), _decoded(old_path)
    if len(spliced) != len(new_frames) or len(spliced) != len(old_frames):
        raise SpliceError(f"the splice decodes to {len(spliced)} frames, expected {len(new_frames)}")
    body_ok = all(np.array_equal(a, b) for a, b in zip(spliced[:start], new_frames[:start]))
    tail_ok = all(np.array_equal(a, b) for a, b in zip(spliced[start:], old_frames[start:]))
    if not (body_ok and tail_ok):
        raise SpliceError(f"the splice does not decode to the expected frames (body {body_ok}, tail {tail_ok})")
    return {
        "start_frame": start,
        "body_frames": start,
        "tail_frames": len(spliced) - start,
        "body_packets": len(body),
        "tail_packets": len(tail),
        "old_take_sha256": _sha256(old_path),
        "verified": "decoded body = new render, decoded tail = old take",
    }
