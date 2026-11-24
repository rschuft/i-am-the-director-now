"""Post-S13 R1 contract: the tail keyframe every render gets, and a body redo's splice (CPU, real codecs).

Takes are encoded exactly as the worker encodes them (upstream ``media_io.encode_video``, libx264 + AAC through
PyAV) from synthetic frames, then packaged by the app's FFmpeg packaging (``package_action``, a remux). The
splice must keep the old take's last ``recipe.REDO_TAIL_FRAMES`` frames bit for bit, so the packaged anchor of
the spliced take is byte-identical to the old take's anchor.
"""

import shutil
import sys
from pathlib import Path

import av
import numpy as np
import pytest
import torch

from i_am_the_director_now.inference import protocol, recipe, redo_splice
from i_am_the_director_now.inference.protocol import Complete, PinnedTail, RenderRequest
from i_am_the_director_now.media.ffmpeg import FFmpegError, FFmpegTools
from i_am_the_director_now.media.package import package_action
from i_am_the_director_now.settings import load_settings

pytest.importorskip("ltx_pipelines")
from ltx_core.types import Audio  # noqa: E402
from ltx_pipelines.utils.media_io import encode_video  # noqa: E402

W, H, FPS, N = 576, 320, 24, recipe.SEGMENT_FRAMES
CUT = recipe.REDO_TAIL_START
RATE = 48000
BUNDLE = "ltx-2.5@0123456789ab"

try:
    TOOLS = FFmpegTools.from_settings(load_settings())
    SKIP = None
except FFmpegError as exc:
    TOOLS, SKIP = None, str(exc)

pytestmark = [pytest.mark.skipif(sys.platform != "win32", reason="Windows FFmpeg build")]


def frames(seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    base = torch.rand(1, H // 8, W // 8, 3, generator=g).repeat_interleave(8, 1).repeat_interleave(8, 2)
    t = torch.arange(N, dtype=torch.float32).view(N, 1, 1, 1) / N
    x = torch.linspace(0, 1, W).view(1, 1, W, 1)
    return ((0.6 * base + 0.4 * torch.sin(6.28 * (x + t * (1 + seed)))) % 1.0).float()


def tone(freq: float) -> Audio:
    t = torch.arange(round(N / FPS * RATE), dtype=torch.float32) / RATE
    wave = 0.2 * torch.sin(2 * torch.pi * freq * t)
    return Audio(waveform=torch.stack([wave, wave]), sampling_rate=RATE)


def encode(path: Path, seed: int, *, keyframe: bool = True) -> Path:
    clip = frames(seed)
    with redo_splice.keyframe_at(CUT if keyframe else None):
        encode_video(iter([clip[:100], clip[100:200], clip[200:]]), fps=float(FPS), audio=tone(220.0 * seed),
                     output_path=path, video_chunks_number=3)  # fmt: skip
    return path


def decoded(path: Path) -> list[np.ndarray]:
    with av.open(str(path)) as c:
        return [f.to_ndarray() for f in c.decode(video=0)]


@pytest.fixture(scope="module")
def takes(tmp_path_factory) -> dict[str, Path]:
    root = tmp_path_factory.mktemp("takes")
    return {
        "old": encode(root / "old.mp4", 1),
        "new": encode(root / "new.mp4", 2),
        "legacy": encode(root / "legacy.mp4", 3, keyframe=False),
    }


def test_every_segment_codes_a_keyframe_where_a_kept_tail_begins(takes) -> None:
    assert CUT in redo_splice.keyframe_indices(takes["old"])
    assert CUT in redo_splice.keyframe_indices(takes["new"])
    assert CUT not in redo_splice.keyframe_indices(takes["legacy"])  # an earlier build's encode


def test_the_splice_keeps_the_new_body_and_the_old_tail_bit_for_bit(tmp_path, takes) -> None:
    out = tmp_path / "spliced.mp4"
    report = redo_splice.splice_tail(takes["new"], takes["old"], out, CUT)
    assert (report["body_frames"], report["tail_frames"]) == (CUT, recipe.REDO_TAIL_FRAMES)
    spliced, new, old = decoded(out), decoded(takes["new"]), decoded(takes["old"])
    assert len(spliced) == N
    assert all(np.array_equal(a, b) for a, b in zip(spliced[:CUT], new[:CUT]))
    assert all(np.array_equal(a, b) for a, b in zip(spliced[CUT:], old[CUT:]))
    assert not np.array_equal(spliced[CUT - 1], old[CUT - 1])  # the body really is the new render


def test_a_take_without_the_keyframe_cannot_keep_its_tail(tmp_path, takes) -> None:
    with pytest.raises(redo_splice.SpliceError, match="no keyframe at frame 263"):
        redo_splice.splice_tail(takes["new"], takes["legacy"], tmp_path / "x.mp4", CUT)


def test_the_audio_crosses_into_the_old_take_at_the_splice(takes) -> None:
    new = tone(440.0)
    out = redo_splice.splice_audio(new, takes["old"], CUT / FPS, recipe.REDO_AUDIO_CROSSFADE_S)
    assert out.waveform.shape == new.waveform.shape
    old, rate = redo_splice.decode_audio(takes["old"])
    cut, half = round(CUT / FPS * RATE), round(recipe.REDO_AUDIO_CROSSFADE_S * RATE) // 2
    assert torch.equal(out.waveform[:, : cut - half], new.waveform[:, : cut - half])
    after = out.waveform[:, cut + half : cut + half + 4800].numpy()
    assert np.array_equal(after, old[:, cut + half : cut + half + 4800])


def _complete(media: Path, job_id: str) -> Complete:
    return Complete(
        job_id=job_id, revision=9, mode="continuation", model_bundle_id=BUNDLE, media_path=str(media),
        media_format=protocol.MEDIA_FORMAT_MP4, width=W, height=H, stage1_width=W // 2, stage1_height=H // 2,
        fps=FPS, frames=N, has_audio=True, audio_sample_rate=RATE, duration_s=N / FPS,
        timings={k: 1.0 for k in protocol.TIMING_KEYS}, peak_vram_bytes=1, peak_vram_reserved_bytes=1,
        vram_allocated_after_bytes=0, vram_reserved_after_bytes=0, host_rss_bytes=1, io_read_bytes=0,
        worker_pid=4321, load_count=1, cuda_init_count=1, jobs_completed=1,
    )  # fmt: skip


@pytest.mark.skipif(SKIP is not None, reason=SKIP or "")
def test_the_packaged_spliced_take_ends_on_the_old_anchor_byte_for_byte(tmp_path, takes) -> None:
    staging = tmp_path / "staging"
    anchor = tmp_path / "anchor_prev.png"
    from PIL import Image

    Image.new("RGB", (W, H), (90, 80, 70)).save(anchor)
    packaged = {}
    for job_id, source in (("old_job", takes["old"]), ("redo_job", None)):
        job_dir = staging / job_id
        job_dir.mkdir(parents=True)
        media = job_dir / "render.mp4"
        if source is None:
            # The worker's body-redo output: a new render spliced with the OLD take's PACKAGED action.
            shutil.copyfile(takes["new"], job_dir / "new.mp4")
            redo_splice.splice_tail(job_dir / "new.mp4", packaged["old_job"].action_path, media, CUT)
            (job_dir / "new.mp4").unlink()
            tail = PinnedTail(str(packaged["old_job"].action_path), CUT, recipe.REDO_TAIL_FRAMES, 1.0)
        else:
            shutil.copyfile(source, media)
            tail = None
        request = RenderRequest.continuation(
            anchor_path=str(anchor), job_id=job_id, revision=9, model_bundle_id=BUNDLE, prompt="A take.", seed=1,
            output_dir=str(job_dir), width=W, height=H, tail=tail,
        )  # fmt: skip
        packaged[job_id] = package_action(TOOLS, staging_root=staging, request=request,
                                          result=_complete(media, job_id))  # fmt: skip
    old, redo = packaged["old_job"], packaged["redo_job"]
    assert redo.remuxed and redo.anchor.sha256 == old.anchor.sha256
    assert redo.anchor.path.read_bytes() == old.anchor.path.read_bytes()
    kept, original = decoded(redo.action_path)[CUT:], decoded(old.action_path)[CUT:]
    assert len(kept) == len(original) == recipe.REDO_TAIL_FRAMES
    assert all(np.array_equal(a, b) for a, b in zip(kept, original))


@pytest.mark.skipif(SKIP is not None, reason=SKIP or "")
def test_an_export_after_a_body_redo_plays_the_active_takes_with_the_seams_frame_exact(tmp_path, takes) -> None:
    from i_am_the_director_now.media.export import ExportClip, join_clips

    third = encode(tmp_path / "third.mp4", 4)
    spliced = tmp_path / "second-redo.mp4"
    redo_splice.splice_tail(takes["new"], takes["old"], spliced, CUT)

    def clip(path: Path, revision: int) -> ExportClip:
        return ExportClip(path.stem, revision, path, N, FPS, path.stat().st_size)

    first = encode(tmp_path / "first.mp4", 5)
    before = join_clips(TOOLS, [clip(first, 1), clip(takes["old"], 2), clip(third, 3)], tmp_path / "before.mp4")
    after = join_clips(TOOLS, [clip(first, 1), clip(spliced, 4), clip(third, 3)], tmp_path / "after.mp4")
    assert before.frames == after.frames == 3 * N and after.video == "copy"
    a, b = decoded(tmp_path / "before.mp4"), decoded(tmp_path / "after.mp4")
    assert len(a) == len(b) == 3 * N
    new = decoded(takes["new"])
    # Segment 2 is the new take: its body is the new render ...
    assert all(np.array_equal(x, y) for x, y in zip(b[N : N + CUT], new[:CUT]))
    # ... and from its kept tail through the join into segment 3 nothing changed, frame for frame.
    assert all(np.array_equal(x, y) for x, y in zip(b[N + CUT :], a[N + CUT :]))
    # The first segment and its join into segment 2 (the same start) are untouched too.
    assert all(np.array_equal(x, y) for x, y in zip(b[:N], a[:N]))
