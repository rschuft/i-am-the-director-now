"""Post-S13 R1, the recipe and the worker protocol of a body redo's pinned-tail render (pure)."""

import json

import pytest

from i_am_the_director_now.inference import protocol, recipe
from i_am_the_director_now.inference.protocol import (
    Complete,
    MotionPrefix,
    PinnedTail,
    ProtocolError,
    RenderRequest,
    decode_server_message,
    decode_worker_message,
    encode,
)

BUNDLE = "ltx-2.5@0123456789ab"
OUT = r"D:\media\staging\e0001-r000009-action"
ANCHOR = r"D:\media\published\e0001-r000002-action\anchor.png"
PREV = r"D:\media\published\e0001-r000002-action\action.mp4"
OLD = r"D:\media\published\e0001-r000003-action\action.mp4"


def tail(**over) -> PinnedTail:
    fields = dict(path=OLD, start_frame=recipe.REDO_TAIL_START, frames=recipe.REDO_TAIL_FRAMES,
                  strength=recipe.REDO_TAIL_STRENGTH)  # fmt: skip
    fields.update(over)
    return PinnedTail(**fields)


def request(**kw) -> RenderRequest:
    prefix = MotionPrefix(PREV, recipe.SEGMENT_FRAMES - recipe.MOTION_PREFIX_FRAMES - 1, recipe.MOTION_PREFIX_FRAMES, 1.0)
    base = dict(anchor_path=ANCHOR, prefix=prefix, job_id="e0001-r000009-action", revision=9, model_bundle_id=BUNDLE,
                prompt="She sets the plates down slowly.", seed=7, output_dir=OUT, width=768, height=448)  # fmt: skip
    base.update(kw)
    return RenderRequest.continuation(**base)


def test_the_recipe_pins_the_last_25_published_frames_at_their_own_render_frames() -> None:
    assert recipe.REDO_TAIL_FRAMES == recipe.MOTION_PREFIX_FRAMES + 1 == 25
    assert recipe.REDO_TAIL_START == recipe.SEGMENT_FRAMES - 25 == 263
    # A continuation renders 313 frames: the published frames are render frames 25..312.
    assert recipe.redo_tail_frame_indices(313, recipe.MOTION_PREFIX_FRAMES) == tuple(range(288, 313))
    # A seeded opening renders 289 frames and drops the last: the published frames are render frames 0..287.
    assert recipe.redo_tail_frame_indices(289, None) == tuple(range(263, 288))
    with pytest.raises(ValueError):
        recipe.redo_tail_frame_indices(280, None)


def test_a_pinned_tail_request_round_trips_and_names_its_guide_frames() -> None:
    req = request(tail=tail())
    assert req.tail_frame_indices == tuple(range(288, 313)) and req.output_frames == recipe.SEGMENT_FRAMES
    line = encode(req)
    data = json.loads(line)
    assert data["tail"] == {"path": OLD, "start_frame": 263, "frames": 25, "strength": 1.0}
    assert decode_server_message(line) == req
    opening = RenderRequest.seeded_opening(image_path=ANCHOR, job_id="e0001-r000009-opening", revision=9,
                                           model_bundle_id=BUNDLE, prompt="He laughs.", seed=1, output_dir=OUT,
                                           width=768, height=448, tail=tail())  # fmt: skip
    assert opening.tail_frame_indices == tuple(range(263, 288))


def test_without_a_tail_the_request_is_byte_for_byte_the_earlier_one() -> None:
    plain = encode(request())
    assert b'"tail"' not in plain and decode_server_message(plain).tail is None


@pytest.mark.parametrize("over", [dict(frames=24), dict(strength=0.9),
                                  dict(path=r"D:\media\published\x\anchor.png")])  # fmt: skip
def test_the_tail_is_recipe_locked(over) -> None:
    with pytest.raises(ProtocolError):
        tail(**over)


def test_the_tail_starts_at_its_segments_own_last_25_frames() -> None:
    # Post-S13 D6: the start is the segment length's own (288 - 25 = 263 for this pre-D6 request).
    with pytest.raises(ProtocolError, match="starts at frame 263"):
        request(tail=tail(start_frame=262))


def test_a_pinned_tail_is_not_combined_with_the_end_frame_hold() -> None:
    with pytest.raises(ProtocolError, match="end-frame hold"):
        request(tail=tail(), end_still_path=r"D:\media\holds\x\end-still.png")
    data = json.loads(encode(request(tail=tail())))
    data["tail"] = None
    with pytest.raises(ProtocolError):
        decode_server_message(json.dumps(data))


def test_complete_carries_the_splice_report_only_for_a_tail() -> None:
    fields = dict(job_id="j", revision=9, mode="continuation", model_bundle_id=BUNDLE, media_path=OUT + r"\render.mp4",
                  media_format=protocol.MEDIA_FORMAT_MP4, width=768, height=448, stage1_width=384, stage1_height=224,
                  fps=24, frames=288, has_audio=True, audio_sample_rate=48000, duration_s=12.0,
                  timings={k: 1.0 for k in protocol.TIMING_KEYS}, peak_vram_bytes=1, peak_vram_reserved_bytes=1,
                  vram_allocated_after_bytes=0, vram_reserved_after_bytes=0, host_rss_bytes=1, io_read_bytes=0,
                  worker_pid=1, load_count=1, cuda_init_count=1, jobs_completed=1)  # fmt: skip
    plain = encode(Complete(**fields))
    assert b'"splice"' not in plain
    spliced = Complete(**fields, splice={"body_frames": 263, "tail_frames": 25})
    assert decode_worker_message(encode(spliced)).splice == {"body_frames": 263, "tail_frames": 25}
