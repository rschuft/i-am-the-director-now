"""The portrait's frame sampling on a real clip (post-S13 P1, ``cast/portrait.sample_frames``): real FFmpeg decodes every
4th frame from frame 8 on, each the exact frame of its index (a bar-coded synthetic clip: each frame's grey is its
number), and a clip without video is refused."""

from __future__ import annotations

import numpy as np
import pytest

from i_am_the_director_now.cast import portrait
from i_am_the_director_now.media.anchors import AnchorError

from .test_media_package import TOOLS, full_range_grey, make_av, pytestmark  # noqa: F401 - the module's skips

FRAMES = 41


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    root = tmp_path_factory.mktemp("portrait")
    return make_av(root / "portrait.mp4", size="128x72", frames=FRAMES, audio=True)


def test_every_fourth_frame_from_the_eighth_is_decoded_in_order(clip) -> None:
    frames = portrait.sample_frames(TOOLS, clip)
    assert [n for n, _ in frames] == list(range(8, FRAMES, 4))
    for n, image in frames:
        assert image.size == (128, 72) and image.mode == "RGB"
        assert abs(float(np.asarray(image).mean()) - full_range_grey(n)) < 3.0, n
    assert not list(clip.parent.glob("*.rgb"))  # the raw decode is removed


def test_a_clip_without_video_is_refused(tmp_path) -> None:
    from .test_media_package import ffmpeg

    audio = tmp_path / "audio.m4a"
    ffmpeg("-f", "lavfi", "-t", "0.5", "-i", "sine=frequency=440:sample_rate=48000", "-c:a", "aac", str(audio),
           cwd=tmp_path)  # fmt: skip
    with pytest.raises(AnchorError, match="no video stream"):
        portrait.sample_frames(TOOLS, audio)
