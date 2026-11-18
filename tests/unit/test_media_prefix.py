"""Motion prefix choice (post-S13 D5): the head idle's played tail when it is verified LTX scene motion."""

import hashlib
import os
from pathlib import Path

import pytest

from i_am_the_director_now.inference import recipe
from i_am_the_director_now.inference.protocol import MotionPrefix
from i_am_the_director_now.media.bundle import publish_bundle, stage_file_record, write_part_manifest
from i_am_the_director_now.media.prefix import MODE_FIRST_FRAME, MODE_PREFIX, choose_motion_prefix

ANCHOR_BYTES = b"\x89PNG\r\n\x1a\n anchor pixels"


def _publish(root: Path, bundle_id: str, *, source: str = "ltx", loop_frames: int = 48, anchor_sha: str | None = None,
             body: dict | None = None) -> Path:  # fmt: skip
    staging = root / "staging" / bundle_id
    staging.mkdir(parents=True)
    (staging / "anchor.png").write_bytes(ANCHOR_BYTES)
    (staging / "idle.mp4").write_bytes(b"idle loop " + bundle_id.encode())
    sha = hashlib.sha256(ANCHOR_BYTES).hexdigest()
    files = [stage_file_record(staging / "idle.mp4", "idle_video"), stage_file_record(staging / "anchor.png", "canonical_anchor")]
    idle_body = {"idle_source": source, "loop": {"frames": loop_frames},
                 "conditioning_anchor": {"file": "anchor.png", "sha256": anchor_sha or sha}}  # fmt: skip
    write_part_manifest(staging, "idle", files=files, anchor={"file": "anchor.png", "sha256": sha},
                        body=idle_body if body is None else body)  # fmt: skip
    return publish_bundle(staging, root / "published", bundle_id).path


SHA = hashlib.sha256(ANCHOR_BYTES).hexdigest()


def test_an_ltx_idle_tail_is_the_prefix(tmp_path) -> None:
    bundle = _publish(tmp_path, "e0001-r000002-action")
    choice = choose_motion_prefix(bundle / "anchor.png", SHA)
    frames = recipe.MOTION_PREFIX_FRAMES
    assert choice.prefix == MotionPrefix(os.path.realpath(bundle / "idle.mp4"), 48 - frames, frames, 1.0)
    assert choice.record == {"mode": MODE_PREFIX, "image": "anchor", "source": "idle_tail", "frames": frames,
                             "start_frame": 48 - frames, "bundle_id": "e0001-r000002-action"}  # fmt: skip
    assert choose_motion_prefix(bundle / "anchor.png", SHA, frames=48).prefix.start_frame == 0  # the whole loop


@pytest.mark.parametrize(
    ("kw", "reason"),
    [
        ({"source": "fallback_micromotion"}, "fallback_micromotion, not scene motion"),
        ({"body": {"loop": {"frames": 48}}}, "of unknown source"),  # an idle part without the field
        ({"anchor_sha": "0" * 64}, "does not loop on this anchor"),
        ({"loop_frames": 16}, "fewer than"),
    ],
)
def test_without_verified_scene_motion_the_anchor_alone_is_used(tmp_path, kw, reason) -> None:
    bundle = _publish(tmp_path, "e0001-r000003-action", **kw)
    choice = choose_motion_prefix(bundle / "anchor.png", SHA)
    assert choice.prefix is None and choice.record["mode"] == MODE_FIRST_FRAME and reason in choice.record["reason"]


def test_missing_or_damaged_media_falls_back_to_the_anchor(tmp_path) -> None:
    bundle = _publish(tmp_path, "e0001-r000004-action")
    (bundle / "idle.mp4").write_bytes(b"damaged")
    assert "does not verify" in choose_motion_prefix(bundle / "anchor.png", SHA).record["reason"]
    (bundle / "idle.mp4").unlink()  # reclaimed / deleted
    assert choose_motion_prefix(bundle / "anchor.png", SHA).prefix is None
    upload = tmp_path / "uploads" / "upload_0123456789abcdef.png"
    upload.parent.mkdir()
    upload.write_bytes(ANCHOR_BYTES)
    assert "not inside a published bundle" in choose_motion_prefix(upload, SHA).record["reason"]
    other = _publish(tmp_path, "e0001-r000005-action")
    (other / "idle.part.json").unlink()  # an idle-less bundle (never published that way, but never trusted)
    assert choose_motion_prefix(other / "anchor.png", SHA).record["reason"] == "the head bundle has no idle part"
    good = _publish(tmp_path, "e0001-r000006-action")
    assert choose_motion_prefix(good / "anchor.png", SHA, frames=0).record["reason"] == "motion prefix disabled"
