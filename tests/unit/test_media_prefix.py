"""Motion prefix choice (post-S13 E): the head action's tail, whenever it verifies."""

import hashlib
import os
from pathlib import Path

from i_am_the_director_now.inference import recipe
from i_am_the_director_now.inference.protocol import MotionPrefix
from i_am_the_director_now.media.bundle import publish_bundle, stage_file_record, write_part_manifest
from i_am_the_director_now.media.prefix import ACTION_TAIL, MODE_FIRST_FRAME, MODE_PREFIX, choose_motion_prefix

from .legacy_media import legacy_action_bundle, legacy_initial_idle_bundle

ANCHOR_BYTES = b"\x89PNG\r\n\x1a\n anchor pixels"
SHA = hashlib.sha256(ANCHOR_BYTES).hexdigest()


def _publish(root: Path, bundle_id: str, *, frames: int = 288, anchor_sha: str | None = None) -> Path:
    staging = root / "staging" / bundle_id
    staging.mkdir(parents=True)
    (staging / "anchor.png").write_bytes(ANCHOR_BYTES)
    (staging / "action.mp4").write_bytes(b"action frames " + bundle_id.encode())
    files = [stage_file_record(staging / "action.mp4", "action_video"), stage_file_record(staging / "anchor.png", "next_anchor")]
    body = {"media": {"action": {"video": {"frames": frames, "frame_rate": "24/1"}}}}
    write_part_manifest(staging, "action", files=files, anchor={"file": "anchor.png", "sha256": anchor_sha or SHA}, body=body)
    return publish_bundle(staging, root / "published", bundle_id).path


def test_the_head_action_tail_is_the_prefix(tmp_path) -> None:
    bundle = _publish(tmp_path, "e0001-r000002-action")
    choice = choose_motion_prefix(bundle / "anchor.png", SHA)
    frames = recipe.MOTION_PREFIX_FRAMES
    # The 24 frames before the anchor: the anchor itself (frame 287) completes the 25-frame clip.
    assert choice.prefix == MotionPrefix(os.path.realpath(bundle / "action.mp4"), 288 - 25, frames, 1.0)
    assert choice.record == {"mode": MODE_PREFIX, "image": "anchor", "source": ACTION_TAIL, "frames": frames,
                             "start_frame": 263, "action_frames": 288, "bundle_id": "e0001-r000002-action"}  # fmt: skip


def test_without_a_usable_action_tail_the_anchor_alone_is_used(tmp_path) -> None:
    other_anchor = choose_motion_prefix(_publish(tmp_path, "e0001-r000003-action") / "anchor.png", "0" * 64)
    assert other_anchor.prefix is None and "does not end on this anchor" in other_anchor.record["reason"]
    short = _publish(tmp_path, "e0001-r000005-action", frames=20)
    choice = choose_motion_prefix(short / "anchor.png", SHA)
    assert choice.prefix is None and choice.record["mode"] == MODE_FIRST_FRAME and "fewer than" in choice.record["reason"]


def test_missing_or_damaged_media_falls_back_to_the_anchor(tmp_path) -> None:
    bundle = _publish(tmp_path, "e0001-r000004-action")
    (bundle / "action.mp4").write_bytes(b"damaged")
    assert "does not verify" in choose_motion_prefix(bundle / "anchor.png", SHA).record["reason"]
    (bundle / "action.mp4").unlink()  # reclaimed / deleted
    assert choose_motion_prefix(bundle / "anchor.png", SHA).prefix is None
    upload = tmp_path / "uploads" / "upload_0123456789abcdef.png"
    upload.parent.mkdir()
    upload.write_bytes(ANCHOR_BYTES)
    assert "not inside a published bundle" in choose_motion_prefix(upload, SHA).record["reason"]
    good = _publish(tmp_path, "e0001-r000006-action")
    assert choose_motion_prefix(good / "anchor.png", SHA, frames=0).record["reason"] == "motion prefix disabled"


def test_a_bundle_of_an_earlier_build_continues_from_its_action_tail(tmp_path) -> None:
    old = legacy_action_bundle(tmp_path / "published", "e0001-r000002-action", anchor_bytes=ANCHOR_BYTES, frames=217)
    choice = choose_motion_prefix(old / "anchor.png", SHA)
    assert choice.prefix is not None and os.path.basename(choice.prefix.path) == "action.mp4"
    assert (choice.prefix.start_frame, choice.prefix.frames) == (217 - 25, recipe.MOTION_PREFIX_FRAMES)


def test_an_old_image_only_opening_has_no_action_tail(tmp_path) -> None:
    old = legacy_initial_idle_bundle(tmp_path / "published", "e0001-r000001-a0idle", anchor_bytes=ANCHOR_BYTES)
    choice = choose_motion_prefix(old / "anchor.png", SHA)
    assert choice.prefix is None and "no action" in choice.record["reason"]
