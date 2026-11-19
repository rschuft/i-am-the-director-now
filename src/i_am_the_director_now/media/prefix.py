"""Which motion prefix a continuation gets (post-S13 D5 video extend; post-S13 E: the action tail).

A continuation is conditioned on the frames that played just before its first frame: the tail of
the previous segment's published ACTION, whose exact last frame is the committed anchor.
:func:`choose_motion_prefix` names those frames for the worker
(:class:`~i_am_the_director_now.inference.protocol.MotionPrefix`) and otherwise says why the
continuation starts from the anchor alone:

* the head bundle holds no action (an image-only scene's opening anchor);
* the head bundle, its action part or its action file is missing or does not verify (media that
  was reclaimed, a damaged file);
* the action is shorter than the prefix, or its last frame is not this anchor.

A bundle written by an older build (action + idle) qualifies: only its action is read. The
decision is recorded per revision (``SessionRecord.conditioning``).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from i_am_the_director_now.inference import recipe
from i_am_the_director_now.inference.protocol import MotionPrefix, ProtocolError
from i_am_the_director_now.media.bundle import READY_MANIFEST, BundleError, read_part_manifest

ACTION_TAIL = "action_tail"
MODE_PREFIX = "motion_prefix"
MODE_FIRST_FRAME = "first_frame"
_ACTION_FILE = "action.mp4"


@dataclass(frozen=True)
class PrefixChoice:
    """The motion prefix to send (``None``: the anchor alone) and the record of why."""

    prefix: MotionPrefix | None
    record: dict[str, Any]


def first_frame(image: str, reason: str) -> PrefixChoice:
    return PrefixChoice(None, {"mode": MODE_FIRST_FRAME, "image": image, "reason": reason})


def _action_frames(action: dict[str, Any]) -> int | None:
    """The packaged action's decoded frame count, as its part manifest measured it."""
    frames = (((action.get("media") or {}).get("action") or {}).get("video") or {}).get("frames")
    return frames if isinstance(frames, int) and not isinstance(frames, bool) else None


def choose_motion_prefix(anchor: Path, anchor_sha256: str, frames: int = recipe.MOTION_PREFIX_FRAMES) -> PrefixChoice:
    """The head action's last ``frames`` frames before its anchor, when they verify.

    ``anchor`` is the committed head anchor as dispatched (inside its published bundle) and
    ``anchor_sha256`` its identity. ``frames == 0`` disables the prefix.
    """
    if frames == 0:
        return first_frame("anchor", "motion prefix disabled")
    bundle = Path(os.path.realpath(anchor)).parent
    if not (bundle / READY_MANIFEST).is_file():
        return first_frame("anchor", "the anchor is not inside a published bundle")
    try:
        action = read_part_manifest(bundle, "action")  # verifies the action part and its files
    except (BundleError, OSError) as exc:
        return first_frame("anchor", f"the head bundle's action does not verify: {exc}"[:300])
    if action is None:
        return first_frame("anchor", "the head bundle has no action (an image-only scene's opening)")
    if (action.get("anchor") or {}).get("sha256") != anchor_sha256:
        return first_frame("anchor", "the head action does not end on this anchor")
    if _ACTION_FILE not in (action.get("files") or {}):
        return first_frame("anchor", "the head action part lists no action.mp4")
    total = _action_frames(action)
    if total is None or total < frames + 1:
        return first_frame("anchor", f"the head action has {total} frames, fewer than the {frames + 1}-frame prefix")
    try:
        # The last ``frames`` frames before the anchor; the anchor (its last frame) completes the clip.
        prefix = MotionPrefix(os.path.realpath(bundle / _ACTION_FILE), total - frames - 1, frames,
                              recipe.MOTION_PREFIX_STRENGTH)  # fmt: skip
        recipe.check_motion_prefix_frames(frames, recipe.CONTINUATION_RENDER_FRAMES)
    except (ProtocolError, ValueError) as exc:
        return first_frame("anchor", f"no usable motion prefix: {exc}"[:300])
    record = {"mode": MODE_PREFIX, "image": "anchor", "source": ACTION_TAIL, "frames": frames,
              "start_frame": prefix.start_frame, "action_frames": total, "bundle_id": bundle.name}  # fmt: skip
    return PrefixChoice(prefix, record)
