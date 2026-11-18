"""Which motion prefix a continuation gets (post-S13 D5: video extend; torch-free).

A continuation starts at the seam where the player leaves the head bundle's idle loop: the
player plays every action to its end, then that action's own idle, and starts a successor only
at an idle seam (web/src/playback/machine.ts). The frames that actually play just before the
seam are therefore the idle loop's last presented frames, and the frame that follows them is
the anchor (the idle's frame 0). :func:`choose_motion_prefix` names those frames for the
worker (:class:`~i_am_the_director_now.inference.protocol.MotionPrefix`) when they are real
scene motion, and otherwise says why the continuation is conditioned on the anchor alone:

* the head idle is the fallback zoom loop (``fallback_micromotion``): an image transform of the
  anchor, not scene motion, so it must never become a moving prefix (it would inject zoom);
* the head bundle, its idle part or its idle file is missing or does not verify (an old scene
  whose media was reclaimed, a bundle written by an older build, a damaged file);
* the idle is not the loop of this anchor, or is shorter than the prefix.

The decision is recorded per revision (``SessionRecord.conditioning``).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from i_am_the_director_now.inference import recipe
from i_am_the_director_now.inference.protocol import MotionPrefix, ProtocolError
from i_am_the_director_now.media.bundle import READY_MANIFEST, BundleError, read_part_manifest

IDLE_TAIL = "idle_tail"
MODE_PREFIX = "motion_prefix"
MODE_FIRST_FRAME = "first_frame"
_LTX_IDLE = "ltx"  # media.idle.SOURCE_LTX (not imported: idle.py imports the GPU client)
_IDLE_FILE = "idle.mp4"


@dataclass(frozen=True)
class PrefixChoice:
    """The motion prefix to send (``None``: the anchor alone) and the record of why."""

    prefix: MotionPrefix | None
    record: dict[str, Any]


def first_frame(image: str, reason: str) -> PrefixChoice:
    return PrefixChoice(None, {"mode": MODE_FIRST_FRAME, "image": image, "reason": reason})


def choose_motion_prefix(anchor: Path, anchor_sha256: str, frames: int = recipe.MOTION_PREFIX_FRAMES) -> PrefixChoice:
    """The head idle's last ``frames`` presented frames, when they are verified LTX scene motion.

    ``anchor`` is the committed head anchor as dispatched (inside its published bundle) and
    ``anchor_sha256`` its identity. ``frames == 0`` disables the prefix.
    """
    if frames == 0:
        return first_frame("anchor", "motion prefix disabled")
    bundle = Path(os.path.realpath(anchor)).parent
    if not (bundle / READY_MANIFEST).is_file():
        return first_frame("anchor", "the anchor is not inside a published bundle")
    try:
        idle = read_part_manifest(bundle, "idle")  # verifies the idle part and its files
    except (BundleError, OSError) as exc:
        return first_frame("anchor", f"the head bundle's idle does not verify: {exc}"[:300])
    if idle is None:
        return first_frame("anchor", "the head bundle has no idle part")
    source = idle.get("idle_source")
    if source != _LTX_IDLE:
        return first_frame("anchor", f"the head idle is {source or 'of unknown source'}, not scene motion")
    anchor_ref = idle.get("conditioning_anchor") or {}
    if anchor_ref.get("sha256") != anchor_sha256:
        return first_frame("anchor", "the head idle does not loop on this anchor")
    loop = idle.get("loop") or {}
    loop_frames = loop.get("frames")
    files = idle.get("files") or {}
    if _IDLE_FILE not in files:
        return first_frame("anchor", "the head idle part lists no idle.mp4")
    if not isinstance(loop_frames, int) or isinstance(loop_frames, bool) or loop_frames < frames:
        return first_frame("anchor", f"the head idle loop has {loop_frames} frames, fewer than the {frames}-frame prefix")
    try:
        prefix = MotionPrefix(os.path.realpath(bundle / _IDLE_FILE), loop_frames - frames, frames,
                              recipe.MOTION_PREFIX_STRENGTH)  # fmt: skip
        recipe.check_motion_prefix_frames(frames, recipe.ACTION_FRAMES)
    except (ProtocolError, ValueError) as exc:
        return first_frame("anchor", f"no usable motion prefix: {exc}"[:300])
    record = {"mode": MODE_PREFIX, "image": "anchor", "source": IDLE_TAIL, "frames": frames,
              "start_frame": prefix.start_frame, "bundle_id": bundle.name}  # fmt: skip
    return PrefixChoice(prefix, record)
