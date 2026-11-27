"""Whether a continuation gets the scene's reference guide (post-S13 D5c; torch-free).

A continuation sees the previous clip's tail (the motion prefix, :mod:`.prefix`) and its text. Both
carry whatever small appearance deviations the previous renders made, so without a further
reference those deviations compound along a chain. The scene's REFERENCE FRAME - the committed
anchor that opened the scene (A0), or the committed anchor of the revision that carried out the
latest requested appearance change - is therefore also sent as an out-of-clip upstream image guide
(``recipe.REFERENCE_GUIDE_*``). The coordinator decides which anchor that is; this module verifies
that its media still exists and is the committed image (it lives in a published bundle that the
runtime holds against reclaim), and otherwise says why the continuation renders without it (the
D5 conditioning). The decision is recorded per revision (``SessionRecord.conditioning["reference"]``).
"""

from __future__ import annotations

import hashlib
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from i_am_the_director_now.inference import recipe

MODE_GUIDE = "guide"
MODE_NONE = "none"


@dataclass(frozen=True)
class ReferenceChoice:
    """The reference image to send (``None``: no reference guide) and the record of why."""

    path: str | None
    record: dict[str, Any]


def no_reference(reason: str) -> ReferenceChoice:
    return ReferenceChoice(None, {"mode": MODE_NONE, "reason": reason})


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def choose_reference(path: str | None, sha256: str | None, anchor_id: str | None, revision: int | None,
                     note: str | None) -> ReferenceChoice:  # fmt: skip
    """The reference guide for a continuation, when its committed image is still there and verifies.

    ``path``/``sha256``/``anchor_id``/``revision`` describe the reference anchor the coordinator chose
    (``None`` path: none, with ``note`` saying why); ``note`` otherwise says which reference it is.
    """
    if not path:
        return no_reference(note or "no reference frame")
    real = Path(os.path.realpath(path))
    try:
        actual = _sha256(real)
    except OSError as exc:
        logging.getLogger(__name__).warning("reference frame %s: %s: %s", anchor_id, type(exc).__name__, exc)
        return no_reference("the scene's reference frame is missing")
    if actual != sha256:
        return no_reference("the scene's reference frame does not verify (its image changed)")
    record = {
        "mode": MODE_GUIDE, "anchor_id": anchor_id, "revision": revision, "sha256": sha256,
        "bundle_id": real.parent.name, "frame_idx": recipe.REFERENCE_GUIDE_FRAME_IDX,
        "strength": recipe.REFERENCE_GUIDE_STRENGTH, "basis": note,
    }  # fmt: skip
    return ReferenceChoice(str(real), record)
