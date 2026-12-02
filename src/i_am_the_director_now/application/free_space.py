"""New media stops at a free-space margin of the drive that holds the media tree (W85, ADR 0011).

The Owner (2026-12-02): "When you are at the cap, stop creating new segments, do not remove the beginning of the
movie." Then, asked what should bound it: "Disk space only". So the app never removes a scene's media by itself
(``media/gc.py``); instead, work that writes new media - a direction's render, a redo, a Retry, a scene start, the
storyboard's video - is refused in plain words while the drive would be left with less than :data:`MARGIN_BYTES`
free, and nothing of it starts. The runtime checks it at submission, again before each render starts (a direction
that waited while the drive filled never reaches the GPU) and before each publish (:func:`publish_short`: a segment
that would leave the drive below :data:`FLOOR_BYTES` is not kept; the scene stays as it was and its staging is a
leftover the reclaimer removes).

The margin, from evidence (W85; no GPU work, FFmpeg only):

* **The largest segment the app can write**, :data:`LARGEST_SEGMENT_BYTES`. The largest size is 1536x896
  (``recipe.SIZES``) and the longest render 481 frames, published as at most 480 (20 s at 24 FPS). Its video is
  upstream ``encode_video``'s libx264 ``crf 19``/``veryfast`` yuv420p with AAC (``media/package.py``). The worst case
  for that encoder is noise, which does not compress: 480 frames of random 1536x896 pixels with 20 s of white-noise
  audio at 192 kb/s came to 496,772,360 bytes (473.8 MiB). While a segment is made, its staging holds that file twice
  (the worker's ``render.mp4`` and the packaged ``action.mp4`` before the source is removed; a body redo's splice also
  writes a second file), its ``anchor.png`` (about the raw 1536x896 RGB frame at most, 3.9 MiB) and, for a body redo,
  the kept tail's 25 PNG guides (about 98.4 MiB at most): 1,050 MiB in all. Rounded up to 1.25 GiB for what else a job writes
  (manifests, a normalized starting picture of at most 2048 px, a keyframe).
* **A fixed floor**, :data:`FLOOR_BYTES`: the 1 GiB the model downloads already keep free beyond what they write
  (``models.downloader.DISK_MARGIN_BYTES``), for the database, the logs and the rest of the PC.

So a new segment needs 2.25 GiB free (2.4 GB), and a made segment is kept while the drive keeps 1 GiB (1.1 GB).
A free space that cannot be read stops nothing (as the memory checks): the check is a guard against filling the drive,
never a gate on the reading itself.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

from i_am_the_director_now.domain.coordinator import SubmissionRejected
from i_am_the_director_now.models.downloader import DISK_MARGIN_BYTES

FLOOR_BYTES = DISK_MARGIN_BYTES  # 1 GiB, as the downloads keep
LARGEST_SEGMENT_BYTES = 5 * (1 << 30) // 4  # 1.25 GiB: the derivation is in the module's text
MARGIN_BYTES = LARGEST_SEGMENT_BYTES + FLOOR_BYTES  # 2.25 GiB
STORAGE_PLACE = "Delete scenes in Settings > Storage to make room"


class DiskSpaceLow(SubmissionRejected):
    """New media refused (or a made segment not kept) because the drive is short of free space: its words say how much
    is free, what is needed and where to make room."""


def size_text(n: int) -> str:
    """Decimal units, as the download questions show a drive's free space: ``412.3 GB``, ``500 MB``."""
    from i_am_the_director_now.models.downloads import size_text as text

    return text(n)


def drive_of(path: Path | str) -> str:
    """The drive that holds ``path`` as the page names it (``D:``), else the path's anchor."""
    p = Path(path)
    return p.drive or p.anchor or str(p)


def free_bytes(root: Path | str, disk_free: Callable[[Path], int]) -> int | None:
    """The free bytes of the drive that holds ``root`` (None: they cannot be read)."""
    try:
        return int(disk_free(Path(root)))
    except (OSError, ValueError):
        return None


def refusal(root: Path | str, disk_free: Callable[[Path], int]) -> DiskSpaceLow | None:
    """Why new media cannot be written now (the drive would keep less than :data:`MARGIN_BYTES`), else None."""
    free = free_bytes(root, disk_free)
    if free is None or free >= MARGIN_BYTES:
        return None
    return DiskSpaceLow(f"Only {size_text(free)} is free on {drive_of(root)}, and a new segment needs "
                        f"{size_text(MARGIN_BYTES)} free. {STORAGE_PLACE}.")  # fmt: skip


def publish_short(root: Path | str, disk_free: Callable[[Path], int]) -> DiskSpaceLow | None:
    """Why a made segment is not kept (its files are written: the drive keeps less than :data:`FLOOR_BYTES`), else
    None."""
    free = free_bytes(root, disk_free)
    if free is None or free >= FLOOR_BYTES:
        return None
    return DiskSpaceLow(f"This segment was not kept: only {size_text(free)} was left free on {drive_of(root)}, and "
                        f"the app keeps {size_text(FLOOR_BYTES)} free. {STORAGE_PLACE}, then make it again.")  # fmt: skip


def status(root: Path | str, disk_free: Callable[[Path], int]) -> dict[str, Any]:
    """Settings > Storage's line: the drive's free space and where new segments stop (``free_bytes`` None: it cannot
    be read, and the line says nothing of it)."""
    drive, free = drive_of(root), free_bytes(root, disk_free)
    low = free is not None and free < MARGIN_BYTES
    if free is None:
        text = f"New segments stop when less than {size_text(MARGIN_BYTES)} is free on {drive}."
    elif low:
        text = (f"{drive} has {size_text(free)} free, less than the {size_text(MARGIN_BYTES)} new segments need: "
                "delete scenes to make room.")  # fmt: skip
    else:
        text = (f"{drive} has {size_text(free)} free. New segments stop when less than {size_text(MARGIN_BYTES)} is "
                "free: delete scenes to make room.")  # fmt: skip
    return {"drive": drive, "free_bytes": free, "margin_bytes": MARGIN_BYTES, "low": low, "text": text}


def disk_free_bytes(path: Path) -> int:
    """The free bytes of the drive that holds ``path`` (the runtime's default ``disk_free``)."""
    import shutil

    return shutil.disk_usage(os.fspath(path)).free
