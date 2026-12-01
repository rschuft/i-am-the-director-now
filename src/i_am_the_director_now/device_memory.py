"""The graphics card's memory now, device-wide (ADR 0031): what every decision about other processes' memory reads.

On the reference PC (Windows, WDDM) ``torch.cuda.mem_get_info`` leaves out what other processes hold (W61: 4 GiB held by
another process, and the idle video worker's 2.5 GiB, changed it by nothing), so it must not decide what fits beside
them. nvidia-smi's ``memory.free`` counts every process, and also leaves out the driver's own reserve (0.41 GiB here,
which total minus ``memory.used`` would count as free). It needs no CUDA context, so a process can read it before it has
one of its own, and the app, which never imports torch, reads the same figure.

**The right GPU.** The app's processes use CUDA's device 0. With one GPU that is the one nvidia-smi lists. With more,
CUDA orders devices its own way (and follows ``CUDA_VISIBLE_DEVICES``), so device 0's UUID is asked of the NVIDIA
driver's ``nvcuda.dll`` (no context is made) and matched; no match is an unreadable card (None). The doctor describes
the same card by the same match (:func:`device_0`). Standard library only.
"""

from __future__ import annotations

import ctypes
import logging
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

_log = logging.getLogger("i_am_the_director_now.device_memory")

# A process's CUDA context on the card (GiB), which torch's allocator limit does not count: the image child's card use
# minus what torch reserved (W51 10.36 - 9.74 and 19.83 - 19.22; W60's whole and offloaded loads and edits 0.61-0.62).
CUDA_CONTEXT_GIB = 0.62
QUERY = "--query-gpu=uuid,memory.free,memory.total"
TIMEOUT_S = 15.0  # a ceiling on nvidia-smi's answer, not an estimate
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


@dataclass(frozen=True)
class Card:
    """The card's memory now (GiB): ``free_gib`` for any process, of ``total_gib``."""

    free_gib: float
    total_gib: float


def cuda_uuid() -> str | None:
    """The UUID of this process's CUDA device 0 as nvidia-smi writes it, or None when the driver does not say."""
    try:
        cuda: Any = ctypes.WinDLL("nvcuda.dll") if sys.platform == "win32" else ctypes.CDLL("libcuda.so.1")
        device, raw = ctypes.c_int(), (ctypes.c_ubyte * 16)()
        if cuda.cuInit(0) or cuda.cuDeviceGet(ctypes.byref(device), 0) or cuda.cuDeviceGetUuid(ctypes.byref(raw), device):
            return None
    except (OSError, AttributeError):
        return None
    x = bytes(raw).hex()
    return f"GPU-{x[:8]}-{x[8:12]}-{x[12:16]}-{x[16:20]}-{x[20:]}"


def device_0(uuids: Sequence[str], uuid: Callable[[], str | None] | None = None) -> int | None:
    """Which of nvidia-smi's GPUs (their ``uuids``, in its order) CUDA's device 0 is: the only one, or the one whose UUID
    the NVIDIA driver names (``uuid``, default :func:`cuda_uuid`); None when it matches none."""
    if len(uuids) == 1:
        return 0
    mine = (uuid or cuda_uuid)()
    found = [i for i, each in enumerate(uuids) if mine is not None and each.lower() == mine.lower()]
    return found[0] if len(found) == 1 else None


def read(run: Callable[..., Any] | None = None, uuid: Callable[[], str | None] | None = None) -> Card | None:
    """The memory of the card CUDA's device 0 is, or None when it cannot be read or not told apart."""
    try:
        done = (run or subprocess.run)(["nvidia-smi", QUERY, "--format=csv,noheader,nounits"], capture_output=True,
                                       text=True, timeout=TIMEOUT_S, creationflags=_NO_WINDOW, check=False)  # fmt: skip
        rows = [[x.strip() for x in line.split(",")] for line in (done.stdout or "").splitlines() if line.strip()]
        if done.returncode or not rows:
            return None
        mine = device_0([row[0] for row in rows], uuid)
        if mine is None:
            _log.warning("the graphics card's memory is not read: none of nvidia-smi's GPUs matches CUDA's device 0")
            return None
        _, free, total = rows[mine]
        card = Card(float(free) / 1024.0, float(total) / 1024.0)
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    return card if 0.0 <= card.free_gib <= card.total_gib else None  # also refuses NaN
