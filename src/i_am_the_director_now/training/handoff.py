"""What a training needs of this PC: the card itself, when Train is pressed, and what must be free at the GPU hand-off,
before the trainer loads.

**Train** (:func:`card_refusal`, asked before any model is downloaded or unloaded, and again when the download that Train
started has ended): a card whose whole memory is below the need can never hold the trainer, and one that cannot be read
may not. The doctor says the same from the same place (:func:`card_too_small`).

**The hand-off.** The Owner's rule (2026-11-24): "before training, we should be unloading vram where possible". Once the
GPU lane grants its hold, the job releases klein and stops the LTX worker (and refuses to start beside a process that is
left of a model or of another job's step, ADR 0031); this module measures host RAM and VRAM before and after that stop,
and checks what is left against what the trainer needs. The driver checks the same needs again inside the trainer's own
process, before each phase loads anything (``driver.check_handoff``).

* Host RAM: ``GlobalMemoryStatusEx`` available physical memory (Windows; None elsewhere).
* Commit (#72): what Windows can still commit, RAM plus the page file (``host_memory.read``; None elsewhere). A trainer
  takes much of it: Windows charges the card's memory to commit too. Unmeasured commit passes, as unmeasured RAM does.
* VRAM: the card's free memory device-wide (``device_memory.read``, ADR 0031; "used" is everything that is not free,
  the driver's reserve included); None when it cannot be read, which refuses the training (here and in the driver).

Needs (``recipe.HANDOFF_*`` for the video LoRA, ``picture_recipe.HANDOFF_*`` for the picture LoRA) come from the
trainers' measured peaks; see the recipes. What is measured is compared as it was read; only the words round it.
Nothing here kills or waits for anything: the job decides.
"""

from __future__ import annotations

import ctypes
import sys
from collections.abc import Callable
from typing import Any

from i_am_the_director_now import device_memory, host_memory
from i_am_the_director_now.training import recipe

GIB = float(1 << 30)
# ADR 0031: a training needs to know what is free, so a card that cannot be read refuses it (user-facing).
UNREADABLE_CARD = ("the graphics card's free memory could not be read, and training needs to know it; restart the "
                   "computer or update the NVIDIA driver, then try again")  # fmt: skip


CLOSE_GPU_PROGRAMS = " (close other programs that use the GPU)"


def read_card() -> device_memory.Card | None:
    """This PC's card now, read as the hand-off reads it. It can take 15 s: never with a lock held."""
    return device_memory.read()


def card_too_small(total_gib: float, need_gib: float = recipe.HANDOFF_VRAM_FREE_GIB, what: str = "an actor") -> str | None:
    """Why no training runs on a card with ``total_gib`` of memory (user-facing; the doctor says it too), or None.
    ``need_gib``, ``what``: another training's (the picture LoRA alone, ``picture_recipe``)."""
    if total_gib >= need_gib:
        return None
    return f"training {what} needs {host_memory.gb(need_gib)} GB of free video memory, so it cannot run on this card"


def card_refusal(card: device_memory.Card | None, need_gib: float = recipe.HANDOFF_VRAM_FREE_GIB,
                 what: str = "an actor") -> str | None:  # fmt: skip
    """Why no training runs on this PC's card, whatever is free on it now (user-facing), or None."""
    return UNREADABLE_CARD if card is None else card_too_small(card.total_gib, need_gib, what)


class _MemoryStatus(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong), ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong), ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]  # fmt: skip


def host_available_gib() -> float | None:
    if sys.platform != "win32":
        return None
    status = _MemoryStatus()
    status.dwLength = ctypes.sizeof(_MemoryStatus)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return None
    return status.ullAvailPhys / GIB


def commit_available_gib() -> float | None:
    """What Windows can still commit (RAM plus the page file, GiB) as ``GlobalMemoryStatusEx`` reads it
    (``ullAvailPageFile``), or None when it cannot be read (not Windows)."""
    if sys.platform != "win32":
        return None
    status = _MemoryStatus()
    status.dwLength = ctypes.sizeof(_MemoryStatus)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return None
    return status.ullAvailPageFile / GIB


def measure(*, host: Callable[[], float | None] = host_available_gib,
            gpu: Callable[[], device_memory.Card | None] = device_memory.read,
            commit: Callable[[], float | None] = commit_available_gib) -> dict[str, float | None]:  # fmt: skip
    """Host available, commit available, VRAM used / total / free (GiB) now; a value that cannot be read is None."""
    card = gpu()
    figures = {"host_avail_gib": host(), "commit_avail_gib": commit()}
    if card is None:
        return {**figures, "vram_used_gib": None, "vram_total_gib": None, "vram_free_gib": None}
    return {**figures, "vram_used_gib": card.total_gib - card.free_gib, "vram_total_gib": card.total_gib,
            "vram_free_gib": card.free_gib}


def freed(before: dict[str, Any], after: dict[str, Any]) -> dict[str, float | None]:
    """What the stop gave back: host RAM and VRAM (GiB; None when either side was not measured)."""

    def diff(key: str, sign: float) -> float | None:
        a, b = before.get(key), after.get(key)
        return None if a is None or b is None else round(sign * (b - a), 2)

    return {"host_gib": diff("host_avail_gib", 1.0), "vram_gib": diff("vram_used_gib", -1.0)}


def shortfall(after: dict[str, Any], need_vram_gib: float, need_host_gib: float,
              need_commit_gib: float | None = None) -> str | None:  # fmt: skip
    """Why the trainer cannot load beside what is left (user-facing), or None. A card that cannot be read refuses it
    (ADR 0031); unmeasured RAM or commit passes. The driver checks them again inside the trainer process."""
    problems = []
    free = after.get("vram_free_gib")
    if free is None:
        problems.append(UNREADABLE_CARD)
    elif free < need_vram_gib:
        problems.append(card_short_text(free, after.get("vram_total_gib") or 0.0, need_vram_gib,
                                        " after the video model stopped"))  # fmt: skip
    host = after.get("host_avail_gib")
    if host is not None and host < need_host_gib:
        problems.append(host_short_text(host, need_host_gib))
    commit = after.get("commit_avail_gib")
    if need_commit_gib is not None and commit is not None and commit < need_commit_gib:
        problems.append(commit_short_text(commit, need_commit_gib))
    return "; ".join(problems) or None


def card_short_text(free_gib: float, total_gib: float, need_gib: float, when: str = "") -> str:
    """Too little of the card is free for the trainer (here and in the driver). Closing other programs is no advice on a
    card whose whole memory is below the need."""
    free, need = host_memory.short_figures(free_gib, need_gib, "{:.1f}".format, "{:.0f}".format)
    advice = "" if 0.0 < total_gib < need_gib else CLOSE_GPU_PROGRAMS
    return f"the GPU has {free} GiB free of {total_gib:.1f} GiB{when}; training needs {need} GiB{advice}"


def host_short_text(avail_gib: float, need_gib: float) -> str:
    """Too little RAM is available for the trainer (here and in the driver)."""
    avail, need = host_memory.short_figures(avail_gib, need_gib, "{:.1f}".format, "{:.0f}".format)
    return f"{avail} GiB of RAM is available; training needs {need} GiB (close other programs)"


def commit_short_text(avail_gib: float, need_gib: float) -> str:
    """Windows cannot commit what the trainer needs (here and in the driver; #72)."""
    avail, need = host_memory.short_figures(max(0.0, avail_gib), need_gib, "{:.1f}".format, "{:.1f}".format)
    return (f"Windows can give {avail} GiB more memory (RAM plus page file); training needs {need} GiB (close other "
            f"programs, or let Windows size the page file: {host_memory.PAGE_FILE_SHORT})")  # fmt: skip
