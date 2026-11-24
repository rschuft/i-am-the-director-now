"""The GPU hand-off to a training (post-S13 C2a): what is measured, and what must be free, before the trainer loads.

The Owner's rule (2026-11-24): "before training, we should be unloading vram where possible". The job stops the LTX
worker and releases klein (and refuses to start beside a reference sheet's image-model child); this module measures
host RAM and VRAM before and after that stop, and checks what is left against what the trainer needs. The driver checks
the same needs again inside the trainer's own process, before each phase loads anything (``driver.check_handoff``).

* Host RAM: ``GlobalMemoryStatusEx`` available physical memory (Windows; None elsewhere).
* VRAM: ``nvidia-smi --query-gpu=memory.used,memory.total`` of GPU 0 (the NVIDIA driver's own tool, which the doctor
  already uses); None when it cannot be read, and then only the driver's in-process check (torch) decides.

Needs (``recipe.HANDOFF_VRAM_FREE_GIB`` / ``HANDOFF_HOST_FREE_GIB``) come from the trainer's measured peaks; see the
recipe. Nothing here kills or waits for anything: the job decides.
"""

from __future__ import annotations

import ctypes
import subprocess
import sys
from collections.abc import Callable
from typing import Any

GIB = float(1 << 30)
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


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
    return round(status.ullAvailPhys / GIB, 2)


def gpu_memory_gib(run: Callable[..., Any] = subprocess.run) -> tuple[float, float] | None:
    """``(used, total)`` GiB of GPU 0 as the driver reports it, or None when it cannot be read."""
    try:
        done = run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                   capture_output=True, text=True, timeout=15, creationflags=_NO_WINDOW, check=False)  # fmt: skip
        used, total = (float(x) for x in done.stdout.strip().splitlines()[0].split(","))
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None
    return round(used / 1024.0, 2), round(total / 1024.0, 2)


def measure(*, host: Callable[[], float | None] = host_available_gib,
            gpu: Callable[[], tuple[float, float] | None] = gpu_memory_gib) -> dict[str, float | None]:  # fmt: skip
    """Host available, VRAM used / total / free (GiB) now; a value that cannot be read is None."""
    vram = gpu()
    used, total = vram if vram is not None else (None, None)
    return {"host_avail_gib": host(), "vram_used_gib": used, "vram_total_gib": total,
            "vram_free_gib": None if vram is None else round(total - used, 2)}  # fmt: skip


def freed(before: dict[str, Any], after: dict[str, Any]) -> dict[str, float | None]:
    """What the stop gave back: host RAM and VRAM (GiB; None when either side was not measured)."""

    def diff(key: str, sign: float) -> float | None:
        a, b = before.get(key), after.get(key)
        return None if a is None or b is None else round(sign * (b - a), 2)

    return {"host_gib": diff("host_avail_gib", 1.0), "vram_gib": diff("vram_used_gib", -1.0)}


def shortfall(after: dict[str, Any], need_vram_gib: float, need_host_gib: float) -> str | None:
    """Why the trainer cannot load beside what is left (user-facing), or None. Unmeasured values pass here (the
    driver's own check inside the trainer process measures them again)."""
    problems = []
    free = after.get("vram_free_gib")
    if free is not None and free < need_vram_gib:
        problems.append(f"the GPU has {free:.1f} GiB free of {after.get('vram_total_gib') or 0:.1f} GiB after the "
                        f"video model stopped; training needs {need_vram_gib:.0f} GiB (close other programs that use "
                        "the GPU)")  # fmt: skip
    host = after.get("host_avail_gib")
    if host is not None and host < need_host_gib:
        problems.append(f"{host:.1f} GiB of RAM is available; training needs {need_host_gib:.0f} GiB (close other "
                        "programs)")  # fmt: skip
    return "; ".join(problems) or None
