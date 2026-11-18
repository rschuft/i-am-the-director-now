"""The render-engine interface the GPU worker drives (torch-free).

Two engines implement it: ``ltx_adapter.LtxAdapter`` (the real pinned DistilledPipeline,
the only torch/LTX importer) and ``fake_pipeline.FakePipeline`` (tests only). Engines raise
:class:`WorkerFailure` subclasses; the worker maps them to protocol ``error`` codes.
"""

from __future__ import annotations

import ctypes
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from i_am_the_director_now.inference.protocol import DeviceInfo, RenderRequest

ProgressFn = Callable[[str], None]


class WorkerFailure(Exception):
    """A failure with a protocol error code; ``fatal`` means the worker must exit."""

    code = "INTERNAL"
    fatal = False

    def __init__(self, message: str, *, code: str | None = None, fatal: bool | None = None) -> None:
        super().__init__(message)
        if code is not None:
            self.code = code
        if fatal is not None:
            self.fatal = fatal


class BadRequest(WorkerFailure):
    code = "BAD_REQUEST"


class RenderOOM(WorkerFailure):
    """CUDA ran out of memory; ``fatal`` is False when the context was verified usable after cleanup."""

    code = "OOM"


class FatalDevice(WorkerFailure):
    code = "CUDA_FATAL"
    fatal = True


class StartupFailure(WorkerFailure):
    """The engine could not become ready (bundle or device); always fatal."""

    fatal = True


@dataclass(frozen=True)
class RenderResult:
    media_path: Path
    media_format: str
    width: int
    height: int
    stage1_width: int
    stage1_height: int
    fps: int
    frames: int
    has_audio: bool
    audio_sample_rate: int
    duration_s: float
    conditioning_ms: float
    diffusion_ms: float
    decode_ms: float
    encode_ms: float
    peak_vram_bytes: int
    peak_vram_reserved_bytes: int
    vram_allocated_after_bytes: int
    vram_reserved_after_bytes: int


class Engine(Protocol):
    model_bundle_id: str
    fake: bool
    device: DeviceInfo | None
    load_ms: float
    load_count: int
    cuda_init_count: int

    def render(self, request: RenderRequest, output_dir: Path, progress: ProgressFn) -> RenderResult: ...

    def close(self) -> None: ...


# --- process counters (Windows; zeros elsewhere) ------------------------------------------


class _IoCounters(ctypes.Structure):
    _fields_ = [
        (name, ctypes.c_ulonglong)
        for name in (
            "ReadOperationCount",
            "WriteOperationCount",
            "OtherOperationCount",
            "ReadTransferCount",
            "WriteTransferCount",
            "OtherTransferCount",
        )
    ]


class _MemoryCounters(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def _current_process() -> int | None:
    if sys.platform != "win32":
        return None
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    return k32.GetCurrentProcess()


def io_read_bytes() -> int:
    """Total bytes this process has read through file/device I/O (Windows I/O counters)."""
    handle = _current_process()
    if handle is None:
        return 0
    counters = _IoCounters()
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetProcessIoCounters.argtypes = (ctypes.c_void_p, ctypes.POINTER(_IoCounters))
    if not k32.GetProcessIoCounters(handle, ctypes.byref(counters)):
        return 0
    return int(counters.ReadTransferCount)


def host_rss_bytes() -> int:
    """This process's working set (resident host memory)."""
    handle = _current_process()
    if handle is None:
        return 0
    counters = _MemoryCounters()
    counters.cb = ctypes.sizeof(_MemoryCounters)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    psapi.GetProcessMemoryInfo.argtypes = (ctypes.c_void_p, ctypes.POINTER(_MemoryCounters), ctypes.c_ulong)
    if not psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
        return 0
    return int(counters.WorkingSetSize)
