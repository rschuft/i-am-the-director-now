"""The render-engine interface the GPU worker drives (torch-free).

Two engines implement it: ``ltx_adapter.LtxAdapter`` (the real pinned DistilledPipeline,
the only torch/LTX importer) and ``fake_pipeline.FakePipeline`` (tests only). Engines raise
:class:`WorkerFailure` subclasses; the worker maps them to protocol ``error`` codes.
"""

from __future__ import annotations

import ctypes
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from i_am_the_director_now.inference.protocol import DeviceInfo, RenderRequest

class ProgressFn(Protocol):
    """Reports that a job entered ``phase``; in ``diffusion`` optionally ``step`` of ``steps`` done."""

    def __call__(self, phase: str, step: int | None = None, steps: int | None = None) -> None: ...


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


class RenderCancelled(WorkerFailure):
    """W47: the render was stopped by a ``cancel`` at one of its check points (the worker's progress callback raises
    it); never fatal: the engine keeps its models and serves the next request."""

    code = "CANCELLED"


class HostMemoryShort(WorkerFailure):
    """W56: Windows refused host memory for a model's weights while the worker filled them (page-locking failed, or the
    commit limit was reached): the computer's memory ran short. Fatal: the worker exits, so everything it filled goes
    back to the computer (a half-filled worker would keep holding it); the app's check before the fill
    (``host_memory``) refuses such a load in plain words, so this is the race where memory ran short after it."""

    code = "HOST_MEMORY"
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
    splice: dict | None = None  # the pinned tail's splice report (only for a request with ``tail``)


class Engine(Protocol):
    model_bundle_id: str
    fake: bool
    device: DeviceInfo | None
    load_ms: float
    load_count: int
    cuda_init_count: int

    def render(self, request: RenderRequest, output_dir: Path, progress: ProgressFn) -> RenderResult: ...

    def predict_length(self, prompt: str, fps: int) -> LengthPrediction: ...

    def release_parts(self) -> tuple[int, int]:
        """W57: drop the optional parts' page-locked weights and run lean from now on; the host bytes dropped and those
        still retained."""
        ...

    def close(self) -> None: ...


@dataclass(frozen=True)
class LengthPrediction:
    """The duration head's raw prediction for one prompt (``seconds``), or why there is none."""

    seconds: float | None
    failure: str | None
    head: str | None  # the head file's identity, name@sha256[:12] (None: no head loaded)
    ms: float = 0.0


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


# --- host memory telemetry (Windows; empty elsewhere) --------------------------------------


class _MemoryCountersEx(ctypes.Structure):
    _fields_ = [*_MemoryCounters._fields_, ("PrivateUsage", ctypes.c_size_t)]


class _MemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def host_memory() -> dict[str, int]:
    """This process's and the system's memory, in bytes (the worker logs it per phase).

    ``ws``/``ws_peak``: working set; ``private``: private commit (excludes the pagefile-backed
    sections the Windows ``host_bytes`` shim maps); ``avail_phys``/``total_phys``: system RAM;
    ``commit``/``commit_limit``: system commit charge and limit (RAM + pagefile), which the
    shim's sections are charged against.
    """
    handle = _current_process()
    if handle is None:
        return {}
    result: dict[str, int] = {}
    counters = _MemoryCountersEx()
    counters.cb = ctypes.sizeof(_MemoryCountersEx)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    psapi.GetProcessMemoryInfo.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong)
    if psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
        result.update(
            ws=int(counters.WorkingSetSize), ws_peak=int(counters.PeakWorkingSetSize), private=int(counters.PrivateUsage)
        )
    status = _MemoryStatusEx()
    status.dwLength = ctypes.sizeof(_MemoryStatusEx)
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GlobalMemoryStatusEx.argtypes = (ctypes.c_void_p,)
    if k32.GlobalMemoryStatusEx(ctypes.byref(status)):
        result.update(
            avail_phys=int(status.ullAvailPhys),
            total_phys=int(status.ullTotalPhys),
            commit=int(status.ullTotalPageFile - status.ullAvailPageFile),
            commit_limit=int(status.ullTotalPageFile),
        )
    return result
