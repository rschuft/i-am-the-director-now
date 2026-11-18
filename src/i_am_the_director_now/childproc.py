"""Private child processes: windowless, bounded output, whole-tree termination.

Every managed child (the CPU llama.cpp director now, the GPU worker later) starts with
``CREATE_NO_WINDOW`` (never ``DETACHED_PROCESS``) and is placed in a Windows job object
created with ``JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE``. Terminating the job kills the child
and anything it spawned; if this Python process dies, Windows closes the job handle and
the tree dies with it, so no orphan keeps a port, a model or a GPU allocation.

Output is drained by one reader thread into a bounded in-memory tail and an optional
size-capped log file, so a chatty child can never block on a full pipe or grow memory.
"""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
import threading
from collections import deque
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import IO

CREATE_NO_WINDOW = 0x08000000
DETACHED_PROCESS = 0x00000008
BELOW_NORMAL_PRIORITY_CLASS = 0x00004000

# Interactive desktop work (FFmpeg, the browser, the GPU worker's host thread) must win
# over background scene interpretation on a contended CPU.
CHILD_CREATION_FLAGS = CREATE_NO_WINDOW | BELOW_NORMAL_PRIORITY_CLASS

_MAX_LINE_CHARS = 4000


class _Job:
    """A kill-on-close Windows job object (no-op on other platforms, for tests only)."""

    _KILL_ON_JOB_CLOSE = 0x00002000
    _EXTENDED_LIMIT_INFORMATION = 9
    _PROCESS_SET_QUOTA = 0x0100
    _PROCESS_TERMINATE = 0x0001

    def __init__(self) -> None:
        self._handle = None
        if sys.platform != "win32":
            return
        from ctypes import wintypes

        class IoCounters(ctypes.Structure):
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

        class BasicLimits(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD),
            ]

        class ExtendedLimits(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", BasicLimits),
                ("IoInfo", IoCounters),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateJobObjectW.restype = wintypes.HANDLE
        k32.CreateJobObjectW.argtypes = (ctypes.c_void_p, wintypes.LPCWSTR)
        k32.SetInformationJobObject.argtypes = (wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD)
        k32.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
        k32.TerminateJobObject.argtypes = (wintypes.HANDLE, wintypes.UINT)
        k32.OpenProcess.restype = wintypes.HANDLE
        k32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        k32.CloseHandle.argtypes = (wintypes.HANDLE,)
        self._k32 = k32

        handle = k32.CreateJobObjectW(None, None)
        if not handle:
            raise ctypes.WinError(ctypes.get_last_error())
        info = ExtendedLimits()
        info.BasicLimitInformation.LimitFlags = self._KILL_ON_JOB_CLOSE
        if not k32.SetInformationJobObject(
            handle, self._EXTENDED_LIMIT_INFORMATION, ctypes.byref(info), ctypes.sizeof(info)
        ):
            err = ctypes.get_last_error()
            k32.CloseHandle(handle)
            raise ctypes.WinError(err)
        self._handle = handle

    def assign(self, pid: int) -> None:
        if self._handle is None:
            return
        proc = self._k32.OpenProcess(self._PROCESS_SET_QUOTA | self._PROCESS_TERMINATE, False, pid)
        if not proc:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            if not self._k32.AssignProcessToJobObject(self._handle, proc):
                raise ctypes.WinError(ctypes.get_last_error())
        finally:
            self._k32.CloseHandle(proc)

    def terminate(self) -> None:
        if self._handle is not None:
            self._k32.TerminateJobObject(self._handle, 1)

    def close(self) -> None:
        if self._handle is not None:
            self._k32.CloseHandle(self._handle)
            self._handle = None


class OutputTail:
    """Bounded consumer of a child's merged stdout/stderr."""

    def __init__(self, max_lines: int = 400, log_file: Path | None = None, log_cap_bytes: int = 4 << 20):
        self._lines: deque[str] = deque(maxlen=max_lines)
        self._lock = threading.Lock()
        self._log_file = log_file
        self._log_cap = log_cap_bytes
        self._log_written = 0

    def consume(self, stream: IO[bytes]) -> None:
        log = None
        if self._log_file is not None:
            self._log_file.parent.mkdir(parents=True, exist_ok=True)
            log = open(self._log_file, "wb")  # noqa: SIM115 - closed in finally
        try:
            for raw in iter(stream.readline, b""):
                line = raw.decode("utf-8", errors="replace").rstrip("\r\n")[:_MAX_LINE_CHARS]
                with self._lock:
                    self._lines.append(line)
                if log is not None and self._log_written < self._log_cap:
                    data = (line + "\n").encode("utf-8")
                    log.write(data)
                    log.flush()
                    self._log_written += len(data)
        finally:
            if log is not None:
                log.close()

    def lines(self) -> list[str]:
        with self._lock:
            return list(self._lines)


class ManagedChild:
    """One windowless child process in its own kill-on-close job, output drained.

    By default stdout and stderr are merged into the drained tail and stdin is closed.
    With ``protocol_pipes=True`` (the GPU worker) stdin and stdout are pipes owned by the
    caller (``stdin`` / ``stdout``) and only stderr, the child's log, is drained.
    """

    def __init__(
        self,
        args: Sequence[str],
        *,
        env: Mapping[str, str],
        cwd: Path,
        log_file: Path | None = None,
        tail_lines: int = 400,
        protocol_pipes: bool = False,
    ) -> None:
        self.output = OutputTail(tail_lines, log_file)
        self._job = _Job()
        try:
            self._proc = subprocess.Popen(
                list(args),
                stdin=subprocess.PIPE if protocol_pipes else subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE if protocol_pipes else subprocess.STDOUT,
                cwd=str(cwd),
                env=dict(env),
                creationflags=CHILD_CREATION_FLAGS,
                close_fds=True,
            )
        except BaseException:
            self._job.close()
            raise
        try:
            self._job.assign(self._proc.pid)
        except BaseException:
            self._proc.kill()
            self._proc.wait()
            self._job.close()
            raise
        self._protocol_pipes = protocol_pipes
        drained = self._proc.stderr if protocol_pipes else self._proc.stdout
        self._reader = threading.Thread(
            target=self.output.consume, args=(drained,), name=f"child-output-{self._proc.pid}", daemon=True
        )
        self._reader.start()

    @property
    def pid(self) -> int:
        return self._proc.pid

    @property
    def stdin(self) -> IO[bytes]:
        """The child's stdin pipe (``protocol_pipes`` only)."""
        if not self._protocol_pipes or self._proc.stdin is None:
            raise RuntimeError("this child has no protocol stdin")
        return self._proc.stdin

    @property
    def stdout(self) -> IO[bytes]:
        """The child's stdout pipe, read by the caller (``protocol_pipes`` only)."""
        if not self._protocol_pipes or self._proc.stdout is None:
            raise RuntimeError("this child's stdout is drained into its output tail")
        return self._proc.stdout

    def poll(self) -> int | None:
        return self._proc.poll()

    def wait(self, timeout: float | None = None) -> int:
        return self._proc.wait(timeout)

    def terminate_tree(self, timeout: float = 10.0) -> int | None:
        """Kill the child and every process in its job; wait for the child to exit."""
        if self._proc.poll() is None:
            self._job.terminate()
            if sys.platform != "win32":
                self._proc.kill()
        try:
            code = self._proc.wait(timeout)
        except subprocess.TimeoutExpired:
            self._proc.kill()
            code = self._proc.wait(timeout)
        self._reader.join(timeout)
        drained = self._proc.stderr if self._protocol_pipes else self._proc.stdout
        for pipe in (getattr(self._proc, name, None) for name in ("stdin", "stdout", "stderr")):
            # A process outside the job (one that escaped it) can still hold the drained pipe's
            # write end; closing it under the blocked reader would hang on Windows. Leave it
            # to the daemon reader.
            if pipe is not None and not (pipe is drained and self._reader.is_alive()):
                try:
                    pipe.close()
                except OSError:
                    pass
        self._job.close()
        return code


def child_environment(
    base: Mapping[str, str] | None = None,
    *,
    drop_prefixes: Sequence[str] = (),
    drop_names: Sequence[str] = (),
    extra: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Copy an environment without the named variables/prefixes (case-insensitive)."""
    source = os.environ if base is None else base
    prefixes = tuple(p.upper() for p in drop_prefixes)
    names = {n.upper() for n in drop_names}
    env = {k: v for k, v in source.items() if k.upper() not in names and not k.upper().startswith(prefixes)}
    env.update(extra or {})
    return env


# Windows NTSTATUS values a native crash leaves as the process exit code.
_NTSTATUS_NAMES = {
    0xC0000005: "STATUS_ACCESS_VIOLATION",
    0xC0000017: "STATUS_NO_MEMORY",
    0xC000001D: "STATUS_ILLEGAL_INSTRUCTION",
    0xC0000094: "STATUS_INTEGER_DIVIDE_BY_ZERO",
    0xC00000FD: "STATUS_STACK_OVERFLOW",
    0xC000012D: "STATUS_COMMITMENT_LIMIT",
    0xC000013A: "STATUS_CONTROL_C_EXIT",
    0xC0000374: "STATUS_HEAP_CORRUPTION",
    0xC0000409: "STATUS_STACK_BUFFER_OVERRUN (fail-fast)",
    0xC0000420: "STATUS_ASSERTION_FAILURE",
    0xC06D007E: "module not found (delay load)",
    0xE06D7363: "unhandled C++ exception",
}


def describe_exit_code(code: int | None) -> str:
    """``17 (0x00000011)`` or ``3221225477 (0xC0000005 STATUS_ACCESS_VIOLATION)``; ``unknown`` for None."""
    if code is None:
        return "unknown"
    status = code & 0xFFFFFFFF
    name = _NTSTATUS_NAMES.get(status)
    return f"{code} (0x{status:08X}{' ' + name if name else ''})"
