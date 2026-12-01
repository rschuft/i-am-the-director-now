"""Private child processes: windowless, bounded output, whole-tree termination.

Every managed child (the CPU llama.cpp director now, the GPU worker later) starts with
``CREATE_NO_WINDOW`` (never ``DETACHED_PROCESS``) and is placed in a Windows job object
created with ``JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE``. Terminating the job kills the child
and anything it spawned; if this Python process dies, Windows closes the job handle and
the tree dies with it, so no orphan keeps a port, a model or a GPU allocation.

Output is drained by one reader thread into a bounded in-memory tail and an optional log
file, so a chatty child can never block on a full pipe or grow memory. Log files are appended
to (every child generation of one app run shares its file, each starting with a marker line)
and rotate by size: ``name.log`` -> ``name.log.1`` ... ``name.log.<LOG_BACKUPS>``, at most
``LOG_CAP_BYTES`` each. :func:`rotate_logs` starts a fresh file at every app start, so the logs
of the previous runs are kept (bounded) instead of truncated.
"""

from __future__ import annotations

import ctypes
import logging
import os
import subprocess
import sys
import threading
import time
from collections import deque
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import IO, Any

from i_am_the_director_now.domain.user_error import UserError

_log = logging.getLogger("i_am_the_director_now.childproc")
_JOB_POLL_S = 0.01  # how often a killed tree's job is asked whether its processes are gone (bounded by its timeout)

CREATE_NO_WINDOW = 0x08000000
DETACHED_PROCESS = 0x00000008
BELOW_NORMAL_PRIORITY_CLASS = 0x00004000

# Interactive desktop work (FFmpeg, the browser, the GPU worker's host thread) must win
# over background scene interpretation on a contended CPU.
CHILD_CREATION_FLAGS = CREATE_NO_WINDOW | BELOW_NORMAL_PRIORITY_CLASS

_MAX_LINE_CHARS = 4000

LOG_CAP_BYTES = 4 << 20  # one log file; the oldest rotated file is deleted
LOG_BACKUPS = 4  # name.log.1 .. name.log.4: the current run plus older runs/segments, <= 20 MiB per log


def _rotated(path: Path, index: int) -> Path:
    return path.with_name(f"{path.name}.{index}")


def rotate_log(path: Path, backups: int = LOG_BACKUPS) -> None:
    """Shift ``path`` to ``path.1`` (``.1`` to ``.2`` ...), deleting the oldest; no-op when absent or empty."""
    try:
        if not path.is_file() or path.stat().st_size == 0:
            return
    except OSError:
        return
    _rotated(path, backups).unlink(missing_ok=True)
    for index in range(backups - 1, 0, -1):
        older = _rotated(path, index)
        if older.exists():
            os.replace(older, _rotated(path, index + 1))
    os.replace(path, _rotated(path, 1))


def rotate_logs(paths: Iterable[Path], backups: int = LOG_BACKUPS) -> None:
    """Start fresh log files for a new app run, keeping the previous runs' files (bounded)."""
    for path in paths:
        with _sink_lock:
            sink = _sinks.get(os.path.normcase(os.path.abspath(path)))
        if sink is not None:  # a child of this process still writes it: rotate under its lock
            sink.rotate()
            continue
        try:
            rotate_log(Path(path), backups)
        except OSError:
            pass  # a log that cannot rotate (held by another process) is appended to instead


class _LogSink:
    """One appended, size-rotated log file, shared by every child writing it (generations)."""

    def __init__(self, path: Path, cap_bytes: int, backups: int) -> None:
        self.path = path
        self.cap = cap_bytes
        self.backups = backups
        self.users = 0
        self._lock = threading.Lock()
        self._handle: IO[bytes] | None = None
        self._size = 0

    def _open(self) -> IO[bytes]:
        if self._handle is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._handle = open(self.path, "ab")  # noqa: SIM115 - closed by rotate/close
            self._size = self._handle.tell()
        return self._handle

    def _close(self) -> None:
        if self._handle is not None:
            self._handle.close()
            self._handle = None

    def rotate(self) -> None:
        with self._lock:
            self._close()
            try:
                rotate_log(self.path, self.backups)
            except OSError:
                pass

    def write(self, data: bytes) -> None:
        with self._lock:
            try:
                if self._size + len(data) > self.cap and self._size > 0:
                    self._close()
                    rotate_log(self.path, self.backups)
                handle = self._open()
                handle.write(data)
                handle.flush()
                self._size += len(data)
            except OSError:
                pass  # logging never breaks the drain of a child's pipe

    def close(self) -> None:
        with self._lock:
            self._close()

    def empty(self) -> None:
        """Empty the file in place (Settings > Storage, Delete logs): the writer keeps writing to the same file."""
        with self._lock:
            self._close()
            try:
                with open(self.path, "r+b") as handle:
                    handle.truncate(0)
            except FileNotFoundError:
                pass  # nothing written yet
            self._size = 0


_sink_lock = threading.Lock()
_sinks: dict[str, _LogSink] = {}


def log_in_use(path: Path) -> bool:
    """Whether a child of this process writes the log file ``path`` now."""
    with _sink_lock:
        return os.path.normcase(os.path.abspath(path)) in _sinks


def empty_log(path: Path) -> bool:
    """Empty the log file ``path`` in place when a child of this process writes it (True); False: none does (raises
    ``OSError`` when it cannot be emptied)."""
    with _sink_lock:
        sink = _sinks.get(os.path.normcase(os.path.abspath(path)))
    if sink is None:
        return False
    sink.empty()
    return True


def _acquire_sink(path: Path, cap_bytes: int, backups: int) -> _LogSink:
    key = os.path.normcase(os.path.abspath(path))
    with _sink_lock:
        sink = _sinks.get(key)
        if sink is None:
            sink = _sinks[key] = _LogSink(Path(path), cap_bytes, backups)
        sink.users += 1
        return sink


def _release_sink(sink: _LogSink) -> None:
    with _sink_lock:
        sink.users -= 1
        if sink.users > 0:
            return
        _sinks.pop(os.path.normcase(os.path.abspath(sink.path)), None)
    sink.close()


# Where a child's own crash report starts in its stderr: a Python traceback, CPython's fatal
# error report, or faulthandler's report of a native crash (then its thread dumps).
_CRASH_MARKERS = ("Traceback (most recent call last)", "Fatal Python error", "Windows fatal exception")
_DUMP_MARKERS = ("Current thread 0x", "Thread 0x")
CRASH_EXCERPT_LINES = 60


def crash_excerpt(lines: Sequence[str], max_lines: int = CRASH_EXCERPT_LINES) -> str:
    """The end of a child's output that explains its exit: from the last crash report on, else the tail."""
    start = None
    for markers in (_CRASH_MARKERS, _DUMP_MARKERS):
        start = next((i for i in range(len(lines) - 1, -1, -1) if lines[i].lstrip().startswith(markers)), None)
        if start is not None:
            break
    picked = list(lines[start:]) if start is not None else list(lines[-max_lines // 2 :])
    if len(picked) > max_lines:
        picked = picked[: max_lines // 4] + ["..."] + picked[-(max_lines - max_lines // 4 - 1) :]
    return "\n".join(picked)


class _Job:
    """A kill-on-close Windows job object (no-op on other platforms, for tests only)."""

    _KILL_ON_JOB_CLOSE = 0x00002000
    _EXTENDED_LIMIT_INFORMATION = 9
    _PROCESS_SET_QUOTA = 0x0100
    _PROCESS_TERMINATE = 0x0001
    _SYNCHRONIZE = 0x00100000
    _WAIT_OBJECT_0 = 0
    _BASIC_ACCOUNTING_INFORMATION = 1

    def __init__(self) -> None:
        self._handle = None
        self._lock = threading.Lock()  # a cancel may end the tree while its job's thread does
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
        k32.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
        k32.WaitForSingleObject.restype = wintypes.DWORD
        k32.QueryInformationJobObject.argtypes = (wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD,
                                                  ctypes.c_void_p)  # fmt: skip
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
        proc = self._k32.OpenProcess(self._PROCESS_SET_QUOTA | self._PROCESS_TERMINATE | self._SYNCHRONIZE, False, pid)
        if not proc:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            if not self._k32.AssignProcessToJobObject(self._handle, proc):
                error = ctypes.get_last_error()
                # A very short-lived child (an FFmpeg remux, say) can exit before it is assigned: nothing to contain.
                if self._k32.WaitForSingleObject(proc, 0) != self._WAIT_OBJECT_0:
                    raise ctypes.WinError(error)
        finally:
            self._k32.CloseHandle(proc)

    def terminate(self) -> None:
        with self._lock:
            if self._handle is not None:
                self._k32.TerminateJobObject(self._handle, 1)

    def active(self) -> int:
        """How many of the job's processes have not exited (0: none, or the job is closed; 1 when it cannot be read:
        an exit nobody saw is not confirmed). The kill is asynchronous, and the process started is only the venv's
        launcher: the interpreter it runs, which holds the card, is the job's other process."""

        class Accounting(ctypes.Structure):  # JOBOBJECT_BASIC_ACCOUNTING_INFORMATION
            _fields_ = [(name, ctypes.c_int64) for name in ("user", "kernel", "period_user", "period_kernel")] + [
                (name, ctypes.c_uint32) for name in ("faults", "total", "active", "terminated")]  # fmt: skip

        with self._lock:
            if self._handle is None:
                return 0
            info = Accounting()
            if not self._k32.QueryInformationJobObject(self._handle, self._BASIC_ACCOUNTING_INFORMATION,
                                                       ctypes.byref(info), ctypes.sizeof(info), None):  # fmt: skip
                return 1
            return int(info.active)

    def close(self) -> None:
        with self._lock:
            if self._handle is not None:
                self._k32.CloseHandle(self._handle)
                self._handle = None


class OutputTail:
    """Bounded consumer of a child's merged stdout/stderr."""

    def __init__(
        self,
        max_lines: int = 400,
        log_file: Path | None = None,
        log_cap_bytes: int = LOG_CAP_BYTES,
        log_backups: int = LOG_BACKUPS,
        header: str | None = None,
    ):
        self._lines: deque[str] = deque(maxlen=max_lines)
        self._lock = threading.Lock()
        self._log_file = log_file
        self._log_cap = log_cap_bytes
        self._log_backups = log_backups
        self.header = header

    def consume(self, stream: IO[bytes]) -> None:
        sink = None
        if self._log_file is not None:
            sink = _acquire_sink(self._log_file, self._log_cap, self._log_backups)
            if self.header:
                sink.write((self.header + "\n").encode("utf-8"))
        try:
            for raw in iter(stream.readline, b""):
                line = raw.decode("utf-8", errors="replace").rstrip("\r\n")[:_MAX_LINE_CHARS]
                with self._lock:
                    self._lines.append(line)
                if sink is not None:
                    sink.write((line + "\n").encode("utf-8"))
        finally:
            if sink is not None:
                _release_sink(sink)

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
        if log_file is not None:  # marks where this child's lines begin in the shared, appended log
            self.output.header = (
                f"----- {time.strftime('%Y-%m-%d %H:%M:%S')} process {self._proc.pid} started "
                f"({Path(args[0]).name}) -----"
            )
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

    def drain(self, timeout: float) -> bool:
        """Wait (bounded) until the drained output reached its end; True when it did."""
        self._reader.join(timeout)
        return not self._reader.is_alive()

    def wait(self, timeout: float | None = None) -> int:
        return self._proc.wait(timeout)

    def terminate_tree(self, timeout: float = 10.0) -> int | None:
        """Kill the child and every process in its job; wait (bounded) for the child to exit, then for the job's other
        processes. The job stays open until none is left, so that :meth:`gone` can tell and a later call tries again."""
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
        self._job.terminate()  # what a child that ended by itself may have left
        deadline = time.monotonic() + timeout
        while self._job.active() and time.monotonic() < deadline:
            threading.Event().wait(_JOB_POLL_S)  # a job object signals no exit to wait on
        if not self._job.active():
            self._job.close()
        return code

    def gone(self) -> bool:
        """Whether the exit of the whole tree is confirmed: the child's, and that of every process in its job."""
        return self._proc.poll() is not None and not self._job.active()


class ProcessStuckError(UserError, RuntimeError):
    """A model's process may still be there (its end could not be confirmed), so nothing was loaded beside it. The
    message is user-facing (plain words)."""


def end_confirmed(child: Any) -> bool:
    """End ``child``'s tree (one bounded attempt) and say whether its exit is confirmed. Never raises, so that it never
    replaces the error that made the caller end it. Whoever is told False keeps the child and tries again later."""
    try:
        child.terminate_tree()
    except Exception as exc:  # noqa: BLE001 - whether it has gone is what counts
        _log.warning("process %s could not be ended: %s: %s", getattr(child, "pid", "?"), type(exc).__name__, exc)
    try:
        return bool(child.gone())
    except Exception as exc:  # noqa: BLE001 - an exit nobody can see is not confirmed
        _log.warning("process %s could not be read: %s: %s", getattr(child, "pid", "?"), type(exc).__name__, exc)
        return False


class StepProcess:
    """The process of an exclusive job's ended step, kept while its exit is not confirmed (ADR 0031): never used again,
    and no model loads until :meth:`gone`. Each runner has one (``what``: whose process, for the log). One attempt to
    end it is made at a time, under a lock of its own, so nothing else waits for a slow one."""

    def __init__(self, what: str) -> None:
        self._what = what
        self._left: Any = None
        self._lock = threading.Lock()

    def end(self, child: Any) -> None:
        """A step's process is over: end it, and keep it when its exit is not confirmed. Never raises. (A step starts its
        own only after :meth:`gone`, so at most one is ever kept.)"""
        with self._lock:
            if not end_confirmed(child):
                self._left = child
                _log.warning("%s process %s may still be there; nothing loads beside it", self._what,
                             getattr(child, "pid", "?"))  # fmt: skip

    def gone(self) -> bool:
        """Whether no process of an ended step is left, after one more bounded attempt to end one that is (the running
        step's is not meant)."""
        with self._lock:
            if self._left is not None and (self._left.gone() or end_confirmed(self._left)):
                self._left = None
            return self._left is None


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
