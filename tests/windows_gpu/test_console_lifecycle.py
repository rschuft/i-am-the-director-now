"""Real S13 console lifecycle: ``start.ps1`` in a console, stopped by Ctrl+C or by closing the console.

``scripts\\start.ps1`` runs under ``pwsh`` in a headless pseudo console (ConPTY: a real console
with no window, so nothing appears on the desktop). Ctrl+C is TYPED into that console (the byte
0x03, as a terminal sends the key); closing the pseudo console is what closing the console
window does (every attached process gets ``CTRL_CLOSE_EVENT``). The process tree below ``pwsh``
(the venv launcher, the app, the CPU director's llama-server, the GPU worker's launcher and
interpreter) is captured while the app runs, with handles held, and every one of them must have
exited afterwards.

- :func:`test_ctrl_c_stops_the_app_director_and_warm_gpu_worker` (``windows_gpu``): the default
  launch, i.e. with the startup warm-up (the GPU worker loads its pipeline before the first scene).
  After ``GPU worker ready`` a page's event stream (``GET /api/events``, as an open tab holds it)
  is attached, then Ctrl+C must shut down gracefully and promptly: the stream ends with its
  ``closed`` event, the console shows no ``ERROR`` line, traceback or ``CancelledError`` (uvicorn
  never cancels a task at its graceful timeout), and the worker log shows the protocol
  ``shutdown`` and a clean exit. Timings go to ``<tmp_path>/s13-console.json``.
- :func:`test_closing_the_console_kills_the_app_tree` (``director_live``): ``-NoWarmup`` (no GPU),
  then the console is closed; the app's kill-on-close jobs must take the director with it.

Both run on scratch roots: the console's environment sets ``IATDN_STATE_ROOT=<tmp_path>/roots``, so the
doctor's preflight and the app keep the database, media, logs and prompt edits there (asserted before the
console is created, and afterwards from the console's own lines and the files written). The Owner's
``.local`` state is never read or written.

The test process restores normal Ctrl+C processing before it creates the console, because a
harness may have started it in a process group that ignores Ctrl+C, and children inherit that.
Opt-in, gated on the verified model bundles; run in the foreground under memwatch:
    .venv\\Scripts\\python.exe -I tests\\windows_gpu\\memwatch.py --out <dir> -- <abs python.exe> -I -m pytest
        -m windows_gpu tests/windows_gpu/test_console_lifecycle.py -s --basetemp <dir>
"""

from __future__ import annotations

import ctypes
import json
import os
import re
import shutil
import socket
import sys
import threading
import time
import urllib.request
from ctypes import wintypes
from pathlib import Path

import pytest

from i_am_the_director_now import __version__
from i_am_the_director_now.models.resolver import BundleUnavailableError, resolve_bundle
from i_am_the_director_now.settings import Settings, load_settings

from .scratch_roots import assert_scratch_only, scratch_environment

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Windows console")

REPO = Path(__file__).resolve().parents[2]
SETTINGS = load_settings(environ={})  # the clone's models only; the launched app's state is on scratch roots
APP_READY_CEILING_S = 180.0  # hang bounds, not expected durations
WORKER_READY_CEILING_S = 900.0
STOP_CEILING_S = 120.0

try:
    resolve_bundle(SETTINGS, "ltx")
    resolve_bundle(SETTINGS, "director")
    SKIP = None
except BundleUnavailableError as exc:
    SKIP = f"model bundle not verified ({exc}); run bootstrap -Models"
if SKIP is None and not (REPO / "web" / "dist" / "index.html").is_file():
    SKIP = "web\\dist is not built; run bootstrap"
if SKIP is None and shutil.which("pwsh") is None:
    SKIP = "pwsh (PowerShell 7) not found"


# --- headless pseudo console (ConPTY) ------------------------------------------------------

k32 = ctypes.WinDLL("kernel32", use_last_error=True)

HPCON = ctypes.c_void_p
EXTENDED_STARTUPINFO_PRESENT = 0x00080000
CREATE_UNICODE_ENVIRONMENT = 0x00000400
PROC_THREAD_ATTRIBUTE_PSEUDOCONSOLE = 0x00020016
STARTF_USESTDHANDLES = 0x00000100
SYNCHRONIZE = 0x00100000
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
PROCESS_TERMINATE = 0x0001
WAIT_OBJECT_0 = 0
TH32CS_SNAPPROCESS = 0x2
INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value


class COORD(ctypes.Structure):
    _fields_ = [("X", wintypes.SHORT), ("Y", wintypes.SHORT)]


class STARTUPINFOW(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD), ("lpReserved", wintypes.LPWSTR), ("lpDesktop", wintypes.LPWSTR),
        ("lpTitle", wintypes.LPWSTR), ("dwX", wintypes.DWORD), ("dwY", wintypes.DWORD),
        ("dwXSize", wintypes.DWORD), ("dwYSize", wintypes.DWORD), ("dwXCountChars", wintypes.DWORD),
        ("dwYCountChars", wintypes.DWORD), ("dwFillAttribute", wintypes.DWORD), ("dwFlags", wintypes.DWORD),
        ("wShowWindow", wintypes.WORD), ("cbReserved2", wintypes.WORD), ("lpReserved2", ctypes.c_void_p),
        ("hStdInput", wintypes.HANDLE), ("hStdOutput", wintypes.HANDLE), ("hStdError", wintypes.HANDLE),
    ]  # fmt: skip


class STARTUPINFOEXW(ctypes.Structure):
    _fields_ = [("StartupInfo", STARTUPINFOW), ("lpAttributeList", ctypes.c_void_p)]


class PROCESS_INFORMATION(ctypes.Structure):
    _fields_ = [("hProcess", wintypes.HANDLE), ("hThread", wintypes.HANDLE), ("dwProcessId", wintypes.DWORD),
                ("dwThreadId", wintypes.DWORD)]  # fmt: skip


class PROCESSENTRY32W(ctypes.Structure):
    _fields_ = [
        ("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD), ("th32ProcessID", wintypes.DWORD),
        ("th32DefaultHeapID", ctypes.c_size_t), ("th32ModuleID", wintypes.DWORD), ("cntThreads", wintypes.DWORD),
        ("th32ParentProcessID", wintypes.DWORD), ("pcPriClassBase", ctypes.c_long), ("dwFlags", wintypes.DWORD),
        ("szExeFile", wintypes.WCHAR * 260),
    ]  # fmt: skip


k32.CreatePipe.argtypes = (ctypes.POINTER(wintypes.HANDLE), ctypes.POINTER(wintypes.HANDLE), ctypes.c_void_p,
                           wintypes.DWORD)  # fmt: skip
k32.CreatePseudoConsole.argtypes = (COORD, wintypes.HANDLE, wintypes.HANDLE, wintypes.DWORD, ctypes.POINTER(HPCON))
k32.CreatePseudoConsole.restype = ctypes.c_long
k32.ClosePseudoConsole.argtypes = (HPCON,)
k32.ClosePseudoConsole.restype = None
k32.InitializeProcThreadAttributeList.argtypes = (ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD,
                                                  ctypes.POINTER(ctypes.c_size_t))  # fmt: skip
k32.UpdateProcThreadAttribute.argtypes = (ctypes.c_void_p, wintypes.DWORD, ctypes.c_size_t, ctypes.c_void_p,
                                          ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p)  # fmt: skip
k32.DeleteProcThreadAttributeList.argtypes = (ctypes.c_void_p,)
k32.CreateProcessW.argtypes = (wintypes.LPCWSTR, wintypes.LPWSTR, ctypes.c_void_p, ctypes.c_void_p, wintypes.BOOL,
                               wintypes.DWORD, ctypes.c_void_p, wintypes.LPCWSTR, ctypes.c_void_p,
                               ctypes.POINTER(PROCESS_INFORMATION))  # fmt: skip
k32.ReadFile.argtypes = (wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p)
k32.WriteFile.argtypes = (wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p)
k32.CloseHandle.argtypes = (wintypes.HANDLE,)
k32.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
k32.WaitForSingleObject.restype = wintypes.DWORD
k32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
k32.OpenProcess.restype = wintypes.HANDLE
k32.GetExitCodeProcess.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
k32.TerminateProcess.argtypes = (wintypes.HANDLE, wintypes.UINT)
k32.CreateToolhelp32Snapshot.argtypes = (wintypes.DWORD, wintypes.DWORD)
k32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
k32.Process32FirstW.argtypes = (wintypes.HANDLE, ctypes.POINTER(PROCESSENTRY32W))
k32.Process32NextW.argtypes = (wintypes.HANDLE, ctypes.POINTER(PROCESSENTRY32W))

_VT = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|\x1b[=>()][0-9A-Za-z]?")


def strip_vt(text: str) -> str:
    return _VT.sub("", text)


def _check(ok, what: str) -> None:
    if not ok:
        raise ctypes.WinError(ctypes.get_last_error(), what)


class PseudoConsole:
    """One process in its own pseudo console. Output is drained continuously (ConPTY needs it)."""

    def __init__(self, command_line: str, cwd: str, env: dict[str, str], cols: int = 400, rows: int = 50) -> None:
        in_read, in_write, out_read, out_write = (wintypes.HANDLE() for _ in range(4))
        _check(k32.CreatePipe(ctypes.byref(in_read), ctypes.byref(in_write), None, 0), "CreatePipe")
        _check(k32.CreatePipe(ctypes.byref(out_read), ctypes.byref(out_write), None, 0), "CreatePipe")
        self._hpc = HPCON()
        hr = k32.CreatePseudoConsole(COORD(cols, rows), in_read, out_write, 0, ctypes.byref(self._hpc))
        if hr != 0:
            raise OSError(f"CreatePseudoConsole failed: HRESULT 0x{hr & 0xFFFFFFFF:08X}")
        k32.CloseHandle(in_read)  # the pseudo console holds its own duplicates
        k32.CloseHandle(out_write)
        self._in, self._out = in_write, out_read
        self._chunks: list[str] = []
        self._cond = threading.Condition()
        self._eof = False
        self._reader = threading.Thread(target=self._drain, name="conpty-output", daemon=True)
        self._reader.start()

        size = ctypes.c_size_t()
        k32.InitializeProcThreadAttributeList(None, 1, 0, ctypes.byref(size))
        attrs = ctypes.create_string_buffer(size.value)
        _check(k32.InitializeProcThreadAttributeList(attrs, 1, 0, ctypes.byref(size)), "InitializeProcThreadAttributeList")
        try:
            _check(k32.UpdateProcThreadAttribute(attrs, 0, PROC_THREAD_ATTRIBUTE_PSEUDOCONSOLE, self._hpc,
                                                 ctypes.sizeof(HPCON), None, None), "UpdateProcThreadAttribute")  # fmt: skip
            info = STARTUPINFOEXW()
            info.StartupInfo.cb = ctypes.sizeof(STARTUPINFOEXW)
            # No inherited std handles: the child's console handles come from the pseudo console.
            info.StartupInfo.dwFlags = STARTF_USESTDHANDLES
            info.lpAttributeList = ctypes.cast(attrs, ctypes.c_void_p)
            pi = PROCESS_INFORMATION()
            cmd = ctypes.create_unicode_buffer(command_line)
            block = "".join(f"{k}={v}\0" for k, v in sorted(env.items(), key=lambda kv: kv[0].upper())) + "\0"
            environment = (ctypes.c_wchar * len(block))(*block)  # embedded NULs kept (not a C string)
            # No CREATE_NO_WINDOW: it detaches the child from the pseudo console (no output, Ctrl+C never
            # arrives). The pseudo console itself has no window.
            _check(k32.CreateProcessW(None, cmd, None, None, False, EXTENDED_STARTUPINFO_PRESENT | CREATE_UNICODE_ENVIRONMENT,
                                      ctypes.cast(environment, ctypes.c_void_p), cwd, ctypes.byref(info),
                                      ctypes.byref(pi)), "CreateProcessW")  # fmt: skip
        finally:
            k32.DeleteProcThreadAttributeList(attrs)
        k32.CloseHandle(pi.hThread)
        self.process = pi.hProcess
        self.pid = int(pi.dwProcessId)
        self.started = time.monotonic()
        self._closing: threading.Event | None = None

    def _drain(self) -> None:
        buf = ctypes.create_string_buffer(65536)
        n = wintypes.DWORD()
        while k32.ReadFile(self._out, buf, len(buf), ctypes.byref(n), None) and n.value:
            text = buf.raw[: n.value].decode("utf-8", errors="replace")
            with self._cond:
                self._chunks.append(text)
                self._cond.notify_all()
        with self._cond:
            self._eof = True
            self._cond.notify_all()

    def text(self) -> str:
        with self._cond:
            return strip_vt("".join(self._chunks))

    def wait_for(self, pattern: str, timeout_s: float) -> re.Match | None:
        rx = re.compile(pattern)
        deadline = time.monotonic() + timeout_s
        with self._cond:
            while True:
                found = rx.search(strip_vt("".join(self._chunks)))
                if found or self._eof:
                    return found
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._cond.wait(remaining)  # woken by new output

    def type(self, data: bytes) -> None:
        n = wintypes.DWORD()
        _check(k32.WriteFile(self._in, data, len(data), ctypes.byref(n), None), "WriteFile")

    def wait_exit(self, timeout_s: float) -> int | None:
        if k32.WaitForSingleObject(self.process, int(timeout_s * 1000)) != WAIT_OBJECT_0:
            return None
        code = wintypes.DWORD()
        k32.GetExitCodeProcess(self.process, ctypes.byref(code))
        return int(code.value)

    def close_console(self, timeout_s: float = 30.0) -> bool:
        """Close the pseudo console (what closing a console window does); True once the call returned.

        Idempotent: the handle is closed exactly once (a second ``ClosePseudoConsole`` on the same
        handle is a double free that corrupts this process's heap).
        """
        if self._closing is None:
            self._closing = threading.Event()
            done, hpc = self._closing, self._hpc

            def close() -> None:
                k32.ClosePseudoConsole(hpc)
                done.set()

            threading.Thread(target=close, name="conpty-close", daemon=True).start()
        return self._closing.wait(timeout_s)

    def dispose(self) -> None:
        k32.CloseHandle(self._in)
        k32.CloseHandle(self.process)


def process_table() -> dict[int, tuple[int, str]]:
    """pid -> (parent pid, exe name)."""
    snap = k32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
    if snap in (None, INVALID_HANDLE_VALUE):
        raise ctypes.WinError(ctypes.get_last_error())
    table = {}
    try:
        entry = PROCESSENTRY32W()
        entry.dwSize = ctypes.sizeof(PROCESSENTRY32W)
        ok = k32.Process32FirstW(snap, ctypes.byref(entry))
        while ok:
            table[int(entry.th32ProcessID)] = (int(entry.th32ParentProcessID), entry.szExeFile)
            ok = k32.Process32NextW(snap, ctypes.byref(entry))
    finally:
        k32.CloseHandle(snap)
    return table


def descendants(root_pid: int) -> list[tuple[int, int, str]]:
    """(pid, parent, exe) of every process below ``root_pid`` (breadth first)."""
    table = process_table()
    found, frontier = [], [root_pid]
    while frontier:
        parent = frontier.pop(0)
        for pid, (ppid, exe) in sorted(table.items()):
            if ppid == parent and pid != parent and pid not in (p for p, _, _ in found):
                found.append((pid, ppid, exe))
                frontier.append(pid)
    return found


class Watched:
    """Handles held on a set of pids so their exit is observable without PID-reuse mistakes."""

    def __init__(self, procs: list[tuple[int, int, str]]) -> None:
        self.handles = {}
        for pid, ppid, exe in procs:
            h = k32.OpenProcess(SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_TERMINATE, False, pid)
            if h:
                self.handles[pid] = (h, exe)

    def alive_after(self, timeout_s: float) -> list[tuple[int, str]]:
        deadline = time.monotonic() + timeout_s
        alive = []
        for pid, (h, exe) in self.handles.items():
            remaining = max(0.0, deadline - time.monotonic())
            if k32.WaitForSingleObject(h, int(remaining * 1000)) != WAIT_OBJECT_0:
                alive.append((pid, exe))
        return alive

    def kill_all(self) -> None:
        for h, _ in self.handles.values():
            k32.TerminateProcess(h, 1)

    def close(self) -> None:
        for h, _ in self.handles.values():
            k32.CloseHandle(h)
        self.handles.clear()


# --- the app in a console ----------------------------------------------------------------------


def _mark(phase: str) -> None:
    """Append a phase mark for ``tests/windows_gpu/memwatch.py`` (a no-op unless it runs this test)."""
    path = os.environ.get("IATDN_MEMWATCH_MARKS")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"t": time.time(), "phase": phase}) + "\n")


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _launch(port: int, roots: Path, *switches: str) -> tuple[PseudoConsole, Settings]:
    """``start.ps1`` with ``IATDN_STATE_ROOT=roots``: the doctor and the app keep every state path under ``roots``.

    Fail-closed before anything runs: the state paths as the doctor and the app resolve them (both through
    ``load_settings`` from this exact environment) must all be under ``roots`` and none in the clone's ``.local``.
    """
    roots.mkdir(parents=True, exist_ok=True)
    env = scratch_environment(roots)
    settings = load_settings(port, environ=env)  # doctor.main and the app's main resolve exactly this
    assert_scratch_only(settings, roots)
    k32.SetConsoleCtrlHandler.argtypes = (ctypes.c_void_p, wintypes.BOOL)
    k32.SetConsoleCtrlHandler(None, False)  # normal Ctrl+C processing, inherited by the console's processes
    script = REPO / "scripts" / "start.ps1"
    command = f'"{shutil.which("pwsh")}" -NoProfile -NonInteractive -File "{script}" -Port {port} {" ".join(switches)}'
    return PseudoConsole(command.strip(), str(REPO), env), settings


def _assert_ran_on_scratch(console: PseudoConsole, settings: Settings) -> None:
    """start.ps1 and the app announced the scratch root; the app's database and logs were written there."""
    text = console.text()
    assert f"[start] State root (IATDN_STATE_ROOT): {settings.state_root}" in text, text[-3000:]
    assert f"State root {settings.state_root} (IATDN_STATE_ROOT)" in text, text[-3000:]
    for path in (settings.state_db_file, settings.director_log):
        assert path.is_file(), path


def _health(port: int) -> dict:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=10) as response:
        return json.loads(response.read())


class EventStream:
    """An open page's ``GET /api/events`` stream (token cookie from ``GET /``), read in a thread."""

    def __init__(self, port: int) -> None:
        import http.cookiejar

        self.lines: list[str] = []
        self.error: BaseException | None = None
        self.ended = threading.Event()
        opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))
        with opener.open(f"http://127.0.0.1:{port}/", timeout=10) as page:
            page.read()
        self._response = opener.open(f"http://127.0.0.1:{port}/api/events", timeout=STOP_CEILING_S)
        assert self._response.headers["content-type"].startswith("text/event-stream")
        threading.Thread(target=self._read, name="sse-reader", daemon=True).start()

    def _read(self) -> None:
        try:
            for raw in self._response:
                self.lines.append(raw.decode("utf-8", errors="replace").rstrip("\r\n"))
        except BaseException as exc:  # noqa: BLE001 - recorded: an abrupt end is a finding
            self.error = exc
        finally:
            self.ended.set()

    def close(self) -> None:
        self._response.close()


def _tree(console: PseudoConsole) -> list[tuple[int, int, str]]:
    return [(console.pid, 0, "pwsh.exe"), *descendants(console.pid)]


def _ensure_gone(console: PseudoConsole, watched: Watched, exit_ceiling_s: float) -> tuple[int | None, list]:
    code = console.wait_exit(exit_ceiling_s)
    alive = watched.alive_after(15.0)
    if alive:  # never leave anything behind, even when the test fails
        watched.kill_all()
    return code, alive


def _log_tail(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


@pytest.mark.windows_gpu
@pytest.mark.skipif(SKIP is not None, reason=SKIP or "")
def test_ctrl_c_stops_the_app_director_and_warm_gpu_worker(tmp_path) -> None:
    port = _free_port()
    _mark("launch")
    launched = time.monotonic()
    console, settings = _launch(port, tmp_path / "roots")
    watched = None
    try:
        ready = console.wait_for(rf"is ready at http://127\.0\.0\.1:{port}/ \(started in ([0-9.]+) s", APP_READY_CEILING_S)
        assert ready, console.text()[-3000:]
        app_ready_s = time.monotonic() - launched
        _mark("app-ready")
        assert _health(port) == {"status": "ok", "version": __version__}
        warm = console.wait_for(r"GPU worker ready in ([0-9.]+) s \(generation (\d+), worker pid (\d+)\)",
                                WORKER_READY_CEILING_S)  # fmt: skip
        assert warm, console.text()[-3000:]
        worker_ready_s = time.monotonic() - launched
        _mark("worker-ready")
        tree = _tree(console)
        names = [exe.lower() for _, _, exe in tree]
        assert "llama-server.exe" in names and names.count("python.exe") >= 4, tree  # app + worker (each launcher + interpreter)
        assert int(warm.group(3)) in [pid for pid, _, _ in tree]
        watched = Watched(tree)
        page = EventStream(port)  # an open tab's event stream, held through Ctrl+C

        _mark("ctrl-c")
        stop_started = time.monotonic()
        console.type(b"\x03")  # the Ctrl+C key, as typed in the console
        code, alive = _ensure_gone(console, watched, STOP_CEILING_S)
        stopped_s = time.monotonic() - stop_started
        _mark("stopped")
        text = console.text()
        assert code is not None, text[-3000:]
        assert alive == [], f"left running after Ctrl+C: {alive}"
        assert "Stopped." in text, text[-3000:]
        assert page.ended.wait(10.0), "the event stream did not end"
        page.close()
        assert page.error is None and "event: closed" in page.lines, (page.error, page.lines[-10:])
        console_text = strip_vt(text)
        for bad in ("ERROR", "Traceback", "CancelledError", "timeout graceful shutdown exceeded"):
            assert bad not in console_text, console_text[-3000:]
        _assert_ran_on_scratch(console, settings)
        log = _log_tail(settings.gpu_worker_log)
        assert "shutdown requested" in log and "exiting" in log  # graceful protocol shutdown, not a kill
        mem = re.findall(r"mem (ready): (.*)", log)
        evidence = {
            "port": port, "app_ready_s": round(app_ready_s, 2), "app_reported_started_s": float(ready.group(1)),
            "worker_ready_s": round(worker_ready_s, 2), "worker_reported_ready_s": float(warm.group(1)),
            "ctrl_c_to_exit_s": round(stopped_s, 2), "pwsh_exit_code": code, "state_root": str(settings.state_root),
            "event_stream_tail": page.lines[-4:],
            "tree": [{"pid": p, "parent": pp, "exe": e} for p, pp, e in tree], "worker_mem": mem,
            "console_tail": text[-2500:],
        }  # fmt: skip
        (tmp_path / "s13-console.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
        print(json.dumps({k: v for k, v in evidence.items() if k != "console_tail"}, indent=2))
    finally:
        if watched is None:
            watched = Watched(_tree(console))
            watched.kill_all()
        watched.close()
        console.close_console(30)
        console.dispose()


@pytest.mark.director_live
@pytest.mark.skipif(SKIP is not None, reason=SKIP or "")
def test_closing_the_console_kills_the_app_tree(tmp_path) -> None:
    port = _free_port()
    console, settings = _launch(port, tmp_path / "roots", "-NoWarmup")
    watched = None
    try:
        assert console.wait_for(rf"is ready at http://127\.0\.0\.1:{port}/", APP_READY_CEILING_S), console.text()[-3000:]
        tree = _tree(console)
        names = [exe.lower() for _, _, exe in tree]
        assert "llama-server.exe" in names and names.count("python.exe") == 2, tree  # no GPU worker without warm-up
        watched = Watched(tree)
        closed_at = time.monotonic()
        assert console.close_console(30), "ClosePseudoConsole did not return"
        code, alive = _ensure_gone(console, watched, 30.0)
        gone_s = time.monotonic() - closed_at
        assert code is not None and alive == [], f"left running after the console closed: {alive}"
        _assert_ran_on_scratch(console, settings)
        evidence = {"port": port, "close_to_gone_s": round(gone_s, 2), "pwsh_exit_code": code,
                    "state_root": str(settings.state_root),
                    "tree": [{"pid": p, "parent": pp, "exe": e} for p, pp, e in tree]}  # fmt: skip
        (tmp_path / "s13-console-close.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
        print(json.dumps(evidence, indent=2))
    finally:
        if watched is None:
            watched = Watched(_tree(console))
            watched.kill_all()
        watched.close()
        console.close_console(30)
        console.dispose()
