"""Memory sampler and low-memory guard for one real (GPU / browser) test run. Not a test module.

Runs a command (normally one real ``pytest -m windows_gpu ...`` invocation) in a kill-on-close job
object and, once per second, records:

- system memory: physical total / available (``GlobalMemoryStatusEx``), the free & zero page list,
  the standby cache (normal + reserve + core) and the modified list (PDH ``\\Memory\\...`` counters,
  English names, no admin needed), the system file cache, and commit total / limit / peak
  (``GetPerformanceInfo``);
- the working set, private bytes and shared commit of every process in the command's tree, grouped by role and
  peaks per PID. A Python process's role is its module (``-m``, W56): ``app`` (``i_am_the_director_now``, the app's
  main), ``gpu_worker`` (``.inference.worker``), ``image_worker`` (``.imagegen.driver``), ``trainer``
  (``.training.driver``), ``downloader`` (``.models.fetch_child``), ``app:<module>`` for another module of the app,
  ``pytest``, else ``python_other``; ``director`` (``llama-server.exe``), ``playwright_driver``, ``edge``.
  Private bytes leave out page-file-backed sections a process maps, which the video worker's page-locked weights are
  (its ``shared`` commit, ``SharedCommitUsage``), and on Windows (WDDM) they include the process's CUDA allocations:
  a process's commit is its private bytes plus its shared commit.

GUARD: a separate thread checks available physical memory four times a second; below
``--guard-gib`` (default 6 GiB) it terminates the whole job (the test, the app, its director and
worker, Playwright and Edge) at once, also kills any ``msedge.exe`` whose command line contains
``--edge-marker``, and the run ends with exit code 99.

Phase marks: the command inherits ``IATDN_MEMWATCH_MARKS=<out>/marks.jsonl``; a test may append
``{"t": <time.time()>, "phase": "<name>"}`` lines to it, and the summary attributes every minimum
and maximum to the phase in progress.

Output in ``--out``: ``samples.jsonl`` (one line per second), ``marks.jsonl``, ``summary.json``
(also printed). Usage (from the clone root)::

    .venv\\Scripts\\python.exe -I tests\\windows_gpu\\memwatch.py --out <dir> [--guard-gib 6]
        [--edge-marker <basetemp>] -- .venv\\Scripts\\python.exe -I -m pytest -m windows_gpu ...
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import subprocess
import sys
import threading
import time
from ctypes import wintypes
from pathlib import Path

GIB = float(1 << 30)
MARKS_ENV = "IATDN_MEMWATCH_MARKS"
GUARD_EXIT = 99
APP_PACKAGE = "i_am_the_director_now"
WORKER_MODULE = "i_am_the_director_now.inference.worker"
# W56: the role of a Python process of the app, by the module it runs (``-m``).
MODULE_ROLES = {
    APP_PACKAGE: "app",
    WORKER_MODULE: "gpu_worker",
    "i_am_the_director_now.imagegen.driver": "image_worker",
    "i_am_the_director_now.training.driver": "trainer",
    "i_am_the_director_now.models.fetch_child": "downloader",
}

_k32 = ctypes.WinDLL("kernel32", use_last_error=True)
_ntdll = ctypes.WinDLL("ntdll")
_pdh = ctypes.WinDLL("pdh")

PROCESS_TERMINATE = 0x0001
PROCESS_SET_QUOTA = 0x0100
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
SYNCHRONIZE = 0x00100000


class _MemoryStatusEx(ctypes.Structure):
    _fields_ = [("dwLength", wintypes.DWORD), ("dwMemoryLoad", wintypes.DWORD)] + [
        (n, ctypes.c_ulonglong)
        for n in ("TotalPhys", "AvailPhys", "TotalPageFile", "AvailPageFile", "TotalVirtual", "AvailVirtual",
                  "AvailExtendedVirtual")  # fmt: skip
    ]


class _PerformanceInformation(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD)] + [
        (n, ctypes.c_size_t)
        for n in ("CommitTotal", "CommitLimit", "CommitPeak", "PhysicalTotal", "PhysicalAvailable", "SystemCache",
                  "KernelTotal", "KernelPaged", "KernelNonpaged", "PageSize")  # fmt: skip
    ] + [("HandleCount", wintypes.DWORD), ("ProcessCount", wintypes.DWORD), ("ThreadCount", wintypes.DWORD)]


class _ProcessMemoryCountersEx(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
        (n, ctypes.c_size_t)
        for n in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
                  "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage",
                  "PrivateUsage")  # fmt: skip
    ]


class _ProcessMemoryCountersEx2(ctypes.Structure):
    """``PROCESS_MEMORY_COUNTERS_EX2`` (Windows 10 1809+): adds the private working set and the shared commit."""

    _fields_ = [*_ProcessMemoryCountersEx._fields_, ("PrivateWorkingSetSize", ctypes.c_size_t),
                ("SharedCommitUsage", ctypes.c_ulonglong)]  # fmt: skip


class _ProcessEntry32W(ctypes.Structure):
    _fields_ = [
        ("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD), ("th32ProcessID", wintypes.DWORD),
        ("th32DefaultHeapID", ctypes.c_size_t), ("th32ModuleID", wintypes.DWORD), ("cntThreads", wintypes.DWORD),
        ("th32ParentProcessID", wintypes.DWORD), ("pcPriClassBase", wintypes.LONG), ("dwFlags", wintypes.DWORD),
        ("szExeFile", wintypes.WCHAR * 260),
    ]  # fmt: skip


class _UnicodeString(ctypes.Structure):
    _fields_ = [("Length", wintypes.USHORT), ("MaximumLength", wintypes.USHORT), ("Buffer", ctypes.c_void_p)]


class _PdhValue(ctypes.Structure):
    _fields_ = [("CStatus", wintypes.DWORD), ("largeValue", ctypes.c_longlong)]


_k32.OpenProcess.restype = wintypes.HANDLE
_k32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
_k32.CloseHandle.argtypes = (wintypes.HANDLE,)
_k32.TerminateProcess.argtypes = (wintypes.HANDLE, wintypes.UINT)
_k32.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
_k32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
_k32.CreateToolhelp32Snapshot.argtypes = (wintypes.DWORD, wintypes.DWORD)
_k32.Process32FirstW.argtypes = (wintypes.HANDLE, ctypes.POINTER(_ProcessEntry32W))
_k32.Process32NextW.argtypes = (wintypes.HANDLE, ctypes.POINTER(_ProcessEntry32W))
_k32.K32GetProcessMemoryInfo.argtypes = (wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD)
_k32.K32GetPerformanceInfo.argtypes = (ctypes.c_void_p, wintypes.DWORD)
_k32.GetProcessTimes.argtypes = (wintypes.HANDLE,) + (ctypes.POINTER(wintypes.FILETIME),) * 4
_k32.CreateJobObjectW.restype = wintypes.HANDLE
_k32.CreateJobObjectW.argtypes = (ctypes.c_void_p, wintypes.LPCWSTR)
_k32.SetInformationJobObject.argtypes = (wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD)
_k32.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
_k32.TerminateJobObject.argtypes = (wintypes.HANDLE, wintypes.UINT)
_ntdll.NtQueryInformationProcess.argtypes = (wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.ULONG,
                                             ctypes.POINTER(wintypes.ULONG))  # fmt: skip
_pdh.PdhOpenQueryW.argtypes = (wintypes.LPCWSTR, ctypes.c_size_t, ctypes.POINTER(wintypes.HANDLE))
_pdh.PdhAddEnglishCounterW.argtypes = (wintypes.HANDLE, wintypes.LPCWSTR, ctypes.c_size_t,
                                       ctypes.POINTER(wintypes.HANDLE))  # fmt: skip
_pdh.PdhCollectQueryData.argtypes = (wintypes.HANDLE,)
_pdh.PdhGetFormattedCounterValue.argtypes = (wintypes.HANDLE, wintypes.DWORD, ctypes.c_void_p,
                                             ctypes.POINTER(_PdhValue))  # fmt: skip

PDH_COUNTERS = {
    "free_zero": r"\Memory\Free & Zero Page List Bytes",
    "standby_normal": r"\Memory\Standby Cache Normal Priority Bytes",
    "standby_reserve": r"\Memory\Standby Cache Reserve Bytes",
    "standby_core": r"\Memory\Standby Cache Core Bytes",
    "modified": r"\Memory\Modified Page List Bytes",
}


def available_bytes() -> int:
    status = _MemoryStatusEx()
    status.dwLength = ctypes.sizeof(status)
    if not _k32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise ctypes.WinError(ctypes.get_last_error())
    return status.AvailPhys


class SystemMemory:
    """System-wide memory figures in GiB (PDH counters missing on this machine are reported as None)."""

    def __init__(self) -> None:
        self._query = wintypes.HANDLE()
        if _pdh.PdhOpenQueryW(None, 0, ctypes.byref(self._query)) != 0:
            raise OSError("PdhOpenQueryW failed")
        self._counters: dict[str, wintypes.HANDLE] = {}
        self.missing: list[str] = []
        for key, path in PDH_COUNTERS.items():
            handle = wintypes.HANDLE()
            if _pdh.PdhAddEnglishCounterW(self._query, path, 0, ctypes.byref(handle)) == 0:
                self._counters[key] = handle
            else:
                self.missing.append(path)

    def sample(self) -> dict:
        status = _MemoryStatusEx()
        status.dwLength = ctypes.sizeof(status)
        _k32.GlobalMemoryStatusEx(ctypes.byref(status))
        perf = _PerformanceInformation()
        perf.cb = ctypes.sizeof(perf)
        _k32.K32GetPerformanceInfo(ctypes.byref(perf), perf.cb)
        page = perf.PageSize
        out = {
            "total": status.TotalPhys / GIB,
            "available": status.AvailPhys / GIB,
            "system_cache": perf.SystemCache * page / GIB,
            "commit": perf.CommitTotal * page / GIB,
            "commit_limit": perf.CommitLimit * page / GIB,
            "commit_peak": perf.CommitPeak * page / GIB,
            "kernel_nonpaged": perf.KernelNonpaged * page / GIB,
        }
        _pdh.PdhCollectQueryData(self._query)
        for key in PDH_COUNTERS:
            value = None
            handle = self._counters.get(key)
            if handle is not None:
                v = _PdhValue()
                if _pdh.PdhGetFormattedCounterValue(handle, 0x00000400, None, ctypes.byref(v)) == 0:  # PDH_FMT_LARGE
                    value = v.largeValue / GIB
            out[key] = value
        parts = [out[k] for k in ("standby_normal", "standby_reserve", "standby_core")]
        out["standby"] = sum(parts) if all(p is not None for p in parts) else None
        return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in out.items()}


def _snapshot() -> list[tuple[int, int, str]]:
    """(pid, parent pid, exe name) of every process."""
    snap = _k32.CreateToolhelp32Snapshot(0x00000002, 0)  # TH32CS_SNAPPROCESS
    if snap in (None, wintypes.HANDLE(-1).value):
        raise ctypes.WinError(ctypes.get_last_error())
    rows = []
    try:
        entry = _ProcessEntry32W()
        entry.dwSize = ctypes.sizeof(entry)
        ok = _k32.Process32FirstW(snap, ctypes.byref(entry))
        while ok:
            rows.append((entry.th32ProcessID, entry.th32ParentProcessID, entry.szExeFile))
            ok = _k32.Process32NextW(snap, ctypes.byref(entry))
    finally:
        _k32.CloseHandle(snap)
    return rows


def _creation_time(handle) -> int:
    times = [wintypes.FILETIME() for _ in range(4)]
    if not _k32.GetProcessTimes(handle, *(ctypes.byref(t) for t in times)):
        return 0
    return (times[0].dwHighDateTime << 32) | times[0].dwLowDateTime


def _command_line(handle) -> str:
    buf = ctypes.create_string_buffer(1 << 16)
    size = wintypes.ULONG()
    if _ntdll.NtQueryInformationProcess(handle, 60, buf, len(buf), ctypes.byref(size)) != 0:  # CommandLine
        return ""
    us = _UnicodeString.from_buffer(buf)
    return ctypes.wstring_at(us.Buffer, us.Length // 2) if us.Buffer else ""


def _memory(handle) -> tuple[int, int, int | None] | None:
    """(working set, private bytes, shared commit) of a process; shared commit is None where Windows does not report it
    (``PROCESS_MEMORY_COUNTERS_EX2`` needs Windows 10 1809 or later)."""
    counters = _ProcessMemoryCountersEx2()
    counters.cb = ctypes.sizeof(counters)
    if _k32.K32GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
        return counters.WorkingSetSize, counters.PrivateUsage, counters.SharedCommitUsage
    plain = _ProcessMemoryCountersEx()
    plain.cb = ctypes.sizeof(plain)
    if not _k32.K32GetProcessMemoryInfo(handle, ctypes.byref(plain), plain.cb):
        return None
    return plain.WorkingSetSize, plain.PrivateUsage, None


def module_of(command_line: str) -> str | None:
    """The module a Python command line runs (``-m <module>``), or None."""
    parts = command_line.split()
    for i, part in enumerate(parts[:-1]):
        if part == "-m":
            return parts[i + 1].strip('"')
    return None


def role_of(exe: str, command_line: str) -> str:
    exe, cmd = exe.lower(), command_line.lower()
    if exe == "msedge.exe":
        return "edge"
    if exe == "llama-server.exe":
        return "director"
    if exe == "node.exe":
        return "playwright_driver"
    if exe.startswith("python"):
        module = module_of(cmd)
        if module in MODULE_ROLES:
            return MODULE_ROLES[module]
        if module == "pytest" or "pytest" in cmd.split():
            return "pytest"
        if module is not None and module.startswith(APP_PACKAGE + "."):
            return "app:" + module.removeprefix(APP_PACKAGE + ".")
        return "python_other"
    return "other:" + exe


class ProcessTree:
    """Memory of every process descending from ``root_pid`` (creation-time checked against PID reuse)."""

    def __init__(self, root_pid: int) -> None:
        self.root = root_pid
        self.known: dict[tuple[int, int], dict] = {}  # (pid, creation) -> {"exe", "role", "cmd"}

    def sample(self) -> list[dict]:
        children: dict[int, list[tuple[int, str]]] = {}
        for pid, ppid, exe in _snapshot():
            if pid != ppid:
                children.setdefault(ppid, []).append((pid, exe))
        rows: list[dict] = []
        stack = [(self.root, "python.exe", 0)]
        seen: set[int] = set()
        while stack:
            pid, exe, parent_created = stack.pop()
            if pid in seen:
                continue
            seen.add(pid)
            handle = _k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
            if not handle:
                continue
            try:
                created = _creation_time(handle)
                if created < parent_created:  # a reused parent PID: not ours
                    continue
                key = (pid, created)
                info = self.known.get(key)
                if info is None:
                    cmd = _command_line(handle)
                    info = self.known[key] = {"pid": pid, "exe": exe, "role": role_of(exe, cmd), "cmd": cmd[:300]}
                mem = _memory(handle)
            finally:
                _k32.CloseHandle(handle)
            if mem is not None:
                rows.append({"pid": pid, "role": info["role"], "ws": mem[0], "private": mem[1], "shared": mem[2]})
            stack.extend((child, child_exe, created) for child, child_exe in children.get(pid, ()))
        return rows


def _kill_marker_edges(marker: str) -> list[int]:
    killed = []
    if not marker:
        return killed
    for pid, _ppid, exe in _snapshot():
        if exe.lower() != "msedge.exe":
            continue
        handle = _k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_TERMINATE, False, pid)
        if not handle:
            continue
        try:
            if marker.lower() in _command_line(handle).lower() and _k32.TerminateProcess(handle, 1):
                killed.append(pid)
        finally:
            _k32.CloseHandle(handle)
    return killed


class _KillOnCloseJob:
    def __init__(self) -> None:
        class Basic(ctypes.Structure):
            _fields_ = [("a", ctypes.c_int64), ("b", ctypes.c_int64), ("LimitFlags", wintypes.DWORD),
                        ("c", ctypes.c_size_t), ("d", ctypes.c_size_t), ("e", wintypes.DWORD),
                        ("f", ctypes.c_size_t), ("g", wintypes.DWORD), ("h", wintypes.DWORD)]  # fmt: skip

        class Extended(ctypes.Structure):
            _fields_ = [("Basic", Basic), ("Io", ctypes.c_ulonglong * 6)] + [(n, ctypes.c_size_t) for n in "wxyz"]

        self.handle = _k32.CreateJobObjectW(None, None)
        if not self.handle:
            raise ctypes.WinError(ctypes.get_last_error())
        info = Extended()
        info.Basic.LimitFlags = 0x00002000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not _k32.SetInformationJobObject(self.handle, 9, ctypes.byref(info), ctypes.sizeof(info)):
            raise ctypes.WinError(ctypes.get_last_error())

    def assign(self, pid: int) -> None:
        proc = _k32.OpenProcess(PROCESS_SET_QUOTA | PROCESS_TERMINATE, False, pid)
        if not proc:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            if not _k32.AssignProcessToJobObject(self.handle, proc):
                raise ctypes.WinError(ctypes.get_last_error())
        finally:
            _k32.CloseHandle(proc)

    def terminate(self) -> None:
        _k32.TerminateJobObject(self.handle, GUARD_EXIT)


def _alive(pid: int, created: int, wait_ms: int = 10_000) -> bool:
    handle = _k32.OpenProcess(SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        return False
    try:
        return _creation_time(handle) == created and _k32.WaitForSingleObject(handle, wait_ms) != 0
    finally:
        _k32.CloseHandle(handle)


def summarize(samples: list[dict], marks: list[dict], peaks: dict, start: float) -> dict:
    marks = sorted(marks, key=lambda m: m["t"])

    def phase_at(t: float) -> str:
        current = "before_first_mark"
        for m in marks:
            if m["t"] <= t:
                current = m["phase"]
        return current

    def extreme(key: str, pick) -> dict | None:
        rows = [s for s in samples if s["sys"].get(key) is not None]
        if not rows:
            return None
        s = pick(rows, key=lambda r: r["sys"][key])
        return {"gib": s["sys"][key], "at_s": s["rel_s"], "phase": phase_at(s["t"])}

    phases: dict[str, dict] = {}
    for s in samples:
        p = phases.setdefault(phase_at(s["t"]), {"from_s": s["rel_s"], "to_s": s["rel_s"], "min_available": 1e9,
                                                 "min_free_zero": 1e9, "max_standby": 0.0, "max_commit": 0.0})  # fmt: skip
        p["to_s"] = s["rel_s"]
        sy = s["sys"]
        p["min_available"] = min(p["min_available"], sy["available"])
        if sy.get("free_zero") is not None:
            p["min_free_zero"] = min(p["min_free_zero"], sy["free_zero"])
        if sy.get("standby") is not None:
            p["max_standby"] = max(p["max_standby"], sy["standby"])
        p["max_commit"] = max(p["max_commit"], sy["commit"])
        p["roles_ws_gib"] = {r: max(p.get("roles_ws_gib", {}).get(r, 0.0), v["ws"]) for r, v in s["roles"].items()}
    role_peaks: dict[str, dict] = {}
    for s in samples:
        for r, v in s["roles"].items():
            rp = role_peaks.setdefault(r, {"ws_gib": 0.0, "private_gib": 0.0, "shared_gib": 0.0})
            if v["ws"] > rp["ws_gib"]:
                rp.update(ws_gib=v["ws"], ws_at_s=s["rel_s"], ws_phase=phase_at(s["t"]))
            if v["private"] > rp["private_gib"]:
                rp.update(private_gib=v["private"], private_at_s=s["rel_s"], private_phase=phase_at(s["t"]))
            if (v.get("shared") or 0.0) > rp["shared_gib"]:
                rp.update(shared_gib=v["shared"], shared_at_s=s["rel_s"], shared_phase=phase_at(s["t"]))
    return {
        "samples": len(samples),
        "min_available": extreme("available", min),
        "min_free_zero": extreme("free_zero", min),
        "max_standby": extreme("standby", max),
        "max_modified": extreme("modified", max),
        "max_system_cache": extreme("system_cache", max),
        "max_commit": extreme("commit", max),
        "commit_limit_gib": samples[-1]["sys"]["commit_limit"] if samples else None,
        "role_peaks": role_peaks,
        "pid_peaks": sorted(peaks.values(), key=lambda p: -p["ws_gib"]),
        "phases": phases,
        "marks": [{"phase": m["phase"], "at_s": round(m["t"] - start, 2)} for m in marks],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--guard-gib", type=float, default=6.0)
    parser.add_argument("--interval", type=float, default=1.0)
    parser.add_argument("--edge-marker", default="", help="kill msedge.exe whose command line contains this")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("no command after --")
    args.out.mkdir(parents=True, exist_ok=True)
    marks_path, samples_path = args.out / "marks.jsonl", args.out / "samples.jsonl"
    marks_path.write_text("", encoding="utf-8")

    system = SystemMemory()
    baseline = system.sample()
    print(f"memwatch: baseline {json.dumps(baseline)}; missing counters {system.missing}", flush=True)
    guard_bytes = int(args.guard_gib * GIB)
    if available_bytes() < guard_bytes:
        print("memwatch: available memory is already below the guard; not starting", flush=True)
        return GUARD_EXIT

    job = _KillOnCloseJob()
    env = dict(os.environ, **{MARKS_ENV: str(marks_path)})
    start = time.time()
    proc = subprocess.Popen(command, env=env)
    job.assign(proc.pid)
    tree = ProcessTree(proc.pid)
    tripped: dict = {}
    done = threading.Event()

    def guard() -> None:
        while not done.wait(0.25):
            avail = available_bytes()
            if avail < guard_bytes:
                tripped.update(at_s=round(time.time() - start, 2), available_gib=round(avail / GIB, 3))
                job.terminate()
                tripped["edges_killed"] = _kill_marker_edges(args.edge_marker)
                print(f"memwatch: GUARD TRIPPED {tripped}; the job was terminated", flush=True)
                return

    threading.Thread(target=guard, name="memwatch-guard", daemon=True).start()
    samples: list[dict] = []
    peaks: dict[tuple[int, str], dict] = {}
    with open(samples_path, "w", encoding="utf-8") as out:
        while True:
            t = time.time()
            sysmem = system.sample()
            roles: dict[str, dict] = {}
            for row in tree.sample():
                r = roles.setdefault(row["role"], {"ws": 0.0, "private": 0.0, "shared": 0.0, "n": 0})
                r["ws"] += row["ws"] / GIB
                r["private"] += row["private"] / GIB
                r["shared"] += (row["shared"] or 0) / GIB
                r["n"] += 1
                peak = peaks.setdefault((row["pid"], row["role"]), {"pid": row["pid"], "role": row["role"],
                                                                    "ws_gib": 0.0, "private_gib": 0.0,
                                                                    "shared_gib": 0.0})  # fmt: skip
                peak["ws_gib"] = round(max(peak["ws_gib"], row["ws"] / GIB), 3)
                peak["private_gib"] = round(max(peak["private_gib"], row["private"] / GIB), 3)
                peak["shared_gib"] = round(max(peak["shared_gib"], (row["shared"] or 0) / GIB), 3)
            roles = {k: {"ws": round(v["ws"], 3), "private": round(v["private"], 3), "shared": round(v["shared"], 3),
                         "n": v["n"]} for k, v in roles.items()}  # fmt: skip
            sample = {"t": t, "rel_s": round(t - start, 2), "sys": sysmem, "roles": roles}
            samples.append(sample)
            out.write(json.dumps(sample) + "\n")
            out.flush()
            try:
                code = proc.wait(max(0.0, args.interval - (time.time() - t)))
                break
            except subprocess.TimeoutExpired:
                pass
    done.set()
    job.terminate()  # anything the command left behind
    leftovers = [dict(info, created=key[1]) for key, info in tree.known.items() if _alive(key[0], key[1])]
    edges = _kill_marker_edges(args.edge_marker)
    marks = [json.loads(line) for line in marks_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    summary = summarize(samples, marks, peaks, start)
    summary.update(exit_code=code, guard=tripped or None, guard_gib=args.guard_gib, baseline=baseline,
                   leftovers=[{k: v for k, v in x.items() if k != "cmd"} | {"cmd": x["cmd"][:120]} for x in leftovers],
                   marker_edges_killed_after=edges, processes=sorted(tree.known.values(), key=lambda i: i["pid"]))  # fmt: skip
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("memwatch summary:\n" + json.dumps({k: v for k, v in summary.items() if k != "processes"}, indent=2))
    return GUARD_EXIT if tripped else code


if __name__ == "__main__":
    sys.exit(main())
