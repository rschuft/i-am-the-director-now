"""Real S13 release acceptance on the target PC: the app as ``scripts\\start.ps1`` starts it, driven
through headless Microsoft Edge like a user, then crash recovery and a clean Ctrl+C stop.

Both tests run ``pwsh -File scripts\\start.ps1 -Port N`` in a headless pseudo console (ConPTY, no
window; helpers from ``test_console_lifecycle``) with the startup warm-up on, and drive the built
page in system Edge (``channel="msedge"``, headless; helpers from ``test_browser_smoke``). Media and
scene memory land in the real ``.local`` tree, as for a user.

- :func:`test_release_session_literal_seeded_and_prompt_edit`: app-ready and worker-ready times;
  a literal upload -> A0 idle (prompt-cache hit from the warm-up?) -> "set the table" -> a second
  independent direction; a seeded upload (the upload shows at once, the opening action plays, its
  last frame is A0) -> one direction; an edit of ``.local\\config\\director.system.md`` (restored
  byte-exactly) -> one direction recorded with the new prompt SHA. Same GPU worker and director
  throughout, per-job file reads (only the text encoder is re-read), VRAM/RAM, seams, Ctrl+C stop.
  The product as installed: file sizes come from the bundles the launched app selected
  (``/api/state`` ``diagnostics.models``, overrides included), recorded in the evidence.
- :func:`test_crash_recovery_worker_kill_then_app_kill_then_clean_stop`: (i) only the GPU worker is
  killed mid-render: the idle keeps looping, the revision fails, the next direction runs on a new
  worker generation; (ii) the whole app tree is killed mid-render and started again: the committed
  head is served at once, the interrupted revision is failed, the reloaded page loops the head idle
  and a new direction renders from the persisted head anchor; Ctrl+C stops everything.

Evidence goes to ``<tmp_path>/s13-*.json`` (and printed); screenshots to ``IATDN_SHOTS_DIR``.
Checks are collected and asserted at the end, so one run always writes its whole evidence.
Opt-in, gated on the verified model bundles and a built web/dist; run each in the foreground under
memwatch:
    .venv\\Scripts\\python.exe -I tests\\windows_gpu\\memwatch.py --out <dir> --edge-marker <dir> --
        <abs python.exe> -I -m pytest -m windows_gpu tests/windows_gpu/test_release_acceptance.py::<test>
        -s --basetemp <dir>
"""

from __future__ import annotations

import ctypes
import hashlib
import importlib.util
import json
import os
import re
import socket
import sqlite3
import subprocess
import sys
import time
from ctypes import wintypes
from pathlib import Path

import httpx
import pytest

from i_am_the_director_now.inference import recipe
from i_am_the_director_now.settings import load_settings
from i_am_the_director_now.steering.prompt_loader import normalize_prompt

REPO = Path(__file__).resolve().parents[2]
SETTINGS = load_settings()


def _sibling(name: str):
    spec = importlib.util.spec_from_file_location(f"_iatdn_s13b_{name}", Path(__file__).with_name(f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


console = _sibling("test_console_lifecycle")  # ConPTY, process tree, start.ps1 launch
browser = _sibling("test_browser_smoke")  # player waits, loop and S09 frame evidence

pytestmark = [pytest.mark.windows_gpu, pytest.mark.skipif(sys.platform != "win32", reason="Windows app")]
SKIP = console.SKIP or browser.SKIP

LITERAL_IMAGE = REPO / "tests" / "fixtures" / "images" / "person_beside_table.jpg"
SEEDED_IMAGE = REPO / "tests" / "fixtures" / "images" / "portrait.jpg"
FIRST, SECOND = "set the table", "she looks toward the window and smiles"
SEED_PROMPT = "he smiles and slowly turns his head toward the window"
SEEDED_DIRECTION = "he nods slowly"
EDIT_DIRECTION = "he looks back toward the camera"
EDIT_LINE = b"- Keep every description concrete and brief.\n"
CRASH_KILLED_WORKER = "he raises his eyebrows"
CRASH_RETRY = "he tilts his head slightly"
CRASH_KILLED_APP = "he leans back a little"
CRASH_AFTER_RESTART = "he looks down and smiles"

RENDER_CEILING_MS = 1_800_000  # hang bounds, not expected durations
READY_CEILING_S = 180.0
WORKER_CEILING_S = 900.0
IDLE_LABEL = hashlib.sha256(recipe.IDLE_PROMPT.encode("utf-8")).hexdigest()[:12]
WORKER_LOG = SETTINGS.logs_dir / "gpu-worker.log"
PROMPT_FILE = SETTINGS.local_dir / "config" / "director.system.md"
GIB = float(1 << 30)


def _te_bytes(models: dict) -> int:
    """The text encoder the running app selected (``diagnostics.models``: overrides included)."""
    return next(f["bytes"] for f in models["gpu"]["files"] if f["role"].startswith("text_encoders/"))


# --- process and machine probes ----------------------------------------------------------------

_k32 = ctypes.WinDLL("kernel32", use_last_error=True)
_k32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
_k32.OpenProcess.restype = wintypes.HANDLE
_k32.CloseHandle.argtypes = (wintypes.HANDLE,)
_k32.TerminateProcess.argtypes = (wintypes.HANDLE, wintypes.UINT)


class _IoCounters(ctypes.Structure):
    _fields_ = [(n, ctypes.c_ulonglong) for n in ("ReadOps", "WriteOps", "OtherOps", "ReadBytes", "WriteBytes",
                                                   "OtherBytes")]  # fmt: skip


class _MemCounters(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
        (n, ctypes.c_size_t) for n in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                                       "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
                                       "PagefileUsage", "PeakPagefileUsage", "PrivateUsage")]  # fmt: skip


_k32.GetProcessIoCounters.argtypes = (wintypes.HANDLE, ctypes.POINTER(_IoCounters))
_k32.K32GetProcessMemoryInfo.argtypes = (wintypes.HANDLE, ctypes.POINTER(_MemCounters), wintypes.DWORD)


def _proc(pid: int) -> dict | None:
    """File bytes read so far, working set and private bytes of ``pid`` (None once it is gone)."""
    h = _k32.OpenProcess(0x1000 | 0x0010, False, pid)  # QUERY_LIMITED_INFORMATION | VM_READ
    if not h:
        return None
    try:
        io, mem = _IoCounters(), _MemCounters()
        mem.cb = ctypes.sizeof(mem)
        if not _k32.GetProcessIoCounters(h, ctypes.byref(io)) or not _k32.K32GetProcessMemoryInfo(
            h, ctypes.byref(mem), mem.cb
        ):
            return None
        return {"read_bytes": int(io.ReadBytes), "ws_gib": round(mem.WorkingSetSize / GIB, 2),
                "private_gib": round(mem.PrivateUsage / GIB, 2)}  # fmt: skip
    finally:
        _k32.CloseHandle(h)


def _kill(pid: int) -> bool:
    h = _k32.OpenProcess(0x0001, False, pid)  # PROCESS_TERMINATE
    if not h:
        return False
    try:
        return bool(_k32.TerminateProcess(h, 1))
    finally:
        _k32.CloseHandle(h)


def _gpu_used_mib() -> int:
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True, creationflags=0x08000000).stdout  # fmt: skip
    return int(out.strip().splitlines()[0])


def _worker_log() -> str:
    try:
        return WORKER_LOG.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _cache_lines(text: str) -> list[str]:
    return re.findall(r"prompt encoding cache (hit|miss) ([0-9a-f]{12})", text)


def _last_mem(text: str) -> str | None:
    found = re.findall(r" mem [^:]*: (ws=.*)", text)
    return found[-1] if found else None


def _wait_log(pattern: str, start: int, ceiling_s: float, count: int = 1) -> str:
    """Wait until the worker log (from offset ``start``) holds ``count`` matches of ``pattern``."""
    rx = re.compile(pattern)
    deadline = time.monotonic() + ceiling_s
    while True:
        text = _worker_log()[start:]
        if len(rx.findall(text)) >= count:
            return text
        assert time.monotonic() < deadline, f"worker log never showed {pattern!r}:\n{text[-2000:]}"
        time.sleep(0.2)


def _scene_rows(revisions: list[int]) -> dict[int, dict]:
    db = sqlite3.connect(f"file:{SETTINGS.state_db_file.as_posix()}?mode=ro", uri=True, timeout=10)
    try:
        db.row_factory = sqlite3.Row
        marks = ",".join("?" * len(revisions))
        rows = db.execute(f"SELECT revision, kind, status, instruction, director_prompt_sha256, error, gpu_bundle_id, "
                          f"cpu_director_id FROM scenes "
                          f"WHERE revision IN ({marks})", revisions).fetchall()  # fmt: skip
        return {r["revision"]: dict(r) for r in rows}
    finally:
        db.close()


def _part(bundle_id: str, part: str = "action") -> dict:
    return json.loads((SETTINGS.media_published_dir / bundle_id / f"{part}.part.json").read_text(encoding="ascii"))


def _manifest(bundle_id: str) -> dict:
    return json.loads((SETTINGS.media_published_dir / bundle_id / "manifest.json").read_text(encoding="ascii"))


# --- the app in a console ------------------------------------------------------------------------


class ConsoleApp:
    """``start.ps1`` in a headless console: ready times, the warm worker, Ctrl+C or a hard kill."""

    def __init__(self, port: int) -> None:
        self.port = port
        self.launched = time.monotonic()
        self.console = console._launch(port)
        self.watched = None
        self.closed = False

    def wait_ready(self) -> dict:
        ready = self.console.wait_for(rf"is ready at http://127\.0\.0\.1:{self.port}/ \(started in ([0-9.]+) s",
                                      READY_CEILING_S)  # fmt: skip
        assert ready, self.console.text()[-3000:]
        return {"app_ready_s": round(time.monotonic() - self.launched, 2), "app_reported_s": float(ready.group(1))}

    def wait_worker(self) -> dict:
        warm = self.console.wait_for(r"GPU worker ready in ([0-9.]+) s \(generation (\d+), worker pid (\d+)\)",
                                     WORKER_CEILING_S)  # fmt: skip
        assert warm, self.console.text()[-3000:]
        return {"worker_ready_s": round(time.monotonic() - self.launched, 2), "worker_reported_s": float(warm.group(1)),
                "generation": int(warm.group(2)), "worker_pid": int(warm.group(3))}  # fmt: skip

    def tree(self) -> list[tuple[int, int, str]]:
        return console._tree(self.console)

    def ctrl_c(self) -> dict:
        tree = self.tree()
        self.watched = console.Watched(tree)
        t0 = time.monotonic()
        self.console.type(b"\x03")
        code, alive = console._ensure_gone(self.console, self.watched, console.STOP_CEILING_S)
        return {"ctrl_c_to_exit_s": round(time.monotonic() - t0, 2), "pwsh_exit_code": code, "left_running": alive,
                "stopped_line": "Stopped." in self.console.text(),
                "tree": [f"{exe}:{pid}" for pid, _, exe in tree]}  # fmt: skip

    def hard_kill(self) -> dict:
        tree = self.tree()
        self.watched = console.Watched(tree)
        t0 = time.monotonic()
        self.watched.kill_all()  # TerminateProcess on every process of the tree, pwsh included
        alive = self.watched.alive_after(30.0)
        return {"killed": [f"{exe}:{pid}" for pid, _, exe in tree], "left_running": alive,
                "kill_to_gone_s": round(time.monotonic() - t0, 2)}  # fmt: skip

    def close(self) -> None:
        """Idempotent: the console and every handle are released exactly once."""
        if self.closed:
            return
        self.closed = True
        if self.watched is None:
            self.watched = console.Watched(self.tree())
        self.watched.kill_all()  # no-op for processes already gone
        self.watched.close()
        self.console.close_console(30)
        self.console.dispose()


def _http(port: int) -> httpx.Client:
    http = httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=httpx.Timeout(30.0, read=60.0))
    assert http.get("/").status_code == 200  # the launch token cookie
    return http


# --- the browser -----------------------------------------------------------------------------------


class Edge:
    def __init__(self, tmp_path: Path, shots: Path, evidence: dict) -> None:
        self.profile, temp = tmp_path / "edge-profile", tmp_path / "edge-temp"
        temp.mkdir(exist_ok=True)
        self.saved = {k: os.environ.get(k) for k in ("TEMP", "TMP")}
        os.environ["TEMP"] = os.environ["TMP"] = str(temp)  # Playwright's driver and Edge inherit it
        self.playwright = browser.sync_playwright().start()
        self.context = self.playwright.chromium.launch_persistent_context(
            str(self.profile), channel="msedge", headless=True, viewport={"width": 1600, "height": 1000},
            args=["--autoplay-policy=no-user-gesture-required"],
        )  # fmt: skip
        self.page = self.context.new_page()
        self.shots, self.evidence = shots, evidence
        evidence.setdefault("shots", [])

    def shot(self, name: str) -> None:
        path = self.shots / f"{name}.png"
        self.page.screenshot(path=str(path))
        self.evidence["shots"].append(str(path))

    def close(self) -> list[int]:
        try:
            self.context.close()
        finally:
            self.playwright.stop()
            for k, v in self.saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        deadline = time.monotonic() + 15.0  # Edge's processes exit shortly after the context closes
        while (left := browser._edge_processes(str(self.profile))) and time.monotonic() < deadline:
            time.sleep(0.5)
        return left


def _open_seed_panel(page) -> None:
    if not page.get_by_test_id("seed-panel").is_visible():
        page.locator("form.direction button", has_text="Add image").click()
    browser.expect(page.get_by_test_id("seed-panel")).to_be_visible()


def _showing(page) -> tuple[str | None, str | None]:
    player = page.get_by_test_id("player")
    return player.get_attribute("data-showing"), player.get_attribute("data-bundle")


def _page_state(edge: Edge) -> dict:
    """Evidence when a run ends early: what the page shows and its last playback events."""
    try:
        return edge.page.evaluate("""() => {
            const p = document.querySelector('[data-testid=player]');
            const s = document.querySelector('[data-testid=status]');
            return {showing: p && p.dataset.showing, bundle: p && p.dataset.bundle, url: location.href,
                    status: s && s.innerText, status_class: s && s.className,
                    playback_tail: (window.__iatdnPlayback || []).slice(-25)};
        }""")  # fmt: skip
    except Exception as exc:  # the page may be gone; the evidence must still be written
        return {"error": f"{type(exc).__name__}: {exc}"[:300]}


class Checks:
    def __init__(self, evidence: dict) -> None:
        self.items = evidence.setdefault("checks", {})

    def __call__(self, name: str, ok: bool, detail=None) -> bool:
        self.items[name] = {"ok": bool(ok), **({"detail": detail} if detail is not None else {})}
        return bool(ok)

    def failed(self) -> dict:
        return {k: v for k, v in self.items.items() if not v["ok"]}


def _direct(edge: Edge, http: httpx.Client, text: str, prev_bundle: str, name: str, check: Checks) -> dict:
    """One direction through the page: submit -> action on screen -> played whole -> its idle loops."""
    page = edge.page
    status, player = page.get_by_test_id("status"), page.get_by_test_id("player")
    out: dict = {"instruction": text}
    log_start = len(_worker_log())
    box = page.get_by_test_id("direction")
    box.fill(text)
    t0 = time.perf_counter()
    browser._mark(f"{name}_render")
    box.press("Enter")
    browser.expect(status).to_contain_text("Rendering next scene", timeout=30_000)
    bundle = browser._wait_showing(page, "action", bundle_not=prev_bundle, timeout_ms=RENDER_CEILING_MS)
    out["submit_to_action_on_screen_s"] = round(time.perf_counter() - t0, 2)
    out["bundle"] = bundle
    browser._mark(f"{name}_action_playing")
    page.wait_for_function("document.querySelector('video[data-active=true]').currentTime > 5", timeout=60_000,
                           polling=50)  # fmt: skip
    edge.shot(f"s13-{name}-action")
    browser._wait_showing(page, "idle", timeout_ms=120_000)
    out["next_idle_bundle"] = player.get_attribute("data-bundle")
    out["next_idle"] = browser._loops(page, 4500)
    edge.shot(f"s13-{name}-idle")
    log = page.evaluate("window.__iatdnPlayback || []")
    rows = [(e["kind"], e.get("showing"), e["url"], e["t"], e.get("position"), e.get("duration")) for e in log
            if e["kind"] in ("show", "ended")]  # fmt: skip
    steps = [(k, s, u) for k, s, u, *_ in rows]
    prev_idle, action_url, idle_url = (f"/media/{prev_bundle}/idle.mp4", f"/media/{bundle}/action.mp4",
                                       f"/media/{bundle}/idle.mp4")  # fmt: skip
    out["steps_tail"] = steps[-4:]
    ended = next((r for r in rows if r[0] == "ended" and r[2] == action_url), None)
    out["action_ended"] = None if ended is None else {"position_s": ended[4], "duration_s": ended[5]}
    out["frames"] = browser._frame_evidence(page, prev_bundle, bundle)
    state = http.get("/api/state").json()
    record = next(r for r in state["revisions"] if r["media"] and r["media"]["bundle_id"] == bundle)
    out["revision"] = record["revision"]
    out["timings_ms"] = record["timings_ms"]
    out["resolved_prompt"] = record["resolved_prompt"]
    out["direction_mode"] = record["direction_mode"]
    part, idle_part = _part(bundle)["provenance"], _part(bundle, "idle")["provenance"]
    out["worker"] = {k: part["worker"][k] for k in ("worker_pid", "load_count", "cuda_init_count", "timings")}
    out["idle_worker_pid"] = idle_part.get("worker", {}).get("worker_pid")
    out["conditioning_sha256"] = part["conditioning"][0]["sha256"]
    out["director_source"] = part["director"]["source"] if part.get("director") else None
    text_log = _worker_log()[log_start:]
    out["prompt_cache"] = _cache_lines(text_log)
    out["worker_mem_last"] = _last_mem(text_log)

    check(f"{name}: action played whole then its idle",
          steps[-4:] == [("ended", None, prev_idle), ("show", "action", action_url), ("ended", None, action_url),
                         ("show", "idle", idle_url)] and ended is not None and ended[5]
          and ended[4] >= ended[5] - 1.5 / 24, out["steps_tail"])  # fmt: skip
    check(f"{name}: no stall in the action", out["frames"]["action"]["stalls"] == 0, out["frames"]["action"])
    check(f"{name}: next idle loops", out["next_idle"]["wraps"] >= 1 and out["next_idle"]["paused_samples"] == 0
          and out["next_idle_bundle"] == bundle, out["next_idle"])  # fmt: skip
    for seam in ("a0_seam", "action_end"):
        s = out["frames"][seam]
        check(f"{name}: {seam} within S09 bounds (gap <= 58.3 ms, start <= 166.7 ms)",
              bool(s) and s["gap_ms"] is not None and s["gap_ms"] <= 58.4
              and (s["start_ms"] is None or s["start_ms"] <= 166.8), s)  # fmt: skip
    return out


# --- 1. the release session ----------------------------------------------------------------------


@pytest.mark.skipif(SKIP is not None, reason=SKIP or "")
def test_release_session_literal_seeded_and_prompt_edit(tmp_path) -> None:
    port = console._free_port()
    shots = Path(os.environ.get("IATDN_SHOTS_DIR") or tmp_path / "shots")
    shots.mkdir(parents=True, exist_ok=True)
    evidence: dict = {"port": port}
    check = Checks(evidence)
    original_prompt = PROMPT_FILE.read_bytes()
    evidence["gpu_baseline_mib"] = _gpu_used_mib()
    browser._mark("launch")
    app = ConsoleApp(port)
    edge = None
    stopped = False
    try:
        evidence["start"] = app.wait_ready()
        browser._mark("app_ready")
        http = _http(port)
        state = http.get("/api/state").json()
        evidence["restored_head"] = state["current"] and state["current"]["bundle_id"]
        evidence["models"] = state["diagnostics"]["models"]  # the bundles this launch selected (overrides included)
        te_bytes = _te_bytes(evidence["models"])
        evidence["director_status"] = http.get("/api/director/status").json()
        director_pid = evidence["director_status"]["server_pid"]
        evidence["start"].update(app.wait_worker())
        browser._mark("worker_ready")
        worker_pid = evidence["start"]["worker_pid"]
        warm_log = _worker_log()
        evidence["warmup"] = {"cache": _cache_lines(warm_log), "mem_warmed": _last_mem(warm_log),
                              "proc": _proc(worker_pid), "gpu_used_mib": _gpu_used_mib()}  # fmt: skip
        check("warm-up encoded the idle prompt", ("miss", IDLE_LABEL) in evidence["warmup"]["cache"],
              evidence["warmup"]["cache"])  # fmt: skip

        edge = Edge(tmp_path, shots, evidence)
        page = edge.page
        page.goto(f"http://127.0.0.1:{port}/")
        player, status = page.get_by_test_id("player"), page.get_by_test_id("status")
        if evidence["restored_head"]:
            browser._wait_showing(page, "idle", timeout_ms=60_000, fail_fast=False)  # a past failure may show
            evidence["restored_head_plays"] = browser._loops(page, 3000)
            edge.shot("s13-0-restored-head-idle")
        prev = evidence["restored_head"]

        # --- b. literal session ------------------------------------------------------------
        literal: dict = evidence.setdefault("literal", {})
        io0 = _proc(worker_pid)
        log_start = len(_worker_log())
        _open_seed_panel(page)
        page.get_by_test_id("seed-file").set_input_files(str(LITERAL_IMAGE))
        t0 = time.perf_counter()
        browser._mark("literal_a0")
        page.get_by_test_id("seed-start").click()
        browser._wait_showing(page, "preview", timeout_ms=30_000)
        literal["upload_to_starting_image_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        edge.shot("s13-1-literal-starting-image")
        a0 = browser._wait_showing(page, "idle", bundle_not=prev, timeout_ms=RENDER_CEILING_MS)
        literal["upload_to_a0_idle_s"] = round(time.perf_counter() - t0, 2)
        literal["a0_bundle"] = a0
        literal["a0_idle"] = browser._loops(page, 4500)
        browser.expect(status).to_contain_text("Ready")
        edge.shot("s13-2-literal-a0-idle")
        a0_log = _worker_log()[log_start:]
        literal["a0_prompt_cache"] = _cache_lines(a0_log)
        a0_worker = _part(a0, "idle")["provenance"].get("worker") or {}
        literal["a0_worker_timings"] = a0_worker.get("timings")
        literal["a0_worker_pid"] = a0_worker.get("worker_pid")
        state = http.get("/api/state").json()
        literal["a0_record"] = {k: state["revisions"][-1][k] for k in ("revision", "kind", "status", "timings_ms",
                                                                        "idle_source")}  # fmt: skip
        io1 = _proc(worker_pid)
        literal["a0_read_gib"] = round((io1["read_bytes"] - io0["read_bytes"]) / GIB, 2)
        literal["after_a0"] = {"proc": io1, "gpu_used_mib": _gpu_used_mib(), "worker_mem": _last_mem(a0_log)}
        check("A0 idle is a prompt-cache hit (warm-up)", ("hit", IDLE_LABEL) in literal["a0_prompt_cache"]
              and all(k == "hit" for k, _ in literal["a0_prompt_cache"]), literal["a0_prompt_cache"])  # fmt: skip
        check("A0 idle loops", literal["a0_idle"]["wraps"] >= 1 and literal["a0_idle"]["paused_samples"] == 0,
              literal["a0_idle"])  # fmt: skip

        directions = []
        prev = a0
        for name, text in (("literal-d1", FIRST), ("literal-d2", SECOND)):
            before = _proc(worker_pid)
            d = _direct(edge, http, text, prev, name, check)
            after = _proc(worker_pid)
            d["read_gib"] = round((after["read_bytes"] - before["read_bytes"]) / GIB, 2)
            d["proc_after"], d["gpu_used_mib_after"] = after, _gpu_used_mib()
            d["director_pid"] = http.get("/api/director/status").json()["server_pid"]
            directions.append(d)
            prev = d["bundle"]
        literal["directions"] = directions

        # --- c. seeded session ------------------------------------------------------------
        seeded: dict = evidence.setdefault("seeded", {})
        log_start = len(_worker_log())
        before = _proc(worker_pid)
        _open_seed_panel(page)
        page.get_by_test_id("seed-file").set_input_files(str(SEEDED_IMAGE))
        page.get_by_test_id("seed-prompt").fill(SEED_PROMPT)
        t0 = time.perf_counter()
        browser._mark("seeded_opening")
        page.get_by_test_id("seed-start").click()
        browser._wait_showing(page, "preview", timeout_ms=30_000)
        seeded["upload_to_starting_image_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        state = http.get("/api/state").json()
        preview = state["preview"]
        seeded["preview"] = preview
        seeded["preview_img_src"] = page.locator("[data-testid=player] img").first.get_attribute("src")
        edge.shot("s13-3-seeded-starting-image")
        opening = browser._wait_showing(page, "action", bundle_not=prev, timeout_ms=RENDER_CEILING_MS)
        seeded["upload_to_opening_action_s"] = round(time.perf_counter() - t0, 2)
        seeded["opening_bundle"] = opening
        page.wait_for_function("document.querySelector('video[data-active=true]').currentTime > 5", timeout=60_000,
                               polling=50)  # fmt: skip
        edge.shot("s13-4-seeded-opening-action")
        browser._wait_showing(page, "idle", timeout_ms=120_000)
        seeded["a0_idle"] = browser._loops(page, 4500)
        seeded["a0_idle_bundle"] = player.get_attribute("data-bundle")
        edge.shot("s13-5-seeded-a0-idle")
        after = _proc(worker_pid)
        seeded["opening_read_gib"] = round((after["read_bytes"] - before["read_bytes"]) / GIB, 2)
        seeded["opening_prompt_cache"] = _cache_lines(_worker_log()[log_start:])
        state = http.get("/api/state").json()
        rec = next(r for r in state["revisions"] if r["media"] and r["media"]["bundle_id"] == opening)
        seeded["record"] = {k: rec[k] for k in ("revision", "kind", "status", "instruction", "resolved_prompt",
                                                "direction_mode", "timings_ms")}  # fmt: skip
        anchor = _manifest(opening)["anchor"]
        part = _part(opening)["provenance"]
        seeded["anchor"] = {k: anchor[k] for k in ("source", "frame_index", "sha256")}
        seeded["conditioning"] = part["conditioning"]
        seeded["head_anchor_sha256"] = state["head_anchor"]["sha256"]
        seeded["worker_pid"] = part["worker"]["worker_pid"]
        check("seeded: the upload shows at once as the starting image",
              seeded["upload_to_starting_image_ms"] < 5000 and preview is not None
              and seeded["preview_img_src"] == preview["url"], seeded["upload_to_starting_image_ms"])  # fmt: skip
        check("seeded: the opening renders from the upload as frame-0 replace",
              rec["kind"] == "seeded_opening" and part["conditioning"][0]["binding"] == "replace"
              and part["conditioning"][0]["frame_idx"] == 0 and part["conditioning"][0]["sha256"] == preview["sha256"],
              part["conditioning"])  # fmt: skip
        check("seeded: A0 = the opening's last frame, not the upload",
              anchor["source"] == "action_last_frame" and anchor["frame_index"] == recipe.ACTION_FRAMES - 1
              and anchor["sha256"] == seeded["head_anchor_sha256"] != preview["sha256"], seeded["anchor"])  # fmt: skip
        check("seeded: the opening's own idle (A0) loops after the action",
              seeded["a0_idle_bundle"] == opening and seeded["a0_idle"]["wraps"] >= 1, seeded["a0_idle"])  # fmt: skip
        before = _proc(worker_pid)
        d = _direct(edge, http, SEEDED_DIRECTION, opening, "seeded-d1", check)
        after = _proc(worker_pid)
        d["read_gib"] = round((after["read_bytes"] - before["read_bytes"]) / GIB, 2)
        d["proc_after"], d["gpu_used_mib_after"] = after, _gpu_used_mib()
        d["director_pid"] = http.get("/api/director/status").json()["server_pid"]
        seeded["direction"] = d
        directions.append(d)

        # --- d. director prompt edit -------------------------------------------------------
        edit: dict = evidence.setdefault("prompt_edit", {})
        old_sha = http.get("/api/state").json()["director"]["prompt_sha256"]
        edited = original_prompt + (b"" if original_prompt.endswith(b"\n") else b"\n") + EDIT_LINE
        new_sha = hashlib.sha256(normalize_prompt(edited.decode("utf-8")).encode("utf-8")).hexdigest()
        PROMPT_FILE.write_bytes(edited)
        edit.update({"old_sha256": old_sha, "expected_new_sha256": new_sha})
        before = _proc(worker_pid)
        d = _direct(edge, http, EDIT_DIRECTION, seeded["direction"]["bundle"], "prompt-edit-d1", check)
        after = _proc(worker_pid)
        d["read_gib"] = round((after["read_bytes"] - before["read_bytes"]) / GIB, 2)
        d["proc_after"], d["gpu_used_mib_after"] = after, _gpu_used_mib()
        d["director_pid"] = http.get("/api/director/status").json()["server_pid"]
        edit["direction"] = d
        directions.append(d)
        PROMPT_FILE.write_bytes(original_prompt)
        edit["restored_sha256_equal"] = hashlib.sha256(PROMPT_FILE.read_bytes()).digest() == hashlib.sha256(
            original_prompt).digest()  # fmt: skip
        revs = [literal["a0_record"]["revision"], *[x["revision"] for x in directions], seeded["record"]["revision"]]
        rows = _scene_rows(revs)
        edit["scene_prompt_sha256"] = {r: rows[r]["director_prompt_sha256"] for r in sorted(rows)}
        evidence["scene_bundles"] = {r: {"gpu": rows[r]["gpu_bundle_id"], "director": rows[r]["cpu_director_id"]}
                                     for r in sorted(rows)}  # fmt: skip
        edit["state_prompt_sha256_after"] = http.get("/api/state").json()["director"]["prompt_sha256"]
        earlier = [r for r in revs if r != d["revision"] and rows[r]["kind"] != "literal_anchor"]
        check("prompt edit: the new scene records the new prompt SHA",
              rows[d["revision"]]["director_prompt_sha256"] == new_sha != old_sha, edit["scene_prompt_sha256"])
        check("prompt edit: earlier scenes keep the old prompt SHA",
              all(rows[r]["director_prompt_sha256"] == old_sha for r in earlier), earlier)
        check("prompt file restored byte-exactly", edit["restored_sha256_equal"])

        # --- residency across the whole session ----------------------------------------------
        pids = {x["worker"]["worker_pid"] for x in directions} | {x["idle_worker_pid"] for x in directions}
        pids |= {literal["a0_worker_pid"], seeded["worker_pid"]}
        pids.discard(None)  # an idle that fell back to micro-motion had no LTX render
        check("one GPU worker process for every render (generation 1, loaded once)",
              pids == {worker_pid} and evidence["start"]["generation"] == 1
              and all(x["worker"]["load_count"] == 1 and x["worker"]["cuda_init_count"] == 1 for x in directions),
              sorted(pids))  # fmt: skip
        check("one director process throughout", {x["director_pid"] for x in directions} == {director_pid},
              director_pid)  # fmt: skip
        reads = [x["read_gib"] for x in directions]
        check("per direction only the text encoder is re-read (no transformer/VAE re-read)",
              all(r * GIB < te_bytes * 1.02 for r in reads), {"read_gib": reads, "te_gib": round(te_bytes / GIB, 2)})
        check("each direction: prompt-cache miss for its new prompt, hit for the idle",
              all(("hit", IDLE_LABEL) in x["prompt_cache"] and sum(1 for k, _ in x["prompt_cache"]
                  if k == "miss") == 1 for x in directions), [x["prompt_cache"] for x in directions])  # fmt: skip
        ws = [x["proc_after"]["ws_gib"] for x in directions]
        vram = [x["gpu_used_mib_after"] for x in directions]
        check("worker RAM and VRAM stable between directions",
              max(ws) - min(ws) < 2.0 and max(vram) - min(vram) < 1024, {"ws_gib": ws, "gpu_used_mib": vram})
        evidence["director_pid"], evidence["worker_pid"] = director_pid, worker_pid
        http.close()

        # --- clean shutdown (Ctrl+C) -----------------------------------------------------------
        browser._mark("ctrl_c")
        evidence["stop"] = app.ctrl_c()
        stopped = True
        evidence["edge_leftovers"] = edge.close()
        edge = None
        browser._mark("stopped")
        evidence["worker_log_shutdown"] = "shutdown requested" in _worker_log()
        evidence["gpu_after_stop_mib"] = _gpu_used_mib()
        check("Ctrl+C stopped everything", evidence["stop"]["left_running"] == [] and evidence["stop"]["stopped_line"]
              and evidence["stop"]["pwsh_exit_code"] == 0 and evidence["worker_log_shutdown"], evidence["stop"])
        check("GPU memory back to baseline", evidence["gpu_after_stop_mib"] <= evidence["gpu_baseline_mib"] + 256,
              [evidence["gpu_baseline_mib"], evidence["gpu_after_stop_mib"]])  # fmt: skip
        check("no Edge left", evidence["edge_leftovers"] == [])
    finally:
        if PROMPT_FILE.read_bytes() != original_prompt:
            PROMPT_FILE.write_bytes(original_prompt)
        if edge is not None:
            if not stopped:
                evidence["page_at_end"] = _page_state(edge)
            evidence["edge_leftovers"] = edge.close()
        if not stopped:
            evidence.setdefault("console_tail", app.console.text()[-3000:])
        app.close()
        (tmp_path / "s13-release.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
        print(json.dumps(evidence, indent=2))
    assert check.failed() == {}, json.dumps(check.failed(), indent=2)


# --- 2. crash recovery -----------------------------------------------------------------------------


def _latest_continuation(http: httpx.Client, text: str) -> dict:
    state = http.get("/api/state").json()
    return next(r for r in reversed(state["revisions"]) if r["kind"] == "continuation" and r["instruction"] == text)


def _wait_record(http: httpx.Client, revision: int, statuses: tuple[str, ...], ceiling_s: float) -> dict:
    deadline = time.monotonic() + ceiling_s
    while True:
        rec = next((r for r in http.get("/api/state").json()["revisions"] if r["revision"] == revision), None)
        if rec is not None and rec["status"] in statuses:
            return rec
        assert time.monotonic() < deadline, f"revision {revision} never reached {statuses}: {rec}"
        time.sleep(0.25)


def _submit_via_page(page, text: str) -> float:
    box = page.get_by_test_id("direction")
    box.fill(text)
    t0 = time.perf_counter()
    box.press("Enter")
    browser.expect(page.get_by_test_id("status")).to_contain_text("Rendering next scene", timeout=30_000)
    return t0


@pytest.mark.skipif(SKIP is not None, reason=SKIP or "")
def test_crash_recovery_worker_kill_then_app_kill_then_clean_stop(tmp_path) -> None:
    port = console._free_port()
    shots = Path(os.environ.get("IATDN_SHOTS_DIR") or tmp_path / "shots")
    shots.mkdir(parents=True, exist_ok=True)
    evidence: dict = {"port": port}
    check = Checks(evidence)
    evidence["gpu_baseline_mib"] = _gpu_used_mib()
    browser._mark("launch")
    app = ConsoleApp(port)
    apps = [app]
    edge = None
    stopped = False
    try:
        evidence["start"] = app.wait_ready()
        http = _http(port)
        head0 = http.get("/api/state").json()["current"]["bundle_id"]
        evidence["head0"] = head0
        evidence["start"].update(app.wait_worker())
        worker1 = evidence["start"]["worker_pid"]
        edge = Edge(tmp_path, shots, evidence)
        page = edge.page
        page.goto(f"http://127.0.0.1:{port}/")
        browser._wait_showing(page, "idle", timeout_ms=60_000, fail_fast=False)  # a past failure may show
        edge.shot("s13-crash-0-head-idle")

        # --- (i) kill only the GPU worker mid-render ------------------------------------------
        i: dict = evidence.setdefault("worker_kill", {})
        log_start = len(_worker_log())
        _submit_via_page(page, CRASH_KILLED_WORKER)
        browser._mark("render_then_worker_kill")
        _wait_log(r"prompt encoding cache miss", log_start, RENDER_CEILING_MS / 1000)  # the job's prompt encoded
        rec = _latest_continuation(http, CRASH_KILLED_WORKER)
        i["status_at_kill"] = rec["status"]
        i["killed_worker_pid"] = worker1
        t_kill = time.perf_counter()
        i["terminated"] = _kill(worker1)
        rec = _wait_record(http, rec["revision"], ("failed", "published"), 300)
        i["kill_to_failed_s"] = round(time.perf_counter() - t_kill, 2)
        i["record"] = {k: rec[k] for k in ("revision", "status", "error")}
        i["player"] = _showing(page)
        i["idle_while_failed"] = browser._loops(page, 4500)
        i["status_text"] = page.get_by_test_id("status").inner_text()
        edge.shot("s13-crash-1-worker-killed-idle-continues")
        state = http.get("/api/state").json()
        check("(i) the job failed cleanly", rec["status"] == "failed" and "GPU worker failed" in (rec["error"] or ""),
              i["record"])  # fmt: skip
        check("(i) the head is kept and its idle keeps looping",
              state["current"]["bundle_id"] == head0 and i["player"] == ("idle", head0)
              and i["idle_while_failed"]["wraps"] >= 1 and i["idle_while_failed"]["paused_samples"] == 0,
              [i["player"], i["idle_while_failed"]])  # fmt: skip
        t0 = _submit_via_page(page, CRASH_RETRY)  # starts worker generation 2 (its log starts afresh)
        head1 = browser._wait_showing(page, "action", bundle_not=head0, timeout_ms=RENDER_CEILING_MS)
        i["retry_submit_to_action_s"] = round(time.perf_counter() - t0, 2)
        browser._wait_showing(page, "idle", timeout_ms=120_000)
        edge.shot("s13-crash-2-next-direction-new-worker")
        gen = re.findall(r"GPU worker pid (\d+) generation (\d+) starting", _worker_log())
        part = _part(head1)["provenance"]
        i["retry"] = {"bundle": head1, "worker_pid": part["worker"]["worker_pid"], "log_generation": gen,
                      "timings_ms": _latest_continuation(http, CRASH_RETRY)["timings_ms"]}  # fmt: skip
        check("(i) the next direction succeeds on a new worker generation",
              part["worker"]["worker_pid"] != worker1 and gen and int(gen[-1][1]) == 2
              and int(gen[-1][0]) == part["worker"]["worker_pid"], i["retry"])  # fmt: skip
        head1_anchor = http.get("/api/state").json()["head_anchor"]["sha256"]

        # --- (ii) hard-kill the whole app tree mid-render, then start again ----------------------
        ii: dict = evidence.setdefault("app_kill", {})
        log_start = len(_worker_log())
        _submit_via_page(page, CRASH_KILLED_APP)
        browser._mark("render_then_app_kill")
        _wait_log(r"prompt encoding cache miss", log_start, RENDER_CEILING_MS / 1000)
        interrupted = _latest_continuation(http, CRASH_KILLED_APP)
        ii["status_at_kill"] = interrupted["status"]
        http.close()
        ii["kill"] = app.hard_kill()
        ii["gpu_after_kill_mib"] = _gpu_used_mib()
        app.close()
        check("(ii) the hard kill left nothing running", ii["kill"]["left_running"] == [], ii["kill"])
        browser._mark("restart")
        app = ConsoleApp(port)  # the same port, as a user would start it again
        apps.append(app)
        if not app.console.wait_for(rf"is ready at http://127\.0\.0\.1:{port}/", READY_CEILING_S):
            ii["same_port_refused"] = app.console.text()[-1500:]
            app.close()
            port = console._free_port()
            app = ConsoleApp(port)
            apps.append(app)
        ii["restart"] = app.wait_ready()
        ii["port"] = port
        t_ready = time.perf_counter()
        http = _http(port)
        state = http.get("/api/state").json()
        ii["state_after_ready_ms"] = round((time.perf_counter() - t_ready) * 1000, 1)
        rec = next(r for r in state["revisions"] if r["revision"] == interrupted["revision"])
        ii["interrupted_record"] = {k: rec[k] for k in ("revision", "status", "error")}
        ii["recovery"] = state["recovery"]
        ii["current"] = state["current"]
        idle = http.get(state["current"]["idle_url"], headers={"Range": "bytes=0-65535"})
        check("(ii) /api/state serves the last committed head at once",
              state["current"]["bundle_id"] == head1 and state["head_anchor"]["sha256"] == head1_anchor
              and state["epoch_status"] == "ready" and idle.status_code == 206 and idle.content[4:8] == b"ftyp",
              [state["current"]["bundle_id"], head1])  # fmt: skip
        check("(ii) the interrupted revision is failed/interrupted",
              rec["status"] == "failed" and "interrupted" in (rec["error"] or ""), ii["interrupted_record"])
        page.goto(f"http://127.0.0.1:{port}/")  # the user reloads the page
        browser._wait_showing(page, "idle", timeout_ms=60_000, fail_fast=False)  # a past failure may show
        ii["reloaded_player"] = _showing(page)
        ii["reloaded_idle"] = browser._loops(page, 4500)
        edge.shot("s13-crash-3-after-restart-head-idle")
        check("(ii) the reloaded page loops the head idle",
              ii["reloaded_player"] == ("idle", head1) and ii["reloaded_idle"]["wraps"] >= 1, ii["reloaded_idle"])
        t0 = _submit_via_page(page, CRASH_AFTER_RESTART)
        bundle = browser._wait_showing(page, "action", bundle_not=head1, timeout_ms=RENDER_CEILING_MS)
        ii["after_restart_submit_to_action_s"] = round(time.perf_counter() - t0, 2)
        browser._wait_showing(page, "idle", timeout_ms=120_000)
        edge.shot("s13-crash-4-after-restart-new-direction")
        ii["worker"] = app.wait_worker()  # the restart's warm-up line (already printed)
        part = _part(bundle)["provenance"]
        ii["after_restart"] = {"bundle": bundle, "director_image_sha256": part["director"]["source"]["image_sha256"],
                               "conditioning_sha256": part["conditioning"][0]["sha256"],
                               "persisted_head_sha256": head1_anchor,
                               "timings_ms": _latest_continuation(http, CRASH_AFTER_RESTART)["timings_ms"]}  # fmt: skip
        check("(ii) the new direction renders from the persisted head anchor",
              part["director"]["source"]["image_sha256"] == head1_anchor == part["conditioning"][0]["sha256"],
              ii["after_restart"])  # fmt: skip
        http.close()

        browser._mark("ctrl_c")
        evidence["stop"] = app.ctrl_c()
        stopped = True
        evidence["edge_leftovers"] = edge.close()
        edge = None
        browser._mark("stopped")
        evidence["gpu_after_stop_mib"] = _gpu_used_mib()
        check("Ctrl+C stopped everything", evidence["stop"]["left_running"] == [] and evidence["stop"]["stopped_line"]
              and evidence["stop"]["pwsh_exit_code"] == 0, evidence["stop"])  # fmt: skip
        check("GPU memory back to baseline", evidence["gpu_after_stop_mib"] <= evidence["gpu_baseline_mib"] + 256,
              [evidence["gpu_baseline_mib"], evidence["gpu_after_stop_mib"]])  # fmt: skip
        check("no Edge left", evidence["edge_leftovers"] == [])
    finally:
        if edge is not None:
            if not stopped:
                evidence["page_at_end"] = _page_state(edge)
            evidence["edge_leftovers"] = edge.close()
        if not stopped:
            evidence.setdefault("console_tail", app.console.text()[-3000:])
        for a in apps:
            a.close()
        (tmp_path / "s13-crash.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
        print(json.dumps(evidence, indent=2))
    assert check.failed() == {}, json.dumps(check.failed(), indent=2)
