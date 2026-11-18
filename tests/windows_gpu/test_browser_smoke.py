"""Real S08 steering sample through the browser: the real app (CPU director + GPU worker), the built
page in headless Microsoft Edge, one literal upload, the A0 idle loop, "set the table", the whole
action and the next idle loop.

The app is started as ``scripts\\start.ps1`` starts it (``.venv\\Scripts\\python.exe -I -m
i_am_the_director_now --port N``), hidden in its own job object (:class:`ManagedChild`; the Store
pwsh escapes job objects, see the S07 smoke). Playwright drives the system-installed Edge
(``channel="msedge"``) headless with a profile and temp directory under tmp_path; no browser is
downloaded. Screenshots go to ``IATDN_SHOTS_DIR`` (default ``<tmp_path>/shots``) and the timings to
``<tmp_path>/s08-browser.json``. At the end the app tree and Edge are checked gone. Opt-in, gated
on the verified model bundles and a built web/dist:
    .venv\\Scripts\\python.exe -I -m pytest -m windows_gpu tests/windows_gpu/test_browser_smoke.py -s
"""

import ctypes
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest

from i_am_the_director_now.childproc import ManagedChild, child_environment
from i_am_the_director_now.models.resolver import BundleUnavailableError, resolve_bundle
from i_am_the_director_now.settings import load_settings

try:
    from playwright.sync_api import expect, sync_playwright
except ImportError:
    sync_playwright = None

pytestmark = [pytest.mark.windows_gpu, pytest.mark.skipif(sys.platform != "win32", reason="Windows app")]

REPO = Path(__file__).resolve().parents[2]
IMAGE = REPO / "tests" / "fixtures" / "images" / "person_beside_table.jpg"
INSTRUCTION = "set the table"
CEILING_MS = 1_800_000  # a hang bound per render, not an expected duration
START_CEILING_S = 180.0

SETTINGS = load_settings()
try:
    resolve_bundle(SETTINGS, "ltx")
    resolve_bundle(SETTINGS, "director")
    SKIP = None
except BundleUnavailableError as exc:
    SKIP = f"model bundle not verified ({exc}); run bootstrap -Models"
if SKIP is None and sync_playwright is None:
    SKIP = "playwright (dev group) is not installed"
if SKIP is None and not (REPO / "web" / "dist" / "index.html").is_file():
    SKIP = "web/dist is not built; run scripts\\bootstrap.ps1"


def _mark(phase: str) -> None:
    """Append a phase mark for ``tests/windows_gpu/memwatch.py`` (a no-op unless it runs this test)."""
    path = os.environ.get("IATDN_MEMWATCH_MARKS")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"t": time.time(), "phase": phase}) + "\n")


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _alive(pid: int, wait_s: float = 10.0) -> bool:
    """Whether ``pid`` still runs after waiting up to ``wait_s`` for it to exit (job kills are async)."""
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenProcess.restype = ctypes.c_void_p
    handle = k32.OpenProcess(0x00100000 | 0x1000, False, pid)  # SYNCHRONIZE | QUERY_LIMITED_INFORMATION
    if not handle:
        return False
    try:
        return k32.WaitForSingleObject(ctypes.c_void_p(handle), int(wait_s * 1000)) != 0  # 0: exited
    finally:
        k32.CloseHandle(ctypes.c_void_p(handle))


def _edge_processes(marker: str) -> list[int]:
    script = ("Get-CimInstance Win32_Process -Filter \"Name='msedge.exe'\" | "
              "Select-Object ProcessId, CommandLine | ConvertTo-Json -Compress")  # fmt: skip
    out = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script], capture_output=True,
                         text=True, creationflags=0x08000000, check=True).stdout.strip()  # fmt: skip
    rows = json.loads(out) if out else []
    rows = [rows] if isinstance(rows, dict) else rows
    return [r["ProcessId"] for r in rows if marker.lower() in (r.get("CommandLine") or "").lower()]


def _wait_showing(
    page, showing: str, bundle_not: str | None = None, timeout_ms: int = CEILING_MS, *, fail_fast: bool = True
) -> str:
    """Wait until the player shows ``showing`` (of a bundle other than ``bundle_not``); its bundle.

    Fails at once when the status line reports a failure instead of waiting out the ceiling. Pass
    ``fail_fast=False`` when a failure tone is the expected state, e.g. a page (re)load whose last
    direction failed before (an interrupted revision after a restart): only the player counts."""
    page.wait_for_function(
        """([showing, not_, failFast]) => {
            const el = document.querySelector('[data-testid=player]');
            const status = document.querySelector('[data-testid=status]');
            if (failFast && status && status.classList.contains('tone-error')) return true;
            return el && el.dataset.showing === showing && (!not_ || el.dataset.bundle !== not_);
        }""",
        arg=[showing, bundle_not, fail_fast],
        timeout=timeout_ms,
        polling=50,
    )
    player = page.get_by_test_id("player")
    assert player.get_attribute("data-showing") == showing, page.get_by_test_id("status").inner_text()
    return player.get_attribute("data-bundle")


def _loops(page, window_ms: int) -> dict:
    return page.evaluate(
        """async (windowMs) => {
            const v = document.querySelector('video[data-active=true]');
            let last = v.currentTime, max = last, wraps = 0, paused = 0;
            const end = performance.now() + windowMs;
            while (performance.now() < end) {
                await new Promise((r) => setTimeout(r, 40));
                if (v.paused) paused += 1;
                if (v.currentTime + 0.2 < last) wraps += 1;
                last = v.currentTime; max = Math.max(max, last);
            }
            return {wraps, max_s: max, paused_samples: paused, src: v.getAttribute('src'),
                    duration_s: v.duration, width: v.videoWidth, height: v.videoHeight,
                    shown_px: [v.clientWidth, v.clientHeight]};
        }""",
        window_ms,
    )


def _frame_evidence(page, a0: str, bundle: str) -> dict:
    """S09: per-frame evidence of the real action and both seams (``window.__iatdnFrames``)."""
    return page.evaluate(
        """([a0Idle, action, idle]) => {
            const frames = (window.__iatdnFrames || []).filter((f) => f.active && f.role !== 'standby');
            const log = window.__iatdnPlayback || [];
            const of = (url) => frames.filter((f) => f.url === url);
            const gaps = (fs) => fs.slice(1).map((f, i) => f.t - fs[i].t);
            const act = of(action), g = gaps(act);
            const seam = (from, to) => {
                const s = log.find((e) => e.kind === 'switch' && e.from === from && e.url === to);
                const last = of(from).filter((f) => f.t <= (s ? s.t : 0)).pop();
                return s && {gap_ms: last && s.painted ? s.painted - last.t : null, last_media: last && last.mediaTime,
                             start_ms: s.firstFrame && s.painted ? s.firstFrame - s.painted : null,
                             from_position: s.position, from_duration: s.duration};
            };
            const idleFrames = of(idle);
            return {
                action: {frames: act.length, first: act.length ? act[0].mediaTime : null,
                         last: act.length ? act[act.length - 1].mediaTime : null,
                         max_gap_ms: Math.max(0, ...g), stalls: g.filter((x) => x > 2 * 1000 / 24 + 1000 / 120).length,
                         stall_log: log.filter((e) => e.kind === 'stall' && e.url === action).length},
                a0_seam: seam(a0Idle, action),
                action_end: seam(action, idle),
                next_idle_wraps: idleFrames.slice(1)
                    .filter((f, i) => f.mediaTime + 0.5 < idleFrames[i].mediaTime).length,
            };
        }""",
        [f"/media/{a0}/idle.mp4", f"/media/{bundle}/action.mp4", f"/media/{bundle}/idle.mp4"],
    )


@pytest.mark.skipif(SKIP is not None, reason=SKIP or "")
def test_browser_upload_idle_direction_action_next_idle(tmp_path) -> None:
    port = _free_port()
    base = f"http://127.0.0.1:{port}"
    shots = Path(os.environ.get("IATDN_SHOTS_DIR") or tmp_path / "shots")
    shots.mkdir(parents=True, exist_ok=True)
    profile, temp = tmp_path / "edge-profile", tmp_path / "edge-temp"
    temp.mkdir()
    env = child_environment(drop_names=("VIRTUAL_ENV", "CONDA_PREFIX", "PYTHONHOME", "PYTHONPATH"))
    evidence: dict = {"port": port, "shots": []}
    started = time.perf_counter()
    _mark("app_start")
    app = ManagedChild(
        [str(REPO / ".venv" / "Scripts" / "python.exe"), "-I", "-m", "i_am_the_director_now", "--port", str(port)],
        env=env, cwd=REPO, log_file=tmp_path / "app.log",
    )  # fmt: skip
    pids: dict[str, int] = {"app_launcher": app.pid}
    saved = {k: os.environ.get(k) for k in ("TEMP", "TMP")}
    playwright = None

    def shot(page, name: str) -> None:
        path = shots / f"{name}.png"
        page.screenshot(path=str(path))
        evidence["shots"].append(str(path))

    try:
        http = httpx.Client(base_url=base, timeout=30.0)
        deadline = time.monotonic() + START_CEILING_S
        while True:  # readiness: the health route answers once the lifespan has started the runtime
            assert app.poll() is None, "the app exited during startup:\n" + "\n".join(app.output.lines()[-40:])
            try:
                if http.get("/api/health").status_code == 200:
                    break
            except httpx.TransportError:
                pass
            assert time.monotonic() < deadline, "the app did not become ready"
            time.sleep(0.25)
        evidence["app_ready_s"] = round(time.perf_counter() - started, 2)
        pids["director"] = http.get("/api/director/status").json()["server_pid"]
        _mark("edge_start")

        os.environ["TEMP"] = os.environ["TMP"] = str(temp)  # Playwright's driver and Edge inherit it
        playwright = sync_playwright().start()
        context = playwright.chromium.launch_persistent_context(
            str(profile), channel="msedge", headless=True, viewport={"width": 1600, "height": 1000},
            args=["--autoplay-policy=no-user-gesture-required"],
        )  # fmt: skip
        page = context.new_page()
        evidence["user_agent"] = page.evaluate("navigator.userAgent")
        page.goto(base + "/")
        player, status = page.get_by_test_id("player"), page.get_by_test_id("status")
        expect(status).to_contain_text("Add a starting image")

        # 1. Upload: the starting image appears at once, labelled, while A0's idle renders.
        page.get_by_test_id("seed-file").set_input_files(str(IMAGE))
        t0 = time.perf_counter()
        _mark("a0_idle_render")
        page.get_by_test_id("seed-start").click()
        _wait_showing(page, "preview", timeout_ms=30_000)
        evidence["upload_to_starting_image_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        expect(status).to_contain_text("Initializing")
        shot(page, "s08-1-starting-image")

        # 2. The A0 idle loop replaces the still.
        a0 = _wait_showing(page, "idle")
        _mark("a0_idle_playing")
        evidence["upload_to_a0_idle_s"] = round(time.perf_counter() - t0, 2)
        evidence["a0_idle"] = _loops(page, 4500)
        assert evidence["a0_idle"]["wraps"] >= 1 and evidence["a0_idle"]["paused_samples"] == 0, evidence["a0_idle"]
        expect(status).to_contain_text("Ready")
        shot(page, "s08-2-a0-idle-loop")

        # 3. Direction: the action plays to its end at the A0 loop seam.
        box = page.get_by_test_id("direction")
        box.fill(INSTRUCTION)
        t1 = time.perf_counter()
        _mark("direction_and_render")
        box.press("Enter")
        expect(status).to_contain_text("Rendering next scene", timeout=30_000)
        expect(player).to_contain_text("Idling while the next scene renders")
        bundle = _wait_showing(page, "action", bundle_not=a0)
        _mark("action_playing")
        evidence["direction_to_action_shown_s"] = round(time.perf_counter() - t1, 2)
        page.wait_for_function("document.querySelector('video[data-active=true]').currentTime > 5", timeout=60_000,
                               polling=50)  # fmt: skip
        shot(page, "s08-3-action-playing")

        # 4. The action ends and its idle loops.
        _wait_showing(page, "idle", timeout_ms=120_000)
        _mark("next_idle_playing")
        assert player.get_attribute("data-bundle") == bundle
        evidence["next_idle"] = _loops(page, 4500)
        assert evidence["next_idle"]["wraps"] >= 1, evidence["next_idle"]
        page.locator("[data-testid=history] summary").click()
        expect(page.locator(".history-item").first).to_contain_text(INSTRUCTION)
        expect(page.locator(".history-item").first.locator(".pill")).to_have_text("published")
        shot(page, "s08-4-next-idle-history")

        log = page.evaluate("window.__iatdnPlayback || []")
        rows = [(e["kind"], e.get("showing"), e["url"], e["t"], e.get("position"), e.get("duration")) for e in log
                if e["kind"] in ("show", "ended")]  # fmt: skip
        steps = [(k, s, u) for k, s, u, *_ in rows]
        action_url, idle_url = f"/media/{bundle}/action.mp4", f"/media/{bundle}/idle.mp4"
        assert steps[-4:] == [("ended", None, f"/media/{a0}/idle.mp4"), ("show", "action", action_url),
                              ("ended", None, action_url), ("show", "idle", idle_url)], steps  # fmt: skip
        t_show = {(k, u): t for k, _, u, t, *_ in rows}
        ended = next(r for r in rows if r[0] == "ended" and r[2] == action_url)
        evidence["action_played"] = {
            "shown_to_ended_s": round((t_show[("ended", action_url)] - t_show[("show", action_url)]) / 1000, 2),
            "ended_position_s": ended[4], "duration_s": ended[5],
        }  # fmt: skip
        assert ended[5] and ended[4] >= ended[5] - 1.5 / 24, ended  # on its last frame (S09 times the end)
        evidence["a0_seam_to_action_ms"] = round(t_show[("show", action_url)] - t_show[("ended", f"/media/{a0}/idle.mp4")], 1)
        evidence["action_end_to_idle_ms"] = round(t_show[("show", idle_url)] - t_show[("ended", action_url)], 1)
        evidence["steps"] = steps
        evidence["s09_frames"] = _frame_evidence(page, a0, bundle)
        assert evidence["s09_frames"]["action"]["stalls"] == 0, evidence["s09_frames"]
        state = http.get("/api/state").json()
        record = state["revisions"][-1]
        evidence["server"] = {k: record[k] for k in ("instruction", "resolved_prompt", "direction_mode", "timings_ms")}
        part = json.loads((SETTINGS.media_published_dir / bundle / "action.part.json").read_text(encoding="ascii"))
        pids["gpu_worker"] = part["provenance"]["worker"]["worker_pid"]
        context.close()
        http.close()
    finally:
        _mark("teardown")
        if playwright is not None:
            playwright.stop()
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        t3 = time.perf_counter()
        code = app.terminate_tree()
        evidence["stop"] = {"exit_code": code, "terminate_ms": round((time.perf_counter() - t3) * 1000, 1)}
        _mark("after_stop")
        evidence["pids"] = pids
        evidence["leftovers"] = [name for name, pid in pids.items() if pid and _alive(pid)]
        evidence["edge_leftovers"] = _edge_processes(str(profile))
        print(json.dumps(evidence, indent=2))
        (tmp_path / "s08-browser.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")

    assert evidence["leftovers"] == [] and evidence["edge_leftovers"] == []
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        assert s.connect_ex(("127.0.0.1", port)) != 0, "the port is still served after the tree kill"
