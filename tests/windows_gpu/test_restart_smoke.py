"""Real S10 restart smoke: persisted scene memory across a clean stop and a new launch.

Launch 1: literal upload -> A0 -> "set the table" published; clean stop. Launch 2: GET
/api/state must serve the same head immediately (its action), the director context must be
rebuilt from SQLite unchanged, and "she sits down and looks out the window" must be directed with
that restored context against the persisted head anchor and published.

The app runs IN this process (the real :func:`create_app` with the real runtime factory, served by
uvicorn on a loopback port in a thread), because a clean stop needs the app's own shutdown path
(``should_exit`` -> lifespan -> runtime.close(): director and GPU worker stopped, SQLite closed);
a windowless child app can only be killed. Each launch starts its own CPU director and GPU worker
(child processes in kill-on-close jobs) and opens the database afresh. The database, media, logs and prompt
edits are scratch roots under the test's temp directory (``scratch_roots.py``). Timings go to
``<tmp_path>/s10-restart.json``.
Opt-in, gated on the verified model bundles; run in the foreground under memwatch:
    .venv\\Scripts\\python.exe -I tests\\windows_gpu\\memwatch.py --out <dir> -- <abs python.exe> -I -m pytest
        -m windows_gpu tests/windows_gpu/test_restart_smoke.py -s --basetemp <dir>
"""

import ctypes
import json
import os
import socket
import sys
import threading
import time
from pathlib import Path

import httpx
import pytest
import uvicorn

from i_am_the_director_now.models.resolver import BundleUnavailableError, resolve_bundle
from i_am_the_director_now.server.api import AppServer, create_app
from i_am_the_director_now.settings import load_settings

from .scratch_roots import ScratchSettings, scratch_settings

pytestmark = [
    pytest.mark.windows_gpu,
    pytest.mark.links("tools"),  # the director runs from .local\tools\llama
    pytest.mark.skipif(sys.platform != "win32", reason="Windows app"),
]

REPO = Path(__file__).resolve().parents[2]
IMAGE = REPO / "tests" / "fixtures" / "images" / "person_beside_table.jpg"
FIRST = "set the table"
SECOND = "she sits down and looks out the window"
CEILING_S = 1800.0  # a hang bound per revision, not an expected duration
START_CEILING_S = 180.0

SETTINGS = load_settings()
try:
    resolve_bundle(SETTINGS, "ltx")
    resolve_bundle(SETTINGS, "director")
    SKIP = None
except BundleUnavailableError as exc:
    SKIP = f"model bundle not verified ({exc}); run bootstrap -Models"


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


def _alive(pid: int | None, wait_s: float = 10.0) -> bool:
    """Whether ``pid`` still runs after waiting up to ``wait_s`` for it to exit (job kills are async)."""
    if not pid:
        return False
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenProcess.restype = ctypes.c_void_p
    handle = k32.OpenProcess(0x00100000 | 0x1000, False, pid)  # SYNCHRONIZE | QUERY_LIMITED_INFORMATION
    if not handle:
        return False
    try:
        return k32.WaitForSingleObject(ctypes.c_void_p(handle), int(wait_s * 1000)) != 0  # 0: exited
    finally:
        k32.CloseHandle(ctypes.c_void_p(handle))


def _events(response: httpx.Response):
    current: dict[str, str] = {}
    for line in response.iter_lines():
        if line.startswith(":"):
            continue
        if line == "":
            if "id" in current:
                yield current.get("event", ""), json.loads(current.get("data", "null"))
            current = {}
            continue
        field, _, value = line.partition(": ")
        current[field] = value


def _wait_published(stream, revision: int, started: float) -> dict:
    for kind, data in stream:
        assert time.perf_counter() - started < CEILING_S, f"revision {revision} did not publish"
        if data and data.get("revision") == revision:
            if kind == "revision.phase" and data["data"].get("phase") in ("failed", "superseded"):
                raise AssertionError(f"revision {revision} ended {data['data']}")
            if kind == "bundle.published":
                return data
    raise AssertionError("event stream ended")


class Launch:
    """One application lifetime in this process: start, serve, clean stop."""

    def __init__(self, port: int, scratch: Path) -> None:
        self.settings = scratch_settings(scratch, port)
        self.app = create_app(self.settings)
        config = uvicorn.Config(self.app, host="127.0.0.1", port=port, log_level="warning", timeout_graceful_shutdown=3)
        self.server = AppServer(config)  # the product's server: open event streams end when shutdown begins
        self.thread = threading.Thread(target=self.server.run, name=f"app-{port}", daemon=True)
        self.base = f"http://127.0.0.1:{port}"

    def start(self) -> float:
        t0 = time.perf_counter()
        self.thread.start()
        deadline = time.monotonic() + START_CEILING_S
        while not self.server.started:  # uvicorn's only readiness signal is this flag (after the lifespan)
            assert self.thread.is_alive(), "the app thread exited during startup"
            assert time.monotonic() < deadline, "the app did not become ready"
            time.sleep(0.05)
        return round(time.perf_counter() - t0, 2)

    def stop(self) -> float:
        t0 = time.perf_counter()
        self.server.should_exit = True
        self.thread.join(120.0)
        assert not self.thread.is_alive(), "the app did not stop"
        return round(time.perf_counter() - t0, 2)


def _part(settings: ScratchSettings, bundle_id: str) -> dict:
    return json.loads((settings.media_published_dir / bundle_id / "action.part.json").read_text(encoding="ascii"))


@pytest.mark.skipif(SKIP is not None, reason=SKIP or "")
def test_restart_restores_the_head_and_the_director_context(tmp_path) -> None:
    port = _free_port()
    roots = tmp_path / "roots"
    pids: dict[str, int | None] = {}
    launch = Launch(port, roots)
    evidence: dict = {"port": port, "db": str(launch.settings.state_db_file)}
    try:
        # --- launch 1 ---------------------------------------------------------------------
        _mark("launch1_start")
        evidence["launch1_ready_s"] = launch.start()
        http = httpx.Client(base_url=launch.base, timeout=httpx.Timeout(30.0, read=60.0))
        assert http.get("/").status_code == 200  # the launch token cookie
        state = http.get("/api/state").json()
        evidence["launch1_recovery"] = state["recovery"]
        pids["director_1"] = http.get("/api/director/status").json()["server_pid"]
        with http.stream("GET", f"/api/events?after={state['seq']}") as response:
            stream = _events(response)
            t0 = time.perf_counter()
            with open(IMAGE, "rb") as fh:
                seed = http.post("/api/seed", files={"image": (IMAGE.name, fh, "image/jpeg")})
            assert seed.status_code == 202, seed.text
            assert seed.json()["mode"] == "literal_anchor"
            _wait_published(stream, seed.json()["revision"], t0)
            evidence["a0_published_s"] = round(time.perf_counter() - t0, 2)
            _mark("a0_published")
            t1 = time.perf_counter()
            first = http.post("/api/scene", json={"instruction": FIRST}).json()
            published = _wait_published(stream, first["revision"], t1)
            evidence["first_action_published_s"] = round(time.perf_counter() - t1, 2)
        _mark("first_published")
        before = http.get("/api/state").json()
        context_before = http.get("/api/director/context").json()
        assert before["current"]["bundle_id"] == published["data"]["bundle_id"]
        pids["gpu_worker_1"] = _part(launch.settings, before["current"]["bundle_id"])["provenance"]["worker"]["worker_pid"]
        http.close()
        evidence["launch1_stop_s"] = launch.stop()
        _mark("launch1_stopped")
        evidence["launch1_leftovers"] = [name for name in ("director_1", "gpu_worker_1") if _alive(pids[name])]
        assert evidence["launch1_leftovers"] == []

        # --- launch 2 (a fresh port: no dependence on the old listener's socket state) ------
        evidence["port_2"] = port = _free_port()
        launch = Launch(port, roots)
        _mark("launch2_start")
        evidence["launch2_ready_s"] = launch.start()
        http = httpx.Client(base_url=launch.base, timeout=httpx.Timeout(30.0, read=60.0))
        t2 = time.perf_counter()
        assert http.get("/").status_code == 200
        state = http.get("/api/state").json()
        evidence["state_after_ready_ms"] = round((time.perf_counter() - t2) * 1000, 1)
        assert state["current"] == before["current"], (state["current"], before["current"])
        assert state["head_anchor"] == before["head_anchor"] and state["epoch_status"] == "ready"
        assert state["rendering"]["active"] is None and state["rendering"]["pending_revision"] is None
        action = http.get(state["current"]["action_url"], headers={"Range": "bytes=0-65535"})
        assert action.status_code == 206 and action.content[4:8] == b"ftyp"  # the head action is served
        assert [s["bundle_id"] for s in state["segments"]] == [before["current"]["bundle_id"]]  # the whole scene
        evidence["launch2_recovery"] = state["recovery"]
        pids["director_2"] = http.get("/api/director/status").json()["server_pid"]
        context = http.get("/api/director/context").json()
        evidence["context_equal"] = context["director_input"] == context_before["director_input"]
        evidence["director_input"] = context["director_input"]
        assert evidence["context_equal"]
        assert f'requested "{FIRST}"; outcome committed' in context["director_input"]
        head_sha = state["head_anchor"]["sha256"]

        with http.stream("GET", f"/api/events?after={state['seq']}") as response:
            stream = _events(response)
            t3 = time.perf_counter()
            second = http.post("/api/scene", json={"instruction": SECOND}).json()
            assert second["revision"] == first["revision"] + 1  # ids continue from the database
            done = _wait_published(stream, second["revision"], t3)
            evidence["second_action_published_s"] = round(time.perf_counter() - t3, 2)
        _mark("second_published")
        part = _part(launch.settings, done["data"]["bundle_id"])["provenance"]
        source = part["director"]["source"]
        evidence["second"] = {
            "bundle_id": done["data"]["bundle_id"],
            "director_context_revision": source["context_revision"],
            "restored_context_revision": context["context_revision"],
            "director_image_sha256": source["image_sha256"],
            "conditioning_sha256": part["conditioning"][0]["sha256"],
            "persisted_head_sha256": head_sha,
            "original_text": part["director"]["original_text"],
            "enhanced": part["director"]["enhanced"],
            "prompt": part["prompt"],
        }
        assert source["context_revision"] == context["context_revision"]
        assert source["image_sha256"] == head_sha == part["conditioning"][0]["sha256"]
        assert part["director"]["original_text"] == SECOND
        final = http.get("/api/state").json()
        assert final["current"]["revision"] == second["revision"]
        evidence["second_timings_ms"] = final["revisions"][-1]["timings_ms"]
        pids["gpu_worker_2"] = part["worker"]["worker_pid"]
        http.close()
    finally:
        if launch.thread.is_alive():
            evidence["launch2_stop_s"] = launch.stop()
        _mark("stopped")
        evidence["pids"] = pids
        evidence["leftovers"] = [name for name, pid in pids.items() if _alive(pid)]
        print(json.dumps(evidence, indent=2))
        (tmp_path / "s10-restart.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    assert evidence["leftovers"] == []
