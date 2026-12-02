"""Real S07 smoke through HTTP only: the app started by its real start path, one literal upload,
the A0 anchor over SSE, "set the table", its bundle, and a ranged fetch of the action MP4.

The app runs through its own entry point as ``scripts\\start.ps1`` starts it (``.venv\\Scripts\\python.exe -I``,
without VIRTUAL_ENV/CONDA_PREFIX/PYTHONHOME/PYTHONPATH), on scratch roots (``scratch_roots.py``: the same ``main``
with its database, media, logs and prompt edits under the test's temp directory), hidden in
its own job object (:class:`ManagedChild`); its CPU director and GPU worker are its own children.
pwsh itself is not the launcher here: the Microsoft Store build of pwsh started the app outside
the caller's job object (observed in S07), so a tree kill through it left the app running. At
the end the whole tree is terminated and every process is checked gone. Opt-in, gated on the verified model bundles:
    .venv\\Scripts\\python.exe -I -m pytest -m windows_gpu tests/windows_gpu/test_api_smoke.py -s
"""

import ctypes
import json
import socket
import sys
import time
from pathlib import Path

import httpx
import pytest

from i_am_the_director_now.childproc import ManagedChild, child_environment
from i_am_the_director_now.models.resolver import BundleUnavailableError, resolve_bundle
from i_am_the_director_now.settings import load_settings

from .scratch_roots import scratch_settings

pytestmark = [
    pytest.mark.windows_gpu,
    pytest.mark.links("tools"),  # the director runs from .local\tools\llama
    pytest.mark.skipif(sys.platform != "win32", reason="Windows app"),
]

REPO = Path(__file__).resolve().parents[2]
IMAGE = REPO / "tests" / "fixtures" / "images" / "person_beside_table.jpg"
INSTRUCTION = "set the table"
CEILING_S = 1800.0  # a hang bound per revision, not an expected duration
START_CEILING_S = 180.0

SETTINGS = load_settings()
try:
    resolve_bundle(SETTINGS, "ltx")
    resolve_bundle(SETTINGS, "director")
    SKIP = None
except BundleUnavailableError as exc:
    SKIP = f"model bundle not verified ({exc}); run bootstrap -Models"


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


def _events(response: httpx.Response):
    """Yield (id, event, data) SSE messages; a keepalive comment yields (None, ":", None)."""
    current: dict[str, str] = {}
    for line in response.iter_lines():
        if line.startswith(":"):
            yield None, ":", None
            continue
        if line == "":
            if "id" in current:
                yield current["id"], current.get("event", ""), json.loads(current.get("data", "null"))
            current = {}
            continue
        field, _, value = line.partition(": ")
        current[field] = value


def _wait_published(stream, revision: int, started: float, log: list[dict]) -> dict:
    for event_id, kind, data in stream:
        elapsed = round(time.perf_counter() - started, 2)
        assert elapsed < CEILING_S, f"revision {revision} did not publish"
        if data and data.get("revision") == revision:
            log.append({"t_s": elapsed, "id": event_id, "kind": kind, **{k: data["data"].get(k) for k in
                        ("phase", "bundle_id", "waiting_for") if k in data.get("data", {})}})  # fmt: skip
            if kind == "revision.phase" and data["data"].get("phase") in ("failed", "superseded"):
                raise AssertionError(f"revision {revision} ended {data['data']}")
            if kind == "bundle.published":
                return data
    raise AssertionError("event stream ended")


@pytest.mark.skipif(SKIP is not None, reason=SKIP or "")
def test_http_seed_direction_action_and_range(tmp_path) -> None:
    port = _free_port()
    base = f"http://127.0.0.1:{port}"
    env = child_environment(drop_names=("VIRTUAL_ENV", "CONDA_PREFIX", "PYTHONHOME", "PYTHONPATH"))
    evidence: dict = {"port": port}
    started = time.perf_counter()
    roots = scratch_settings(tmp_path / "roots", port)
    launcher = Path(__file__).with_name("scratch_roots.py")
    app = ManagedChild(
        [str(REPO / ".venv" / "Scripts" / "python.exe"), "-I", str(launcher), str(roots.scratch), "--port", str(port)],
        env=env, cwd=REPO, log_file=tmp_path / "app.log",
    )  # fmt: skip
    pids: dict[str, int] = {"app_launcher": app.pid}
    try:
        http = httpx.Client(base_url=base, timeout=httpx.Timeout(30.0, read=60.0))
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
        assert http.get("/").status_code == 200  # the page hands out the launch token
        cross = http.post("/api/scene", json={"instruction": "x"}, headers={"Origin": "http://evil.example"})
        assert cross.status_code == 403
        director = http.get("/api/director/status").json()
        pids["director"] = director["server_pid"]
        evidence["director"] = {k: director[k] for k in ("model_id", "multimodal_validated", "prompt_revision")}
        state = http.get("/api/state").json()
        log: list[dict] = []

        with http.stream("GET", f"/api/events?after={state['seq']}") as response:
            assert response.headers["content-type"].startswith("text/event-stream")
            stream = _events(response)

            t0 = time.perf_counter()
            with open(IMAGE, "rb") as fh:
                seed = http.post("/api/seed", files={"image": (IMAGE.name, fh, "image/jpeg")},
                                 headers={"Idempotency-Key": f"smoke-seed-{port}"})  # fmt: skip
            assert seed.status_code == 202, seed.text
            seed = seed.json()
            evidence["seed_response_ms"] = round((time.perf_counter() - t0) * 1000, 1)
            assert seed["mode"] == "literal_anchor"
            assert http.get(seed["preview"]["url"]).status_code == 200
            a0 = _wait_published(stream, seed["revision"], t0, log)
            evidence["a0_published_s"] = round(time.perf_counter() - t0, 2)
            assert a0["data"]["kind"] == "anchor" and a0["media"]["anchor_url"]

            t1 = time.perf_counter()
            scene = http.post("/api/scene", json={"instruction": INSTRUCTION})
            assert scene.status_code == 202, scene.text
            revision = scene.json()["revision"]
            action = _wait_published(stream, revision, t1, log)
            evidence["action_published_s"] = round(time.perf_counter() - t1, 2)
        evidence["events"] = log

        url = action["media"]["action_url"]
        t2 = time.perf_counter()
        ranged = http.get(url, headers={"Range": "bytes=0-65535"})
        evidence["range_fetch_ms"] = round((time.perf_counter() - t2) * 1000, 1)
        assert ranged.status_code == 206 and len(ranged.content) == 65536
        total = int(ranged.headers["content-range"].rsplit("/", 1)[1])
        assert ranged.headers["content-range"] == f"bytes 0-65535/{total}"
        assert ranged.headers["content-type"] == "video/mp4" and ranged.headers["cache-control"].startswith("private")
        assert ranged.content[4:8] == b"ftyp"
        assert http.get(url, headers={"Range": f"bytes={total}-"}).status_code == 416
        evidence["action"] = {"url": url, "bytes": total, "etag": ranged.headers["etag"]}

        final = http.get("/api/state").json()
        assert final["current"]["revision"] == revision and final["current"]["kind"] == "action"
        record = final["revisions"][-1]
        keys = ("instruction", "direction_mode", "timings_ms")
        evidence["continuation"] = {k: record[k] for k in keys}
        bundle = roots.media_published_dir / action["data"]["bundle_id"]
        part = json.loads((bundle / "action.part.json").read_text(encoding="ascii"))
        pids["gpu_worker"] = part["provenance"]["worker"]["worker_pid"]
        http.close()
    finally:
        t3 = time.perf_counter()
        code = app.terminate_tree()
        evidence["stop"] = {"exit_code": code, "terminate_ms": round((time.perf_counter() - t3) * 1000, 1)}
        evidence["pids"] = pids
        evidence["leftovers"] = [name for name, pid in pids.items() if pid and _alive(pid)]
        print(json.dumps(evidence, indent=2))
        (tmp_path / "s07-smoke.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")

    assert evidence["leftovers"] == []
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        assert s.connect_ex(("127.0.0.1", port)) != 0, "the port is still served after the tree kill"
