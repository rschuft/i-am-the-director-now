"""The app's launch: no video model ahead of need (W18), the entry point's ready line, --open and Ctrl+C exit.

W18 (the Owner, 2026-11-27: "We should take out the warmup for the video model. One of the first steps is often using
fit or generate which both need the image model.") supersedes S13's startup warm-up and W1's per-worker warm-up: the
launch starts no GPU worker, the first job that needs the video model starts it through the client's lazy path, its
progress says that the video model loads, and nothing of the warm-up (flag, message, indicator, option) remains.
"""

import ast
import asyncio
import dataclasses
import inspect
import logging
import re
import shutil
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

import i_am_the_director_now.__main__ as entry
from i_am_the_director_now.application import runtime as runtime_module
from i_am_the_director_now.application import runtime_startup
from i_am_the_director_now.application.runtime import GPU_LABELS, LOADING_MODEL_PHASE, PROMPT_PHASE, SceneRuntime
from i_am_the_director_now.domain.types import Phase
from i_am_the_director_now.inference import client as client_module
from i_am_the_director_now.inference import protocol, worker
from i_am_the_director_now.inference.client import GpuWorkerClient, WorkerConfig, build_worker_args, pinned_bundle_probe
from i_am_the_director_now.inference.fake_pipeline import FAKE_ENV
from i_am_the_director_now.server import api
from i_am_the_director_now.settings import Settings

from .test_scene_runtime import GPU, SEED, TIMEOUT, FakeDirector, FakeMedia

REPO = Path(__file__).resolve().parents[2]


# --- no GPU worker at launch ------------------------------------------------------------------------------------------


class RecordingClient:
    """Stands in for the GPU client the launch builds: records every way a worker could be started."""

    made: list["RecordingClient"] = []
    predicts_length = True  # as the real client (W46a: the renderer port's flag)

    def __init__(self, cfg, *, bundle_probe, variants=None, spawn=None) -> None:  # noqa: ANN001
        self.cfg, self.probe, self.variants = cfg, bundle_probe, variants
        self.starts: list[str] = []
        self.selected: list[str] = []
        RecordingClient.made.append(self)

    def start(self, *, switch: bool = False):  # noqa: ANN201
        self.starts.append("start")
        raise AssertionError("the launch must not start the GPU worker")

    def switch_to(self, bundle_id: str):  # noqa: ANN201
        self.starts.append(f"switch {bundle_id}")
        raise AssertionError("the launch must not start the GPU worker")

    def render(self, *a, **k):  # noqa: ANN002, ANN003, ANN201
        self.starts.append("render")
        raise AssertionError("nothing renders at launch")

    def predict_length(self, *a, **k):  # noqa: ANN002, ANN003, ANN201
        self.starts.append("length")
        raise AssertionError("nothing predicts at launch")

    def select(self, bundle_id: str) -> None:
        self.selected.append(bundle_id)

    def serving(self) -> None:
        return None

    def status(self):  # noqa: ANN201
        return SimpleNamespace(state="not_started")

    def stop(self) -> None:
        return None


def test_the_launch_starts_no_gpu_worker_even_with_the_video_model_there(tmp_path, monkeypatch) -> None:
    """The real ``start_scene_runtime`` with the video model selected (a stand-in selection) and the director's model
    missing (no llama.cpp here): the runtime comes up, the GPU client is built, and no worker is started or asked for
    anything; the worker it would start carries no warm-up flag."""
    clone = tmp_path / "clone"
    shutil.copytree(REPO / "config", clone / "config")
    settings = Settings(repo_root=clone, port=8799, state_root=tmp_path / "state")
    gpu = SimpleNamespace(bundle_id=GPU, loras=(), cast_loras=(), reference_sheet=None)
    monkeypatch.setattr(runtime_startup, "launch_video_selection", lambda *a, **k: gpu)
    monkeypatch.setattr(runtime_startup, "bundle_options", lambda *a, **k: runtime_startup.no_bundle_options())
    monkeypatch.setattr(runtime_startup, "identity_loras_of", lambda selection: ())
    monkeypatch.setattr(runtime_startup, "record_lora_detections", lambda store, selection: None)
    monkeypatch.setattr(runtime_startup, "model_report", lambda *a, **k: {"gpu": {"bundle_id": GPU}})
    monkeypatch.setattr(runtime_startup, "launch_director_missing", lambda s: True)
    from i_am_the_director_now.media import ffmpeg

    monkeypatch.setattr(ffmpeg.FFmpegTools, "from_settings", classmethod(lambda cls, s: SimpleNamespace()))
    monkeypatch.setattr(client_module, "GpuWorkerClient", RecordingClient)
    RecordingClient.made.clear()
    runtime = runtime_startup.start_scene_runtime(settings)
    try:
        (made,) = RecordingClient.made
        assert runtime.renderer is made and not runtime.video_model_missing
        assert made.starts == []  # no worker at launch: the first job that needs the video model starts it
        assert "--warm-up" not in build_worker_args(made.cfg, 1, GPU)
        assert runtime.gpu_view()["indicator"] is None and "warm_up" not in runtime.gpu_view()
    finally:
        runtime.close()
    assert made.starts == []


# --- the first video job starts it; its progress says the model loads ---------------------------------------------------


def test_the_first_video_job_starts_the_worker_and_its_progress_says_the_model_loads(tmp_path) -> None:
    """The real GPU client and worker process (fake pipeline): nothing runs until the opening; the opening's job starts
    the worker (the client's lazy path) and its progress first says the video model loads (``loading_model``, the
    page's "loading the video model…"); the next segment reuses that worker and its progress starts as always."""
    client = GpuWorkerClient(
        WorkerConfig(allow_roots=(tmp_path / "media",), cwd=tmp_path, ready_timeout_s=60.0,
                     log_file=tmp_path / "gpu-worker.log", extra_env=((FAKE_ENV, "1"),)),
        bundle_probe=pinned_bundle_probe(GPU))  # fmt: skip
    image = tmp_path / "table.png"
    image.write_bytes(b"pixels of table")
    rt = SceneRuntime(director=FakeDirector(), renderer=client, media=FakeMedia(tmp_path / "media"), gpu_bundle_id=GPU)
    try:
        assert client.status().state == "not_started" and client.serving() is None and client.generation == 0
        opening = rt.wait_for_revision(rt.submit_seed(image, SEED), TIMEOUT)
        assert opening.status is Phase.PUBLISHED, opening
        assert client.generation == 1 and client.serving() == GPU
        second = rt.wait_for_revision(rt.submit_instruction("he waves"), TIMEOUT)
        assert second.status is Phase.PUBLISHED, second
        status = client.status()
        assert client.generation == 1 and status.restarts == 0 and status.jobs_completed == 2  # the same worker
    finally:
        rt.close()

    def phases(revision: int) -> list[str]:
        return [e.data.get("phase") for e in rt.events_after(0) if e.kind == "job.progress" and e.revision == revision]

    first, then = phases(opening.revision), phases(second.revision)
    assert first[0] == LOADING_MODEL_PHASE and first.count(LOADING_MODEL_PHASE) == 1, first
    assert PROMPT_PHASE not in first  # the worker started and encoded the prompt inside that step
    assert then[0] == PROMPT_PHASE and LOADING_MODEL_PHASE not in then, then
    assert rt.faults == []


def test_a_worker_started_before_any_render_still_says_the_model_loads(tmp_path) -> None:
    """A worker started before any render (the eager restart after a crash) runs but has loaded nothing: the first
    render on it still says the video model loads; the next one does not."""
    client = GpuWorkerClient(
        WorkerConfig(allow_roots=(tmp_path / "media",), cwd=tmp_path, ready_timeout_s=60.0,
                     log_file=tmp_path / "gpu-worker.log", extra_env=((FAKE_ENV, "1"),)),
        bundle_probe=pinned_bundle_probe(GPU))  # fmt: skip
    image = tmp_path / "table.png"
    image.write_bytes(b"pixels of table")
    rt = SceneRuntime(director=FakeDirector(), renderer=client, media=FakeMedia(tmp_path / "media"), gpu_bundle_id=GPU)
    try:
        client.start()  # as the eager restart after a crash starts it
        assert client.serving() == GPU
        opening = rt.wait_for_revision(rt.submit_seed(image, SEED), TIMEOUT)
        second = rt.wait_for_revision(rt.submit_instruction("he waves"), TIMEOUT)
        assert client.generation == 1 and client.status().jobs_completed == 2
    finally:
        rt.close()

    def phases(revision: int) -> list[str]:
        return [e.data.get("phase") for e in rt.events_after(0) if e.kind == "job.progress" and e.revision == revision]

    assert phases(opening.revision)[0] == LOADING_MODEL_PHASE and phases(opening.revision).count(LOADING_MODEL_PHASE) == 1
    assert LOADING_MODEL_PHASE not in phases(second.revision)


def test_after_an_image_job_or_a_training_no_worker_is_started_until_a_video_job_needs_it(tmp_path) -> None:
    """The GPU hand-off of a Fit, Generate, sheet or training (pause, stop, resume; the jobs' own call order is held by
    their tests) leaves no worker running and starts none: the next direction starts it, and says the model loads."""
    client = GpuWorkerClient(
        WorkerConfig(allow_roots=(tmp_path / "media",), cwd=tmp_path, ready_timeout_s=60.0,
                     log_file=tmp_path / "gpu-worker.log", extra_env=((FAKE_ENV, "1"),)),
        bundle_probe=pinned_bundle_probe(GPU))  # fmt: skip
    image = tmp_path / "table.png"
    image.write_bytes(b"pixels of table")
    rt = SceneRuntime(director=FakeDirector(), renderer=client, media=FakeMedia(tmp_path / "media"), gpu_bundle_id=GPU)
    try:
        rt.wait_for_revision(rt.submit_seed(image, SEED), TIMEOUT)
        assert client.generation == 1 and client.serving() == GPU
        assert not hasattr(rt, "restart_renderer")  # W18: the hand-off has no restart any more
        hold = rt.pause_renders("a starting image is being made")
        released = rt.stop_renderer(hold)
        rt.resume_renders(hold)  # the job ended: rendering resumes, nothing starts
        assert released["worker_state"] == "stopped" and client.serving() is None
        assert client.status().state == "stopped" and client.generation == 1
        waved = rt.wait_for_revision(rt.submit_instruction("he waves"), TIMEOUT)
        assert client.generation == 2  # the direction's own job started it
    finally:
        rt.close()
    phases = [e.data.get("phase") for e in rt.events_after(0) if e.kind == "job.progress" and e.revision == waved.revision]
    assert phases[0] == LOADING_MODEL_PHASE and phases.count(LOADING_MODEL_PHASE) == 1


def test_a_render_without_a_length_prediction_says_the_model_loads_before_it_starts_the_worker(tmp_path) -> None:
    """A fixed length (no length request starts the worker first): the render's own step says the model loads."""
    from .test_scene_model import SwitchRenderer

    renderer = SwitchRenderer()
    image = tmp_path / "table.png"
    image.write_bytes(b"pixels of table")
    rt = SceneRuntime(director=FakeDirector(), renderer=renderer, media=FakeMedia(tmp_path / "media"), gpu_bundle_id=GPU,
                      fixed_length=288)  # fmt: skip
    try:
        opening = rt.wait_for_revision(rt.submit_seed(image, SEED), TIMEOUT)
        second = rt.wait_for_revision(rt.submit_instruction("he waves"), TIMEOUT)
    finally:
        rt.close()

    def phases(revision: int) -> list[str]:
        return [e.data.get("phase") for e in rt.events_after(0) if e.kind == "job.progress" and e.revision == revision]

    assert phases(opening.revision)[-1] == LOADING_MODEL_PHASE  # after the length, right before the render
    assert LOADING_MODEL_PHASE not in phases(second.revision)  # the worker serves the scene's bundle now


# --- nothing of the warm-up remains --------------------------------------------------------------------------------


_WARM = re.compile(r"warm_up|warm-up|warmup|warming|warm_gpu", re.IGNORECASE)


def _docstrings(tree: ast.AST) -> set[int]:
    out = set()
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and body:
            first = body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                out.add(id(first.value))
    return out


def test_no_warm_up_flag_message_or_name_remains_in_the_app() -> None:
    """No name, keyword, argument or string of the app's code (docstrings record history) and no line of the page
    or the start script speaks of a warm-up; the worker refuses the old flag and the protocol the old message."""
    hits = []
    for path in sorted((REPO / "src" / "i_am_the_director_now").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        skip = _docstrings(tree)
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Name):
                names = [node.id]
            elif isinstance(node, ast.Attribute):
                names = [node.attr]
            elif isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)):
                names = [node.name]
            elif isinstance(node, ast.arg):
                names = [node.arg]
            elif isinstance(node, ast.keyword) and node.arg:
                names = [node.arg]
            elif isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in skip:
                names = [node.value]
            hits += [f"{path.relative_to(REPO)}:{getattr(node, 'lineno', '?')}: {n[:60]}" for n in names if _WARM.search(n)]
    for path in sorted((REPO / "web" / "src").rglob("*.ts*")):
        if ".test." in path.name:  # the page's tests may name the old indicator to show it is gone
            continue
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            code = line.split("//", 1)[0]
            if _WARM.search(code):
                hits.append(f"{path.relative_to(REPO)}:{number}: {line.strip()[:80]}")
    for number, line in enumerate((REPO / "scripts" / "start.ps1").read_text(encoding="utf-8").splitlines(), 1):
        if _WARM.search(line):
            hits.append(f"scripts/start.ps1:{number}: {line.strip()[:80]}")
    assert hits == []
    assert "warm_up" not in {f.name for f in dataclasses.fields(WorkerConfig)}
    assert "warm_up" not in {f.name for f in dataclasses.fields(client_module.WorkerStatus)}
    assert "warm_up" not in inspect.signature(client_module.default_worker_config).parameters
    assert "warm_up" not in inspect.signature(runtime_startup.start_scene_runtime).parameters
    assert "warm_up" not in inspect.signature(api.uvicorn_config).parameters
    assert not hasattr(runtime_module, "warm_gpu_worker") and not hasattr(protocol, "WarmUp")
    assert all("warm" not in key and "Warm" not in label for key, label in GPU_LABELS.items())
    with pytest.raises(SystemExit):
        worker.parse_args(["--generation", "1", "--bundle-id", GPU, "--allow-root", str(REPO), "--warm-up"])
    with pytest.raises(protocol.ProtocolError):
        protocol.decode_worker_message('{"protocol": 1, "type": "warm_up", "state": "running", "ms": null, "parts": null,'
                                       ' "detail": null, "waited_ms": null, "figures": null}')  # fmt: skip


def test_the_app_factory_starts_the_runtime_without_options(monkeypatch) -> None:
    seen = []
    monkeypatch.setattr(runtime_module, "start_scene_runtime", lambda settings, **kw: seen.append(kw) or "rt")
    assert api.default_runtime_factory("settings") == "rt"
    assert seen == [{}]


# --- entry point ----------------------------------------------------------------------------


class Recorder:
    def __init__(self) -> None:
        self.configured: list[object] = []
        self.rotated: list[tuple] = []

    def config(self, settings):  # the entry point passes nothing but the settings (no warm-up option)
        self.configured.append(settings)
        return SimpleNamespace(settings=settings)


@pytest.fixture
def recorder(monkeypatch, tmp_path):
    rec = Recorder()
    monkeypatch.setattr(entry, "uvicorn_config", rec.config)
    monkeypatch.setattr(entry, "load_settings",
                        lambda port: SimpleNamespace(host="127.0.0.1", port=port, state_root=None,
                                                    state_db_file=tmp_path / "data" / "state.sqlite3",
                                                    run_logs=lambda: ("w.log", "d.log")))
    monkeypatch.setattr(entry, "rotate_logs", lambda paths: rec.rotated.append(tuple(paths)))
    monkeypatch.setattr(entry, "configure_logging", lambda: None)
    # Post-S13 MC1: the entry point takes its port first; here a stand-in (no real port, never the app's 8765).
    monkeypatch.setattr(entry, "claim_port", lambda host, port: SimpleNamespace(port=port, close=lambda: None))
    return rec


def test_main_refuses_an_earlier_builds_database_before_anything_starts(monkeypatch, recorder, tmp_path,
                                                                      caplog) -> None:  # fmt: skip
    """Post-S13 W48a: a database from an earlier build stops the launch with the plain message (exit 2) before the
    port is taken or the logs rotate; the file stays byte for byte."""
    import logging
    import sqlite3

    db = tmp_path / "data" / "state.sqlite3"
    db.parent.mkdir()
    conn = sqlite3.connect(db, isolation_level=None)
    conn.execute("CREATE TABLE schema_version (version INTEGER PRIMARY KEY, description TEXT, applied_at TEXT)")
    conn.execute("INSERT INTO schema_version VALUES (26, 'an earlier build', 'x')")
    conn.execute("PRAGMA user_version = 26")
    conn.close()
    before = db.read_bytes()
    claimed: list[int] = []
    monkeypatch.setattr(entry, "claim_port", lambda host, port: claimed.append(port))
    logger = logging.getLogger("i_am_the_director_now")
    monkeypatch.setattr(logger, "propagate", True)
    with caplog.at_level(logging.ERROR, logger="i_am_the_director_now"):
        assert entry.main(["--port", "9100"]) == 2
    assert "is from an earlier build of the app (schema 26)" in caplog.text and "Remove it first" in caplog.text
    assert "Traceback" not in caplog.text
    assert claimed == [] and recorder.rotated == [] and recorder.configured == []
    assert db.read_bytes() == before and sorted(p.name for p in db.parent.iterdir()) == ["state.sqlite3"]


def test_main_returns_zero_after_ctrl_c_and_has_no_warm_up_option(monkeypatch, recorder, capsys) -> None:
    def run(self, sockets=None) -> None:
        self.started = True
        raise KeyboardInterrupt  # uvicorn re-raises the SIGINT it handled after a graceful shutdown

    monkeypatch.setattr(entry.AppServer, "run", run)
    assert entry.main(["--port", "9100"]) == 0
    assert [s.port for s in recorder.configured] == [9100]
    assert recorder.rotated == [("w.log", "d.log")]  # every app start keeps the previous run's logs
    with pytest.raises(SystemExit):
        entry.main(["--no-warmup"])  # the old option is gone
    assert "--no-warmup" in capsys.readouterr().err and len(recorder.configured) == 1


def test_main_returns_three_when_the_app_never_started(monkeypatch, recorder) -> None:
    monkeypatch.setattr(entry.AppServer, "run", lambda self, sockets=None: None)
    assert entry.main([]) == 3


def test_ready_line_and_optional_browser(monkeypatch, caplog) -> None:
    async def base_startup(self, sockets=None) -> None:
        self.started = True

    monkeypatch.setattr(entry.uvicorn.Server, "startup", base_startup)
    opened = threading.Event()
    urls: list[str] = []
    monkeypatch.setattr(entry.webbrowser, "open", lambda url: urls.append(url) or opened.set())
    server = entry.AppServer(SimpleNamespace(), url="http://127.0.0.1:9100/", open_browser=True)
    with caplog.at_level(logging.INFO, logger="i_am_the_director_now"):
        asyncio.run(server.startup())
    assert opened.wait(10) and urls == ["http://127.0.0.1:9100/"]
    assert "is ready at http://127.0.0.1:9100/ (started in " in caplog.text
    quiet = entry.AppServer(SimpleNamespace(), url="http://127.0.0.1:9101/")
    urls.clear()
    asyncio.run(quiet.startup())
    assert urls == []


def test_main_refuses_an_unknown_disable_overrides_value(monkeypatch, recorder, caplog) -> None:
    monkeypatch.setenv("IATDN_DISABLE_OVERRIDES", "directr")
    monkeypatch.setattr(entry.AppServer, "run", lambda self: pytest.fail("the app must not start"))
    with caplog.at_level(logging.ERROR, logger="i_am_the_director_now"):
        assert entry.main([]) == 2
    assert "IATDN_DISABLE_OVERRIDES='directr'" in caplog.text and recorder.configured == []


def test_main_refuses_an_unusable_state_root_before_anything_starts(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(entry, "configure_logging", lambda: None)
    monkeypatch.setattr(entry, "rotate_logs", lambda paths: pytest.fail("logs rotated"))
    monkeypatch.setattr(entry, "uvicorn_config", lambda *a, **k: pytest.fail("app configured"))
    for value in ("", "relative"):
        monkeypatch.setenv("IATDN_STATE_ROOT", value)
        assert entry.main([]) == 2
