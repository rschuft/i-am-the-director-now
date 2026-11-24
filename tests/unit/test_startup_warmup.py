"""S13 startup: background GPU-worker warm-up, the entry point's ready line, --open and Ctrl+C exit."""

import asyncio
import logging
import threading
from types import SimpleNamespace

import pytest

import i_am_the_director_now.__main__ as entry
from i_am_the_director_now.domain import runtime as runtime_module
from i_am_the_director_now.inference.client import WorkerUnavailable
from i_am_the_director_now.server import api


class FakeClient:
    def __init__(self, outcome) -> None:
        self.outcome = outcome
        self.state = "not_started"
        self.calls = 0

    def start(self):
        self.calls += 1
        if isinstance(self.outcome, BaseException):
            raise self.outcome
        self.state = "ready"
        return self.outcome

    def status(self):
        return SimpleNamespace(state=self.state)


def _warm(client, caplog) -> list[str]:
    with caplog.at_level(logging.INFO, logger="i_am_the_director_now.startup"):
        runtime_module.warm_gpu_worker(client).join(10)
    return [r.getMessage() for r in caplog.records if r.name == "i_am_the_director_now.startup"]


def test_warm_up_starts_the_worker_once_in_the_background_and_reports_ready(caplog) -> None:
    client = FakeClient(SimpleNamespace(generation=1, worker_pid=4321, fake=False))
    messages = _warm(client, caplog)
    assert client.calls == 1
    assert messages[0].startswith("GPU worker warm-up:")
    assert messages[-1].startswith("GPU worker ready in ") and "generation 1, worker pid 4321" in messages[-1]


def test_a_failed_warm_up_is_reported_and_left_to_the_first_scene(caplog) -> None:
    client = FakeClient(WorkerUnavailable("GPU worker exited during startup (exit 2)\ntail"))
    messages = _warm(client, caplog)
    assert messages[-1] == "GPU worker warm-up failed (the first scene retries): GPU worker exited during startup (exit 2)"
    assert any(r.levelno == logging.WARNING for r in caplog.records)


def test_a_warm_up_cut_short_by_shutdown_is_not_a_failure(caplog) -> None:
    client = FakeClient(WorkerUnavailable("GPU worker exited during startup"))
    client.state = "stopped"
    messages = _warm(client, caplog)
    assert messages[-1] == "GPU worker warm-up cancelled: the app is stopping"
    assert not any(r.levelno >= logging.WARNING for r in caplog.records)


def test_the_app_factory_passes_warm_up_through(monkeypatch) -> None:
    seen = []
    monkeypatch.setattr(runtime_module, "start_scene_runtime", lambda settings, **kw: seen.append(kw) or "rt")
    assert api.default_runtime_factory("settings") == "rt"
    assert api.default_runtime_factory("settings", warm_up=True) == "rt"
    assert seen == [{"warm_up": False}, {"warm_up": True}]


# --- entry point ----------------------------------------------------------------------------


class Recorder:
    def __init__(self) -> None:
        self.warm_up: list[bool] = []
        self.rotated: list[tuple] = []

    def config(self, settings, *, warm_up):
        self.warm_up.append(warm_up)
        return SimpleNamespace(settings=settings)


@pytest.fixture
def recorder(monkeypatch, tmp_path):
    rec = Recorder()
    monkeypatch.setattr(entry, "uvicorn_config", rec.config)
    monkeypatch.setattr(entry, "load_settings",
                        lambda port: SimpleNamespace(host="127.0.0.1", port=port, state_root=None,
                                                    run_logs=lambda: ("w.log", "d.log")))
    monkeypatch.setattr(entry, "rotate_logs", lambda paths: rec.rotated.append(tuple(paths)))
    monkeypatch.setattr(entry, "configure_logging", lambda: None)
    return rec


def test_main_warms_up_by_default_and_returns_zero_after_ctrl_c(monkeypatch, recorder) -> None:
    def run(self) -> None:
        self.started = True
        raise KeyboardInterrupt  # uvicorn re-raises the SIGINT it handled after a graceful shutdown

    monkeypatch.setattr(entry.AppServer, "run", run)
    assert entry.main(["--port", "9100"]) == 0
    assert entry.main(["--no-warmup"]) == 0
    assert recorder.warm_up == [True, False]
    assert recorder.rotated == [("w.log", "d.log")] * 2  # every app start keeps the previous run's logs


def test_main_returns_three_when_the_app_never_started(monkeypatch, recorder) -> None:
    monkeypatch.setattr(entry.AppServer, "run", lambda self: None)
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
    assert "IATDN_DISABLE_OVERRIDES='directr'" in caplog.text and recorder.warm_up == []


def test_main_refuses_an_unknown_transformer_override_value(monkeypatch, recorder, caplog) -> None:
    monkeypatch.setenv("IATDN_USE_TRANSFORMER_OVERRIDE", "remix")
    monkeypatch.setattr(entry.AppServer, "run", lambda self: pytest.fail("the app must not start"))
    with caplog.at_level(logging.ERROR, logger="i_am_the_director_now"):
        assert entry.main([]) == 2
    assert "IATDN_USE_TRANSFORMER_OVERRIDE='remix'" in caplog.text and recorder.warm_up == []


def test_main_refuses_an_unusable_state_root_before_anything_starts(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(entry, "configure_logging", lambda: None)
    monkeypatch.setattr(entry, "rotate_logs", lambda paths: pytest.fail("logs rotated"))
    monkeypatch.setattr(entry, "uvicorn_config", lambda *a, **k: pytest.fail("app configured"))
    for value in ("", "relative"):
        monkeypatch.setenv("IATDN_STATE_ROOT", value)
        assert entry.main([]) == 2
