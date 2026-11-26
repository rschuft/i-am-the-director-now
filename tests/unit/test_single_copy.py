"""Post-S13 MC1: one copy of the app per port.

``start.ps1``'s preflight prints the app already running on the port (it used to print only failures, so the WARN was
swallowed and a second copy started) and exits :data:`doctor.EXIT_ALREADY_RUNNING`; the app's entry point takes the
port before anything else starts, so a second launch stops before it rotates the logs or starts its scene runtime, the
director or the GPU worker: when the copy on the port is this app it says so, opens that app's page with ``--open`` and
exits 0; any other program there: exit 3. The real script is the contract test ``tests/contract/test_start_script.py``.
"""

from __future__ import annotations

import socket

import pytest

from i_am_the_director_now import __main__ as entry
from i_am_the_director_now import doctor
from i_am_the_director_now.doctor import FAIL, WARN

from .running_app import RUNNING_VERSION, RunningApp
from .test_doctor import _clone, _ctx, _install_models


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# --- the preflight -------------------------------------------------------------------------------


def test_the_preflight_prints_the_running_app_and_says_so_in_its_exit_code(tmp_path, monkeypatch, capsys) -> None:
    root = _clone(tmp_path)
    _install_models(root)
    with RunningApp() as app:
        lines: list[str] = []
        checks = doctor.run_preflight(_ctx(root, port=app.port), lambda c: lines.append(c.line()))
        assert doctor.already_running(checks)
        assert lines == [f"WARN  port: the app (version {RUNNING_VERSION}) is already running at {app.url}  -> fix: "
                         "use it, or stop it with Ctrl+C in its console"]  # fmt: skip
        monkeypatch.setattr(doctor, "find_repo_root", lambda: root)
        assert doctor.main(["--preflight", "--port", str(app.port)]) == doctor.EXIT_ALREADY_RUNNING == 3
        assert "is already running at" in capsys.readouterr().out
        # Whatever else fails, the running copy is what start.ps1 reports (the failures are still printed).
        monkeypatch.setattr(doctor, "check_models", lambda ctx: [doctor.Check("models.ltx", FAIL, "missing", "fix")])
        assert doctor.main(["--preflight", "--port", str(app.port)]) == 3
        assert "FAIL  models.ltx" in capsys.readouterr().out
    # The full doctor reports it as before (a WARN, exit 0 when nothing fails).
    with RunningApp() as app:
        assert doctor.check_port(_ctx(root, port=app.port)).status == WARN


def test_the_preflight_still_fails_for_a_foreign_program_and_passes_a_free_port(tmp_path, monkeypatch) -> None:
    root = _clone(tmp_path)
    _install_models(root)
    monkeypatch.setattr(doctor, "find_repo_root", lambda: root)
    with RunningApp(answer=False) as foreign:
        assert doctor.main(["--preflight", "--port", str(foreign.port)]) == 1
    assert doctor.main(["--preflight", "--port", str(_free_port())]) == 0


# --- the entry point -----------------------------------------------------------------------------


@pytest.fixture
def launch(tmp_path, monkeypatch):
    """The entry point with nothing heavy behind it: the state root in tmp, and a record of what it started."""
    monkeypatch.setenv("IATDN_STATE_ROOT", str(tmp_path / "state"))
    monkeypatch.delenv("IATDN_DISABLE_OVERRIDES", raising=False)
    seen: dict[str, list] = {"rotated": [], "served": [], "opened": []}
    monkeypatch.setattr(entry, "rotate_logs", lambda paths: seen["rotated"].append(list(paths)))
    monkeypatch.setattr(entry.webbrowser, "open", lambda url: seen["opened"].append(url))

    class FakeServer:
        def __init__(self, config, *, url, open_browser=False) -> None:
            self.started, self.url = False, url

        def run(self, sockets=None) -> None:
            seen["served"].append(sockets)
            self.started = True

    monkeypatch.setattr(entry, "AppServer", FakeServer)
    monkeypatch.setattr(entry, "uvicorn_config", lambda settings, warm_up=True: object())
    handlers = list(entry.log.handlers)
    yield seen
    for handler in entry.log.handlers[len(handlers):]:  # configure_logging's, on this test's captured stderr
        entry.log.removeHandler(handler)


def test_a_second_launch_on_a_running_apps_port_starts_nothing_and_opens_that_app(launch, capsys) -> None:
    with RunningApp() as app:
        assert entry.main(["--port", str(app.port)]) == 0
        assert launch == {"rotated": [], "served": [], "opened": []}
        said = capsys.readouterr().err  # the app's console lines (its logger writes to stderr)
        assert f"{RUNNING_VERSION} is already running at {app.url}; not starting a second copy" in said
        assert entry.main(["--port", str(app.port), "--open"]) == 0
        assert launch == {"rotated": [], "served": [], "opened": [app.url]}  # the running app's page, as --open does


def test_a_foreign_program_on_the_port_stops_the_launch_before_anything_starts(launch) -> None:
    with RunningApp(answer=False) as foreign:
        assert entry.main(["--port", str(foreign.port), "--open"]) == 3
    assert launch == {"rotated": [], "served": [], "opened": []}


def test_a_launch_takes_the_port_before_it_starts_and_serves_on_that_socket(launch) -> None:
    port = _free_port()
    assert entry.main(["--port", str(port)]) == 0
    (sockets,) = launch["served"]
    (sock,) = sockets
    try:
        assert sock.getsockname() == ("127.0.0.1", port) and len(launch["rotated"]) == 1
        assert entry.claim_port("127.0.0.1", port) is None  # held: a second copy cannot take it
    finally:
        sock.close()
    again = entry.claim_port("127.0.0.1", port)  # released with the socket
    assert again is not None
    again.close()
