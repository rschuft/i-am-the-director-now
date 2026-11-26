"""Contract (post-S13 MC1): ``scripts\\start.ps1`` never starts a second copy of a running app.

The real script runs (PowerShell 7, windowless) against a stand-in for a running copy of the app on a free loopback
port (``tests/unit/test_single_copy.py`` ``RunningApp``: ``/api/health`` answers like the app's), with
``IATDN_STATE_ROOT`` in tmp. It must print the preflight's "already running" line and its own, start nothing (no app
launch, no logs rotated into the state root) and exit 0; with ``-Open`` the page of the running app opens the way a
normal start opens it (the app's own ``--open``, i.e. Python's ``webbrowser``), here captured through the standard
``BROWSER`` variable by a script that only writes the URL to a file, so no browser or window opens.

Skips without Windows, PowerShell 7 or the clone's ``.venv`` (``scripts\\bootstrap.ps1``).
"""

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
START = REPO / "scripts" / "start.ps1"
VENV_PYTHON = REPO / ".venv" / "Scripts" / "python.exe"
PWSH = shutil.which("pwsh")
NO_WINDOW = 0x08000000
TIMEOUT_S = 120.0  # a hang bound (the preflight and, with -Open, the app's entry point import the server)

pytestmark = [
    pytest.mark.skipif(sys.platform != "win32", reason="start.ps1 is the Windows launcher"),
    pytest.mark.skipif(PWSH is None, reason="PowerShell 7 (pwsh) is not on PATH"),
    pytest.mark.skipif(not VENV_PYTHON.is_file(), reason="the clone's .venv is not installed (scripts\\bootstrap.ps1)"),
]


def _running_app():
    spec = importlib.util.spec_from_file_location("mc1_running_app", REPO / "tests" / "unit" / "running_app.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _start(tmp_path: Path, port: int, *args: str, browser: Path | None = None) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("IATDN_", "PYTHON"))}
    env["IATDN_STATE_ROOT"] = str(tmp_path / "state")
    if browser is not None:
        env["BROWSER"] = str(browser)
    return subprocess.run(
        [PWSH, "-NoProfile", "-NonInteractive", "-File", str(START), "-Port", str(port), *args],
        cwd=REPO, env=env, capture_output=True, text=True, timeout=TIMEOUT_S, creationflags=NO_WINDOW,
    )  # fmt: skip


def test_start_says_the_app_is_already_running_starts_nothing_and_exits_0(tmp_path) -> None:
    running = _running_app()
    with running.RunningApp() as app:
        done = _start(tmp_path, app.port)
    out = done.stdout + done.stderr
    assert done.returncode == 0, out
    assert f"WARN  port: the app (version {running.RUNNING_VERSION}) is already running at {app.url}" in out, out
    assert f"[start] The app is already running at {app.url} - not starting a second copy." in out, out
    assert "Starting at" not in out and "Started server process" not in out, out
    assert not (tmp_path / "state" / "logs").exists()  # nothing of a launch ran (its logs would rotate there)


def test_start_open_opens_the_running_apps_page_the_way_a_normal_start_does(tmp_path) -> None:
    if " " in str(tmp_path):
        pytest.skip("BROWSER takes a command without spaces")
    opened = tmp_path / "opened.txt"
    browser = tmp_path / "browser.cmd"  # what Python's webbrowser runs for BROWSER: it records the URL, opens nothing
    browser.write_text(f'@echo %~1>"{opened}"\r\n', encoding="ascii")
    running = _running_app()
    with running.RunningApp() as app:
        done = _start(tmp_path, app.port, "-Open", browser=browser)
    out = done.stdout + done.stderr
    assert done.returncode == 0, out
    assert f"[start] The app is already running at {app.url} - not starting a second copy." in out, out
    assert f"is already running at {app.url}; not starting a second copy" in out, out  # the app's own --open
    assert opened.read_text(encoding="ascii").strip() == app.url, out
    assert "Starting at" not in out and not (tmp_path / "state" / "logs").exists(), out
