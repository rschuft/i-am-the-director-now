"""Contract: ``scripts\\start.ps1`` runs setup only when the installation needs it, and never while the app runs.

Two kinds of run (PowerShell 7, windowless):

* **This clone's own script** (post-S13 MC1): against a stand-in for a running copy of the app on a free loopback port
  (``tests/unit/running_app.py`` ``RunningApp``: ``/api/health`` answers like the app's), with ``IATDN_STATE_ROOT`` in
  tmp. It must print the "already running" line and its own, start nothing (no setup, no app launch, no logs rotated
  into the state root) and exit 0; with ``-Open`` the page of the running app opens the way a normal start opens it
  (the app's own ``--open``, i.e. Python's ``webbrowser``), captured through the standard ``BROWSER`` variable by a
  script that only writes the URL to a file. The running app is found before anything about the installation, so these
  need no ``web\\dist`` and no setup, in any clone.
* **The script copied into a scratch clone of fakes** (``script_rig.py``): a fake ``.venv`` python answers the install
  check, the preflight and the app launch from a plan, and a fake ``bootstrap.ps1`` stands for setup. A real setup or a
  download cannot happen there. Checked: a current installation runs no setup and changes nothing; an out-of-date one
  runs setup (never with ``-Models``) and then starts; nothing changes while a program from the clone runs; a test
  clone's ``.venv`` (``tests/checkout_venv.py``) is never set up; a failed setup stops the start.

Skips without Windows, PowerShell 7, the clone's ``.venv`` (``scripts\\bootstrap.ps1``) or, for the scratch clones,
pip's script launcher.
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

_spec = importlib.util.spec_from_file_location("iatdn_script_rig", Path(__file__).with_name("script_rig.py"))
rig_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rig_module)

pytestmark = [
    pytest.mark.skipif(sys.platform != "win32", reason="start.ps1 is the Windows launcher"),
    pytest.mark.skipif(PWSH is None, reason="PowerShell 7 (pwsh) is not on PATH"),
]
needs_venv = pytest.mark.skipif(not VENV_PYTHON.is_file(),
                                reason="the clone's .venv is not installed (scripts\\bootstrap.ps1)")  # fmt: skip
needs_rig = pytest.mark.skipif(rig_module.skip_reason() is not None, reason=str(rig_module.skip_reason()))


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


@needs_venv
def test_start_says_the_app_is_already_running_starts_nothing_and_exits_0(tmp_path) -> None:
    running = _running_app()
    with running.RunningApp() as app:
        done = _start(tmp_path, app.port)
    out = done.stdout + done.stderr
    assert done.returncode == 0, out
    assert f"WARN  port: the app (version {running.RUNNING_VERSION}) is already running at {app.url}" in out, out
    assert f"[start] The app is already running at {app.url} - not starting a second copy." in out, out
    assert "Starting at" not in out and "Started server process" not in out and "setup" not in out.lower(), out
    assert not (tmp_path / "state" / "logs").exists()  # nothing of a launch ran (its logs would rotate there)


@needs_venv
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


# --- the script in a scratch clone of fakes --------------------------------------------------------------------------

PORT = "8799"  # only passed to the fakes: nothing listens or is bound
PYTHON_BODY = '''\
if args[:3] == ["-I", "-m", "i_am_the_director_now.doctor"]:
    if "--install-check" in args:
        for line in plan("install_lines", []):
            print(line)
        sys.exit(plan("install_check", 0))
    sys.exit(plan("preflight", 0) if "--preflight" in args else 0)
if args[:3] == ["-I", "-m", "i_am_the_director_now"]:
    print("the app ran")
    sys.exit(0)
if "--block" in args:
    sys.stdin.read()
sys.exit(0)
'''
INSTALL_CHECK = ["-I", "-m", "i_am_the_director_now.doctor", "--install-check", "--port", PORT]
PREFLIGHT = ["-I", "-m", "i_am_the_director_now.doctor", "--preflight", "--port", PORT]
APP = ["-I", "-m", "i_am_the_director_now", "--port", PORT]


def _scratch(tmp_path: Path, *, venv: bool = True):  # noqa: ANN202
    """A scratch clone with the real start.ps1, a fake setup and (``venv``) a fake ``.venv`` python."""
    rig = rig_module.Rig(tmp_path)
    rig.copy_script("start.ps1")
    template = rig.fake_exe(rig.root / "template" / "python.exe", "python", PYTHON_BODY)
    venv_python = rig.repo / ".venv" / "Scripts" / "python.exe"
    if venv:
        venv_python.parent.mkdir(parents=True)
        shutil.copyfile(template, venv_python)
    plan = str(rig.plan_file).replace("'", "''")
    rig.fake_script("bootstrap.ps1", (  # setup: makes the .venv when asked to, then exits as planned
        f"$plan = Get-Content -LiteralPath '{plan}' -Raw | ConvertFrom-Json\n"
        "if ($plan.PSObject.Properties['makes_venv']) {\n"
        f"    New-Item -ItemType Directory -Force -Path '{venv_python.parent}' | Out-Null\n"
        f"    Copy-Item -LiteralPath '{template}' -Destination '{venv_python}'\n"
        "}\n"
        "if ($plan.PSObject.Properties['setup_exit']) { exit $plan.setup_exit }"))  # fmt: skip
    return rig


def _out(done) -> str:  # noqa: ANN001
    return done.stdout + done.stderr


@needs_rig
def test_a_current_installation_starts_without_setup_and_changes_nothing(tmp_path) -> None:
    rig = _scratch(tmp_path)
    rig.plan(install_check=0)
    before = rig_module.snapshot(rig.repo)
    done = rig.run("start.ps1", "-Port", PORT)
    out = _out(done)
    assert done.returncode == 0, out
    # The install check (local and offline: tests/unit/test_doctor.py), the preflight, the app: nothing else ran.
    assert rig.calls() == [["python", *INSTALL_CHECK], ["python", *PREFLIGHT], ["python", *APP]], out
    assert "setup" not in out.lower() and "the app ran" in out, out
    assert rig_module.snapshot(rig.repo) == before


@needs_rig
def test_an_out_of_date_installation_is_set_up_without_models_and_then_starts(tmp_path) -> None:
    rig = _scratch(tmp_path)
    rig.plan(install_check=1, install_lines=["  out of date: venv-sync: .venv differs from uv.lock"])
    done = rig.run("start.ps1", "-Port", PORT)
    out = _out(done)
    assert done.returncode == 0, out
    assert rig.calls() == [["python", *INSTALL_CHECK], ["bootstrap.ps1"], ["python", *PREFLIGHT], ["python", *APP]], out
    assert out.index("out of date: venv-sync") < out.index("[start] Running setup first") < out.index("the app ran"), out


@needs_rig
def test_nothing_changes_while_a_program_from_the_clone_runs(tmp_path) -> None:
    rig = _scratch(tmp_path)
    rig.plan(install_check=1)
    program = subprocess.Popen([str(rig.repo / ".venv" / "Scripts" / "python.exe"), "--block"],
                               stdin=subprocess.PIPE, creationflags=NO_WINDOW)  # fmt: skip
    try:
        before = rig_module.snapshot(rig.repo)
        done = rig.run("start.ps1", "-Port", PORT)
    finally:
        program.stdin.close()  # the stand-in reads until its input ends
        program.wait(timeout=rig_module.TIMEOUT_S)
    out = _out(done)
    assert done.returncode == 1, out
    assert f"a program from this clone is running: python (pid {program.pid})" in out, out
    assert "Nothing was changed." in out, out
    assert rig.calls("bootstrap.ps1") == [], out  # no setup: the install check only, then the stop
    assert [c for c in rig.calls() if c != ["python", "--block"]] == [["python", *INSTALL_CHECK]], rig.calls()
    assert rig_module.snapshot(rig.repo) == before


@needs_rig
def test_without_a_venv_setup_runs_after_checking_that_nothing_from_the_clone_runs(tmp_path) -> None:
    rig = _scratch(tmp_path, venv=False)
    rig.plan(makes_venv=True)
    done = rig.run("start.ps1", "-Port", PORT)
    out = _out(done)
    assert done.returncode == 0, out
    assert "[start] Not installed yet (no .venv)." in out, out
    assert rig.calls() == [["bootstrap.ps1"], ["python", *PREFLIGHT], ["python", *APP]], out


@needs_rig
def test_a_test_clones_venv_is_never_set_up(tmp_path) -> None:
    rig = _scratch(tmp_path)
    (rig.repo / ".venv" / rig_module.CHECKOUT_VENV_MARKER).write_text("{}", encoding="utf-8")
    rig.plan(install_check=1)
    done = rig.run("start.ps1", "-Port", PORT)
    out = _out(done)
    assert done.returncode == 0, out
    assert "Setup is not run here" in out, out
    assert rig.calls() == [["python", *INSTALL_CHECK], ["python", *PREFLIGHT], ["python", *APP]], out


@needs_rig
def test_a_failed_setup_stops_the_start(tmp_path) -> None:
    rig = _scratch(tmp_path)
    rig.plan(install_check=1, setup_exit=1)
    done = rig.run("start.ps1", "-Port", PORT)
    out = _out(done)
    assert done.returncode == 1 and "Setup did not finish (exit 1)" in out, out
    assert rig.calls() == [["python", *INSTALL_CHECK], ["bootstrap.ps1"]], out


@needs_rig
def test_the_app_running_on_the_port_is_found_before_setup(tmp_path) -> None:
    rig = _scratch(tmp_path)
    rig.plan(install_check=3)  # the check found the app answering on the port (and the installation out of date)
    before = rig_module.snapshot(rig.repo)
    done = rig.run("start.ps1", "-Port", PORT, "-Open")
    out = _out(done)
    assert done.returncode == 0 and "not starting a second copy" in out, out
    assert rig.calls() == [["python", *INSTALL_CHECK], ["python", *APP, "--open"]], out  # its page opens
    assert rig_module.snapshot(rig.repo) == before
