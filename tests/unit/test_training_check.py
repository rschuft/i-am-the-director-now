"""The training setup's check with real processes (``training/environment.py``): a check that hangs, with a process
of its own below it, never holds a training, its cancel or the app's close, and nothing of it is left.

Every check here is a real Python that starts another one and then waits for ever; both write their process ids first.
The time limit is never waited for: the clock it reads jumps past it once both are there."""

from __future__ import annotations

import ctypes
import json
import subprocess
import sys
import threading
import time
from ctypes import wintypes
from pathlib import Path

import pytest

from i_am_the_director_now import childproc
from i_am_the_director_now.childproc import CREATE_NO_WINDOW, DETACHED_PROCESS, ManagedChild
from i_am_the_director_now.models import downloads, fetch_child
from i_am_the_director_now.training import environment, jobs

from .gpu_hold_site import KILL_FAILS, LAUNCHER_ONLY
from .gpu_hold_site import Child as StuckChild
from .test_training import TIMEOUT, JobRig

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Windows job objects")

REPO = Path(__file__).resolve().parents[2]
PROMPT_S = 15.0  # a ceiling on what must come at once (the check itself hangs for ever)
HANGS = r"""
import os, subprocess, sys, threading
below = subprocess.Popen([sys.executable, "-I", "-c", "import threading; threading.Event().wait()"])
path = sys.argv[1]
with open(path + ".tmp", "w") as out:
    out.write(f"{os.getpid()} {below.pid}")
os.replace(path + ".tmp", path)
threading.Event().wait()
"""


class Check:
    """The hanging check: its process ids once both are there, and whether a process is still running."""

    def __init__(self, root: Path) -> None:
        self.file = root / "pids.txt"

    def args(self, python: Path) -> list[str]:
        return [sys.executable, "-I", "-c", HANGS, str(self.file)]

    def pids(self) -> list[int]:
        return [int(x) for x in self.file.read_text().split()] if self.file.is_file() else []

    def wait(self) -> list[int]:
        deadline = time.monotonic() + TIMEOUT
        while not self.pids():
            assert time.monotonic() < deadline, "the check did not start"
            threading.Event().wait(0.02)
        assert len(self.pids()) == 2
        return self.pids()

    def clock(self) -> float:
        """Time passes the limit as soon as both processes are there."""
        return 1e9 if self.pids() else 0.0


def _alive(pid: int) -> bool:
    """Whether the process is there (its exit has 5 s to show on its handle: a job ends its processes asynchronously)."""
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenProcess.restype = wintypes.HANDLE
    handle = k32.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
    if not handle:
        return False
    try:
        return k32.WaitForSingleObject(wintypes.HANDLE(handle), 5000) != 0
    finally:
        k32.CloseHandle(wintypes.HANDLE(handle))


def _windows_of(pids: list[int]) -> list[int]:
    """The visible windows these processes own."""
    user32, found = ctypes.WinDLL("user32"), []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def each(hwnd: int, _param: int) -> bool:
        pid = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if pid.value in pids and user32.IsWindowVisible(hwnd):
            found.append(hwnd)
        return True

    user32.EnumWindows(each, 0)
    return found


def _ready_but_for_the_apps_packages(settings) -> Path:  # noqa: ANN001
    """An environment that was built before the app's packages changed: it is checked again, not built."""
    root = Path(settings.repo_root)
    root.mkdir(parents=True, exist_ok=True)
    (root / "components.lock.toml").write_bytes((REPO / "components.lock.toml").read_bytes())
    venv = Path(settings.training_venv_dir)
    environment.venv_python(venv).parent.mkdir(parents=True)
    environment.venv_python(venv).write_bytes(b"")
    stamp = {**environment.environment_key(settings), environment.APP_PACKAGES_KEY: "0" * 64}
    (venv / environment.STAMP).write_text(json.dumps(stamp), encoding="utf-8")
    assert not environment.build_needed(settings) and not environment.is_current(settings)
    return venv / environment.STAMP


@pytest.fixture
def check(tmp_path, monkeypatch):  # noqa: ANN001, ANN201
    made = Check(tmp_path)
    monkeypatch.setattr(environment, "probe_args", made.args)
    yield made
    for pid in made.pids():  # only what a failing test leaves
        if _alive(pid):
            subprocess.run(["taskkill", "/F", "/PID", str(pid)], capture_output=True, check=False,
                           creationflags=CREATE_NO_WINDOW)  # fmt: skip


@pytest.fixture
def rig(tmp_path, check):  # noqa: ANN001, ANN201
    """A training whose environment is checked for real (and nothing else of it is)."""
    (tmp_path / "rig").mkdir()
    made = JobRig(tmp_path / "rig")
    made.runner.close()
    made.runner = jobs.TrainingRunner(
        made.settings, made.store, made.cast, made.host, assets=lambda s: Path("dev.safetensors"),
        base_files=lambda s: (Path("te"), Path("vae")), measure=made.measure, steps=6, checkpoint_every=3, poll_s=0.01,
        picture=None, downloads=made.runner.downloads)  # fmt: skip
    made.stamp = _ready_but_for_the_apps_packages(made.settings)
    made.before = made.stamp.read_bytes()
    yield made
    made.close()


def _nothing_is_left(rig, check, message: str) -> None:  # noqa: ANN001
    assert not any(_alive(pid) for pid in check.pids()), "the check's processes are still there"
    assert rig.runner.end_process()  # so any model may load
    assert rig.stamp.read_bytes() == rig.before and not environment.is_current(rig.settings)  # never ready
    assert rig.host.calls == []  # rendering was never paused for it
    assert rig.runner.rows.jobs()[0]["message"] == message


def test_a_check_that_hangs_is_ended_with_its_whole_tree_at_its_time_limit(rig, check, monkeypatch) -> None:  # noqa: ANN001
    """The training fails with what happened and what to try; no window of the two processes ever shows."""
    flags: list[int] = []
    real = subprocess.Popen

    class Popen(real):  # type: ignore[misc, valid-type]
        def __init__(self, *args, **kw) -> None:  # noqa: ANN002, ANN003
            flags.append(kw.get("creationflags", 0))
            super().__init__(*args, **kw)

    monkeypatch.setattr(childproc.subprocess, "Popen", Popen)
    seen: list[int] = []

    def clock() -> float:
        if check.pids():
            seen.extend(_windows_of(check.pids()))
        return check.clock()

    monkeypatch.setattr(environment, "_clock", clock, raising=False)
    rig.runner.start(rig.actor())
    check.wait()
    deadline = time.monotonic() + PROMPT_S
    while rig.runner.running and time.monotonic() < deadline:
        threading.Event().wait(0.02)
    assert not rig.runner.running, "the training still waits for its check"
    _nothing_is_left(rig, check, "Training failed while preparing the training set: checking the training setup took "
                     "longer than 10 minutes, so it was stopped. Close other programs, then try again; if it happens "
                     "again, restart the computer")  # fmt: skip
    assert seen == [] and len(flags) == 1
    assert flags[0] & CREATE_NO_WINDOW and not flags[0] & DETACHED_PROCESS


def test_a_cancel_ends_a_hanging_check_at_once(rig, check) -> None:  # noqa: ANN001
    rig.runner.start(rig.actor())
    check.wait()
    rig.runner.cancel()
    deadline = time.monotonic() + PROMPT_S
    while rig.runner.running and time.monotonic() < deadline:
        threading.Event().wait(0.02)
    assert not rig.runner.running, "the training still waits for its check"
    _nothing_is_left(rig, check, "Cancelled.")


def test_the_app_s_close_ends_a_hanging_check_at_once(rig, check) -> None:  # noqa: ANN001
    rig.runner.start(rig.actor())
    check.wait()
    closing = threading.Thread(target=rig.runner.close, daemon=True)
    closing.start()
    closing.join(PROMPT_S)
    assert not closing.is_alive(), "the close still waits for the check"
    _nothing_is_left(rig, check, jobs.INTERRUPTED)


@pytest.mark.parametrize("how", [KILL_FAILS, LAUNCHER_ONLY])
def test_a_check_that_cannot_be_ended_keeps_everything_else_out_until_it_is_gone(rig, monkeypatch, how) -> None:  # noqa: ANN001
    """The stuck-process rule of a training's steps (ADR 0031): no process is started in this test."""
    child = StuckChild(how)
    spawned: list[object] = []
    rig.runner._spawn = lambda args, **kw: spawned.append(args) or child  # noqa: SLF001
    ticks = iter(range(0, 10**9, 1000))
    monkeypatch.setattr(environment, "_clock", lambda: float(next(ticks)), raising=False)
    actor = rig.actor()
    rig.runner.start(actor)
    failed = rig.wait()
    assert failed["state"] == "failed" and failed["message"].endswith(
        "checking the training setup took longer than 10 minutes and could not be ended, so nothing else starts beside "
        "it; restart the app, then try again")  # fmt: skip
    assert not rig.runner.end_process()  # what the GPU owner asks before any model loads
    rig.runner.start(actor)
    assert rig.wait()["message"].endswith(jobs.STEP_STUCK) and len(spawned) == 1  # no second check beside it
    child.die()
    assert rig.runner.end_process() and rig.stamp.read_bytes() == rig.before


@pytest.mark.parametrize("answer", [(1, "Traceback (most recent call last):\nImportError: no"), (0, "no result")])
def test_only_a_check_that_passed_makes_the_environment_current(rig, answer) -> None:  # noqa: ANN001
    with pytest.raises(environment.TrainingEnvironmentError):
        environment.ensure_environment(rig.settings, check=lambda args, env: answer)
    assert rig.stamp.read_bytes() == rig.before and not environment.is_current(rig.settings)
    passed = (0, environment.PROBE_MARK + '{"torch": "2"}')
    assert environment.ensure_environment(rig.settings, check=lambda args, env: passed).stamp["probe"] == {"torch": "2"}
    assert environment.is_current(rig.settings)


@pytest.mark.parametrize("gone, kind, words", [
    (True, "check_stopped", "Checking the training environment took too long, so it was stopped. Close other programs, "
                            "then try again; if it happens again, restart the computer."),
    (False, "check_stuck", "Checking the training environment took too long and could not be ended. Restart the app, "
                           "then try again."),
])  # fmt: skip
def test_a_build_whose_check_took_too_long_says_so_with_the_download(rig, gone, kind, words) -> None:  # noqa: ANN001
    def ensure(settings, log, *, build=False):  # noqa: ANN001, ANN202
        raise environment.CheckStopped(gone)

    item = {"name": "training-environment", "bytes": 1, **downloads.environment_paths(rig.settings)}
    with pytest.raises(fetch_child.BuildFailed) as caught:
        fetch_child.build_environment(item, lambda event: None, lambda line: None, ensure=ensure)
    assert caught.value.kind == kind
    assert downloads.failure_text(kind, "the training environment", "").startswith(words)


def test_a_setup_still_in_use_is_not_built_over(rig, monkeypatch) -> None:  # noqa: ANN001
    """What a check that could not be ended keeps open: nothing is installed beside it."""
    stamp = json.loads(rig.stamp.read_text(encoding="utf-8"))
    rig.stamp.write_text(json.dumps({**stamp, "trainer": "another"}), encoding="utf-8")
    for tool in (environment.venv_python(rig.settings.venv_dir), environment.uv_executable(rig.settings)):
        tool.parent.mkdir(parents=True, exist_ok=True)
        tool.write_bytes(b"")
    ran: list[object] = []
    with open(rig.stamp, "rb"):  # Windows removes no file that is open
        with pytest.raises(environment.TrainingEnvironmentError, match="still in use.*restart the app"):
            environment.ensure_environment(rig.settings, build=True, run=lambda args, env: ran.append(args) or (0, ""))
    assert ran == []


def test_a_step_nobody_wants_any_more_is_ended_with_its_whole_tree(tmp_path, check) -> None:  # noqa: ANN001
    ended: list[BaseException] = []

    def run() -> None:
        try:
            environment.run_child(check.args(Path()), childproc.child_environment(),
                                  cancelled=lambda: bool(check.pids()))  # fmt: skip
        except environment.StepCancelled as exc:
            ended.append(exc)

    step = threading.Thread(target=run, daemon=True)
    step.start()
    check.wait()
    step.join(PROMPT_S)
    assert len(ended) == 1 and not any(_alive(pid) for pid in check.pids())


def test_a_download_s_end_also_ends_what_its_build_runs(tmp_path, check) -> None:  # noqa: ANN001
    """A build's steps run inside the download's own process tree, each in a job of its own."""
    code = ("import os, sys; from i_am_the_director_now.training import environment; "
            "environment.run_child(sys.argv[1:], dict(os.environ))")  # fmt: skip
    outer = ManagedChild([sys.executable, "-I", "-c", code, *check.args(Path())], env=childproc.child_environment(),
                         cwd=tmp_path)  # fmt: skip
    try:
        check.wait()
    finally:
        assert childproc.end_confirmed(outer)
    assert not any(_alive(pid) for pid in check.pids())


def test_a_step_s_output_is_bounded_and_its_end_is_kept(tmp_path) -> None:
    code = "for i in range(50_000): print('noise', i)\nprint('THE END')\nraise SystemExit(3)"
    result, output = environment.run_child([sys.executable, "-I", "-c", code], childproc.child_environment())
    assert result == 3 and output.splitlines()[-1] == "THE END" and len(output.splitlines()) <= 400


def test_a_build_step_has_no_time_limit(tmp_path, monkeypatch) -> None:  # noqa: ANN001
    """A slow download is fine: days go by on the clock while it runs."""
    days, go = iter(range(0, 10**12, 10**6)), tmp_path / "go"
    monkeypatch.setattr(environment, "_clock", lambda: float(next(days)))
    asked: list[int] = []

    def cancelled() -> bool:  # asked each time the running step is looked at
        asked.append(1)
        if len(asked) == 2:
            go.write_text("go")
        return False

    code = ("import os, sys, threading\nwhile not os.path.exists(sys.argv[1]): threading.Event().wait(0.05)\n"
            "print('installed')")  # fmt: skip
    assert environment.run_child([sys.executable, "-I", "-c", code, str(go)], childproc.child_environment(),
                                 cancelled=cancelled) == (0, "installed")  # fmt: skip
    assert len(asked) >= 2
