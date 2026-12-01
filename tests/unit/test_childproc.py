"""Child-process policy: windowless creation flags, environment filtering, bounded output."""

import io
import subprocess
import threading

from i_am_the_director_now import childproc
from i_am_the_director_now.childproc import (
    CHILD_CREATION_FLAGS,
    CREATE_NO_WINDOW,
    DETACHED_PROCESS,
    ManagedChild,
    OutputTail,
    child_environment,
    crash_excerpt,
    rotate_logs,
)


def test_creation_flags_are_windowless_and_never_detached() -> None:
    assert CHILD_CREATION_FLAGS & CREATE_NO_WINDOW == CREATE_NO_WINDOW == 0x08000000
    assert CHILD_CREATION_FLAGS & DETACHED_PROCESS == 0


def test_managed_child_spawns_with_no_window_and_job(tmp_path, monkeypatch) -> None:
    captured: dict = {}
    assigned: list[int] = []

    class FakePopen:
        def __init__(self, args, **kwargs) -> None:
            captured.update(kwargs, args=args)
            self.pid = 4321
            self.stdout = io.BytesIO(b"hello\n")

        def poll(self):
            return 0

        def wait(self, timeout=None):
            return 0

    class FakeJob:
        def assign(self, pid: int) -> None:
            assigned.append(pid)

        def terminate(self) -> None: ...

        def active(self) -> int:
            return 0

        def close(self) -> None: ...

    monkeypatch.setattr(subprocess, "Popen", FakePopen)
    monkeypatch.setattr(childproc, "_Job", FakeJob)
    child = ManagedChild(["server.exe", "--flag"], env={"A": "1"}, cwd=tmp_path)
    flags = captured["creationflags"]
    assert flags & CREATE_NO_WINDOW and not flags & DETACHED_PROCESS
    assert captured["stdin"] is subprocess.DEVNULL
    assert captured["stdout"] is subprocess.PIPE and captured["stderr"] is subprocess.STDOUT
    assert captured["env"] == {"A": "1"} and captured["args"] == ["server.exe", "--flag"]
    assert assigned == [4321]
    assert child.terminate_tree() == 0
    assert child.output.lines() == ["hello"]


def test_child_environment_drops_secrets_and_overrides() -> None:
    base = {"PATH": "x", "HF_TOKEN": "s", "hf_home": "h", "LLAMA_ARG_THREADS": "99", "SYSTEMROOT": "C:\\Windows"}
    env = child_environment(base, drop_prefixes=("HF_", "LLAMA_"), drop_names=("PATH",), extra={"K": "v"})
    assert env == {"SYSTEMROOT": "C:\\Windows", "K": "v"}


def test_output_tail_is_bounded(tmp_path) -> None:
    log = tmp_path / "logs" / "child.log"
    tail = OutputTail(max_lines=3, log_file=log, log_cap_bytes=20, log_backups=2)
    tail.consume(io.BytesIO(b"".join(f"line {i}\r\n".encode() for i in range(10)) + b"\xff bad utf8\n"))
    assert tail.lines() == ["line 8", "line 9", "\ufffd bad utf8"]
    files = sorted(p.name for p in log.parent.iterdir())
    assert files == ["child.log", "child.log.1", "child.log.2"]  # rotated by size, the oldest dropped
    assert all(p.stat().st_size <= 20 for p in log.parent.iterdir())
    assert log.read_text(encoding="utf-8").endswith("\ufffd bad utf8\n")  # the newest lines are kept, not the oldest


def test_child_generations_append_and_app_runs_rotate_the_log(tmp_path) -> None:
    log = tmp_path / "logs" / "worker.log"
    OutputTail(log_file=log, header="--- generation 1 ---").consume(io.BytesIO(b"Traceback (most recent call last):\nboom\n"))
    OutputTail(log_file=log, header="--- generation 2 ---").consume(io.BytesIO(b"ready\n"))
    text = log.read_text(encoding="utf-8")
    assert text == "--- generation 1 ---\nTraceback (most recent call last):\nboom\n--- generation 2 ---\nready\n"
    rotate_logs([log, tmp_path / "logs" / "absent.log"])  # the next app start
    assert not log.exists() and (tmp_path / "logs" / "worker.log.1").read_text(encoding="utf-8") == text
    OutputTail(log_file=log).consume(io.BytesIO(b"run 2\n"))
    rotate_logs([log], backups=1)
    rotate_logs([log], backups=1)  # an empty or absent current log is not rotated over the kept one
    assert (tmp_path / "logs" / "worker.log.1").read_text(encoding="utf-8") == "run 2\n"


def test_crash_excerpt_starts_at_the_crash_report() -> None:
    noise = [f"INFO line {i}" for i in range(100)]
    traceback = ["Traceback (most recent call last):", '  File "x.py", line 1, in <module>', "ValueError: bad"]
    assert crash_excerpt([*noise, *traceback]) == "\n".join(traceback)
    native = ["Windows fatal exception: access violation", "", "Thread 0x01 (most recent call first):",
              '  File "a.py", line 2 in f', "Current thread 0x02 (most recent call first):", '  File "b.py", line 3 in g']
    assert crash_excerpt([*noise, *native]).splitlines()[0] == "Windows fatal exception: access violation"
    plain = crash_excerpt(noise, max_lines=10)
    assert plain.splitlines() == noise[-5:]  # no report: the tail
    long = crash_excerpt([*noise, "Traceback (most recent call last):", *noise], max_lines=20)
    assert len(long.splitlines()) == 20 and long.startswith("Traceback") and "..." in long.splitlines()


def test_job_is_inert_off_windows(monkeypatch) -> None:
    monkeypatch.setattr(childproc.sys, "platform", "linux")
    job = childproc._Job()
    job.assign(1)
    job.terminate()
    job.close()


def test_exit_codes_are_described_with_their_ntstatus() -> None:
    assert childproc.describe_exit_code(None) == "unknown"
    assert childproc.describe_exit_code(17) == "17 (0x00000011)"
    assert childproc.describe_exit_code(3221225477) == "3221225477 (0xC0000005 STATUS_ACCESS_VIOLATION)"
    assert childproc.describe_exit_code(-1073741819) == "-1073741819 (0xC0000005 STATUS_ACCESS_VIOLATION)"
    assert "fail-fast" in childproc.describe_exit_code(0xC0000409)


def test_terminate_tree_never_closes_a_pipe_under_a_blocked_reader(tmp_path, monkeypatch) -> None:
    """A process that escaped the job may keep the drained pipe open: terminate_tree must not hang."""
    release = threading.Event()
    closed: list[str] = []

    class BlockingPipe:
        def __init__(self, name: str) -> None:
            self.name = name

        def readline(self) -> bytes:  # the reader blocks until the (escaped) writer goes away
            release.wait(10)
            return b""

        def __iter__(self):
            return iter(self.readline, b"")

        def read(self, *a) -> bytes:
            return self.readline()

        def close(self) -> None:
            closed.append(self.name)

    class FakePopen:
        def __init__(self, args, **kwargs) -> None:
            self.pid = 4321
            self.stdin, self.stdout, self.stderr = None, BlockingPipe("stdout"), None

        def poll(self):
            return 0

        def wait(self, timeout=None):
            return 0

    class FakeJob:
        def assign(self, pid: int) -> None: ...

        def terminate(self) -> None: ...

        def active(self) -> int:
            return 0

        def close(self) -> None: ...

    monkeypatch.setattr(subprocess, "Popen", FakePopen)
    monkeypatch.setattr(childproc, "_Job", FakeJob)
    child = ManagedChild(["server.exe"], env={}, cwd=tmp_path)
    assert child.terminate_tree(timeout=0.05) == 0
    assert closed == []  # left to the daemon reader
    release.set()
