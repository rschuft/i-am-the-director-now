"""The GPU worker client answers while a worker stops (post-S13 W45, the architecture pass's F4, the client part).

``stop()`` waits up to 30 s for a clean shutdown, a crash report up to 10 s for the worker's exit, a fatal error up to
10 s; each used to hold the client's lifecycle lock while it waited, so ``serving()`` and ``status()`` (asked by every
``GET /api/state``) hung with it. Now the child is taken under the lock, waited for outside it, and reaped under it.
A fake child whose ``wait`` blocks until the test lets it exit; no process is started.
"""

from __future__ import annotations

import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from i_am_the_director_now.inference.client import GpuWorkerClient, WorkerConfig, WorkerCrashed, WorkerJobError
from i_am_the_director_now.inference.protocol import ErrorMessage

BUNDLE = "fake-ltx@000000000000"
PROMPT_S = 2.0  # a ceiling for an answer that must come at once (it blocked for the whole wait before)


class SlowChild:
    """A worker that takes its time to exit: ``wait`` blocks until ``exited`` is set."""

    def __init__(self) -> None:
        self.exited = threading.Event()
        self.written: list[bytes] = []
        self.wrote = threading.Event()
        self.terminated = 0
        self.pid = 4242
        self.output = SimpleNamespace(lines=lambda: ["last log line"])
        self.stdin = SimpleNamespace(write=self._write, flush=lambda: None)

    def _write(self, data: bytes) -> None:
        self.written.append(data)
        self.wrote.set()

    def poll(self) -> int | None:
        return 0 if self.exited.is_set() else None

    def wait(self, timeout: float | None = None) -> int:
        if not self.exited.wait(timeout):
            raise TimeoutError("still running")
        return 0

    def gone(self) -> bool:
        return self.exited.is_set()

    def terminate_tree(self, timeout: float = 10.0) -> int | None:
        self.terminated += 1
        self.exited.set()
        return 0


def _client(tmp_path: Path) -> tuple[GpuWorkerClient, SlowChild]:
    client = GpuWorkerClient(WorkerConfig(allow_roots=(tmp_path,), cwd=tmp_path, shutdown_timeout_s=30.0),
                             bundle_probe=lambda: BUNDLE)  # fmt: skip
    child = SlowChild()
    with client._lock:  # noqa: SLF001 - a ready worker, as start() leaves it
        client._child = child  # noqa: SLF001
        client._ready = SimpleNamespace(model_bundle_id=BUNDLE, worker_pid=4343, fake=True, device=None, load_ms=1.0,
                                        load_count=1, cuda_init_count=1)  # noqa: SLF001  # fmt: skip
        client._state = "ready"  # noqa: SLF001
    return client, child


def _answers(call) -> object:  # noqa: ANN001
    """``call()``'s result, which must come within PROMPT_S (asked from another thread while the client waits)."""
    out: list = []
    thread = threading.Thread(target=lambda: out.append(call()), daemon=True)
    thread.start()
    thread.join(PROMPT_S)
    assert out, f"{call} did not answer while the worker was stopping"
    return out[0]


def _started(target) -> threading.Thread:  # noqa: ANN001
    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    return thread


def test_serving_and_status_answer_while_a_clean_shutdown_is_awaited(tmp_path: Path) -> None:
    client, child = _client(tmp_path)
    assert client.serving() == BUNDLE
    stopping = _started(client.stop)
    assert child.wrote.wait(PROMPT_S)  # the shutdown request went out (under the lock); the wait is outside it
    assert _answers(client.serving) is None  # no worker serves from now on
    assert _answers(client.status).state == "stopping"
    assert child.written and child.terminated == 0  # asked to shut down cleanly, not killed
    child.exited.set()  # the worker exits by itself
    stopping.join(PROMPT_S)
    assert not stopping.is_alive() and client.status().state == "stopped" and client._child is None  # noqa: SLF001


def test_status_answers_while_a_crash_waits_for_the_workers_exit(tmp_path: Path) -> None:
    client, child = _client(tmp_path)
    errors: list[BaseException] = []

    def crash() -> None:
        try:
            client._crashed(SimpleNamespace(job_id="job_0001"), "worker exited")  # noqa: SLF001
        except BaseException as exc:  # noqa: BLE001 - recorded for the assertion
            errors.append(exc)

    crashing = _started(crash)
    assert _answers(client.status) is not None
    child.exited.set()
    crashing.join(PROMPT_S)
    assert isinstance(errors[0], WorkerCrashed) and client.status().state == "crashed"


def test_status_answers_while_a_fatal_error_waits_for_the_workers_exit(tmp_path: Path) -> None:
    client, child = _client(tmp_path)
    errors: list[BaseException] = []

    def fail() -> None:
        try:
            client._failed(ErrorMessage("job_0001", "CUDA_FATAL", "context lost", True))  # noqa: SLF001
        except BaseException as exc:  # noqa: BLE001 - recorded for the assertion
            errors.append(exc)

    failing = _started(fail)
    assert _answers(client.status) is not None
    child.exited.set()
    failing.join(PROMPT_S)
    assert isinstance(errors[0], WorkerJobError) and client.status().state == "crashed"


def test_stop_with_a_job_in_flight_terminates_at_once(tmp_path: Path) -> None:
    """F9: the worker reads its next request only after the job, so a shutdown request would wait the whole timeout."""
    client, child = _client(tmp_path)
    with client._lock:  # noqa: SLF001
        client._in_flight = "job_0001"  # noqa: SLF001 - a render's request was sent; its answer is awaited
    _answers(client.stop)
    assert child.terminated == 1 and child.written == [] and client.status().state == "stopped"


@pytest.mark.parametrize("ready", [True, False])
def test_stop_without_a_worker_or_twice_is_quiet(tmp_path: Path, ready: bool) -> None:
    client, child = _client(tmp_path)
    if not ready:
        with client._lock:  # noqa: SLF001 - still starting: no shutdown request, terminated at once
            client._ready = None  # noqa: SLF001
    child.exited.set() if ready else None
    _answers(client.stop)
    _answers(client.stop)
    assert client.status().state == "stopped"
