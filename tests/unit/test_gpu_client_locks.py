"""The GPU worker client answers while a worker stops (post-S13 W45, the architecture pass's F4, the client part).

``stop()`` waits up to 30 s for a clean shutdown, a crash report up to 10 s for the worker's exit, a fatal error up to
10 s; each used to hold the client's lifecycle lock while it waited, so ``serving()`` and ``status()`` (asked by every
``GET /api/state``) hung with it. Now the child is taken under the lock and waited for outside it. So is the end of its
tree, however the worker failed (W65): a tree can take 30 s to end, and a scene start's ``cancel`` takes the lifecycle
lock under the runtime lock. A fake child whose ``wait`` or ``terminate_tree`` blocks until the test lets it go on; no
process is started.
"""

from __future__ import annotations

import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from i_am_the_director_now.childproc import ProcessStuckError
from i_am_the_director_now.inference.client import (
    GpuWorkerClient,
    WorkerConfig,
    WorkerCrashed,
    WorkerJobError,
    WorkerTimeout,
    WorkerUnavailable,
)
from i_am_the_director_now.inference.protocol import ErrorMessage, LengthRequest, RenderRequest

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
            client._crashed(SimpleNamespace(job_id="job_0001"), "worker exited", child)  # noqa: SLF001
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
            client._failed(ErrorMessage("job_0001", "CUDA_FATAL", "context lost", True), child)  # noqa: SLF001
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


# --- a worker that failed and is slow to end (W65) ------------------------------------------------------------------

TIMEOUT = 10.0
JOB = "e0001-r000001-action"


class SlowEnd(SlowChild):
    """A failed worker whose tree takes until ``go`` to end; ``stays``: that attempt does not end it either."""

    def __init__(self, stays: bool) -> None:
        super().__init__()
        self.stays, self.dead = stays, False
        self.ending, self.go = threading.Event(), threading.Event()
        self.at_once = self.most_at_once = 0
        self.guard = threading.Lock()

    def wait(self, timeout: float | None = None) -> int:
        raise TimeoutError("still running")  # (the wait for its own exit is not the point here)

    def gone(self) -> bool:
        return self.dead

    def terminate_tree(self, timeout: float = 10.0) -> int | None:
        with self.guard:
            self.terminated += 1
            self.at_once += 1
            self.most_at_once = max(self.most_at_once, self.at_once)
        self.ending.set()
        assert self.go.wait(TIMEOUT)
        with self.guard:
            self.at_once -= 1
            if not self.stays:
                self.dead = True
                self.exited.set()
        return 0


def _request() -> RenderRequest:
    return RenderRequest.seeded_opening(
        image_path="C:\\in\\photo.png", job_id=JOB, revision=1, model_bundle_id=BUNDLE, prompt="she smiles", seed=1,
        output_dir="C:\\out", width=768, height=448, fps=24, output_frames=48)  # fmt: skip


def _fails(how: str, client: GpuWorkerClient, child: SlowEnd):  # noqa: ANN202
    """``(what fails, its error, its words, the state it leaves)``. A render's request is sent as usual."""
    ready = client._ready  # noqa: SLF001
    client._worker_for = lambda bundle, job: (child, ready, None)  # noqa: SLF001
    render = lambda: client.render(_request(), timeout_s=0.0)  # noqa: E731
    if how == "crash":
        from i_am_the_director_now.inference.client import _EOF

        client._next = lambda reader, deadline: _EOF  # noqa: SLF001
        return render, WorkerCrashed, rf"^GPU worker failed during {JOB} \(worker exited, exit ", "crashed"
    if how == "timeout":
        client._next = lambda reader, deadline: None  # noqa: SLF001
        return render, WorkerTimeout, f"^job {JOB} exceeded 0s; worker terminated$", "crashed"
    if how == "length timeout":
        client._next = lambda reader, deadline: None  # noqa: SLF001
        return (lambda: client.predict_length(LengthRequest(JOB, BUNDLE, "she smiles", 24), timeout_s=0.0),
                WorkerTimeout, f"^length {JOB} exceeded 0s; worker terminated$", "crashed")  # fmt: skip
    if how == "fatal error":
        client._next = lambda reader, deadline: ErrorMessage(JOB, "CUDA_FATAL", "context lost", True)  # noqa: SLF001
        return render, WorkerJobError, "^CUDA_FATAL: context lost$", "crashed"
    client._child = client._ready = None  # noqa: SLF001 - a start that fails
    child.stdout = SimpleNamespace(readline=lambda n: b"")
    client._spawn = lambda *a, **k: child  # noqa: SLF001

    def never_ready(*args):  # noqa: ANN002, ANN202
        raise WorkerUnavailable("GPU worker not ready within 60s")

    client._wait_ready = never_ready  # noqa: SLF001
    return client.start, WorkerUnavailable, "^GPU worker not ready within 60s$", "failed"


FAILURES = pytest.mark.parametrize("how", ["crash", "timeout", "length timeout", "fatal error", "failed start"])


def _failing(tmp_path: Path, how: str, stays: bool):  # noqa: ANN202
    """A client whose worker failed (``how``) and whose tree is being ended now."""
    client, _ = _client(tmp_path)
    child = SlowEnd(stays)
    client._child = child  # noqa: SLF001
    act, error, words, state = _fails(how, client, child)
    errors: list[BaseException] = []

    def run() -> None:
        try:
            act()
        except BaseException as exc:  # noqa: BLE001 - recorded for the assertion
            errors.append(exc)

    thread = _started(run)
    assert child.ending.wait(TIMEOUT), errors
    return client, child, thread, errors, (error, words, state)


def _joined(thread: threading.Thread) -> None:
    thread.join(TIMEOUT)
    assert not thread.is_alive()


@FAILURES
@pytest.mark.parametrize("stays", [False, True])
def test_cancel_and_status_answer_while_a_failed_worker_is_slow_to_end(tmp_path: Path, how: str, stays: bool) -> None:
    client, child, thread, errors, (error, words, state) = _failing(tmp_path, how, stays)
    sent = list(child.written)
    try:
        assert _answers(lambda: client.cancel(JOB)) is False  # as a scene start asks, under the runtime lock
        status = _answers(client.status)
        assert (status.state, status.ready) == (state, False)
        assert _answers(client.serving) is None and _answers(client.retention) is None
        assert _answers(client.process_left) is True
        assert child.written == sent  # the failed worker is sent nothing more
        assert errors == []  # the failure is reported once its worker was ended (or could not be)
    finally:
        child.go.set()
    _joined(thread)
    assert isinstance(errors[0], error) and len(errors) == 1
    with pytest.raises(error, match=words):
        raise errors[0]
    assert client.status().state == state and client.process_left() is stays and client.serving() is None


@FAILURES
@pytest.mark.parametrize("stays", [False, True])
def test_no_start_comes_between_and_one_attempt_to_end_it_runs_at_a_time(tmp_path: Path, how: str, stays: bool) -> None:
    """A start and the app's close come while it is being ended: they wait their (bounded) turn, then try themselves, and
    a worker starts only when this one has gone."""
    client, child, thread, errors, (error, _, _) = _failing(tmp_path, how, stays)
    spawned: list[bool] = []

    class Second(Exception):
        pass

    def spawn(*args, **kw):  # noqa: ANN002, ANN003, ANN202
        spawned.append(child.gone())  # whether the failed one had gone by then
        raise Second

    client._spawn = spawn  # noqa: SLF001
    others: list[BaseException] = []

    def attempt(call) -> None:  # noqa: ANN001
        try:
            call()
        except (ProcessStuckError, Second) as exc:
            others.append(exc)

    threads = [_started(lambda c=call: attempt(c)) for call in (client.stop, client.start)]
    for other in threads:
        other.join(0.2)  # (a chance to go wrong; nothing is waited for)
    assert all(other.is_alive() for other in threads) and spawned == [] and child.terminated == 1
    child.go.set()
    for each in (thread, *threads):
        _joined(each)
    assert isinstance(errors[0], error) and child.most_at_once == 1
    if stays:
        assert spawned == [] and [type(o) for o in others] == [ProcessStuckError, ProcessStuckError]
        assert child.terminated == 3 and client.process_left()  # one attempt each
    else:
        assert spawned == [True] and [type(o) for o in others] == [Second] and child.terminated == 1


def test_a_worker_started_after_a_crash_keeps_its_own_state(tmp_path: Path) -> None:
    """The crash's message gets its exit code once the tree has ended: by then another worker may be starting."""
    client, child = _client(tmp_path)
    child.exited.set()
    real = client._end  # noqa: SLF001

    def end(which):  # noqa: ANN001, ANN202
        gone = real(which)
        with client._lock:  # noqa: SLF001 - a start on another thread
            client._child = SlowChild()  # noqa: SLF001
            client._state, client._message = "starting", "starting GPU worker generation 2"  # noqa: SLF001
        return gone

    client._end = end  # noqa: SLF001
    with pytest.raises(WorkerCrashed, match=rf"^GPU worker failed during {JOB} \(worker exited, exit 0"):
        client._crashed(SimpleNamespace(job_id=JOB), "worker exited", child)  # noqa: SLF001
    status = client.status()
    assert (status.state, status.message) == ("starting", "starting GPU worker generation 2")
    assert status.last_exit_code == 0 and (status.last_error or "").startswith(f"GPU worker failed during {JOB}")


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


@pytest.mark.parametrize("how", ["exited", "fatal error", "protocol violation"])
def test_a_failed_job_is_its_own_workers_never_the_worker_the_client_has_now(tmp_path: Path, how: str) -> None:
    """A job's failure ends the worker the job was sent to. When the client holds another worker by the time the answer
    is read (the job's one was stopped and another started meanwhile), that one keeps serving, keeps its state and is
    not ended."""
    from i_am_the_director_now.inference.client import _EOF
    from i_am_the_director_now.inference.protocol import ProtocolError

    client, sent_to = _client(tmp_path)
    client._reader = SimpleNamespace()  # noqa: SLF001 - its answers come from ``next_message``
    now = SlowChild()
    answer = {"exited": _EOF, "fatal error": ErrorMessage(JOB, "CUDA_FATAL", "context lost", True),
              "protocol violation": ProtocolError("made-up line")}[how]  # fmt: skip

    def next_message(reader, deadline):  # noqa: ANN001, ANN202 - read after another worker took the job's one's place
        sent_to.exited.set()  # (a stop ended it and forgot it)
        with client._lock:  # noqa: SLF001 - a start made another worker the client's
            client._child = now  # noqa: SLF001
            client._ready = SimpleNamespace(model_bundle_id=BUNDLE, worker_pid=5353, fake=True, device=None,
                                            load_ms=1.0, load_count=1, cuda_init_count=1)  # noqa: SLF001  # fmt: skip
            client._state, client._message = "ready", "GPU worker ready"  # noqa: SLF001
        return answer

    client._next = next_message  # noqa: SLF001
    with pytest.raises((WorkerCrashed, WorkerJobError)):
        client.render(_request(), timeout_s=TIMEOUT)
    assert sent_to.written  # the job went to the worker it failed on
    assert now.terminated == 0 and now.written == []  # the client's worker now: not ended, sent nothing
    assert client._child is now and client.serving() == BUNDLE  # noqa: SLF001
    assert client.status().state == "ready"
