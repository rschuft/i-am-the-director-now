"""No model loads while another model's process may still be there (ADR 0031).

A model's process is the venv's launcher and the interpreter that holds the card; either can fail to go. "Ready" and
"the process is there" are two questions: a client forgets a process only once its exit is confirmed, a process that
may still be there is never used again, and whatever would load a model tries once more to end it, then refuses.
Everything here is a fake: no process is started, and none is ever left running."""

from __future__ import annotations

import io
import subprocess
import sys
import threading
from types import SimpleNamespace

import pytest

from i_am_the_director_now import childproc
from i_am_the_director_now.application.runtime_ports import RendererCannot, StillsCannot
from i_am_the_director_now.childproc import ProcessStuckError
from i_am_the_director_now.imagegen import jobs as jobs_mod
from i_am_the_director_now.imagegen import start_jobs, still
from i_am_the_director_now.inference.client import (
    GpuWorkerClient,
    WorkerConfig,
    WorkerCrashed,
    WorkerError,
    WorkerJobError,
    WorkerTimeout,
    WorkerUnavailable,
)
from i_am_the_director_now.inference.protocol import ErrorMessage, LengthRequest

from . import imagegen_fakes as fakes
from .test_end_hold import KleinRig
from .test_memory_budget import Host, _owner
from .test_start_images import SIZE, _runner, _wait, paints

BUNDLE = "fake-ltx@000000000000"
KILL_FAILS, LAUNCHER_ONLY = "the kill times out", "only the launcher exits"
STUCK = pytest.mark.parametrize("how", [KILL_FAILS, LAUNCHER_ONLY])


class StuckChild:
    """A process (launcher and interpreter) that cannot be ended until ``dead`` is set. ``how``: what ending it looks
    like meanwhile: the kill times out, or the launcher exits and only the interpreter stays."""

    def __init__(self, how: str) -> None:
        self.how, self.dead, self.launcher_gone = how, threading.Event(), False
        self.pid, self.kills, self.written = 4242, 0, []
        self.output = SimpleNamespace(lines=lambda: ["last log line"])
        self.stdin = SimpleNamespace(write=self.written.append, flush=lambda: None)
        self.stdout = io.BytesIO()

    def poll(self) -> int | None:
        return 0 if self.launcher_gone or self.dead.is_set() else None

    def wait(self, timeout: float | None = None) -> int:
        if self.poll() is None:
            raise subprocess.TimeoutExpired("the process", timeout or 0.0)
        return 0

    def drain(self, timeout: float) -> bool:
        return True

    def gone(self) -> bool:
        return self.dead.is_set()

    def terminate_tree(self, timeout: float = 10.0) -> int | None:
        self.kills += 1
        if not self.dead.is_set():
            if self.how == KILL_FAILS:
                raise subprocess.TimeoutExpired("the process", timeout)
            self.launcher_gone = True
        return 0


def _client(tmp_path, child, spawned: list | None = None, spawn=None) -> GpuWorkerClient:  # noqa: ANN001
    """A real client with ``child`` as its ready worker, as ``start()`` leaves it (None: no worker yet)."""

    class Spawned(Exception):
        pass

    def none(*args, **kw):  # noqa: ANN002, ANN003, ANN202
        if spawned is not None:
            spawned.append(args)
        raise Spawned("a second worker was started")

    client = GpuWorkerClient(WorkerConfig(allow_roots=(tmp_path,), cwd=tmp_path, shutdown_timeout_s=0.01),
                             bundle_probe=lambda: BUNDLE, spawn=spawn or none)  # fmt: skip
    if child is None:
        return client
    with client._lock:  # noqa: SLF001
        client._child = child  # noqa: SLF001
        client._ready = SimpleNamespace(model_bundle_id=BUNDLE, worker_pid=4343, fake=True, device=None, load_ms=1.0,
                                        load_count=1, cuda_init_count=1)  # noqa: SLF001  # fmt: skip
        client._state = "ready"  # noqa: SLF001
    return client


def _take_over(owner):  # noqa: ANN001, ANN202
    """An exclusive job's take-over: the GPU taken, granted by the lane, handed over and given back."""
    owner.open()
    hold = owner.take("a job")
    try:
        return owner.hand_over(hold, 10.0)
    finally:
        owner.give_back(hold)
        owner.lane.stop()
        owner.lane.thread.join(10.0)
        owner.lane = None


def _stopped(client: GpuWorkerClient) -> None:
    """A stop that could not end the worker (what it raises is not the point here)."""
    try:
        client.stop()
    except Exception:  # noqa: BLE001, S110
        pass
    assert client.serving() is None  # never ready again


def _site(tmp_path, client):  # noqa: ANN001, ANN202
    """The real GPU owner over the real worker client and the real image-model client on a 24 GiB card."""
    klein = KleinRig(tmp_path / "klein")
    klein.card = 24.0
    host = Host(None, loaded=False)
    host.renderer, host.stills, host.start_images = client, klein.maker, None
    return host, klein, _owner(host)


# --- the gaps (written before the fix) -----------------------------------------------------------------------------


@STUCK
def test_a_worker_that_cannot_be_ended_keeps_klein_out_of_the_next_edit_too(tmp_path, how) -> None:
    (tmp_path / "klein").mkdir()
    client = _client(tmp_path, StuckChild(how))
    _, _, owner = _site(tmp_path, client)
    loads: list[bool] = []
    for _ in range(2):  # the first edit's stop fails; the second finds that no worker serves
        with pytest.raises(Exception, match="the video model could not be unloaded, so the image model was not loaded"):
            owner.make_picture(lambda alone: loads.append(alone), "the test")
    assert loads == []


@STUCK
@pytest.mark.parametrize("mode", [start_jobs.GENERATE, start_jobs.FIT])
def test_a_worker_that_cannot_be_ended_keeps_klein_out_of_generate_and_fit(tmp_path, how, mode) -> None:
    (tmp_path / "klein").mkdir()
    client = _client(tmp_path, StuckChild(how))
    _, _, owner = _site(tmp_path, client)
    _stopped(client)
    seen: list = []

    class Runtime(fakes.Host):
        def stop_renderer(self, hold):  # noqa: ANN001, ANN202
            super().stop_renderer(hold)
            return _take_over(owner)

    runner, host = _runner(tmp_path / "start", host=Runtime(), seen=seen)
    if mode == start_jobs.FIT:
        from .test_start_images import _photo

        runner.start(mode, size=SIZE, fit_mode=start_jobs.OUTPAINT, image=_photo(tmp_path / "tall.png"))
    else:
        runner.start(mode, size=SIZE, text="A lighthouse on a cliff at dusk.")
    _wait(runner)
    last = runner.view()["last"]
    assert seen == [] and last["state"] == "failed", last
    assert "the video model could not be unloaded" in last["message"] and "Error" not in last["message"]
    assert host.calls[-1] == "resume"


@STUCK
def test_a_worker_that_cannot_be_ended_is_never_joined_by_a_second_one(tmp_path, how) -> None:
    spawned: list = []
    child = StuckChild(how)
    client = _client(tmp_path, child, spawned)
    _stopped(client)
    for start in (client.start, lambda: client.switch_to(BUNDLE)):
        client._variants = {BUNDLE: ()}  # noqa: SLF001
        with pytest.raises(Exception):  # noqa: B017 - the plain refusal is checked below, once it exists
            start()
    assert spawned == [] and not client.status().ready


@STUCK
def test_a_klein_of_generate_that_cannot_be_ended_keeps_every_worker_out(tmp_path, how) -> None:
    (tmp_path / "klein").mkdir()
    made: list[StuckChild] = []
    reached = threading.Event()

    def spawn(args, *, env, cwd, log_file):  # noqa: ANN001, ANN202
        made.append(StuckChild(how))
        reached.set()
        return made[-1]

    runner, host = _runner(tmp_path / "start")
    runner._spawn = spawn  # noqa: SLF001
    runner.start(start_jobs.GENERATE, size=SIZE, text="A lighthouse on a cliff at dusk.")
    assert reached.wait(10)
    runner.cancel()
    _wait(runner)
    assert runner.view()["last"]["state"] == "cancelled" and host.calls[-1] == "resume"
    site, _, owner = _site(tmp_path, _client(tmp_path, None))
    site.start_images = runner
    for what in ("this render", "a keyframe preview", "the worker's restart"):
        with pytest.raises(Exception, match="the image model could not be unloaded, so the video model was not started"):
            owner.make_room("b@1", 768, 448, what)
    assert len(made) == 1


# --- the worker client ---------------------------------------------------------------------------------------------


@STUCK
def test_a_worker_that_exits_late_lets_the_app_go_on_without_a_restart(tmp_path, how) -> None:
    """Every attempt is one bounded try; once the exit is confirmed, the worker starts again as usual."""
    spawned: list = []
    child = StuckChild(how)
    client = _client(tmp_path, child, spawned)
    with pytest.raises(ProcessStuckError, match="^the video model could not be unloaded; restart the app$"):
        client.stop()
    assert (client.status().state, client.status().ready, client.process_left()) == ("failed", False, True)
    with pytest.raises(ProcessStuckError, match="so it was not started again; restart the app$"):
        client.start()
    assert spawned == [] and child.kills == 2  # one try each
    child.dead.set()
    assert client.process_left() is False
    with pytest.raises(Exception, match="a second worker was started"):  # the fake spawn's: it gets that far
        client.start()
    assert len(spawned) == 1 and client._child is None  # noqa: SLF001


@STUCK
def test_a_late_exit_lets_the_next_stop_succeed(tmp_path, how) -> None:
    child = StuckChild(how)
    client = _client(tmp_path, child)
    _stopped(client)
    child.dead.set()
    client.stop()
    assert client.status().state == "stopped" and not client.process_left()
    client.stop()  # nothing left: nothing to do
    assert child.kills == 2


def test_a_dying_worker_never_becomes_ready_and_is_never_sent_a_request(tmp_path) -> None:
    """A worker that answers "ready" while a stop ends it: its tree is ended outside the lifecycle lock, so it must be
    marked before. A request that had already chosen it is not sent either."""
    client = _client(tmp_path, None)
    child = StuckChild(KILL_FAILS)
    ready = SimpleNamespace(model_bundle_id=BUNDLE, fake=True, worker_pid=1, device=None)
    client._spawn = lambda *a, **k: child  # noqa: SLF001

    def answered(*args) -> object:  # noqa: ANN002
        _stopped(client)  # the stop comes while the worker says that it is ready
        return ready

    client._wait_ready = answered  # noqa: SLF001
    with pytest.raises(WorkerUnavailable, match="stopped during startup"):
        client.start()
    assert client.serving() is None and not client.status().ready and client.process_left()
    for call in (lambda: client.render(_request("render"), timeout_s=1.0),
                 lambda: client.predict_length(_request("length"), timeout_s=1.0)):  # fmt: skip
        client._worker_for = lambda bundle, job: (child, ready, None)  # noqa: SLF001 - chosen before the stop
        with pytest.raises(WorkerUnavailable, match="stopped before the job was sent"):
            call()
    assert child.written == []


def _request(kind: str) -> SimpleNamespace:
    return SimpleNamespace(job_id=f"{kind}_1", model_bundle_id=BUNDLE)


@STUCK
def test_a_failed_job_is_reported_as_it_failed_when_its_worker_cannot_be_ended(tmp_path, how) -> None:
    """A crash, a protocol break and a fatal error: the cleanup never replaces them, and the process is kept."""
    for fails, error, words in (
            (lambda c: c._crashed(_request("job"), "protocol violation", c._child, kill=True), WorkerCrashed,
             "protocol violation"),
            (lambda c: c._failed(ErrorMessage("job_1", "CUDA_FATAL", "context lost", True), c._child), WorkerJobError,
             "context lost")):  # fmt: skip
        client = _client(tmp_path, StuckChild(how))
        with pytest.raises(error, match=words):
            fails(client)
        assert client.status().state == "crashed" and client.process_left() and client.serving() is None


@STUCK
def test_a_timed_out_render_and_a_failed_start_keep_their_error_and_their_process(tmp_path, how) -> None:
    client = _client(tmp_path, StuckChild(how))
    client._next = lambda reader, deadline: None  # noqa: SLF001 - no answer in time
    client._worker_for = lambda bundle, job: (client._child, client._ready, None)  # noqa: SLF001
    with pytest.raises(WorkerTimeout, match="worker terminated"):
        client.render(LengthRequest("job_1", BUNDLE, "she smiles", 24), timeout_s=0.0)
    assert client.process_left() and client.status().state == "crashed"
    client = _client(tmp_path, None)
    child = StuckChild(how)
    client._spawn = lambda *a, **k: child  # noqa: SLF001
    client._wait_ready = _raises(WorkerUnavailable("GPU worker exited during startup"))  # noqa: SLF001
    with pytest.raises(WorkerUnavailable, match="exited during startup"):
        client.start()
    assert client.process_left() and client.status().message == "GPU worker exited during startup"


def _raises(exc: Exception):  # noqa: ANN202
    def call(*args, **kw):  # noqa: ANN002, ANN003, ANN202
        raise exc

    return call


def test_status_answers_while_a_stuck_worker_is_being_ended(tmp_path) -> None:
    """Its end is outside the lifecycle lock, at a stop and at a start's retry alike."""
    child = StuckChild(KILL_FAILS)
    client = _client(tmp_path, child, [])
    ending, go = threading.Event(), threading.Event()
    real = child.terminate_tree

    def slow(timeout: float = 10.0) -> int | None:
        ending.set()
        assert go.wait(10)
        return real(timeout)

    child.terminate_tree = slow
    for act in (client.stop, client.start):
        ending.clear()
        go.clear()
        errors: list = []

        def run(act=act, errors=errors) -> None:  # noqa: ANN001
            try:
                act()
            except ProcessStuckError as exc:
                errors.append(exc)

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        assert ending.wait(10)
        answers: list = []
        asker = threading.Thread(target=lambda: answers.append(client.status().ready), daemon=True)  # noqa: B023
        asker.start()
        asker.join(2.0)
        assert answers == [False]
        go.set()
        thread.join(10)
        assert len(errors) == 1


@STUCK
def test_a_failed_release_says_what_became_of_the_worker(tmp_path, how) -> None:
    child = StuckChild(how)
    client = _client(tmp_path, child)
    client._reader = object()  # noqa: SLF001
    client._next = lambda reader, deadline: None  # noqa: SLF001 - no answer
    with pytest.raises(WorkerError, match="could not release its optional parts .*; it could not be stopped either"):
        client.use_retention("lean")
    assert client.process_left()


# --- the GPU owner: every way to a model ---------------------------------------------------------------------------


class LeftWorker(RendererCannot):
    """A renderer whose worker process is left; ``serving`` says whether one is ready. A stop ends it once ``dead``."""

    def __init__(self, serving: str | None = None, release_fails: bool = False) -> None:
        self.bundle, self.left, self.dead, self.stops, self.started = serving, True, False, 0, 0
        self.release_fails = release_fails

    def render(self, request, *, timeout_s: float, on_progress=None):  # noqa: ANN001, ANN201
        pytest.fail("nothing renders here")

    def serving(self) -> str | None:
        return self.bundle

    def process_left(self) -> bool:
        return self.left

    def retention(self) -> str | None:
        return "full" if self.bundle else None

    def use_retention(self, retention: str) -> dict | None:
        raise RuntimeError("no answer to the release")

    def start(self) -> None:
        self.started += 1

    def switch_to(self, bundle_id: str) -> None:
        self.started += 1

    def stop(self) -> None:
        self.stops += 1
        self.bundle = None
        if not self.dead:
            raise ProcessStuckError("the video model could not be unloaded; restart the app")
        self.left = False


class LeftKlein(StillsCannot):
    """A klein that cannot be used (``resident`` False) whose process is left until ``dead``."""

    def __init__(self, resident: bool = False, total: float = 31.84) -> None:
        self.loaded, self.total, self.left, self.dead, self.releases = resident, total, True, False, 0

    def model(self):  # noqa: ANN201
        return object(), ""

    def make(self, job, *, keep_resident, exclusive=False):  # noqa: ANN001, ANN201
        pytest.fail("no picture is made here")

    def preload(self, width, height, work_dir):  # noqa: ANN001, ANN201
        pytest.fail("klein was loaded")

    def resident(self) -> bool:
        return self.loaded

    def process_left(self) -> bool:
        return self.left

    def small_card(self) -> bool:
        return still.small_card(self.total)

    def shortfall(self, free_gib, avail_gib):  # noqa: ANN001, ANN201
        return None

    def release(self, reason: str) -> None:
        self.releases += 1
        self.loaded = False
        if self.dead:
            self.left = False


class LeftImageJob:
    """A starting image's runner with a klein process of an ended job left until ``dead``."""

    running = False

    def __init__(self) -> None:
        self.dead, self.tries = False, 0

    def end_process(self) -> bool:
        self.tries += 1
        return self.dead


def _left(renderer=None, klein=None, runner=None):  # noqa: ANN001, ANN202
    host = Host(None, loaded=True)
    host.renderer, host.stills, host.start_images = renderer or RendererCannot(), klein, runner
    host.device_free_gib = lambda: 30.0
    return host, _owner(host)


def test_the_owner_tries_once_more_then_refuses_then_goes_on_after_a_late_exit() -> None:
    renderer = LeftWorker()
    _, owner = _left(renderer)
    loads: list[bool] = []
    make = lambda alone: loads.append(alone) or "picture"  # noqa: E731
    for n in (1, 2):
        with pytest.raises(ProcessStuckError, match="so the image model was not loaded"):
            owner.make_picture(make, "the test")
        assert renderer.stops == n and loads == []  # one try per picture
    renderer.dead = True
    assert owner.make_picture(make, "the test") == ("picture", None)
    assert loads == [True] and renderer.stops == 3
    assert owner.make_picture(make, "the test") == ("picture", None) and renderer.stops == 3  # gone: not asked again


def test_a_worker_ready_again_after_a_crash_is_not_taken_for_a_leftover() -> None:
    renderer = LeftWorker("ltx@1")  # a ready worker is a process too
    host, owner = _left(renderer, LeftKlein())
    host.stills.left = False
    assert owner.make_picture(lambda alone: alone, "the test") == (False, None) and renderer.stops == 0


def test_a_failed_release_that_leaves_the_worker_there_keeps_klein_out() -> None:
    """W57's release fails and the stop after it cannot end the worker either: no picture, and the plain refusal."""
    renderer = LeftWorker("ltx@1")
    _, owner = _left(renderer, LeftKlein())
    tries: list[bool] = []

    def make(alone: bool) -> str:
        tries.append(alone)
        raise still.StillUnavailable(still.MEMORY, "RAM", host_short_gib=3.0)

    with pytest.raises(ProcessStuckError, match="so the image model was not loaded"):
        owner.make_picture(make, "the test")
    assert tries == [False] and renderer.stops == 1  # only the try beside the then ready worker


@pytest.mark.parametrize("total", [24.0, 31.84])
@pytest.mark.parametrize("resident", [False, True])
def test_a_klein_that_cannot_be_ended_keeps_video_work_out_on_any_card(total, resident) -> None:
    klein = LeftKlein(resident, total)
    host, owner = _left(LeftWorker("b@1"), klein)
    host.device_free_gib = lambda: 1.0  # no room for a resident one on a larger card either
    for n in (1, 2):
        with pytest.raises(ProcessStuckError, match="so the video model was not started"):
            owner.make_room("b@1", 768, 448, "this render")
        assert klein.releases == n
    klein.dead = True
    owner.make_room("b@1", 768, 448, "this render")
    assert not klein.left


def test_a_resident_klein_with_room_is_kept_beside_the_video_work_as_before() -> None:
    klein = LeftKlein(resident=True)
    _, owner = _left(LeftWorker("b@1"), klein)
    assert owner.make_room("b@1", 768, 448, "this render")["klein"] == "kept" and klein.releases == 0


def test_a_klein_process_of_a_starting_image_keeps_every_load_out_until_it_is_gone() -> None:
    runner, renderer = LeftImageJob(), LeftWorker("b@1")
    klein = LeftKlein()
    klein.left = False
    _, owner = _left(renderer, klein, runner)
    owner._prepare_still(768, 448, "an edit was opened")  # noqa: SLF001 - its preload is never made
    assert "so it was not loaded again" in owner.prepared[-1]["error"]
    for act, words in ((lambda: owner.make_room("b@1", 768, 448, "this render"), "the video model was not started"),
                       (lambda: owner.clear_stills("the video model is switching"), "the video model was not started"),
                       (lambda: owner.make_picture(lambda alone: pytest.fail("loaded"), "x"), "not loaded again"),
                       (lambda: _take_over(owner), "so this did not start")):  # fmt: skip
        with pytest.raises(ProcessStuckError, match=words):
            act()
    assert renderer.stops == 0  # nothing else was touched
    runner.dead = True
    assert owner.make_picture(lambda alone: alone, "x") == (False, None)


@pytest.mark.parametrize("stuck, words", [("worker", "the video model could not be unloaded, so this did not start"),
                                          ("klein", "the image model could not be unloaded, so this did not start")])
def test_the_exclusive_take_over_refuses_while_either_model_may_be_there(stuck, words) -> None:
    """Starting images, trainings and their background step all take the GPU through this one hand-over."""
    renderer, klein = LeftWorker("ltx@1"), LeftKlein()
    if stuck == "worker":
        klein.left = False
    else:
        renderer.dead = True
    _, owner = _left(renderer, klein)
    with pytest.raises(ProcessStuckError, match=words):
        _take_over(owner)
    renderer.dead = klein.dead = True
    _take_over(owner)
    assert renderer.bundle is None and not renderer.left and not klein.left


def test_a_training_refuses_the_take_over_in_plain_words() -> None:
    from i_am_the_director_now.training import jobs as training

    runner = object.__new__(training.TrainingRunner)
    runner._measure = dict  # noqa: SLF001
    runner.host = SimpleNamespace(stop_renderer=_raises(ProcessStuckError("the video model could not be unloaded, so "
                                                                          "this did not start; restart the app")))
    with pytest.raises(training.TrainingFailed, match="^the video model could not be unloaded, so this did not start"):
        runner._hand_off(SimpleNamespace(job_id="t1"), object())  # noqa: SLF001


def test_a_crash_restart_that_finds_klein_stuck_starts_nothing_and_ends_its_indicator() -> None:
    """The restart's own hand-over can refuse; the page's "restarting" ends and the re-run reports the refusal."""
    renderer, klein = LeftWorker(), LeftKlein()
    host, owner = _left(renderer, klein)
    profile = SimpleNamespace(width=768, height=448)
    host.snapshot = lambda: SimpleNamespace(profile=profile, active=None)
    owner._crash = {"rerun": 3, "ready_at": None}  # noqa: SLF001
    owner._run_restart()  # noqa: SLF001
    assert renderer.started == 0 and owner.activity() is None and owner._crash["ready_at"] is not None  # noqa: SLF001


# --- the image model's clients -------------------------------------------------------------------------------------


@STUCK
def test_an_edits_klein_that_cannot_be_ended_is_never_used_again_until_its_exit_is_confirmed(tmp_path, how) -> None:
    rig = KleinRig(tmp_path)
    ok = {"ok": True, "load_s": 1.0, "seconds": 1.0, "free_gib_before": 30.0, "total_gib": 31.84,
          "idle": {"free_gib": 15.0}}  # fmt: skip
    rig.results.put(ok)
    rig.maker.make(rig.job(), keep_resident=True)
    child, stuck = rig.children[0], StuckChild(how)
    child.poll, child.gone, child.terminate_tree = stuck.poll, stuck.gone, stuck.terminate_tree
    child.wait = stuck.wait
    rig.maker.release("the test")
    assert rig.maker.process_left() and not rig.maker.resident() and not rig.maker.offloaded()
    jobs = len(child.jobs)
    for act in (lambda: rig.maker.make(rig.job(2), keep_resident=True), lambda: rig.maker.preload(768, 448, tmp_path)):
        with pytest.raises(still.StillFailed, match="could not be unloaded, so it was not loaded again"):
            act()
    assert len(rig.children) == 1 and len(child.jobs) == jobs  # no second klein, and nothing sent to this one
    stuck.dead.set()
    rig.results.put(ok)
    assert rig.maker.make(rig.job(3), keep_resident=True).residency == still.RESIDENT and len(rig.children) == 2


def test_a_failed_still_is_reported_as_it_failed_when_its_klein_cannot_be_ended(tmp_path) -> None:
    rig = KleinRig(tmp_path)
    rig.results.put({"ok": False, "error": "RuntimeError: the picture broke"})
    real = rig.maker._start  # noqa: SLF001

    def start() -> None:
        real()
        stuck = StuckChild(KILL_FAILS)
        rig.children[-1].gone, rig.children[-1].terminate_tree = stuck.gone, stuck.terminate_tree

    rig.maker._start = start  # noqa: SLF001
    with pytest.raises(still.StillFailed, match="the picture broke"):
        rig.maker.make(rig.job(), keep_resident=True)
    assert rig.maker.process_left() and not rig.maker.resident()


@STUCK
def test_a_starting_image_that_ends_badly_keeps_its_outcome_and_its_process(tmp_path, how, caplog) -> None:
    """A step's error (here in reading its events, with klein still running) and a cancel: the job says what happened,
    the process is ended, kept when that is not confirmed, and the next picture starts none beside it."""
    made: list[StuckChild] = []

    def spawn(args, *, env, cwd, log_file):  # noqa: ANN001, ANN202
        made.append(StuckChild(how))
        return made[-1]

    runner, host = _runner(tmp_path)
    runner._spawn = spawn  # noqa: SLF001
    runner._on_event = None  # noqa: SLF001 - reading the first event fails
    follow = jobs_mod.follow_events
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(jobs_mod, "follow_events", _raises(ValueError("a broken event")))
        runner.start(start_jobs.GENERATE, size=SIZE, text="A lighthouse on a cliff at dusk.")
        _wait(runner)
    assert follow is jobs_mod.follow_events
    assert runner.view()["last"]["message"] == ("The starting image failed while loading the image model. Try again; if "
                                                "it fails again, restart the app.")  # fmt: skip
    assert "ValueError: a broken event" in caplog.text and made[0].kills >= 1
    assert not runner.end_process() and host.calls[-1] == "resume"
    runner.start(start_jobs.GENERATE, size=SIZE, text="A lighthouse on a cliff at dusk.")
    _wait(runner)
    message = runner.view()["last"]["message"]
    assert len(made) == 1 and "could not be unloaded, so it was not loaded again" in message and "Error" not in message
    made[0].dead.set()
    assert runner.end_process()
    seen: list = []
    runner._spawn = fakes.spawner(paints, seen=seen)  # noqa: SLF001
    del runner._on_event  # noqa: SLF001
    runner.start(start_jobs.GENERATE, size=SIZE, text="A lighthouse on a cliff at dusk.")
    _wait(runner)
    assert runner.view()["last"]["state"] == "done" and len(seen) == 1


def test_closing_is_bounded_with_a_stuck_image_child(tmp_path) -> None:
    reached = threading.Event()
    child = StuckChild(KILL_FAILS)

    def spawn(args, *, env, cwd, log_file):  # noqa: ANN001, ANN202
        reached.set()
        return child

    runner, _ = _runner(tmp_path)
    runner._spawn = spawn  # noqa: SLF001
    runner.start(start_jobs.GENERATE, size=SIZE, text="A lighthouse on a cliff at dusk.")
    assert reached.wait(10)
    closed = threading.Thread(target=runner.close, daemon=True)
    closed.start()
    closed.join(10)
    assert not closed.is_alive() and not runner.running and child.kills <= 3


def test_the_app_closes_with_a_worker_and_a_klein_that_cannot_be_ended(tmp_path) -> None:
    """Each is tried a bounded number of times, none of their errors stops the rest of the close."""
    from .test_keyframes import KeyframeRig

    worker = StuckChild(KILL_FAILS)
    client = _client(tmp_path, worker)
    klein = KleinRig(tmp_path)
    klein.maker._child, klein.maker._ending = StuckChild(KILL_FAILS), True  # noqa: SLF001
    rig = KeyframeRig(tmp_path / "rig", stills_=klein.maker)
    rig.start()
    rt = rig.runtime
    after: list[str] = []
    rt._owned = [lambda: after.append("the rest"), client.stop]  # noqa: SLF001 - closed in reverse
    closed = threading.Thread(target=rt.close, daemon=True)
    closed.start()
    closed.join(30)
    assert not closed.is_alive() and after == ["the rest"] and worker.kills == 1
    assert klein.maker._child.kills == 1  # noqa: SLF001


# --- what "gone" means ---------------------------------------------------------------------------------------------


def test_a_tree_is_gone_only_when_its_job_has_no_process_left(monkeypatch) -> None:
    """The launcher's exit is not the interpreter's: the job's count decides. Not confirmed within the bound, the job
    stays open, so a later call can tell and tries again."""
    counts = {"now": 1}
    closed: list[bool] = []

    class Job:
        def terminate(self) -> None:
            pass

        def active(self) -> int:
            return counts["now"]

        def close(self) -> None:
            closed.append(True)

    child = object.__new__(childproc.ManagedChild)
    child._proc = SimpleNamespace(poll=lambda: 0, wait=lambda timeout=None: 0, stdin=None, stdout=None, stderr=None)
    child._job, child._protocol_pipes = Job(), False
    child._reader = SimpleNamespace(join=lambda timeout: None, is_alive=lambda: False)
    assert child.terminate_tree(timeout=0.02) == 0 and not child.gone() and closed == []
    assert not childproc.end_confirmed(SimpleNamespace(gone=child.gone, terminate_tree=lambda: child.terminate_tree(0.02)))
    counts["now"] = 0
    assert child.terminate_tree(timeout=0.02) == 0 and child.gone() and closed == [True]


def test_a_job_that_cannot_be_read_confirms_nothing() -> None:
    job = childproc._Job()  # noqa: SLF001
    assert job.active() == 0  # no process was put in it
    job._k32 = SimpleNamespace(QueryInformationJobObject=lambda *a: 0, CloseHandle=job._k32.CloseHandle)  # noqa: SLF001
    assert job.active() == 1
    job.close()
    assert job.active() == 0


def test_a_real_tree_with_a_child_of_its_own_is_confirmed_gone(tmp_path) -> None:
    """A real process that starts another and waits: both are ended and the job's count confirms it."""
    code = ("import subprocess, sys; p = subprocess.Popen([sys.executable, '-I', '-c', 'import sys; print(1, flush=True);"
            " sys.stdin.read()'], stdin=subprocess.PIPE); print('up', flush=True); sys.stdin.read()")
    child = childproc.ManagedChild([sys.executable, "-I", "-c", code], env=childproc.child_environment(), cwd=tmp_path,
                                   protocol_pipes=True)  # fmt: skip
    try:
        assert child.stdout.readline()
        assert not child.gone() and child._job.active() >= 2  # noqa: SLF001 - both (a venv's launcher adds one)
    finally:
        assert childproc.end_confirmed(child)
    assert child.gone()
