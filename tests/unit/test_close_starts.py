"""Once the app's close has begun, no model process starts, whatever asks for it and whatever it had checked before.

The launch's own runtime and the real owners of every model process: the video worker's client, the image model's two
(edits; Generate and Fit), a training and the director's server. Each is stopped with events right before it creates its
process, past its own checks; then the close begins; then it goes on. A process that was created before is the owner's to
end, and the close's own while the director still loads (the tests with a real process say so)."""

from __future__ import annotations

import shutil
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from i_am_the_director_now import childproc
from i_am_the_director_now.application import runtime_gpu, runtime_startup
from i_am_the_director_now.application.runtime_support import _PrepareGpu, _RestartGpu
from i_am_the_director_now.childproc import ManagedChild
from i_am_the_director_now.domain.coordinator import AppStopping
from i_am_the_director_now.domain.types import Phase
from i_am_the_director_now.imagegen import detect, start_jobs, still
from i_am_the_director_now.inference import client as client_module
from i_am_the_director_now.settings import Settings
from i_am_the_director_now.steering import director as director_module
from i_am_the_director_now.steering import llama_server
from i_am_the_director_now.steering.llama_server import LlamaServer, LlamaServerConfig
from i_am_the_director_now.training import jobs as training_jobs

from . import imagegen_fakes as fakes
from .gpu_hold_site import until
from .test_cast import FakeDetector
from .test_director_download import Director, Service
from .test_training import _png_bytes, plenty_memory
from .test_training_face import _face_rig

REPO = Path(__file__).resolve().parents[2]
GPU = "ltx-test@000000000000"
OTHER = "ltx-other@000000000000"
TIMEOUT = 20.0
HANGS = "import threading; threading.Event().wait()"


class Pause:
    """Holds the first thread that comes by, until ``go``."""

    def __init__(self) -> None:
        self.reached, self.go = threading.Event(), threading.Event()

    def __call__(self) -> None:
        if not self.reached.is_set():
            self.reached.set()
            assert self.go.wait(TIMEOUT)


class Launch:
    """The launch's runtime on scratch roots. ``started``: the processes its owners created (each fails to start, and
    none is real); ``pause``: held right before one is created."""

    def __init__(self, root: Path, monkeypatch) -> None:  # noqa: ANN001
        self.root, self.monkeypatch = root, monkeypatch
        self.started: list[list[str]] = []
        self.pause = Pause()
        clone = root / "clone"
        shutil.copytree(REPO / "config", clone / "config")
        self.settings = Settings(repo_root=clone, port=8799, state_root=root / "state")
        gpu = SimpleNamespace(bundle_id=GPU, loras=(), cast_loras=(), reference_sheet=None)
        for name, value in (("launch_video_selection", lambda *a, **k: gpu), ("identity_loras_of", lambda gpu: ()),
                            ("bundle_options", lambda *a, **k: runtime_startup.no_bundle_options()),
                            ("record_lora_detections", lambda store, gpu: None),
                            ("model_report", lambda *a, **k: {"gpu": {"bundle_id": GPU}}),
                            ("launch_director_missing", lambda s: True)):  # fmt: skip
            monkeypatch.setattr(runtime_startup, name, value)
        from i_am_the_director_now.media import ffmpeg

        monkeypatch.setattr(ffmpeg.FFmpegTools, "from_settings", classmethod(lambda cls, s: SimpleNamespace()))

        def refuse_to_start(child, args, **kw) -> None:  # noqa: ANN001, ANN003
            self.started.append([str(a) for a in args])
            raise RuntimeError("no process is started in these tests")

        monkeypatch.setattr(ManagedChild, "__init__", refuse_to_start)
        self.rt = self.launch()
        self.image = root / "table.png"
        self.image.write_bytes(_png_bytes((768, 448), (90, 120, 150)))

    def launch(self):  # noqa: ANN201
        rt = runtime_startup.start_scene_runtime(self.settings)
        rt.fixed_length = 96
        rt.stills._host_available = lambda: 40.0  # noqa: SLF001
        rt.stills._card_total = lambda: 31.8  # noqa: SLF001
        slot = fakes.image_slot(self.root / "models", lora=False)
        rt.stills._scan = rt.start_images._scan = lambda s: detect.scan(slot)  # noqa: SLF001
        return rt

    def hold_before(self, module, name: str, when=lambda: True) -> None:  # noqa: ANN001
        """Hold whoever calls ``module.name`` (the last thing before its process), once ``when()``."""
        real = getattr(module, name)

        def held(*args, **kw):  # noqa: ANN002, ANN003, ANN202
            out = real(*args, **kw)
            if when():
                self.pause()
            return out

        self.monkeypatch.setattr(module, name, held)

    def close_meanwhile(self) -> None:
        """Something is held right before its process: the close begins, then it goes on; both end."""
        assert self.pause.reached.wait(TIMEOUT), "it did not come to its start"
        closing = threading.Thread(target=self.rt.close, daemon=True)
        closing.start()
        until(lambda: self.rt._gpu.closing, "the close did not begin")  # noqa: SLF001
        self.pause.go.set()
        closing.join(TIMEOUT)
        assert not closing.is_alive(), "the close did not end"


@pytest.fixture
def launch(tmp_path, monkeypatch):  # noqa: ANN001, ANN201
    made = Launch(tmp_path, monkeypatch)
    yield made
    made.pause.go.set()
    if not made.rt.closed:
        made.rt.close()


def _aside(call) -> tuple[threading.Thread, list]:  # noqa: ANN001
    """``call()`` on its own thread, and what it returned or raised."""
    out: list = []

    def run() -> None:
        try:
            out.append(call())
        except Exception as exc:  # noqa: BLE001 - what the test looks at
            out.append(exc)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread, out


# --- the video worker -------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("what", ["a render", "a length request"])
def test_a_render_past_its_check_starts_no_worker_and_is_saved_as_cut_off(launch, what) -> None:  # noqa: ANN001
    """The next launch recovers it as it recovers a render the close cut off."""
    rt = launch.rt
    launch.hold_before(client_module, "worker_environment")
    if what == "a length request":
        rt.fixed_length = None
        assert rt._predicts_lengths()  # noqa: SLF001 - the first thing the render asks of the worker
    revision = rt.submit_seed(launch.image, "she smiles", direct=True)
    launch.close_meanwhile()
    assert launch.started == []
    assert rt.faults == [] and rt.renderer.status().state == "stopped"
    again = launch.launch()
    try:
        record = again.store.load_record(revision)
        assert record.status is Phase.FAILED and record.error.startswith("interrupted"), record
        assert revision in again.recovery.interrupted
    finally:
        again.close()
    assert launch.started == []


@pytest.mark.parametrize("what", ["a render", "a director call"])
def test_nothing_starts_while_the_close_still_waits_for_a_download(launch, what) -> None:  # noqa: ANN001
    """The close's first wait (a download's thread can take its time): it has begun, so nothing starts meanwhile either,
    and the scene's start is saved as cut off, not as failed."""
    rt, waits, go = launch.rt, threading.Event(), threading.Event()
    _directed(launch)

    def close_downloads() -> None:
        waits.set()
        assert go.wait(TIMEOUT)

    launch.monkeypatch.setattr(rt.downloads, "close", close_downloads)
    direct = what == "a render"
    launch.hold_before(client_module if direct else llama_server, "worker_environment" if direct else "child_environment")
    closing, _ = _aside(rt.close)
    assert waits.wait(TIMEOUT)
    revision = rt.submit_seed(launch.image, "she smiles", direct=direct)
    assert launch.pause.reached.wait(TIMEOUT)
    launch.pause.go.set()
    lane = rt._gpu_lane if direct else rt._director_lane  # noqa: SLF001
    until(lambda: lane.running is None, f"{what} did not end")
    go.set()
    closing.join(TIMEOUT)
    assert not closing.is_alive() and launch.started == [] and rt.faults == []
    again = launch.launch()
    try:
        assert again.store.load_record(revision).error.startswith("interrupted")
    finally:
        again.close()


def test_the_restart_after_a_crash_starts_no_worker(launch) -> None:  # noqa: ANN001
    launch.hold_before(client_module, "worker_environment")
    launch.rt._gpu.put(_RestartGpu())  # noqa: SLF001
    launch.close_meanwhile()
    assert launch.started == [] and launch.rt.faults == []


def test_a_bundle_switch_starts_no_worker(launch) -> None:  # noqa: ANN001
    launch.hold_before(client_module, "worker_environment")
    launch.rt.renderer.learn({OTHER: ()})
    thread, out = _aside(lambda: launch.rt.renderer.switch_to(OTHER))
    launch.close_meanwhile()
    thread.join(TIMEOUT)
    assert launch.started == [] and isinstance(out[0], AppStopping)


def test_a_preview_past_its_check_starts_no_worker(launch) -> None:  # noqa: ANN001
    rt = launch.rt
    launch.hold_before(client_module, "worker_environment")
    job = rt.start_keyframe_preview("she waves", direct=True, opening=True, size=(768, 448), image=launch.image)
    launch.close_meanwhile()
    assert launch.started == [] and rt.faults == []
    assert rt._gpu.claimed() is None and rt.keyframe_job(job["id"])["result"] is None  # noqa: SLF001


# --- the image model ----------------------------------------------------------------------------------------------------


def test_a_preload_past_its_check_starts_no_image_model(launch) -> None:  # noqa: ANN001
    rt = launch.rt
    launch.hold_before(still, "child_environment")
    launch.monkeypatch.setattr(runtime_gpu.GpuOwner, "blockers", lambda self: None)
    rt._gpu._prepare_klein = (768, 448, "a keyframe edit was opened", None)  # noqa: SLF001
    rt._gpu.put(_PrepareGpu())  # noqa: SLF001
    launch.close_meanwhile()
    assert launch.started == [] and rt.faults == [] and not rt.stills.process_left()


def test_a_picture_past_its_check_starts_no_image_model(launch) -> None:  # noqa: ANN001
    rt = launch.rt
    launch.hold_before(still, "child_environment")
    job = rt.start_keyframe_edit("start", "she stands", opening=True, size=(768, 448), image=launch.image)
    launch.close_meanwhile()
    assert launch.started == [] and rt.faults == [] and not rt.stills.process_left()
    assert rt._gpu.claimed() is None and rt.keyframe_job(job["id"])["result"] is None  # noqa: SLF001


def test_a_starting_image_past_its_check_starts_no_image_model(launch) -> None:  # noqa: ANN001
    images = launch.rt.start_images
    launch.hold_before(images, "end_process", lambda: images._live.state == "loading")  # noqa: SLF001 - its step's own
    images.start(start_jobs.GENERATE, size=(768, 448), text="A lighthouse on a cliff at dusk.")
    launch.close_meanwhile()
    last = images._last  # noqa: SLF001 - the view reads the store, which is closed now
    assert launch.started == [] and (last["state"], last["message"]) == ("cancelled", start_jobs.INTERRUPTED)


# --- a training ---------------------------------------------------------------------------------------------------------


def test_a_training_step_past_its_check_starts_no_process(launch) -> None:  # noqa: ANN001
    rt, training = launch.rt, launch.rt.training
    training._environment = lambda s, log: Path("python.exe")  # noqa: SLF001
    training._assets = lambda s: Path("dev.safetensors")  # noqa: SLF001
    training._base_files = lambda s: (Path("te"), Path("vae"))  # noqa: SLF001
    training._measure = plenty_memory  # noqa: SLF001
    launch.monkeypatch.setattr(training.downloads, "offer", lambda *a, **k: None)
    training.set_background_mode("keep")
    rt.cast._detector = FakeDetector()  # noqa: SLF001
    actor = rt.cast.create_actor("Wren")["actor_id"]
    for i in range(9):
        picture = launch.root / f"in{i}.png"
        picture.write_bytes(_png_bytes((1200, 900), (i * 20, 100, 140)))
        photo = rt.cast.add_photo(actor, picture)
        rt.cast.update_photo(photo["photo_id"], caption=f"a woman with dark hair, photo {i}")
    launch.hold_before(training, "end_process", lambda: training._live.state == "preprocessing")  # noqa: SLF001
    job = training.start(actor)
    launch.close_meanwhile()
    assert launch.started == []
    again = launch.launch()
    try:
        row = training_jobs.TrainingRows(again.store).jobs()[0]
    finally:
        again.close()
    assert (row["job_id"], row["state"], row["message"]) == (job["job_id"], "cancelled", training_jobs.INTERRUPTED)


# --- the director -------------------------------------------------------------------------------------------------------


def _service(launch: Launch, kw: dict) -> Service:
    """The director service as its start makes it (its server's factory: what the launch hands over)."""
    cfg = LlamaServerConfig(Path(sys.executable), Path("m"), Path("p"), "director", cwd=launch.root)
    server = kw.get("server_factory", LlamaServer)(cfg)
    server.start()
    service = Service(Director())
    service.close = server.stop
    return service


def _spawn(rt) -> dict:  # noqa: ANN001
    """What the launch gives its director's server besides its settings (nothing before there was one)."""
    processes = getattr(rt, "_processes", None)
    return {} if processes is None else {"spawn": processes.start}


def _directed(launch: Launch) -> None:
    """A director whose server stopped: its next request starts the server again."""
    server = LlamaServer(LlamaServerConfig(Path(sys.executable), Path("m"), Path("p"), "d", cwd=launch.root),
                         **_spawn(launch.rt))  # fmt: skip
    service = Service(Director())
    service.director.resolve_opening = lambda *a, **k: server.chat({}, 1.0)
    launch.rt.director.attach(service)


def _planned(launch: Launch) -> None:
    """A director that is there but not loaded: its first use starts it."""
    rt = launch.rt
    rt.director_missing, rt.director_deferred = False, True
    launch.monkeypatch.setattr(director_module, "start_director_service", lambda settings, **kw: _service(launch, kw))


def test_a_director_s_first_use_past_its_check_starts_no_server(launch) -> None:  # noqa: ANN001
    launch.monkeypatch.setattr(director_module, "start_director_service", lambda settings, **kw: _service(launch, kw))
    launch.rt.close()
    launch.rt = launch.launch()
    _planned(launch)
    launch.hold_before(llama_server, "child_environment")
    thread, out = _aside(launch.rt.start_deferred_director)
    launch.close_meanwhile()
    thread.join(TIMEOUT)
    assert launch.started == [] and isinstance(out[0], AppStopping)


def test_a_direction_whose_director_starts_no_more_is_saved_as_cut_off(launch) -> None:  # noqa: ANN001
    """The server's restart after it stopped, at a direction: the same end as a direction the close cut off."""
    rt = launch.rt
    _directed(launch)
    launch.hold_before(llama_server, "child_environment")
    revision = rt.submit_seed(launch.image, "she smiles")
    launch.close_meanwhile()
    assert launch.started == [] and rt.faults == []
    again = launch.launch()
    try:
        assert again.store.load_record(revision).error.startswith("interrupted")
    finally:
        again.close()


def test_a_split_whose_director_starts_no_more_changes_nothing(launch, monkeypatch) -> None:  # noqa: ANN001
    rt = launch.rt

    def stopping(*args):  # noqa: ANN002, ANN202
        raise AppStopping("the app is stopping")

    monkeypatch.setattr(rt.director, "split_direction", stopping)
    delivered: list[object] = []
    monkeypatch.setattr(rt, "_deliver", delivered.append)
    rt._run_split(SimpleNamespace(effect_id=1, text="she waves, then she sits down"))  # noqa: SLF001
    assert delivered == []


def test_a_face_only_training_whose_step_is_refused_is_interrupted_not_failed(tmp_path) -> None:  # noqa: ANN001
    """Its first step is the one it cannot do without: it did not fail, the app closes."""
    rig, actor, _ = _face_rig(tmp_path)

    def stopping(*args, **kw):  # noqa: ANN002, ANN003, ANN202
        raise AppStopping("the app is stopping")

    rig.runner._spawn = stopping  # noqa: SLF001
    try:
        rig.runner.start(actor)
        row = rig.wait()
        assert (row["state"], row["message"]) == ("cancelled", training_jobs.INTERRUPTED)
    finally:
        rig.close()


# --- a process that was there before -------------------------------------------------------------------------------------


@pytest.fixture
def real(launch):  # noqa: ANN001, ANN201
    """Real processes instead (a Python that waits for ever), each kept for the test and ended after it."""
    launch.monkeypatch.undo()
    made: list[ManagedChild] = []
    real_init = ManagedChild.__init__

    def init(child, *args, **kw) -> None:  # noqa: ANN001, ANN002, ANN003
        real_init(child, *args, **kw)
        made.append(child)

    launch.monkeypatch.setattr(ManagedChild, "__init__", init)
    yield made
    for child in made:
        childproc.end_confirmed(child)


def test_a_director_that_still_loads_is_ended_and_confirmed_gone_by_the_close(launch, real) -> None:  # noqa: ANN001
    """Nobody has its service yet, so the close itself ends its process; the close does not wait for its load."""
    rt = launch.rt
    launch.monkeypatch.setattr(llama_server, "build_server_args", lambda cfg, port: [sys.executable, "-I", "-c", HANGS])
    cfg = LlamaServerConfig(Path(sys.executable), Path("m"), Path("p"), "director", cwd=launch.root)

    def start_director():  # noqa: ANN202
        server = LlamaServer(cfg, **_spawn(rt))
        server.start()  # waits up to 180 s for its readiness
        raise AssertionError("it never becomes ready")

    rt.director_missing, rt.director_deferred, rt.start_director = False, True, start_director
    thread, out = _aside(rt.start_deferred_director)
    until(lambda: real, "the director's process did not start")
    started = time.perf_counter()
    rt.close()
    took = time.perf_counter() - started
    assert real[0].gone(), "the director's process is still there after the close"
    thread.join(TIMEOUT)
    assert isinstance(out[0], AppStopping) and len(real) == 1  # no second start instead (the override's fallback)
    assert took < 15.0  # it did not wait for the director's load (180 s)
    assert real[0]._proc is not None and not rt.director.running  # noqa: SLF001


def test_a_start_the_close_comes_into_is_the_owners_to_end(tmp_path) -> None:  # noqa: ANN001
    """The two exclude each other: the close waits for the process that is being created, its owner then finds it and
    ends it, and nothing starts after."""
    from i_am_the_director_now.application.model_processes import ModelProcesses

    creating, go = threading.Event(), threading.Event()
    made: list[ManagedChild] = []

    def spawn(args, **kw):  # noqa: ANN001, ANN003, ANN202
        creating.set()
        assert go.wait(TIMEOUT)
        made.append(ManagedChild(args, **kw))
        return made[-1]

    class Lock:
        """The processes' own lock; ``waits``: somebody has to wait for it."""

        def __init__(self) -> None:
            self.inner, self.waits = threading.Lock(), threading.Event()

        def __enter__(self) -> None:
            if not self.inner.acquire(blocking=False):
                self.waits.set()
                assert self.inner.acquire(timeout=TIMEOUT)

        def __exit__(self, *exc: object) -> None:
            self.inner.release()

    processes = ModelProcesses(spawn)
    lock = processes._lock = Lock()  # noqa: SLF001
    client = client_module.GpuWorkerClient(
        client_module.WorkerConfig(allow_roots=(tmp_path,), cwd=tmp_path, ready_timeout_s=60.0),
        bundle_probe=lambda: GPU, spawn=processes.start)  # fmt: skip
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(client_module, "build_worker_args", lambda *a: [sys.executable, "-I", "-c", HANGS])
        start, out = _aside(client.start)
        assert creating.wait(TIMEOUT)
        close, closed = _aside(processes.close)
        assert lock.waits.wait(TIMEOUT) and not closed and not processes.closed  # it waits for the one being created
        go.set()
        close.join(TIMEOUT)
        assert closed == [True] and processes.closed
        client.stop()
        start.join(TIMEOUT)
        assert len(made) == 1 and made[0].gone() and not client.process_left()
        assert isinstance(out[0], client_module.WorkerUnavailable)
        with pytest.raises(AppStopping, match="^the app is stopping$"):
            client.start()
    assert len(made) == 1


def test_every_owner_of_a_model_process_starts_it_there(launch) -> None:  # noqa: ANN001
    """The launch hands the same start to every owner (a new owner that starts its own would not be covered above)."""
    rt = launch.rt
    for owner in (rt.renderer, rt.stills, rt.start_images, rt.training):
        assert owner._spawn == rt._processes.start, type(owner).__name__  # noqa: SLF001
