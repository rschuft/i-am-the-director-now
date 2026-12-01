"""One site for the tests of exclusive GPU jobs (ADR 0023, ADR 0031): the real runtime, its GPU owner and both real
runners (training, starting images) over fake models. No process is started: a job's child, the video worker and the
image model are fakes, and every model load is noted with the children that may still be there."""

from __future__ import annotations

import subprocess
import threading
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import pytest

from i_am_the_director_now.application.runtime_ports import StillsCannot
from i_am_the_director_now.imagegen import start_jobs
from i_am_the_director_now.persistence.training import TrainingRows

from .test_keyframes import KeyframeRig
from .test_scene_runtime import FakeRenderer
from .test_start_images import SIZE, _photo, _runner
from .test_training import JobRig

TIMEOUT = 20.0
KILL_FAILS, LAUNCHER_ONLY = "the kill times out", "only the launcher exits"
STUCK = pytest.mark.parametrize("how", [KILL_FAILS, LAUNCHER_ONLY])
TRAINING, GENERATE, FIT = "training", start_jobs.GENERATE, start_jobs.FIT
KINDS = pytest.mark.parametrize("kind", [TRAINING, GENERATE, FIT])


def until(check: Callable[[], object], what: str) -> None:
    """Wait for a state that has no event of its own (bounded)."""
    deadline = time.monotonic() + TIMEOUT
    while not check():
        assert time.monotonic() < deadline, what
        threading.Event().wait(0.005)


class Child:
    """A job's process. It runs until it is ended; ``how`` (None: it ends when asked): what an end that fails looks like
    until ``dead`` is set."""

    def __init__(self, how: str | None = None) -> None:
        self.how, self.dead, self.launcher = how, threading.Event(), threading.Event()
        self.pid, self.kills = 4242, 0
        self.output = SimpleNamespace(lines=lambda: ["last log line"])

    def poll(self) -> int | None:
        return 1 if self.launcher.is_set() or self.dead.is_set() else None

    def wait(self, timeout: float | None = None) -> int:
        if self.poll() is None and not self.launcher.wait(timeout) and not self.dead.is_set():
            raise subprocess.TimeoutExpired("the process", timeout or 0.0)
        return 1

    def drain(self, timeout: float) -> bool:
        return True

    def gone(self) -> bool:
        return self.dead.is_set()

    def die(self) -> None:
        self.dead.set()
        self.launcher.set()

    def terminate_tree(self, timeout: float = 10.0) -> int | None:
        self.kills += 1
        if self.how is None:
            self.die()
        elif not self.dead.is_set():
            if self.how == KILL_FAILS:
                raise subprocess.TimeoutExpired("the process", timeout)
            self.launcher.set()
        return 1


class Worker(FakeRenderer):
    def __init__(self, site: Site) -> None:
        super().__init__()
        self.site, self.bundle, self.stops = site, None, 0

    def render(self, request, *, timeout_s: float, on_progress=None):  # noqa: ANN001, ANN201
        self.site.loads("worker")  # a render uses the model, loaded now or before
        self.bundle = request.model_bundle_id
        return super().render(request, timeout_s=timeout_s, on_progress=on_progress)

    def serving(self) -> str | None:
        return self.bundle

    def process_left(self) -> bool:
        return self.bundle is not None

    def start(self) -> None:
        self.site.loads("worker")
        self.bundle = "started"

    def stop(self) -> None:
        self.stops += 1
        self.bundle = None


class Klein(StillsCannot):
    """The image model. With ``scan_gate``, the GPU lane's thread waits there when it asks which model there is (the
    folder scan a preload makes after its check); with ``load_gate``, while it loads."""

    def __init__(self) -> None:
        self.site: Site | None = None
        self.loaded, self.releases = False, 0
        self.scanning, self.scan_gate = threading.Event(), None
        self.loading, self.load_gate = threading.Event(), None

    def model(self):  # noqa: ANN201
        if self.scan_gate is not None and threading.current_thread().name == "scene-gpu":
            self.scanning.set()
            assert self.scan_gate.wait(TIMEOUT)
        return SimpleNamespace(id="klein"), "ok"

    def preload(self, width, height, work_dir):  # noqa: ANN001, ANN201
        self.loading.set()
        if self.load_gate is not None:
            assert self.load_gate.wait(TIMEOUT)
        assert self.site is not None
        self.site.loads("klein")
        self.loaded = True
        return SimpleNamespace(residency="resident", load_s=1.0, figures={})

    def make(self, job, *, keep_resident, exclusive=False):  # noqa: ANN001, ANN201
        assert self.site is not None
        self.site.loads("klein")
        raise RuntimeError("no picture in these tests")

    def resident(self) -> bool:
        return self.loaded

    def small_card(self) -> bool:
        return False

    def loads_in_parts(self) -> bool:
        return False

    def process_left(self) -> bool:
        return self.loaded

    def release(self, reason: str) -> None:
        self.releases += 1
        self.loaded = False


class Site:
    def __init__(self, root: Path, how: str | None = None) -> None:
        self.root, self.how = root, how
        self.children: list[Child] = []
        self.unsafe: list[str] = []  # the models loaded (or used) while a job's child may have been there
        self.noted: list[str] = []
        self.spawned = threading.Event()
        self.blocked = threading.Event()  # a job's thread waits for the GPU
        self.moved = threading.Event()  # either of the two
        self.klein = Klein()
        self.klein.site = self
        self.scene = KeyframeRig(root / "scene", stills_=self.klein)
        self.worker = self.scene.renderer = Worker(self)
        self.rt = self.scene.start()
        for folder in ("train", "images"):
            (root / folder).mkdir(parents=True, exist_ok=True)
        self.train = JobRig(root / "train")
        self.train.runner.host = self.rt
        self.images, _ = _runner(root / "images", host=self.rt)
        real_images = self.images._spawn  # noqa: SLF001
        self.real_spawn = {TRAINING: self.train.runner._spawn, GENERATE: real_images, FIT: real_images}  # noqa: SLF001
        self.train.runner._spawn = self.images._spawn = self.spawn  # noqa: SLF001
        self.rt.wire(training=self.train.runner, start_images=self.images)
        self.actor = self.train.actor()
        changed = self.rt._changed  # noqa: SLF001
        real = changed.wait_for

        def wait_for(predicate, timeout=None):  # noqa: ANN001, ANN202
            if threading.current_thread().name in ("lora-training", "start-image") and not predicate():
                self.blocked.set()
                self.moved.set()
            return real(predicate, timeout)

        changed.wait_for = wait_for

    def loads(self, what: str) -> None:
        self.noted.append(what)
        if any(not child.gone() for child in self.children):
            self.unsafe.append(what)

    def spawn(self, args, **kw) -> Child:  # noqa: ANN001, ANN003
        if self.worker.bundle is not None or self.klein.loaded:
            self.unsafe.append("a job's child started beside a loaded model")
        self.children.append(Child(self.how))
        self.spawned.set()
        self.moved.set()
        return self.children[-1]

    def runner(self, kind: str):  # noqa: ANN201
        return self.train.runner if kind == TRAINING else self.images

    def begin(self, kind: str) -> None:
        if kind == TRAINING:
            self.train.runner.start(self.actor)
        elif kind == GENERATE:
            self.images.start(kind, size=SIZE, text="A lighthouse on a cliff at dusk.")
        else:
            self.images.start(kind, size=SIZE, fit_mode=start_jobs.OUTPAINT, image=_photo(self.root / "tall.png"))

    def ended(self, kind: str) -> dict:
        """Wait for the job to end; its state and message."""
        until(lambda: not self.runner(kind).running, f"the {kind} job still runs")
        return TrainingRows(self.train.store).jobs()[0] if kind == TRAINING else self.images.view()["last"]

    def close(self) -> None:
        for gate in (self.klein.scan_gate, self.klein.load_gate, *self.worker.gates.values()):
            if gate is not None:
                gate.set()
        for child in self.children:
            child.die()
        if not self.rt.closed:
            self.rt.close()
        self.train.close()


@pytest.fixture
def make_site(tmp_path):  # noqa: ANN001, ANN201
    made: list[Site] = []

    def make(how: str | None = None) -> Site:
        made.append(Site(tmp_path / f"site{len(made)}", how))
        return made[-1]

    yield make
    for site in made:
        site.close()
