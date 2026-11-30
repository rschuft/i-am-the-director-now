"""Browser contract: no video model ahead of need (W18), in headless Microsoft Edge.

W18 (the Owner, 2026-11-27) took out the warm-up: the launch starts no GPU worker and nothing warms one; the first job
that needs the video model starts it. The app is the real one (real :class:`SceneRuntime`, coordinator, API and built
``web/dist``); the GPU worker is the REAL worker process in its test-only fake mode behind the real GPU client, whose
process start is held at a gate here so the page can be seen while the video model "loads".

Checked: after the launch, and after an image-only scene's start (nothing renders), no worker runs and the status bar
shows no GPU indicator; the first direction's progress says "loading the video model…" (with its elapsed time) while
its job starts the worker; the second direction reuses that worker (the same generation, no loading phase); no
indicator of a warm-up ever shows.

Skips like ``test_browser_player.py``. ``IATDN_SHOTS_DIR=<folder>`` saves the screenshots.
"""

import importlib.util
import re
import threading
from pathlib import Path

from i_am_the_director_now.childproc import ManagedChild
from i_am_the_director_now.application.runtime import LOADING_MODEL_PHASE
from i_am_the_director_now.inference.client import GpuWorkerClient

_spec = importlib.util.spec_from_file_location("browser_scene_model", Path(__file__).with_name("test_browser_scene_model.py"))
scene_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(scene_mod)
player = scene_mod.player

pytestmark = player.pytestmark
edge = player.edge
clips = player.clips
expect = player.expect
TIMEOUT = player.TIMEOUT


class GatedStartRenderer(scene_mod.SwitchingRenderer):
    """The switching fake-mode worker whose process start waits at ``start_gate`` (``started`` counts the spawns)."""

    def __init__(self, root: Path, media_root: Path, clip: Path) -> None:
        super().__init__(root, media_root, clip)
        self.start_gate = threading.Event()
        self.spawning = threading.Event()
        self.spawns = 0
        built = self.client

        def spawn(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
            self.spawns += 1
            self.spawning.set()
            assert self.start_gate.wait(TIMEOUT)
            return ManagedChild(*args, **kwargs)

        self.client = GpuWorkerClient(built.cfg, bundle_probe=built._probe, spawn=spawn, variants=dict(built._variants))

    def status(self):  # noqa: ANN201
        return self.client.status()


class App(scene_mod.App):
    def __init__(self, root: Path, clips_: list[Path]) -> None:
        super().__init__(root, clips_)
        self.renderer = GatedStartRenderer(root / "work", root / "work" / "media", clips_[0])


def _phases(app: App, revision: int) -> list[str]:
    return [e.data.get("phase") for e in app.runtime.events_after(0) if e.kind == "job.progress" and e.revision == revision]


def test_the_first_direction_starts_the_worker_and_its_progress_says_the_video_model_loads(edge, clips, tmp_path) -> None:  # noqa: ANN001
    with App(tmp_path, clips) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": 1280, "height": 800})
        page.goto(app.base + "/")
        expect(page.get_by_test_id("status")).to_contain_text("Add a starting image")
        indicator = page.get_by_test_id("gpu-indicator")
        expect(indicator).to_have_count(0)
        assert app.renderer.client.status().state == "not_started" and app.renderer.spawns == 0  # nothing at launch
        player._shot(page, "w18-01-launch-no-worker")

        # An image-only scene: its start renders nothing, so still no worker.
        player._upload(page)
        app.published(app.record(lambda r: r.kind == "literal_anchor").revision)
        assert app.renderer.spawns == 0 and app.renderer.client.serving() is None

        # The first direction needs the video model: its job starts the worker (held at the gate here) and the
        # scene's progress says plainly that the video model loads.
        player._direct(page, "pours the wine")
        assert app.renderer.spawning.wait(TIMEOUT)
        label = page.get_by_test_id("progress-label")
        expect(label).to_contain_text("loading the video model…", timeout=player.UI_MS)
        expect(label).to_have_attribute("data-loading", "true")
        expect(page.get_by_test_id("progress-elapsed")).to_have_text(re.compile(r"\d+ s"))  # its elapsed time
        expect(indicator).to_have_count(0)  # no warm-up indicator: the progress itself says it
        page.evaluate("window.scrollTo(0, 0)")  # the status bar
        player._shot(page, "w18-02-first-direction-loads-the-video-model")
        app.renderer.start_gate.set()
        poured = app.record(lambda r: r.instruction == "pours the wine")
        app.published(poured.revision)
        assert app.renderer.spawns == 1 and app.renderer.client.generation == 1
        assert _phases(app, poured.revision)[0] == LOADING_MODEL_PHASE

        # The second direction reuses that worker: no new process, no loading phase.
        player._direct(page, "smiles at the camera")
        smiled = app.record(lambda r: r.instruction == "smiles at the camera")
        app.published(smiled.revision)
        assert app.renderer.spawns == 1 and app.renderer.client.generation == 1
        assert app.renderer.client.status().restarts == 0
        assert LOADING_MODEL_PHASE not in _phases(app, smiled.revision)
        expect(page.get_by_test_id("status")).to_contain_text("Ready")
        expect(indicator).to_have_count(0)
        page.evaluate("window.scrollTo(0, 0)")
        player._shot(page, "w18-03-second-direction-same-worker")
