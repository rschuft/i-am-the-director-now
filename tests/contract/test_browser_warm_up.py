"""Browser contract for the GPU lane's early work (post-S13 W1), in headless Microsoft Edge.

The app is the real one (real :class:`SceneRuntime`, coordinator, API and built ``web/dist``); the GPU worker is the
REAL worker process in its test-only fake mode, started with ``--warm-up`` through the real GPU client: its fake
warm-up is one ten-minute step, so only a request (or a stop) ends it, exactly as the real warm-up yields.

Checked: while the worker warms itself the status bar says "Warming up the video model…"; a direction sent meanwhile
is never refused: the worker yields to it at once (its report: preempted, within the predeclared bound) and the
indicator goes; with Ingredients chosen for the next scene the idle worker switches early (held at a gate so the page
can be seen: "Switching the video model for the next scene…"), and the new worker warms itself in turn.

Skips like ``test_browser_player.py``. ``IATDN_SHOTS_DIR=<folder>`` saves the screenshots.
"""

import importlib.util
import threading
from pathlib import Path

from i_am_the_director_now.domain.runtime import SceneRuntime
from i_am_the_director_now.inference import recipe
from i_am_the_director_now.inference.client import GpuWorkerClient, WorkerConfig
from i_am_the_director_now.inference.fake_pipeline import FAKE_SHEET_ENV, FAKE_WARM_ENV
from i_am_the_director_now.inference.worker import FAKE_ENV, HOLD_ENV_INGREDIENTS, REFERENCE_ADAPTER_ENV
from i_am_the_director_now.steering.prompts import PromptCatalog

_spec = importlib.util.spec_from_file_location("browser_scene_model", Path(__file__).with_name("test_browser_scene_model.py"))
scene_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(scene_mod)
settings_mod = scene_mod.settings_mod
player = scene_mod.player

pytestmark = player.pytestmark
edge = player.edge
clips = player.clips
expect = player.expect
REPO = Path(__file__).resolve().parents[2]
TIMEOUT = player.TIMEOUT
OFFICIAL = scene_mod.OFFICIAL
SHEET = scene_mod.SHEET


class WarmingRenderer(scene_mod.SwitchingRenderer):
    """The switching fake-mode worker, every generation started with its warm-up (one ten-minute fake step)."""

    def __init__(self, root: Path, media_root: Path, clip: Path) -> None:
        super().__init__(root, media_root, clip)
        warm = ((FAKE_WARM_ENV, "1x600000"),)
        self.client = GpuWorkerClient(
            WorkerConfig(allow_roots=(media_root,), cwd=root, ready_timeout_s=60.0, log_file=root / "gpu-worker.log",
                         extra_env=((FAKE_ENV, "1"),), warm_up=True),
            bundle_probe=lambda: player.GPU,
            variants={player.GPU: ((REFERENCE_ADAPTER_ENV, "0"), *warm),
                      OFFICIAL: ((REFERENCE_ADAPTER_ENV, HOLD_ENV_INGREDIENTS), (FAKE_SHEET_ENV, f"{SHEET.id}@{SHEET.sha256}"),
                                 *warm)},
        )  # fmt: skip

    # The GPU client's warm-up port, as the runtime uses it.
    @property
    def observer(self):  # noqa: ANN201
        return self.client.observer

    @observer.setter
    def observer(self, value) -> None:  # noqa: ANN001
        self.client.observer = value

    def status(self):  # noqa: ANN201
        return self.client.status()

    def warming(self) -> bool:
        return self.client.warming()

    def warm_up_view(self):  # noqa: ANN201
        return self.client.warm_up_view()


class App(scene_mod.App):
    def __init__(self, root: Path, clips_: list[Path]) -> None:
        super().__init__(root, clips_)
        self.renderer = WarmingRenderer(root / "work", root / "work" / "media", clips_[0])

    def _factory(self, settings) -> SceneRuntime:  # noqa: ANN001
        prompts = PromptCatalog.open(settings.config_dir, REPO / "config" / "director.system.default.md")
        self.runtime = SceneRuntime(director=self.director, renderer=self.renderer, media=self.media,
                                    gpu_bundle_id=player.GPU, prompts=prompts, reference_sheet=SHEET,
                                    hold_bundles={False: player.GPU, "ingredients": OFFICIAL})  # fmt: skip
        return self.runtime


def _warming(app: App) -> None:
    """Block until the running worker reports its warm-up running (the client's observer is the signal)."""
    seen = threading.Event()
    runtime_observer = app.renderer.observer

    def observe() -> None:
        runtime_observer()
        if app.renderer.warming():
            seen.set()

    app.renderer.observer = observe
    if not app.renderer.warming():
        assert seen.wait(TIMEOUT)
    app.renderer.observer = runtime_observer


def test_the_page_shows_the_warm_up_and_a_direction_sent_meanwhile_goes_first(edge, clips, tmp_path) -> None:  # noqa: ANN001
    with App(tmp_path, clips) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": 1280, "height": 800})
        page.goto(app.base + "/")
        expect(page.get_by_test_id("status")).to_contain_text("Add a starting image")
        expect(page.get_by_test_id("gpu-indicator")).to_have_count(0)

        # The launch's start: the worker becomes ready and warms itself; the status bar says so.
        starter = threading.Thread(target=app.renderer.client.start, daemon=True)
        starter.start()
        _warming(app)
        indicator = page.get_by_test_id("gpu-indicator")
        expect(indicator).to_have_text("Warming up the video model…")
        expect(indicator).to_have_attribute("data-kind", "warming_up")
        player._shot(page, "w1-01-warming-up")

        # A scene and a direction while it warms: nothing is refused, the worker yields at once.
        player._upload(page)
        app.published(app.record(lambda r: r.kind == "literal_anchor").revision)
        player._direct(page, "pours the wine")
        poured = app.record(lambda r: r.instruction == "pours the wine")
        app.published(poured.revision)
        view = app.renderer.warm_up_view()
        assert view["state"] == "preempted" and view["waited_ms"] < recipe.WARM_UP_MAX_WAIT_S * 1000.0, view
        expect(page.get_by_test_id("gpu-indicator")).to_have_count(0)
        expect(page.get_by_test_id("status")).to_contain_text("Ready")
        page.evaluate("window.scrollTo(0, 0)")  # the status bar
        player._shot(page, "w1-02-rendered-after-yield")

        # Ingredients for the next scene: the idle worker switches early (held here), then the new one warms itself.
        app.renderer.gate = (threading.Event(), threading.Event())
        app.runtime.set_identity_hold(True, "ingredients")
        assert app.renderer.gate[0].wait(TIMEOUT)
        expect(page.get_by_test_id("gpu-indicator")).to_have_text("Switching the video model for the next scene…")
        page.evaluate("window.scrollTo(0, 0)")  # the status bar
        player._shot(page, "w1-03-switching-early")
        app.renderer.gate[1].set()
        app.runtime.wait_prepared(TIMEOUT)
        app.renderer.gate = None
        _warming(app)
        assert app.renderer.serving() == OFFICIAL
        expect(page.get_by_test_id("gpu-indicator")).to_have_text("Warming up the video model…")
        page.evaluate("window.scrollTo(0, 0)")  # the status bar
        player._shot(page, "w1-04-new-worker-warming")
        (old, new), = app.renderer.switched
        assert old != new
