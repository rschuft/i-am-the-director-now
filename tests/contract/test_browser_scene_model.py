"""Browser contract for a scene's model, in headless Microsoft Edge.

Post-S13 W37 removed identity hold through the IC-LoRA Ingredients and its per-scene switch to the official LTX
transformer (I8); W48a removed the readers of the records such a scene left. This checks that a scene opens without a
model notice, lists its model ids in the history, and that a direction renders on the default bundle with no switch.

The app is the real one (real :class:`SceneRuntime`, coordinator, API and built ``web/dist``); every render goes through
the REAL GPU worker process in its test-only fake mode behind the real GPU client. ``SwitchingRenderer`` keeps the real
client's ``switch_to`` (post-S13 L1's per-cast switches use it), gated so a page can be seen while it switches; the
model-loading contract (``test_browser_model_loading.py``) builds on it.

Skips like ``test_browser_player.py``. ``IATDN_SHOTS_DIR=<folder>`` saves the screenshots.
"""

import importlib.util
import threading
from pathlib import Path

from i_am_the_director_now.application.runtime import SceneRuntime
from i_am_the_director_now.inference.client import GpuWorkerClient, WorkerConfig
from i_am_the_director_now.inference.worker import FAKE_ENV
from i_am_the_director_now.steering.prompts import PromptCatalog

_spec = importlib.util.spec_from_file_location("browser_settings", Path(__file__).with_name("test_browser_settings.py"))
settings_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(settings_mod)
player = settings_mod.player

pytestmark = player.pytestmark
edge = player.edge
clips = player.clips
expect = player.expect
REPO = Path(__file__).resolve().parents[2]
TIMEOUT = player.TIMEOUT


class SwitchingRenderer(settings_mod.FakeWorkerRenderer):
    """The fake-mode worker behind a real GPU client; ``gate`` holds a switch until released."""

    def __init__(self, root: Path, media_root: Path, clip: Path) -> None:
        super().__init__(root, media_root, clip)
        self.client = GpuWorkerClient(
            WorkerConfig(allow_roots=(media_root,), cwd=root, ready_timeout_s=60.0, log_file=root / "gpu-worker.log",
                         extra_env=((FAKE_ENV, "1"),)),
            bundle_probe=lambda: player.GPU,
            variants={player.GPU: ()},
        )  # fmt: skip
        self.gate: tuple[threading.Event, threading.Event] | None = None
        self.switched: list[tuple[int | None, int | None]] = []  # (old worker pid, new worker pid)

    def serving(self) -> str | None:
        return self.client.serving()

    def switch_to(self, bundle_id: str):  # noqa: ANN201
        if self.gate is not None:
            self.gate[0].set()
            assert self.gate[1].wait(TIMEOUT)
        before = self.client.status().worker_pid
        ready = self.client.switch_to(bundle_id)
        self.switched.append((before, ready.worker_pid))
        return ready


class App(settings_mod.App):
    def __init__(self, root: Path, clips_: list[Path]) -> None:
        super().__init__(root, clips_)
        self.renderer = SwitchingRenderer(root / "work", root / "work" / "media", clips_[0])

    def _factory(self, settings) -> SceneRuntime:  # noqa: ANN001
        prompts = PromptCatalog.open(settings.config_dir, REPO / "config" / "director.system.default.md")
        self.runtime = SceneRuntime(director=self.director, renderer=self.renderer, media=self.media,
                                    gpu_bundle_id=player.GPU, prompts=prompts)  # fmt: skip
        return self.runtime


def test_a_scene_opens_without_a_model_notice_and_renders_on_the_default_model(edge, clips, tmp_path) -> None:  # noqa: ANN001
    """W48a removed the readers of an earlier build's Ingredients scene: a scene shows no model notice, its history lists
    the scene's model ids, and a direction renders on the default bundle with no model switch."""
    with App(tmp_path, clips) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": 1280, "height": 800})
        page.goto(app.base + "/")
        expect(page.get_by_test_id("status")).to_contain_text("Add a starting image")
        player._upload(page)
        opening = app.record(lambda r: r.kind == "literal_anchor")
        app.published(opening.revision)
        expect(page.get_by_test_id("scene-model")).to_have_count(0)
        page.reload()
        expect(page.get_by_test_id("scene-model")).to_have_count(0)

        page.get_by_test_id("history").locator("summary").first.click()
        ids = page.get_by_test_id("history-model-details").first
        ids.locator("summary").click()
        expect(ids).to_contain_text(f"Scene: {player.GPU}")
        player._shot(page, "w48a-01-history-model")

        player._direct(page, "pours the wine")
        poured = app.record(lambda r: r.instruction == "pours the wine")
        app.published(poured.revision)
        sent = app.renderer.worker_requests[-1]  # what the worker process itself received
        assert sent["model_bundle_id"] == player.GPU and "references" not in sent
        assert app.renderer.switched == [] and app.renderer.client.serving() == player.GPU
        page.close()
