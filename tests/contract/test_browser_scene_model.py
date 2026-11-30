"""Browser contract for a scene's model, in headless Microsoft Edge.

Post-S13 W37 removed identity hold through the IC-LoRA Ingredients and its per-scene switch to the official LTX
transformer (I8). An earlier build's Ingredients scene stays readable: this checks that such a scene (its session's
model and its opening's recipe written into the database the way that build left them) still opens with its notice in
the past tense, lists its model ids in the history, and that a new direction in it renders on this build's default
bundle with no model switch.

The app is the real one (real :class:`SceneRuntime`, coordinator, API and built ``web/dist``); every render goes through
the REAL GPU worker process in its test-only fake mode behind the real GPU client. ``SwitchingRenderer`` keeps the real
client's ``switch_to`` (post-S13 L1's per-cast switches use it), gated so a page can be seen while it switches; the
model-loading contract (``test_browser_model_loading.py``) builds on it.

Skips like ``test_browser_player.py``. ``IATDN_SHOTS_DIR=<folder>`` saves the screenshots.
"""

import importlib.util
import json
import threading
from pathlib import Path

import i_am_the_director_now.application.scene_model as scene_models
from i_am_the_director_now.application.runtime import SceneRuntime
from i_am_the_director_now.inference.client import GpuWorkerClient, WorkerConfig
from i_am_the_director_now.inference.worker import FAKE_ENV, REFERENCE_ADAPTER_ENV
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
OFFICIAL = "ltx25-distilled@0ff1c1a10000"  # the bundle an earlier build's Ingredients scene rendered on


class SwitchingRenderer(settings_mod.FakeWorkerRenderer):
    """The fake-mode worker behind a real GPU client; ``gate`` holds a switch until released."""

    def __init__(self, root: Path, media_root: Path, clip: Path) -> None:
        super().__init__(root, media_root, clip)
        self.client = GpuWorkerClient(
            WorkerConfig(allow_roots=(media_root,), cwd=root, ready_timeout_s=60.0, log_file=root / "gpu-worker.log",
                         extra_env=((FAKE_ENV, "1"),)),
            bundle_probe=lambda: player.GPU,
            variants={player.GPU: ((REFERENCE_ADAPTER_ENV, "0"),)},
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


def _as_an_earlier_ingredients_scene(runtime: SceneRuntime, epoch: int, revision: int) -> None:
    """Rewrite a scene's records as an earlier build's Ingredients scene left them (I7/I8 shapes)."""
    old = {"bundle_id": OFFICIAL, "model": "official", "ingredients": True, "wanted": True, "reason": None}
    assert runtime.store.set_scene_model(epoch, old)
    recipe = {**(runtime.store_record(revision).recipe or {}), "reference_mode": "ingredients", "identity_hold": True,
              "adapter": {"id": "ic-lora-ingredients", "sha256": "cd" * 32, "lora_strength": 1.0,
                          "method": "LTX-2.5 IC-LoRA Ingredients (reference sheet)"},
              "sheet": {"sha256": "ef" * 32, "key": "0" * 32, "version": "iatdn-sheet-v1", "width": 768,
                        "height": 448, "reused": False, "panels": [{"slot": 1, "kind": "face", "box": [0, 0, 10, 10]}]},
              "prompt_convention": "ingredients-two-part-v1"}  # fmt: skip
    with runtime.store._transaction() as db:
        db.execute("UPDATE scenes SET recipe_json = ?, gpu_bundle_id = ? WHERE revision = ?",
                   (json.dumps(recipe), OFFICIAL, revision))  # fmt: skip
    with runtime._lock:  # the scene's model as a launch of this build reads it (this rig's store lives in memory)
        runtime._scene_model = runtime._restored_scene_model()


def test_an_earlier_builds_ingredients_scene_opens_with_its_notice_and_renders_on_the_default_model(edge, clips,
                                                                                                     tmp_path) -> None:  # noqa: ANN001
    with App(tmp_path, clips) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": 1280, "height": 800})
        page.goto(app.base + "/")
        expect(page.get_by_test_id("status")).to_contain_text("Add a starting image")
        player._upload(page)
        opening = app.record(lambda r: r.kind == "literal_anchor")
        app.published(opening.revision)
        expect(page.get_by_test_id("scene-model")).to_have_count(0)  # this build's scene: no notice

        _as_an_earlier_ingredients_scene(app.runtime, opening.epoch, opening.revision)
        page.reload()
        notice = page.get_by_test_id("scene-model")
        expect(notice).to_have_attribute("data-model", "official")
        expect(notice).to_have_text(scene_models.OFFICIAL_NOTE)  # "... (since removed from the app) ..."
        page.evaluate("window.scrollTo(0, 0)")
        player._shot(page, "w37-01-earlier-ingredients-scene")

        page.get_by_test_id("history").locator("summary").first.click()
        ids = page.get_by_test_id("history-model-details").first
        ids.locator("summary").click()
        expect(ids).to_contain_text(f"Scene: {OFFICIAL}")
        player._shot(page, "w37-02-history-model")

        player._direct(page, "pours the wine")
        poured = app.record(lambda r: r.instruction == "pours the wine")
        app.published(poured.revision)
        sent = app.renderer.worker_requests[-1]  # what the worker process itself received
        assert sent["model_bundle_id"] == player.GPU and "reference_sheet" not in sent
        assert app.renderer.switched == [] and app.renderer.client.serving() == player.GPU
        done = app.runtime.wait_for_revision(poured.revision, TIMEOUT)
        assert done.recipe.get("reference_mode") != "ingredients" and "sheet" not in done.recipe
        assert app.runtime.store_record(opening.revision).recipe["reference_mode"] == "ingredients"  # kept as it was
        page.close()
