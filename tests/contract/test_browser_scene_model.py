"""Browser contract for the per-scene GPU bundle (post-S13 I8), in headless Microsoft Edge.

The app is the real one (real :class:`SceneRuntime`, coordinator, API and built ``web/dist``); every render goes through
the REAL GPU worker process in its test-only fake mode, and the switch to an Ingredients scene's official bundle is the
real GPU client's ``switch_to`` (the worker process is stopped and one for the other bundle is started), held at a gate
so the page can be seen while it switches.

Checked: a default scene renders on the default bundle with no notice; with Ingredients chosen, the next scene's first
render shows "switching model…" in the progress bar while the worker switches, then renders on the official bundle
(the worker process itself received the reference sheet) and the scene says it renders on the official transformer;
the history names the scene's bundle on its opening; when the official transformer does not verify, the next scene
starts on the default model and says why. Post-S13 W1: choosing Ingredients switches the idle worker early for the next
scene, so the "switching model…" step is seen when a direction in the current default scene switches it back.

Skips like ``test_browser_player.py``. ``IATDN_SHOTS_DIR=<folder>`` saves the screenshots.
"""

import importlib.util
import threading
from pathlib import Path

import i_am_the_director_now.domain.scene_model as scene_models
from i_am_the_director_now.domain.runtime import SceneRuntime
from i_am_the_director_now.inference.client import GpuWorkerClient, WorkerConfig
from i_am_the_director_now.inference.fake_pipeline import FAKE_SHEET_ENV
from i_am_the_director_now.inference.worker import FAKE_ENV, HOLD_ENV_INGREDIENTS, REFERENCE_ADAPTER_ENV
from i_am_the_director_now.models.reference_sheet import ReferenceSheetInfo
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
OFFICIAL = "ltx25-distilled@0ff1c1a10000"
SHEET = ReferenceSheetInfo(id="ic-lora-ingredients", sha256="cd" * 32,
                           ref="overrides/lora/ic-lora-ingredients/ingredients.safetensors",
                           method="LTX-2.5 IC-LoRA Ingredients (reference sheet)", strength=1.0)  # fmt: skip


class SwitchingRenderer(settings_mod.FakeWorkerRenderer):
    """The fake-mode worker behind a GPU client with the two scene bundles; ``gate`` holds a switch until released."""

    def __init__(self, root: Path, media_root: Path, clip: Path) -> None:
        super().__init__(root, media_root, clip)
        self.client = GpuWorkerClient(
            WorkerConfig(allow_roots=(media_root,), cwd=root, ready_timeout_s=60.0, log_file=root / "gpu-worker.log",
                         extra_env=((FAKE_ENV, "1"),)),
            bundle_probe=lambda: player.GPU,
            variants={player.GPU: ((REFERENCE_ADAPTER_ENV, "0"),),
                      OFFICIAL: ((REFERENCE_ADAPTER_ENV, HOLD_ENV_INGREDIENTS), (FAKE_SHEET_ENV, f"{SHEET.id}@{SHEET.sha256}"))},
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
                                    gpu_bundle_id=player.GPU, prompts=prompts, reference_sheet=SHEET,
                                    hold_bundles={False: player.GPU, "ingredients": OFFICIAL})  # fmt: skip
        return self.runtime


def _new_scene(page) -> None:  # noqa: ANN001
    page.get_by_role("button", name="New scene").click()  # W6: was "Add image"
    player._upload(page)  # image only: A0 is the upload, nothing renders until the first direction


def test_an_ingredients_scene_switches_the_model_with_a_notice_and_records_it(edge, clips, tmp_path) -> None:  # noqa: ANN001
    with App(tmp_path, clips) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": 1280, "height": 800})
        page.goto(app.base + "/")
        expect(page.get_by_test_id("status")).to_contain_text("Add a starting image")

        # A default scene: the worker starts on the default bundle; no notice.
        player._upload(page)
        app.published(app.record(lambda r: r.kind == "literal_anchor").revision)
        player._direct(page, "pours the wine")
        app.published(app.record(lambda r: r.instruction == "pours the wine").revision)
        expect(page.get_by_test_id("scene-model")).to_have_count(0)
        assert app.renderer.client.serving() == player.GPU and app.renderer.switched == []

        # Ingredients chosen: it waits for the next scene. Post-S13 W1: the idle worker switches early for it, so a
        # direction in this default scene switches it back inside its render ("switching model…").
        app.runtime.set_identity_hold(True, "ingredients")
        app.runtime.wait_prepared(TIMEOUT)
        assert app.renderer.client.serving() == OFFICIAL and len(app.renderer.switched) == 1
        app.renderer.gate = (threading.Event(), threading.Event())
        player._direct(page, "smiles at the camera")
        assert app.renderer.gate[0].wait(TIMEOUT)  # the GPU lane is in the switch now
        expect(page.get_by_test_id("progress-label")).to_have_text("Action · switching model…")
        page.evaluate("window.scrollTo(0, 0)")  # the progress bar is in the header
        player._shot(page, "i8-01-switching-model")
        app.renderer.gate[1].set()
        back = app.record(lambda r: r.instruction == "smiles at the camera")
        app.published(back.revision)
        app.renderer.gate = None
        assert app.renderer.client.serving() == player.GPU and app.renderer.worker_requests[-1]["model_bundle_id"] == player.GPU

        # The next scene: on the official bundle (switched early when its panel opened, or by its first render).
        _new_scene(page)
        epoch = app.record(lambda r: r.kind == "literal_anchor" and r.epoch == 2).epoch
        app.published(app.record(lambda r: r.epoch == epoch).revision)
        expect(page.get_by_test_id("scene-model")).to_have_attribute("data-model", "official")
        expect(page.get_by_test_id("scene-model")).to_have_text(scene_models.OFFICIAL_NOTE)
        player._direct(page, "nods slowly")
        held = app.record(lambda r: r.instruction == "nods slowly")
        app.published(held.revision)
        assert len(app.renderer.switched) == 3 and app.renderer.client.serving() == OFFICIAL
        assert all(old != new for old, new in app.renderer.switched)
        sent = app.renderer.worker_requests[-1]  # what the worker process itself received
        assert sent["model_bundle_id"] == OFFICIAL and sent["reference_sheet"]["lora"]["id"] == SHEET.id
        expect(page.get_by_test_id("status")).to_contain_text("Ready")
        player._shot(page, "i8-02-official-scene")

        page.get_by_test_id("history").locator("summary").first.click()
        # W26: this rig selects no models, so its scenes' records list no overrides (as an earlier build's): no model
        # line (the line's words: web/src/sceneModelRules.test.ts); the ids stay under Model ids (W4).
        expect(page.get_by_test_id("history-model")).to_have_count(0)
        ids = page.get_by_test_id("history-model-details").first
        ids.locator("summary").click()
        expect(ids).to_contain_text(f"Scene: {OFFICIAL}")
        player._shot(page, "i8-03-history-model")

        # The official transformer stops verifying: the next scene starts on the default model and says why.
        app.runtime._official_check = lambda bundle_id: scene_models.CHANGED
        _new_scene(page)
        app.published(app.record(lambda r: r.kind == "literal_anchor" and r.epoch == 3).revision)
        notice = page.get_by_test_id("scene-model")
        expect(notice).to_have_attribute("data-model", "default")
        expect(notice).to_contain_text("Ingredients is off for this scene: the official LTX model files changed")
        player._shot(page, "i8-04-released")
        player._direct(page, "waves")
        waved = app.record(lambda r: r.instruction == "waves")
        app.published(waved.revision)
        assert app.renderer.worker_requests[-1]["model_bundle_id"] == player.GPU
        assert "reference_sheet" not in app.renderer.worker_requests[-1]
