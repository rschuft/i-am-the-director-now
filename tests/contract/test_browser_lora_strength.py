"""Browser contract for the LoRA strength controls (W12), in headless Microsoft Edge.

The Owner's decision of 2026-11-27: "I need the strength to be adjustable in the app, not with flat files." Every LoRA
in Settings > Models (video and image) and each Cast actor's LoRA has a slider, a number box (-2..2, step 0.05) and
"Reset"; the control says where the value comes from ("from the LoRA's file" / "default" / "set here") and that a video
LoRA's change reloads the video model at the next segment.

The app is the real one (real SceneRuntime, API, cast library and built ``web/dist``) with the player tests' clip
renderer, and real model selections over synthetic tiny model files in a scratch clone (two identity LoRAs: ``look``,
whose manifest.toml says 0.8, given to the actor Anna; ``plain``, whose manifest gives none; the image models with
their camera-angle LoRA). Skips like ``test_browser_player.py``. ``IATDN_SHOTS_DIR=<folder>`` saves the screenshots.
"""

import importlib.util
from pathlib import Path

import pytest

from i_am_the_director_now.cast.library import CastLibrary
from i_am_the_director_now.domain.models_in_use import ModelsContext
from i_am_the_director_now.domain.runtime import GpuSelection, SceneRuntime, identity_hold_options
from i_am_the_director_now.domain.runtime_bundles import actor_lora_pairs, identity_loras_of, video_selection_picks
from i_am_the_director_now.models import picks as model_picks
from i_am_the_director_now.models.resolver import select_bundle
from i_am_the_director_now.persistence.store import MediaRoots, SqliteSceneStore
from i_am_the_director_now.steering.prompts import PromptCatalog

_spec = importlib.util.spec_from_file_location("browser_models", Path(__file__).with_name("test_browser_models.py"))
models_tests = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(models_tests)
player = models_tests.player

pytestmark = player.pytestmark
edge = player.edge
clips = player.clips
expect = player.expect
TIMEOUT = player.TIMEOUT
REPO = Path(__file__).resolve().parents[2]
NO_STRENGTH = 'base_model = "LTX-2.5 distilled"\nkind = "identity"\ntrigger = "ohwx"\n'


@pytest.fixture
def lora_structures(monkeypatch):  # noqa: ANN001, ANN201
    """The LoRA tests' tiny transformer and connector metadata (``tests/unit/test_lora_slot.py``)."""
    import i_am_the_director_now.models.lora as ml
    import i_am_the_director_now.models.overrides as ov
    from tests.unit import test_model_overrides as tmo
    from tests.unit.test_lora_slot import CONNECTOR_CONFIG, TRANSFORMER

    monkeypatch.setitem(tmo.STRUCTURES, "transformer", TRANSFORMER)
    monkeypatch.delenv(ml.LORA_DIR_ENV, raising=False)
    monkeypatch.delenv(ov.DISABLE_ENV, raising=False)
    write = tmo.write_safetensors
    monkeypatch.setattr(tmo, "write_safetensors", lambda path, tensors, fill=0, metadata=None: write(
        path, tensors, fill, metadata or CONNECTOR_CONFIG))  # fmt: skip


class App(models_tests.App):
    """Settings > Models over real selections with two actor LoRAs, and a real cast in which Anna has ``look``."""

    def __init__(self, root: Path, clips_: list[Path]) -> None:
        from tests.unit.test_lora_slot import add_lora

        super().__init__(root, clips_)
        add_lora(self.site, "look", strength=0.8)
        add_lora(self.site, "plain", manifest=NO_STRENGTH)
        self.cast_root = root / "cast"

    def _factory(self, settings) -> SceneRuntime:  # noqa: ANN001
        from tests.contract.test_browser_cast import Captioner, _detector

        store = SqliteSceneStore.open(Path(settings.repo_root) / "state.sqlite3", MediaRoots.of(self.media, self.cast_root))
        models = self.site.settings
        cast = CastLibrary(self.cast_root, store, detector=_detector(), captioner=Captioner())

        def stored() -> dict[str, str]:
            return model_picks.normalized(store.load_preferences().get(model_picks.PREFERENCE_KEY))

        def actors() -> list[tuple[str, str]]:
            return actor_lora_pairs(store)

        def reselect(picks: dict[str, str] | None = None) -> GpuSelection:  # as start_scene_runtime does
            chosen = video_selection_picks(stored(), actors()) if picks is None else picks
            again = select_bundle(models, "ltx", picks=chosen)
            options = identity_hold_options(models, again, frozenset(), chosen)
            return GpuSelection(again.bundle_id, identity_loras_of(again), options, None, chosen, dict(options.bundles))

        launch = reselect()
        actor_id = cast.create_actor("Anna")["actor_id"]
        cast.update_actor(actor_id, lora="look", loaded=[x.id for x in launch.identity_loras])
        self.actor_id = actor_id
        prompts = PromptCatalog.open(settings.config_dir, REPO / "config" / "director.system.default.md")
        self.runtime = SceneRuntime(director=player.FakeDirector(), renderer=self.renderer, media=self.media,
                                    gpu_bundle_id=launch.bundle_id, store=store, reselect=reselect, prompts=prompts,
                                    cast=cast, identity_loras=launch.identity_loras,
                                    **launch.hold.runtime_kwargs())  # fmt: skip
        self.runtime.models_context = ModelsContext(
            models, frozenset(), stored, lambda p: store.save_preferences({model_picks.PREFERENCE_KEY: p}),
            select_bundle(models, "director", picks={}), None, dict(launch.bundles), launch.bundle_id, dict(launch.picks),
            reselect, actor_loras=actors)  # fmt: skip
        return self.runtime


def _settled(page) -> None:  # noqa: ANN001
    page.wait_for_function("document.getAnimations().length === 0")


def test_settings_models_offers_a_strength_control_for_every_lora(edge, clips, tmp_path, lora_structures) -> None:  # noqa: ANN001, ARG001
    with App(tmp_path, clips) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": 1280, "height": 1000})
        page.goto(app.base + "/")
        section = models_tests._open_models(page)
        look = section.get_by_test_id("model-lora:look-strength")
        plain = section.get_by_test_id("model-lora:plain-strength")
        expect(look.get_by_test_id("model-lora:look-strength-line")).to_have_text("Strength 0.80 · from the LoRA's file")
        expect(plain.get_by_test_id("model-lora:plain-strength-line")).to_have_text("Strength 1.00 · default")
        expect(plain.get_by_test_id("model-lora:plain-strength-note")).to_contain_text(
            "Changing it reloads the video model at the next segment, so that segment starts later.")
        slider = plain.get_by_test_id("model-lora:plain-strength-slider")
        expect(slider).to_have_attribute("min", "-2")
        expect(slider).to_have_attribute("max", "2")
        expect(slider).to_have_attribute("step", "0.05")
        expect(plain.get_by_test_id("model-lora:plain-strength-reset")).to_have_count(0)

        # The number box: typed, clamped by the page, stored by the app; Reset appears.
        number = plain.get_by_test_id("model-lora:plain-strength-number")
        number.fill("1.35")
        number.press("Enter")
        expect(plain.get_by_test_id("model-lora:plain-strength-line")).to_have_text("Strength 1.35 · set here")
        expect(plain).to_have_attribute("data-source", "app")
        assert app.runtime.model_picks()["lora-strength:ltx-2.5:plain"] == "1.35"
        # The slider: one step up with the keyboard.
        slider.focus()
        slider.press("ArrowRight")
        expect(plain.get_by_test_id("model-lora:plain-strength-line")).to_have_text("Strength 1.40 · set here")
        expect(plain.get_by_test_id("model-lora:plain-strength-number")).to_have_value("1.40")
        page.wait_for_function("document.querySelector('[data-testid=\"model-lora:plain-strength-number\"]')"
                               ".disabled === false")  # fmt: skip
        assert abs(float(app.runtime.model_picks()["lora-strength:ltx-2.5:plain"]) - 1.4) < 1e-9
        # Anna's LoRA: kept by actor (the same value as on her card).
        expect(look).to_have_attribute("data-source", "file")
        plain.scroll_into_view_if_needed()
        _settled(page)
        player._shot(page, "w12-01-settings-video-loras")

        plain.get_by_test_id("model-lora:plain-strength-reset").click()
        expect(plain.get_by_test_id("model-lora:plain-strength-line")).to_have_text("Strength 1.00 · default")
        expect(plain.get_by_test_id("model-lora:plain-strength-reset")).to_have_count(0)
        assert "lora-strength:ltx-2.5:plain" not in app.runtime.model_picks()
        number = plain.get_by_test_id("model-lora:plain-strength-number")
        number.fill("7")
        number.press("Enter")  # clamped into the range
        expect(plain.get_by_test_id("model-lora:plain-strength-line")).to_have_text("Strength 2.00 · set here")
        number = plain.get_by_test_id("model-lora:plain-strength-number")
        number.fill("")  # a number box takes no letters; an empty one is refused
        number.press("Enter")
        expect(plain).to_contain_text("Type a number from -2 to 2.")
        assert app.runtime.model_picks()["lora-strength:ltx-2.5:plain"] == "2.0"

        # The image LoRAs: their own controls (a change applies at the next image job).
        section.get_by_test_id("models-tab-image").click()
        angles = section.get_by_test_id("model-lora-on:qwen-image-edit-2511:qwen-angles-strength")
        expect(angles.get_by_test_id("model-lora-on:qwen-image-edit-2511:qwen-angles-strength-note")).to_contain_text(
            "A change applies from the next image job")
        number = angles.get_by_test_id("model-lora-on:qwen-image-edit-2511:qwen-angles-strength-number")
        number.fill("0.6")
        number.press("Enter")
        expect(angles.get_by_test_id("model-lora-on:qwen-image-edit-2511:qwen-angles-strength-line")).to_have_text(
            "Strength 0.60 · set here")
        assert app.runtime.model_picks()["lora-strength:qwen-image-edit-2511:qwen-angles"] == "0.6"
        angles.scroll_into_view_if_needed()
        _settled(page)
        player._shot(page, "w12-02-settings-image-loras")
        page.close()


def test_an_actors_card_shows_the_strength_of_the_actors_lora_kept_by_actor(edge, clips, tmp_path, lora_structures) -> None:  # noqa: ANN001, ARG001
    with App(tmp_path, clips) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": 1400, "height": 1100})
        page.goto(app.base + "/")
        expect(page.get_by_test_id("seed-panel")).to_be_visible()
        page.get_by_test_id("cast-open").click()
        card = page.get_by_test_id("actor-lora-strength")
        expect(card.get_by_test_id("actor-lora-strength-line")).to_have_text("Strength 0.80 · from the LoRA's file")
        expect(page.get_by_test_id("actor-lora-strength-row")).to_contain_text("LoRA look")
        number = card.get_by_test_id("actor-lora-strength-number")
        number.fill("1.6")
        number.press("Enter")
        expect(card.get_by_test_id("actor-lora-strength-line")).to_have_text("Strength 1.60 · set here")
        assert app.runtime.model_picks() == {f"actor-strength:{app.actor_id}": "1.6"}
        assert {x.id: x.strength for x in app.runtime.identity_loras} == {"look": 1.6, "plain": 1.0}
        card.scroll_into_view_if_needed()
        _settled(page)
        player._shot(page, "w12-03-cast-actor-card")
        page.get_by_test_id("cast-close").click()

        # The same value in Settings > Models, on Anna's LoRA row (the same key).
        section = models_tests._open_models(page)
        look = section.get_by_test_id("model-lora:look-strength")
        expect(look.get_by_test_id("model-lora:look-strength-line")).to_have_text("Strength 1.60 · set here")
        look.get_by_test_id("model-lora:look-strength-reset").click()
        expect(look.get_by_test_id("model-lora:look-strength-line")).to_have_text("Strength 0.80 · from the LoRA's file")
        assert app.runtime.model_picks() == {}
        page.close()
