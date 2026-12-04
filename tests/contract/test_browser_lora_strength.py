"""Browser contract for the LoRA strength controls (W12), in headless Microsoft Edge.

The Owner's decision of 2026-11-27: "I need the strength to be adjustable in the app, not with flat files." Every LoRA
in Settings > Models (video and image) and each Cast actor's LoRA has one number field (W12b: -10..10, up to 3 decimals,
saved on Enter or when it loses focus; a refused entry shows a message and is not saved) and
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
from i_am_the_director_now.application.models_in_use import ModelsContext
from i_am_the_director_now.application.runtime import GpuSelection, SceneRuntime, bundle_options
from i_am_the_director_now.application.runtime_bundles import actor_lora_pairs, identity_loras_of, video_selection_picks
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
            options = bundle_options(again, chosen)
            return GpuSelection(again.bundle_id, identity_loras_of(again), options, None, chosen, dict(options.bundles))

        launch = reselect()
        actor_id = cast.create_actor("Anna")["actor_id"]
        cast.update_actor(actor_id, lora="look", loaded=[x.id for x in launch.identity_loras])
        self.actor_id = actor_id
        prompts = PromptCatalog.open(settings.config_dir, REPO / "config" / "director.system.default.md")
        self.runtime = SceneRuntime(director=player.FakeDirector(), renderer=self.renderer, media=self.media,
                                    gpu_bundle_id=launch.bundle_id, store=store, reselect=reselect, prompts=prompts,
                                    cast=cast, identity_loras=launch.identity_loras,
                                    **launch.options.runtime_kwargs())  # fmt: skip
        self.runtime.models_context = ModelsContext(
            models, frozenset(), stored, lambda p: store.save_preferences({model_picks.PREFERENCE_KEY: p}),
            select_bundle(models, "director", picks={}), None, dict(launch.bundles), launch.bundle_id, dict(launch.picks),
            reselect, actor_loras=actors)  # fmt: skip
        return self.runtime


def _settled(page) -> None:  # noqa: ANN001
    page.wait_for_function("() => document.getAnimations().length === 0")



PROBLEM = "Type a number from -10 to 10, with up to 3 decimals."
PLAIN = "lora-strength:ltx-2.5:plain"


def _type(field, text: str, *, then: str) -> None:  # noqa: ANN001
    """Type ``text`` into the strength field as the Owner does (key by key), then save with Enter or by leaving it."""
    field.click()
    field.press("Control+A")
    field.press_sequentially(text)
    if then == "enter":
        field.press("Enter")
    else:
        field.press("Tab")  # the field loses focus


def _stored(page, app, key: str, expected: str | None) -> None:  # noqa: ANN001
    """Wait (with a deadline) until the app has stored ``expected`` for ``key`` (None: no value), then for the field to
    be enabled again (it is disabled while a change is being saved)."""
    deadline = TIMEOUT * 1000
    while app.runtime.model_picks().get(key) != expected and deadline > 0:
        page.wait_for_timeout(25)  # polls the stored value: the save is the page's own request
        deadline -= 25
    assert app.runtime.model_picks().get(key) == expected, (key, app.runtime.model_picks())
    page.wait_for_function("() => [...document.querySelectorAll('.lora-strength input')].every(x => !x.disabled)")


def test_settings_models_offers_a_strength_field_for_every_lora(edge, clips, tmp_path, lora_structures) -> None:  # noqa: ANN001, ARG001
    with App(tmp_path, clips) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": 1280, "height": 1000})
        page.goto(app.base + "/")
        section = models_tests._open_models(page)
        look = section.get_by_test_id("model-lora:look-strength")
        plain = section.get_by_test_id("model-lora:plain-strength")
        expect(look.get_by_test_id("model-lora:look-strength-number")).to_have_value("0.80")
        expect(look.get_by_test_id("model-lora:look-strength-source")).to_have_text("from the LoRA's file")
        number = plain.get_by_test_id("model-lora:plain-strength-number")
        expect(number).to_have_value("1.00")  # a LoRA with no value of its own
        expect(plain.get_by_test_id("model-lora:plain-strength-source")).to_have_text("default")
        # #76: what a change does is said once for the actor LoRAs, not again in each row.
        expect(plain.get_by_test_id("model-lora:plain-strength-note")).to_have_count(0)
        expect(section.get_by_test_id("models-video-actor-loras-note")).to_have_text(
            "Changing a strength reloads the video model at the next segment, so that segment starts later; a render "
            "already running keeps its strength.")  # fmt: skip
        expect(section.get_by_text("reloads the video model at the next segment")).to_have_count(1)
        expect(section.locator("input[type=range]")).to_have_count(0)  # W12b: no slider
        expect(plain.locator("input")).to_have_count(1)
        expect(plain.get_by_test_id("model-lora:plain-strength-reset")).to_have_count(0)

        # Enter saves: 3 decimals stored and shown exactly; Reset appears.
        _type(number, "0.097", then="enter")
        expect(plain).to_have_attribute("data-source", "app")
        expect(number).to_have_value("0.097")
        expect(plain.get_by_test_id("model-lora:plain-strength-source")).to_have_text("set here")
        _stored(page, app, PLAIN, "0.097")
        # Leaving the field saves too; beyond 2 needs no switch and shows no warning.
        _type(number, "-7.5", then="blur")
        expect(number).to_have_value("-7.50")
        _stored(page, app, PLAIN, "-7.5")
        expect(plain).not_to_contain_text("±")
        # Refused entries: a short message, nothing stored, the typed text left as it was (never clamped).
        for bad in ("10.5", "-10.001", "abc"):
            _type(number, bad, then="enter")
            expect(plain.get_by_test_id("model-lora:plain-strength-problem")).to_have_text(PROBLEM)
            expect(number).to_have_value(bad)
            assert app.runtime.model_picks()[PLAIN] == "-7.5", bad
        _type(number, "10", then="enter")
        expect(number).to_have_value("10.00")
        expect(plain.get_by_test_id("model-lora:plain-strength-problem")).to_have_count(0)
        _stored(page, app, PLAIN, "10.0")
        expect(look).to_have_attribute("data-source", "file")
        _type(look.get_by_test_id("model-lora:look-strength-number"), "abc", then="blur")  # shown, as refused
        expect(look.get_by_test_id("model-lora:look-strength-problem")).to_have_text(PROBLEM)
        plain.scroll_into_view_if_needed()
        _settled(page)
        player._shot(page, "w12b-01-settings-video-loras")

        # Reset: back to the default, 1.00.
        plain.get_by_test_id("model-lora:plain-strength-reset").click()
        expect(number).to_have_value("1.00")
        expect(plain.get_by_test_id("model-lora:plain-strength-source")).to_have_text("default")
        expect(plain.get_by_test_id("model-lora:plain-strength-reset")).to_have_count(0)
        _stored(page, app, PLAIN, None)

        # The image LoRAs: their own fields (a change applies at the next image job).
        section.get_by_test_id("models-tab-image").click()
        angles = section.get_by_test_id("model-lora-on:flux2-klein-4b:style-strength")
        # W39: the note once under the panel, not per LoRA; no source word in the compact field
        expect(angles.get_by_test_id("model-lora-on:flux2-klein-4b:style-strength-note")).to_have_count(0)
        expect(section.get_by_test_id("models-group-image-strength-note")).to_contain_text(
            "A change applies from the next image job")
        number = angles.get_by_test_id("model-lora-on:flux2-klein-4b:style-strength-number")
        _type(number, "0.6", then="enter")
        expect(angles).to_have_attribute("data-source", "app")  # W39: compact (no source word)
        expect(number).to_have_value("0.60")
        _stored(page, app, "lora-strength:flux2-klein-4b:style", "0.6")
        angles.scroll_into_view_if_needed()
        _settled(page)
        player._shot(page, "w12b-02-settings-image-loras")
        page.close()


def test_an_actors_card_shows_the_strength_of_the_actors_lora_kept_by_actor(edge, clips, tmp_path, lora_structures) -> None:  # noqa: ANN001, ARG001
    with App(tmp_path, clips) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": 1400, "height": 1100})
        page.goto(app.base + "/")
        expect(page.get_by_test_id("seed-panel")).to_be_visible()
        page.get_by_test_id("cast-open").click()
        card = page.get_by_test_id("actor-lora-strength")
        number = card.get_by_test_id("actor-lora-strength-number")
        expect(number).to_have_value("0.80")
        expect(card.get_by_test_id("actor-lora-strength-source")).to_have_text("from the LoRA's file")
        expect(page.get_by_test_id("actor-lora-strength-row")).to_contain_text("LoRA look")
        expect(card.locator("input[type=range]")).to_have_count(0)
        _type(number, "1.6", then="blur")
        expect(card.get_by_test_id("actor-lora-strength-source")).to_have_text("set here")
        expect(number).to_have_value("1.60")
        assert app.runtime.model_picks() == {f"actor-strength:{app.actor_id}": "1.6"}
        assert {x.id: x.strength for x in app.runtime.identity_loras} == {"look": 1.6, "plain": 1.0}
        _stored(page, app, f"actor-strength:{app.actor_id}", "1.6")
        _type(number, "-10.001", then="enter")
        expect(card.get_by_test_id("actor-lora-strength-problem")).to_have_text(PROBLEM)
        assert app.runtime.model_picks() == {f"actor-strength:{app.actor_id}": "1.6"}
        _type(number, "9.125", then="enter")
        expect(number).to_have_value("9.125")
        expect(card.get_by_test_id("actor-lora-strength-problem")).to_have_count(0)
        _stored(page, app, f"actor-strength:{app.actor_id}", "9.125")
        assert app.runtime.model_picks() == {f"actor-strength:{app.actor_id}": "9.125"}
        assert {x.id: x.strength for x in app.runtime.identity_loras} == {"look": 9.125, "plain": 1.0}
        card.scroll_into_view_if_needed()
        _settled(page)
        player._shot(page, "w12b-03-cast-actor-card")
        page.get_by_test_id("cast-close").click()

        # The same value in Settings > Models, on Anna's LoRA row (the same key).
        section = models_tests._open_models(page)
        look = section.get_by_test_id("model-lora:look-strength")
        expect(look.get_by_test_id("model-lora:look-strength-number")).to_have_value("9.125")
        look.get_by_test_id("model-lora:look-strength-reset").click()
        expect(look.get_by_test_id("model-lora:look-strength-number")).to_have_value("0.80")
        expect(look.get_by_test_id("model-lora:look-strength-source")).to_have_text("from the LoRA's file")
        assert app.runtime.model_picks() == {}
        page.close()
