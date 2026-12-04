"""Browser walkthrough of an actor's picture LoRA strength (W87 slice 3), in headless Microsoft Edge.

The user's task: an actor has a picture LoRA (FLUX.2 [klein]) beside the video one; the user wants the actor's look in
Generate and keyframe edits stronger or weaker, so he sets its strength where he sets the video strength: on the
actor's card in the Cast, and in Settings > Models (the Image tab's "Actors' picture LoRAs"). One plain number field
each, kept by actor, with Reset; nothing else on the card changes.

The app is ``test_browser_lora_strength``'s (real SceneRuntime, API, cast library and built ``web/dist`` over tiny
synthetic model files), with a picture LoRA file of the fictional actor Anna in the place the trainer exports to and
bound to her. Checked at 1280 and 390 pixels wide. ``IATDN_SHOTS_DIR=<folder>`` saves the screenshots.
"""

import importlib.util
from pathlib import Path

import pytest

from i_am_the_director_now.application.runtime_bundles import actor_picture_members
from i_am_the_director_now.models import picks as model_picks

_spec = importlib.util.spec_from_file_location("browser_lora_strength",
                                               Path(__file__).with_name("test_browser_lora_strength.py"))  # fmt: skip
strength_tests = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(strength_tests)
_unit = importlib.util.spec_from_file_location("picture_lora_fixtures",
                                               Path(__file__).parents[1] / "unit" / "imagegen_fakes.py")  # fmt: skip
fakes = importlib.util.module_from_spec(_unit)
_unit.loader.exec_module(fakes)

player = strength_tests.player
models_tests = strength_tests.models_tests
pytestmark = player.pytestmark
edge = player.edge
clips = player.clips
expect = player.expect
lora_structures = strength_tests.lora_structures
LORA = "anna-pic-1"


def picture_lora(trained: Path, lora_id: str, actor_id: str) -> Path:
    """A picture LoRA as the export writes it, for the tiny klein of ``imagegen_fakes`` (1 block, width 8)."""
    tensors = {}
    for module, out in (("single_transformer_blocks.0.attn.to_qkv_mlp_proj", 24), ("transformer_blocks.0.attn.to_q", 8)):
        tensors[f"transformer.{module}.lora_A.weight"] = ("BF16", (2, 8))
        tensors[f"transformer.{module}.lora_B.weight"] = ("BF16", (out, 2))
    meta = {"iatdn.kind": "identity", "iatdn.actor_id": actor_id, "iatdn.trigger": "annx woman",
            "iatdn.family": "flux2-klein", "iatdn.transformer_blocks": "1", "iatdn.transformer_width": "8"}  # fmt: skip
    return fakes.write_safetensors(trained / lora_id / f"{lora_id}.safetensors", tensors, meta)


class App(strength_tests.App):
    """Anna has the video LoRA ``look`` and the picture LoRA ``anna-pic-1``."""

    def _factory(self, settings):  # noqa: ANN001, ANN202
        runtime = super()._factory(settings)
        picture_lora(self.site.settings.trained_picture_lora_dir, LORA, self.actor_id)
        runtime.cast.bind_picture_lora(self.actor_id, LORA)
        runtime.models_context.actor_pictures = lambda: actor_picture_members(runtime.store)
        return runtime


def _settled(page) -> None:  # noqa: ANN001
    page.wait_for_function("() => document.getAnimations().every(a => a.effect?.getTiming().iterations === Infinity)")


@pytest.mark.parametrize("width", [1280, 390])
def test_an_actors_picture_lora_strength_is_set_on_the_card_and_in_settings(edge, clips, tmp_path, lora_structures,
                                                                           width) -> None:  # noqa: ANN001, ARG001
    key = None
    with App(tmp_path, clips) as app:
        key = model_picks.picture_strength_key(app.actor_id)
        page = edge.new_page()
        page.set_viewport_size({"width": width, "height": 900})
        page.goto(app.base + "/")
        expect(page.get_by_test_id("seed-panel")).to_be_visible()
        page.get_by_test_id("cast-open").click()

        # The card: the picture LoRA's own field right under the video LoRA's, the same control.
        row = page.get_by_test_id("actor-picture-strength-row")
        expect(row).to_contain_text(f"Picture LoRA {LORA}")
        expect(page.get_by_test_id("actor-lora-strength-row")).to_contain_text("LoRA look")
        card = page.get_by_test_id("actor-picture-strength")
        number = card.get_by_test_id("actor-picture-strength-number")
        expect(number).to_have_value("1.00")
        expect(card.get_by_test_id("actor-picture-strength-source")).to_have_text("default")
        expect(card.locator("input")).to_have_count(1)
        strength_tests._type(number, "0.65", then="enter")
        expect(card.get_by_test_id("actor-picture-strength-source")).to_have_text("set here")
        expect(number).to_have_value("0.65")
        expect(card).to_be_in_viewport(ratio=0.99)  # where the user typed it, without a scroll
        strength_tests._stored(page, app, key, "0.65")
        assert app.runtime.model_picks() == {key: "0.65"}  # the video LoRA's strength is untouched
        strength_tests._type(number, "12", then="enter")  # refused, never clamped
        expect(card.get_by_test_id("actor-picture-strength-problem")).to_have_text(strength_tests.PROBLEM)
        assert app.runtime.model_picks() == {key: "0.65"}
        strength_tests._type(number, "0.65", then="enter")
        expect(card.get_by_test_id("actor-picture-strength-problem")).to_have_count(0)
        _settled(page)
        player._shot(page, f"w87-03-cast-card-picture-strength-{width}")
        page.get_by_test_id("cast-close").click()

        # Settings > Models, the Image tab: the same value, under the actors' picture LoRAs' heading.
        section = models_tests._open_models(page, "image")
        pictures = section.get_by_test_id("models-group-image-actor-pictures")
        expect(pictures).to_contain_text("Actors' picture LoRAs")
        expect(pictures.get_by_test_id("models-group-image-actor-pictures-note")).to_contain_text(
            "fused only into the pictures that actor is in")
        line = pictures.get_by_test_id(f"model-lora:picture:{LORA}")
        expect(line).to_contain_text(f"Picture LoRA {LORA} (Anna's), trigger 'annx woman'")
        field = pictures.get_by_test_id(f"model-lora:picture:{LORA}-strength-number")
        expect(field).to_have_value("0.65")
        expect(pictures.get_by_test_id(f"model-lora:picture:{LORA}-strength-source")).to_have_text("set here")
        # #76: what a strength change does is said once in the tab (after the picture LoRAs), not again in their rows.
        expect(pictures.get_by_test_id(f"model-lora:picture:{LORA}-strength-note")).to_have_count(0)
        expect(section.get_by_text("A change applies from the next image job")).to_have_count(1)
        expect(section.get_by_test_id("models-group-image-strength-note")).to_have_text(
            "A change applies from the next image job; a job already running keeps its strength.")
        section.get_by_test_id("models-group-image-strength-note").scroll_into_view_if_needed()  # the rows above it
        _settled(page)
        player._shot(page, f"w87-04-settings-image-actor-pictures-{width}")
        pictures.get_by_test_id(f"model-lora:picture:{LORA}-strength-reset").click()
        expect(field).to_have_value("1.00")
        strength_tests._stored(page, app, key, None)
        assert app.runtime.model_picks() == {}
        page.close()
