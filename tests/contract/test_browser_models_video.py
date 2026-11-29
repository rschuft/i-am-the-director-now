"""Browser contract for Settings > Models > Video simplified (post-S13 W39), in headless Microsoft Edge.

The Owner, 2026-11-29: "The models section of the settings needs some simplification. It was confusing to pick the
version of the video model that I wanted and to turn off the two LoRA that fight with it." His two tasks, as a user does
them: pick a model file in the one "Model file" dropdown (labels with whose file, format and size; "Automatic: ..."
first; a short "Saved" after the change), and switch two LoRAs off in "LoRAs with this model file" (rows never move or
rename; the switches are remembered for the model file chosen).

The app is the real one (real SceneRuntime, API and built ``web/dist``) with the player tests' clip renderer, over real
selections of tiny synthetic files: two transformers of the user's (an INT8 one with notes in its metadata, an NVFP4
one), two plain video LoRAs and the MSR adapter. Skips like ``test_browser_player.py``. ``IATDN_SHOTS_DIR=<folder>``
saves the screenshots.
"""

import importlib.util
import json
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location("browser_models", Path(__file__).with_name("test_browser_models.py"))
models_tests = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(models_tests)
player = models_tests.player

pytestmark = player.pytestmark
edge = player.edge
clips = player.clips
expect = player.expect
STURGEON = "Sturgeon-nvfp4.safetensors"
PLAIN = 'base_model = "LTX-2.5 distilled"\n'
NOTE = "Merged: a style LoRA at 0.6 and a motion LoRA at 0.4."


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
    """Settings > Models over real selections like the Owner's: two transformers of his, two plain LoRAs, MSR."""

    def __init__(self, root: Path, clips_: list[Path]) -> None:
        from tests.unit import test_model_overrides as tmo
        from tests.unit.test_lora_slot import CONNECTOR_CONFIG, GOOD, TRANSFORMER, add_lora
        from tests.unit.test_models_video_choices import MSR_META, MSR_PREFIX, MSR_SHAPES
        from tests.unit.test_nvfp4_selection import nvfp4_transformer

        super().__init__(root, clips_)
        slot = self.site.slot("transformer")
        tmo.write_comfy(slot / "REEDMix-mix.safetensors", TRANSFORMER,
                        {"model.diffusion_model.transformer_blocks.0.attn1.to_k": {"format": "int8_tensorwise"}},
                        metadata={**CONNECTOR_CONFIG, "notes": NOTE,
                                  "_quantization_metadata": json.dumps({"layers": {}})})  # fmt: skip
        nvfp4_transformer(slot / STURGEON)
        add_lora(self.site, "sunbeam-2-base", manifest=PLAIN)
        add_lora(self.site, "driftwood", manifest=PLAIN)
        tmo.write_safetensors(self.site.slot("lora") / "licon-msr-v2" / "msr.safetensors",
                              {**GOOD, **{MSR_PREFIX + k: ("BF16", v) for k, v in MSR_SHAPES.items()}},
                              metadata=MSR_META)  # fmt: skip


def _switch(section, name: str):  # noqa: ANN001, ANN202
    return section.get_by_test_id(f"video-lora-{name}-switch")


def _order(section) -> list[str]:  # noqa: ANN001
    return [li.get_attribute("data-testid") for li in section.get_by_test_id("video-loras").locator("li").all()]


def test_pick_a_model_file_and_switch_its_two_loras_off(edge, clips, tmp_path, lora_structures) -> None:  # noqa: ANN001, ARG001
    with App(tmp_path, clips) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": 1280, "height": 900})
        page.goto(app.base + "/")
        section = models_tests._open_models(page)

        # The Video tab: the video model's choices first, everything else under "More" (closed).
        expect(section.get_by_test_id("video-model-heading")).to_have_text("Video model")
        expect(section.get_by_test_id("models-video-more")).not_to_have_attribute("open", "")
        expect(section.get_by_test_id("model-video-model:ltx-2.5")).to_be_hidden()
        expect(section.get_by_test_id("video-applies")).to_have_text(
            "Model files and LoRA switches apply from the next scene; strengths from the next segment.")
        picker = section.get_by_test_id("video-model-file-picker")
        options = picker.locator("option")
        expect(options).to_have_count(4)
        texts = options.all_inner_texts()
        assert texts[0].startswith("Automatic: REEDMix-mix · your file · INT8 · "), texts
        assert texts[1].startswith("REEDMix-mix · your file · INT8 · ") and texts[2].startswith(
            "Sturgeon-nvfp4 · your file · NVFP4 4-bit · ")  # fmt: skip
        assert texts[3].startswith("LTX-2.5 distilled · official · BF16 · "), texts
        expect(section.get_by_test_id("video-text-encoder")).to_have_count(0)  # one text encoder: no choice
        notes = section.get_by_test_id("video-file-notes")
        expect(notes).not_to_have_attribute("open", "")
        notes.locator("summary").click()
        expect(notes).to_contain_text(NOTE)
        expect(notes).not_to_contain_text("_quantization_metadata")
        expect(section.get_by_test_id("video-loras-heading")).to_have_text("LoRAs with this model file")
        assert _order(section) == ["video-lora-driftwood", "video-lora-sunbeam-2-base"]
        expect(section.get_by_test_id("video-adapter-line")).to_have_text(
            "Identity hold adapter: on or off with Identity hold (Settings > Identity and look)")
        expect(section.get_by_test_id("video-adapter").get_by_role("switch")).to_have_count(0)
        expect(section.get_by_test_id("video-loras-note")).to_have_count(1)
        expect(section.get_by_test_id("models-panel")).not_to_contain_text("(default)")
        expect(section.get_by_test_id("video-memory")).to_have_count(0)
        page.wait_for_function("document.getAnimations().length === 0")
        player._shot(page, "w39-01-video")

        # Task (a): pick Sturgeon. Saved at once, said beside the dropdown; with LoRAs on, the 4-bit memory line.
        picker.select_option(STURGEON)
        expect(section.get_by_test_id("video-model-file-saved")).to_have_text("Saved · used from the next scene")
        expect(picker).to_have_value(STURGEON)
        expect(picker).to_be_enabled()
        assert app.runtime.model_picks()["transformer"] == STURGEON
        expect(section.get_by_test_id("video-memory")).to_contain_text(
            "With a 4-bit model file, LoRAs that are on use extra main memory while rendering (about")
        expect(section.get_by_test_id("video-file-notes")).to_have_count(0)  # its header holds no human text

        # Task (b): both LoRAs off. The rows stay where they are, named as before; the switches are for Sturgeon.
        for name in ("driftwood", "sunbeam-2-base"):
            switch = _switch(section, name)
            expect(switch).to_have_attribute("aria-checked", "true")
            switch.click()
            expect(switch).to_have_attribute("aria-checked", "false")
            expect(switch).to_be_enabled()
            assert _order(section) == ["video-lora-driftwood", "video-lora-sunbeam-2-base"]
            expect(section.get_by_test_id(f"video-lora-{name}-name")).to_have_text(name)
        expect(section.get_by_test_id("video-model-file-saved")).to_have_count(0)  # gone at the next change
        assert {k: v for k, v in app.runtime.model_picks().items() if k.startswith("lora-with:")} == {
            f"lora-with:ltx-2.5:{STURGEON}:driftwood": "off", f"lora-with:ltx-2.5:{STURGEON}:sunbeam-2-base": "off"}
        expect(section.get_by_test_id("video-memory")).to_have_count(0)
        page.wait_for_function("document.getAnimations().length === 0")
        player._shot(page, "w39-02-sturgeon-loras-off")

        # Remembered per model file: automatic (REEDMix) has them on; Sturgeon again, off.
        picker.select_option("")
        expect(section.get_by_test_id("video-model-file-saved")).to_be_visible()
        expect(_switch(section, "driftwood")).to_have_attribute("aria-checked", "true")
        expect(_switch(section, "sunbeam-2-base")).to_have_attribute("aria-checked", "true")
        picker.select_option(STURGEON)
        expect(_switch(section, "driftwood")).to_have_attribute("aria-checked", "false")
        expect(_switch(section, "sunbeam-2-base")).to_have_attribute("aria-checked", "false")

        # "More": the other parts with their sources, the candidates' details, the rules.
        models_tests._more(section)
        expect(section.get_by_test_id("model-video_vae-source")).to_have_text("override")
        expect(section.get_by_test_id("model-transformer-picker")).to_have_count(0)  # the dropdown above is the one
        expect(section.get_by_test_id("models-about")).to_be_visible()
        page.close()
