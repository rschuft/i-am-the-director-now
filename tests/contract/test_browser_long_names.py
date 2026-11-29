"""Browser contract (post-S13 W43): a video LoRA with long names is switched off in Settings > Models and stays off.

The Owner could not switch a LoRA off: the modal said "String should have at most 80 characters", because the switch
is remembered per transformer file (W39, ``lora-with:<video model>:<transformer file>:<LoRA>``) and his file names made
that key longer than the request allowed. Here, as a user does it in headless Microsoft Edge: pick a transformer file
named at the Windows limit (255 characters), switch off a LoRA named as long as a LoRA slot allows (64), and see both
kept across a page reload. The app is the real one over tiny synthetic files (``test_browser_models_video.py``);
synthetic names only. Skips like ``test_browser_player.py``; ``IATDN_SHOTS_DIR=<folder>`` saves the screenshots.
"""

import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location("browser_models_video_w43",
                                               Path(__file__).with_name("test_browser_models_video.py"))  # fmt: skip
video_tests = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(video_tests)
models_tests = video_tests.models_tests
player = video_tests.player

pytestmark = player.pytestmark
edge = player.edge
clips = player.clips
expect = player.expect
lora_structures = video_tests.lora_structures
FILE = ("a-merged-transformer-file-named-at-the-windows-limit-" * 5)[:255 - 12] + ".safetensors"
LORA = ("a style LoRA named as long as a LoRA slot allows " * 2)[:64]
STEM = FILE.removesuffix(".safetensors")


class App(models_tests.App):
    """Settings > Models over a transformer file and a plain video LoRA with long synthetic names."""

    def __init__(self, root: Path, clips_: list[Path]) -> None:
        from tests.unit import test_model_overrides as tmo
        from tests.unit.test_lora_slot import TRANSFORMER, add_lora

        super().__init__(root, clips_)
        tmo.write_safetensors(self.site.slot("transformer") / FILE, TRANSFORMER, fill=3)
        add_lora(self.site, LORA, manifest=video_tests.PLAIN)


def test_a_lora_with_long_names_is_switched_off_and_stays_off_after_a_reload(edge, clips, tmp_path, lora_structures) -> None:  # noqa: ANN001, ARG001, E501
    from i_am_the_director_now.models import picks as model_picks

    assert len(FILE) == 255 and len(LORA) == 64
    key = model_picks.file_switch_key("ltx-2.5", FILE, LORA)
    with App(tmp_path, clips) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": 1280, "height": 900})
        page.goto(app.base + "/")
        section = models_tests._open_models(page)
        picker = section.get_by_test_id("video-model-file-picker")
        picker.select_option(FILE)
        expect(section.get_by_test_id("video-model-file-saved")).to_have_text("Saved · used from the next scene")
        expect(picker).to_have_value(FILE)
        expect(picker.locator("option:checked")).to_contain_text(STEM)
        switch = section.get_by_test_id(f"video-lora-{LORA}-switch")
        expect(switch).to_have_attribute("aria-checked", "true")
        switch.click()
        expect(switch).to_have_attribute("aria-checked", "false")
        expect(switch).to_be_enabled()
        expect(page.get_by_test_id("settings-models")).not_to_contain_text("characters")  # no size refusal shown
        assert app.runtime.model_picks() == {"transformer": FILE, key: "off"}
        player._shot(page, "w43-01-long-names-off")

        # A reload reads both back from the app.
        page.reload()
        section = models_tests._open_models(page)
        picker = section.get_by_test_id("video-model-file-picker")
        expect(picker).to_have_value(FILE)
        switch = section.get_by_test_id(f"video-lora-{LORA}-switch")
        expect(switch).to_have_attribute("aria-checked", "false")
        expect(section.get_by_test_id(f"video-lora-{LORA}-name")).to_have_text(LORA)
        player._shot(page, "w43-02-after-reload")

        # Switched on again, it is on for this file (the switch is the per-file one).
        switch.click()
        expect(switch).to_have_attribute("aria-checked", "true")
        assert app.runtime.model_picks() == {"transformer": FILE, key: "on"}
        page.close()
