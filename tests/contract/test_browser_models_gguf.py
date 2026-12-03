"""Browser contract: a GGUF video transformer in Settings > Models > Video (ADR 0035), in headless Microsoft Edge.

The user's task: they placed a GGUF of the video transformer in the transformer folder and want to see that the app
uses it, what it is, and to pick it. The Model file dropdown names it with its block types in a few words, and its row
under "More" says what it is and that its configuration and version are the official file's. The app is the real one
over tiny synthetic files (``test_browser_models.App``); skips like ``test_browser_player.py``.
``IATDN_SHOTS_DIR=<folder>`` saves the screenshots (1280 and 390 wide).
"""

import importlib.util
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
NOTE = "weights: override (GGUF); configuration and version: default"


class App(models_tests.App):
    def __init__(self, root: Path, clips_: list[Path]) -> None:
        from tests.unit.test_gguf_overlay import gguf

        super().__init__(root, clips_)
        gguf(self.site.slot("transformer") / "small-Q4_K.gguf")


@pytest.mark.parametrize("width", [1280, 390])
def test_a_gguf_transformer_is_named_in_plain_words_and_picked(edge, clips, tmp_path, width) -> None:  # noqa: ANN001
    with App(tmp_path, clips) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": width, "height": 900})
        page.goto(app.base + "/")
        section = models_tests._open_models(page)
        picker = section.get_by_test_id("video-model-file-picker")
        texts = picker.locator("option").all_inner_texts()
        assert texts[0].startswith("Automatic: small-Q4_K.gguf · your file · GGUF Q4_K · "), texts
        assert any(t.startswith("small-Q4_K.gguf · your file · GGUF Q4_K · ") for t in texts[1:]), texts
        assert any(t.startswith("LTX-2.5 distilled · official · ") for t in texts[1:]), texts
        page.wait_for_function("() => document.getAnimations().every(a => a.effect?.getTiming().iterations === Infinity)")
        player._shot(page, f"gguf-video-{width}")

        row = models_tests._details(section, "transformer")
        expect(row.get_by_test_id("model-transformer-source")).to_have_text("override")
        expect(row).to_contain_text(NOTE)
        expect(row).to_contain_text("small-Q4_K.gguf: GGUF (Q4_K and F32), expanded at load")
        row.scroll_into_view_if_needed()
        page.wait_for_function("() => document.getAnimations().every(a => a.effect?.getTiming().iterations === Infinity)")
        player._shot(page, f"gguf-transformer-row-{width}")
