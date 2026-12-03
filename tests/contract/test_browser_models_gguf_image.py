"""Browser contract: a GGUF image transformer in Settings > Models > Image (ADR 0035, #96), in headless Microsoft Edge.

The user's task: they placed a GGUF of the FLUX.2 [klein] transformer in the klein model's overlay folder and want to
see that the app uses it, what it is, and where the model's other parts come from. The image model's row says that the
model is theirs, names the file as its transformer, says what the file holds and that its configuration, text encoder,
VAE, tokenizer and scheduler are the installed model's, and lists those parts as the system's. The app is the real one
over tiny synthetic files (``test_browser_models.App``); skips like ``test_browser_player.py``.
``IATDN_SHOTS_DIR=<folder>`` saves the screenshots (1280 and 390 wide).
"""

import importlib.util
import shutil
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
FILE = "klein-tiny-Q8_0.gguf"
NOTE = (f"{FILE}: GGUF (Q8_0, BF16 and F32), expanded at load: the tensors of a FLUX.2 [klein] transformer (1 blocks, "
        "width 32); its configuration, text encoder, VAE, tokenizer and scheduler from flux2-klein-4b")  # fmt: skip


class App(models_tests.App):
    def __init__(self, root: Path, clips_: list[Path]) -> None:
        from tests.unit import imagegen_fakes as fakes
        from tests.unit.test_gguf_image import system

        from i_am_the_director_now.models import layout

        super().__init__(root, clips_)
        overrides = Path(self.site.settings.models_overrides_dir)
        shutil.rmtree(overrides / "image")  # the installed klein below, the GGUF in its overlay folder
        system(layout.models_root(self.site.settings))
        fakes.tiny_klein_gguf(overrides / "image" / "flux2-klein-4b" / FILE)


def _settled(page) -> None:  # noqa: ANN001
    page.wait_for_function("() => document.getAnimations().every(a => a.effect?.getTiming().iterations === Infinity)")


@pytest.mark.parametrize("width", [1280, 390])
def test_a_gguf_image_transformer_is_shown_with_where_the_other_parts_come_from(edge, clips, tmp_path, width) -> None:  # noqa: ANN001
    with App(tmp_path, clips) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": width, "height": 900})
        page.goto(app.base + "/")
        section = models_tests._open_models(page, "image")
        row = models_tests._details(section, "image-model")
        expect(row.get_by_test_id("model-image-model-source")).to_have_text("override")
        expect(row.get_by_test_id("model-image-model-notes")).to_contain_text(NOTE)
        expect(row.get_by_test_id("model-image-model-part-transformer")).to_contain_text(
            rf"override .local\models\overrides\image\flux2-klein-4b\{FILE}")
        expect(row.get_by_test_id("model-image-model-part-vae")).to_contain_text(
            r"system (downloaded) .local\models\downloaded\image\flux2-klein-4b\vae")
        expect(section.locator(".models-panel .field-error")).to_have_count(0)
        row.get_by_test_id("model-image-model-notes").scroll_into_view_if_needed()
        _settled(page)
        expect(row.get_by_test_id("model-image-model-notes")).to_be_in_viewport(ratio=0.99)
        player._shot(page, f"gguf-image-model-row-{width}")
        row.get_by_test_id("model-image-model-part-transformer").scroll_into_view_if_needed()
        _settled(page)
        expect(row.get_by_test_id("model-image-model-part-transformer")).to_be_in_viewport(ratio=0.99)
        player._shot(page, f"gguf-image-model-parts-{width}")
