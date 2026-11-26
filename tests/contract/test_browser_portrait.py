"""The Cast's portrait made by an actor's LoRA in the browser (post-S13 P1): an actor with a bound LoRA and no photo is
told how to get one (no contradicting lines) and the scene pickers say why the actor is not offered; Make portrait shows
its progress, adds a photo marked "Portrait made by LoRA ...", and the actor is then offered in the pickers.

Headless Edge over the real app with the browser rig's clip renderer and fake frames (no GPU); ``IATDN_SHOTS_DIR`` saves
screenshots."""

from __future__ import annotations

import importlib.util
import threading
from pathlib import Path

from PIL import Image

from i_am_the_director_now.cast import portrait
from i_am_the_director_now.domain.types import IdentityLora

_spec = importlib.util.spec_from_file_location("browser_cast", Path(__file__).with_name("test_browser_cast.py"))
cast_tests = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cast_tests)

player = cast_tests.player
pytestmark = player.pytestmark
edge = player.edge
clips = player.clips
expect = player.expect
WREN = IdentityLora("wren-v1", "wrnzq", "3" * 64, 1.0)  # a fictional actor's LoRA


class App(cast_tests.App):
    def __init__(self, root: Path, clips_: list[Path], **kw) -> None:
        super().__init__(root, clips_, **kw)
        self.gate = threading.Event()

    def _factory(self, settings):
        runtime = super()._factory(settings)
        runtime.identity_loras = (WREN,)

        def extract(video):
            assert self.gate.wait(player.TIMEOUT)  # holds the job in "choosing" so its progress can be seen
            return [(n, Image.new("RGB", portrait.SIZE, (150, 150, 150))) for n in (8, 12, 16)]

        runtime.portraits = portrait.PortraitRunner(runtime.cast, runtime, work_root=self.media.uploads_root.parent
                                                    / portrait.ROOT_DIR, extract=extract)  # fmt: skip
        return runtime


def test_make_portrait_gives_an_actor_with_a_lora_a_photo(edge, clips, tmp_path) -> None:
    with App(tmp_path, clips) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": 1400, "height": 1600})
        page.goto(app.base + "/")
        expect(page.get_by_test_id("seed-panel")).to_be_visible()
        page.get_by_test_id("cast-open").click()
        page.get_by_test_id("cast-add-name").fill("Wren")
        page.get_by_test_id("cast-add-submit").click()
        page.get_by_test_id("actor-lora").select_option("bound:wren-v1")
        expect(page.get_by_test_id("actor-use-next")).to_have_text(
            "Wren has a LoRA but no cropped photo yet, and a scene needs one: press Make portrait to render a photo with "
            "the LoRA (or add a photo and choose its box).")
        expect(page.get_by_test_id("actor-use-lora")).to_have_text(
            "LoRA wren-v1: loaded; the scenes Wren joins will use it, once Wren has a cropped photo.")
        expect(page.get_by_test_id("actor-make-portrait")).to_have_text("Make portrait")
        expect(page.get_by_test_id("actor-make-portrait")).to_be_enabled()
        cast_tests._shot(page, "p1-01-lora-without-photo")

        # The starting image's Cast row says why Wren is not offered.
        page.get_by_test_id("cast-close").click()
        expect(page.get_by_test_id("seed-actor")).to_have_count(0)
        expect(page.get_by_test_id("seed-actors-portraitless")).to_have_text(
            "Wren has a LoRA but no cropped photo yet, so is not offered here: open Cast and press Make portrait to "
            "render one with the LoRA.")

        page.get_by_test_id("cast-open").click()
        page.get_by_test_id("actor-make-portrait").click()
        expect(page.get_by_test_id("actor-portrait-status")).to_have_text("Choosing a frame")
        expect(page.get_by_test_id("actor-use-next")).to_contain_text("A portrait of Wren is being made")
        expect(page.get_by_test_id("cast-actor")).to_contain_text("portrait…")
        expect(page.get_by_test_id("actor-portrait-paused")).to_contain_text("Rendering is paused while Wren's portrait")
        cast_tests._shot(page, "p1-02-portrait-in-progress")
        app.gate.set()

        expect(page.get_by_test_id("actor-portrait-result")).to_have_attribute("data-state", "done")
        expect(page.get_by_test_id("actor-portrait-result")).to_contain_text("Portrait made by LoRA wren-v1 added")
        expect(page.get_by_test_id("cast-photo-portrait")).to_have_text("Portrait made by LoRA wren-v1")
        expect(page.get_by_test_id("cast-crop")).to_be_visible()
        # Post-S13 P1b: a portrait is never trained on: the tile says so, has no caption, and the set counts it nowhere.
        expect(page.get_by_test_id("cast-photo-not-trained")).to_have_text("Not used for training (made by the LoRA)")
        expect(page.get_by_test_id("cast-caption")).to_have_count(0)
        expect(page.get_by_test_id("actor-training-set")).to_have_text(
            "0 photos ready · 8 needed · 15+ recommended · 1 portrait not counted")
        expect(page.get_by_test_id("actor-make-portrait")).to_have_text("Make another portrait")
        expect(page.get_by_test_id("actor-use-next")).to_have_text(
            "To use Wren: close the Cast, choose the starting image, pick Wren under Cast below it, then Start scene.")
        expect(page.get_by_test_id("actor-use-lora")).to_contain_text("LoRA wren-v1: loaded, so every scene Wren joins uses it")
        cast_tests._shot(page, "p1-03-portrait-added")

        page.get_by_test_id("cast-close").click()
        expect(page.get_by_test_id("seed-actor")).to_have_text("Wren")
        expect(page.get_by_test_id("seed-actors-portraitless")).to_have_count(0)
        assert app.renderer.requests[-1].prompt.startswith("wrnzq, a person, walks into the frame")
        page.close()
