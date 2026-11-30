"""Browser contract (post-S13 U4, the Owner's request of 2026-11-24): the starting image's crop, before the scene starts.

The built page in headless Microsoft Edge against the real app (real ``normalize_upload``), with the synthetic clips
and fake services of ``test_browser_player.py``; the Cast's face detector is a fake that finds one face near the top
of a tall image (the real YuNet is ``tests/unit/test_framing.py``). Choose the tall image: the preview shows the kept
window around the face (the rest dimmed), not the centred cut that would lose it; drag the window down; Start scene:
the scene records the dragged window as the user's, and its stored first frame is exactly that window's cut.

Skips like ``test_browser_player.py``. ``IATDN_SHOTS_DIR=<folder>`` saves the screenshots.
"""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

from PIL import Image, ImageDraw

from i_am_the_director_now.media import anchors
from i_am_the_director_now.media import framing as fr
from i_am_the_director_now.application.runtime_ports import CastCannot

_spec = importlib.util.spec_from_file_location("browser_player", Path(__file__).with_name("test_browser_player.py"))
player = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(player)

pytestmark = player.pytestmark
edge = player.edge
clips = player.clips
expect = player.expect
FACE = SimpleNamespace(x=330.0, y=260.0, w=180.0, h=230.0, score=0.97, landmarks=())


class FaceCast(CastCannot):
    """The part of the cast the seed uses: a face detector finding :data:`FACE`."""

    def detector(self):
        return SimpleNamespace(detect=lambda image: [FACE])

    def close(self, timeout_s=None) -> None:
        pass


class App(player.App):
    def _factory(self, settings):
        runtime = super()._factory(settings)
        runtime.cast = FaceCast()
        return runtime


def _tall(path: Path) -> Path:
    """A 900x2000 photo-like image: graded rows and an oval "head" where the fake detector says the face is."""
    image = Image.new("RGB", (900, 2000))
    image.putdata([(40 + y % 180, 60 + (y // 10) % 120, 120) for y in range(2000) for _ in range(900)])
    ImageDraw.Draw(image).ellipse((FACE.x, FACE.y, FACE.x + FACE.w, FACE.y + FACE.h), fill=(225, 180, 150))
    image.save(path, quality=95)
    return path


def _box(window) -> dict[str, float]:
    x, y, w, h = (float(v) for v in window.get_attribute("data-box").split(","))
    return {"x": x, "y": y, "w": w, "h": h}


def test_the_crop_is_shown_on_the_face_dragged_and_cut_exactly_there(edge, clips, tmp_path) -> None:  # noqa: ANN001
    source = _tall(tmp_path / "tall.jpg")
    with App(tmp_path / "app", clips) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": 1280, "height": 900})
        page.goto(app.base + "/")
        page.get_by_test_id("seed-file").set_input_files(str(source))

        # The preview: the window around the face (with headroom), where the centred cut would lose it.
        frame = page.get_by_test_id("seed-frame")
        window = page.get_by_test_id("seed-frame-window")
        expect(frame).to_have_attribute("data-reason", "faces")
        expect(window).to_be_visible()
        expect(page.get_by_test_id("seed-frame-face")).to_have_count(1)
        expect(page.get_by_test_id("seed-frame-note")).to_contain_text("placed around the face; drag it up or down")
        proposed = _box(window)
        centre = fr.centre_framing(900, 2000, 768, 448).box()
        assert proposed["y"] <= FACE.y - fr.HEADROOM * FACE.h and FACE.y + FACE.h <= proposed["y"] + proposed["h"]
        assert centre["y"] > FACE.y + FACE.h  # the centred cut starts below the face
        player._shot(page, "u4-01-crop-on-the-face")

        # Drag it down by 60 CSS pixels: it moves only vertically, by 60 shown pixels in image pixels.
        page.locator(".seed-frame-stage").scroll_into_view_if_needed()  # the mouse acts inside the viewport only
        stage = page.locator(".seed-frame-stage").bounding_box()
        at = window.bounding_box()
        cx, cy = at["x"] + at["width"] / 2, at["y"] + at["height"] / 2
        page.mouse.move(cx, cy)
        page.mouse.down()
        page.mouse.move(cx + 40, cy + 30, steps=4)
        page.mouse.move(cx + 40, cy + 60, steps=4)
        page.mouse.up()
        expect(frame).to_have_attribute("data-reason", "user")
        dragged = _box(window)
        assert dragged["x"] == proposed["x"] and dragged["w"] == proposed["w"] and dragged["h"] == proposed["h"]
        assert abs(dragged["y"] - (proposed["y"] + 60 * 900 / stage["width"])) < 2
        expect(page.get_by_test_id("seed-frame-note")).to_contain_text("you placed")
        player._shot(page, "u4-02-crop-dragged")

        # Start scene: the dragged window is the scene's first frame, exactly.
        page.get_by_test_id("seed-start").click()
        opening = app.record(lambda r: r.kind == "literal_anchor")
        app.published(opening.revision)
        framing = app.runtime.store.session(opening.epoch).framing
        assert framing["reason"] == "user" and framing["size"] == [768, 448] and framing["image"] == [900, 2000]
        assert abs(framing["box"]["y"] - dragged["y"]) < 0.2
        cut = fr.Framing(900, 2000, 768, 448, framing["offset"], "user")
        expected = anchors.normalize_upload(source, tmp_path / "expected.png", width=768, height=448, framing=cut)
        first = app.runtime.snapshot().preview
        assert first.sha256 == expected.sha256
        with Image.open(first.path) as a0:
            assert a0.size == (768, 448)
        expect(page.get_by_test_id("seed-frame")).to_have_count(0)  # the panel closed with the scene started
        page.close()
