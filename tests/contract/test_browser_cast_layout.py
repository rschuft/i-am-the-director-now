"""Browser contract for the Cast screen's photo layout (post-S13 C2a), in headless Microsoft Edge.

The Owner (2026-11-24): "The add images button at the top and the append to the bottom meant I had to do quite a
bit of scrolling to configure the actor." With an actor that already has several photos, the user scrolls to the
"Add photos" control, adds one more, and must see the new photo **without scrolling**: the control sits where new
photos appear (the first tile of the grid, newest photos first) and each photo's tools stay compact.

The real app with ``test_browser_cast.py``'s fakes (canned captions, the pinned YuNet when fetched). Skips like
``test_browser_player.py``. ``IATDN_SHOTS_DIR=<folder>`` saves the screenshots; they are taken before the layout
assertions, so the same test run on the tree before C2a records the "before" picture.
"""

import importlib.util
import os
from pathlib import Path

_spec = importlib.util.spec_from_file_location("browser_cast", Path(__file__).with_name("test_browser_cast.py"))
cast_test = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cast_test)

player = cast_test.player
pytestmark = player.pytestmark
edge = player.edge
clips = player.clips
expect = player.expect
VIEWPORT = {"width": 1366, "height": 900}  # a common laptop screen
EXISTING = 6  # photos the actor has before the one the user adds


def _shot(page, name: str) -> None:
    folder = os.environ.get("IATDN_SHOTS_DIR")
    if folder:
        cast_test._settle(page)
        page.screenshot(path=str(Path(folder) / f"{name}.png"))


def _on_screen(page, locator) -> bool:
    """Whether ``locator``'s box is (at least partly) inside the window, as it is scrolled now."""
    box = locator.bounding_box()
    return box is not None and box["y"] < VIEWPORT["height"] and box["y"] + box["height"] > 0


def test_adding_a_photo_needs_no_scrolling(edge, clips, tmp_path) -> None:
    images = cast_test._images(tmp_path)
    sources = [cast_test.PORTRAIT, cast_test.TABLE]
    with cast_test.App(tmp_path, clips) as app:
        page = edge.new_page()
        page.set_viewport_size(VIEWPORT)
        page.goto(app.base + "/")
        page.get_by_test_id("cast-open").click()
        page.get_by_test_id("cast-add-name").fill("Ben")
        page.get_by_test_id("cast-add-submit").click()
        expect(page.get_by_test_id("cast-actor")).to_have_count(1)
        files = page.get_by_test_id("cast-photo-files")
        files.set_input_files([str(sources[i % 2]) for i in range(EXISTING)])
        expect(page.get_by_test_id("cast-photo")).to_have_count(EXISTING)
        app.runtime.cast.wait_captions(player.TIMEOUT)
        add = page.get_by_test_id("cast-add-photos")
        add.scroll_into_view_if_needed()  # the user brings the add control on screen ...
        _shot(page, "c2a-01-add-control-on-screen")
        files.set_input_files(str(images["plain"]))  # ... and adds one more photo (no scroll in between)
        expect(page.get_by_test_id("cast-photo")).to_have_count(EXISTING + 1)
        newest = max(app.runtime.cast.rows.photos(), key=lambda p: p["position"])
        card = page.locator(f'[data-testid="cast-photo"][data-photo-id="{newest["photo_id"]}"]')
        expect(card).to_have_count(1)
        cast_test._settle(page)
        _shot(page, "c2a-02-after-adding-one-photo")
        assert _on_screen(page, add), "the add control left the screen"
        assert _on_screen(page, card.locator(".cast-frame")), "the new photo is off screen: the user has to scroll to it"
        # Compact per-photo tools: a whole card (photo, tools, crop and caption) fits in half the window's height.
        height = card.bounding_box()["height"]
        assert height <= VIEWPORT["height"] / 2 + 60, f"a photo card is {height:.0f} px tall"
        # Newest first: the grid shows the photos in reverse order of adding, the add tile before them.
        ids = page.get_by_test_id("cast-photo").evaluate_all("els => els.map(e => e.dataset.photoId)")
        order = [p["photo_id"] for p in sorted(app.runtime.cast.rows.photos(), key=lambda p: -p["position"])]
        assert ids == order
        page.close()
