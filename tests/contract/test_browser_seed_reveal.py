"""Browser contract (post-S13 U2): the "Add image" buttons always show the starting-image panel.

The built page in headless Microsoft Edge at a normal window size (1280x800) against the real app and the real
:class:`SceneRuntime`, with the synthetic clips and fake services of ``test_browser_player.py``.

Without a scene the starting-image panel is already open, but below the player, out of view: pressing the player's
"Add image" used to change nothing on screen. Now it brings the panel into view and puts the focus on its "Choose
image" button; with a scene, the direction bar's "New scene" button (W6: was "Add image"; without a scene the
direction bar is not shown, there is nothing to direct) opens the panel the same way and closes it again.

Skips like ``test_browser_player.py``. ``IATDN_SHOTS_DIR=<folder>`` saves the screenshots.
"""

import importlib.util
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location("browser_player", Path(__file__).with_name("test_browser_player.py"))
player = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(player)

pytestmark = player.pytestmark
edge = player.edge  # the module's headless Edge and synthetic clips (fixtures)
clips = player.clips
expect = player.expect
App = player.App
WHOLE = 0.99  # the share of the panel on screen when it is in view (it fits a 1280x800 window)


def _revealed(page) -> None:
    """The panel is on screen and its "Choose image" button has the focus."""
    panel = page.get_by_test_id("seed-panel")
    expect(panel).to_be_in_viewport(ratio=WHOLE)
    expect(panel.get_by_role("button", name="Choose image")).to_be_focused()


def _hide_panel(page) -> None:
    page.evaluate("window.scrollTo(0, 0)")
    page.locator(":focus").evaluate_all("(els) => els.forEach((el) => el.blur())")
    expect(page.get_by_test_id("seed-panel")).not_to_be_in_viewport(ratio=WHOLE)


def test_add_image_shows_the_panel_without_a_scene(edge, clips, tmp_path) -> None:  # noqa: ANN001
    with App(tmp_path, clips) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": 1280, "height": 800})
        page.goto(app.base + "/")
        centre = page.get_by_test_id("player").get_by_role("button", name="Add image")
        expect(centre).to_be_visible()
        panel = page.get_by_test_id("seed-panel")
        # The cause: without a scene the panel is already open, only partly on screen below the player.
        expect(panel).to_be_visible()
        expect(panel).not_to_be_in_viewport(ratio=WHOLE)
        player._shot(page, "u2-01-empty-player")

        centre.click()
        _revealed(page)
        player._shot(page, "u2-02-centre-add-image")

        # W6: without a scene there is no direction bar (nothing to direct), so no second button.
        expect(page.get_by_test_id("seed-toggle")).to_have_count(0)
        expect(page.get_by_test_id("direction")).to_have_count(0)

        # Pressed again, the centre button reveals it again.
        _hide_panel(page)
        centre.click()
        _revealed(page)
        page.close()


def test_the_direction_bar_button_opens_and_closes_the_panel_with_a_scene(edge, clips, tmp_path) -> None:  # noqa: ANN001
    with App(tmp_path, clips) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": 1280, "height": 800})
        page.goto(app.base + "/")
        player._upload(page)
        app.published(app.record(lambda r: r.kind == "literal_anchor").revision)
        panel = page.get_by_test_id("seed-panel")
        expect(panel).to_have_count(0)
        page.evaluate("window.scrollTo(0, 0)")

        toggle = page.get_by_test_id("seed-toggle")
        toggle.click()
        _revealed(page)
        expect(toggle).to_have_attribute("aria-expanded", "true")
        player._shot(page, "u2-03-new-scene-panel")

        toggle.click()
        expect(panel).to_have_count(0)
        expect(toggle).to_have_attribute("aria-expanded", "false")
        page.close()


# Each part of the new-scene panel's last row (its note and its buttons) that lies outside the window, sideways.
OUTSIDE = """(row) => [...row.children].flatMap((el) => {
  const r = el.getBoundingClientRect();
  return r.left < 0 || r.right > window.innerWidth ? [`${el.textContent.trim()}: ${r.left}..${r.right}`] : [];
})"""


@pytest.mark.parametrize("width", [1280, 390])
def test_the_new_scene_buttons_stay_in_the_window(edge, clips, tmp_path, width) -> None:  # noqa: ANN001
    """With a scene, the new-scene panel's note, Cancel, Storyboard and Start scene all fit the window's width."""
    with App(tmp_path, clips) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": width, "height": 844})
        page.goto(app.base + "/")
        player._upload(page)
        app.published(app.record(lambda r: r.kind == "literal_anchor").revision)
        page.get_by_test_id("seed-toggle").click()
        row = page.locator(".seed-actions")
        expect(row.get_by_test_id("seed-start")).to_be_visible()
        expect(row.get_by_test_id("seed-cancel")).to_be_visible()
        row.evaluate("(el) => el.scrollIntoView({ block: 'center', behavior: 'instant' })")
        player._shot(page, f"w79-q25-new-scene-buttons-{width}")
        assert row.evaluate(OUTSIDE) == []
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
        for name in ("seed-cancel", "seed-storyboard", "seed-start"):
            expect(row.get_by_test_id(name)).to_be_in_viewport(ratio=0.99)
        page.close()
