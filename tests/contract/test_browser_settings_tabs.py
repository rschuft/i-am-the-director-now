"""Browser contract: the Settings window's tabs (the Owner's request of 2026-11-24: "The settings modal could benefit
from tab navigation for the conceptual groupings of concerns.").

The built page in headless Microsoft Edge against the real app with the fakes of ``test_browser_player.py``. Covers:
the tab list's roles; the arrow keys, Home and End moving the selection and the focus (wrapping); the last tab
remembered by this browser across a reload; a deep link (``#settings/<tab>``, on load and while the page is open)
landing on its tab, the link cleared on Close; the tabs wrapping in a narrow window without horizontal scrolling.

Skips like ``test_browser_player.py``. ``IATDN_SHOTS_DIR=<folder>`` saves the screenshots.
"""

import importlib.util
from pathlib import Path

from i_am_the_director_now.application.runtime import SceneRuntime
from i_am_the_director_now.settings import Settings
from i_am_the_director_now.steering.prompts import PromptCatalog

_spec = importlib.util.spec_from_file_location("browser_player", Path(__file__).with_name("test_browser_player.py"))
player = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(player)

pytestmark = player.pytestmark
edge = player.edge
clips = player.clips
expect = player.expect
TABS = ("general", "identity", "models", "prompts", "storage")
REPO = Path(__file__).resolve().parents[2]


class App(player.App):
    """The player's app with the editable prompts (Settings needs them)."""

    def _factory(self, settings: Settings) -> SceneRuntime:
        prompts = PromptCatalog.open(settings.config_dir, REPO / "config" / "director.system.default.md")
        self.runtime = SceneRuntime(director=player.FakeDirector(), renderer=self.renderer, media=self.media,
                                    gpu_bundle_id=player.GPU, prompts=prompts)  # fmt: skip
        return self.runtime


def _selected(page, tab: str) -> None:
    expect(page.get_by_test_id(f"settings-tab-{tab}")).to_have_attribute("aria-selected", "true")
    expect(page.get_by_test_id("settings-panel")).to_have_attribute("data-tab", tab)


def test_tabs_keyboard_remembered_tab_and_deep_links(edge, clips, tmp_path) -> None:  # noqa: ANN001
    with App(tmp_path, clips) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": 1280, "height": 900})
        page.goto(app.base + "/")
        page.evaluate("localStorage.removeItem('iatdn.settings.tab')")
        page.get_by_test_id("settings-open").click()

        # The roles, the default tab and its sections.
        tablist = page.get_by_role("tablist", name="Settings")
        expect(tablist.get_by_role("tab")).to_have_count(len(TABS))
        expect(tablist.get_by_role("tab")).to_have_text(["General", "Identity and look", "Models", "Prompts", "Storage"])
        _selected(page, "general")
        panel = page.get_by_role("tabpanel")
        expect(panel).to_have_attribute("aria-labelledby", "settings-tab-general")
        expect(page.get_by_test_id("settings-size")).to_be_visible()
        expect(page.get_by_test_id("settings-storage")).to_have_count(0)  # on Storage
        player._shot(page, "tabs-01-general")

        # The keyboard: arrows move selection and focus, wrapping; Home and End.
        page.get_by_test_id("settings-tab-general").focus()
        page.keyboard.press("ArrowRight")
        _selected(page, "identity")
        expect(page.get_by_test_id("settings-tab-identity")).to_be_focused()
        expect(page.get_by_test_id("settings-tab-general")).to_have_attribute("tabindex", "-1")  # one tab stop
        page.keyboard.press("End")
        _selected(page, "storage")
        expect(page.get_by_test_id("settings-storage")).to_be_visible()
        page.keyboard.press("ArrowRight")
        _selected(page, "general")  # wrapped
        page.keyboard.press("ArrowLeft")
        _selected(page, "storage")
        page.keyboard.press("ArrowLeft")
        _selected(page, "prompts")
        expect(page.get_by_test_id("settings-tab-prompts")).to_be_focused()
        page.keyboard.press("Home")
        _selected(page, "general")
        page.keyboard.press("ArrowRight")
        page.keyboard.press("ArrowRight")
        _selected(page, "models")
        page.get_by_test_id("settings-close").click()

        # Remembered by this browser, across a reload.
        assert page.evaluate("localStorage.getItem('iatdn.settings.tab')") == "models"
        page.reload()
        page.get_by_test_id("settings-open").click()
        _selected(page, "models")
        page.get_by_test_id("settings-close").click()

        # A deep link on load lands on its tab; Close clears it (a reload does not open Settings again).
        page.goto(app.base + "/#settings/identity")
        expect(page.get_by_test_id("settings")).to_be_visible()
        _selected(page, "identity")
        expect(page.get_by_test_id("settings-identity-hold")).to_be_visible()
        player._shot(page, "tabs-02-deep-link-identity")
        page.get_by_test_id("settings-close").click()
        expect(page.get_by_test_id("settings")).to_have_count(0)
        assert page.evaluate("location.hash") == ""
        # ... and while the page is open (a link followed).
        page.evaluate("location.hash = '#settings/storage'")
        _selected(page, "storage")
        page.keyboard.press("Escape")
        expect(page.get_by_test_id("settings")).to_have_count(0)
        assert page.evaluate("location.hash") == ""

        # A narrow window: the tabs wrap, nothing scrolls sideways.
        page.set_viewport_size({"width": 360, "height": 700})
        page.get_by_test_id("settings-open").click()
        boxes = [page.get_by_test_id(f"settings-tab-{t}").bounding_box() for t in TABS]
        assert len({round(b["y"]) for b in boxes}) > 1  # more than one row
        assert all(b["x"] >= 0 and b["x"] + b["width"] <= 360 for b in boxes)
        assert page.evaluate("document.documentElement.scrollWidth") <= 360
        player._shot(page, "tabs-03-narrow")
        page.close()
