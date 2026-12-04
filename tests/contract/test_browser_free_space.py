"""Browser contract of W85 (ADR 0011): the scenes are kept until the user deletes them, and new segments stop only when
the drive that holds them is short of free space. The built page in headless Microsoft Edge against the real app, the
real :class:`SceneRuntime` and the synthetic clips and fake services of ``test_browser_player.py``; the drive's free
space is faked through the runtime's own seam (``SceneRuntime.disk_free``), never by filling a disk.

The task: "My drive is nearly full: what can I still do, and how do I make room?" At 1280 and at 390 px: Settings >
Storage says the drive's free space and where new segments stop; with the drive short, it says so in red and opens
where scenes are deleted (#44: Scenes & history, an offer the dialog does not remember), and a
direction is refused at the direction bar in plain words that name the free space and Settings > Storage (the words
stay in the box, nothing is queued); once there is room again, the same words go. Each check of what the user sees
after an action follows that action with no scroll, click or fill in between. ``IATDN_SHOTS_DIR=<folder>`` saves the
screenshots (``w85-<width>-<state>.png``).
"""

import importlib.util
import os
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location("browser_timeline", Path(__file__).with_name("test_browser_timeline.py"))
timeline = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(timeline)
player = timeline.player

pytestmark = player.pytestmark
edge = player.edge  # the module's headless Edge and synthetic clips (fixtures)
clips = player.clips
expect = player.expect
App = player.App
TIMEOUT, UI_MS = player.TIMEOUT, player.UI_MS
WIDTHS = pytest.mark.parametrize("width", [1280, 390])
SETTLED = ("() => document.getAnimations().every((a) => a.playState !== 'running' || "
           "a.effect?.getTiming().iterations === Infinity)")  # fmt: skip
PLENTY = 412_345_678_901
LOW = 1_200_000_000


def _shot(page, width: int, name: str) -> None:
    folder = os.environ.get("IATDN_SHOTS_DIR")
    if folder:
        page.wait_for_function(SETTLED, timeout=UI_MS)
        page.screenshot(path=str(Path(folder) / f"w85-{width}-{name}.png"), full_page=True)


def _page(edge, app, width: int):
    page = edge.new_page()
    page.set_viewport_size({"width": width, "height": 844 if width < 600 else 800})
    page.goto(app.base + "/")
    return page


def _storage(page) -> None:
    page.get_by_test_id("settings-open").click()
    page.get_by_test_id("settings-tab-storage").click()


@WIDTHS
def test_storage_says_the_free_space_and_a_short_drive_refuses_a_direction_in_plain_words(
        edge, clips, tmp_path, width) -> None:
    with App(tmp_path, clips) as app:
        page = _page(edge, app, width)
        timeline._two_scenes(page, app)
        drive = Path(app.media.published_root).drive

        app.runtime.disk_free = lambda path: PLENTY
        _storage(page)
        line = page.get_by_test_id("storage-disk")
        expect(line).to_have_text(f"{drive} has 412.3 GB free. New segments stop when less than 2.4 GB is free: "
                                  "delete scenes to make room.")  # fmt: skip
        expect(line).to_have_attribute("data-low", "false")
        expect(line).to_be_in_viewport(ratio=0.99)
        expect(page.get_by_test_id("storage-panel")).to_have_attribute("data-tab", "actors")  # the first, as before
        _shot(page, width, "storage-room")
        page.keyboard.press("Escape")
        expect(page.get_by_test_id("settings")).to_have_count(0)

        app.runtime.disk_free = lambda path: LOW
        _storage(page)  # measured again when the tab opens
        expect(line).to_have_text(f"{drive} has 1.2 GB free, less than the 2.4 GB new segments need: delete scenes to "
                                  "make room.")  # fmt: skip
        expect(line).to_have_attribute("data-low", "true")
        expect(line).to_be_in_viewport(ratio=0.99)
        # #44: the line says to delete scenes, and the dialog opens where they are deleted.
        expect(page.get_by_test_id("storage-panel")).to_have_attribute("data-tab", "history")
        expect(page.get_by_test_id("storage-tab-history")).to_have_attribute("aria-selected", "true")
        expect(page.get_by_test_id("storage-clean-delete-history")).to_be_visible()
        _shot(page, width, "storage-short")
        page.keyboard.press("Escape")
        expect(page.get_by_test_id("settings")).to_have_count(0)

        # The direction bar: refused in plain words, the words stay in the box, nothing is queued.
        before = len(app.renderer.requests)
        box = page.get_by_test_id("direction")
        box.press_sequentially("she walks to the window")
        box.press("Enter")
        note = page.get_by_test_id("direction-note")
        expect(note).to_have_text(f"Only 1.2 GB is free on {drive}, and a new segment needs 2.4 GB free. Delete scenes "
                                  "in Settings > Storage to make room.")  # fmt: skip
        expect(note).to_be_in_viewport(ratio=0.99)
        expect(box).to_have_value("she walks to the window")
        _shot(page, width, "direction-refused")
        assert len(app.renderer.requests) == before and app.runtime.snapshot().pending_revision is None

        # Room again: the same words go.
        app.runtime.disk_free = lambda path: PLENTY
        box.press("Enter")
        expect(box).to_have_value("", timeout=UI_MS)
        made = timeline._published(app, 2, 3)
        assert len(made) == 3
        # #44: the short drive's tab was the app's offer, not the user's choice: with room again the dialog opens on
        # the first tab as before (nothing was remembered).
        _storage(page)
        expect(line).to_have_attribute("data-low", "false")
        expect(page.get_by_test_id("storage-panel")).to_have_attribute("data-tab", "actors")
        page.keyboard.press("Escape")
        player._quiet_log(page)
        page.close()
