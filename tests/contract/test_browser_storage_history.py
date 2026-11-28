"""Browser contract of post-S13 W28: Settings > Storage shows personal work and its byproducts, never the settings, and
Delete history really clears the history (the Owner: "I should be able to clear history and leave only the app
settings").

The built page in headless Microsoft Edge against the real app, the real :class:`SceneRuntime` and a real database file,
with the synthetic clips and fake services of ``test_browser_player.py`` (scratch state under ``tmp_path``; a picture
no scene has). Covers: no Storage tab, category or kept note names the settings; the Scenes & history tab lists the
uploaded pictures and the history records; Delete history lists the scenes, the loose picture and the database records,
keeps nothing it does not name; afterwards the tab, measured again, is about 0 and the settings stay. Skips like
``test_browser_player.py``. ``IATDN_SHOTS_DIR=<folder>`` saves the screenshots.
"""

import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location("browser_timeline", Path(__file__).with_name("test_browser_timeline.py"))
timeline = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(timeline)
player = timeline.player

pytestmark = player.pytestmark
edge = player.edge
clips = player.clips
expect = player.expect
App = player.App
UI_MS = player.UI_MS
SETTINGS_WORDS = ("setting", "prompt edit", "override", "models folder", "model file")


def _storage_words(page) -> str:
    """Every word each Storage sub-tab shows (its button, what it holds, its categories), lower case."""
    words = []
    for tab in page.get_by_test_id("storage-tabs").get_by_role("tab").all():
        tab.click()
        expect(page.get_by_test_id("storage-panel")).to_have_attribute("data-tab", tab.get_attribute("data-testid")[12:])
        words.append(tab.inner_text())
        words.append(page.get_by_test_id("storage-panel").inner_text())
    return " ".join(words).lower()


def test_storage_shows_no_settings_and_delete_history_clears_the_history(edge, clips, tmp_path) -> None:
    with App(tmp_path, clips, persistent=True) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": 1280, "height": 900})
        page.goto(app.base + "/")
        page.evaluate("localStorage.removeItem('iatdn.settings.storage.tab')")
        timeline._scene(page, app, 1, 1)
        rt = app.runtime
        rt.save_preferences({"width": 768, "height": 448, "fps": 24})  # a setting: it stays
        (app.media.uploads_root / "upload_00000000000000ee.png").write_bytes(b"\x89PNG no scene has it")

        page.get_by_test_id("settings-open").click()
        page.get_by_test_id("settings-tab-storage").click()
        words = _storage_words(page)
        assert not any(w in words for w in SETTINGS_WORDS), words
        page.get_by_test_id("storage-tab-history").click()
        panel = page.get_by_test_id("storage-panel")
        expect(panel).to_have_attribute("data-tab", "history")
        expect(panel.get_by_test_id("storage-uploads")).to_contain_text("Uploaded pictures")
        expect(panel.get_by_test_id("storage-history-records")).to_contain_text("History records")
        expect(panel.get_by_test_id("storage-database")).to_have_count(0)
        assert int(panel.get_by_test_id("storage-history-records").get_attribute("data-bytes")) > 0
        assert int(panel.get_by_test_id("storage-uploads").get_attribute("data-bytes")) > 0
        before = page.get_by_test_id("storage-tab-history").inner_text()
        player._shot(page, "w28-01-history-before")

        page.get_by_test_id("storage-clean-delete-history").click()
        dialog = page.get_by_test_id("clean-dialog")
        expect(dialog).to_have_attribute("data-state", "ready", timeout=UI_MS)
        lines = page.get_by_test_id("clean-lines")
        expect(lines).to_contain_text("1 scene with their uploaded pictures, directions, renders and history")
        expect(lines).to_contain_text("1 uploaded picture no scene has")
        expect(lines).to_contain_text("The history's records in the database (their space is given back)")
        expect(page.get_by_test_id("clean-kept")).to_have_count(0)  # nothing is left behind
        assert not any(w in dialog.inner_text().lower() for w in SETTINGS_WORDS)
        player._shot(page, "w28-02-plan")
        page.get_by_test_id("clean-confirm").click()
        expect(page.get_by_test_id("clean-done")).to_contain_text("Removed 3 items, freed ")
        player._shot(page, "w28-03-report")
        page.get_by_test_id("clean-close").click()
        expect(dialog).to_have_count(0)

        # Measured again: the history tab is about 0; what stays is the app's settings.
        expect(page.get_by_test_id("storage-measuring")).to_have_count(0, timeout=UI_MS)
        expect(panel).to_have_attribute("data-tab", "history")
        expect(panel.get_by_test_id("storage-scenes-size")).to_have_text("0 scenes · 0 bytes")
        expect(panel.get_by_test_id("storage-uploads-size")).to_have_text("0 pictures · 0 bytes")
        expect(panel.get_by_test_id("storage-history-records-size")).to_have_text("0 entries · 0 bytes")
        expect(page.get_by_test_id("storage-tab-history")).to_contain_text("0 bytes")
        player._shot(page, "w28-04-history-after")
        assert sorted(p.name for p in app.media.uploads_root.iterdir()) == []
        assert rt.scene_list() == [] and rt.load_preferences()["width"] == 768
        print(f"history tab: {before!r} -> {page.get_by_test_id('storage-tab-history').inner_text()!r}")
        page.close()
