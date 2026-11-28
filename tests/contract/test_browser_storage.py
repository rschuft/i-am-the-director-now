"""Browser contract: Settings > Storage's sub-tabs and one clean-up's plan, confirm and report (post-S13 W26; the
Owner: "Storage might need sub tabs.").

The built page in headless Microsoft Edge against the real app with the fakes of ``test_browser_player.py`` (its own
scratch state under ``tmp_path``; fixture log files). Covers: the four sub-tabs (their roles, labels and sizes, the
arrow keys, the last one remembered across a reload, a ``#settings/storage/<tab>`` link); each tab's categories and
clean-ups; Delete logs listing what goes and the space freed, Cancel changing nothing, the confirmation deleting, the
report saying what went, and the tab measured again. Skips like ``test_browser_player.py``. ``IATDN_SHOTS_DIR=<folder>``
saves the screenshots.
"""

import importlib.util
from pathlib import Path

from i_am_the_director_now.settings import Settings

_spec = importlib.util.spec_from_file_location("browser_tabs", Path(__file__).with_name("test_browser_settings_tabs.py"))
tabs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tabs)
player = tabs.player

pytestmark = player.pytestmark
edge = player.edge
clips = player.clips
expect = player.expect
UI_MS = player.UI_MS
SUBTABS = ("actors", "history", "logs", "caches")


def _sub(page, tab: str) -> None:
    expect(page.get_by_test_id(f"storage-tab-{tab}")).to_have_attribute("aria-selected", "true")
    expect(page.get_by_test_id("storage-panel")).to_have_attribute("data-tab", tab)


def test_storage_sub_tabs_and_delete_logs_plan_confirm_report(edge, clips, tmp_path) -> None:  # noqa: ANN001
    logs = Settings(repo_root=tmp_path).logs_dir
    logs.mkdir(parents=True, exist_ok=True)
    (logs / "gpu-worker.log.1").write_bytes(b"x" * 3072)
    (logs / "director-llama-server.log").write_bytes(b"y" * 2048)
    with tabs.App(tmp_path, clips) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": 1280, "height": 900})
        page.goto(app.base + "/")
        page.evaluate("localStorage.removeItem('iatdn.settings.storage.tab')")
        page.get_by_test_id("settings-open").click()
        page.get_by_test_id("settings-tab-storage").click()

        # The sub-tabs: one per kind of file, each with its size; the first is shown.
        strip = page.get_by_role("tablist", name="Kinds of files")
        expect(strip.get_by_role("tab")).to_have_count(len(SUBTABS))
        for tab, label in zip(SUBTABS, ("Actors & LoRAs", "Scenes & history", "Logs", "Caches & leftovers")):
            expect(page.get_by_test_id(f"storage-tab-{tab}")).to_contain_text(label)
        expect(page.get_by_test_id("storage-tab-logs")).to_contain_text("5 KB")
        _sub(page, "actors")
        panel = page.get_by_test_id("storage-panel")
        expect(page.get_by_test_id("storage-holds")).to_contain_text("The actors and their photos")
        expect(panel.get_by_test_id("storage-cast")).to_be_visible()
        expect(panel.get_by_test_id("storage-orphan-loras")).to_contain_text("LoRAs without an actor")
        expect(panel.get_by_test_id("storage-logs")).to_have_count(0)  # on its own tab
        expect(page.get_by_test_id("storage-clean-delete-actors")).to_have_text("Delete all actors…")
        expect(page.get_by_test_id("storage-clean-retired-loras")).to_be_visible()
        player._shot(page, "w26-01-actors")

        # The arrow keys move between the sub-tabs (wrapping) and leave the Settings tabs where they are.
        page.get_by_test_id("storage-tab-actors").focus()
        page.keyboard.press("ArrowRight")
        _sub(page, "history")
        expect(page.get_by_test_id("storage-tab-history")).to_be_focused()
        expect(page.get_by_test_id("settings-panel")).to_have_attribute("data-tab", "storage")
        expect(page.get_by_test_id("storage-clean-delete-history")).to_have_text("Delete history…")
        expect(panel.get_by_test_id("storage-scenes")).to_be_visible()
        player._shot(page, "w26-02-history")
        page.keyboard.press("End")
        _sub(page, "caches")
        expect(page.get_by_test_id("storage-clean-previews-caches")).to_be_visible()
        expect(page.get_by_test_id("storage-clean-training-leftovers")).to_be_visible()
        page.keyboard.press("ArrowRight")
        _sub(page, "actors")

        # Delete logs: the plan lists what goes and the space it frees; Cancel removes nothing.
        page.get_by_test_id("storage-tab-logs").click()
        _sub(page, "logs")
        expect(panel.get_by_test_id("storage-logs-size")).to_have_text("2 files · 5 KB")
        player._shot(page, "w26-03-logs")
        page.get_by_test_id("storage-clean-delete-logs").click()
        dialog = page.get_by_test_id("clean-dialog")
        expect(dialog).to_have_attribute("data-state", "ready", timeout=UI_MS)
        expect(page.get_by_test_id("clean-lines")).to_contain_text("director-llama-server.log · 2 KB")
        expect(page.get_by_test_id("clean-lines")).to_contain_text("gpu-worker.log.1 · 3 KB")
        expect(page.get_by_test_id("clean-space")).to_have_text("Frees 5 KB (2 items).")
        expect(page.get_by_test_id("clean-confirm")).to_have_text("Delete logs")
        player._shot(page, "w26-04-plan")
        page.get_by_test_id("clean-cancel").click()
        expect(dialog).to_have_count(0)
        assert sorted(p.name for p in logs.iterdir()) == ["director-llama-server.log", "gpu-worker.log.1"]

        # Confirmed once: deleted; the report says what went and the space freed; the tab is measured again.
        page.get_by_test_id("storage-clean-delete-logs").click()
        expect(dialog).to_have_attribute("data-state", "ready", timeout=UI_MS)
        page.get_by_test_id("clean-confirm").click()
        expect(page.get_by_test_id("clean-done")).to_have_text("Removed 2 items, freed 5 KB.")
        player._shot(page, "w26-05-report")
        assert list(logs.iterdir()) == []
        page.get_by_test_id("clean-close").click()
        expect(dialog).to_have_count(0)
        _sub(page, "logs")
        expect(panel.get_by_test_id("storage-logs-size")).to_have_text("0 files · 0 bytes")
        expect(page.get_by_test_id("settings")).to_be_visible()
        page.get_by_test_id("settings-close").click()

        # Remembered by this browser across a reload; a link opens a sub-tab.
        page.reload()
        page.get_by_test_id("settings-open").click()
        page.get_by_test_id("settings-tab-storage").click()
        _sub(page, "logs")
        page.get_by_test_id("settings-close").click()
        page.goto(app.base + "/#settings/storage/history")
        _sub(page, "history")
        # A narrow window: the sub-tabs wrap, nothing scrolls sideways.
        page.set_viewport_size({"width": 360, "height": 700})
        boxes = [page.get_by_test_id(f"storage-tab-{t}").bounding_box() for t in SUBTABS]
        assert all(b["x"] >= 0 and b["x"] + b["width"] <= 360 for b in boxes)
        assert page.evaluate("document.documentElement.scrollWidth") <= 360
        player._shot(page, "w26-06-narrow")
        page.close()
