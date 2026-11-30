"""Browser contract of deleting (post-S13 X1): the built page in headless Microsoft Edge against the real app and the
real :class:`SceneRuntime`, with the synthetic clips and fake services of ``test_browser_player.py``.

One confirmation dialog for every delete: it states what goes (counts) and the disk space it frees, Cancel and
Escape change nothing, and only "Delete" deletes. A segment of the current scene (with every later one) leaves the
player's timeline and the history; an earlier scene leaves the scene list; a delete is refused while the current
scene is rendering; Delete history in Settings > Storage (post-S13 W26; "Delete all scenes" before) returns the page
to its start state, Escape closing only the dialog above the Settings window. W54: the History's Delete dialog gives
the keyboard focus back when it closes (the entry's Delete button after Cancel or Escape, the nearest entry still
listed after a delete); W59: the scene list's does the same,
and the dialog keeps the focus itself (Close has it after a delete). Skips like ``test_browser_player.py``. ``IATDN_SHOTS_DIR=<folder>`` saves
full-page screenshots of each state.
"""

import importlib.util
import os
import threading
from pathlib import Path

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


def _shot(page, name: str) -> None:
    folder = os.environ.get("IATDN_SHOTS_DIR")
    if folder:
        page.wait_for_function("() => document.getAnimations().every((a) => a.playState !== 'running' || "
                               "a.effect?.getTiming().iterations === Infinity)", timeout=UI_MS)  # fmt: skip
        page.screenshot(path=str(Path(folder) / f"x1-{name}.png"), full_page=True)


def _gone(app, bundle: str) -> bool:
    """Removed, or (a lease of the page's own player still kept it) deleted, never served, removed when let go."""
    if not (app.media.published_root / bundle).exists():
        return True
    row = next((r for r in app.runtime.store.assets() if r["id"] == f"bundle:{bundle}"), None)
    return row is not None and row["state"] == "retiring" and app.runtime.media_hidden(bundle)


def _dialog(page):
    dialog = page.get_by_test_id("delete-dialog")
    expect(dialog).to_be_visible()
    expect(dialog).to_have_attribute("data-state", "ready", timeout=UI_MS)
    return dialog


def test_delete_dialogs_for_a_segment_a_scene_and_every_scene(edge, clips, tmp_path) -> None:
    with App(tmp_path, clips) as app:
        page = edge.new_page()
        page.goto(app.base + "/")
        first, second = timeline._two_scenes(page, app)
        player._wait_playing(page, second[0])
        published = app.media.published_root

        # The latest segment of the current scene, from the history: Cancel changes nothing.
        timeline._open(page, "history")
        history = page.get_by_test_id("history")
        expect(history.locator(".history-item")).to_have_count(3)
        latest = history.locator(".history-item").first
        latest.get_by_test_id("history-delete").click()
        dialog = _dialog(page)
        expect(dialog).to_have_attribute("data-kind", "segment")
        expect(page.get_by_test_id("delete-lines")).to_have_text("1 segment")
        expect(page.get_by_test_id("delete-space")).to_contain_text("Frees ")
        expect(dialog).to_contain_text("The scene continues from the segment before")
        expect(page.get_by_test_id("delete-cancel")).to_be_focused()
        _shot(page, "segment-dialog")
        page.get_by_test_id("delete-cancel").click()
        expect(page.get_by_test_id("delete-dialog")).to_have_count(0)
        expect(latest.get_by_test_id("history-delete")).to_be_focused()  # W54: the focus is back where it was
        page.keyboard.press("Enter")  # by keyboard: the dialog again, Escape closes it, the focus comes back
        _dialog(page)
        page.keyboard.press("Escape")
        expect(page.get_by_test_id("delete-dialog")).to_have_count(0)
        expect(latest.get_by_test_id("history-delete")).to_be_focused()
        assert (published / second[2]).is_dir() and app.runtime.store.deletions() == []

        # Delete it: the dialog reports what went, the timeline and the history drop it.
        latest.get_by_test_id("history-delete").click()
        _dialog(page)
        page.get_by_test_id("delete-confirm").click()
        expect(page.get_by_test_id("delete-done")).to_contain_text("Deleted 1 segment. Freed ")
        _shot(page, "segment-deleted")
        page.get_by_test_id("delete-close").click()
        expect(history.locator(".history-item")).to_have_count(2)
        # W54: the entry went, so the focus goes to the entry now in its place (the segment before it)
        expect(history.locator(".history-item").first.get_by_test_id("history-delete")).to_be_focused()
        expect(page.get_by_test_id("play-from-3")).to_have_count(0)
        expect(page.get_by_test_id("play-from-2")).to_have_count(1)
        assert _gone(app, second[2])
        assert app.runtime.snapshot().head_bundle_id == second[1]
        page.wait_for_function(  # the player carries on with what remains
            "(ids) => ids.includes(document.querySelector('[data-testid=player]').dataset.bundle)", arg=second[:2],
            timeout=UI_MS)  # fmt: skip

        # Refused while the current scene renders: the dialog says why and offers no Delete.
        app.renderer.gates["continuation"] = gate = threading.Event()
        player._direct(page, "a direction that is still rendering")
        app.runtime.wait_until(lambda s: s.active is not None, TIMEOUT)
        timeline._open(page, "scenes")
        page.get_by_test_id("scene-delete-2").click()
        _dialog(page)
        # Post-S13 W2: a whole scene waits only for what is being made (waiting directions are cleared with it).
        expect(page.get_by_test_id("delete-blocked")).to_contain_text("Something of this scene is being made")
        expect(page.get_by_test_id("delete-confirm")).to_be_disabled()
        _shot(page, "scene-blocked")
        page.keyboard.press("Escape")
        expect(page.get_by_test_id("delete-dialog")).to_have_count(0)
        expect(page.get_by_test_id("scene-delete-2")).to_be_focused()  # W59: the scene list's focus comes back too
        gate.set()
        app.runtime.wait_until(lambda s: s.active is None and s.pending_revision is None, TIMEOUT)

        # An earlier scene, from the scene list (W59, by keyboard: Cancel gives the focus back to its Delete button).
        page.get_by_test_id("scene-delete-1").focus()
        page.keyboard.press("Enter")
        _dialog(page)
        expect(page.get_by_test_id("delete-cancel")).to_be_focused()
        page.keyboard.press("Enter")
        expect(page.get_by_test_id("delete-dialog")).to_have_count(0)
        expect(page.get_by_test_id("scene-delete-1")).to_be_focused()
        page.keyboard.press("Enter")
        dialog = _dialog(page)
        expect(dialog).to_have_attribute("data-kind", "scene")
        expect(page.get_by_test_id("delete-lines")).to_contain_text("Scene 1, with its history")
        expect(page.get_by_test_id("delete-lines")).to_contain_text("2 segments")
        page.keyboard.press("Tab")
        expect(page.get_by_test_id("delete-confirm")).to_be_focused()
        page.keyboard.press("Enter")
        expect(page.get_by_test_id("delete-done")).to_contain_text("Deleted Scene 1.")
        expect(page.get_by_test_id("delete-close")).to_be_focused()  # W59: Delete went, the focus did not fall away
        page.keyboard.press("Enter")
        items = page.get_by_test_id("scene-item")
        expect(items).to_have_count(1)
        expect(items.first).to_have_attribute("data-epoch", "2")
        expect(page.get_by_test_id("scene-delete-2")).to_be_focused()  # W59: the nearest scene still listed
        assert all(_gone(app, b) for b in first)

        # Every scene, from Settings > Storage > Scenes & history (W26: Delete history): Escape closes only the
        # dialog above the Settings window.
        page.get_by_test_id("settings-open").click()
        settings = page.get_by_test_id("settings")
        settings.get_by_test_id("settings-tab-storage").click()  # 2026-11-24: Settings -> Storage
        settings.get_by_test_id("storage-tab-history").click()
        settings.get_by_test_id("storage-clean-delete-history").scroll_into_view_if_needed()
        settings.get_by_test_id("storage-clean-delete-history").click()
        dialog = page.get_by_test_id("clean-dialog")
        expect(dialog).to_have_attribute("data-state", "ready", timeout=UI_MS)
        expect(page.get_by_test_id("clean-kept")).to_have_count(0)  # W28: no Cast here; the settings are not named
        expect(dialog).to_contain_text("the scene on screen ends")
        expect(page.get_by_test_id("clean-confirm")).to_have_text("Delete history")
        _shot(page, "delete-all-dialog")
        page.keyboard.press("Escape")
        expect(page.get_by_test_id("clean-dialog")).to_have_count(0)
        expect(settings).to_be_visible()
        settings.get_by_test_id("storage-clean-delete-history").click()
        expect(dialog).to_have_attribute("data-state", "ready", timeout=UI_MS)
        page.get_by_test_id("clean-confirm").click()
        expect(page.get_by_test_id("clean-done")).to_contain_text("The scene on screen ended")
        page.get_by_test_id("clean-close").click()
        page.get_by_test_id("settings-close").click()
        expect(page.get_by_test_id("status")).to_contain_text("Add a starting image")
        expect(page.get_by_test_id("seed-file")).to_be_attached()
        expect(page.get_by_test_id("scene-item")).to_have_count(0)
        assert all(_gone(app, p.name) for p in published.iterdir()) and app.runtime.scene_list() == []
        _shot(page, "after-delete-all")

        # The start state works: a new scene opens and plays.
        player._upload(page, "A new scene opens.")
        epoch = app.runtime.wait_until(lambda s: s.epoch > 0, TIMEOUT).epoch
        bundles = timeline._published(app, epoch, 1)
        player._wait_playing(page, bundles[0])
        player._quiet_log(page)
        page.close()
