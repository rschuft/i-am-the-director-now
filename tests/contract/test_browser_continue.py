"""Browser contract of continuing another scene (W83, ADR 0032): the built page in headless Microsoft Edge against the
real app, the real :class:`SceneRuntime` and a database on disk, with the synthetic clips and fake services of
``test_browser_player.py``.

The task: "I am directing scene 2 and want to add to scene 1." The walkthrough, at 1280 and at 390 px: watch scene 1,
continue it (nothing stops: no confirmation), direct it, switch back to scene 2 while scene 1 makes a segment and a
direction waits (the confirmation names both; Escape and Cancel change nothing), restart the app: the page is still on
the scene being directed. Every open page follows a continue. A scene with removed segments says how many, before the
switch and once it is directed; a scene whose last segment is gone says why it cannot be continued.

Each check of what the user sees after an action follows that action with no scroll, click or fill in between, at
desktop and phone width. ``IATDN_SHOTS_DIR=<folder>`` saves the screenshots (``w83-<width>-<state>.png``).
"""

import importlib.util
import os
import shutil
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


def _shot(page, width: int, name: str) -> None:
    folder = os.environ.get("IATDN_SHOTS_DIR")
    if folder:
        page.wait_for_function(SETTLED, timeout=UI_MS)
        page.screenshot(path=str(Path(folder) / f"w83-{width}-{name}.png"), full_page=True)


def _page(edge, app, width: int):
    page = edge.new_page()
    page.set_viewport_size({"width": width, "height": 844 if width < 600 else 800})
    page.goto(app.base + "/")
    return page


def _watch(page, epoch: int) -> None:
    """Open scene ``epoch`` in the player (the scene list's Watch)."""
    timeline._open(page, "scenes")
    page.get_by_test_id(f"scene-open-{epoch}").click()
    expect(page.get_by_test_id("other-scene")).to_have_attribute("data-epoch", str(epoch))


def _send(page, text: str) -> None:
    """A direction, sent (the box is empty again once the server took it)."""
    player._direct(page, text)
    expect(page.get_by_test_id("direction")).to_have_value("", timeout=UI_MS)


def _stored(app, words: str):
    """The stored record of the direction ``words`` (a left scene's records are no longer in the snapshot)."""
    return next(r for r in app.runtime.store.records() if r.instruction == words)


def _directing(app, epoch: int) -> None:
    app.runtime.wait_until(lambda s: s.epoch == epoch, TIMEOUT)


def _plays_one_of(page, bundles: list[str]) -> None:
    page.wait_for_function(
        "(ids) => ids.includes(document.querySelector('[data-testid=player]')?.dataset.bundle)", arg=bundles,
        timeout=UI_MS)  # fmt: skip


@WIDTHS
def test_continue_direct_switch_back_and_restart_on_the_scene_being_directed(edge, clips, tmp_path, width) -> None:
    root = tmp_path / "state"
    root.mkdir()
    with App(root, clips, persistent=True) as app:
        page = _page(edge, app, width)
        first, second = timeline._two_scenes(page, app)
        other = _page(edge, app, 1280) if width == 1280 else None  # a second open page follows a continue too
        if other is not None:
            _plays_one_of(other, second)

        # Watch scene 1: the banner says where directions go now and offers one action.
        _watch(page, 1)
        banner = page.get_by_test_id("other-scene")
        expect(page.get_by_test_id("other-scene-note")).to_have_text(
            "New directions go to Scene 2, the scene you are directing. Continue this one to direct it instead.")
        expect(page.get_by_test_id("continue-scene")).to_be_in_viewport(ratio=0.99)
        expect(banner).not_to_contain_text("view only")
        expect(page.get_by_test_id("direction")).to_be_disabled()
        _shot(page, width, "watching-scene-1")

        # Continue it: nothing stops, so no confirmation; the page directs scene 1 at once.
        page.get_by_test_id("continue-scene").click()
        expect(page.get_by_test_id("continue-dialog")).to_have_count(0)
        expect(page.get_by_test_id("other-scene")).to_have_count(0)
        expect(page.get_by_test_id("direction")).to_be_enabled()
        expect(page.get_by_test_id("direction")).to_be_in_viewport(ratio=0.99)
        _directing(app, 1)
        _plays_one_of(page, first)
        _shot(page, width, "continued-scene-1")
        if other is not None:  # the other page shows scene 1 too (a reset, then a sync)
            _plays_one_of(other, first)
            expect(other.get_by_test_id("direction")).to_be_enabled()

        # Direct it: the new segment continues scene 1's timeline.
        _send(page, "scene 1 goes on")
        made = timeline._published(app, 1, 3)
        _plays_one_of(page, [made[-1]])
        _shot(page, width, "directed-scene-1")

        # Switch back while scene 1 makes a segment and a direction waits: the confirmation names both.
        app.renderer.gates["continuation"] = gate = player.threading.Event()
        try:
            _send(page, "scene 1 is being made")
            app.runtime.wait_until(lambda s: s.active is not None and not s.active.stale, TIMEOUT)
            _send(page, "scene 1 waits")
            app.runtime.wait_until(lambda s: len(s.queued_revisions) + (s.pending_revision is not None) == 1, TIMEOUT)
            _watch(page, 2)
            page.get_by_test_id("continue-scene").click()
            dialog = page.get_by_test_id("continue-dialog")
            expect(dialog).to_be_in_viewport(ratio=0.99)
            expect(dialog.get_by_test_id("continue-lines").locator("li")).to_have_text([
                "The segment being made in Scene 1 stops; nothing of it is kept.",
                "The direction waiting in Scene 1 is cleared; History keeps the words.",
            ])
            expect(page.get_by_test_id("continue-cancel")).to_be_focused()  # the safe choice
            _shot(page, width, "confirm-switch-back")
            page.keyboard.press("Escape")  # nothing changes
            expect(dialog).to_have_count(0)
            assert app.runtime.snapshot().epoch == 1
            page.get_by_test_id("continue-scene").click()
            expect(dialog).to_be_visible()
            page.get_by_test_id("continue-cancel").click()  # nothing changes either
            expect(dialog).to_have_count(0)
            assert app.runtime.snapshot().epoch == 1
            page.get_by_test_id("continue-scene").click()
            page.get_by_test_id("continue-confirm").click()
            expect(page.get_by_test_id("continue-dialog")).to_have_count(0)
            expect(page.get_by_test_id("other-scene")).to_have_count(0)
            expect(page.get_by_test_id("direction")).to_be_in_viewport(ratio=0.99)
            _directing(app, 2)
            _plays_one_of(page, second)
            _shot(page, width, "switched-back-to-scene-2")
        finally:
            gate.set()
        app.runtime.wait_until(lambda s: s.active is None, TIMEOUT)  # the stopped render answered, discarded
        assert _stored(app, "scene 1 is being made").status == "superseded"
        assert _stored(app, "scene 1 waits").queue == {"cleared": "other_scene"}
        player._quiet_log(page)
        page.close()
        if other is not None:
            player._quiet_log(other)
            other.close()

    # A restart: the page is still on the scene being directed (scene 2), not the newest one.
    with App(root, clips, persistent=True) as app:
        assert app.runtime.snapshot().epoch == 2
        page = _page(edge, app, width)
        _plays_one_of(page, second)
        expect(page.get_by_test_id("direction")).to_be_enabled()
        timeline._open(page, "scenes")
        items = page.get_by_test_id("scene-item")
        expect(page.locator("[data-testid=scene-item][data-current=true]")).to_have_attribute("data-epoch", "2")
        _shot(page, width, "after-restart")
        player._quiet_log(page)
        page.close()


@WIDTHS
def test_removed_segments_are_said_before_and_after_and_a_scene_without_its_last_segment_cannot_be_continued(
        edge, clips, tmp_path, width) -> None:
    with App(tmp_path, clips) as app:
        page = _page(edge, app, width)
        first, second = timeline._two_scenes(page, app)
        shutil.rmtree(app.media.published_root / first[0])  # scene 1's opening segment, removed to save space
        _watch(page, 1)
        page.get_by_test_id("continue-scene").click()
        dialog = page.get_by_test_id("continue-dialog")
        expect(dialog).to_be_in_viewport(ratio=0.99)
        expect(dialog.get_by_test_id("continue-lines")).to_contain_text(
            "1 segment of Scene 1 was removed to save space and cannot be played.")
        _shot(page, width, "confirm-removed-segment")
        page.get_by_test_id("continue-confirm").click()
        expect(page.get_by_test_id("removed-segments")).to_have_text(
            "1 segment of this scene was removed to save space; it cannot be played.")
        expect(page.get_by_test_id("removed-segments")).to_be_in_viewport(ratio=0.99)
        _directing(app, 1)
        _shot(page, width, "continued-with-removed-segment")

        # Scene 2's last segment goes: the list and the banner say why it cannot be continued.
        shutil.rmtree(app.media.published_root / second[-1])
        page.get_by_test_id("scenes").locator("summary").first.click()  # the list is read again when it opens
        page.wait_for_function("() => !document.querySelector('[data-testid=scenes]').open", timeout=UI_MS)
        timeline._open(page, "scenes")
        why = ("The video of this scene's last segment was removed to save space, so the scene cannot be continued. "
               "You can still watch and export what is left of it.")  # fmt: skip
        item = page.get_by_test_id("scene-item").filter(has=page.get_by_test_id("scene-open-2"))
        expect(item.get_by_test_id("scene-continue-why")).to_have_text(why)
        page.get_by_test_id("scene-open-2").click()
        expect(page.get_by_test_id("other-scene-note")).to_have_text(why)
        expect(page.get_by_test_id("continue-scene")).to_have_count(0)
        _shot(page, width, "cannot-continue")
        player._quiet_log(page)
        page.close()
