"""Browser contract of W86 (ADR 0033): a scene's prepared pictures stay with it until the user removes them.

The built page in headless Microsoft Edge against the real app (the real :class:`SceneRuntime`, a database on disk, the
synthetic clips and fake services of ``test_browser_player.py``, the fake image editor of ``test_browser_keyframes.py``).

The task: "I made an end picture for my next direction, and an edit I have not used yet; I go on with another scene and
come back, the app restarts, I open a second tab: both are still there, and I send the direction with the picture." At
1280 and at 390 px. The page lets no picture go by itself: it sends no discard request at any step (the guard is the
recorded requests). Each check of what the user sees after an action follows that action with no scroll, click or fill
in between. ``IATDN_SHOTS_DIR=<folder>`` saves the screenshots (``w86-<width>-<state>.png``).
"""

import importlib.util
import os
from pathlib import Path

import pytest

from i_am_the_director_now.application.runtime import SceneRuntime
from i_am_the_director_now.persistence.store import MediaRoots, SqliteSceneStore

_continue_spec = importlib.util.spec_from_file_location("browser_continue_w86",
                                                        Path(__file__).with_name("test_browser_continue.py"))  # fmt: skip
continued = importlib.util.module_from_spec(_continue_spec)
_continue_spec.loader.exec_module(continued)
_keyframes_spec = importlib.util.spec_from_file_location("browser_keyframes_w86",
                                                         Path(__file__).with_name("test_browser_keyframes.py"))  # fmt: skip
keyframes = importlib.util.module_from_spec(_keyframes_spec)
_keyframes_spec.loader.exec_module(keyframes)
timeline = continued.timeline
player = continued.player

pytestmark = player.pytestmark
edge = player.edge
clips = player.clips
expect = player.expect
TIMEOUT, UI_MS = player.TIMEOUT, player.UI_MS
WIDTHS = pytest.mark.parametrize("width", [1280, 390])
DISCARDS = ("/api/keyframes/discard", "/api/seed/start-image/discard")


class App(player.App):
    """The continue test's app (two scenes, a database on disk) with the fake image editor for end-picture edits."""

    def __init__(self, root: Path, clips_: list[Path], **kw) -> None:  # noqa: ANN003
        super().__init__(root, clips_, **kw)
        self.stills = keyframes.FakeEditor()

    def _factory(self, settings) -> SceneRuntime:  # noqa: ANN001
        store = None if self.db is None else SqliteSceneStore.open(self.db, MediaRoots.of(self.media))
        self.runtime = SceneRuntime(director=player.FakeDirector(), renderer=self.renderer, media=self.media,
                                    gpu_bundle_id=player.GPU, store=store, stills=self.stills)  # fmt: skip
        return self.runtime


def _shot(page, width: int, name: str) -> None:
    folder = os.environ.get("IATDN_SHOTS_DIR")
    if folder:
        page.wait_for_function(continued.SETTLED, timeout=UI_MS)
        page.screenshot(path=str(Path(folder) / f"w86-{width}-{name}.png"), full_page=True)


def _page(edge, app, width: int, deletes: list[str]):  # noqa: ANN001
    page = continued._page(edge, app, width)
    page.on("request", lambda r: deletes.append(r.url) if any(d in r.url for d in DISCARDS) else None)
    return page


def _continue(page, app, epoch: int) -> None:
    continued._watch(page, epoch)
    page.get_by_test_id("continue-scene").click()
    expect(page.get_by_test_id("continue-dialog")).to_have_count(0)  # nothing stops: no confirmation
    continued._directing(app, epoch)


def _place(app) -> dict:
    return app.runtime.end_picture_view("scene")


def _draft(picture) -> str:  # noqa: ANN001
    """The draft id a shown picture is (``/api/keyframes/<id>/keyframe.png``)."""
    return picture.get_attribute("src").split("/")[3]


@WIDTHS
def test_an_end_picture_and_an_unused_edit_stay_across_a_continue_a_restart_and_a_second_tab(edge, clips, tmp_path,
                                                                                              width) -> None:  # fmt: skip
    root = tmp_path / "state"
    root.mkdir()
    deletes: list[str] = []
    with App(root, clips, persistent=True) as app:
        page = _page(edge, app, width, deletes)
        timeline._two_scenes(page, app)  # scene 2 is the one being directed

        # Make an end picture (an upload, in use) and an edit not used yet; close the panel.
        page.get_by_test_id("direction").fill("she stands up")
        keyframes._open_source(page, "keyframe", "upload")
        page.get_by_test_id("keyframe-file").set_input_files(str(keyframes.KEYFRAME_PICTURE))
        expect(page.get_by_test_id("keyframe-thumb")).to_be_in_viewport(ratio=0.99)
        used = _draft(page.get_by_test_id("keyframe-thumb"))
        keyframes._open_source(page, "keyframe", "edit")
        page.get_by_test_id("keyframe-base").select_option("last")
        page.get_by_test_id("keyframe-description").fill("she stands beside the table")
        page.get_by_test_id("keyframe-edit-go").click()
        expect(page.get_by_test_id("keyframe-result")).to_be_visible()  # (the panel grows below the fold: not this check)
        result = _draft(page.get_by_test_id("keyframe-result"))
        _shot(page, width, "made")
        page.get_by_test_id("keyframe-close").click()
        expect(page.get_by_test_id("keyframe-panel")).to_have_count(0)
        app.runtime.collect_media("test")

        # Continue scene 1: its own place is empty. Come back: both are there, the edit panel as it was left.
        _continue(page, app, 1)
        expect(page.get_by_test_id("keyframe-add")).to_be_in_viewport(ratio=0.99)
        _shot(page, width, "other-scene")
        app.runtime.collect_media("test")
        _continue(page, app, 2)
        expect(page.get_by_test_id("keyframe-thumb")).to_be_in_viewport(ratio=0.99)
        assert _draft(page.get_by_test_id("keyframe-thumb")) == used
        _shot(page, width, "back")
        keyframes._open_source(page, "keyframe", "edit")
        expect(page.get_by_test_id("keyframe-result")).to_be_visible()
        assert _draft(page.get_by_test_id("keyframe-result")) == result
        expect(page.get_by_test_id("keyframe-description")).to_have_value("she stands beside the table")
        assert _place(app)["keyframe"]["id"] == used and _place(app)["result"]["id"] == result
        _shot(page, width, "edit-panel-reopened")
        page.get_by_test_id("keyframe-close").click()
        player._quiet_log(page)
        page.close()

    # A restart, then a second tab: the same picture and edit.
    with App(root, clips, persistent=True) as app:
        app.runtime.collect_media("test")
        page = _page(edge, app, width, deletes)
        expect(page.get_by_test_id("keyframe-thumb")).to_be_in_viewport(ratio=0.99)
        assert page.get_by_test_id("keyframe-thumb").get_attribute("src").startswith(f"/api/keyframes/{used}/")
        _shot(page, width, "after-restart")
        second = _page(edge, app, width, deletes)
        expect(second.get_by_test_id("keyframe-thumb")).to_be_in_viewport(ratio=0.99)
        keyframes._open_source(second, "keyframe", "edit")
        expect(second.get_by_test_id("keyframe-result")).to_be_visible()
        assert second.get_by_test_id("keyframe-result").get_attribute("src").startswith(f"/api/keyframes/{result}/")
        _shot(second, width, "second-tab")
        second.get_by_test_id("keyframe-close").click()
        player._quiet_log(second)
        second.close()

        # Send it: the direction carries the picture; the slot is empty for the next one.
        page.get_by_test_id("direction").fill("she stands up")
        page.get_by_test_id("direct-submit").click()
        expect(page.get_by_test_id("keyframe-add")).to_be_in_viewport(ratio=0.99)
        _shot(page, width, "sent")
        record = app.record(lambda r: r.instruction == "she stands up")
        assert record.keyframe["draft"] == used
        app.published(record.revision)
        assert _place(app)["keyframe"] is None and _place(app)["result"] is None  # the unused edit went with the send
        player._quiet_log(page)
        page.close()
    assert deletes == []  # the page deleted nothing by itself


@WIDTHS
def test_the_openings_end_picture_stays_when_the_panel_is_closed_and_reopened(edge, clips, tmp_path, width) -> None:
    deletes: list[str] = []
    with App(tmp_path, clips) as app:
        page = _page(edge, app, width, deletes)
        page.get_by_test_id("seed-file").set_input_files(str(player.IMAGE))
        page.get_by_test_id("seed-prompt").fill("she stands up")
        keyframes._open_source(page, "seed-keyframe", "upload")
        page.get_by_test_id("seed-keyframe-file").set_input_files(str(keyframes.KEYFRAME_PICTURE))
        expect(page.get_by_test_id("seed-keyframe-thumb")).to_be_in_viewport(ratio=0.99)
        kept = _draft(page.get_by_test_id("seed-keyframe-thumb"))
        page.reload()  # the panel goes and comes back
        expect(page.get_by_test_id("seed-keyframe-thumb")).to_be_visible()  # (low in the panel at 390 px)
        assert _draft(page.get_by_test_id("seed-keyframe-thumb")) == kept
        _shot(page, width, "opening-kept")
        app.runtime.collect_media("test")
        assert app.runtime.end_picture_view("new")["keyframe"]["id"] == kept
        # W86b: a kept picture can be changed or removed before a picture and words are chosen again (only adding one
        # needs them).
        expect(page.get_by_test_id("seed-keyframe-change")).to_be_enabled()
        page.get_by_test_id("seed-keyframe-remove").click()  # Remove: the user's clear
        expect(page.get_by_test_id("seed-keyframe-add")).to_be_visible()
        expect(page.get_by_test_id("seed-keyframe-add")).to_be_disabled()
        assert app.runtime.end_picture_view("new")["keyframe"] is None
        player._quiet_log(page)
        page.close()
    assert deletes == []
