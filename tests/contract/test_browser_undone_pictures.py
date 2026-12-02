"""Browser contract of W86b (ADR 0033, slice 3 and the fixes after W86a), in headless Microsoft Edge at 1280 and 390.

The app is the real one (real :class:`SceneRuntime`, coordinator, API and built ``web/dist``), with the storyboard rig of
``test_browser_storyboard.py`` (renders through the GPU worker's test-only fake mode, a fake image editor that writes a
real picture, the browser fake director).

The tasks: "I made end pictures; one of them is undone (its file went): its card says so and Remake makes it again; Make
the video names an undone one, and I can go back or go on without it" and, on the direction bar, "an edit's result comes
into view; a second tab follows what I do; an undone end picture says so and Remake makes it again". Each check of what
the user sees after an action follows that action with no scroll, click or fill in between.
``IATDN_SHOTS_DIR=<folder>`` saves the screenshots (``w86b-<width>-<state>.png``).
"""

import importlib.util
import os
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location("browser_storyboard_w86b", Path(__file__).with_name("test_browser_storyboard.py"))
board = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(board)
kmod, player = board.kmod, board.player

pytestmark = player.pytestmark
edge = player.edge
clips = player.clips
expect = player.expect
TIMEOUT = player.TIMEOUT
WIDTHS = pytest.mark.parametrize("width", [1280, 390])
SIZE = (768, 448)


def _shot(page, width: int, name: str) -> None:  # noqa: ANN001
    folder = os.environ.get("IATDN_SHOTS_DIR")
    if folder:
        board._settle(page)
        page.screenshot(path=str(Path(folder) / f"w86b-{width}-{name}.png"), full_page=True)


def _page(edge, app, width: int):  # noqa: ANN001, ANN202
    page = edge.new_page()
    page.set_viewport_size({"width": width, "height": 844 if width < 600 else 1000})
    page.goto(app.base + "/")
    return page


def _lose(app, draft: str) -> None:
    """The picture's own file goes (as a disk problem or a cleanup would take it)."""
    (app.runtime._keyframes.root / "drafts" / draft / "keyframe.png").unlink()  # noqa: SLF001


def _reopen(page) -> None:  # noqa: ANN001
    """The page again (the views are read when it opens), with the next new scene's storyboard open."""
    page.reload()
    page.get_by_test_id("seed-storyboard").click()
    expect(page.get_by_test_id("storyboard")).to_have_attribute("data-scope", "new")


def _scene(page, app) -> None:  # noqa: ANN001
    player._upload(page, "she smiles")
    app.published(app.record(lambda r: r.kind == "seeded_opening").revision)
    expect(page.get_by_test_id("status")).to_contain_text("Ready")


@WIDTHS
def test_an_undone_beat_picture_is_named_remade_and_the_video_can_go_without_it(edge, clips, tmp_path, width) -> None:
    with board.App(tmp_path, clips) as app:
        page = _page(edge, app, width)
        page.get_by_test_id("seed-file").set_input_files(str(player.IMAGE))
        page.get_by_test_id("seed-storyboard").click()
        expect(page.get_by_test_id("storyboard")).to_have_attribute("data-scope", "new")
        board._write(page, board.WORDS[0])
        board._picture_made(page, 0)
        board._write(page, board.WORDS[1])
        board._picture_made(page, 1)
        beats = app.runtime.storyboard_view("new", size=SIZE)["beats"]
        _lose(app, beats[1]["keyframe"]["id"])
        _reopen(page)
        card = board._cards(page).nth(1)
        expect(card.get_by_test_id("beat-status")).to_have_text(
            "Its end picture's file is missing or changed: remake it, or the video ends wherever the video model takes it.")
        expect(card.get_by_test_id("beat-remake")).to_be_visible()
        _shot(page, width, "card-undone")

        # Make the video names it: Not yet goes back, Remake makes it again (a new seed), the line goes.
        page.get_by_test_id("storyboard-render-all").click()
        confirm = page.get_by_test_id("storyboard-confirm")
        expect(confirm).to_contain_text("Beat 2's end picture is not done: go back to remake it, or make the video without it.")
        expect(confirm).to_be_in_viewport(ratio=0.99)
        _shot(page, width, "confirm-undone")
        page.get_by_test_id("storyboard-confirm-cancel").click()
        jobs = len(app.stills.jobs)
        card.get_by_test_id("beat-remake").click()
        board._picture_made(page, 1)
        expect(card.get_by_test_id("beat-status")).to_have_count(0)
        assert len(app.stills.jobs) == jobs + 1 and app.stills.jobs[-1].seed != app.stills.jobs[1].seed

        # Undone again; this time go on: the scene starts, beat 2 without its end picture.
        remade = app.runtime.storyboard_view("new", size=SIZE)["beats"][1]["keyframe"]["id"]
        _lose(app, remade)
        _reopen(page)
        page.get_by_test_id("storyboard-render-all").click()
        expect(page.get_by_test_id("storyboard-confirm")).to_contain_text("Beat 2's end picture is not done")
        page.get_by_test_id("storyboard-confirm-go").click()
        opening = app.record(lambda r: r.kind == "seeded_opening")
        second = app.record(lambda r: r.instruction == board.WORDS[1])
        assert opening.keyframe is not None and second.keyframe is None
        app.published(second.revision)
        player._quiet_log(page)
        page.close()


@WIDTHS
def test_the_bar_brings_an_edit_into_view_a_second_tab_follows_and_an_undone_picture_is_remade(edge, clips, tmp_path,
                                                                                                width) -> None:  # fmt: skip
    with board.App(tmp_path, clips) as app:
        page = _page(edge, app, width)
        _scene(page, app)
        second = _page(edge, app, width)
        expect(second.get_by_test_id("keyframe-add")).to_be_visible()
        page.get_by_test_id("direction").fill("she stands up")
        kmod._open_source(page, "keyframe", "edit")
        page.get_by_test_id("keyframe-base").select_option("last")
        page.get_by_test_id("keyframe-description").fill("she stands beside the table")
        page.get_by_test_id("keyframe-edit-go").click()
        expect(page.get_by_test_id("keyframe-result")).to_be_in_viewport(ratio=0.99)  # brought into view
        _shot(page, width, "edit-result-in-view")
        page.get_by_test_id("keyframe-use").click()
        expect(page.get_by_test_id("keyframe-thumb")).to_be_visible()
        expect(second.get_by_test_id("keyframe-thumb")).to_be_visible()  # the other tab, without a reload
        used = page.get_by_test_id("keyframe-thumb").get_attribute("src").split("/")[3]
        _shot(second, width, "second-tab-live")

        # Its file goes: the bar says so; Remake sends its recorded edit again, and the panel follows it.
        _lose(app, used)
        page.reload()
        line = page.get_by_test_id("keyframe-undone")
        expect(line).to_contain_text("The end picture's file is missing or changed: remake it, or choose another.")
        _shot(page, width, "bar-undone")
        jobs = len(app.stills.jobs)
        page.get_by_test_id("keyframe-remake").click()
        expect(page.get_by_test_id("keyframe-result")).to_be_in_viewport(ratio=0.99)
        assert len(app.stills.jobs) == jobs + 1 and app.stills.jobs[-1].clause == "she stands beside the table"
        page.get_by_test_id("keyframe-use").click()
        expect(page.get_by_test_id("keyframe-thumb")).to_be_visible()
        expect(page.get_by_test_id("keyframe-undone")).to_have_count(0)
        player._quiet_log(page)
        player._quiet_log(second)
        page.close()
        second.close()


@WIDTHS
def test_an_edit_that_has_ended_when_its_first_view_arrives_is_shown(edge, clips, tmp_path, width) -> None:
    """W86b: the page took a job's first view as running and never looked again when it had already ended (the
    server answers after the lane made it). The server is made to answer with the ended job, at that exact step: a
    failed one must say why (a made one is shown: the place's own reload shows it too)."""
    with board.App(tmp_path, clips) as app:
        page = _page(edge, app, width)
        _scene(page, app)
        rt = app.runtime
        start = rt.start_keyframe_edit

        def ended(*args, **kw):  # noqa: ANN002, ANN003, ANN202
            job = start(*args, **kw)
            return rt.wait_keyframe_job(job["id"], TIMEOUT)

        rt.start_keyframe_edit = ended
        page.get_by_test_id("direction").fill("she stands up")
        kmod._open_source(page, "keyframe", "edit")
        page.get_by_test_id("keyframe-base").select_option("last")
        page.get_by_test_id("keyframe-description").fill("she stands beside the table")
        page.get_by_test_id("keyframe-edit-go").click()
        expect(page.get_by_test_id("keyframe-result")).to_be_in_viewport(ratio=0.99)
        def broken(job, *, keep_resident, exclusive=False):  # noqa: ANN001, ANN202
            raise RuntimeError("the image model stopped")

        app.stills.make = broken
        page.get_by_test_id("keyframe-redo").click()
        expect(page.get_by_test_id("keyframe-error")).to_be_visible()
        expect(page.get_by_test_id("keyframe-error")).to_be_in_viewport(ratio=0.99)
        _shot(page, width, "ended-job-failed")
        player._quiet_log(page)
        page.close()
