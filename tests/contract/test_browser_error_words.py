"""Browser contract for an end picture and a preview that fail for a technical reason, in headless Microsoft Edge: the
built page says what failed and what to do next, never a class name, a code, a path or an empty sentence, in a wide and
in a narrow window. The button is at the top of the window before its click (the line comes below its panel), and nothing
scrolls between the click and the check.

The storyboard rig (``test_browser_storyboard.py``: the real app and built page); its image editor and its renderer
raise what only a defect or the computer makes, one with no words at all. Skips like ``test_browser_player.py``.
``IATDN_SHOTS_DIR=<folder>`` saves the screenshots.
"""

import errno
import importlib.util
import json
from pathlib import Path

import pytest

from i_am_the_director_now.imagegen import still
from i_am_the_director_now.inference.client import WorkerCrashed

_spec = importlib.util.spec_from_file_location("browser_storyboard", Path(__file__).with_name("test_browser_storyboard.py"))
board = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(board)
kmod = board.kmod
player = board.player

pytestmark = player.pytestmark
edge = player.edge
clips = player.clips
expect = player.expect
TIMEOUT, UI_MS = player.TIMEOUT, player.UI_MS
AGAIN = "try again, and restart the app if it fails again"
EDIT = f"the image model could not make the picture; {AGAIN}"
PREVIEW = "Make the preview again. If it fails again, restart the app."
FILE_ERROR = OSError(errno.EINVAL, "Invalid argument", r"D:\made-up\models\flux\model.safetensors")
CRASH = WorkerCrashed("GPU worker failed during preview-p1 (worker exited, exit 3221225477 (0xC0000005))")


def _raise(error: Exception):  # noqa: ANN202
    def call(*args, **kw):  # noqa: ANN002, ANN003, ANN202
        raise error

    return call


def _after(page, button, line, text: str, name: str) -> None:  # noqa: ANN001
    """``line`` shows ``text`` after ``button`` is pressed, on screen without a scroll (and not before: a line that is
    still there from an earlier failure shows nothing)."""
    button.evaluate("(el) => el.scrollIntoView({ block: 'start' })")
    expect(line.filter(has_text=text)).to_have_count(0)
    button.click()
    expect(line).to_have_text(text, timeout=TIMEOUT * 1000)
    expect(line).to_be_in_viewport(ratio=0.99)
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth"), name
    board._settle(page)
    player._shot(page, f"c-{name}")


@pytest.mark.parametrize("width", [1280, 390])
def test_a_failed_end_picture_or_preview_says_what_to_do_next(edge, clips, tmp_path, width) -> None:  # noqa: ANN001
    with board.App(tmp_path, clips) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": width, "height": 900})
        page.goto(app.base + "/")
        player._upload(page, "she smiles")
        app.published(app.record(lambda r: r.kind == "seeded_opening").revision)
        expect(page.get_by_test_id("status")).to_contain_text("Ready", timeout=UI_MS)
        page.get_by_test_id("director-switch").click()
        line = page.get_by_test_id("keyframe-error")

        kmod._open_source(page, "keyframe", "edit")
        page.get_by_test_id("keyframe-description").fill("she stands by the window")
        edit = page.get_by_test_id("keyframe-edit-go")
        for error, name in ((FILE_ERROR, "edit"), (RuntimeError(""), "edit-no-words")):
            app.stills.make = _raise(error)
            _after(page, edit, line, EDIT, f"{name}-{width}")
            page.get_by_test_id("keyframe-close").click()
            kmod._open_source(page, "keyframe", "edit")
            expect(line).to_have_count(0)
            page.get_by_test_id("keyframe-description").fill("she stands by the window")

        # An answer with no words in it: the page has its own.
        page.route("**/api/keyframes/edit", lambda route: route.fulfill(
            status=409, content_type="application/json", body=json.dumps({"detail": "."})))  # fmt: skip
        _after(page, edit, line, "This did not work. Reload the page, then try again.", f"no-answer-words-{width}")
        page.get_by_test_id("keyframe-close").click()

        page.get_by_test_id("direction").fill("she looks up")
        kmod._open_source(page, "keyframe", "frame")
        preview = page.get_by_test_id("keyframe-preview-go")
        app.renderer.render = _raise(KeyError("frames"))
        _after(page, preview, line, f"The preview could not be made. {PREVIEW}", f"preview-{width}")
        app.renderer.render = _raise(CRASH)
        _after(page, preview, line, "The video worker stopped unexpectedly. Make the preview again.", f"preview-crash-{width}")
        page.close()


@pytest.mark.parametrize("width", [1280, 390])
def test_a_storyboard_card_says_what_to_do_next(edge, clips, tmp_path, width) -> None:  # noqa: ANN001
    with board.App(tmp_path, clips) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": width, "height": 900})
        page.goto(app.base + "/")
        page.get_by_test_id("seed-file").set_input_files(str(player.IMAGE))
        page.get_by_test_id("seed-storyboard").click()
        app.stills.make = _raise(RuntimeError(""))
        board._write(page, "she waves")
        card = board._cards(page).nth(0)
        line = card.get_by_test_id("beat-status")
        said = f"The end picture failed: {EDIT}."
        expect(line).to_have_text(said, timeout=TIMEOUT * 1000)
        again = card.get_by_test_id("beat-make")
        app.stills.make = _raise(MemoryError())
        _after(page, again, line, f"The end picture failed: {still.HOST_RAN_OUT}.", f"card-memory-{width}")
        expect(card).to_have_attribute("data-picture", "failed")
        app.stills.make = _raise(FILE_ERROR)
        _after(page, again, line, said, f"card-{width}")
        expect(card).to_have_attribute("data-picture", "failed")
        assert app.runtime.faults == []
        page.close()
