"""Browser contract: where the result of a storyboard card's button shows, in headless Microsoft Edge, at 1280 and at
390 px wide.

The storyboard rig (``test_browser_storyboard.py``: the real app and built page, the fake image editor and director). A
new scene's storyboard with three beats, each with its end picture. Each button is put in the middle of the window
first; after it is pressed nothing scrolls, and what it changed is checked to be in the window:

- the picture buttons: Upload a picture and the history arrows (the picture and "Picture n of m"), Remake (the new
  picture, the card's line gone), Keep it (the card's line gone, its picture kept), Ends on's Edit (the box) and its
  button (the new Ends on and its picture), the words' Save (the new words and their picture), and the suggestion's
  Use these words (the new words, which take the focus);
- the buttons that change the beats: Delete (the line with Undo, in its place), Undo (the beat, back), Earlier and
  Later (the beat that moved; the focus stays on the button) and Duplicate (the copy, whose words take the focus).

A button that goes away or is greyed out while its change is made never leaves the focus on the page itself.

Skips like ``test_browser_player.py``. ``IATDN_SHOTS_DIR=<folder>`` saves the screenshots.
"""

import importlib.util
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location("browser_storyboard", Path(__file__).with_name("test_browser_storyboard.py"))
board = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(board)
player = board.player

pytestmark = player.pytestmark
edge = player.edge
clips = player.clips
expect = player.expect
UI_MS = player.UI_MS
SIZES = pytest.mark.parametrize("size", [(1280, 900), (390, 844)], ids=["1280x900", "390x844"])


def _storyboard(app, page, size: tuple[int, int]) -> None:  # noqa: ANN001
    """A new scene's storyboard with three beats, each with its end picture (the director on)."""
    page.set_viewport_size({"width": size[0], "height": size[1]})
    page.goto(app.base + "/")
    expect(page.get_by_test_id("status")).to_contain_text("Add a starting image", timeout=UI_MS)
    page.get_by_test_id("seed-file").set_input_files(str(player.IMAGE))
    page.get_by_test_id("seed-storyboard").click()
    expect(page.get_by_test_id("storyboard")).to_have_attribute("data-scope", "new")
    expect(page.get_by_test_id("storyboard-start-thumb")).to_be_visible(timeout=UI_MS)
    for i, words in enumerate(board.WORDS):
        board._write(page, words)
        _made(board._cards(page).nth(i))


def _made(card) -> None:  # noqa: ANN001
    expect(card).to_have_attribute("data-picture", "made", timeout=UI_MS)


def _card(page, beat: str):  # noqa: ANN001, ANN202
    """A beat's card by the beat, wherever it is in the storyboard."""
    return page.locator(f'[data-testid="beat-card"][data-beat="{beat}"]')


def _press(page, button) -> None:  # noqa: ANN001
    """The button in the middle of the window, then pressed (the press needs no scroll); nothing scrolls after it."""
    button.evaluate("(el) => el.scrollIntoView({ block: 'center', behavior: 'instant' })")
    expect(button).to_be_in_viewport(ratio=0.99)
    expect(button).to_be_enabled()
    board._settle(page)
    button.click()


def _seen(*shown) -> None:  # noqa: ANN002
    """What the button changed is all in the window (checked after the change shows, with no scroll since the press)."""
    for each in shown:
        expect(each).to_be_in_viewport(ratio=0.99, timeout=UI_MS)


def _shot(page, name: str, size: tuple[int, int]) -> None:  # noqa: ANN001
    board._settle(page)
    player._shot(page, f"d5d-41-{name}-{size[0]}")


@SIZES
def test_a_cards_picture_buttons_show_their_result_in_the_window(edge, clips, tmp_path, size) -> None:  # noqa: ANN001
    with board.App(tmp_path, clips) as app:
        page = edge.new_page()
        _storyboard(app, page, size)
        first, second, third = (board._cards(page).nth(i) for i in range(3))
        stale = "Made from beat 2's earlier end picture: remake it, or keep it."

        # Upload a picture (beat 2): it joins the picture history, and it is the beat's picture now.
        with page.expect_file_chooser() as chooser:
            _press(page, second.get_by_test_id("beat-upload"))
        chooser.value.set_files(str(player.IMAGE))
        expect(second.get_by_test_id("beat-history")).to_contain_text("Picture 2 of 2", timeout=UI_MS)
        _seen(second.get_by_test_id("beat-thumb"), second.get_by_test_id("beat-history"))
        _shot(page, "upload", size)

        # Remake (beat 3, made from beat 2's earlier picture): its new picture, and the line is gone.
        expect(third.get_by_test_id("beat-status")).to_have_text(stale, timeout=UI_MS)
        _press(page, third.get_by_test_id("beat-remake"))
        expect(third.get_by_test_id("beat-history")).to_contain_text("Picture 2 of 2", timeout=UI_MS)
        expect(third.get_by_test_id("beat-status")).to_have_count(0)
        _seen(third.get_by_test_id("beat-thumb"), third.get_by_test_id("beat-history"))
        _shot(page, "remake", size)

        # The earlier arrow (beat 2): the earlier picture, shown.
        _press(page, second.get_by_test_id("beat-history-earlier"))
        expect(second.get_by_test_id("beat-history")).to_contain_text("Picture 1 of 2", timeout=UI_MS)
        _seen(second.get_by_test_id("beat-thumb"), second.get_by_test_id("beat-history"))

        # Keep it (beat 3, made from beat 2's other picture now): the line goes, the picture stays.
        expect(third.get_by_test_id("beat-status")).to_have_text(stale, timeout=UI_MS)
        jobs = len(app.stills.jobs)
        _press(page, third.get_by_test_id("beat-keep"))
        expect(third.get_by_test_id("beat-status")).to_have_count(0, timeout=UI_MS)
        _seen(third.get_by_test_id("beat-thumb"), third.get_by_test_id("beat-history"))
        assert len(app.stills.jobs) == jobs  # nothing was made

        # The later arrow (beat 2): back to the uploaded picture.
        _press(page, second.get_by_test_id("beat-history-later"))
        expect(second.get_by_test_id("beat-history")).to_contain_text("Picture 2 of 2", timeout=UI_MS)
        _seen(second.get_by_test_id("beat-thumb"), second.get_by_test_id("beat-history"))

        # Ends on (beat 1): Edit opens its box; its button makes the picture of the new words.
        _press(page, first.get_by_test_id("beat-end-edit"))
        box = first.get_by_test_id("beat-end-input")
        expect(box).to_be_focused()
        _seen(box, first.get_by_test_id("beat-end-save"))
        box.press_sequentially(" with both arms folded")
        _press(page, first.get_by_test_id("beat-end-save"))
        expect(first.get_by_test_id("beat-end")).to_have_attribute("data-origin", "user", timeout=UI_MS)
        expect(first.get_by_test_id("beat-history")).to_contain_text("Picture 2 of 2", timeout=UI_MS)
        _seen(first.get_by_test_id("beat-end-text"), first.get_by_test_id("beat-thumb"), first.get_by_test_id("beat-history"))
        _shot(page, "ends-on", size)

        # The words' Save (beat 3): the new words, and their end picture.
        _press(page, third.get_by_test_id("beat-text"))
        words = third.get_by_test_id("beat-input")
        expect(words).to_be_focused()
        words.press_sequentially(" Then she stops.")
        _press(page, third.get_by_test_id("beat-save"))
        expect(third.get_by_test_id("beat-text")).to_have_text(board.WORDS[2] + " Then she stops.", timeout=UI_MS)
        expect(third.get_by_test_id("beat-history")).to_contain_text("Picture 3 of 3", timeout=UI_MS)
        _seen(third.get_by_test_id("beat-text"), third.get_by_test_id("beat-thumb"), third.get_by_test_id("beat-history"))
        _shot(page, "save", size)

        # Use these words (beat 2, under More): the suggested words are the beat's words, in the window, with the focus.
        _press(page, second.get_by_test_id("beat-more"))
        _press(page, second.get_by_test_id("beat-suggest"))
        use = second.get_by_test_id("beat-suggestion-use")
        expect(use).to_be_visible(timeout=UI_MS)
        _press(page, use)
        words = second.get_by_test_id("beat-text")
        expect(words).to_have_text(board.SUGGESTED, timeout=UI_MS)
        _seen(words)
        expect(words).to_be_focused()
        _shot(page, "use-words", size)
        assert app.runtime.faults == []
        page.close()


@SIZES
def test_the_buttons_that_change_the_beats_show_their_result_in_the_window(edge, clips, tmp_path, size) -> None:  # noqa: ANN001
    with board.App(tmp_path, clips) as app:
        page = edge.new_page()
        _storyboard(app, page, size)
        beats = [b["id"] for b in app.runtime.storyboard_view("new", size=(768, 448))["beats"]]
        card = _card(page, beats[2])

        # Delete (beat 3): Undo, in its place; Undo: the beat, back.
        _press(page, card.get_by_test_id("beat-delete"))
        undo = page.get_by_test_id("beat-undo")
        expect(board._cards(page)).to_have_count(2, timeout=UI_MS)
        _seen(page.get_by_test_id("beat-deleted"))
        _shot(page, "delete", size)
        _press(page, undo)
        expect(board._cards(page)).to_have_count(3, timeout=UI_MS)
        _seen(card.get_by_test_id("beat-text"))
        _shot(page, "undo", size)

        # Earlier (beat 3): the beat that moved, where it is now.
        _press(page, card.get_by_test_id("beat-more"))
        _press(page, card.get_by_test_id("beat-earlier"))
        expect(card).to_have_attribute("data-index", "2", timeout=UI_MS)
        _seen(card.get_by_test_id("beat-text"))
        expect(card.get_by_test_id("beat-earlier")).to_be_focused()
        _shot(page, "earlier", size)

        # Duplicate (beat 3, now second): the copy, right after it, in the window; its words have the focus.
        _press(page, card.get_by_test_id("beat-duplicate"))
        expect(board._cards(page)).to_have_count(4, timeout=UI_MS)
        copy = board._cards(page).nth(2)
        expect(copy).not_to_have_attribute("data-beat", beats[2])
        expect(copy.get_by_test_id("beat-text")).to_have_text(board.WORDS[2])
        _seen(copy.get_by_test_id("beat-thumb"), copy.get_by_test_id("beat-text"))
        expect(copy.get_by_test_id("beat-text")).to_be_focused()
        _shot(page, "duplicate", size)

        # Later (beat 3 again, its More still open): the beat that moved, where it is now; the focus stays on Later.
        _press(page, card.get_by_test_id("beat-later"))
        expect(card).to_have_attribute("data-index", "3", timeout=UI_MS)
        _seen(card.get_by_test_id("beat-text"), card.get_by_test_id("beat-later"))
        expect(card.get_by_test_id("beat-later")).to_be_focused()
        _shot(page, "later", size)
        assert app.runtime.faults == []
        page.close()
