"""Browser contract for a failed beat and a failed opening while a training or a starting image holds the GPU, in headless
Microsoft Edge: they say only what failed, never a step that the server refuses then; the page's one pause line names
what holds the GPU (the server's own reason) and says to wait, in the same window; and the usual steps come back when the
job ends. Nothing but the hold tells the page, and nothing scrolls between its start or its end and the check, in a wide
and in a narrow window.

The rig of ``test_browser_storyboard_failed.py``; the hold is the real one an exclusive job takes (no job runs here).
Skips like ``test_browser_player.py``. ``IATDN_SHOTS_DIR=<folder>`` saves the screenshots.
"""

import importlib.util
from pathlib import Path

import pytest

from i_am_the_director_now.domain.coordinator import SubmissionRejected

_spec = importlib.util.spec_from_file_location("storyboard_failed", Path(__file__).with_name("test_browser_storyboard_failed.py"))
failed_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(failed_mod)
board = failed_mod.board
player = board.player

pytestmark = player.pytestmark
edge = player.edge
clips = player.clips
expect = player.expect
TIMEOUT, UI_MS = player.TIMEOUT, player.UI_MS
TRAINING = "Rendering is paused while Mira's LoRA trains (about 30 min); new segments start after it."
PICTURE = "Rendering is paused while the starting image is made; it resumes when the picture is done."
WIDTHS = pytest.mark.parametrize("width", [1280, 390])


def _on_screen(page, locator, text: str, name: str) -> None:  # noqa: ANN001
    """``locator`` shows exactly ``text`` where it is: nothing scrolls here."""
    expect(locator).to_have_text(text, timeout=UI_MS)
    expect(locator).to_be_in_viewport(ratio=0.99)
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth"), name
    board._settle(page)
    player._shot(page, f"f-{name}")


def _through_a_hold(app, page, locator, reason: str, shown: tuple[str, str], name: str, during) -> None:  # noqa: ANN001
    """``locator`` (put in the middle of the window first) through a hold: ``shown`` is its text (with it, without it).
    Meanwhile the pause line is in the window too, and only it says why."""
    locator.evaluate("(el) => el.scrollIntoView({ block: 'center' })")
    expect(locator).to_have_text(shown[1], timeout=UI_MS)
    hold = app.runtime.pause_renders(reason)
    try:
        _on_screen(page, locator, shown[0], f"{name}-paused")
        _on_screen(page, page.get_by_test_id("renders-paused"), f"{reason} Wait for it to finish first.", f"{name}-line")
        assert page.locator("main").inner_text().count(reason) == 0
        during()
    finally:
        app.runtime.resume_renders(hold)
    _on_screen(page, locator, shown[1], f"{name}-after")
    expect(page.get_by_test_id("renders-paused")).to_have_count(0)


@WIDTHS
def test_a_failed_beat_names_no_step_the_app_refuses(edge, clips, tmp_path, width) -> None:  # noqa: ANN001
    with failed_mod.App(tmp_path, clips) as app:
        page = edge.new_page()
        failed_mod._open(app, page)
        card = failed_mod._beat(page, "she waves [fail]", 0)
        failed_mod._make(page)
        expect(card).to_have_attribute("data-state", "failed", timeout=TIMEOUT * 1000)
        page.set_viewport_size({"width": width, "height": 900})
        make, again = page.get_by_test_id("storyboard-render-all"), card.get_by_test_id("beat-retry")

        def during() -> None:
            expect(make).to_be_disabled()
            expect(again).to_be_disabled()
            with pytest.raises(SubmissionRejected) as refused:
                app.runtime.submit_instruction("she waves", direct=True)
            assert str(refused.value) == TRAINING

        for line, start, name in ((page.get_by_test_id("storyboard-status"), "Beat 1's video failed.", "status"),
                                  (card.get_by_test_id("beat-status"), "The video failed.", "card")):
            texts = (start, f"{start} {failed_mod.IN_HISTORY}")
            _through_a_hold(app, page, line, TRAINING, texts, f"beat-{name}-{width}", during)
            expect(make).to_be_enabled()
            expect(again).to_be_enabled()

        # The confirmation that is open when a job takes the GPU asks nothing then, and works once it is done.
        make.click()
        go, confirm = page.get_by_test_id("storyboard-confirm-go"), page.get_by_test_id("storyboard-confirm")
        expect(confirm).to_contain_text("Make the video of beat 1, in order?")
        hold = app.runtime.pause_renders(TRAINING)
        expect(go).to_be_disabled(timeout=UI_MS)
        expect(confirm).not_to_contain_text("?")
        expect(page.get_by_test_id("renders-paused")).to_be_in_viewport(ratio=0.99)
        expect(go).to_be_in_viewport(ratio=0.99)
        app.runtime.resume_renders(hold)
        expect(go).to_be_enabled(timeout=UI_MS)
        expect(confirm).to_contain_text("Make the video of beat 1, in order?")
        app.failing.clear()
        go.click()
        expect(card).to_have_attribute("data-state", "done", timeout=TIMEOUT * 1000)
        page.close()


@WIDTHS
def test_start_again_waits_for_the_job_too(edge, clips, tmp_path, width) -> None:  # noqa: ANN001
    with failed_mod.App(tmp_path, clips) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": width, "height": 900})
        page.goto(app.base + "/")
        player._upload(page, "she waves [fail]")
        failed = app.record(lambda r: r.kind == "seeded_opening" and r.status == "failed")
        box, button = page.get_by_test_id("failed-opening"), page.get_by_test_id("start-again")
        expect(box).to_be_visible(timeout=TIMEOUT * 1000)
        reason = box.locator("p").first

        def during() -> None:
            expect(button).to_be_disabled()
            expect(button).to_be_in_viewport(ratio=0.99)
            expect(button).to_have_attribute("title", f"{PICTURE} Wait for it to finish first.")
            expect(hint).to_have_count(0)
            expect(box).not_to_contain_text("If Start again fails")
            with pytest.raises(SubmissionRejected) as refused:
                app.runtime.start_again()
            assert str(refused.value) == PICTURE

        hint = page.get_by_test_id("start-again-hint")
        usual = "A new scene from the same image, words and settings. Or choose another image below."
        expect(hint).to_have_text(usual)
        texts = ("The opening failed. It could not be made.",
                 "The opening failed. It could not be made. If Start again fails too, restart the app.")  # fmt: skip
        _through_a_hold(app, page, reason, PICTURE, texts, f"opening-{width}", during)
        expect(hint).to_have_text(usual)
        expect(button).to_be_enabled()
        app.failing.clear()
        button.click()
        app.published(app.record(lambda r: r.kind == "seeded_opening" and r.revision > failed.revision).revision)
        expect(box).to_have_count(0, timeout=UI_MS)
        page.close()
