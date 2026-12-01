"""Browser contract of Start again with a storyboard (W66), in headless Microsoft Edge: a storyboard's video is made, its
opening fails, the box says which beats Start again sends, one press starts the new scene with all of them, and they
are made. Once at desktop and once at phone width; what the user sees after each action is checked without scrolling.

The rig of ``test_browser_storyboard_failed.py`` (the real app and built page, the real GPU worker process in its fake
mode; a render whose words have ``[fail]`` fails while ``failing`` is set). Skips like ``test_browser_player.py``.
``IATDN_SHOTS_DIR=<folder>`` saves the screenshots.
"""

import importlib.util
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location("browser_storyboard_failed",
                                               Path(__file__).with_name("test_browser_storyboard_failed.py"))  # fmt: skip
failed = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(failed)
board, player = failed.board, failed.player

pytestmark = player.pytestmark
edge = player.edge
clips = player.clips
expect = player.expect
TIMEOUT, UI_MS = player.TIMEOUT, player.UI_MS
WORDS = ("she waves [fail]", "she turns around", "she sits down")
HINT = ("A new scene from the same image, words and settings, with its storyboard. Beats 1–3 are sent to the video "
        "model, in order. Or choose another image below: the storyboard then stays with this scene.")  # fmt: skip


@pytest.mark.parametrize("width", [1280, 390])
def test_start_again_continues_the_whole_storyboard(edge, clips, tmp_path, width) -> None:  # noqa: ANN001
    with failed.App(tmp_path, clips) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": width, "height": 900})
        page.goto(app.base + "/")
        page.get_by_test_id("seed-file").set_input_files(str(player.IMAGE))
        page.get_by_test_id("seed-storyboard").click()
        for i, words in enumerate(WORDS):
            failed._beat(page, words, i)
        make = page.get_by_test_id("storyboard-render-all")
        expect(make).to_have_text("Make the video (3 beats)")
        make.click()
        page.get_by_test_id("storyboard-confirm-go").click()  # and nothing scrolls from here on
        box, again = page.get_by_test_id("failed-opening"), page.get_by_test_id("start-again")
        expect(box).to_be_visible(timeout=TIMEOUT * 1000)
        expect(again).to_have_text("Start again (3 beats)", timeout=UI_MS)
        expect(page.get_by_test_id("start-again-hint")).to_have_text(HINT)
        board._settle(page)
        player._shot(page, f"w66-start-again-{width}-1-failed")
        expect(again).to_be_in_viewport(ratio=0.99)
        expect(page.get_by_test_id("start-again-hint")).to_be_in_viewport(ratio=0.99)
        view = app.runtime.storyboard_view("scene")
        assert [b["state"] for b in view["beats"]] == ["failed"] * 3 and view["start_again"] == [1, 2, 3]
        first = app.record(lambda r: r.kind == "seeded_opening" and r.status == "failed")

        app.failing.clear()
        reached, release = app.renderer.hold("seeded_opening", "diffusion", 2)
        again.click()  # and again from here on
        assert reached.wait(TIMEOUT)
        panel = page.locator("[data-testid=storyboard][data-scope=scene]")
        cards = board._cards(page)
        expect(panel).to_be_visible(timeout=UI_MS)
        expect(cards).to_have_count(3)
        expect(cards.nth(0)).to_have_attribute("data-state", "rendering", timeout=UI_MS)
        for i in (1, 2):
            expect(cards.nth(i)).to_have_attribute("data-state", "queued")
        expect(page.get_by_test_id("queue-item")).to_have_count(2)
        expect(box).to_have_count(0)
        status = page.get_by_test_id("storyboard-status")
        expect(status).to_have_text("Beat 1's video is being made; beats 2–3 wait.")
        expect(status).to_be_in_viewport(ratio=0.99)
        board._settle(page)
        player._shot(page, f"w66-start-again-{width}-2-the-new-scene")
        opening = app.record(lambda r: r.kind == "seeded_opening" and r.revision > first.revision)
        assert opening.epoch == first.epoch + 1
        for i, words in enumerate(WORDS):
            expect(cards.nth(i).get_by_test_id("beat-text")).to_have_text(words)

        app.renderer.holds.clear()
        release.set()
        for i in range(3):
            expect(cards.nth(i)).to_have_attribute("data-state", "done", timeout=TIMEOUT * 1000)
        made = sorted((r for r in app.runtime.snapshot().records if r.status == "published"), key=lambda r: r.revision)
        assert [(r.epoch, r.instruction) for r in made] == [(opening.epoch, w) for w in WORDS]
        assert all(r.keyframe is not None for r in made)  # each with its end picture
        cards.nth(2).scroll_into_view_if_needed()
        board._settle(page)
        player._shot(page, f"w66-start-again-{width}-3-made")
        page.close()
