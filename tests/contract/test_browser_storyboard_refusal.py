"""Browser contract: a storyboard card's action that the app refuses at once says why below the card's buttons, in the
window, in headless Microsoft Edge, at 1280 and at 390 px.

The storyboard rig (``test_browser_storyboard.py``). A scene with three beats; the first card's Try again is at the
window's bottom edge. The app refuses the request at once (the answer is replaced by a refusal in the app's words, as
when the beat started to be made meanwhile). Checked with no scroll by the test after the click: the message is below
that card's buttons, all of it in the window, an alert, with the button still in view; nothing is said at the
storyboard's end; the card's next action takes the message away.

Skips like ``test_browser_player.py``. ``IATDN_SHOTS_DIR=<folder>`` saves the screenshots.
"""

import importlib.util
import json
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
REFUSED = "this beat is being made: a render in progress is never changed"


@pytest.mark.parametrize("width, height", [(1280, 800), (390, 844)])
def test_a_cards_refusal_is_below_its_buttons_in_the_window(edge, clips, tmp_path, width, height) -> None:  # noqa: ANN001
    with board.App(tmp_path, clips) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": width, "height": height})
        page.goto(app.base + "/")
        player._upload(page, "she smiles")
        app.published(app.record(lambda r: r.kind == "seeded_opening").revision)
        expect(page.get_by_test_id("status")).to_contain_text("Ready", timeout=UI_MS)
        page.get_by_test_id("director-switch").click()
        page.get_by_test_id("storyboard-toggle").click()
        for i, words in enumerate(board.WORDS):
            board._write(page, words)
            board._picture_made(page, i)
        first = board._cards(page).nth(0)
        again = first.get_by_test_id("beat-retry")
        expect(again).to_be_enabled()

        refusals = []

        def refuse(route) -> None:  # noqa: ANN001
            refusals.append(route.request.url)
            route.fulfill(status=409, content_type="application/json", body=json.dumps({"detail": REFUSED}))

        page.route("**/api/storyboard/beats/*/picture", refuse)
        again.evaluate("(el) => el.scrollIntoView({ block: 'end', behavior: 'instant' })")  # at the window's bottom edge
        expect(again).to_be_in_viewport(ratio=0.99)
        again.click()
        said = first.get_by_test_id("beat-error")
        page.wait_for_function("() => document.querySelector('[data-testid=storyboard-error], [data-testid=beat-error]')")
        board._settle(page)
        player._shot(page, f"w79-q26-card-refusal-{width}")
        assert len(refusals) == 1
        message = page.get_by_text(REFUSED, exact=True)  # wherever the page says it
        expect(message).to_have_count(1)
        expect(message).to_be_in_viewport(ratio=0.99)
        expect(again).to_be_in_viewport(ratio=0.99)
        expect(said).to_have_text(REFUSED)  # below this card's buttons
        expect(said).to_have_attribute("role", "alert")
        expect(page.get_by_test_id("storyboard-error")).to_have_count(0)
        below = said.evaluate("(el) => el.getBoundingClientRect().top")
        assert below >= first.get_by_test_id("beat-more").evaluate("(el) => el.getBoundingClientRect().bottom")

        page.unroute("**/api/storyboard/beats/*/picture")
        again.click()  # the next attempt takes it away (and this one is made)
        expect(said).to_have_count(0)
        expect(first).to_have_attribute("data-picture", "made", timeout=UI_MS)
        expect(page.get_by_text(REFUSED, exact=True)).to_have_count(0)
        page.close()
