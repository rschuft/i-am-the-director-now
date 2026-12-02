"""Browser contract: Enter in the end picture's description makes the edit and never sends the form around it, in
headless Microsoft Edge, at 1280 and at 390 px.

The end-picture contract's app (``test_browser_end_picture_error.py``). The end picture's panel sits in the new scene's
form (Start scene) and in the direction bar's (Direct). The user types what the picture should show and presses Enter:
the edit is made, as with Edit; no scene starts and no direction is sent.

Skips like ``test_browser_player.py``. ``IATDN_SHOTS_DIR=<folder>`` saves the screenshots.
"""

import importlib.util
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("browser_end_picture_enter_base", HERE / "test_browser_end_picture_error.py")
base = importlib.util.module_from_spec(_spec)
sys.modules["browser_end_picture_enter_base"] = base
_spec.loader.exec_module(base)
player, kmod = base.player, base.kmod

pytestmark = player.pytestmark
edge = player.edge
clips = player.clips
expect = player.expect
TIMEOUT = player.TIMEOUT
SENT = {"seed-keyframe": "/api/seed", "keyframe": "/api/scene"}  # what the form around it sends


@pytest.mark.parametrize("place", ["seed-keyframe", "keyframe"])
@pytest.mark.parametrize("width, height", [(1280, 900), (390, 844)])
def test_enter_in_the_description_makes_the_edit_and_sends_no_form(edge, clips, tmp_path, place, width, height) -> None:  # noqa: ANN001
    with base.App(tmp_path, clips) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": width, "height": height})
        base.open_place(app, page, place)
        sent: list[str] = []
        page.on("request", lambda r: sent.append(r.url) if r.method == "POST" else None)
        before = app.runtime.snapshot()
        kmod._open_source(page, place, "edit")
        description = page.get_by_test_id(f"{place}-description")
        description.press_sequentially("she stands by the window")
        with page.expect_request(lambda r: r.method == "POST" and r.url.endswith((SENT[place], "/api/keyframes/edit")),
                                 timeout=TIMEOUT * 1000) as first:  # fmt: skip
            description.press("Enter")
        result = page.get_by_test_id(f"{place}-result")
        if first.value.url.endswith("/api/keyframes/edit"):
            expect(result).to_be_visible(timeout=TIMEOUT * 1000)
        base.settle(page)
        player._shot(page, f"w79-q32-enter-{place}-{width}")
        assert first.value.url.endswith("/api/keyframes/edit"), first.value.url  # the edit, not the form around it
        assert not [u for u in sent if u.endswith(SENT[place])], sent
        after = app.runtime.snapshot()
        assert (after.epoch, len(after.records)) == (before.epoch, len(before.records))
        expect(result).to_be_visible()
        assert [u for u in sent if u.endswith("/api/keyframes/edit")] != []
        expect(description).to_have_value("she stands by the window")
        page.close()
