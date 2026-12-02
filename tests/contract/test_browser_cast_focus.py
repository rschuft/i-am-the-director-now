"""Browser contract: the Cast window leaves the keyboard's focus where the user types while the page reads the state
again, in headless Microsoft Edge, at 1280 and at 390 px.

The Cast contract's app (``test_browser_cast.py``). The user types an actor's name; halfway through, an event of the
scene (the models are selected again) makes the page read the state again. The focus stays in the name field and the
rest of the name lands there. The dialog itself takes the focus once, when it opens, and Escape still closes it.

Skips like ``test_browser_player.py``. ``IATDN_SHOTS_DIR=<folder>`` saves the screenshots.
"""

import importlib.util
import sys
from pathlib import Path

import pytest

from i_am_the_director_now.domain.types import GpuBundleRequested

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("browser_cast_focus_base", HERE / "test_browser_cast.py")
cast_contract = importlib.util.module_from_spec(_spec)
sys.modules["browser_cast_focus_base"] = cast_contract
_spec.loader.exec_module(cast_contract)
player = cast_contract.player

pytestmark = player.pytestmark
edge = player.edge
clips = player.clips
expect = player.expect
ACTIVE = "document.activeElement?.dataset.testid ?? document.activeElement?.tagName"


def _read_again(app, page) -> None:  # noqa: ANN001
    """An event of the scene that has nothing to do with the Cast; the page reads the state again."""
    before = app.runtime.snapshot().seq
    with page.expect_response(lambda r: r.url.endswith("/api/state")):
        app.runtime._deliver(GpuBundleRequested(player.GPU, "a LoRA strength", 1.0))  # noqa: SLF001
    assert app.runtime.snapshot().seq > before


@pytest.mark.parametrize("width, height", [(1280, 800), (390, 844)])
def test_the_focus_stays_in_the_field_being_typed_in_when_the_state_is_read_again(edge, clips, tmp_path, width,
                                                                                   height) -> None:  # noqa: ANN001
    with cast_contract.App(tmp_path, clips) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": width, "height": height})
        page.goto(app.base + "/")
        page.get_by_test_id("cast-open").click()
        expect(page.get_by_test_id("cast")).to_be_focused()  # the dialog takes the focus when it opens
        name = page.get_by_test_id("cast-add-name")
        name.click()
        name.press_sequentially("Made")
        for _ in range(2):  # more than once: each read renders the page again
            _read_again(app, page)
            page.evaluate("() => new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done)))")
        cast_contract._shot(page, f"w79-q23-cast-focus-{width}")
        assert page.evaluate(ACTIVE) == "cast-add-name"
        page.keyboard.type(" Up")  # the keys go on into the field (the locator's own typing would focus it first)
        expect(name).to_have_value("Made Up")
        page.keyboard.press("Escape")  # and Escape still closes it, after the page rendered again
        expect(page.get_by_test_id("cast")).to_have_count(0)
        page.close()
