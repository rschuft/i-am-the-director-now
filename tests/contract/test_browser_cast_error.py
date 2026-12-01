"""Browser contract for a refused action in a long Cast dialog, in headless Microsoft Edge: the user reads why without
scrolling, where they were working, at 1280 and at 390 px.

The training contract's app (``test_browser_training.py``: the real runtime, API and built page), with ten photos, so the
dialog is much longer than the window. Checked after the click, with no scroll by the test: the refusal is all in the
window, nothing covers it, it covers neither the control that was used nor the dialog's last content, it is an alert,
the focus did not go elsewhere, and the next action clears it. From Train, whose card cannot hold the trainer, and from
the last photo, whose other crop is refused; each also with its control at the very bottom of the dialog.

Skips like ``test_browser_player.py``. ``IATDN_SHOTS_DIR=<folder>`` saves the screenshots.
"""

import importlib.util
import sys
from pathlib import Path

import pytest

from i_am_the_director_now.device_memory import Card
from i_am_the_director_now.persistence.training import TrainingRows
from i_am_the_director_now.training import handoff

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("browser_training", HERE / "test_browser_training.py")
training_contract = importlib.util.module_from_spec(_spec)
sys.modules["browser_training"] = training_contract
_spec.loader.exec_module(training_contract)
cast_contract = training_contract.cast_contract
player = training_contract.player

pytestmark = player.pytestmark
edge = player.edge
clips = player.clips
expect = player.expect
SIZES = ((1280, 800), (390, 844))
PHOTOS = 10
TOO_SMALL = "training an actor needs 28 GB of free video memory, so it cannot run on this card"
NO_CROP = "too large for a 768x448 crop"

# What covers an element (its rounded corners left out): at its middle, along its edges, what is on top that is not the
# element itself or a part of it.
COVERED_BY = """(el) => {
  const r = el.getBoundingClientRect();
  const points = [[0.5, 0.5], [0.5, 0.05], [0.5, 0.95], [0.02, 0.5], [0.98, 0.5]];
  return points.flatMap(([x, y]) => {
    const top = document.elementFromPoint(r.left + r.width * x, r.top + r.height * y);
    return top !== null && el.contains(top) ? [] : [`${x},${y}: ${top?.outerHTML.slice(0, 160)} over ${JSON.stringify(r)}`];
  });
}"""
# How far the element's bottom is above its dialog's (px); ``SCROLL_DOWN`` scrolls the dialog until that is 2 (if it can).
ABOVE = "(el) => el.closest('[role=dialog]').getBoundingClientRect().bottom - el.getBoundingClientRect().bottom"
SCROLL_DOWN = f"(el) => {{ el.closest('[role=dialog]').scrollTop -= ({ABOVE})(el) - 2; }}"


def _at_the_bottom(page, control, width: int) -> None:  # noqa: ANN001
    """``control`` is at the dialog's very bottom, where the refusal will be (in a lower window when it is so near the
    dialog's start that the dialog cannot scroll that far)."""
    control.evaluate(SCROLL_DOWN)
    over = control.evaluate(ABOVE)
    if over > 4:
        page.set_viewport_size({"width": width, "height": round(page.viewport_size["height"] - over + 2)})
        control.evaluate(SCROLL_DOWN)
    expect(control).to_be_in_viewport(ratio=0.99)
    assert 0 <= control.evaluate(ABOVE) <= 6


def _seen(page, control, name: str) -> None:  # noqa: ANN001
    """The refusal is readable and the control is still there, both without a scroll by the test."""
    refused = page.get_by_test_id("cast-error")
    expect(refused).to_be_in_viewport(ratio=0.99)
    expect(refused).to_have_count(1)
    expect(refused).to_have_attribute("role", "alert")
    cast_contract._settle(page)
    assert refused.evaluate(COVERED_BY) == [], name
    expect(control).to_be_in_viewport(ratio=0.99)
    assert control.evaluate(COVERED_BY) == [], name
    assert page.evaluate("document.activeElement?.dataset.testid ?? document.activeElement?.tagName") not in (
        "cast-error", "cast-close"), name  # fmt: skip
    cast_contract._shot(page, f"w65b-{name}")


@pytest.mark.parametrize("action", ["train", "photo"])
@pytest.mark.parametrize("width, height", SIZES)
def test_a_refusal_is_seen_where_the_user_works(edge, clips, tmp_path, monkeypatch, width, height, action) -> None:
    with training_contract.App(tmp_path, clips, training_contract.training_fakes) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": width, "height": height})
        page.goto(app.base + "/")
        page.get_by_test_id("cast-open").click()
        page.get_by_test_id("cast-add-name").fill("Ada")
        page.get_by_test_id("cast-add-submit").click()
        expect(page.get_by_test_id("cast-actor")).to_have_count(1)
        page.get_by_test_id("cast-photo-files").set_input_files(
            [str(p) for p in training_contract._photos(tmp_path, PHOTOS)])
        expect(page.get_by_test_id("cast-photo")).to_have_count(PHOTOS)
        app.runtime.cast.wait_captions(player.TIMEOUT)
        expect(page.get_by_test_id("cast-progress")).to_have_count(0, timeout=player.UI_MS)  # the page shows them too
        train = page.get_by_test_id("actor-train")
        expect(train).to_be_enabled()
        dialog = page.get_by_test_id("cast")
        assert dialog.evaluate("(el) => el.scrollHeight > 2 * el.clientHeight")  # long, as with a real cast
        refused = page.get_by_test_id("cast-error")

        # Train on a card that cannot hold the trainer, or the last photo's other crop, which its face does not fit:
        # from where the control is, then with it at the very bottom of the dialog.
        monkeypatch.setattr(handoff, "read_card", lambda: Card(23.0, 24.0))
        control, text = {
            "train": (train, TOO_SMALL),
            "photo": (page.get_by_test_id("cast-photo").last.get_by_test_id("cast-orientation"), NO_CROP),
        }[action]
        for place in ("as-it-is", "at-the-bottom"):
            if place == "at-the-bottom":
                page.get_by_test_id("cast-photo").last.get_by_test_id("cast-framing-head").click()  # clears it
                expect(refused).to_have_count(0)
                _at_the_bottom(page, control, width)
            control.click()
            expect(refused).to_contain_text(text)
            _seen(page, control, f"{action}-{place}-{width}")
        assert TrainingRows(app.runtime.store).jobs() == []

        # The end of the dialog is not hidden behind it, and the next action clears it.
        dialog.evaluate("(el) => { el.scrollTop = el.scrollHeight; }")
        end = page.get_by_test_id("cast-photo").last.get_by_test_id("cast-caption")
        expect(end).to_be_in_viewport(ratio=0.99)
        assert end.evaluate(COVERED_BY) == []
        page.get_by_test_id("cast-photo").last.get_by_test_id("cast-framing-body").click()
        expect(refused).to_have_count(0)
        page.close()
