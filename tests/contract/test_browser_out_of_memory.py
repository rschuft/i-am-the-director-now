"""Browser contract for a video render that ran out of the card's memory, in headless Microsoft Edge: the built page says
what may help, in every place that error reaches, readable and not cut off in a wide and in a narrow window.

The app is the real one, and every render goes through the REAL GPU worker process in its test-only fake mode (the
storyboard rig), which answers words with ``[fake:oom]`` with its own out-of-memory error. Checked: the failed opening
(whose Start again keeps the scene's size), a direction (the status line, and the history with the raw error under
Details), a direction that holds the queue, a storyboard's card and a preview.

Skips like ``test_browser_player.py``. ``IATDN_SHOTS_DIR=<folder>`` saves the screenshots.
"""

import importlib.util
from pathlib import Path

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
WIDTHS = (1280, 390)
CLOSE = "The GPU ran out of memory. Close other programs that use the GPU and try again."
SEGMENT = (f"{CLOSE} A lower Longest segment, or a smaller Render size for a new scene, may also help (Settings > "
           "General).")  # fmt: skip
OPENING = (f"{CLOSE} In Settings > General, a lower Longest segment may also help. So may a smaller Render size, if you "
           "choose the image again: Start again keeps this scene's size.")  # fmt: skip
RETRY = "Retry it in History, or change the beat and make the video again."  # nothing waits behind it

# How much of the element's text is cut off: by its own box, by an ancestor that clips, or by the window's sides (px).
CUT = """(el) => {
  const range = document.createRange();
  range.selectNodeContents(el);
  const text = range.getBoundingClientRect();
  let cut = Math.max(0, el.scrollWidth - el.clientWidth, el.scrollHeight - el.clientHeight);
  for (let p = el; p && p !== document.body; p = p.parentElement) {
    if (getComputedStyle(p).overflowX === 'visible') continue;
    const box = p.getBoundingClientRect();
    cut = Math.max(cut, box.left - text.left, text.right - box.right);
  }
  return Math.round(Math.max(cut, -text.left, text.right - window.innerWidth));
}"""


def _readable(page, locator, text: str, name: str) -> None:  # noqa: ANN001
    """``locator`` shows exactly ``text``, all of it, in a wide and in a narrow window."""
    for width in WIDTHS:
        page.set_viewport_size({"width": width, "height": 900})
        locator.scroll_into_view_if_needed()
        expect(locator).to_have_text(text, timeout=UI_MS)
        expect(locator).to_be_in_viewport(ratio=0.99)
        assert locator.evaluate(CUT) <= 1, (name, width)
        board._settle(page)
        player._shot(page, f"w65-{name}-{width}")
    page.set_viewport_size({"width": WIDTHS[0], "height": 900})


def _start(app, page) -> None:  # noqa: ANN001
    """A scene whose opening works, the director off (each direction is its own prompt)."""
    player._upload(page, "she smiles")
    app.published(app.record(lambda r: r.kind == "seeded_opening" and r.instruction == "she smiles").revision)
    expect(page.get_by_test_id("status")).to_contain_text("Ready", timeout=UI_MS)
    page.get_by_test_id("director-switch").click()


def _type(page, text: str) -> None:  # noqa: ANN001
    player._direct(page, text)
    expect(page.get_by_test_id("direction")).to_have_value("", timeout=UI_MS)  # accepted


def _history(page, revision: int):  # noqa: ANN001, ANN202
    item = page.get_by_test_id("history").locator(f".history-item[data-revision='{revision}']")
    if not item.is_visible():
        page.get_by_test_id("history").locator("summary").first.click()
    return item


def test_a_failed_opening_says_what_may_help_and_that_start_again_keeps_its_size(edge, clips, tmp_path) -> None:  # noqa: ANN001
    with board.App(tmp_path, clips) as app:
        page = edge.new_page()
        page.goto(app.base + "/")
        player._upload(page, "she smiles [fake:oom]")
        failed = app.record(lambda r: r.kind == "seeded_opening" and r.status == "failed")
        assert failed.error.startswith("WorkerJobError: OOM: ")
        box = page.get_by_test_id("failed-opening").locator("p").first
        _readable(page, box, f"The opening failed. {OPENING}", "opening")
        item = _history(page, failed.revision)
        _readable(page, item.get_by_test_id("history-error"), OPENING, "opening-history")
        # It is true: a smaller size chosen now is the next new scene's, and Start again keeps this one's.
        size = app.runtime.snapshot().profile
        app.runtime.store.save_preferences({"width": 576, "height": 320})
        page.get_by_test_id("start-again").click()
        again = app.record(lambda r: r.kind == "seeded_opening" and r.revision > failed.revision)
        assert (again.render_profile.width, again.render_profile.height) == (size.width, size.height)
        app.record(lambda r: r.revision == again.revision and r.status == "failed")
        page.close()


def test_a_direction_a_card_and_a_preview_say_what_may_help(edge, clips, tmp_path) -> None:  # noqa: ANN001
    with board.App(tmp_path, clips) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": WIDTHS[0], "height": 900})
        page.goto(app.base + "/")
        _start(app, page)

        # A direction, nothing behind it: the status line and the history (the raw error stays under Details).
        _type(page, "she waves [fake:oom]")
        failed = app.record(lambda r: r.status == "failed")
        detail = page.get_by_test_id("status").locator(".status-detail")
        _readable(page, detail, SEGMENT, "status")
        item = _history(page, failed.revision)
        _readable(page, item.get_by_test_id("history-error"), SEGMENT, "history")
        details = item.get_by_test_id("history-error-details")
        details.locator("summary").click()
        expect(details.locator("pre")).to_have_text(failed.error)
        assert "OOM" in failed.error and "CUDA out of memory" in failed.error

        # One that holds the queue: the status and the queue say what to do, and the history why it failed.
        reached, release = app.renderer.hold("continuation", "diffusion", 2)
        _type(page, "she turns around")
        assert reached.wait(TIMEOUT)
        _type(page, "she nods [fake:oom]")
        _type(page, "she sits down")
        app.runtime.wait_until(lambda s: len(s.queued_revisions) == 1, TIMEOUT)
        release.set()
        app.renderer.holds.clear()
        app.runtime.wait_until(lambda s: s.held_revision is not None, TIMEOUT)
        held = app.runtime.snapshot().held_revision
        expect(page.get_by_test_id("queue-held")).to_contain_text("Retry it or remove it to go on.", timeout=UI_MS)
        expect(detail).to_have_text(f"Direction #{held} failed: retry it or remove it to go on.")
        expect(_history(page, held).get_by_test_id("history-error")).to_have_text(SEGMENT)
        page.get_by_test_id("queue-stop").click()
        expect(page.get_by_test_id("queue-held")).to_have_count(0, timeout=UI_MS)

        # A preview: in plain words too (it showed the worker's own error before).
        page.get_by_test_id("direction").fill("she looks up [fake:oom]")
        kmod._open_source(page, "keyframe", "frame")
        page.get_by_test_id("keyframe-preview-go").click()
        _readable(page, page.get_by_test_id("keyframe-error"), SEGMENT, "preview")
        page.close()


def test_a_storyboards_card_says_what_may_help(edge, clips, tmp_path) -> None:  # noqa: ANN001
    with board.App(tmp_path, clips) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": WIDTHS[0], "height": 900})
        page.goto(app.base + "/")
        _start(app, page)
        page.get_by_test_id("storyboard-toggle").click()
        board._write(page, "she waves [fake:oom]")
        board._picture_made(page, 0)
        page.get_by_test_id("storyboard-render-all").click()
        page.get_by_test_id("storyboard-confirm-go").click()
        card = board._cards(page).nth(0)
        expect(card).to_have_attribute("data-state", "failed", timeout=TIMEOUT * 1000)
        said = SEGMENT.replace(" and try again", "")  # the card's own Try again makes its end picture
        _readable(page, card.get_by_test_id("beat-status"), f"The video failed. {said} {RETRY}", "card")
        assert app.runtime.faults == []
        page.close()
