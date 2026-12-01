"""Browser contract for a storyboard beat whose video failed, in headless Microsoft Edge: its card and the storyboard's
status line name only a next step that exists then, where it is, and each named step is followed here.

The storyboard rig (``test_browser_storyboard.py``: the real app and built page, the real GPU worker process in its fake
mode); a render whose words have ``[fail]`` fails for an ordinary reason while ``failing`` is set. Checked: the failed
beat holds the queue (Retry there; or Stop there, change the beat and make the video again), nothing waits (Retry in
History; or change the beat and make the video again), other directions wait (no Retry anywhere: make the video again),
and a failed opening (the page then shows Start again, and no storyboard).

Skips like ``test_browser_player.py``. ``IATDN_SHOTS_DIR=<folder>`` saves the screenshots.
"""

import importlib.util
import threading
from pathlib import Path

from i_am_the_director_now.inference.client import WorkerJobError
from i_am_the_director_now.inference.protocol import ErrorMessage

_spec = importlib.util.spec_from_file_location("browser_storyboard", Path(__file__).with_name("test_browser_storyboard.py"))
board = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(board)
player = board.player

pytestmark = player.pytestmark
edge = player.edge
clips = player.clips
expect = player.expect
TIMEOUT, UI_MS = player.TIMEOUT, player.UI_MS
REASON = "WorkerJobError: INTERNAL: scripted render failure"
IN_QUEUE = ("Retry it in the queue. To change it instead, press Stop there, then change the beat and make the video "
            "again.")  # fmt: skip
IN_HISTORY = "Retry it in History, or change the beat and make the video again."
AGAIN = "Make the video again (you can change the beat first)."
# Every text a card's line or the storyboard's status line shows, from now on.
RECORD = """() => {
  window.__lines = [];
  const note = () => document.querySelectorAll('[data-testid=beat-status], [data-testid=storyboard-status]')
    .forEach((el) => { if (!window.__lines.includes(el.textContent)) window.__lines.push(el.textContent); });
  new MutationObserver(note).observe(document.body, { childList: true, subtree: true, characterData: true });
  note();
}"""


class App(board.App):
    """The storyboard rig; ``failing``: renders whose words have ``[fail]`` fail."""

    def __init__(self, root: Path, clips_: list[Path]) -> None:
        super().__init__(root, clips_)
        self.failing = threading.Event()
        self.failing.set()
        real = self.renderer.render

        def render(request, *, timeout_s: float, on_progress=None):  # noqa: ANN001, ANN202
            if "[fail]" in request.prompt and self.failing.is_set():
                raise WorkerJobError(ErrorMessage(request.job_id, "INTERNAL", "scripted render failure", False))
            return real(request, timeout_s=timeout_s, on_progress=on_progress)

        self.renderer.render = render


def _open(app, page) -> None:  # noqa: ANN001
    """A scene whose opening works, the director off, its storyboard open."""
    page.set_viewport_size({"width": 1280, "height": 1000})
    page.goto(app.base + "/")
    player._upload(page, "she smiles")
    app.published(app.record(lambda r: r.kind == "seeded_opening").revision)
    expect(page.get_by_test_id("status")).to_contain_text("Ready", timeout=UI_MS)
    page.get_by_test_id("director-switch").click()
    page.get_by_test_id("storyboard-toggle").click()


def _beat(page, words: str, i: int):  # noqa: ANN001, ANN202
    board._write(page, words)
    board._picture_made(page, i)
    return board._cards(page).nth(i)


def _make(page) -> None:  # noqa: ANN001
    page.get_by_test_id("storyboard-render-all").click()
    page.get_by_test_id("storyboard-confirm-go").click()


def _change(page, card, words: str, i: int) -> None:  # noqa: ANN001
    """Change the beat's words on its card (a draft again, with a new end picture)."""
    made = len(card.get_by_test_id("beat-thumb").all())
    assert made == 1
    card.get_by_test_id("beat-text").click()
    box = card.get_by_test_id("beat-input")
    box.fill(words)
    card.get_by_test_id("beat-save").click()
    expect(card).to_have_attribute("data-state", "draft", timeout=UI_MS)
    expect(card.get_by_test_id("beat-text")).to_have_text(words)
    board._picture_made(page, i)


def _says(page, card, number: int, step: str, name: str) -> None:  # noqa: ANN001
    """The card and the storyboard's status line name ``step``."""
    expect(card).to_have_attribute("data-state", "failed", timeout=TIMEOUT * 1000)
    expect(card.get_by_test_id("beat-status")).to_have_text(f"The video failed: {REASON}. {step}", timeout=UI_MS)
    expect(page.get_by_test_id("storyboard-status")).to_have_text(f"Beat {number}'s video failed. {step}", timeout=UI_MS)
    page.get_by_test_id("storyboard-status").scroll_into_view_if_needed()
    board._settle(page)
    player._shot(page, f"w65b-{name}")


def test_a_failed_beat_that_holds_the_queue_is_retried_there_or_changed_after_stop(edge, clips, tmp_path) -> None:  # noqa: ANN001
    with App(tmp_path, clips) as app:
        page = edge.new_page()
        _open(app, page)
        first = _beat(page, "she waves [fail]", 0)
        second = _beat(page, "she turns around", 1)

        # The second way: Stop there, change the beat, make the video again; both are made, in order.
        _make(page)
        _says(page, first, 1, IN_QUEUE, "held-queue")
        expect(page.get_by_test_id("queue-held-retry")).to_be_visible()
        page.get_by_test_id("queue-stop").click()
        expect(second).to_have_attribute("data-state", "draft", timeout=UI_MS)
        _change(page, first, "she waves slowly", 0)
        expect(page.get_by_test_id("storyboard-render-all")).to_have_text("Make the video (2 beats)")
        _make(page)
        for card in (first, second):
            expect(card).to_have_attribute("data-state", "done", timeout=TIMEOUT * 1000)
        made = sorted((r for r in app.runtime.snapshot().records if r.status == "published"), key=lambda r: r.revision)
        assert [r.instruction for r in made][1:] == ["she waves slowly", "she turns around"]

        # The first way: Retry in the queue; the beat behind it follows.
        third = _beat(page, "she nods [fail]", 2)
        fourth = _beat(page, "she sits down", 3)
        _make(page)
        _says(page, third, 3, IN_QUEUE, "held-queue-again")
        app.failing.clear()
        page.get_by_test_id("queue-held-retry").click()
        for card in (third, fourth):
            expect(card).to_have_attribute("data-state", "done", timeout=TIMEOUT * 1000)
        page.close()


def test_a_failed_beat_nothing_waits_behind_is_retried_in_history_or_changed(edge, clips, tmp_path) -> None:  # noqa: ANN001
    with App(tmp_path, clips) as app:
        page = edge.new_page()
        _open(app, page)
        first = _beat(page, "she waves [fail]", 0)
        _make(page)
        _says(page, first, 1, IN_HISTORY, "history")
        expect(page.get_by_test_id("queue-held-retry")).to_have_count(0)  # no Retry in the queue
        _change(page, first, "she waves slowly", 0)  # the second way
        _make(page)
        expect(first).to_have_attribute("data-state", "done", timeout=TIMEOUT * 1000)

        second = _beat(page, "she nods [fail]", 1)  # the first way
        _make(page)
        _says(page, second, 2, IN_HISTORY, "history-again")
        failed = app.record(lambda r: r.status == "failed" and r.instruction.startswith("she nods"))
        page.get_by_test_id("history").locator("summary").first.click()
        item = page.get_by_test_id("history").locator(f".history-item[data-revision='{failed.revision}']")
        app.failing.clear()
        item.get_by_test_id("history-retry").click()
        expect(second).to_have_attribute("data-state", "done", timeout=TIMEOUT * 1000)
        page.close()


def test_a_failed_beat_with_no_retry_anywhere_names_what_works(edge, clips, tmp_path) -> None:  # noqa: ANN001
    """It was taken out of the queue it held, and other directions wait: neither the queue nor History offers Retry."""
    with App(tmp_path, clips) as app:
        page = edge.new_page()
        _open(app, page)
        first = _beat(page, "she waves [fail]", 0)
        page.get_by_test_id("storyboard-render-all").click()
        reached, release = app.renderer.hold("continuation", "diffusion", 2)
        page.get_by_test_id("direction").fill("she turns around")
        page.get_by_test_id("storyboard-confirm-go").click()
        expect(first).to_have_attribute("data-state", "failed", timeout=TIMEOUT * 1000)
        failed = app.record(lambda r: r.status == "failed")
        page.get_by_test_id("direction").press("Enter")  # it renders, held at its second step
        assert reached.wait(TIMEOUT)
        expect(page.get_by_test_id("direction")).to_have_value("", timeout=UI_MS)
        player._direct(page, "she sits down")  # and this one waits
        expect(page.get_by_test_id("queue-item")).to_have_count(1, timeout=UI_MS)
        _says(page, first, 1, AGAIN, "no-retry")
        expect(page.get_by_test_id("queue-held-retry")).to_have_count(0)
        page.get_by_test_id("history").locator("summary").first.click()
        item = page.get_by_test_id("history").locator(f".history-item[data-revision='{failed.revision}']")
        expect(item.get_by_test_id("history-error")).to_be_visible(timeout=UI_MS)
        expect(item.get_by_test_id("history-retry")).to_have_count(0)
        app.failing.clear()
        _make(page)  # what it names works while the other directions are on their way
        expect(first).to_have_attribute("data-state", "queued", timeout=UI_MS)
        app.renderer.holds.clear()
        release.set()
        expect(first).to_have_attribute("data-state", "done", timeout=TIMEOUT * 1000)
        page.close()


def test_a_failed_opening_shows_start_again_and_never_a_retry_that_is_not_there(edge, clips, tmp_path) -> None:  # noqa: ANN001
    """The page shows no storyboard once its scene's opening failed, but Start again; until then, and at every moment in
    between, no card and no status line names the queue or History."""
    with App(tmp_path, clips) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": 1280, "height": 1000})
        page.goto(app.base + "/")
        page.get_by_test_id("seed-file").set_input_files(str(player.IMAGE))
        page.get_by_test_id("seed-storyboard").click()
        _beat(page, "she waves [fail]", 0)
        _beat(page, "she turns around", 1)
        page.evaluate(RECORD)
        _make(page)
        failed = app.record(lambda r: r.kind == "seeded_opening" and r.status == "failed")
        box = page.get_by_test_id("failed-opening")
        expect(box).to_be_visible(timeout=TIMEOUT * 1000)
        expect(page.get_by_test_id("status")).to_contain_text("The opening failed")
        expect(page.locator("[data-testid=storyboard][data-scope=scene]")).to_have_count(0)
        lines = page.evaluate("window.__lines")
        assert [t for t in lines if "failed" in t and ("in the queue" in t or "in History" in t)] == []
        box.scroll_into_view_if_needed()
        board._settle(page)
        player._shot(page, "w65b-failed-opening")
        # The storyboard itself, as the app has it then: its card and its status line are what the rules are tested on.
        view = app.runtime.storyboard_view("scene")
        assert [b["state"] for b in view["beats"]] == ["failed", "failed"] and view["can_render"] is False
        assert [b["opening"] for b in view["beats"]] == [True, False]
        app.failing.clear()
        page.get_by_test_id("start-again").click()
        again = app.record(lambda r: r.kind == "seeded_opening" and r.revision > failed.revision)
        app.published(again.revision)
        expect(box).to_have_count(0, timeout=UI_MS)
        page.close()
