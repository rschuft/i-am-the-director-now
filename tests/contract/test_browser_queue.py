"""Browser contract of the direction queue (post-S13 W2, the Owner's decision "Several entered directions should
queue"): the built page in headless Microsoft Edge against the real app and the real :class:`SceneRuntime`, with the
synthetic clips and fake services of ``test_browser_player.py``.

Four directions typed quickly queue near the direction bar (their words, their place in line, Remove); one is
removed; the other three render in the order typed and the History shows them published in order and the removed one
"removed by you". A full queue keeps the typed words and says so; Stop clears the queue and the page says how many
waiting directions were cleared (W53: until something waits again). Post-S13 W3: Replay, play-from and watching another
scene leave the queue alone.

Skips like ``test_browser_player.py``. ``IATDN_SHOTS_DIR=<folder>`` saves full-page screenshots of each state.
"""

import importlib.util
import os
import threading
from pathlib import Path

_spec = importlib.util.spec_from_file_location("browser_player", Path(__file__).with_name("test_browser_player.py"))
player = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(player)
_tspec = importlib.util.spec_from_file_location("browser_timeline", Path(__file__).with_name("test_browser_timeline.py"))
timeline = importlib.util.module_from_spec(_tspec)
_tspec.loader.exec_module(timeline)

pytestmark = player.pytestmark
edge = player.edge
clips = player.clips
expect = player.expect
TIMEOUT, UI_MS = player.TIMEOUT, player.UI_MS

TYPED = ("she sets the table", "she pours the wine", "she lights the candles", "she sits down")


def _shot(page, name: str) -> None:
    folder = os.environ.get("IATDN_SHOTS_DIR")
    if folder:
        page.wait_for_function("() => document.getAnimations().every((a) => a.playState !== 'running' || "
                               "a.effect?.getTiming().iterations === Infinity)", timeout=UI_MS)  # fmt: skip
        page.screenshot(path=str(Path(folder) / f"w2-{name}.png"), full_page=True)


def _type(page, text: str) -> None:
    """Type a direction and send it; returns once the page accepted it (the box is empty again)."""
    box = page.get_by_test_id("direction")
    box.fill(text)
    box.press("Enter")
    expect(box).to_have_value("", timeout=UI_MS)


def _ready_scene(app, page) -> None:
    page.goto(app.base + "/")
    player._upload(page)  # an image-only scene: A0 is the upload
    app.published(app.record(lambda r: r.kind == "literal_anchor").revision)
    expect(page.get_by_test_id("direction")).to_be_enabled(timeout=UI_MS)


def test_four_quick_directions_queue_one_is_removed_and_the_rest_render_in_order(edge, clips, tmp_path) -> None:
    app = player.App(tmp_path, clips)
    with app:
        page = edge.new_page()
        _ready_scene(app, page)
        app.renderer.gates["continuation"] = gate = threading.Event()
        for text in TYPED:
            _type(page, text)
        queue = page.get_by_test_id("queue")
        items = queue.get_by_test_id("queue-item")
        # The first one is being made; the other three wait in the order typed, each with its place and Remove.
        expect(items).to_have_count(3, timeout=UI_MS)
        expect(queue.locator(".queue-text")).to_have_text([f"“{t}”" for t in TYPED[1:]])
        expect(queue.locator(".queue-place")).to_have_text(["1", "2", "3"])
        expect(queue.get_by_test_id("queue-count")).to_have_text("3 of 8 waiting")
        expect(queue.get_by_test_id("queue-remove")).to_have_count(3)
        # W6b: the queue strip is the one place for queue status (no "Queued #3" note under the bar while it shows).
        expect(page.get_by_test_id("direction-note")).to_have_count(0)
        _shot(page, "queue-four-typed")

        removed = app.record(lambda r: r.instruction == TYPED[2]).revision
        items.nth(1).get_by_test_id("queue-remove").click()  # "she lights the candles"
        expect(items).to_have_count(2, timeout=UI_MS)
        expect(queue.locator(".queue-text")).to_have_text([f"“{TYPED[1]}”", f"“{TYPED[3]}”"])
        expect(queue.locator(".queue-place")).to_have_text(["1", "2"])
        assert app.runtime.snapshot().record(removed).status == "removed"
        _shot(page, "queue-one-removed")

        gate.set()
        kept = [app.record(lambda r, t=t: r.instruction == t).revision for t in (TYPED[0], TYPED[1], TYPED[3])]
        bundles = [app.published(r) for r in kept]
        expect(page.get_by_test_id("queue")).to_have_count(0, timeout=UI_MS)  # nothing waits any more
        order = [e.revision for e in app.runtime.events_after(0) if e.kind == "bundle.published"]
        assert order[-3:] == kept  # rendered and published in the order typed
        assert player._wait_order(page, 3)[:3] == bundles  # and played in that order

        page.get_by_test_id("history").locator("summary").first.click()
        history = page.get_by_test_id("history")
        for revision in kept:
            item = history.locator(f".history-item[data-revision='{revision}']")
            expect(item).to_have_attribute("data-status", "published", timeout=UI_MS)
        gone = history.locator(f".history-item[data-revision='{removed}']")
        expect(gone).to_have_attribute("data-status", "removed")
        expect(gone.locator(".pill").filter(has_text="removed by you")).to_have_count(1)
        expect(gone.get_by_test_id("history-queue")).to_have_text("Removed from the queue by you before it was made.")
        expect(gone.locator(".history-instruction")).to_have_text(f"“{TYPED[2]}”")
        gone.scroll_into_view_if_needed()
        _shot(page, "history-after")
        statuses = {r.revision: str(r.status) for r in app.runtime.snapshot().records}
        player._evidence("w2-history", {"kept": kept, "removed": removed, "published_order": order[-3:],
                                        "statuses": {str(r): statuses[r] for r in (*kept, removed)}})  # fmt: skip
        page.close()


def test_a_full_queue_keeps_the_words_and_stop_clears_it(edge, clips, tmp_path) -> None:
    app = player.App(tmp_path, clips)
    with app:
        page = edge.new_page()
        _ready_scene(app, page)
        page.get_by_test_id("director-switch").click()  # director off: each direction is its own prompt
        app.renderer.gates["continuation"] = gate = threading.Event()
        for n in range(9):  # one rendering, eight waiting
            _type(page, f"step {n}")
        expect(page.get_by_test_id("queue").get_by_test_id("queue-item")).to_have_count(8, timeout=UI_MS)
        expect(page.get_by_test_id("queue-full")).to_contain_text("The queue is full (8 waiting)")
        box = page.get_by_test_id("direction")
        box.fill("one too many")
        box.press("Enter")
        expect(page.get_by_test_id("direction-note")).to_contain_text("The queue is full", timeout=UI_MS)
        expect(box).to_have_value("one too many")  # the words are kept
        _shot(page, "queue-full")

        page.get_by_test_id("queue-stop").click()
        expect(page.get_by_test_id("queue-cleared")).to_have_text("Cleared 8 waiting directions (Stop). OK", timeout=UI_MS)
        expect(page.get_by_test_id("queue-item")).to_have_count(0)
        _shot(page, "queue-stopped")
        page.get_by_test_id("queue-cleared-ok").click()
        expect(page.get_by_test_id("queue-cleared")).to_have_count(0)

        gate.set()  # the one being made still finishes
        app.published(app.record(lambda r: r.instruction == "step 0").revision)
        cleared = [r for r in app.runtime.snapshot().records if (r.queue or {}).get("cleared")]
        assert sorted((r.queue["cleared"], r.instruction) for r in cleared) == sorted(
            ("stop", f"step {n}") for n in range(1, 9))  # fmt: skip

        # W53: the notice goes by itself once something waits again ("Cleared" is no longer true).
        app.renderer.gates["continuation"] = gate = threading.Event()
        _type(page, "step 9")  # being made
        _type(page, "step 10")  # waits
        expect(page.get_by_test_id("queue-item")).to_have_count(1, timeout=UI_MS)
        page.get_by_test_id("queue-stop").click()
        expect(page.get_by_test_id("queue-cleared")).to_have_text("Cleared 1 waiting direction (Stop). OK", timeout=UI_MS)
        _type(page, "step 11")
        expect(page.get_by_test_id("queue-item")).to_have_count(1, timeout=UI_MS)
        expect(page.get_by_test_id("queue")).not_to_contain_text("Cleared")
        gate.set()
        app.published(app.record(lambda r: r.instruction == "step 11").revision)
        expect(page.get_by_test_id("queue-cleared")).to_have_count(0)
        page.close()


def test_playback_never_clears_the_queue(edge, clips, tmp_path) -> None:
    """Post-S13 W3 (fix-forward of W2): Replay, the segment strip, History "Play from here" and watching an earlier
    scene are playback only; the current scene keeps generating behind them and its queue stays as it was."""
    app = player.App(tmp_path, clips)
    with app:
        page = edge.new_page()
        page.goto(app.base + "/")
        first, second = timeline._two_scenes(page, app)  # scene 1: 2 segments; scene 2 (current): 3 segments
        player._wait_playing(page, second[0])
        app.renderer.gates["continuation"] = gate = threading.Event()
        for n in range(3):
            _type(page, f"waiting {n}")
        items = page.get_by_test_id("queue").get_by_test_id("queue-item")
        expect(items).to_have_count(2, timeout=UI_MS)  # one rendering, two waiting

        page.get_by_test_id("replay").click()
        page.get_by_test_id("play-from-2").click()
        timeline._open(page, "history")
        page.get_by_test_id("history").locator(".history-item[data-status='published']").first.get_by_test_id(
            "history-play-from").click()  # fmt: skip
        expect(items).to_have_count(2)
        _shot(page, "queue-after-replay-and-play-from")
        timeline._open(page, "scenes")
        page.get_by_test_id("scene-open-1").click()
        expect(page.get_by_test_id("other-scene")).to_be_visible(timeout=UI_MS)
        expect(items).to_have_count(2)  # the current scene's queue stays on screen while scene 1 is watched
        _shot(page, "queue-while-watching-scene-1")
        assert page.get_by_test_id("queue-cleared").count() == 0
        snap = app.runtime.snapshot()
        assert snap.queue_cleared is None and len(snap.queued_revisions) + (snap.pending_revision is not None) == 2

        gate.set()  # generation went on in the background: all three render, in order
        made = [app.published(app.record(lambda r, n=n: r.instruction == f"waiting {n}").revision) for n in range(3)]
        assert len(set(made)) == 3
        assert not any((r.queue or {}).get("cleared") for r in app.runtime.snapshot().records)
        page.close()
