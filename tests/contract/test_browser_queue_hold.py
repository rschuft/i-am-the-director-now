"""Browser contract of a restored queue that waits for the user's answer (W66): the built page in headless Microsoft
Edge against the real app and the real :class:`SceneRuntime`, with the synthetic clips and fake services of
``test_browser_player.py`` and the app's downloads over a local fake Hub.

A direction's render is cut off by the app's stop with others behind it; the next launch has no director's model. The
question is asked; an unrelated event (the models are selected again) starts nothing, before an answer and after it.
After a No the direction typed as-is is made, and the queue says why the next one waits and what to do; a direction
typed now waits behind it; Download there lets all of it go on, in order. At 1280 and 390 px, what the user sees after
an action is checked without scrolling.

Skips like ``test_browser_player.py``. ``IATDN_SHOTS_DIR=<folder>`` saves the screenshots.
"""

import importlib.util
import sys
import threading
from pathlib import Path

import pytest

from i_am_the_director_now.application.runtime import SceneRuntime
from i_am_the_director_now.application.runtime_ports import ServiceDirector
from i_am_the_director_now.domain.types import GpuBundleRequested
from i_am_the_director_now.persistence.store import MediaRoots, SqliteSceneStore

HERE = Path(__file__).resolve().parent


def _load(name: str, path: Path):  # noqa: ANN202
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


downloads = _load("browser_model_downloads", HERE / "test_browser_model_downloads.py")
player = downloads.player
pytestmark = player.pytestmark
edge = player.edge
clips = player.clips
expect = player.expect
TIMEOUT, UI_MS = player.TIMEOUT, player.UI_MS
CUT, DIRECTED, NEW = "she opens the window", "she pours the tea", "she sits down"
OPEN = "The directions wait for your answer about a model that is not downloaded."
STOPPED = "The app stopped before it was finished."  # a direction the app's stop cut off (page_errors.STOPPED)
WAITS = (f"The directions wait for the director: “{DIRECTED}” needs it, and its model is not downloaded. Download it, "
         "or remove that direction (Stop clears them all).")  # fmt: skip


class HeldApp(player.App):
    """The next launch, without the director's model."""

    def __init__(self, root: Path, clips_: list[Path], hub, port: int) -> None:  # noqa: ANN001
        super().__init__(root, clips_, persistent=True, port=port)
        self.hub = hub

    def _factory(self, settings):  # noqa: ANN001, ANN202
        service = downloads.DirectorService(player.FakeDirector())
        self.runtime = SceneRuntime(director=ServiceDirector(None, service.prompts), renderer=self.renderer,
                                    media=self.media, gpu_bundle_id=player.GPU,
                                    store=SqliteSceneStore.open(self.db, MediaRoots.of(self.media)))  # fmt: skip
        self.runtime.downloads = downloads.download_fakes.make_app_downloads(settings, self.hub)
        self.runtime.director_missing = True
        self.runtime.start_director = lambda: service
        assert self.runtime.resume_restored_queue() is True
        return self.runtime


def _settle(page) -> None:  # noqa: ANN001
    page.wait_for_function("() => document.getAnimations().every((a) => a.playState !== 'running' || "
                           "a.effect?.getTiming().iterations === Infinity)", timeout=UI_MS)  # fmt: skip


def _unrelated(app) -> None:  # noqa: ANN001
    """The models are selected again (a LoRA strength): nothing of the queue's."""
    app.runtime._deliver(GpuBundleRequested(player.GPU, "a LoRA strength", 1.0))  # noqa: SLF001


def _nothing_made(app, page) -> None:  # noqa: ANN001
    snap = app.runtime.snapshot()
    assert (snap.active, snap.director_busy) == (None, False)
    expect(page.get_by_test_id("progress")).to_have_count(0)


@pytest.mark.parametrize("width", [1280, 390])
def test_a_restored_queue_waits_for_the_answer_and_says_what_for(edge, clips, tmp_path, width) -> None:  # noqa: ANN001
    with downloads.Hub() as hub:
        with player.App(tmp_path, clips, persistent=True) as app:
            page = edge.new_page()
            page.set_viewport_size({"width": width, "height": 900})
            page.goto(app.base + "/")
            player._upload(page)
            app.published(app.record(lambda r: r.kind == "literal_anchor").revision)
            expect(page.get_by_test_id("direction")).to_be_enabled(timeout=UI_MS)
            app.renderer.gates["continuation"] = gate = threading.Event()
            cut = app.runtime.submit_instruction(CUT, direct=True)
            app.runtime.wait_until(lambda s: s.active is not None and s.active.revision == cut, TIMEOUT)
            directed = app.runtime.submit_instruction(DIRECTED)
            runtime = app.runtime
            runtime.close(timeout_s=0.05)  # the app stops while it renders
            gate.set()
            runtime._gpu_lane.thread.join(TIMEOUT)  # noqa: SLF001
        with HeldApp(tmp_path, clips, hub, app.port) as app:
            page.goto(app.base + "/")
            question, wait = page.get_by_test_id("models-question"), page.get_by_test_id("queue-wait")
            expect(question).to_be_visible(timeout=UI_MS)
            expect(wait.locator("span")).to_have_text(OPEN, timeout=UI_MS)
            expect(page.get_by_test_id("queue-item")).to_have_count(1)
            expect(page.get_by_test_id("status")).to_contain_text("Queue waiting")
            _nothing_made(app, page)
            _settle(page)
            player._shot(page, f"w66-held-{width}-1-before")
            before = app.runtime.snapshot().seq
            with page.expect_response(lambda r: r.url.endswith("/api/state")):
                _unrelated(app)
            assert app.runtime.snapshot().seq > before  # it was an event, and the page has read the state again
            _nothing_made(app, page)
            expect(question).to_be_visible()
            expect(page.get_by_test_id("queue-item")).to_have_count(1)
            expect(page.get_by_test_id("status")).to_contain_text("Queue waiting")
            _settle(page)
            player._shot(page, f"w66-held-{width}-2-after-an-unrelated-event")

            question.get_by_test_id("models-question-cancel").click()  # No
            again = app.record(lambda r: (r.queue or {}).get("rerun_of") == cut)
            app.published(again.revision)  # typed as-is: it needs no director
            expect(wait.locator("span")).to_have_text(WAITS.replace("directions wait", "direction waits"), timeout=UI_MS)
            _unrelated(app)
            assert app.runtime.snapshot().record(directed).status == "queued"
            _nothing_made(app, page)
            switch = page.get_by_test_id("director-switch")
            if switch.get_attribute("aria-checked") != "false":
                switch.click()
            expect(switch).to_have_attribute("aria-checked", "false")
            box = page.get_by_test_id("direction")
            box.click()
            box.press_sequentially(NEW)
            box.press("Enter")  # and nothing scrolls from here on
            expect(box).to_have_value("", timeout=UI_MS)
            expect(page.get_by_test_id("queue-item")).to_have_count(2, timeout=UI_MS)
            expect(wait.locator("span")).to_have_text(WAITS, timeout=UI_MS)
            expect(wait).to_be_in_viewport(ratio=0.99)
            action = page.get_by_test_id("queue-wait-action")
            expect(action).to_have_text("Download the director")
            expect(action).to_be_in_viewport(ratio=0.99)
            _settle(page)
            player._shot(page, f"w66-held-{width}-3-a-new-direction-waits")
            _nothing_made(app, page)

            action.click()
            expect(question).to_be_visible(timeout=UI_MS)
            expect(question).to_be_in_viewport(ratio=0.99)
            question.get_by_test_id("models-question-download").click()
            app.published(directed)
            app.published(app.record(lambda r: r.instruction == NEW).revision)
            expect(page.get_by_test_id("queue")).to_have_count(0, timeout=UI_MS)
            order = [e.revision for e in app.runtime.events_after(0) if e.kind == "bundle.published"]
            assert order == [again.revision, directed, app.record(lambda r: r.instruction == NEW).revision]
            page.close()


@pytest.mark.parametrize("width", [1280, 390])
def test_stop_takes_back_a_cut_off_direction_that_waits_alone(edge, clips, tmp_path, width) -> None:  # noqa: ANN001
    """The only thing that waits is the re-run of a direction the app's stop cut off, and it needs the director, whose
    model is not there. The queue says to press Stop; Stop takes it back, and nothing is made. The header then shows
    the scene's status as it is now (no failure the user has dealt with); the History still shows the cut-off
    direction as failed, and why."""
    with downloads.Hub() as hub:
        with player.App(tmp_path, clips, persistent=True) as app:
            page = edge.new_page()
            page.set_viewport_size({"width": width, "height": 900})
            page.goto(app.base + "/")
            player._upload(page)
            app.published(app.record(lambda r: r.kind == "literal_anchor").revision)
            expect(page.get_by_test_id("direction")).to_be_enabled(timeout=UI_MS)
            app.renderer.gates["continuation"] = gate = threading.Event()
            cut = app.runtime.submit_instruction(DIRECTED)  # directed: its re-run needs the director
            app.runtime.wait_until(lambda s: s.active is not None and s.active.revision == cut, TIMEOUT)
            runtime = app.runtime
            runtime.close(timeout_s=0.05)  # the app stops while it renders
            gate.set()
            runtime._gpu_lane.thread.join(TIMEOUT)  # noqa: SLF001
        with HeldApp(tmp_path, clips, hub, app.port) as app:
            page.goto(app.base + "/")
            question, wait = page.get_by_test_id("models-question"), page.get_by_test_id("queue-wait")
            expect(question).to_be_visible(timeout=UI_MS)
            question.get_by_test_id("models-question-cancel").click()  # No
            expect(wait.locator("span")).to_contain_text("press Stop", timeout=UI_MS)
            expect(page.get_by_test_id("queue-item")).to_have_count(0)  # nothing else waits
            stop = page.get_by_test_id("queue-stop")
            expect(stop).to_be_in_viewport(ratio=0.99)
            _settle(page)
            player._shot(page, f"w79-q24-rerun-alone-{width}-1-press-stop")
            stop.click()
            # What the user sees, with no scroll: the queue took it back and says so.
            cleared = page.get_by_test_id("queue-cleared")
            expect(cleared).to_have_text("Cleared 1 waiting direction (Stop). OK", timeout=UI_MS)
            expect(cleared).to_be_in_viewport(ratio=0.99)
            expect(wait).to_have_count(0)
            expect(stop).to_have_count(0)
            expect(page.get_by_test_id("status")).not_to_contain_text("Queue waiting")
            _settle(page)
            player._shot(page, f"w79-q24-rerun-alone-{width}-2-after-stop")
            status = page.get_by_test_id("status")  # (the screenshot first: it is the evidence either way)
            expect(status.locator(".status-label")).to_have_text("Ready")
            expect(status).not_to_contain_text("failed")
            expect(status).not_to_contain_text(STOPPED)
            expect(status).to_be_in_viewport(ratio=0.99)
            snap = app.runtime.snapshot()
            assert (snap.queue_hold, snap.reruns) == (None, ())
            assert (snap.record(cut).queue or {}).get("cleared") == "stop"
            _unrelated(app)  # and nothing of it starts later
            _nothing_made(app, page)
            assert not [e for e in app.runtime.events_after(0) if e.kind == "bundle.published"]
            # The failure stays in the History.
            page.get_by_test_id("history").locator("summary").first.click()
            item = page.get_by_test_id("history").locator(f".history-item[data-revision='{cut}']")
            expect(item).to_have_attribute("data-status", "failed", timeout=UI_MS)
            # #42: what became of it, said once (Stop took back its re-run: it will not run again).
            expect(item.get_by_test_id("history-interrupted")).to_have_text(
                "The app stopped while this was being made; it was cleared from the queue (Stop) and not made again.")
            expect(item.get_by_test_id("history-queue")).to_have_count(0)
            expect(item).not_to_contain_text("will run again")
            item.scroll_into_view_if_needed()
            _settle(page)
            player._shot(page, f"w80-q42-rerun-alone-{width}-3-history")
            page.close()
