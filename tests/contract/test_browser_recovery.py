"""Browser contract of Retry, interrupted renders and crash handling (post-S13 W3): the built page in headless
Microsoft Edge against the real app and the real :class:`SceneRuntime`, with the synthetic clips and fake services of
``test_browser_player.py``.

- A failed render holds the queue; Retry on it makes it again first in line and the queue goes on.
- A GPU worker crash cuts a render off: the header says so in plain words (no ids, no exit codes), the worker is
  restarted at once, the re-run shows its "Loading the video model…" phase with the elapsed time, runs again by itself,
  then the direction behind it.
- A render cut off by an app stop runs again after the restart, first in line.

Skips like ``test_browser_player.py``. ``IATDN_SHOTS_DIR=<folder>`` saves full-page screenshots of each state.
"""

import importlib.util
import os
import threading
from pathlib import Path
from types import SimpleNamespace

from i_am_the_director_now.inference.client import WorkerCrashed, WorkerJobError
from i_am_the_director_now.inference.protocol import ErrorMessage, Progress

_spec = importlib.util.spec_from_file_location("browser_player", Path(__file__).with_name("test_browser_player.py"))
player = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(player)

pytestmark = player.pytestmark
edge = player.edge
clips = player.clips
expect = player.expect
TIMEOUT, UI_MS = player.TIMEOUT, player.UI_MS
CRASH_ID = "e0001-r000002-action"


def _shot(page, name: str) -> None:
    folder = os.environ.get("IATDN_SHOTS_DIR")
    if folder:
        page.wait_for_function("() => document.getAnimations().every((a) => a.playState !== 'running' || "
                               "a.effect?.getTiming().iterations === Infinity)", timeout=UI_MS)  # fmt: skip
        page.screenshot(path=str(Path(folder) / f"w3-{name}.png"), full_page=True)


class TroubleRenderer(player.ClipRenderer):
    """The clip renderer, plus: a render whose prompt has a ``fail`` word fails; one with a ``crash`` word crashes
    the "worker" once; ``start`` (the eager restart) waits for ``start_gate``; a render reports a ``loading`` phase and
    waits for ``load_gate`` when it is set."""

    def __init__(self, clips_) -> None:
        super().__init__(clips_)
        self.fail_words: set[str] = set()
        self.crash_words: set[str] = set()
        self.start_gate: threading.Event | None = None
        self.load_gate: threading.Event | None = None
        self.starts = 0
        self.state = "ready"

    def render(self, request, *, timeout_s: float, on_progress=None):
        gate = self.gates.get(request.mode)
        if gate is not None:  # a scripted failure or crash too waits for the test (it happens "during" the render)
            assert gate.wait(TIMEOUT)
        for word in list(self.crash_words):
            if word in request.prompt:
                self.crash_words.discard(word)
                self.state = "crashed"
                raise WorkerCrashed(f"GPU worker failed during {request.job_id} (worker exited, exit 15 (0x0000000F))")
        if any(word in request.prompt for word in self.fail_words):
            raise WorkerJobError(ErrorMessage(request.job_id, "INTERNAL", "scripted render failure", False))
        gate = self.load_gate
        if gate is not None and on_progress is not None:
            on_progress(Progress(request.job_id, "loading"))
            assert gate.wait(TIMEOUT)
            self.load_gate = None
        return super().render(request, timeout_s=timeout_s, on_progress=on_progress)

    def start(self):
        self.state = "starting"
        if self.start_gate is not None:
            assert self.start_gate.wait(TIMEOUT)
        self.starts += 1
        self.state = "ready"

    def status(self):
        return SimpleNamespace(state=self.state)

    def warming(self) -> bool:
        return False


class TroubleApp(player.App):
    def __init__(self, root: Path, clips_, **kwargs) -> None:
        super().__init__(root, clips_, **kwargs)
        self.renderer = TroubleRenderer(clips_)

    def _factory(self, settings):  # noqa: ANN001, ANN202
        runtime = super()._factory(settings)
        runtime.resume_queue()  # as start_scene_runtime does once the services are wired
        return runtime


def _type(page, text: str) -> None:
    box = page.get_by_test_id("direction")
    box.fill(text)
    box.press("Enter")
    expect(box).to_have_value("", timeout=UI_MS)


def _ready(app, page) -> None:
    page.goto(app.base + "/")
    player._upload(page)
    app.published(app.record(lambda r: r.kind == "literal_anchor").revision)
    page.get_by_test_id("director-switch").click()  # director off: each direction is its own prompt
    expect(page.get_by_test_id("direction")).to_be_enabled(timeout=UI_MS)


def test_retry_on_the_direction_holding_the_queue(edge, clips, tmp_path) -> None:
    app = TroubleApp(tmp_path, clips)
    with app:
        page = edge.new_page()
        _ready(app, page)
        app.renderer.fail_words.add("lamp")
        app.renderer.gates["continuation"] = gate = threading.Event()
        _type(page, "she switches on the lamp")
        _type(page, "she sits down")
        gate.set()
        failed = app.record(lambda r: r.instruction == "she switches on the lamp").revision
        app.runtime.wait_until(lambda s: s.held_revision == failed, TIMEOUT)
        held = page.get_by_test_id("queue-held")
        expect(held).to_contain_text("failed: 1 direction waits behind it. Retry it or remove it to go on.", timeout=UI_MS)
        expect(page.get_by_test_id("status")).to_contain_text("Queue waiting")
        expect(page.get_by_test_id("status")).not_to_contain_text("INTERNAL")
        _shot(page, "held-before-retry")
        app.renderer.fail_words.clear()
        held.get_by_test_id("queue-held-retry").click()
        again = app.record(lambda r: (r.queue or {}).get("retry_of") == failed).revision
        app.published(again)
        app.published(app.record(lambda r: r.instruction == "she sits down").revision)
        expect(page.get_by_test_id("queue-held")).to_have_count(0, timeout=UI_MS)
        page.get_by_test_id("history").locator("summary").first.click()
        item = page.get_by_test_id("history").locator(f".history-item[data-revision='{failed}']")
        expect(item.get_by_test_id("history-queue")).to_have_text(f"It held the queue until you retried it (#{again}).")
        expect(item.get_by_test_id("history-error")).to_have_text("Scripted render failure.")
        expect(item.get_by_test_id("history-error-details")).to_contain_text("Details")
        item.scroll_into_view_if_needed()
        _shot(page, "history-after-retry")
        order = [e.revision for e in app.runtime.events_after(0) if e.kind == "bundle.published"]
        sits = app.record(lambda r: r.instruction == "she sits down").revision
        assert order[-2:] == [again, sits]
        page.close()


def test_a_crash_is_said_plainly_the_worker_restarts_and_the_direction_runs_again(edge, clips, tmp_path) -> None:
    app = TroubleApp(tmp_path, clips)
    with app:
        page = edge.new_page()
        _ready(app, page)
        renderer = app.renderer
        renderer.crash_words.add("kettle")
        renderer.start_gate = started = threading.Event()
        renderer.gates["continuation"] = gate = threading.Event()
        gate.set()
        _type(page, "she fills the kettle")
        _type(page, "she pours the tea")
        status = page.get_by_test_id("status")
        expect(status).to_contain_text("The video worker stopped unexpectedly. Restarting it…", timeout=UI_MS)
        expect(status).to_contain_text("Your direction will run again.")
        expect(status).to_have_class(__import__("re").compile(r"tone-busy"))
        assert "e0001" not in status.inner_text() and "exit" not in status.inner_text()
        crashed = app.record(lambda r: r.instruction == "she fills the kettle" and (r.queue or {}).get("rerun_by"))
        rerun = crashed.queue["rerun_by"]
        progress = page.get_by_test_id("progress")
        expect(progress).to_have_attribute("data-revision", str(rerun), timeout=UI_MS)  # the re-run waits for it
        assert not any(r.revision == rerun for r in renderer.requests)  # the restart comes before its render
        _shot(page, "crash-restarting")
        renderer.load_gate = loaded = threading.Event()
        started.set()  # the worker is up again: the re-run renders and loads the video model first
        label = page.get_by_test_id("progress-label")
        expect(label).to_contain_text("loading the video model…", timeout=UI_MS)
        expect(progress).to_have_attribute("data-revision", str(rerun))
        expect(page.get_by_test_id("progress-elapsed")).to_have_text(__import__("re").compile(r"\d+ s"))
        expect(page.get_by_test_id("player-bar")).to_have_count(0)  # W6: no segment yet, no inert controls
        _shot(page, "crash-loading")
        loaded.set()
        app.published(rerun)
        tea = app.record(lambda r: r.instruction == "she pours the tea").revision
        app.published(tea)
        expect(status).to_contain_text("Ready", timeout=UI_MS)
        page.get_by_test_id("history").locator("summary").first.click()
        item = page.get_by_test_id("history").locator(f".history-item[data-revision='{crashed.revision}']")
        expect(item.get_by_test_id("history-interrupted")).to_have_text(
            f"The video worker stopped unexpectedly while this was being made; it ran again as #{rerun}.")
        expect(item.get_by_test_id("history-retry")).to_have_count(0)  # it ran again by itself
        item.scroll_into_view_if_needed()
        _shot(page, "crash-history")
        order = [e.revision for e in app.runtime.events_after(0) if e.kind == "bundle.published"]
        assert order[-2:] == [rerun, tea] and renderer.starts == 1
        page.close()


def test_a_render_cut_off_by_an_app_stop_runs_again_after_the_restart(edge, clips, tmp_path) -> None:
    app = TroubleApp(tmp_path, clips, persistent=True)
    with app:
        page = edge.new_page()
        _ready(app, page)
        app.renderer.gates["continuation"] = gate = threading.Event()
        _type(page, "she opens the window")
        _type(page, "she waves")
        cut = app.record(lambda r: r.instruction == "she opens the window").revision
        app.runtime.wait_until(lambda s: s.active is not None and s.active.revision == cut, TIMEOUT)
        runtime = app.runtime
        runtime.close(timeout_s=0.05)  # the app stops while the render runs ...
        gate.set()
        runtime._gpu_lane.thread.join(TIMEOUT)  # ... its result arrives after the stop and is never published
    renderer_clips = clips
    app = TroubleApp(tmp_path, renderer_clips, persistent=True, port=app.port)
    with app:
        page.goto(app.base + "/")
        recovery = app.runtime.recovery
        assert recovery.reruns == (cut,) and recovery.interrupted == (cut,)
        rerun = app.record(lambda r: (r.queue or {}).get("rerun_of") == cut).revision
        app.published(rerun)
        waves = app.record(lambda r: r.instruction == "she waves").revision
        app.published(waves)
        page.get_by_test_id("history").locator("summary").first.click()
        item = page.get_by_test_id("history").locator(f".history-item[data-revision='{cut}']")
        expect(item.get_by_test_id("history-interrupted")).to_have_text(
            f"The app stopped while this was being made; it ran again as #{rerun}.", timeout=UI_MS)  # fmt: skip
        item.scroll_into_view_if_needed()
        _shot(page, "restart-history")
        order = [e.revision for e in app.runtime.events_after(0) if e.kind == "bundle.published"]
        assert order == [rerun, waves]
        page.close()
