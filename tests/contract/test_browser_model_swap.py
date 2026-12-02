"""Browser contract for one model at a time on a small card (ADR 0031), in headless Microsoft Edge.

The app is the real one (real :class:`SceneRuntime`, GPU owner, API and built ``web/dist``) and the video worker is the
REAL GPU worker process in its test-only fake mode: its stop, its exit and its next start are real. The image editor is
a fake that writes a real picture on a card that is always small. Checked, in the user's order: a picture for the next
direction says that the video model is being unloaded and, while it is made, that it loads again for the next segment;
the worker's process is gone before the image model is used; a second picture unloads nothing; the direction releases
the image model first, then says that the video model loads, and a new worker process renders it. The storyboard's
beats say the same.

Skips like ``test_browser_player.py``. ``IATDN_SHOTS_DIR=<folder>`` saves the screenshots.
"""

import importlib.util
import threading
from pathlib import Path

_spec = importlib.util.spec_from_file_location("browser_keyframes", Path(__file__).with_name("test_browser_keyframes.py"))
kmod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(kmod)
settings_mod = kmod.settings_mod
player = kmod.player

pytestmark = player.pytestmark
edge = player.edge
clips = player.clips
expect = player.expect
TIMEOUT = player.TIMEOUT
UNLOADING = "Unloading the video model for the end picture; it loads again for the next segment…"
NOW = "Unloading the video model for this picture; it loads again for the next segment…"
NEXT = "The video model is unloaded for it and loads again for the next segment."


class OneAtATimeEditor(kmod.FakeEditor):
    """The fake editor on a small card; ``hold`` keeps a picture being made. ``log`` records the order of events, with
    whether a worker process was alive when the image model was used."""

    def __init__(self, log: list, worker_alive) -> None:  # noqa: ANN001
        super().__init__()
        self.log, self.worker_alive = log, worker_alive
        self.hold: threading.Event | None = None
        self.loaded = False

    def make(self, job, *, keep_resident, exclusive=False):  # noqa: ANN001, ANN201
        self.log.append(("picture", exclusive, self.worker_alive()))
        self.loaded = True
        if self.hold is not None:
            assert self.hold.wait(TIMEOUT)
        return super().make(job, keep_resident=keep_resident, exclusive=exclusive)

    def resident(self) -> bool:
        return self.loaded

    def release(self, reason: str) -> None:
        if self.loaded:
            self.log.append(("image model released", self.worker_alive()))
        self.loaded = False

    def small_card(self) -> bool:
        return True

    def loads_in_parts(self) -> bool:
        return True

    def shortfall(self, free_gib, avail_gib):  # noqa: ANN001, ANN201
        return None


class SwapRenderer(settings_mod.FakeWorkerRenderer):
    """The real worker process with its stop and its starts held at gates."""

    def __init__(self, *args, **kw) -> None:  # noqa: ANN002, ANN003
        super().__init__(*args, **kw)
        self.log: list = []
        self.stopping, self.stop_gate = threading.Event(), threading.Event()
        self.starting, self.start_gate = threading.Event(), threading.Event()
        self.start_gate.set()
        real = self.client.start

        def start(**kwargs):  # noqa: ANN003, ANN202
            if self.client.serving() is None:
                self.starting.set()
                assert self.start_gate.wait(TIMEOUT)
                ready = real(**kwargs)
                self.log.append(("worker started", self.pid()))
                return ready
            return real(**kwargs)

        self.client.start = start

    def pid(self) -> int | None:
        child = self.client._child  # noqa: SLF001 - the real process behind the port
        return None if child is None or child.poll() is not None else child.pid

    def serving(self) -> str | None:
        return self.client.serving()

    def stop(self) -> None:
        self.stopping.set()
        assert self.stop_gate.wait(TIMEOUT)
        pid = self.pid()
        self.client.stop()
        if pid is not None:
            self.log.append(("worker stopped", pid, self.pid()))


class App(kmod.App):
    def __init__(self, root: Path, clips_: list[Path]) -> None:
        super().__init__(root, clips_)
        self.renderer.client.stop()
        self.renderer = SwapRenderer(root / "work", root / "work" / "media", clips_[0])
        self.stills = OneAtATimeEditor(self.renderer.log, lambda: self.renderer.pid() is not None)


def _settle(page) -> None:  # noqa: ANN001
    page.wait_for_function("() => document.getAnimations().every((a) => a.effect?.getTiming().iterations === Infinity)")


def test_a_picture_takes_the_video_models_place_and_the_next_segment_brings_it_back(edge, clips, tmp_path) -> None:
    with App(tmp_path, clips) as app:
        renderer, editor = app.renderer, app.stills
        page = edge.new_page()
        page.set_viewport_size({"width": 1280, "height": 1000})
        page.goto(app.base + "/")
        player._upload(page, "she smiles")
        app.published(app.record(lambda r: r.kind == "seeded_opening").revision)
        expect(page.get_by_test_id("status")).to_contain_text("Ready")
        first = renderer.pid()
        assert first is not None and [entry[0] for entry in renderer.log] == ["worker started"]

        # A picture for the next direction: the video model is unloaded first, and the page says so.
        editor.hold = threading.Event()
        page.get_by_test_id("direction").fill("she stands up")
        kmod._open_source(page, "keyframe", "edit")
        page.get_by_test_id("keyframe-description").fill("she stands beside the table")
        page.get_by_test_id("keyframe-edit-go").click()
        assert renderer.stopping.wait(TIMEOUT)
        indicator = page.get_by_test_id("gpu-indicator")
        expect(indicator).to_have_text(UNLOADING, timeout=player.UI_MS)
        expect(indicator).to_have_attribute("data-kind", "unloading_video_model")
        job = page.get_by_test_id("keyframe-job")
        expect(job).to_have_text(NOW, timeout=player.UI_MS)  # also beside the picture that was asked for
        _settle(page)
        player._shot(page, "w61-01-unloading-the-video-model")
        renderer.stop_gate.set()
        expect(job).to_have_text("The image model is editing (this card is small, so it takes longer)… " + NEXT,
                                 timeout=player.UI_MS)  # fmt: skip
        expect(indicator).to_have_attribute("data-kind", "loading_image_model")
        job.scroll_into_view_if_needed()
        _settle(page)
        player._shot(page, "w61-02-the-picture-being-made")
        editor.hold.set()
        expect(page.get_by_test_id("keyframe-result")).to_be_visible(timeout=player.UI_MS)
        assert renderer.log[1:] == [("worker stopped", first, None), ("picture", True, False)]  # its process was gone

        # A second picture right after it: nothing to unload, so nothing says it.
        editor.hold = threading.Event()
        page.get_by_test_id("keyframe-redo").click()
        expect(job).to_have_text("The image model is editing (this card is small, so it takes longer)…",
                                 timeout=player.UI_MS)  # fmt: skip
        editor.hold.set()
        expect(job).to_have_count(0, timeout=player.UI_MS)
        assert renderer.log[-1] == ("picture", True, False) and len(renderer.log) == 4 and editor.loaded

        # The direction: the image model goes first, then the page says that the video model loads.
        renderer.starting.clear()
        renderer.start_gate.clear()
        page.get_by_test_id("keyframe-use").click()
        page.get_by_test_id("direct-submit").click()
        assert renderer.starting.wait(TIMEOUT)
        assert renderer.log[-1] == ("image model released", False) and not editor.loaded
        label = page.get_by_test_id("progress-label")
        expect(label).to_contain_text("loading the video model…", timeout=player.UI_MS)
        page.evaluate("window.scrollTo(0, 0)")
        _settle(page)
        player._shot(page, "w61-03-the-next-segment-loads-the-video-model")
        renderer.start_gate.set()
        directed = app.record(lambda r: r.instruction == "she stands up")
        app.published(directed.revision)
        second = renderer.pid()
        assert second is not None and second != first and renderer.log[-1] == ("worker started", second)
        record = app.runtime.wait_for_revision(directed.revision, TIMEOUT)
        assert record.recipe["keyframe"]["guided"] is True and record.recipe["gpu_room"]["small_card"] is True
        expect(page.get_by_test_id("status")).to_contain_text("Ready")
        assert app.runtime.faults == []


def test_a_storyboard_beat_says_that_the_video_model_is_unloaded_for_its_picture(edge, clips, tmp_path) -> None:
    with App(tmp_path, clips) as app:
        renderer, editor = app.renderer, app.stills
        page = edge.new_page()
        page.set_viewport_size({"width": 1280, "height": 1100})
        page.goto(app.base + "/")
        player._upload(page, "she smiles")
        app.published(app.record(lambda r: r.kind == "seeded_opening").revision)
        expect(page.get_by_test_id("status")).to_contain_text("Ready")
        worker = renderer.pid()
        editor.hold = threading.Event()
        page.get_by_test_id("storyboard-toggle").click()
        box = page.get_by_test_id("beat-new-input")
        box.press_sequentially("she stands up")
        box.press("Enter")  # the words make the beat and its end picture
        status = page.get_by_test_id("beat-card").first.get_by_test_id("beat-status")
        assert renderer.stopping.wait(TIMEOUT)
        expect(status).to_have_text(NOW, timeout=TIMEOUT * 1000)
        renderer.stop_gate.set()
        expect(status).to_have_text("Making the end picture (this card is small, so it takes longer)… " + NEXT,
                                    timeout=TIMEOUT * 1000)  # fmt: skip
        status.scroll_into_view_if_needed()
        _settle(page)
        player._shot(page, "w61-04-a-beats-picture-being-made")
        editor.hold.set()
        expect(page.get_by_test_id("beat-card").first).to_have_attribute("data-picture", "made", timeout=TIMEOUT * 1000)
        assert renderer.log[1:] == [("worker stopped", worker, None), ("picture", True, False)]
        assert app.runtime.faults == []
