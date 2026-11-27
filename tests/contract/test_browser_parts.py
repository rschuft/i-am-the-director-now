"""Browser contract of the parts of a direction and their lengths (post-S13 D6): the built page in headless Microsoft
Edge against the real app and the real :class:`SceneRuntime`, with the synthetic clips of ``test_browser_player.py``.

A direction the director splits into three beats shows a parts strip right under the direction bar: one chip per part
in order, each with its state (queued, directing, rendering, ready, playing) and, once rendered, its length; the parts
render one after the other and play in order. A new direction replaces the parts that have not started. Settings has
the "Split directions into parts" switch.

Skips like ``test_browser_player.py``. ``IATDN_SHOTS_DIR=<folder>`` saves full-page screenshots of each state.
"""

import importlib.util
import os
import threading
from pathlib import Path

from i_am_the_director_now.inference.protocol import LengthResult
from i_am_the_director_now.steering.prompts import PromptCatalog
from i_am_the_director_now.steering.split import SplitResult

_spec = importlib.util.spec_from_file_location("browser_player", Path(__file__).with_name("test_browser_player.py"))
player = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(player)

pytestmark = player.pytestmark
edge = player.edge
clips = player.clips
expect = player.expect
TIMEOUT, UI_MS = player.TIMEOUT, player.UI_MS

TEXT = "she stands, walks to the window, then waves"
BEATS = ("She stands.", "She walks to the window.", "She waves.")


class SplittingDirector(player.FakeDirector):
    def split_direction(self, text: str) -> SplitResult:
        beats = BEATS if text == TEXT else (text,)
        return SplitResult(beats, None, 3.0, self.bundle_id, "ab" * 32, len(beats))


class LengthClipRenderer(player.ClipRenderer):
    """Answers every length request with the synthetic clips' own 3 s (72 frames), as the duration head would;
    ``length_gate`` (post-S13 P2) holds the answer until the test releases it."""

    length_gate: threading.Event | None = None

    def predict_length(self, request, *, timeout_s: float) -> LengthResult:
        if self.length_gate is not None:
            assert self.length_gate.wait(TIMEOUT)
        return LengthResult(request.job_id, player.CLIP_S, None, "ltx-2.5-duration-head@2ec71e4206ed", 5.0)


class PartsApp(player.App):
    """The browser harness's app with a director that splits and a renderer that predicts lengths."""

    def __init__(self, root: Path, clips_: list[Path]) -> None:
        super().__init__(root, clips_)
        self.renderer = LengthClipRenderer(clips_)  # before the runtime is made (lazily, at the app's start)

    def _factory(self, settings):  # noqa: ANN001, ANN202
        runtime = super()._factory(settings)
        runtime.director = SplittingDirector()  # the same id and prompt as the fake it replaces; nothing directed yet
        runtime.prompts = PromptCatalog.built_in(player.REPO / "config" / "director.system.default.md")  # Settings
        runtime.set_split_directions(True)  # off by default (D6); the Owner turns it on in Settings
        return runtime


def _shot(page, name: str) -> None:
    folder = os.environ.get("IATDN_SHOTS_DIR")
    if folder:
        page.wait_for_function("() => document.getAnimations().every((a) => a.playState !== 'running' || "
                               "a.effect?.getTiming().iterations === Infinity)", timeout=UI_MS)  # fmt: skip
        page.screenshot(path=str(Path(folder) / f"d6-{name}.png"), full_page=True)


def _chips(page) -> list[tuple[str, str]]:
    return [(c.get_attribute("data-index"), c.get_attribute("data-state"))
            for c in page.get_by_test_id("part").all()]  # fmt: skip


def test_a_split_direction_shows_its_parts_as_they_queue_render_and_play(edge, clips, tmp_path) -> None:
    app = PartsApp(tmp_path, clips)
    with app:
        page = edge.new_page()
        page.goto(app.base + "/")
        player._upload(page)  # an image-only scene: A0 is the upload
        app.published(app.record(lambda r: r.kind == "literal_anchor").revision)
        app.renderer.gates["continuation"] = gate = threading.Event()
        app.renderer.length_gate = length_gate = threading.Event()
        player._direct(page, TEXT)
        strip = page.get_by_test_id("parts")
        expect(strip.get_by_test_id("part")).to_have_count(3, timeout=UI_MS)
        expect(strip.get_by_test_id("part").nth(0)).to_have_attribute("data-state", "rendering", timeout=UI_MS)
        assert _chips(page) == [("1", "rendering"), ("2", "waiting"), ("3", "waiting")]
        expect(strip.locator(".part-beat")).to_have_text(list(BEATS))
        # Post-S13 P2: the prompt is encoded while the length is chosen (the page has read the state by now); the
        # length then arrives only as a live event, which must keep it (before, the page dropped it: this contract
        # passed only when a state re-read happened to land after the length, and failed under load).
        expect(page.get_by_test_id("progress-label")).to_have_text("Action · encoding the prompt (part 1/3)",
                                                                   timeout=UI_MS)  # fmt: skip
        length_gate.set()
        expect(page.get_by_test_id("progress-label")).to_contain_text("(part 1/3)", timeout=UI_MS)
        expect(page.get_by_test_id("progress-label")).to_contain_text("3 s", timeout=UI_MS)
        _shot(page, "parts-rendering")
        gate.set()
        parts = sorted((r for r in app.runtime.snapshot().records if r.part), key=lambda r: r.revision)
        bundles = [app.published(r.revision) for r in parts]
        expect(strip.get_by_test_id("part-length")).to_have_text(["3 s", "3 s", "3 s"], timeout=UI_MS)
        # Played in order: the parts' segments reach the screen one after the other.
        assert player._wait_order(page, 3)[:3] == bundles
        player._wait_playing(page, bundles[-1])
        expect(strip.get_by_test_id("part").nth(2)).to_have_attribute("data-state", "playing", timeout=UI_MS)
        _shot(page, "parts-playing")

        # Post-S13 W2: a new direction waits behind the parts (first in, first out); nothing is replaced.
        app.renderer.gates["continuation"] = gate = threading.Event()
        player._direct(page, TEXT)
        expect(strip.get_by_test_id("part").nth(0)).to_have_attribute("data-state", "rendering", timeout=UI_MS)
        player._direct(page, "he laughs")
        queue = page.get_by_test_id("queue")
        expect(queue.get_by_test_id("queue-item")).to_have_count(3, timeout=UI_MS)  # parts 2 and 3, then the new one
        expect(queue.locator(".queue-text").last).to_have_text("“he laughs”")
        expect(strip.get_by_test_id("part").nth(1)).to_have_attribute("data-state", "waiting")
        expect(strip.get_by_test_id("part").nth(2)).to_have_attribute("data-state", "waiting")
        expect(strip.get_by_test_id("part").nth(0)).to_have_attribute("data-state", "rendering")
        _shot(page, "parts-queued")
        gate.set()
        laugh = app.record(lambda r: r.instruction == "he laughs")
        app.published(laugh.revision)
        second = sorted(r.revision for r in app.runtime.snapshot().records if r.part and r.part["count"] > 1
                        and r.part["direction"] != parts[0].part["direction"])  # fmt: skip
        order = [e.revision for e in app.runtime.events_after(0) if e.kind == "bundle.published"]
        assert [r for r in order if r in (*second, laugh.revision)] == [*second, laugh.revision]  # parts first

        # The history names each part and its length; Settings switches splitting off.
        page.get_by_test_id("history").locator("summary").first.click()
        item = page.get_by_test_id("history").locator(f".history-item[data-revision='{parts[1].revision}']")
        expect(item.get_by_test_id("history-part")).to_contain_text("part 2 of 3 of a direction · 3 s (predicted 3.0 s)")
        page.get_by_test_id("settings-open").click()
        page.get_by_test_id("settings-tab-general").click()  # 2026-11-24: Settings -> General
        switch = page.get_by_test_id("split-switch")
        expect(switch).to_have_attribute("aria-checked", "true")
        expect(page.get_by_test_id("split-note")).to_contain_text("up to 4 segments")
        switch.click()
        expect(switch).to_have_attribute("aria-checked", "false")
        expect(page.get_by_test_id("split-note")).to_contain_text("Off: every direction is one segment")
        _shot(page, "settings-split")
        page.get_by_test_id("settings-close").click()
        assert app.runtime.split_view()["enabled"] is False
        page.close()
