"""Browser contract of the segment length settings (post-S13 W38): the built page in headless Microsoft Edge against the
real app and the real :class:`SceneRuntime`, with the synthetic clips of ``test_browser_player.py``.

Settings > General has "Segment length" between the render size and the parts of a direction: the longest segment
(2-20 s, 20 by default) and the "Predict length from the prompt" switch (on by default), each with a plain note; a
change is saved at once (the runtime's preferences), the split note follows it, and the next segment uses it (the
history then says "(longest)").

Skips like ``test_browser_player.py``. ``IATDN_SHOTS_DIR=<folder>`` saves full-page screenshots of each state.
"""

import importlib.util
import os
from pathlib import Path

_spec = importlib.util.spec_from_file_location("browser_parts", Path(__file__).with_name("test_browser_parts.py"))
parts = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(parts)
player = parts.player

pytestmark = player.pytestmark
edge = player.edge
clips = player.clips
expect = player.expect
UI_MS = player.UI_MS


class LengthApp(parts.PartsApp):
    """The parts harness (a renderer that predicts lengths) with splitting left off, as it ships."""

    def _factory(self, settings):  # noqa: ANN001, ANN202
        runtime = super()._factory(settings)
        runtime.set_split_directions(False)
        return runtime


def _shot(page, name: str) -> None:
    folder = os.environ.get("IATDN_SHOTS_DIR")
    if folder:
        page.wait_for_function("() => document.getAnimations().every((a) => a.playState !== 'running' || "
                               "a.effect?.getTiming().iterations === Infinity)", timeout=UI_MS)  # fmt: skip
        page.screenshot(path=str(Path(folder) / f"w38-{name}.png"), full_page=True)


def _settled(page, switch, on: bool) -> None:
    expect(switch).to_have_attribute("aria-checked", "true" if on else "false", timeout=UI_MS)
    expect(switch).to_be_enabled(timeout=UI_MS)


def test_the_longest_segment_and_predicting_are_settings_in_plain_words(edge, clips, tmp_path) -> None:
    app = LengthApp(tmp_path, clips)
    with app:
        page = edge.new_page()
        page.goto(app.base + "/")
        page.get_by_test_id("settings-open").click()
        page.get_by_test_id("settings-tab-general").click()
        section = page.get_by_test_id("settings-segment-length")
        expect(section.locator("h3")).to_have_text("Segment length", timeout=UI_MS)
        headings = page.get_by_test_id("settings-panel").locator("h3")
        expect(headings).to_have_text(["Render size", "Segment length", "Parts of a direction", "Tips"], timeout=UI_MS)
        longest = page.get_by_test_id("longest-segment")
        expect(longest).to_have_value("20")
        expect(longest.locator("option")).to_have_count(19)
        expect(longest.locator("option").last).to_have_text("20 s (default)")
        switch = page.get_by_test_id("predict-length-switch")
        _settled(page, switch, True)
        expect(switch).to_contain_text("Predict length from the prompt on")
        note = page.get_by_test_id("segment-length-note")
        # W38c: a continuing segment is at most 19 s, said in one clause.
        expect(note).to_have_text("On: each new segment is as long as its action, from 2 s up to 20 s (a continuing "
                                  "segment up to 19 s); when its length can't be predicted it is the longest. From "
                                  "the next segment; a segment being made keeps its length.")  # fmt: skip
        expect(page.get_by_test_id("split-note")).to_contain_text("one segment of 2–20 s, as long as its action")
        _shot(page, "settings-default")

        longest.select_option("8")
        expect(note).to_contain_text("from 2 s up to 8 s", timeout=UI_MS)
        expect(page.get_by_test_id("split-note")).to_contain_text("one segment of 2–8 s")
        assert app.runtime.segment_length_view()["longest_s"] == 8
        switch.click()
        _settled(page, switch, False)
        expect(switch).to_contain_text("Predict length from the prompt off")
        expect(note).to_have_text("Off: every new segment is 8 s. From the next segment; a segment being made keeps "
                                  "its length.")  # fmt: skip
        expect(page.get_by_test_id("split-note")).to_have_text("Off: every direction is one segment of 8 s. From the "
                                                               "next direction; with the director off, a direction "
                                                               "is always one segment.")  # fmt: skip
        assert app.runtime.store.load_preferences()["predict_length"] is False
        _shot(page, "settings-off")
        page.get_by_test_id("settings-close").click()

        # Kept: the window opened again shows the saved settings.
        page.reload()
        page.get_by_test_id("settings-open").click()
        page.get_by_test_id("settings-tab-general").click()
        expect(page.get_by_test_id("longest-segment")).to_have_value("8", timeout=UI_MS)
        _settled(page, page.get_by_test_id("predict-length-switch"), False)
        page.get_by_test_id("settings-close").click()

        # The next segment is the longest, and the history says so.
        player._upload(page)
        app.published(app.record(lambda r: r.kind == "literal_anchor").revision)
        player._direct(page, "she waves")
        wave = app.record(lambda r: r.instruction == "she waves")
        app.published(wave.revision)
        assert app.runtime.store.load_record(wave.revision).recipe["length"]["source"] == "longest"
        page.get_by_test_id("history").locator("summary").first.click()
        item = page.get_by_test_id("history").locator(f".history-item[data-revision='{wave.revision}']")
        expect(item.get_by_test_id("history-part")).to_contain_text("8 s (longest)", timeout=UI_MS)
        _shot(page, "history-longest")
        page.close()
