"""Browser contract for storyboards and tips (post-S13 W42), in headless Microsoft Edge.

The app is the real one (real :class:`SceneRuntime`, coordinator, API and built ``web/dist``); every render goes through
the REAL GPU worker process in its test-only fake mode (the W41 keyframe rig, ``test_browser_keyframes.App``), so each
beat's request, with its end keyframe's guide, is validated by the worker process itself. The image editor is a fake
that writes a real picture; the director is the browser fake (held at its gate to keep beats waiting).

Checked: a new scene's storyboard of three beats built in the page (the starting picture from the seed panel; beat 1
with an uploaded keyframe; beat 2 with an image-model edit that starts from beat 1's keyframe by default; beat 3
without a keyframe; the movement suggestion used as beat 2's words), Render all, the cards following the beats from
queued to done while the app renders them, the requests in order with the keyframe guides; Show tips on and off
(kept across a reload).

Skips like ``test_browser_player.py``. ``IATDN_SHOTS_DIR=<folder>`` saves the screenshots.
"""

import importlib.util
import threading
from pathlib import Path
from types import SimpleNamespace

_spec = importlib.util.spec_from_file_location("browser_keyframes", Path(__file__).with_name("test_browser_keyframes.py"))
kmod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(kmod)
player = kmod.player

pytestmark = player.pytestmark
edge = player.edge
clips = player.clips
expect = player.expect
TIMEOUT = player.TIMEOUT
SUGGESTED = "She gets up from the chair and steps toward the window."


class BoardDirector(kmod.KeyframeDirector):
    """The keyframe fake director, with the movement suggestion."""

    def __init__(self) -> None:
        super().__init__()
        self.suggested: list[tuple[Path, Path]] = []

    def suggest_movement(self, start, end):  # noqa: ANN001, ANN201
        self.suggested.append((Path(start), Path(end)))
        return SimpleNamespace(text=SUGGESTED, failure=None, ms=3.0)


class App(kmod.App):
    def __init__(self, root: Path, clips_: list[Path]) -> None:
        super().__init__(root, clips_)
        self.director = BoardDirector()


def _cards(page):  # noqa: ANN001, ANN202
    return page.get_by_test_id("beat-card")


def _add_beat(page, text: str) -> None:  # noqa: ANN001
    page.get_by_test_id("beat-add").click()
    expect(page.get_by_test_id("beat-editor")).to_be_visible()
    page.get_by_test_id("beat-input").fill(text)


def _source(page, source: str) -> None:  # noqa: ANN001
    trigger = page.get_by_test_id("beat-keyframe-add")
    (trigger if trigger.count() else page.get_by_test_id("beat-keyframe-change")).click()
    page.get_by_test_id(f"beat-keyframe-source-{source}").click()


def _save(page) -> None:  # noqa: ANN001
    page.get_by_test_id("beat-save").click()
    expect(page.get_by_test_id("beat-editor")).to_have_count(0)


def test_a_new_scene_storyboard_of_three_beats_renders_in_order(edge, clips, tmp_path) -> None:
    with App(tmp_path, clips) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": 1280, "height": 1000})
        page.goto(app.base + "/")
        expect(page.get_by_test_id("status")).to_contain_text("Add a starting image")
        page.get_by_test_id("seed-file").set_input_files(str(player.IMAGE))
        page.get_by_test_id("seed-storyboard").click()
        board = page.get_by_test_id("storyboard")
        expect(board).to_have_attribute("data-scope", "new")
        expect(page.get_by_test_id("tip-storyboard-keyframes-first")).to_be_visible()  # tips are on by default
        page.get_by_test_id("storyboard-use-start").click()
        expect(page.get_by_test_id("storyboard-start-thumb")).to_be_visible()

        # Beat 1 (the opening): an uploaded keyframe.
        _add_beat(page, "she sits at the table")
        expect(page.get_by_test_id("tip-storyboard-one-movement")).to_be_visible()
        _source(page, "upload")
        page.get_by_test_id("beat-keyframe-file").set_input_files(str(kmod.KEYFRAME_PICTURE))
        expect(page.get_by_test_id("beat-keyframe-thumb")).to_be_visible()
        expect(page.get_by_test_id("tip-keyframe-movement")).to_be_visible()
        _save(page)
        expect(_cards(page)).to_have_count(1)
        k1 = app.runtime.storyboard_view("new", size=(768, 448))["beats"][0]["keyframe"]["id"]

        # Beat 2: an image-model edit, from beat 1's keyframe by default; the suggestion gives the words.
        _add_beat(page, "")
        _source(page, "edit")
        expect(page.get_by_test_id("beat-keyframe-base")).to_have_value(f"keyframe:{k1}")
        page.get_by_test_id("beat-keyframe-description").fill("she stands by the window")
        page.get_by_test_id("beat-keyframe-edit-go").click()
        expect(page.get_by_test_id("beat-keyframe-result")).to_be_visible()
        page.get_by_test_id("beat-keyframe-use").click()
        expect(page.get_by_test_id("beat-keyframe-thumb")).to_be_visible()
        page.get_by_test_id("beat-suggest").click()
        expect(page.get_by_test_id("beat-suggestion")).to_contain_text(SUGGESTED)
        page.get_by_test_id("beat-suggestion-use").click()
        expect(page.get_by_test_id("beat-input")).to_have_value(SUGGESTED)
        assert app.director.suggested[-1][0].parent.name == k1  # from the previous keyframe to this one
        _save(page)
        # Beat 3: no keyframe (it renders freely).
        _add_beat(page, "she walks out of the room")
        _save(page)
        expect(_cards(page)).to_have_count(3)
        for i in range(3):
            expect(_cards(page).nth(i)).to_have_attribute("data-state", "draft")
        expect(_cards(page).nth(2)).to_contain_text("No keyframe: it renders freely.")
        player._shot(page, "w42-01-storyboard-new-scene")
        assert app.stills.jobs[-1].reference.endswith("keyframe.png") and k1 in app.stills.jobs[-1].reference

        # Render all: the opening, then the beats queue behind it; held at the director, the cards show it.
        app.director.gate = threading.Event()
        page.get_by_test_id("storyboard-render-all").click()
        expect(board).to_have_attribute("data-scope", "scene", timeout=TIMEOUT * 1000)  # the scene's storyboard now
        expect(_cards(page)).to_have_count(3)
        expect(_cards(page).nth(2)).to_have_attribute("data-state", "queued", timeout=TIMEOUT * 1000)
        player._shot(page, "w42-02-storyboard-rendering")
        app.director.gate.set()
        for i in range(3):
            expect(_cards(page).nth(i)).to_have_attribute("data-state", "done", timeout=TIMEOUT * 1000)
        expect(page.get_by_test_id("storyboard-redo-note")).to_contain_text("not rendered again")
        player._shot(page, "w42-03-storyboard-done")
        sent = [r for r in app.renderer.worker_requests if r["mode"] in ("seeded_opening", "continuation")]
        assert [r["mode"] for r in sent] == ["seeded_opening", "continuation", "continuation"]
        guides = [kmod._guide(r) for r in sent]
        assert guides[0] is not None and guides[1] is not None and guides[2] is None
        records = sorted((r for r in app.runtime.snapshot().records if r.status == "published"), key=lambda r: r.revision)
        assert [r.instruction for r in records] == ["she sits at the table", SUGGESTED, "she walks out of the room"]
        assert app.runtime.faults == []


def test_tips_are_shown_by_default_and_hidden_by_the_setting(edge, clips, tmp_path) -> None:
    with App(tmp_path, clips) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": 1280, "height": 900})
        page.goto(app.base + "/")
        player._upload(page, "she smiles")
        app.published(app.record(lambda r: r.kind == "seeded_opening").revision)
        expect(page.get_by_test_id("status")).to_contain_text("Ready")
        page.get_by_test_id("keyframe-add").click()
        expect(page.get_by_test_id("tip-keyframe-last-moment")).to_be_visible()
        page.get_by_test_id("keyframe-add").click()
        page.get_by_test_id("storyboard-toggle").click()
        expect(page.get_by_test_id("tip-storyboard-keyframes-first")).to_be_visible()
        page.get_by_test_id("settings-open").click()
        switch = page.get_by_test_id("tips-switch")
        expect(switch).to_have_attribute("aria-checked", "true")
        expect(page.get_by_test_id("tip-size-speed")).to_be_visible()
        player._shot(page, "w42-04-settings-tips-on")
        switch.click()
        expect(switch).to_have_attribute("aria-checked", "false")
        expect(page.get_by_test_id("tip-size-speed")).to_have_count(0)
        assert app.runtime.tips_view()["shown"] is False
        page.keyboard.press("Escape")
        expect(page.get_by_test_id("tip-storyboard-keyframes-first")).to_have_count(0)
        page.reload()  # kept: the setting is the app's, not the page's
        expect(page.get_by_test_id("status")).to_contain_text("Ready")
        page.get_by_test_id("keyframe-add").click()
        expect(page.get_by_test_id("keyframe-menu")).to_be_visible()
        expect(page.get_by_test_id("tip-keyframe-last-moment")).to_have_count(0)
        page.get_by_test_id("keyframe-add").click()
        page.get_by_test_id("settings-open").click()
        page.get_by_test_id("tips-switch").click()
        expect(page.get_by_test_id("tips-switch")).to_have_attribute("aria-checked", "true")
        expect(page.get_by_test_id("tip-size-speed")).to_be_visible()
        assert app.runtime.tips_view()["shown"] is True
        assert app.runtime.faults == []
