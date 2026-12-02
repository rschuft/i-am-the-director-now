"""Browser contract for storyboards and tips (post-S13 W42, reworked in W44), in headless Microsoft Edge.

The app is the real one (real :class:`SceneRuntime`, coordinator, API and built ``web/dist``); every render goes through
the REAL GPU worker process in its test-only fake mode (the W41 keyframe rig, ``test_browser_keyframes.App``), so each
beat's request, with its end picture's guide, is validated by the worker process itself. The image editor is a fake
that writes a real picture (it can be held, to see a picture being made); the director is the browser fake with the
end-frame description (held at its gate to keep beats waiting).

W53: the keyboard focus after a card's own actions (Try again, the picture history, Delete, Undo, a new take, the redo
form's Cancel), the Stop notice going once the scene moves on, and the "not rendered again" note shown once.

Checked (W44): a new scene's storyboard built only through the new flow: the starting image chosen above is used at
once; each beat's words typed into the next-beat box and confirmed with Enter make its end picture automatically, from
the picture before it, through the director's "Ends on" (shown); a later beat waits for the earlier picture; Try again
and the picture history; an edited "Ends on" marks the later beat's picture (never remade by itself) and Keep it; Delete
and Undo; inline word editing; Make the video is a separate, confirmed step; the cards follow the beats to done; the
video model gets the movement words and the end pictures' guides. The director-off fallback. Show tips on and off.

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
SUGGESTED = "She gets up from the chair and steps toward the camera."
WORDS = ("She gets up and turns toward the camera.", "She lifts one hand and waves.", "She lowers her hand and walks off.")


class BoardDirector(kmod.KeyframeDirector):
    """The keyframe fake director, with the movement suggestion and the end-frame description."""

    def __init__(self) -> None:
        super().__init__()
        self.suggested: list[tuple[Path, Path]] = []
        self.described: list[tuple[Path, str]] = []

    def suggest_movement(self, start, end):  # noqa: ANN001, ANN201
        self.suggested.append((Path(start), Path(end)))
        return SimpleNamespace(text=SUGGESTED, failure=None, ms=3.0)

    def describe_end_frame(self, start, words, *, scene=None):  # noqa: ANN001, ANN201
        self.described.append((Path(start), words))
        return SimpleNamespace(text=f"Ends {len(self.described)}: the person stands still, facing the camera.",
                               failure=None, ms=2.0)  # fmt: skip


class HeldEditor(kmod.FakeEditor):
    """The fake image editor: resident after its first picture; ``hold`` keeps the next pictures being made."""

    def __init__(self) -> None:
        super().__init__()
        self.hold: threading.Event | None = None

    def make(self, job, *, keep_resident, exclusive=False):  # noqa: ANN001, ANN201
        if self.hold is not None:
            assert self.hold.wait(TIMEOUT)
        return super().make(job, keep_resident=keep_resident, exclusive=exclusive)

    def resident(self) -> bool:
        return bool(self.jobs)


class App(kmod.App):
    def __init__(self, root: Path, clips_: list[Path]) -> None:
        super().__init__(root, clips_)
        self.director = BoardDirector()
        self.stills = HeldEditor()


def _cards(page):  # noqa: ANN001, ANN202
    return page.get_by_test_id("beat-card")


def _write(page, text: str) -> None:  # noqa: ANN001
    """Type the next beat's words and confirm them with Enter (the words make the beat and its end picture)."""
    box = page.get_by_test_id("beat-new-input")
    expect(box).to_be_focused()  # the one obvious next action: the box has the focus
    box.press_sequentially(text)
    box.press("Enter")


def _picture_made(page, i: int) -> None:  # noqa: ANN001
    card = _cards(page).nth(i)
    expect(card).to_have_attribute("data-picture", "made", timeout=TIMEOUT * 1000)
    expect(card.get_by_test_id("beat-thumb")).to_be_visible()


def _settle(page) -> None:  # noqa: ANN001
    page.wait_for_function("() => document.getAnimations().every((a) => a.effect?.getTiming().iterations === Infinity)")


def test_a_new_scene_storyboard_built_in_pictures_then_made_into_video(edge, clips, tmp_path) -> None:  # noqa: ANN001
    with App(tmp_path, clips) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": 1280, "height": 1100})
        page.goto(app.base + "/")
        expect(page.get_by_test_id("status")).to_contain_text("Add a starting image")
        page.get_by_test_id("seed-file").set_input_files(str(player.IMAGE))
        page.get_by_test_id("seed-storyboard").click()
        board = page.get_by_test_id("storyboard")
        expect(board).to_have_attribute("data-scope", "new")
        expect(page.get_by_test_id("seed-prompt")).to_have_count(0)  # the beats are the opening's action now
        expect(page.get_by_test_id("seed-start")).to_have_count(0)
        expect(page.get_by_test_id("storyboard-start-thumb")).to_be_visible()  # the image above, used at once
        expect(page.get_by_test_id("beat-new-starts")).to_have_text("Beat 1 starts from the starting picture.")
        expect(page.get_by_test_id("tip-storyboard-keyframes-first")).to_be_visible()  # tips are on by default
        start = app.runtime.storyboard_view("new", size=(768, 448))["start"]["id"]

        # Beat 1: words, Enter: the director's Ends on and the end picture, from the starting picture.
        _write(page, WORDS[0])
        _picture_made(page, 0)
        first = _cards(page).nth(0)
        expect(first.get_by_test_id("beat-end-text")).to_have_text("Ends 1: the person stands still, facing the camera.")
        assert app.director.described[0] == (app.director.described[0][0], WORDS[0])
        assert app.director.described[0][0].parent.name == start
        assert start in app.stills.jobs[0].reference
        expect(page.get_by_test_id("beat-new-starts")).to_have_text("Beat 2 starts from beat 1's end picture.")

        # Beats 2 and 3 typed while beat 2's picture is still being made: beat 3 waits for it.
        app.stills.hold = threading.Event()
        _write(page, WORDS[1])
        expect(_cards(page).nth(1).get_by_test_id("beat-status")).to_have_text("Making the end picture…")
        _write(page, WORDS[2])
        expect(_cards(page).nth(2).get_by_test_id("beat-status")).to_have_text("Waits for beat 2's end picture.")
        expect(page.get_by_test_id("storyboard-status")).to_have_text("Beat 2's end picture is being made; beat 3's waits.")
        expect(page.get_by_test_id("storyboard-render-all")).to_be_disabled()
        _settle(page)
        player._shot(page, "w44-02-pictures-being-made")
        app.stills.hold.set()
        app.stills.hold = None
        _picture_made(page, 1)
        _picture_made(page, 2)
        k = [b["keyframe"]["id"] for b in app.runtime.storyboard_view("new", size=(768, 448))["beats"]]
        assert k[0] in app.stills.jobs[1].reference and k[1] in app.stills.jobs[2].reference  # each from the one before
        expect(page.get_by_test_id("storyboard-render-all")).to_have_text("Make the video (3 beats)")
        expect(page.get_by_test_id("storyboard-render-all")).to_have_class("primary")
        expect(page.get_by_test_id("storyboard-status")).to_have_count(0)  # nothing to say: the button speaks
        _settle(page)
        player._shot(page, "w44-03-three-pictures")

        # T2: Try again (a new seed, the same Ends on), the history, back to the first picture.
        second = _cards(page).nth(1)
        second.get_by_test_id("beat-retry").click()
        expect(second.get_by_test_id("beat-history")).to_contain_text("Picture 2 of 2", timeout=TIMEOUT * 1000)
        expect(second.get_by_test_id("beat-retry")).to_be_focused()  # W53: back on Try again once the picture is made
        second.get_by_test_id("beat-history-earlier").click()
        expect(second.get_by_test_id("beat-history")).to_contain_text("Picture 1 of 2")
        expect(second.get_by_test_id("beat-history-later")).to_be_focused()  # the earliest: the other arrow
        assert app.runtime.storyboard_view("new", size=(768, 448))["beats"][1]["keyframe"]["id"] == k[1]
        # Beat 1's Ends on edited: its new picture marks beat 2's (never remade by itself); Keep it.
        first.get_by_test_id("beat-end-edit").click()
        end = first.get_by_test_id("beat-end-input")
        end.fill("the person stands with both arms folded")
        end.press("Enter")
        expect(first.get_by_test_id("beat-end")).to_have_attribute("data-origin", "user")
        expect(second.get_by_test_id("beat-status")).to_have_text("Made from beat 1's earlier end picture: remake it, or keep it.",
                                                              timeout=TIMEOUT * 1000)  # fmt: skip
        jobs = len(app.stills.jobs)
        _settle(page)
        player._shot(page, "w44-04-stale-picture")
        second.get_by_test_id("beat-keep").click()
        expect(second.get_by_test_id("beat-status")).to_have_count(0)
        assert len(app.stills.jobs) == jobs  # nothing was remade

        # T3: inline word editing (a new Ends on and picture), Delete and Undo.
        third = _cards(page).nth(2)
        third.get_by_test_id("beat-text").click()
        words = third.get_by_test_id("beat-input")
        words.fill(WORDS[2] + " Then she stops.")
        words.press("Enter")
        expect(third.get_by_test_id("beat-text")).to_have_text(WORDS[2] + " Then she stops.")
        expect(third).to_have_attribute("data-picture", "made", timeout=TIMEOUT * 1000)
        assert app.director.described[-1][1] == WORDS[2] + " Then she stops."
        third.get_by_test_id("beat-delete").click()
        expect(_cards(page)).to_have_count(2)
        expect(page.get_by_test_id("beat-undo")).to_be_focused()  # W53: Undo, in the deleted beat's place
        page.get_by_test_id("beat-undo").click()
        expect(_cards(page)).to_have_count(3)
        expect(_cards(page).nth(2).get_by_test_id("beat-delete")).to_be_focused()  # back where it was

        # T4: Make the video is its own, confirmed step.
        app.director.gate = threading.Event()
        page.get_by_test_id("storyboard-render-all").click()
        expect(page.get_by_test_id("storyboard-confirm")).to_contain_text("Make the video of beats 1–3, in order?")
        _settle(page)
        player._shot(page, "w44-05-confirm")
        page.get_by_test_id("storyboard-confirm-go").click()
        expect(board).to_have_attribute("data-scope", "scene", timeout=TIMEOUT * 1000)  # the scene's storyboard now
        expect(_cards(page).nth(2)).to_have_attribute("data-state", "queued", timeout=TIMEOUT * 1000)
        expect(_cards(page).nth(2).get_by_test_id("beat-status")).to_have_text("In the video queue.")
        _settle(page)
        player._shot(page, "w44-06-video-on-its-way")
        app.director.gate.set()
        for i in range(3):
            expect(_cards(page).nth(i)).to_have_attribute("data-state", "done", timeout=TIMEOUT * 1000)
        expect(page.get_by_test_id("storyboard-status")).to_have_text(
            "Every beat's video is made: write a new beat to continue the story.")
        expect(page.get_by_test_id("storyboard-redo-note")).to_have_count(0)  # W53: the redo form says it, once
        _cards(page).nth(1).get_by_test_id("beat-redo").click()  # an earlier segment's redo form
        expect(page.get_by_test_id("redo-no-cascade")).to_be_visible()
        expect(board.get_by_text("not rendered again")).to_have_count(1)
        page.get_by_test_id("storyboard-redo").get_by_role("button", name="Cancel").click()
        sent = [r for r in app.renderer.worker_requests if r["mode"] in ("seeded_opening", "continuation")]
        assert [r["mode"] for r in sent] == ["seeded_opening", "continuation", "continuation"]
        assert all(kmod._guide(r) is not None for r in sent)  # every beat ends on its end picture
        records = sorted((r for r in app.runtime.snapshot().records if r.status == "published"), key=lambda r: r.revision)
        # The video model gets each beat's movement words, never its Ends on.
        assert [r.instruction for r in records] == [WORDS[0], WORDS[1], WORDS[2] + " Then she stops."]
        assert app.runtime.faults == []


def test_director_off_the_words_describe_the_end_picture(edge, clips, tmp_path) -> None:  # noqa: ANN001
    with App(tmp_path, clips) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": 1280, "height": 1000})
        page.goto(app.base + "/")
        player._upload(page, "she smiles")
        app.published(app.record(lambda r: r.kind == "seeded_opening").revision)
        expect(page.get_by_test_id("status")).to_contain_text("Ready")
        page.get_by_test_id("director-switch").click()  # off
        page.get_by_test_id("storyboard-toggle").click()
        expect(page.get_by_test_id("beat-new-starts")).to_have_text("Beat 1 starts from the scene's last frame.")
        _write(page, "she waves at the camera")
        _picture_made(page, 0)
        card = _cards(page).nth(0)
        expect(card.get_by_test_id("beat-end-text")).to_have_text("she waves at the camera")
        expect(card.get_by_test_id("beat-end-note")).to_have_text("Director off: your words describe the end picture.")
        assert app.director.described == [] and app.stills.jobs[-1].clause == "she waves at the camera"
        # More: the other ways to set the end picture and the secondary actions.
        card.get_by_test_id("beat-more").click()
        expect(card.get_by_test_id("beat-more-panel")).to_contain_text("Make the video from here")
        expect(card.get_by_test_id("beat-keyframe-change")).to_be_visible()
        assert app.runtime.faults == []


def test_an_upload_from_the_card_focus_after_stop_and_a_made_beats_redo(edge, clips, tmp_path) -> None:  # noqa: ANN001
    """W47s, the W44 walkthrough's three rough spots: the user's own end picture is uploaded from the beat's card (it
    joins the picture history); after Stop the next beat's box has the focus again; a made beat's card opens the
    History's redo form for its segment, and the new take is made."""
    with App(tmp_path, clips) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": 1280, "height": 1000})
        page.goto(app.base + "/")
        player._upload(page, "she smiles")
        app.published(app.record(lambda r: r.kind == "seeded_opening").revision)
        expect(page.get_by_test_id("status")).to_contain_text("Ready")
        page.get_by_test_id("storyboard-toggle").click()
        _write(page, WORDS[0])
        _picture_made(page, 0)
        _write(page, WORDS[1])
        _picture_made(page, 1)
        first = _cards(page).nth(0)
        # 1. Upload a picture, from the card: the file chooser opens at once; the picture joins the history.
        with page.expect_file_chooser() as chooser:
            first.get_by_test_id("beat-upload").click()
        chooser.value.set_files(str(player.IMAGE))
        expect(first.get_by_test_id("beat-history")).to_contain_text("Picture 2 of 2", timeout=TIMEOUT * 1000)
        assert app.runtime.storyboard_view("scene")["beats"][0]["keyframe"]["source"] == "upload"
        expect(_cards(page).nth(1).get_by_test_id("beat-status")).to_contain_text("Made from beat 1's earlier end picture")
        _cards(page).nth(1).get_by_test_id("beat-keep").click()
        # 2. Make the video; Stop while beat 1 is made: beat 2 is a draft again and the next beat's box has the focus.
        reached, release = app.renderer.hold("continuation", "diffusion", 2)
        page.get_by_test_id("storyboard-render-all").click()
        page.get_by_test_id("storyboard-confirm-go").click()
        expect(page.get_by_test_id("beat-new-input")).to_be_focused()  # the confirmation's button is gone
        assert reached.wait(TIMEOUT)
        expect(first).to_have_attribute("data-state", "rendering", timeout=TIMEOUT * 1000)
        expect(first.get_by_test_id("beat-delete")).to_have_attribute(
            "title", "Its video is being made: delete the beat when its video is made.")
        expect(page.get_by_test_id("storyboard-clear")).to_have_attribute(
            "title", "Beat 1 is on its way to the video model: clear the storyboard when its video is made.")
        page.get_by_test_id("queue-stop").click()
        expect(_cards(page).nth(1)).to_have_attribute("data-state", "draft", timeout=TIMEOUT * 1000)
        expect(page.get_by_test_id("beat-new-input")).to_be_focused()
        expect(page.get_by_test_id("queue-cleared")).to_have_text("Cleared 1 waiting direction (Stop). OK")
        release.set()
        expect(first).to_have_attribute("data-state", "done", timeout=TIMEOUT * 1000)
        expect(page.get_by_test_id("queue-cleared")).to_have_count(0)  # W53: the scene moved on (beat 1 is made)
        # 3. A made beat's card: Redo segment 2 (the opening is segment 1), the History's own form, a new take.
        redo = first.get_by_test_id("beat-redo")
        expect(redo).to_have_text("Redo segment 2")
        redo.click()
        expect(page.get_by_test_id("redo-text")).to_have_value(WORDS[0])
        _settle(page)
        player._shot(page, "w47s-01-redo-from-the-card")
        page.get_by_test_id("storyboard-redo").get_by_role("button", name="Cancel").click()
        expect(redo).to_be_focused()  # W53: Cancel: back on the card's Redo button
        redo.click()
        page.get_by_test_id("redo-submit").click()
        expect(page.get_by_test_id("storyboard-redo")).to_have_count(0, timeout=TIMEOUT * 1000)
        expect(page.get_by_test_id("beat-new-input")).to_be_focused()  # W53: the new take is on its way: write on
        app.runtime.wait_until(lambda s: any(r.redo is not None and r.status == "published" for r in s.records), TIMEOUT)
        assert app.runtime.faults == []


def test_tips_are_shown_by_default_and_hidden_by_the_setting(edge, clips, tmp_path) -> None:  # noqa: ANN001
    with App(tmp_path, clips) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": 1280, "height": 900})
        page.goto(app.base + "/")
        player._upload(page, "she smiles")
        app.published(app.record(lambda r: r.kind == "seeded_opening").revision)
        expect(page.get_by_test_id("status")).to_contain_text("Ready")
        expect(page.get_by_test_id("keyframe-add")).to_have_text("End picture…")
        expect(page.get_by_test_id("tip-direction-action")).to_be_visible()  # the direction bar's, the director on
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
        expect(page.get_by_test_id("tip-direction-action")).to_have_count(0)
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
