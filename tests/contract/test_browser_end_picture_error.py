"""Browser contract for an end-picture button that did not work, in headless Microsoft Edge: the user pressed it, and needs
to know why and what to do next.

Each button of the end-picture panel (Edit, Redo, Use, the video-model preview, Generate, the upload, picking a frame,
Remove) in each place the panel is used (the direction bar, a new scene, a storyboard card's More), at 1280x900 and
390x844, at the top, in the middle and at the bottom of the window: when it is refused at once, and when its work fails
later, all of the message is in the window with the button and nothing over either, the page moved by no more than the
message needed, and the focus was not moved. The button is put there before it is pressed, with the mouse where it is,
and nothing scrolls after that. A user who scrolled away meanwhile stays there. Every failure has its own words, and a
message never stays for the next try, after the panel is closed or in another scene.

The storyboard rig (``test_browser_storyboard.py``: the real app and built page) with the real starting-image runner over
a fake driver process. What fails is scripted at the app's own edges. Skips like ``test_browser_player.py``.
``IATDN_SHOTS_DIR=<folder>`` saves the screenshots.
"""

from __future__ import annotations

import importlib.util
import itertools
import shutil
import sys
import threading
from collections.abc import Callable
from pathlib import Path

import pytest
from PIL import Image

from i_am_the_director_now.application.runtime import SceneRuntime
from i_am_the_director_now.domain.coordinator import SubmissionRejected
from i_am_the_director_now.domain.user_error import UserError
from i_am_the_director_now.imagegen import detect, start_jobs
from i_am_the_director_now.imagegen.sources import ActorPhotos
from i_am_the_director_now.server import refusals
from i_am_the_director_now.settings import Settings

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def _load(name: str, path: Path):  # noqa: ANN202
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


board = _load("browser_storyboard", HERE / "test_browser_storyboard.py")
fakes = _load("imagegen_fakes", REPO / "tests" / "unit" / "imagegen_fakes.py")
kmod = board.kmod
player = board.player

pytestmark = player.pytestmark
edge = player.edge
clips = player.clips
expect = player.expect
TIMEOUT, UI_MS = player.TIMEOUT, player.UI_MS
SIZES = pytest.mark.parametrize("size", [(1280, 900), (390, 844)], ids=["1280x900", "390x844"])
PLACES = pytest.mark.parametrize("place", ["keyframe", "seed-keyframe", "beat-keyframe"])
PAUSE_LINE = 60  # px: a starting image's pause line may still be at the window's end as its failure comes above it
EDGES = {"top": "start", "middle": "center", "bottom": "end"}
NUMBERS = itertools.count(1)


class Failed(UserError):
    """A failure with words for the user."""


def words() -> str:
    return (f"made-up failure {next(NUMBERS)}: the made-up lamp went out before the picture was finished, so there is "
            "nothing to show. Switch the made-up lamp on, then press the button again")  # fmt: skip


class Editor(board.HeldEditor):
    """The fake image editor, which a job that takes the whole GPU can unload."""

    loaded = False

    def make(self, job, *, keep_resident, exclusive=False):  # noqa: ANN001, ANN201
        made = super().make(job, keep_resident=keep_resident, exclusive=exclusive)
        self.loaded = True
        return made

    def release(self, reason: str) -> None:
        super().release(reason)
        self.loaded = False

    def resident(self) -> bool:
        return self.loaded


class App(board.App):
    """The storyboard rig with starting images. ``fail``: the words every piece of work fails with (None: it works).
    ``gate`` holds the image model, the video model and the driver of the starting images until it is set."""

    def __init__(self, root: Path, clips_: list[Path]) -> None:
        super().__init__(root, clips_)
        shutil.copytree(REPO / "config" / "guidance", root / "config" / "guidance")
        self.stills = Editor()
        self.slot = fakes.image_slot(root / "models", lora=False)
        self.gate = threading.Event()
        self.gate.set()
        self.fail: str | None = None
        make, render = self.stills.make, self.renderer.render

        def work(real):  # noqa: ANN001, ANN202
            def call(*args, **kw):  # noqa: ANN002, ANN003, ANN202
                assert self.gate.wait(TIMEOUT)
                if self.fail is not None:
                    raise Failed(self.fail)
                return real(*args, **kw)

            return call

        self.stills.make = work(make)
        self.renderer.render = work(render)
        self.spawn = work(lambda args, **kw: fakes.FakeDriver(args, script=fakes.paints_start, **kw))

    def _factory(self, settings: Settings) -> SceneRuntime:
        runtime = super()._factory(settings)
        runtime.start_images = start_jobs.StartImageRunner(
            settings, runtime, root=Path(runtime.media.uploads_root).parent / start_jobs.ROOT_DIR,
            actors=ActorPhotos(self.root / "cast", runtime.store), spawn=self.spawn, scan=lambda s: detect.scan(self.slot),
            poll_s=0.02, store=runtime.store, cutout_model=lambda s: fakes.NO_CUTOUT_MODEL)  # fmt: skip
        return runtime


def refuses(where, name: str, error: type[Exception] = SubmissionRejected) -> Callable[[str | None], None]:  # noqa: ANN001
    """``where.name`` is refused with the words it is given (None: it works again)."""

    def script(said: str | None) -> None:
        where.__dict__.pop(name, None)
        if said is not None:

            def call(*args, **kw):  # noqa: ANN002, ANN003, ANN202
                raise error(said)

            setattr(where, name, call)

    return script


def fails(app: App) -> Callable[[str | None], None]:
    def script(said: str | None) -> None:
        app.fail = said

    return script


def open_scene(app: App, page) -> None:  # noqa: ANN001
    page.goto(app.base + "/")
    player._upload(page, "she smiles")
    app.published(app.record(lambda r: r.kind == "seeded_opening").revision)
    expect(page.get_by_test_id("status")).to_contain_text("Ready", timeout=UI_MS)
    page.get_by_test_id("director-switch").click()


def open_place(app: App, page, place: str) -> None:  # noqa: ANN001
    """The page with the end-picture slot ``place``, its words written."""
    if place == "seed-keyframe":
        page.goto(app.base + "/")
        page.get_by_test_id("seed-file").set_input_files(str(player.IMAGE))
        page.get_by_test_id("seed-prompt").fill("she stands up")
        page.get_by_test_id("seed-director-switch").click()
    else:
        open_scene(app, page)
        if place == "keyframe":
            page.get_by_test_id("direction").fill("she looks up")
        else:
            page.get_by_test_id("storyboard-toggle").click()
            board._write(page, "she waves")
            board._picture_made(page, 0)
            page.get_by_test_id("beat-more").click()


def put(page, button, where: str) -> None:  # noqa: ANN001
    """``button`` at the ``where`` edge (or in the middle) of the window; the page gets room above and below for that."""
    page.evaluate("document.body.style.padding = '1200px 0'")
    button.evaluate("(el, block) => el.scrollIntoView({ block, behavior: 'instant' })", EDGES[where])
    box, height = button.bounding_box(), page.evaluate("document.documentElement.clientHeight")
    off = {"top": box["y"], "middle": box["y"] + box["height"] / 2 - height / 2, "bottom": box["y"] + box["height"] - height}
    assert abs(off[where]) <= 1.5, (where, box, height)
    assert uncovered(button), where


def uncovered(element) -> bool:  # noqa: ANN001
    """Whether all of ``element`` is in the window and nothing is over it (positions have fractions, and the browser
    scrolls by whole px: at most 1.5 px of it are past an edge)."""
    return element.evaluate("""(el) => {
      const r = el.getBoundingClientRect();
      const height = document.documentElement.clientHeight, width = document.documentElement.clientWidth;
      if (r.top < -1.5 || r.bottom > height + 1.5 || r.left < -1.5 || r.right > width + 1.5) return false;
      const inside = (x, y) => { const at = document.elementFromPoint(x, y); return at !== null && (el === at || el.contains(at)); };
      return [0.1, 0.5, 0.9].every((y) => [0.1, 0.5, 0.9].every((x) =>
        inside(r.left + x * r.width, Math.min(height - 1, Math.max(0, r.top + y * r.height)))));
    }""")


def press(page, button) -> None:  # noqa: ANN001
    """A mouse click where the button is: nothing scrolls. From then on, each focus that moves is noted."""
    box = button.bounding_box()
    page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    page.mouse.down()
    page.evaluate("""() => {
      window.__start = window.scrollY;
      window.__focused = [];
      window.__note ??= document.addEventListener('focusin', (e) => window.__focused.push(e.target.outerHTML.slice(0, 120)));
    }""")
    page.mouse.up()


def settle(page) -> None:  # noqa: ANN001
    """Two more frames, for anything that still moves."""
    page.evaluate("() => new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done)))")
    board._settle(page)


def seen(page, button, message, said: str, what: str, spare: float = 0) -> None:  # noqa: ANN001
    """All of the message is in the window with its button, and the page moved just enough. ``spare``: what may have
    been over the end of the window when the message came."""
    expect(message).to_contain_text(said, timeout=TIMEOUT * 1000)
    settle(page)
    moved = page.evaluate("window.scrollY - window.__start")
    line, height = message.bounding_box(), page.evaluate("document.documentElement.clientHeight")
    assert line["y"] + line["height"] <= height + 0.6 and uncovered(message), (what, line, height, moved)
    assert uncovered(button), (what, button.bounding_box())
    assert moved >= 0, (what, moved)
    if moved > 0:  # then it was cut off, and it ends where the window does
        assert height - (line["y"] + line["height"]) <= 1.6 + spare, (what, line, height, moved)
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth"), what


class Button:
    """One button of the panel: where it is, where its message comes, and how it is refused or its work fails."""

    def __init__(self, name: str, button, message, script, *, chooses_a_file: bool = False,  # noqa: ANN001
                 spare: float = 0, pauses: bool = False) -> None:  # fmt: skip
        self.name, self.button, self.message, self.script = name, button, message, script
        self.chooses_a_file, self.spare = chooses_a_file, spare
        self.pauses = pauses  # its work takes the whole GPU: rendering is paused while it runs
        # Refused at once, the button is never greyed out, so the focus is still on it (Remove's slot is, meanwhile).
        self.keeps_focus = "refused" in name or name.startswith("use")

    def press(self, page) -> None:  # noqa: ANN001
        if not self.chooses_a_file:
            press(page, self.button)
            return
        with page.expect_file_chooser() as chooser:
            press(page, self.button)
        chooser.value.set_files(str(kmod.KEYFRAME_PICTURE))


def under_way(page, button: Button) -> None:  # noqa: ANN001
    """The button's work has started, as the page shows it: the button is greyed out, and a work that takes the whole GPU
    has paused rendering. That pause comes a little later, from the job, and its line may scroll the page by itself to
    uncover the controls it greys out (``PauseLine.tsx``); a user who scrolls away after that sees nothing else move."""
    expect(button.button).to_be_disabled()
    if button.pauses:
        expect(page.get_by_test_id("renders-paused")).to_be_visible(timeout=UI_MS)
    settle(page)


def buttons(app: App, page, place: str, source: str) -> list[Button]:  # noqa: ANN001
    """The buttons of the panel ``source``, ready to be pressed."""
    slot, panel = page.get_by_test_id(place), page.get_by_test_id(f"{place}-panel")
    message, rt, images = slot.get_by_test_id(f"{place}-error"), app.runtime, app.runtime.start_images
    kmod._open_source(page, place, source)
    if source == "edit":
        page.get_by_test_id(f"{place}-description").fill("she stands by the window")
        edit = page.get_by_test_id(f"{place}-edit-go")
        return [Button("edit", edit, message, fails(app)),
                Button("edit refused", edit, message, refuses(rt, "start_keyframe_edit"))]  # fmt: skip
    if source == "generate":
        panel.get_by_test_id("start-text").fill("A quiet room at dusk.")
        make = panel.get_by_test_id("start-make")
        return [Button("generate", make, panel.get_by_test_id("start-status"), fails(app), spare=PAUSE_LINE, pauses=True),
                Button("generate refused", make, panel.get_by_test_id("start-error"),
                       refuses(images, "start", start_jobs.StartRejected))]  # fmt: skip
    if source == "upload":
        choose = panel.get_by_role("button", name="Choose a picture")
        return [Button("upload", choose, message, refuses(rt, "keyframe_from_upload"), chooses_a_file=True)]
    preview = page.get_by_test_id(f"{place}-preview-go")
    return [Button("preview", preview, message, fails(app)),
            Button("preview refused", preview, message, refuses(rt, "start_keyframe_preview"))]  # fmt: skip


def results(app: App, page, place: str, source: str) -> list[Button]:  # noqa: ANN001
    """The buttons of what the panel ``source`` made: it is made first."""
    panel, rt = page.get_by_test_id(f"{place}-panel"), app.runtime
    message, use = panel.get_by_test_id(f"{place}-error"), panel.get_by_test_id(f"{place}-use")
    found = []
    if source == "edit":
        page.get_by_test_id(f"{place}-edit-go").click()
        redo = panel.get_by_test_id(f"{place}-redo")
        expect(redo).to_be_enabled(timeout=TIMEOUT * 1000)
        found = [Button("redo", redo, message, fails(app)),
                 Button("redo refused", redo, message, refuses(rt, "start_keyframe_edit"))]  # fmt: skip
        if place == "beat-keyframe":  # elsewhere a made edit is only taken into the page
            found.append(Button("use", use, message, refuses(rt, "update_beat")))
    elif source == "generate":
        panel.get_by_test_id("start-make").click()
        # W86: the picture is kept in its place when it is made; Use makes it the one in use (or the beat's).
        refused = "update_beat" if place == "beat-keyframe" else "use_end_picture"
        found = [Button("use the generated picture", use, message, refuses(rt, refused))]
    elif source == "frame":
        page.get_by_test_id(f"{place}-preview-go").click()
        expect(page.get_by_test_id(f"{place}-segment")).to_have_value("preview", timeout=TIMEOUT * 1000)
        page.wait_for_function("(id) => document.querySelector(`[data-testid=${id}]`)?.readyState >= 1", arg=f"{place}-video")
        found = [Button("use a frame", use, message, refuses(rt, "keyframe_from_preview"))]
    if found:
        expect(use).to_be_visible(timeout=TIMEOUT * 1000)
        page.wait_for_function("() => [...document.querySelectorAll('.keyframe-panel img')].every((i) => i.complete)")
    return found


def check(app: App, page, button: Button, what: str) -> None:  # noqa: ANN001
    """The button fails at each edge of the window; its message goes at the next try. How it is announced and the focus
    are looked at each time and checked last: neither hides a message that is off the screen."""
    before, others = None, []
    for where in EDGES:
        said = words()
        button.script(said)
        put(page, button.button, where)
        button.press(page)
        seen(page, button.button, button.message, said, f"{what}, {button.name}, {where}", button.spare)
        others.append((where, button.message.get_attribute("role"), page.evaluate("window.__focused"),
                       button.button.evaluate("(el) => el === document.activeElement")))  # fmt: skip
        if before is not None:
            expect(button.message).not_to_contain_text(before)
        before = said
        player._shot(page, f"a-{what}-{button.name}-{where}".replace(" ", "-"))
    for where, role, moved_to, focused in others:
        assert role in ("alert", "status"), (what, button.name, where, role)  # a screen reader says it
        assert moved_to == [], (what, button.name, where)
        assert focused or not button.keeps_focus, (what, button.name, where)
    button.script(None)


@SIZES
@PLACES
def test_the_message_is_in_the_window_with_the_button_that_was_pressed(edge, clips, tmp_path, place, size) -> None:  # noqa: ANN001
    with App(tmp_path, clips) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": size[0], "height": size[1]})
        open_place(app, page, place)
        what = f"{place}-{size[0]}"
        for source in ("edit", "generate", "upload", "frame"):
            for button in buttons(app, page, place, source):
                check(app, page, button, what)
            for button in results(app, page, place, source):
                check(app, page, button, what)
            page.get_by_test_id(f"{place}-close").click()
            expect(page.get_by_test_id(place).locator(".field-error")).to_have_count(0)
        if place == "beat-keyframe":
            remove = page.get_by_test_id(f"{place}-remove")
            message = page.get_by_test_id(place).get_by_test_id(f"{place}-error")
            check(app, page, Button("remove", remove, message, refuses(app.runtime, "update_beat")), what)
            expect(page.get_by_test_id(f"{place}-thumb")).to_be_visible()
        page.close()


@SIZES
@PLACES
def test_a_user_who_scrolled_away_stays_there(edge, clips, tmp_path, place, size) -> None:  # noqa: ANN001
    """Above the button or below it, the button comes no nearer to the window, and what they look at stays where it is.
    (Not below a storyboard's card: while the end of its row is in the window, the browser cannot hold what is below the
    row, which the message makes taller. The status bar's note about the image model is left out: at the top of the page
    it moves what is below it.)"""
    with App(tmp_path, clips) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": size[0], "height": size[1]})
        open_place(app, page, place)
        page.evaluate("""() => { const sheet = new CSSStyleSheet();  // a constructed sheet: the page's policy refuses <style>
            sheet.replaceSync(".gpu-indicator { display: none !important }");
            document.adoptedStyleSheets = [...document.adoptedStyleSheets, sheet]; }""")
        for source in ("edit", "generate", "frame"):
            button = buttons(app, page, place, source)[0]
            for away in (-1, 1):
                said = words()
                button.script(said)
                app.gate.clear()
                put(page, button.button, "middle")
                button.press(page)
                under_way(page, button)
                at = button.button.evaluate("""(button, way) => {
                  const height = document.documentElement.clientHeight, box = button.getBoundingClientRect();
                  window.scrollBy({ top: way < 0 ? box.top - height - 150 : box.bottom + 150, behavior: 'instant' });
                  window.__looksAt = [...document.querySelectorAll('main *, .brand')].findLast((el) =>
                    !el.children.length && !el.closest('.keyframe, .start-image, .storyboard') &&
                    el.checkVisibility() && el.getBoundingClientRect().top > 0 &&
                    el.getBoundingClientRect().bottom < height);
                  return window.__looksAt.getBoundingClientRect().top;
                }""", away)  # fmt: skip
                expect(button.button).not_to_be_in_viewport()
                before = button.button.bounding_box()["y"]
                app.gate.set()
                expect(button.message).to_contain_text(said, timeout=TIMEOUT * 1000)
                settle(page)
                expect(button.button).not_to_be_in_viewport()
                assert away * (button.button.bounding_box()["y"] - before) <= 1, (source, away)
                if place != "beat-keyframe" or away < 0:
                    assert abs(page.evaluate("window.__looksAt.getBoundingClientRect().top") - at) <= 1, (
                        source, away, page.evaluate("window.__looksAt.outerHTML"))
                if away < 0:
                    expect(button.message).not_to_be_in_viewport()
                assert page.evaluate("window.__focused") == []
            button.script(None)
            page.get_by_test_id(f"{place}-close").click()
        page.close()


def test_a_message_belongs_to_one_try(edge, clips, tmp_path) -> None:  # noqa: ANN001
    """It goes when the user tries again (before that try ends), closes the panel or takes another way, and with its
    scene; the answer to a try whose panel was closed is not shown in a new one."""
    with App(tmp_path, clips) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": 1280, "height": 900})
        open_scene(app, page)
        page.get_by_test_id("direction").fill("she looks up")
        message = page.get_by_test_id("keyframe").get_by_test_id("keyframe-error")
        edit = buttons(app, page, "keyframe", "edit")[0]
        first, second, third = words(), words(), words()
        app.fail = first
        edit.button.click()
        expect(message).to_contain_text(first, timeout=TIMEOUT * 1000)
        app.gate.clear()
        app.fail = second
        edit.button.click()
        expect(page.get_by_test_id("keyframe-job")).to_be_visible()
        expect(message).to_have_count(0)
        app.gate.set()
        expect(message).to_contain_text(second, timeout=TIMEOUT * 1000)

        # A failed Redo leaves the picture it was to replace, and it can still be used.
        app.fail = None
        edit.button.click()
        result = page.get_by_test_id("keyframe-result")
        expect(result).to_be_visible(timeout=TIMEOUT * 1000)
        expect(message).to_have_count(0)
        seed = result.get_attribute("data-seed")
        app.fail = third
        page.get_by_test_id("keyframe-redo").click()
        expect(message).to_contain_text(third, timeout=TIMEOUT * 1000)
        expect(result).to_have_attribute("data-seed", seed)
        page.get_by_test_id("keyframe-use").click()
        expect(page.get_by_test_id("keyframe-thumb")).to_be_visible()
        expect(message).to_have_count(0)
        page.get_by_test_id("keyframe-remove").click()
        expect(page.get_by_test_id("keyframe-add")).to_be_visible()  # W86: the server removes it, then the slot shows it

        # Closed and opened again, and another way to set the picture.
        for leave in (lambda: page.get_by_test_id("keyframe-close").click(), lambda: None):
            app.fail = said = words()
            edit = buttons(app, page, "keyframe", "edit")[0]
            edit.button.click()
            expect(message).to_contain_text(said, timeout=TIMEOUT * 1000)
            leave()
            kmod._open_source(page, "keyframe", "upload")
            expect(message).to_have_count(0)
            kmod._open_source(page, "keyframe", "edit")
            expect(message).to_have_count(0)

        # The answer to a press from before the panel was closed comes when it is open again.
        late, real, reached, answer = words(), app.runtime.start_keyframe_edit, threading.Event(), threading.Event()

        def slow(*args, **kw):  # noqa: ANN002, ANN003, ANN202
            reached.set()
            assert answer.wait(TIMEOUT)
            raise SubmissionRejected(late)

        app.runtime.start_keyframe_edit = slow
        page.get_by_test_id("keyframe-description").fill("she sits down")
        page.get_by_test_id("keyframe-edit-go").click()
        assert reached.wait(TIMEOUT)
        page.get_by_test_id("keyframe-close").click()
        kmod._open_source(page, "keyframe", "edit")
        with page.expect_response("**/api/keyframes/edit"):
            answer.set()
        settle(page)
        expect(page.get_by_test_id("keyframe").locator(".field-error")).to_have_count(0)
        app.runtime.start_keyframe_edit = real

        # What only says that the image model is downloaded first goes when that is done.
        page.route("**/api/keyframes/edit", lambda route: route.fulfill(
            status=202, content_type="application/json", body='{"waiting": true, "download": {}}'))  # fmt: skip
        page.get_by_test_id("keyframe-description").fill("she sits down")
        page.get_by_test_id("keyframe-edit-go").click()
        expect(message).to_have_text("Downloading the image model; edit again when it is ready.")
        page.evaluate("window.dispatchEvent(new CustomEvent('iatdn:model-download-done', { detail: {} }))")
        expect(message).to_have_count(0)
        page.unroute_all(behavior="wait")

        # Generate's own message: an earlier picture's failure is not shown for a try that is refused at once, and not
        # in a panel opened later.
        failed, refused = buttons(app, page, "keyframe", "generate")
        app.fail = old = words()
        failed.button.click()
        expect(failed.message).to_contain_text(old, timeout=TIMEOUT * 1000)
        said = words()
        refused.script(said)
        refused.button.click()
        expect(refused.message).to_contain_text(said)
        expect(failed.message).to_have_count(0)
        refused.script(None)
        page.get_by_test_id("keyframe-close").click()
        failed = buttons(app, page, "keyframe", "generate")[0]
        expect(failed.button).to_be_enabled()
        expect(page.get_by_test_id("keyframe").locator(".field-error")).to_have_count(0)

        # Another scene.
        edit = buttons(app, page, "keyframe", "edit")[0]
        app.fail = said = words()
        edit.button.click()
        expect(message).to_contain_text(said, timeout=TIMEOUT * 1000)
        app.fail = None
        before = app.runtime.snapshot().epoch
        app.runtime.submit_seed(player.IMAGE)
        app.runtime.wait_until(lambda s: s.epoch > before, TIMEOUT)
        expect(message).to_have_count(0, timeout=UI_MS)
        expect(page.get_by_test_id("keyframe-description")).to_have_value("she stands by the window")
        page.close()


@SIZES
def test_an_unexpected_error_says_only_the_apps_own_words_there(edge, clips, tmp_path, size) -> None:  # noqa: ANN001
    """The same place and the same rules; what the error itself says is never shown. During a pause, its words do not
    say to try again."""
    with App(tmp_path, clips) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": size[0], "height": size[1]})
        open_scene(app, page)
        page.get_by_test_id("direction").fill("she looks up")
        for source, work in (("edit", "start_keyframe_edit"), ("frame", "start_keyframe_preview")):
            button = buttons(app, page, "keyframe", source)[0]
            for error in (RuntimeError, ValueError, KeyError):
                script = refuses(app.runtime, work, error)
                for where in EDGES:
                    script("made-up technical words")
                    put(page, button.button, where)
                    with page.expect_response(lambda r: r.status == 500):
                        press(page, button.button)
                    seen(page, button.button, button.message, refusals.NOT_DONE, f"{source}, {error.__name__}, {where}")
                    expect(button.message).to_have_text(refusals.NOT_DONE)
                    expect(page.locator("body")).not_to_contain_text("made-up technical words")
                player._shot(page, f"a-unexpected-{source}-{error.__name__}-{size[0]}")
                script(None)
            hold = app.runtime.pause_renders("Rendering is paused while a made-up job runs.")
            expect(button.message).to_have_text("The app could not do that.", timeout=UI_MS)
            app.runtime.resume_renders(hold)
            expect(button.message).to_have_text(refusals.NOT_DONE, timeout=UI_MS)
            page.get_by_test_id("keyframe-close").click()
        page.close()


@SIZES
def test_the_new_scenes_own_fit_and_generate_say_it_below_their_button(edge, clips, tmp_path, size) -> None:  # noqa: ANN001
    """The panel above the new scene's end picture uses the same controls."""
    photo = tmp_path / "tall.png"
    Image.effect_noise((600, 1050), 40).convert("RGB").save(photo)
    with App(tmp_path / "app", clips) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": size[0], "height": size[1]})
        page.goto(app.base + "/")
        panel = page.get_by_test_id("seed-panel")
        make, ended = panel.get_by_test_id("start-make"), panel.get_by_test_id("start-status")
        for mode in ("generate", "fit"):
            page.get_by_test_id(f"start-mode-{mode}").click()
            if mode == "generate":
                panel.get_by_test_id("start-text").fill("A quiet room at dusk.")
            else:
                page.get_by_test_id("fit-mode-outpaint").click()
                expect(page.get_by_test_id("fit-mode-outpaint")).to_have_attribute("aria-checked", "true")
                page.get_by_test_id("seed-file").set_input_files(str(photo))  # Fit starts by itself
                expect(panel.get_by_test_id("start-preview")).to_be_visible(timeout=TIMEOUT * 1000)
            check(app, page, Button(mode, make, ended, fails(app), spare=PAUSE_LINE), f"seed-{size[0]}")
            refused = Button(f"{mode} refused", make, panel.get_by_test_id("start-error"),
                             refuses(app.runtime.start_images, "start", start_jobs.StartRejected))  # fmt: skip
            check(app, page, refused, f"seed-{size[0]}")
            expect(ended).to_have_count(0)
        page.close()
