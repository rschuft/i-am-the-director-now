"""Browser contract for what the page offers while rendering is paused, in headless Microsoft Edge: a starting image or a
training has the whole GPU, and the app refuses everything else that needs it.

Every control whose request the app refuses then is greyed out, and one line says why (the app's own reason) and to wait,
in the window with the control and over nothing, whether the control was at the top, in the middle or at the bottom of
the window when the pause started, at 1280x900 and 390x844. Nothing scrolls between the start or the end of the pause
and the check, and nothing is loaded again: when the pause is over, everything can be used. During it the request of each
of them is sent past the page, and the app refuses it. No text names a step that is refused, nothing is asked for by
itself, and everything the app accepts still works: words, settings, uploads, Keep it, Remove, Stop, another take, and
the job's own progress and Cancel.

The rig of ``test_browser_end_picture_error.py`` with the cast and both real job runners over fake driver processes; a
hold is the one the runtime gives an exclusive job. Skips like ``test_browser_player.py``. ``IATDN_SHOTS_DIR=<folder>``
saves the screenshots.
"""

from __future__ import annotations

import base64
import importlib.util
import itertools
import re
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest
from PIL import Image

from i_am_the_director_now.application.runtime import SceneRuntime
from i_am_the_director_now.cast.library import CastLibrary
from i_am_the_director_now.imagegen import detect, start_jobs
from i_am_the_director_now.imagegen.sources import ActorPhotos
from i_am_the_director_now.persistence.store import MediaRoots, SqliteSceneStore
from i_am_the_director_now.settings import Settings
from i_am_the_director_now.steering.prompts import PromptCatalog
from i_am_the_director_now.training import jobs

HERE = Path(__file__).resolve().parent


def _load(name: str, path: Path):  # noqa: ANN202
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


base = _load("browser_end_picture_error", HERE / "test_browser_end_picture_error.py")
trains = _load("browser_training", HERE / "test_browser_training.py")
redos = _load("browser_redo", HERE / "test_browser_redo.py")
restored = _load("browser_queue_hold", HERE / "test_browser_queue_hold.py")
board, kmod, player, fakes = base.board, base.kmod, base.player, base.fakes

pytestmark = player.pytestmark
edge = player.edge
clips = player.clips
expect = player.expect
TIMEOUT, UI_MS = player.TIMEOUT, player.UI_MS
TRAINING, PICTURE = "training", "starting image"
KINDS = pytest.mark.parametrize("kind", [TRAINING, PICTURE])
ACTOR = "Mira"
REASONS = {TRAINING: jobs.PAUSED_NOTE.format(name=ACTOR, minutes=30), PICTURE: start_jobs.PAUSED_NOTE}
NEXT = "Wait for it to finish first."
REFUSED_STEPS = ("try again", "retry it or", "retry it in", "make the video again", "make it again", "press start again")


def until(check: Callable[[], object]) -> None:
    """Wait for a state that has no event of its own (bounded)."""
    deadline = time.monotonic() + TIMEOUT
    while not check():
        assert time.monotonic() < deadline
        threading.Event().wait(0.01)


class App(base.App):
    """``driver``: holds the starting image's driver; ``trainer.hold``: the training's (at its third step)."""

    def __init__(self, root: Path, clips_: list[Path]) -> None:
        super().__init__(root, clips_)
        self.trainer = trains.Trainer(trains.training_fakes)
        self.driver = threading.Event()
        self.driver.set()
        self.actor = ""

        def drive(proc) -> None:  # noqa: ANN001
            proc.emit("phase", phase="rendering", load_s=1.0)
            assert proc.gate.wait(TIMEOUT)
            if not proc.killed:
                fakes.paints_start(proc)

        self.spawn = lambda args, **kw: fakes.FakeDriver(args, script=drive, gate=self.driver, **kw)

    def _factory(self, settings: Settings) -> SceneRuntime:
        cast_root = self.root / "cast"
        store = SqliteSceneStore.open(self.root / "state.sqlite3", MediaRoots.of(self.media, cast_root))
        cast = CastLibrary(cast_root, store, detector=trains.cast_contract._detector(),
                           captioner=trains.cast_contract.Captioner())  # fmt: skip
        prompts = PromptCatalog.open(settings.config_dir, base.REPO / "config" / "director.system.default.md")
        rt = self.runtime = SceneRuntime(director=self.director, renderer=self.renderer, media=self.media,
                                         gpu_bundle_id=player.GPU, prompts=prompts, stills=self.stills, store=store,
                                         cast=cast)  # fmt: skip
        rt.start_images = start_jobs.StartImageRunner(
            settings, rt, root=Path(self.media.uploads_root).parent / start_jobs.ROOT_DIR,
            actors=ActorPhotos(cast_root, store), spawn=self.spawn, scan=lambda s: detect.scan(self.slot), poll_s=0.02,
            store=store, cutout_model=lambda s: fakes.NO_CUTOUT_MODEL)  # fmt: skip
        child = trains.training_fakes

        def train(proc) -> None:  # noqa: ANN001
            try:
                self.trainer.script(proc)
            except OSError:  # its folder went with it
                if not proc.killed:
                    raise

        rt.training = jobs.TrainingRunner(
            settings, store, cast, rt, spawn=lambda args, **kw: child.FakeChild(args, script=train, **kw),
            environment=lambda s, log: Path("python.exe"), assets=lambda s: Path("dev.safetensors"),
            base_files=lambda s: (Path("te"), Path("vae")), detect=child.fake_detect, measure=child.plenty_memory,
            steps=6, checkpoint_every=3, poll_s=0.02, downloads=child.no_downloads(settings))  # fmt: skip
        return rt

    def cast_an_actor(self) -> None:
        cast = self.runtime.cast
        self.actor = cast.create_actor(ACTOR)["actor_id"]
        folder = self.root / "photos"
        folder.mkdir(exist_ok=True)
        for photo in trains._photos(folder, 10):
            cast.add_photo(self.actor, photo)
        assert cast.wait_captions(TIMEOUT)

    def failed_direction(self, words: str = "she jumps") -> int:
        """A direction whose video failed (for an ordinary reason, with no words for the page); nothing waits behind
        it, so it does not hold the queue."""
        real = self.renderer.render

        def broken(request, **kw):  # noqa: ANN001, ANN003, ANN202
            raise KeyError("frames")

        self.renderer.render = broken
        try:
            revision = self.runtime.submit_instruction(words, direct=True)
            assert self.runtime.wait_for_revision(revision, TIMEOUT).status == "failed"
        finally:
            self.renderer.render = real
        self.until_free()
        return revision

    def until_free(self) -> None:
        """No job has the GPU, and one could take it."""
        until(lambda: self.runtime.renders_paused is None and self.runtime.training_busy_reason() is None)


@contextmanager
def held(app: App, kind: str) -> Iterator[str]:
    """The GPU as a job of ``kind`` holds it (the hold the runtime gives one); its reason."""
    hold = app.runtime.pause_renders(REASONS[kind])
    try:
        yield REASONS[kind]
    finally:
        app.runtime.resume_renders(hold)


def start_job(app: App, kind: str) -> str:
    """A real job of ``kind``, which holds the GPU until it is cancelled or let go on (:func:`end_job`); its reason."""
    rt = app.runtime
    app.until_free()
    if kind == TRAINING:
        app.trainer.hold.clear()
        rt.training.start(app.actor)
        assert app.trainer.at_step.wait(TIMEOUT)
    else:
        app.driver.clear()
        rt.start_images.start("generate", size=(768, 448), text="A quiet room at dusk.")
    until(lambda: rt.renders_paused)
    return rt.renders_paused


def end_job(app: App, kind: str) -> None:
    if kind == TRAINING:
        app.runtime.training.cancel()
        app.trainer.hold.set()
    else:
        app.driver.set()
    app.until_free()


# --- the requests, past the page ----------------------------------------------------------------------------------

SEND = """async ([path, json, form, image]) => {
  const headers = { 'Idempotency-Key': crypto.randomUUID() };
  let body;
  if (json) {
    headers['Content-Type'] = 'application/json';
    body = JSON.stringify(json);
  } else {
    body = new FormData();
    for (const [k, v] of Object.entries(form)) body.append(k, v);
    if (image) body.append('image', new Blob([Uint8Array.from(atob(image), (c) => c.charCodeAt(0))], { type: 'image/jpeg' }), 'p.jpg');
  }
  const answer = await fetch(path, { method: 'POST', headers, body });
  return [answer.status, (await answer.json()).detail ?? null];
}"""


def send(page, path: str, json: dict | None = None, form: dict | None = None, image: Path | None = None):  # noqa: ANN001, ANN201
    picture = None if image is None else base64.b64encode(image.read_bytes()).decode()
    return page.evaluate(SEND, [path, json, form or {}, picture])


def requests(app: App, page) -> dict[str, Callable[[], list]]:  # noqa: ANN001
    """Each request that asks for the GPU, as the page sends it."""
    rt = app.runtime
    failed = next((r.revision for r in rt.snapshot().records if r.status == "failed"), 0)
    slot = next(r.revision for r in rt.snapshot().records if r.status == "published")
    beats = {scope: rt.storyboard_view(scope, size=(768, 448))["beats"] for scope in ("scene", "new")}
    beat = beats["scene"][0]["id"] if beats["scene"] else "none"
    return {
        "a direction": lambda: send(page, "/api/scene", {"instruction": "she nods", "direct": True}),
        "a retry": lambda: send(page, "/api/scene/retry", {"revision": failed}),
        "a redo": lambda: send(page, "/api/scene/redo", {"slot": slot, "instruction": "she nods", "direct": True}),
        "a new scene": lambda: send(page, "/api/seed", form={"seed_prompt": "she nods", "direct": "true"}, image=player.IMAGE),
        "an edit": lambda: send(page, "/api/keyframes/edit", form={"base": "last", "description": "she stands"}),
        "a preview": lambda: send(page, "/api/keyframes/preview", form={"text": "she nods", "direct": "true"}),
        "a beat's end picture": lambda: send(page, f"/api/storyboard/beats/{beat}/picture", {"scope": "scene", "direct": True}),
        "a beat's end picture from its own words": lambda: send(
            page, f"/api/storyboard/beats/{beat}/picture", {"scope": "scene", "end": "she stands"}),
        "the storyboard's video": lambda: send(page, "/api/storyboard/render", {"direct": True}),
        "a generated picture": lambda: send(page, "/api/seed/start-image", form={"mode": "generate", "text": "A room."}),
        "Fit with outpaint": lambda: send(
            page, "/api/seed/start-image", form={"mode": "fit", "fit_mode": "outpaint"}, image=player.IMAGE),
        "a training": lambda: send(page, f"/api/cast/actors/{app.actor}/train", {"download": False}),
    }  # fmt: skip


EXCLUSIVE = {"a generated picture", "Fit with outpaint", "a training"}  # they need the GPU from a job that has it
JOB_RUNS = {TRAINING: "an actor's LoRA is training; wait for it to finish",
            PICTURE: "a starting image is being made; wait for it to finish"}  # fmt: skip
ONE_AT_A_TIME = ("one at a time", "one training runs at a time")


def refused(name: str, kind: str, reason: str, answer: list) -> None:
    """The app refuses it, for the pause."""
    status, detail = answer
    assert status in (409, 422), (name, kind, answer)
    if name in EXCLUSIVE:
        assert detail == JOB_RUNS[kind] or any(said in detail for said in ONE_AT_A_TIME), (name, kind, answer)
    else:
        assert reason in detail, (name, kind, answer)


@KINDS
def test_the_app_refuses_every_request_whose_control_is_greyed_out(edge, clips, tmp_path, kind) -> None:  # noqa: ANN001
    """With a real job of each kind. Before it none of them is refused for that (an accepted one would start work, so
    only its refusal's reason is looked at there)."""
    with App(tmp_path, clips) as app:
        page = edge.new_page()
        base.open_scene(app, page)
        app.cast_an_actor()
        app.runtime.add_beat("scene", text="she waves")
        app.failed_direction()
        seen = {}
        reason = start_job(app, kind)
        for name, request in requests(app, page).items():
            seen[name] = request()
            refused(name, kind, reason, seen[name])
        # What the page leaves on is accepted.
        rt, beat = app.runtime, app.runtime.storyboard_view("scene")["beats"][0]["id"]
        accepted = {
            "words of a beat": lambda: send(page, "/api/storyboard/beats", {"scope": "scene", "text": "she turns"}),
            "an uploaded end picture": lambda: send(page, "/api/keyframes/upload", image=kmod.KEYFRAME_PICTURE),
            "where the starting image is cut": lambda: send(page, "/api/seed/frame", image=player.IMAGE),
            "a beat's copy": lambda: send(page, f"/api/storyboard/beats/{beat}/duplicate", {"scope": "scene"}),
            "the suggested movement": lambda: send(page, f"/api/storyboard/beats/{beat}/suggest", {"scope": "scene"}),
            "Stop": lambda: send(page, "/api/scene/queue/clear", {"reason": "stop"}),
        }
        for name, request in accepted.items():
            seen[name] = request()
            assert "paused" not in (seen[name][1] or "") and "GPU" not in (seen[name][1] or ""), (name, seen[name])
            assert seen[name][0] < 300 or name == "the suggested movement", (name, seen[name])  # (it has no picture)
        early = page.evaluate("""() => fetch('/api/keyframes/prepare', { method: 'PUT',
          headers: { 'Content-Type': 'application/json' }, body: '{"opening": false}' }).then((r) => r.status)""")
        seen["the image model loaded early (by itself when Edit opens)"] = [early, None]
        assert early == 200
        if kind == TRAINING:
            seen["Fit with blurred sides"] = send(
                page, "/api/seed/start-image", form={"mode": "fit", "fit_mode": "blurred"}, image=player.IMAGE)
            assert seen["Fit with blurred sides"][0] == 202
        end_job(app, kind)
        assert rt.renders_paused is None
        seen["a direction, after it"] = requests(app, page)["a direction"]()
        assert seen["a direction, after it"][0] == 202
        app.published(app.record(lambda r: r.instruction == "she nods").revision)
        player._evidence(f"b-requests-{kind.replace(' ', '-')}", {"reason": reason, "answers": seen})
        page.close()


# --- every greyed-out control, wherever it is -----------------------------------------------------------------------

# The visible elements whose own text has some of ``words`` (not a button's own name).
SAYS = """(words) => {
  const found = [];
  const walk = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  while (walk.nextNode()) {
    const el = walk.currentNode.parentElement, text = walk.currentNode.data.toLowerCase();
    if (el.checkVisibility() && el.closest('script, style, button') === null && words.some((w) => text.includes(w.toLowerCase()))) found.push(el.outerHTML.slice(0, 160));
  }
  return found;
}"""


def no_refused_step(page) -> None:  # noqa: ANN001
    assert page.evaluate(SAYS, list(REFUSED_STEPS)) == []


def paused_there(page, control, reason: str, what: str) -> None:  # noqa: ANN001
    """The control is greyed out, and the line says why and what to do: both are in the window, with nothing over them,
    and nothing else says it."""
    line = page.get_by_test_id("renders-paused")
    expect(line).to_contain_text(reason, timeout=UI_MS)
    expect(control).to_be_disabled()
    expect(line).to_have_text(f"{reason} {NEXT}")
    expect(control).to_have_attribute("title", f"{reason} {NEXT}")
    expect(control).to_have_css("opacity", "0.45")  # it looks greyed out
    base.settle(page)
    assert base.uncovered(line) and base.uncovered(control), (what, control.bounding_box(), line.bounding_box())
    assert len(page.evaluate(SAYS, [reason])) == 1, (what, page.evaluate(SAYS, [reason]))
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth"), what
    no_refused_step(page)


# These were greyed out before as ``disabled``, which takes the focus away. Every other control keeps it.
LOSE_FOCUS = {"redo", "make the video", "try again", "make the video from here"}


def does_nothing(page, control, focused: bool) -> None:  # noqa: ANN001
    """The greyed-out control sends nothing, with the keyboard (``focused``) and with the mouse."""
    sent: list[str] = []

    def note(request) -> None:  # noqa: ANN001
        if request.method != "GET" and not request.url.endswith("/api/playback"):
            sent.append(request.url)

    page.on("request", note)
    if focused:
        page.keyboard.press("Enter")
        page.keyboard.press("Space")
        expect(control).to_be_focused()
    box = control.bounding_box()
    page.mouse.click(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    base.settle(page)
    page.remove_listener("request", note)
    assert sent == []


def through_pauses(app: App, page, controls: dict, what: str, kinds: Iterator[str], *, at_it: bool = True) -> None:  # noqa: ANN001
    """Each control through a pause at each place in the window, as it is before and after. ``at_it``: the user is at
    the control (the focus is on it, and stays there); with others at both edges of the window there is no room for all
    of them."""
    for (name, control), where in itertools.product(controls.items(), base.EDGES):
        expect(control).to_be_enabled(timeout=UI_MS)
        base.put(page, control, where)
        page.evaluate("() => document.activeElement.blur()")
        if at_it:
            control.evaluate("(el) => el.focus({ preventScroll: true })")
        kind = next(kinds)
        page.evaluate("() => { window.__same = true; }")
        at = control.bounding_box()["y"]
        with held(app, kind) as reason:
            paused_there(page, control, reason, f"{what}, {name}, {where}, {kind}")
            moved = at - control.bounding_box()["y"]  # what is on screen: at most what the line covers, and its gap
            assert -1 <= moved <= page.get_by_test_id("renders-paused").bounding_box()["height"] + 10, (name, where, moved)
            player._shot(page, f"b-{what}-{name}-{where}-{kind}".replace(" ", "-"))
            stays = at_it and name not in LOSE_FOCUS
            if stays:
                expect(control).to_be_focused()
            does_nothing(page, control, stays)
        expect(control).to_be_enabled(timeout=UI_MS)
        expect(page.get_by_test_id("renders-paused")).to_have_count(0)
        if stays:
            expect(control).to_be_focused()
        assert page.evaluate("window.__same") is True  # the same page
        assert page.evaluate(SAYS, [REASONS[kind]]) == []


@base.SIZES
def test_the_scenes_own_controls_wait_for_the_pause(edge, clips, tmp_path, size) -> None:  # noqa: ANN001
    """Direct, Retry and Redo in History, and the end picture's panel."""
    kinds = itertools.cycle((TRAINING, PICTURE) if size[0] > 500 else (PICTURE, TRAINING))
    with App(tmp_path, clips) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": size[0], "height": size[1]})
        base.open_scene(app, page)
        app.failed_direction()
        get = page.get_by_test_id
        get("direction").fill("she looks up")
        base.buttons(app, page, "keyframe", "edit")
        get("keyframe-edit-go").click()
        expect(get("keyframe-redo")).to_be_enabled(timeout=TIMEOUT * 1000)
        through_pauses(app, page, {
            "direct": get("direct-submit"), "edit": get("keyframe-edit-go"), "redo the edit": get("keyframe-redo"),
        }, f"scene-{size[0]}", kinds)  # fmt: skip
        expect(get("status")).to_contain_text("Try again; if it fails again, restart the app.", timeout=UI_MS)
        with held(app, next(kinds)):
            expect(get("status")).to_have_text(re.compile("It could not be made.$"), timeout=UI_MS)
        expect(get("status")).to_contain_text("Try again", timeout=UI_MS)

        get("keyframe-close").click()
        base.buttons(app, page, "keyframe", "frame")
        through_pauses(app, page, {"preview": get("keyframe-preview-go")}, f"scene-{size[0]}", kinds)
        get("keyframe-close").click()
        base.buttons(app, page, "keyframe", "generate")
        make = get("keyframe-panel").get_by_test_id("start-make")
        through_pauses(app, page, {"generate": make}, f"scene-{size[0]}", kinds)
        get("keyframe-close").click()

        history = get("history")
        history.locator("summary").first.click()
        failed = history.locator(".history-item[data-status=failed]")
        expect(failed.get_by_test_id("history-error")).to_have_text(
            "It could not be made. Try again; if it fails again, restart the app.", timeout=UI_MS)
        through_pauses(app, page, {"retry in History": failed.get_by_test_id("history-retry"),
                                   "redo": history.get_by_test_id("redo-open")}, f"scene-{size[0]}", kinds)  # fmt: skip
        with held(app, next(kinds)):
            expect(failed.get_by_test_id("history-error")).to_have_text("It could not be made.", timeout=UI_MS)
        history.get_by_test_id("redo-open").click()
        get("redo-text").fill("she smiles again")
        through_pauses(app, page, {"make a new take": get("redo-submit")}, f"scene-{size[0]}", kinds)
        with held(app, next(kinds)):
            expect(get("redo-submit")).to_be_disabled(timeout=UI_MS)
            get("redo-text").fill("she smiles again, slowly")
        expect(get("redo-text")).to_have_value("she smiles again, slowly")
        page.close()


@base.SIZES
def test_retry_in_the_queue_waits_for_the_pause_too(edge, clips, tmp_path, size) -> None:  # noqa: ANN001
    """The app lets go of a failed direction that nothing waits behind, and no job takes the GPU while one waits. So the
    page can have both only in a state read while one became the other, which is made up here; the hold is real."""
    with App(tmp_path, clips) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": size[0], "height": size[1]})
        base.open_scene(app, page)
        failed = app.failed_direction()

        def both(route) -> None:  # noqa: ANN001
            answer = route.fetch()
            state = answer.json()
            state["queue"]["held"] = {"revision": failed, "instruction": "she jumps", "error": None, "interrupted": False}
            route.fulfill(response=answer, json=state)

        page.route("**/api/state", both)
        page.reload()
        held_line, retry = page.get_by_test_id("queue-held"), page.get_by_test_id("queue-held-retry")
        expect(held_line).to_contain_text("Retry it or remove it to go on.", timeout=UI_MS)
        through_pauses(app, page, {"retry in the queue": retry}, f"queue-{size[0]}", itertools.cycle((TRAINING, PICTURE)),
                       at_it=False)  # fmt: skip
        with held(app, TRAINING):
            expect(held_line).to_contain_text("nothing waits behind it. Remove it, or retry it later.", timeout=UI_MS)
            expect(page.get_by_test_id("status")).to_contain_text("remove it, or retry it later.")
            expect(page.get_by_test_id("queue-held-remove")).to_be_enabled()
            expect(page.get_by_test_id("queue-stop")).to_be_enabled()
        page.unroute_all(behavior="wait")
        page.close()


@base.SIZES
def test_a_new_scene_and_the_storyboard_wait_for_the_pause(edge, clips, tmp_path, size) -> None:  # noqa: ANN001
    kinds = itertools.cycle((PICTURE, TRAINING) if size[0] > 500 else (TRAINING, PICTURE))
    photo = tmp_path / "tall.png"
    Image.effect_noise((600, 1050), 40).convert("RGB").save(photo)
    with App(tmp_path / "app", clips) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": size[0], "height": size[1]})
        get, what = page.get_by_test_id, f"new-{size[0]}"
        base.open_place(app, page, "seed-keyframe")
        base.buttons(app, page, "seed-keyframe", "edit")
        through_pauses(app, page, {"start scene": get("seed-start"), "edit": get("seed-keyframe-edit-go")}, what, kinds)
        get("seed-keyframe-close").click()
        base.buttons(app, page, "seed-keyframe", "frame")
        through_pauses(app, page, {"preview": get("seed-keyframe-preview-go")}, what, kinds)
        get("seed-keyframe-close").click()
        get("start-mode-generate").click()
        get("seed-panel").get_by_test_id("start-text").fill("A quiet room at dusk.")
        make = get("seed-panel").get_by_test_id("start-make")
        through_pauses(app, page, {"generate": make}, what, kinds)
        get("start-mode-fit").click()
        expect(get("start-preview")).to_be_visible(timeout=TIMEOUT * 1000)  # blurred sides
        get("fit-mode-outpaint").click()
        get("seed-file").set_input_files(str(photo))
        expect(make).to_have_text("Fill again", timeout=TIMEOUT * 1000)
        app.until_free()
        through_pauses(app, page, {"fill the sides": make}, what, kinds)

        what = f"board-{size[0]}"
        base.open_place(app, page, "beat-keyframe")
        card = board._cards(page).nth(0)
        base.buttons(app, page, "beat-keyframe", "edit")
        through_pauses(app, page, {
            "make the video": get("storyboard-render-all"), "try again": card.get_by_test_id("beat-retry"),
            "make the video from here": get("beat-render-from"), "edit": get("beat-keyframe-edit-go"),
        }, what, kinds)  # fmt: skip
        get("beat-keyframe-close").click()
        base.buttons(app, page, "beat-keyframe", "frame")
        through_pauses(app, page, {"preview": get("beat-keyframe-preview-go")}, what, kinds)
        get("beat-keyframe-close").click()
        base.buttons(app, page, "beat-keyframe", "generate")
        make = get("beat-keyframe-panel").get_by_test_id("start-make")
        through_pauses(app, page, {"generate": make}, what, kinds)
        get("beat-keyframe-close").click()
        app.until_free()
        card.get_by_test_id("beat-end-edit").click()
        get("beat-end-input").fill("she stands at the door")
        through_pauses(app, page, {"a picture from Ends on": get("beat-end-save")}, what, kinds)
        page.close()


@base.SIZES
def test_another_training_waits_for_the_starting_image_in_the_cast(edge, clips, tmp_path, size) -> None:  # noqa: ANN001
    """The Cast covers the page: it says it itself, below Train. A real starting image holds the GPU."""
    with App(tmp_path, clips) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": size[0], "height": size[1]})
        page.goto(app.base + "/")
        app.cast_an_actor()
        page.get_by_test_id("cast-open").click()
        train, note = page.get_by_test_id("actor-train"), page.get_by_test_id("actor-train-note")
        expect(train).to_be_enabled(timeout=UI_MS)
        usual = note.inner_text()
        train.evaluate("(el) => el.scrollIntoView({ block: 'center' })")
        reason = start_job(app, PICTURE)
        expect(page.get_by_test_id("renders-paused")).to_contain_text(reason, timeout=UI_MS)
        expect(train).to_be_disabled()
        expect(note).to_have_text(f"{reason} {NEXT}")
        assert base.uncovered(train) and base.uncovered(note)
        refused("a training", PICTURE, reason, requests_training(app, page))
        train.focus()  # (the window takes the focus itself whenever the page reads the state again)
        does_nothing(page, train, True)
        board._settle(page)
        player._shot(page, f"b-cast-{size[0]}-paused")
        end_job(app, PICTURE)
        expect(train).to_be_enabled(timeout=UI_MS)
        expect(note).to_have_text(usual)
        page.close()


def requests_training(app: App, page) -> list:  # noqa: ANN001
    return send(page, f"/api/cast/actors/{app.actor}/train", {"download": False})


# --- what still works -------------------------------------------------------------------------------------------------


@KINDS
@base.SIZES
def test_a_pause_from_its_start_to_its_end(edge, clips, tmp_path, kind, size) -> None:  # noqa: ANN001
    """A real job. The user goes on with what the app accepts, nothing typed is lost, nothing is asked for by itself and
    no error shows; they end the pause with the job's own Cancel, and go on."""
    with App(tmp_path, clips) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": size[0], "height": size[1]})
        base.open_scene(app, page)
        app.cast_an_actor()
        get, rt = page.get_by_test_id, app.runtime
        get("storyboard-toggle").click()
        for i, words in enumerate(("she waves", "she turns around")):
            board._write(page, words)
            board._picture_made(page, i)
        first, second = (board._cards(page).nth(i) for i in (0, 1))
        first.get_by_test_id("beat-upload-file").set_input_files(str(kmod.KEYFRAME_PICTURE))
        expect(second.get_by_test_id("beat-keep")).to_be_enabled(timeout=UI_MS)  # made from the first one's earlier picture
        get("direction").press_sequentially("she looks")
        asked: list[str] = []
        page.on("request", lambda r: asked.append(f"{r.method} {r.url.removeprefix(app.base)}") if r.method == "POST" else None)
        app.failed_direction()

        def shot(step: str) -> None:
            base.settle(page)
            player._shot(page, f"w-pause-{kind.replace(' ', '-')}-{size[0]}-{step}")

        shot("1-before")
        reason = start_job(app, kind)
        line = get("renders-paused")
        expect(line).to_contain_text(reason, timeout=UI_MS)
        shot("2-paused")

        # Words for the next direction: Enter sends nothing and loses nothing.
        box = get("direction")
        expect(box).to_have_value("she looks")
        box.press_sequentially(" up")
        box.press("Enter")
        expect(get("direction-note")).to_have_count(0)
        expect(box).to_have_value("she looks up")
        assert not [a for a in asked if a.endswith("/api/scene")], asked
        expect(line).to_have_text(f"{reason} {NEXT}")
        assert base.uncovered(line)
        # A new beat, and the words of one: kept, with no end picture asked for.
        new = get("beat-new-input")
        new.click()
        new.press_sequentially("she sits down")
        new.press("Enter")
        third = board._cards(page).nth(2)
        expect(third.get_by_test_id("beat-text")).to_have_text("she sits down", timeout=UI_MS)
        expect(get("storyboard-error")).to_have_count(0)
        expect(third.get_by_test_id("beat-status")).to_have_text("No end picture.")
        expect(third.get_by_test_id("beat-make")).to_be_disabled()
        expect(new).to_have_value("")
        first.get_by_test_id("beat-text").click()
        words = first.get_by_test_id("beat-input")
        words.press_sequentially(" slowly")
        expect(first.get_by_test_id("beat-save")).to_have_text("Save")
        words.press("Enter")
        expect(first.get_by_test_id("beat-text")).to_have_text("she waves slowly", timeout=UI_MS)
        # The end picture's own words wait in their box.
        second.get_by_test_id("beat-end-edit").click()
        ends = second.get_by_test_id("beat-end-input")
        ends.fill("she faces the door")
        ends.press("Enter")
        expect(ends).to_have_value("she faces the door")
        expect(second.get_by_test_id("beat-end-save")).to_be_disabled()
        shot("3-words")
        # Keep it, an upload on a card, one for the next direction, and a setting.
        second.get_by_test_id("beat-keep").click()
        expect(second.get_by_test_id("beat-keep")).to_have_count(0, timeout=UI_MS)
        third.get_by_test_id("beat-upload-file").set_input_files(str(kmod.KEYFRAME_PICTURE))
        expect(third.get_by_test_id("beat-thumb")).to_be_visible(timeout=UI_MS)
        kmod._open_source(page, "keyframe", "upload")
        get("keyframe-file").set_input_files(str(kmod.KEYFRAME_PICTURE))
        expect(get("keyframe-thumb")).to_be_visible(timeout=UI_MS)
        split = rt.split_view()["enabled"]
        get("settings-open").click()
        get("split-switch").click()
        expect(get("split-switch")).to_have_attribute("aria-checked", str(not split).lower())
        assert rt.split_view()["enabled"] is not split
        get("settings-close").click()
        assert page.evaluate(SAYS, [reason]) == [line.evaluate("(el) => el.outerHTML.slice(0, 160)")]
        no_refused_step(page)
        expect(page.locator("main .field-error:visible")).to_have_count(0)
        assert not [a for a in asked if a.endswith(("/picture", "/api/scene", "/api/scene/retry", "/api/keyframes/edit",
                                                   "/api/keyframes/preview", "/api/seed", "/api/storyboard/render"))], asked  # fmt: skip
        shot("4-still-paused")

        # The job's own progress and Cancel.
        if kind == TRAINING:
            get("cast-open").click()
            expect(get("actor-train-status")).to_contain_text("Training · step 3 of 6")
            expect(get("actor-train-paused")).to_have_text(reason)
            get("actor-train-paused").scroll_into_view_if_needed()
            shot("5-progress")
            get("actor-train-cancel").click()
            app.trainer.hold.set()
            expect(get("actor-train-result")).to_have_attribute("data-state", "cancelled", timeout=TIMEOUT * 1000)
            get("cast-close").click()
        else:
            get("seed-toggle").click()
            get("start-mode-generate").click()
            panel = get("seed-panel")
            expect(panel.get_by_test_id("start-status")).to_contain_text("Making the picture", timeout=UI_MS)
            panel.get_by_test_id("start-cancel").evaluate("(el) => el.scrollIntoView({ block: 'center' })")
            shot("5-progress")
            panel.get_by_test_id("start-cancel").click()
            expect(panel.get_by_test_id("start-cancel")).to_have_count(0, timeout=TIMEOUT * 1000)
            get("seed-cancel").click()
        expect(line).to_have_count(0, timeout=TIMEOUT * 1000)

        # Everything is there again by itself, and each thing is offered; nothing was asked for meanwhile.
        expect(box).to_have_value("she looks up")
        expect(ends).to_have_value("she faces the door")
        expect(get("direct-submit")).to_be_enabled()
        expect(third.get_by_test_id("beat-retry")).to_be_enabled()
        assert not [a for a in asked if a.endswith("/picture")], asked
        fourth_words = "she stands up"
        new.click()
        new.press_sequentially(fourth_words)
        new.press("Enter")
        board._picture_made(page, 3)  # asked for by itself again, as before
        second.get_by_test_id("beat-end-save").click()
        expect(second.get_by_test_id("beat-end-text")).to_have_text("she faces the door", timeout=TIMEOUT * 1000)
        shot("6-after")
        app.until_free()
        box.press("Enter")
        app.published(app.record(lambda r: r.instruction == "she looks up").revision)
        expect(box).to_have_value("")
        page.close()


def test_a_beat_written_during_a_pause_gets_its_picture_from_its_card_afterwards(edge, clips, tmp_path) -> None:  # noqa: ANN001
    """In a new scene's storyboard: nothing is asked for when the pause ends, and the card's button makes it."""
    with App(tmp_path, clips) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": 1280, "height": 900})
        page.goto(app.base + "/")
        page.get_by_test_id("seed-file").set_input_files(str(player.IMAGE))
        page.get_by_test_id("seed-storyboard").click()
        expect(page.get_by_test_id("storyboard-start-thumb")).to_be_visible(timeout=UI_MS)
        asked: list[str] = []
        page.on("request", lambda r: asked.append(r.url) if r.url.endswith("/picture") else None)
        with held(app, TRAINING) as reason:
            expect(page.get_by_test_id("renders-paused")).to_contain_text(reason, timeout=UI_MS)
            board._write(page, "she waves")
            card = board._cards(page).nth(0)
            make = card.get_by_test_id("beat-make")
            expect(make).to_be_disabled(timeout=UI_MS)
            base.settle(page)
            assert asked == []
            expect(card.get_by_test_id("beat-status")).to_have_text("No end picture.")
            card.get_by_test_id("beat-text").click()
            card.get_by_test_id("beat-input").press_sequentially(" twice")
            card.get_by_test_id("beat-save").click()
            expect(card.get_by_test_id("beat-text")).to_have_text("she waves twice", timeout=UI_MS)
            expect(page.get_by_test_id("storyboard-error")).to_have_count(0)
        expect(make).to_be_enabled(timeout=UI_MS)
        with page.expect_response("**/api/state"):
            app.runtime.set_tips(True)
            app.runtime.resume_renders(app.runtime.pause_renders("a short pause"))  # the page reads the state again
        assert asked == [] and card.get_attribute("data-picture") == ""
        make.click()
        board._picture_made(page, 0)
        assert len(asked) == 1
        page.close()


def test_fit_is_not_started_by_itself_during_a_training(edge, clips, tmp_path) -> None:  # noqa: ANN001
    """Outpaint needs the GPU: nothing is sent and no error shows, then or after the training, and its button makes it.
    Blurred sides need no model: they are made during the training."""
    photos = [tmp_path / name for name in ("one.png", "two.png")]
    for i, photo in enumerate(photos):
        Image.effect_noise((600, 1050 + i), 40).convert("RGB").save(photo)
    with App(tmp_path / "app", clips) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": 1280, "height": 900})
        page.goto(app.base + "/")
        app.cast_an_actor()
        get = page.get_by_test_id
        get("start-mode-fit").click()
        get("fit-mode-outpaint").click()
        expect(get("fit-mode-outpaint")).to_have_attribute("aria-checked", "true")
        sent: list[str] = []
        page.on("request", lambda r: sent.append(r.url) if r.method == "POST" and r.url.endswith("/api/seed/start-image") else None)
        reason = start_job(app, TRAINING)
        expect(get("renders-paused")).to_contain_text(reason, timeout=UI_MS)
        get("seed-file").set_input_files(str(photos[0]))
        make = get("start-make")
        expect(make).to_have_text("Fill the sides")
        expect(page.get_by_text("one.png", exact=True)).to_be_visible(timeout=UI_MS)
        base.settle(page)
        assert sent == []
        expect(make).to_be_disabled()
        expect(page.locator("main .field-error:visible")).to_have_count(0)
        get("fit-mode-blurred").click()
        expect(get("start-preview")).to_be_visible(timeout=UI_MS)
        assert len(sent) == 1
        get("fit-mode-outpaint").click()
        expect(get("fit-mode-outpaint")).to_have_attribute("aria-checked", "true")
        end_job(app, TRAINING)
        expect(make).to_be_enabled(timeout=UI_MS)
        base.settle(page)
        assert len(sent) == 1
        make.click()
        expect(get("start-note")).to_contain_text("painted by", timeout=TIMEOUT * 1000)
        get("seed-file").set_input_files(str(photos[1]))  # and by itself again
        expect(page.get_by_text("two.png", exact=True)).to_be_visible(timeout=UI_MS)
        expect(get("start-note")).to_contain_text("painted by", timeout=TIMEOUT * 1000)
        assert len(sent) == 3
        page.close()


def test_a_starting_image_made_elsewhere_shows_its_progress_and_cancel_in_an_open_panel(edge, clips, tmp_path) -> None:  # noqa: ANN001
    """The panel was open before the job started: nothing is loaded again."""
    with App(tmp_path, clips) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": 1280, "height": 900})
        page.goto(app.base + "/")
        page.get_by_test_id("start-mode-generate").click()
        panel = page.get_by_test_id("seed-panel")
        panel.get_by_test_id("start-text").fill("A quiet room at dusk.")
        expect(panel.get_by_test_id("start-make")).to_be_enabled()
        start_job(app, PICTURE)
        expect(panel.get_by_test_id("start-status")).to_contain_text("Making the picture", timeout=UI_MS)
        panel.get_by_test_id("start-cancel").click()
        expect(panel.get_by_test_id("start-cancel")).to_have_count(0, timeout=TIMEOUT * 1000)
        expect(page.get_by_test_id("renders-paused")).to_have_count(0, timeout=UI_MS)
        expect(panel.get_by_test_id("start-make")).to_be_enabled()
        page.close()


def test_fit_for_a_photo_chosen_while_another_is_filled_still_starts_by_itself(edge, clips, tmp_path) -> None:  # noqa: ANN001
    """Also when the page hears that the first picture is done before it hears that its pause is over."""
    photos = [tmp_path / name for name in ("one.png", "two.png")]
    for i, photo in enumerate(photos):
        Image.effect_noise((600, 1050 + i), 40).convert("RGB").save(photo)
    with App(tmp_path / "app", clips) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": 1280, "height": 900})
        page.goto(app.base + "/")
        get = page.get_by_test_id
        get("start-mode-fit").click()
        get("fit-mode-outpaint").click()
        expect(get("fit-mode-outpaint")).to_have_attribute("aria-checked", "true")
        app.driver.clear()
        get("seed-file").set_input_files(str(photos[0]))
        expect(get("start-status")).to_contain_text("Making the picture", timeout=UI_MS)
        expect(get("renders-paused")).to_be_visible(timeout=UI_MS)
        get("seed-file").set_input_files(str(photos[1]))
        expect(page.get_by_text("two.png", exact=True)).to_be_visible(timeout=UI_MS)
        sent: list[str] = []
        page.on("request", lambda r: sent.append(r.url) if r.method == "POST" else None)
        page.route("**/api/state", lambda route: route.abort())
        app.driver.set()
        expect(get("start-cancel")).to_have_count(0, timeout=UI_MS)
        base.settle(page)
        expect(get("renders-paused")).to_be_visible()
        assert sent == []
        page.unroute("**/api/state")
        expect(get("renders-paused")).to_have_count(0, timeout=TIMEOUT * 1000)
        expect(get("start-note")).to_contain_text("painted by", timeout=TIMEOUT * 1000)
        assert len(sent) == 1
        page.close()


@KINDS
def test_another_take_can_be_chosen_during_a_pause(edge, clips, tmp_path, kind) -> None:  # noqa: ANN001
    """Nothing is rendered for it, so the app takes it; a redo of the same segment waits."""
    app = redos.player.App(tmp_path, clips)
    app.media = redos.TailClipMedia(tmp_path / "media")
    with app:
        page = edge.new_page()
        page.set_viewport_size({"width": 1280, "height": 900})
        rt = app.runtime
        app.published(rt.submit_seed(player.IMAGE, "The opening."))
        second = rt.submit_instruction("she waves", direct=True)
        first_take = app.published(second)
        app.published(rt.submit_instruction("she nods", direct=True))
        redo = rt.submit_redo(second, "she waves, slower", direct=True)
        app.published(redo)
        until(lambda: rt.training_busy_reason() is None)
        page.goto(app.base + "/")
        page.get_by_test_id("history").locator("summary").first.click()
        takes = page.locator(f"[data-testid=segment-takes][data-slot='{second}']")
        use = takes.get_by_test_id("take-use")
        expect(use).to_be_enabled(timeout=UI_MS)
        hold = rt.pause_renders(REASONS[kind])
        expect(page.get_by_test_id("renders-paused")).to_contain_text(REASONS[kind], timeout=UI_MS)
        expect(takes.get_by_test_id("redo-open")).to_be_disabled()
        expect(use).to_be_enabled()
        use.click()
        page.wait_for_function("(b) => fetch('/api/state').then((r) => r.json()).then((s) => s.segments[1].bundle_id === b)",
                               arg=first_take, timeout=UI_MS)  # fmt: skip
        expect(takes.locator(f"[data-revision='{second}']")).to_have_attribute("data-active", "true", timeout=UI_MS)
        expect(page.get_by_test_id("take-error")).to_have_count(0)
        rt.resume_renders(hold)
        expect(takes.get_by_test_id("redo-open")).to_be_enabled(timeout=UI_MS)
        page.close()


@base.SIZES
def test_a_restored_directions_question_waits_for_the_pause(edge, clips, tmp_path, size) -> None:  # noqa: ANN001
    """A direction the app's stop cut off needs the director, whose model is missing. The app takes no answer during a
    pause: an open question is withdrawn and none is asked, and the queue's button waits. When the pause is over, it is
    asked (again)."""
    with restored.downloads.Hub() as hub:
        with player.App(tmp_path, clips, persistent=True) as app:
            app.published(app.runtime.submit_seed(player.IMAGE))
            app.renderer.gates["continuation"] = gate = threading.Event()
            cut = app.runtime.submit_instruction("she opens the window")
            app.runtime.wait_until(lambda s: s.active is not None and s.active.revision == cut, TIMEOUT)
            runtime = app.runtime
            runtime.close(timeout_s=0.05)  # the app stops while it renders
            gate.set()
            runtime._gpu_lane.thread.join(TIMEOUT)  # noqa: SLF001
        with restored.HeldApp(tmp_path, clips, hub, app.port) as app:
            page = edge.new_page()
            page.set_viewport_size({"width": size[0], "height": size[1]})
            page.goto(app.base + "/")
            question, line = page.get_by_test_id("models-question"), page.get_by_test_id("renders-paused")
            answer = page.get_by_test_id("queue-wait-action")
            answers: list[str] = []
            page.on("request", lambda r: answers.append(r.url) if r.url.endswith("/api/downloads/length") else None)
            expect(question).to_be_visible(timeout=UI_MS)
            with held(app, PICTURE):
                expect(question).to_have_count(0, timeout=UI_MS)
            expect(question).to_be_visible(timeout=UI_MS)
            with held(app, TRAINING) as reason:  # it was open
                expect(question).to_have_count(0, timeout=UI_MS)
                paused_there(page, answer, reason, f"question-{size[0]}")
                player._shot(page, f"b-question-{size[0]}-paused")
                status, detail = send(page, "/api/downloads/length", {"download": False})
                assert (status, detail) == (409, reason)
                answers.clear()
                page.reload()  # a page opened during the pause does not ask either
                expect(line).to_contain_text(reason, timeout=UI_MS)
                expect(answer).to_be_disabled()
                base.settle(page)
                expect(question).to_have_count(0)
            expect(question).to_be_visible(timeout=UI_MS)
            assert answers == []
            question.get_by_test_id("models-question-cancel").click()  # No
            expect(answer).to_have_text("Download the director", timeout=UI_MS)
            expect(question).to_have_count(0)
            base.settle(page)
            through_pauses(app, page, {"the queue's button": answer}, f"question-{size[0]}", itertools.cycle((PICTURE, TRAINING)),
                           at_it=False)  # fmt: skip
            expect(question).to_have_count(0)  # it was answered: not asked again
            said = page.get_by_test_id("queue-wait").locator("span")
            expect(said).to_contain_text("its model is not downloaded. Download it, or press Stop")
            with held(app, TRAINING):
                expect(said).to_contain_text("its model is not downloaded. Download it later, or press Stop", timeout=UI_MS)
            expect(said).to_contain_text("Download it, or press Stop", timeout=UI_MS)
            answer.click()  # the question the user asked for goes too, and comes back when they press the button again
            expect(question).to_be_visible()
            with held(app, PICTURE):
                expect(question).to_have_count(0, timeout=UI_MS)
                expect(answer).to_be_disabled()
                expect(page.get_by_test_id("queue-stop")).to_be_enabled()
            page.close()


def test_a_refusal_the_page_did_not_expect_goes_with_the_pause(edge, clips, tmp_path) -> None:  # noqa: ANN001
    """A pause that starts as a button is pressed: the app's refusal is not left standing once the page knows why."""
    with App(tmp_path, clips) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": 1280, "height": 900})
        base.open_scene(app, page)
        page.get_by_test_id("direction").fill("she looks up")
        edit = base.buttons(app, page, "keyframe", "edit")[0]
        message = page.get_by_test_id("keyframe-error")
        page.route("**/api/state", lambda route: route.abort())  # the page does not hear of the pause yet
        with held(app, TRAINING) as reason:
            edit.button.click()
            expect(message).to_contain_text(reason, timeout=UI_MS)
            page.unroute("**/api/state")
            expect(page.get_by_test_id("renders-paused")).to_contain_text(reason, timeout=TIMEOUT * 1000)
            expect(message).to_have_count(0)
        expect(edit.button).to_be_enabled(timeout=UI_MS)
        # Another failure is not about the pause: it stays, and does not say to try again meanwhile.
        app.fail = "made-up failure: the lamp went out. Switch it on, then try again"
        edit.button.click()
        expect(message).to_contain_text("Switch it on, then try again", timeout=TIMEOUT * 1000)
        app.fail = None
        app.until_free()
        with held(app, PICTURE):
            expect(message).to_have_text("made-up failure: the lamp went out. Switch it on", timeout=UI_MS)
        expect(message).to_contain_text("then try again", timeout=UI_MS)
        page.close()


@base.SIZES
def test_the_keyboard_reaches_everything_during_a_pause_and_the_line_hides_none_of_it(edge, clips, tmp_path, size) -> None:  # noqa: ANN001
    """With Tab, from the top of the page to the new scene's Start scene, at its end: the greyed-out controls are still
    reached, and what has the focus is never behind the line."""
    with App(tmp_path, clips) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": size[0], "height": size[1]})
        base.open_scene(app, page)
        page.get_by_test_id("direction").fill("she looks up")
        base.buttons(app, page, "keyframe", "edit")
        page.get_by_test_id("storyboard-toggle").click()
        board._write(page, "she waves")
        board._picture_made(page, 0)
        page.get_by_test_id("seed-toggle").click()
        page.get_by_test_id("seed-file").set_input_files(str(player.IMAGE))
        expect(page.get_by_test_id("seed-start")).to_be_enabled(timeout=UI_MS)
        page.evaluate("() => { document.activeElement.blur(); window.scrollTo(0, 0); }")
        reached: list[str] = []
        with held(app, TRAINING):
            expect(page.get_by_test_id("renders-paused")).to_be_visible(timeout=UI_MS)
            page.get_by_test_id("cast-open").focus()
            for _ in range(80):
                page.keyboard.press("Tab")
                at = page.evaluate("""() => {
                  const el = document.activeElement, line = document.querySelector('.pause-line').getBoundingClientRect();
                  if (el === document.body) return null;
                  const r = el.getBoundingClientRect();
                  return [el.dataset.testid ?? el.textContent.slice(0, 20), r.bottom <= line.top + 1 || r.height > line.top];
                }""")
                if at is None:
                    break
                assert at[1], at
                reached.append(at[0])
        assert {"direct-submit", "keyframe-edit-go", "seed-start"} <= set(reached), reached
        assert {"direction", "keyframe-description", "beat-new-input", "beat-upload", "seed-prompt"} <= set(reached), reached
        page.close()


@base.SIZES
def test_the_field_the_user_types_in_is_not_covered_by_the_line(edge, clips, tmp_path, size) -> None:  # noqa: ANN001
    with App(tmp_path, clips) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": size[0], "height": size[1]})
        base.open_scene(app, page)
        kmod._open_source(page, "keyframe", "edit")
        field = page.get_by_test_id("keyframe-description")
        field.click()
        for where in base.EDGES:
            page.keyboard.type("she ")
            base.put(page, field, where)
            with held(app, TRAINING):
                expect(page.get_by_test_id("renders-paused")).to_be_visible(timeout=UI_MS)
                base.settle(page)
                assert base.uncovered(field), where
                expect(field).to_be_focused()
                page.keyboard.type("stands ")
            expect(page.get_by_test_id("renders-paused")).to_have_count(0, timeout=UI_MS)
        expect(field).to_have_value("she stands " * 3)
        page.close()
