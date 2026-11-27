"""Browser contract for the post-S13 D-ui features: the render progress bar, the director switch, the
Settings window (prompts with "Restore original") and the size setting, in headless Microsoft Edge.

The app is the real one (real :class:`SceneRuntime`, coordinator, store, API and built ``web/dist``);
the director is a gated fake, and every render goes through the REAL GPU worker process in its
test-only fake mode (``IATDN_GPU_WORKER_FAKE``): its protocol lines, phases and per-step diffusion
progress reach the page exactly as a real worker's would. The fake worker's output is a JSON note,
so the renderer here then hands the packager a short synthetic H.264 clip (the S08/S09 browser
fixtures) and the page plays real files. A relay can hold chosen progress messages (gates) so each
visible state of the bar is observed deterministically.

Skips like ``test_browser_player.py`` (Windows, Edge, Playwright, a built ``web/dist``, FFmpeg).
``IATDN_SHOTS_DIR=<folder>`` saves the screenshots.
"""

import dataclasses
import importlib.util
import json
import os
import shutil
import threading
from pathlib import Path

import pytest

from i_am_the_director_now.domain.runtime import SceneRuntime
from i_am_the_director_now.inference.client import GpuWorkerClient, WorkerConfig
from i_am_the_director_now.inference.fake_pipeline import FAKE_ENV, FAKE_OUTPUT_NAME
from i_am_the_director_now.inference.protocol import MEDIA_FORMAT_MP4, RenderRequest
from i_am_the_director_now.server.api import create_app
from i_am_the_director_now.settings import Settings
from i_am_the_director_now.steering.prompts import PromptCatalog

_spec = importlib.util.spec_from_file_location("browser_player", Path(__file__).with_name("test_browser_player.py"))
player = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(player)

pytestmark = player.pytestmark
edge = player.edge  # the module's headless Edge and synthetic clips (fixtures)
clips = player.clips
expect = player.expect
REPO = Path(__file__).resolve().parents[2]
TIMEOUT, UI_MS = player.TIMEOUT, player.UI_MS
TYPED = "A woman lifts a red cup; the camera holds a static frame."
EDITED_APPEARANCE = "Describe only the people in the frame."


class GatedDirector(player.FakeDirector):
    """The browser fake director, optionally held (``gate``) so the "Director" step can be seen."""

    def __init__(self) -> None:
        self.gate: threading.Event | None = None
        self.calls: list[str] = []

    def resolve_direction(self, anchor, instruction, context, prompt_sha):
        self.calls.append(instruction)
        if self.gate is not None:
            assert self.gate.wait(TIMEOUT)
        return super().resolve_direction(anchor, instruction, context, prompt_sha)

    def resolve_opening(self, image, seed_prompt, prompt_sha):
        self.calls.append(seed_prompt)
        return super().resolve_opening(image, seed_prompt, prompt_sha)


class FakeWorkerRenderer:
    """Renders through the real GPU worker process (fake pipeline), then supplies a playable clip.

    ``holds[(mode, phase, step)] = (reached, release)`` pauses the relay of that progress message to
    the app after it was delivered, until the test releases it.
    """

    def __init__(self, root: Path, media_root: Path, clip: Path) -> None:
        self.clip = clip
        self.client = GpuWorkerClient(
            WorkerConfig(allow_roots=(media_root,), cwd=root, ready_timeout_s=60.0, log_file=root / "gpu-worker.log",
                         extra_env=((FAKE_ENV, "1"),)),
            bundle_probe=lambda: player.GPU,
        )  # fmt: skip
        self.holds: dict[tuple, tuple[threading.Event, threading.Event]] = {}
        self.requests: list[RenderRequest] = []
        self.worker_requests: list[dict] = []  # what the worker process itself received (its fake output)

    def render(self, request, *, timeout_s: float, on_progress=None):
        self.requests.append(request)

        def relay(progress) -> None:
            if on_progress is not None:
                on_progress(progress)
            hold = self.holds.get((request.mode, progress.phase, progress.step))
            if hold is not None:
                hold[0].set()
                assert hold[1].wait(TIMEOUT)

        done = self.client.render(request, timeout_s=timeout_s, on_progress=relay)
        note = json.loads(Path(done.media_path).read_text(encoding="utf-8"))
        assert Path(done.media_path).name == FAKE_OUTPUT_NAME and note["fake"] is True
        self.worker_requests.append(note["request"])
        clip = Path(request.output_dir) / f"{request.job_id}.mp4"
        shutil.copyfile(self.clip, clip)
        Path(done.media_path).unlink()
        return dataclasses.replace(done, media_path=os.path.realpath(clip), media_format=MEDIA_FORMAT_MP4)

    def predict_length(self, request, *, timeout_s: float):
        """Post-S13 D6: the fake worker process answers the length request (its fake duration head)."""
        return self.client.predict_length(request, timeout_s=timeout_s)

    def hold(self, mode: str, phase: str, step: int | None = None) -> tuple[threading.Event, threading.Event]:
        gate = (threading.Event(), threading.Event())
        self.holds[(mode, phase, step)] = gate
        return gate


class App(player.App):
    def __init__(self, root: Path, clips_: list[Path]) -> None:
        super().__init__(root, clips_)
        self.root = root
        self.media = player.ClipMedia(root / "work" / "media")
        self.renderer = FakeWorkerRenderer(root / "work", root / "work" / "media", clips_[0])
        self.director = GatedDirector()
        self.settings = Settings(repo_root=root, port=int(self.base.rsplit(":", 1)[1]))

    def _factory(self, settings: Settings) -> SceneRuntime:
        prompts = PromptCatalog.open(settings.config_dir, REPO / "config" / "director.system.default.md")
        self.runtime = SceneRuntime(director=self.director, renderer=self.renderer, media=self.media,
                                    gpu_bundle_id=player.GPU, prompts=prompts)  # fmt: skip
        return self.runtime

    def __exit__(self, *exc) -> None:
        try:
            super().__exit__(*exc)
        finally:
            self.renderer.client.stop()


def _shot(page, name: str) -> None:
    player._shot(page, name)


def _switch_settled(page, test_id: str, on: bool) -> None:
    """Wait until the switch's knob and track transitions have finished, then check what they show.

    A screenshot taken right after the click catches the 0.15 s transition at its start (the knob still left
    on the off-colour track while the label already says "on"); this waits for the switch's own animations to
    end and asserts the settled state: knob moved right on the accent track when on, left on the line track when off.
    """
    switch = page.get_by_test_id(test_id)
    page.wait_for_function("el => el.getAnimations({ subtree: true }).length === 0", arg=switch.element_handle(),
                           timeout=TIMEOUT * 1000)  # fmt: skip
    look = switch.evaluate(
        """el => {
            const css = (sel, prop) => getComputedStyle(el.querySelector(sel)).getPropertyValue(prop);
            const root = getComputedStyle(document.documentElement);
            return {thumb: css('.switch-thumb', 'transform'), track: css('.switch-track', 'background-color'),
                    accent: root.getPropertyValue('--accent').trim(), line: root.getPropertyValue('--line').trim()};
        }"""
    )
    hex_to_rgb = lambda h: "rgb({}, {}, {})".format(*(int(h[i : i + 2], 16) for i in (1, 3, 5)))  # noqa: E731
    if on:
        assert look["thumb"] == "matrix(1, 0, 0, 1, 14, 0)", look
        assert look["track"] == hex_to_rgb(look["accent"]), look
    else:
        assert look["thumb"] in ("none", "matrix(1, 0, 0, 1, 0, 0)"), look
        assert look["track"] == hex_to_rgb(look["line"]), look


def _label(page) -> str:
    return page.get_by_test_id("progress-label").inner_text()


def _wait(event: threading.Event) -> None:
    assert event.wait(TIMEOUT)


def test_progress_bar_director_switch_settings_and_size(edge, clips, tmp_path) -> None:
    with App(tmp_path, clips) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": 1280, "height": 800})
        page.goto(app.base + "/")
        status = page.get_by_test_id("status")
        expect(status).to_contain_text("Add a starting image")

        # W6: without a scene there is no direction bar; the starting-image panel has the director switch, on by default.
        expect(page.get_by_test_id("direction")).to_have_count(0)
        expect(page.get_by_test_id("seed-director-switch")).to_have_attribute("aria-checked", "true")
        _shot(page, "d-ui-01-empty-seed-director-switch")

        # Literal opening at the default size: nothing renders, the image is committed as A0.
        player._upload(page)
        app.published(app.record(lambda r: r.kind == "literal_anchor").revision)
        expect(status).to_contain_text("Ready")

        # The direction bar's director switch sits right beside the submit button, still on.
        switch, submit = page.get_by_test_id("director-switch"), page.get_by_test_id("direct-submit")
        expect(switch).to_have_attribute("aria-checked", "true")
        s, b = switch.bounding_box(), submit.bounding_box()
        assert abs((s["y"] + s["height"] / 2) - (b["y"] + b["height"] / 2)) < 2  # same row
        assert 0 <= b["x"] - (s["x"] + s["width"]) <= 12  # immediately left of it
        expect(page.get_by_test_id("progress")).to_have_count(0)
        expect(page.get_by_test_id("resolution")).to_have_text("768×448 · 24 FPS")
        _shot(page, "d-ui-02-a0-committed")

        # 1. Progress through director, action phases with diffusion steps, finishing and publish: one bar (post-S13
        # P1) whose fill only moves forward, by the phases' declared shares and the diffusion steps.
        app.director.gate = director_gate = threading.Event()
        cond = app.renderer.hold("continuation", "conditioning")
        step5 = app.renderer.hold("continuation", "diffusion", 5)
        encode = app.renderer.hold("continuation", "encode")
        player._direct(page, "she walks to the window")
        expect(page.get_by_test_id("progress-label")).to_have_text("Director · writing the prompt")
        expect(page.get_by_test_id("progress")).to_have_attribute("data-phase", "director")
        bar, fill = page.get_by_test_id("progress-bar"), page.get_by_test_id("progress-fill")
        expect(bar).to_have_attribute("role", "progressbar")
        expect(bar).to_have_attribute("aria-valuenow", "0")
        expect(bar).to_have_attribute("aria-valuetext", "Director · writing the prompt")
        expect(fill).to_have_attribute("style", "width: 0%;")
        expect(bar.locator(".progress-current.indeterminate")).to_have_count(1)  # the director's share, striped
        _shot(page, "d-ui-03-progress-director")
        director_gate.set()
        _wait(cond[0])
        # Post-S13 P2: the chosen length stays on the live events after it.
        expect(page.get_by_test_id("progress-label")).to_have_text("Action · 4 s · conditioning")
        expect(page.get_by_test_id("progress")).to_have_attribute("data-phase", "conditioning")
        # Post-S13 P2 shares: director 25 % + starting 2 % + encoding the prompt 20 % (done once the length is chosen).
        expect(fill).to_have_attribute("style", "width: 47%;")
        expect(bar.locator(".progress-current.indeterminate")).to_have_count(1)
        _shot(page, "d-ui-04-progress-conditioning")
        cond[1].set()
        _wait(step5[0])
        expect(page.get_by_test_id("progress-label")).to_have_text("Action · 4 s · diffusion 5/11")
        expect(fill).to_have_attribute("style", "width: 67.3%;")  # 50 % + diffusion's 38 % x 5/11
        expect(bar).to_have_attribute("aria-valuenow", "67")
        expect(bar.locator(".progress-current")).to_have_count(0)  # a real count: no striped span
        # A second direction waits behind it: the bar shows the queue.
        player._direct(page, "she sits down")
        expect(page.get_by_test_id("progress-queue")).to_have_text("+1 waiting")
        _shot(page, "d-ui-05-progress-diffusion-5-of-11-queue")
        step5[1].set()
        _wait(encode[0])
        expect(page.get_by_test_id("progress-label")).to_have_text("Action · 4 s · encoding")
        expect(fill).to_have_attribute("style", "width: 95%;")  # past diffusion and decoding: the bar kept moving
        expect(bar).to_have_attribute("aria-valuenow", "95")
        _shot(page, "d-ui-06-progress-encoding")
        app.renderer.holds.clear()
        encode[1].set()
        app.published(2)
        app.published(3)
        expect(page.get_by_test_id("progress")).to_have_count(0)
        expect(status).to_contain_text("Ready")

        # 2. Director off: the typed text goes to the worker exactly as typed; remembered after a reload.
        switch.click()
        expect(switch).to_have_attribute("aria-checked", "false")
        calls = len(app.director.calls)
        player._direct(page, TYPED)
        record = app.record(lambda r: r.instruction == TYPED)
        app.published(record.revision)
        assert len(app.director.calls) == calls  # no director call
        sent = [r for r in app.renderer.worker_requests if r["mode"] == "continuation"][-1]
        assert sent["prompt"] == TYPED  # what the worker process received
        page.reload()
        expect(page.get_by_test_id("director-switch")).to_have_attribute("aria-checked", "false")
        page.locator("[data-testid=history] summary").first.click()  # W4: an opening also has its "Model ids"
        item = page.locator(f".history-item[data-revision='{record.revision}']")
        expect(item.get_by_test_id("history-direct")).to_have_text("direct")
        expect(item).to_contain_text("Director off: sent to LTX exactly as typed.")
        _shot(page, "d-ui-07-director-off-history")
        page.get_by_test_id("director-switch").click()  # back on for the next submission
        expect(page.get_by_test_id("director-switch")).to_have_attribute("aria-checked", "true")
        player._direct(page, "he waves")
        waved = app.record(lambda r: r.instruction == "he waves")
        app.published(waved.revision)
        waved = app.runtime.wait_for_revision(waved.revision, TIMEOUT)
        assert app.director.calls[-1] == "he waves" and str(waved.direction_mode) == "image_grounded_enhancement"

        # 3. Settings: no idle prompt any more; edit a prompt, save, persists on reopen; restore.
        page.get_by_test_id("settings-open").click()
        dialog = page.get_by_test_id("settings")
        expect(dialog).to_be_visible()
        page.get_by_test_id("settings-tab-prompts").click()  # 2026-11-24: the sections sit on tabs
        expect(page.get_by_test_id("prompt-idle-text")).to_have_count(0)
        box = page.get_by_test_id("prompt-appearance_request-text")
        original = box.input_value()
        expect(page.get_by_test_id("prompt-appearance_request-state")).to_have_text("original")
        box.fill(EDITED_APPEARANCE)
        page.get_by_test_id("prompt-appearance_request-save").click()
        expect(page.get_by_test_id("prompt-appearance_request-state")).to_have_text("edited")
        assert (app.settings.config_dir / "appearance.request.md").read_text(encoding="utf-8") == EDITED_APPEARANCE + "\n"
        _shot(page, "d-ui-08-settings-prompt-edited")
        page.get_by_test_id("settings-close").click()
        page.get_by_test_id("settings-open").click()  # reopened on the remembered tab: the edit persisted
        expect(page.get_by_test_id("settings-tab-prompts")).to_have_attribute("aria-selected", "true")
        expect(page.get_by_test_id("prompt-appearance_request-text")).to_have_value(EDITED_APPEARANCE)
        page.get_by_test_id("prompt-appearance_request-restore").click()
        expect(page.get_by_test_id("prompt-appearance_request-state")).to_have_text("original")
        expect(page.get_by_test_id("prompt-appearance_request-text")).to_have_value(original)
        assert not (app.settings.config_dir / "appearance.request.md").exists()
        _shot(page, "d-ui-09-settings-restored")

        # 4. Size: 1024x576 for the NEXT scene; this scene keeps 768x448 (the default).
        page.get_by_test_id("settings-tab-general").click()
        page.get_by_test_id("size-1024x576").check()
        expect(page.get_by_test_id("size-1024x576")).to_be_checked()
        expect(page.get_by_test_id("scene-size")).to_have_text("768×448")
        expect(page.get_by_test_id("settings-size")).to_contain_text("default")
        _shot(page, "d-ui-10-settings-size-1024")
        page.get_by_test_id("settings-close").click()
        player._direct(page, "she smiles")
        smiled = app.record(lambda r: r.instruction == "she smiles")
        app.published(smiled.revision)
        last = app.renderer.requests[-1]
        assert (last.mode, last.width, last.height) == ("continuation", 768, 448)
        expect(page.get_by_test_id("resolution")).to_have_text("768×448 · 24 FPS")
        # A new scene (a seeded opening, director off) renders at 1024x576. W6: with a scene, the direction bar's
        # switch is the one on screen (the starting-image panel shows its own only without a scene).
        page.get_by_role("button", name="New scene").click()
        expect(page.get_by_test_id("seed-director-switch")).to_have_count(0)
        seed_switch = page.get_by_test_id("director-switch")
        seed_switch.click()
        expect(seed_switch).to_have_attribute("aria-checked", "false")
        player._upload(page, "He smiles and slowly turns his head toward the window.")
        opening = app.record(lambda r: r.kind == "seeded_opening")
        app.published(opening.revision)
        sent = [r for r in app.renderer.worker_requests if r["mode"] == "seeded_opening"][-1]
        # Post-S13 D6: the fake worker's duration head (1.5 s + 0.3 s per word: 4.5 s -> 112 frames) chose the length.
        assert (sent["width"], sent["height"], sent["frames"]) == (1024, 576, 112 + 1)
        assert sent["prompt"] == "He smiles and slowly turns his head toward the window."  # director off: as typed
        expect(page.get_by_test_id("resolution")).to_have_text("1024×576 · 24 FPS")
        _shot(page, "d-ui-11-new-scene-1024")

        # The Settings window keeps the layout at a small window (no horizontal overflow, scrollable).
        for width, height in ((800, 600), (640, 480)):
            page.set_viewport_size({"width": width, "height": height})
            page.get_by_test_id("settings-open").click()
            expect(page.get_by_test_id("settings-size")).to_be_visible()  # loaded
            box = page.get_by_test_id("settings").bounding_box()
            assert box["x"] >= 0 and box["x"] + box["width"] <= width and box["y"] >= 0
            assert box["y"] + box["height"] <= height
            assert page.evaluate("document.documentElement.scrollWidth") <= width
            _shot(page, f"d-ui-12-settings-{width}x{height}")
            page.keyboard.press("Escape")
            expect(page.get_by_test_id("settings")).to_have_count(0)
        page.close()


def test_hold_opening_look_switch_and_direct_mode_hint(edge, clips, tmp_path) -> None:
    """Post-S13 T1: the Settings switch (saved on the server, applied to the next render's request) and the hint
    under the direction bar while the director is off and the hold is on."""
    from i_am_the_director_now.domain import tone_hold as tones

    with App(tmp_path, clips) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": 1280, "height": 800})
        page.goto(app.base + "/")
        player._upload(page)
        app.published(app.record(lambda r: r.kind == "literal_anchor").revision)
        page.get_by_test_id("settings-open").click()
        page.get_by_test_id("settings-tab-identity").click()
        section, switch = page.get_by_test_id("settings-tone-hold"), page.get_by_test_id("tone-hold-switch")
        expect(section).to_contain_text("Hold opening look")
        expect(switch).to_have_attribute("aria-checked", "true" if tones.DEFAULT else "false")
        if tones.DEFAULT:  # start from off, so the switch is seen turning on
            switch.click()
            expect(switch).to_have_attribute("aria-checked", "false")
        expect(page.get_by_test_id("tone-hold-note")).to_have_text(tones.NOTE_OFF)
        switch.click()
        expect(switch).to_have_attribute("aria-checked", "true")
        expect(page.get_by_test_id("tone-hold-note")).to_have_text(tones.NOTE_ON)
        expect(page.get_by_test_id("tone-hold-caveat")).to_have_text(tones.CAVEAT)  # the measured limitation
        assert app.runtime.tone_hold_view()["enabled"] is True
        assert app.runtime.store.load_preferences()[tones.PREFERENCE_KEY] is True
        # Identity hold stays where it was, next to it.
        expect(page.get_by_test_id("settings-identity-hold")).to_be_visible()
        _switch_settled(page, "tone-hold-switch", on=True)  # post-S13 R1: the knob and track show "on" once settled
        _shot(page, "t1-01-settings-hold-opening-look-on")
        page.get_by_test_id("settings-close").click()

        # Director on: no hint; the next render carries the anchor look (the upload's statistics).
        expect(page.get_by_test_id("tone-hold-hint")).to_have_count(0)
        player._direct(page, "she smiles")
        smiled = app.record(lambda r: r.instruction == "she smiles")
        app.published(smiled.revision)
        sent = [r for r in app.renderer.worker_requests if r["mode"] == "continuation"][-1]
        assert set(sent["tone_hold"]["anchor"]) == {"L", "a", "b", "sL", "sa", "sb", "L05", "L50", "L95"}
        done = app.runtime.wait_for_revision(smiled.revision, TIMEOUT)
        assert done.recipe["tone_hold"]["action"] == "hold" and done.recipe["tone_hold"]["applied"]["fake"] is True

        # Director off: the hint says a typed lighting change is held back.
        page.get_by_test_id("director-switch").click()
        expect(page.get_by_test_id("tone-hold-hint")).to_have_text(tones.DIRECT_NOTE)
        _shot(page, "t1-03-direct-mode-tone-hint")
        # Switched off in Settings: the hint goes (the page refreshes its state).
        page.get_by_test_id("settings-open").click()
        page.get_by_test_id("tone-hold-switch").click()
        expect(page.get_by_test_id("tone-hold-switch")).to_have_attribute("aria-checked", "false")
        page.get_by_test_id("settings-close").click()
        expect(page.get_by_test_id("tone-hold-hint")).to_have_count(0)
        page.get_by_test_id("director-switch").click()
        page.close()


class HoldApp(App):
    """Post-S13 I7: both identity-hold mechanisms loaded (header-checked infos), each with its own bundle."""

    def _factory(self, settings: Settings) -> SceneRuntime:
        from tests.unit.test_identity_hold import INFO
        from tests.unit.test_ingredients import HOLD_MSR, HOLD_SHEET, SHEET

        prompts = PromptCatalog.open(settings.config_dir, REPO / "config" / "director.system.default.md")
        self.runtime = SceneRuntime(director=self.director, renderer=self.renderer, media=self.media,
                                    gpu_bundle_id=player.GPU, prompts=prompts, reference_adapter=INFO,
                                    reference_sheet=SHEET,
                                    hold_bundles={False: player.GPU, "msr": HOLD_MSR, "ingredients": HOLD_SHEET})  # fmt: skip
        return self.runtime


def test_identity_hold_mechanism_choice(edge, clips, tmp_path) -> None:
    """Post-S13 I7: with both mechanisms loaded, Settings offers the choice; Ingredients is marked experimental and
    shows its measured caveat; MSR stays the default; identity hold stays off until switched."""
    from i_am_the_director_now.inference import recipe

    with HoldApp(tmp_path, clips) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": 1280, "height": 900})
        page.goto(app.base + "/")
        page.get_by_test_id("settings-open").click()
        page.get_by_test_id("settings-tab-identity").click()
        section, switch = page.get_by_test_id("settings-identity-hold"), page.get_by_test_id("identity-hold-switch")
        expect(section).to_contain_text("Identity hold")
        expect(page.get_by_test_id("identity-hold-mechanisms")).to_be_visible()
        msr, ingredients = (page.get_by_test_id(f"identity-hold-mechanism-{m}") for m in ("msr", "ingredients"))
        expect(msr).to_be_checked()
        expect(ingredients).not_to_be_checked()
        expect(section).to_contain_text("Reference sheet (IC-LoRA Ingredients) - experimental")
        expect(switch).to_have_attribute("aria-checked", "false")
        _switch_settled(page, "identity-hold-switch", on=False)
        _shot(page, "i7-01-identity-hold-off-msr-default")

        ingredients.click()  # a controlled radio: checked once the server answered
        expect(ingredients).to_be_checked()
        expect(page.get_by_test_id("identity-hold-caveat")).to_have_text(recipe.INGREDIENTS_CAVEAT)
        expect(switch).to_have_attribute("aria-checked", "false")  # choosing a mechanism never switches it on
        assert app.runtime.identity_hold_view()["mechanism"] == "ingredients"
        assert app.runtime.store.load_preferences()["identity_hold_mechanism"] == "ingredients"
        _shot(page, "i7-02-ingredients-chosen-off")

        switch.click()
        expect(switch).to_have_attribute("aria-checked", "true")
        expect(page.get_by_test_id("identity-hold-note")).to_contain_text("a reference sheet of the scene's reference images")
        _switch_settled(page, "identity-hold-switch", on=True)
        _shot(page, "i7-03-ingredients-on")
        view = app.runtime.identity_hold_view()
        assert view["active"] is True and view["mechanism"] == "ingredients" and view["bundles"]["on"] == "ltx25-distilled@5ee7c0ffee00"

        msr.click()
        expect(msr).to_be_checked()
        expect(page.get_by_test_id("identity-hold-note")).to_contain_text("through the reference adapter")
        switch.click()
        expect(switch).to_have_attribute("aria-checked", "false")
        _switch_settled(page, "identity-hold-switch", on=False)
        _shot(page, "i7-04-msr-chosen-off")
        assert app.runtime.identity_hold_view()["enabled"] is False
        page.close()
