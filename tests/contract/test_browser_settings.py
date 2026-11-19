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

from i_am_the_director_now.domain.runtime import SceneRuntime, StagedIdle
from i_am_the_director_now.inference import recipe
from i_am_the_director_now.inference.client import GpuWorkerClient, WorkerConfig
from i_am_the_director_now.inference.fake_pipeline import FAKE_ENV, FAKE_OUTPUT_NAME
from i_am_the_director_now.inference.protocol import MEDIA_FORMAT_MP4, RenderRequest
from i_am_the_director_now.media.bundle import stage_file_record, write_part_manifest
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
EDITED_IDLE = "The people breathe calmly and blink. The camera holds a static frame."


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

    def __init__(self, root: Path, media_root: Path, action_clip: Path, idle_clip: Path) -> None:
        self.action_clip, self.idle_clip = action_clip, idle_clip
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
        shutil.copyfile(self.idle_clip if request.mode == "idle" else self.action_clip, clip)
        Path(done.media_path).unlink()
        return dataclasses.replace(done, media_path=os.path.realpath(clip), media_format=MEDIA_FORMAT_MP4)

    def hold(self, mode: str, phase: str, step: int | None = None) -> tuple[threading.Event, threading.Event]:
        gate = (threading.Event(), threading.Event())
        self.holds[(mode, phase, step)] = gate
        return gate


class WorkerIdleMedia(player.ClipMedia):
    """The browser fake media, except that every idle is rendered by the GPU worker first (its
    progress and its idle prompt), as the product's idle builder does."""

    def _render_idle(self, staging: Path, anchor: Path, renderer) -> None:
        out = Path(renderer.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        request = RenderRequest.idle(
            anchor_path=os.path.realpath(anchor), job_id=f"{staging.name}-idle", revision=renderer.revision,
            model_bundle_id=renderer.model_bundle_id, prompt=renderer.prompt, seed=1, output_dir=os.path.realpath(out),
            width=renderer.width, height=renderer.height,
        )  # fmt: skip
        done = renderer.render(request)
        Path(done.media_path).unlink()
        shutil.rmtree(out, ignore_errors=True)

    def build_initial_idle(self, anchor, staging_dir, renderer):
        staging_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(anchor, staging_dir / "anchor.png")
        self._render_idle(staging_dir, staging_dir / "anchor.png", renderer)
        record = stage_file_record(staging_dir / "anchor.png", "canonical_anchor")
        return self._idle(staging_dir, record.sha256, [record])

    def build_idle(self, staging_dir, anchor, renderer):
        self._render_idle(staging_dir, Path(anchor), renderer)
        return self._idle(staging_dir, player._sha(anchor), [])

    def _idle(self, staging: Path, anchor_sha: str, extra: list) -> StagedIdle:
        idle = staging / "idle.mp4"
        shutil.copyfile(self.idle, idle)
        files = [stage_file_record(idle, "idle_video"), *extra]
        ref = {"file": "anchor.png", "sha256": anchor_sha}
        write_part_manifest(staging, "idle", files=files, anchor=ref, body={"job_id": staging.name})
        return StagedIdle(anchor_sha, "ltx")


class App(player.App):
    def __init__(self, root: Path, clips_: dict[str, Path]) -> None:
        super().__init__(root, clips_)
        self.root = root
        self.media = WorkerIdleMedia(root / "work" / "media", clips_["idle"])
        self.renderer = FakeWorkerRenderer(root / "work", root / "work" / "media", clips_["action"], clips_["idle"])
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

        # The director switch sits right beside the submit button, on by default.
        switch, submit = page.get_by_test_id("director-switch"), page.get_by_test_id("direct-submit")
        expect(switch).to_have_attribute("aria-checked", "true")
        s, b = switch.bounding_box(), submit.bounding_box()
        assert abs((s["y"] + s["height"] / 2) - (b["y"] + b["height"] / 2)) < 2  # same row
        assert 0 <= b["x"] - (s["x"] + s["width"]) <= 12  # immediately left of it
        _shot(page, "d-ui-01-empty-switch-beside-submit")

        # Literal opening at the default size: the A0 idle renders through the worker (idle progress).
        idle_hold = app.renderer.hold("idle", "diffusion", 11)
        player._upload(page)
        _wait(idle_hold[0])
        expect(page.get_by_test_id("progress")).to_have_attribute("data-step", "idle")
        expect(page.get_by_test_id("progress-label")).to_have_text("Idle · diffusion 11/11")
        _shot(page, "d-ui-02-a0-idle-progress")
        idle_hold[1].set()
        app.published(1)
        expect(status).to_contain_text("Ready")
        expect(page.get_by_test_id("progress")).to_have_count(0)
        expect(page.get_by_test_id("resolution")).to_have_text("576×320 · 24 FPS")
        app.renderer.holds.clear()

        # 1. Progress through director, action phases with diffusion steps, idle and publish.
        app.director.gate = director_gate = threading.Event()
        cond = app.renderer.hold("continuation", "conditioning")
        step5 = app.renderer.hold("continuation", "diffusion", 5)
        idle_cond = app.renderer.hold("idle", "conditioning")
        player._direct(page, "she walks to the window")
        expect(page.get_by_test_id("progress-label")).to_have_text("Director · writing the prompt")
        expect(page.locator("[data-testid=progress] [data-key=director]")).to_have_attribute("data-state", "active")
        _shot(page, "d-ui-03-progress-director")
        director_gate.set()
        _wait(cond[0])
        expect(page.get_by_test_id("progress-label")).to_have_text("Action · conditioning")
        assert "indeterminate" in page.locator("[data-testid=progress] [data-key=action]").get_attribute("class")
        _shot(page, "d-ui-04-progress-conditioning")
        cond[1].set()
        _wait(step5[0])
        expect(page.get_by_test_id("progress-label")).to_have_text("Action · diffusion 5/11")
        fill = page.locator("[data-testid=progress] [data-key=action] .progress-fill")
        expect(fill).to_have_attribute("style", "width: 45%;")
        # A second direction waits behind it: the bar shows the queue.
        player._direct(page, "she sits down")
        expect(page.get_by_test_id("progress-queue")).to_have_text("+1 waiting")
        _shot(page, "d-ui-05-progress-diffusion-5-of-11-queue")
        step5[1].set()
        _wait(idle_cond[0])
        expect(page.get_by_test_id("progress-label")).to_have_text("Idle · conditioning")
        states = page.locator("[data-testid=progress] .progress-seg").evaluate_all("els => els.map(e => e.dataset.state)")
        assert states == ["done", "done", "done", "active", "pending"]
        _shot(page, "d-ui-06-progress-idle")
        app.renderer.holds.clear()
        idle_cond[1].set()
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
        page.locator("[data-testid=history] summary").click()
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

        # 3. Settings: edit the idle prompt, save, it reaches the next idle; restore; persists on reopen.
        page.get_by_test_id("settings-open").click()
        dialog = page.get_by_test_id("settings")
        expect(dialog).to_be_visible()
        idle_box = page.get_by_test_id("prompt-idle-text")
        expect(idle_box).to_have_value(recipe.IDLE_PROMPT)
        expect(page.get_by_test_id("prompt-idle-state")).to_have_text("original")
        idle_box.fill(EDITED_IDLE)
        page.get_by_test_id("prompt-idle-save").click()
        expect(page.get_by_test_id("prompt-idle-state")).to_have_text("edited")
        assert (app.settings.config_dir / "idle.prompt.md").read_text(encoding="utf-8") == EDITED_IDLE + "\n"
        _shot(page, "d-ui-08-settings-idle-edited")
        page.get_by_test_id("settings-close").click()
        page.get_by_test_id("settings-open").click()  # reopened: the edit persisted
        expect(page.get_by_test_id("prompt-idle-text")).to_have_value(EDITED_IDLE)
        page.get_by_test_id("settings-close").click()
        player._direct(page, "she nods")
        nodded = app.record(lambda r: r.instruction == "she nods")
        app.published(nodded.revision)
        assert [r for r in app.renderer.worker_requests if r["mode"] == "idle"][-1]["prompt"] == EDITED_IDLE
        page.get_by_test_id("settings-open").click()
        page.get_by_test_id("prompt-idle-restore").click()
        expect(page.get_by_test_id("prompt-idle-state")).to_have_text("original")
        expect(page.get_by_test_id("prompt-idle-text")).to_have_value(recipe.IDLE_PROMPT)
        assert not (app.settings.config_dir / "idle.prompt.md").exists()
        _shot(page, "d-ui-09-settings-restored")

        # 4. Size: 768x448 for the NEXT scene; this scene keeps 576x320.
        page.get_by_test_id("size-768x448").check()
        expect(page.get_by_test_id("size-768x448")).to_be_checked()
        expect(page.get_by_test_id("scene-size")).to_have_text("576×320")
        expect(page.get_by_test_id("settings-size")).to_contain_text("action ~21 s")
        _shot(page, "d-ui-10-settings-size-768")
        page.get_by_test_id("settings-close").click()
        player._direct(page, "she smiles")
        smiled = app.record(lambda r: r.instruction == "she smiles")
        app.published(smiled.revision)
        last = app.renderer.requests[-2]  # the action (the idle follows it)
        assert (last.mode, last.width, last.height) == ("continuation", 576, 320)
        expect(page.get_by_test_id("resolution")).to_have_text("576×320 · 24 FPS")
        # A new scene (a seeded opening, director off from the seed panel) renders at 768x448.
        page.get_by_role("button", name="Add image").last.click()
        seed_switch = page.get_by_test_id("seed-director-switch")
        seed_switch.click()
        expect(seed_switch).to_have_attribute("aria-checked", "false")
        player._upload(page, "He smiles and slowly turns his head toward the window.")
        opening = app.record(lambda r: r.kind == "seeded_opening")
        app.published(opening.revision)
        sent = [r for r in app.renderer.worker_requests if r["mode"] == "seeded_opening"][-1]
        assert (sent["width"], sent["height"], sent["frames"]) == (768, 448, 241)
        assert sent["prompt"] == "He smiles and slowly turns his head toward the window."  # director off: as typed
        idle = [r for r in app.renderer.worker_requests if r["mode"] == "idle"][-1]
        assert (idle["width"], idle["height"]) == (768, 448)
        expect(page.get_by_test_id("resolution")).to_have_text("768×448 · 24 FPS")
        _shot(page, "d-ui-11-new-scene-768")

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
