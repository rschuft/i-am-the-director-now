"""Browser contract for the end-frame hold switches (post-S13 H1), in headless Microsoft Edge.

The app is the real one (real :class:`SceneRuntime`, coordinator, API and built ``web/dist``); every render goes
through the REAL GPU worker process in its test-only fake mode (``test_browser_settings.FakeWorkerRenderer``), so a
held direction's request with its end-still guide is validated by the worker process itself. The director writes a
fixed end state and the end-still maker is a fake that writes a real picture (no image model, no GPU).

Checked: the new scene's switch in the starting-image panel (off by default; the UI calls the hold "Preserve
styling", with its one-line tooltip on every switch, Owner decision 2026-11-23); the scene's switch and the
direction's toggle beside the director switch (the toggle defaults to the scene's switch and returns to it after each
direction); a held direction's worker request ends with the guide at its last frame, an unheld one's does not; the
history says "styling preserved" with the end state; the scene switch is persisted through the API (a page reload shows it).

Skips like ``test_browser_player.py``. ``IATDN_SHOTS_DIR=<folder>`` saves the screenshots.
"""

import dataclasses
import importlib.util
from pathlib import Path

from PIL import Image

import i_am_the_director_now.domain.end_hold as end_hold

from i_am_the_director_now.domain.runtime import SceneRuntime
from i_am_the_director_now.imagegen import still as stills
from i_am_the_director_now.inference import recipe
from i_am_the_director_now.steering.director import EndStateResult
from i_am_the_director_now.steering.prompts import PromptCatalog

_spec = importlib.util.spec_from_file_location("browser_settings", Path(__file__).with_name("test_browser_settings.py"))
settings_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(settings_mod)
player = settings_mod.player

pytestmark = player.pytestmark
edge = player.edge
clips = player.clips
expect = player.expect
REPO = Path(__file__).resolve().parents[2]
TIMEOUT = player.TIMEOUT
END_STATE = "she rests her hands on the table and smiles at the camera"


class HoldDirector(settings_mod.GatedDirector):
    def _result(self, mode, text, image, anchor, epoch, ctx_rev, sha):  # noqa: ANN001, ANN202
        return dataclasses.replace(super()._result(mode, text, image, anchor, epoch, ctx_rev, sha), prompt=f"She {text}.")

    def end_state(self, image, action, family=None):  # noqa: ANN001, ANN201
        return EndStateResult(END_STATE, None, 2.0, self.bundle_id, "f" * 64)


class FakeStills:
    """The end-still maker's port: a real picture, no image model."""

    def __init__(self) -> None:
        self.jobs: list = []
        self.released: list[str] = []

    def model(self):  # noqa: ANN201
        return object(), "FLUX.2 [klein] (test) makes the end pictures."

    def make(self, job, *, keep_resident):  # noqa: ANN001, ANN201
        self.jobs.append(job)
        job.work_dir.mkdir(parents=True, exist_ok=True)
        out = job.work_dir / "edit.png"
        Image.new("RGB", stills.edit_size(job.width, job.height), (90, 70, 50)).save(out)
        return stills.StillOutcome(out, stills.RESIDENT if keep_resident else stills.UNLOAD, 1.7, 0.0, 1.8,
                                   {"id": "klein-test"}, {})  # fmt: skip

    def release(self, reason: str) -> None:
        self.released.append(reason)

    def view(self) -> dict:
        return {"available": True, "note": "FLUX.2 [klein] (test) makes the end pictures.", "model": None,
                "resident": False, "last": None}  # fmt: skip


class App(settings_mod.App):
    def __init__(self, root: Path, clips_: list[Path]) -> None:
        super().__init__(root, clips_)
        self.director = HoldDirector()
        self.stills = FakeStills()

    def _factory(self, settings) -> SceneRuntime:  # noqa: ANN001
        prompts = PromptCatalog.open(settings.config_dir, REPO / "config" / "director.system.default.md")
        self.runtime = SceneRuntime(director=self.director, renderer=self.renderer, media=self.media,
                                    gpu_bundle_id=player.GPU, prompts=prompts, stills=self.stills)  # fmt: skip
        return self.runtime


def _checked(page, test_id: str, on: bool) -> None:
    expect(page.get_by_test_id(test_id)).to_have_attribute("aria-checked", "true" if on else "false")


def test_hold_switches_reach_the_worker_and_the_history(edge, clips, tmp_path) -> None:
    with App(tmp_path, clips) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": 1280, "height": 800})
        page.goto(app.base + "/")
        expect(page.get_by_test_id("status")).to_contain_text("Add a starting image")
        _checked(page, "seed-hold", False)  # off by default
        expect(page.get_by_test_id("seed-hold")).to_have_text("Preserve styling off")
        assert end_hold.TOOLTIP in page.get_by_test_id("seed-hold").get_attribute("title")
        page.get_by_test_id("seed-hold").click()
        _checked(page, "seed-hold", True)
        settings_mod._switch_settled(page, "seed-hold", True)
        player._shot(page, "h1-01-seed-panel-hold-on")
        player._upload(page)  # image only: A0 is the upload, nothing renders
        app.published(app.record(lambda r: r.kind == "literal_anchor").revision)
        expect(page.get_by_test_id("status")).to_contain_text("Ready")

        # The scene's switch is on, and the direction toggle beside the director switch follows it.
        _checked(page, "scene-hold", True)
        _checked(page, "direction-hold", True)
        expect(page.get_by_test_id("scene-hold-row")).to_contain_text("experimental")
        expect(page.get_by_test_id("direction-hold")).to_have_text("Preserve styling on")  # W32: in its own row
        expect(page.get_by_test_id("scene-hold")).to_have_text("Whole scene: preserve styling on")
        for test_id in ("direction-hold", "scene-hold", "seed-hold"):
            if page.get_by_test_id(test_id).count():
                assert end_hold.TOOLTIP in page.get_by_test_id(test_id).get_attribute("title")
        toggle, submit = page.get_by_test_id("direction-hold"), page.get_by_test_id("direct-submit")
        t, b = toggle.bounding_box(), submit.bounding_box()
        assert abs((t["y"] + t["height"] / 2) - (b["y"] + b["height"] / 2)) < 2  # on the direction row
        player._shot(page, "h1-02-scene-and-direction-hold-on")

        # A held direction: the worker process received the end still as the last item, at the last frame.
        player._direct(page, "smiles at the camera")
        held = app.record(lambda r: r.instruction == "smiles at the camera")
        app.published(held.revision)
        sent = [r for r in app.renderer.worker_requests if r["mode"] == "continuation"][-1]
        last = sent["conditioning"][-1]
        assert (last["binding"], last["frame_idx"], last["strength"]) == ("guide", sent["frames"] - 1, 1.0)
        # Post-S13 D6: the fake worker's duration head chose the length; the guide sits on that render's last frame.
        length = app.runtime.wait_for_revision(held.revision, player.TIMEOUT).recipe["length"]
        assert length["source"] == "duration-head" and last["path"].endswith("end-still.png")
        assert sent["frames"] == recipe.render_frames(prefix=False, output_frames=length["frames"])
        item = page.locator(f".history-item[data-revision='{held.revision}']")
        page.get_by_test_id("history").locator("summary").first.click()
        expect(item.get_by_test_id("history-hold")).to_have_text("styling preserved")
        expect(item.get_by_test_id("history-hold-note")).to_contain_text("Styling preserved toward:")
        expect(item.get_by_test_id("history-hold-note")).to_contain_text(END_STATE)
        player._shot(page, "h1-03-held-direction-in-history")

        # This direction unheld: no guide; the toggle returns to the scene's switch afterwards.
        toggle.click()
        _checked(page, "direction-hold", False)
        player._direct(page, "stands up")
        unheld = app.record(lambda r: r.instruction == "stands up")
        app.published(unheld.revision)
        sent = [r for r in app.renderer.worker_requests if r["mode"] == "continuation"][-1]
        assert all(c["frame_idx"] != sent["frames"] - 1 for c in sent["conditioning"])
        assert app.runtime.store_record(unheld.revision).hold_requested is False
        _checked(page, "direction-hold", True)

        # The scene switch goes off (persisted with the scene): the toggle follows, a reload shows it off.
        page.get_by_test_id("scene-hold").click()
        _checked(page, "scene-hold", False)
        _checked(page, "direction-hold", False)
        assert app.runtime.hold_view()["enabled"] is False
        assert app.runtime.store.session(app.runtime.snapshot().epoch).hold is False
        assert app.stills.released[-1] == "holds were switched off"
        page.reload()
        expect(page.get_by_test_id("status")).to_contain_text("Ready")
        _checked(page, "scene-hold", False)
        _checked(page, "direction-hold", False)
        settings_mod._switch_settled(page, "scene-hold", False)
        player._shot(page, "h1-04-scene-hold-off-after-reload")
        assert app.runtime.faults == []
