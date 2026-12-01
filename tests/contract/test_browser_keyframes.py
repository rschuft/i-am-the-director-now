"""Browser contract for keyframe directions (post-S13 W41), in headless Microsoft Edge.

The app is the real one (real :class:`SceneRuntime`, coordinator, API and built ``web/dist``); every render goes
through the REAL GPU worker process in its test-only fake mode (``test_browser_settings.FakeWorkerRenderer``), so the
request with its end keyframe's guide is validated by the worker process itself. The image editor is a fake that
writes a real picture (no image model, no GPU); frames are taken from the real clips with the real FFmpeg.

Checked: an opening with a keyframe (the starting picture, the opening action and an uploaded end keyframe, sent with
one Start scene: the worker's request ends with the keyframe's guide at its last frame, the director saw the keyframe,
the history shows its thumbnail); a continuation with a keyframe made by an image-model edit (Redo takes a new seed,
Use sets it; one Direct sends both), Change to a frame picked from a segment and from a video-model preview (never
published), Remove (the next direction renders as before, without a guide). Preserve styling's switches are gone.

Skips like ``test_browser_player.py``. ``IATDN_SHOTS_DIR=<folder>`` saves the screenshots.
"""

import importlib.util
import urllib.request
from pathlib import Path

from PIL import Image

from i_am_the_director_now.application.runtime import SceneRuntime
from i_am_the_director_now.application.runtime_ports import StillsCannot
from i_am_the_director_now.imagegen import still as stills
from i_am_the_director_now.media import anchors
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
KEYFRAME_PICTURE = REPO / "tests" / "fixtures" / "images" / "person_beside_table.jpg"


class KeyframeDirector(settings_mod.GatedDirector):
    """The browser fake director, recording the end keyframe each request saw (W41's keyword)."""

    def __init__(self) -> None:
        super().__init__()
        self.keyframes: list[tuple[str, Path | None]] = []

    def resolve_opening(self, image, seed_prompt, prompt_sha, keyframe=None):  # noqa: ANN001, ANN201
        self.keyframes.append((seed_prompt, keyframe))
        return super().resolve_opening(image, seed_prompt, prompt_sha)

    def resolve_direction(self, anchor, instruction, context, prompt_sha, keyframe=None):  # noqa: ANN001, ANN201
        self.keyframes.append((instruction, keyframe))
        return super().resolve_direction(anchor, instruction, context, prompt_sha)


class FakeEditor(StillsCannot):
    """The image editor's port (``imagegen/still.py`` KleinStills): a real picture per edit, no image model (W51: what it
    cannot do, such as the card's size, from :class:`StillsCannot`)."""

    def __init__(self) -> None:
        self.jobs: list = []
        self.released: list[str] = []

    def model(self):  # noqa: ANN201
        return object(), "FLUX.2 [klein] (test) makes the keyframe edits."

    def make(self, job, *, keep_resident, exclusive=False):  # noqa: ANN001, ANN201
        self.jobs.append(job)
        job.work_dir.mkdir(parents=True, exist_ok=True)
        out = job.work_dir / "edit.png"
        shade = 40 + 30 * len(self.jobs)
        Image.new("RGB", stills.edit_size(job.width, job.height), (shade, 90, 60)).save(out)
        return stills.StillOutcome(out, stills.RESIDENT if keep_resident else stills.UNLOAD, 1.7, 0.0, 1.8,
                                   {"id": "klein-test"}, {})  # fmt: skip

    def release(self, reason: str) -> None:
        self.released.append(reason)

    def resident(self) -> bool:
        return False

    def view(self) -> dict:
        return {"available": True, "note": "test", "model": None, "resident": False, "last": None}


class FrameMedia(player.ClipMedia):
    """The browser rig's media with the real frame extraction (FFmpeg) a picked keyframe uses."""

    def extract_frame(self, video, index, dest):  # noqa: ANN001, ANN201
        return anchors.extract_last_frame(self.tools, Path(video), Path(dest), index=index).path


class App(settings_mod.App):
    def __init__(self, root: Path, clips_: list[Path]) -> None:
        super().__init__(root, clips_)
        self.media = FrameMedia(root / "work" / "media")
        self.director = KeyframeDirector()
        self.stills = FakeEditor()

    def _factory(self, settings) -> SceneRuntime:  # noqa: ANN001
        prompts = PromptCatalog.open(settings.config_dir, REPO / "config" / "director.system.default.md")
        self.runtime = SceneRuntime(director=self.director, renderer=self.renderer, media=self.media,
                                    gpu_bundle_id=player.GPU, prompts=prompts, stills=self.stills)  # fmt: skip
        return self.runtime


def _last_request(app, mode: str) -> dict:
    return [r for r in app.renderer.worker_requests if r["mode"] == mode][-1]


def _guide(sent: dict) -> dict | None:
    last = sent["conditioning"][-1]
    return last if last["binding"] == "guide" and last["frame_idx"] == sent["frames"] - 1 else None


def _status(url: str) -> int:
    with urllib.request.urlopen(url) as response:  # noqa: S310 - the loopback app
        return response.status


def _open_source(page, slot: str, source: str) -> None:
    trigger = page.get_by_test_id(f"{slot}-add")
    (trigger if trigger.count() else page.get_by_test_id(f"{slot}-change")).click()
    page.get_by_test_id(f"{slot}-source-{source}").click()
    expect(page.get_by_test_id(f"{slot}-panel")).to_have_attribute("data-source", source)


def test_an_opening_with_an_uploaded_keyframe_ends_on_it(edge, clips, tmp_path) -> None:
    with App(tmp_path, clips) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": 1280, "height": 800})
        page.goto(app.base + "/")
        expect(page.get_by_test_id("status")).to_contain_text("Add a starting image")
        for gone in ("seed-hold", "scene-hold", "direction-hold"):
            expect(page.get_by_test_id(gone)).to_have_count(0)  # Preserve styling's switches are gone
        page.get_by_test_id("seed-file").set_input_files(str(player.IMAGE))
        expect(page.get_by_test_id("seed-keyframe-add")).to_be_disabled()  # no opening action yet: nothing renders
        page.get_by_test_id("seed-prompt").fill("she stands up")
        expect(page.get_by_test_id("seed-keyframe-add")).to_be_enabled()
        _open_source(page, "seed-keyframe", "upload")
        page.get_by_test_id("seed-keyframe-file").set_input_files(str(KEYFRAME_PICTURE))
        expect(page.get_by_test_id("seed-keyframe-thumb")).to_be_visible()
        expect(page.get_by_test_id("seed-keyframe-remove")).to_be_visible()
        player._shot(page, "w41-01-opening-with-keyframe")
        page.get_by_test_id("seed-start").click()  # one submit: the picture, the action and the keyframe
        app.published(app.record(lambda r: r.kind == "seeded_opening").revision)
        opening = app.record(lambda r: r.kind == "seeded_opening" and r.job_id is not None)
        sent = _last_request(app, "seeded_opening")
        guide = _guide(sent)
        assert guide is not None and guide["strength"] == 1.0, sent["conditioning"]
        assert guide["path"].endswith("keyframe.png") and opening.job_id in guide["path"]
        assert app.director.keyframes[-1][0] == "she stands up" and app.director.keyframes[-1][1] is not None
        record = app.runtime.wait_for_revision(opening.revision, TIMEOUT)
        assert record.keyframe["source"] == "upload" and record.recipe["keyframe"]["guided"] is True
        page.get_by_test_id("history").locator("summary").first.click()
        item = page.locator(f".history-item[data-revision='{opening.revision}']")
        thumb = item.get_by_test_id("history-keyframe-thumb")
        expect(thumb).to_be_visible()
        assert _status(app.base + thumb.get_attribute("src")) == 200
        player._shot(page, "w41-02-opening-keyframe-in-history")
        assert app.runtime.faults == []


def test_a_continuation_with_an_edited_keyframe_then_a_picked_frame_and_none(edge, clips, tmp_path) -> None:
    with App(tmp_path, clips) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": 1280, "height": 900})
        page.goto(app.base + "/")
        player._upload(page, "she smiles")
        app.published(app.record(lambda r: r.kind == "seeded_opening").revision)
        expect(page.get_by_test_id("status")).to_contain_text("Ready")
        director, submit = page.get_by_test_id("director-switch"), page.get_by_test_id("direct-submit")
        d, s = director.bounding_box(), submit.bounding_box()
        assert d["x"] < s["x"] and abs((d["y"] + d["height"] / 2) - (s["y"] + s["height"] / 2)) < 2  # beside submit

        # (a) An image-model edit of the last frame so far: Redo takes a new seed, Use sets it.
        page.get_by_test_id("direction").fill("she stands up")
        _open_source(page, "keyframe", "edit")
        expect(page.get_by_test_id("keyframe-base")).to_have_value("last")
        page.get_by_test_id("keyframe-description").fill("she stands beside the table")
        page.get_by_test_id("keyframe-edit-go").click()
        result = page.get_by_test_id("keyframe-result")
        expect(result).to_be_visible()
        first_seed = result.get_attribute("data-seed")
        page.get_by_test_id("keyframe-redo").click()
        expect(result).not_to_have_attribute("data-seed", first_seed)
        assert len(app.stills.jobs) == 2 and app.stills.jobs[0].seed != app.stills.jobs[1].seed
        assert app.stills.jobs[0].template == stills.KEYFRAME_PROMPT
        assert app.stills.jobs[0].clause == "she stands beside the table"
        player._shot(page, "w41-03-edit-result")
        page.get_by_test_id("keyframe-use").click()
        expect(page.get_by_test_id("keyframe-thumb")).to_be_visible()
        player._shot(page, "w41-04-direction-with-keyframe")
        submit.click()  # one submit: the words and the keyframe
        edited = app.record(lambda r: r.instruction == "she stands up")
        app.published(edited.revision)
        guide = _guide(_last_request(app, "continuation"))
        assert guide is not None and guide["path"].endswith("keyframe.png")
        record = app.runtime.wait_for_revision(edited.revision, TIMEOUT)
        assert record.keyframe["source"] == "edit" and record.keyframe["made"]["description"] == "she stands beside the table"
        assert app.director.keyframes[-1] == ("she stands up", app.director.keyframes[-1][1]) and app.director.keyframes[-1][1]
        expect(page.get_by_test_id("keyframe-add")).to_be_visible()  # the slot is empty for the next direction

        # (d) A frame of a published segment, then of a video-model preview (never published), then Change and Remove.
        page.get_by_test_id("direction").fill("she sits down again")
        _open_source(page, "keyframe", "frame")
        expect(page.get_by_test_id("keyframe-preview-cost")).to_contain_text("never published")
        page.get_by_test_id("keyframe-scrub").fill("10")
        page.get_by_test_id("keyframe-use").click()
        expect(page.get_by_test_id("keyframe-thumb")).to_be_visible()
        before = len(app.runtime.snapshot().records)
        _open_source(page, "keyframe", "frame")
        page.get_by_test_id("keyframe-preview-go").click()
        expect(page.get_by_test_id("keyframe-segment")).to_have_value("preview", timeout=TIMEOUT * 1000)
        assert len(app.runtime.snapshot().records) == before  # a preview is no revision, never published
        page.get_by_test_id("keyframe-scrub").fill("20")
        player._shot(page, "w41-05-preview-frame")
        page.get_by_test_id("keyframe-use").click()
        expect(page.get_by_test_id("keyframe-thumb")).to_be_visible()
        page.get_by_test_id("keyframe-remove").click()
        expect(page.get_by_test_id("keyframe-add")).to_be_visible()
        submit.click()
        plain = app.record(lambda r: r.instruction == "she sits down again")
        app.published(plain.revision)
        assert _guide(_last_request(app, "continuation")) is None  # no keyframe: rendered as before
        assert app.runtime.wait_for_revision(plain.revision, TIMEOUT).keyframe is None
        assert app.director.keyframes[-1] == ("she sits down again", None)
        assert app.runtime.faults == []
