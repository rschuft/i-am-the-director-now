"""Browser contract (post-S13 S1, the Owner's requests of 2026-11-24): Fit and Generate starts in the real page.

The built page in headless Microsoft Edge against the real app (runtime, store, cast library, the starting-image job
runner, API, the real ``normalize_upload``) with the browser fakes of ``test_browser_player.py`` / ``test_browser_cast.py``
and the fake image driver of ``tests/unit/imagegen_fakes.py`` (``paints_start``: it paints Fit's grey sides and makes a
plain Generate picture; no model runs). Fit with blurred sides (post-S13 F2, the default): pick Fit, choose a tall
photo, the picture is there at once without the image model; Start scene: the first frame is that picture exactly and
the scene records Fit with blurred sides. Fit with outpaint: the choice next to Fit, kept after a reload; the result is
shown; Fill again (a new seed, the progress line and Cancel while it is held); Start scene: the scene's stored first
frame is the composite exactly and the scene records Fit. With FLUX.2 [klein]'s outpaint LoRA installed (post-S13 F4):
Fit opens on Outpaint, labelled without the experimental mark and with its short note; choosing Blurred sides is kept
after a reload.
Generate: an actor with a cropped photo, words, the actor picked in the Cast row;
Generate; Generate again; Start scene: the first frame is the generated picture and the scene records Generate.
W86 (ruling C4): the picture made is kept as the next new scene's starting picture (no runner result any more): closing
the panel and a restart keep it, Start scene starts from it, Remove clears it.

Skips like ``test_browser_player.py``. ``IATDN_SHOTS_DIR=<folder>`` saves the screenshots.
"""

import hashlib
import importlib.util
import shutil
import sys
import threading
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from i_am_the_director_now.application.runtime import SceneRuntime
from i_am_the_director_now.imagegen import detect, start_compose, start_jobs
from i_am_the_director_now.imagegen.sources import ActorPhotos
from i_am_the_director_now.media.fitting import fit_box
from i_am_the_director_now.settings import Settings

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


cast_contract = _load("browser_cast", HERE / "test_browser_cast.py")
player = cast_contract.player
fakes = _load("imagegen_fakes", REPO / "tests" / "unit" / "imagegen_fakes.py")
pytestmark = player.pytestmark
edge = player.edge
clips = player.clips
expect = player.expect
IMAGES = REPO / "tests" / "fixtures" / "images"


class App(cast_contract.App):
    def __init__(self, root: Path, clips_: list[Path], *, green: bool = False, **kw) -> None:
        super().__init__(root, clips_, **kw)
        shutil.copytree(REPO / "config" / "guidance", root / "config" / "guidance", dirs_exist_ok=True)
        self.slot = fakes.image_slot(root / "models", lora=False)
        if green:  # post-S13 F4: klein's outpaint LoRA, so Fit's outpaint takes the green-border path
            fakes.outpaint_lora(self.slot / "flux2-klein-4b" / "lora")
        self.gate = threading.Event()
        self.gate.set()
        self.seen: list = []

    def _factory(self, settings: Settings) -> SceneRuntime:
        runtime = super()._factory(settings)
        actors = ActorPhotos(self.cast_root, runtime.store)

        def script(proc) -> None:
            proc.emit("phase", phase="rendering", load_s=1.0)
            assert self.gate.wait(player.TIMEOUT)
            if not proc.killed:
                fakes.paints_start(proc)

        def spawn(args, **kw):
            proc = fakes.FakeDriver(args, script=script, **kw)
            self.seen.append(proc)
            return proc

        runtime.start_images = start_jobs.StartImageRunner(
            settings, runtime, root=Path(runtime.media.uploads_root).parent / start_jobs.ROOT_DIR,
            actors=actors, spawn=spawn, scan=lambda s: detect.scan(self.slot), poll_s=0.02,
            store=runtime.store, cutout_model=lambda s: fakes.NO_CUTOUT_MODEL)  # fmt: skip
        # No BiRefNet in this rig: the Owner chose the original photos (W16: never a silent fall-back to them).
        runtime.store.save_preferences({"sheet_sources": "original"})
        return runtime


def _tall(path: Path) -> Path:
    """A 600x1050 photo-like picture with pixel-level detail (its pixels are checked bit for bit)."""
    rng = np.random.default_rng(11)
    Image.fromarray(rng.integers(0, 256, (1050, 600, 3), dtype=np.uint8)).save(path)
    return path


def _kept(app) -> dict:  # noqa: ANN001
    """W86 (ruling C4): the panel's finished picture, kept as the next new scene's starting picture (the runner holds it no
    longer): its record, the job that made it and the kept picture's address."""
    assert app.runtime.start_images.view()["result"] is None
    start = app.runtime.storyboard_view("new", size=(768, 448))["start"]
    return {**start["made"]["start_record"], "job_id": start["made"]["job_id"], "url": start["url"]}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def test_fit_blurs_the_sides_by_default_and_starts_from_that_picture(edge, clips, tmp_path) -> None:  # noqa: ANN001
    photo = _tall(tmp_path / "tall.png")
    with App(tmp_path / "app", clips) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": 1280, "height": 1000})
        page.goto(app.base + "/")
        expect(page.get_by_test_id("fit-modes")).to_have_count(0)  # only with Fit
        page.get_by_test_id("start-mode-fit").click()
        expect(page.get_by_test_id("start-mode-help")).to_contain_text("a blurred copy of it")
        expect(page.get_by_test_id("fit-mode-blurred")).to_have_attribute("aria-checked", "true")
        expect(page.get_by_test_id("fit-mode-outpaint")).to_have_text("Outpaint (experimental)")
        expect(page.get_by_test_id("start-caveat")).to_have_count(0)  # blurred sides: no experimental mark
        page.get_by_test_id("seed-file").set_input_files(str(photo))

        preview = page.get_by_test_id("start-preview")
        expect(preview).to_be_visible()
        expect(page.get_by_test_id("start-note")).to_contain_text("the sides are a blurred copy of it")
        expect(page.get_by_test_id("start-make")).to_have_count(0)  # the same picture every time: no "again"
        expect(page.get_by_test_id("start-status")).to_have_count(0)  # no job ran
        assert app.seen == []  # no image driver started
        result = _kept(app)
        assert result["fit_mode"] == "blurred" and result["model"] is None
        player._shot(page, "f2-01-fit-blurred")

        shown = page.request.get(app.base + result["url"]).body()
        page.get_by_test_id("seed-start").click()
        opening = app.record(lambda r: r.kind == "literal_anchor")
        app.published(opening.revision)
        first = app.runtime.snapshot().preview
        assert first.sha256 == _sha(shown) == result["sha256"]
        fit = fit_box(600, 1050, 768, 448)
        with Image.open(first.path) as a0, Image.open(photo) as source:
            assert a0.tobytes() == start_compose.blurred_sides(source.convert("RGB"), fit).tobytes()
        framing = app.runtime.store.session(opening.epoch).framing
        assert framing["mode"] == "fit" and framing["fit_mode"] == "blurred" and framing["model"] is None
        page.close()


def test_fit_outpaint_is_kept_shows_the_picture_fills_again_and_starts_from_the_composite(edge, clips, tmp_path) -> None:  # noqa: ANN001
    photo = _tall(tmp_path / "tall.png")
    with App(tmp_path / "app", clips) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": 1280, "height": 1000})
        page.goto(app.base + "/")
        expect(page.get_by_test_id("start-mode-fill")).to_have_attribute("aria-checked", "true")
        expect(page.get_by_test_id("start-mode-fit")).to_be_enabled()
        page.get_by_test_id("start-mode-fit").click()
        page.get_by_test_id("fit-mode-outpaint").click()
        expect(page.get_by_test_id("fit-mode-outpaint")).to_have_attribute("aria-checked", "true")
        assert app.runtime.store.load_preferences()[start_jobs.FIT_MODE_PREFERENCE_KEY] == "outpaint"
        page.reload()  # the choice is a preference: kept
        page.get_by_test_id("start-mode-fit").click()
        expect(page.get_by_test_id("fit-mode-outpaint")).to_have_attribute("aria-checked", "true")
        expect(page.get_by_test_id("start-caveat")).to_contain_text("Experimental: in its tests the edge")
        expect(page.get_by_test_id("start-caveat")).to_contain_text("Blurred sides is the reliable option")
        expect(page.get_by_test_id("seed-start")).to_be_disabled()
        page.get_by_test_id("seed-file").set_input_files(str(photo))

        # Fit starts by itself for the chosen photo: the picture is shown before Start scene.
        preview = page.get_by_test_id("start-preview")
        expect(preview).to_be_visible()
        expect(page.get_by_test_id("start-note")).to_contain_text("its own pixels unchanged")
        expect(page.get_by_test_id("seed-frame")).to_have_count(0)  # Fill's crop is not shown in Fit
        first_job = preview.get_attribute("data-job")
        assert _kept(app)["attempt"] == 0
        player._shot(page, "s1-01-fit-preview")

        # Fill again: a new seed; while it runs the progress line, the pause and Cancel are shown.
        app.gate.clear()
        make = page.get_by_test_id("start-make")
        expect(make).to_have_text("Fill again")
        make.click()
        expect(page.get_by_test_id("start-status")).to_contain_text("Making the picture")
        expect(page.get_by_test_id("start-cancel")).to_be_visible()
        expect(page.get_by_test_id("renders-paused")).to_contain_text("Rendering is paused")
        expect(page.get_by_test_id("seed-start")).to_be_disabled()
        player._shot(page, "s1-02-fill-again-running")
        app.gate.set()
        expect(page.get_by_test_id("start-cancel")).to_have_count(0)
        expect(preview).not_to_have_attribute("data-job", first_job)
        result = _kept(app)
        assert result["attempt"] == 1 and result["seed"] == start_jobs.seed_for("fit", 1)
        assert [p.job["views"][0]["seed"] for p in app.seen] == [start_jobs.seed_for("fit", 0), result["seed"]]

        # Back to Fill and to Fit again: the crop, then the same picture (nothing is made again).
        page.get_by_test_id("start-mode-fill").click()
        expect(page.get_by_test_id("seed-frame")).to_be_visible()
        page.get_by_test_id("start-mode-fit").click()
        expect(preview).to_have_attribute("data-job", result["job_id"])
        assert len(app.seen) == 2

        # Start scene: the stored first frame is the composite, exactly; the photo's pixels are the original ones.
        shown = page.request.get(app.base + result["url"]).body()
        page.get_by_test_id("seed-start").click()
        opening = app.record(lambda r: r.kind == "literal_anchor")
        app.published(opening.revision)
        first = app.runtime.snapshot().preview
        assert first.sha256 == _sha(shown) == result["sha256"]
        fit = fit_box(600, 1050, 768, 448)
        with Image.open(first.path) as a0, Image.open(photo) as source:
            original = source.convert("RGB").resize((fit.w, fit.h), Image.Resampling.LANCZOS)
            assert a0.crop(fit.box()).tobytes() == original.tobytes()
        framing = app.runtime.store.session(opening.epoch).framing
        assert framing["mode"] == "fit" and framing["box"] == {"x": fit.x, "y": 0, "w": fit.w, "h": 448}
        assert framing["seed"] == result["seed"] and framing["model"]["id"] == "flux2-klein-4b"
        assert framing["fit_mode"] == "outpaint"
        expect(page.get_by_test_id("seed-panel")).to_have_count(0)  # the panel closed with the scene started
        page.close()


def test_with_the_outpaint_lora_fit_opens_on_outpaint_and_a_chosen_blurred_sides_is_kept(edge, clips, tmp_path) -> None:  # noqa: ANN001
    photo = _tall(tmp_path / "tall.png")
    with App(tmp_path / "app", clips, green=True) as app:
        assert app.runtime.start_images.view()["fit_mode"] == "outpaint"  # nothing stored: the green path's default
        page = edge.new_page()
        page.set_viewport_size({"width": 1280, "height": 1000})
        page.goto(app.base + "/")
        page.get_by_test_id("start-mode-fit").click()
        outpaint = page.get_by_test_id("fit-mode-outpaint")
        expect(outpaint).to_have_attribute("aria-checked", "true")
        expect(outpaint).to_have_text("Outpaint")
        assert "experimental" not in (outpaint.get_attribute("title") or "")
        expect(page.get_by_test_id("start-caveat")).to_have_text("If the sides look wrong, try Blurred sides.")
        expect(page.get_by_test_id("start-make")).to_have_text("Fill the sides")
        assert start_jobs.FIT_MODE_PREFERENCE_KEY not in app.runtime.store.load_preferences()  # a default, not stored
        player._shot(page, "f4-01-fit-outpaint-default")

        page.get_by_test_id("fit-mode-blurred").click()  # the Owner's choice: kept
        expect(page.get_by_test_id("fit-mode-blurred")).to_have_attribute("aria-checked", "true")
        assert app.runtime.store.load_preferences()[start_jobs.FIT_MODE_PREFERENCE_KEY] == "blurred"
        page.reload()
        page.get_by_test_id("start-mode-fit").click()
        expect(page.get_by_test_id("fit-mode-blurred")).to_have_attribute("aria-checked", "true")
        expect(page.get_by_test_id("start-caveat")).to_have_count(0)
        page.get_by_test_id("seed-file").set_input_files(str(photo))
        expect(page.get_by_test_id("start-preview")).to_be_visible()
        expect(page.get_by_test_id("start-note")).to_contain_text("the sides are a blurred copy of it")
        assert app.seen == []  # blurred sides: no image driver
        page.close()


def test_generate_with_an_actor_again_and_start(edge, clips, tmp_path) -> None:  # noqa: ANN001
    with App(tmp_path / "app", clips) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": 1400, "height": 1300})
        page.goto(app.base + "/")
        page.get_by_test_id("cast-open").click()
        page.get_by_test_id("cast-add-name").fill("Ada")
        page.get_by_test_id("cast-add-submit").click()
        page.get_by_test_id("cast-photo-files").set_input_files(str(IMAGES / "portrait.jpg"))
        expect(page.get_by_test_id("cast-crop")).to_have_count(1)
        page.get_by_test_id("cast-close").click()

        page.get_by_test_id("start-mode-generate").click()
        expect(page.get_by_test_id("seed-file")).to_be_hidden()
        make = page.get_by_test_id("start-make")
        expect(make).to_be_disabled()  # no words yet
        page.get_by_test_id("start-text").fill("A woman reading on a wooden pier at dawn, mist on the lake.")
        page.get_by_test_id("seed-actor").click()
        expect(page.get_by_test_id("start-actors")).to_contain_text("The actor picked below goes to the image model")
        expect(page.get_by_test_id("start-caveat")).to_have_count(0)  # passed S1b's test: no experimental mark
        expect(make).to_have_text("Generate")
        make.click()
        preview = page.get_by_test_id("start-preview")
        expect(preview).to_be_visible()
        expect(page.get_by_test_id("start-note")).to_contain_text("Made by flux2-klein-4b from your words")
        plan = app.seen[0].job["views"][0]
        assert len(plan["images"]) == 1 and "Exactly one person in this picture is Ada, the person shown in image 1." in plan["prompt"]
        assert plan["prompt"].startswith("A woman reading on a wooden pier at dawn")
        player._shot(page, "s1-03-generate-preview")

        first_job = preview.get_attribute("data-job")
        expect(make).to_have_text("Generate again")
        make.click()
        expect(preview).not_to_have_attribute("data-job", first_job)
        result = _kept(app)
        assert result["attempt"] == 1 and result["seed"] == start_jobs.seed_for("generate", 1)

        # Editing the words: the picture is for other words now, so Generate (not again) and no Start yet.
        text = page.get_by_test_id("start-text")
        text.fill("A woman reading on a wooden pier at dusk.")
        expect(page.get_by_test_id("start-preview")).to_have_count(0)
        expect(make).to_have_text("Generate")
        expect(page.get_by_test_id("seed-start")).to_be_disabled()
        text.fill("A woman reading on a wooden pier at dawn, mist on the lake.")
        expect(preview).to_have_attribute("data-job", result["job_id"])  # the same words: the picture is back

        shown = page.request.get(app.base + result["url"]).body()
        page.get_by_test_id("seed-start").click()
        opening = app.record(lambda r: r.kind == "literal_anchor")
        app.published(opening.revision)
        assert app.runtime.snapshot().preview.sha256 == _sha(shown) == result["sha256"]
        framing = app.runtime.store.session(opening.epoch).framing
        assert framing["mode"] == "generate" and framing["text"].startswith("A woman reading on a wooden pier at dawn")
        assert [a["name"] for a in framing["actors"]] == ["Ada"] and framing["seed"] == result["seed"]
        page.close()


@pytest.mark.parametrize("width", [1280, 390])
def test_a_made_starting_picture_is_kept_when_the_panel_closes_and_after_a_restart_and_remove_clears_it(
        edge, clips, tmp_path, width) -> None:  # noqa: ANN001
    """W86 (ruling C4): the Fit picture the panel made is the next new scene's kept starting picture: closing the panel
    and a restart keep it (the panel opens on it), Start scene starts from it (the first frame is that picture), Remove
    clears it. The page sends no discard at any step."""
    photo = _tall(tmp_path / "tall.png")
    root, discards = tmp_path / "app", []

    def opened(app):  # noqa: ANN001, ANN202
        page = edge.new_page()
        page.set_viewport_size({"width": width, "height": 844 if width < 600 else 1000})
        page.on("request", lambda r: discards.append(r.url) if "discard" in r.url else None)
        page.goto(app.base + "/")
        return page

    with App(root, clips) as app:
        page = opened(app)
        player._upload(page)  # a scene first, so the panel can be closed and opened again
        app.published(app.record(lambda r: r.kind == "literal_anchor").revision)
        page.get_by_test_id("seed-toggle").click()
        page.get_by_test_id("start-mode-fit").click()
        page.get_by_test_id("seed-file").set_input_files(str(photo))
        preview = page.get_by_test_id("start-preview")
        expect(preview).to_be_visible()
        kept = _kept(app)
        page.get_by_test_id("seed-cancel").click()  # the panel closes: the picture stays
        expect(page.get_by_test_id("seed-panel")).to_have_count(0)
        page.get_by_test_id("seed-toggle").click()
        expect(page.get_by_test_id("start-mode-fit")).to_have_attribute("aria-checked", "true")
        expect(preview).to_have_attribute("data-job", kept["job_id"])
        player._shot(page, f"w86-{width}-kept-start-reopened")
        page.close()
    with App(root, clips) as app:  # a restart: the panel opens on the kept picture, and Start scene starts from it
        app.runtime.collect_media("test")
        page = opened(app)
        page.get_by_test_id("seed-toggle").click()
        expect(page.get_by_test_id("start-mode-fit")).to_have_attribute("aria-checked", "true")
        expect(preview := page.get_by_test_id("start-preview")).to_have_attribute("data-job", kept["job_id"])
        # W86b: beside the kept picture neither the "Choose a photo" hint nor "No image chosen" shows (the page holds no
        # photo now): the file line says the kept picture is in use.
        expect(page.get_by_test_id("seed-file-name")).to_have_text("Using the kept picture below")
        expect(page.get_by_test_id("seed-panel")).not_to_contain_text("Choose a photo")
        expect(page.get_by_test_id("seed-panel")).not_to_contain_text("No image chosen")
        player._shot(page, f"w86-{width}-kept-start-after-restart")
        shown = page.request.get(app.base + kept["url"]).body()
        # W86b: the start's answer is the point where the kept picture has left the row (its record shows earlier: under
        # load the opening was once published before the row was saved).
        with page.expect_response(lambda r: r.url.endswith("/api/seed") and r.request.method == "POST") as started:
            page.get_by_test_id("seed-start").click()
        assert started.value.ok
        opening = app.record(lambda r: r.kind == "literal_anchor" and r.epoch == 2)
        app.published(opening.revision)
        assert app.runtime.snapshot().preview.sha256 == _sha(shown) == kept["sha256"]
        assert app.runtime.storyboard_view("new", size=(768, 448))["start"] is None  # used: it left the row

        # Remove clears a kept picture.
        page.get_by_test_id("seed-toggle").click()
        page.get_by_test_id("start-mode-fit").click()
        page.get_by_test_id("seed-file").set_input_files(str(photo))
        expect(preview).to_be_visible()
        page.get_by_test_id("start-remove").click()
        expect(page.get_by_test_id("start-preview")).to_have_count(0)
        assert app.runtime.storyboard_view("new", size=(768, 448))["start"] is None
        page.close()
    assert discards == []
