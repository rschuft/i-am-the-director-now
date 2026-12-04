"""Browser contract for the training photos' backgrounds on the Cast screen (post-S13 C2c), in headless Microsoft Edge.

The L1b training contract's real app (``test_browser_training.py``: runtime, cast library, training job runner, API,
built ``web/dist``, the fake trainer process) with a background model that "verifies" and the fake background step of
``tests/unit/training_fakes.py`` (each crop with its outer band painted in the item's plain colour). Covers: the
"Photo backgrounds" setting (its choices, the default marked, the choice stored by the app); while the job trains, the
prepared images (the photos as they are trained) under the progress; after the job, the same images in "What the
training learned", each served by the job's prepared-image route and actually decoded by the browser. Post-S13 C2d:
the fourth choice, "Mask (learn the person only)": each crop shown with its loss-mask overlay (the cells the loss
ignores dimmed and tinted, the person's as they are; checked against the job's copied crop pixel by pixel), its
caption (the person's share), and a crop below the coverage guard shown as it is, "unmasked".

Skips like ``test_browser_player.py``. ``IATDN_SHOTS_DIR=<folder>`` saves the screenshots.
"""

import importlib.util
import io
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent


def _load(name: str, path: Path):
    # Always runs the file, as the other loaders do: the entry another module put in sys.modules may be half made (its
    # load stopped at the module-level skip without FFmpeg), and reusing it failed collection.
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


training_contract = _load("browser_training", HERE / "test_browser_training.py")
cast_contract = training_contract.cast_contract
player = training_contract.player
pytestmark = player.pytestmark
edge = player.edge
clips = player.clips
expect = player.expect
FAKE_MODEL = SimpleNamespace(path=Path("birefnet.safetensors"), reason=None, sha256="b" * 64, id="birefnet@bbbbbbbbbbbb")


class Trainer(training_contract.Trainer):
    tiny: tuple[int, ...] = ()  # post-S13 C2d: crops whose person is a dot (below the coverage guard)

    def script(self, child) -> None:
        if child.command == "backgrounds":
            self.fakes.fake_backgrounds(child, tiny=self.tiny)
            return
        super().script(child)


class App(training_contract.App):
    def __init__(self, root: Path, clips_: list[Path], fakes, **kw) -> None:
        super().__init__(root, clips_, fakes, **kw)
        self.trainer = Trainer(fakes)

    def _factory(self, settings):
        runtime = super()._factory(settings)
        runtime.training._backgrounds_model = lambda s: FAKE_MODEL
        return runtime


def test_prepared_training_images_before_and_after_training(edge, clips, tmp_path) -> None:
    fakes = training_contract.training_fakes
    shots = cast_contract._shot
    with App(tmp_path, clips, fakes) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": 1400, "height": 1900})
        page.goto(app.base + "/")
        page.get_by_test_id("cast-open").click()
        page.get_by_test_id("cast-add-name").fill("Ada")
        page.get_by_test_id("cast-add-submit").click()
        expect(page.get_by_test_id("cast-actor")).to_have_count(1)
        page.get_by_test_id("cast-photo-files").set_input_files([str(p) for p in training_contract._photos(tmp_path, 10)])
        expect(page.get_by_test_id("cast-photo")).to_have_count(10)
        app.runtime.cast.wait_captions(player.TIMEOUT)
        train = page.get_by_test_id("actor-train")
        expect(train).to_be_enabled()

        # The setting: three choices, the default marked; the choice is the app's (it survives a reload).
        mode = page.get_by_test_id("actor-train-backgrounds-mode")
        default = app.runtime.training.backgrounds_view()["default"]
        expect(mode).to_have_value(default)
        labels = [o.inner_text() for o in mode.locator("option").all()]
        assert [lab.removesuffix(" (default)") for lab in labels] == [
            "Keep the photos' backgrounds", "Plain grey studio background", "Varied plain backgrounds",
            "Mask (learn the person only)", "Face and hair only"]  # fmt: skip
        assert sum(lab.endswith(" (default)") for lab in labels) == 1
        mode.select_option("grey")
        expect(mode).to_have_value("grey")
        assert app.runtime.training.background_mode() == "grey"
        page.reload()
        page.get_by_test_id("cast-open").click()
        expect(page.get_by_test_id("actor-train-backgrounds-mode")).to_have_value("grey")

        # Before training: the prepared images, shown while the LoRA trains (the step holds at 3 of 6).
        app.trainer.hold.clear()
        page.get_by_test_id("actor-train").click()
        assert app.trainer.at_step.wait(player.TIMEOUT)
        expect(page.get_by_test_id("actor-train-status")).to_contain_text("Training · step 3 of 6")
        expect(page.get_by_test_id("actor-train-backgrounds-mode")).to_be_disabled()
        prepared = page.get_by_test_id("train-prepared")
        expect(prepared).to_have_attribute("data-used", "grey")
        ready = app.runtime.cast.actor_view(app.runtime.cast.rows.actors()[0]["actor_id"])["training_set"]["ready"]
        expect(page.get_by_test_id("train-prepared-head")).to_contain_text(
            f"Training on {ready} photos on a plain grey studio background")  # fmt: skip
        images = page.get_by_test_id("train-prepared-image")
        expect(images).to_have_count(ready)
        page.wait_for_function("() => [...document.querySelectorAll('[data-testid=train-prepared-image] img')]"
                               ".every(i => i.complete && i.naturalWidth > 0)")  # fmt: skip
        src = images.nth(0).locator("img").get_attribute("src")
        assert src.startswith("/training/jobs/train_") and "/prepared/photo_" in src, src
        got = page.request.get(app.base + src)
        assert got.status == 200 and got.headers["content-type"] == "image/png"
        assert page.request.get(app.base + src.rsplit("/", 1)[0] + "/prepared.json").status == 404
        prepared.scroll_into_view_if_needed()
        shots(page, "c2c-01-prepared-while-training")

        # After training: the same images with what the training learned.
        app.trainer.hold.set()
        expect(page.get_by_test_id("actor-train-result")).to_have_attribute("data-state", "done")
        result = page.get_by_test_id("train-result")
        after = result.get_by_test_id("train-prepared")
        expect(after).to_have_attribute("data-used", "grey")
        expect(after.get_by_test_id("train-prepared-head")).to_contain_text(f"Trained on {ready} photos")
        expect(after.get_by_test_id("train-prepared-image")).to_have_count(ready)
        assert after.get_by_test_id("train-prepared-image").nth(0).locator("img").get_attribute("src") == src
        expect(page.get_by_test_id("train-prepared")).to_have_count(1)  # shown once, in the result
        after.scroll_into_view_if_needed()
        shots(page, "c2c-02-prepared-after-training")
        page.close()


def test_masked_training_shows_each_crop_with_its_mask_overlay(edge, clips, tmp_path) -> None:
    import numpy as np
    from PIL import Image

    fakes = training_contract.training_fakes
    shots = cast_contract._shot
    with App(tmp_path, clips, fakes) as app:
        app.trainer.tiny = (1,)
        page = edge.new_page()
        page.set_viewport_size({"width": 1400, "height": 1900})
        page.goto(app.base + "/")
        page.get_by_test_id("cast-open").click()
        page.get_by_test_id("cast-add-name").fill("Ada")
        page.get_by_test_id("cast-add-submit").click()
        expect(page.get_by_test_id("cast-actor")).to_have_count(1)
        page.get_by_test_id("cast-photo-files").set_input_files([str(p) for p in training_contract._photos(tmp_path, 10)])
        expect(page.get_by_test_id("cast-photo")).to_have_count(10)
        app.runtime.cast.wait_captions(player.TIMEOUT)
        mode = page.get_by_test_id("actor-train-backgrounds-mode")
        expect(mode).to_have_value("mask")  # post-S13 C2d-default: the default, nothing stored
        labels = [o.inner_text() for o in mode.locator("option").all()]
        assert labels[3] == "Mask (learn the person only) (default)", labels
        # The rig's clone has no BiRefNet file: the panel says Train asks to download it first (W11; this rig's
        # training needs no download: its fake model stands in).
        expect(page.get_by_test_id("actor-train-backgrounds-note")).to_have_text(
            "The background-removal model is not downloaded yet: Train asks to download it first.")  # fmt: skip
        mode.select_option("mask")
        expect(mode).to_have_value("mask")
        assert app.runtime.training.background_mode() == "mask"

        app.trainer.hold.clear()
        page.get_by_test_id("actor-train").click()
        assert app.trainer.at_step.wait(player.TIMEOUT)
        prepared = page.get_by_test_id("train-prepared")
        expect(prepared).to_have_attribute("data-used", "mask")
        ready = app.runtime.cast.actor_view(app.runtime.cast.rows.actors()[0]["actor_id"])["training_set"]["ready"]
        expect(page.get_by_test_id("train-prepared-head")).to_have_text(re.compile(
            rf"^Training on {ready} photos, learning the person only \(1 unmasked: too little of the person found\)"
            r" · prepared in \d+ s$"))  # fmt: skip
        images = page.get_by_test_id("train-prepared-image")
        expect(images).to_have_count(ready)
        page.wait_for_function("() => [...document.querySelectorAll('[data-testid=train-prepared-image] img')]"
                               ".every(i => i.complete && i.naturalWidth >= 448)")  # fmt: skip
        expect(images.nth(0).locator("figcaption")).to_have_text(re.compile(r"^person \d+% · rest ignored$"))
        expect(images.nth(1)).to_have_attribute("data-guarded", "true")
        expect(images.nth(1).locator("figcaption")).to_have_text(re.compile(r"^unmasked: person \d+% \(under 5%\)$"))
        expect(images.nth(0)).to_have_attribute("data-guarded", "false")

        # The overlay is the job's crop with the ignored cells dimmed and tinted, the person's cells untouched.
        job = app.runtime.training.job_view()
        job_dir = app.settings.training_jobs_dir / job["job_id"]
        masks = {m["photo_id"]: m for m in json.loads((job_dir / "loss_masks.json").read_text("utf-8"))["items"]}
        for index in (0, 1):
            figure = images.nth(index)
            photo = figure.get_attribute("data-photo")
            got = page.request.get(app.base + figure.locator("img").get_attribute("src"))
            assert got.status == 200 and got.headers["content-type"] == "image/png"
            shown = np.asarray(Image.open(io.BytesIO(got.body())).convert("RGB")).astype(int)
            crop = np.asarray(Image.open(job_dir / "stills" / f"{photo}.png").convert("RGB")).astype(int)
            assert shown.shape == crop.shape
            rows = masks[photo]["rows"]
            on = np.repeat(np.repeat(np.array([[c == "1" for c in r] for r in rows]), 32, 0), 32, 1)
            assert (shown[on] == crop[on]).all()  # the loss's cells: the crop as it is
            if index == 1:
                assert on.all() and masks[photo]["guarded"]  # guarded: every cell, the crop unchanged
            else:
                assert not on.all()  # the ignored cells: dimmed to 35 % and blended 35 % with the violet tint
                expected = crop[~on] * (0.35 * 0.65) + np.array((170, 60, 200)) * 0.35
                assert np.abs(shown[~on] - expected).max() <= 1.0
        prepared.scroll_into_view_if_needed()
        shots(page, "c2d-01-mask-overlay-while-training")

        app.trainer.hold.set()
        expect(page.get_by_test_id("actor-train-result")).to_have_attribute("data-state", "done")
        after = page.get_by_test_id("train-result").get_by_test_id("train-prepared")
        expect(after).to_have_attribute("data-used", "mask")
        expect(after.get_by_test_id("train-prepared-head")).to_contain_text(f"Trained on {ready} photos, learning the person only")
        expect(after.get_by_test_id("train-prepared-image")).to_have_count(ready)
        after.scroll_into_view_if_needed()
        shots(page, "c2d-02-mask-overlay-after-training")
        page.close()
