"""Browser contract for actor LoRA training on the Cast screen (post-S13 L1b), in headless Microsoft Edge.

The real app (runtime, coordinator, store, cast library, training job runner, API, built ``web/dist``) with the
browser fakes of ``test_browser_player.py``, a canned captioner and the fake trainer process of
``tests/unit/test_training.py`` (it writes the driver's progress events and a small checkpoint; nothing trains).
Covers: "Train LoRA" disabled below 8 ready photos and enabled with a warning below 15; pressing it: progress
(phase, step of total, the health hint - post-S13 T2: early, then "something's wrong" after a NaN loss - time
left, the bar), "rendering is paused" and Cancel; the main page refusing a new
scene with the pause note; the job's end: "Bound: <id>", the LoRA select bound, the new LoRA loaded; and the two L1a
fixes: a full-body crop is 448x768 (the bucket switch is disabled for it) and a caption being typed is not replaced
when its draft arrives.

Skips like ``test_browser_player.py``. ``IATDN_SHOTS_DIR=<folder>`` saves the screenshots (after the page's CSS
transitions and animations have settled).
"""

import importlib.util
import re
import sys
import threading
from pathlib import Path

from PIL import Image, ImageEnhance, ImageOps

from i_am_the_director_now.cast.library import CastLibrary
from i_am_the_director_now.application.runtime import GpuSelection, SceneRuntime
from i_am_the_director_now.domain.types import IdentityLora
from i_am_the_director_now.models.formats import read_safetensors_header
from i_am_the_director_now.persistence.store import MediaRoots, SqliteSceneStore
from i_am_the_director_now.settings import Settings
from i_am_the_director_now.training import export, jobs

HERE = Path(__file__).resolve().parent


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


cast_contract = _load("browser_cast", HERE / "test_browser_cast.py")
player = cast_contract.player
pytestmark = player.pytestmark
edge = player.edge
clips = player.clips
expect = player.expect
REPO = HERE.parents[1]
IMAGES = REPO / "tests" / "fixtures" / "images"
TRAINED_GPU = "ltx25-distilled@7ea1fed00b1b"
training_fakes = _load("training_fakes", REPO / "tests" / "unit" / "training_fakes.py")


class Trainer:
    """The fake driver processes; ``hold`` stops the training at step 3 of 6 until released; post-S13 T2: the loss of
    step ``nan_at`` is NaN (the driver writes it as the trainer reports it), and ``hold_nan`` stops there."""

    def __init__(self, fakes) -> None:
        self.fakes = fakes
        self.hold = threading.Event()
        self.hold.set()
        self.at_step = threading.Event()
        self.nan_at: int | None = None
        self.hold_nan = threading.Event()
        self.hold_nan.set()
        self.at_nan = threading.Event()

    def script(self, child) -> None:
        if child.command == "preprocess":
            self.fakes.train_ok(child)
            return
        total = child.config["optimization"]["steps"]
        child.emit("phase", phase="load")
        child.emit("phase", phase="train", total=total)
        self.fakes._sample(child, 0)  # post-S13 C2a: the result samples (step 0 = the base model) ...
        for step in range(1, total + 1):
            loss = float("nan") if step == self.nan_at else round(0.62 - step * 0.03, 3)
            child.emit("step", step=step, total=total, loss=loss, step_s=0.6)
            if step == 3:
                self.at_step.set()
                assert self.hold.wait(player.TIMEOUT)
            if step == self.nan_at:
                self.at_nan.set()
                assert self.hold_nan.wait(player.TIMEOUT)
        self.fakes._sample(child, total)  # ... and the last step (the LoRA)
        out = Path(child.config["output_dir"]) / "checkpoints" / f"step_{total:05d}" / "weights.safetensors"
        self.fakes.write_safetensors(out, self.fakes.lora_tensors())
        child.emit("done", checkpoint=str(out), step=total)
        child.exit(0)


class App(cast_contract.App):
    def __init__(self, root: Path, clips_: list[Path], fakes, **kw) -> None:
        super().__init__(root, clips_, **kw)
        self.fakes = fakes
        self.trainer = Trainer(fakes)
        self.settings: Settings | None = None

    def reselect(self) -> GpuSelection:
        assert self.settings is not None
        found = []
        folder = self.settings.trained_lora_dir
        for sub in sorted(p for p in folder.iterdir() if p.name not in ("retired", ".staging")) if folder.is_dir() else ():
            header = read_safetensors_header(next(sub.glob("*.safetensors")))
            found.append(IdentityLora(sub.name, header.metadata["iatdn.trigger"], "s" * 64, 1.0))
        return GpuSelection(TRAINED_GPU if found else player.GPU, tuple(found), None, None)

    def _factory(self, settings: Settings) -> SceneRuntime:
        self.settings = settings
        store = SqliteSceneStore.open(self.cast_root.parent / "state.sqlite3", MediaRoots.of(self.media, self.cast_root))
        cast = CastLibrary(self.cast_root, store, detector=cast_contract._detector(), captioner=self.captioner)
        self.runtime = SceneRuntime(director=player.FakeDirector(), renderer=self.renderer, media=self.media,
                                    gpu_bundle_id=player.GPU, store=store, cast=cast, reselect=self.reselect)  # fmt: skip
        fakes = self.fakes

        def spawn(args, **kw):
            return fakes.FakeChild(args, script=self.trainer.script, **kw)

        self.runtime.training = jobs.TrainingRunner(
            settings, store, cast, self.runtime, spawn=spawn, environment=lambda s, log: Path("python.exe"),
            assets=lambda s: Path("dev.safetensors"), base_files=lambda s: (Path("te"), Path("vae")),
            detect=fakes.fake_detect, measure=fakes.plenty_memory, steps=6, checkpoint_every=3, poll_s=0.02,
            picture=None, downloads=fakes.no_downloads(settings),
        )  # fmt: skip
        return self.runtime


def _photos(tmp_path: Path, count: int) -> list[Path]:
    """Neutral adult fixtures varied at test time (mirrored, scaled, lighter or darker): one face each."""
    out = []
    with Image.open(IMAGES / "portrait.jpg") as base:
        base = base.convert("RGB")
        for i in range(count):
            image = ImageOps.mirror(base) if i % 2 else base
            scale = 1.0 + 0.08 * (i % 4)
            image = image.resize((round(image.width * scale), round(image.height * scale)))
            image = ImageEnhance.Brightness(image).enhance(0.85 + 0.05 * (i % 5))
            path = tmp_path / f"actor-{i:02d}.jpg"
            image.save(path, "JPEG", quality=90)
            out.append(path)
    return out


def test_train_an_actor_lora(edge, clips, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(export, "_suffix", lambda: "0001")  # post-S13 P3: LoRAs are named after their actor
    fakes = training_fakes
    shots = cast_contract._shot
    with App(tmp_path, clips, fakes) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": 1400, "height": 1700})
        page.goto(app.base + "/")
        page.get_by_test_id("cast-open").click()
        page.get_by_test_id("cast-add-name").fill("Ada")
        page.get_by_test_id("cast-add-submit").click()
        expect(page.get_by_test_id("cast-actor")).to_have_count(1)
        train = page.get_by_test_id("actor-train")
        expect(train).to_be_disabled()
        expect(page.get_by_test_id("actor-train-note")).to_contain_text("Add photos: 0 of the 8 needed")

        # The caption fix: words typed while the draft is still coming are kept when it arrives.
        app.captioner.gate.clear()
        files = _photos(tmp_path, 10)
        page.get_by_test_id("cast-photo-files").set_input_files(str(files[0]))
        first = page.get_by_test_id("cast-photo").nth(0)
        expect(first.get_by_test_id("cast-caption-status")).to_have_attribute("data-status", "drafting")
        caption = first.get_by_test_id("cast-caption")
        caption.click()
        caption.type("An old man with a white beard and round glasses")
        app.captioner.gate.set()
        expect(first.get_by_test_id("cast-caption-status")).to_have_attribute("data-status", "done")
        page.wait_for_timeout(1600)  # one more poll of the cast (1.5 s) after the draft arrived
        expect(caption).to_have_value("An old man with a white beard and round glasses")
        caption.blur()
        expect(first.get_by_test_id("cast-caption-status")).to_contain_text("Edited")

        # The full-body fix: portrait 448x768, the bucket switch disabled for it.
        first.get_by_test_id("cast-framing-body").click()
        expect(first.get_by_test_id("cast-framing-body")).to_have_class("secondary small active")
        expect(first.get_by_test_id("cast-orientation")).to_have_text("448×768")
        expect(first.get_by_test_id("cast-orientation")).to_be_disabled()
        row = app.runtime.cast.rows.photos()[0]
        assert (row["framing"], row["crop_width"], row["crop_height"]) == ("body", 448, 768)
        app.runtime.cast.wait_captions(player.TIMEOUT)
        first.scroll_into_view_if_needed()
        shots(page, "l1b-05-full-body-portrait-and-typed-caption-kept")

        # Enough photos: Train is enabled, with the "15 or more" advice.
        page.get_by_test_id("cast-photo-files").set_input_files([str(p) for p in files[1:]])
        expect(page.get_by_test_id("cast-photo")).to_have_count(10)
        app.runtime.cast.wait_captions(player.TIMEOUT)
        ready = app.runtime.cast.actor_view(app.runtime.cast.rows.actors()[0]["actor_id"])["training_set"]["ready"]
        assert 8 <= ready < 15, ready  # a varied copy the detector finds no single face in stays without a crop
        expect(page.get_by_test_id("actor-training-set")).to_contain_text(f"{ready} photos ready · 8 needed · 15+ recommended")
        expect(train).to_be_enabled()
        expect(page.get_by_test_id("actor-train-note")).to_contain_text("15 or more")
        page.evaluate("window.scrollTo(0, 0)")
        shots(page, "l1b-01-ready-to-train")

        # Train: progress, the pause, Cancel offered. Post-S13 T2: the health hint instead of the loss (6 steps: early).
        app.trainer.hold.clear()
        app.trainer.nan_at = 4
        app.trainer.hold_nan.clear()
        # While it only prepares, nothing is paused, and nothing says so.
        prepared = threading.Event()
        app.runtime.training._assets = lambda s: (prepared.wait(player.TIMEOUT), Path("dev.safetensors"))[1]
        train.click()
        status = page.get_by_test_id("actor-train-status")
        expect(status).to_contain_text("Preparing the training set")
        expect(page.get_by_test_id("actor-train-paused")).to_have_count(0)
        assert app.runtime.renders_paused is None
        prepared.set()
        assert app.trainer.at_step.wait(player.TIMEOUT)
        expect(status).to_contain_text("Training · step 3 of 6 · Early stage training · about ")
        expect(status).not_to_contain_text("loss")
        expect(status).to_have_attribute("data-health", "early")
        expect(page.get_by_test_id("actor-train-health")).to_have_attribute(
            "title", "It is too early in the training to tell how well it is learning.")
        expect(page.get_by_test_id("actor-train-paused")).to_contain_text("Rendering is paused while Ada's LoRA trains")
        expect(page.get_by_test_id("actor-train-cancel")).to_be_visible()
        expect(page.get_by_test_id("cast-actor")).to_contain_text("training…")
        expect(train).to_be_disabled()
        # Post-S13 C2e: the LoRA line shows the training as a state (no "Training later" choice).
        expect(page.get_by_test_id("actor-lora-status")).to_have_text(
            "Training now: the new LoRA is bound to this actor when it finishes")
        expect(page.get_by_test_id("actor-lora-status")).to_have_attribute("data-training", "yes")
        page.evaluate("window.scrollTo(0, 0)")
        shots(page, "l1b-02-training-progress")

        # The main page while it trains: a new scene is refused with the pause note.
        page.get_by_test_id("cast-close").click()
        expect(page.get_by_test_id("renders-paused")).to_contain_text("Ada's LoRA trains")
        shots(page, "l1b-04-rendering-paused")

        # Post-S13 T2: step 4's loss is NaN: "Something's wrong, consider stopping", styled as a warning (the hint
        # and the bar in the error colour), with its one-sentence tooltip; the API still answers (no NaN in JSON).
        app.trainer.hold.set()
        assert app.trainer.at_nan.wait(player.TIMEOUT)
        page.get_by_test_id("cast-open").click()
        expect(status).to_contain_text("Training · step 4 of 6 · Something's wrong, consider stopping · about ")
        expect(status).not_to_contain_text("loss")
        expect(status).to_have_attribute("data-health", "wrong")
        hint = page.get_by_test_id("actor-train-health")
        expect(hint).to_have_class("cast-training-health is-wrong")
        expect(hint).to_have_css("color", "rgb(255, 107, 107)")
        expect(hint).to_have_attribute(
            "title", "The training's error has climbed and stayed up, or broken, so this LoRA is unlikely to turn out well.")
        expect(page.locator(".cast-training-bar.is-wrong > span")).to_have_css("background-color", "rgb(255, 107, 107)")
        page.evaluate("window.scrollTo(0, 0)")
        shots(page, "t2-01-training-something-wrong")

        # The end: bound, loaded, rendering back.
        app.trainer.hold_nan.set()
        result = page.get_by_test_id("actor-train-result")
        expect(result).to_have_attribute("data-state", "done")
        aid = app.runtime.cast.rows.actors()[0]["actor_id"]
        expect(result).to_contain_text("Bound: ada-0001. Scenes with Ada use it from the next segment.")
        expect(page.get_by_test_id("actor-lora")).to_have_value("bound:ada-0001")
        expect(page.get_by_test_id("actor-lora-status")).to_have_text("bound ada-0001")
        expect(train).to_have_text("Train again")
        assert [lo.id for lo in app.runtime.identity_loras] == ["ada-0001"]
        assert app.runtime.renders_paused is None
        page.evaluate("window.scrollTo(0, 0)")
        shots(page, "l1b-03-trained-and-bound")

        # Post-S13 C2a: what the training learned: the with/without pair (step 0 = the base model, the last step = the
        # LoRA; the same prompt and seed), the loss curve and the samples by step, served from the LoRA's result.
        view = page.get_by_test_id("train-result")
        expect(view).to_have_attribute("data-lora", "ada-0001")
        expect(page.get_by_test_id("train-compare-prompt")).to_contain_text("Same prompt and seed 42")
        for tid, step in (("train-without", 0), ("train-with", 6)):
            src = page.get_by_test_id(tid).get_attribute("src")
            assert re.fullmatch(rf"/training/results/ada-0001/step-{step:05d}\.mp4\?v=[0-9a-f]{{16}}", src), src  # MC1
            got = page.request.get(app.base + src)
            assert got.status == 200 and got.headers["content-type"] == "video/mp4"
        assert page.request.get(app.base + f"/training/results/ada-0001/result.json").status == 404  # samples only
        page.wait_for_function("() => [...document.querySelectorAll('[data-testid=train-compare] video')]"
                               ".every(v => v.readyState >= 2)")  # fmt: skip
        expect(page.get_by_test_id("train-sample")).to_have_count(2)
        expect(page.get_by_test_id("train-loss")).to_contain_text("loss 0.590 → ")
        assert page.locator("[data-testid=train-loss] path.cast-loss-trend").get_attribute("d").startswith("M0.0,")
        view.scroll_into_view_if_needed()
        shots(page, "c2a-03-training-result")
        page.get_by_test_id("cast-close").click()
        expect(page.get_by_test_id("renders-paused")).to_have_count(0)
        page.close()
