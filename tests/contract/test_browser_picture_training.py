"""Browser contract for W87 (#26), in headless Microsoft Edge: Train trains the video LoRA, then the picture LoRA, and
"Train the picture LoRA" trains the picture LoRA alone (also the retry after a failed picture part).

The real app (runtime, store, cast library, training job runner, API, built ``web/dist``) with the fakes of
``test_browser_training.py`` and the picture part's (``tests/unit/picture_fakes.py``): nothing trains and no model
loads. Covers, at 1280 and 390 pixels wide: the button naming what it starts ("Train LoRAs"), the progress line naming
the part and what comes next, one line per LoRA afterwards, the with/without pair of "What the training learned",
and a failed picture part retried with "Train the picture LoRA" while the video LoRA stays.

Skips like ``test_browser_player.py``. ``IATDN_SHOTS_DIR=<folder>`` saves the screenshots.
"""

import importlib.util
import itertools
import re
import sys
import threading
from pathlib import Path

from i_am_the_director_now.application.runtime import SceneRuntime
from i_am_the_director_now.cast.library import CastLibrary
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


training = _load("browser_training", HERE / "test_browser_training.py")  # loads training_fakes by path first
picture_fakes = _load("picture_fakes", HERE.parents[0] / "unit" / "picture_fakes.py")
cast_contract = training.cast_contract
player = training.player
pytestmark = player.pytestmark
edge = player.edge
clips = player.clips
expect = player.expect
WIDTHS = ((1280, 1500), (390, 844))


class Gates:
    """Where the fake processes stop until released: the video LoRA's training at step 3, the picture LoRA's after step 2;
    ``fail_picture``: the picture LoRA's trainer stops with an error."""

    def __init__(self) -> None:
        self.video, self.at_video = threading.Event(), threading.Event()
        self.picture, self.at_picture = threading.Event(), threading.Event()
        self.video.set()
        self.picture.set()
        self.fail_picture = False

    def script(self, child) -> None:
        if picture_fakes.is_picture_train(child):
            if self.fail_picture:
                child.exit(1)
                return

            def each(_child, step: int) -> None:
                if step == 3:  # held before step 3 is reported: the page shows step 2
                    self.at_picture.set()
                    assert self.picture.wait(player.TIMEOUT)

            picture_fakes.picture_train(child, every_step=each)
        elif picture_fakes.is_render(child):
            picture_fakes.render(child)
        elif child.command == "train":
            total = child.config["optimization"]["steps"]
            child.emit("phase", phase="train", total=total)
            for step in range(1, total + 1):
                child.emit("step", step=step, total=total, loss=round(0.62 - step * 0.03, 3), step_s=0.6)
                if step == 3:
                    self.at_video.set()
                    assert self.video.wait(player.TIMEOUT)
            out = Path(child.config["output_dir"]) / "checkpoints" / f"step_{total:05d}" / "weights.safetensors"
            training.training_fakes.write_safetensors(out, training.training_fakes.lora_tensors())
            child.emit("done", checkpoint=str(out), step=total)
            child.exit(0)
        else:
            training.training_fakes.train_ok(child)


class App(training.App):
    def __init__(self, root: Path, clips_: list[Path], **kw) -> None:
        super().__init__(root, clips_, training.training_fakes, **kw)
        self.gates = Gates()
        self.assets_root = root / "assets"

    def _factory(self, settings: Settings) -> SceneRuntime:
        self.settings = settings
        store = SqliteSceneStore.open(self.cast_root.parent / "state.sqlite3", MediaRoots.of(self.media, self.cast_root))
        cast = CastLibrary(self.cast_root, store, detector=cast_contract._detector(), captioner=self.captioner)
        self.runtime = SceneRuntime(director=player.FakeDirector(), renderer=self.renderer, media=self.media,
                                    gpu_bundle_id=player.GPU, store=store, cast=cast, reselect=self.reselect)  # fmt: skip
        fakes = self.fakes

        def spawn(args, **kw):
            return fakes.FakeChild(args, script=self.gates.script, **kw)

        self.runtime.training = jobs.TrainingRunner(
            settings, store, cast, self.runtime, spawn=spawn, environment=lambda s, log: Path("python.exe"),
            assets=lambda s: Path("dev.safetensors"), base_files=lambda s: (Path("te"), Path("vae")),
            detect=fakes.fake_detect, measure=fakes.plenty_memory, steps=6, checkpoint_every=3, poll_s=0.02,
            picture=picture_fakes.tools(self.assets_root), picture_steps=5, downloads=fakes.no_downloads(settings),
        )  # fmt: skip
        self.runtime.training.set_background_mode("keep")
        return self.runtime


def _shots(page, name: str, target) -> None:
    """The same moment at both widths (the panel brought into view after every check)."""
    for width, height in WIDTHS:
        page.set_viewport_size({"width": width, "height": height})
        target.scroll_into_view_if_needed()
        cast_contract._shot(page, f"w87d-{name}-{width}")
    page.set_viewport_size({"width": WIDTHS[0][0], "height": WIDTHS[0][1]})


def test_train_trains_both_loras_and_the_picture_lora_alone(edge, clips, tmp_path, monkeypatch) -> None:
    numbers = itertools.count(1)
    monkeypatch.setattr(export, "_suffix", lambda: f"{next(numbers):04d}")
    with App(tmp_path, clips) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": WIDTHS[0][0], "height": WIDTHS[0][1]})
        page.goto(app.base + "/")
        page.get_by_test_id("cast-open").click()
        page.get_by_test_id("cast-add-name").fill("Ada")
        page.get_by_test_id("cast-add-submit").click()
        expect(page.get_by_test_id("cast-actor")).to_have_count(1)
        page.get_by_test_id("cast-photo-files").set_input_files([str(p) for p in training._photos(tmp_path, 10)])
        expect(page.get_by_test_id("cast-photo")).to_have_count(10)
        app.runtime.cast.wait_captions(player.TIMEOUT)
        train = page.get_by_test_id("actor-train")
        expect(train).to_be_enabled()
        expect(train).to_have_text("Train LoRAs")  # it names what it starts: both LoRAs
        expect(page.get_by_test_id("actor-train-picture")).to_have_count(0)  # no video LoRA yet

        # The video LoRA's part: the line names it and says what comes next.
        app.gates.video.clear()
        app.gates.picture.clear()
        train.click()
        assert app.gates.at_video.wait(player.TIMEOUT)
        status = page.get_by_test_id("actor-train-status")
        expect(status).to_contain_text("Video LoRA: Training · step 3 of 6 · Early stage training · about ")
        expect(status).to_contain_text(". The picture LoRA trains next.")
        expect(page.get_by_test_id("actor-train-paused")).to_contain_text("Rendering is paused while Ada's LoRA trains")
        _shots(page, "01-video-part", page.get_by_test_id("actor-train-progress"))

        # The picture LoRA's part, after the video LoRA was bound.
        app.gates.video.set()
        assert app.gates.at_picture.wait(player.TIMEOUT)
        expect(status).to_contain_text("Picture LoRA: Training · step 2 of 5")
        expect(status).not_to_contain_text("trains next")
        expect(page.get_by_test_id("actor-lora")).to_have_value("bound:ada-0001")
        _shots(page, "02-picture-part", page.get_by_test_id("actor-train-progress"))

        # Afterwards: one line per LoRA, and what each learned (the picture LoRA's pair, made by the image model).
        app.gates.picture.set()
        video_line, picture_line = page.get_by_test_id("actor-train-result"), page.get_by_test_id("actor-train-picture-result")
        expect(picture_line).to_have_attribute("data-state", "done")
        expect(video_line).to_have_text("Video LoRA: Bound: ada-0001. Scenes with Ada use it from the next segment.")
        expect(picture_line).to_have_text("Picture LoRA: Bound: ada-0002. Pictures with Ada use it from the next one.")
        expect(train).to_have_text("Train LoRAs again")
        expect(page.get_by_test_id("actor-train-picture")).to_be_enabled()
        expect(page.get_by_test_id("train-picture-compare-prompt")).to_contain_text("Same prompt and seed 42, 784×1344")
        for tid, step in (("train-picture-without", 0), ("train-picture-with", 5)):
            src = page.get_by_test_id(tid).get_attribute("src")
            assert re.fullmatch(rf"/training/results/ada-0002/step-{step:05d}\.png\?v=[0-9a-f]{{16}}", src), src
            got = page.request.get(app.base + src)
            assert got.status == 200 and got.headers["content-type"] == "image/png"
        page.wait_for_function("() => [...document.querySelectorAll('[data-testid=train-picture-compare] img')]"
                               ".every(i => i.complete && i.naturalWidth === 784)")  # fmt: skip
        aid = app.runtime.cast.rows.actors()[0]["actor_id"]
        assert app.runtime.cast.rows.actor(aid)["image_lora_id"] == "ada-0002"
        _shots(page, "03-both-trained", page.get_by_test_id("actor-training"))

        # A picture part that fails says so on its own line; the video LoRA stays. Then the retry, alone.
        app.gates.fail_picture = True
        page.get_by_test_id("actor-train-picture").click()
        expect(picture_line).to_have_attribute("data-state", "failed")
        expect(picture_line).to_have_text(re.compile(r"^Picture LoRA: Failed: Training failed while loading the model\. "
                                                     r"Press Train the picture LoRA to train it again"))  # fmt: skip
        expect(video_line).to_have_text("Video LoRA: Bound: ada-0001. Scenes with Ada use it from the next segment.")
        expect(page.get_by_test_id("actor-lora")).to_have_value("bound:ada-0001")
        assert app.runtime.cast.rows.actor(aid)["image_lora_id"] == "ada-0002"
        _shots(page, "04-picture-part-failed", page.get_by_test_id("actor-training"))
        app.gates.fail_picture = False
        page.get_by_test_id("actor-train-picture").click()
        expect(picture_line).to_have_text("Picture LoRA: Bound: ada-0003. Pictures with Ada use it from the next one.")
        expect(page.get_by_test_id("train-picture-result")).to_have_attribute("data-lora", "ada-0003")
        assert app.runtime.cast.rows.actor(aid)["lora_id"] == "ada-0001"
        assert app.runtime.renders_paused is None
        page.close()
