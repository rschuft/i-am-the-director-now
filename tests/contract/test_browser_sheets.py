"""Browser contract for actor reference sheets on the Cast screen (post-S13 L1c), in headless Microsoft Edge.

The real app (runtime, coordinator, store, cast library, the sheet job runner and library, API, built ``web/dist``)
with the browser fakes of ``test_browser_player.py`` and the fake image-model driver of
``tests/unit/imagegen_fakes.py`` (it writes the driver's events and simple PNG views; no model runs). Covers: with no
image model installed, the plain note saying where to put one; "Make reference sheet" with the model named;
progress (view k of n, step, the bar), "rendering is paused" and Cancel; the views with Redo and Use and the composed
card (a draft); every view used: the card accepted; a Redo making it a draft again.

Skips like ``test_browser_player.py``. ``IATDN_SHOTS_DIR=<folder>`` saves the screenshots (the sheet panel, after the
page's CSS transitions and animations have settled).
"""

import importlib.util
import os
import sys
import threading
from pathlib import Path

from i_am_the_director_now.cast.library import CastLibrary
from i_am_the_director_now.domain.runtime import SceneRuntime
from i_am_the_director_now.imagegen import detect, jobs
from i_am_the_director_now.imagegen.sheets import SheetLibrary
from i_am_the_director_now.persistence.store import MediaRoots, SqliteSceneStore
from i_am_the_director_now.settings import Settings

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
fakes = _load("imagegen_fakes", REPO / "tests" / "unit" / "imagegen_fakes.py")


class App(cast_contract.App):
    def __init__(self, root: Path, clips_: list[Path], *, models: bool, **kw) -> None:
        super().__init__(root, clips_, **kw)
        self.slot = fakes.image_slot(root / "models") if models else root / "models" / "image"
        self.gate = threading.Event()
        self.gate.set()

    def _factory(self, settings: Settings) -> SceneRuntime:
        store = SqliteSceneStore.open(self.cast_root.parent / "state.sqlite3", MediaRoots.of(self.media, self.cast_root))
        cast = CastLibrary(self.cast_root, store, detector=cast_contract._detector(), captioner=self.captioner)
        self.runtime = SceneRuntime(director=player.FakeDirector(), renderer=self.renderer, media=self.media,
                                    gpu_bundle_id=player.GPU, store=store, cast=cast)  # fmt: skip
        cast.sheets = SheetLibrary(self.cast_root, store)

        def spawn(args, **kw):
            return fakes.FakeDriver(args, script=fakes.renders_all, gate=self.gate, **kw)

        self.runtime.sheets = jobs.SheetRunner(settings, cast.sheets, self.runtime, spawn=spawn,
                                               scan=lambda s: detect.scan(self.slot), poll_s=0.02)  # fmt: skip
        return self.runtime


def _shot(page, name: str) -> None:
    folder = os.environ.get("IATDN_SHOTS_DIR")
    if folder:
        cast_contract._settle(page)
        page.get_by_test_id("actor-editor").screenshot(path=str(Path(folder) / f"{name}.png"))


def _actor_with_a_photo(page) -> None:
    page.get_by_test_id("cast-open").click()
    page.get_by_test_id("cast-add-name").fill("Ada")
    page.get_by_test_id("cast-add-submit").click()
    page.get_by_test_id("cast-photo-files").set_input_files(str(IMAGES / "portrait.jpg"))
    expect(page.get_by_test_id("cast-crop")).to_have_count(1)


def test_no_image_model_shows_where_to_put_one(edge, clips, tmp_path) -> None:
    with App(tmp_path, clips, models=False) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": 1400, "height": 1500})
        page.goto(app.base + "/")
        _actor_with_a_photo(page)
        expect(page.get_by_test_id("actor-make-sheet")).to_be_disabled()
        expect(page.get_by_test_id("actor-sheet-no-model")).to_contain_text(".local\\models\\overrides\\image\\<name>\\")
        expect(page.get_by_test_id("actor-sheet-model")).to_have_count(0)
        _shot(page, "l1c-01-no-image-model")


def test_make_use_and_redo_a_reference_sheet(edge, clips, tmp_path) -> None:
    with App(tmp_path, clips, models=True) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": 1400, "height": 1900})
        page.goto(app.base + "/")
        _actor_with_a_photo(page)
        make = page.get_by_test_id("actor-make-sheet")
        expect(make).to_be_enabled()
        expect(make).to_have_text("Make reference sheet")
        expect(page.get_by_test_id("actor-sheet-model")).to_contain_text("qwen-image-edit-2511 + qwen-angles")
        _shot(page, "l1c-02-ready")

        app.gate.clear()  # hold the render before its second view
        make.click()
        status = page.get_by_test_id("actor-sheet-status")
        expect(status).to_contain_text("Face close-up (1 of 5) · step 40 of 40")  # held before the front view
        expect(page.get_by_test_id("actor-sheet-paused")).to_contain_text("Rendering is paused while Ada's reference sheet")
        expect(page.get_by_test_id("actor-sheet-cancel")).to_be_visible()
        expect(page.get_by_test_id("sheet-view")).to_have_count(5)  # the face close-up is already shown
        expect(page.locator('[data-testid="sheet-view"][data-kind="face"]')).to_have_attribute("data-status", "proposed")
        _shot(page, "l1c-03-making")
        app.gate.set()
        expect(page.get_by_test_id("actor-sheet-result")).to_have_attribute("data-state", "done")
        expect(page.get_by_test_id("actor-sheet-progress")).to_have_count(0)
        expect(page.get_by_test_id("sheet-card")).to_have_attribute("data-status", "draft")
        expect(page.get_by_test_id("sheet-status")).to_contain_text("0 of 5 views used")
        expect(make).to_have_text("Make the sheet again")
        _shot(page, "l1c-04-views-proposed")

        face = page.locator('[data-testid="sheet-view"][data-kind="face"]')
        face.get_by_test_id("sheet-use").click()  # one view by hand still works ...
        expect(face).to_have_attribute("data-status", "accepted")
        expect(page.get_by_test_id("sheet-status")).to_contain_text("1 of 5 views used")
        page.get_by_test_id("sheet-use-all").click()  # ... and one action uses the rest
        for kind in ("face", "front", "three_quarter", "side", "back"):
            expect(page.locator(f'[data-testid="sheet-view"][data-kind="{kind}"]')).to_have_attribute("data-status", "accepted")
        expect(page.get_by_test_id("sheet-use-all")).to_be_disabled()
        expect(page.get_by_test_id("sheet-card")).to_have_attribute("data-status", "accepted")
        expect(page.get_by_test_id("actor-sheet")).to_have_attribute("data-accepted", "1")
        expect(page.get_by_test_id("sheet-status")).to_contain_text("References → Add actor")
        _shot(page, "l1c-05-sheet-used")

        side = page.locator('[data-testid="sheet-view"][data-kind="side"]')
        side.get_by_test_id("sheet-redo").click()
        expect(side).to_have_attribute("data-status", "proposed")
        expect(page.get_by_test_id("sheet-card")).to_have_attribute("data-status", "draft")
        expect(page.get_by_test_id("sheet-status")).to_contain_text("4 of 5 views used")
        _shot(page, "l1c-06-side-redone")
