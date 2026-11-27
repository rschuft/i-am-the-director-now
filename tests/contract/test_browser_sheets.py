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
import re
import shutil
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
        # post-S13 C2b: the sheet prompts are the clone's shipped files (this app's repo root is the test folder)
        shutil.copytree(REPO / "config" / "guidance", root / "config" / "guidance", dirs_exist_ok=True)
        self.slot = fakes.image_slot(root / "models") if models else root / "models" / "image"
        self.gate = threading.Event()
        self.gate.set()
        self.cutout_installed = True  # post-S13 C2f: BiRefNet (the fake driver's cutout command)

    def _factory(self, settings: Settings) -> SceneRuntime:
        store = SqliteSceneStore.open(self.cast_root.parent / "state.sqlite3", MediaRoots.of(self.media, self.cast_root))
        cast = CastLibrary(self.cast_root, store, detector=cast_contract._detector(), captioner=self.captioner)
        self.runtime = SceneRuntime(director=player.FakeDirector(), renderer=self.renderer, media=self.media,
                                    gpu_bundle_id=player.GPU, store=store, cast=cast)  # fmt: skip
        cast.sheets = SheetLibrary(self.cast_root, store)

        def spawn(args, **kw):
            return fakes.FakeDriver(args, script=fakes.by_command(), gate=self.gate, **kw)

        self.runtime.sheets = jobs.SheetRunner(settings, cast.sheets, self.runtime, spawn=spawn,
                                               scan=lambda s: detect.scan(self.slot), poll_s=0.02, store=store,
                                               cutout_model=lambda s: fakes.CUTOUT_MODEL,
                                               cutout_installed=lambda s: self.cutout_installed)  # fmt: skip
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
        # W16: pressing it asks to download an image model first (the app's question), so it is not disabled.
        expect(page.get_by_test_id("actor-make-sheet")).to_be_enabled()
        expect(page.get_by_test_id("actor-sheet-no-model")).to_contain_text("it asks to download one")
        expect(page.get_by_test_id("actor-sheet-no-model")).to_contain_text(
            ".local\\models\\overrides\\image\\<name>\\")  # post-S13 L6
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
        # Post-S13 C2e: the actor card says plainly that the sheet is unused while Identity hold (Ingredients) is off.
        expect(page.get_by_test_id("actor-use-sheet")).to_have_text(
            "Reference sheet: not used now. Only Identity hold through Ingredients (experimental, off by default) uses "
            "it: Settings → Identity and look → Identity hold.")
        # 2026-11-24: that place is a link that opens Settings on its tab (over the Cast screen).
        page.get_by_test_id("actor-use-sheet-settings").click()
        expect(page.get_by_test_id("settings-tab-identity")).to_have_attribute("aria-selected", "true")
        expect(page.get_by_test_id("settings-panel")).to_have_attribute("data-tab", "identity")
        page.get_by_test_id("settings-close").click()
        expect(page.get_by_test_id("settings")).to_have_count(0)
        assert page.evaluate("location.hash") == ""
        _shot(page, "l1c-05-sheet-used")

        side = page.locator('[data-testid="sheet-view"][data-kind="side"]')
        side.get_by_test_id("sheet-redo").click()
        expect(side).to_have_attribute("data-status", "proposed")
        expect(page.get_by_test_id("sheet-card")).to_have_attribute("data-status", "draft")
        expect(page.get_by_test_id("sheet-status")).to_contain_text("4 of 5 views used")
        _shot(page, "l1c-06-side-redone")


def test_each_view_shows_its_photos_and_a_view_can_be_redone_from_picked_photos(edge, clips, tmp_path) -> None:
    """Post-S13 C2b: the photos a view was made from (face, outfit, the low-detail flag), Photos... to pick others, and
    the redo from the picked photos."""
    from PIL import Image

    small = tmp_path / "small.png"
    with Image.open(IMAGES / "portrait.jpg") as opened:
        # 120 px wide: enlarged above 2x whether the box is drawn or proposed by YuNet (installed: 1.9x at 160 px)
        opened.convert("RGB").resize((120, round(120 * opened.height / opened.width))).save(small)
    with App(tmp_path, clips, models=True) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": 1400, "height": 1900})
        page.goto(app.base + "/")
        _actor_with_a_photo(page)
        page.get_by_test_id("cast-photo-files").set_input_files(str(small))
        expect(page.get_by_test_id("cast-crop")).to_have_count(2)
        page.get_by_test_id("actor-make-sheet").click()
        expect(page.get_by_test_id("actor-sheet-result")).to_have_attribute("data-state", "done")
        face = page.locator('[data-testid="sheet-view"][data-kind="face"]')
        sources = face.get_by_test_id("sheet-source")
        expect(sources).to_have_count(2)  # both photos count: the better face, the other as the second picture
        expect(sources.nth(0)).to_have_attribute("data-role", "face")
        expect(sources.nth(1)).to_have_attribute("data-role", "outfit")
        expect(sources.nth(0)).to_have_attribute("data-low", "0")  # the large portrait face, not the small photo's
        expect(sources.nth(1)).to_have_attribute("data-low", "1")  # the small photo, enlarged: flagged
        expect(face.get_by_test_id("sheet-low-detail")).to_have_text("low detail source")
        _shot(page, "c2b-01-sources-shown")

        small_id = sources.nth(1).get_attribute("data-photo")
        face.get_by_test_id("sheet-pick").click()
        picker = page.get_by_test_id("sheet-picker")
        expect(picker).to_have_attribute("data-kind", "face")
        expect(picker.get_by_test_id("pick-face")).to_have_count(2)
        picker.locator(f'[data-testid="pick-face"][data-photo="{small_id}"]').click()
        expect(picker.locator(f'[data-testid="pick-face"][data-photo="{small_id}"]')).to_have_attribute("aria-pressed", "true")
        # The small photo was the outfit picture: as the face it leaves the outfit slot (one photo is never sent twice).
        expect(picker.locator('[data-testid="pick-outfit"][data-photo=""]')).to_have_attribute("aria-pressed", "true")
        expect(picker.locator(f'[data-testid="pick-outfit"][data-photo="{small_id}"]')).to_have_count(0)
        picker.locator('[data-testid="pick-outfit"][data-photo=""]').click()  # no outfit picture
        _shot(page, "c2b-02-picker")
        picker.get_by_test_id("sheet-pick-redo").click()
        expect(page.get_by_test_id("sheet-picker")).to_have_count(0)
        expect(face.get_by_test_id("sheet-source")).to_have_count(1)
        only = face.get_by_test_id("sheet-source")
        expect(only).to_have_attribute("data-photo", small_id)
        expect(only).to_have_attribute("data-low", "1")
        expect(only).to_have_attribute("title", re.compile(r"^Face · picked · enlarged \d+\.\dx · low detail source$"))
        expect(face.get_by_test_id("sheet-low-detail")).to_have_text("low detail source")
        expect(face).to_have_attribute("data-status", "proposed")
        front = page.locator('[data-testid="sheet-view"][data-kind="front"]')
        expect(front.get_by_test_id("sheet-source")).to_have_count(2)  # the other views keep their photos
        _shot(page, "c2b-03-redone-from-picked")


def test_the_photos_setting_makes_the_views_from_cut_out_photos(edge, clips, tmp_path) -> None:
    """Post-S13 C2f: "Photos for the views" (cut out on grey by default, or the original photos), stored; a sheet
    made with it says so on each view; without BiRefNet the panel says a sheet asks to download it first (W16: never
    the original photos instead)."""
    with App(tmp_path, clips, models=True) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": 1400, "height": 1900})
        page.goto(app.base + "/")
        _actor_with_a_photo(page)
        mode = page.get_by_test_id("actor-sheet-sources-mode")
        expect(mode).to_have_value("cutout")
        expect(mode.locator("option:checked")).to_have_text("Cut out (the person on plain grey) (default)")
        expect(page.get_by_test_id("actor-sheet-sources-note")).to_have_count(0)
        page.get_by_test_id("actor-make-sheet").click()
        expect(page.get_by_test_id("actor-sheet-result")).to_have_attribute("data-state", "done")
        front = page.locator('[data-testid="sheet-view"][data-kind="front"]')
        expect(front.get_by_test_id("sheet-sources-mode")).to_have_text("from the photos cut out on grey")
        expect(front.get_by_test_id("sheet-sources-mode")).to_have_attribute("data-mode", "cutout")
        _shot(page, "c2f-01-cut-out-views")
        mode.select_option("original")
        expect(mode).to_have_value("original")
        assert app.runtime.store.load_preferences()["sheet_sources"] == "original"  # stored with the preferences
        mode.select_option("cutout")
        expect(mode).to_have_value("cutout")
        app.cutout_installed = False
        mode.select_option("original")  # the next view of the cast (this choice's answer) ...
        expect(page.get_by_test_id("actor-sheet-sources-note")).to_have_count(0)  # ... no note for the originals
        mode.select_option("cutout")
        expect(page.get_by_test_id("actor-sheet-sources-note")).to_contain_text(
            "The background-removal model is not downloaded yet: making a sheet with cut-out photos asks to download it "
            "first.")
        _shot(page, "c2f-02-no-model-note")



def test_an_outfit_text_dresses_every_view_and_a_redo_keeps_it(edge, clips, tmp_path) -> None:
    """Post-S13 C2g: the optional Outfit box (placeholder "(optional)"); a text over the limit is refused before it is
    sent; "Make reference sheet" dresses every view in the text, each view and the sheet show it; Redo keeps it; a
    blank box makes the sheet again in the photos' clothes."""
    outfit = "black running jacket and grey leggings"
    with App(tmp_path, clips, models=True) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": 1400, "height": 1900})
        page.goto(app.base + "/")
        _actor_with_a_photo(page)
        box = page.get_by_test_id("actor-sheet-outfit-text")
        expect(box).to_have_attribute("placeholder", "(optional)")
        expect(box).to_have_value("")
        expect(page.get_by_test_id("actor-sheet-outfit-hint")).to_have_text("Be specific: colour, sleeves, length.")
        make = page.get_by_test_id("actor-make-sheet")
        box.fill("x" * 201)
        expect(page.get_by_test_id("actor-sheet-outfit-error")).to_contain_text("201 characters; at most 200")
        expect(make).to_be_disabled()
        box.fill(f"  {outfit} ")
        expect(page.get_by_test_id("actor-sheet-outfit-error")).to_have_count(0)
        _shot(page, "c2g-01-outfit-box")
        make.click()
        expect(page.get_by_test_id("actor-sheet-result")).to_have_attribute("data-state", "done")
        expect(page.get_by_test_id("actor-sheet-outfit-used")).to_have_text(f"Outfit: {outfit}")
        for kind in ("face", "front", "three_quarter", "side", "back"):
            expect(page.locator(f'[data-testid="sheet-view"][data-kind="{kind}"]')).to_have_attribute("data-outfit", outfit)
        actor_id = app.runtime.cast.sheets.rows.store._query("SELECT actor_id FROM actors")[0]["actor_id"]
        rows = app.runtime.cast.sheets.rows.views(actor_id)
        assert len(rows) == 5 and all(outfit in r["prompt"] for r in rows)
        assert all(("Dress the person in" in r["prompt"]) is (r["kind"] != "face") for r in rows)  # C2g-b close-up
        _shot(page, "c2g-02-dressed-views")
        side = page.locator('[data-testid="sheet-view"][data-kind="side"]')
        before = side.locator("img").first.get_attribute("src")
        side.get_by_test_id("sheet-redo").click()
        expect(side.locator("img").first).not_to_have_attribute("src", before)  # the redone view is stored
        expect(page.get_by_test_id("actor-sheet-result")).to_have_attribute("data-state", "done")
        expect(side).to_have_attribute("data-outfit", outfit)
        row = next(r for r in app.runtime.cast.sheets.rows.views(actor_id) if r["kind"] == "side")
        assert row["attempt"] == 1 and f"Dress the person in {outfit}," in row["prompt"]
        box.fill("")
        make.click()
        expect(page.get_by_test_id("actor-sheet-outfit-used")).to_have_text("Outfit: as in the photos")
        expect(side).to_have_attribute("data-outfit", "")
        _shot(page, "c2g-03-blank-again")
