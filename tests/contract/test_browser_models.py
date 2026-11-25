"""Browser contract for Settings > Models in use (post-S13 U5), in headless Microsoft Edge.

The Owner's requests of 2026-11-24: "It would be good if in settings you could see which model paths were used to know
if overrides worked."; "if more than one override is present, allow the user to pick and default to the first found if
no selection has been made."; "If no override is found (file disappears) fall back to the first one found or fall all
the way back to the default non-override."

The app is the real one (real SceneRuntime, API and built ``web/dist``) with the player tests' clip renderer, and real
model selections over synthetic tiny model files in a scratch clone (two video VAE overrides; the image models in
``overrides\\image`` with a LoRA folder directly in it, an old layout). Checked: the section lists the paths with their
sources (post-S13 L6: an image model's parts each with its source) and a "move to" list; the
video VAE slot offers a dropdown whose no-pick choice is the first found; picking the other one says the switch is
pending until the next scene; after that file disappears, the next scene falls back to the first found and the panel
says so.

Skips like ``test_browser_player.py``. ``IATDN_SHOTS_DIR=<folder>`` saves the screenshots.
"""

import importlib.util
from pathlib import Path

from i_am_the_director_now.domain.models_in_use import ModelsContext
from i_am_the_director_now.domain.runtime import GpuSelection, SceneRuntime, identity_hold_options, picks_subset
from i_am_the_director_now.models import picks as model_picks
from i_am_the_director_now.models.resolver import select_bundle
from i_am_the_director_now.persistence.store import MediaRoots, SqliteSceneStore
from i_am_the_director_now.steering.prompts import PromptCatalog

_spec = importlib.util.spec_from_file_location("browser_player", Path(__file__).with_name("test_browser_player.py"))
player = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(player)

pytestmark = player.pytestmark
edge = player.edge
clips = player.clips
expect = player.expect
TIMEOUT = player.TIMEOUT
REPO = Path(__file__).resolve().parents[2]


class ServingRenderer(player.ClipRenderer):
    """The clip renderer plus the GPU client's ``serving`` (the bundle of its last render: the "loaded" report)."""

    def __init__(self, clips_: list[Path]) -> None:
        super().__init__(clips_)
        self.running: str | None = None

    def serving(self) -> str | None:
        return self.running

    def render(self, request, *, timeout_s: float, on_progress=None):  # noqa: ANN001, ANN201
        done = super().render(request, timeout_s=timeout_s, on_progress=on_progress)
        self.running = request.model_bundle_id
        return done


class App(player.App):
    def __init__(self, root: Path, clips_: list[Path]) -> None:
        from tests.unit import imagegen_fakes as fakes
        from tests.unit import test_model_overrides as tmo

        super().__init__(root, clips_)
        self.renderer = ServingRenderer(clips_)
        self.site = tmo.Site(root / "models-clone")
        for name in ("b-vae.safetensors", "A-vae.safetensors"):
            tmo.write_safetensors(self.site.slot("video_vae") / name, tmo.STRUCTURES["video_vae"], fill=len(name))
        fakes.image_slot(self.site.settings.models_overrides_dir)

    def _factory(self, settings) -> SceneRuntime:  # noqa: ANN001
        store = SqliteSceneStore.open(Path(settings.repo_root) / "state.sqlite3", MediaRoots.of(self.media))
        models = self.site.settings

        def stored() -> dict[str, str]:
            return model_picks.normalized(store.load_preferences().get(model_picks.PREFERENCE_KEY))

        def reselect() -> GpuSelection:  # as start_scene_runtime does
            chosen = picks_subset(stored(), "ltx")
            again = select_bundle(models, "ltx", picks=chosen)
            options = identity_hold_options(models, again, frozenset(), chosen)
            return GpuSelection(again.bundle_id, (), options, None, chosen, dict(options.bundles))

        launch = reselect()
        self.launch = launch.bundle_id
        prompts = PromptCatalog.open(settings.config_dir, REPO / "config" / "director.system.default.md")
        self.runtime = SceneRuntime(director=player.FakeDirector(), renderer=self.renderer, media=self.media,
                                    gpu_bundle_id=launch.bundle_id, store=store, reselect=reselect,
                                    prompts=prompts)  # fmt: skip
        self.runtime.models_context = ModelsContext(
            models, frozenset(), stored, lambda p: store.save_preferences({model_picks.PREFERENCE_KEY: p}),
            select_bundle(models, "director", picks={}), None, dict(launch.bundles), launch.bundle_id, dict(launch.picks),
            reselect)  # fmt: skip
        return self.runtime


def _open_models(page):  # noqa: ANN001, ANN202
    page.get_by_test_id("settings-open").click()
    page.get_by_test_id("settings-tab-models").click()  # 2026-11-24: Settings -> Models
    section = page.get_by_test_id("settings-models")
    expect(section.get_by_test_id("model-video_vae")).to_be_visible(timeout=TIMEOUT * 1000)
    section.get_by_test_id("model-video_vae").scroll_into_view_if_needed()
    return section


def test_models_in_use_lists_the_paths_offers_a_pick_and_shows_a_fallback(edge, clips, tmp_path) -> None:  # noqa: ANN001
    with App(tmp_path, clips) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": 1280, "height": 900})
        page.goto(app.base + "/")
        player._upload(page)  # image only: nothing renders until the first direction
        app.published(app.record(lambda r: r.kind == "literal_anchor").revision)
        player._direct(page, "pours the wine")
        app.published(app.record(lambda r: r.instruction == "pours the wine").revision)
        assert app.renderer.running == app.launch

        # The section: paths, sources, the move list; the two VAE overrides make a dropdown (no pick: the first found).
        section = _open_models(page)
        vae = section.get_by_test_id("model-video_vae")
        expect(vae.get_by_test_id("model-video_vae-path")).to_have_text(r".local\models\overrides\video_vae\A-vae.safetensors")
        expect(vae.get_by_test_id("model-video_vae-source")).to_have_text("override")
        expect(section.get_by_test_id("model-transformer-source")).to_have_text("default (downloaded)")
        expect(section.get_by_test_id("models-moves")).to_contain_text(
            r".local\models\overrides\image\qwen-image-edit-2511\lora\qwen-angles")
        image = section.get_by_test_id("model-image-model")
        expect(image.get_by_test_id("model-image-model-source")).to_have_text("override")
        expect(image.get_by_test_id("model-image-model-part-transformer")).to_contain_text(
            r"override .local\models\overrides\image\qwen-image-edit-2511\transformer")
        picker = vae.get_by_test_id("model-video_vae-picker")
        expect(picker.locator("option")).to_have_text(
            ["First found (A-vae.safetensors)", "A-vae.safetensors", "b-vae.safetensors"])
        expect(section.get_by_test_id("models-bundle-video")).to_contain_text("has these files loaded")
        player._shot(page, "u5-01-models-in-use")

        # Pick the other one: planned now, loaded at the next scene.
        picker.select_option("b-vae.safetensors")
        expect(section.get_by_test_id("models-bundle-video")).to_contain_text("pending until the next scene")
        expect(vae.get_by_test_id("model-video_vae-path")).to_have_text(r".local\models\overrides\video_vae\b-vae.safetensors")
        expect(vae).to_contain_text(r"not loaded yet (loaded now: .local\models\overrides\video_vae\A-vae.safetensors)")
        vae.scroll_into_view_if_needed()
        page.wait_for_function("document.getAnimations().length === 0")
        player._shot(page, "u5-02-picked-pending")
        page.get_by_test_id("settings-close").click()

        # The picked file disappears: the next scene falls back to the first found, and the panel says why.
        (app.site.slot("video_vae") / "b-vae.safetensors").unlink()
        page.get_by_role("button", name="Add image").click()
        player._upload(page)
        anchor = app.record(lambda r: r.kind == "literal_anchor" and r.epoch == 2)
        app.published(anchor.revision)
        player._direct(page, "nods slowly")
        app.published(app.record(lambda r: r.instruction == "nods slowly").revision)
        assert app.renderer.running == app.launch  # the first found again: the launch's bundle
        section = _open_models(page)
        vae = section.get_by_test_id("model-video_vae")
        expect(vae.get_by_test_id("model-video_vae-fallback")).to_have_text(
            "Your pick b-vae.safetensors is not usable: A-vae.safetensors is used.")
        expect(vae.get_by_test_id("model-video_vae-notes")).to_contain_text("the picked b-vae.safetensors is not there any more")
        expect(section.get_by_test_id("models-bundle-video")).to_contain_text("has these files loaded")
        vae.scroll_into_view_if_needed()
        page.wait_for_function("document.getAnimations().length === 0")
        player._shot(page, "u5-03-fallback")
        page.close()


def test_an_image_lora_has_a_compact_row_of_switches_per_use(edge, clips, tmp_path) -> None:  # noqa: ANN001
    """Post-S13 L8 (the Owner's decisions of 2026-11-25): an image LoRA is switched per use (reference sheets, Generate,
    Fit, hold stills); a use its model cannot serve is disabled with the reason; the Owner's own klein LoRA is off for
    Fit by default and on for the rest; a click switches one use and leaves the others."""
    from tests.unit import imagegen_fakes as fakes

    with App(tmp_path, clips) as app:
        fakes.klein_lora(app.site.settings.models_overrides_dir / "image" / "flux2-klein-4b" / "lora")
        page = edge.new_page()
        page.set_viewport_size({"width": 1280, "height": 900})
        page.goto(app.base + "/")
        section = _open_models(page)
        row = section.get_by_test_id("model-lora-on:flux2-klein-4b:t2i")
        row.scroll_into_view_if_needed()
        uses = row.get_by_test_id("model-lora-on:flux2-klein-4b:t2i-uses")
        expect(uses.get_by_role("switch")).to_have_text(["Reference sheets: on (default)", "Generate: on (default)",
                                                          "Fit: off (default)", "Hold stills: on (default)"])  # fmt: skip
        fit = row.get_by_test_id("model-lora-on:flux2-klein-4b:t2i-use-fit")
        expect(fit).to_have_attribute("aria-checked", "false")
        angles = section.get_by_test_id("model-lora-on:qwen-image-edit-2511:qwen-angles")
        stills = angles.get_by_test_id("model-lora-on:qwen-image-edit-2511:qwen-angles-use-stills")
        expect(stills).to_be_disabled()
        expect(stills).to_have_text("Hold stills: n/a")
        expect(angles.get_by_test_id("model-lora-on:qwen-image-edit-2511:qwen-angles-use-notes")).to_contain_text(
            "Hold stills: not available: the end-frame hold's stills are made by FLUX.2 [klein] only")
        page.wait_for_function("document.getAnimations().length === 0")
        player._shot(page, "l8-01-lora-uses")
        fit.click()
        expect(fit).to_have_text("Fit: on")
        expect(fit).to_have_attribute("aria-checked", "true")
        expect(row.get_by_test_id("model-lora-on:flux2-klein-4b:t2i-use-sheets")).to_have_text(
            "Reference sheets: on (default)")
        assert app.runtime.model_picks() == {"lora-use:flux2-klein-4b:t2i:fit": "on"}
        page.wait_for_function("document.getAnimations().length === 0")
        player._shot(page, "l8-02-fit-on")
        page.close()
