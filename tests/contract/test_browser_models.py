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
says so. Post-S13 U1 (the Owner's request of 2026-11-25: "the models section is huge and needs to be broken down a
bit"): a sub-tab per model group (keyboard, remembered, ``#settings/models/<group>`` links), compact rows whose paths,
parts and notes wait behind "Details" while refusals stay visible, each LoRA under its model, and the group-wide notes
collapsed under "How models are chosen".

Skips like ``test_browser_player.py``. ``IATDN_SHOTS_DIR=<folder>`` saves the screenshots.
"""

import importlib.util
from pathlib import Path

from i_am_the_director_now.application.models_in_use import ModelsContext
from i_am_the_director_now.application.runtime import GpuSelection, SceneRuntime, identity_hold_options, picks_subset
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


def _open_models(page, group: str = "video"):  # noqa: ANN001, ANN202
    page.get_by_test_id("settings-open").click()
    page.get_by_test_id("settings-tab-models").click()  # 2026-11-24: Settings -> Models
    section = page.get_by_test_id("settings-models")
    section.get_by_test_id(f"models-tab-{group}").click(timeout=TIMEOUT * 1000)  # post-S13 U1: a group's sub-tab
    expect(section.get_by_test_id("models-panel")).to_have_attribute("data-group", group)
    if group == "video":  # post-S13 W39: the video model's choices first, the rest under "More"
        expect(section.get_by_test_id("models-video")).to_be_visible(timeout=TIMEOUT * 1000)
        return section
    first = section.get_by_test_id("models-panel").locator("[data-testid^=model-]").first
    expect(first).to_be_visible(timeout=TIMEOUT * 1000)
    return section


def _more(section):  # noqa: ANN001, ANN202
    """Open the Video tab's "More" (post-S13 W39) when it is there and closed."""
    more = section.get_by_test_id("models-video-more")
    if more.count() and more.get_attribute("open") is None:
        more.locator("summary").first.click()
        expect(more).to_have_attribute("open", "")
    return section


def _details(section, component_id: str):  # noqa: ANN001, ANN202
    """Open a row's "Details" disclosure (post-S13 U1) and return the row."""
    _more(section)
    row = section.get_by_test_id(f"model-{component_id}")
    disclosure = row.get_by_test_id(f"model-{component_id}-details")
    if disclosure.get_attribute("open") is None:
        disclosure.locator("summary").first.click()
    expect(disclosure).to_have_attribute("open", "")
    return row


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
        section = _more(_open_models(page))
        vae = section.get_by_test_id("model-video_vae")
        expect(vae.get_by_test_id("model-video_vae-path")).to_be_hidden()  # post-S13 U1: behind "Details"
        expect(vae.get_by_test_id("model-video_vae-source")).to_have_text("override")
        vae = _details(section, "video_vae")
        expect(vae.get_by_test_id("model-video_vae-path")).to_have_text(r".local\models\overrides\video_vae\A-vae.safetensors")
        expect(vae.get_by_test_id("model-video_vae-path")).to_be_visible()
        expect(section.get_by_test_id("model-transformer-source")).to_have_text("default (downloaded)")
        expect(section.get_by_test_id("models-warning")).to_contain_text("in the old folder layout")
        expect(section.get_by_test_id("models-moves")).to_be_hidden()
        section.get_by_test_id("models-about").locator("summary").click()
        expect(section.get_by_test_id("models-moves")).to_contain_text(
            r".local\models\overrides\image\qwen-image-edit-2511\lora\qwen-angles")
        expect(section.get_by_test_id("models-moves")).to_be_visible()
        section.get_by_test_id("models-about").locator("summary").click()  # closed again
        section.get_by_test_id("models-tab-image").click()
        image = _details(section, "image-model")
        expect(image.get_by_test_id("model-image-model-source")).to_have_text("override")
        expect(image.get_by_test_id("model-image-model-part-transformer")).to_contain_text(
            r"override .local\models\overrides\image\qwen-image-edit-2511\transformer")
        section.get_by_test_id("models-tab-video").click()
        expect(vae.get_by_test_id("model-video_vae-details")).not_to_have_attribute("open", "")  # a new view of the group
        vae = _details(section, "video_vae")
        picker = vae.get_by_test_id("model-video_vae-picker")
        expect(picker.locator("option")).to_have_text(  # W39: "Automatic"; the official file offered last
            ["Automatic: A-vae.safetensors", "A-vae.safetensors", "b-vae.safetensors",
             "ltx-2.5-video-vae-conv-bf16.safetensors"])
        expect(section.get_by_test_id("models-bundle-video")).to_contain_text("has these files loaded")
        player._shot(page, "u5-01-models-in-use")

        # Pick the other one: planned now, loaded at the next scene.
        picker.select_option("b-vae.safetensors")
        expect(section.get_by_test_id("models-bundle-video")).to_contain_text("pending until the next scene")
        expect(vae.get_by_test_id("model-video_vae-path")).to_have_text(r".local\models\overrides\video_vae\b-vae.safetensors")
        expect(vae.get_by_test_id("model-video_vae-loaded")).to_have_text("not loaded yet")
        expect(vae.get_by_test_id("model-video_vae-loaded-now")).to_have_text(
            r"Loaded now: .local\models\overrides\video_vae\A-vae.safetensors")
        # Post-S13 A1: a pending switch is information (the bold sentence), not attention: the tab is not marked.
        expect(section.get_by_test_id("models-tab-video")).not_to_have_attribute("data-attention", "true")
        expect(section.locator(".models-panel .field-error")).to_have_count(0)
        vae.scroll_into_view_if_needed()
        page.wait_for_function("document.getAnimations().length === 0")
        player._shot(page, "u5-02-picked-pending")
        page.get_by_test_id("settings-close").click()

        # The picked file disappears: the next scene falls back to the first found, and the panel says why.
        (app.site.slot("video_vae") / "b-vae.safetensors").unlink()
        page.get_by_role("button", name="New scene").click()  # W6: was "Add image"
        player._upload(page)
        anchor = app.record(lambda r: r.kind == "literal_anchor" and r.epoch == 2)
        app.published(anchor.revision)
        player._direct(page, "nods slowly")
        app.published(app.record(lambda r: r.instruction == "nods slowly").revision)
        assert app.renderer.running == app.launch  # the first found again: the launch's bundle
        section = _more(_open_models(page))
        vae = section.get_by_test_id("model-video_vae")
        expect(vae.get_by_test_id("model-video_vae-fallback")).to_have_text(
            "Your pick b-vae.safetensors is not usable: A-vae.safetensors is used.")
        expect(vae.get_by_test_id("model-video_vae-fallback")).to_be_visible()  # never behind "Details"
        expect(section.get_by_test_id("models-tab-video")).to_have_attribute("data-attention", "true")
        vae = _details(section, "video_vae")
        expect(vae.get_by_test_id("model-video_vae-notes")).to_contain_text("the picked b-vae.safetensors is not there any more")
        expect(section.get_by_test_id("models-bundle-video")).to_contain_text("has these files loaded")
        vae.scroll_into_view_if_needed()
        page.wait_for_function("document.getAnimations().length === 0")
        player._shot(page, "u5-03-fallback")
        page.close()


def test_an_image_lora_has_a_compact_row_of_switches_per_use(edge, clips, tmp_path) -> None:  # noqa: ANN001
    """Post-S13 L8 (the Owner's decisions of 2026-11-25): an image LoRA is switched per use (Generate, Fit, hold
    stills; W37 removed the reference sheets); a use its model cannot serve is disabled with the reason; the Owner's own klein LoRA is off for
    Fit by default and on for the rest; a click switches one use and leaves the others."""
    from tests.unit import imagegen_fakes as fakes

    with App(tmp_path, clips) as app:
        fakes.klein_lora(app.site.settings.models_overrides_dir / "image" / "flux2-klein-4b" / "lora")
        page = edge.new_page()
        page.set_viewport_size({"width": 1280, "height": 900})
        page.goto(app.base + "/")
        section = _open_models(page, "image")
        row = section.get_by_test_id("model-lora-on:flux2-klein-4b:t2i")
        expect(section.get_by_test_id("models-group-image-loose")).to_contain_text("t2i")  # no klein model here
        row.scroll_into_view_if_needed()
        uses = row.get_by_test_id("model-lora-on:flux2-klein-4b:t2i-uses")
        expect(uses.get_by_role("switch")).to_have_text(["Generate: on", "Fit: off", "End pictures: on"])  # W39, W41
        fit = row.get_by_test_id("model-lora-on:flux2-klein-4b:t2i-use-fit")
        expect(fit).to_have_attribute("aria-checked", "false")
        angles = section.get_by_test_id("model-image-model-loras").get_by_test_id(
            "model-lora-on:qwen-image-edit-2511:qwen-angles")  # post-S13 U1: under its model
        stills = angles.get_by_test_id("model-lora-on:qwen-image-edit-2511:qwen-angles-use-stills")
        expect(stills).to_be_disabled()
        expect(stills).to_have_text("End pictures: n/a")
        angles = _details(section, "lora-on:qwen-image-edit-2511:qwen-angles")
        expect(angles.get_by_test_id("model-lora-on:qwen-image-edit-2511:qwen-angles-use-notes")).to_contain_text(
            "End pictures: not available: end pictures are made by FLUX.2 [klein] only")
        page.wait_for_function("document.getAnimations().length === 0")
        player._shot(page, "l8-01-lora-uses")
        fit.click()
        expect(fit).to_have_text("Fit: on")
        expect(fit).to_have_attribute("aria-checked", "true")
        expect(row.get_by_test_id("model-lora-on:flux2-klein-4b:t2i-use-generate")).to_have_text("Generate: on")
        assert app.runtime.model_picks() == {"lora-use:flux2-klein-4b:t2i:fit": "on"}
        page.wait_for_function("document.getAnimations().length === 0")
        player._shot(page, "l8-02-fit-on")
        page.close()


def test_the_models_tab_is_broken_down_by_group(edge, clips, tmp_path) -> None:  # noqa: ANN001
    """Post-S13 U1 (the Owner's request of 2026-11-25: "In the settings, the models section is huge and needs to be
    broken down a bit."): one sub-tab per model group the API returns (keyboard like the main tabs, remembered by this
    browser, ``#settings/models/<group>`` links on load and while open); one group shown at a time; compact rows with
    their paths behind "Details" while what needs attention stays visible; each model's LoRAs under it; the group-wide
    notes collapsed, the old-layout folders still announced by a short line."""
    with App(tmp_path, clips) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": 1280, "height": 900})
        page.goto(app.base + "/")
        page.evaluate("localStorage.removeItem('iatdn.settings.models.group')")
        page.get_by_test_id("settings-open").click()
        page.get_by_test_id("settings-tab-models").click()
        section = page.get_by_test_id("settings-models")

        # The sub-tabs come from the view's groups, the first selected; one group's rows at a time.
        groups = section.get_by_role("tablist", name="Model groups")
        tabs = groups.get_by_role("tab")
        expect(tabs).to_have_text(["Video", "Language", "Image", "Helper models!"], timeout=TIMEOUT * 1000)
        ids = [tabs.nth(i).get_attribute("data-group") for i in range(tabs.count())]
        assert ids == [g["id"] for g in app.runtime.models_in_use()["groups"]]
        expect(tabs.first).to_have_attribute("aria-selected", "true")
        panel = section.get_by_role("tabpanel")
        expect(panel).to_have_attribute("aria-labelledby", "models-tab-video")
        # Post-S13 W39: the Video tab shows the model file first; its parts wait under "More".
        expect(section.get_by_test_id("video-model-file-single")).to_contain_text("LTX-2.5 distilled · official")
        expect(section.get_by_test_id("model-transformer")).to_be_hidden()
        _more(section)
        expect(section.get_by_test_id("model-transformer")).to_be_visible()
        expect(section.get_by_test_id("model-image-model")).to_have_count(0)
        expect(section.get_by_test_id("models-tab-helpers")).to_have_attribute("data-attention", "true")  # not installed
        expect(section.get_by_test_id("models-tab-video")).not_to_have_attribute("data-attention", "true")

        # The group-wide notes: one short line, the lists collapsed.
        expect(section.get_by_test_id("models-warning")).to_have_text(
            "3 model folders are in the old folder layout (used as before): “How models are chosen” says where to move them.")
        expect(section.get_by_test_id("models-about")).not_to_have_attribute("open", "")
        expect(section.get_by_test_id("models-order")).to_be_hidden()

        # Compact rows: name, source, state, loaded, picker at a glance; the path behind "Details".
        transformer = section.get_by_test_id("model-transformer")
        expect(transformer.get_by_test_id("model-transformer-state")).to_have_text("in use")
        expect(transformer.get_by_test_id("model-transformer-path")).to_be_hidden()
        expect(section.get_by_test_id("model-video_vae-picker")).to_be_visible()
        # Post-S13 S1: one row per model; the files of the model in use are its part rows (listed once, with pickers).
        video_model = section.get_by_test_id("model-video-model:ltx-2.5")
        expect(video_model.get_by_test_id("model-video-model:ltx-2.5-used-by")).to_have_text("used by scenes")
        part_rows = video_model.get_by_test_id("model-video-model:ltx-2.5-part-rows")
        expect(part_rows.get_by_test_id("model-transformer")).to_be_visible()
        expect(part_rows.get_by_test_id("model-video_vae-picker")).to_be_visible()
        video_model = _details(section, "video-model:ltx-2.5")
        expect(video_model.get_by_test_id("model-video-model:ltx-2.5-parts")).to_have_count(0)  # not listed twice
        page.wait_for_function("document.getAnimations().length === 0")
        player._shot(page, "s1-02-video-one-row")

        # The keyboard: arrows move selection and focus, wrapping; Home and End; the main tabs stay where they are.
        tabs.first.focus()
        page.keyboard.press("ArrowRight")
        expect(section.get_by_test_id("models-tab-director")).to_be_focused()
        expect(panel).to_have_attribute("data-group", "director")
        expect(section.get_by_test_id("model-model.gguf")).to_be_visible()
        # Post-S13 S1 (the Owner's report of 2026-11-25: "Language model and director model both list and seem to show
        # the same model override"): one row for the director's language model, marked; its two files under it.
        language = section.get_by_test_id("model-language-model:gemma-4-E2B")
        expect(language.get_by_test_id("model-language-model:gemma-4-E2B-used-by")).to_have_text("used by the director")
        expect(language.get_by_test_id("model-language-model:gemma-4-E2B-part-rows").locator(".models-lora-name")).to_have_text(
            ["model", "vision projector (mmproj)"])
        expect(section.get_by_test_id("models-panel").locator(".models-row")).to_have_count(1)
        expect(section.get_by_test_id("models-panel")).not_to_contain_text("Director model")
        expect(section.get_by_test_id("model-model.gguf-loaded")).to_have_text("loaded")
        page.wait_for_function("document.getAnimations().length === 0")
        player._shot(page, "s1-01-language-one-row")
        expect(section.get_by_test_id("models-tab-video")).to_have_attribute("tabindex", "-1")
        page.keyboard.press("End")
        expect(panel).to_have_attribute("data-group", "helpers")
        expect(section.get_by_test_id("models-tab-helpers")).to_be_focused()
        page.keyboard.press("ArrowRight")
        expect(panel).to_have_attribute("data-group", "video")  # wrapped
        page.keyboard.press("ArrowLeft")
        expect(panel).to_have_attribute("data-group", "helpers")
        expect(page.get_by_test_id("settings-panel")).to_have_attribute("data-tab", "models")
        # What needs attention is visible without opening anything.
        duration = section.get_by_test_id("model-duration-head")
        expect(duration.get_by_test_id("model-duration-head-attention")).to_be_visible()
        expect(duration.get_by_test_id("model-duration-head-state")).to_have_text("not installed")
        page.keyboard.press("Home")
        expect(panel).to_have_attribute("data-group", "video")
        page.keyboard.press("ArrowLeft")
        page.keyboard.press("ArrowLeft")
        expect(panel).to_have_attribute("data-group", "image")

        # Each LoRA under its model, one compact line; its details collapsed.
        loras = section.get_by_test_id("model-image-model-loras")
        angles = loras.get_by_test_id("model-lora-on:qwen-image-edit-2511:qwen-angles")
        expect(angles).to_contain_text("Other LoRA qwen-angles")  # W37: no camera-angle role any more
        expect(angles.get_by_role("switch")).to_have_count(3)
        expect(angles.get_by_test_id("model-lora-on:qwen-image-edit-2511:qwen-angles-path")).to_be_hidden()
        page.wait_for_function("document.getAnimations().length === 0")
        player._shot(page, "u1-01-image-group")

        # Remembered by this browser, across a reload; the main tab too.
        page.get_by_test_id("settings-close").click()
        assert page.evaluate("localStorage.getItem('iatdn.settings.models.group')") == "image"
        page.reload()
        page.get_by_test_id("settings-open").click()
        expect(page.get_by_test_id("settings-panel")).to_have_attribute("data-tab", "models")
        expect(section.get_by_test_id("models-panel")).to_have_attribute("data-group", "image")
        page.get_by_test_id("settings-close").click()

        # A deep link on load lands on its group; one followed while the window is open too; Close clears it.
        page.goto(app.base + "/#settings/models/director")
        expect(page.get_by_test_id("settings-panel")).to_have_attribute("data-tab", "models")
        expect(section.get_by_test_id("models-panel")).to_have_attribute("data-group", "director")
        page.evaluate("location.hash = '#settings/models/helpers'")
        expect(section.get_by_test_id("models-panel")).to_have_attribute("data-group", "helpers")
        page.evaluate("location.hash = '#settings/models/nonsense'")  # a group this view does not have: the first
        expect(section.get_by_test_id("models-panel")).to_have_attribute("data-group", "video")
        page.keyboard.press("Escape")
        expect(page.get_by_test_id("settings")).to_have_count(0)
        assert page.evaluate("location.hash") == ""

        # A narrow window: the sub-tabs wrap, nothing scrolls sideways.
        page.set_viewport_size({"width": 360, "height": 700})
        page.get_by_test_id("settings-open").click()
        boxes = [section.get_by_test_id(f"models-tab-{g}").bounding_box() for g in ids]
        assert all(b["x"] >= 0 and b["x"] + b["width"] <= 360 for b in boxes)
        assert page.evaluate("document.documentElement.scrollWidth") <= 360
        page.close()
