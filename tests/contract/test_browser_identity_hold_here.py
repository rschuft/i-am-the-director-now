"""Browser contract for identity hold switched where the references are, and the add row's chosen picture (the
Owner's requests of 2026-11-28: "I should be able to enable identity hold from the references section on the main
screen. Adding an image to the references is weird. It asks if I want to add the image after choosing it, but doesn't
show what I've chosen.").

In headless Edge, with fixture data only: the References panel of the scene and the new scene's references carry
identity hold's switch, the same preference as Settings' (a change in one shows in the other without a reload) that
applies from the next segment (the next render's request carries the reference adapter); where it cannot be used now
the new scene's switch says why in Settings' words; a picture chosen in the add row shows its thumbnail and file name
before Add (a reduced picture's note beside it), with Choose another and Cancel.

The real app (runtime, coordinator, store, cast library, API, built ``web/dist``) with the browser fakes of
``test_browser_starting_faces.py`` (a fixture reference adapter, no model file). Skips like ``test_browser_player.py``.
``IATDN_SHOTS_DIR=<folder>`` saves the screenshots.
"""

import importlib.util
from pathlib import Path

from PIL import Image

from i_am_the_director_now.steering.prompts import PromptCatalog

_spec = importlib.util.spec_from_file_location("browser_starting_faces",
                                               Path(__file__).with_name("test_browser_starting_faces.py"))  # fmt: skip
faces = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(faces)
in_scene = faces.in_scene
cast_ui = faces.cast_ui
player = faces.player

pytestmark = player.pytestmark
edge = player.edge
clips = player.clips
expect = player.expect
REPO = Path(__file__).resolve().parents[2]


class App(faces.App):
    """The starting-faces app (identity hold can run) with the editable prompts, so Settings opens."""

    def _factory(self, settings):  # noqa: ANN001, ANN202
        runtime = super()._factory(settings)
        runtime.prompts = PromptCatalog.open(settings.config_dir, REPO / "config" / "director.system.default.md")
        return runtime


class PlainApp(in_scene.App):
    """No reference adapter: identity hold cannot be used now."""

    def _factory(self, settings):  # noqa: ANN001, ANN202
        runtime = super()._factory(settings)
        runtime.prompts = PromptCatalog.open(settings.config_dir, REPO / "config" / "director.system.default.md")
        return runtime


def _checked(page, test_id: str, on: bool) -> None:
    expect(page.get_by_test_id(test_id)).to_have_attribute("aria-checked", "true" if on else "false")


def _settings_switch(page, on: bool) -> None:
    """Settings → Identity and look shows identity hold ``on`` (it reads the server when it opens)."""
    page.get_by_test_id("settings-open").click()
    page.get_by_test_id("settings-tab-identity").click()
    _checked(page, "identity-hold-switch", on)


def _big_picture(tmp_path: Path) -> Path:
    """A gradient picture larger than the reference size: the page reduces it and says so."""
    path = tmp_path / "wide-hall.png"
    Image.linear_gradient("L").resize((3000, 2000)).convert("RGB").save(path)
    return path


def choose_then_cancel(page, first: Path, second: Path) -> None:
    """The add row shows the picture chosen before Add; Choose another swaps it, Cancel empties the row."""
    adder = page.get_by_test_id("ref-add")
    before = page.get_by_test_id("ref-item").count()
    expect(adder.get_by_test_id("ref-add-chosen")).to_have_count(0)
    expect(adder.get_by_test_id("ref-add-submit")).to_be_disabled()
    adder.get_by_test_id("ref-add-file").set_input_files(str(first))
    thumb = adder.get_by_test_id("ref-add-thumb").locator("img")
    expect(thumb).to_have_count(1)
    page.wait_for_function("img => img.complete && img.naturalWidth > 0", arg=thumb.element_handle(),
                           timeout=player.UI_MS)  # fmt: skip
    expect(adder.get_by_test_id("ref-add-name")).to_have_text(first.name)
    expect(adder.get_by_test_id("ref-add-choose")).to_have_text("Choose another")
    expect(adder.get_by_test_id("ref-add-submit")).to_be_enabled()
    assert page.get_by_test_id("ref-item").count() == before  # nothing added yet
    cast_ui._shot(page, f"w32-02-chosen-{first.stem}")

    adder.get_by_test_id("ref-add-file").set_input_files(str(second))  # Choose another
    expect(adder.get_by_test_id("ref-add-name")).to_have_text(second.name)
    page.wait_for_function("img => img.complete && img.naturalWidth > 0",
                           arg=adder.get_by_test_id("ref-add-thumb").locator("img").element_handle(),
                           timeout=player.UI_MS)  # fmt: skip
    cast_ui._shot(page, f"w32-03-chosen-another-{second.stem}")
    adder.get_by_test_id("ref-add-cancel").click()
    expect(adder.get_by_test_id("ref-add-chosen")).to_have_count(0)
    expect(adder.get_by_test_id("ref-add-cancel")).to_have_count(0)
    expect(adder.get_by_test_id("ref-add-reduced")).to_have_count(0)
    expect(adder.get_by_test_id("ref-add-submit")).to_be_disabled()
    expect(adder.get_by_test_id("ref-add-choose")).to_have_text("Choose image")
    assert page.get_by_test_id("ref-item").count() == before

    adder.get_by_test_id("ref-add-file").set_input_files(str(first))  # the same file again after Cancel
    expect(adder.get_by_test_id("ref-add-name")).to_have_text(first.name)
    adder.get_by_test_id("ref-add-label").fill("Guest")
    adder.get_by_test_id("ref-add-submit").click()
    expect(page.get_by_test_id("ref-item")).to_have_count(before + 1)
    expect(adder.get_by_test_id("ref-add-chosen")).to_have_count(0)


def test_identity_hold_in_the_references_is_settings_switch(edge, clips, tmp_path) -> None:
    with App(tmp_path, clips) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": 1400, "height": 1300})
        page.goto(app.base + "/")
        # The new scene's references: the switch, off, with Settings' note.
        _checked(page, "seed-identity-hold-switch", False)
        expect(page.get_by_test_id("seed-identity-hold-note")).to_have_text(
            "Off: the reference images only feed the scene's description. On, they also guide every render.")
        in_scene._director_on(page)
        player._upload(page)  # image only: A0 is the upload, nothing renders
        app.published(app.record(lambda r: r.kind == "literal_anchor").revision)

        # The scene's References: switched on here, Settings shows it on.
        page.get_by_test_id("references").locator("summary").click()
        _checked(page, "ref-identity-hold-switch", False)
        expect(page.get_by_test_id("references-status")).to_contain_text("Identity hold is off")
        page.get_by_test_id("ref-identity-hold-switch").click()
        _checked(page, "ref-identity-hold-switch", True)
        expect(page.get_by_test_id("references-status")).to_contain_text("Identity hold is on")
        assert app.runtime.identity_hold_view()["enabled"] is True
        cast_ui._shot(page, "w32-01-references-identity-hold-on")
        _settings_switch(page, on=True)
        # Switched off in Settings: the References panel shows it off once Settings closes.
        page.get_by_test_id("identity-hold-switch").click()
        _checked(page, "identity-hold-switch", False)
        page.get_by_test_id("settings-close").click()
        _checked(page, "ref-identity-hold-switch", False)
        expect(page.get_by_test_id("references-status")).to_contain_text("Identity hold is off")
        assert app.runtime.identity_hold_view()["enabled"] is False

        # Off: the next segment renders without the adapter; switched on here: the one after carries it.
        player._direct(page, "she looks around")
        app.published(app.record(lambda r: r.instruction == "she looks around").revision)
        assert app.renderer.requests[-1].reference_adapter is None
        page.get_by_test_id("ref-identity-hold-switch").click()
        _checked(page, "ref-identity-hold-switch", True)
        player._direct(page, "she smiles")
        app.published(app.record(lambda r: r.instruction == "she smiles").revision)
        sent = app.renderer.requests[-1]
        assert sent.reference_adapter is not None and sent.reference_adapter.id == faces.ADAPTER.id
        assert sent.references

        # The new scene's switch (while the scene runs) is the same preference too.
        page.get_by_test_id("seed-toggle").click()
        _checked(page, "seed-identity-hold-switch", True)
        expect(page.get_by_test_id("seed-hold")).to_have_text("New scene: preserve styling off")
        if page.get_by_test_id("direction-hold").count():
            expect(page.get_by_test_id("direction-hold")).to_contain_text("Preserve styling o")
        page.get_by_test_id("seed-identity-hold-switch").click()
        _checked(page, "seed-identity-hold-switch", False)
        _checked(page, "ref-identity-hold-switch", False)
        assert app.runtime.identity_hold_view()["enabled"] is False
        page.get_by_test_id("seed-cancel").click()

        # The add row shows the picture chosen; a reduced one says so beside it.
        big = _big_picture(tmp_path)
        page.get_by_test_id("ref-add").get_by_test_id("ref-add-file").set_input_files(str(big))
        expect(page.get_by_test_id("ref-add-name")).to_have_text(big.name)
        expect(page.get_by_test_id("ref-add-reduced")).to_contain_text("Reduced from 3000×2000")
        cast_ui._shot(page, "w32-04-chosen-reduced")
        page.get_by_test_id("ref-add-cancel").click()
        choose_then_cancel(page, cast_ui.PORTRAIT, cast_ui.TABLE)
        page.close()


def test_the_new_scene_switch_says_why_it_cannot_be_used_in_settings_words(edge, clips, tmp_path) -> None:
    with PlainApp(tmp_path, clips) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": 1400, "height": 1000})
        page.goto(app.base + "/")
        note = page.get_by_test_id("seed-identity-hold-note")
        expect(note).to_contain_text("Unavailable: ")
        said = note.inner_text()
        page.get_by_test_id("seed-identity-hold").scroll_into_view_if_needed()
        cast_ui._shot(page, "w32-05-new-scene-unavailable")
        _settings_switch(page, on=False)
        expect(page.get_by_test_id("identity-hold-note")).to_have_text(said)
        assert app.runtime.identity_hold_view()["available"] is False
        page.close()
