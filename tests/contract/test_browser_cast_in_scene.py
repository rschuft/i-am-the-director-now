"""Browser contract for the References area's two parts (R1, the Owner's decision of 2026-11-25), in headless Edge.

"I think the Cast needs to be added separately from reference images so they probably don't need to pick a Lora if I
can also add them from the Cast." The References area shows "Cast in this scene" (the actors, each with its LoRA
read-only) and "Reference images" (loose photos, no LoRA choice) over one set with one shared limit.

It reproduces the Owner's report with fixture data only (the generated fixture photos, a fictional actor "Wren" and a
fixture identity LoRA, no model files): with four unnamed subject photos (four people) every actor was a disabled
option with no reason, and he could neither click nor keyboard-select it. Now the picker says why; after one photo is
removed the actor is picked by keyboard and by click, added, and the scene keeps playing and renders with the actor's
LoRA trigger. The real app (runtime, coordinator, store, cast library, API, built ``web/dist``) with the browser fakes
of ``test_browser_cast.py``.

Skips like ``test_browser_player.py``. ``IATDN_SHOTS_DIR=<folder>`` saves the screenshots.
"""

import importlib.util
from pathlib import Path

from i_am_the_director_now.cast.library import CastLibrary
from i_am_the_director_now.application.runtime import SceneRuntime
from i_am_the_director_now.domain.types import IdentityLora
from i_am_the_director_now.persistence.store import MediaRoots, SqliteSceneStore
from i_am_the_director_now.settings import Settings

_spec = importlib.util.spec_from_file_location("browser_cast", Path(__file__).with_name("test_browser_cast.py"))
cast_ui = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cast_ui)
player = cast_ui.player
_spec = importlib.util.spec_from_file_location("browser_references", Path(__file__).with_name("test_browser_references.py"))
references = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(references)

pytestmark = player.pytestmark
edge = player.edge
clips = player.clips
expect = player.expect
WREN_LORA = IdentityLora("wren-v1", "wrnq person", "7" * 64, 0.8)  # a fixture LoRA: no file, never on the GPU
PEOPLE_REASON = ("This scene already has 4 people. Unnamed photos each count as a person; photos with the same name "
                 "are one person. Remove or rename one to add an actor.")  # fmt: skip


class App(cast_ui.App):
    def _factory(self, settings: Settings) -> SceneRuntime:
        store = SqliteSceneStore.open(self.cast_root.parent / "state.sqlite3", MediaRoots.of(self.media, self.cast_root))
        cast = CastLibrary(self.cast_root, store, detector=cast_ui._detector(), captioner=self.captioner)
        self.runtime = SceneRuntime(director=references.RefDirector(), renderer=self.renderer, media=self.media,
                                    gpu_bundle_id=player.GPU, store=store, identity_loras=(WREN_LORA,), cast=cast)  # fmt: skip
        return self.runtime


def _wren(app) -> str:
    """The fictional actor Wren: one cropped fixture photo (boxed without a click) and the fixture LoRA bound."""
    library = app.runtime.cast
    actor_id = library.create_actor("Wren")["actor_id"]
    library.add_photo(actor_id, cast_ui.PORTRAIT)
    library.wait_captions(player.TIMEOUT)
    view = library.update_actor(actor_id, lora=WREN_LORA.id, loaded=[WREN_LORA.id])
    assert view["ready"] == 1 and view["lora_id"] == WREN_LORA.id
    return actor_id


def _playing(page, bundle: str) -> None:
    player._wait_playing(page, bundle)
    page.wait_for_function("() => { const v = document.querySelector('[data-testid=scene-video]'); return v && !v.paused; }",
                           timeout=player.UI_MS)  # fmt: skip


def _director_on(page) -> None:
    switch = page.locator("[data-testid=director-switch], [data-testid=seed-director-switch]").first  # W6: one on screen
    if switch.get_attribute("aria-checked") != "true":
        switch.click()
    expect(switch).to_have_attribute("aria-checked", "true")


def _add_unnamed(page, image: Path, count: int) -> None:
    adder = page.get_by_test_id("ref-add")
    adder.get_by_test_id("ref-add-file").set_input_files(str(image))
    expect(adder.locator("select")).to_have_value("subject")
    adder.get_by_test_id("ref-add-submit").click()
    expect(page.get_by_test_id("ref-item")).to_have_count(count)


def test_four_unnamed_photos_then_an_actor_by_keyboard_and_click(edge, clips, tmp_path) -> None:
    images = cast_ui._images(tmp_path)
    with App(tmp_path, clips) as app:
        actor_id = _wren(app)
        page = edge.new_page()
        page.set_viewport_size({"width": 1400, "height": 1100})
        page.goto(app.base + "/")
        _director_on(page)
        player._upload(page, "they look up")
        opening = app.published(app.record(lambda r: r.kind == "seeded_opening").revision)
        _playing(page, opening)

        # The Owner's case: four unnamed subject photos are four people ("Person 1".."Person 4").
        page.get_by_test_id("references").locator("summary").click()
        expect(page.get_by_test_id("ref-cast-part")).to_contain_text("Cast in this scene")
        expect(page.get_by_test_id("ref-photos-part")).to_contain_text("Reference images")
        for n, image in enumerate((images["portrait"], images["plain"], cast_ui.TABLE, images["two"]), 1):
            _add_unnamed(page, image, n)
        assert [r.label for r in app.runtime.references()] == ["Person 1", "Person 2", "Person 3", "Person 4"]
        expect(page.get_by_test_id("references-limits")).to_have_text(
            "4 of 5 references · 4 of 4 people (cast and photos together)")
        # The picker says why, in plain words; no disabled choice without a reason (no choice at all here).
        expect(page.get_by_test_id("ref-actor-reason")).to_have_text(PEOPLE_REASON)
        expect(page.get_by_test_id("ref-actor-reason")).to_be_visible()
        expect(page.get_by_test_id("ref-actor")).to_have_count(0)
        expect(page.locator("[data-testid=references] option[disabled]")).to_have_count(0)
        expect(page.get_by_test_id("ref-add-reason")).to_have_text(
            "This scene already has 4 people. Unnamed photos each count as a person; photos with the same name are one "
            "person. Name this photo like one of them, or remove or rename one.")
        expect(page.get_by_test_id("ref-lora")).to_have_count(0)  # R1: a photo never picks a LoRA
        page.get_by_test_id("ref-cast-part").scroll_into_view_if_needed()
        cast_ui._shot(page, "r1-01-owners-case-reason")

        # Remove one photo: Wren can be chosen, first by keyboard, then by click.
        page.get_by_test_id("ref-item").nth(3).get_by_test_id("ref-remove").click()
        expect(page.get_by_test_id("ref-item")).to_have_count(3)
        expect(page.get_by_test_id("ref-actor-reason")).to_have_count(0)
        picker = page.get_by_test_id("ref-actor")
        expect(picker).to_be_enabled()
        option = picker.locator(f"option[value='{actor_id}']")
        expect(option).to_have_text("Wren · LoRA wren-v1")
        expect(option).to_be_enabled()
        picker.focus()
        page.keyboard.press("ArrowDown")
        expect(picker).to_have_value(actor_id)
        expect(page.get_by_test_id("ref-actor-submit")).to_be_enabled()
        picker.select_option("")
        expect(picker).to_have_value("")
        picker.click()  # a real click reaches it (enabled, on screen, not covered)
        picker.select_option(label="Wren · LoRA wren-v1")
        expect(picker).to_have_value(actor_id)
        cast_ui._shot(page, "r1-02-actor-choosable")
        submit = page.get_by_test_id("ref-actor-submit")
        submit.focus()
        page.keyboard.press("Enter")

        # Wren is in the cast part with the actor's LoRA (read-only) and angles; the photos stay in their part.
        actor_row = page.get_by_test_id("ref-actor-item")
        expect(actor_row).to_have_count(1)
        expect(actor_row.get_by_test_id("ref-actor-name")).to_have_text("Wren")
        expect(actor_row.get_by_test_id("ref-actor-lora")).to_have_text("LoRA wren-v1 · trigger “wrnq person”")
        expect(actor_row.get_by_test_id("ref-actor-angles")).to_have_text("1 angle")
        expect(actor_row.locator("select")).to_have_count(0)
        expect(page.get_by_test_id("ref-item")).to_have_count(3)
        expect(page.get_by_test_id("references-count")).to_have_text("4/5")
        expect(page.get_by_test_id("references-limits")).to_have_text(
            "4 of 5 references · 4 of 4 people (cast and photos together)")
        expect(page.get_by_test_id("ref-add-actor-note")).to_have_text("Every actor with a cropped photo is already in this scene.")
        refs = app.runtime.references()
        wren = next(r for r in refs if r.actor_id == actor_id)
        assert (wren.label, wren.lora_id, wren.role) == ("Wren", "wren-v1", "subject")
        assert [r.lora_id for r in refs if r.actor_id is None] == [None, None, None]
        page.get_by_test_id("ref-cast-part").scroll_into_view_if_needed()
        cast_ui._shot(page, "r1-03-actor-added")

        # The next segment renders with Wren and the actor's LoRA trigger, and the scene keeps playing.
        player._direct(page, "Wren waves")
        record = app.record(lambda r: r.instruction == "Wren waves")
        bundle = app.published(record.revision)
        done = app.runtime.wait_for_revision(record.revision, player.TIMEOUT)
        slot = next(s for s in done.references["slots"] if s.get("actor_id") == actor_id)
        assert slot["lora"]["id"] == "wren-v1" and slot["lora"]["status"] == "bound"
        assert "Wren (wrnq person) waves" in app.renderer.requests[-1].prompt
        _playing(page, bundle)
        cast_ui._shot(page, "r1-04-scene-playing-with-actor")
        page.close()


def test_full_scene_says_why_for_both_pickers(edge, clips, tmp_path) -> None:
    """Five references (cast and photos together): the actor picker and Add photo each give the reason."""
    images = cast_ui._images(tmp_path)
    with App(tmp_path, clips) as app:
        _wren(app)
        page = edge.new_page()
        page.set_viewport_size({"width": 1400, "height": 1100})
        page.goto(app.base + "/")
        player._upload(page, "they look up")
        app.published(app.record(lambda r: r.kind == "seeded_opening").revision)
        page.get_by_test_id("references").locator("summary").click()
        adder = page.get_by_test_id("ref-add")
        for n, label in enumerate(("Ann", "Ann", "Ann", "Bo", "Bo"), 1):  # five photos, two people
            adder.get_by_test_id("ref-add-file").set_input_files(str(images["portrait"]))
            adder.get_by_test_id("ref-add-label").fill(label)
            adder.get_by_test_id("ref-add-submit").click()
            expect(page.get_by_test_id("ref-item")).to_have_count(n)
        expect(page.get_by_test_id("ref-actor-reason")).to_have_text(
            "This scene already has 5 references (cast and photos together). Remove one to add an actor.")
        expect(page.get_by_test_id("ref-add-reason")).to_have_text(
            "This scene already has 5 references (cast and photos together). Remove one to add a photo.")
        expect(page.get_by_test_id("references-count")).to_have_text("5/5")
        expect(page.locator("[data-testid=references] option[disabled]")).to_have_count(0)
        cast_ui._shot(page, "r1-05-full-scene-reasons")
        page.close()
