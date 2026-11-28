"""Browser contract for the person a reference picture is for, and Face only (the Owner's requests of 2026-11-27).

"The reference images on the main screen don't let you pick a face from multiple people when indicating that it's a
reference for the subject" and "don't have an option for just preserving the face, which would be useful if I don't
want the outfits to bleed into the scene." In headless Edge, with fixture data only (the CC0 two-person composite of
``test_browser_cast.py``, the fictional actor Wren): the reference card shows the picture with a marker on each face and
asks which person it is for; a click picks one (the box shown, the hint gone); the Face only switch turns on; a cast
actor in the scene has the same switch; the next segment's director call gets the person's face crop, marked Face only.

The real app (runtime, coordinator, store, cast library, API, built ``web/dist``) with the browser fakes of
``test_browser_cast_in_scene.py``. Skips like ``test_browser_player.py``. ``IATDN_SHOTS_DIR=<folder>`` saves the
screenshots.
"""

import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location("browser_cast_in_scene",
                                               Path(__file__).with_name("test_browser_cast_in_scene.py"))  # fmt: skip
in_scene = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(in_scene)
cast_ui = in_scene.cast_ui
player = in_scene.player

pytestmark = player.pytestmark
edge = player.edge
clips = player.clips
expect = player.expect
PICK = "Several people: pick the one this is for"


def _references_shot(page, name: str) -> None:
    page.get_by_test_id("references").scroll_into_view_if_needed()
    cast_ui._shot(page, name)


def test_pick_the_person_and_face_only_for_a_picture_and_an_actor(edge, clips, tmp_path) -> None:
    images = cast_ui._images(tmp_path)
    with in_scene.App(tmp_path, clips) as app:
        actor_id = in_scene._wren(app)
        page = edge.new_page()
        page.set_viewport_size({"width": 1400, "height": 1300})
        page.goto(app.base + "/")
        in_scene._director_on(page)
        player._upload(page, "they look up")
        opening = app.published(app.record(lambda r: r.kind == "seeded_opening").revision)
        in_scene._playing(page, opening)

        # A picture of two people: the card shows it with a marker on each face and asks whom it is for.
        page.get_by_test_id("references").locator("summary").click()
        adder = page.get_by_test_id("ref-add")
        adder.get_by_test_id("ref-add-file").set_input_files(str(images["two"]))
        adder.get_by_test_id("ref-add-label").fill("Ann")
        adder.get_by_test_id("ref-add-submit").click()
        item = page.get_by_test_id("ref-item")
        expect(item).to_have_count(1)
        picker = item.get_by_test_id("ref-picker")
        expect(picker).to_have_attribute("data-open", "yes")  # opens by itself while nobody is picked
        expect(picker.get_by_test_id("ref-picker-toggle")).to_have_attribute("aria-expanded", "true")
        expect(item.get_by_test_id("ref-person-line")).to_have_text(PICK)
        markers = picker.get_by_test_id("face-marker")
        expect(markers).to_have_count(2)
        expect(picker.get_by_test_id("cast-box")).to_have_count(0)  # the whole picture until the pick
        expect(item.get_by_test_id("ref-face-only")).to_have_attribute("aria-checked", "false")  # off by default
        _references_shot(page, "w13-01-pick-the-person")

        # The direction is never blocked meanwhile: it uses the whole picture.
        player._direct(page, "Ann waves")
        waved = app.runtime.wait_for_revision(app.record(lambda r: r.instruction == "Ann waves").revision,
                                              player.TIMEOUT)  # fmt: skip
        ann = app.runtime.references()[0]
        assert waved.status == "published" and waved.references["slots"][0]["person"]["face"] is None
        assert app.runtime.director.kwargs[-1]["references"][0].sha256 == ann.sha256

        # Pick the second person: the box shows, the hint goes.
        markers.nth(1).click()
        expect(picker.get_by_test_id("cast-box")).to_have_count(1)
        expect(markers.nth(1)).to_have_attribute("data-chosen", "yes")
        expect(picker).to_have_attribute("data-open", "yes")  # stays open after the pick: the box shows
        expect(item.get_by_test_id("ref-person-line")).to_have_text("Uses person 2 (the box shown)")
        assert app.runtime.references()[0].person.face == 1
        _references_shot(page, "w13-02-person-picked")

        # Face only, on the picture.
        switch = item.get_by_test_id("ref-face-only")
        switch.click()
        expect(switch).to_have_attribute("aria-checked", "true")
        expect(item.get_by_test_id("ref-person-line")).to_have_text("Face & hair: the face and hair are used")
        assert app.runtime.references()[0].face_only is True
        _references_shot(page, "w13-03-face-only-switch")

        # A cast actor in the scene has the same switch.
        page.get_by_test_id("ref-actor").select_option(actor_id)
        page.get_by_test_id("ref-actor-submit").click()
        actor = page.get_by_test_id("ref-actor-item")
        expect(actor).to_have_count(1)
        actor_switch = actor.get_by_test_id("ref-face-only")
        expect(actor_switch).to_have_attribute("aria-checked", "false")
        expect(actor.get_by_test_id("ref-picker")).to_have_count(0)  # an actor's box is chosen in the Cast
        actor_switch.click()
        expect(actor_switch).to_have_attribute("aria-checked", "true")
        expect(actor.get_by_test_id("ref-person-line")).to_have_text("Face & hair: the face and hair are used")
        page.get_by_test_id("ref-cast-part").scroll_into_view_if_needed()
        cast_ui._shot(page, "w13-04-actor-face-only")

        # The next segment: both marked Face only, described from the whole person (W17: the age and build stay; the
        # Face only request and the clothing rule keep the clothes out), held by their face crops.
        player._direct(page, "Ann and Wren smile")
        record = app.runtime.wait_for_revision(app.record(lambda r: r.instruction == "Ann and Wren smile").revision,
                                               player.TIMEOUT)  # fmt: skip
        assert record.status == "published"
        sent = app.runtime.director.kwargs[-1]["references"]
        now = {r.label: r for r in app.runtime.references()}
        assert [(r.label, r.face_only) for r in sent] == [("Ann", True), ("Wren", True)]
        assert {r.label: r.sha256 for r in sent} == {"Ann": now["Ann"].person.person.sha256,
                                                     "Wren": now["Wren"].sha256}  # fmt: skip
        held = app.renderer.requests[-1].references
        assert sorted(r.path for r in held) == sorted((now["Ann"].person.head.path, now["Wren"].person.head.path))
        assert record.references["change"] == "user_supplied"
        page.close()
