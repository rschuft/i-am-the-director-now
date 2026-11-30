"""Browser contract for Face & hair where references are chosen (the Owner: "I can specify Subject for reference images,
but not Face & Hair." and "On the initial scene, it wasn't clear that there was a card.").

In headless Edge, with fixture data only (the generated portrait and the plain picture without a face of
``test_browser_cast.py``, the fictional actor Wren): on the new-scene screen a subject draft has a Face & hair switch
beside its role and a chosen cast actor one beside its name, and the help speaks only of that screen. The scene starts
with the switches as set: the cards show Face & hair on, the opening's director request marks those people Face only
(the API's ``face_only``), the draft whose picture has no face found keeps the switch and says so on its card and in
the panel's summary. During the scene the add row adds a subject with Face & hair on.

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
USED = "Face & hair: the face and hair are used"
NO_FACE = ("No face found, so Face & hair cannot keep just the face: the whole picture is used (draw a box around the "
           "person to narrow it)")  # fmt: skip


def start_with_face_and_hair(page, app, picture: Path, plain: Path | None, *, label: str = "Ann",
                             actor: str | None = "Wren", shots: str = "w30") -> dict:  # fmt: skip
    """The new-scene screen: ``picture`` as the draft ``label`` with Face & hair on, ``plain`` (no face found) as "Cy"
    with it on, the cast actor ``actor`` with it on; start the scene and wait for its opening. Returns what the test
    checks."""
    page.goto(app.base + "/")
    in_scene._director_on(page)
    page.get_by_test_id("seed-file").set_input_files(str(player.IMAGE))
    page.get_by_test_id("seed-prompt").fill("they look up")
    files = [str(picture)] + ([str(plain)] if plain is not None else [])
    page.get_by_test_id("seed-reference-files").set_input_files(files)
    drafts = page.get_by_test_id("draft-item")
    expect(drafts).to_have_count(len(files))
    ann = drafts.nth(0)
    ann.get_by_test_id("draft-label").fill(label)
    switch = ann.get_by_test_id("draft-face-only")
    expect(switch).to_have_text("Face & hair")
    expect(switch).to_have_attribute("aria-checked", "false")  # off by default
    switch.click()
    expect(switch).to_have_attribute("aria-checked", "true")
    if plain is not None:
        cy = drafts.nth(1)
        cy.get_by_test_id("draft-label").fill("Cy")
        cy.get_by_test_id("draft-face-only").click()
        expect(cy.get_by_test_id("draft-face-only")).to_have_attribute("aria-checked", "true")
        # A background has no switch; back to a subject it starts off again.
        cy.locator("select").select_option("background")
        expect(cy.get_by_test_id("draft-face-only")).to_have_count(0)
        cy.locator("select").select_option("subject")
        expect(cy.get_by_test_id("draft-face-only")).to_have_attribute("aria-checked", "false")
        cy.get_by_test_id("draft-face-only").click()
    if actor is not None:  # the cast actor: its switch shows once it is chosen
        item = page.get_by_test_id("seed-actor-item").filter(has_text=actor)
        expect(item.get_by_test_id("seed-actor-face-only")).to_have_count(0)
        item.get_by_test_id("seed-actor").click()
        item.get_by_test_id("seed-actor-face-only").click()
        expect(item.get_by_test_id("seed-actor-face-only")).to_have_attribute("aria-checked", "true")
    # The help speaks of this screen only (no card promised).
    more = page.get_by_test_id("seed-references-more")
    more.locator("summary").click()
    expect(more).to_contain_text("Face & hair on a person keeps just their face and hair, not their clothes.")
    assert "card" not in more.inner_text() and "Face only" not in page.get_by_test_id("seed-panel").inner_text()
    page.get_by_test_id("seed-panel").scroll_into_view_if_needed()
    cast_ui._shot(page, f"{shots}-01-new-scene-face-and-hair")

    page.get_by_test_id("seed-start").click()
    opening = app.record(lambda r: r.kind == "seeded_opening")
    in_scene._playing(page, app.published(opening.revision))
    record = app.runtime.wait_for_revision(opening.revision, player.TIMEOUT)
    sent = next(kw for kw in app.runtime.director.kwargs if kw.get("references"))["references"]
    return {"record": record, "sent": sent}


def test_face_and_hair_is_chosen_with_the_references_of_a_new_scene_and_when_adding(edge, clips, tmp_path) -> None:
    images = cast_ui._images(tmp_path)
    with in_scene.App(tmp_path, clips) as app:
        wren = in_scene._wren(app)
        page = edge.new_page()
        page.set_viewport_size({"width": 1400, "height": 1500})
        done = start_with_face_and_hair(page, app, images["portrait"], images["plain"])

        # The director's opening request: every person marked Face only, as the switches were set.
        assert [(r.label, r.face_only) for r in done["sent"]] == [("Ann", True), ("Cy", True), ("Wren", True)]
        refs_now = {r.label: r for r in app.runtime.references()}
        assert all(r.face_only for r in refs_now.values()) and refs_now["Wren"].actor_id == wren
        slots = done["record"].references["slots"]
        assert [s.get("face_only") is not None for s in slots] == [True, True, True]
        assert slots[0]["face_only"]["sha256"] == refs_now["Ann"].person.head.sha256
        assert slots[1]["face_only"] == {"box": None, "sha256": None}  # Cy: no face found, the switch kept

        # The cards: the switch named Face & hair, on; Cy's says plainly that no face was found, so does the summary.
        panel = page.get_by_test_id("references")
        expect(panel.locator("summary")).to_contain_text("Cy (Face & hair: no face found)")
        panel.locator("summary").click()
        items = page.get_by_test_id("ref-item")
        expect(items).to_have_count(2)
        ann, cy = items.nth(0), items.nth(1)
        expect(ann.get_by_test_id("ref-face-only")).to_have_text("Face & hair")
        expect(ann.get_by_test_id("ref-face-only")).to_have_attribute("aria-checked", "true")
        expect(ann.get_by_test_id("ref-person-line")).to_have_text(USED)
        expect(cy.get_by_test_id("ref-face-only")).to_have_attribute("aria-checked", "true")
        expect(cy.get_by_test_id("ref-person-line")).to_have_text(NO_FACE)
        expect(cy.get_by_test_id("ref-person-line")).to_have_attribute("role", "status")
        actor = page.get_by_test_id("ref-actor-item")
        expect(actor.get_by_test_id("ref-face-only")).to_have_attribute("aria-checked", "true")
        expect(actor.get_by_test_id("ref-person-line")).to_have_text(USED)
        assert "Face only" not in panel.inner_text()
        panel.scroll_into_view_if_needed()
        cast_ui._shot(page, "w30-02-started-with-face-and-hair")

        # During the scene: the add row adds a subject with Face & hair on (the card's switch, on at once).
        adder = page.get_by_test_id("ref-add")
        adder.get_by_test_id("ref-add-file").set_input_files(str(images["portrait"]))
        adder.get_by_test_id("ref-add-label").fill("Dee")
        add_switch = adder.get_by_test_id("ref-add-face-only")
        expect(add_switch).to_have_text("Face & hair")
        add_switch.click()
        expect(add_switch).to_have_attribute("aria-checked", "true")
        adder.scroll_into_view_if_needed()
        cast_ui._shot(page, "w30-03-add-row-face-and-hair")
        adder.get_by_test_id("ref-add-submit").click()
        expect(items).to_have_count(3)
        dee = items.nth(2)
        expect(dee.get_by_test_id("ref-face-only")).to_have_attribute("aria-checked", "true")
        expect(add_switch).to_have_attribute("aria-checked", "false")  # the row is ready for the next one
        assert app.runtime.references()[-1].label == "Dee" and app.runtime.references()[-1].face_only is True
        player._direct(page, "Dee waves")
        waved = app.runtime.wait_for_revision(app.record(lambda r: r.instruction == "Dee waves").revision,
                                              player.TIMEOUT)  # fmt: skip
        assert waved.status == "published"
        assert app.runtime.director.kwargs[-1]["references"][-1].label == "Dee"
        assert app.runtime.director.kwargs[-1]["references"][-1].face_only is True
        page.get_by_test_id("ref-photos-part").scroll_into_view_if_needed()
        cast_ui._shot(page, "w30-04-added-with-face-and-hair")
        page.close()
