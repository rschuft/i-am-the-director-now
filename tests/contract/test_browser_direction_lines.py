"""Browser contract of the direction box's quick lines (W20), in headless Edge.

The Owner (2026-11-27): "Camera motion is another operation like cast member placement"; "The camera directions could
inject into the prompt input box so they work with director or without, right?"; "Probably need a multi-line input
box to let the insertion happen on its own line without deleting existing content."

The direction box takes several lines (Shift+Enter; Enter sends, never while an input method composes) and grows with
them. The Camera menu adds its sentence on its own line at the end, the focus and caret in the box. Adding an actor to
"Cast in this scene" adds "<Name> walks into the scene.", removing it "<Name> leaves the scene."; the opposite change
before a send takes the earlier line back out only while it is exactly as added. Nothing is sent by a pick or a cast
change, and loading the page adds nothing. The record keeps the words with their line breaks; with the director off
LTX gets them as one paragraph, with it on the director gets them verbatim.

Fixture data only: the generated fixture photos and the fictional actor "Wren" of ``test_browser_cast_in_scene.py``, whose
real app (runtime, coordinator, store, cast library, API, built ``web/dist``) and fakes it uses. Skips like
``test_browser_player.py``. ``IATDN_SHOTS_DIR=<folder>`` saves the screenshots.
"""

import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location("browser_cast_in_scene", Path(__file__).with_name("test_browser_cast_in_scene.py"))
in_scene = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(in_scene)
cast_ui = in_scene.cast_ui
player = in_scene.player

pytestmark = player.pytestmark
edge = player.edge
clips = player.clips
expect = player.expect
UI_MS = player.UI_MS


def _director(page, on: bool) -> None:
    switch = page.locator("[data-testid=director-switch], [data-testid=seed-director-switch]").first
    if (switch.get_attribute("aria-checked") == "true") != on:
        switch.click()
    expect(switch).to_have_attribute("aria-checked", "true" if on else "false")


def _scene(app, page, director: bool) -> None:
    page.set_viewport_size({"width": 1400, "height": 1100})
    page.goto(app.base + "/")
    _director(page, director)
    player._upload(page)  # an image-only scene: A0 is the upload
    app.published(app.record(lambda r: r.kind == "literal_anchor").revision)
    expect(page.get_by_test_id("direction")).to_be_enabled(timeout=UI_MS)


def _caret_at_end(box) -> bool:
    return box.evaluate("(el) => el.selectionStart === el.value.length && el.selectionEnd === el.value.length")


def _instructions(app) -> list[str]:
    return [r.instruction for r in app.runtime.snapshot().records if r.kind == "continuation"]


def test_several_lines_enter_shift_enter_and_the_camera_menu(edge, clips, tmp_path) -> None:
    with in_scene.App(tmp_path, clips) as app:
        page = edge.new_page()
        _scene(app, page, False)
        box = page.get_by_test_id("direction")
        one_line = box.evaluate("(el) => el.offsetHeight")

        # Shift+Enter starts a new line; nothing is sent.
        box.click()
        page.keyboard.type("Wren looks up")
        page.keyboard.press("Shift+Enter")
        page.keyboard.type("she smiles")
        expect(box).to_have_value("Wren looks up\nshe smiles")
        assert box.evaluate("(el) => el.offsetHeight") > one_line  # the box grew with its second line

        # Two camera picks: two lines at the end, in order; the menu is back on its placeholder; focus and caret in the box.
        camera = page.get_by_test_id("camera-move")
        expect(camera.locator("option").first).to_have_text("Camera…")
        camera.select_option("push-in")
        expect(box).to_have_value("Wren looks up\nshe smiles\nThe camera slowly pushes in.")
        expect(camera).to_have_value("")
        expect(box).to_be_focused()
        assert _caret_at_end(box)
        camera.select_option("pan-left")
        typed = ("Wren looks up\nshe smiles\nThe camera slowly pushes in.\n"
                 "The camera pans left, sweeping sideways across the scene.")
        expect(box).to_have_value(typed)
        expect(camera).to_have_value("")
        expect(box).to_be_focused()
        assert _caret_at_end(box)
        assert _instructions(app) == []  # a pick never sends
        cast_ui._shot(page, "w20-01-camera-lines")

        # Enter while an input method composes does not send (the words stay and are sent by the next Enter).
        box.evaluate("(el) => el.dispatchEvent(new KeyboardEvent('keydown', {key: 'Enter', isComposing: true, bubbles: true}))")
        expect(box).to_have_value(typed)
        page.keyboard.type(" now")
        typed += " now"
        box.press("Enter")
        expect(box).to_have_value("", timeout=UI_MS)
        record = app.record(lambda r: r.kind == "continuation")
        assert record.instruction == typed  # the record keeps the line breaks
        app.published(record.revision)
        # Director off: LTX gets one paragraph (single spaces, a period only where a line lacked one).
        assert app.renderer.requests[-1].prompt == (
            "Wren looks up. she smiles. The camera slowly pushes in. "
            "The camera pans left, sweeping sideways across the scene. now")
        assert _instructions(app) == [typed]

        # Director on: the director gets the words verbatim, line breaks kept.
        _director(page, True)
        camera.select_option("still")
        page.keyboard.press("Shift+Enter")
        page.keyboard.type("Wren nods")
        expect(box).to_have_value("The camera stays still.\nWren nods")
        page.get_by_test_id("direct-submit").click()
        expect(box).to_have_value("", timeout=UI_MS)
        second = app.record(lambda r: r.instruction == "The camera stays still.\nWren nods")
        app.published(second.revision)
        assert app.renderer.requests[-1].prompt == "Test prompt for: The camera stays still.\nWren nods."
        page.get_by_test_id("history").locator("summary").first.click()
        shown = page.get_by_test_id("history").locator(f".history-item[data-revision='{second.revision}'] .history-instruction")
        expect(shown).to_be_visible(timeout=UI_MS)
        assert shown.evaluate("(el) => el.innerText") == "“The camera stays still.\nWren nods”"  # its lines as sent
        page.close()


def test_a_cast_change_adds_its_line_and_the_opposite_change_takes_it_back(edge, clips, tmp_path) -> None:
    with in_scene.App(tmp_path, clips) as app:
        actor_id = in_scene._wren(app)
        page = edge.new_page()
        _scene(app, page, False)
        box = page.get_by_test_id("direction")
        box.fill("she waves")
        page.get_by_test_id("references").locator("summary").click()

        def add() -> None:
            page.get_by_test_id("ref-actor").select_option(actor_id)
            page.get_by_test_id("ref-actor-submit").click()
            expect(page.get_by_test_id("ref-actor-item")).to_have_count(1, timeout=UI_MS)

        def remove() -> None:
            page.get_by_test_id("ref-actor-item").get_by_test_id("ref-remove").click()
            expect(page.get_by_test_id("ref-actor-item")).to_have_count(0, timeout=UI_MS)

        # In: the line goes on its own line at the end; the references change as before (Wren's LoRA comes along).
        add()
        expect(box).to_have_value("she waves\nWren walks into the scene.")
        expect(box).to_be_focused()
        assert _caret_at_end(box)
        wren = next(r for r in app.runtime.references() if r.actor_id == actor_id)
        assert (wren.label, wren.lora_id) == ("Wren", "wren-v1")
        cast_ui._shot(page, "w20-02-cast-in")
        # Out before a send: the line it added comes back out.
        remove()
        expect(box).to_have_value("she waves")
        assert not [r for r in app.runtime.references() if r.actor_id == actor_id]

        # An edited line is the Owner's: it stays, and the removal adds its own line.
        add()
        expect(box).to_have_value("she waves\nWren walks into the scene.")
        box.fill("she waves\nWren walks slowly into the scene.")
        remove()
        expect(box).to_have_value("she waves\nWren walks slowly into the scene.\nWren leaves the scene.")
        cast_ui._shot(page, "w20-03-cast-edited")
        assert _instructions(app) == []  # a cast change never sends

        # Loading the page with Wren in the scene adds nothing.
        add()
        page.reload()
        expect(page.get_by_test_id("direction")).to_be_enabled(timeout=UI_MS)
        page.get_by_test_id("references").locator("summary").click()
        expect(page.get_by_test_id("ref-actor-item")).to_have_count(1, timeout=UI_MS)
        expect(page.get_by_test_id("direction")).to_have_value("")

        # The line goes with the next direction he sends; after it the earlier line cannot be taken back.
        remove()
        box = page.get_by_test_id("direction")
        expect(box).to_have_value("Wren leaves the scene.")
        page.keyboard.type(" She stays.")
        box.press("Enter")
        expect(box).to_have_value("", timeout=UI_MS)
        record = app.record(lambda r: r.kind == "continuation")
        assert record.instruction == "Wren leaves the scene. She stays."
        add()
        expect(box).to_have_value("Wren walks into the scene.")
        page.close()
