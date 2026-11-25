"""Browser contract (post-S13 U3, the Owner's request of 2026-11-24): reference names are optional, and the same name
is the same person.

The built page in headless Microsoft Edge against the real app, with the rig of ``test_browser_references.py``.
Three reference images with the starting image: one left blank (it shows, and becomes, "Person 1") and two both
named "Anna" (one person with two photos: the rows say so, the scene starts, the director and the record see
"Anna" twice as one person). The panel says what the name is for.

Skips like ``test_browser_player.py``. ``IATDN_SHOTS_DIR=<folder>`` saves the screenshots.
"""

import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location("browser_references", Path(__file__).with_name("test_browser_references.py"))
refs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(refs)
player = refs.player

pytestmark = player.pytestmark
edge = player.edge
clips = player.clips
expect = player.expect
App = refs.App
HELP = "Optional: the name you'll use for this person in your directions; use the same name for more photos of them."


def test_a_blank_name_becomes_person_1_and_two_photos_named_anna_are_one_person(edge, clips, tmp_path) -> None:  # noqa: ANN001
    images = refs._images(tmp_path)
    with App(tmp_path, clips) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": 1280, "height": 900})
        page.goto(app.base + "/")

        page.get_by_test_id("seed-file").set_input_files(str(images["anna"]))
        page.get_by_test_id("seed-reference-files").set_input_files(
            [str(images["plain"]), str(images["ben"]), str(images["anna"])])  # fmt: skip
        drafts = page.get_by_test_id("draft-item")
        expect(drafts).to_have_count(3)
        expect(page.get_by_test_id("seed-references-names")).to_have_text(f"Names: {HELP}")
        labels = [drafts.nth(i).get_by_test_id("draft-label") for i in range(3)]
        expect(labels[0]).to_have_attribute("placeholder", "Person 1")
        labels[1].fill("Anna")
        labels[2].fill("Anna")
        expect(labels[0]).to_have_attribute("placeholder", "Person 1")  # still: Anna is the second person
        for i in (1, 2):
            expect(drafts.nth(i).get_by_test_id("draft-person")).to_have_text("2 photos of Anna")
        expect(drafts.nth(0).get_by_test_id("draft-person")).to_have_count(0)
        expect(page.get_by_test_id("seed-references")).not_to_contain_text("labelled")  # no refusal
        start = page.get_by_test_id("seed-start")
        expect(start).to_be_enabled()
        refs._shot(page, "u3-01-drafts-blank-and-two-anna")
        start.click()

        opening = app.runtime.wait_for_revision(app.record(lambda r: r.kind == "literal_anchor").revision, player.TIMEOUT)
        assert opening.status == "published", opening
        assert [(r.label, r.role) for r in app.runtime.snapshot().references] == [
            ("Person 1", "subject"), ("Anna", "subject"), ("Anna", "subject")]  # fmt: skip
        assert [s["label"] for s in opening.references["slots"]] == ["Person 1", "Anna", "Anna"]

        # The scene's panel: the filled name, the two photos of Anna, the summary, the help line.
        panel = refs._panel(page)
        expect(panel.locator("summary")).to_contain_text("Person 1 · Anna (2 photos)")
        refs._open(page)
        items = page.get_by_test_id("ref-item")
        expect(items).to_have_count(3)
        expect(items.nth(0).get_by_test_id("ref-label")).to_have_value("Person 1")
        for i in (1, 2):
            expect(items.nth(i).get_by_test_id("ref-label")).to_have_value("Anna")
            expect(items.nth(i).get_by_test_id("ref-person")).to_have_text("2 photos of Anna")
        expect(page.get_by_test_id("references-names")).to_have_text(f"Names: {HELP}")
        refs._shot(page, "u3-02-scene-panel")

        # Naming Person 1 "anna" too makes three photos of Anna; a direction records them as one person.
        label = items.nth(0).get_by_test_id("ref-label")
        label.fill("anna")
        label.press("Enter")
        app.runtime.wait_until(lambda s: [r.label for r in s.references] == ["Anna"] * 3, player.TIMEOUT)
        expect(items.nth(0).get_by_test_id("ref-person")).to_have_text("3 photos of Anna")
        player._direct(page, "she waves")
        done = app.runtime.wait_for_revision(app.record(lambda r: r.instruction == "she waves").revision, player.TIMEOUT)
        assert [s["label"] for s in done.references["slots"]] == ["Anna"] * 3
        refs._shot(page, "u3-03-three-photos-of-anna")
        page.close()
