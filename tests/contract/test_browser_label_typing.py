"""Browser contract (post-S13 U2): a reference label takes every key typed into it.

The built page in headless Microsoft Edge against the real app, with the rig of ``test_browser_references.py``.
Labels are typed key by key (Playwright's ``fill`` sets the whole value in one input event, which hid the defect).

The starting-image panel's draft references used to be keyed by an object URL minted for every draft on every
change: each keystroke remounted the row, so the label lost the focus after one character, and every thumbnail was
revoked and made again. Now each draft keeps its row and its one thumbnail URL while it is typed into, moved and
given another role; the scene's own reference labels and the "add a reference" label are typed the same way.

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


def _type(page, field, text: str) -> None:
    """Type ``text`` key by key into ``field``; it keeps the focus and the whole text."""
    field.click()
    field.press_sequentially(text)
    expect(field).to_be_focused()
    expect(field).to_have_value(text)


def _thumbs(page) -> list[dict]:
    """Each draft row's thumbnail: its URL and whether it is decoded."""
    return page.evaluate("[...document.querySelectorAll('[data-testid=draft-item] img')]"
                         ".map((img) => ({src: img.src, loaded: img.complete && img.naturalWidth > 0}))")  # fmt: skip


def test_reference_labels_take_every_key(edge, clips, tmp_path) -> None:  # noqa: ANN001
    images = refs._images(tmp_path)
    with App(tmp_path, clips) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": 1280, "height": 800})
        page.goto(app.base + "/")

        # 1. Draft references with the starting image: each label typed key by key.
        page.get_by_test_id("seed-file").set_input_files(str(images["anna"]))
        page.get_by_test_id("seed-reference-files").set_input_files([str(images["ben"]), str(images["room"])])
        drafts = page.get_by_test_id("draft-item")
        expect(drafts).to_have_count(2)
        page.wait_for_function("() => [...document.querySelectorAll('[data-testid=draft-item] img')]"
                               ".every((img) => img.complete && img.naturalWidth > 0)")  # fmt: skip
        before = _thumbs(page)
        _type(page, drafts.nth(0).get_by_test_id("draft-label"), "Benjamin")
        _type(page, drafts.nth(1).get_by_test_id("draft-label"), "The room")
        assert _thumbs(page) == before  # the same thumbnail URLs: none revoked or made again while typing
        refs._shot(page, "u2-04-draft-labels-typed")

        # Moving and another role keep each label with its image and its thumbnail.
        drafts.nth(1).get_by_role("button", name="Move earlier").click()
        expect(drafts.nth(0).get_by_test_id("draft-label")).to_have_value("The room")
        expect(drafts.nth(1).get_by_test_id("draft-label")).to_have_value("Benjamin")
        assert _thumbs(page) == before[::-1]
        drafts.nth(0).locator("select").select_option("background")
        assert _thumbs(page) == before[::-1]
        moved = drafts.nth(1).get_by_test_id("draft-label")
        moved.click()
        moved.press("End")
        moved.press_sequentially(" Jones")
        expect(moved).to_be_focused()
        expect(moved).to_have_value("Benjamin Jones")
        page.get_by_test_id("seed-start").click()
        app.published(app.record(lambda r: r.kind == "literal_anchor").revision)
        assert [(r.label, r.role) for r in app.runtime.snapshot().references] == [
            ("The room", "background"), ("Benjamin Jones", "subject")]  # fmt: skip

        # 2. The scene's references: an existing label and the new reference's label, typed key by key.
        refs._open(page)
        label = page.get_by_test_id("ref-item").nth(1).get_by_test_id("ref-label")
        label.fill("")
        _type(page, label, "Ben")
        label.press("Enter")
        app.runtime.wait_until(lambda s: s.references[1].label == "Ben", player.TIMEOUT)
        adder = page.get_by_test_id("ref-add")
        adder.get_by_test_id("ref-add-file").set_input_files(str(images["plain"]))
        _type(page, adder.get_by_test_id("ref-add-label"), "Carla")
        adder.get_by_test_id("ref-add-submit").click()
        app.runtime.wait_until(lambda s: [r.label for r in s.references] == ["The room", "Ben", "Carla"], player.TIMEOUT)
        page.close()
