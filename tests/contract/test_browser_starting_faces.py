"""Browser contract for the starting image's faces as references (W27, the Owner's decision of 2026-11-28: with
identity hold on, "preserve the faces from the same image to keep the face stable").

In headless Edge, with fixture data only (the drawn fixture starting image of ``test_browser_player.py``, the face
detector of ``test_browser_cast.py``): a scene started with identity hold on and no references shows the face found in
its starting image as an ordinary reference card, named "Person 1", Face only on, its picture the starting image and
said to come from it; the History names it the same way; the remove button takes it out and the starting image is
reference 1 again, from the next segment.

The real app (runtime, coordinator, store, cast library, API, built ``web/dist``) with the browser fakes of
``test_browser_cast_in_scene.py`` and a fixture reference adapter (no model file). Skips like
``test_browser_player.py``. ``IATDN_SHOTS_DIR=<folder>`` saves the screenshots.
"""

import importlib.util
from pathlib import Path

from i_am_the_director_now.models.reference_adapter import ReferenceAdapterInfo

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
ADAPTER = ReferenceAdapterInfo(
    id="licon-msr-v2", sha256="ab" * 32, ref="overrides/lora/licon-msr-v2/msr.safetensors",
    method="Licon MSR (Multiple Subject Reference) for LTX-2.5", embedding_keys=(("slot", "msr.slot"),),
    embedding_dim=128, frequencies=16,
)  # fmt: skip


class App(in_scene.App):
    """The cast-in-scene app with the reference adapter loaded: identity hold can run (MSR)."""

    def _factory(self, settings):  # noqa: ANN001, ANN202
        runtime = super()._factory(settings)
        runtime.reference_adapter = ADAPTER
        runtime.reference_adapter_note = f"Reference adapter {ADAPTER.id} (Licon MSR) is loaded."
        return runtime


def test_the_face_of_the_starting_image_is_a_reference_card_said_to_come_from_it(edge, clips, tmp_path) -> None:
    with App(tmp_path, clips) as app:
        app.runtime.set_identity_hold(True)
        page = edge.new_page()
        page.set_viewport_size({"width": 1400, "height": 1300})
        page.goto(app.base + "/")
        in_scene._director_on(page)
        player._upload(page, "they look up")
        opening = app.record(lambda r: r.kind == "seeded_opening")
        in_scene._playing(page, app.published(opening.revision))

        # One card: the face found in the starting image, named like any blank label, Face only on.
        page.get_by_test_id("references").locator("summary").click()
        item = page.get_by_test_id("ref-item")
        expect(item).to_have_count(1)
        expect(item.get_by_test_id("ref-from-start")).to_have_text("From the starting image")
        expect(item.get_by_test_id("ref-label")).to_have_value("Person 1")
        expect(item.get_by_test_id("ref-face-only")).to_have_attribute("aria-checked", "true")
        expect(item.get_by_test_id("ref-person-line")).to_have_text("Face & hair: the face and hair are used")
        expect(item.get_by_test_id("ref-picker")).to_have_count(1)  # its box can be changed like any pick
        thumb = item.locator(".ref-thumb img")
        expect(thumb).to_have_count(1)
        page.wait_for_function("img => img.complete && img.naturalWidth > 0", arg=thumb.element_handle(),
                               timeout=player.UI_MS)  # fmt: skip
        made = app.runtime.references()
        assert len(made) == 1 and made[0].from_start and made[0].path == app.runtime.snapshot().preview.path
        record = app.runtime.wait_for_revision(opening.revision, player.TIMEOUT)
        assert [s["source"] for s in record.recipe["slots"]] == ["starting_image_face"]
        # W34: the face crop reaches the adapter in the person's face sheet (tests/unit/test_face_sheet.py).
        assert [s["face_sheet"]["faces"] for s in record.recipe["slots"]] == [[made[0].person.head.sha256]]
        assert [Path(r.path).parent.name for r in app.renderer.requests[0].references] == ["sheets"]
        page.get_by_test_id("references").scroll_into_view_if_needed()
        cast_ui._shot(page, "w27-01-face-from-the-starting-image")

        # The History names it the same way.
        page.locator(".history summary").first.click()
        expect(page.get_by_test_id("history-references").filter(has_text="the face from the starting image")
               ).to_have_count(1)  # fmt: skip

        # Removed: the starting image is reference 1 again, from the next segment.
        item.get_by_test_id("ref-remove").click()
        expect(item).to_have_count(0)
        expect(page.get_by_test_id("references").locator("summary")).to_contain_text(
            "None: the starting image is reference 1")
        player._direct(page, "they wave")
        waved = app.runtime.wait_for_revision(app.record(lambda r: r.instruction == "they wave").revision,
                                              player.TIMEOUT)  # fmt: skip
        assert waved.status == "published" and waved.references["source"] == "implicit"
        assert [s["source"] for s in waved.recipe["slots"]] == ["implicit"]
        cast_ui._shot(page, "w27-02-removed")
        page.close()
