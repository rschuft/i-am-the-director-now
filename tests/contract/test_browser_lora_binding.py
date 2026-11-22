"""Browser contract for identity LoRA binding (post-S13 I6), in headless Microsoft Edge.

The real app (runtime, coordinator, store, API, built ``web/dist``) with the browser fakes of
``test_browser_references.py`` and three identity LoRAs "loaded" at launch (no LoRA file: binding never
touches the GPU side). Covers the compact Identity LoRA choice on each subject slot (none on the
background; a LoRA bound to one subject is not offered to another), the trigger reaching the director
prompt the worker gets, the direct-mode hint near the prompt (the typed text is sent as typed), and a
binding whose LoRA is no longer loaded after a restart.

Skips like ``test_browser_player.py``. ``IATDN_SHOTS_DIR=<folder>`` saves full-page screenshots.
"""

import dataclasses
import importlib.util
from pathlib import Path

from i_am_the_director_now.domain.runtime import SceneRuntime
from i_am_the_director_now.domain.types import IdentityLora
from i_am_the_director_now.persistence.store import MediaRoots, SqliteSceneStore
from i_am_the_director_now.settings import Settings

_spec = importlib.util.spec_from_file_location("browser_references", Path(__file__).with_name("test_browser_references.py"))
references = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(references)
player = references.player

pytestmark = player.pytestmark
edge = player.edge
clips = player.clips
expect = player.expect
LORAS = (IdentityLora("anna-v1", "ohwx woman", "1" * 64, 0.8), IdentityLora("ben-v2", "sks man", "2" * 64, 1.0),
         IdentityLora("plain", None, "3" * 64, 0.5))  # fmt: skip


class LabelDirector(references.RefDirector):
    """Writes the scene description from the references' labels, as the real director composes it."""

    def _labelled(self, result, kw):
        subjects = [r.label for r in kw.get("references") or () if r.role == "subject"]
        if not subjects:
            return result
        appearance = "; ".join(f"{label}: a person" for label in subjects) + "."
        return dataclasses.replace(result, prompt=f"{appearance} {result.prompt}", appearance=appearance)

    def resolve_opening(self, image, seed_prompt, prompt_sha, **kw):
        return self._labelled(super().resolve_opening(image, seed_prompt, prompt_sha, **kw), kw)

    def resolve_direction(self, anchor, instruction, context, prompt_sha, **kw):
        return self._labelled(super().resolve_direction(anchor, instruction, context, prompt_sha, **kw), kw)


class App(references.App):
    def __init__(self, root: Path, clips_: list[Path], loras=LORAS, **kw) -> None:
        super().__init__(root, clips_, **kw)
        self.director = LabelDirector()
        self.loras = tuple(loras)

    def _factory(self, settings: Settings) -> SceneRuntime:
        store = None if self.db is None else SqliteSceneStore.open(self.db, MediaRoots.of(self.media))
        self.runtime = SceneRuntime(director=self.director, renderer=self.renderer, media=self.media,
                                    gpu_bundle_id=player.GPU, store=store, identity_loras=self.loras)  # fmt: skip
        return self.runtime


def _director(page, on: bool) -> None:
    switch = page.get_by_test_id("director-switch")
    if (switch.get_attribute("aria-checked") == "true") != on:
        switch.click()
    expect(switch).to_have_attribute("aria-checked", "true" if on else "false")


def _sent(app, text: str):
    record = app.record(lambda r: r.instruction == text)
    done = app.runtime.wait_for_revision(record.revision, player.TIMEOUT)
    assert done.status == "published", done
    return done, app.renderer.requests[-1]


def test_binding_a_subject_and_the_direct_mode_hint(edge, clips, tmp_path) -> None:
    images = references._images(tmp_path)
    app = App(tmp_path, clips, persistent=True)
    with app:
        page = edge.new_page()
        page.goto(app.base + "/")
        _director(page, True)
        page.get_by_test_id("seed-file").set_input_files(str(images["anna"]))
        page.get_by_test_id("seed-prompt").fill("they greet each other")
        page.get_by_test_id("seed-reference-files").set_input_files(
            [str(images["anna"]), str(images["ben"]), str(images["room"])])  # fmt: skip
        drafts = page.get_by_test_id("draft-item")
        for i, label in enumerate(("Anna", "Ben", "Room")):
            drafts.nth(i).get_by_test_id("draft-label").fill(label)
        drafts.nth(2).locator("select").select_option("background")
        page.get_by_test_id("seed-start").click()
        app.published(app.record(lambda r: r.kind == "seeded_opening").revision)
        collapsed = references._row_box(page)

        # The Identity LoRA choice: on each subject, never on the background; what binding does, plainly.
        references._open(page)
        expect(page.get_by_test_id("lora-note")).to_have_text(
            "Loaded LoRAs affect every render; binding adds the trigger to that person's description (director on).")
        rows = page.get_by_test_id("ref-item")
        expect(rows).to_have_count(3)
        expect(page.get_by_test_id("ref-lora")).to_have_count(2)
        expect(rows.nth(2).get_by_test_id("ref-lora")).to_have_count(0)
        rows.nth(0).get_by_test_id("ref-lora").select_option("anna-v1")
        app.runtime.wait_until(lambda s: s.references[0].lora_id == "anna-v1", player.TIMEOUT)
        expect(rows.nth(0).get_by_test_id("ref-lora")).to_have_value("anna-v1")
        ben = rows.nth(1).get_by_test_id("ref-lora")
        expect(ben.locator("option[value='anna-v1']")).to_be_disabled()  # one subject per LoRA
        expect(ben.locator("option[value='anna-v1']")).to_have_text("anna-v1 · “ohwx woman” (bound to Anna)")
        expect(ben.locator("option[value='plain']")).to_have_text("plain · no trigger")
        assert references._row_box(page) == collapsed  # the prompt bar keeps its one row
        # Post-S13 T1 (cosmetic fix): each subject's LoRA select sits inline on its row, the unbound "None"
        # one too (its widest option no longer pushes it onto a line of its own).
        for i in (0, 1):
            label_box = rows.nth(i).get_by_test_id("ref-label").bounding_box()
            lora_box = rows.nth(i).get_by_test_id("ref-lora").bounding_box()
            assert abs((label_box["y"] + label_box["height"] / 2) - (lora_box["y"] + lora_box["height"] / 2)) < 2
        references._shot(page, "i6-01-binding-control")
        references._shot(page, "t1-02-lora-select-inline")

        # Director on: the trigger joins Anna's description and the action that names her.
        player._direct(page, "Anna waves to Ben")
        record, request = _sent(app, "Anna waves to Ben")
        assert request.prompt.startswith("Anna (ohwx woman): a person; Ben: a person.")
        assert "Anna (ohwx woman) waves to Ben." in request.prompt and record.resolved_prompt == request.prompt
        expect(page.get_by_test_id("trigger-hint")).to_have_count(0)  # no hint with the director on

        # Director off: the hint lists the bound triggers; the typed text is sent exactly as typed.
        _director(page, False)
        hint = page.get_by_test_id("trigger-hint")
        expect(hint).to_contain_text("Anna: “ohwx woman”")
        expect(hint).to_contain_text("Loaded LoRAs affect every render; binding adds the trigger to that person's description.")
        references._shot(page, "i6-02-direct-mode-hint")
        player._direct(page, "Anna walks to the window")
        record, request = _sent(app, "Anna walks to the window")
        assert request.prompt == "Anna walks to the window" == record.resolved_prompt
        assert record.references["triggers"]["mode"] == "direct"
        _director(page, True)
        page.close()

    # After a restart without anna-v1 in the LoRA slot: shown as not loaded; renders continue without it.
    again = App(tmp_path, clips, loras=LORAS[1:], persistent=True, port=app.port)
    with again:
        page = edge.new_page()
        page.goto(again.base + "/")
        references._open(page)
        row = page.get_by_test_id("ref-item").nth(0)
        expect(row.get_by_test_id("ref-lora")).to_have_value("anna-v1")
        expect(row.get_by_test_id("ref-lora-unavailable")).to_contain_text("anna-v1 is not loaded in this launch")
        references._shot(page, "i6-03-unavailable-after-restart")
        player._direct(page, "Anna sits down")
        record, request = _sent(again, "Anna sits down")
        assert "ohwx" not in request.prompt and record.references["slots"][0]["lora"]["status"] == "unavailable"
        row.get_by_test_id("ref-lora").select_option("")
        again.runtime.wait_until(lambda s: s.references[0].lora_id is None, player.TIMEOUT)
        expect(row.get_by_test_id("ref-lora-unavailable")).to_have_count(0)
        page.close()
