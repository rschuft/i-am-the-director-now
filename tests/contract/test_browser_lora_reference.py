"""The reference image saved with an actor's LoRA in the browser (post-S13 P3): an actor bound to a LoRA without one is
told exactly what to add (and the scene picker says why the actor is not offered); a reference photo added in the Cast
becomes the LoRA's image; with only that image the actor still joins a scene; a trained LoRA on disk that no actor uses
is listed under "LoRAs without an actor" and Restore actor brings its actor back.

Headless Edge over the real app with the browser rig's clip renderer (no GPU); ``IATDN_SHOTS_DIR`` saves screenshots."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from i_am_the_director_now.cast.lora_references import LoraStore
from i_am_the_director_now.training import export

_spec = importlib.util.spec_from_file_location("browser_cast", Path(__file__).with_name("test_browser_cast.py"))
cast_tests = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cast_tests)
_fakes_spec = importlib.util.spec_from_file_location("training_fakes_p3", Path(__file__).parents[1] / "unit" / "training_fakes.py")
training_fakes = importlib.util.module_from_spec(_fakes_spec)
_fakes_spec.loader.exec_module(training_fakes)

player = cast_tests.player
pytestmark = player.pytestmark
edge = player.edge
clips = player.clips
expect = player.expect


class App(cast_tests.App):
    def _factory(self, settings):
        runtime = super()._factory(settings)
        root = self.cast_root.parent
        runtime.cast.lora_refs = LoraStore(root / "trained", root / "training")
        runtime.cast.removal_scheduled = lambda: export.scheduled(root / "training")
        return runtime


def test_a_loras_reference_image_lets_its_actor_join_scenes(edge, clips, tmp_path) -> None:
    trained = tmp_path / "trained"
    weights = training_fakes.write_safetensors(tmp_path / "w.safetensors", training_fakes.lora_tensors())
    export.install(trained, "actor_00000000000000ee", "ash-77c1", weights,
                   {"iatdn.kind": "identity", "iatdn.trigger": "ashqz", "iatdn.actor_id": "actor_00000000000000ee"})  # fmt: skip
    with App(tmp_path, clips) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": 1400, "height": 1700})
        page.goto(app.base + "/")
        expect(page.get_by_test_id("seed-panel")).to_be_visible()
        page.get_by_test_id("cast-open").click()
        page.get_by_test_id("cast-add-name").fill("Wren")
        page.get_by_test_id("cast-add-submit").click()
        page.get_by_test_id("actor-lora").select_option("bound:ben-v1")
        # W6: what to add is said once, in the LoRA reference panel with its button.
        expect(page.get_by_test_id("actor-use-next")).to_have_count(0)
        expect(page.get_by_test_id("actor-use-lora")).to_have_text("LoRA ben-v1: loaded.")
        expect(page.get_by_test_id("actor-lora-reference")).to_have_attribute("data-state", "missing")
        expect(page.get_by_test_id("actor-lora-reference-text")).to_contain_text(
            "This LoRA has no reference image: add one so Wren can join scenes.")
        expect(page.get_by_test_id("orphan-lora")).to_have_count(1)
        expect(page.get_by_test_id("orphan-lora")).to_have_attribute("data-lora", "ash-77c1")
        cast_tests._shot(page, "p3-01-lora-without-reference")
        page.get_by_test_id("cast-close").click()
        expect(page.get_by_test_id("seed-actor")).to_have_count(0)
        expect(page.get_by_test_id("seed-actors-no-image")).to_have_text(
            "Wren is not offered here: the LoRA has no image yet (add one in the Cast).")

        # A reference photo: added as a photo (its face box as usual) and saved with the LoRA.
        page.get_by_test_id("cast-open").click()
        page.get_by_test_id("actor-lora-reference-file").set_input_files(str(cast_tests.PORTRAIT))
        expect(page.get_by_test_id("actor-lora-reference")).to_have_attribute("data-state", "set")
        expect(page.get_by_test_id("actor-lora-reference-image")).to_be_visible()
        expect(page.get_by_test_id("cast-photo-reference")).to_have_attribute("data-reference", "yes")
        expect(page.get_by_test_id("actor-lora-reference-text")).to_contain_text("chosen from Wren's photos")
        cast_tests._shot(page, "p3-02-reference-saved")

        # Without the photo the actor joins with the LoRA's image.
        page.get_by_test_id("cast-remove-photo").click()
        expect(page.get_by_test_id("cast-photo")).to_have_count(0)
        expect(page.get_by_test_id("actor-lora-reference")).to_have_attribute("data-state", "set")
        expect(page.get_by_test_id("actor-use-next")).to_have_text(
            "To use Wren: close the Cast, choose the starting image, pick Wren under Cast below it, then Start scene.")
        expect(page.get_by_test_id("actor-lora-reference-text")).to_contain_text("Wren joins scenes with this image.")

        # W23b: Delete beside Restore asks first, in plain words; Keep goes back (the deletion: test_lora_delete).
        page.get_by_test_id("orphan-lora-ask-delete").click()
        expect(page.get_by_test_id("orphan-lora-delete-question")).to_have_text(
            "Delete LoRA ash-77c1? Its files are deleted from this PC. This cannot be undone.")
        expect(page.get_by_test_id("orphan-lora-restore")).to_have_count(0)
        page.get_by_role("button", name="Keep").click()
        expect(page.get_by_test_id("orphan-lora-delete-question")).to_have_count(0)
        # A LoRA on disk without an actor: Restore actor.
        page.get_by_test_id("orphan-lora-restore").click()
        expect(page.get_by_test_id("orphan-lora")).to_have_count(0)
        expect(page.get_by_test_id("actor-name")).to_have_value("Ash")
        expect(page.get_by_test_id("actor-lora-reference")).to_have_attribute("data-state", "missing")
        cast_tests._shot(page, "p3-03-restored-actor")
        page.get_by_test_id("cast-close").click()
        expect(page.get_by_test_id("seed-actor")).to_have_text("Wren")
        page.close()
