"""Browser contract for W87 (#27), in headless Microsoft Edge: picture LoRAs in Settings > Storage, in deleting an actor
and in "LoRAs without an actor" with Restore actor.

The real app (runtime, store, cast library with both LoRA stores, training job runner, API, built ``web/dist``) with
the fakes of ``test_browser_picture_training.py``: nothing trains and no model loads. Ada is trained twice (each part
retiring its own earlier LoRA); a picture LoRA of an actor whose records are gone lies in the picture LoRAs' trained
folder. Covers, at 1280 and 390 pixels wide: Storage counting the picture LoRAs with the video ones (the actors' LoRAs,
the retired versions, the one without an actor), Delete all actors' plan naming them, Delete actor removing Ada's
current and retired picture LoRAs, and the picture LoRA without an actor restored.

Skips like ``test_browser_player.py``. ``IATDN_SHOTS_DIR=<folder>`` saves the screenshots.
"""

import importlib.util
import itertools
import sys
import threading
import time
from pathlib import Path

from i_am_the_director_now.cast.lora_references import LoraStore
from i_am_the_director_now.settings import Settings
from i_am_the_director_now.training import export, picture_recipe

HERE = Path(__file__).resolve().parent


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


pictures_contract = _load("browser_picture_training", HERE / "test_browser_picture_training.py")
training = pictures_contract.training
cast_contract = pictures_contract.cast_contract
player = pictures_contract.player
pytestmark = player.pytestmark
edge = player.edge
clips = player.clips
expect = player.expect
UI_MS = player.UI_MS
WIDTHS = pictures_contract.WIDTHS
OLD = "actor_00000000000000ee"


class App(pictures_contract.App):
    """The picture training rig with the LoRA stores the app's start wires (the video and the picture LoRAs')."""

    def _factory(self, settings: Settings):
        runtime = super()._factory(settings)
        runtime.cast.lora_refs = LoraStore(settings.trained_lora_dir, settings.training_dir)
        runtime.cast.picture_refs = LoraStore(settings.trained_picture_lora_dir, settings.training_dir)
        runtime.cast.removal_scheduled = lambda: export.scheduled(settings.training_dir)
        return runtime


def _picture_lora(trained: Path, actor: str, lora_id: str, name: str, trigger: str) -> None:
    weights = training.training_fakes.write_safetensors(trained.parent / "w.safetensors",
                                                        training.training_fakes.lora_tensors())  # fmt: skip
    metadata = export.picture_metadata_for(
        trigger=trigger, actor_id=actor, job_id="train_00000000000000e1", steps=5,
        recipe=picture_recipe.recipe_summary(5), trainer="fake", dataset={"pictures": 9},
        base_model=picture_recipe.BASE_MODEL_LABEL, base_image_model="flux2-klein-4b", family="flux2-klein",
        transformer=(20, 3072), actor_name=name)  # fmt: skip
    export.install(trained, actor, lora_id, weights, metadata, retire=False)
    weights.unlink()


def _wait_idle(runner) -> None:
    deadline = time.monotonic() + player.TIMEOUT
    while runner.running:
        assert time.monotonic() < deadline, "the training did not end"
        threading.Event().wait(0.02)


def _shots(page, name: str, target) -> None:
    """The same moment at both widths (the part brought into view after the check)."""
    for width, height in WIDTHS:
        page.set_viewport_size({"width": width, "height": height})
        target.scroll_into_view_if_needed()
        page.wait_for_function("() => document.getAnimations().every(a => a.effect?.getTiming().iterations === Infinity)")
        cast_contract._shot(page, f"w87e-{name}-{width}")
    page.set_viewport_size({"width": WIDTHS[0][0], "height": WIDTHS[0][1]})


def _storage(page, settings_open: bool = False) -> None:
    if not settings_open:
        page.get_by_test_id("settings-open").click()
    page.get_by_test_id("settings-tab-storage").click()
    page.get_by_test_id("storage-tab-actors").click()
    expect(page.get_by_test_id("storage-panel")).to_have_attribute("data-tab", "actors")


def test_picture_loras_in_storage_delete_actor_and_restore(edge, clips, tmp_path, monkeypatch) -> None:
    numbers = itertools.count(1)
    monkeypatch.setattr(export, "_suffix", lambda: f"{next(numbers):04d}")
    with App(tmp_path, clips) as app:
        cast, runner = app.runtime.cast, app.runtime.training
        ada = cast.create_actor("Ada")["actor_id"]
        for photo in training._photos(tmp_path, 10):
            cast.add_photo(ada, photo)
        assert cast.wait_captions(player.TIMEOUT)
        for _ in range(2):  # trained twice: each part retires its own earlier LoRA
            runner.start(ada)
            _wait_idle(runner)
        settings = app.settings
        pictures = settings.trained_picture_lora_dir
        row = cast.rows.actor(ada)
        video, picture = row["lora_id"], row["image_lora_id"]
        assert video and picture and len(list((pictures / export.RETIRED).iterdir())) == 1
        _picture_lora(pictures, OLD, "old-0101", "Old", "oldzq")  # its actor's records are gone

        page = edge.new_page()
        page.set_viewport_size({"width": WIDTHS[0][0], "height": WIDTHS[0][1]})
        page.goto(app.base + "/")
        _storage(page)
        panel = page.get_by_test_id("storage-panel")
        expect(page.get_by_test_id("storage-trained-loras-size")).to_contain_text("2 LoRAs")
        expect(page.get_by_test_id("storage-trained-loras")).to_contain_text("for videos and for pictures")
        expect(page.get_by_test_id("storage-orphan-loras-size")).to_contain_text("1 LoRA")
        expect(page.get_by_test_id("storage-retired-loras-size")).to_contain_text("2 versions")
        _shots(page, "01-storage", panel)

        # Delete all actors' plan names Ada's picture LoRA and the picture LoRA without an actor; Cancel keeps all.
        page.get_by_test_id("storage-clean-delete-actors").click()
        dialog = page.get_by_test_id("clean-dialog")
        expect(dialog).to_have_attribute("data-state", "ready", timeout=UI_MS)
        lines = page.get_by_test_id("clean-lines")
        expect(lines).to_contain_text(f"Ada: 10 photos, LoRA {video}, picture LoRA {picture}, 2 earlier LoRA versions")
        expect(lines).to_contain_text("Picture LoRA old-0101 (Old), without an actor")
        _shots(page, "02-delete-all-plan", dialog)
        page.get_by_test_id("clean-cancel").click()
        expect(dialog).to_have_count(0)
        page.get_by_test_id("settings-close").click()

        # The Cast: the picture LoRA without an actor, then Delete actor removes Ada's LoRAs, both kinds.
        page.get_by_test_id("cast-open").click()
        orphan = page.get_by_test_id("orphan-lora")
        expect(orphan).to_have_count(1)
        expect(orphan).to_contain_text("Picture LoRA old-0101")
        expect(page.get_by_test_id("orphan-lora-note")).to_have_text(
            "Restore actor recreates the actor Old, without a photo (add photos after), the picture LoRA bound.")
        page.get_by_test_id("cast-actor").first.click()
        page.get_by_role("button", name="Delete actor…").click()
        question = page.get_by_test_id("cast-delete-question")
        expect(question).to_contain_text("any LoRA the app trained for them are deleted")
        _shots(page, "03-delete-actor-question", question)
        page.get_by_test_id("cast-delete-actor").click()
        expect(page.get_by_test_id("cast-actor")).to_have_count(0)
        _shots(page, "04-after-delete", page.get_by_test_id("orphan-loras"))
        page.set_viewport_size({"width": 390, "height": 844})  # a phone: the item's buttons stay inside the window
        for button in ("orphan-lora-restore", "orphan-lora-ask-delete"):
            box = page.get_by_test_id(button).bounding_box()
            assert box is not None and box["x"] >= 0 and box["x"] + box["width"] <= 390, (button, box)
        page.set_viewport_size({"width": WIDTHS[0][0], "height": WIDTHS[0][1]})
        assert sorted(p.name for p in pictures.iterdir() if p.name not in (export.RETIRED, export.TRAINED_STAGING)) \
            == ["old-0101"]  # fmt: skip
        assert list((pictures / export.RETIRED).iterdir()) == [] and export.pending_deletes(pictures) == []
        assert not (settings.trained_lora_dir / video).exists()

        # Restore actor brings Old back with the picture LoRA bound.
        page.get_by_test_id("orphan-lora-restore").click()
        expect(page.get_by_test_id("orphan-lora")).to_have_count(0)
        expect(page.get_by_test_id("actor-name")).to_have_value("Old")
        assert [a["image_lora_id"] for a in cast.rows.actors()] == ["old-0101"]
        _shots(page, "05-restored", page.get_by_test_id("actor-name"))
        page.get_by_test_id("cast-close").click()

        # Storage again: Old's picture LoRA is an actor's now; nothing retired or without an actor is left.
        _storage(page)
        expect(page.get_by_test_id("storage-trained-loras-size")).to_contain_text("1 LoRA")
        expect(page.get_by_test_id("storage-orphan-loras-size")).to_contain_text("0 LoRAs")
        expect(page.get_by_test_id("storage-retired-loras-size")).to_contain_text("0 versions")
        _shots(page, "06-storage-after", panel)
        page.close()
