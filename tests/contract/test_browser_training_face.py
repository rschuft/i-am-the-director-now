"""Browser contract for "Face and hair only" on the Cast's actor screen (post-S13 W14), in headless Microsoft Edge.

The C2c/C2d background contract's real app (``test_browser_training_backgrounds.py``: runtime, cast library, training
job runner, API, built ``web/dist``, the fake trainer and the fake background step that runs the real
``backgrounds.mask_item``). Covers: the fifth choice of the actor screen's *Photo backgrounds* list, stored by the app;
before the training, the line "N photos left out: the face is too small or not found" from the photos without a face
box; after it, the same line from the job's record (also the photo the background step left out), the images
captioned with the face and hair's share; and the plain refusal when too few photos are left.

Skips like ``test_browser_player.py``. ``IATDN_SHOTS_DIR=<folder>`` saves the screenshots.
"""

import importlib.util
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load(name: str, path: Path):
    # Always runs the file, as the other loaders do: the entry another module put in sys.modules may be half made (its
    # load stopped at the module-level skip without FFmpeg), and reusing it failed collection.
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


backgrounds_contract = _load("browser_training_backgrounds", HERE / "test_browser_training_backgrounds.py")
training_contract = backgrounds_contract.training_contract
cast_contract = training_contract.cast_contract
player = training_contract.player
pytestmark = player.pytestmark
edge = player.edge
clips = player.clips
expect = player.expect
LEFT_OUT = re.compile(r"^(\d+) photos? left out: the face is too small or not found$")


def _open_cast(page, app) -> None:
    page.goto(app.base + "/")
    page.get_by_test_id("cast-open").click()
    expect(page.get_by_test_id("cast-actor")).to_have_count(1)


def _no_face(app, photo_ids: list[str]) -> None:
    """Those photos lose their detected face (as if the detector found none): no face box."""
    for pid in photo_ids:
        app.runtime.cast.rows.update_photo(pid, {"faces_json": json.dumps({"detector": "fake", "faces": []})})


def test_face_and_hair_only_on_the_actor_screen(edge, clips, tmp_path) -> None:
    fakes = training_contract.training_fakes
    shots = cast_contract._shot
    with backgrounds_contract.App(tmp_path, clips, fakes) as app:
        app.trainer.tiny = (1,)  # the background step finds only a speck of the person in the second photo it gets
        page = edge.new_page()
        page.set_viewport_size({"width": 1400, "height": 1900})
        page.goto(app.base + "/")
        page.get_by_test_id("cast-open").click()
        page.get_by_test_id("cast-add-name").fill("Ada")
        page.get_by_test_id("cast-add-submit").click()
        expect(page.get_by_test_id("cast-actor")).to_have_count(1)
        page.get_by_test_id("cast-photo-files").set_input_files([str(p) for p in training_contract._photos(tmp_path, 11)])
        expect(page.get_by_test_id("cast-photo")).to_have_count(11)
        app.runtime.cast.wait_captions(player.TIMEOUT)

        # The option, next to the others on the actor screen; the choice is the app's one setting.
        mode = page.get_by_test_id("actor-train-backgrounds-mode")
        labels = [o.inner_text().removesuffix(" (default)") for o in mode.locator("option").all()]
        assert labels == ["Keep the photos' backgrounds", "Plain grey studio background", "Varied plain backgrounds",
                          "Mask (learn the person only)", "Face and hair only"]  # fmt: skip
        mode.select_option("face")
        expect(mode).to_have_value("face")
        assert app.runtime.training.background_mode() == "face"
        expect(page.get_by_test_id("actor-train-left-out")).to_have_count(0)  # every photo has its face
        page.get_by_test_id("actor-train-backgrounds").scroll_into_view_if_needed()
        shots(page, "w14-01-face-option")

        # Before the training: two photos without a face box are left out, and the panel says so.
        actor_id = app.runtime.cast.rows.actors()[0]["actor_id"]
        photo_ids = [p["photo_id"] for p in app.runtime.cast.rows.photos(actor_id)]
        _no_face(app, photo_ids[:2])
        _open_cast(page, app)
        expect(page.get_by_test_id("actor-train-backgrounds-mode")).to_have_value("face")
        notice = page.get_by_test_id("actor-train-left-out")
        expect(notice).to_have_text("2 photos left out: the face is too small or not found")
        notice.scroll_into_view_if_needed()
        shots(page, "w14-02-left-out-before-training")

        # The training: nine photos reach the step, which leaves one more out; eight train.
        page.get_by_test_id("actor-train").click()
        expect(page.get_by_test_id("actor-train-result")).to_have_attribute("data-state", "done",
                                                                             timeout=player.TIMEOUT * 1000)  # fmt: skip
        job = app.runtime.training.view()["last"][actor_id]
        record = json.loads((app.settings.training_jobs_dir / job["job_id"] / "prepared.json").read_text("utf-8"))
        assert [i["reason"] for i in record["left_out"]] == ["no_face", "no_face", "not_found"]
        result = page.get_by_test_id("train-result")
        after = result.get_by_test_id("train-prepared")
        expect(after).to_have_attribute("data-used", "face")
        expect(after.get_by_test_id("train-prepared-head")).to_contain_text(
            "Trained on 8 photos, learning the face and hair only")  # fmt: skip
        expect(after.get_by_test_id("train-prepared-left-out")).to_have_text(
            "3 photos left out: the face is too small or not found")  # fmt: skip
        images = after.get_by_test_id("train-prepared-image")
        expect(images).to_have_count(8)
        expect(images.nth(0).locator("figcaption")).to_have_text(re.compile(r"^face and hair \d+% · rest ignored$"))
        page.wait_for_function("() => [...document.querySelectorAll('[data-testid=train-prepared-image] img')]"
                               ".every(i => i.complete && i.naturalWidth >= 448)")  # fmt: skip
        after.scroll_into_view_if_needed()
        shots(page, "w14-03-left-out-after-training")

        # Too few left (three more without a face: six of eleven): Train is refused, plainly, and nothing starts.
        _no_face(app, photo_ids[2:5])
        _open_cast(page, app)
        notice = page.get_by_test_id("actor-train-left-out")
        expect(notice).to_have_text("5 photos left out: the face is too small or not found")
        jobs_before = len(app.runtime.training.rows.jobs())
        page.get_by_test_id("actor-train").click()
        error = page.get_by_test_id("cast-error")
        expect(error).to_contain_text("Face and hair only needs 8 photos with a face large enough to learn from; 6 have")
        expect(error).to_contain_text("Add closer photos of the face")
        assert len(app.runtime.training.rows.jobs()) == jobs_before and app.runtime.training.view()["running"] is None
        notice.scroll_into_view_if_needed()
        shots(page, "w14-04-refused-too-few")
        error.scroll_into_view_if_needed()
        shots(page, "w14-05-refusal-message")
        page.close()
