"""The captions of what a LoRA learns (post-S13 C2e).

The Owner: "The director categorizes and describes the source, not the resulting masked image, so some descriptions
may bleed through." After the background step, the job has the CPU director describe what the trainer learns: for
``grey`` / ``varied`` the prepared image (the person on its plain colour), for ``mask`` the crop's person cut out onto
a plain neutral background, each with a note in the request that says what the image is; ``keep`` is unchanged, and a
job whose backgrounds were kept (no model, a failed step) trains today's captions and records why. The director here
is a fake that records which image and which request text it received; the background step is the fake driver of
``training_fakes.py`` (the real ``masked_outputs`` for ``mask``).
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from i_am_the_director_now.steering.director import CaptionResult, caption_messages, caption_request_sha256
from i_am_the_director_now.training import backgrounds

from .test_training_backgrounds import BgRig, _dataset
from .training_fakes import train_ok

DESCRIPTION = "A girl with dark hair in a blue top, head and shoulders. She stands on a forest trail. The background is " \
              "a green forest with tall pines."  # fmt: skip


class DescribingDirector:
    """The director's caption port: records (image, its pixels' corner and centre, previous, note); ``fail``: the
    indexes (in call order) it cannot describe."""

    def __init__(self, fail: tuple[int, ...] = ()) -> None:
        self.calls: list[dict] = []
        self.fail = fail

    def caption_image(self, image, previous=None, *, note=None):
        with Image.open(image) as im:
            rgb = im.convert("RGB")
            corner, centre = rgb.getpixel((1, 1)), rgb.getpixel((rgb.width // 2, rgb.height // 2))
        self.calls.append({"image": Path(image), "corner": corner, "centre": centre, "previous": previous,
                           "note": note})  # fmt: skip
        n = len(self.calls) - 1
        if n in self.fail:
            return CaptionResult(None, "timeout", 1.0, "director@test", caption_request_sha256(note))
        return CaptionResult(f"{DESCRIPTION} Photo {n}.", None, 1.0, "director@test", caption_request_sha256(note))


def _rig(tmp_path: Path, mode: str, *, director=None, script=train_ok, model=None, edited=()) -> tuple[BgRig, str]:
    """An actor of nine photos whose captions the director drafted (``edited``: those the user wrote), the setting."""
    rig = BgRig(tmp_path, script=script, **({} if model is None else {"model": model}))
    aid = rig.actor()
    for i, photo in enumerate(rig.cast.rows.photos(aid)):
        if i not in edited:
            rig.cast.rows.update_photo(photo["photo_id"], {"caption_origin": "drafted"})
    rig.cast.captioner = director
    rig.runner.set_background_mode(mode)
    return rig, aid


def _run(rig: BgRig, aid: str) -> tuple[dict, Path, dict]:
    rig.runner.start(aid)
    job = rig.wait()
    assert job["state"] == "done", job
    job_dir = rig.settings.training_jobs_dir / job["job_id"]
    return job, job_dir, json.loads((job_dir / backgrounds.PREPARED_FILE).read_text(encoding="utf-8"))


def _photo_colour(i: int) -> tuple[int, int, int]:
    return (i * 20 % 255, 100, 140)  # JobRig.actor's photo i


@pytest.mark.parametrize("mode", ["grey", "varied"])
def test_a_replaced_background_is_described_from_the_prepared_image(tmp_path, mode) -> None:
    director = DescribingDirector()
    rig, aid = _rig(tmp_path, mode, director=director)
    try:
        job, job_dir, record = _run(rig, aid)
        request = rig.children[0].config
        assert [c.command for c in rig.children] == ["backgrounds", "preprocess", "train"]
        # The describer received each prepared image (the person on the plain colour), not the crop.
        assert [c["image"] for c in director.calls] == [Path(i["dest"]) for i in request["items"]]
        for call, item in zip(director.calls, request["items"], strict=True):
            assert call["image"].parent.name == backgrounds.PREPARED_DIR and call["image"].is_file()
            assert call["corner"] == tuple(item["color"])  # the repainted background, as trained
            name = item["background"]
            assert call["note"] == backgrounds.CAPTION_NOTE_PLAIN.format(background=name)
            assert f"plain {name} studio background" in call["note"] and "exactly as the model learns it" in call["note"]
        assert director.calls[0]["previous"] is None and director.calls[1]["previous"] == f"{DESCRIPTION} Photo 0."
        # The request text sent: the caption task, then the note.
        sent = caption_messages("data:image/png;base64,AA", None, director.calls[0]["note"])[0]["content"]
        assert sent.endswith(director.calls[0]["note"]) and "A girl ..." in sent
        assert caption_request_sha256(director.calls[0]["note"]) != caption_request_sha256()
        rows = _dataset(rig, job["job_id"])
        assert [r["video"] for r in rows] == [f"prepared/{Path(i['dest']).name}" for i in request["items"]]
        for i, (row, item) in enumerate(zip(rows, request["items"], strict=True)):
            assert row["caption"] == backgrounds.described_caption(f"{DESCRIPTION} Photo {i}.", mode, i)
            assert "forest" not in row["caption"] and "photo " not in row["caption"]  # not the Cast's crop caption
            assert row["caption"].endswith(f"Plain {item['background']} studio background.")
        captions = record["captions"]
        assert (captions["source"], captions["described"], captions["kept"], captions["reason"]) == ("prepared", 9, 0,
                                                                                                    None)  # fmt: skip
        assert job["dataset"]["backgrounds"]["captions"]["described"] == 9
    finally:
        rig.close()


def test_a_masked_crop_is_described_as_the_person_alone(tmp_path) -> None:
    director = DescribingDirector()
    rig, aid = _rig(tmp_path, "mask", director=director)
    try:
        job, job_dir, record = _run(rig, aid)
        request = rig.children[0].config
        # The describer received the person cut out onto the plain neutral background (written by the step).
        assert [c["image"] for c in director.calls] == [Path(i["person"]) for i in request["items"]]
        assert all(c["image"].name.endswith(backgrounds.PERSON_SUFFIX) for c in director.calls)
        for i, call in enumerate(director.calls):
            assert call["corner"] == backgrounds.PERSON_BACKGROUND[1]  # the photo's background is gone
            assert call["centre"] == _photo_colour(i)  # the person is the crop's own pixels
            assert call["note"] == backgrounds.CAPTION_NOTE_PERSON
            assert "leave out the background, the place and the setting entirely" in call["note"]
        # The trainer gets the crops as they are (the loss masks name them) and captions of the person only.
        rows = _dataset(rig, job["job_id"])
        assert all(r["video"].startswith("stills/") for r in rows)
        masks = backgrounds.read_masks(job_dir / backgrounds.LOSS_MASKS_FILE)
        assert [m["media"] for m in masks["items"]] == [r["video"] for r in rows]
        for i, row in enumerate(rows):
            assert row["caption"] == backgrounds.strip_setting(f"{DESCRIPTION} Photo {i}.")
            assert "background" not in row["caption"].lower() and "forest" not in row["caption"]
            assert row["caption"].startswith("A girl with dark hair in a blue top")
        todays = [p["caption"] for p in rig.cast.rows.photos(aid)]
        assert job["dataset"]["set_sha256"] != backgrounds_set_digest(rig, aid, todays)  # the set is what it trains
        assert record["captions"]["source"] == "person" and record["captions"]["described"] == 9
        assert record["used"] == "mask" and record["loss_masks"]["file"] == backgrounds.LOSS_MASKS_FILE
    finally:
        rig.close()


def backgrounds_set_digest(rig: BgRig, aid: str, captions: list[str]) -> str:
    from i_am_the_director_now.training import dataset

    photos = rig.cast.rows.photos(aid)
    return dataset.set_digest([(p["crop_sha256"], c) for p, c in zip(photos, captions, strict=True)])


def test_keep_is_unchanged_and_the_director_is_not_asked(tmp_path) -> None:
    director = DescribingDirector()
    rig, aid = _rig(tmp_path, "keep", director=director)
    try:
        job, _job_dir, record = _run(rig, aid)
        assert director.calls == [] and "captions" not in record
        assert [r["caption"] for r in _dataset(rig, job["job_id"])] == [f"a woman with dark hair, photo {i}"
                                                                         for i in range(9)]  # fmt: skip
        assert job["dataset"]["backgrounds"] == {"mode": "keep", "used": "keep", "reason": None, "model": None, "s": None}
    finally:
        rig.close()


def test_without_the_model_the_captions_are_todays_and_say_why(tmp_path) -> None:
    missing = SimpleNamespace(path=None, reason="the background-removal model (BiRefNet) is not installed",
                              sha256=None, id=None)  # fmt: skip
    director = DescribingDirector()
    rig, aid = _rig(tmp_path, "mask", director=director, model=missing)
    try:
        job, _job_dir, record = _run(rig, aid)
        assert director.calls == [] and [c.command for c in rig.children] == ["preprocess", "train"]
        assert [r["caption"] for r in _dataset(rig, job["job_id"])] == [f"a woman with dark hair, photo {i}"
                                                                         for i in range(9)]  # fmt: skip
        captions = job["dataset"]["backgrounds"]["captions"]
        assert (captions["source"], captions["described"]) == ("crop", 0)
        assert captions["reason"] == "the backgrounds were kept, so the captions describe the crops as they are"
        assert "not installed" in job["dataset"]["backgrounds"]["reason"] and record["captions"] == captions
    finally:
        rig.close()


def test_a_failed_background_step_trains_todays_captions(tmp_path) -> None:
    def broken(child):
        if child.command == "backgrounds":
            child.exit(1)
            return
        train_ok(child)

    director = DescribingDirector()
    rig, aid = _rig(tmp_path, "grey", director=director, script=broken)
    try:
        job, _job_dir, _record = _run(rig, aid)
        assert director.calls == []
        assert [r["caption"] for r in _dataset(rig, job["job_id"])] == [f"a woman with dark hair, photo {i}"
                                                                         for i in range(9)]  # fmt: skip
        bg = job["dataset"]["backgrounds"]
        assert bg["used"] == "keep" and bg["reason"].startswith("the background step failed")
        assert bg["captions"]["source"] == "crop" and "kept" in bg["captions"]["reason"]
    finally:
        rig.close()


def test_the_users_captions_and_undescribed_photos_keep_todays_caption(tmp_path) -> None:
    director = DescribingDirector(fail=(2,))  # the third photo the director is asked about fails
    rig, aid = _rig(tmp_path, "grey", director=director, edited=(0, 5))
    try:
        job, _job_dir, record = _run(rig, aid)
        request = rig.children[0].config
        asked = [Path(i["dest"]) for k, i in enumerate(request["items"]) if k not in (0, 5)]
        assert [c["image"] for c in director.calls] == asked  # the user's captions are not re-described
        rows = _dataset(rig, job["job_id"])
        failed = request["items"].index(next(i for i in request["items"] if Path(i["dest"]) == asked[2]))
        for k, row in enumerate(rows):
            if k in (0, 5, failed):  # today's caption with the grey caption rule
                assert row["caption"] == backgrounds.training_caption(f"a woman with dark hair, photo {k}", "grey", k)
            else:
                assert row["caption"].startswith("A girl with dark hair")
        images = {i["photo_id"]: i for i in record["captions"]["images"]}
        reasons = [images[i["photo_id"]]["reason"] for i in request["items"]]
        assert reasons[0] == reasons[5] == "the user's caption"
        assert reasons[failed] == "the director could not describe it (timeout)"
        assert record["captions"]["described"] == 6 and record["captions"]["kept"] == 3
    finally:
        rig.close()


def test_without_the_director_the_captions_are_todays_and_say_why(tmp_path) -> None:
    rig, aid = _rig(tmp_path, "mask", director=None)
    try:
        job, _job_dir, record = _run(rig, aid)
        assert [r["caption"] for r in _dataset(rig, job["job_id"])] == [f"a woman with dark hair, photo {i}"
                                                                         for i in range(9)]  # fmt: skip
        assert record["captions"]["reason"] == "the director is not running, so the captions describe the crops as " \
                                               "they are"  # fmt: skip
        assert record["used"] == "mask"  # the loss is still masked
    finally:
        rig.close()


def test_the_masked_outputs_and_the_notes() -> None:
    image = np.zeros((448, 768, 3), np.uint8)
    image[:] = (30, 160, 60)  # a green "forest"
    image[100:400, 300:500] = (200, 120, 90)  # the person
    alpha = np.zeros((448, 768), np.float32)
    alpha[100:400, 300:500] = 1.0
    record, out, person = backgrounds.masked_outputs(image, alpha)
    assert not record["guarded"] and out.shape == person.shape == image.shape
    assert tuple(person[5, 5]) == backgrounds.PERSON_BACKGROUND[1] and tuple(person[250, 400]) == (200, 120, 90)
    assert tuple(out[250, 400]) == (200, 120, 90) and tuple(out[5, 5]) != (30, 160, 60)  # the overlay dims outside
    assert backgrounds.caption_note("mask", 3) == backgrounds.CAPTION_NOTE_PERSON
    assert "plain light grey studio background" in backgrounds.caption_note("varied", 0)
    assert backgrounds.described_caption("The background is a forest.", "grey", 0) == ""  # nothing of the person
    # Post-S13 C2f (live, the real director on Wren): a description that names the plain background inside the
    # sentence about the person kept only its later sentences ("She is wearing ...").
    live = {
        "A young woman with dark hair in two braids stands against a plain neutral grey studio background. She is "
        "wearing a green t-shirt.":
            "A young woman with dark hair in two braids stands. She is wearing a green t-shirt.",
        "A young woman with dark braided hair is shown on a plain neutral grey studio background, facing the camera.":
            "A young woman with dark braided hair is shown, facing the camera.",
        "A close-up of a young woman with braids in front of a plain grey studio background. The lighting is even.":
            "A close-up of a young woman with braids. The lighting is even.",
        "A young woman with braids, set against a plain warm beige backdrop. Neutral expression.":
            "A young woman with braids. Neutral expression.",
        "A braid falls on her shoulder against a plain grey background.": "A braid falls on her shoulder.",
        "The background is a plain neutral grey studio background.": "",
        # the live re-run: the phrase took the clause's last words and left its verb ("... and is.")
        "The person is wearing a green t-shirt and is set against a plain neutral grey studio background.":
            "The person is wearing a green t-shirt.",
        "A young woman is against a plain grey background, smiling.": "A young woman, smiling.",
    }  # fmt: skip
    for given, kept in live.items():
        assert backgrounds.strip_setting(given) == kept, given
    assert backgrounds.described_caption(next(iter(live)), "grey", 0) == (
        "A young woman with dark hair in two braids stands. She is wearing a green t-shirt. Plain neutral grey studio "
        "background.")  # fmt: skip
    assert backgrounds.described_caption(next(iter(live)), "mask", 0) == (
        "A young woman with dark hair in two braids stands. She is wearing a green t-shirt.")
    assert backgrounds.person_file(Path("J") / "prepared" / "p1.png") == Path("J") / "prepared" / "p1.person.png"
