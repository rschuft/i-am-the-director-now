"""The ``face`` background setting, "Face and hair only" (post-S13 W14): the loss counts only the head.

The Owner (2026-11-27): "... specify that we want the face only and remove everything other than face and hair." The
rule (``training/backgrounds.py``, predeclared in ``dev/train_w14/PREDECLARED.md`` before the code): the photo's face
box (the face its chosen box holds, else its only face) widened 0.7 face heights up, 1.0 face width either side of its
centre and 0.1 face heights below the chin, mapped into the crop and clipped; a 32 px cell is inside when its centre
is; the loss counts the cells that are inside and the person's (``mask``'s rule). A photo without a face box, or with
fewer than 3 % of the crop's cells in its head region (or, after BiRefNet, trained), is left out, never trained
unmasked; with fewer than the minimum photo count left the training is refused. The background step is the fake
driver of ``training_fakes.py`` (the real ``mask_item`` on an ellipse); the director is a recording fake.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from i_am_the_director_now.cast import geometry as geo
from i_am_the_director_now.models.formats import read_safetensors_header
from i_am_the_director_now.steering.clothing import mentions_clothing
from i_am_the_director_now.training import backgrounds, jobs, recipe

from .test_training import TrainRig, _client, _ready_actor, _wait_job
from .test_training_backgrounds import FAKE_MODEL, BgRig, _dataset
from .test_training_captions import DESCRIPTION, DescribingDirector
from .training_fakes import fake_backgrounds, train_ok

B = backgrounds.MASK_BLOCK_PX
W, H = 768, 448  # the landscape bucket: 24 x 14 = 336 cells
CROP = geo.Box(0, 0, W, H)  # a chosen box the size of its crop: photo pixels are crop pixels


def _row(faces: list[geo.Face], box: geo.Box | None = CROP, size: tuple[int, int] = (W, H), pid: str = "p") -> dict:
    """A Cast photo row as the job reads it (the JSON columns)."""
    return {"photo_id": pid, "faces_json": json.dumps({"faces": [f.to_json() for f in faces]}),
            "box_json": None if box is None else json.dumps(box.to_json()), "crop_width": size[0],
            "crop_height": size[1]}  # fmt: skip


def _face(x: float, y: float, w: float, h: float) -> geo.Face:
    return geo.Face(x, y, w, h, 0.9)


# --- the predeclared numbers ------------------------------------------------------------------------------------------


def test_the_setting_its_label_and_its_predeclared_rule() -> None:
    assert backgrounds.MODES == ("keep", "grey", "varied", "mask", "face") and backgrounds.FACE == "face"
    assert backgrounds.LABELS["face"] == "Face and hair only" and backgrounds.DEFAULT_MODE == "mask"
    assert not backgrounds.replaces("face") and backgrounds.MASKING == ("mask", "face")
    assert backgrounds.face_rule() == {"block_px": 32, "dilate_px": 8, "token_coverage": 0.10,
                                       "head": {"above": 0.7, "side": 1.0, "below": 0.1, "cells": "centre"},
                                       "min_fraction": 0.03}  # fmt: skip
    assert backgrounds.rule_for("face") == backgrounds.face_rule() and backgrounds.rule_for("mask") == backgrounds.mask_rule()
    text = Path(__file__).resolve().parents[2].joinpath("dev", "train_w14", "PREDECLARED.md").read_text(encoding="utf-8")
    for fixed in ("`FACE_ABOVE = 0.7`", "`FACE_SIDE = 1.0`", "`FACE_BELOW = 0.1`", "`FACE_MIN_FRACTION = 0.03`",
                  "at least **11 cells**"):  # fmt: skip
        assert fixed in text


def test_the_minimum_is_eleven_of_336_cells() -> None:
    assert backgrounds.enough_cells(11, 336) and not backgrounds.enough_cells(10, 336)
    assert not backgrounds.enough_cells(0, 0)


# --- the head region: widening, clipping, the chin cut ---------------------------------------------------------------


def test_the_face_box_is_widened_by_the_predeclared_factors() -> None:
    face = _face(400, 300, 100, 120)
    assert backgrounds.head_region(face, CROP, W, H) == (350.0, 216.0, 550.0, 432.0)  # 0.7 h up, 1.0 w aside, 0.1 h down
    cells = backgrounds.head_cells((350.0, 216.0, 550.0, 432.0), W, H)
    assert cells.shape == (14, 24) and cells.sum() == 36
    assert cells[7:13, 11:17].all() and not cells[:7].any() and not cells[13:].any()
    assert not cells[:, :11].any() and not cells[:, 17:].any()


def test_the_region_is_mapped_into_the_crop_of_a_scaled_box() -> None:
    box = geo.Box(100, 50, 600, 350)  # the crop is this box resized to 768x448 (x 1.28)
    region = backgrounds.head_region(_face(300, 100, 100, 120), box, W, H)
    assert region[0] == pytest.approx(192.0) and region[2] == pytest.approx(448.0)
    assert region[1] == 0.0  # 0.7 face heights up reach above the box: clipped at the crop's top
    assert region[3] == pytest.approx((100 + 120 + 12 - 50) * 1.28)


@pytest.mark.parametrize("face, expected", [
    (_face(700, 380, 60, 60), (670.0, 338.0, 768.0, 446.0)),  # the right edge
    (_face(-20, -10, 80, 90), (0.0, 0.0, 100.0, 89.0)),  # the top-left corner (a face partly outside)
    (_face(300, 420, 80, 80), (260.0, 364.0, 420.0, 448.0)),  # the bottom
])  # fmt: skip
def test_the_widening_is_clipped_at_the_crops_edges(face, expected) -> None:
    region = backgrounds.head_region(face, CROP, W, H)
    assert region == pytest.approx(expected)
    cells = backgrounds.head_cells(region, W, H)
    left, top, right, bottom = region
    ys, xs = np.nonzero(cells)
    assert ((xs + 0.5) * B >= left).all() and ((xs + 0.5) * B < right).all()
    assert ((ys + 0.5) * B >= top).all() and ((ys + 0.5) * B < bottom).all()


def test_the_chin_cut_keeps_the_neck_the_collar_and_the_shoulders_out() -> None:
    face = _face(330, 60, 110, 130)  # the chin at y = 190; the region ends 0.1 face heights below it, at 203
    region = backgrounds.head_region(face, CROP, W, H)
    assert region[3] == pytest.approx(203.0)
    alpha = np.ones((H, W), np.float32)  # the person everywhere: head, neck, collar, shoulders, body
    record = backgrounds.face_mask_record(alpha, region)
    rows = np.array([[c == "1" for c in r] for r in record["rows"]])
    assert record["person_tokens"] == 336 and not record["left_out"]
    trained_rows = np.nonzero(rows.any(axis=1))[0]
    assert trained_rows.max() == 5  # row 5's centre (176) is above 203; row 6's (208) is not
    assert (trained_rows.max() + 1) * B <= region[3] + B / 2  # at most half a cell past the line
    assert not rows[6:].any()  # nothing below: the collar (0.4 face heights under the chin) and the shoulders
    assert record["rows"] == record["head_rows"] and record["loss_tokens"] == record["head_tokens"]


def test_the_trained_cells_are_the_person_inside_the_head() -> None:
    face = _face(330, 60, 110, 130)
    region = backgrounds.head_region(face, CROP, W, H)
    alpha = np.zeros((H, W), np.float32)
    alpha[96:448, 300:470] = 1.0  # the person's head and body (the background beside the head is not hers)
    record = backgrounds.face_mask_record(alpha, region)
    person = np.array([[c == "1" for c in r] for r in record["person_rows"]])
    head = np.array([[c == "1" for c in r] for r in record["head_rows"]])
    trained = np.array([[c == "1" for c in r] for r in record["rows"]])
    assert (trained == (person & head)).all() and trained.sum() == record["loss_tokens"]
    assert person.sum() > trained.sum() and head.sum() > trained.sum()  # the body and the empty sides drop out
    assert record["fraction"] == round(trained.sum() / 336, 4) and record["guarded"] is False


# --- the face box: several faces, none -------------------------------------------------------------------------------


def test_several_faces_take_the_one_the_chosen_box_holds() -> None:
    left, right = _face(100, 120, 80, 100), _face(520, 100, 120, 150)  # in a 1600x900 photo
    around_left = geo.Box(0, 0, 500, 292)
    plan = backgrounds.head_plan(_row([right, left], around_left, pid="a"))
    expected = backgrounds.head_region(left, around_left, W, H)
    assert plan["reason"] is None and plan["head"] == [round(v, 2) for v in expected]
    around_right = geo.Box(400, 0, 500, 292)
    assert backgrounds.head_plan(_row([right, left], around_right))["head"] == [
        round(v, 2) for v in backgrounds.head_region(right, around_right, W, H)]  # fmt: skip
    assert backgrounds.face_box([left, right], geo.Box(1200, 600, 300, 175)) is None  # a box around neither
    assert backgrounds.head_plan(_row([left, right], geo.Box(1200, 600, 300, 175)))["reason"] == backgrounds.NO_FACE


def test_one_face_is_the_face_box_even_without_a_chosen_box_holding_it() -> None:
    face = _face(330, 60, 110, 130)
    assert backgrounds.face_box([face], geo.Box(0, 0, 200, 117)) is face  # its centre is outside this box
    assert backgrounds.face_box([face], None) is face


@pytest.mark.parametrize("row", [
    _row([]),  # no face detected (or no detector when it was added: a drawn box)
    _row([], geo.Box(10, 10, 384, 224)),  # a box the user drew is a crop box, not a face box
    _row([_face(330, 60, 110, 130)], None),  # no chosen box
])  # fmt: skip
def test_no_face_box_leaves_the_photo_out(row) -> None:
    plan = backgrounds.head_plan(row)
    assert (plan["reason"], plan["head"], plan["head_tokens"]) == (backgrounds.NO_FACE, None, 0)


def test_a_head_region_under_the_minimum_leaves_the_photo_out() -> None:
    big = backgrounds.head_plan(_row([_face(330, 60, 110, 130)]))
    assert big["reason"] is None and big["head_tokens"] >= 11
    tiny = backgrounds.head_plan(_row([_face(370, 200, 30, 36)]))  # a face about 36 px tall: 2 x 2 cells of head
    assert tiny["reason"] == backgrounds.TOO_SMALL and 0 < tiny["head_tokens"] < 11
    outside = backgrounds.head_plan(_row([_face(900, 100, 100, 120)]))  # the only face, outside the crop
    assert outside["reason"] == backgrounds.TOO_SMALL and outside["head_tokens"] == 0


def test_too_little_of_the_person_in_the_head_leaves_the_photo_out_after_the_step() -> None:
    region = backgrounds.head_region(_face(330, 60, 110, 130), CROP, W, H)
    alpha = np.zeros((H, W), np.float32)
    alpha[100:110, 380:390] = 1.0  # a speck of the person in the head region (the matte missed her)
    record = backgrounds.face_mask_record(alpha, region)
    assert record["left_out"] and record["reason"] == backgrounds.NOT_FOUND and 0 < record["loss_tokens"] < 11
    assert record["guarded"] is False  # never trained unmasked


def test_the_outputs_overlay_and_the_head_crop_for_the_describer() -> None:
    region = backgrounds.head_region(_face(330, 60, 110, 130), CROP, W, H)
    image = np.full((H, W, 3), 90, np.uint8)
    alpha = np.zeros((H, W), np.float32)
    alpha[40:448, 300:470] = 1.0
    record, overlay, head = backgrounds.face_outputs(image, alpha, region)
    assert overlay.shape == image.shape and (overlay[0, 0] != 90).any()  # outside the loss: dimmed and tinted
    assert head.shape == (203 - 0, 495 - 275, 3)  # the head region's pixels (275..495 x 0..203)
    assert tuple(head[1, 1]) == backgrounds.PERSON_BACKGROUND[1]  # beside the head: the plain background
    assert tuple(head[100, 100]) == (90, 90, 90)  # the person's own pixels
    item = {"photo_id": "p", "media": "stills/p.png", "head": list(region)}
    entry, _out, _person, extra = backgrounds.mask_item("face", item, image, alpha)
    assert (entry["width"], entry["height"], entry["media"]) == (W, H, "stills/p.png") and entry["rows"] == record["rows"]
    assert extra == {"trained_fraction": record["fraction"], "left_out": False}


def test_the_notes_and_the_refusal_say_it_plainly() -> None:
    assert backgrounds.left_out_note(0) is None
    assert backgrounds.left_out_note(1) == "1 photo left out: the face is too small or not found"
    assert backgrounds.left_out_note(3) == "3 photos left out: the face is too small or not found"
    text = backgrounds.too_few_text(5, 8)
    assert "8 photos" in text and "5 have one" in text and "closer photos" in text


def test_the_request_carries_each_head_and_the_face_rule() -> None:
    item = {"photo_id": "p1", "src": Path("J/stills/p1.png"), "media": "stills/p1.png", "head": (1, 2, 3, 4)}
    request = backgrounds.request_for(Path("J"), [item], "face", Path("m"), "s")
    assert request["mode"] == "face" and request["rule"] == backgrounds.face_rule()
    assert request["masks_file"] == str(Path("J") / backgrounds.LOSS_MASKS_FILE)
    assert request["items"][0]["head"] == [1.0, 2.0, 3.0, 4.0] and "color" not in request["items"][0]
    assert request["items"][0]["person"] == str(Path("J") / "prepared" / "p1.person.png")


# --- the job ----------------------------------------------------------------------------------------------------------


def _face_rig(tmp_path: Path, script=train_ok, model=FAKE_MODEL, photos: int = 10, director=None,
              no_face: tuple[int, ...] = (), small: tuple[int, ...] = ()) -> tuple[BgRig, str, list[str]]:  # fmt: skip
    """An actor of ``photos`` photos (the fake detector's one face each), the setting ``face``; ``no_face``: those
    photos lose their detected face, ``small``: their face is made tiny (both inside the chosen box)."""
    rig = BgRig(tmp_path, script=script, model=model)
    aid = rig.actor(photos=photos)
    ids = [p["photo_id"] for p in rig.cast.rows.photos(aid)]
    for i, pid in enumerate(ids):
        row = rig.cast.rows.photos(aid)[i]
        rig.cast.rows.update_photo(pid, {"caption_origin": "drafted"})
        if i in no_face:
            rig.cast.rows.update_photo(pid, {"faces_json": json.dumps({"detector": "fake-detector", "faces": []})})
        elif i in small:
            box = geo.Box.from_json(json.loads(row["box_json"]))
            tiny = geo.Face(box.x + box.w / 2 - 10, box.y + box.h / 2 - 12, 20, 24, 0.9)
            rig.cast.rows.update_photo(pid, {"faces_json": json.dumps({"detector": "fake-detector",
                                                                       "faces": [tiny.to_json()]})})  # fmt: skip
    rig.cast.captioner = director
    rig.runner.set_background_mode("face")
    return rig, aid, ids


def test_a_face_job_trains_the_head_only_and_records_every_photo_left_out(tmp_path) -> None:
    def script(child):
        if child.command == "backgrounds":
            fake_backgrounds(child, tiny=(2,))  # the third photo it is given: the matte finds a speck of her
            return
        train_ok(child)

    rig, aid, ids = _face_rig(tmp_path, script=script, photos=11, no_face=(0,), small=(1,))
    try:
        plan = rig.runner.view()["face_plans"][aid]
        assert (plan["photos"], plan["kept"], plan["can_train"]) == (11, 9, True)
        assert plan["note"] == "2 photos left out: the face is too small or not found"
        assert [(i["photo_id"], i["reason"]) for i in plan["left_out"]] == [(ids[0], "no_face"), (ids[1], "too_small")]
        rig.runner.start(aid)
        job = rig.wait()
        assert job["state"] == "done", job
        assert [c.command for c in rig.children] == ["backgrounds", "preprocess", "train"]
        job_dir = rig.settings.training_jobs_dir / job["job_id"]
        request = rig.children[0].config
        assert request["mode"] == "face" and request["rule"] == backgrounds.face_rule()
        assert [i["photo_id"] for i in request["items"]] == ids[2:]  # the two known before never reach the step
        assert all(len(i["head"]) == 4 for i in request["items"])
        # The trainer: the crops as they are, the photos left after the step, their head masks only.
        masks_file = job_dir / backgrounds.LOSS_MASKS_FILE
        assert rig.children[2].extra == [str(masks_file)]
        rows = _dataset(rig, job["job_id"])
        trained = [pid for pid in ids[2:] if pid != ids[4]]  # the step's third item is ids[4]
        assert [r["video"] for r in rows] == [f"stills/{pid}.png" for pid in trained] and len(trained) == 8
        masks = backgrounds.read_masks(masks_file)
        assert masks["rule"] == backgrounds.face_rule() and [m["media"] for m in masks["items"]] == [r["video"] for r in rows]
        for m in masks["items"]:
            head = sum(r.count("1") for r in m["head_rows"])
            assert not m["left_out"] and m["loss_tokens"] >= 11 and head == m["head_tokens"] < m["tokens"] == 336
            assert all(not (t == "1" and h == "0") for row_t, row_h in zip(m["rows"], m["head_rows"], strict=True)
                       for t, h in zip(row_t, row_h, strict=True))  # every trained cell is in the head  # fmt: skip
        # The record: every photo left out, and why.
        record = json.loads((job_dir / backgrounds.PREPARED_FILE).read_text(encoding="utf-8"))
        assert (record["mode"], record["used"], record["reason"]) == ("face", "face", None)
        assert [(i["photo_id"], i["reason"]) for i in record["left_out"]] == [
            (ids[0], "no_face"), (ids[1], "too_small"), (ids[4], "not_found")]  # fmt: skip
        assert [i["photo_id"] for i in record["images"]] == trained
        bg = job["dataset"]["backgrounds"]
        assert (bg["mode"], bg["used"]) == ("face", "face") and bg["left_out"] == record["left_out"]
        assert bg["loss_masks"]["rule"] == backgrounds.face_rule() and bg["loss_masks"]["guarded"] == []
        assert job["dataset"]["photos"] == 8
        view = rig.runner.prepared_view(job["job_id"])
        assert view["left_out_note"] == "3 photos left out: the face is too small or not found"
        assert [i["text"] for i in view["left_out"]] == ["no face found", "the face is too small",
                                                         "too little of the face and hair found"]  # fmt: skip
        # The LoRA's header records the mode, the predeclared rule and the photos left out.
        lora = rig.settings.trained_lora_dir / job["lora_id"] / f"{job['lora_id']}.safetensors"
        header = json.loads(read_safetensors_header(lora).metadata["iatdn.dataset"])
        assert header["backgrounds"]["mode"] == "face" and header["backgrounds"]["used"] == "face"
        assert header["backgrounds"]["loss_masks"]["rule"] == backgrounds.face_rule()
        assert [i["reason"] for i in header["backgrounds"]["left_out"]] == ["no_face", "too_small", "not_found"]
        assert header["photos"] == 8
    finally:
        rig.close()


def test_too_few_photos_left_is_refused_before_anything(tmp_path) -> None:
    rig, aid, ids = _face_rig(tmp_path, photos=9, no_face=(0,), small=(5,))
    try:
        plan = rig.runner.view()["face_plans"][aid]
        assert (plan["kept"], plan["can_train"]) == (7, False) and "closer photos" in plan["refusal"]
        with pytest.raises(jobs.TrainingRejected, match="closer photos") as caught:
            rig.runner.start(aid)
        assert str(caught.value) == backgrounds.too_few_text(7, recipe.MIN_PHOTOS)
        assert rig.children == [] and rig.host.calls == [] and not rig.runner.running  # nothing created or paused
    finally:
        rig.close()


def test_all_photos_left_out_is_refused(tmp_path) -> None:
    rig, aid, _ids = _face_rig(tmp_path, photos=9, no_face=tuple(range(9)))
    try:
        plan = rig.runner.view()["face_plans"][aid]
        assert (plan["kept"], plan["note"]) == (0, "9 photos left out: the face is too small or not found")
        with pytest.raises(jobs.TrainingRejected, match="0 have one"):
            rig.runner.start(aid)
        assert rig.children == []
    finally:
        rig.close()


def test_too_few_left_after_the_step_fails_the_job_with_the_record(tmp_path) -> None:
    def script(child):
        if child.command == "backgrounds":
            fake_backgrounds(child, tiny=(0,))
            return
        train_ok(child)

    rig, aid, ids = _face_rig(tmp_path, script=script, photos=9, no_face=(3,))  # 8 known kept, then 7
    try:
        rig.runner.start(aid)
        job = rig.wait()
        assert job["state"] == "failed" and "closer photos" in job["message"], job
        assert [c.command for c in rig.children] == ["backgrounds"]  # nothing encoded or trained
        assert "resume" in rig.host.calls  # rendering resumed
        record = json.loads((rig.settings.training_jobs_dir / job["job_id"] / backgrounds.PREPARED_FILE)
                            .read_text(encoding="utf-8"))  # fmt: skip
        assert [(i["photo_id"], i["reason"]) for i in record["left_out"]] == [(ids[3], "no_face"), (ids[0], "not_found")]
        assert job["dataset"]["backgrounds"]["left_out"] == record["left_out"]
    finally:
        rig.close()


def test_without_the_model_a_face_training_fails_and_never_trains_unmasked(tmp_path) -> None:
    missing = SimpleNamespace(path=None, reason="the background-removal model (BiRefNet) is not installed", sha256=None,
                              id=None)  # fmt: skip
    rig, aid, _ids = _face_rig(tmp_path, model=missing)
    try:
        rig.runner.start(aid)
        job = rig.wait()
        assert job["state"] == "failed" and "not installed" in job["message"] and "outfit" in job["message"]
        assert rig.children == [] and "pause" not in rig.host.calls  # failed before rendering paused
    finally:
        rig.close()


def test_a_failed_face_step_fails_the_job_instead_of_training_unmasked(tmp_path) -> None:
    def script(child):
        if child.command == "backgrounds":
            child.exit(1)
            return
        train_ok(child)

    rig, aid, _ids = _face_rig(tmp_path, script=script)
    try:
        rig.runner.start(aid)
        job = rig.wait()
        assert job["state"] == "failed" and "the background step failed" in job["message"], job
        assert [c.command for c in rig.children] == ["backgrounds"]
        assert job["dataset"]["backgrounds"]["used"] == "keep" and "the background step failed" in \
            job["dataset"]["backgrounds"]["reason"]  # fmt: skip
    finally:
        rig.close()


def test_the_step_is_labelled_as_finding_the_face_and_hair(tmp_path) -> None:
    import threading

    gate, seen = threading.Event(), threading.Event()

    def held(child):
        if child.command == "backgrounds":
            child.emit("matte", index=3, total=10, photo_id="p", s=0.2)
            seen.set()
            gate.wait(30)
            return
        train_ok(child)

    rig, aid, _ids = _face_rig(tmp_path, script=held)
    try:
        rig.runner.start(aid)
        assert seen.wait(30)
        for _ in range(3000):
            if rig.runner.job_view()["step"] == 3:
                break
            threading.Event().wait(0.01)
        view = rig.runner.job_view()
        assert (view["label"], view["step"], view["total"]) == (jobs.FACE_MASKS_LABEL, 3, 10)
        assert view["label"] == "Finding the face and hair in each photo"
        rig.runner.cancel()
        gate.set()
        assert rig.wait()["state"] == "cancelled"
    finally:
        rig.close()


def test_other_settings_have_no_face_plans(tmp_path) -> None:
    rig = BgRig(tmp_path)
    try:
        rig.actor()
        for mode in ("keep", "grey", "varied", "mask"):
            rig.runner.set_background_mode(mode)
            assert rig.runner.view()["face_plans"] is None
    finally:
        rig.close()


# --- the captions -----------------------------------------------------------------------------------------------------


def test_the_head_is_described_with_the_face_note_and_the_clothing_rule(tmp_path) -> None:
    director = DescribingDirector()
    rig, aid, ids = _face_rig(tmp_path, director=director)
    try:
        rig.runner.start(aid)
        job = rig.wait()
        assert job["state"] == "done", job
        request = rig.children[0].config
        assert [c["image"] for c in director.calls] == [Path(i["person"]) for i in request["items"]]
        for call, item in zip(director.calls, request["items"], strict=True):
            assert call["note"] == backgrounds.CAPTION_NOTE_FACE
            assert "only that person's face, hair" in call["note"] and "Leave out everything they wear" in call["note"]
            left, top, right, bottom = item["head"]
            with Image.open(call["image"]) as im:  # the person cut out, cropped to the head region's pixels
                assert im.size == (int(np.ceil(right)) - int(left), int(np.ceil(bottom)) - int(top))
            assert call["corner"] == backgrounds.PERSON_BACKGROUND[1]  # beside the head: the plain background
        rows = _dataset(rig, job["job_id"])
        for i, row in enumerate(rows):
            assert row["caption"] == backgrounds.face_caption(f"{DESCRIPTION} Photo {i}.")
            assert not mentions_clothing(row["caption"]) and "forest" not in row["caption"]
            assert row["caption"].startswith("A girl with dark hair")
        record = json.loads((rig.settings.training_jobs_dir / job["job_id"] / backgrounds.PREPARED_FILE)
                            .read_text(encoding="utf-8"))  # fmt: skip
        assert (record["captions"]["source"], record["captions"]["described"], record["captions"]["clothing_cut"]) == (
            "head", 10, 0)  # fmt: skip
    finally:
        rig.close()


def test_a_users_caption_is_kept_but_its_clothing_taken_out(tmp_path) -> None:
    director = DescribingDirector()
    rig, aid, ids = _face_rig(tmp_path, director=director)
    try:
        rig.cast.update_photo(ids[2], caption="A woman with dark curly hair and round glasses, wearing a red raincoat.")
        rig.cast.update_photo(ids[5], caption="A woman with dark hair, smiling.")
        rig.cast.update_photo(ids[7], caption="Wearing a yellow raincoat and blue jeans.")  # nothing but clothing
        rig.runner.start(aid)
        job = rig.wait()
        assert job["state"] == "done", job
        rows = {r["video"]: r["caption"] for r in _dataset(rig, job["job_id"])}
        assert rows[f"stills/{ids[2]}.png"] == "A woman with dark curly hair and round glasses."
        assert rows[f"stills/{ids[5]}.png"] == "A woman with dark hair, smiling."  # kept as written
        assert rows[f"stills/{ids[7]}.png"].startswith("A girl with dark hair")  # described by the director instead
        assert not any(mentions_clothing(c) for c in rows.values())
        described = [c["image"].name for c in director.calls]
        assert f"{ids[2]}.person.png" not in described and f"{ids[5]}.person.png" not in described
        assert f"{ids[7]}.person.png" in described
        record = json.loads((rig.settings.training_jobs_dir / job["job_id"] / backgrounds.PREPARED_FILE)
                            .read_text(encoding="utf-8"))  # fmt: skip
        captions = record["captions"]
        assert (captions["described"], captions["kept"], captions["clothing_cut"]) == (8, 2, 2)
        reasons = {i["photo_id"]: i["reason"] for i in captions["images"]}
        assert reasons[ids[2]] == reasons[ids[5]] == "the user's caption" and reasons[ids[7]] is None
    finally:
        rig.close()


def test_without_the_director_the_drafted_captions_get_the_face_rule(tmp_path) -> None:
    rig, aid, ids = _face_rig(tmp_path, director=None)
    try:
        rig.cast.rows.update_photo(ids[0], {"caption": "A woman with dark hair in a green coat on a forest trail."})
        rig.runner.start(aid)
        job = rig.wait()
        assert job["state"] == "done", job
        rows = {r["video"]: r["caption"] for r in _dataset(rig, job["job_id"])}
        assert rows[f"stills/{ids[0]}.png"] == "A woman with dark hair."
        assert not any(mentions_clothing(c) for c in rows.values())
    finally:
        rig.close()


# --- the downloads and the API ----------------------------------------------------------------------------------------


def test_birefnet_is_required_for_face() -> None:
    from i_am_the_director_now.models.manifest import BIREFNET
    from i_am_the_director_now.training.downloads import REQUIREMENTS

    birefnet = next(r for r in REQUIREMENTS if r.spec is BIREFNET)
    assert birefnet.for_mode("face") and backgrounds.FACE in backgrounds.USES_MODEL
    assert [m for m in backgrounds.MODES if birefnet.for_mode(m)] == ["grey", "varied", "mask", "face"]


def test_face_through_the_api_the_plans_and_the_refusal(tmp_path) -> None:
    rig = TrainRig(tmp_path)
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        r = c.put("/api/cast/training/backgrounds", json={"mode": "face"})
        assert r.status_code == 200, r.text
        training = r.json()["training"]
        assert training["backgrounds"]["mode"] == "face"
        assert {"id": "face", "label": "Face and hair only"} in training["backgrounds"]["modes"]
        aid = _ready_actor(c)["actor_id"]
        plan = c.get("/api/cast").json()["training"]["face_plans"][aid]
        assert (plan["kept"], plan["left_out"], plan["note"]) == (9, [], None)
        cast = rig.runtime.cast
        for photo in cast.rows.photos(aid)[:2]:
            cast.rows.update_photo(photo["photo_id"], {"faces_json": json.dumps({"faces": []})})
        plan = c.get("/api/cast").json()["training"]["face_plans"][aid]
        assert plan["note"] == "2 photos left out: the face is too small or not found" and not plan["can_train"]
        refused = c.post(f"/api/cast/actors/{aid}/train")
        assert refused.status_code == 409 and "closer photos" in refused.json()["detail"]
        assert refused.json()["training"]["running"] is None
        assert c.put("/api/cast/training/backgrounds", json={"mode": "hair"}).status_code == 422
        rig.runtime.training._backgrounds_model = lambda s: FAKE_MODEL
        c.put("/api/cast/training/backgrounds", json={"mode": "mask"})
        assert c.post(f"/api/cast/actors/{aid}/train").status_code == 202  # mask trains the same photos
        assert _wait_job(c)["training"]["last"][aid]["state"] == "done"
