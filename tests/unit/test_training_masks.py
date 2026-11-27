"""The ``mask`` background setting (post-S13 C2d): the loss counts only the person's tokens.

The rule (``training/backgrounds.py``, predeclared in ``dev/train_c2d/PREDECLARED.md``): the person's probability
dilated by 8 px, averaged per 32x32-pixel latent cell, a cell is the person's from a mean of 0.10; a crop whose person
cells are fewer than 5 % of its cells trains unmasked (the coverage guard). The job runs it in the background step's
process (the fake driver of ``training_fakes.py`` runs the real rule on an ellipse) and hands the masks file to the
trainer's ``train`` command; the pixels and captions stay as they are. The trainer-side path (the real
``ltx_trainer`` loss) is ``tests/contract/test_training_loss_mask.py``.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from i_am_the_director_now.training import backgrounds, driver, jobs

from .test_training import TrainRig, _client, _ready_actor, _wait_job
from .test_training_backgrounds import FAKE_MODEL, BgRig, _dataset
from .training_fakes import fake_backgrounds, train_ok

B = backgrounds.MASK_BLOCK_PX


def _alpha(h: int = 448, w: int = 768) -> np.ndarray:
    return np.zeros((h, w), np.float32)


# --- the rule: cells, threshold, dilation ---------------------------------------------------------------------------


def test_cells_are_the_latent_grid_and_a_whole_cell_person_is_exact() -> None:
    a = _alpha()
    a[2 * B:5 * B, 10 * B:13 * B] = 1.0  # exactly 3x3 cells
    grid, cells = backgrounds.token_mask(a, dilate_px=0)
    assert grid.shape == (448 // B, 768 // B) == (14, 24) and cells.shape == grid.shape
    assert grid.sum() == 9 and grid[2:5, 10:13].all()
    with pytest.raises(ValueError, match="whole number"):
        backgrounds.token_mask(np.zeros((40, 64), np.float32))


def test_the_coverage_threshold_keeps_edge_cells_upstreams_half_would_drop() -> None:
    a = _alpha()
    a[0:B, 0:int(B * 0.3)] = 1.0  # 30 % of cell (0, 0): upstream's > 0.5 drops it, the 0.10 rule keeps it
    a[0:B, 2 * B:2 * B + 3] = 1.0  # 3 columns = 9.4 % of cell (0, 2): below 0.10 without dilation
    grid, cells = backgrounds.token_mask(a, dilate_px=0)
    assert cells[0, 0] == pytest.approx(0.3, abs=0.02) and grid[0, 0]
    assert cells[0, 2] == pytest.approx(3 / 32) and not grid[0, 2]
    assert not cells[0, 0] > 0.5  # upstream's own rule (> 0.5) would not count it
    assert backgrounds.MASK_TOKEN_COVERAGE == 0.10


def test_the_dilation_keeps_a_hair_strand_and_its_neighbour_cell() -> None:
    a = _alpha()
    a[3 * B:6 * B, 5 * B - 2:5 * B] = 0.6  # a 2-px strand of hair at the right edge of column 4's cells
    plain, _ = backgrounds.token_mask(a, dilate_px=0)
    dilated, cells = backgrounds.token_mask(a)  # the rule: 8 px
    assert not plain[3:6, 4].any()  # 2/32 * 0.6 = 3.75 %: lost without the dilation
    assert dilated[3:6, 4].all() and dilated[3:6, 5].all()  # the strand's cell and the one it touches
    assert not dilated[3:6, 3].any() and not dilated[3:6, 6].any()  # 8 px reach no further
    assert cells[4, 4] == pytest.approx(0.6 * 10 / 32, abs=1e-6) and backgrounds.MASK_DILATE_PX == 8


def test_the_dilation_is_a_grey_max_filter() -> None:
    a = np.zeros((64, 64), np.float32)
    a[30, 30] = 0.7
    d = backgrounds._dilate(a, 3)
    assert d[27:34, 27:34].min() == pytest.approx(0.7) and d[26, 30] == 0 and d[30, 34] == 0
    assert np.array_equal(backgrounds._dilate(a, 0), a)


# --- the coverage guard -----------------------------------------------------------------------------------------------


def test_the_guard_trains_a_nearly_empty_mask_unmasked_and_says_so() -> None:
    a = _alpha()
    a[7 * B:8 * B, 12 * B:12 * B + 8] = 1.0  # a tiny figure: a few cells of 336 (with the dilation)
    record = backgrounds.loss_mask_record(a)
    assert record["guarded"] and record["fraction"] < backgrounds.MASK_MIN_FRACTION == 0.05
    assert record["loss_tokens"] == record["tokens"] == 336 and set("".join(record["rows"])) == {"1"}
    assert 1 <= record["person_tokens"] <= 6 and "1" in "".join(record["person_rows"])
    a[:, : 6 * B] = 1.0  # a quarter of the crop
    record = backgrounds.loss_mask_record(a)
    assert not record["guarded"] and record["rows"] == record["person_rows"]
    assert record["loss_tokens"] == record["person_tokens"] and record["fraction"] == pytest.approx(
        record["person_tokens"] / 336, abs=1e-4)  # fmt: skip


def test_the_guard_threshold_is_exclusive() -> None:
    cells = 14 * 24
    need = int(np.ceil(cells * backgrounds.MASK_MIN_FRACTION))  # 17 of 336
    a = _alpha()
    a[0:B, 0:need * B] = 1.0  # exactly `need` cells (dilation spills into row 1: count from the record)
    record = backgrounds.loss_mask_record(a, dilate_px=0)
    assert record["person_tokens"] == need and not record["guarded"]
    a[0:B, (need - 1) * B: need * B] = 0.0
    assert backgrounds.loss_mask_record(a, dilate_px=0)["guarded"]


def test_rows_parse_strictly() -> None:
    assert backgrounds.parse_rows(["01", "10"], 2, 2) == [[False, True], [True, False]]
    for rows, msg in ((["01"], "rows"), (["012", "100"], "cells"), (["0", "1"], "cells"), (["00", "00"], "nothing"),
                      ("0110", "rows")):  # fmt: skip
        with pytest.raises(ValueError, match=msg):
            backgrounds.parse_rows(rows, 2, 2)


def test_the_overlay_dims_and_tints_only_the_cells_outside_the_loss() -> None:
    image = np.full((2 * B, 3 * B, 3), 200, np.uint8)
    out = backgrounds.mask_overlay(image, ["010", "110"])
    assert out.shape == image.shape and out.dtype == np.uint8
    assert (out[0:B, B:2 * B] == 200).all() and (out[B:, 0:2 * B] == 200).all()  # the loss's cells: unchanged
    shaded = out[0, 0].astype(int)
    assert (out[0:B, 0:B] == out[0, 0]).all() and (out[B:, 2 * B:] == out[0, 0]).all()
    assert shaded[0] < 200 and shaded[1] < 100 and shaded[2] > shaded[1]  # dark and violet-tinted


def test_the_mode_its_label_and_what_it_leaves_unchanged() -> None:
    assert backgrounds.MODES == ("keep", "grey", "varied", "mask", "face")  # post-S13 W14 added face
    assert backgrounds.DEFAULT_MODE == "mask"  # post-S13 C2d-default (the supervisor's decision on the Owner's words)
    assert backgrounds.LABELS["mask"] == "Mask (learn the person only)"
    assert not backgrounds.replaces("mask") and not backgrounds.replaces("keep") and backgrounds.replaces("grey")
    caption = "A woman on a trail. The background is a forest."
    assert backgrounds.training_caption(caption, "mask", 3) == caption  # the caption as it is
    with pytest.raises(ValueError):
        backgrounds.background_for("mask", 0)
    request = backgrounds.request_for(Path("J"), [{"photo_id": "p1", "src": Path("J/stills/p1.png"),
                                                   "media": "stills/p1.png"}], "mask", Path("m"), "s")  # fmt: skip
    assert request["mode"] == "mask" and request["masks_file"] == str(Path("J") / backgrounds.LOSS_MASKS_FILE)
    assert request["rule"] == {"block_px": 32, "dilate_px": 8, "token_coverage": 0.10, "min_fraction": 0.05}
    assert request["items"] == [{"photo_id": "p1", "src": str(Path("J/stills/p1.png")),
                                 "dest": str(Path("J") / "prepared" / "p1.png"), "media": "stills/p1.png",
                                 "person": str(Path("J") / "prepared" / "p1.person.png")}]  # fmt: skip


def test_the_masks_file_round_trips_and_is_checked(tmp_path) -> None:
    path = tmp_path / "loss_masks.json"
    backgrounds.write_masks(path, [{"photo_id": "a", "media": "stills/a.png", "rows": ["01"]}])
    assert backgrounds.read_masks(path)["rule"] == backgrounds.mask_rule()
    assert driver.read_loss_masks(path) == {"stills/a": ["01"]}
    path.write_text(json.dumps({"schema": backgrounds.LOSS_MASKS_SCHEMA, "items": [{"media": "x"}, {"media": "x"}]}))
    with pytest.raises(ValueError, match="once"):
        backgrounds.read_masks(path)
    path.write_text("{}")
    with pytest.raises(ValueError, match="not a loss masks file"):
        backgrounds.read_masks(path)


def test_the_driver_takes_the_masks_file_for_train_only(capsys) -> None:
    assert driver.main(["preprocess", "c.json", "e.jsonl", "m.json"]) == 2
    assert driver.main(["backgrounds", "b.json", "e.jsonl", "m.json"]) == 2
    assert driver.main(["train", "c.json", "e.jsonl", "m.json", "x"]) == 2
    assert "unknown command" in capsys.readouterr().err


# --- the job --------------------------------------------------------------------------------------------------------


def _masked_rig(tmp_path: Path, script=train_ok, model=FAKE_MODEL) -> BgRig:
    rig = BgRig(tmp_path, script=script, model=model)
    rig.runner.set_background_mode("mask")
    return rig


def test_a_masked_job_keeps_pixels_and_captions_and_hands_the_masks_to_the_trainer(tmp_path) -> None:
    rig = _masked_rig(tmp_path)
    try:
        aid = rig.actor()
        rig.runner.start(aid)
        job = rig.wait()
        assert job["state"] == "done", job
        assert [c.command for c in rig.children] == ["backgrounds", "preprocess", "train"]
        assert rig.calls_at_spawn[0][1] == ["pause", "stop"]  # after the hand-off, before the encoding
        job_dir = rig.settings.training_jobs_dir / job["job_id"]
        masks_file = job_dir / backgrounds.LOSS_MASKS_FILE
        assert rig.children[2].extra == [str(masks_file)] and rig.children[1].extra == []
        request = rig.children[0].config
        assert request["mode"] == "mask" and all("color" not in i for i in request["items"])
        # The training set is today's: the copied crops and the captions as they are.
        rows = _dataset(rig, job["job_id"])
        assert [r["video"] for r in rows] == [i["media"] for i in request["items"]]
        assert all(r["video"].startswith("stills/") for r in rows)
        assert [r["caption"] for r in rows] == [f"a woman with dark hair, photo {i}" for i in range(9)]
        masks = backgrounds.read_masks(masks_file)
        assert [m["media"] for m in masks["items"]] == [r["video"] for r in rows]
        record = json.loads((job_dir / "prepared.json").read_text(encoding="utf-8"))
        assert (record["mode"], record["used"], record["reason"]) == ("mask", "mask", None)
        assert all(i["mask"]["tokens"] == 14 * 24 or i["mask"]["tokens"] == 24 * 14 for i in record["images"])
        assert all(0.2 < i["mask"]["fraction"] < 0.7 and not i["mask"]["guarded"] for i in record["images"])
        bg = job["dataset"]["backgrounds"]
        assert bg["used"] == "mask" and bg["loss_masks"]["guarded"] == [] and len(bg["loss_masks"]["sha256"]) == 64
        assert bg["loss_masks"]["rule"] == backgrounds.mask_rule()
        assert job["dataset"]["set_sha256"]  # the set's hash is today's (the same images and captions)
        view = rig.runner.prepared_view(job["job_id"])
        assert view["used"] == "mask" and len(view["images"]) == 9 and view["loss_masks"]["guarded"] == []
        first = view["images"][0]
        assert first["mask"]["fraction"] > 0 and first["background"] is None
        assert rig.runner.prepared_file(job["job_id"], first["url"].rsplit("/", 1)[1]).is_file()
        assert rig.runner.prepared_file(job["job_id"], backgrounds.LOSS_MASKS_FILE) is None  # only the overlays
    finally:
        rig.close()


def test_the_guard_is_recorded_per_crop(tmp_path) -> None:
    def script(child):
        if child.command == "backgrounds":
            fake_backgrounds(child, tiny=(0, 4))
            return
        train_ok(child)

    rig = _masked_rig(tmp_path, script=script)
    try:
        aid = rig.actor()
        rig.runner.start(aid)
        job = rig.wait()
        assert job["state"] == "done"
        record = json.loads((rig.settings.training_jobs_dir / job["job_id"] / "prepared.json").read_text("utf-8"))
        guarded = [i["photo_id"] for i in record["images"] if i["mask"]["guarded"]]
        assert len(guarded) == 2 and job["dataset"]["backgrounds"]["loss_masks"]["guarded"] == guarded
        masks = backgrounds.read_masks(rig.settings.training_jobs_dir / job["job_id"] / backgrounds.LOSS_MASKS_FILE)
        tiny = [m for m in masks["items"] if m["guarded"]]
        assert all(set("".join(m["rows"])) == {"1"} for m in tiny)  # trained unmasked
        assert all(m["person_tokens"] < 0.05 * m["tokens"] for m in tiny)
    finally:
        rig.close()


def test_without_the_model_a_masked_training_trains_unmasked_and_says_why(tmp_path) -> None:
    missing = SimpleNamespace(path=None, reason="the background-removal model (BiRefNet) is not installed", sha256=None,
                              id=None)  # fmt: skip
    rig = _masked_rig(tmp_path, model=missing)
    try:
        aid = rig.actor()
        rig.runner.start(aid)
        job = rig.wait()
        assert job["state"] == "done" and [c.command for c in rig.children] == ["preprocess", "train"]
        assert rig.children[-1].extra == []
        bg = job["dataset"]["backgrounds"]
        assert (bg["mode"], bg["used"]) == ("mask", "keep") and "not installed" in bg["reason"]
        assert "loss_masks" not in bg
    finally:
        rig.close()


@pytest.mark.parametrize("how", ["exit", "bad-rows", "no-file"])
def test_a_failed_mask_step_trains_unmasked_and_records_the_reason(tmp_path, how) -> None:
    def script(child):
        if child.command != "backgrounds":
            train_ok(child)
            return
        if how == "exit":
            child.exit(1)
            return
        def spoil(c):  # before the step exits (the job checks right after)
            masks_file = Path(c.config["masks_file"])
            if how == "no-file":
                masks_file.unlink()
            else:
                data = json.loads(masks_file.read_text(encoding="utf-8"))
                data["items"][3]["rows"] = data["items"][3]["rows"][:-1]
                masks_file.write_text(json.dumps(data), encoding="utf-8")

        fake_backgrounds(child, after=spoil)

    rig = _masked_rig(tmp_path, script=script)
    try:
        aid = rig.actor()
        rig.runner.start(aid)
        job = rig.wait()
        assert job["state"] == "done" and [c.command for c in rig.children] == ["backgrounds", "preprocess", "train"]
        assert rig.children[-1].extra == []  # the trainer gets no masks
        bg = job["dataset"]["backgrounds"]
        assert (bg["mode"], bg["used"]) == ("mask", "keep") and bg["reason"].startswith("the background step failed")
        assert not (rig.settings.training_jobs_dir / job["job_id"] / backgrounds.LOSS_MASKS_FILE).exists()
        assert all(r["video"].startswith("stills/") for r in _dataset(rig, job["job_id"]))
    finally:
        rig.close()


def test_the_step_is_labelled_as_finding_the_person(tmp_path) -> None:
    import threading

    gate, seen = threading.Event(), threading.Event()

    def held(child):
        if child.command == "backgrounds":
            child.emit("matte", index=2, total=9, photo_id="p", s=0.2)
            seen.set()
            gate.wait(30)
            return
        train_ok(child)

    rig = _masked_rig(tmp_path, script=held)
    try:
        rig.runner.start(rig.actor())
        assert seen.wait(30)
        deadline = threading.Event()
        for _ in range(3000):
            if rig.runner.job_view()["step"] == 2:
                break
            deadline.wait(0.01)
        view = rig.runner.job_view()
        assert (view["label"], view["step"], view["total"]) == (jobs.MASKS_LABEL, 2, 9)
        rig.runner.cancel()
        gate.set()
        assert rig.wait()["state"] == "cancelled"
    finally:
        rig.close()


# --- the default (post-S13 C2d-default) -------------------------------------------------------------------------


def test_mask_is_the_default_only_where_nothing_is_stored(tmp_path) -> None:
    rig = BgRig(tmp_path)
    try:
        prefs = rig.store.load_preferences
        assert backgrounds.PREFERENCE_KEY not in prefs()  # a state that never chose
        assert rig.runner.background_mode() == "mask" and rig.runner.backgrounds_view()["default"] == "mask"
        assert backgrounds.PREFERENCE_KEY not in prefs()  # reading the default writes nothing
        for stored in ("keep", "grey", "varied"):  # a stored choice wins, as stored
            rig.store.save_preferences({backgrounds.PREFERENCE_KEY: stored})
            assert rig.runner.background_mode() == stored and prefs()[backgrounds.PREFERENCE_KEY] == stored
    finally:
        rig.close()


def test_a_stored_keep_still_trains_todays_set_after_the_default_changed(tmp_path) -> None:
    rig = BgRig(tmp_path)
    try:
        rig.store.save_preferences({backgrounds.PREFERENCE_KEY: "keep"})  # chosen before the default changed
        aid = rig.actor()
        rig.runner.start(aid)
        job = rig.wait()
        assert job["state"] == "done" and [c.command for c in rig.children] == ["preprocess", "train"]
        assert job["dataset"]["backgrounds"]["mode"] == "keep" and rig.children[-1].extra == []
        assert rig.store.load_preferences()[backgrounds.PREFERENCE_KEY] == "keep"
    finally:
        rig.close()


def test_by_default_a_training_is_masked(tmp_path) -> None:
    rig = BgRig(tmp_path)
    try:
        aid = rig.actor()
        rig.runner.start(aid)
        job = rig.wait()
        assert job["state"] == "done" and [c.command for c in rig.children] == ["backgrounds", "preprocess", "train"]
        assert job["dataset"]["backgrounds"]["used"] == "mask" and len(rig.children[-1].extra) == 1
        assert backgrounds.PREFERENCE_KEY not in rig.store.load_preferences()
    finally:
        rig.close()


def test_by_default_without_the_model_it_trains_unmasked_and_says_so(tmp_path) -> None:
    missing = SimpleNamespace(path=None, reason="the background-removal model (BiRefNet) is not installed", sha256=None,
                              id=None)  # fmt: skip
    rig = BgRig(tmp_path, model=missing)
    try:
        view = rig.runner.backgrounds_view()  # the rig's clone has no model file
        assert view["mode"] == "mask" and view["available"] is False
        assert view["note"] == "The background-removal model is not downloaded yet: Train asks to download it first."
        # (this rig's training needs no download: the job's own fallback when the model is missing after all)
        aid = rig.actor()
        rig.runner.start(aid)
        job = rig.wait()
        assert job["state"] == "done" and [c.command for c in rig.children] == ["preprocess", "train"]
        bg = job["dataset"]["backgrounds"]
        assert (bg["mode"], bg["used"]) == ("mask", "keep") and "not installed" in bg["reason"]
        assert rig.children[-1].extra == []
        prepared = rig.runner.prepared_view(job["job_id"])
        assert (prepared["mode"], prepared["used"], prepared["images"]) == ("mask", "keep", [])
        rig.store.save_preferences({backgrounds.PREFERENCE_KEY: "grey"})
        assert "Train asks to download it" in rig.runner.backgrounds_view()["note"]
    finally:
        rig.close()


def test_the_mask_setting_through_the_api(tmp_path) -> None:
    rig = TrainRig(tmp_path)
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        r = c.put("/api/cast/training/backgrounds", json={"mode": "mask"})
        assert r.status_code == 200
        view = r.json()["training"]["backgrounds"]
        assert view["mode"] == "mask" and {"id": "mask", "label": "Mask (learn the person only)"} in view["modes"]
        rig.runtime.training._backgrounds_model = lambda s: FAKE_MODEL
        aid = _ready_actor(c)["actor_id"]
        assert c.post(f"/api/cast/actors/{aid}/train").status_code == 202
        job = _wait_job(c)["training"]["last"][aid]
        assert job["state"] == "done" and job["prepared"]["used"] == "mask"
        image = job["prepared"]["images"][0]
        assert image["mask"]["tokens"] in (336,) and image["background"] is None
        got = c.get(image["url"])
        assert got.status_code == 200 and got.content[:4] == b"\x89PNG"
        assert c.get(f"/training/jobs/{job['job_id']}/prepared/{backgrounds.LOSS_MASKS_FILE}").status_code == 404
