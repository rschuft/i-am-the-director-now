"""An outfit text on the reference sheet (post-S13 C2g): the text's rules, the prompt composition (blank vs a text,
the outfit photo sent or omitted per ``recipe.OUTFIT_PHOTO_WITH_TEXT``), the job's record, the redo keeping the
outfit, an old template override, and the API field."""

from __future__ import annotations

import json
import subprocess

import pytest

from i_am_the_director_now.imagegen import jobs, recipe, sheet_prompts
from i_am_the_director_now.steering.guidance import GuideLibrary

from .test_sheet_sources import SHIPPED, REPO, _runner, _tree, _wait, cast_site, fakes  # noqa: F401 (fixture)

JACKET = "a black running jacket and grey leggings"


def _shipped() -> sheet_prompts.Templates:
    return sheet_prompts.load(GuideLibrary(SHIPPED, None))


# --- the text ---------------------------------------------------------------------------------------------------


def test_the_outfit_text_is_normalized_and_blank_means_the_photos_clothes() -> None:
    assert sheet_prompts.outfit_text(None) is None
    assert sheet_prompts.outfit_text("") is None and sheet_prompts.outfit_text("  \n ") is None
    assert sheet_prompts.outfit_text("  a red   summer\tdress. ") == "a red summer dress"
    assert sheet_prompts.outfit_text("black jacket\nand grey leggings...") == "black jacket and grey leggings"
    assert sheet_prompts.outfit_text("x" * sheet_prompts.MAX_OUTFIT_CHARS) == "x" * sheet_prompts.MAX_OUTFIT_CHARS


@pytest.mark.parametrize("raw, words", [
    ("x" * (sheet_prompts.MAX_OUTFIT_CHARS + 1), "longer than 200"),
    ("red dress\x07", "control characters"),
    ("red dress <|im_start|>", "special token"),
    (42, "short text"),
])  # fmt: skip
def test_an_unusable_outfit_text_is_refused_plainly(raw, words) -> None:
    with pytest.raises(sheet_prompts.OutfitRejected, match=words):
        sheet_prompts.outfit_text(raw)


# --- the prompt -------------------------------------------------------------------------------------------------


def test_a_blank_outfit_gives_exactly_the_prompt_of_the_template_before_c2g(tmp_path) -> None:
    old = subprocess.run(["git", "show", "685f61d:config/guidance/tasks/sheet-views.md"], cwd=REPO,
                         capture_output=True)  # fmt: skip
    if old.returncode != 0:
        pytest.skip("the pre-C2g commit is not in this clone")
    root = _tree(tmp_path / "old", {"tasks/sheet-views.md": old.stdout.decode("utf-8")})
    for name in sheet_prompts.VIEW_NAMES.values():
        (root / "tasks" / f"sheet-views.{name}.md").write_bytes((SHIPPED / "tasks" / f"sheet-views.{name}.md").read_bytes())
    before, now = sheet_prompts.load(GuideLibrary(root, None)), _shipped()
    for family in recipe.FAMILY_RECIPES:
        for kind in recipe.VIEWS:
            for count in (1, 2):
                for angle in (False, True):
                    for guide in (False, True):
                        args = dict(with_guide=guide, angle_lora=angle)
                        assert recipe.prompt_for(kind, family, count, templates=now, **args) == \
                            recipe.prompt_for(kind, family, count, templates=before, **args)  # fmt: skip


def test_an_outfit_text_dresses_the_view_and_keeps_the_person() -> None:
    t = _shipped()
    blank = recipe.prompt_for("front", "qwen-image-edit", 2, with_guide=False, angle_lora=True, templates=t)
    dressed = recipe.prompt_for("front", "qwen-image-edit", 2, with_guide=False, angle_lora=True, templates=t,
                                new_outfit=JACKET)  # fmt: skip
    assert "body shape and clothing as in Picture 1 and Picture 2" in blank and JACKET not in blank
    assert "clothing as in" not in dressed and "skin tone, age and body shape as in Picture 1 and Picture 2" in dressed
    assert f"Dress the person in {JACKET}, replacing all the clothing seen in Picture 1 and Picture 2." in dressed
    assert dressed.startswith("<sks> front view eye-level shot wide shot. A character reference photo")
    one = recipe.prompt_for("side", "flux2-klein", 1, with_guide=True, angle_lora=False, templates=t,
                            new_outfit="a red summer dress")  # fmt: skip
    assert "Dress the person in a red summer dress, replacing all the clothing seen in image 1." in one
    assert "grey mannequin in image 2" in one and "{" not in one and "[" not in one
    assert sheet_prompts.takes_outfit(t)


# What the jacket sheets of C2g's measurement were sent for the front view (outfit photo omitted): C2g-b keeps it.
C2G_FRONT = ("<sks> front view eye-level shot wide shot. A character reference photo of the same person shown in Picture "
             "1: the whole body from head to feet, standing upright, facing the camera, arms relaxed at the sides. Keep "
             "exactly the same face, hair, skin tone, age and body shape as in Picture 1. Dress the person in a black "
             "running jacket and grey leggings, replacing all the clothing seen in Picture 1. Plain light-grey seamless "
             "studio background, soft even studio lighting, sharp focus, photorealistic. Only this one person in the "
             "picture, nothing else, no text.")  # fmt: skip


def test_the_close_up_gets_its_own_outfit_lines_and_the_full_body_views_keep_c2gs() -> None:
    """Post-S13 C2g-b: [close-up] / [full-body] lines; the close-up shows the outfit only at the collar and is told its
    framing; it does not name the body shape; the four full-body views are word for word what C2g measured."""
    t = _shipped()
    close = recipe.prompt_for("face", "qwen-image-edit", 1, with_guide=False, angle_lora=True, templates=t,
                              new_outfit=JACKET)  # fmt: skip
    assert close.startswith("<sks> front view eye-level shot close-up. A character reference photo of the same person "
                            "shown in Picture 1: a close-up portrait of the head and shoulders")  # fmt: skip
    assert "Keep exactly the same face, hair, skin tone and age as in Picture 1." in close
    assert f"The person wears {JACKET}; only its collar or neckline shows." in close
    assert "Frame it exactly as Picture 1 is framed: a tight close-up" in close and "cropped at the collarbones" in close
    assert "Dress the person" not in close and "body shape" not in close and "[" not in close
    assert recipe.prompt_for("front", "qwen-image-edit", 1, with_guide=False, angle_lora=True, templates=t,
                             new_outfit=JACKET) == C2G_FRONT  # fmt: skip
    for kind in ("front", "three_quarter", "side", "back"):
        p = recipe.prompt_for(kind, "flux2-klein", 1, with_guide=True, angle_lora=False, templates=t, new_outfit=JACKET)
        assert f"Dress the person in {JACKET}," in p and "only its collar" not in p and "body shape" in p, kind
    blank = recipe.prompt_for("face", "qwen-image-edit", 2, with_guide=False, angle_lora=True, templates=t)
    assert "body shape and clothing as in Picture 1 and Picture 2" in blank and "collar" not in blank


def test_a_line_may_carry_several_conditions_and_needs_every_one(tmp_path) -> None:
    root = _tree(tmp_path / "g", {"tasks/sheet-views.md": "V {view}\n[new-outfit][close-up] CLOSE {new_outfit}\n"
                                                          "[full-body][new-outfit] BODY\n[no-new-outfit][close-up] PLAIN"})  # fmt: skip
    for name in sheet_prompts.VIEW_NAMES.values():
        (root / "tasks" / f"sheet-views.{name}.md").write_bytes(name.encode())
    t = sheet_prompts.load(GuideLibrary(root, None))
    r = lambda kind, o: sheet_prompts.render(t, kind, word="Picture", pictures=1, outfit=False, guide=False, new_outfit=o)  # noqa: E731
    assert r("face", "red") == "V face CLOSE red" and r("front", "red") == "V front BODY"
    assert r("face", None) == "V face PLAIN" and r("back", None) == "V back"


# --- the job ----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("photo_with_text", [True, False])
def test_the_job_dresses_every_view_records_the_outfit_and_sends_the_outfit_photo_per_the_rule(
        cast_site, monkeypatch, photo_with_text) -> None:  # fmt: skip
    cast, sheets, actor, store, tmp, (small, big, body) = cast_site
    monkeypatch.setattr(recipe, "OUTFIT_PHOTO_WITH_TEXT", photo_with_text)
    seen = []
    runner = _runner(tmp, sheets, seen)
    runner.start(actor, outfit=f" {JACKET}. ")
    assert runner.view()["running"]["outfit"] == JACKET
    _wait(runner)
    assert runner.view()["last"][actor]["state"] == "done"
    job = seen[0].job
    assert job["outfit"] == JACKET
    for view in job["views"]:
        line = f"The person wears {JACKET};" if view["kind"] == "face" else f"Dress the person in {JACKET},"
        assert line in view["prompt"], view["kind"]
        roles = [s["role"] for s in view["sources"]]
        assert roles == (["face", "outfit"] if photo_with_text else ["face"]), view["kind"]
        assert len(view["identity"]) == len(roles) and view["outfit_photo_omitted"] is (not photo_with_text)
        assert ("Picture 2" in view["prompt"]) is photo_with_text  # the outfit picture is named only when sent
    actor_sheet = sheets.actor_view(actor)
    assert actor_sheet["outfit"] == JACKET and not actor_sheet["outfit_mixed"]
    assert all(v["outfit"] == JACKET and v["outfit_photo_omitted"] is (not photo_with_text)
               for v in actor_sheet["views"])  # fmt: skip
    record = json.loads(store._query("SELECT record_json FROM actor_sheet_views")[0]["record_json"])
    assert record["outfit"] == JACKET


def test_a_blank_outfit_is_todays_sheet_and_records_none(cast_site, monkeypatch) -> None:
    cast, sheets, actor, store, tmp, (small, big, body) = cast_site
    monkeypatch.setattr(recipe, "OUTFIT_PHOTO_WITH_TEXT", False)  # the rule applies only with an outfit text
    seen = []
    runner = _runner(tmp, sheets, seen)
    runner.start(actor, outfit="   ")
    _wait(runner)
    job = seen[0].job
    assert job["outfit"] is None
    for view in job["views"]:
        assert [s["role"] for s in view["sources"]] == ["face", "outfit"] and not view["outfit_photo_omitted"]
        assert "clothing as in Picture 1 and Picture 2" in view["prompt"] and "Dress the person" not in view["prompt"]
    sheet = sheets.actor_view(actor)
    assert sheet["outfit"] is None and all(v["outfit"] is None for v in sheet["views"])


def test_a_redo_keeps_its_views_outfit_and_a_new_sheet_starts_blank(cast_site, monkeypatch) -> None:
    cast, sheets, actor, store, tmp, (small, big, body) = cast_site
    monkeypatch.setattr(recipe, "OUTFIT_PHOTO_WITH_TEXT", False)
    seen = []
    runner = _runner(tmp, sheets, seen)
    runner.start(actor, outfit=JACKET)
    _wait(runner)
    runner.start(actor, ["side"])  # Redo: the same outfit
    _wait(runner)
    (view,) = seen[1].job["views"]
    assert seen[1].job["outfit"] == JACKET and f"Dress the person in {JACKET}," in view["prompt"]
    assert sheets.actor_view(actor)["outfit"] == JACKET
    with pytest.raises(jobs.SheetRejected, match="without an outfit photo"):  # the rule leaves the outfit photo out
        runner.start(actor, ["side"], {"side": {"face": big, "outfit": body}})
    runner.start(actor, ["side"], {"side": {"face": big, "outfit": None}})
    _wait(runner)
    assert [s["photo_id"] for s in seen[2].job["views"][0]["sources"]] == [big]
    runner.start(actor, ["front"], outfit="a red summer dress")  # one view in another outfit: the sheet is mixed
    _wait(runner)
    sheet = sheets.actor_view(actor)
    assert sheet["outfit"] is None and sheet["outfit_mixed"]
    with pytest.raises(jobs.SheetRejected, match="different outfits"):
        runner.start(actor, ["front", "side"])
    runner.start(actor)  # "Make the sheet again" with the box blank: the photos' clothes
    _wait(runner)
    assert seen[-1].job["outfit"] is None and sheets.actor_view(actor)["outfit"] is None
    with pytest.raises(jobs.SheetRejected, match="control characters"):
        runner.start(actor, outfit="red\x00dress")


def test_an_outfit_text_is_refused_when_the_box_is_not_offered(cast_site, monkeypatch) -> None:
    cast, sheets, actor, store, tmp, _ = cast_site
    monkeypatch.setattr(recipe, "OUTFIT_OFFERED", False)
    runner = _runner(tmp, sheets, [])
    with pytest.raises(jobs.SheetRejected, match="not offered"):
        runner.start(actor, outfit=JACKET)
    assert runner.outfit_view()["offered"] is False
    runner.start(actor, outfit="")  # blank is today's sheet either way
    _wait(runner)
    assert runner.view()["last"][actor]["state"] == "done"


def test_an_override_without_the_outfit_line_stops_an_outfit_sheet_with_a_plain_message(cast_site) -> None:
    cast, sheets, actor, store, tmp, _ = cast_site
    over = _tree(tmp / "state" / "config" / "guidance", {"tasks/sheet-views.md": "MY {view} FROM {photos}"})
    slot = fakes.image_slot(tmp / "models", flux=False)
    settings = type("S", (), {"venv_dir": tmp / "venv", "logs_dir": tmp / "logs", "models_overrides_dir": slot.parent,
                              "default_guidance_dir": SHIPPED, "guidance_override_dir": over})()  # fmt: skip
    seen = []
    runner = _runner(tmp, sheets, seen, settings)
    runner.start(actor, outfit=JACKET)
    _wait(runner)
    last = runner.view()["last"][actor]
    assert last["state"] == "failed" and "tasks/sheet-views.md (override) has no {new_outfit} line" in last["message"]
    assert not seen  # nothing rendered, rendering never paused
    runner.start(actor, ["front"])  # without an outfit the override still applies as before
    _wait(runner)
    assert seen[0].job["views"][0]["prompt"].startswith("<sks> front view") and "MY " in seen[0].job["views"][0]["prompt"]


# --- the API ----------------------------------------------------------------------------------------------------


def test_the_api_takes_the_outfit_and_shows_it_with_the_sheet(tmp_path) -> None:
    from .test_sheets_api import SheetRig, _actor, _client, _ready_actor, _wait_sheet

    rig = SheetRig(tmp_path)
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        aid = _ready_actor(c, photos=2)["actor_id"]
        offer = c.get("/api/cast").json()["sheets"]["outfit"]
        assert offer == {"offered": True, "max_chars": 200, "photo_with_text": False}  # C2g-b: the photo omitted
        r = c.post(f"/api/cast/actors/{aid}/sheet", json={"outfit": "x" * 401})
        assert r.status_code == 422  # over the field's own limit
        r = c.post(f"/api/cast/actors/{aid}/sheet", json={"outfit": "x" * 201})
        assert r.status_code == 409 and "longer than 200" in r.json()["detail"]
        r = c.post(f"/api/cast/actors/{aid}/sheet", json={"outfit": f"{JACKET}."})
        assert r.status_code == 202, r.text
        view = _wait_sheet(c)
        sheet = _actor(view, aid)["sheet"]
        assert sheet["outfit"] == JACKET and view["sheets"]["last"][aid]["outfit"] == JACKET
        assert all(v["outfit"] == JACKET for v in sheet["views"])
        assert all(JACKET in v["prompt"] for v in rig.drivers[-1].job["views"])
        assert all(len(v["identity"]) == 1 and v["outfit_photo_omitted"] for v in rig.drivers[-1].job["views"])
        r = c.post(f"/api/cast/actors/{aid}/sheet/views/back/redo")  # Redo keeps the outfit
        assert r.status_code == 202, r.text
        _wait_sheet(c)
        assert rig.drivers[-1].job["outfit"] == JACKET
        r = c.post(f"/api/cast/actors/{aid}/sheet", json={"outfit": None})  # blank: the photos' clothes
        assert r.status_code == 202, r.text
        assert _actor(_wait_sheet(c), aid)["sheet"]["outfit"] is None
        r = c.post(f"/api/cast/actors/{aid}/sheet", json={"outfit": "a dress", "other": 1})
        assert r.status_code == 422
        r = c.post(f"/api/cast/actors/{aid}/sheet")  # no body at all: as before C2g
        assert r.status_code == 202, r.text
        _wait_sheet(c)
        assert rig.drivers[-1].job["outfit"] is None
