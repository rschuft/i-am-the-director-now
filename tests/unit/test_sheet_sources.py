"""Reference sheets from every photo (post-S13 C2b): which photos each view is made from, how they are scaled, the
record and its display, picking photos for a redo, and the sheet prompts as editable files with Owner overrides."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
from PIL import Image, ImageDraw, ImageFilter

from i_am_the_director_now.cast import geometry as geo
from i_am_the_director_now.cast.library import CastLibrary
from i_am_the_director_now.imagegen import jobs, recipe, sheet_prompts, sources
from i_am_the_director_now.imagegen.sheets import SheetLibrary
from i_am_the_director_now.persistence.store import MediaRoots, SqliteSceneStore
from i_am_the_director_now.steering.guidance import GuideLibrary

from .test_cast import FakeDetector

_spec = importlib.util.spec_from_file_location("imagegen_fakes", Path(__file__).with_name("imagegen_fakes.py"))
fakes = importlib.util.module_from_spec(_spec)
sys.modules["imagegen_fakes"] = fakes
_spec.loader.exec_module(fakes)

REPO = Path(__file__).resolve().parents[2]
SHIPPED = REPO / "config" / "guidance"
OLD_TEMPLATE = REPO / "dev" / "sheets_c2b" / "old_prompt"
NEW_CANDIDATE = REPO / "dev" / "sheets_c2b" / "new_prompt"  # C2b's NEW arm: measured, not shipped (RESULTS.md)
FACE_COLOUR = (200, 40, 40)


def photo_with_face(path: Path, size: tuple[int, int], face: tuple[int, int, int, int], *, blur: float = 0.0,
                    seed: int = 0) -> Path:  # fmt: skip
    """A photo whose 'face' is a textured red block at ``face`` (x, y, w, h) on a mid-grey with a striped body below."""
    image = Image.new("RGB", size, (90, 100, 110))
    draw = ImageDraw.Draw(image)
    x, y, w, h = face
    draw.rectangle((x - w, y + h, x + 2 * w, size[1]), fill=(30, 60, 140))  # the body
    draw.rectangle((x, y, x + w - 1, y + h - 1), fill=FACE_COLOUR)
    step = max(2, w // 12)
    for i in range(0, w, 2 * step):  # texture, so sharpness can be measured
        draw.rectangle((x + i, y + h // 3, x + i + step - 1, y + h // 2), fill=(240, 220, 200))
    if blur:
        image = image.filter(ImageFilter.GaussianBlur(blur))
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)
    return path


def source(tmp: Path, name: str, view: str, size, face, *, position: int = 0, blur: float = 0.0, box=None,
           score: float = 0.95) -> sources.SourcePhoto:  # fmt: skip
    path = photo_with_face(tmp / f"{name}.png", size, face, blur=blur)
    x, y, w, h = face
    return sources.SourcePhoto(f"photo_{name:0>16}"[:22], position, view, path,
                               geo.Box(*box) if box else geo.Box(0, 0, *size), geo.Face(x, y, w, h, score))  # fmt: skip


def qualities(photos):
    return {(p.photo_id, c): sources.measure(p, c) for p in photos for c in sources.CANVAS}


# --- choosing the photos ------------------------------------------------------------------------------------


def test_every_photo_is_a_candidate_and_each_view_takes_its_best_kind(tmp_path) -> None:
    photos = [source(tmp_path, "aaaa", geo.FACE, (1200, 1500), (500, 400, 300, 360), position=0),
              source(tmp_path, "bbbb", geo.PROFILE, (1200, 1500), (520, 380, 280, 360), position=1),
              source(tmp_path, "cccc", geo.THREE_QUARTER, (1200, 1500), (480, 420, 300, 360), position=2),
              source(tmp_path, "dddd", geo.FULL, (900, 1800), (400, 150, 100, 120), position=3)]  # fmt: skip
    q = qualities(photos)
    face_of = {kind: sources.choose(kind, photos, q)[0].photo.view for kind in recipe.VIEWS}
    assert face_of == {"face": geo.FACE, "front": geo.FACE, "three_quarter": geo.THREE_QUARTER, "side": geo.PROFILE,
                       "back": geo.PROFILE}  # fmt: skip
    for kind in recipe.VIEWS:
        chosen = sources.choose(kind, photos, q)
        assert [c.role for c in chosen] == ["face", "outfit"]
        assert chosen[1].photo.view == geo.FULL and chosen[1].canvas == sources.BODY and chosen[0].canvas == sources.CLOSE
        assert not any(c.picked for c in chosen)


def test_a_large_sharp_face_beats_a_small_soft_one_of_the_preferred_kind(tmp_path) -> None:
    small = source(tmp_path, "small", geo.FACE, (240, 300), (100, 80, 44, 52), position=0, blur=1.5)
    big = source(tmp_path, "big", geo.THREE_QUARTER, (1600, 2000), (640, 500, 300, 360), position=1)
    same_kind_big = source(tmp_path, "samebig", geo.FACE, (1600, 2000), (640, 500, 300, 360), position=2)
    soft = source(tmp_path, "soft", geo.FACE, (1600, 2000), (640, 500, 300, 360), position=3, blur=6)
    q = qualities([small, big, same_kind_big, soft])
    assert q[(small.photo_id, sources.CLOSE)].detail < 0.2 and q[(big.photo_id, sources.CLOSE)].detail == 1.0
    assert q[(soft.photo_id, sources.CLOSE)].sharpness < q[(same_kind_big.photo_id, sources.CLOSE)].sharpness
    # The old rule took the first face crop; now the large three-quarter face wins over the tiny soft frontal one ...
    assert sources.choose("face", [small, big], q)[0].photo is big
    # ... and among frontal faces the sharp one wins over the soft one, whatever their order.
    assert sources.choose("face", [soft, same_kind_big], q)[0].photo is same_kind_big


def test_the_outfit_is_the_best_full_body_photo_else_the_next_best_photo(tmp_path) -> None:
    face = source(tmp_path, "face", geo.FACE, (1200, 1500), (500, 400, 300, 360), position=0)
    other = source(tmp_path, "other", geo.THREE_QUARTER, (1200, 1500), (500, 400, 300, 360), position=1)
    lowres = source(tmp_path, "lowres", geo.FULL, (300, 600), (130, 40, 25, 30), position=2)
    hires = source(tmp_path, "hires", geo.FULL, (900, 1800), (400, 150, 100, 120), position=3)
    q = qualities([face, other, lowres, hires])
    chosen = sources.choose("front", [face, other, lowres, hires], q)
    assert [(c.role, c.photo.photo_id) for c in chosen] == [("face", face.photo_id), ("outfit", hires.photo_id)]
    chosen = sources.choose("front", [face, other], q)  # no full body: the second photo still counts
    assert [(c.role, c.photo.photo_id, c.canvas) for c in chosen] == [("face", face.photo_id, "close"),
                                                                       ("outfit", other.photo_id, "close")]  # fmt: skip
    assert [c.role for c in sources.choose("front", [face], q)] == ["face"]


def test_picked_photos_are_used_as_given_and_unknown_ones_are_refused(tmp_path) -> None:
    face = source(tmp_path, "face", geo.FACE, (1200, 1500), (500, 400, 300, 360), position=0)
    body = source(tmp_path, "body", geo.FULL, (900, 1800), (400, 150, 100, 120), position=1)
    other = source(tmp_path, "other", geo.PROFILE, (1200, 1500), (500, 400, 300, 360), position=2)
    q = qualities([face, body, other])
    chosen = sources.choose("face", [face, body, other], q, {"face": other.photo_id, "outfit": None})
    assert [(c.role, c.photo.photo_id, c.picked) for c in chosen] == [("face", other.photo_id, True)]
    chosen = sources.choose("face", [face, body, other], q, {"face": body.photo_id, "outfit": face.photo_id})
    assert [(c.role, c.photo.photo_id, c.canvas) for c in chosen] == [("face", body.photo_id, "close"),
                                                                       ("outfit", face.photo_id, "close")]  # fmt: skip
    with pytest.raises(sources.SourceRejected, match="for the face"):
        sources.choose("face", [face], q, {"face": "photo_ffffffffffffffff", "outfit": None})
    with pytest.raises(sources.SourceRejected, match="for the outfit"):
        sources.choose("face", [face], q, {"face": face.photo_id, "outfit": "photo_ffffffffffffffff"})


# --- scaling -------------------------------------------------------------------------------------------------


def _red_box(image: Image.Image) -> tuple[int, int, int, int]:
    """The bounding box of the face colour (approximately: resampling softens the edges)."""
    mask = Image.eval(image.convert("RGB").split()[0], lambda v: 255 if v > 170 else 0)
    green = Image.eval(image.convert("RGB").split()[1], lambda v: 255 if v < 90 else 0)
    from PIL import ImageChops

    return ImageChops.multiply(mask, green).getbbox()


@pytest.mark.parametrize("face_h", [60, 180, 720])
def test_every_close_source_gets_the_same_face_size_at_the_same_place(tmp_path, face_h) -> None:
    w = round(face_h * 0.8)
    size = (max(800, 6 * w), max(1000, 6 * face_h))
    photo = source(tmp_path, f"f{face_h}", geo.FACE, size, (size[0] // 2 - w // 2, size[1] // 3, w, face_h))
    prepared = sources.prepare(photo, sources.CLOSE, tmp_path / "out.png")
    assert prepared.size == sources.CANVAS[sources.CLOSE] and prepared.face_px == pytest.approx(288, abs=0.5)
    assert prepared.scale == pytest.approx(288 / face_h, rel=1e-3)
    assert prepared.low_detail == (288 / face_h > sources.LOW_DETAIL_SCALE)
    with Image.open(prepared.path) as image:
        assert image.size == (768, 1024)
        left, top, right, bottom = _red_box(image)
    assert bottom - top == pytest.approx(288, abs=4) and (top + bottom) / 2 == pytest.approx(0.42 * 1024, abs=4)
    assert (left + right) / 2 == pytest.approx(384, abs=4)


def test_a_full_body_outfit_photo_is_a_full_length_picture_with_the_body_face_size(tmp_path) -> None:
    photo = source(tmp_path, "body", geo.FULL, (1000, 2600), (450, 200, 100, 130))
    prepared = sources.prepare(photo, sources.BODY, tmp_path / "body.png")
    assert prepared.size == (576, 1152) and prepared.face_px == pytest.approx(104, abs=0.5) and not prepared.low_detail
    assert prepared.scale == pytest.approx(0.8)  # reduced: 130 px -> 104 px
    with Image.open(prepared.path) as image:
        left, top, right, bottom = _red_box(image)
        assert bottom - top == pytest.approx(104, abs=3) and (top + bottom) / 2 == pytest.approx(0.165 * 1152, abs=3)
        assert image.getpixel((288, 1100))[2] > 120  # the body below the face is in the picture


def test_only_the_subject_box_and_the_photo_are_shown_the_rest_is_studio_grey(tmp_path) -> None:
    photo = source(tmp_path, "boxed", geo.FACE, (1200, 900), (550, 300, 100, 120), box=(450, 150, 300, 400))
    prepared = sources.prepare(photo, sources.CLOSE, tmp_path / "boxed.png")
    with Image.open(prepared.path) as image:
        assert image.getpixel((5, 5)) == sources.BACKGROUND  # outside the box: grey, not the photo's other parts
        assert image.getpixel((384, round(0.42 * 1024))) == FACE_COLOUR or _red_box(image) is not None
    edge = source(tmp_path, "edge", geo.FACE, (400, 300), (150, 10, 100, 120))  # the face at the photo's top edge
    prepared = sources.prepare(edge, sources.CLOSE, tmp_path / "edge.png")
    with Image.open(prepared.path) as image:
        assert image.getpixel((384, 20)) == sources.BACKGROUND  # above the photo: grey


def test_a_photo_without_a_face_is_fitted_whole(tmp_path) -> None:
    path = photo_with_face(tmp_path / "noface.png", (600, 400), (250, 100, 100, 120))
    photo = sources.SourcePhoto("photo_0000000000000009", 0, geo.FACE, path, geo.Box(100, 50, 400, 300), None)
    quality = sources.measure(photo, sources.CLOSE)
    assert quality.face_px is None and quality.score == 0.0
    prepared = sources.prepare(photo, sources.CLOSE, tmp_path / "out.png")
    assert prepared.face_px is None and prepared.scale == pytest.approx(768 / 400)


def test_training_crops_already_hold_a_fixed_face_size_per_framing_at_every_resolution() -> None:
    """C2b's check of L1b's crops: a proposal's box is a fixed multiple of the face, so the face in the bucket crop has
    one size per framing and bucket whatever the photo's resolution (only a photo too tight for the margin, or a box
    the user drew, differs; padding would teach the LoRA borders, so the crops stay as they are)."""
    sizes = {}
    for k in (0.5, 1, 2, 4):
        for framing, (w, h, face) in {geo.HEAD: (2000, 1500, (900, 400, 150, 180)),
                                      geo.BODY: (1200, 2400, (550, 200, 100, 120))}.items():  # fmt: skip
            f = geo.Face(face[0] * k, face[1] * k, face[2] * k, face[3] * k, 0.95)
            p = geo.propose(f, int(w * k), int(h * k), framing)
            plan = geo.crop_plan(p.box, p.orientation)
            sizes.setdefault((framing, p.orientation), set()).add(round(f.h * plan.size[1] / p.box.h))
    assert sizes == {(geo.HEAD, geo.LANDSCAPE): {160}, (geo.BODY, geo.PORTRAIT): {80}}


# --- the job, the record and its display --------------------------------------------------------------------


def _store(tmp_path: Path) -> SqliteSceneStore:
    media = tmp_path / "media"
    return SqliteSceneStore.open(tmp_path / "data" / "state.sqlite3",
                                 MediaRoots(media / "uploads", media / "staging", media / "published", tmp_path / "cast"))  # fmt: skip


@pytest.fixture
def cast_site(tmp_path):
    """An actor with three photos through the real Cast (fake detector): two close portraits and a full body."""
    store = _store(tmp_path)
    cast = CastLibrary(tmp_path / "cast", store, detector=FakeDetector(), caption_thread=False)
    sheets = SheetLibrary(tmp_path / "cast", store)
    cast.sheets = sheets
    actor = cast.create_actor("Ada")["actor_id"]
    small = cast.add_photo(actor, photo_with_face(tmp_path / "in" / "small.png", (360, 270), (150, 68, 60, 75)))
    big = cast.add_photo(actor, photo_with_face(tmp_path / "in" / "big.png", (2400, 1800), (1000, 450, 400, 500)))
    body = cast.add_photo(actor, photo_with_face(tmp_path / "in" / "body.png", (900, 1800), (420, 180, 56, 70)))
    cast.set_box(body["photo_id"], framing="body")
    yield cast, sheets, actor, store, tmp_path, (small["photo_id"], big["photo_id"], body["photo_id"])
    cast.close()
    store.close()


def _sizes_then_render(proc) -> None:
    """The fake driver, which first notes its input pictures' sizes (the job folder goes when the job ends)."""
    proc.sizes = {}
    for view in proc.job["views"]:
        for path in view["images"]:
            with Image.open(path) as image:
                proc.sizes[Path(path).name] = image.size
    fakes.renders_all(proc)


def _runner(tmp_path, sheets, seen, settings=None):
    slot = fakes.image_slot(tmp_path / "models", flux=False)
    settings = settings or type("S", (), {"venv_dir": tmp_path / "venv", "logs_dir": tmp_path / "logs",
                                          "models_overrides_dir": slot.parent})()  # fmt: skip
    return fakes.original_photos(jobs.SheetRunner(settings, sheets, fakes.Host(),
                                                  spawn=fakes.spawner(_sizes_then_render, seen=seen), poll_s=0.01,
                                                  cutout_installed=fakes.no_cutout_model,
                                                  cutout_model=fakes.no_cutout_state))  # fmt: skip


def _wait(runner) -> None:
    import threading
    import time

    deadline = time.monotonic() + 10
    while runner.running and time.monotonic() < deadline:
        threading.Event().wait(0.01)
    assert not runner.running


def test_the_job_uses_the_best_photos_scales_them_and_records_them(cast_site) -> None:
    cast, sheets, actor, store, tmp, (small, big, body) = cast_site
    assert {p.photo_id for p in sheets.sources(actor)} == {small, big, body}
    seen = []
    runner = _runner(tmp, sheets, seen)
    runner.start(actor)
    _wait(runner)
    assert runner.view()["last"][actor]["state"] == "done"
    job = seen[0].job
    for view in job["views"]:
        roles = [(s["role"], s["photo_id"]) for s in view["sources"]]
        assert roles == [("face", big), ("outfit", body)], view["kind"]  # the large face, not the first photo
        assert view["images"][:2] == view["identity"] and all(Path(p).name.startswith("src-") for p in view["identity"])
        assert seen[0].sizes[Path(view["identity"][0]).name] == (768, 1024)
        assert seen[0].sizes[Path(view["identity"][1]).name] == (576, 1152)
    assert job["prompts"]["files"][0] == "tasks/sheet-views.md" and job["prompts"]["errors"] == []
    assert job["recipe"]["id"] == "iatdn-sheet-views-v2"
    item = sheets.actor_view(actor)["views"][1]
    assert item["sources_recorded"] and [s["role"] for s in item["sources"]] == ["face", "outfit"]
    face_src = item["sources"][0]
    assert face_src["photo_id"] == big and face_src["url"].startswith(f"/cast/{actor}/{big}.crop-")
    assert face_src["scale"] < 1 and not face_src["low_detail"] and not face_src["picked"]
    assert item["sources"][1]["low_detail"] is False and item["low_detail"] is False
    assert item["prompt_files"][0] == "tasks/sheet-views.md"


def test_a_redo_with_picked_photos_uses_them_and_flags_a_low_detail_source(cast_site) -> None:
    cast, sheets, actor, store, tmp, (small, big, body) = cast_site
    seen = []
    runner = _runner(tmp, sheets, seen)
    with pytest.raises(jobs.SheetRejected, match="among the actor's cropped photos"):
        runner.start(actor, ["face"], {"face": {"face": "photo_ffffffffffffffff", "outfit": None}})
    with pytest.raises(jobs.SheetRejected, match="only for the view being made"):
        runner.start(actor, ["face"], {"side": {"face": small, "outfit": None}})
    runner.start(actor, ["face"], {"face": {"face": small, "outfit": None}})
    _wait(runner)
    (view,) = seen[0].job["views"]
    assert [(s["role"], s["photo_id"], s["picked"]) for s in view["sources"]] == [("face", small, True)]
    assert view["sources"][0]["low_detail"] and view["sources"][0]["scale"] > sources.LOW_DETAIL_SCALE
    assert "Picture 2" not in view["prompt"]  # one picture of the actor: no outfit picture named
    item = sheets.actor_view(actor)["views"][0]
    assert item["low_detail"] and item["low_detail_note"] == "low detail source" and item["sources"][0]["picked"]
    cast.remove_photo(small)  # a source photo removed later is shown as removed
    item = sheets.actor_view(actor)["views"][0]
    assert item["sources"][0]["removed"] and item["sources"][0]["url"] is None


# --- the prompt files -----------------------------------------------------------------------------------------


def _l1c_prompt_for(kind: str, family: str, identity_count: int, *, with_guide: bool, angle_lora: bool) -> str:
    """L1c's prompt_for as it was at fd1b3df (golden: the old template must give these bytes)."""
    view_text = {
        "face": ("a close-up portrait of the head and shoulders, facing the camera and looking straight into the lens, "
                 "neutral expression"),
        "front": "the whole body from head to feet, standing upright, facing the camera, arms relaxed at the sides",
        "three_quarter": ("the whole body from head to feet, standing upright, the body turned about 45 degrees away "
                          "from the camera (a three-quarter view), arms relaxed"),
        "side": "the whole body from head to feet, standing upright, seen exactly from the side (a profile view), arms relaxed",
        "back": "the whole body from head to feet, standing upright, seen from directly behind, arms relaxed",
    }  # fmt: skip
    studio = ("Plain light-grey seamless studio background, soft even studio lighting, sharp focus, photorealistic. "
              "Only this one person in the picture, nothing else, no text.")  # fmt: skip
    word = recipe.FAMILY_RECIPES[family].picture_word
    who = sheet_prompts.names(word, 1, identity_count)
    parts = [recipe.ANGLE_PROMPTS[kind] + "."] if angle_lora else []
    parts.append(f"A character reference photo of the same person shown in {who}: {view_text[kind]}.")
    parts.append(f"Keep exactly the same face, hair, skin tone, body shape and clothing as in {who}.")
    if with_guide:
        parts.append(f"Match the pose, body direction and framing of the grey mannequin in {word} {identity_count + 1}; "
                     "do not draw the mannequin itself.")  # fmt: skip
    parts.append(studio)
    return " ".join(parts)


def test_the_old_prompt_as_a_template_gives_the_l1c_prompts_byte_for_byte() -> None:
    old = sheet_prompts.load(GuideLibrary(SHIPPED, OLD_TEMPLATE))
    assert old.files[0] == "tasks/sheet-views.md (override)"
    for kind in recipe.VIEWS:
        for family in recipe.FAMILY_RECIPES:
            for count in (1, 2):
                for guide, lora in ((True, False), (False, True), (True, True)):
                    want = _l1c_prompt_for(kind, family, count, with_guide=guide, angle_lora=lora)
                    got = recipe.prompt_for(kind, family, count, with_guide=guide, angle_lora=lora, templates=old)
                    assert got == want, (kind, family, count, guide, lora)


def test_the_shipped_default_is_l1cs_words_as_the_c2b_rule_decided() -> None:
    shipped = sheet_prompts.load(GuideLibrary(SHIPPED, None))
    assert shipped.errors == () and len(shipped.files) == 6 and all("override" not in f for f in shipped.files)
    for kind in recipe.VIEWS:
        for family in recipe.FAMILY_RECIPES:
            for count, guide, lora in ((1, True, False), (2, False, True), (2, True, True)):
                assert recipe.prompt_for(kind, family, count, with_guide=guide, angle_lora=lora, templates=shipped) == \
                    _l1c_prompt_for(kind, family, count, with_guide=guide, angle_lora=lora)  # fmt: skip
    assert recipe.prompt_for("face", "qwen-image-edit", 2, with_guide=False, angle_lora=True) == \
        _l1c_prompt_for("face", "qwen-image-edit", 2, with_guide=False, angle_lora=True)  # the default templates


def test_the_measured_candidate_names_each_picture_and_keeps_the_person() -> None:
    candidate = sheet_prompts.load(GuideLibrary(SHIPPED, NEW_CANDIDATE))  # as an Owner override, as it was measured
    assert candidate.files[0] == "tasks/sheet-views.md (override)" and candidate.errors == ()
    two = recipe.prompt_for("front", "qwen-image-edit", 2, with_guide=False, angle_lora=True, templates=candidate)
    assert two.startswith("<sks> front view eye-level shot wide shot. A character reference photo of the person in "
                          "Picture 1 and Picture 2: the whole body from head to feet")  # fmt: skip
    for words in ("same face", "same age", "same skin tone", "same hairstyle", "build", "garments", "as in Picture 2"):
        assert words in two, words
    assert "mannequin" not in two and "{" not in two and "[" not in two
    one = recipe.prompt_for("side", "flux2-klein", 1, with_guide=True, angle_lora=False, templates=candidate)
    assert "Picture" not in one and "grey mannequin in image 2" in one and "as in image 1" in one
    assert " no " not in f" {one.lower()} " and "without" not in one.lower()  # FLUX.2: describe what is wanted


def _tree(root: Path, files: dict[str, str]) -> Path:
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(text.encode("utf-8"))
    return root


def test_an_owner_override_wins_and_an_invalid_or_empty_one_is_reported(tmp_path) -> None:
    over = _tree(tmp_path / "config" / "guidance", {
        "tasks/sheet-views.md": "<!-- mine -->\nMY {view} FROM {face}\n[outfit] AND {outfit}\n[no-pose] NO GUIDE",
        "tasks/sheet-views.face.md": "my close-up",
    })  # fmt: skip
    t = sheet_prompts.load(GuideLibrary(SHIPPED, over))
    assert t.files[:2] == ("tasks/sheet-views.md (override)", "tasks/sheet-views.face.md (override)") and not t.errors
    assert sheet_prompts.render(t, "face", word="Picture", pictures=2, outfit=True, guide=False) == \
        "MY my close-up FROM Picture 1 AND Picture 2 NO GUIDE"  # fmt: skip
    assert sheet_prompts.render(t, "front", word="image", pictures=1, outfit=False, guide=True, angle="<sks> x") == \
        "<sks> x. MY " + t.views["front"] + " FROM image 1"  # fmt: skip
    (over / "tasks" / "sheet-views.md").write_bytes(b"bad \x07 control")
    (over / "tasks" / "sheet-views.side.md").write_bytes(b"")
    t = sheet_prompts.load(GuideLibrary(SHIPPED, over))
    assert t.files[0] == "tasks/sheet-views.md" and "control characters" in t.errors[0]  # the shipped one applies
    assert t.views["side"] == "" and "tasks/sheet-views.side.md (empty override)" in t.files
    (over / "tasks" / "sheet-views.md").write_bytes(b"")
    t = sheet_prompts.load(GuideLibrary(SHIPPED, over))
    assert t.files[0] == "tasks/sheet-views.md" and "empty override is not used" in t.errors[0]
    with pytest.raises(sheet_prompts.SheetPromptError, match="missing or invalid"):
        sheet_prompts.load(GuideLibrary(tmp_path / "nothing", None))


def test_a_sheet_job_reads_the_owner_override_of_its_scratch_state_root(cast_site) -> None:
    cast, sheets, actor, store, tmp, _ = cast_site
    over = _tree(tmp / "state" / "config" / "guidance", {"tasks/sheet-views.front.md": "standing on one leg"})
    slot = fakes.image_slot(tmp / "models", flux=False)
    settings = type("S", (), {"venv_dir": tmp / "venv", "logs_dir": tmp / "logs", "models_overrides_dir": slot.parent,
                              "default_guidance_dir": SHIPPED, "guidance_override_dir": over})()  # fmt: skip
    seen = []
    runner = _runner(tmp, sheets, seen, settings)
    runner.start(actor, ["front"])
    _wait(runner)
    (view,) = seen[0].job["views"]
    assert "standing on one leg" in view["prompt"]
    record = json.loads(store._query("SELECT record_json FROM actor_sheet_views")[0]["record_json"])
    assert "tasks/sheet-views.front.md (override)" in record["prompt_files"]
