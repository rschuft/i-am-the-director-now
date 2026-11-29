"""W34: a Face & hair subject reaches the reference adapter (MSR) as one face sheet per person, not as its tight crop.

The Owner: with identity hold and Face & hair on, "the faces from the reference images seem to get used, but they
appear as a giant zoomed in head instead of the scene that started the segment". The adapter was trained on landscape
character sheets (a face panel about half the frame height, a light background, one sheet per slot); the tight crop
alone, fitted to the render frame, filled its height. The sheet: the render's size, white, the head about half its
height, a person's head views side by side in ONE slot, and the prompt names the role. Pure geometry and slot tests,
then the real runtime with a fake detector and renderer (``test_reference_person.PersonRig``).
"""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

import pytest
from PIL import Image

import i_am_the_director_now.domain.references as refs
from i_am_the_director_now.domain.types import ReferenceCrop, ReferenceImage, ReferencePerson
from i_am_the_director_now.inference import recipe
from i_am_the_director_now.media import reference_sheet as sheets

from .test_api import SEED
from .test_cast import _png_bytes
from .test_identity_hold import INFO
from .test_reference_person import ONE, PICTURE, PersonRig, _client, _ref, _start
from .test_references_api import _add, _direct

WHITE = (255, 255, 255)


def _head(path: Path, size: tuple[int, int], color: tuple[int, int, int]) -> str:
    Image.new("RGB", size, color).save(path)
    return str(path)


def _gradient(flip: bool) -> bytes:
    image = Image.new("RGB", (640, 480))
    image.putdata([((639 - x if flip else x) * 255 // 639, y * 255 // 479, (x * 3 + y) % 256)
                   for y in range(480) for x in range(640)])  # fmt: skip
    buf = io.BytesIO()
    image.save(buf, "PNG")
    return buf.getvalue()


# --- the sheet's geometry -------------------------------------------------------------------------------------------


def test_one_face_is_half_the_frame_height_centred_at_the_render_aspect() -> None:
    assert recipe.MSR_FACE_SHEET_HEAD_FRACTION == 0.5 and recipe.MSR_FACE_SHEET_VIEWS == 3
    (box,) = sheets.face_sheet_layout([173 / 226], 768, 448)
    left, top, w, h = box
    assert h == 224 and abs(w - 224 * 173 / 226) <= 1  # half the height, the crop's own aspect (never stretched)
    assert abs(left + w / 2 - 384) <= 1 and abs(top + h / 2 - 224) <= 1  # centred
    # The same fraction at the stage-1 size (the adapter resizes the sheet; same aspect, so nothing is cropped).
    assert sheets.face_sheet_layout([173 / 226], 384, 224)[0][3] == 112


def test_several_views_sit_side_by_side_at_the_same_height_and_a_row_too_wide_is_scaled_down() -> None:
    boxes = sheets.face_sheet_layout([0.8, 0.75, 0.7], 768, 448)
    assert [b[3] for b in boxes] == [224, 224, 224] and len({b[1] for b in boxes}) == 1
    assert boxes[0][0] + boxes[0][2] < boxes[1][0] and boxes[1][0] + boxes[1][2] < boxes[2][0]  # in order, a gap
    assert abs((boxes[0][0] + boxes[2][0] + boxes[2][2]) / 2 - 384) <= 1  # the row is centred
    wide = sheets.face_sheet_layout([2.0, 2.0], 768, 448)  # 2 x 448 px would not fit the width
    margin = round(sheets.MARGIN_FRACTION * 448)
    assert wide[0][3] < 224 and wide[0][0] >= margin and wide[1][0] + wide[1][2] <= 768 - margin
    assert sheets.face_sheet_layout([], 768, 448) == []


def test_the_sheet_is_white_at_the_render_size_with_the_faces_in_their_boxes(tmp_path: Path) -> None:
    heads = [_head(tmp_path / "a.png", (173, 226), (200, 30, 30)), _head(tmp_path / "b.png", (160, 230), (30, 30, 200))]
    image, panels = sheets.compose_face_sheet(heads, 768, 448, slot=2)
    assert image.size == (768, 448) and image.mode == "RGB"
    assert [image.getpixel(p) for p in ((0, 0), (767, 0), (0, 447), (767, 447), (384, 5))] == [WHITE] * 5
    assert [(p.slot, p.kind, p.supplied) for p in panels] == [(2, sheets.FACE, False)] * 2
    for panel, color in zip(panels, ((200, 30, 30), (30, 30, 200)), strict=True):
        left, top, w, h = panel.box
        assert h == 224 and image.getpixel((left + w // 2, top + h // 2)) == color
    with pytest.raises(ValueError):
        sheets.compose_face_sheet([], 768, 448)


def test_the_cache_keeps_a_face_sheet_by_its_faces_and_size(tmp_path: Path) -> None:
    head = _head(tmp_path / "a.png", (173, 226), (200, 30, 30))
    sha = hashlib.sha256(Path(head).read_bytes()).hexdigest()
    cache = sheets.SheetCache(tmp_path / "sheets")
    first = cache.face_sheet([(head, sha)], 768, 448, slot=1)
    again = cache.face_sheet([(head, sha)], 768, 448, slot=1)
    assert first.reused is False and again.reused is True and first.sha256 == again.sha256 == first.record()["sha256"]
    assert first.path == again.path and first.path.parent == (tmp_path / "sheets").resolve()
    assert first.record()["version"] == sheets.FACE_SHEET_VERSION and again.panels == first.panels
    assert "views" not in first.record() and Image.open(first.path).size == (768, 448)
    assert cache.face_sheet([(head, sha)], 384, 224).key != first.key  # another size, another sheet
    assert sheets.Sheet(first.path, "0" * 64, "k", 1, 1, (), False).record()["version"] == sheets.SHEET_VERSION  # Ingredients


# --- one slot per person and the role in the prompt -----------------------------------------------------------------


def _crop(n: int) -> ReferenceCrop:
    return ReferenceCrop(f"upload_{n:016x}", f"C:/m/upload_{n:016x}.png", f"{n:064x}", 100, 120, (0, 0, 100, 120))


def _image(n: int, label: str, *, face_only: bool = True, head: bool = True, views: int = 0,
           role: str = refs.ROLE_SUBJECT) -> ReferenceImage:  # fmt: skip
    person = ReferencePerson(((10.0, 10.0, 50.0, 60.0),), face=0, origin="proposed", head=_crop(100 + n) if head else None,
                             view_heads=tuple(_crop(200 + 10 * n + k) for k in range(views)))  # fmt: skip
    return ReferenceImage(f"upload_{n:016x}", role, label, f"C:/m/p{n}.png", f"{n + 50:064x}", 640, 480,
                          person=person if role == refs.ROLE_SUBJECT else None, face_only=face_only)  # fmt: skip


def _slots(images):
    return [{"slot": n, "source": refs.SOURCE_USER, "role": r.role, "label": r.label, "path": r.path, "ref_id": r.ref_id,
             "sha256": r.sha256} for n, r in enumerate(images, 1)]  # fmt: skip


def test_a_person_with_several_face_and_hair_photos_is_one_slot_with_their_faces() -> None:
    wren1, wren2, ben, kitchen = _image(1, "Wren"), _image(2, "wren"), _image(3, "Ben", face_only=False), \
        _image(4, "Kitchen", face_only=False, role=refs.ROLE_BACKGROUND)  # fmt: skip
    slots = refs.msr_face_slots(_slots([wren1, wren2, ben, kitchen]), {r.ref_id: r for r in (wren1, wren2, ben, kitchen)},
                                limit=3)  # fmt: skip
    assert [(s["slot"], s["label"], s.get("face_only", False)) for s in slots] == [
        (1, "Wren", True), (2, "Ben", False), (3, "Kitchen", False)]
    assert [f["sha256"] for f in slots[0]["faces"]] == [wren1.person.head.sha256, wren2.person.head.sha256]
    assert slots[0]["merged"] == [wren2.ref_id] and slots[0]["ref_id"] == wren1.ref_id
    assert {k: v for k, v in slots[1].items() if k != "slot"} == {k: v for k, v in _slots([ben])[0].items() if k != "slot"}
    prompt, prefix = refs.reference_prompt("She waves.", slots)
    assert prefix == "Image 1: Wren's face and hair. Image 2: Ben. Image 3: the setting, Kitchen."
    assert prompt == f"{prefix} She waves."


def test_an_actors_head_views_join_its_face_up_to_the_limit_without_duplicates() -> None:
    actor = _image(1, "Anna", views=2)
    again = _image(2, "Anna", views=0)
    again = ReferenceImage(again.ref_id, again.role, again.label, again.path, again.sha256, 640, 480,
                           person=ReferencePerson(head=actor.person.head), face_only=True)  # the same face crop
    slots = refs.msr_face_slots(_slots([actor, again]), {actor.ref_id: actor, again.ref_id: again}, limit=3)
    assert len(slots) == 1 and [f["sha256"] for f in slots[0]["faces"]] == [
        actor.person.head.sha256, *(c.sha256 for c in actor.person.view_heads)]
    assert [len(refs.msr_face_slots(_slots([actor]), {actor.ref_id: actor}, limit=n)[0]["faces"]) for n in (1, 2)] == [1, 2]
    assert refs.face_heads(actor) == (actor.person.head, *actor.person.view_heads)
    assert refs.face_heads(_image(5, "Off", face_only=False)) == () and refs.face_heads(_image(6, "No face", head=False)) == ()


def test_face_and_hair_without_a_face_keeps_its_picture_but_names_the_role() -> None:
    bare = _image(1, "Wren", head=False)
    (slot,) = refs.msr_face_slots(_slots([bare]), {bare.ref_id: bare}, limit=3)
    assert slot["face_only"] is True and "faces" not in slot and slot["path"] == bare.path
    assert refs.reference_prompt("x", [slot])[1] == "Image 1: Wren's face and hair."


def test_without_face_and_hair_the_slots_and_the_prompt_are_as_before() -> None:
    ben, kitchen = _image(3, "Ben", face_only=False), _image(4, "Kitchen", face_only=False, role=refs.ROLE_BACKGROUND)
    before = _slots([ben, kitchen])
    assert refs.msr_face_slots(before, {r.ref_id: r for r in (ben, kitchen)}, limit=3) == before
    assert refs.reference_prompt("x", before)[1] == "Image 1: Ben. Image 2: the setting, Kitchen."
    implicit = refs.msr_slots([], ("C:/m/upload_0000000000000001.png", "a" * 64))
    assert refs.msr_face_slots(implicit, {}, limit=3) == implicit  # the starting image as reference 1, as before
    record = refs.recipe_record(mode="msr", identity_hold=True, available=True, slots=before)
    assert [sorted(s) for s in record["slots"]] == [["ref_id", "role", "sha256", "slot", "source"]] * 2


# --- the runtime: what the adapter reads and what the recipe records ------------------------------------------------


def _face_only_on(c, ref_id: str) -> None:
    assert c.put(f"/api/references/{ref_id}/face-only", json={"on": True}).status_code == 200


def test_identity_hold_reads_one_face_sheet_for_a_persons_photos(tmp_path: Path) -> None:
    rig = PersonRig(tmp_path, ONE, adapter=INFO)
    with _client(rig) as c:
        _start(rig, c)
        assert c.put("/api/settings/identity-hold", json={"enabled": True}).status_code == 200
        assert _add(c, "Wren", image=PICTURE).status_code == 200
        assert _add(c, "Wren", image=_gradient(True)).status_code == 200
        first, second = _ref(rig, 1), _ref(rig, 2)
        _face_only_on(c, first.ref_id)
        _face_only_on(c, second.ref_id)
        record = _direct(rig, c, "Wren waves")
        again = _direct(rig, c, "Wren nods")
    request = rig.renderer.requests[-2]
    (sent,) = request.references
    assert sent.slot == 1 and sent.label == "Wren" and Path(sent.path).parent.name == sheets.SHEETS_DIR
    assert request.prompt.startswith("Image 1: Wren's face and hair. ")
    sheet = Image.open(sent.path)
    assert sheet.size == (request.width, request.height) and sheet.getpixel((0, 0)) == WHITE
    (slot,) = record.recipe["slots"]
    heads = [first.person.head.sha256, second.person.head.sha256]
    assert slot["sha256"] == first.person.head.sha256 and slot["ref_id"] == first.ref_id and slot["face_only"] is True
    assert slot["merged"] == [second.ref_id] and slot["face_sheet"]["faces"] == heads
    assert slot["used_sha256"] == slot["face_sheet"]["sha256"] == hashlib.sha256(Path(sent.path).read_bytes()).hexdigest()
    assert [p["box"][3] for p in slot["face_sheet"]["panels"]] == [request.height // 2] * 2
    assert record.recipe["prompt_prefix"] == "Image 1: Wren's face and hair."
    # The revision's reference record is as before (each photo its own slot, the face crop it holds).
    assert [s["face_only"]["sha256"] for s in record.references["slots"]] == heads
    assert again.recipe["slots"][0]["face_sheet"]["reused"] is True
    assert rig.renderer.requests[-1].references[0].path == sent.path


def test_a_face_crop_that_no_longer_verifies_is_left_out_of_the_sheet(tmp_path: Path) -> None:
    rig = PersonRig(tmp_path, ONE, adapter=INFO)
    with _client(rig) as c:
        _start(rig, c)
        assert c.put("/api/settings/identity-hold", json={"enabled": True}).status_code == 200
        assert _add(c, "Wren", image=PICTURE).status_code == 200
        assert _add(c, "Wren", image=_gradient(True)).status_code == 200
        first, second = _ref(rig, 1), _ref(rig, 2)
        _face_only_on(c, first.ref_id)
        _face_only_on(c, second.ref_id)
        Path(second.person.head.path).write_bytes(b"not the face crop")
        record = _direct(rig, c, "Wren waves")
    assert record.recipe["slots"][0]["face_sheet"]["faces"] == [first.person.head.sha256]


def test_an_actors_head_views_are_cut_kept_and_held_in_its_one_sheet(tmp_path: Path) -> None:
    rig = PersonRig(tmp_path, adapter=INFO)  # the fake detector's default: one centred face per photo
    with _client(rig) as c:
        _start(rig, c)
        assert c.put("/api/settings/identity-hold", json={"enabled": True}).status_code == 200
        actor = next(a for a in c.post("/api/cast/actors", json={"name": "Anna"}).json()["actors"] if a["name"] == "Anna")
        for color in ((120, 140, 160), (160, 120, 90)):
            r = c.post(f"/api/cast/actors/{actor['actor_id']}/photos",
                       files={"image": ("p.png", _png_bytes((1200, 900), color), "image/png")})  # fmt: skip
            assert r.status_code == 200, r.text
        photos = next(a for a in r.json()["actors"] if a["actor_id"] == actor["actor_id"])["photos"]
        assert c.patch(f"/api/cast/photos/{photos[1]['photo_id']}", json={"view": "three_quarter"}).status_code == 200
        added = c.post("/api/references/actor", json={"actor": actor["actor_id"], "face_only": True})
        assert added.status_code == 200, added.text
        ref = _ref(rig)
        record = _direct(rig, c, "Anna smiles")
        assets = {row["id"] for row in rig.runtime.store.assets()}
        kept = rig.runtime.store.reference_set(record.revision)[0]
        rig.runtime.submit_seed(Path(rig.runtime.snapshot().preview.path), SEED, carried=(ref,))  # the next scene
        carried = _ref(rig)
    (view_head,) = ref.person.view_heads
    assert [v.kind for v in ref.views] == ["face", "three_quarter"] and Image.open(view_head.path).getpixel((5, 5)) == (160, 120, 90)
    assert f"upload:{view_head.ref_id}" in assets and kept.person.view_heads == ref.person.view_heads
    (slot,) = record.recipe["slots"]
    assert slot["face_sheet"]["faces"] == [ref.person.head.sha256, view_head.sha256]
    assert len(slot["face_sheet"]["panels"]) == 2 and "merged" not in slot
    assert record.references["slots"][0]["face_only"]["sha256"] == ref.person.head.sha256  # the record as before
    (copied,) = carried.person.view_heads  # carried into a new scene: a managed copy of its own
    assert copied.sha256 == view_head.sha256 and copied.path != view_head.path and carried.face_only is True


def test_a_reference_without_face_and_hair_is_held_as_before(tmp_path: Path) -> None:
    rig = PersonRig(tmp_path, ONE, adapter=INFO)
    with _client(rig) as c:
        _start(rig, c)
        assert c.put("/api/settings/identity-hold", json={"enabled": True}).status_code == 200
        assert _add(c, "Wren", image=PICTURE).status_code == 200
        record = _direct(rig, c, "Wren waves")
        ref = _ref(rig)
    (sent,) = rig.renderer.requests[-1].references
    assert sent.path == ref.person.person.path and rig.renderer.requests[-1].prompt.startswith("Image 1: Wren. ")
    assert record.recipe["slots"] == [{"slot": 1, "source": refs.SOURCE_USER, "role": "subject", "ref_id": ref.ref_id,
                                       "sha256": ref.person.person.sha256}]  # fmt: skip
