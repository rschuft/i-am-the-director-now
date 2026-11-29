"""Scene references: the person a picture is for, and Face only (the Owner's requests of 2026-11-27).

"The reference images on the main screen don't let you pick a face from multiple people" and "don't have an option for
just preserving the face". The app runs the real runtime, coordinator, store and cast with a fake face detector (the
detector's faces are given per test; the pictures are plain colours, so a crop is checked by its box and size); the
director records the references it is given (``test_references_api.RefDirector``) and the renderer the requests.
"""

from __future__ import annotations

import hashlib
import threading
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

import i_am_the_director_now.domain.references as refs
from i_am_the_director_now.cast import geometry as geo
from i_am_the_director_now.domain.types import Phase

from .test_api import BASE, SEED, TIMEOUT, Rig, _seed
from .test_cast import CastRig, FakeDetector
from .test_identity_hold import INFO
from .test_references_api import RefDirector, _add, _direct

ONE = [geo.Face(250.0, 120.0, 80.0, 100.0, 0.9)]
TWO = [geo.Face(90.0, 110.0, 70.0, 88.0, 0.9), geo.Face(450.0, 120.0, 64.0, 80.0, 0.9)]  # largest first


class PersonRig(CastRig):
    """The cast rig (no identity LoRAs) whose detector's faces each test sets; optionally the reference adapter."""

    def __init__(self, root: Path, faces=None, adapter=None) -> None:
        super().__init__(root, loras=())
        self.detector = FakeDetector(faces)
        self.adapter = adapter

    def factory(self, settings):
        runtime = super().factory(settings)
        if self.adapter is not None:
            runtime.reference_adapter = self.adapter
            runtime.reference_adapter_note = f"Reference adapter {self.adapter.id} (Licon MSR) is loaded."
        return runtime


def _picture() -> bytes:
    """A 640x480 gradient: every box of it has pixels of its own (a plain colour would give equal crops)."""
    import io

    image = Image.new("RGB", (640, 480))
    image.putdata([(x * 255 // 639, y * 255 // 479, (x + y) % 256) for y in range(480) for x in range(640)])
    buf = io.BytesIO()
    image.save(buf, "PNG")
    return buf.getvalue()


PICTURE = _picture()


def _add_wren(c: TestClient):
    return _add(c, "Wren", image=PICTURE)


def _client(rig: Rig) -> TestClient:
    return TestClient(rig.app(web_dist=rig.settings.repo_root / "no-dist"), base_url=BASE)


def _slot(c: TestClient, n: int = 1) -> dict:
    return c.get("/api/references").json()["slots"][n - 1]


def _ref(rig: Rig, n: int = 1):
    return rig.runtime.references()[n - 1]


def _sha(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _last_director_refs(rig: Rig):
    return rig.director.kwargs[-1][1]["references"]


def _touches(box: dict, face: geo.Face) -> bool:
    return box["x"] < face.x + face.w and face.x < box["x"] + box["w"] and box["y"] < face.y + face.h and \
        face.y < box["y"] + box["h"]


def _start(rig: Rig, c: TestClient) -> None:
    assert c.get("/").status_code == 200
    rig.wait_published(_seed(c, prompt=SEED).json()["revision"])


# --- detection with 0, 1 and several faces --------------------------------------------------------------------------


def test_one_face_is_picked_at_once_and_the_director_sees_only_that_person(tmp_path: Path) -> None:
    rig = PersonRig(tmp_path, ONE)
    with _client(rig) as c:
        _start(rig, c)
        assert _add_wren(c).status_code == 200
        slot = _slot(c)
        person = slot["person"]
        assert person["faces"] == [{"x": 250.0, "y": 120.0, "w": 80.0, "h": 100.0}] and person["face"] == 0
        assert person["origin"] == refs.ORIGIN_PROPOSED and person["hint"] is None and person["uses"] == "person"
        assert person["box"] is not None and person["head"] is not None and person["face_only"] is False
        ref = _ref(rig)
        crop, head = ref.person.person, ref.person.head
        # The Cast's full-body proposal for that face, cut from the picture's own pixels (never scaled).
        assert crop.box == (person["box"]["x"], person["box"]["y"], person["box"]["w"], person["box"]["h"])
        assert Image.open(crop.path).size == (crop.width, crop.height) == crop.box[2:] and _sha(crop.path) == crop.sha256
        assert crop.box[3] > crop.box[2]  # a full body is a portrait box
        # The face crop: the face widened to hold the hair, inside the picture.
        x, y, w, h = head.box
        assert x < 250 and x + w > 330 and y < 120 - 40 and y + h > 220 and Image.open(head.path).size == (w, h)
        record = _direct(rig, c, "Wren looks up")
    sent = _last_director_refs(rig)[0]
    assert (str(sent.path), sent.sha256, sent.face_only) == (crop.path, crop.sha256, False)
    slot_record = record.references["slots"][0]
    assert slot_record["sha256"] == ref.sha256 and slot_record["used_sha256"] == crop.sha256
    assert slot_record["person"] == {"faces": 1, "face": 0, "origin": "proposed", "box": list(crop.box),
                                     "sha256": crop.sha256}  # fmt: skip
    assert rig.renderer.requests[-1].references[0].path == crop.path  # the request's references: the crop too


def test_several_faces_wait_for_a_pick_and_never_block_a_direction(tmp_path: Path) -> None:
    rig = PersonRig(tmp_path, TWO)
    with _client(rig) as c:
        _start(rig, c)
        assert _add_wren(c).status_code == 200
        person = _slot(c)["person"]
        assert len(person["faces"]) == 2 and person["face"] is None and person["box"] is None
        assert person["hint"] == refs.PICK_HINT == "Several people: pick the one this is for"
        assert person["uses"] == "picture"
        record = _direct(rig, c, "Wren waves")  # not blocked: the whole picture, as before
        ref = _ref(rig)
        sent = _last_director_refs(rig)[0]
        assert (str(sent.path), sent.sha256) == (ref.path, ref.sha256)
        assert record.references["slots"][0]["person"] == {"faces": 2, "face": None, "origin": None, "box": None,
                                                           "sha256": None}  # fmt: skip
        assert "used_sha256" not in record.references["slots"][0]

        # Pick the second person: a box around that face that keeps the other one out.
        picked = c.put(f"/api/references/{ref.ref_id}/person", json={"face": 1})
        assert picked.status_code == 200, picked.text
        person = picked.json()["slots"][0]["person"]
        assert person["face"] == 1 and person["origin"] == "user" and person["hint"] is None
        assert _touches(person["box"], TWO[1]) and not _touches(person["box"], TWO[0])
        second = _direct(rig, c, "Wren smiles")
        crop = _ref(rig).person.person
        assert _last_director_refs(rig)[0].sha256 == crop.sha256
        assert second.references["change"] == refs.CHANGE_USER  # a pick is a change of the set
        assert second.references["slots"][0]["person"]["face"] == 1

        # Change it: the other face, then a box drawn around the second face again.
        assert c.put(f"/api/references/{ref.ref_id}/person", json={"face": 0}).status_code == 200
        other = _ref(rig).person
        assert other.face == 0 and other.person.sha256 != crop.sha256 and not _touches(_slot(c)["person"]["box"], TWO[1])
        third = _direct(rig, c, "Wren sits")
        assert third.references["change"] == refs.CHANGE_USER and third.references["slots"][0]["person"]["face"] == 0
        drawn = c.put(f"/api/references/{ref.ref_id}/person", json={"box": {"x": 430, "y": 90, "w": 110, "h": 200}})
        assert drawn.status_code == 200, drawn.text
        assert _ref(rig).person.face == 1 and _ref(rig).person.origin == "user"  # drawn on the second face
        fourth = _direct(rig, c, "Wren stands")
        assert fourth.references["change"] == refs.CHANGE_USER
        unchanged = _direct(rig, c, "Wren nods")  # no change: the same set
        assert unchanged.references["change"] is None


def test_without_a_face_or_a_detector_the_owner_draws_the_box(tmp_path: Path) -> None:
    rig = PersonRig(tmp_path, [])
    with _client(rig) as c:
        _start(rig, c)
        assert _add_wren(c).status_code == 200
        ref = _ref(rig)
        assert _slot(c)["person"]["hint"] == refs.DRAW_HINT and _slot(c)["person"]["detected"] is True
        refused = c.put(f"/api/references/{ref.ref_id}/person", json={"face": 0})
        assert refused.status_code == 409 and "no such face" in refused.json()["detail"]
        assert c.put(f"/api/references/{ref.ref_id}/person", json={"face": 0, "box": {"x": 1, "y": 1, "w": 9, "h": 9}}
                     ).status_code == 422  # fmt: skip
        drawn = c.put(f"/api/references/{ref.ref_id}/person", json={"box": {"x": 100, "y": 50, "w": 150, "h": 300}})
        assert drawn.status_code == 200, drawn.text
        person = drawn.json()["slots"][0]["person"]
        assert person["face"] is None and person["head"] is None and person["box"] is not None
        assert person["uses"] == "person" and person["hint"] is None
        # Face only with no face known: described by the face, held with the person's box.
        assert c.put(f"/api/references/{ref.ref_id}/face-only", json={"on": True}).status_code == 200
        assert _slot(c)["person"]["uses"] == "person"
        record = _direct(rig, c, "Wren looks around")
        sent = _last_director_refs(rig)[0]
        assert sent.face_only and sent.sha256 == _ref(rig).person.person.sha256
        assert record.references["slots"][0]["face_only"] == {"box": None, "sha256": None}
        # A background has neither.
        assert _add(c, "Hall", "background", color=(20, 20, 200)).status_code == 200
        hall = _ref(rig, 2)
        assert c.put(f"/api/references/{hall.ref_id}/person", json={"face": 0}).status_code == 409
        assert c.put(f"/api/references/{hall.ref_id}/face-only", json={"on": True}).status_code == 409
        assert c.put(f"/api/references/{hall.ref_id}/face-only", json={"on": "yes"}).status_code == 422

    rig = PersonRig(tmp_path / "none")
    rig.detector = None  # no face detector installed
    with _client(rig) as c:
        _start(rig, c)
        assert _add_wren(c).status_code == 200
        assert _slot(c)["person"]["hint"] == refs.NO_DETECTOR_HINT and _slot(c)["person"]["detected"] is False


def test_a_runtime_without_a_cast_looks_for_nothing_and_changes_nothing(tmp_path: Path) -> None:
    rig = Rig(tmp_path)
    rig.director = RefDirector()
    with _client(rig) as c:
        _start(rig, c)
        assert _add_wren(c).status_code == 200
        ref = _ref(rig)
        assert ref.person is None and _slot(c)["person"]["hint"] is None and _slot(c)["person"]["faces"] == []
        record = _direct(rig, c, "Wren waves")
        slot = record.references["slots"][0]
        assert set(slot) == {"slot", "ref_id", "role", "label", "sha256", "description_sha256"}  # as before
        assert c.put(f"/api/references/{ref.ref_id}/person", json={"box": {"x": 0, "y": 0, "w": 200, "h": 300}}
                     ).status_code == 200  # fmt: skip


# --- Face only ------------------------------------------------------------------------------------------------------


def test_face_only_describes_and_holds_the_face_from_the_next_segment(tmp_path: Path) -> None:
    rig = PersonRig(tmp_path, ONE)
    with _client(rig) as c:
        _start(rig, c)
        assert _add_wren(c).status_code == 200
        ref = _ref(rig)
        on = c.put(f"/api/references/{ref.ref_id}/face-only", json={"on": True})
        assert on.status_code == 200 and on.json()["slots"][0]["person"]["face_only"] is True
        assert on.json()["slots"][0]["person"]["uses"] == "face"
        record = _direct(rig, c, "Wren looks up")
        head, person = _ref(rig).person.head, _ref(rig).person.person
        sent = _last_director_refs(rig)[0]
        # W17: the director sees the whole person (apparent age and build), its Face only request keeping clothes out;
        # identity hold holds the face crop.
        assert sent.face_only is True and (str(sent.path), sent.sha256) == (person.path, person.sha256)
        slot = record.references["slots"][0]
        assert slot["face_only"] == {"box": list(head.box), "sha256": head.sha256} and slot["used_sha256"] == head.sha256
        assert slot["described_sha256"] == person.sha256
        off = c.put(f"/api/references/{ref.ref_id}/face-only", json={"on": False})
        assert off.status_code == 200 and off.json()["slots"][0]["person"]["uses"] == "person"
        again = _direct(rig, c, "Wren smiles")
        assert again.references["change"] == refs.CHANGE_USER and "face_only" not in again.references["slots"][0]
        assert _last_director_refs(rig)[0].face_only is False
        # Turning a Face only subject into the background turns the switch off.
        assert c.put(f"/api/references/{ref.ref_id}/face-only", json={"on": True}).status_code == 200
        assert c.patch(f"/api/references/{ref.ref_id}", json={"role": "background"}).status_code == 200
        assert _ref(rig).face_only is False


def test_identity_hold_receives_the_face_crop(tmp_path: Path) -> None:
    rig = PersonRig(tmp_path, ONE, adapter=INFO)
    with _client(rig) as c:
        _start(rig, c)  # identity hold off at the start: no reference from the starting image's face (W27)
        assert c.put("/api/settings/identity-hold", json={"enabled": True}).status_code == 200
        assert _add_wren(c).status_code == 200
        ref = _ref(rig)
        dressed = _direct(rig, c, "Wren waves")
        person = rig.renderer.requests[-1]
        assert c.put(f"/api/references/{ref.ref_id}/face-only", json={"on": True}).status_code == 200
        face = _direct(rig, c, "Wren nods")
        held = rig.renderer.requests[-1]
    crop, head = ref.person.person, ref.person.head
    assert person.reference_adapter is not None and [r.path for r in person.references] == [crop.path]
    assert dressed.recipe["slots"][0]["sha256"] == crop.sha256
    # W34: the adapter reads the face crop in a face sheet (test_face_sheet.py), recorded with the crop it holds.
    assert held.reference_adapter is not None and [Path(r.path).parent.name for r in held.references] == ["sheets"]
    assert held.prompt.startswith("Image 1: Wren's face and hair. ")
    assert face.recipe["slots"][0]["sha256"] == head.sha256 and face.recipe["slots"][0]["ref_id"] == ref.ref_id
    assert face.recipe["slots"][0]["face_sheet"]["faces"] == [head.sha256]
    assert face.conditioning["references"]["sent"] == [{"slot": 1, "ref_id": ref.ref_id, "sha256": head.sha256}]


# --- per revision, the queue and a restart -------------------------------------------------------------------------


def test_each_revision_records_its_pick_and_face_only_and_a_restart_keeps_them(tmp_path: Path) -> None:
    rig = PersonRig(tmp_path, TWO)
    with _client(rig) as c:
        _start(rig, c)
        assert _add_wren(c).status_code == 200
        ref = _ref(rig)
        first = _direct(rig, c, "Wren waves")
        assert c.put(f"/api/references/{ref.ref_id}/person", json={"face": 1}).status_code == 200
        assert c.put(f"/api/references/{ref.ref_id}/face-only", json={"on": True}).status_code == 200
        second = _direct(rig, c, "Wren smiles")
        store = rig.runtime.store
        kept1, kept2 = store.reference_set(first.revision), store.reference_set(second.revision)
        live = _ref(rig)
    assert kept1[0].person.face is None and kept1[0].person.person is None and kept1[0].face_only is False
    assert kept2[0].person == live.person and kept2[0].face_only is True and kept2[0] == live
    with _client(rig) as c:  # a restart: the live set comes back with its pick, crops and switch
        assert c.get("/").status_code == 200
        back = _ref(rig)
        assert back.person == live.person and back.face_only is True and back.status == "ok"
        assert _slot(c)["person"]["uses"] == "face"
        third = _direct(rig, c, "Wren sits")
        assert third.references["slots"][0]["used_sha256"] == live.person.head.sha256
        assert third.references["change"] is None  # the same set as before the restart


def test_a_crop_that_no_longer_verifies_is_dropped_at_a_restart(tmp_path: Path) -> None:
    rig = PersonRig(tmp_path, ONE)
    with _client(rig) as c:
        _start(rig, c)
        assert _add_wren(c).status_code == 200
        head = _ref(rig).person.head
    Path(head.path).write_bytes(b"not the face crop")
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        ref = _ref(rig)
        assert ref.status == "ok" and ref.person.head is None and ref.person.person is not None


def test_a_queued_direction_keeps_the_reference_set_it_was_typed_with(tmp_path: Path) -> None:
    rig = PersonRig(tmp_path, TWO)
    with _client(rig) as c:
        _start(rig, c)
        assert _add_wren(c).status_code == 200
        ref = _ref(rig)
        assert c.put(f"/api/references/{ref.ref_id}/person", json={"face": 0}).status_code == 200
        typed_with = _ref(rig)
        rig.renderer.gates["continuation"] = gate = threading.Event()
        first = c.post("/api/scene", json={"instruction": "Wren waves"}).json()["revision"]
        rig.runtime.wait_until(lambda s: s.record(first) is not None and s.record(first).status == Phase.RENDERING,
                               TIMEOUT)  # fmt: skip
        queued = c.post("/api/scene", json={"instruction": "Wren smiles"}).json()["revision"]
        # Changed while it waits: another person and Face only.
        assert c.put(f"/api/references/{ref.ref_id}/person", json={"face": 1}).status_code == 200
        assert c.put(f"/api/references/{ref.ref_id}/face-only", json={"on": True}).status_code == 200
        after = c.post("/api/scene", json={"instruction": "Wren sits"}).json()["revision"]
        gate.set()
        waited, later = rig.wait_published(queued), rig.wait_published(after)
        assert rig.runtime.store.reference_set(queued)[0] == typed_with
    slot = waited.references["slots"][0]
    assert slot["person"]["face"] == 0 and "face_only" not in slot
    assert slot["used_sha256"] == typed_with.person.person.sha256
    late = later.references["slots"][0]
    assert late["person"]["face"] == 1 and late["face_only"]["sha256"] == rig.runtime.references()[0].person.head.sha256


# --- cast actors ----------------------------------------------------------------------------------------------------


def _actor(c: TestClient, name: str) -> str:
    actor = next(a for a in c.post("/api/cast/actors", json={"name": name}).json()["actors"] if a["name"] == name)
    from .test_cast import _png_bytes

    photo = c.post(f"/api/cast/actors/{actor['actor_id']}/photos",
                   files={"image": ("p.png", _png_bytes((1200, 900)), "image/png")})  # fmt: skip
    assert photo.status_code == 200, photo.text
    return actor["actor_id"]


def test_a_cast_actor_has_the_face_only_switch_with_the_face_the_cast_chose(tmp_path: Path) -> None:
    rig = PersonRig(tmp_path, adapter=INFO)  # the fake detector's default: one centred face per photo
    with _client(rig) as c:
        _start(rig, c)  # identity hold off at the start: no reference from the starting image's face (W27)
        assert c.put("/api/settings/identity-hold", json={"enabled": True}).status_code == 200
        actor_id = _actor(c, "Wren")
        added = c.post("/api/references/actor", json={"actor": actor_id})
        assert added.status_code == 200, added.text
        slot = added.json()["slots"][0]
        assert slot["actor_id"] == actor_id and slot["person"]["origin"] == refs.ORIGIN_CAST
        assert slot["person"]["face"] == 0 and slot["person"]["head"] is not None and slot["person"]["box"] is None
        assert slot["person"]["hint"] is None and slot["person"]["uses"] == "picture"
        ref = _ref(rig)
        refused = c.put(f"/api/references/{ref.ref_id}/person", json={"face": 0})
        assert refused.status_code == 409 and refused.json()["detail"] == refs.ACTOR_PICK
        dressed = _direct(rig, c, "Wren waves")
        assert [r.path for r in rig.renderer.requests[-1].references] == [ref.path]
        on = c.put(f"/api/references/{ref.ref_id}/face-only", json={"on": True})
        assert on.status_code == 200 and on.json()["slots"][0]["person"]["uses"] == "face"
        face = _direct(rig, c, "Wren nods")
    head = ref.person.head
    # The actor's face as the Cast chose it (its photo's face box, mapped into the crop), widened to the hair.
    crop = Image.open(ref.path)
    assert 0 < head.box[0] and head.box[0] + head.box[2] < crop.width and head.box[3] < crop.height
    sent = _last_director_refs(rig)[0]
    assert sent.face_only is True and sent.sha256 == ref.sha256  # W17: the actor's whole crop (age and build)
    assert face.recipe["slots"][0]["face_sheet"]["faces"] == [head.sha256]  # W34: in the actor's face sheet
    assert dressed.references["slots"][0]["actor_id"] == actor_id and "face_only" not in dressed.references["slots"][0]
    assert face.references["slots"][0]["face_only"]["sha256"] == head.sha256
    assert face.references["slots"][0]["actor_id"] == actor_id


@pytest.mark.parametrize("faces", [ONE, TWO])
def test_a_carried_picture_keeps_its_pick_and_switch_in_the_next_scene(tmp_path: Path, faces) -> None:
    rig = PersonRig(tmp_path, faces)
    with _client(rig) as c:
        _start(rig, c)
        assert _add_wren(c).status_code == 200
        ref = _ref(rig)
        assert c.put(f"/api/references/{ref.ref_id}/person", json={"face": len(faces) - 1}).status_code == 200
        assert c.put(f"/api/references/{ref.ref_id}/face-only", json={"on": True}).status_code == 200
        old = _ref(rig)
        rig.runtime.submit_seed(Path(rig.runtime.snapshot().preview.path), SEED, carried=(old,))
        new = _ref(rig)
    assert new.ref_id != old.ref_id and new.face_only is True
    assert new.person.face == old.person.face and new.person.person.box == old.person.person.box
    assert new.person.person.sha256 == old.person.person.sha256 and new.person.person.path != old.person.person.path
    assert new.person.head.sha256 == old.person.head.sha256
