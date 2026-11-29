"""W27: the starting image's faces become the scene's references when identity hold is on (the Owner's decision of
2026-11-28: "When using an image to generate, should we preserve the faces from the same image to keep the face
stable?" - yes).

The app runs the real runtime, coordinator, store and cast with a fake face detector (its faces are given per test and
found in every picture; the starting image is a gradient, so every crop has pixels of its own); the director records
the references it is given and the renderer the requests. Identity hold runs through the reference adapter (MSR) or the
reference sheet (Ingredients), each through its existing path.
"""

from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import i_am_the_director_now.domain.references as refs
from i_am_the_director_now.cast import faces as cast_faces
from i_am_the_director_now.cast import geometry as geo
from i_am_the_director_now.cast.library import CastLibrary
from i_am_the_director_now.domain.runtime import SceneRuntime
from i_am_the_director_now.domain.types import EpochStatus, Phase
from i_am_the_director_now.inference.client import WorkerJobError
from i_am_the_director_now.inference.protocol import ErrorMessage
from i_am_the_director_now.persistence.store import MediaRoots, SqliteSceneStore
from i_am_the_director_now.steering.prompts import PromptCatalog

from . import start_faces_scenario as scenario
from .test_api import BASE, GPU, REPO, SEED, TIMEOUT, FakeRenderer, _seed
from .test_identity_hold import INFO
from .test_ingredients import HOLD_SHEET, SHEET
from .test_reference_person import PICTURE, PersonRig
from .test_references_api import _delete, _direct, _seed_refs

FACES = scenario.FACES  # largest first: the right face (index 0), then the left one (index 1)
LEFT, RIGHT = FACES[1], FACES[0]


class FailingRenderer(FakeRenderer):
    """The API rig's renderer; a render whose prompt holds one of ``fail_prompts`` fails (after its gate)."""

    def __init__(self) -> None:
        super().__init__()
        self.fail_prompts: set[str] = set()

    def render(self, request, *, timeout_s: float, on_progress=None):  # noqa: ANN001, ANN201
        if not any(p in request.prompt for p in self.fail_prompts):
            return super().render(request, timeout_s=timeout_s, on_progress=on_progress)
        self.requests.append(request)
        gate = self.gates.get(request.mode)
        if gate is not None:
            assert gate.wait(TIMEOUT)
        raise WorkerJobError(ErrorMessage(request.job_id, "INTERNAL", "scripted render failure", False))


class StartRig(PersonRig):
    """The cast rig whose detector finds ``faces`` in every picture, with identity hold through MSR or Ingredients."""

    def __init__(self, root: Path, faces=FACES, mechanism: str = refs.MECHANISM_MSR) -> None:
        super().__init__(root, faces, adapter=INFO if mechanism == refs.MECHANISM_MSR else None)
        self.mechanism = mechanism
        self.renderer = FailingRenderer()

    def factory(self, settings):  # noqa: ANN001, ANN201
        if self.mechanism == refs.MECHANISM_MSR:
            return super().factory(settings)
        store = SqliteSceneStore.open(settings.state_db_file, MediaRoots.of(self.media, settings.cast_dir))
        cast = CastLibrary(settings.cast_dir, store, detector=self.detector, captioner=self.captioner)
        prompts = PromptCatalog.open(settings.config_dir, REPO / "config" / "director.system.default.md")
        self.runtime = SceneRuntime(director=self.director, renderer=self.renderer, media=self.media, gpu_bundle_id=GPU,
                                    store=store, prompts=prompts, cast=cast, reference_sheet=SHEET,
                                    hold_bundles={False: GPU, refs.MECHANISM_INGREDIENTS: HOLD_SHEET})  # fmt: skip
        return self.runtime


def _client(rig) -> TestClient:  # noqa: ANN001
    return TestClient(rig.app(web_dist=rig.settings.repo_root / "no-dist"), base_url=BASE)


def _hold_on(c: TestClient) -> None:
    assert c.get("/").status_code == 200
    assert c.put("/api/settings/identity-hold", json={"enabled": True}).status_code == 200


def _open(rig, c: TestClient, **kw):  # noqa: ANN001, ANN003, ANN202
    response = _seed(c, image=PICTURE, prompt=kw.pop("prompt", SEED), **kw)
    assert response.status_code == 202, response.text
    return rig.wait_published(response.json()["revision"])


def _slots(c: TestClient) -> list[dict]:
    return c.get("/api/references").json()["slots"]


def _sha(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _start_face(r) -> dict:  # noqa: ANN001
    return {"face_box": list(r.person.faces[r.person.face]), "crop_box": list(r.person.head.box), "origin": "proposed"}


# --- which faces --------------------------------------------------------------------------------------------------


def test_the_most_confident_faces_at_or_above_the_detectors_threshold_are_taken_left_to_right() -> None:
    face = geo.Face
    found = [face(500, 0, 100, 100, 0.70), face(0, 0, 90, 90, 0.99), face(300, 0, 80, 80, 0.59),
             face(200, 0, 50, 50, 0.90), face(100, 0, 40, 40, 0.90), face(400, 0, 30, 30, 0.65)]  # fmt: skip
    floor = cast_faces.SCORE_FLOOR
    # Five at or above the threshold; the subject limit (4) leaves out the least confident (0.65); 0.59 is never used.
    assert refs.MAX_SUBJECTS == 4 and refs.starting_faces(found, floor) == [1, 4, 3, 0]
    assert refs.starting_faces(found, floor, limit=2) == [1, 3]  # an equal score: the larger face first
    assert refs.starting_faces([face(0, 0, 10, 10, 0.5)], floor) == [] and refs.starting_faces([], floor) == []


# --- with identity hold on ----------------------------------------------------------------------------------------


def test_each_face_of_the_starting_image_becomes_a_face_only_reference_held_through_msr(tmp_path: Path) -> None:
    rig = StartRig(tmp_path)
    with _client(rig) as c:
        _hold_on(c)
        opening = _open(rig, c)
        view = c.get("/api/references").json()
        slots, preview, made = view["slots"], rig.runtime.snapshot().preview, rig.runtime.references()
        picture = c.get(slots[0]["url"])
        following = _direct(rig, c, "Person 1 waves to Person 2")
        assets = {row["id"] for row in rig.runtime.store.assets()}
    # One subject per face, left to right, named like any blank label, Face only on, said to come from the image.
    assert [s["label"] for s in slots] == ["Person 1", "Person 2"] and view["implicit"] is False
    assert [s["person"]["face"] for s in slots] == [1, 0] and [s["person"]["faces"][1]["x"] for s in slots] == [60, 60]
    assert all(s["role"] == "subject" and s["from_start"] and s["from_start_note"] == "From the starting image"
               and s["person"]["face_only"] and s["person"]["uses"] == "face" and s["person"]["origin"] == "proposed"
               for s in slots)  # fmt: skip
    # The picture is the starting image itself (no file of its own), served as it; the crops are cut from it.
    assert all((r.path, r.sha256, r.from_start) == (preview.path, preview.sha256, True) for r in made)
    assert picture.status_code == 200 and picture.content == Path(preview.path).read_bytes()
    assert not any((rig.media.uploads_root / f"{r.ref_id}.png").exists() or f"upload:{r.ref_id}" in assets for r in made)
    assert all(f"upload:{c.ref_id}" in assets for r in made for c in r.person.crops())
    assert made[0].person.head.box[0] < LEFT.x < made[1].person.head.box[0] < RIGHT.x
    # The opening is already held on the two face crops, and its recipe says they are the starting image's faces.
    request = rig.renderer.requests[0]
    assert request.mode == "seeded_opening" and request.reference_adapter is not None
    # W34: each face reaches the adapter in a face sheet of its own (one slot per person), its role in the prompt.
    assert [Path(r.path).parent.name for r in request.references] == ["sheets", "sheets"]
    assert request.prompt.startswith("Image 1: Person 1's face and hair. Image 2: Person 2's face and hair. ")
    expected = [{"slot": n, "source": refs.SOURCE_START_FACE, "role": "subject", "ref_id": r.ref_id,
                 "sha256": r.person.head.sha256, "start_face": _start_face(r)} for n, r in enumerate(made, 1)]  # fmt: skip
    sheets_of = [{k: s.pop(k) for k in ("face_only", "used_sha256", "face_sheet")} for s in opening.recipe["slots"]]
    assert opening.recipe["reference_mode"] == "msr" and opening.recipe["slots"] == expected
    assert [s["face_sheet"]["faces"] for s in sheets_of] == [[r.person.head.sha256] for r in made]
    assert [s["used_sha256"] for s in sheets_of] == [_sha(r.path) for r in request.references]
    for s in following.recipe["slots"]:
        s.pop("face_only"), s.pop("used_sha256"), s.pop("face_sheet")
    assert following.recipe["slots"] == expected and following.references["change"] is None
    # Each revision records the slots as references of the set, with the face crop held.
    for record in (opening, following):
        assert record.references["source"] == refs.SOURCE_USER
        assert [s["from_start"] for s in record.references["slots"]] == [True, True]
        assert [s["face_only"]["sha256"] for s in record.references["slots"]] == [r.person.head.sha256 for r in made]
    # The director describes each person (W17: its person crop) with Face only's request.
    opening_refs = rig.director.kwargs[0][1]["references"]
    assert [(r.label, r.face_only, r.sha256) for r in opening_refs] == [(r.label, True, r.person.person.sha256)
                                                                         for r in made]  # fmt: skip


def test_the_reference_sheet_holds_the_same_faces(tmp_path: Path) -> None:
    rig = StartRig(tmp_path, mechanism=refs.MECHANISM_INGREDIENTS)
    with _client(rig) as c:
        _hold_on(c)
        opening = _open(rig, c)
        made = rig.runtime.references()
    request = rig.renderer.requests[0]
    assert request.reference_sheet is not None and request.model_bundle_id == HOLD_SHEET
    assert opening.recipe["reference_mode"] == refs.MECHANISM_INGREDIENTS
    assert [p["slot"] for p in opening.recipe["sheet"]["panels"]] == [1, 1, 2, 2]
    assert [(s["source"], s["sha256"], s["start_face"]) for s in opening.recipe["slots"]] == [
        (refs.SOURCE_START_FACE, r.person.head.sha256, _start_face(r)) for r in made]
    assert "Panel 1: Person 1" in request.prompt and "Panel 3: Person 2" in request.prompt


def test_at_most_four_faces_and_none_below_the_detectors_threshold(tmp_path: Path) -> None:
    found = [geo.Face(10.0 + 90 * i, 40.0, 60.0, 75.0, score) for i, score in enumerate((0.7, 0.9, 0.95, 0.61, 0.8, 0.59))]
    rig = StartRig(tmp_path, found)
    with _client(rig) as c:
        _hold_on(c)
        _open(rig, c)
        slots = _slots(c)
    assert [s["person"]["face"] for s in slots] == [0, 1, 2, 4]  # 0.61 and 0.59 are left out; left to right
    assert [s["label"] for s in slots] == ["Person 1", "Person 2", "Person 3", "Person 4"]


# --- the fallbacks: exactly as before --------------------------------------------------------------------------------


@pytest.mark.parametrize("case", ["no face", "below the threshold", "no face detector"])
def test_without_a_usable_face_the_whole_starting_image_is_reference_1(tmp_path: Path, case: str) -> None:
    rig = StartRig(tmp_path, [] if case == "no face" else [geo.Face(60.0, 60.0, 60.0, 75.0, 0.59)])
    if case == "no face detector":
        rig.detector = None
    with _client(rig) as c:
        _hold_on(c)
        response = _seed(c, image=PICTURE, prompt=SEED)
        opening = rig.wait_published(response.json()["revision"])
        view = c.get("/api/references").json()
    assert response.status_code == 202 and "models_needed" not in response.json()  # never asks for the detector
    assert view["slots"] == [] and view["implicit"] is True
    assert opening.references["source"] == refs.SOURCE_IMPLICIT and len(opening.references["slots"]) == 1
    assert [(s["source"], s["role"]) for s in opening.recipe["slots"]] == [(refs.SOURCE_IMPLICIT, "subject")]
    assert "start_face" not in opening.recipe["slots"][0]
    assert rig.renderer.requests[0].prompt.startswith("Image 1: ")  # the starting image as reference 1, as before


def test_the_users_own_references_or_identity_hold_off_take_nothing_from_the_starting_image(tmp_path: Path) -> None:
    rig = StartRig(tmp_path / "own")
    with _client(rig) as c:
        _hold_on(c)
        response = _seed_refs(c, [("Anna", "subject")])
        assert response.status_code == 202, response.text
        rig.wait_published(response.json()["revision"])
        assert [(s["label"], s.get("from_start")) for s in _slots(c)] == [("Anna", None)]
    rig = StartRig(tmp_path / "off")
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        opening = _open(rig, c)
        assert _slots(c) == [] and opening.recipe["reference_mode"] == "none"
        assert opening.references["source"] == refs.SOURCE_IMPLICIT


def test_identity_hold_off_is_byte_for_byte_as_without_the_starting_faces(tmp_path: Path, monkeypatch) -> None:
    """The script of ``start_faces_scenario.py`` (a cast finding two faces, the adapter loaded), run in this test with
    the starting-faces step as shipped and with it made a no-op: with identity hold off, every worker request, director
    call's references and revision's reference record is byte for byte the same. With identity hold on the step does
    make the references (so the comparison cannot pass for want of them), and the no-op does take them out."""
    shipped_on = scenario.run(tmp_path / "on", hold=True)
    shipped_off = scenario.run(tmp_path / "off", hold=False)
    monkeypatch.setattr(SceneRuntime, "_starting_faces", lambda self, *args, **kwargs: [])  # the step taken out
    without_off = scenario.run(tmp_path / "off-without", hold=False)
    without_on = scenario.run(tmp_path / "on-without", hold=True)
    assert len(shipped_off) == 10 and shipped_off == without_off
    records = [json.loads(line) for line in shipped_on if line.startswith('{"adapter"')]
    assert [[s.get("from_start") for s in r["slots"]] for r in records] == [[True, True]] * 4
    assert not any('"from_start"' in line for line in without_on) and shipped_on != without_on


# --- the user's references from then on ------------------------------------------------------------------------------


def test_once_made_they_change_like_any_reference_and_an_emptied_set_stays_empty(tmp_path: Path) -> None:
    rig = StartRig(tmp_path)
    with _client(rig) as c:
        _hold_on(c)
        _open(rig, c)
        first, second = rig.runtime.references()
        # Person 2's box moved (drawn where no face was found): from the next segment, as the user's box.
        drawn = c.put(f"/api/references/{second.ref_id}/person", json={"box": {"x": 600, "y": 200, "w": 100, "h": 200}})
        assert drawn.status_code == 200, drawn.text
        drawn_crop = rig.runtime.references()[1].person.person
        moved = _direct(rig, c, "Person 2 sits down")
        # Person 1 removed: Person 2 holds on alone.
        assert _delete(c, first.ref_id).status_code == 200
        alone = _direct(rig, c, "Person 2 stands up")
        # Both removed: the whole starting image again, and it stays so.
        assert _delete(c, second.ref_id).status_code == 200
        emptied = _direct(rig, c, "the room is quiet")
        still = _direct(rig, c, "a door opens")
        slots = _slots(c)
    assert moved.references["change"] == refs.CHANGE_USER
    assert moved.recipe["slots"][1]["ref_id"] == second.ref_id
    assert moved.recipe["slots"][1]["start_face"] == {"face_box": None, "crop_box": list(drawn_crop.box),
                                                       "origin": "user"}  # the Cast's rules for a drawn box
    assert moved.recipe["slots"][0]["start_face"]["origin"] == "proposed"
    assert alone.references["change"] == refs.CHANGE_USER and [s["ref_id"] for s in alone.recipe["slots"]] == [second.ref_id]
    assert alone.recipe["slots"][0]["source"] == refs.SOURCE_START_FACE
    assert emptied.references["change"] == refs.CHANGE_USER and emptied.references["source"] == refs.SOURCE_IMPLICIT
    for record in (emptied, still):
        assert [s["source"] for s in record.recipe["slots"]] == [refs.SOURCE_IMPLICIT]
    assert still.references["change"] is None and slots == []


def test_a_restart_keeps_them_as_they_were(tmp_path: Path) -> None:
    rig = StartRig(tmp_path)
    with _client(rig) as c:
        _hold_on(c)
        _open(rig, c)
        before = rig.runtime.references()
    with _client(rig) as c:  # a restart: the live set comes back from the store
        assert c.get("/").status_code == 200
        after = rig.runtime.references()
        slots = _slots(c)
        picture = c.get(slots[0]["url"])
        following = _direct(rig, c, "Person 1 nods")
    assert after == before and all(s["from_start"] and s["status"] == "ok" for s in slots)
    assert picture.status_code == 200 and following.references["change"] is None
    assert [s["source"] for s in following.recipe["slots"]] == [refs.SOURCE_START_FACE] * 2


def test_starting_a_failed_scene_again_keeps_its_faces_and_never_brings_back_removed_ones(tmp_path: Path) -> None:
    rig = StartRig(tmp_path)
    rig.renderer.fail_prompts.add("the vase")
    with _client(rig) as c:
        _hold_on(c)
        failed = _seed(c, image=PICTURE, prompt="she drops the vase", direct=True).json()["revision"]
        rig.runtime.wait_until(lambda s: s.epoch_status is EpochStatus.FAILED, TIMEOUT)
        old = rig.runtime.references()
        rig.renderer.fail_prompts.clear()
        again = rig.wait_published(c.post("/api/scene/start-again", json={}).json()["revision"])
        new = rig.runtime.references()
        preview = rig.runtime.snapshot().preview
        # The faces removed while the opening rendered, and it failed: starting again brings none back.
        rig.renderer.fail_prompts.add("the cup")
        rig.renderer.gates["seeded_opening"] = gate = threading.Event()
        second = _seed(c, image=PICTURE, prompt="she drops the cup", direct=True).json()["revision"]
        rig.runtime.wait_until(lambda s: s.record(second) is not None and s.record(second).status == Phase.RENDERING,
                               TIMEOUT)  # fmt: skip
        for r in rig.runtime.references():
            assert _delete(c, r.ref_id).status_code == 200
        gate.set()
        rig.runtime.wait_until(lambda s: s.epoch_status is EpochStatus.FAILED, TIMEOUT)
        rig.renderer.fail_prompts.clear()
        rig.renderer.gates.clear()
        third = rig.wait_published(c.post("/api/scene/start-again", json={}).json()["revision"])
        left = _slots(c)
        assert rig.runtime.store.load_record(failed).status == Phase.FAILED
    # The same faces of the new scene's own starting image (the same pixels): same boxes, same crops, same names.
    assert [(r.label, r.face_only, r.from_start, r.person.face) for r in new] == [
        (r.label, r.face_only, r.from_start, r.person.face) for r in old]
    assert all((r.path, r.sha256) == (preview.path, preview.sha256) for r in new) and preview.path != old[0].path
    assert [r.person.head.sha256 for r in new] == [r.person.head.sha256 for r in old]
    assert [s["source"] for s in again.recipe["slots"]] == [refs.SOURCE_START_FACE] * 2
    assert left == [] and third.references["source"] == refs.SOURCE_IMPLICIT
