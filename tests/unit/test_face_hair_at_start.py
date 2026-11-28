"""Face & hair set where a subject is chosen (the Owner: "I can specify Subject for reference images, but not Face &
Hair.").

A subject can start a scene, or be added to one, with its Face & hair switch (``face_only``) already on: each reference
and each cast actor a new scene starts with (``POST /api/seed``: ``face_only`` in the ``references`` part, the
``cast_face_only`` part), and the two add rows (``POST /api/references`` ``face_only``, ``POST /api/references/actor``
``face_only``). It is the same switch as on the card: the same director request, crops and records. A picture with no
face found keeps the switch on (the page says so); the field, the keys and the records stay ``face_only``. The real
runtime, coordinator, store and cast with a fake face detector (``test_reference_person.PersonRig``).
"""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

import i_am_the_director_now.domain.references as refs

from .test_api import SEED, _jpeg
from .test_reference_person import ONE, PICTURE, TWO, PersonRig, _actor, _client, _ref, _slot, _start
from .test_references_api import _direct


def _seed(c: TestClient, metas: list[dict], *, cast: list[str] | None = None, cast_face_only: list[str] | None = None,
          key: str | None = None):  # fmt: skip
    files = [("image", ("photo.jpg", _jpeg(), "image/jpeg"))]
    files += [("reference", (f"ref{i}.png", PICTURE, "image/png")) for i, _ in enumerate(metas)]
    data = {"seed_prompt": SEED}
    if metas:
        data["references"] = json.dumps(metas)
    if cast is not None:
        data["cast"] = json.dumps(cast)
    if cast_face_only is not None:
        data["cast_face_only"] = json.dumps(cast_face_only)
    return c.post("/api/seed", files=files, data=data, headers={} if key is None else {"Idempotency-Key": key})


def _opening_refs(rig: PersonRig):
    return next(kw for kind, kw in rig.director.kwargs if kind == "opening")["references"]


def test_a_draft_reference_starts_the_scene_with_face_and_hair_on(tmp_path: Path) -> None:
    rig = PersonRig(tmp_path, ONE)
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        r = _seed(c, [{"label": "Wren", "role": "subject", "face_only": True}, {"label": "Ann", "role": "subject"}])
        assert r.status_code == 202, r.text
        opening = rig.wait_published(r.json()["revision"])
        wren, ann = _ref(rig, 1), _ref(rig, 2)
        assert (wren.face_only, ann.face_only) == (True, False)
        view = _slot(c, 1)["person"]
        assert view["face_only"] is True and view["uses"] == "face" and view["hint"] is None
        assert _slot(c, 2)["person"]["face_only"] is False
        # The opening's director request: Wren marked Face only (described from the whole person, W17), Ann not.
        sent = _opening_refs(rig)
        assert [(s.label, s.face_only) for s in sent] == [("Wren", True), ("Ann", False)]
        assert sent[0].sha256 == wren.person.person.sha256
        # The opening's record: the same keys a switch turned on on the card records.
        slot = opening.references["slots"][0]
        assert slot["face_only"] == {"box": list(wren.person.head.box), "sha256": wren.person.head.sha256}
        assert "face_only" not in opening.references["slots"][1]
        # Turned off on the card afterwards like any switch.
        assert c.put(f"/api/references/{wren.ref_id}/face-only", json={"on": False}).status_code == 200
        _direct(rig, c, "Wren waves")
        assert rig.director.kwargs[-1][1]["references"][0].face_only is False


def test_a_draft_without_a_face_keeps_face_and_hair_on_and_the_page_can_say_so(tmp_path: Path) -> None:
    rig = PersonRig(tmp_path, [])  # the detector finds no face in any picture
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        r = _seed(c, [{"label": "Wren", "role": "subject", "face_only": True}])
        assert r.status_code == 202, r.text
        opening = rig.wait_published(r.json()["revision"])
        wren = _ref(rig)
        assert wren.face_only is True and wren.person is not None and wren.person.faces == ()
        view = _slot(c)["person"]
        # Never silently dropped: on, nothing to cut, the whole picture used; the page words it (personRules.ts).
        assert view == {**view, "face_only": True, "uses": "picture", "faces": [], "head": None, "detected": True,
                        "hint": refs.DRAW_HINT}  # fmt: skip
        assert _opening_refs(rig)[0].face_only is True and _opening_refs(rig)[0].sha256 == wren.sha256
        assert opening.references["slots"][0]["face_only"] == {"box": None, "sha256": None}


def test_a_draft_waiting_for_a_pick_keeps_the_switch_until_the_pick_gives_the_face(tmp_path: Path) -> None:
    rig = PersonRig(tmp_path, TWO)
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        r = _seed(c, [{"label": "Wren", "role": "subject", "face_only": True}])
        rig.wait_published(r.json()["revision"])
        assert _slot(c)["person"]["hint"] == refs.PICK_HINT and _slot(c)["person"]["face_only"] is True
        picked = c.put(f"/api/references/{_ref(rig).ref_id}/person", json={"face": 1})
        assert picked.status_code == 200 and picked.json()["slots"][0]["person"]["uses"] == "face"


def test_a_new_scene_refuses_face_and_hair_where_there_is_no_person(tmp_path: Path) -> None:
    rig = PersonRig(tmp_path, ONE)
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        hall = _seed(c, [{"label": "Hall", "role": "background", "face_only": True}])
        assert hall.status_code == 422 and refs.FACE_HAIR in hall.json()["detail"]
        assert _seed(c, [{"label": "Wren", "role": "subject", "face_only": "yes"}]).status_code == 422
        assert _seed(c, [{"label": "Wren", "role": "subject", "face": True}]).status_code == 422
        actor_id = _actor(c, "Wren")
        stray = _seed(c, [], cast=[], cast_face_only=[actor_id])
        assert stray.status_code == 422 and "cast_face_only" in stray.json()["detail"]
        assert _seed(c, [], cast=[actor_id], cast_face_only=["nobody"]).status_code == 422
        assert rig.runtime.snapshot().epoch == 0 and rig.runtime.references() == ()  # nothing started


def test_cast_actors_start_the_scene_with_face_and_hair_on_or_off(tmp_path: Path) -> None:
    rig = PersonRig(tmp_path)  # one centred face per photo
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        wren, ben = _actor(c, "Wren"), _actor(c, "Ben")
        r = _seed(c, [], cast=[wren, ben], cast_face_only=[ben])
        assert r.status_code == 202, r.text
        opening = rig.wait_published(r.json()["revision"])
        now = {x.label: x for x in rig.runtime.references()}
        assert (now["Wren"].face_only, now["Ben"].face_only) == (False, True)
        assert _slot(c, 2)["person"]["uses"] == "face" and _slot(c, 2)["actor_id"] == ben
        assert [(s.label, s.face_only) for s in _opening_refs(rig)] == [("Wren", False), ("Ben", True)]
        assert opening.references["slots"][1]["face_only"]["sha256"] == now["Ben"].person.head.sha256


def test_the_add_rows_add_a_subject_with_face_and_hair_on(tmp_path: Path) -> None:
    rig = PersonRig(tmp_path, ONE)
    with _client(rig) as c:
        _start(rig, c)
        files = {"image": ("ref.png", PICTURE, "image/png")}
        added = c.post("/api/references", files=files, data={"label": "Wren", "role": "subject", "face_only": "true"})
        assert added.status_code == 200, added.text
        assert added.json()["slots"][0]["person"]["face_only"] is True and _ref(rig).face_only is True
        assert c.post("/api/references", files=files, data={"label": "Ann"}).json()["slots"][1]["person"]["face_only"] \
            is False  # fmt: skip
        hall = c.post("/api/references", files=files, data={"label": "Hall", "role": "background", "face_only": "true"})
        assert hall.status_code == 409 and refs.FACE_HAIR in hall.json()["detail"]
        assert c.post("/api/references", files=files, data={"label": "Cy", "face_only": "maybe"}).status_code == 422
        actor_id = _actor(c, "Ben")
        actor = c.post("/api/references/actor", json={"actor": actor_id, "face_only": True})
        assert actor.status_code == 200, actor.text
        assert actor.json()["slots"][2]["person"]["uses"] == "face" and _ref(rig, 3).face_only is True
        assert c.post("/api/references/actor", json={"actor": actor_id, "face_only": "on"}).status_code == 422
        record = _direct(rig, c, "Wren and Ben wave")
        assert record.references["change"] == refs.CHANGE_USER
        assert [s.get("face_only") is not None for s in record.references["slots"]] == [True, False, True]


def test_the_same_request_with_another_switch_is_another_request(tmp_path: Path) -> None:
    rig = PersonRig(tmp_path, ONE)
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        first = _seed(c, [{"label": "Wren", "role": "subject"}], key="k-1")
        assert first.status_code == 202
        rig.wait_published(first.json()["revision"])
        again = _seed(c, [{"label": "Wren", "role": "subject", "face_only": True}], key="k-1")
        assert again.status_code != 202 and again.headers.get("Idempotent-Replayed") is None
