"""Scene reference images over the loopback API (post-S13 I4): the fake-renderer contracts.

The app runs the real runtime, coordinator, store, reclaimer and reference normalization; the director
and renderer are the fakes of test_api.py. Covers adding references with the starting image and later,
label/replace/remove/reorder, the limits and upload guard, the per-revision record, the worker request's
``references`` key (present only with references), restart re-verification, reclaim with holds and
leases, and an old database's migration.
"""

import dataclasses
import hashlib
import io
import json
import logging
import sqlite3
import struct
import threading
import zlib
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from i_am_the_director_now.application.runtime import StoreDescriptionCache
from i_am_the_director_now.inference.protocol import ReferenceInput, encode
from i_am_the_director_now.persistence.migrations import SCHEMA_VERSION
from i_am_the_director_now.persistence.store import MediaRoots, SqliteSceneStore
from i_am_the_director_now.server import forms
from i_am_the_director_now.steering.director import references_sha256

from .schema_undo import UNDO_V26, UNDO_V25, UNDO_V24, UNDO_V23, UNDO_V22, UNDO_V21, UNDO_V20, UNDO_V19, UNDO_V18, UNDO_V10, UNDO_V11, UNDO_V12, UNDO_V13, UNDO_V14, UNDO_V15, UNDO_V16, UNDO_V17
from .test_api import ACTION_BYTES, BASE, GPU, SEED, TIMEOUT, FakeDirector, Rig, _jpeg, _seed

LABELS = ("Anna", "Kitchen", "Ben", "Carla", "Dora", "Emil")


class RefDirector(FakeDirector):
    """The fake director, also taking the reference keywords (as the real one does) and recording them."""

    def __init__(self) -> None:
        super().__init__()
        self.kwargs: list[tuple[str, dict]] = []

    def _with_references(self, result, kw):
        references = kw.get("references") or ()
        if not references:
            return result
        appearance = "; ".join(f"{r.label}: a person" for r in references) + "."
        return dataclasses.replace(
            result, prompt=f"{appearance} {result.prompt}", appearance=appearance, appearance_origin="observed",
            appearance_references=references_sha256(references),
            reference_descriptions={r.sha256: hashlib.sha256(f"about {r.sha256}".encode()).hexdigest()
                                    for r in references},
        )  # fmt: skip

    def resolve_opening(self, image, seed_prompt, prompt_sha, **kw):
        self.kwargs.append(("opening", kw))
        return self._with_references(super().resolve_opening(image, seed_prompt, prompt_sha), kw)

    def resolve_direction(self, anchor, instruction, context, prompt_sha, **kw):
        self.kwargs.append(("continuation", kw))
        return self._with_references(super().resolve_direction(anchor, instruction, context, prompt_sha), kw)


def _rig(tmp_path: Path) -> Rig:
    rig = Rig(tmp_path)
    rig.director = RefDirector()
    return rig


@pytest.fixture
def rig(tmp_path):
    return _rig(tmp_path)


@pytest.fixture
def client(rig):
    with TestClient(rig.app(web_dist=rig.settings.repo_root / "no-dist"), base_url=BASE) as c:
        assert c.get("/").status_code == 200
        yield c
    assert rig.runtime is not None and rig.runtime.closed and rig.runtime.faults == []


def _image(color=(180, 120, 60), size=(640, 480)) -> bytes:
    return _jpeg(*size, color=color, exif=True)


def _seed_refs(client, refs: list[tuple[str, str]], prompt: str | None = SEED, colors=None):
    """A starting image with reference images: ``refs`` = [(label, role)]."""
    files = [("image", ("photo.jpg", _jpeg(), "image/jpeg"))]
    for i, _ in enumerate(refs):
        color = (colors or {}).get(i, (30 + 40 * i, 200 - 30 * i, 90))
        files.append(("reference", (f"ref{i}.jpg", _image(color), "image/jpeg")))
    data = {"references": json.dumps([{"label": label, "role": role} for label, role in refs])}
    if prompt is not None:
        data["seed_prompt"] = prompt
    return client.post("/api/seed", files=files, data=data)


def _add(client, label: str, role: str = "subject", color=(10, 200, 30), image: bytes | None = None):
    files = {"image": ("ref.jpg", image if image is not None else _image(color), "image/jpeg")}
    return client.post("/api/references", files=files, data={"label": label, "role": role})


def _direct(rig: Rig, client, text: str):
    revision = client.post("/api/scene", json={"instruction": text}).json()["revision"]
    return rig.wait_published(revision)


def _delete(client, ref_id: str):
    # A state-changing request declares its (empty) body, as the page's fetch does.
    return client.request("DELETE", f"/api/references/{ref_id}", content=b"{}",
                          headers={"Content-Type": "application/json"})  # fmt: skip


def _slots(client) -> list[tuple[int, str, str]]:
    return [(s["slot"], s["role"], s["label"]) for s in client.get("/api/references").json()["slots"]]


# --- with the starting image --------------------------------------------------------------------


def test_references_with_the_starting_image_are_stored_described_recorded_and_sent(client, rig, caplog) -> None:
    caplog.set_level(logging.DEBUG)
    response = _seed_refs(client, [("Anna", "subject"), ("Kitchen", "background")])
    assert response.status_code == 202, response.text
    opening = rig.wait_published(response.json()["revision"])

    view = client.get("/api/state").json()["references"]
    assert [(s["slot"], s["role"], s["label"], s["status"]) for s in view["slots"]] == [
        (1, "subject", "Anna", "ok"), (2, "background", "Kitchen", "ok")]  # fmt: skip
    assert view["implicit"] is False and view["attached"] is False and view["editable"] is True
    # Post-S13 I5: the status line is identity hold's; this rig loads no reference adapter.
    assert view["status"].startswith("Identity hold is unavailable: No reference adapter is installed:")
    assert view["identity_hold"]["available"] is False and view["identity_hold"]["active"] is False
    for slot in view["slots"]:  # stored as managed uploads without metadata, never cropped
        still = client.get(slot["url"])
        assert still.status_code == 200 and hashlib.sha256(still.content).hexdigest() == slot["sha256"]
        image = Image.open(io.BytesIO(still.content))
        assert image.size == (640, 480) == (slot["width"], slot["height"]) and not image.getexif()

    # The director described them (the runtime's persistent description cache) for the opening.
    kind, kw = rig.director.kwargs[0]
    assert kind == "opening" and [(r.slot, r.role, r.label) for r in kw["references"]] == [
        (1, "subject", "Anna"), (2, "background", "Kitchen")]  # fmt: skip
    assert isinstance(kw["descriptions"], StoreDescriptionCache)

    # The worker request carries them in its optional key (not attached to the render).
    request = rig.renderer.requests[0]
    paths = [Path(rig.media.uploads_root / f"{s['ref_id']}.png").resolve() for s in view["slots"]]
    assert request.references == (ReferenceInput(str(paths[0]), "subject", "Anna", 1),
                                  ReferenceInput(str(paths[1]), "background", "Kitchen", 2))  # fmt: skip
    assert json.loads(encode(request))["references"][0] == {"path": str(paths[0]), "role": "subject",
                                                            "label": "Anna", "slot": 1}  # fmt: skip

    # The revision records its effective set: slots, roles, labels, hashes and description fingerprints.
    recorded = opening.references
    assert recorded["source"] == "user" and recorded["change"] is None and recorded["attached"] is False
    assert [(s["slot"], s["role"], s["label"], s["sha256"]) for s in recorded["slots"]] == [
        (s["slot"], s["role"], s["label"], s["sha256"]) for s in view["slots"]]  # fmt: skip
    assert all(len(s["description_sha256"]) == 64 for s in recorded["slots"])
    assert opening.conditioning["references"]["sent"] == [
        {"slot": s["slot"], "ref_id": s["ref_id"], "sha256": s["sha256"]} for s in view["slots"]]  # fmt: skip
    stored = rig.runtime.store.load_record(opening.revision)
    assert stored.references == recorded  # survives in SQLite (references_json)

    # An unchanged set: the next revision records it again, without a change.
    nxt = _direct(rig, client, "set the table")
    assert nxt.references["set_sha256"] == recorded["set_sha256"] and nxt.references["change"] is None
    assert rig.renderer.requests[-1].references == request.references
    revisions = client.get("/api/state").json()["revisions"]
    assert revisions[-1]["references"]["slots"][0]["label"] == "Anna"

    # Logs carry ids and hashes only: no label ever reaches a log line.
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "Anna" not in text and "Kitchen" not in text


def test_an_image_only_start_and_a_direct_start_keep_their_references(client, rig) -> None:
    literal = _seed_refs(client, [("Anna", "subject")], prompt=None)
    record = rig.wait_published(literal.json()["revision"])
    assert record.references["source"] == "user" and rig.renderer.requests == []  # nothing renders for A0
    files = [("image", ("photo.jpg", _jpeg(), "image/jpeg")), ("reference", ("r.jpg", _image(), "image/jpeg"))]
    data = {"seed_prompt": SEED, "direct": "true", "references": json.dumps([{"label": "Ben"}])}
    direct = client.post("/api/seed", files=files, data=data)
    assert direct.status_code == 202, direct.text
    record = rig.wait_published(direct.json()["revision"])
    # Director off: the prompt is exactly as typed and no description is requested; the set is recorded.
    assert record.resolved_prompt == SEED and record.references["slots"][0]["label"] == "Ben"
    assert record.references["slots"][0]["description_sha256"] is None
    assert [k for k, _ in rig.director.kwargs] == []
    assert rig.renderer.requests[-1].references[0].label == "Ben" and rig.renderer.requests[-1].prompt == SEED


# --- later changes --------------------------------------------------------------------------------


def test_add_label_replace_remove_and_reorder_apply_from_the_next_revision(client, rig) -> None:
    opening = rig.wait_published(_seed(client, prompt=SEED).json()["revision"])
    assert opening.references["source"] == "implicit"  # no references: the starting image is reference 1
    implicit = client.get("/api/references").json()
    assert implicit["slots"] == [] and implicit["implicit"] is True and implicit["implicit_label"] == "Starting image"
    assert rig.renderer.requests[0].references is None and "references" not in json.loads(encode(rig.renderer.requests[0]))

    added = _add(client, "Anna")
    assert added.status_code == 200, added.text
    anna = added.json()["slots"][0]
    assert _slots(client) == [(1, "subject", "Anna")]
    assert client.patch(f"/api/references/{anna['ref_id']}", json={"label": "Ann"}).status_code == 200
    ben = _add(client, "Ben", color=(200, 10, 10)).json()["slots"][1]
    kitchen = _add(client, "Kitchen", "background", color=(5, 5, 200)).json()["slots"][2]
    assert _slots(client) == [(1, "subject", "Ann"), (2, "subject", "Ben"), (3, "background", "Kitchen")]

    replaced = client.put(f"/api/references/{anna['ref_id']}/image",
                          files={"image": ("new.jpg", _image((90, 90, 250)), "image/jpeg")})  # fmt: skip
    assert replaced.status_code == 200, replaced.text
    new_anna = replaced.json()["slots"][0]
    assert new_anna["label"] == "Ann" and new_anna["ref_id"] != anna["ref_id"] and new_anna["sha256"] != anna["sha256"]
    order = [kitchen["ref_id"], ben["ref_id"], new_anna["ref_id"]]
    assert client.put("/api/references/order", json={"order": order}).status_code == 200
    assert _slots(client) == [(1, "background", "Kitchen"), (2, "subject", "Ben"), (3, "subject", "Ann")]
    assert _delete(client, ben['ref_id']).status_code == 200
    assert client.patch(f"/api/references/{kitchen['ref_id']}", json={"role": "subject"}).status_code == 200
    assert _slots(client) == [(1, "subject", "Kitchen"), (2, "subject", "Ann")]

    # The change applies from the next revision, which records it as a user-supplied change.
    record = _direct(rig, client, "they look at each other")
    assert record.references["change"] == "user_supplied" and record.references["source"] == "user"
    assert [(s["slot"], s["label"]) for s in record.references["slots"]] == [(1, "Kitchen"), (2, "Ann")]
    assert [(r.slot, r.label) for r in rig.renderer.requests[-1].references] == [(1, "Kitchen"), (2, "Ann")]
    assert [r.label for r in rig.director.kwargs[-1][1]["references"]] == ["Kitchen", "Ann"]

    # A revision already on its way keeps the set it was submitted with.
    rig.renderer.gates["continuation"] = gate = threading.Event()
    try:
        first = client.post("/api/scene", json={"instruction": "she smiles"}).json()["revision"]
        rig.runtime.wait_until(lambda s: s.active is not None and s.active.revision == first, TIMEOUT)
        assert _delete(client, kitchen['ref_id']).status_code == 200
        second = client.post("/api/scene", json={"instruction": "he nods"}).json()["revision"]
    finally:
        gate.set()
    first_record, second_record = rig.wait_published(first), rig.wait_published(second)
    assert first_record.references["change"] is None and len(first_record.references["slots"]) == 2
    assert second_record.references["change"] == "user_supplied"
    assert [s["label"] for s in second_record.references["slots"]] == ["Ann"]

    # Removing every reference returns to the default: the starting image is reference 1 again.
    assert _delete(client, new_anna['ref_id']).status_code == 200
    last = _direct(rig, client, "the end")
    assert last.references["source"] == "implicit" and last.references["change"] == "user_supplied"
    assert rig.renderer.requests[-1].references is None
    # W22: the director gets no Cast any more; the scene keeps its description (nothing is described again).
    assert "references" not in rig.director.kwargs[-1][1] and "starting_image" not in rig.director.kwargs[-1][1]


def test_the_limits_and_the_upload_guard(client, rig, monkeypatch) -> None:
    assert _add(client, "Anna").status_code == 409  # no scene yet
    rig.wait_published(_seed(client).json()["revision"])
    for label in LABELS[2:6]:
        assert _add(client, label).status_code == 200
    fifth = _add(client, "Extra")
    assert fifth.status_code == 409 and "4 subject" in fifth.json()["detail"]
    assert _add(client, "Kitchen", "background").status_code == 200
    sixth = _add(client, "Garden", "background")
    assert sixth.status_code == 409 and "at most 5" in sixth.json()["detail"]
    view = client.get("/api/references").json()
    assert len(view["slots"]) == 5 and view["limits"]["references"] == 5
    kitchen = view["slots"][-1]["ref_id"]
    assert _delete(client, kitchen).status_code == 200
    # Post-S13 U3: the same name (case-insensitive) is one more photo of that person: five images, four people.
    assert _add(client, "ben", "subject").status_code == 200
    assert [label for _, _, label in _slots(client)] == ["Ben", "Carla", "Dora", "Emil", "Ben"]
    full = _add(client, "", "subject")  # the image cap counts images
    assert full.status_code == 409 and "at most 5" in full.json()["detail"]
    assert _add(client, "x" * 41).status_code == 409
    assert _add(client, "Room", "prop").status_code == 409

    # The upload guard of the starting image: bytes in the stream, pixels from the header, decodability.
    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    bomb = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 20000, 20000, 8, 2, 0, 0, 0))
    bomb += chunk(b"IDAT", zlib.compress(b"\0" * 64)) + chunk(b"IEND", b"")
    assert _delete(client, view['slots'][0]['ref_id']).status_code == 200
    pixels = _add(client, "Bomb", image=bomb)
    assert pixels.status_code == 422 and "pixels" in pixels.json()["detail"]
    assert _add(client, "Junk", image=b"not an image").status_code == 422
    monkeypatch.setattr(forms, "MAX_UPLOAD_BYTES", 1000)
    assert _add(client, "Big").status_code == 413
    monkeypatch.setattr(forms, "REFERENCE_BODY_LIMIT", 500)  # the declared-length cap, before any read
    assert _add(client, "Big").status_code == 413
    monkeypatch.undo()

    unknown = "upload_ffffffffffffffff"
    assert client.patch(f"/api/references/{unknown}", json={"label": "X"}).status_code == 404
    assert _delete(client, unknown).status_code == 404
    assert client.put(f"/api/references/{unknown}/image", files={"image": ("a.jpg", _image(), "image/jpeg")}).status_code == 404
    assert client.put("/api/references/order", json={"order": [unknown]}).status_code == 409
    assert client.patch(f"/api/references/{unknown}", json={}).status_code == 422
    assert client.post("/api/references", files={"image": ("a.jpg", _image(), "image/jpeg")},
                       data={"label": "A", "other": "x"}).status_code == 400  # fmt: skip

    # With the starting image: at most five, usable labels, the guard applies to every image.
    six = [(label, "subject") for label in LABELS]
    assert _seed_refs(client, six).status_code == 400
    assert _seed_refs(client, [("<b>", "subject")]).status_code == 422  # a blank label is fine since U3
    bad_meta = client.post("/api/seed", files=[("image", ("p.jpg", _jpeg(), "image/jpeg")),
                                               ("reference", ("r.jpg", _image(), "image/jpeg"))])  # fmt: skip
    assert bad_meta.status_code == 422
    files = [("image", ("p.jpg", _jpeg(), "image/jpeg")), ("reference", ("r.jpg", b"junk", "image/jpeg"))]
    junk = client.post("/api/seed", files=files, data={"references": json.dumps([{"label": "Anna"}])})
    assert junk.status_code == 422 and "unusable image" in junk.json()["detail"]
    # Nothing of the refused requests was kept: every upload left is one the scene accepted (its starting
    # image and the six references added above, two of them removed since).
    rows = {a["id"].partition(":")[2] for a in rig.runtime.store.assets() if a["kind"] == "upload"}
    kept = {p.stem for p in rig.media.uploads_root.iterdir()}
    assert kept == rows and len(kept) == 7


def test_blank_and_shared_names_are_accepted_over_the_api(client, rig) -> None:
    """Post-S13 U3: a blank name is filled ("Person <n>", "Background"); the same name is the same person."""
    started = _seed_refs(client, [("", "subject"), ("Anna", "subject"), (" anna ", "subject"), ("", "background")])
    assert started.status_code == 202, started.text
    opening = rig.wait_published(started.json()["revision"])
    assert _slots(client) == [(1, "subject", "Person 1"), (2, "subject", "Anna"), (3, "subject", "Anna"),
                              (4, "background", "Background")]  # fmt: skip
    kind, kw = rig.director.kwargs[0]  # the director sees the filled names
    assert kind == "opening" and [r.label for r in kw["references"]] == ["Person 1", "Anna", "Anna", "Background"]
    assert [s["label"] for s in opening.references["slots"]] == ["Person 1", "Anna", "Anna", "Background"]
    assert [r.label for r in rig.renderer.requests[0].references] == ["Person 1", "Anna", "Anna", "Background"]

    view = client.get("/api/references").json()["slots"]
    blank = client.patch(f"/api/references/{view[0]['ref_id']}", json={"label": "  "})  # blank again: named again
    assert blank.status_code == 200, blank.text
    assert client.patch(f"/api/references/{view[2]['ref_id']}", json={"label": "Ben"}).status_code == 200
    assert _add(client, "").status_code == 200  # a fourth person
    assert _slots(client) == [(1, "subject", "Person 1"), (2, "subject", "Anna"), (3, "subject", "Ben"),
                              (4, "background", "Background"), (5, "subject", "Person 4")]  # fmt: skip
    assert client.patch(f"/api/references/{view[2]['ref_id']}", json={"label": "ANNA"}).status_code == 200
    assert [label for _, _, label in _slots(client)] == ["Person 1", "Anna", "Anna", "Background", "Person 4"]
    clash = client.patch(f"/api/references/{view[3]['ref_id']}", json={"label": "anna"})
    assert clash.status_code == 409 and "like a person" in clash.json()["detail"]
    nxt = _direct(rig, client, "they wave")
    assert nxt.references["change"] == "user_supplied"
    assert [s["label"] for s in nxt.references["slots"]] == ["Person 1", "Anna", "Anna", "Background", "Person 4"]


# --- the worker request ---------------------------------------------------------------------------


def test_a_scene_without_references_sends_exactly_the_old_requests(client, rig) -> None:
    rig.wait_published(_seed(client, prompt=SEED).json()["revision"])
    _direct(rig, client, "set the table")
    _direct(rig, client, "pour the wine")
    assert len(rig.renderer.requests) == 3
    for request in rig.renderer.requests:
        assert request.references is None
        line = json.loads(encode(request))
        assert "references" not in line and set(line) <= set(type(request).KEYS) | {"prefix"}
    assert [k for k, kw in rig.director.kwargs if kw] == []  # the director is called exactly as before
    record = rig.runtime.store.load_record(rig.renderer.requests[-1].revision)
    assert "references" not in record.conditioning and record.references["source"] == "implicit"


# --- restart --------------------------------------------------------------------------------------


def test_a_restart_re_verifies_every_reference_and_records_what_is_missing_or_altered(tmp_path) -> None:
    rig = _rig(tmp_path)
    rig.persistent = True
    with TestClient(rig.app(web_dist=rig.settings.repo_root / "no-dist"), base_url=BASE) as c:
        assert c.get("/").status_code == 200
        seeded = _seed_refs(c, [("Anna", "subject"), ("Ben", "subject"), ("Kitchen", "background")])
        rig.wait_published(seeded.json()["revision"])
        slots = c.get("/api/references").json()["slots"]
    paths = [rig.media.uploads_root / f"{s['ref_id']}.png" for s in slots]
    paths[0].unlink()  # missing
    Image.new("RGB", (64, 64), (1, 2, 3)).save(paths[1], "PNG")  # altered: no longer its SHA-256

    rig.director = RefDirector()
    with TestClient(rig.app(web_dist=rig.settings.repo_root / "no-dist"), base_url=BASE) as c:
        assert c.get("/").status_code == 200
        state = c.get("/api/state").json()
        assert [(s["label"], s["status"]) for s in state["references"]["slots"]] == [
            ("Anna", "missing"), ("Ben", "altered"), ("Kitchen", "ok")]  # fmt: skip
        assert state["references"]["slots"][0]["url"] is None
        report = state["recovery"]["references"]
        assert report["count"] == 3 and [(u["ref_id"], u["status"]) for u in report["unavailable"]] == [
            (slots[0]["ref_id"], "missing"), (slots[1]["ref_id"], "altered")]  # fmt: skip
        assert "Anna" not in json.dumps(report)  # ids and hashes only
        record = _direct(rig, c, "they sit down")
    # Rendering continues without them; the revision records why.
    assert [s["label"] for s in record.references["slots"]] == ["Kitchen"]
    reasons = {u["label"]: (u["status"], u["reason"]) for u in record.references["unavailable"]}
    assert reasons["Anna"][0] == "missing" and reasons["Ben"][0] == "altered"
    assert all("continues without it" in reason for _, reason in reasons.values())
    assert record.references["change"] == "user_supplied"  # the effective set differs from the opening's
    assert [(r.slot, r.label) for r in rig.renderer.requests[-1].references] == [(1, "Kitchen")]
    assert [r.label for r in rig.director.kwargs[-1][1]["references"]] == ["Kitchen"]


# --- reclaim --------------------------------------------------------------------------------------


def test_references_are_held_for_their_scene_and_reclaimed_with_it_unless_leased(rig) -> None:
    rig.ceiling = int(3.5 * len(ACTION_BYTES))
    with TestClient(rig.app(web_dist=rig.settings.repo_root / "no-dist"), base_url=BASE) as client:
        assert client.get("/").status_code == 200
        rig.wait_published(_seed_refs(client, [("Anna", "subject"), ("Ben", "subject")]).json()["revision"])
        first = client.get("/api/references").json()["slots"]
        report = rig.runtime.collect_media("check")
        for slot in first:  # held by the server for the scene's life
            assert "server:reference-image" in report["protected"][f"upload:{slot['ref_id']}"]
        _direct(rig, client, "set the table")
        leased = f"{first[0]['ref_id']}/image.png"  # a page still shows Anna's thumbnail
        beat = {"holder": "tab-1", "action": "heartbeat", "media": [leased], "ttl_s": 60}
        assert client.post("/api/playback", json=beat).status_code == 200

        # A new scene: the earlier scene's references are history, reclaimed under pressure.
        rig.wait_published(_seed_refs(client, [("Carla", "subject"), ("Dora", "subject")]).json()["revision"])
        second = client.get("/api/references").json()["slots"]
        assert _delete(client, second[1]['ref_id']).status_code == 200  # Dora: removed
        _direct(rig, client, "the new scene goes on")
        _direct(rig, client, "and on")
        rig.runtime.wait_reclaimed()  # W46b: the removals run after the runtime's lock is released
        uploads = rig.media.uploads_root
        assert (uploads / f"{first[0]['ref_id']}.png").is_file()  # leased
        assert not (uploads / f"{first[1]['ref_id']}.png").exists()  # the earlier scene's: reclaimed
        assert (uploads / f"{second[0]['ref_id']}.png").is_file()  # the current scene's: held
        assert client.get(f"/media/{first[1]['ref_id']}/image.png").status_code == 404
        states = {a["id"]: a["state"] for a in rig.runtime.store.assets()}
        assert states[f"upload:{first[1]['ref_id']}"] == "deleted"
        assert states[f"upload:{second[0]['ref_id']}"] == states[f"upload:{second[1]['ref_id']}"] == "active"
        # Dora, removed from the set, is no longer held: history of this scene, reclaimed with it.
        protected = rig.runtime.collect_media("check")["protected"]
        assert f"upload:{second[1]['ref_id']}" not in protected and f"upload:{second[0]['ref_id']}" in protected

        # The next scene makes this one history: under pressure its references go with it.
        rig.wait_published(_seed(client, prompt=SEED).json()["revision"])
        for text in ("one", "two", "three"):
            _direct(rig, client, text)
        rig.runtime.wait_reclaimed()
        assert not (uploads / f"{second[0]['ref_id']}.png").exists()
        assert not (uploads / f"{second[1]['ref_id']}.png").exists()
        assert (uploads / f"{first[0]['ref_id']}.png").is_file()  # still leased


# --- an old database ------------------------------------------------------------------------------


def _as_schema_6(db: Path) -> None:
    """Turn a database into the one the build before references wrote (same rows, migrations 7 and later undone)."""
    conn = sqlite3.connect(db, isolation_level=None)
    try:
        assert conn.execute("SELECT COUNT(*) FROM scene_references").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM reference_descriptions").fetchone()[0] == 0
        for statement in (*UNDO_V26, *UNDO_V25, *UNDO_V24, *UNDO_V23, *UNDO_V22, *UNDO_V21, *UNDO_V20, *UNDO_V19, *UNDO_V18, *UNDO_V17, *UNDO_V16, *UNDO_V15, *UNDO_V14, *UNDO_V13, *UNDO_V12, *UNDO_V11, *UNDO_V10, "DROP TABLE scene_references", "DROP TABLE reference_descriptions",
                          "ALTER TABLE scenes DROP COLUMN references_json",
                          "ALTER TABLE contexts DROP COLUMN references_sha256",
                          "ALTER TABLE scenes DROP COLUMN recipe_json",
                          "DELETE FROM schema_version WHERE version >= 7", "PRAGMA user_version = 6"):  # fmt: skip
            conn.execute(statement)
    finally:
        conn.close()


def test_an_old_database_migrates_with_a_backup_and_its_scene_behaves_as_before(tmp_path) -> None:
    rig = Rig(tmp_path)  # the plain fake director: it takes no reference keywords at all
    rig.persistent = True
    with TestClient(rig.app(web_dist=rig.settings.repo_root / "no-dist"), base_url=BASE) as c:
        assert c.get("/").status_code == 200
        rig.wait_published(_seed(c, prompt=SEED).json()["revision"])
        _direct(rig, c, "set the table")
        before = c.get("/api/state").json()
    _as_schema_6(rig.settings.state_db_file)
    requests_before = list(rig.renderer.requests)

    with TestClient(rig.app(web_dist=rig.settings.repo_root / "no-dist"), base_url=BASE) as c:
        assert c.get("/").status_code == 200
        state = c.get("/api/state").json()
        migration = state["recovery"]["store"]["migration"]
        assert migration["from_version"] == 6 and migration["applied"] == list(range(7, SCHEMA_VERSION + 1))
        assert migration["backup"].startswith("state.sqlite3.v6-")
        for key in ("epoch", "epoch_status", "current", "head_anchor", "segments", "preview"):
            assert state[key] == before[key], key
        assert [r["references"] for r in state["revisions"]] == [None, None]  # written before references
        assert state["references"]["slots"] == [] and state["references"]["implicit"] is True
        record = _direct(rig, c, "pour the wine")
    assert record.references["source"] == "implicit" and record.references["change"] is None
    new = rig.renderer.requests[len(requests_before):]
    assert len(new) == 1 and new[0].references is None and "references" not in json.loads(encode(new[0]))
    backup = sqlite3.connect(next(rig.settings.data_dir.glob("state.sqlite3.v6-*.bak")))
    try:
        assert backup.execute("PRAGMA user_version").fetchone()[0] == 6
    finally:
        backup.close()
    store = SqliteSceneStore.open(rig.settings.state_db_file, MediaRoots.of(rig.media))
    try:
        assert store.migration.applied == () and store.references(record.epoch) == ()
    finally:
        store.close()


# --- a bundle published just before a crash ------------------------------------------------------


class CrashBeforeCommit(SqliteSceneStore):
    """Fails the database commit of one bundle: the rename happened, the commit did not."""

    crash_bundle: str | None = None

    def save_step(self, step, **kw):
        if step.commit is not None and step.commit[1] == self.crash_bundle:
            raise RuntimeError("simulated crash between the publish rename and the database commit")
        super().save_step(step, **kw)


def test_an_adopted_bundle_commits_the_reference_composed_context_as_the_live_publish_would(tmp_path) -> None:
    """The revision that composes the description from a changed set is published, then the app stops before
    its commit: startup recovery adopts it with the same context (description and its set) the live commit has."""
    from i_am_the_director_now.domain.references import set_sha256
    from i_am_the_director_now.application.runtime import ReferenceUpload, SceneRuntime

    rig = _rig(tmp_path)

    def start(store_cls):
        store = store_cls.open(tmp_path / "state.sqlite3", MediaRoots.of(rig.media))
        return SceneRuntime(director=rig.director, renderer=rig.renderer, media=rig.media, gpu_bundle_id=GPU,
                            store=store, gc_interval_s=None)  # fmt: skip

    image, anna, ben = tmp_path / "start.jpg", tmp_path / "anna.jpg", tmp_path / "ben.jpg"
    image.write_bytes(_jpeg())
    anna.write_bytes(_image())
    ben.write_bytes(_image((20, 20, 220)))
    rt = start(CrashBeforeCommit)
    try:
        opening = rt.submit_seed(image, SEED, references=[ReferenceUpload(anna, "Anna", "subject")])
        assert str(rt.wait_for_revision(opening, TIMEOUT).status) == "published"
        assert rt.store.scene_context(1).appearance == "Anna: a person."
        rt.add_reference(ben, "Ben", "subject")  # the next revision composes the description again
        expected = set_sha256(rt.references())
        rt.store.crash_bundle = "e0001-r000002-action"
        second = rt.submit_instruction("she sits down")
        rt.wait_until(lambda _: rt.storage_fault is not None, TIMEOUT)  # W45: a failed save is a storage fault
        record = rt.store.load_record(second)
        assert str(record.status) == "validated" and record.appearance == "Anna: a person; Ben: a person."
        assert record.references["appearance_references"] == expected
        rt.faults.clear()
    finally:
        rt.close()
    rt = start(SqliteSceneStore)
    try:
        assert rt.recovery.adopted == ("e0001-r000002-action",)
        context = rt.store.scene_context(1)
        assert context.appearance == "Anna: a person; Ben: a person." and context.appearance_references == expected
        assert rt.snapshot().context == context
    finally:
        rt.close()
