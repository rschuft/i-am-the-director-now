"""W86 (ADR 0033): a scene's prepared pictures stay with it until the user removes them.

The runtime tests drive the real coordinator and :class:`SceneRuntime` with the fakes of ``test_keyframes`` (a real
picture per upload and per edit, no GPU, no image model). Each picture made is placed at once in its scene's storyboard
row (the end-picture place of the next direction or of the next new scene's opening, or a beat's pictures); the
collector keeps what a row holds and what a direction record not made into a segment names, in any scene. Every test
runs the collector after each step it is about (``collect_media``), so a picture let go would be gone.
"""

from __future__ import annotations

import threading
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import i_am_the_director_now.domain.storyboard as sb
from i_am_the_director_now.application.runtime_keyframes import RECORD_KEY
from i_am_the_director_now.domain.coordinator import SubmissionRejected
from i_am_the_director_now.domain.types import Phase

from .test_keyframe_gpu_exclusion import _running
from .test_keyframes import SIZE, KeyframeRig, _edit, _png, _scene
from .test_scene_runtime import SEED, TIMEOUT
from .test_storyboard_pictures import HeldStills


def _exists(rig: KeyframeRig, draft: str) -> bool:
    return (rig.keyframes_root / "drafts" / draft / "keyframe.png").is_file()


def _collect(rig: KeyframeRig) -> None:
    rig.runtime.wait_reclaimed()
    rig.runtime.collect_media("test")


@pytest.fixture
def krig(tmp_path):  # noqa: ANN001, ANN201
    rig = KeyframeRig(tmp_path, stills_=HeldStills())
    rig.start()
    yield rig
    rig.runtime.close()
    assert rig.runtime.faults == []


# --- the bar's end picture and the edit panel's unused result ------------------------------------------------------


def test_an_end_picture_and_an_unused_edit_survive_a_new_scene_a_continue_away_and_back_and_a_restart(tmp_path) -> None:
    rig = KeyframeRig(tmp_path, persistent=True)
    rt = rig.start()
    try:
        first = _scene(rig)
        used = rt.keyframe_from_upload(rig.real)["id"]
        result = _edit(rt, "last", "she stands by the window")["id"]
        _collect(rig)
        assert _exists(rig, used) and _exists(rig, result)
        second = rig.published(rt.submit_seed(rig.image, SEED))  # a new scene lets no picture go
        _collect(rig)
        assert _exists(rig, used) and _exists(rig, result)
        assert rt.end_picture_view("scene")["keyframe"] is None  # the new scene's place is its own
        rt.continue_scene(first.epoch)  # back: the place is as it was
        _collect(rig)
        view = rt.end_picture_view("scene")
        assert view["keyframe"]["id"] == used and view["result"]["id"] == result and view["epoch"] == first.epoch
        assert view["asked"]["base"] == "last" and view["asked"]["description"] == "she stands by the window"
        rt.continue_scene(second.epoch)  # away again, then a restart
        _collect(rig)
    finally:
        rt.close()
    rt = rig.start()
    try:
        _collect(rig)
        assert _exists(rig, used) and _exists(rig, result)
        rt.continue_scene(first.epoch)
        view = rt.end_picture_view("scene")
        assert view["keyframe"]["id"] == used and view["result"]["id"] == result
        record = rig.published(rt.submit_instruction("she stands up", keyframe=used))  # sent after all that
        assert record.recipe[RECORD_KEY]["guided"] is True and record.keyframe["draft"] == used
    finally:
        rt.close()
    assert rt.faults == []


def test_a_failed_directions_end_picture_survives_leaving_its_scene_and_a_retry_after_coming_back_renders_toward_it(
        krig: KeyframeRig) -> None:  # fmt: skip
    """The defect W83 exposed: the collector kept a failed direction's end picture only while its scene was the live one,
    so a Retry after continuing away and back rendered without it."""
    rt = krig.runtime
    first = _scene(krig)
    picture = rt.keyframe_from_upload(krig.real)
    krig.renderer.fail_prompts = {"jumps"}
    failed = rt.wait_for_revision(rt.submit_instruction("jumps", keyframe=picture["id"]), TIMEOUT)
    assert failed.status is Phase.FAILED
    original = krig.request(failed.revision).end_guide
    krig.renderer.fail_prompts = set()
    krig.published(rt.submit_seed(krig.image, SEED))  # the user goes on with a new scene
    _collect(krig)
    assert _exists(krig, picture["id"])
    rt.continue_scene(first.epoch)
    _collect(krig)
    again = krig.published(rt.retry(failed.revision))
    assert again.recipe[RECORD_KEY]["guided"] is True and again.recipe[RECORD_KEY]["bound"] is True
    guide = krig.request(again.revision).end_guide
    assert guide is not None and (guide.binding, guide.frame_idx, guide.strength) == (
        original.binding, original.frame_idx, original.strength)  # the same request as the first time
    assert again.recipe[RECORD_KEY]["sha256"] == picture["sha256"]


def test_a_cleared_directions_end_picture_stays_with_its_history_entry_and_goes_when_the_entry_is_deleted(
        krig: KeyframeRig) -> None:  # fmt: skip
    rt = krig.runtime
    _scene(krig)
    gate = krig.renderer.gates["continuation"] = threading.Event()
    running = rt.submit_instruction("she sits down")
    rt.wait_until(lambda s: s.active is not None, TIMEOUT)
    picture = rt.keyframe_from_upload(krig.real)["id"]
    waiting = rt.submit_instruction("she stands up", keyframe=picture)
    assert rt.clear_queue("stop") == 1  # Stop: the waiting direction is cleared
    gate.set()
    krig.published(running)
    _collect(krig)
    assert rt.store.load_record(waiting).status is Phase.SUPERSEDED and _exists(krig, picture)
    rt.delete("entry", revision=waiting)  # its History entry goes: so does its picture
    _collect(krig)
    assert not _exists(krig, picture)


# --- what the user clears, and what clears nothing -----------------------------------------------------------------


def test_each_user_clear_removes_its_picture_and_nothing_else(krig: KeyframeRig) -> None:
    rt = krig.runtime
    first = _scene(krig)
    one = rt.keyframe_from_upload(krig.real)["id"]
    two = rt.keyframe_from_upload(krig.real)["id"]  # Change: the one it replaces goes
    _collect(krig)
    assert not _exists(krig, one) and _exists(krig, two)
    made = _edit(rt, "last")["id"]
    redo = _edit(rt, "last")["id"]  # Redo: the unused result it replaces goes; the picture in use stays
    _collect(krig)
    assert not _exists(krig, made) and _exists(krig, redo) and _exists(krig, two)
    view = rt.use_end_picture("scene", redo)  # Use: the result is the picture in use; the one it replaces goes
    assert view["keyframe"]["id"] == redo and view["result"] is None
    _collect(krig)
    assert not _exists(krig, two)
    with pytest.raises(SubmissionRejected, match="not this end picture's"):
        rt.use_end_picture("scene", two)
    view = rt.use_end_picture("scene", None)  # Remove
    _collect(krig)
    assert view["keyframe"] is None and not _exists(krig, redo)
    # Delete history keeps the next new scene's pictures; the scene's own go with it.
    kept = rt.keyframe_from_upload(krig.real)["id"]
    opening = rt.keyframe_from_upload(krig.real, opening=True, size=SIZE)["id"]
    rt.delete("scene", epoch=first.epoch)
    _collect(krig)
    assert not _exists(krig, kept) and _exists(krig, opening)
    assert rt.store.load_storyboard(sb.scene_scope(first.epoch)) is None


def test_sending_empties_the_place_and_an_unused_alternative_goes_with_it(krig: KeyframeRig) -> None:
    """Ruling C6: a direction sent with a picture while an unused alternative exists: the alternative goes."""
    rt = krig.runtime
    _scene(krig)
    sent = rt.keyframe_from_upload(krig.real)["id"]
    alternative = _edit(rt, "last")["id"]
    record = krig.published(rt.submit_instruction("she stands up", keyframe=sent))
    view = rt.end_picture_view("scene")
    assert view["keyframe"] is None and view["result"] is None and view["asked"] is None
    _collect(krig)
    assert not _exists(krig, alternative) and record.recipe[RECORD_KEY]["guided"] is True
    kept = _edit(rt, "last")["id"]  # sent without a picture: the place keeps what it has
    krig.published(rt.submit_instruction("she waves"))
    assert rt.end_picture_view("scene")["result"]["id"] == kept


def test_starting_the_new_scene_from_the_panel_clears_the_openings_place(krig: KeyframeRig) -> None:
    rt = krig.runtime
    sent = rt.keyframe_from_upload(krig.real, opening=True, size=SIZE)["id"]
    unused = rt.keyframe_from_upload(krig.real, opening=True, size=SIZE)["id"]  # Change: the first one goes
    assert rt.end_picture_view("new", size=SIZE)["keyframe"]["id"] == unused
    opening = krig.published(rt.submit_seed(krig.image, SEED, keyframe=unused))
    assert opening.keyframe["draft"] == unused and opening.recipe[RECORD_KEY]["guided"] is True
    assert rt.end_picture_view("new", size=SIZE)["keyframe"] is None  # the scene it was prepared for started
    _collect(krig)
    assert not _exists(krig, sent) and not _exists(krig, unused)  # the opening's segment has its own copy
    left = rt.keyframe_from_upload(krig.real, opening=True, size=SIZE)["id"]
    krig.published(rt.submit_seed(krig.image, None))  # an image-only start clears it too
    _collect(krig)
    assert not _exists(krig, left)


def test_clear_the_storyboard_keeps_the_end_picture_place(krig: KeyframeRig) -> None:
    rt = krig.runtime
    _scene(krig)
    rt.add_beat("scene", text="she sits down")
    picture = rt.keyframe_from_upload(krig.real)["id"]
    assert rt.clear_storyboard("scene")["beats"] == []
    _collect(krig)
    assert rt.end_picture_view("scene")["keyframe"]["id"] == picture and _exists(krig, picture)
    opening = rt.keyframe_from_upload(krig.real, opening=True, size=SIZE)["id"]
    rt.add_beat("new", text="he walks in", size=SIZE)
    rt.clear_storyboard("new", size=SIZE)
    _collect(krig)
    assert rt.end_picture_view("new", size=SIZE)["keyframe"]["id"] == opening


def test_a_picture_asked_from_a_beats_card_joins_that_beats_pictures(krig: KeyframeRig) -> None:
    rt = krig.runtime
    _scene(krig)
    beat = rt.add_beat("scene", text="she sits down")["beats"][0]["id"]
    uploaded = rt.keyframe_from_upload(krig.real, beat=beat)["id"]
    edited = _edit(rt, "last", beat=beat)["id"]
    board = rt.storyboard_view("scene")["beats"][0]
    assert [p["id"] for p in board["pictures"]] == [uploaded, edited] and board["keyframe"] is None
    assert rt.end_picture_view("scene")["keyframe"] is None and rt.end_picture_view("scene")["asked"] is None
    _collect(krig)
    assert _exists(krig, uploaded) and _exists(krig, edited)
    rt.update_beat("scene", beat, keyframe=edited)  # Use on the card
    assert rt.storyboard_view("scene")["beats"][0]["keyframe"]["id"] == edited
    rt.delete_beat("scene", beat)
    with pytest.raises(SubmissionRejected, match="deleted meanwhile"):
        rt.keyframe_from_upload(krig.real, beat=beat)  # its beat is gone: nothing is kept


# --- ruling C2: an edit klein already runs when its scene is left ---------------------------------------------------


def test_leaving_a_scene_drops_its_waiting_edit_and_keeps_the_picture_of_its_running_one(krig: KeyframeRig) -> None:
    rt = krig.runtime
    first = _scene(krig)
    second = _scene(krig)
    krig.stills.hold = threading.Event()
    running = rt.start_keyframe_edit("last", "she stands by the window")
    _running(rt, running["id"], "editing")
    notes = rt.continue_view(first.epoch)["notes"]
    assert not any("end pictures" in n for n in notes)  # nothing stops: the running edit is kept
    rt.continue_scene(first.epoch)
    assert rt.keyframe_job(running["id"])["state"] == "editing"
    krig.stills.hold.set()
    done = rt.wait_keyframe_job(running["id"], TIMEOUT)
    assert done["state"] == "done"
    _collect(krig)
    assert rt.end_picture_view("scene")["result"] is None  # scene 1's place is its own
    rt.continue_scene(second.epoch)
    assert rt.end_picture_view("scene")["result"]["id"] == done["result"]["id"] and _exists(krig, done["result"]["id"])


# --- the order that keeps a new picture safe ------------------------------------------------------------------------


def test_a_draft_stored_but_not_yet_placed_survives_a_collector_run_in_between(krig: KeyframeRig) -> None:
    """A new draft is released to the collector only once its row is saved: a collector run between the store and
    the place (held there by an event at the exact step) keeps it."""
    rt = krig.runtime
    _scene(krig)
    real_save = rt.store.save_storyboard
    entered, go = threading.Event(), threading.Event()

    def save(scope, epoch, board):  # noqa: ANN001, ANN202
        if sb.place_of(board)["keyframe"] is not None and not entered.is_set():
            entered.set()
            assert go.wait(TIMEOUT)
        return real_save(scope, epoch, board)

    rt.store.save_storyboard = save
    made: list[dict] = []
    worker = threading.Thread(target=lambda: made.append(rt.keyframe_from_upload(krig.real)))
    worker.start()
    try:
        assert entered.wait(TIMEOUT)  # stored, not placed yet
        stored = [p.name for p in (krig.keyframes_root / "drafts").iterdir()]
        _collect(krig)  # the collector runs right there
        assert [p.name for p in (krig.keyframes_root / "drafts").iterdir()] == stored
    finally:
        go.set()
        worker.join(TIMEOUT)
        rt.store.save_storyboard = real_save
    assert made and _exists(krig, made[0]["id"]) and rt.end_picture_view("scene")["keyframe"]["id"] == made[0]["id"]
    _collect(krig)
    assert _exists(krig, made[0]["id"])


# --- the API --------------------------------------------------------------------------------------------------------


def test_the_api_shows_uses_and_removes_the_place_and_takes_a_beat(tmp_path: Path) -> None:
    from .test_api import BASE, Rig, _seed
    from .test_end_hold import FakeStills

    class ApiRig(Rig):
        def factory(self, settings):  # noqa: ANN001, ANN202
            runtime = super().factory(settings)
            runtime.stills = FakeStills()
            return runtime

    rig = ApiRig(tmp_path)
    with TestClient(rig.app(web_dist=rig.settings.repo_root / "no-dist"), base_url=BASE) as c:
        assert c.get("/").status_code == 200
        new = c.get("/api/keyframes/place", params={"scope": "new"}).json()
        assert new["keyframe"] is None and new["result"] is None and new["size"]["width"] > 0
        assert c.get("/api/keyframes/place", params={"scope": "scene"}).status_code == 409  # no scene yet
        assert c.get("/api/keyframes/place", params={"scope": "x"}).status_code == 422
        assert _seed(c).status_code == 202
        rig.runtime.wait_until(lambda s: s.head_anchor is not None, TIMEOUT)
        job = c.post("/api/keyframes/edit", files={"base": (None, "last"), "description": (None, "she stands")})
        assert job.status_code == 202, job.text
        done = rig.runtime.wait_keyframe_job(job.json()["id"], TIMEOUT)
        place = c.get("/api/keyframes/place", params={"scope": "scene"}).json()
        assert place["result"]["id"] == done["result"]["id"] and place["asked"]["description"] == "she stands"
        used = c.put("/api/keyframes/place", json={"scope": "scene", "keyframe": done["result"]["id"]})
        assert used.status_code == 200 and used.json()["keyframe"]["id"] == done["result"]["id"], used.text
        assert c.put("/api/keyframes/place", json={"scope": "scene", "keyframe": "k_000000000000"}).status_code == 409
        assert c.put("/api/keyframes/place", json={"scope": "scene", "keyframe": "../x"}).status_code == 422
        assert c.put("/api/keyframes/place", json={"scope": "scene"}).status_code == 422  # say which (null: Remove)
        removed = c.put("/api/keyframes/place", json={"scope": "scene", "keyframe": None}).json()
        assert removed["keyframe"] is None and c.get(done["result"]["url"]).status_code in (200, 404)
        beat = c.post("/api/storyboard/beats", json={"scope": "scene", "text": "waves"}).json()["beats"][0]["id"]
        up = c.post("/api/keyframes/upload", files={"image": ("k.png", _png(), "image/png"), "beat": (None, beat)})
        assert up.status_code == 200, up.text
        pictures = c.get("/api/storyboard", params={"scope": "scene"}).json()["beats"][0]["pictures"]
        assert [p["id"] for p in pictures] == [up.json()["id"]]
        bad = c.post("/api/keyframes/upload", files={"image": ("k.png", _png(), "image/png"), "beat": (None, "nope")})
        assert bad.status_code == 422
