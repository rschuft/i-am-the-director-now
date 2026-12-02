"""Start again keeps the storyboard (W66).

A new scene made from its storyboard whose opening failed starts again with it: in the new scene's own step the board
moves to it, the beat that was the failed opening is the new one, and the beats that waited behind it and were dropped
only because it failed go back into the queue, in order, each with its own director setting and end picture. A beat the
user took out, changed or never sent stays planned; one that cannot be sent stays planned with its reason, and nothing
goes ahead of it. Refused, Start again changes nothing. What the page says it sends is the same rule's answer.

The rig is the storyboard tests' (``test_storyboard.py``: the real runtime and coordinator over fakes, real pictures).
"""

from __future__ import annotations

import shutil
import threading
from pathlib import Path

import pytest

import i_am_the_director_now.domain.storyboard as sb
from i_am_the_director_now.domain.coordinator import SubmissionRejected
from i_am_the_director_now.domain.types import EpochStatus, Phase, SeedSubmitted
from i_am_the_director_now.models import downloads as dl

from .download_fakes import app_path
from .gpu_hold_site import until
from .test_keyframes import SIZE, _picture, _png
from .test_model_downloads import hub, make_rig  # noqa: F401 - fixtures
from .test_scene_runtime import TIMEOUT
from .test_storyboard import BoardRig, _start_new_scene
from .test_storyboard_pictures import PictureRig
from .test_training import _client

OPENING = "sits on the rock"
WORDS = (OPENING, "stands up", "walks away")
HELD_BY = "Rendering is paused while Wren's LoRA trains (about 20 min); new segments start after it."


@pytest.fixture
def rig(tmp_path):  # noqa: ANN001, ANN201
    made = PictureRig(tmp_path, persistent=True)
    made.start()
    yield made
    made.runtime.close()
    assert made.runtime.faults == []


def _failing(rig: BoardRig, on: bool = True) -> None:
    """Openings fail from now on (or no longer)."""
    rig.renderer.fail_prompts = {"rock"} if on else set()


def _board(rig: BoardRig, words=WORDS, pictures: int = 2) -> list[str | None]:  # noqa: ANN001
    """The new scene's storyboard; its first ``pictures`` beats have an end picture (their ids)."""
    rt = rig.runtime
    rt.set_storyboard_start(size=SIZE, image=rig.real)
    keys = []
    for i, text in enumerate(words):  # W86: each upload is given to its beat before the next replaces it in the place
        keys.append(rig.upload((200 - 40 * i, 40 + 40 * i, 40)) if i < pictures else None)
        rt.add_beat("new", text=text, keyframe=keys[-1], size=SIZE)
    return keys


def _opening_fails(rig: BoardRig, *, direct: bool = False, meanwhile=None) -> dict:  # noqa: ANN001
    """Make the video, let the opening fail (after ``meanwhile(view)``); the failed scene's storyboard."""
    rt = rig.runtime
    _failing(rig)
    gate = rig.renderer.gates["seeded_opening"] = threading.Event()
    _, view = _start_new_scene(rt, direct=direct)
    if meanwhile is not None:
        meanwhile(view)
    gate.set()
    rt.wait_until(lambda s: s.epoch_status is EpochStatus.FAILED, TIMEOUT)
    rig.renderer.gates.clear()
    return rt.storyboard_view("scene")


def _again(rig: BoardRig, *, works: bool = True) -> tuple[dict, dict]:
    """Start again, its opening held: ``(what the page said it sends, the new scene's storyboard)``."""
    rt = rig.runtime
    said = rt.start_again_view() if hasattr(rt, "start_again_view") else None
    _failing(rig, not works)
    gate = rig.renderer.gates["seeded_opening"] = threading.Event()
    before = rt.snapshot().epoch
    rt.start_again()
    view = rt.storyboard_view("scene")
    assert rt.snapshot().epoch > before and view["key"] == f"scene:{rt.snapshot().epoch}"
    assert rt.store.load_storyboard(f"scene:{before}") is None
    sent = [b["index"] for b in view["beats"] if b["state"] in ("queued", "rendering")]
    assert said is None or said["beats"] == sent  # the page's count is what is sent
    gate.set()
    rig.renderer.gates.clear()
    return said, view


def _done(rig: BoardRig, view: dict) -> list:
    """The published records of the beats that were sent, in the order they rendered."""
    revisions = [b["revision"] for b in view["beats"] if b["state"] in ("queued", "rendering")]
    records = [rig.published(r) for r in revisions]
    order = [r.revision for r in rig.renderer.requests if r.revision in revisions]
    assert order == sorted(order, key=revisions.index)
    return records


def _saved(rig: BoardRig) -> dict:
    rt = rig.runtime
    return {scope: rt.store.load_storyboard(scope) for scope in ("new", "scene:1", "scene:2", "scene:3")}


# --- it continues the storyboard -------------------------------------------------------------------------------------


@pytest.mark.parametrize("direct", [False, True])
def test_start_again_moves_the_board_and_sends_every_beat_again(rig: PictureRig, direct: bool) -> None:
    k1, k2, _ = _board(rig)
    failed = _opening_fails(rig, direct=direct)
    assert [b["state"] for b in failed["beats"]] == ["failed"] * 3
    said, view = _again(rig)
    assert said == {"beats": [1, 2, 3], "planned": [], "blocked": None, "directed": not direct, "bare": []}
    assert [b["id"] for b in view["beats"]] == [b["id"] for b in failed["beats"]]
    assert [b["opening"] for b in view["beats"]] == [True, False, False]
    records = _done(rig, view)
    assert [r.instruction for r in records] == list(WORDS) and {r.epoch for r in records} == {2}
    assert [None if r.keyframe is None else r.keyframe["draft"] for r in records] == [k1, k2, None]
    assert [r.direction_mode == "direct" for r in records] == [direct] * 3
    assert [b["state"] for b in rig.runtime.storyboard_view("scene")["beats"]] == ["done"] * 3
    rig.runtime.collect_media("timer")
    assert all((rig.keyframes_root / "drafts" / k).is_dir() for k in (k1, k2))  # its pictures are still held
    assert rig.runtime.start_again_view() is None


def test_it_works_again_when_it_fails_again_and_after_restarts(rig: PictureRig) -> None:
    _board(rig)
    _opening_fails(rig)
    for _ in range(2):  # fails again, then the app starts again
        _, view = _again(rig, works=False)
        rig.runtime.wait_until(lambda s: s.epoch_status is EpochStatus.FAILED, TIMEOUT)
        rig.runtime.close()
        rig.start()
        assert rig.runtime.snapshot().epoch_status is EpochStatus.FAILED
        assert [b["state"] for b in rig.runtime.storyboard_view("scene")["beats"]] == ["failed"] * 3
    said, view = _again(rig)
    assert said["beats"] == [1, 2, 3]
    assert [r.instruction for r in _done(rig, view)] == list(WORDS)


def test_an_opening_the_apps_stop_cut_off_starts_again_with_its_storyboard(rig: PictureRig) -> None:
    _board(rig)
    gate = rig.renderer.gates["seeded_opening"] = threading.Event()
    _start_new_scene(rig.runtime)
    rt = rig.runtime
    rt.wait_until(lambda s: s.active is not None, TIMEOUT)
    rt.close(timeout_s=0.05)
    gate.set()
    rt._gpu_lane.thread.join(TIMEOUT)  # noqa: SLF001
    rig.renderer.gates.clear()
    rig.start()
    assert rig.runtime.snapshot().epoch_status is EpochStatus.FAILED
    said, view = _again(rig)
    assert said["beats"] == [1, 2, 3]
    assert [r.instruction for r in _done(rig, view)] == list(WORDS)


def test_an_opening_that_fails_at_once_loses_no_beat(rig: PictureRig) -> None:
    """The later beats were sent after the scene had started: an opening that failed before (a refused memory check)
    left them never sent. They are queued in the start's own step now."""
    rt = rig.runtime
    _board(rig)
    _failing(rig)
    real = rt._deliver  # noqa: SLF001

    def deliver(event, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003, ANN202
        step = real(event, *args, **kwargs)
        if isinstance(event, SeedSubmitted):  # waiting lets go of the runtime's lock: its opening fails right here
            rt.wait_until(lambda s: s.epoch_status is EpochStatus.FAILED, TIMEOUT)
        return step

    rt._deliver = deliver  # noqa: SLF001
    _start_new_scene(rt)
    rt._deliver = real  # noqa: SLF001
    assert [b["state"] for b in rt.storyboard_view("scene")["beats"]] == ["failed"] * 3
    said, view = _again(rig)
    assert said["beats"] == [1, 2, 3]
    assert [r.instruction for r in _done(rig, view)] == list(WORDS)


# --- what goes along and what stays planned ---------------------------------------------------------------------------


def test_what_the_user_took_out_changed_or_never_sent_stays_planned(rig: PictureRig) -> None:
    rt = rig.runtime
    _board(rig, (OPENING, "taken out", "edited", "waits", "changed after it failed"), pictures=0)

    def meanwhile(view: dict) -> None:
        beats = view["beats"]
        rt.remove_queued(beats[1]["revision"])
        rt.update_beat("scene", beats[2]["id"], text="edited in line")  # still waits, in its place
        rt.add_beat("scene", text="never sent")

    view = _opening_fails(rig, meanwhile=meanwhile)
    rt.update_beat("scene", view["beats"][4]["id"], text="changed")
    said, view = _again(rig)
    assert said == {"beats": [1, 3, 4], "planned": [2, 5, 6], "blocked": None, "directed": True, "bare": []}
    assert [b["state"] for b in view["beats"] if b["index"] in (2, 5, 6)] == ["draft"] * 3
    assert [r.instruction for r in _done(rig, view)] == [OPENING, "edited in line", "waits"]


def test_after_stop_only_the_opening_is_sent_and_the_board_still_comes_along(rig: PictureRig) -> None:
    _board(rig)
    _opening_fails(rig, meanwhile=lambda _: rig.runtime.clear_queue("stop"))
    said, view = _again(rig)
    assert said["beats"] == [1] and said["planned"] == [2, 3]
    assert [b["state"] for b in view["beats"][1:]] == ["draft", "draft"]
    assert view["beats"][1]["note"] == "Stopped before its video was made."


def test_each_beat_keeps_its_own_director_setting(rig: PictureRig) -> None:
    rt = rig.runtime
    _board(rig, (OPENING, "stands up"), pictures=0)

    def meanwhile(_: dict) -> None:
        rt.add_beat("scene", text="walks away")
        rt.render_storyboard(direct=False)

    _opening_fails(rig, direct=True, meanwhile=meanwhile)
    said, view = _again(rig)
    assert said["directed"] is True  # one beat needs the director although the opening does not
    assert [r.direction_mode == "direct" for r in _done(rig, view)] == [True, True, False]


@pytest.mark.parametrize("why", ["gone", "another size"])
def test_an_undone_end_picture_is_left_out_not_held_back(rig: PictureRig, why: str) -> None:
    """W86 (ruling C1, replacing W66's hold-back): Start again sends a beat whose end picture is undone (its file gone,
    changed or of another size, or its source gone) without it, exactly as a beat that never had one, and says so."""
    import json

    keys = _board(rig, (*WORDS, "comes back"), pictures=4)
    _opening_fails(rig)
    if why == "gone":
        shutil.rmtree(rig.keyframes_root / "drafts" / keys[2])
    else:
        record = rig.keyframes_root / "drafts" / keys[2] / "keyframe.json"
        record.write_text(json.dumps({**json.loads(record.read_text(encoding="utf-8")), "width": 1024, "height": 576}),
                          encoding="utf-8")  # fmt: skip
    said, view = _again(rig)
    assert said == {"beats": [1, 2, 3, 4], "planned": [], "blocked": None, "directed": True, "bare": [3]}
    records = [rig.runtime.wait_for_revision(b["revision"], TIMEOUT) for b in view["beats"][1:]]
    assert [r.keyframe is None for r in records] == [False, True, False]  # beat 3 went without its picture
    assert all(b["note"] is None for b in view["beats"])

def test_a_beat_that_cannot_be_sent_stays_planned_with_its_reason_and_nothing_goes_ahead_of_it(rig: PictureRig) -> None:
    """W86 changed this test on purpose: only a picture being made still holds a beat back; an undone one (gone,
    changed, another size: ruling C1) no longer does (``test_an_undone_end_picture_is_left_out_not_held_back``)."""
    from i_am_the_director_now.application.runtime_storyboard import MAKING, _BeatPicture

    rt = rig.runtime
    _board(rig, (*WORDS, "comes back"), pictures=4)
    view = _opening_fails(rig)
    third = view["beats"][2]["id"]
    rt._beat_pictures[third] = _BeatPicture("t", "scene", "scene:1", third, WORDS[2], None, True, None, MAKING)  # noqa: SLF001
    reason = "its end picture is still being made"
    said, view = _again(rig)
    assert said == {"beats": [1, 2], "planned": [3, 4], "blocked": {"beat": 3, "reason": reason}, "directed": True,
                    "bare": []}  # fmt: skip
    assert [b["state"] for b in view["beats"][2:]] == ["draft", "draft"]
    assert [b["note"] for b in view["beats"][2:]] == [f"Not sent to the video model: {reason}.",
                                                      "Not sent to the video model: beat 3 comes before it."]
    assert [r.instruction for r in _done(rig, view)] == list(WORDS[:2])


def test_an_end_picture_still_being_made_stops_and_its_card_offers_it_again(rig: PictureRig) -> None:
    """Asked for in the failed scene, which the new one replaces: never endless progress."""
    rt = rig.runtime
    _board(rig)
    rig.runtime.stills.hold = hold = threading.Event()
    planned: list[str] = []

    def meanwhile(_: dict) -> None:
        planned.append(rt.add_beat("scene", text="comes back")["beats"][-1]["id"])
        rt.make_beat_picture("scene", planned[0], direct=True)
        until(lambda: rt._beat_pictures[planned[0]].job_id is not None, "its edit was not asked")  # noqa: SLF001

    view = _opening_fails(rig, meanwhile=meanwhile)
    assert view["beats"][3]["picture"]["state"] in ("waiting", "making")
    _failing(rig, False)
    rt.start_again()
    picture = rt.storyboard_view("scene")["beats"][3]["picture"]
    assert (picture["state"], picture["error"]) == ("failed", "the scene started again before it was made")
    hold.set()
    rt.wait_until(lambda _: rt._gpu.claimed() is None, TIMEOUT)  # noqa: SLF001 - its edit ends and is let go
    after = rt.storyboard_view("scene")["beats"][3]
    assert after["picture"]["state"] == "failed" and after["keyframe"] is None
    rt.make_beat_picture("scene", planned[0], direct=True)  # Try again works in the new scene
    assert rt.wait_beat_picture(planned[0], TIMEOUT)["state"] == "made"


def test_another_starting_image_and_the_next_scenes_storyboard_stay_as_they_are(rig: PictureRig) -> None:
    rt = rig.runtime
    _board(rig)
    _opening_fails(rig)
    rt.set_storyboard_start(size=SIZE, image=rig.real)
    rt.add_beat("new", text="the next story", size=SIZE)
    before = _saved(rig)
    _failing(rig, False)
    rig.published(rt.submit_seed(rig.real, "she waves", size=SIZE))
    assert _saved(rig) == before and rt.storyboard_view("scene")["beats"] == []  # as before

    rt.submit_seed(rig.real, OPENING, size=SIZE)  # no storyboard: Start again is the opening alone
    assert rt.start_again_view() is None
    _failing(rig)
    rt.wait_until(lambda s: s.active is None, TIMEOUT)
    assert _saved(rig)["new"] == before["new"]


def test_start_again_leaves_the_next_scenes_storyboard_alone(rig: PictureRig) -> None:
    _board(rig)
    _opening_fails(rig)
    rig.runtime.add_beat("new", text="the next story", size=SIZE)
    new = _saved(rig)["new"]
    _again(rig)
    assert _saved(rig)["new"] == new


# --- all of it or nothing ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("why", ["its image is gone", "a failed write", "a job holds the GPU", "another scene started"])
def test_a_refused_start_again_changes_nothing(rig: PictureRig, why: str, monkeypatch) -> None:  # noqa: ANN001
    rt = rig.runtime
    _board(rig)
    _opening_fails(rig)
    rt.delete_beat("scene", rt.storyboard_view("scene")["beats"][2]["id"])  # it can still be put back
    before, epoch = _saved(rig), rt.snapshot().epoch
    with monkeypatch.context() as patch:
        if why == "its image is gone":
            upload = Path(rt.store.session(1).upload.path)
            upload.rename(upload.with_suffix(".away"))
        elif why == "a failed write":
            rt._storage_failed(OSError(28, "No space left on device"))  # noqa: SLF001
        elif why == "a job holds the GPU":
            hold = rt.pause_renders(HELD_BY)
        else:  # while it prepares its picture, another scene starts
            real = rig.media.normalize_upload

            def normalize(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
                patch.setattr(rig.media, "normalize_upload", real)
                _failing(rig, False)
                rig.published(rt.submit_seed(_picture(rig.images / "other.png"), size=SIZE))
                return real(*args, **kwargs)

            patch.setattr(rig.media, "normalize_upload", normalize)
            epoch += 1
        with pytest.raises(SubmissionRejected):
            rt.start_again()
    assert _saved(rig) == before and rt.snapshot().epoch == epoch
    if why == "another scene started":
        return
    if why == "its image is gone":
        upload.with_suffix(".away").rename(upload)
    elif why == "a failed write":
        rt._storage_fault = None  # noqa: SLF001
    else:
        rt.resume_renders(hold)
    rt.restore_beat("scene", before["scene:1"]["deleted"]["beat"]["id"])
    _, view = _again(rig)
    assert len(view["beats"]) == 3


def test_the_board_moves_in_the_new_scenes_own_transaction(rig: PictureRig, monkeypatch) -> None:  # noqa: ANN001
    """A crash right at the start leaves the failed scene with its board, or the new one with it: never neither."""
    rt = rig.runtime
    _board(rig)
    _opening_fails(rig)
    before = _saved(rig)
    _failing(rig, False)
    real = rt.store._insert_epoch  # noqa: SLF001

    def fail(db, start, now) -> None:  # noqa: ANN001
        real(db, start, now)
        raise OSError(28, "No space left on device")

    with monkeypatch.context() as patch:
        patch.setattr(rt.store, "_insert_epoch", fail)
        patch.setattr(rt.store, "save_storyboard", None)  # nor any write of its own before or after the start's
        rt.start_again()
    assert _saved(rig) == before and rt.store.session(2) is None  # what a restart finds
    rt.wait_until(lambda s: s.active is None and s.pending_revision is None, TIMEOUT)
    rt.close()
    rig.start()
    assert rig.runtime.snapshot().epoch_status is EpochStatus.FAILED and rig.runtime.snapshot().epoch == 1
    said, view = _again(rig)
    assert said["beats"] == [1, 2, 3] and len(_done(rig, view)) == 3


def test_the_moved_board_is_the_new_scenes_also_when_the_failed_one_is_deleted(rig: PictureRig) -> None:
    rt = rig.runtime
    _board(rig)
    _opening_fails(rig)
    _, view = _again(rig)
    _done(rig, view)
    rt.delete("scene", epoch=1)
    assert [b["state"] for b in rt.storyboard_view("scene")["beats"]] == ["done"] * 3


@pytest.mark.parametrize("round_", range(20))
def test_two_presses_at_once_start_one_scene(rig: PictureRig, round_: int) -> None:
    rt = rig.runtime
    _board(rig)
    _opening_fails(rig)
    _failing(rig, False)
    rig.renderer.gates["seeded_opening"] = gate = threading.Event()
    ready, out = threading.Barrier(2), []

    def press() -> None:
        ready.wait(TIMEOUT)
        try:
            out.append(rt.start_again())
        except SubmissionRejected as exc:
            out.append(str(exc))

    threads = [threading.Thread(target=press, daemon=True) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(TIMEOUT)
    assert sorted(type(x).__name__ for x in out) == ["int", "str"], out
    assert rt.snapshot().epoch == 2 and len(rt.storyboard_view("scene")["beats"]) == 3
    gate.set()
    assert len(_done(rig, rt.storyboard_view("scene"))) >= 2


# --- through the API, with the models it needs -------------------------------------------------------------------------


def _api_board(rig, c, *, direct: bool) -> None:  # noqa: ANN001
    """A storyboard of two beats whose scene's opening failed, through the page's own routes."""
    real = rig.renderer.render

    def render(request, **kw):  # noqa: ANN001, ANN003, ANN202
        if request.mode == "seeded_opening":
            raise RuntimeError("scripted render failure")
        return real(request, **kw)

    rig.renderer.render = render
    assert c.put("/api/storyboard/start", files={"image": ("photo.png", _png(), "image/png")}).status_code == 200
    for text in WORDS[:2]:
        assert c.post("/api/storyboard/beats", json={"scope": "new", "text": text}).status_code == 200
    form = {"storyboard": (None, "new"), **({"direct": (None, "true")} if direct else {})}
    r = c.post("/api/seed", files=form)
    assert r.status_code == 202, r.text
    rig.runtime.wait_until(lambda s: s.epoch_status is EpochStatus.FAILED, TIMEOUT)
    rig.renderer.render = real


def test_start_again_waits_for_its_model_and_then_continues_the_storyboard(make_rig) -> None:  # noqa: F811
    rig = make_rig(preinstall=("duration-head",))
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        _api_board(rig, c, direct=True)
        rt = rig.runtime
        app_path(rig.settings, "duration-head").unlink()
        said = {"beats": [1, 2], "planned": [], "blocked": None, "directed": False, "bare": []}
        assert c.get("/api/state").json()["start_again"] == said
        assert c.get("/api/storyboard", params={"scope": "scene"}).json()["start_again"] == [1, 2]
        before = rt.store.load_storyboard("scene:1")
        asked = c.post("/api/scene/start-again", json={})
        assert asked.status_code == 409 and asked.json()["models_needed"]["operation"] == dl.LENGTH
        assert rt.store.load_storyboard("scene:1") == before and rt.snapshot().epoch == 1
        waits = c.post("/api/scene/start-again", json={"download": True})
        assert waits.status_code == 202 and waits.json()["waiting"] is True
        assert rt.downloads.wait_idle(TIMEOUT) and rt.snapshot().epoch == 2
        view = c.get("/api/storyboard", params={"scope": "scene"}).json()
        assert [rig.wait_published(b["revision"]).instruction for b in view["beats"]] == list(WORDS[:2])
        assert c.get("/api/state").json()["start_again"] is None and view["start_again"] == []
        assert rt.store.load_storyboard("scene:1") is None


def test_a_beat_that_needs_the_director_asks_for_it_although_the_opening_does_not(make_rig) -> None:  # noqa: F811
    rig = make_rig(preinstall=("duration-head",))
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        _api_board(rig, c, direct=True)
        rt = rig.runtime
        board = rt.store.load_storyboard("scene:1")
        board["beats"][1]["direct"] = False  # it was sent with the director on
        rt.store.save_storyboard("scene:1", 1, board)
        rt.director_missing = True
        asked = c.post("/api/scene/start-again", json={})
        assert asked.status_code == 409 and asked.json()["models_needed"]["operation"] == dl.DIRECTOR
        assert c.post("/api/scene/start-again", json={"download": False}).status_code == 409  # no: it does not start
        assert rt.store.load_storyboard("scene:1") == board and rt.snapshot().epoch == 1
        rt.director_missing = False
        started = c.post("/api/scene/start-again", json={})
        assert started.status_code == 202 and started.json()["with_storyboard"] is True


# --- the pure rule, and the coordinator's one step ---------------------------------------------------------------------


def test_only_what_the_opening_took_down_with_it_goes_back_and_nothing_goes_ahead_of_an_own_failure() -> None:
    from types import SimpleNamespace as Rec

    records = {
        1: Rec(revision=1, status=Phase.FAILED, queue=None, error="boom"),  # the opening
        2: Rec(revision=2, status=Phase.FAILED, queue={"cleared": "opening_failed"}, error="x"),
        3: Rec(revision=3, status=Phase.REMOVED, queue={"removed": "edited", "edited_by": 4}, error=None),
        4: Rec(revision=4, status=Phase.FAILED, queue={"edit_of": 3, "cleared": "opening_failed"}, error="x"),
        5: Rec(revision=5, status=Phase.SUPERSEDED, queue={"cleared": "stop"}, error=None),
        6: Rec(revision=6, status=Phase.FAILED, queue=None, error="the director: no answer"),
    }

    def rule(*revisions: int | None):  # noqa: ANN202
        return sb.again({"beats": [{"revision": r} for r in revisions]}, records.get, 1)

    assert rule(1, 2, 3, 5, None) == (0, [1, 2], None)
    assert rule(5, 2) == (None, [1], None)  # the opening is no beat of it any more
    assert rule(1, 2, 6, 4) == (0, [1, 3], 2)  # its own failure: what came behind it does not go ahead of it
    assert rule() == (None, [], None)


def test_nothing_goes_ahead_of_a_beat_whose_own_video_failed(rig: PictureRig) -> None:
    """It can fail on its own before an opening only behind an image-only one (it is directed against the image)."""
    rt = rig.runtime
    _board(rig, (*WORDS, "comes back"), pictures=0)
    view = _opening_fails(rig)
    own = view["beats"][1]["revision"]
    record = rt.store.load_record(own)
    import dataclasses

    from i_am_the_director_now.domain.types import Step

    failed = dataclasses.replace(record, error="the director: no answer", queue=None)
    rt.store.save_step(Step((), (), (failed,)))
    with rt._lock:  # noqa: SLF001
        rt._coordinator._revisions.pop(own)  # noqa: SLF001 - as the store has it now
    said, view = _again(rig)
    assert said == {"beats": [1], "planned": [2, 3, 4], "blocked": {"beat": 2, "reason": "its own video failed"},
                    "directed": False, "bare": []}  # fmt: skip
    assert [b["state"] for b in view["beats"][1:]] == ["failed", "draft", "draft"]
    assert view["beats"][2]["note"] == "Not sent to the video model: beat 2 comes before it."


def test_the_coordinator_takes_the_scene_and_what_is_queued_behind_it_together_or_refuses_both() -> None:
    import dataclasses

    from i_am_the_director_now.domain.coordinator import Coordinator, CoordinatorConfig
    from i_am_the_director_now.domain.types import InstructionSubmitted, RenderProfile

    c = Coordinator(CoordinatorConfig("g", "d", "ab" * 32, RenderProfile(768, 448, 24, 288)))
    beats = tuple(InstructionSubmitted(text, 1.0, direct) for text, direct in (("a", False), ("b", True)))
    seed = SeedSubmitted("C:\\m\\u.png", "cd" * 32, "he waves", 1.0, None, True, (), None, None, beats)
    for then in ((*beats, InstructionSubmitted(" ")), (InstructionSubmitted("x" * 2001),), beats * 5):
        with pytest.raises(SubmissionRejected):
            c.handle(dataclasses.replace(seed, then=then))
        assert (c.snapshot().epoch, c.snapshot().seq, c.snapshot().records) == (0, 0, ())
    step = c.handle(seed)
    assert [(r.instruction, str(r.status)) for r in step.records] == [
        ("he waves", "rendering"), ("a", "queued"), ("b", "directed")]  # fmt: skip
    assert [w.revision for w in step.queue[-1].waiting] == [2, 3] and step.revision == 1
