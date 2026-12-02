"""Storyboard end pictures (post-S13 W44): confirming a beat's words makes its end picture, through the director's
description of the moment the beat ends on; the picture history; earlier pictures that changed; Undo of a delete; the
end-frame request; the API.

The runtime tests drive the real coordinator and :class:`SceneRuntime` with the W42 storyboard rig (fake director,
renderer, media and image editor: real pictures, no GPU, no image model). The fake director's end description is
recorded with the picture and the words it was shown; a held image edit (:class:`HeldStills`) keeps a picture "being
made" while a later beat is asked for. Waits use the runtime's own signals.
"""

from __future__ import annotations

import io
import os
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from PIL import Image

import i_am_the_director_now.domain.storyboard as sb
from i_am_the_director_now.domain.coordinator import SubmissionRejected
from i_am_the_director_now.application.runtime_storyboard import words_as_end

from .test_end_hold import FakeStills
from .test_keyframes import SIZE, _picture, _png
from .test_scene_runtime import TIMEOUT
from .test_storyboard import BoardDirector, BoardRig, _start_new_scene

ENDS = "The person is upright at the left of the frame, facing the camera with a calm look."


class EndDirector(BoardDirector):
    """The board director with the end-frame description (records the picture and the words it was shown)."""

    def __init__(self) -> None:
        super().__init__()
        self.described: list[tuple[Path, str, str | None]] = []
        self.answer: str | None = ENDS

    def describe_end_frame(self, start, words, *, scene=None):  # noqa: ANN001, ANN201
        self.described.append((Path(start), words, scene))
        if self.answer is None:
            return SimpleNamespace(text=None, failure="guard: empty", ms=1.0)
        return SimpleNamespace(text=f"{self.answer} ({len(self.described)})", failure=None, ms=2.0)


class HeldStills(FakeStills):
    """The fake image editor; ``hold`` keeps the next edits waiting until it is set."""

    def __init__(self) -> None:
        super().__init__()
        self.hold: threading.Event | None = None
        self.loaded = True

    def make(self, job, *, keep_resident, exclusive=False):  # noqa: ANN001, ANN201
        if self.hold is not None:
            assert self.hold.wait(TIMEOUT)
        return super().make(job, keep_resident=keep_resident, exclusive=exclusive)

    def resident(self) -> bool:
        return self.loaded


class PictureRig(BoardRig):
    def __init__(self, root: Path, **kw) -> None:  # noqa: ANN003
        super().__init__(root, stills_=HeldStills(), **kw)
        self.director = EndDirector()


@pytest.fixture
def prig(tmp_path):  # noqa: ANN001, ANN201
    rig = PictureRig(tmp_path)
    rig.start()
    yield rig
    rig.runtime.close()
    assert rig.runtime.faults == []


def _beat(view, i: int) -> dict:  # noqa: ANN001
    return view["beats"][i]


def _made(rt, scope: str, beat_id: str, **kw) -> dict:  # noqa: ANN001, ANN003
    """Ask for the beat's end picture and wait until it is made; the view after."""
    rt.make_beat_picture(scope, beat_id, size=SIZE if scope == "new" else None, **kw)
    state = rt.wait_beat_picture(beat_id, TIMEOUT)
    assert state is not None and state["state"] == "made", state
    return rt.storyboard_view(scope, size=SIZE if scope == "new" else None)


def _new_board(rig: PictureRig, *words: str) -> tuple[dict, list[str]]:
    rt = rig.runtime
    view = rt.set_storyboard_start(size=SIZE, image=rig.real)
    ids = []
    for text in words:
        view = rt.add_beat("new", text=text, size=SIZE)
        ids.append(view["beats"][-1]["id"])
    return view, ids


# --- confirming the words makes the end picture ------------------------------------------------------------------


def test_the_director_describes_the_end_and_the_image_model_makes_it_from_the_starting_picture(prig) -> None:  # noqa: ANN001
    rt = prig.runtime
    view, (a,) = _new_board(prig, "she gets up and turns to the camera")
    start = view["start"]["id"]
    view = _made(rt, "new", a)
    beat = _beat(view, 0)
    path, words, scene = prig.director.described[-1]
    assert path.parent.name == start and words == "she gets up and turns to the camera" and scene is None
    assert beat["end"] == {"text": f"{ENDS} (1)", "origin": "director", "failure": None, "current": True}
    job, resident = prig.stills.jobs[-1]
    assert resident is True and start in job.reference  # the keyframe edit path, from the starting picture
    assert job.clause == f"{ENDS[0].lower()}{ENDS[1:]} (1)"  # the end description fills the edit's {end}
    assert beat["keyframe"]["source"] == "edit" and beat["keyframe"]["made"]["description"] == f"{ENDS} (1)"
    assert [p["current"] for p in beat["pictures"]] == [True] and beat["stale"] is None
    assert beat["picture"]["state"] == "made" and beat["starts_from"]["label"] == "the starting picture"
    assert view["next_starts_from"] == {"label": "beat 1's end picture", "url": beat["keyframe"]["url"], "beat": 1}
    # The video model still gets the movement words: the end description is for the picture only.
    revision, _ = _start_new_scene(rt)
    record = prig.published(revision)
    assert record.instruction == "she gets up and turns to the camera"
    assert record.keyframe["draft"] == beat["keyframe"]["id"]


def test_a_later_beat_waits_for_the_earlier_picture_and_is_made_from_it(prig) -> None:  # noqa: ANN001
    rt = prig.runtime
    _, (a, b) = _new_board(prig, "she stands up", "she waves")
    prig.stills.hold = threading.Event()
    rt.make_beat_picture("new", a, size=SIZE)
    rt.make_beat_picture("new", b, size=SIZE)
    deadline_view = None
    for _ in range(200):
        deadline_view = rt.storyboard_view("new", size=SIZE)
        if _beat(deadline_view, 1)["picture"]["after"] == 1:
            break
        with rt._changed:  # noqa: SLF001 - the runtime's own signal
            rt._changed.wait(0.05)  # noqa: SLF001
    assert _beat(deadline_view, 1)["picture"] == {"state": "waiting", "after": 1, "loading": False, "slow": False, "swapped": False, "unloading": False,
                                                  "error": None,
                                                       "error_code": None}
    with pytest.raises(SubmissionRejected, match="beat 1's end picture is being made"):
        _start_new_scene(rt)  # no video while a picture is being made
    prig.stills.hold.set()
    assert rt.wait_beat_picture(b, TIMEOUT)["state"] == "made"
    view = rt.storyboard_view("new", size=SIZE)
    first, second = _beat(view, 0)["keyframe"], _beat(view, 1)["keyframe"]
    assert prig.stills.jobs[-1][0].reference.endswith("keyframe.png") and first["id"] in prig.stills.jobs[-1][0].reference
    assert prig.director.described[-1][0].parent.name == first["id"] and second["id"] != first["id"]
    assert _beat(view, 1)["starts_from"]["beat"] == 1


def test_a_card_too_small_for_the_image_model_says_so_on_the_beat_and_keeps_the_worker(prig) -> None:  # noqa: ANN001
    """W48b2: the edit's refusal reaches the beat's card with its code (the page then offers the upload, not Try
    again), and the video worker is not stopped for it."""
    from i_am_the_director_now.imagegen import still as stills

    rt = prig.runtime
    _, (a,) = _new_board(prig, "she stands up")
    stopped: list[bool] = []
    prig.renderer.serving = lambda: "ltx@x"
    prig.renderer.stop = lambda: stopped.append(True)

    def small(job, *, keep_resident, exclusive=False):  # noqa: ANN001, ANN202
        raise stills.StillUnavailable(stills.CARD_TOO_SMALL, stills.card_too_small_text(8.0), {"total_gib": 8.0})

    prig.stills.make = small
    rt.make_beat_picture("new", a, size=SIZE)
    state = rt.wait_beat_picture(a, TIMEOUT)
    assert state == {"state": "failed", "after": None, "loading": False, "slow": False, "swapped": False, "unloading": False,
                     "error": stills.card_too_small_text(8.0), "error_code": stills.CARD_TOO_SMALL}  # fmt: skip
    assert stopped == []


def test_director_off_the_words_describe_the_end_picture(prig) -> None:  # noqa: ANN001
    rt = prig.runtime
    _, (a,) = _new_board(prig, "  she   waves\nat the camera ")
    beat = _beat(_made(rt, "new", a, direct=True), 0)
    assert prig.director.described == [] and beat["end"]["origin"] == "words"
    assert beat["end"]["text"] == "she waves at the camera" and beat["end"]["failure"] is None
    # The director writes nothing usable: the words, and the card says why.
    prig.director.answer = None
    beat = _beat(_made(rt, "new", a), 0)
    assert beat["end"]["origin"] == "words" and beat["end"]["failure"] == "its answer could not be used"
    long = "x" * 450 + " " + "y" * 200
    assert words_as_end(long) == "x" * 450 and len(words_as_end("z" * 900)) == 500


def test_an_edited_ends_on_and_try_again_make_new_pictures_from_the_same_start(prig) -> None:  # noqa: ANN001
    rt = prig.runtime
    _, (a,) = _new_board(prig, "she waves")
    first = _beat(_made(rt, "new", a), 0)
    asked = len(prig.director.described)
    beat = _beat(_made(rt, "new", a, end="she has one hand raised high"), 0)
    assert len(prig.director.described) == asked  # the user's own description: no director request
    assert beat["end"]["origin"] == "user" and beat["keyframe"]["made"]["description"] == "she has one hand raised high"
    again = _beat(_made(rt, "new", a, end=beat["end"]["text"]), 0)  # Try again: the same words, a new seed
    seeds = {first["keyframe"]["made"]["seed"], beat["keyframe"]["made"]["seed"], again["keyframe"]["made"]["seed"]}
    assert len(seeds) == 3 and [p["current"] for p in again["pictures"]] == [False, False, True]
    with pytest.raises(SubmissionRejected, match="at most 500"):
        rt.make_beat_picture("new", a, end="w" * 501, size=SIZE)
    with pytest.raises(SubmissionRejected, match="say what the end picture shows"):
        rt.make_beat_picture("new", a, end="   ", size=SIZE)


def test_the_picture_history_keeps_the_last_five_and_steps_back(prig) -> None:  # noqa: ANN001
    rt = prig.runtime
    _, (a,) = _new_board(prig, "she waves")
    made = []
    for n in range(sb.PICTURE_HISTORY + 1):
        made.append(_beat(_made(rt, "new", a, end=f"one hand up {n}"), 0)["keyframe"]["id"])
    beat = _beat(rt.storyboard_view("new", size=SIZE), 0)
    assert [p["id"] for p in beat["pictures"]] == made[1:]  # the oldest went
    assert not (prig.keyframes_root / "drafts" / made[0]).exists()
    beat = _beat(rt.update_beat("new", a, keyframe=made[2], size=SIZE), 0)  # back to an earlier picture
    assert beat["keyframe"]["id"] == made[2] and [p["id"] for p in beat["pictures"]] == made[1:]
    assert [p["current"] for p in beat["pictures"]] == [False, True, False, False, False]
    rt.collect_media("timer")
    assert all((prig.keyframes_root / "drafts" / k).is_dir() for k in made[1:])  # the history holds them


def test_a_picture_made_from_an_earlier_picture_that_changed_is_marked_never_remade(prig) -> None:  # noqa: ANN001
    rt = prig.runtime
    _, (a, b) = _new_board(prig, "she stands up", "she waves")
    _made(rt, "new", a)
    second = _beat(_made(rt, "new", b), 1)
    jobs = len(prig.stills.jobs)
    view = _made(rt, "new", a, end="she stands with her arms folded")  # beat 1 changes
    assert len(prig.stills.jobs) == jobs + 1  # only beat 1 was made again
    assert _beat(view, 1)["keyframe"]["id"] == second["keyframe"]["id"]
    assert _beat(view, 1)["stale"] == {"beat": 1, "source": "beat", "from_beat": 1, "from_start": False}
    view = rt.update_beat("new", b, keep_picture=True, size=SIZE)  # Keep it
    assert _beat(view, 1)["stale"] is None
    view = rt.update_beat("new", a, keyframe=_beat(view, 0)["pictures"][0]["id"], size=SIZE)  # beat 1 steps back
    assert _beat(view, 1)["stale"]["beat"] == 1 and _beat(view, 1)["stale"]["from_beat"] == 1
    view = _made(rt, "new", b)  # Remake: made from beat 1's picture now
    assert _beat(view, 1)["stale"] is None
    # A beat inserted before beat 2: beat 3 (was 2) was made from beat 1's picture and follows the new beat 2 now.
    c = rt.add_beat("new", text="she pauses", after=a, size=SIZE)["beats"][1]["id"]
    view = _made(rt, "new", c)
    assert _beat(view, 2)["stale"] == {"beat": 2, "source": "beat", "from_beat": 1, "from_start": False}
    rt.delete_beat("new", c, size=SIZE)
    view = rt.storyboard_view("new", size=SIZE)
    assert _beat(view, 1)["stale"] is None  # it follows beat 1's picture again
    # W86 (slice 3) changed this on purpose: the starting picture replaced is gone from the storyboard, so the pictures
    # made from it are undone, down the chain (no longer only marked: the mark stays for a source only replaced).
    view = rt.set_storyboard_start(size=SIZE, image=_picture(prig.images / "other.png", (900, 600), (9, 99, 9)))
    assert [_beat(view, i)["undone"] for i in (0, 1)] == ["source", "source"]
    assert [_beat(view, i)["stale"] for i in (0, 1)] == [None, None]
    # A picture set another way (an upload) follows nothing: workable, and what beat 2 follows again is workable.
    view = rt.update_beat("new", a, keyframe=prig.upload((1, 2, 3)), size=SIZE)
    assert _beat(view, 0)["stale"] is None and _beat(view, 0)["undone"] is None


def test_a_deleted_beat_can_be_put_back_until_the_next_change(prig) -> None:  # noqa: ANN001
    rt = prig.runtime
    _, (a, b, c) = _new_board(prig, "one", "two", "three")
    picture = _beat(_made(rt, "new", b), 1)["keyframe"]["id"]
    view = rt.delete_beat("new", b, size=SIZE)
    assert [x["id"] for x in view["beats"]] == [a, c] and view["deleted"] == {"id": b, "index": 2, "text": "two"}
    rt.collect_media("timer")
    assert (prig.keyframes_root / "drafts" / picture).is_dir()  # held while it can be put back
    view = rt.restore_beat("new", b, size=SIZE)
    assert [x["id"] for x in view["beats"]] == [a, b, c] and view["deleted"] is None
    assert _beat(view, 1)["keyframe"]["id"] == picture
    with pytest.raises(SubmissionRejected, match="no longer be put back"):
        rt.restore_beat("new", b, size=SIZE)
    rt.delete_beat("new", b, size=SIZE)
    view = rt.update_beat("new", a, text="one again", size=SIZE)  # the next change: the Undo is gone
    assert view["deleted"] is None and not (prig.keyframes_root / "drafts" / picture).exists()


def test_what_a_picture_request_refuses(prig) -> None:  # noqa: ANN001
    rt = prig.runtime
    a = rt.add_beat("new", text="she waves", size=SIZE)["beats"][0]["id"]
    with pytest.raises(SubmissionRejected, match="starting picture first"):
        rt.make_beat_picture("new", a, size=SIZE)
    rt.set_storyboard_start(size=SIZE, image=prig.real)
    empty = rt.add_beat("new", text="  ", size=SIZE)["beats"][1]["id"]
    with pytest.raises(SubmissionRejected, match="beat 2 has no words yet"):
        rt.make_beat_picture("new", empty, size=SIZE)
    with pytest.raises(KeyError):
        rt.make_beat_picture("new", "b_0000000000", size=SIZE)
    rt.delete_beat("new", empty, size=SIZE)
    revision, _ = _start_new_scene(rt)
    prig.published(revision)
    view = rt.add_beat("scene", text="she sits down")
    with pytest.raises(SubmissionRejected, match="video is made"):
        rt.make_beat_picture("scene", view["beats"][0]["id"])
    stills, rt.stills = rt.stills, None
    try:
        with pytest.raises(SubmissionRejected, match="no image model"):
            rt.make_beat_picture("scene", view["beats"][1]["id"])
        assert rt.storyboard_view("scene")["pictures_available"] == "This launch has no image model for end pictures."
    finally:
        rt.stills = stills


def test_the_current_scene_beat_is_made_from_the_last_frame_with_the_scene_description(prig) -> None:  # noqa: ANN001
    rt = prig.runtime
    revision = rt.submit_seed(prig.image, "she waves")
    prig.published(revision)
    a = rt.add_beat("scene", text="she sits down")["beats"][0]["id"]
    prig.stills.loaded = False
    view = _made(rt, "scene", a)
    path, _, scene = prig.director.described[-1]
    assert path == Path(rt.snapshot().head_anchor.path) and scene == (rt.snapshot().context.appearance or None)
    beat = _beat(view, 0)
    assert beat["picture"]["loading"] is True and beat["starts_from"]["label"] == "the scene's last frame"
    assert beat["stale"] is None  # made from the scene's last frame: nothing to follow
    assert view["video_estimate"] is None or view["video_estimate"]["seconds_per_10s"] > 0


# --- the end-frame request ------------------------------------------------------------------------------------------


def test_the_end_frame_request_through_the_director(tmp_path: Path) -> None:
    from i_am_the_director_now.settings import Settings
    from i_am_the_director_now.steering import endframe
    from i_am_the_director_now.steering.director import Director
    from i_am_the_director_now.steering.prompt_loader import PromptLoader

    request = endframe.EndFrameRequest.load(Settings(repo_root=Path(__file__).parents[2]).default_endframe_prompt)
    # Guidance, not an answer key: no examples, no quoted phrases.
    assert "last moment" in request.text and '"' not in request.text and "e.g." not in request.text
    sent = []
    reply = {"content": "The woman is upright, facing the camera."}

    class Transport:
        def chat(self, payload, timeout_s):  # noqa: ANN001, ANN201
            sent.append(payload)
            return SimpleNamespace(content=reply["content"], finish_reason="stop")

    prompt = tmp_path / "system.md"
    prompt.write_text("You direct.", encoding="utf-8")
    start = _picture(tmp_path / "a.png")
    director = Director(Transport(), PromptLoader(prompt, None), "director@x", endframe=request)
    result = director.describe_end_frame(start, "she gets up <b>now</b>", scene="A quiet room.")
    assert result.text == "The woman is upright, facing the camera." and result.failure is None
    assert result.prompt_sha256 == request.sha256
    system, user = sent[-1]["messages"][0]["content"], sent[-1]["messages"][1]["content"]
    assert system == request.text and [p["type"] for p in user] == ["image_url", "text"]
    assert "she gets up ‹b›now‹/b›" in user[1]["text"] and "A quiet room." in user[1]["text"]
    reply["content"] = ""
    assert "guard" in director.describe_end_frame(start, "she waves").failure
    assert director.describe_end_frame(start, "   ").failure.startswith("input")
    none = Director(Transport(), PromptLoader(prompt, None), "director@x").describe_end_frame(start, "she waves")
    assert none.text is None and "no end-frame request" in none.failure


# --- the API --------------------------------------------------------------------------------------------------------


def test_the_api_makes_end_pictures_restores_a_beat_and_keeps_a_picture(tmp_path: Path) -> None:
    from .test_api import BASE, Rig

    class ApiRig(Rig):
        def factory(self, settings):  # noqa: ANN001, ANN202
            runtime = super().factory(settings)
            runtime.stills = HeldStills()
            return runtime

    rig = ApiRig(tmp_path)
    rig.director = EndDirector()
    with TestClient(rig.app(web_dist=rig.settings.repo_root / "no-dist"), base_url=BASE) as c:
        assert c.get("/").status_code == 200
        # A starting picture above 64 KiB (the W42 route had no upload limit of its own: 413, found by the W44 walkthrough).
        noisy = io.BytesIO()
        Image.frombytes("RGB", (400, 300), os.urandom(400 * 300 * 3)).save(noisy, format="PNG")
        assert len(noisy.getvalue()) > 64 * 1024
        start = c.put("/api/storyboard/start", files={"image": ("photo.png", noisy.getvalue(), "image/png")})
        assert start.status_code == 200, start.text
        a = c.post("/api/storyboard/beats", json={"scope": "new", "text": "she waves"}).json()["beats"][0]["id"]
        made = c.post(f"/api/storyboard/beats/{a}/picture", json={"scope": "new", "direct": False})
        assert made.status_code == 202, made.text
        assert made.json()["beats"][0]["picture"]["state"] in ("waiting", "describing", "making", "made")
        rt = rig.runtime
        assert rt.wait_beat_picture(a, TIMEOUT)["state"] == "made"
        view = c.get("/api/storyboard", params={"scope": "new"}).json()
        assert view["beats"][0]["end"]["origin"] == "director" and view["beats"][0]["keyframe"] is not None
        mine = c.post(f"/api/storyboard/beats/{a}/picture", json={"scope": "new", "end": "one hand raised"})
        assert mine.status_code == 202 and mine.json()["beats"][0]["end"]["origin"] == "user"
        assert rt.wait_beat_picture(a, TIMEOUT)["state"] == "made"
        assert c.post(f"/api/storyboard/beats/{a}/picture", json={"scope": "new", "end": "x" * 501}).status_code == 422
        assert c.post("/api/storyboard/beats/b_0000000000/picture", json={"scope": "new"}).status_code == 404
        kept = c.patch(f"/api/storyboard/beats/{a}", json={"scope": "new", "keep_picture": True})
        assert kept.status_code == 200 and kept.json()["beats"][0]["stale"] is None
        gone = c.post(f"/api/storyboard/beats/{a}/delete", json={"scope": "new"}).json()
        assert gone["deleted"]["id"] == a and gone["beats"] == []
        back = c.post(f"/api/storyboard/beats/{a}/restore", json={"scope": "new"})
        assert back.status_code == 200 and back.json()["beats"][0]["id"] == a
        assert c.post(f"/api/storyboard/beats/{a}/restore", json={"scope": "new"}).status_code == 409


def test_making_the_video_ends_the_undo_of_a_delete(prig) -> None:  # noqa: ANN001
    rt = prig.runtime
    _, (a, b) = _new_board(prig, "one", "two")
    picture = _beat(_made(rt, "new", b), 1)["keyframe"]["id"]
    assert rt.delete_beat("new", b, size=SIZE)["deleted"]["id"] == b
    revision, view = _start_new_scene(rt)
    assert view["deleted"] is None and [x["id"] for x in view["beats"]] == [a]
    prig.published(revision)
    assert not (prig.keyframes_root / "drafts" / picture).exists()
    rt.add_beat("scene", text="three")
    rt.add_beat("scene", text="four")
    assert rt.delete_beat("scene", rt.storyboard_view("scene")["beats"][1]["id"])["deleted"] is not None
    assert rt.render_storyboard(direct=True)["deleted"] is None
