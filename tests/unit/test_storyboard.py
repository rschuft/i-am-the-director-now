"""Storyboards (post-S13 W42): beats and their order, persistence and migration 26, the enqueue order, edits while a
beat waits, the default edit source, the approximate preview, the movement suggestion, the tips setting and the API.

The runtime tests drive the real coordinator and :class:`SceneRuntime` with the fake director, renderer, media and image
editor of the W41 keyframe tests (``test_keyframes.KeyframeRig``: real pictures, no GPU, no image model). A render is
held at its gate (``FakeRenderer.gates``) to keep later beats waiting; waits use the runtime's own signals.
"""

from __future__ import annotations

import sqlite3
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import i_am_the_director_now.domain.storyboard as sb
from i_am_the_director_now.domain.coordinator import SubmissionRejected
from i_am_the_director_now.application.runtime_ports import DirectorCannot
from i_am_the_director_now.application.runtime_keyframes import RECORD_KEY
from i_am_the_director_now.domain.types import Phase, RevisionKind
from i_am_the_director_now.media import keyframes as kf
from i_am_the_director_now.persistence.migrations import SCHEMA_VERSION
from i_am_the_director_now.persistence.store import MediaRoots, SqliteSceneStore

from .schema_undo import UNDO_V26
from .test_end_hold import FakeStills
from .test_keyframes import SIZE, KeyframeDirector, KeyframeRig, _edit, _picture, _png
from .test_scene_runtime import SEED, TIMEOUT


class BoardDirector(KeyframeDirector):
    """The keyframe fake director, with the movement suggestion (records the two pictures it was shown)."""

    def __init__(self) -> None:
        super().__init__()
        self.suggested: list[tuple[Path, Path]] = []

    def suggest_movement(self, start, end):  # noqa: ANN001, ANN201
        self.suggested.append((Path(start), Path(end)))
        return SimpleNamespace(text="She gets up and walks to the window.", failure=None, ms=4.0)


class BoardRig(KeyframeRig):
    def __init__(self, root: Path, **kw) -> None:  # noqa: ANN003
        super().__init__(root, **kw)
        self.director = BoardDirector()

    def upload(self, color=(120, 90, 60), opening=True) -> str:  # noqa: ANN001
        picture = _picture(self.images / f"k{color[0]}-{color[1]}.png", (1200, 800), color)
        return self.runtime.keyframe_from_upload(picture, opening=opening, size=SIZE if opening else None)["id"]


@pytest.fixture
def brig(tmp_path):  # noqa: ANN001, ANN201
    rig = BoardRig(tmp_path)
    rig.start()
    yield rig
    rig.runtime.close()
    assert rig.runtime.faults == []


def _ids(view) -> list[str]:  # noqa: ANN001
    return [b["id"] for b in view["beats"]]


def _start_new_scene(rt, direct: bool = False):  # noqa: ANN001, ANN202
    """What ``POST /api/seed`` with ``storyboard=new`` does (routes_seed.start_seed)."""
    inputs = rt.storyboard_opening(SIZE)
    revision = rt.submit_seed(Path(inputs["path"]), inputs["text"], size=SIZE, direct=direct, exact=True,
                              start=inputs["start"], keyframe=inputs["keyframe"])  # fmt: skip
    return revision, rt.storyboard_started(rt.snapshot().epoch, revision, direct=direct)


# --- the beats and their order -----------------------------------------------------------------------------------


def test_beats_are_added_changed_duplicated_moved_and_deleted_in_order(brig: BoardRig) -> None:
    rt = brig.runtime
    view = rt.storyboard_view("new", size=SIZE)
    assert view["beats"] == [] and view["start"] is None and view["can_render"] is False and view["max_beats"] == 8
    a = rt.add_beat("new", text="she sits on the rock", size=SIZE)["beats"][0]["id"]
    b = rt.add_beat("new", text="she stands up", size=SIZE)["beats"][1]["id"]
    c = rt.add_beat("new", text="she walks away", after=a, size=SIZE)["beats"][1]["id"]  # right after the first
    assert _ids(rt.storyboard_view("new", size=SIZE)) == [a, c, b]
    view = rt.update_beat("new", c, text="she looks at the sea", size=SIZE)
    assert [x["text"] for x in view["beats"]] == ["she sits on the rock", "she looks at the sea", "she stands up"]
    assert all(x["state"] == "draft" and x["revision"] is None for x in view["beats"])
    view = rt.duplicate_beat("new", c, size=SIZE)
    d = view["beats"][2]["id"]
    assert view["beats"][2]["text"] == "she looks at the sea" and d not in (a, b, c)
    assert _ids(rt.move_beat("new", d, -1, size=SIZE)) == [a, d, c, b]
    assert _ids(rt.move_beat("new", a, 1, size=SIZE)) == [d, a, c, b]
    with pytest.raises(SubmissionRejected, match="already first"):
        rt.move_beat("new", d, -1, size=SIZE)
    with pytest.raises(SubmissionRejected, match="one place"):
        rt.move_beat("new", d, 2, size=SIZE)
    assert _ids(rt.delete_beat("new", c, size=SIZE)) == [d, a, b]
    with pytest.raises(KeyError):
        rt.update_beat("new", c, text="gone", size=SIZE)
    for n in range(5):
        rt.add_beat("new", text=f"beat {n}", size=SIZE)
    with pytest.raises(SubmissionRejected, match="at most 8"):
        rt.add_beat("new", text="one too many", size=SIZE)
    with pytest.raises(SubmissionRejected, match="no scene yet"):
        rt.storyboard_view("scene")  # the current scene's storyboard needs a scene
    assert rt.clear_storyboard("new", size=SIZE)["beats"] == []


def test_a_beats_keyframe_is_kept_by_the_storyboard_not_by_the_page(brig: BoardRig) -> None:
    rt = brig.runtime
    k = brig.upload()
    beat = rt.add_beat("new", text="she stands", keyframe=k, size=SIZE)["beats"][0]
    assert beat["keyframe"]["id"] == k and beat["keyframe_other_size"] is False
    # The slot lets a keyframe go when it is changed; while a beat holds it, it stays.
    assert rt.discard_keyframe(k) is False and (brig.keyframes_root / "drafts" / k).is_dir()
    rt.collect_media("timer")
    assert (brig.keyframes_root / "drafts" / k).is_dir()
    rt.update_beat("new", beat["id"], keyframe=None, size=SIZE)  # removed from the beat: W44, its history keeps it
    rt.collect_media("timer")
    assert (brig.keyframes_root / "drafts" / k).is_dir()
    rt.delete_beat("new", beat["id"], size=SIZE)  # the beat goes; its pictures go at the next change (no Undo then)
    rt.add_beat("new", text="another", size=SIZE)
    rt.collect_media("timer")
    assert not (brig.keyframes_root / "drafts" / k).exists()
    with pytest.raises(SubmissionRejected):
        rt.add_beat("new", text="x", keyframe="k_000000000000", size=SIZE)


# --- persistence and migration 26 ----------------------------------------------------------------------------------


def test_a_storyboard_and_its_pictures_survive_a_restart(tmp_path: Path) -> None:
    rig = BoardRig(tmp_path, persistent=True)
    rt = rig.start()
    rt.set_storyboard_start(size=SIZE, image=rig.real)
    k = rig.upload((200, 40, 40))
    rt.add_beat("new", text="she stands", keyframe=k, size=SIZE)
    before = rt.storyboard_view("new", size=SIZE)
    rt.close()
    rt = rig.start()  # a launch: the collector runs at startup; the storyboard's pictures stay
    try:
        after = rt.storyboard_view("new", size=SIZE)
        assert after["beats"][0]["keyframe"]["id"] == k and after["start"]["id"] == before["start"]["id"]
        assert after["beats"][0]["text"] == "she stands" and after["can_render"] is True
        assert (rig.keyframes_root / "drafts" / k).is_dir()
        assert (rig.keyframes_root / "drafts" / before["start"]["id"]).is_dir()
        assert after["start"]["source"] == kf.START
    finally:
        rt.close()


def test_migration_26_adds_the_storyboards_and_keeps_earlier_history(tmp_path: Path) -> None:
    rig = BoardRig(tmp_path, persistent=True)
    rt = rig.start()
    opening = rig.published(rt.submit_seed(rig.image, SEED))
    rt.close()
    conn = sqlite3.connect(rig.db, isolation_level=None)
    for statement in UNDO_V26:  # the database as W41 left it (schema 25)
        conn.execute(statement)
    conn.close()
    store = SqliteSceneStore.open(rig.db, MediaRoots.of(rig.media))
    try:
        assert store.migration.from_version == 25 and store.migration.applied == (26,)
        assert store.schema_version() == SCHEMA_VERSION == 26
        assert store.load_record(opening.revision).status is Phase.PUBLISHED  # earlier history reads as it was
        assert store.storyboards() == [] and store.load_storyboard("new") is None
        store.save_storyboard("scene:7", 7, {"version": 1, "start": None, "beats": []})
        assert store.load_storyboard("scene:7")["beats"] == []
        with pytest.raises(sqlite3.IntegrityError):
            store.save_storyboard("elsewhere", None, {})
    finally:
        store.close()


# --- rendering: the new scene's Render all, the enqueue order -------------------------------------------------------


def test_the_new_scenes_render_all_opens_the_scene_and_queues_the_beats_in_order(brig: BoardRig) -> None:
    rt = brig.runtime
    rt.set_storyboard_start(size=SIZE, image=brig.real)
    k1, k2 = brig.upload((200, 40, 40)), brig.upload((40, 200, 40))
    rt.add_beat("new", text="sits on the rock", keyframe=k1, size=SIZE)
    rt.add_beat("new", text="stands up", keyframe=k2, size=SIZE)
    rt.add_beat("new", text="walks away", size=SIZE)  # no keyframe: it renders freely
    gate = brig.renderer.gates["seeded_opening"] = threading.Event()
    opening, view = _start_new_scene(rt)
    assert view["scope"] == "scene" and view["key"] == f"scene:{rt.snapshot().epoch}"
    states = [b["state"] for b in view["beats"]]
    assert states[0] in ("queued", "rendering") and states[1:] == ["queued", "queued"] and len(view["queued"]) == 3
    assert view["beats"][0]["revision"] == opening and view["beats"][0]["opening"] is True
    assert rt.storyboard_view("new", size=SIZE)["beats"] == []  # the new scene's storyboard became the scene's
    gate.set()
    records = [brig.published(r) for r in view["queued"]]
    assert records[0].kind is RevisionKind.SEEDED_OPENING and records[0].keyframe["draft"] == k1
    assert [r.instruction for r in records] == ["sits on the rock", "stands up", "walks away"]
    assert records[1].keyframe["draft"] == k2 and records[2].keyframe is None
    assert [r.recipe.get(RECORD_KEY, {}).get("guided") for r in records] == [True, True, None]
    assert records[1].part is None  # a beat is never split
    prompts = [brig.request(r.revision).prompt for r in records]
    assert prompts == ["She sits on the rock.", "She stands up.", "She walks away."]
    done = rt.storyboard_view("scene")
    assert [b["state"] for b in done["beats"]] == ["done", "done", "done"]
    assert done["beats"][1]["segment"] == records[1].result.bundle_id and done["render_all"] == []
    assert sb.NO_REDO_CASCADE in done["redo_note"]


def test_render_from_here_and_edits_and_removals_while_beats_wait(brig: BoardRig) -> None:
    rt = brig.runtime
    brig.published(rt.submit_seed(brig.image, SEED))
    k = brig.upload((30, 30, 200), opening=False)
    ids = [rt.add_beat("scene", text=t)["beats"][-1]["id"] for t in ("turns", "waves", "sits down", "smiles")]
    rt.update_beat("scene", ids[1], keyframe=k)
    gate = brig.renderer.gates["continuation"] = threading.Event()
    view = rt.render_storyboard(start=ids[1])  # Render from here: beats 2-4 (beat 1 stays a draft)
    assert [b["state"] for b in view["beats"]] == ["draft", "queued", "queued", "queued"]
    rt.wait_until(lambda s: s.active is not None, TIMEOUT)  # beat 2 renders, held at the gate
    view = rt.storyboard_view("scene")
    assert view["beats"][1]["state"] == "rendering"
    with pytest.raises(SubmissionRejected, match="being made"):
        rt.update_beat("scene", ids[1], text="waves twice")
    with pytest.raises(SubmissionRejected, match="being made"):
        rt.delete_beat("scene", ids[1])
    with pytest.raises(SubmissionRejected, match="keeps its place"):
        rt.move_beat("scene", ids[2], 1)
    # Beat 3 waits: edited, it is made anew in its place in line (before beat 4).
    old = view["beats"][2]["revision"]
    view = rt.update_beat("scene", ids[2], text="sits down slowly", keyframe=k)
    new = view["beats"][2]["revision"]
    assert new != old and view["beats"][2]["state"] == "queued"
    snap = rt.snapshot()
    assert snap.record(old).status is Phase.REMOVED and snap.record(old).queue["edited_by"] == new
    assert list((snap.pending_revision, *snap.queued_revisions)) == [new, view["beats"][3]["revision"]]
    # Beat 4 is taken out (of the storyboard and the queue).
    removed = view["beats"][3]["revision"]
    view = rt.delete_beat("scene", ids[3])
    assert len(view["beats"]) == 3 and rt.snapshot().record(removed).status is Phase.REMOVED
    with pytest.raises(SubmissionRejected, match="on its way to the video model"):
        rt.clear_storyboard("scene")
    gate.set()
    made = [brig.published(view["beats"][i]["revision"]) for i in (1, 2)]
    assert [r.instruction for r in made] == ["waves", "sits down slowly"] and made[1].keyframe["draft"] == k
    order = [r.prompt for r in brig.renderer.requests if r.mode == "continuation"]
    assert order == ["She waves.", "She sits down slowly."]
    # Render all now sends the draft (beat 1) only; a done beat is not made again by Render all.
    view = rt.render_storyboard()
    assert len(view["queued"]) == 1 and brig.published(view["queued"][0]).instruction == "turns"
    with pytest.raises(SubmissionRejected, match="nothing to send: every beat.s video is made"):
        rt.render_storyboard()
    # A done beat cannot be changed (duplicate it), and Render from here makes it again as a new segment.
    with pytest.raises(SubmissionRejected, match="duplicate it"):
        rt.update_beat("scene", ids[0], text="turns around")
    again = rt.render_storyboard(start=ids[2])
    assert len(again["queued"]) == 1 and brig.published(again["queued"][0]).instruction == "sits down slowly"


def test_a_beat_left_out_of_the_queue_is_a_draft_again_and_beats_need_words(brig: BoardRig) -> None:
    rt = brig.runtime
    brig.published(rt.submit_seed(brig.image, SEED))
    gate = brig.renderer.gates["continuation"] = threading.Event()
    blocker = rt.submit_instruction("looks around")  # renders, held: the beats wait behind it
    rt.wait_until(lambda s: s.active is not None, TIMEOUT)
    a = rt.add_beat("scene", text="")["beats"][0]["id"]
    with pytest.raises(SubmissionRejected, match="no words"):
        rt.render_storyboard()
    rt.update_beat("scene", a, text="nods")
    rt.add_beat("scene", text="claps")
    view = rt.render_storyboard()
    assert [b["state"] for b in view["beats"]] == ["queued", "queued"]
    rt.clear_queue("stop")  # Stop: the queue's own control
    view = rt.storyboard_view("scene")
    assert [b["state"] for b in view["beats"]] == ["draft", "draft"]
    assert view["beats"][0]["note"] == "Stopped before its video was made." and len(view["render_all"]) == 2
    gate.set()
    brig.published(blocker)


# --- the default edit source and the approximate preview -----------------------------------------------------------


def test_the_default_edit_source_is_the_previous_keyframe_else_the_start(brig: BoardRig) -> None:
    rt = brig.runtime
    rt.set_storyboard_start(size=SIZE, image=brig.real)
    k1 = brig.upload((200, 40, 40))
    rt.add_beat("new", text="sits", keyframe=k1, size=SIZE)
    rt.add_beat("new", text="stands", size=SIZE)
    view = rt.add_beat("new", text="walks", size=SIZE)
    start = view["start"]["id"]
    first, second, third = view["beats"]
    assert first["edit_default"] == "start" and first["edit_sources"] == [
        {"id": "start", "base": "keyframe", "keyframe": start, "label": "The starting picture"}]
    assert second["edit_default"] == f"keyframe:{k1}" and [s["id"] for s in second["edit_sources"]] == [
        f"keyframe:{k1}", "start"]
    assert third["edit_default"] == f"keyframe:{k1}"  # the nearest earlier keyframe (beat 2 has none)
    # The preview: beat 1 from the real start (the starting picture); later beats from the keyframe before them.
    assert first["preview_from"] == {"from_keyframe": start, "approximate": False, "label": "the starting picture"}
    assert second["preview_from"] == {"from_keyframe": k1, "approximate": True, "label": "beat 1's end picture"}
    # An edit of beat 2 from beat 1's keyframe, as the page sends it by default.
    made = _edit(rt, "keyframe", "she stands by the rock", keyframe=k1, opening=True, size=SIZE)
    assert made["made"]["base"]["sha256"] == rt.keyframe(k1)["sha256"]
    # The current scene's storyboard: the first beat edits the scene's last frame by default.
    brig.published(rt.submit_seed(brig.image, SEED))
    scene = rt.add_beat("scene", text="turns")["beats"][0]
    assert scene["edit_default"] == "last" and [s["id"] for s in scene["edit_sources"]] == ["last", "start", "frame"]
    assert scene["preview_from"] == {"from_keyframe": None, "approximate": False, "label": "the scene's last frame"}


def test_an_approximate_preview_renders_from_the_previous_keyframe(brig: BoardRig) -> None:
    rt = brig.runtime
    brig.published(rt.submit_seed(brig.image, SEED))
    k = brig.upload((10, 120, 200), opening=False)
    job = rt.start_keyframe_preview("she walks to the window", from_keyframe=k)
    done = rt.wait_keyframe_job(job["id"], TIMEOUT)
    assert done["state"] == "done", done
    assert done["approximate"] is True and done["result"]["approximate"] is True
    assert "Approximate" in done["result"]["approximate_note"]
    request = brig.renderer.requests[-1]
    assert request.mode == "seeded_opening" and request.prefix is None  # an image-to-video render from the keyframe
    assert Path(request.conditioning[0].path).resolve() == (brig.keyframes_root / "drafts" / k / kf.FILE).resolve()
    assert request.revision == 0 and not any(r.revision == 0 for r in rt.snapshot().records)  # never published
    with pytest.raises(SubmissionRejected):
        rt.start_keyframe_preview("x", from_keyframe="k_000000000000")


def test_an_edit_can_start_from_a_frame_of_a_published_segment(brig: BoardRig) -> None:
    rt = brig.runtime
    brig.published(rt.submit_seed(brig.image, SEED))
    segment = brig.published(rt.submit_instruction("waves")).result.bundle_id
    made = _edit(rt, "frame", "she stands", segment=segment, segment_frame=12)
    assert brig.media.frames[-1][1] == 12 and made["made"]["base"]["kind"] == "frame"
    with pytest.raises(SubmissionRejected, match="not a published segment"):
        rt.start_keyframe_edit("frame", "x", segment="e0099-r000001-action", segment_frame=0)


# --- the suggestion -------------------------------------------------------------------------------------------------


def test_suggest_the_movement_reads_the_previous_keyframe_and_this_one(brig: BoardRig) -> None:
    rt = brig.runtime
    rt.set_storyboard_start(size=SIZE, image=brig.real)
    k1, k2 = brig.upload((200, 40, 40)), brig.upload((40, 200, 40))
    a = rt.add_beat("new", text="", keyframe=k1, size=SIZE)["beats"][0]["id"]
    b = rt.add_beat("new", text="", keyframe=k2, size=SIZE)["beats"][1]["id"]
    c = rt.add_beat("new", text="", size=SIZE)["beats"][2]["id"]
    out = rt.suggest_movement("new", b, size=SIZE)
    assert out["text"] == "She gets up and walks to the window." and out["from"] == "beat 1's end picture"
    start, end = brig.director.suggested[-1]
    assert start.parent.name == k1 and end.parent.name == k2
    first = rt.suggest_movement("new", a, size=SIZE)  # beat 1: from the starting picture
    assert first["from"] == "the starting picture"
    assert brig.director.suggested[-1][0].parent.name == rt.storyboard_view("new", size=SIZE)["start"]["id"]
    with pytest.raises(SubmissionRejected, match="end picture first"):
        rt.suggest_movement("new", c, size=SIZE)
    # A suggestion never changes the beat (the Owner edits or accepts it).
    assert rt.storyboard_view("new", size=SIZE)["beats"][1]["text"] == ""
    cannot = DirectorCannot()  # W46a: a director that declares it cannot suggest the movement
    cannot.current_prompt_sha = brig.director.current_prompt_sha  # type: ignore[attr-defined]
    rt.director = cannot
    with pytest.raises(SubmissionRejected, match="cannot suggest"):
        rt.suggest_movement("new", b, size=SIZE)


def test_the_movement_request_through_the_director(tmp_path: Path) -> None:
    from i_am_the_director_now.steering import movement
    from i_am_the_director_now.steering.director import Director
    from i_am_the_director_now.steering.prompt_loader import PromptLoader
    from i_am_the_director_now.settings import Settings

    request = movement.MovementRequest.load(Settings(repo_root=Path(__file__).parents[2]).default_movement_prompt)
    assert "last frame" in request.text and "Never name anyone" in request.text
    sent = []

    class Transport:
        def chat(self, payload, timeout_s):  # noqa: ANN001, ANN201
            sent.append(payload)
            return SimpleNamespace(content="She rises and steps toward the camera.", finish_reason="stop")

    prompt = tmp_path / "system.md"
    prompt.write_text("You direct.", encoding="utf-8")
    a, b = _picture(tmp_path / "a.png"), _picture(tmp_path / "b.png", color=(1, 2, 3))
    director = Director(Transport(), PromptLoader(prompt, None), "director@x", movement=request)
    result = director.suggest_movement(a, b)
    assert result.text == "She rises and steps toward the camera." and result.failure is None
    user = sent[-1]["messages"][1]["content"]
    assert [p["type"] for p in user] == ["image_url", "image_url", "text"] and sent[-1]["messages"][0]["content"] == request.text
    none = Director(Transport(), PromptLoader(prompt, None), "director@x").suggest_movement(a, b)
    assert none.text is None and "no movement request" in none.failure


# --- the tips setting -----------------------------------------------------------------------------------------------


def test_show_tips_is_on_by_default_and_kept(tmp_path: Path) -> None:
    rig = BoardRig(tmp_path, persistent=True)
    rt = rig.start()
    assert rt.tips_view() == {"shown": True, "default": True}
    assert rt.set_tips(False)["shown"] is False
    with pytest.raises(SubmissionRejected):
        rt.set_tips("no")  # type: ignore[arg-type]
    rt.close()
    rt = rig.start()
    try:
        assert rt.tips_view()["shown"] is False
    finally:
        rt.close()


# --- the API --------------------------------------------------------------------------------------------------------


def test_the_api_builds_a_new_scene_storyboard_and_renders_it(tmp_path: Path) -> None:
    from .test_api import BASE, Rig, _jpeg

    class ApiRig(Rig):
        def factory(self, settings):  # noqa: ANN001, ANN202
            runtime = super().factory(settings)
            runtime.stills = FakeStills()
            return runtime

    rig = ApiRig(tmp_path)
    rig.director = BoardDirector()
    with TestClient(rig.app(web_dist=rig.settings.repo_root / "no-dist"), base_url=BASE) as c:
        assert c.get("/").status_code == 200
        assert c.get("/api/storyboard", params={"scope": "new"}).json()["beats"] == []
        assert c.get("/api/storyboard", params={"scope": "scene"}).status_code == 409  # no scene yet
        assert c.get("/api/storyboard", params={"scope": "other"}).status_code == 422
        start = c.put("/api/storyboard/start", files={"image": ("photo.png", _png(), "image/png")})
        assert start.status_code == 200, start.text
        assert start.json()["start"]["source"] == "start" and c.get(start.json()["start"]["url"]).status_code == 200
        keys = []
        for color in ((200, 30, 30), (30, 200, 30)):
            up = c.post("/api/keyframes/upload", files={"image": ("k.png", _png(color=color), "image/png"),
                                                        "opening": (None, "true")})  # fmt: skip
            keys.append(up.json()["id"])
        ids = []
        for text, key in (("sits on the rock", keys[0]), ("stands up", keys[1]), ("walks away", None)):
            view = c.post("/api/storyboard/beats", json={"scope": "new", "text": text, "keyframe": key})
            assert view.status_code == 200, view.text
            ids.append(view.json()["beats"][-1]["id"])
        patched = c.patch(f"/api/storyboard/beats/{ids[2]}", json={"scope": "new", "text": "walks to the sea"})
        assert patched.json()["beats"][2]["text"] == "walks to the sea"
        assert c.patch(f"/api/storyboard/beats/{ids[2]}", json={"scope": "new"}).status_code == 422
        dup = c.post(f"/api/storyboard/beats/{ids[2]}/duplicate", json={"scope": "new"}).json()
        moved = c.post(f"/api/storyboard/beats/{dup['beats'][3]['id']}/move", json={"scope": "new", "delta": -1})
        assert moved.json()["beats"][2]["id"] == dup["beats"][3]["id"]
        gone = c.post(f"/api/storyboard/beats/{dup['beats'][3]['id']}/delete", json={"scope": "new"}).json()
        assert [b["id"] for b in gone["beats"]] == ids
        suggestion = c.post(f"/api/storyboard/beats/{ids[1]}/suggest", json={"scope": "new"})
        assert suggestion.status_code == 200 and suggestion.json()["text"], suggestion.text
        assert c.post("/api/storyboard/beats/nope/delete", json={"scope": "new"}).status_code == 404
        assert c.post("/api/seed", files={"storyboard": (None, "new"), "seed_prompt": (None, "x")}).status_code == 422
        seeded = c.post("/api/seed", files={"storyboard": (None, "new")})
        assert seeded.status_code == 202, seeded.text
        board = seeded.json()["storyboard"]
        assert board["scope"] == "scene" and len(board["queued"]) == 3
        records = [rig.wait_published(r) for r in board["queued"]]
        assert [r.instruction for r in records] == ["sits on the rock", "stands up", "walks to the sea"]
        scene = c.get("/api/storyboard", params={"scope": "scene"}).json()
        assert [b["state"] for b in scene["beats"]] == ["done"] * 3
        # The current scene's storyboard: a beat, Render all.
        added = c.post("/api/storyboard/beats", json={"scope": "scene", "text": "waves"}).json()
        sent = c.post("/api/storyboard/render", json={"direct": True})
        assert sent.status_code == 202, sent.text
        assert sent.json()["queue"] is not None and len(sent.json()["queued"]) == 1
        made = rig.wait_published(sent.json()["queued"][0])
        assert made.instruction == "waves" and made.direction_mode == "direct"
        assert c.post("/api/storyboard/render", json={}).status_code == 409  # nothing left to render
        assert c.post("/api/storyboard/render", json={"start": added["beats"][-1]["id"][:-1]}).status_code == 422
        # Show tips.
        assert c.get("/api/settings/tips").json()["shown"] is True
        assert c.put("/api/settings/tips", json={"shown": False}).json()["shown"] is False
        assert c.get("/api/settings/tips").json()["shown"] is False
        assert c.put("/api/settings/tips", json={"shown": "no"}).status_code == 422
        assert c.post("/api/storyboard/clear", json={"scope": "scene"}).json()["beats"] == []
        assert _jpeg  # (the shared helpers)


# --- a preview of the next scene renders on the models that scene starts on ----------------------------------------


def test_a_preview_of_the_next_scene_renders_on_the_models_it_starts_on(tmp_path: Path, monkeypatch) -> None:
    """Found by the W42 smoke: an opening preview made after the plain LoRAs were switched off rendered with them (on
    the launch's bundle), while the scene itself starts on the picks. With no live scene the picks are adopted for the
    preview, exactly as the scene start adopts them."""
    from .test_lora_strength import StrengthRig
    from .test_models_video_choices import owner as owner_fixture

    site = owner_fixture.__wrapped__(tmp_path / "site", monkeypatch)
    rig = StrengthRig(tmp_path / "rig", site)
    rt = rig.start()
    try:
        launch = rt.snapshot().gpu_bundle_id
        for name in ("driftwood", "sunbeam-2-base"):
            rt.set_model_pick(f"lora-on:ltx-2.5:{name}", "off")
        assert rt.snapshot().gpu_bundle_id == launch  # picks wait for the next scene start
        job = rt.start_keyframe_preview("she waves", direct=True, opening=True, size=SIZE, image=rig.image)
        done = rt.wait_keyframe_job(job["id"], TIMEOUT)
        assert done["state"] == "done", done
        bundle = done["result"]["bundle"]
        assert bundle != launch and rt.snapshot().gpu_bundle_id == bundle
        opening = rig.wait_published(rt.submit_seed(rig.image, "she waves", direct=True, size=SIZE))
        assert opening.gpu_bundle_id == bundle  # the scene starts on the same models the preview showed
    finally:
        rt.close()
