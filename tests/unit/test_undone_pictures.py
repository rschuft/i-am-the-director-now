"""W86 (ADR 0033, slice 3): a prepared picture is workable or undone, by lineage, computed when the view is built.

Undone: asked for and never finished; its own file missing, changed or of another size; or made from a picture (or a
segment's frame) that is gone, down the chain. One action makes it again (Remake: a new seed, the image model chosen
now); nothing starts by itself. Make the video names the beats whose end picture is undone (ruling C1): the user goes
back to remake them, or goes on and they are made without one, exactly as a beat that never had one.

The pure rule is tested on plain rows; the runtime tests drive the real coordinator and :class:`SceneRuntime` with the
storyboard picture rig (fake director, renderer, media and image editor: real pictures, no GPU, no image model).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

import i_am_the_director_now.domain.storyboard as sb
from i_am_the_director_now.domain.coordinator import SubmissionRejected
from i_am_the_director_now.inference.protocol import encode

from .test_keyframes import SIZE, _edit, _picture
from .test_scene_runtime import TIMEOUT
from .test_storyboard import _start_new_scene
from .test_storyboard_pictures import PictureRig, _beat, _made

SITS = "she sits down"


@pytest.fixture
def prig(tmp_path):  # noqa: ANN001, ANN201
    rig = PictureRig(tmp_path)
    rig.start()
    yield rig
    rig.runtime.close()
    assert rig.runtime.faults == []


def _row(*beats: dict, start: str | None = "s_start") -> dict:
    board = sb.empty()
    board["start"] = None if start is None else {"draft": start}
    board["beats"] = list(beats)
    return board


def _with(keyframe: str | None, made_from: str | None = None, segment: str | None = None, **extra) -> dict:  # noqa: ANN003
    b = sb.beat("words")
    if keyframe is not None:
        sb.set_picture(b, keyframe, made_from, segment)
    b.update(extra)
    return b


def _undone(board: dict, bad: set[str] = frozenset(), **kw) -> dict:  # noqa: ANN003
    return sb.undone(board, lambda draft: draft not in bad, **kw)


# --- the rule itself (pure) -----------------------------------------------------------------------------------------


def test_the_lineage_rule_follows_each_picture_down_its_chain() -> None:
    one = _with("k_1", "s_start")
    two = _with("k_2", "k_1")
    three = _with("k_3")  # an upload: no source
    board = _row(one, two, three)
    assert _undone(board) == {"beats": {one["id"]: None, two["id"]: None, three["id"]: None}, "start": None,
                              "place": {"keyframe": None, "result": None, "request": None}}  # fmt: skip
    # Its own file: missing, changed or of another size (``file_ok`` says which verify).
    assert _undone(board, {"k_3"})["beats"][three["id"]] == sb.FILE
    # A source that is no longer held: the starting picture replaced, down the chain.
    board["start"] = {"draft": "s_other"}
    lineage = _undone(board)
    assert [lineage["beats"][b["id"]] for b in (one, two, three)] == [sb.SOURCE, sb.SOURCE, None]
    # A source held but undone itself (its file): the picture made from it is undone too.
    board["start"] = {"draft": "s_start"}
    lineage = _undone(board, {"k_1"})
    assert [lineage["beats"][b["id"]] for b in (one, two)] == [sb.FILE, sb.SOURCE]
    # A source only replaced (still in its beat's history) is not deleted: W44's mark, not undone.
    sb.set_picture(one, "k_1b", "s_start")
    assert _undone(board)["beats"][two["id"]] is None


def test_a_segment_source_counts_as_deleted_when_the_scene_no_longer_has_it() -> None:
    one = _with("k_1", segment="seg_2")
    two = _with("k_2", "k_1")
    old = _with("k_0")  # an older picture without its segment recorded: untracked
    board = _row(one, two, old, start=None)
    assert set(_undone(board, segments={"seg_1", "seg_2"})["beats"].values()) == {None}
    lineage = _undone(board, segments={"seg_1"})
    assert [lineage["beats"][b["id"]] for b in (one, two, old)] == [sb.SOURCE, sb.SOURCE, None]
    assert _undone(board, segments=None)["beats"][one["id"]] is None  # the next new scene's row: no segments


def test_asked_and_never_finished_is_undone_unless_it_is_being_made_or_a_usable_picture_stays() -> None:
    waiting = _with(None, asked=True)
    kept = _with("k_1", asked=True)  # a newer request that did not finish keeps the usable picture
    board = _row(waiting, kept)
    lineage = _undone(board)
    assert lineage["beats"] == {waiting["id"]: sb.UNFINISHED, kept["id"]: None}
    assert _undone(board, pending={waiting["id"]})["beats"][waiting["id"]] is None
    # The end-picture place: its request, unless it still runs or a picture is there.
    sb.set_place(board, {"keyframe": None, "result": None, "asked": {"base": "last", "description": "x", "job": None}})
    assert _undone(board)["place"] == {"keyframe": None, "result": None, "request": sb.UNFINISHED}
    assert _undone(board, place_running=True)["place"]["request"] is None
    sb.set_place(board, {"keyframe": "k_9", "result": None, "asked": {"base": "last", "description": "x"}})
    assert _undone(board)["place"] == {"keyframe": None, "result": None, "request": None}
    assert _undone(board, {"k_9"})["place"]["keyframe"] == sb.FILE


def test_the_rule_stops_at_a_loop_in_the_records_and_reads_the_deleted_beat_too() -> None:
    one = _with("k_1", "k_2")
    two = _with("k_2", "k_1")
    board = _row(one, two)
    assert set(_undone(board)["beats"].values()) == {None}
    gone = _with("k_7", "s_start")
    board["deleted"] = {"beat": gone, "index": 3}
    three = _with("k_8", "k_7")  # made from the deleted beat's picture, which Undo can bring back
    board["beats"].append(three)
    assert _undone(board)["beats"][three["id"]] is None
    board["start"] = {"draft": "s_other"}
    assert _undone(board)["beats"][three["id"]] == sb.SOURCE


# --- through the runtime -------------------------------------------------------------------------------------------


def _stored(rt, scope: str) -> dict:  # noqa: ANN001
    """The storyboard row as it is saved (never what a view computes)."""
    with rt._boards:  # noqa: SLF001
        return rt._board(rt._board_key(scope)[0])  # noqa: SLF001


def _scene_with_two_segments(rig: PictureRig):  # noqa: ANN202
    rt = rig.runtime
    opening = rig.published(rt.submit_seed(rig.image, "she waves"))
    second = rig.published(rt.submit_instruction("she stands up"))
    return opening, second


def test_deleting_the_last_segment_leaves_the_chain_made_from_it_undone_and_remake_makes_it_again(prig) -> None:  # noqa: ANN001
    rt = prig.runtime
    opening, second = _scene_with_two_segments(prig)
    a = rt.add_beat("scene", text=SITS)["beats"][0]["id"]
    b = rt.add_beat("scene", text="she looks up")["beats"][1]["id"]
    view = _made(rt, "scene", a)
    first = _beat(view, 0)["keyframe"]
    assert _stored(rt, "scene")["beats"][0]["pictures"][0]["segment"] == second.result.bundle_id
    view = _made(rt, "scene", b)
    assert [_beat(view, i)["undone"] for i in (0, 1)] == [None, None]
    rt.delete("segment", epoch=opening.epoch, slot=second.revision)
    rt.wait_reclaimed()
    view = rt.storyboard_view("scene")
    assert [_beat(view, i)["undone"] for i in (0, 1)] == ["source", "source"]
    assert [_beat(view, i)["stale"] for i in (0, 1)] == [None, None]
    # What beat 2 starts from skips the undone picture (T8): the scene's last frame now.
    assert _beat(view, 1)["starts_from"]["label"] == "the scene's last frame"
    # Remake beat 1: from what it starts from now, with a new seed; beat 2 stays undone until it is remade too.
    jobs = len(prig.stills.jobs)
    view = _made(rt, "scene", a, again=True)
    remade = _beat(view, 0)["keyframe"]
    assert len(prig.stills.jobs) == jobs + 1 and remade["id"] != first["id"]
    assert remade["made"]["seed"] != first["made"]["seed"]
    assert prig.stills.jobs[-1][0].reference == str(Path(rt.snapshot().head_anchor.path).resolve())
    assert [_beat(view, i)["undone"] for i in (0, 1)] == [None, "source"]
    view = _made(rt, "scene", b, again=True)
    assert [_beat(view, i)["undone"] for i in (0, 1)] == [None, None]


def test_replacing_the_kept_starting_picture_makes_the_beats_made_from_it_undone(prig) -> None:  # noqa: ANN001
    rt = prig.runtime
    made = {"mode": "generate", "text": "a red barn in snow", "seed": 7, "attempt": 0}
    rt.keep_start_image(_picture(prig.images / "made.png", SIZE), made, SIZE, "start_0000000000000001")
    a = rt.add_beat("new", text="she walks to the barn", size=SIZE)["beats"][0]["id"]
    assert _beat(_made(rt, "new", a), 0)["undone"] is None
    view = rt.keep_start_image(_picture(prig.images / "again.png", SIZE, (9, 99, 9)), {**made, "attempt": 1}, SIZE,
                               "start_0000000000000002")  # fmt: skip
    assert _beat(view, 0)["undone"] == "source" and view["start"]["undone"] is None


def test_an_ends_on_the_user_wrote_is_kept_when_the_picture_is_made_again_after_a_failure(prig) -> None:  # noqa: ANN001
    rt = prig.runtime
    rt.set_storyboard_start(size=SIZE, image=prig.real)
    a = rt.add_beat("new", text="she waves", size=SIZE)["beats"][0]["id"]
    prig.stills.raise_ = RuntimeError("the image model stopped")
    rt.make_beat_picture("new", a, end="she has one hand raised high", size=SIZE)
    assert rt.wait_beat_picture(a, TIMEOUT)["state"] == "failed"
    prig.stills.raise_ = None
    asked = len(prig.director.described)
    view = _made(rt, "new", a)  # the card's Make the end picture (not Try again)
    beat = _beat(view, 0)
    assert len(prig.director.described) == asked  # the director did not rewrite it
    assert beat["end"]["origin"] == "user" and beat["keyframe"]["made"]["description"] == "she has one hand raised high"
    # Words changed since: the director writes it for the new words.
    rt.update_beat("new", a, text="she waves both hands", size=SIZE)
    _made(rt, "new", a)
    assert len(prig.director.described) == asked + 1


def test_an_unfinished_picture_shows_as_undone_and_nothing_starts_by_itself(tmp_path: Path) -> None:
    rig = PictureRig(tmp_path, persistent=True)
    rt = rig.start()
    try:
        rig.published(rt.submit_seed(rig.image, "she waves"))
        a = rt.add_beat("scene", text=SITS)["beats"][0]["id"]
        rig.stills.raise_ = RuntimeError("the image model stopped")
        rt.make_beat_picture("scene", a)
        assert rt.wait_beat_picture(a, TIMEOUT)["state"] == "failed"
        job = rt.start_keyframe_edit("last", "she stands by the window")
        assert rt.wait_keyframe_job(job["id"], TIMEOUT)["state"] == "failed"
        rig.stills.raise_ = None
        assert _beat(rt.storyboard_view("scene"), 0)["undone"] == "unfinished"
        assert rt.end_picture_view("scene")["undone"]["request"] == "unfinished"
        epoch = rt.snapshot().epoch
        other = rig.published(rt.submit_seed(rig.image, "she sits"))
    finally:
        rt.close()
    rt = rig.start()
    try:
        before = (len(rig.stills.jobs), len(rig.director.described), list(rt.prepared))
        rt.continue_scene(epoch)  # back to it after a restart; panels and views read
        view = rt.storyboard_view("scene")
        place = rt.end_picture_view("scene")
        rt.keyframes_view()
        rt.continue_scene(other.epoch)
        rt.continue_scene(epoch)
        rt.wait_prepared(TIMEOUT)
        assert _beat(view, 0)["undone"] == "unfinished" and _beat(view, 0)["picture"] is None
        assert place["undone"]["request"] == "unfinished" and place["asked"]["description"] == "she stands by the window"
        assert (len(rig.stills.jobs), len(rig.director.described), list(rt.prepared)) == before  # nothing started
        assert not rt._keyframe_jobs and not rt._beat_pictures  # noqa: SLF001 - no edit and no picture request
    finally:
        rt.close()
    assert rt.faults == []


# --- C1: Make the video names the undone beats; going on makes them without one ------------------------------------


def _undone_beat(rig: PictureRig, text: str) -> str:
    """A scene with a beat whose end picture is undone (its own file is gone)."""
    rt = rig.runtime
    rig.published(rt.submit_seed(rig.image, "she waves"))
    a = rt.add_beat("scene", text=text)["beats"][0]["id"]
    draft = _beat(_made(rt, "scene", a), 0)["keyframe"]["id"]
    (rig.keyframes_root / "drafts" / draft / "keyframe.png").unlink()
    return a


def test_make_the_video_names_an_undone_beat_and_going_on_makes_it_without_its_picture(prig) -> None:  # noqa: ANN001
    rt = prig.runtime
    a = _undone_beat(prig, SITS)
    b = rt.add_beat("scene", text="she looks up")["beats"][1]["id"]
    view = rt.storyboard_view("scene")
    assert _beat(view, 0)["undone"] == "file" and _beat(view, 1)["undone"] is None
    with pytest.raises(SubmissionRejected) as refused:
        rt.render_storyboard()
    assert str(refused.value) == ("beat 1's end picture's file is missing or changed: remake it, or make the video "
                                  "without it")  # fmt: skip
    assert rt.snapshot().queued_revisions == () and _beat(rt.storyboard_view("scene"), 0)["revision"] is None
    view = rt.render_storyboard(without_undone=True)
    records = [prig.published(r) for r in view["queued"]]
    assert [r.instruction for r in records] == [SITS, "she looks up"] and [r.keyframe for r in records] == [None, None]
    assert {a, b} == {x["id"] for x in rt.storyboard_view("scene")["beats"]}


def _requests(rig: PictureRig) -> list[str]:
    """The worker requests as sent, with what differs between two scenes and nothing else masked: the rig's folder, the
    scene's seed and its upload's random name."""
    roots = [str(rig.root), json.dumps(str(rig.root))[1:-1]]
    out = []
    for request in rig.renderer.requests:
        text = encode(request).decode("utf-8")
        for root in roots:
            text = text.replace(root, "ROOT")
        out.append(re.sub(r"upload_[0-9a-f]+", "UPLOAD", re.sub(r"\"seed\":\d+", "\"seed\":SEED", text)))
    return out


def test_a_beat_sent_without_its_undone_picture_asks_byte_for_byte_what_a_beat_that_never_had_one_asks(
        tmp_path: Path) -> None:  # fmt: skip
    said = []
    for name, undone in (("a", True), ("b", False)):
        rig = PictureRig(tmp_path / name)
        rt = rig.start()
        try:
            if undone:
                _undone_beat(rig, SITS)
            else:
                rig.published(rt.submit_seed(rig.image, "she waves"))
                rt.add_beat("scene", text=SITS)
            (revision,) = rt.render_storyboard(without_undone=undone)["queued"]
            rig.published(revision)
            said.append(_requests(rig))
        finally:
            rt.close()
    assert len(said[0]) == 2 and said[0] == said[1]
    assert said[0][1].count("SEED") == 1 and "UPLOAD" not in said[0][1]  # the beat's request: only its seed masked
    assert '"end_guide"' not in said[0][1] and "keyframes" not in said[0][1]


def test_a_new_scenes_storyboard_with_an_undone_beat_asks_first_and_starts_without_it(prig) -> None:  # noqa: ANN001
    rt = prig.runtime
    rt.set_storyboard_start(size=SIZE, image=prig.real)
    a = rt.add_beat("new", text="she gets up", size=SIZE)["beats"][0]["id"]
    draft = _beat(_made(rt, "new", a), 0)["keyframe"]["id"]
    (prig.keyframes_root / "drafts" / draft / "keyframe.png").unlink()
    with pytest.raises(SubmissionRejected, match="beat 1's end picture's file is missing or changed: remake it"):
        _start_new_scene(rt)
    revision, _ = _start_new_scene(rt, without_undone=True)
    record = prig.published(revision)
    assert record.instruction == "she gets up" and record.keyframe is None


# --- the bar's place: Remake re-sends its recorded edit ------------------------------------------------------------


def test_the_bars_undone_picture_is_remade_from_its_recorded_edit_with_a_new_seed(prig) -> None:  # noqa: ANN001
    rt = prig.runtime
    prig.published(rt.submit_seed(prig.image, "she waves"))
    made = _edit(rt, "last", "she stands by the window")
    (prig.keyframes_root / "drafts" / made["id"] / "keyframe.png").unlink()
    place = rt.end_picture_view("scene")
    assert place["result"] is None and place["undone"]["result"] == "file"
    asked = place["asked"]
    again = _edit(rt, asked["base"], asked["description"])  # what the bar's Remake sends
    assert again["made"]["seed"] != made["made"]["seed"] and again["made"]["description"] == "she stands by the window"
    place = rt.end_picture_view("scene")
    assert place["result"]["id"] == again["id"] and place["undone"] == {"keyframe": None, "result": None,
                                                                        "request": None}  # fmt: skip


# --- every open page hears that a picture's place changed -----------------------------------------------------------


def test_a_change_of_a_place_tells_every_page(prig) -> None:  # noqa: ANN001
    rt = prig.runtime
    prig.published(rt.submit_seed(prig.image, "she waves"))
    seq, mark = rt.pictures_seq, max((e.seq for e in rt.events_after(0)), default=0)
    made = _edit(rt, "last", "she stands by the window")
    rt.use_end_picture("scene", made["id"])
    rt.use_end_picture("scene", None)
    assert rt.pictures_seq >= seq + 3
    events = [e for e in rt.events_after(mark) if e.kind == "pictures.changed"]
    assert len(events) >= 3 and {e.data["scope"] for e in events} == {f"scene:{rt.snapshot().epoch}"}


# --- ADR 0033 and W87: a picture LoRA that changed is not a clear ---------------------------------------------------


def test_a_picture_made_before_its_actors_picture_lora_changed_stays_workable_without_a_note(prig) -> None:  # noqa: ANN001
    """As for changed model picks (ADR 0033), an actor's picture LoRA changing after a picture was made with it (another
    one bound, as a retraining binds it; its picture strength changed; none any more) is not a clear: the picture stays
    workable, its place and its beat show no note, and nothing is made again by itself. It holds by construction (the
    lineage reads the picture's own file and its source only); this test keeps it so."""
    from types import SimpleNamespace

    from i_am_the_director_now.imagegen import actor_loras
    from i_am_the_director_now.models import picks as model_picks

    from .test_picture_loras import ACTOR, seed_panel_cast, seed_rows

    rt = prig.runtime
    rows = seed_rows()
    cast = seed_panel_cast()
    cast.rows = SimpleNamespace(actors=lambda: rows)
    rt.cast = cast
    rt.set_storyboard_start(size=SIZE, image=prig.real)
    a = rt.add_beat("new", text="she waves", size=SIZE)["beats"][0]["id"]
    _made(rt, "new", a, cast=[ACTOR])  # a storyboard beat's end picture
    _edit(rt, "start", "she stands up", opening=True, image=prig.real, cast=[ACTOR])  # the opening's end picture
    assert [job.cast for job, _ in prig.stills.jobs[-2:]] == [
        (actor_loras.CastMember(ACTOR, "Ada Example", "ada-pic-1"),)] * 2  # both made with Ada's picture LoRA
    board, place = rt.storyboard_view("new", size=SIZE), rt.end_picture_view("new", size=SIZE)
    beat = _beat(board, 0)
    assert (beat["undone"], beat["stale"], beat["note"]) == (None, None, None)
    assert place["result"] is not None and place["undone"] == {"keyframe": None, "result": None, "request": None}
    made = len(prig.stills.jobs)

    def strength(value: str) -> None:
        rt.store.save_preferences({model_picks.PREFERENCE_KEY: {model_picks.picture_strength_key(ACTOR): value}})

    for change in (lambda: rows[0].update(image_lora_id="ada-pic-2"),  # retrained: another picture LoRA bound
                   lambda: strength("0.4"),  # its picture strength changed
                   lambda: rows[0].update(image_lora_id=None)):  # none any more
        change()
        assert rt.storyboard_view("new", size=SIZE) == board
        assert rt.end_picture_view("new", size=SIZE) == place
    assert len(prig.stills.jobs) == made  # nothing was made again
