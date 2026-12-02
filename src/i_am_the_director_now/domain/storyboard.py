"""Storyboards (post-S13 W42): the Owner's planned beats, made ahead and rendered in order.

The Owner, 2026-11-29: "we should be making keyframes using the image model until we have a storyboard and then letting
LTX start building" and "Build the storyboard". A **storyboard** is an ordered list of **beats**; a beat is a keyframe
direction (W41) prepared ahead of time: its movement words, the director setting it renders with and an optional end
keyframe (a keyframe draft, ``media/keyframes.py``, made by any of W41's four ways). A beat without a keyframe renders
freely, as any direction.

* **Where.** One storyboard per scene (scope ``scene:<epoch>``) and one for the next new scene (scope ``new``): the
  starting picture (a draft of its own, source ``start``, cut as the opening will be), then the beats; beat 1 of the
  new scene's storyboard is the opening's action and keyframe. A storyboard is a draft kept across restarts (the
  ``storyboards`` table, migration 26) until it is cleared or its scene is deleted.
* **Rendering.** Render all (and Render from here) sends the beats, in order, as directions into the existing
  direction queue (the new scene's: the opening first, through the starting-image submission); each beat's real start
  is the previous segment's last frame, as for any direction, and the director writes its prompt at render time from
  that frame, the keyframe and the words. A beat is one direction: it is never split into parts (the storyboard is
  where the user splits an action). A beat that waits can be edited or removed until it starts
  (:class:`~.types.QueuedDirectionEdited`; removal is the queue's own); Stop and Retry are the queue's controls.
* **States** follow the revision a beat went into the queue as (and its Retry or automatic re-run): draft (never sent,
  or sent and taken out of the queue / cleared by Stop), queued, rendering, done (a History segment) or failed.
* **End pictures (W44).** Confirming a beat's words makes its end picture (the keyframe) with the image model, from the
  picture the beat starts from, through the director's description of the moment the beat ends on (``end``: shown and
  editable; with the director off the words themselves). A beat keeps its last :data:`PICTURE_HISTORY` pictures
  (``pictures``: each with the picture it was made ``from``) and the user can step back to one; a picture made from an
  earlier beat's picture that has changed since is marked, never remade automatically. A deleted beat can be put back
  until the storyboard's next change (``deleted``).
* **Prepared pictures stay (W86, ADR 0033).** The row is the one durable home of a scene's prepared pictures: its
  starting picture, its beats' pictures and the end-picture place (:data:`PLACE`, the next direction's or the opening's
  end picture). They stay until the user removes them; leaving the scene, a restart or closing a panel removes nothing.

This module is pure (no I/O): the storyboard's JSON, the beat operations and the states.
"""

from __future__ import annotations

import re
import uuid
from collections.abc import Callable, Mapping
from typing import Any

from i_am_the_director_now.domain.types import NotFound, Phase
from i_am_the_director_now.domain.user_error import UserError

NEW = "new"  # the next new scene's storyboard
SCOPES = ("new", "scene")  # what the API names: the next new scene's, or the current scene's
MAX_BEATS = 8  # the direction queue's own room (coordinator MAX_WAITING_DIRECTIONS): a whole storyboard can wait
MAX_BEAT_TEXT = 2000  # a direction's bound (coordinator MAX_TEXT_CHARS)
VERSION = 1

DRAFT, QUEUED, RENDERING, DONE, FAILED = "draft", "queued", "rendering", "done", "failed"
STATES = (DRAFT, QUEUED, RENDERING, DONE, FAILED)
STATE_LABELS = {DRAFT: "Planned", QUEUED: "In the video queue", RENDERING: "Video being made", DONE: "Video made",
                FAILED: "Video failed"}  # fmt: skip
PICTURE_HISTORY = 5  # W44: the end pictures a beat keeps to step back to (the newest; the current one always)
# W44: who wrote a beat's end description: the director, the user (an edited "Ends on"), or the beat's own words (the
# director off, or it wrote nothing usable).
END_DIRECTOR, END_USER, END_WORDS = "director", "user", "words"
END_ORIGINS = (END_DIRECTOR, END_USER, END_WORDS)
_WAITING = frozenset({Phase.RECEIVED, Phase.QUEUED, Phase.DIRECTING, Phase.DIRECTED})
_MAKING = frozenset({Phase.RENDERING, Phase.PACKAGED, Phase.VALIDATED})
_BEAT_RE = re.compile(r"^b_[0-9a-f]{10}$")


class StoryboardRejected(UserError, ValueError):
    """A storyboard change that cannot be made (the page shows why; nothing changed)."""


def scene_scope(epoch: int) -> str:
    return f"scene:{int(epoch)}"


def new_beat_id() -> str:
    return f"b_{uuid.uuid4().hex[:10]}"


def is_beat_id(value: Any) -> bool:
    return isinstance(value, str) and bool(_BEAT_RE.match(value))


def empty() -> dict[str, Any]:
    return {"version": VERSION, "start": None, "beats": []}


def checked(board: Mapping[str, Any] | None) -> dict[str, Any]:
    """A saved storyboard as this build reads it (unknown keys kept; a malformed one reads as empty)."""
    if not isinstance(board, Mapping):
        return empty()
    beats = [dict(b) for b in board.get("beats") or () if isinstance(b, Mapping) and is_beat_id(b.get("id"))]
    return {**dict(board), "version": int(board.get("version") or VERSION), "start": board.get("start"),
            "beats": beats}  # fmt: skip


def beat(text: str = "", keyframe: str | None = None) -> dict[str, Any]:
    out = {"id": new_beat_id(), "text": checked_text(text), "keyframe": keyframe, "revision": None, "direct": None,
           "note": None, "end": None, "pictures": []}  # fmt: skip
    if keyframe is not None:
        set_picture(out, keyframe)
    return out


def checked_text(text: Any) -> str:
    if text is None:
        return ""
    if not isinstance(text, str):
        raise StoryboardRejected("a beat's words are text")
    if len(text) > MAX_BEAT_TEXT:
        raise StoryboardRejected(f"a beat's words are at most {MAX_BEAT_TEXT} characters")
    return text


def index_of(board: Mapping[str, Any], beat_id: str) -> int:
    for i, b in enumerate(board["beats"]):
        if b["id"] == beat_id:
            return i
    raise NotFound("no such beat")


# -- states ---------------------------------------------------------------------------------------------------


def current_record(lookup: Callable[[int], Any], revision: int | None) -> Any:
    """The record a beat's revision leads to now: the revision itself, or the Retry / automatic re-run / edit that made
    it again (followed to the newest)."""
    if revision is None:
        return None
    rec = lookup(int(revision))
    seen = {int(revision)}
    while rec is not None:
        queue = getattr(rec, "queue", None) or {}
        nxt = queue.get("retried_by") or queue.get("rerun_by") or queue.get("edited_by")
        if not isinstance(nxt, int) or nxt in seen:
            break
        seen.add(nxt)
        following = lookup(nxt)
        if following is None:
            break
        rec = following
    return rec


def state_of(rec: Any) -> tuple[str, str | None]:
    """A beat's state from its current record, and a note (why it is a draft again). A failed beat has no note here:
    what the page may say of its record's error is the caller's (``page_errors.stored_words``)."""
    if rec is None:
        return DRAFT, None
    status = rec.status
    if status in _WAITING:
        return QUEUED, None
    if status in _MAKING:
        return RENDERING, None
    if status is Phase.PUBLISHED:
        return DONE, None
    if status is Phase.FAILED:
        return FAILED, None
    queue = getattr(rec, "queue", None) or {}
    if status is Phase.REMOVED:
        return DRAFT, "Taken out of the video queue before its video was made."
    if queue.get("cleared") == "stop":
        return DRAFT, "Stopped before its video was made."
    if queue.get("cleared") == "other_scene":  # W83: the user went on with another scene
        return DRAFT, "Stopped when you went on with another scene, before its video was made."
    return DRAFT, "Cleared from the video queue before its video was made."


def dropped_with_opening(rec: Any) -> bool:
    """Whether a direction waited behind its scene's opening and was dropped only because that failed."""
    return rec is not None and rec.status is Phase.FAILED and (rec.queue or {}).get("cleared") == "opening_failed"


def again(board: Mapping[str, Any], lookup: Callable[[int], Any],
          opening: int) -> tuple[int | None, list[int], int | None]:  # fmt: skip
    """What Start again goes on with of a scene whose opening (revision ``opening``) failed (W66): the beat that was it
    (None: none is), the beats that only went down with it, in order, and the first beat whose own video failed (None:
    none; nothing may go ahead of it). A beat taken out, changed, stopped or never sent is none of them."""
    first, behind, own = None, [], None
    for i, b in enumerate(board["beats"]):
        rec = current_record(lookup, b.get("revision"))
        if rec is not None and rec.revision == opening:
            first = i
        elif dropped_with_opening(rec):
            behind.append(i)
        elif own is None and rec is not None and rec.status is Phase.FAILED:
            own = i
    return first, behind, own


def is_sent(state: str) -> bool:
    """Queued or being made: it cannot be moved, and only a queued one can be edited."""
    return state in (QUEUED, RENDERING)


def renders_from(states: list[str], start: int) -> list[int]:
    """The beats Render from here (beat ``start``, 0-based) sends: that beat and every later one not already
    waiting or being made (a done beat from here on is made again, as a new segment at the scene's end)."""
    return [i for i in range(start, len(states)) if not is_sent(states[i])]


def renders_all(states: list[str]) -> list[int]:
    """The beats Render all sends: every beat not done, waiting or being made."""
    return [i for i, s in enumerate(states) if s in (DRAFT, FAILED)]


def nothing_to_send(states: list[str]) -> str:
    """Why Make the video has no beat to send: the specific fact and what to do."""
    if states and all(s == DONE for s in states):
        return "every beat's video is made: add a beat to continue, or make one again from its card"
    waiting = [i + 1 for i, s in enumerate(states) if is_sent(s)]
    if waiting:
        return f"beat {waiting[0]} is already on its way to the video model: add a beat to send more"
    return "add a beat first"


# -- end pictures (W44) ----------------------------------------------------------------------------------------


def pictures_of(b: Mapping[str, Any]) -> list[dict[str, Any]]:
    """A beat's end pictures, oldest first (each ``{"draft", "from"}``; a W42 beat's keyframe reads as one)."""
    out = [dict(p) for p in b.get("pictures") or () if isinstance(p, Mapping) and isinstance(p.get("draft"), str)]
    current = b.get("keyframe")
    if isinstance(current, str) and not any(p["draft"] == current for p in out):
        out.append({"draft": current, "from": None})
    return out


def picture_from(b: Mapping[str, Any]) -> str | None:
    """The picture (a draft id) the beat's current end picture was made from by the storyboard (None: set another
    way, or made from the scene's last frame: nothing to follow)."""
    current = b.get("keyframe")
    for p in pictures_of(b):
        if p["draft"] == current:
            return p.get("from") if isinstance(p.get("from"), str) else None
    return None


def set_picture(b: dict[str, Any], draft: str | None, made_from: str | None = None,
                segment: str | None = None) -> list[str]:  # fmt: skip
    """``draft`` becomes the beat's end picture (None: none) and joins its history (made from ``made_from``; W86:
    ``segment``, made from a frame of that published segment of the scene, its last frame); returns the drafts the history
    let go (the oldest beyond :data:`PICTURE_HISTORY`, never the current one)."""
    pictures = pictures_of(b)
    if draft is not None:
        known = next((p for p in pictures if p["draft"] == draft), None)
        if known is None:
            known = {"draft": draft, "from": made_from}
            pictures.append(known)
        elif made_from is not None:
            known["from"] = made_from
        if segment is not None:
            known["segment"] = segment
    dropped = []
    while len(pictures) > PICTURE_HISTORY:
        oldest = next(p for p in pictures if p["draft"] != draft)
        pictures.remove(oldest)
        dropped.append(oldest["draft"])
    b["keyframe"], b["pictures"] = draft, pictures
    return dropped


def follow(b: dict[str, Any], made_from: str | None) -> None:
    """Keep the current end picture as following ``made_from`` (the user kept it after an earlier picture changed)."""
    for p in b.get("pictures") or ():
        if isinstance(p, dict) and p.get("draft") == b.get("keyframe"):
            p["from"] = made_from


def join_picture(b: dict[str, Any], draft: str, *, trim: bool = True) -> list[str]:
    """W86: ``draft`` (a picture asked for from the beat's card) joins the beat's history without becoming its end
    picture; returns the drafts the history let go (the oldest beyond :data:`PICTURE_HISTORY`, never the current one
    nor ``draft``). ``trim`` False: none yet (the beat's own request sets it as its picture next, or takes it out)."""
    pictures = pictures_of(b)
    if not any(p["draft"] == draft for p in pictures):
        pictures.append({"draft": draft, "from": None})
    dropped = []
    while trim and len(pictures) > PICTURE_HISTORY:
        oldest = next(p for p in pictures if p["draft"] not in (draft, b.get("keyframe")))
        pictures.remove(oldest)
        dropped.append(oldest["draft"])
    b["pictures"] = pictures
    return dropped


def unjoin_picture(b: dict[str, Any], draft: str) -> bool:
    """``draft`` leaves the beat's history unless it is the beat's end picture; whether it left."""
    if b.get("keyframe") == draft:
        return False
    pictures = pictures_of(b)
    kept = [p for p in pictures if p["draft"] != draft]
    b["pictures"] = kept
    return len(kept) != len(pictures)


# -- W86: the end-picture place --------------------------------------------------------------------------------
# A storyboard's row also keeps the end picture being prepared for the next direction (the scene's row: the direction
# bar's; the next new scene's: its opening's), shaped like a beat without words: the picture in use (``keyframe``), an
# image-model edit's result not used yet (``result``) and how the last edit was asked (``asked``). Nothing else holds it.

PLACE = "end_picture"
PLACE_ROLES = ("keyframe", "result")


def place_of(board: Mapping[str, Any]) -> dict[str, Any]:
    """The row's end-picture place (every key present; a malformed one reads as empty)."""
    raw = board.get(PLACE)
    raw = raw if isinstance(raw, Mapping) else {}
    asked = raw.get("asked")
    out: dict[str, Any] = {role: raw.get(role) if isinstance(raw.get(role), str) else None for role in PLACE_ROLES}
    out["asked"] = dict(asked) if isinstance(asked, Mapping) else None
    return out


def set_place(board: dict[str, Any], place: Mapping[str, Any]) -> None:
    """The row keeps ``place`` (an empty place is no key at all)."""
    if any(place.get(k) is not None for k in (*PLACE_ROLES, "asked")):
        board[PLACE] = {k: place.get(k) for k in (*PLACE_ROLES, "asked")}
    else:
        board.pop(PLACE, None)


def place_drafts(board: Mapping[str, Any]) -> set[str]:
    place = place_of(board)
    return {place[role] for role in PLACE_ROLES if place[role] is not None}


def take_from_place(board: dict[str, Any], draft: str | None) -> None:
    """``draft`` was given to a beat of this storyboard: it is the beat's now, no longer the place's."""
    if draft is None:
        return
    place = place_of(board)
    if draft in (place["keyframe"], place["result"]):
        for role in PLACE_ROLES:
            if place[role] == draft:
                place[role] = None
        set_place(board, place)


def only_place(board: Mapping[str, Any]) -> dict[str, Any] | None:
    """What a cleared storyboard keeps: its end-picture place alone (None: nothing, the row goes)."""
    place = place_of(board)
    if all(place[k] is None for k in (*PLACE_ROLES, "asked")):
        return None
    out = empty()
    set_place(out, place)
    return out


def drafts_of(board: Mapping[str, Any]) -> set[str]:
    """The keyframe drafts a storyboard holds (its starting picture, its beats' end pictures and their history, and a
    just deleted beat's, W44; W86: its end-picture place)."""
    out = place_drafts(board)
    start = board.get("start")
    if isinstance(start, Mapping) and isinstance(start.get("draft"), str):
        out.add(start["draft"])
    beats = [b for b in board.get("beats") or () if isinstance(b, Mapping)]
    deleted = board.get("deleted")
    if isinstance(deleted, Mapping) and isinstance(deleted.get("beat"), Mapping):
        beats.append(deleted["beat"])
    for b in beats:
        if isinstance(b.get("keyframe"), str):
            out.add(b["keyframe"])
        out |= {p["draft"] for p in pictures_of(b)}
    return out


# -- W86: workable or undone, by lineage (never stored: computed when a view is built) --------------------------------
# A prepared picture is workable when its own file verifies at the scene's size and its source, if it has one, is still
# held by the storyboard and workable itself (down the chain). Its source is the picture its place started from when the
# storyboard's own request made it (an earlier beat's picture, the next new scene's starting picture) or, made from the
# scene's last frame, that segment (``segment``); an upload, a picked frame, a generated picture and an edit asked from a
# card have none. A source only replaced (still in a beat's history) keeps W44's mark instead. A place asked for whose
# picture never came (stopped when its scene was left, failed, cut off by a close or a crash) is undone too, unless it
# has a usable picture.

UNFINISHED, FILE, SOURCE = "unfinished", "file", "source"
UNDONE_REASONS = (UNFINISHED, FILE, SOURCE)


def undone(board: Mapping[str, Any], file_ok: Callable[[str], bool], *, segments: Any = None,
           pending: Any = (), place_running: bool = False) -> dict[str, Any]:  # fmt: skip
    """Which of the storyboard's prepared pictures are undone, and why (:data:`UNDONE_REASONS`; None: workable).
    ``file_ok(draft)``: its own file verifies at the scene's size; ``segments``: the scene's published segments (None: the
    next new scene's storyboard, no segment); ``pending``: the beats whose request is being made; ``place_running``: the
    end-picture place's last edit still runs. Returns ``{"beats": {beat id: reason}, "start": reason, "place":
    {"keyframe", "result", "request"}}``."""
    held = drafts_of(board)
    lineage: dict[str, Mapping[str, Any]] = {}
    beats = [b for b in board.get("beats") or () if isinstance(b, Mapping)]
    deleted = board.get("deleted")
    for b in [*beats, *([deleted["beat"]] if isinstance(deleted, Mapping) and isinstance(deleted.get("beat"), Mapping)
                       else [])]:  # fmt: skip
        for p in pictures_of(b):
            lineage.setdefault(p["draft"], p)
    seen: dict[str, str | None] = {}

    def state(draft: str, visiting: frozenset[str] = frozenset()) -> str | None:
        if draft in seen:
            return seen[draft]
        if draft in visiting:
            return None  # a loop in the records: nothing more to follow
        reason = None
        if not file_ok(draft):
            reason = FILE
        else:
            entry = lineage.get(draft) or {}
            source, segment = entry.get("from"), entry.get("segment")
            if isinstance(source, str) and (source not in held or state(source, visiting | {draft}) is not None):
                reason = SOURCE
            elif isinstance(segment, str) and segments is not None and segment not in segments:
                reason = SOURCE
        seen[draft] = reason
        return reason

    out: dict[str, Any] = {"beats": {}, "start": None, "place": {"keyframe": None, "result": None, "request": None}}
    start = board.get("start")
    if isinstance(start, Mapping) and isinstance(start.get("draft"), str):
        out["start"] = state(start["draft"])
    for b in beats:
        current = b.get("keyframe")
        if isinstance(current, str):
            out["beats"][b["id"]] = state(current)
        elif b.get("asked") and b["id"] not in pending:
            out["beats"][b["id"]] = UNFINISHED
        else:
            out["beats"][b["id"]] = None
    place = place_of(board)
    for role in PLACE_ROLES:
        if place[role] is not None:
            out["place"][role] = state(place[role])
    if place["asked"] and place["keyframe"] is None and place["result"] is None and not place_running:
        out["place"]["request"] = UNFINISHED
    return out
