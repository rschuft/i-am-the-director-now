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
  where the Owner splits an action). A beat that waits can be edited or removed until it starts
  (:class:`~.types.QueuedDirectionEdited`; removal is the queue's own); Stop and Retry are the queue's controls.
* **States** follow the revision a beat went into the queue as (and its Retry or automatic re-run): draft (never sent,
  or sent and taken out of the queue / cleared by Stop), queued, rendering, done (a History segment) or failed.

This module is pure (no I/O): the storyboard's JSON, the beat operations and the states.
"""

from __future__ import annotations

import re
import uuid
from collections.abc import Callable, Mapping
from typing import Any

from i_am_the_director_now.domain.types import Phase

NEW = "new"  # the next new scene's storyboard
SCOPES = ("new", "scene")  # what the API names: the next new scene's, or the current scene's
MAX_BEATS = 8  # the direction queue's own room (coordinator MAX_WAITING_DIRECTIONS): a whole storyboard can wait
MAX_BEAT_TEXT = 2000  # a direction's bound (coordinator MAX_TEXT_CHARS)
VERSION = 1

DRAFT, QUEUED, RENDERING, DONE, FAILED = "draft", "queued", "rendering", "done", "failed"
STATES = (DRAFT, QUEUED, RENDERING, DONE, FAILED)
STATE_LABELS = {DRAFT: "Draft", QUEUED: "Queued", RENDERING: "Rendering", DONE: "Done", FAILED: "Failed"}
_WAITING = frozenset({Phase.RECEIVED, Phase.QUEUED, Phase.DIRECTING, Phase.DIRECTED})
_MAKING = frozenset({Phase.RENDERING, Phase.PACKAGED, Phase.VALIDATED})
_BEAT_RE = re.compile(r"^b_[0-9a-f]{10}$")
NO_REDO_CASCADE = ("Redoing a segment makes a new take of that segment only: the segments after it are not "
                   "rendered again.")  # fmt: skip


class StoryboardRejected(ValueError):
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
    return {"id": new_beat_id(), "text": checked_text(text), "keyframe": keyframe, "revision": None, "direct": None,
            "note": None}  # fmt: skip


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
    raise KeyError("no such beat")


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
    """A beat's state from its current record, and a note (why it is a draft again, why it failed)."""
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
        return FAILED, rec.error or "the render failed"
    queue = getattr(rec, "queue", None) or {}
    if status is Phase.REMOVED:
        return DRAFT, "taken out of the queue: not rendered"
    if queue.get("cleared") == "stop":
        return DRAFT, "stopped before it rendered"
    return DRAFT, "cleared from the queue before it rendered"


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


def drafts_of(board: Mapping[str, Any]) -> set[str]:
    """The keyframe drafts a storyboard holds (its starting picture and its beats' keyframes)."""
    out = set()
    start = board.get("start")
    if isinstance(start, Mapping) and isinstance(start.get("draft"), str):
        out.add(start["draft"])
    for b in board.get("beats") or ():
        if isinstance(b, Mapping) and isinstance(b.get("keyframe"), str):
            out.add(b["keyframe"])
    return out
