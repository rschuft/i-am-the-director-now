"""Storyboards (post-S13 W42): keeping the beats, sending them into the direction queue, the movement suggestion.

See ``domain/storyboard.py`` for what a storyboard is. This mixin keeps each storyboard in the store (one row per
scope), reads each beat's state from the revision it was sent as, and sends beats as W41 keyframe directions:
:meth:`StoryboardMixin.render_storyboard` (Render all / Render from here) for the current scene, and
:meth:`StoryboardMixin.start_storyboard` for the new scene (beat 1 is the opening). W66: a scene that starts with a
storyboard (:class:`BoardStart`; also one that starts again) takes it and queues its beats in the start's own step.
A beat that waits is edited in its place in line
(:meth:`~.runtime_directions.DirectionsMixin.edit_queued`) and removed with the queue's own removal.

The pictures a storyboard holds (its starting picture and its beats' keyframes) are keyframe drafts: the keyframe
collector keeps every draft a saved storyboard names (:meth:`StoryboardMixin._storyboard_drafts`), across restarts.

W44: confirming a beat's words makes its end picture (:meth:`StoryboardMixin.make_beat_picture`): the director
describes the moment the beat ends on from the picture the beat starts from and its words (``steering/endframe.py``;
the words themselves with the director off), and the image model makes the picture through the keyframe edit path
(:meth:`~.runtime_keyframes.KeyframesMixin.start_keyframe_edit`, the GPU lane; no other GPU path). A beat's picture
waits for the earlier beats' pictures first, so each is made from the one before it. Nothing is ever remade by itself:
a picture made from an earlier picture that changed since is marked on its card (``stale``).
"""

from __future__ import annotations

import copy
import dataclasses
import secrets
import threading
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import i_am_the_director_now.domain.storyboard as sb
from i_am_the_director_now import page_errors
from i_am_the_director_now.domain.coordinator import SubmissionRejected
from i_am_the_director_now.domain.coordinator_records import MAX_WAITING_DIRECTIONS
from i_am_the_director_now.application.runtime_gpu import GpuWork
from i_am_the_director_now.application.runtime_keyframes import (
    KEYFRAME_TIMEOUT_S,
    MAX_DESCRIPTION_CHARS,
    NOT_THIS_PLACE,
    draft_view,
)
from i_am_the_director_now.application.runtime_ports import Unsupported, or_cannot
from i_am_the_director_now.application.runtime_support import _log, clip_error
from i_am_the_director_now.domain.types import EpochStatus, InstructionSubmitted, NotFound, Phase, RevisionKind, Step
from i_am_the_director_now.domain.user_error import UserError, words_or_raise
from i_am_the_director_now.inference import recipe
from i_am_the_director_now.media import keyframes as kf
from i_am_the_director_now.media.anchors import PictureRejected
from i_am_the_director_now.steering.director import failure_words

_UNSET: Any = object()
TIPS_PREFERENCE_KEY = "show_tips"  # Settings > General "Show tips" (W42)
TIPS_DEFAULT = True
# W44: a beat's end picture while it is made (the page reads its state with the storyboard).
WAITING, DESCRIBING, MAKING, MADE, FAILED = "waiting", "describing", "making", "made", "failed"
_PENDING = (WAITING, DESCRIBING, MAKING)
PICTURE_FAILED = "it could not be made; try again, and restart the app if it fails again"
# W66: why a beat's end picture was not made, and what a beat that was not sent says (its card shows both).
STARTED_AGAIN = "the scene started again before it was made"
# W86 (ruling C1): why a beat's end picture is undone, as Make the video's refusal names it.
UNDONE_WORDS = {sb.UNFINISHED: "end picture was not finished", sb.FILE: "end picture's file is missing or changed",
                sb.SOURCE: "end picture was made from a picture that is gone"}  # fmt: skip
NOT_SENT = "Not sent to the video model: {reason}."
BEFORE_IT = "beat {beat} comes before it"
OWN_FAILURE = "its own video failed"
ESTIMATE_SECONDS = 10  # the video estimate is per 10 s of video (as the size estimates in Settings > General)


@dataclass
class _BeatPicture:
    """One request for a beat's end picture (``end``: the user's own description; None: the director writes it)."""

    token: str
    scope: str
    key: str
    beat: str
    words: str
    end: str | None
    direct: bool
    size: tuple[int, int] | None
    state: str = WAITING
    after: int | None = None  # the earlier beat (1-based) whose picture it waits for
    loading: bool = False  # the image model was not loaded when it started
    slow: bool = False  # W51: the image model loads offloaded (a small card): the picture takes longer
    error: str | None = None
    error_code: str | None = None  # W48b2: the edit's own (``still.CARD_TOO_SMALL``: the card is too small for it)
    job_id: str | None = None
    # #28: the next new scene's (``new``): the actors chosen in the seed panel (ids), whose picture LoRAs its edit fuses
    cast: tuple[str, ...] = ()

    @property
    def claim(self) -> str:
        """Its key as GPU work of the GPU owner's."""
        return f"picture:{self.token}"

    def view(self) -> dict[str, Any]:
        return {"state": self.state, "after": self.after, "loading": self.loading, "slow": self.slow,
                "error": self.error, "error_code": self.error_code}


@dataclass(frozen=True)
class BoardStart:
    """W66: the storyboard a new scene starts with. Nothing of it is saved before the start is accepted: the scene's
    step takes the beats ``behind`` the opening with it, and its transaction moves the board (:meth:`moved`)."""

    scope: str  # where it is kept until then: the next new scene's, or the failed scene's
    board: dict[str, Any]  # a copy, as the new scene's (its sent beats' revisions come with the accepted step)
    opening: int | None  # the beat that opens the scene (None: none of them does)
    keyframe: dict[str, Any] | None  # that beat's end picture as it is submitted
    behind: tuple[tuple[int, InstructionSubmitted], ...]  # the beats queued behind it, in order
    blocked: tuple[int, str] | None  # the beat that cannot be sent, and why; nothing goes ahead of it
    deleted: Any  # a deleted beat that could be put back until now
    bare: tuple[int, ...] = ()  # W86 (C1): the beats sent without their end picture, which is undone

    def moved(self, step: Step, direct: bool) -> dict[str, Any]:
        """The board as the scene of the accepted ``step`` keeps it (``SqliteSceneStore.save_step``)."""
        start = step.epoch_start
        assert start is not None
        queued = [r.revision for r in step.records if r.epoch == start.epoch and r.kind is RevisionKind.CONTINUATION]
        sent = [(i, revision, d.direct) for (i, d), revision in zip(self.behind, queued)]
        for i, revision, as_typed in ([] if self.opening is None else [(self.opening, start.revision, direct)]) + sent:
            self.board["beats"][i].update(revision=revision, direct=as_typed, note=None)
        return {"from": self.scope, "to": sb.scene_scope(start.epoch), "board": self.board}


class _PictureFailed(UserError):
    """A beat's end picture was not made; the message is user-facing."""


class _Superseded(Exception):
    """A newer request for the beat's picture replaced this one (or the beat is gone)."""


def words_as_end(words: str) -> str:
    """The beat's words as its end picture's description (the director off): one line, within the edit's bound."""
    text = " ".join(str(words).split())
    if len(text) <= MAX_DESCRIPTION_CHARS:
        return text
    cut = text[:MAX_DESCRIPTION_CHARS].rsplit(" ", 1)[0]
    return cut or text[:MAX_DESCRIPTION_CHARS]


class StoryboardMixin:
    """Keeps the storyboards of :class:`~.runtime_core.SceneRuntime`."""

    def _init_storyboards(self) -> None:
        self._boards = threading.RLock()  # one storyboard change at a time (never held while the store is read alone)
        self._beat_pictures: dict[str, _BeatPicture] = {}  # W44: each beat's latest end-picture request
        self._pictures_seq = 0  # W86: bumped whenever an end-picture place or the kept starting picture changes

    @property
    def pictures_seq(self) -> int:
        """W86: how many times a prepared picture's place changed this launch (``GET /api/state``)."""
        return self._pictures_seq

    def _tell_pictures(self, key: str) -> None:
        """W86: a place of the row ``key`` changed: every open page reads its places again (``pictures.changed``)."""
        from i_am_the_director_now.domain.types import PicturesObserved

        self._pictures_seq += 1
        try:
            self._deliver(PicturesObserved(key, self._clock()))
        except Exception as exc:  # noqa: BLE001 - display only
            _log.warning("pictures event not sent: %s: %s", type(exc).__name__, exc)

    # -- where ------------------------------------------------------------------------------------------------

    def _board_key(self, scope: str) -> tuple[str, int | None]:
        if scope == sb.NEW:
            return sb.NEW, None
        if scope != "scene":
            raise SubmissionRejected("a storyboard is the new scene's (new) or the current scene's (scene)")
        snap = self.snapshot()
        if not snap.epoch or snap.epoch_status is EpochStatus.NONE:
            raise SubmissionRejected("no scene yet: plan the new scene's storyboard instead")
        return sb.scene_scope(snap.epoch), snap.epoch

    def _board(self, key: str) -> dict[str, Any]:
        return sb.checked(self.store.load_storyboard(key))

    def _save_board(self, key: str, epoch: int | None, board: Mapping[str, Any]) -> None:
        self.store.save_storyboard(key, epoch, board)

    def _storyboard_drafts(self) -> set[str]:
        """Every keyframe draft a saved storyboard holds (read from the store: no storyboard lock)."""
        out: set[str] = set()
        for board in self.store.storyboards():
            out |= sb.drafts_of(sb.checked(board))
        return out

    def _scope_size(self, scope: str, size: tuple[int, int] | None) -> tuple[int, int]:
        if scope == sb.NEW:
            if size is None:
                size = (self._coordinator.config.profile.width, self._coordinator.config.profile.height)
            return int(size[0]), int(size[1])
        profile = self.snapshot().profile
        return profile.width, profile.height

    # -- the view ----------------------------------------------------------------------------------------------

    def _record_of(self) -> Any:
        """Looks a revision's record up."""
        snap = self.snapshot()
        return lambda revision: snap.record(revision) or self.store.load_record(revision)

    def _states(self, board: Mapping[str, Any]) -> list[tuple[str, str | None, Any]]:
        lookup = self._record_of()
        out = []
        for b in board["beats"]:
            rec = sb.current_record(lookup, b.get("revision"))
            state, note = sb.state_of(rec)
            if state == sb.FAILED:  # its note: what the page may say of the record's error (None: only that it failed)
                note = page_errors.stored_words(rec.error)
            out.append((state, note, rec))
        return out

    def _draft_or_none(self, draft_id: Any) -> dict[str, Any] | None:
        if not kf.is_draft_id(draft_id):
            return None
        try:
            return draft_view(self._keyframes.draft(draft_id))
        except kf.KeyframeMissing:
            return None

    def storyboard_view(self, scope: str, *, size: tuple[int, int] | None = None) -> dict[str, Any]:
        """The storyboard ``scope`` (``new``: the next new scene's, at ``size``; ``scene``: the current scene's)."""
        with self._boards:
            key, epoch = self._board_key(scope)
            return self._view(scope, key, epoch, self._board(key), size)

    def _workable(self, scope: str, epoch: int | None, board: Mapping[str, Any],
                  size: tuple[int, int] | None) -> SimpleNamespace:  # fmt: skip
        """W86: the storyboard's pictures as one view build sees them (each draft read, and its file hashed, once; T2):
        ``view(draft)``, the lineage rule's answer (``domain/storyboard.py`` ``undone``), and what the beats and the
        starting picture are as pictures to start from (``usable``, ``start``: None when missing or undone, T8)."""
        width, height = self._scope_size(scope, size)
        cache: dict[str, Any] = {}

        def view(draft: Any) -> dict[str, Any] | None:
            if not isinstance(draft, str):
                return None
            if draft not in cache:
                cache[draft] = self._draft_or_none(draft)
            return cache[draft]

        def file_ok(draft: str) -> bool:
            found = view(draft)
            return found is not None and (found["width"], found["height"]) == (width, height)

        segments = None if scope == sb.NEW or epoch is None else set(self.store.epoch_take_bundles(epoch))
        pending = {beat for beat, task in self._beat_pictures.items() if task.state in _PENDING}
        asked = sb.place_of(board)["asked"] or {}
        job = self._keyframe_jobs.get(str(asked.get("job"))) if asked.get("job") else None
        running = job is not None and job.state not in ("done", "failed")
        lineage = sb.undone(board, file_ok, segments=segments, pending=pending, place_running=running)
        usable = [view(b.get("keyframe")) if lineage["beats"].get(b["id"]) is None else None for b in board["beats"]]
        raw = board.get("start")
        start = view(raw.get("draft")) if isinstance(raw, Mapping) and lineage["start"] is None else None
        return SimpleNamespace(view=view, lineage=lineage, usable=usable, start=start)

    def _view(self, scope: str, key: str, epoch: int | None, board: Mapping[str, Any],
              size: tuple[int, int] | None) -> dict[str, Any]:  # fmt: skip
        width, height = self._scope_size(scope, size)
        states = self._states(board)
        raw = board.get("start")
        seen = self._workable(scope, epoch, board, size)
        start = seen.view(raw.get("draft")) if isinstance(raw, Mapping) else None
        keyframes = [seen.view(b.get("keyframe")) for b in board["beats"]]
        usable, from_start = seen.usable, seen.start  # W86 (T8): what a beat starts from skips undone pictures
        beats = []
        for i, (b, (state, note, rec)) in enumerate(zip(board["beats"], states)):
            keyframe = keyframes[i]
            sources = self._edit_sources(scope, from_start, usable[:i])
            undone = seen.lineage["beats"].get(b["id"])
            task = self._beat_pictures.get(b["id"])
            end = b.get("end") if isinstance(b.get("end"), Mapping) else None
            before = [s for s, _, _ in states[:i]]
            real = scope != sb.NEW and all(s == sb.DONE for s in before) and not any(
                sb.is_sent(s) for s, _, _ in states)  # fmt: skip
            other_size = keyframe is not None and (keyframe["width"], keyframe["height"]) != (width, height)
            beats.append({
                "id": b["id"], "index": i + 1, "text": b.get("text") or "", "keyframe": keyframe,
                "keyframe_missing": b.get("keyframe") is not None and keyframe is None,
                "keyframe_other_size": other_size, "state": state, "state_label": sb.STATE_LABELS[state],
                "note": note if note is not None else b.get("note"),
                "out_of_memory": rec is not None and state == sb.FAILED and page_errors.stored_out_of_memory(rec.error),
                "revision": None if rec is None else rec.revision, "job_id": None if rec is None else rec.job_id,
                "segment": None if rec is None or rec.status is not Phase.PUBLISHED else rec.result.bundle_id,
                "opening": scope == sb.NEW and i == 0 or (rec is not None and str(rec.kind) == "seeded_opening"),
                "direct": b.get("direct"),
                # What an image-model edit of this beat's keyframe starts from by default, and the other choices.
                "edit_sources": sources, "edit_default": sources[0]["id"] if sources else None,
                "preview_from": self._preview_from(scope, i, from_start, usable[:i], real),
                # W44: the end picture's description, its history, how it is being made, what it follows.
                "end": None if end is None else {"text": end.get("text"), "origin": end.get("origin"),
                                                 "failure": failure_words(end.get("failure")),
                                                 "current": end.get("words") == (b.get("text") or "")},
                "pictures": self._pictures_view(b, seen.view),
                "picture": None if task is None else self._task_view(task),
                "starts_from": self._starts_from(scope, from_start, usable[:i]),
                "stale": None if undone is not None else self._stale(scope, b, from_start, usable[:i], board["beats"]),
                # W86: workable or undone, by lineage (never stored): unfinished, its own file, or its source.
                "undone": undone,
            })  # fmt: skip
        if start is not None:
            start = {**start, "other_size": (start["width"], start["height"]) != (width, height),
                     "undone": seen.lineage["start"]}  # fmt: skip
        snap = self.snapshot()
        scene_ready = scope != sb.NEW and snap.epoch_status in (EpochStatus.READY, EpochStatus.INITIALIZING)
        plain = [s for s, _, _ in states]
        deleted = board.get("deleted") if isinstance(board.get("deleted"), Mapping) else None
        again = self.start_again_view() if scope != sb.NEW and snap.epoch_status is EpochStatus.FAILED else None
        return {"scope": scope, "key": key, "epoch": epoch, "size": {"width": width, "height": height},
                "start": start, "beats": beats, "max_beats": sb.MAX_BEATS,
                "render_all": [board["beats"][i]["id"] for i in sb.renders_all(plain)],
                "can_render": scene_ready or (scope == sb.NEW and start is not None and bool(beats)),
                "sent": any(sb.is_sent(s) for s in plain),
                # W66: the beats Start again sends (its scene's opening failed).
                "start_again": [] if again is None else again["beats"],
                "suggest": self.director.suggests_movement,
                # W44: where the next beat starts, a deleted beat to put back, the end pictures' maker, the estimate.
                "next_starts_from": self._starts_from(scope, from_start, usable),
                "deleted": None if deleted is None else {"id": deleted["beat"].get("id"), "index": int(deleted["at"]) + 1,
                                                         "text": deleted["beat"].get("text") or ""},
                "pictures_available": self._pictures_note(), "describes": self._describes(),
                "video_estimate": self._video_estimate(width, height)}  # fmt: skip

    # -- W44: the view's end pictures --------------------------------------------------------------------------------

    def _pictures_view(self, b: Mapping[str, Any], read: Any = None) -> list[dict[str, Any]]:
        out = []
        for p in sb.pictures_of(b):
            view = (read or self._draft_or_none)(p["draft"])
            if view is not None:
                out.append({**view, "current": p["draft"] == b.get("keyframe")})
        return out

    @staticmethod
    def _earlier_picture(start: Mapping[str, Any] | None,
                         earlier: list[dict[str, Any] | None]) -> tuple[dict[str, Any] | None, str, int | None]:  # fmt: skip
        """The picture a beat starts from as far as the storyboard knows (the nearest earlier beat's end picture, else
        the starting picture) with its label and that beat's number (None: the starting picture, or nothing)."""
        for j in range(len(earlier) - 1, -1, -1):
            if earlier[j] is not None:
                return earlier[j], f"beat {j + 1}'s end picture", j + 1
        return start, "the starting picture", None

    def _starts_from(self, scope: str, start: Mapping[str, Any] | None,
                     earlier: list[dict[str, Any] | None]) -> dict[str, Any]:  # fmt: skip
        picture, label, beat = self._earlier_picture(start if scope == sb.NEW else None, earlier)
        if picture is None:
            if scope == sb.NEW:
                return {"label": None, "url": None, "beat": None}
            return {"label": "the scene's last frame", "url": None, "beat": None}
        return {"label": label, "url": picture["url"], "beat": beat}

    def _stale(self, scope: str, b: Mapping[str, Any], start: Mapping[str, Any] | None,
               earlier: list[dict[str, Any] | None], beats: list[Mapping[str, Any]]) -> dict[str, Any] | None:  # fmt: skip
        """Whether the beat's end picture was made from a picture the storyboard no longer starts it from (an earlier
        beat's end picture or the starting picture changed since, or the beats were inserted, moved or deleted):
        marked, never remade by itself. ``beat``: the beat it follows now (None: the starting picture, or nothing);
        ``from_beat``: the beat whose picture it was made from (one of its pictures; None: the starting picture or a
        picture no longer in the storyboard); ``from_start``: it was made from the current starting picture."""
        made_from = sb.picture_from(b)
        if made_from is None or b.get("keyframe") is None:
            return None
        picture, _, beat = self._earlier_picture(start if scope == sb.NEW else None, earlier)
        if picture is not None and picture["id"] == made_from:
            return None
        from_beat = next((j + 1 for j, other in enumerate(beats)
                          if any(p["draft"] == made_from for p in sb.pictures_of(other))), None)  # fmt: skip
        from_start = start is not None and start["id"] == made_from
        source = "gone" if picture is None else "beat" if beat is not None else "start"
        return {"beat": beat, "source": source, "from_beat": from_beat, "from_start": from_start}

    def _pictures_note(self) -> str | None:
        """Why end pictures cannot be made in this launch (None: they can)."""
        if self.stills is None:
            return "This launch has no image model for end pictures."
        model, note = self.stills.model()
        return None if model is not None else note

    def _describes(self) -> bool:
        return self.director.describes_end_frames

    @staticmethod
    def _video_estimate(width: int, height: int) -> dict[str, Any] | None:
        """About how long the video model takes per 10 s of video at this size on this PC (the measured warm render
        time, scaled as Settings > General scales it; None: no measurement for this size)."""
        measured = recipe.MEASURED_ACTION_S.get((width, height))
        if measured is None:
            return None
        frames = recipe.render_frames(prefix=True, output_frames=ESTIMATE_SECONDS * recipe.FPS)
        return {"seconds_per_10s": round(measured * frames / recipe.CONTINUATION_RENDER_FRAMES)}

    @staticmethod
    def _edit_sources(scope: str, start: Mapping[str, Any] | None,
                      earlier: list[dict[str, Any] | None]) -> list[dict[str, Any]]:  # fmt: skip
        """The pictures an image-model edit of a beat's keyframe can start from, the default first: the previous
        beat's keyframe (the nearest earlier one), then the other earlier keyframes, the starting picture, and for the
        current scene its last frame and a frame of a published segment."""
        out = []
        for j in range(len(earlier) - 1, -1, -1):
            k = earlier[j]
            if k is not None and not any(o.get("keyframe") == k["id"] for o in out):
                out.append({"id": f"keyframe:{k['id']}", "base": "keyframe", "keyframe": k["id"],
                            "label": f"Beat {j + 1}'s end picture"})  # fmt: skip
        if scope == sb.NEW:
            if start is not None:
                out.append({"id": "start", "base": "keyframe", "keyframe": start["id"], "label": "The starting picture"})
            return out
        last = {"id": "last", "base": "last", "keyframe": None, "label": "The scene's last frame so far"}
        rest = [{"id": "start", "base": "start", "keyframe": None, "label": "The scene's starting image"},
                {"id": "frame", "base": "frame", "keyframe": None, "label": "A frame of a segment…"}]
        return [*out, last, *rest] if out else [last, *rest]

    @staticmethod
    def _preview_from(scope: str, i: int, start: Mapping[str, Any] | None, earlier: list[dict[str, Any] | None],
                      real: bool) -> dict[str, Any]:  # fmt: skip
        """Where a video-model preview of beat ``i`` starts: the real start when it is known (the new scene's starting
        picture for beat 1; the current scene's last frame when every beat before it is done and none waits), else
        the previous keyframe as an image-to-video render (approximate)."""
        if scope == sb.NEW and i == 0:
            return {"from_keyframe": None if start is None else start["id"], "approximate": False,
                    "label": "the starting picture"}  # fmt: skip
        if real:
            return {"from_keyframe": None, "approximate": False, "label": "the scene's last frame"}
        for j in range(i - 1, -1, -1):
            if earlier[j] is not None:
                return {"from_keyframe": earlier[j]["id"], "approximate": True,
                        "label": f"beat {j + 1}'s end picture"}  # fmt: skip
        if scope == sb.NEW:
            return {"from_keyframe": None if start is None else start["id"], "approximate": True,
                    "label": "the starting picture"}  # fmt: skip
        return {"from_keyframe": None, "approximate": True, "label": "the scene's last frame"}

    # -- the beats ------------------------------------------------------------------------------------------------

    def _change(self, scope: str, size: tuple[int, int] | None, change: Any) -> dict[str, Any]:
        """Apply ``change(board, states)`` to the storyboard and save it; returns the view."""
        self._check_open()
        with self._boards:
            key, epoch = self._board_key(scope)
            board = self._board(key)
            deleted = board.pop("deleted", None)  # W44: a deleted beat can be put back until the next change
            try:
                change(board, self._states(board))
            except sb.StoryboardRejected as exc:
                raise SubmissionRejected(words_or_raise(exc)) from None
            self._save_board(key, epoch, board)
            view = self._view(scope, key, epoch, board, size)
        if deleted is not None and "deleted" not in board:
            self._let_go(sb.drafts_of({"beats": [deleted.get("beat") or {}]}))
        return view

    def _let_go(self, drafts: set[str]) -> None:
        """Drafts no storyboard holds any more go now (unless a waiting direction names one)."""
        for draft in drafts:
            try:
                self.discard_keyframe(draft)
            except Exception as exc:  # noqa: BLE001 - the collector takes a leftover
                _log.warning("end picture not discarded: %s: %s", type(exc).__name__, exc)

    def _checked_keyframe(self, keyframe: Any) -> str | None:
        if keyframe is None:
            return None
        if not kf.is_draft_id(keyframe):
            raise SubmissionRejected("not an end picture's id")
        try:
            self._keyframes.draft(keyframe)
        except kf.KeyframeMissing as exc:
            raise SubmissionRejected(words_or_raise(exc)) from None
        return keyframe

    def add_beat(self, scope: str, *, text: str = "", keyframe: str | None = None, after: str | None = None,
                 size: tuple[int, int] | None = None) -> dict[str, Any]:  # fmt: skip
        """A new draft beat at the end (or right after the beat ``after``)."""
        keyframe = self._checked_keyframe(keyframe)

        def change(board: dict[str, Any], states: list[Any]) -> None:
            if len(board["beats"]) >= sb.MAX_BEATS:
                raise sb.StoryboardRejected(f"a storyboard has at most {sb.MAX_BEATS} beats")
            new = sb.beat(text, keyframe)
            at = len(board["beats"]) if after is None else sb.index_of(board, after) + 1
            board["beats"].insert(at, new)
            sb.take_from_place(board, keyframe)  # W86: the beat's picture now, not the end-picture place's

        return self._change(scope, size, change)

    def update_beat(self, scope: str, beat_id: str, *, text: Any = _UNSET, keyframe: Any = _UNSET,
                    keep_picture: bool = False, size: tuple[int, int] | None = None) -> dict[str, Any]:  # fmt: skip
        """Change a beat's words and/or keyframe (None: none; W44: an earlier picture of its history, or a new one,
        which joins it). A queued beat is made anew in its place in line; a beat being made or already made is not
        changed (duplicate it). ``keep_picture`` (W44): the user keeps the end picture although the picture it was
        made from changed (it follows the current one from now on)."""
        if keyframe is not _UNSET:
            keyframe = self._checked_keyframe(keyframe)
        dropped: list[str] = []

        def change(board: dict[str, Any], states: list[Any]) -> None:
            i = sb.index_of(board, beat_id)
            b, (state, _, rec) = board["beats"][i], states[i]
            new_text = (b.get("text") or "") if text is _UNSET else sb.checked_text(text)
            new_keyframe = b.get("keyframe") if keyframe is _UNSET else keyframe
            if state == sb.RENDERING:
                raise sb.StoryboardRejected("this beat is being made: a render in progress is never changed")
            if state == sb.DONE:
                raise sb.StoryboardRejected("this beat was made (a History segment): duplicate it to change it")
            if state == sb.QUEUED:
                if not new_text.strip():
                    raise sb.StoryboardRejected("a waiting beat needs its words")
                if rec is not None and str(rec.kind) == "seeded_opening":
                    raise sb.StoryboardRejected("the opening is on its way: it cannot be changed now")
                try:
                    b["revision"] = self.edit_queued(rec.revision, new_text, direct=bool(b.get("direct")),
                                                     keyframe=new_keyframe)  # fmt: skip
                except SubmissionRejected as exc:
                    raise sb.StoryboardRejected(words_or_raise(exc)) from None
            elif state == sb.FAILED or b.get("revision") is not None:
                b["revision"] = None  # changed after it failed or left the queue: a draft again
            if new_keyframe != b.get("keyframe"):
                dropped.extend(sb.set_picture(b, new_keyframe))
                b.pop("asked", None)  # W86: the user chose its picture (or none): no request waits for one
                sb.take_from_place(board, new_keyframe)  # W86: the beat's picture now, not the end-picture place's
            if keep_picture:
                start = board.get("start") if isinstance(board.get("start"), Mapping) else {}
                earlier = [x.get("keyframe") for x in board["beats"][:i]]
                follows = next((k for k in reversed(earlier) if isinstance(k, str) and self._draft_or_none(k)),
                               start.get("draft") if scope == sb.NEW else None)  # fmt: skip
                sb.follow(b, follows)
            b["text"], b["note"] = new_text, None

        view = self._change(scope, size, change)
        self._let_go(set(dropped))
        return view

    def duplicate_beat(self, scope: str, beat_id: str, *, size: tuple[int, int] | None = None) -> dict[str, Any]:
        """A draft copy of a beat right after it (the same words and keyframe)."""

        def change(board: dict[str, Any], states: list[Any]) -> None:
            if len(board["beats"]) >= sb.MAX_BEATS:
                raise sb.StoryboardRejected(f"a storyboard has at most {sb.MAX_BEATS} beats")
            i = sb.index_of(board, beat_id)
            source = board["beats"][i]
            copy = sb.beat(source.get("text") or "", source.get("keyframe"))
            if isinstance(source.get("end"), Mapping):
                copy["end"] = dict(source["end"])
            board["beats"].insert(i + 1, copy)

        return self._change(scope, size, change)

    def delete_beat(self, scope: str, beat_id: str, *, size: tuple[int, int] | None = None) -> dict[str, Any]:
        """Take a beat out of the storyboard; a queued one leaves the queue too (a made one stays in History). W44: it
        can be put back (:meth:`restore_beat`) until the storyboard's next change."""

        def change(board: dict[str, Any], states: list[Any]) -> None:
            i = sb.index_of(board, beat_id)
            state, _, rec = states[i]
            if state == sb.RENDERING:
                raise sb.StoryboardRejected("this beat is being made: a render in progress is never interrupted")
            if state == sb.QUEUED:
                if rec is not None and str(rec.kind) == "seeded_opening":
                    raise sb.StoryboardRejected("the opening is on its way: it cannot be taken back")
                try:
                    self.remove_queued(rec.revision)
                except SubmissionRejected as exc:
                    raise sb.StoryboardRejected(words_or_raise(exc)) from None
            gone = board["beats"].pop(i)
            if state != sb.DONE:  # a made beat stays in History: put back, it would be a second copy of the plan
                kept = {**gone, "revision": None, "note": None} if state == sb.QUEUED else dict(gone)
                board["deleted"] = {"beat": kept, "at": i}
            with self._boards:
                gone_task = self._beat_pictures.pop(beat_id, None)
                if gone_task is not None:
                    self._gpu.release(gone_task.claim)

        return self._change(scope, size, change)

    def restore_beat(self, scope: str, beat_id: str, *, size: tuple[int, int] | None = None) -> dict[str, Any]:
        """W44: Undo of the last Delete: the beat comes back in its place (as a draft when it had waited in the queue);
        only until the storyboard's next change."""
        self._check_open()
        with self._boards:
            key, epoch = self._board_key(scope)
            board = self._board(key)
            deleted = board.get("deleted")
            if not isinstance(deleted, Mapping) or (deleted.get("beat") or {}).get("id") != beat_id:
                raise SubmissionRejected("that beat can no longer be put back")
            if len(board["beats"]) >= sb.MAX_BEATS:
                raise SubmissionRejected(f"a storyboard has at most {sb.MAX_BEATS} beats")
            at = max(0, min(int(deleted.get("at") or 0), len(board["beats"])))
            board["beats"].insert(at, dict(deleted["beat"]))
            board.pop("deleted", None)
            self._save_board(key, epoch, board)
            return self._view(scope, key, epoch, board, size)

    def move_beat(self, scope: str, beat_id: str, delta: int, *, size: tuple[int, int] | None = None) -> dict[str, Any]:
        """Move a beat one place earlier (-1) or later (+1); beats that wait, are being made or were made keep their
        places (the queue and History have their order)."""
        if delta not in (-1, 1):
            raise SubmissionRejected("a beat moves one place earlier or later")

        def change(board: dict[str, Any], states: list[Any]) -> None:
            i = sb.index_of(board, beat_id)
            j = i + delta
            if not 0 <= j < len(board["beats"]):
                raise sb.StoryboardRejected("it is already " + ("first" if delta < 0 else "last"))
            for k in (i, j):
                if states[k][0] in (sb.QUEUED, sb.RENDERING, sb.DONE):
                    raise sb.StoryboardRejected("a beat that waits, is being made or was made keeps its place")
            board["beats"][i], board["beats"][j] = board["beats"][j], board["beats"][i]

        return self._change(scope, size, change)

    def clear_storyboard(self, scope: str, *, size: tuple[int, int] | None = None) -> dict[str, Any]:
        """The storyboard goes (its pictures are collected); refused while a beat waits or is being made. W86: its
        row's end-picture place (the direction bar's, the opening's) is not the storyboard's: it stays."""
        self._check_open()
        with self._boards:
            key, epoch = self._board_key(scope)
            board = self._board(key)
            sent = [i + 1 for i, (s, _, _) in enumerate(self._states(board)) if sb.is_sent(s)]
            if sent:
                raise SubmissionRejected(f"beat {sent[0]} is on its way to the video model: Stop the queue first, "
                                         "or wait until its video is made")  # fmt: skip
            kept = sb.only_place(board)
            if kept is None:
                self.store.delete_storyboard(key)
            else:
                self._save_board(key, epoch, kept)
            view = self._view(scope, key, epoch, kept or sb.empty(), size)
        self._tell_pictures(key)  # the next new scene's starting picture may have gone with it
        return view

    # -- W86: the end-picture place (the next direction's, the opening's) ------------------------------------------

    def _place_draft(self, place: Any, draft: str, role: str) -> bool:
        """A picture just made is kept in ``place`` (``runtime_keyframes.Place``): the end-picture place's ``role`` (the
        picture it replaces there is let go), or it joins the place's beat's pictures. Saved before the caller releases
        the draft to the collector. False: its scene or its beat is gone (nothing changed)."""
        dropped: list[str] = []
        with self._boards:
            if place.epoch is not None and self.store.session(place.epoch) is None:
                return False
            board = self._board(place.key)
            if place.beat is not None:
                try:
                    b = board["beats"][sb.index_of(board, place.beat)]
                except NotFound:
                    return False
                dropped = sb.join_picture(b, draft, trim=place.trim)
            else:
                held = sb.place_of(board)
                old, held[role] = held[role], draft
                if role == "keyframe" and held["result"] == draft:
                    held["result"] = None
                dropped = [old] if old is not None and old != draft else []
                sb.set_place(board, held)
            self._save_board(place.key, place.epoch, board)
            held_now = sb.drafts_of(board)
        self._let_go({d for d in dropped if d not in held_now})
        self._tell_pictures(place.key)
        return True

    def _place_asked(self, place: Any, asked: Mapping[str, Any]) -> None:
        """The edit asked for ``place`` now is its last request (the edit panel reopens with it)."""
        with self._boards:
            if place.epoch is not None and self.store.session(place.epoch) is None:
                return
            board = self._board(place.key)
            held = sb.place_of(board)
            held["asked"] = dict(asked)
            sb.set_place(board, held)
            self._save_board(place.key, place.epoch, board)
        self._tell_pictures(place.key)

    def _empty_place(self, place: Any, sent: str | None) -> None:
        """A send took the place's picture ``sent`` (None: the scene it was prepared for started): the place empties;
        what else it held goes (ruling C6), the picture sent stays with its direction's record."""
        with self._boards:
            board = self._board(place.key)
            held = sb.place_of(board)
            if sent is not None and sent not in (held["keyframe"], held["result"]):
                return
            gone = sb.place_drafts(board) - {sent}
            sb.set_place(board, {})
            self._save_or_drop(place.key, place.epoch, board)
            held_now = sb.drafts_of(board)
        self._let_go({d for d in gone if d not in held_now})
        self._tell_pictures(place.key)

    def end_picture_view(self, scope: str, *, size: tuple[int, int] | None = None) -> dict[str, Any]:
        """W86: the end-picture place of ``scope`` (``scene``: the current scene's next direction; ``new``: the next new
        scene's opening): the picture in use, an edit's result not used yet, and how the last edit was asked; W86
        (slice 3) whether each is ``undone`` (its file, or a request that never finished: ``request``)."""
        with self._boards:
            key, epoch = self._board_key(scope)
            board = self._board(key)
            held = sb.place_of(board)
            seen = self._workable(scope, epoch, board, size)
        width, height = self._scope_size(scope, size)
        out: dict[str, Any] = {"scope": scope, "epoch": epoch, "size": {"width": width, "height": height},
                               "asked": held["asked"], "undone": seen.lineage["place"]}  # fmt: skip
        for role in sb.PLACE_ROLES:
            out[role] = seen.view(held[role]) if seen.lineage["place"][role] is None else None
        return out

    def use_end_picture(self, scope: str, keyframe: str | None, *,
                        size: tuple[int, int] | None = None) -> dict[str, Any]:  # fmt: skip
        """W86: the place's picture in use becomes ``keyframe`` (its unused result, or the one it has; None: Remove).
        The one it replaces goes: the user cleared it."""
        self._check_open()
        if keyframe is not None and not kf.is_draft_id(keyframe):
            raise SubmissionRejected("not an end picture's id")
        with self._boards:
            key, epoch = self._board_key(scope)
            board = self._board(key)
            held = sb.place_of(board)
            if keyframe is not None:
                if keyframe not in (held["keyframe"], held["result"]):
                    raise SubmissionRejected(NOT_THIS_PLACE)
                try:
                    self._keyframes.draft(keyframe)
                except kf.KeyframeMissing as exc:
                    raise SubmissionRejected(words_or_raise(exc)) from None
            old, held["keyframe"] = held["keyframe"], keyframe
            if keyframe is not None and held["result"] == keyframe:
                held["result"] = None
            sb.set_place(board, held)
            self._save_board(key, epoch, board)
            held_now = sb.drafts_of(board)
        if old is not None and old not in held_now:
            self._let_go({old})
        self._tell_pictures(key)
        return self.end_picture_view(scope, size=size)

    # -- the new scene's starting picture -----------------------------------------------------------------------

    def set_storyboard_start(self, *, size: tuple[int, int], image: Path | None = None, start_image: str | None = None,
                             frame: Mapping[str, Any] | None = None) -> dict[str, Any]:  # fmt: skip
        """The new scene's starting picture for its storyboard: an upload (cut as the opening will be: the dragged
        window ``frame``, else around the faces) or a Fit / Generate result ``start_image``, kept at ``size``."""
        self._check_open()
        try:
            width, height = recipe.check_size(*size)
        except recipe.ChoiceRejected as exc:
            raise SubmissionRejected(words_or_raise(exc)) from None
        work_id = kf.new_id("w")
        work = self._keyframes.work_dir(work_id)
        try:
            work.mkdir(parents=True, exist_ok=True)
            how: dict[str, Any] = {}
            if start_image is not None:
                runner = self.start_images
                if runner is None:
                    raise SubmissionRejected("starting images are not made in this runtime")
                from i_am_the_director_now.imagegen.start_jobs import StartRejected

                try:
                    made, record = runner.take(start_image, (width, height))
                except StartRejected as exc:
                    raise SubmissionRejected(words_or_raise(exc)) from None
                picture = Path(made)
                how = {"start_record": dict(record) if isinstance(record, Mapping) else None}
            else:
                if image is None:
                    raise SubmissionRejected("the starting picture is needed")
                framing = self._framing(Path(image), width, height, frame)
                extra = {} if framing is None or (framing.reason == "center" and framing.centred) else {
                    "framing": framing}  # fmt: skip
                picture = work / "start.png"
                try:
                    self.media.normalize_upload(Path(image), picture, width=width, height=height, **extra)
                except PictureRejected as exc:
                    raise SubmissionRejected(f"unusable image: {words_or_raise(exc)}") from None
                how = {"framing": None if framing is None else framing.record()}
            try:
                record = self._keyframes.store_draft(picture, width, height, how, source=kf.START)
            except PictureRejected as exc:
                raise SubmissionRejected(f"unusable picture: {words_or_raise(exc)}") from None
        finally:
            self._keyframes.discard_work(work_id)
        if start_image is not None:
            try:
                self.start_images.discard(start_image)  # the storyboard holds the picture now
            except Exception as exc:  # noqa: BLE001 - a leftover is the Storage tab's to clear
                _log.warning("start image not discarded: %s: %s", type(exc).__name__, exc)
        return self._hold_start(record["id"], how, (width, height))

    def _hold_start(self, draft: str, how: Mapping[str, Any], size: tuple[int, int]) -> dict[str, Any]:
        """The draft just stored becomes the next new scene's starting picture (released to the collector once the row
        is saved); returns the new scene's storyboard view."""
        try:
            with self._boards:
                board = self._board(sb.NEW)
                board["start"] = {"draft": draft, **how}
                self._save_board(sb.NEW, None, board)
                view = self._view(sb.NEW, sb.NEW, None, board, size)
        finally:
            self._keyframes.adopted(draft)  # the saved storyboard holds it now
        self._tell_pictures(sb.NEW)
        return view

    # -- W86 (ruling C4): the kept starting picture --------------------------------------------------------------

    def keep_start_image(self, path: Path, record: Mapping[str, Any], size: tuple[int, int],
                         job_id: str | None = None) -> dict[str, Any]:  # fmt: skip
        """A finished Fit or Generate picture of the starting-image panel becomes the next new scene's kept starting
        picture (the ``new`` row's ``start``, as the storyboard's): it survives closing the panel and a restart, and
        Start scene starts from it; Remove clears it. Only the picture and its record are kept (the panel's other
        inputs stay the page's; ``job_id``, the job that made it, lets the page that asked for it recognise it).
        Returns the new scene's storyboard view."""
        width, height = int(size[0]), int(size[1])
        how: dict[str, Any] = {"start_record": dict(record), **({"job_id": job_id} if job_id else {})}
        try:
            stored = self._keyframes.store_draft(Path(path), width, height, how, source=kf.START)
        except PictureRejected as exc:
            raise SubmissionRejected(f"unusable picture: {words_or_raise(exc)}") from None
        return self._hold_start(stored["id"], how, (width, height))

    def kept_start(self, draft: str, size: tuple[int, int]) -> dict[str, Any]:
        """What Start scene starts from when it starts from the kept starting picture ``draft``: its file and record
        (raises SubmissionRejected: it is not the kept one any more, it is gone, or it is for another size)."""
        with self._boards:
            raw = self._board(sb.NEW).get("start")
            if not isinstance(raw, Mapping) or raw.get("draft") != draft:
                raise SubmissionRejected("that starting picture is not kept any more: make it again")
            try:
                record = self._keyframes.draft(draft)
            except kf.KeyframeMissing as exc:
                raise SubmissionRejected(words_or_raise(exc)) from None
            if (record.get("width"), record.get("height")) != tuple(size):
                raise SubmissionRejected(f"the starting picture is {record.get('width')}x{record.get('height')}, not "
                                         f"the next scene's {size[0]}x{size[1]}: make it again (or pick that size)")  # fmt: skip
            made = raw.get("start_record") or raw.get("framing")
            return {"path": self._keyframes.path(record["file"]), "start": dict(made) if isinstance(made, Mapping) else None}

    def remove_storyboard_start(self, *, size: tuple[int, int] | None = None) -> dict[str, Any]:
        """Remove: the next new scene's starting picture goes (the user cleared it); returns the storyboard's view."""
        self._check_open()
        with self._boards:
            board = self._board(sb.NEW)
            board["start"] = None
            self._save_or_drop(sb.NEW, None, board)
            view = self._view(sb.NEW, sb.NEW, None, board, size)
        self._tell_pictures(sb.NEW)
        return view

    def _save_or_drop(self, key: str, epoch: int | None, board: Mapping[str, Any]) -> None:
        """Save the row, or drop it when nothing is left in it."""
        if board.get("beats") or board.get("start") or board.get("deleted") or sb.place_drafts(board) or \
                sb.place_of(board)["asked"]:  # fmt: skip
            self._save_board(key, epoch, board)
        else:
            self.store.delete_storyboard(key)

    def _next_scene_started(self, kept_start: str | None) -> set[str]:
        """W86: a scene started from the starting-image panel, the one the next new scene's prepared pictures were for:
        the opening's end-picture place empties (the picture sent stays with the opening's record) and the kept
        starting picture it started from (``kept_start``) leaves the row, in one save; every page is told.

        #47: called in the scene start's critical section (the storyboards' lock, then the runtime lock), so no page
        sees the started scene while the row still holds what it used. Returns the drafts the place held that no row
        holds now, for the caller to let go after the lock (:meth:`_let_go`)."""
        try:
            with self._boards:
                board = self._board(sb.NEW)
                gone = sb.place_drafts(board)
                sb.set_place(board, {})
                raw = board.get("start")
                if kept_start is not None and isinstance(raw, Mapping) and raw.get("draft") == kept_start:
                    board["start"] = None
                self._save_or_drop(sb.NEW, None, board)
                held_now = sb.drafts_of(board)
        except Exception as exc:  # noqa: BLE001 - the pictures stay; the user removes them
            _log.warning("the next new scene's pictures were not cleared: %s: %s", type(exc).__name__, exc)
            return set()
        self._tell_pictures(sb.NEW)
        return {d for d in gone if d not in held_now}

    # -- rendering ---------------------------------------------------------------------------------------------------

    def _waiting_now(self) -> int:
        snap = self.snapshot()
        waiting = set()
        for revision in (snap.pending_revision, *snap.queued_revisions):
            rec = None if revision is None else snap.record(revision)
            if rec is None or rec.redo is not None or rec.status not in (Phase.RECEIVED, Phase.QUEUED, Phase.DIRECTING,
                                                                         Phase.DIRECTED):  # fmt: skip
                continue
            waiting.add(int((rec.part or {}).get("direction", rec.revision)))
        return len(waiting)

    def _send_beats(self, key: str, epoch: int | None, board: dict[str, Any], indices: list[int],
                    direct: bool, bare: Iterable[int] = ()) -> list[int]:  # fmt: skip
        """Send the beats ``indices`` in order as directions (never split); each submitted one is saved at once. W86
        (C1): the beats ``bare`` (their end picture is undone, the user went on) are sent without one, exactly as a beat
        that never had one."""
        sent, without = [], set(bare)
        for i in indices:
            b = board["beats"][i]
            keyframe = None if i in without else b.get("keyframe")
            try:
                revision = self.submit_instruction(b["text"], direct=direct, keyframe=keyframe, split=False,
                                                   from_place=False)  # fmt: skip
            except SubmissionRejected as exc:
                b["note"] = f"not sent: {words_or_raise(exc)}"
                self._save_board(key, epoch, board)
                break
            b["revision"], b["direct"], b["note"] = revision, bool(direct), None
            sent.append(revision)
            self._save_board(key, epoch, board)
        return sent

    def _check_beats(self, scope: str, epoch: int | None, board: Mapping[str, Any], indices: list[int],
                     size: tuple[int, int] | None, without_undone: bool) -> list[int]:  # fmt: skip
        """Whether the beats ``indices`` can be sent (raises SubmissionRejected: no words, a picture being made). W86
        (ruling C1, one rule for every undone reason): a beat whose end picture is undone is named in the refusal unless
        the user chose to go on (``without_undone``); returns those beats, to be sent without a picture."""
        undone = self._workable(scope, epoch, board, size).lineage["beats"]
        bare = []
        for i in indices:
            b = board["beats"][i]
            if not (b.get("text") or "").strip():
                raise SubmissionRejected(f"beat {i + 1} has no words yet: say what happens")
            task = self._beat_pictures.get(b["id"])
            if task is not None and task.state in _PENDING:
                raise SubmissionRejected(f"beat {i + 1}'s end picture is being made: make the video when it is done")
            if undone.get(b["id"]) is not None:
                bare.append(i)
        if bare and not without_undone:
            words = "; ".join(f"beat {i + 1}'s {UNDONE_WORDS[undone[board['beats'][i]['id']]]}" for i in bare)
            raise SubmissionRejected(f"{words}: remake {'it' if len(bare) == 1 else 'them'}, or make the video without "
                                     f"{'it' if len(bare) == 1 else 'them'}")  # fmt: skip
        return bare

    def render_storyboard(self, *, start: str | None = None, direct: bool = False,
                          without_undone: bool = False) -> dict[str, Any]:  # fmt: skip
        """Render all (``start`` None: every beat not done, waiting or being made) or Render from here (the beat
        ``start`` and every later one not waiting or being made) of the current scene's storyboard; returns the view
        with ``sent``: the revisions queued. W85: refused while the drive is short of free space. W86 (C1):
        ``without_undone``, the user confirmed: beats whose end picture is undone are sent without one."""
        self._check_open()
        self._check_renders()
        self.check_free_space()
        with self._boards:
            key, epoch = self._board_key("scene")
            snap = self.snapshot()
            if snap.epoch_status not in (EpochStatus.READY, EpochStatus.INITIALIZING):
                raise SubmissionRejected("the scene opening failed: start it again first")
            board = self._board(key)
            states = [s for s, _, _ in self._states(board)]
            indices = sb.renders_all(states) if start is None else sb.renders_from(states, sb.index_of(board, start))
            if not indices:
                raise SubmissionRejected(f"nothing to send: {sb.nothing_to_send(states)}")
            bare = self._check_beats("scene", epoch, board, indices, None, without_undone)
            room = MAX_WAITING_DIRECTIONS - self._waiting_now()
            if len(indices) > room:
                raise SubmissionRejected(f"{len(indices)} beats to send but the queue has room for {max(room, 0)}: "
                                         "wait until some are made, or make the video from a later beat")  # fmt: skip
            deleted = board.pop("deleted", None)  # W44: sending is a change: a deleted beat is no longer put back
            sent = self._send_beats(key, epoch, board, indices, direct, bare)
            view = {**self._view("scene", key, epoch, board, None), "queued": sent}
        self._forget_deleted(deleted, board)
        return view

    def _forget_deleted(self, deleted: Any, board: Mapping[str, Any]) -> None:
        """A deleted beat that can no longer be put back: its pictures go (unless the board still holds them)."""
        if isinstance(deleted, Mapping):
            self._let_go(sb.drafts_of({"beats": [deleted.get("beat") or {}]}) - sb.drafts_of(board))

    def storyboard_opening(self, size: tuple[int, int], *, without_undone: bool = False) -> dict[str, Any]:
        """What the new scene's Render all starts the scene with (raises SubmissionRejected when it cannot): the
        starting picture's file and how it was made, beat 1's words and keyframe (W86, C1: None when it is undone and
        the user went on)."""
        with self._boards:
            board = self._board(sb.NEW)
            raw = board.get("start")
            start = self._draft_or_none(raw.get("draft")) if isinstance(raw, Mapping) else None
            if start is None:
                raise SubmissionRejected("the storyboard has no starting picture: choose one first")
            if (start["width"], start["height"]) != tuple(size):
                raise SubmissionRejected(f"the starting picture is {start['width']}x{start['height']}, not the next "
                                         f"scene's {size[0]}x{size[1]}: set it again (or pick that size)")  # fmt: skip
            if not board["beats"]:
                raise SubmissionRejected("the storyboard has no beats yet")
            bare = self._check_beats(sb.NEW, None, board, list(range(len(board["beats"]))), tuple(size), without_undone)
            if len(board["beats"]) - 1 > MAX_WAITING_DIRECTIONS:
                raise SubmissionRejected(f"at most {MAX_WAITING_DIRECTIONS} beats can wait behind the opening")
            path = self._keyframes.path(self._keyframes.draft(raw["draft"])["file"])
            first = board["beats"][0]
            made = raw.get("start_record") or raw.get("framing")
            return {"path": path, "start": dict(made) if isinstance(made, Mapping) else None, "text": first["text"],
                    "keyframe": None if 0 in bare else first.get("keyframe")}  # fmt: skip

    def start_storyboard(self, size: tuple[int, int], *, direct: bool = False, without_undone: bool = False,
                         **extra: Any) -> dict[str, Any]:  # fmt: skip
        """The new scene's Make the video: beat 1 opens the scene from the starting picture, the later beats are queued
        behind it and the storyboard becomes the scene's, all in one step (W66). ``extra``: the seed panel's references
        and cast (:meth:`~.runtime_seed.SeedMixin.submit_seed`). Returns the scene storyboard's view with ``queued``: the
        revisions, the opening's first."""
        self._check_open()
        with self._boards:
            inputs = self.storyboard_opening(size, without_undone=without_undone)
            board = self._board(sb.NEW)
            start = self._board_start(sb.NEW, board, 0, [(i, direct) for i in range(1, len(board["beats"]))], size)
            revision = self.submit_seed(Path(inputs["path"]), inputs["text"], size=size, direct=direct, exact=True,
                                        start=inputs["start"], keyframe=inputs["keyframe"], board=start, **extra)  # fmt: skip
            sent = [start.board["beats"][i]["revision"] for i, _ in start.behind]
            record = self.snapshot().record(revision) or self.store_record(revision)
            epoch = self.snapshot().epoch if record is None else record.epoch
            view = self._view("scene", sb.scene_scope(epoch), epoch, start.board, None)
        return {**view, "queued": [revision, *sent]}

    def _again_start(self, session: Any, opening: Any) -> BoardStart | None:
        """The storyboard a failed scene starts again with (None: it has none): the beat that was its ``opening``, and
        the beats that only went down with it (``domain/storyboard.py`` ``again``), each with its own director setting
        and its end picture as it is now."""
        key = sb.scene_scope(session.epoch)
        board = self._board(key)
        if not board["beats"]:
            return None
        first, behind, own = sb.again(board, self._record_of(), opening.revision)
        return self._board_start(key, board, first, [(i, bool(board["beats"][i].get("direct"))) for i in behind],
                                 self._size_of(session), own)  # fmt: skip

    def _board_start(self, scope: str, board: Mapping[str, Any], opening: int | None,
                     behind: Iterable[tuple[int, bool]], size: tuple[int, int],
                     own: int | None = None) -> BoardStart:  # fmt: skip
        """``board`` as a new scene starts with it: its beat ``opening`` and, queued behind it in order, its beats
        ``behind`` (each with whether it is sent as typed) up to the first that cannot be sent: it and those after it
        stay planned and say why. ``own``: a beat whose own video failed; none after it is sent either."""
        undone = self._workable(scope if scope == sb.NEW else "scene", None if scope == sb.NEW else int(scope.split(":", 1)[1]),
                                board, size).lineage["beats"]  # fmt: skip
        kept = copy.deepcopy(dict(board))
        deleted = kept.pop("deleted", None)  # W44: a deleted beat is no longer put back
        # W86: the row's end-picture place was prepared for the scene now starting (the next new scene's opening) or
        # for a scene that can no longer be directed (a failed one): it does not become the new scene's next direction's.
        kept.pop(sb.PLACE, None)
        beats, directions, blocked, bare = kept["beats"], [], None, []
        for i, direct in behind:
            if blocked is None and own is not None and i > own:
                blocked = (own, OWN_FAILURE)
            if blocked is None:
                request, reason = self._beat_request(beats[i], size, undone.get(beats[i]["id"]))
                if reason is None:
                    directions.append((i, InstructionSubmitted(beats[i]["text"], self._clock(), direct, request)))
                    if undone.get(beats[i]["id"]) is not None:
                        bare.append(i)
                    continue
                blocked = (i, reason)
            note = blocked[1] if i == blocked[0] else BEFORE_IT.format(beat=blocked[0] + 1)
            beats[i].update(revision=None, note=NOT_SENT.format(reason=note))
        request = None
        if opening is not None:
            request = self._beat_request(beats[opening], size, undone.get(beats[opening]["id"]))[0]
            if undone.get(beats[opening]["id"]) is not None:
                bare.insert(0, opening)
        return BoardStart(scope, kept, opening, request, tuple(directions), blocked, deleted, tuple(bare))

    def _beat_request(self, b: Mapping[str, Any], size: tuple[int, int],
                      undone: str | None = None) -> tuple[dict[str, Any] | None, str | None]:  # fmt: skip
        """A beat's end picture as it is submitted (None: it has none), and why the beat cannot be sent (None: it
        can). W86 (ruling C1): an end picture that is undone (``undone``: why; also gone, changed or of another size) no
        longer holds the beat back: it is sent without one."""
        if not (b.get("text") or "").strip():
            return None, "it has no words"
        task = self._beat_pictures.get(b["id"])
        if task is not None and task.state in _PENDING:
            return None, "its end picture is still being made"
        draft = None if b.get("keyframe") is None or undone is not None else self._draft_or_none(b["keyframe"])
        if draft is None or (draft["width"], draft["height"]) != tuple(size):
            return None, None
        return self._keyframe_request(draft["id"], width=size[0], height=size[1]), None

    # -- W44: a beat's end picture ----------------------------------------------------------------------------------

    def make_beat_picture(self, scope: str, beat_id: str, *, end: str | None = None, direct: bool = False,
                          again: bool = False, size: tuple[int, int] | None = None,
                          cast: Sequence[str] | None = None) -> dict[str, Any]:  # fmt: skip
        """Make the beat's end picture (the user confirmed its words, asked to try again, or edited "Ends on"): the
        director describes the moment the beat ends on from the picture the beat starts from and its words (``end``
        given: that description; ``again``: Try again, the beat's "Ends on" as it is when it was written for these
        words; ``direct``, the director off: the words themselves), then the image model edits that
        picture into it through the keyframe edit path. Runs in the background: the view's ``picture`` follows it, and
        the picture joins the beat's history when it is made. Returns the view. #28: ``cast``, the next new scene's
        storyboard's only (``new``), the actors chosen in the seed panel (ids): its edit fuses their picture LoRAs (none
        sent: none, as before)."""
        self._check_open()
        self._check_gpu(GpuWork.END_PICTURE)  # W45 (F1): not while another job holds the GPU
        if cast is not None and scope != sb.NEW:
            raise SubmissionRejected("a cast goes only with a picture for the next new scene")
        seed_cast = self.checked_seed_cast(cast) or ()
        note = self._pictures_note()
        if note is not None:
            raise SubmissionRejected(note)
        if end is not None:
            end = " ".join(str(end).split())
            if not end:
                raise SubmissionRejected("say what the end picture shows")
            if len(end) > MAX_DESCRIPTION_CHARS:
                raise SubmissionRejected(f"an end picture's description is at most {MAX_DESCRIPTION_CHARS} characters")
        with self._boards:
            key, epoch = self._board_key(scope)
            board = self._board(key)
            i = sb.index_of(board, beat_id)
            b = board["beats"][i]
            state = self._states(board)[i][0]
            if state in (sb.QUEUED, sb.RENDERING):
                raise SubmissionRejected(f"beat {i + 1} is on its way to the video model: its end picture stays as it "
                                         "is")  # fmt: skip
            if state == sb.DONE:
                raise SubmissionRejected(f"beat {i + 1}'s video is made: duplicate the beat to change its end picture")
            words = (b.get("text") or "").strip()
            if not words:
                raise SubmissionRejected(f"beat {i + 1} has no words yet: say what happens first")
            if scope == sb.NEW:
                raw = board.get("start")
                if not (isinstance(raw, Mapping) and self._draft_or_none(raw.get("draft"))):
                    raise SubmissionRejected("choose the starting picture first")
            saved = b.get("end") if isinstance(b.get("end"), Mapping) else None
            # W86: an "Ends on" the user wrote for these words is never rewritten by the director (Make the end picture
            # after a stop or a restart, a remake), as Try again keeps one written for them.
            written = saved is not None and saved.get("words") == (b.get("text") or "")
            keep = end is None and written and (again or saved.get("origin") == sb.END_USER)
            task = _BeatPicture(secrets.token_hex(6), scope, key, beat_id, words, saved["text"] if keep else end,
                                bool(direct), size, cast=seed_cast)  # fmt: skip
            # W46a: GPU work of the GPU owner's from now until it is made or fails (or a newer request replaces it): its
            # director step and its edit, which has a claim of its own until its last use of the GPU. Asked again and
            # claimed in one step, before anything changes.
            with self._gpu.accepting(task.claim, GpuWork.END_PICTURE):
                earlier = self._beat_pictures.get(beat_id)
                self._beat_pictures[beat_id] = task
                try:
                    if end is not None:
                        b["end"] = {"text": end, "origin": sb.END_USER, "words": b.get("text") or "",
                                    "failure": None}  # fmt: skip
                    b["asked"] = True  # W86: asked for; undone if it never comes (left, failed, a close or a crash)
                    self._save_board(key, epoch, board)
                    view = self._view(scope, key, epoch, board, size)
                    threading.Thread(target=self._run_beat_picture, args=(task,), name="storyboard-picture",
                                     daemon=True).start()  # fmt: skip
                except BaseException:
                    if earlier is None:
                        self._beat_pictures.pop(beat_id, None)
                    else:
                        self._beat_pictures[beat_id] = earlier  # it was not replaced
                    raise
                if earlier is not None:  # a newer request replaces an earlier one (its result is let go)
                    self._gpu.release(earlier.claim)
        return view

    def wait_beat_picture(self, beat_id: str, timeout_s: float) -> dict[str, Any] | None:
        """Block until the beat's end-picture request is made or failed (tests, harnesses); its view (None: none)."""
        deadline = time.monotonic() + timeout_s
        while True:
            task = self._beat_pictures.get(beat_id)
            if task is None or task.state not in _PENDING:
                return None if task is None else self._task_view(task)
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError(f"the end picture of {beat_id} is still {task.state} after {timeout_s:g}s")
            with self._changed:
                self._changed.wait(min(left, 0.05))

    def _task_view(self, task: _BeatPicture) -> dict[str, Any]:
        """The request as the page shows it, with whether its edit unloads or unloaded the video model (ADR 0031)."""
        job = self._keyframe_jobs.get(task.job_id) if task.job_id else None
        return {**task.view(), "swapped": job is not None and job.swapped,
                "unloading": job is not None and job.state == "unloading"}  # fmt: skip

    def _picture_changed(self) -> None:
        with self._changed:
            self._changed.notify_all()

    def _board_pictures_pending(self, epoch: int) -> bool:
        """W83: whether scene ``epoch``'s storyboard has end pictures being made that stop when it is left (W86: not one
        whose image-model edit already runs)."""
        key = sb.scene_scope(epoch)
        with self._boards:
            return any(task.key == key and task.state in _PENDING and not self._edit_runs(task)
                       for task in self._beat_pictures.values())  # fmt: skip

    def _stop_replaced_pictures(self, epoch: int, *, moved: bool = False) -> None:
        """W47s: a new starting picture replaced the scene ``epoch``: its storyboard's end pictures not made yet are for
        it, so they stop (the Owner's decision of 2026-11-29, ADR 0024). A request still waiting for an earlier picture
        or for the director is dropped (its thread finds it superseded at its next check); one whose image-model edit
        was asked and waits stops with that edit (:meth:`~.runtime_keyframes.KeyframesMixin._stop_replaced_keyframe_work`).
        Its card shows nothing of it. W86 (ruling C2): one whose edit klein already runs goes on, and its picture becomes
        the beat's, as if the scene had not been left. The new scene's storyboard (``new``) is not touched. W66:
        ``moved``, its storyboard is the new scene's now (it started again): the card says that the picture was stopped,
        and Try again makes it there (a picture that still arrives is let go)."""
        if not epoch:
            return
        key = sb.scene_scope(epoch)
        with self._boards:
            gone = [beat for beat, task in self._beat_pictures.items()
                    if task.key == key and task.state in _PENDING and (moved or not self._edit_runs(task))]  # fmt: skip
            for beat in gone:
                task = self._beat_pictures.pop(beat)
                self._gpu.release(task.claim)
                if moved:  # a request of its own, so the stopped one's thread finds itself superseded
                    self._beat_pictures[beat] = dataclasses.replace(
                        task, token=secrets.token_hex(6), state=FAILED, after=None, error=STARTED_AGAIN, job_id=None)
        if gone:
            _log.info("%d end picture(s) of the replaced scene %d stopped", len(gone), epoch)
            self._picture_changed()

    def _edit_runs(self, task: _BeatPicture) -> bool:
        """W86 (ruling C2): whether the request's image-model edit already runs (it is kept when its scene is left:
        ``_stop_replaced_keyframe_work`` stopped every edit of that scene that had not started)."""
        job = self._keyframe_jobs.get(task.job_id) if task.job_id else None
        return job is not None and job.stopped is None and job.state not in ("waiting", "done", "failed")

    def _current(self, task: _BeatPicture) -> bool:
        return self._beat_pictures.get(task.beat) is task

    def _run_beat_picture(self, task: _BeatPicture) -> None:
        try:
            base, keyframe, path, made_from, scene, segment = self._await_earlier_pictures(task)
            end = task.end
            if end is None:
                end = self._describe_end(task, path, scene)
            task.state = MAKING
            stills = self.stills
            task.loading = stills is not None and not or_cannot(stills.resident, True)
            task.slow = stills is not None and or_cannot(stills.loads_in_parts, False)
            self._picture_changed()
            new = task.scope == sb.NEW
            job = self.start_keyframe_edit(base, end, keyframe=keyframe, opening=new,
                                           size=task.size, scene_epoch=self._board_epoch(task),
                                           beat=task.beat, beat_request=True,
                                           cast=task.cast if new and task.cast else None)  # fmt: skip
            task.job_id = job["id"]
            done = self._wait_edit(job["id"])
            if done["state"] != "done" or not done.get("result"):
                task.error_code = done.get("error_code")
                raise _PictureFailed(done.get("error") or PICTURE_FAILED)
            self._attach_picture(task, done["result"]["id"], made_from, segment)
        except _Superseded:
            pass
        except Exception as exc:  # noqa: BLE001 - the card shows why
            self._gpu.release(task.claim)  # before its state: whoever sees it failed finds the GPU free of it
            page_errors.log_failure(_log, "end picture failed", exc)
            task.state, task.error = FAILED, clip_error(page_errors.page_text(exc, PICTURE_FAILED))
        finally:
            self._gpu.release(task.claim)
            self._picture_changed()

    def _await_earlier_pictures(self, task: _BeatPicture) -> tuple[str, str | None, Path, str | None, str | None,
                                                                    str | None]:  # fmt: skip
        """Wait while an earlier beat's end picture is being made (each picture is made from the one before it), then
        what this one starts from: the edit's base and keyframe, the picture's file, the draft it follows (None: the
        scene's last frame), the scene's description (for the director) and (W86) the segment whose last frame it is."""
        deadline = time.monotonic() + KEYFRAME_TIMEOUT_S
        while True:
            if self._closed:
                raise _Superseded()
            with self._boards:
                if not self._current(task):
                    raise _Superseded()
                board = self._board(task.key)
                try:
                    i = sb.index_of(board, task.beat)
                except KeyError:
                    raise _Superseded() from None
                waiting = [j for j, b in enumerate(board["beats"][:i])
                           if (t := self._beat_pictures.get(b["id"])) is not None and t.state in _PENDING]  # fmt: skip
                if not waiting:
                    task.after = None
                    return self._picture_base(task.scope, board, i, self._board_epoch(task), task.size)
            task.state, task.after = WAITING, waiting[-1] + 1
            if time.monotonic() > deadline:
                raise _PictureFailed(f"beat {task.after}'s end picture took too long; try again when it is made")
            with self._changed:
                self._changed.wait(0.05)

    def _picture_base(self, scope: str, board: Mapping[str, Any], i: int, epoch: int | None,
                      size: tuple[int, int] | None) -> tuple[str, str | None, Path, str | None, str | None, str | None]:  # fmt: skip
        """What beat ``i``'s end picture is made from now: the nearest earlier beat's workable end picture (W86, T8: an
        undone one is skipped), else the new scene's starting picture, else the scene's last frame (its segment is
        recorded with the picture, so the picture is undone once that segment is deleted)."""
        seen = self._workable(scope, epoch, board, size)
        for j in range(i - 1, -1, -1):
            earlier = seen.usable[j]
            if earlier is not None:
                return "keyframe", earlier["id"], self._keyframes.path(self._keyframes.draft(earlier["id"])["file"]), \
                    earlier["id"], self._scene_text(scope), None  # fmt: skip
        if scope == sb.NEW:
            start = seen.start
            if start is None:
                raise SubmissionRejected("choose the starting picture first")
            return "keyframe", start["id"], self._keyframes.path(self._keyframes.draft(start["id"])["file"]), \
                start["id"], None, None  # fmt: skip
        snap = self.snapshot()
        anchor = snap.head_anchor
        if anchor is None:
            raise SubmissionRejected("the scene has no last frame yet")
        return "last", None, Path(anchor.path), None, self._scene_text(scope), snap.head_bundle_id

    def _scene_text(self, scope: str) -> str | None:
        if scope == sb.NEW:
            return None
        context = self.snapshot().context
        return context.appearance or None

    def _describe_end(self, task: _BeatPicture, start: Path, scene: str | None) -> str:
        """The end picture's description: the director's (shown on the card as "Ends on"), else the words."""
        failure = None
        origin = sb.END_WORDS
        text = None
        if not task.direct and self.director.describes_end_frames:
            task.state = DESCRIBING
            self._picture_changed()
            result = self.director.describe_end_frame(start, task.words, scene=scene)
            text = getattr(result, "text", None)
            if text:
                origin = sb.END_DIRECTOR
            else:
                failure = getattr(result, "failure", None) or "the director wrote nothing usable"
        if not text:
            text = words_as_end(task.words)
        text = " ".join(str(text).split())[:MAX_DESCRIPTION_CHARS]
        with self._boards:
            if not self._current(task):
                raise _Superseded()
            key, epoch = task.key, self._board_epoch(task)
            board = self._board(key)
            try:
                b = board["beats"][sb.index_of(board, task.beat)]
            except KeyError:
                raise _Superseded() from None
            b["end"] = {"text": text, "origin": origin, "words": b.get("text") or "", "failure": failure}
            self._save_board(key, epoch, board)
        return text

    @staticmethod
    def _board_epoch(task: _BeatPicture) -> int | None:
        return None if task.key == sb.NEW else int(task.key.split(":", 1)[1])

    def _wait_edit(self, job_id: str) -> dict[str, Any]:
        """The edit's end, once the GPU lane no longer runs it either (its job says it is done from inside its lane
        item: whoever sees the beat's picture made then finds the GPU free of it)."""
        deadline = time.monotonic() + KEYFRAME_TIMEOUT_S
        while True:
            view = self.keyframe_job(job_id)
            lane = self._gpu.lane
            running = None if lane is None else getattr(lane.running, "job_id", None)
            if view["state"] in ("done", "failed") and running != job_id:
                return view
            if self._closed or time.monotonic() > deadline:
                raise _PictureFailed("it was not made in time; try again")
            with self._changed:
                self._changed.wait(0.05)

    def _attach_picture(self, task: _BeatPicture, draft: str, made_from: str | None, segment: str | None = None) -> None:
        """The made picture (W86: already in the beat's history, placed by its edit) becomes the beat's end picture; a
        superseded request's picture, or one whose beat is gone, leaves the history and is let go."""
        dropped: list[str] = []
        attached = False
        with self._boards:
            board = self._board(task.key)
            try:
                b = board["beats"][sb.index_of(board, task.beat)]
            except KeyError:
                b = None
            if self._current(task):
                if b is not None:
                    dropped = sb.set_picture(b, draft, made_from, segment)
                    b["note"] = None
                    b.pop("asked", None)  # made: no longer only asked for
                    self._save_board(task.key, self._board_epoch(task), board)
                    attached = True
                self._gpu.release(task.claim)  # before its state: whoever sees it made finds the GPU free of it
                task.state = MADE
            elif b is not None and sb.unjoin_picture(b, draft):
                self._save_board(task.key, self._board_epoch(task), board)
        self._let_go(set(dropped) if attached else {draft})

    # -- Show tips (Settings > General) -----------------------------------------------------------------------------

    def tips_view(self) -> dict[str, Any]:
        shown = self.store.load_preferences().get(TIPS_PREFERENCE_KEY, TIPS_DEFAULT)
        return {"shown": shown if isinstance(shown, bool) else TIPS_DEFAULT, "default": TIPS_DEFAULT}

    def set_tips(self, shown: bool) -> dict[str, Any]:
        """The page's tips shown or hidden (every hint line and tip; nothing they describe changes)."""
        if not isinstance(shown, bool):
            raise SubmissionRejected("tips are shown or hidden")
        with self._lock:
            preferences = dict(self.store.load_preferences())
            preferences[TIPS_PREFERENCE_KEY] = shown
            self.store.save_preferences(preferences)
        return self.tips_view()

    # -- the movement suggestion -----------------------------------------------------------------------------------

    def suggest_movement(self, scope: str, beat_id: str, *, size: tuple[int, int] | None = None) -> dict[str, Any]:
        """The director's suggestion of the movement from the previous end picture (or the start) to this beat's one
        (a suggestion only: the page shows it to edit or accept)."""
        self._check_open()
        if not self.director.suggests_movement:
            raise SubmissionRejected("this launch's director cannot suggest the movement")
        with self._boards:
            key, epoch = self._board_key(scope)
            board = self._board(key)
            i = sb.index_of(board, beat_id)
            end = self._draft_or_none(board["beats"][i].get("keyframe"))
            if end is None:
                raise SubmissionRejected("make this beat's end picture first: the suggestion reads it")
            start_path, start_label = self._beat_start(scope, board, i, self._workable(scope, epoch, board, size))
        end_path = self._keyframes.path(self._keyframes.draft(end["id"])["file"])
        try:
            result = self.director.suggest_movement(start_path, end_path)
        except Unsupported:
            raise SubmissionRejected("this launch's director cannot suggest the movement") from None
        text = getattr(result, "text", None)
        return {"text": text, "failure": failure_words(getattr(result, "failure", None)), "from": start_label,
                "ms": getattr(result, "ms", None)}  # fmt: skip

    def _beat_start(self, scope: str, board: Mapping[str, Any], i: int, seen: Any) -> tuple[Path, str]:
        """The picture a beat starts from as far as the storyboard knows: the nearest earlier beat's keyframe, else
        the new scene's starting picture or the current scene's last frame (W86, T8: an undone picture is skipped)."""
        for j in range(i - 1, -1, -1):
            earlier = seen.usable[j]
            if earlier is not None:
                return self._keyframes.path(self._keyframes.draft(earlier["id"])["file"]), f"beat {j + 1}'s end picture"
        if scope == sb.NEW:
            start = seen.start
            if start is None:
                raise SubmissionRejected("choose the starting picture first")
            return self._keyframes.path(self._keyframes.draft(start["id"])["file"]), "the starting picture"
        anchor = self.snapshot().head_anchor
        if anchor is None:
            raise SubmissionRejected("the scene has no last frame yet")
        return Path(anchor.path), "the scene's last frame"
