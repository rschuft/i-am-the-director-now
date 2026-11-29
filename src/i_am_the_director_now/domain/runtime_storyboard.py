"""Storyboards (post-S13 W42): keeping the beats, sending them into the direction queue, the movement suggestion.

See ``domain/storyboard.py`` for what a storyboard is. This mixin keeps each storyboard in the store (one row per
scope), reads each beat's state from the revision it was sent as, and sends beats as W41 keyframe directions:
:meth:`StoryboardMixin.render_storyboard` (Render all / Render from here) for the current scene, and
:meth:`StoryboardMixin.storyboard_opening` + :meth:`StoryboardMixin.storyboard_started` around the starting-image
submission for the new scene (beat 1 is the opening). A beat that waits is edited in its place in line
(:meth:`~.runtime_directions.DirectionsMixin.edit_queued`) and removed with the queue's own removal.

The pictures a storyboard holds (its starting picture and its beats' keyframes) are keyframe drafts: the keyframe
collector keeps every draft a saved storyboard names (:meth:`StoryboardMixin._storyboard_drafts`), across restarts.
"""

from __future__ import annotations

import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import i_am_the_director_now.domain.storyboard as sb
from i_am_the_director_now.domain.coordinator import SubmissionRejected
from i_am_the_director_now.domain.coordinator_records import MAX_WAITING_DIRECTIONS
from i_am_the_director_now.domain.runtime_keyframes import draft_view
from i_am_the_director_now.domain.runtime_support import _log
from i_am_the_director_now.domain.types import EpochStatus, Phase
from i_am_the_director_now.inference import recipe
from i_am_the_director_now.media import keyframes as kf
from i_am_the_director_now.media.anchors import AnchorError

_UNSET: Any = object()
TIPS_PREFERENCE_KEY = "show_tips"  # Settings > General "Show tips" (W42)
TIPS_DEFAULT = True


class StoryboardMixin:
    """Keeps the storyboards of :class:`~.runtime_core.SceneRuntime`."""

    def _init_storyboards(self) -> None:
        self._boards = threading.RLock()  # one storyboard change at a time (never held while the store is read alone)

    # -- where ------------------------------------------------------------------------------------------------

    def _board_key(self, scope: str) -> tuple[str, int | None]:
        if scope == sb.NEW:
            return sb.NEW, None
        if scope != "scene":
            raise SubmissionRejected("a storyboard is the new scene's (new) or the current scene's (scene)")
        snap = self._coordinator.snapshot()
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
        profile = self._coordinator.snapshot().profile
        return profile.width, profile.height

    # -- the view ----------------------------------------------------------------------------------------------

    def _states(self, board: Mapping[str, Any]) -> list[tuple[str, str | None, Any]]:
        snap = self._coordinator.snapshot()

        def lookup(revision: int) -> Any:
            return snap.record(revision) or self.store.load_record(revision)

        out = []
        for b in board["beats"]:
            rec = sb.current_record(lookup, b.get("revision"))
            state, note = sb.state_of(rec)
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

    def _view(self, scope: str, key: str, epoch: int | None, board: Mapping[str, Any],
              size: tuple[int, int] | None) -> dict[str, Any]:  # fmt: skip
        width, height = self._scope_size(scope, size)
        states = self._states(board)
        raw = board.get("start")
        start = self._draft_or_none(raw.get("draft")) if isinstance(raw, Mapping) else None
        keyframes = [self._draft_or_none(b.get("keyframe")) for b in board["beats"]]
        beats = []
        for i, (b, (state, note, rec)) in enumerate(zip(board["beats"], states)):
            keyframe = keyframes[i]
            sources = self._edit_sources(scope, start, keyframes[:i])
            before = [s for s, _, _ in states[:i]]
            real = scope != sb.NEW and all(s == sb.DONE for s in before) and not any(
                sb.is_sent(s) for s, _, _ in states)  # fmt: skip
            other_size = keyframe is not None and (keyframe["width"], keyframe["height"]) != (width, height)
            beats.append({
                "id": b["id"], "index": i + 1, "text": b.get("text") or "", "keyframe": keyframe,
                "keyframe_missing": b.get("keyframe") is not None and keyframe is None,
                "keyframe_other_size": other_size, "state": state, "state_label": sb.STATE_LABELS[state],
                "note": note if note is not None else b.get("note"),
                "revision": None if rec is None else rec.revision, "job_id": None if rec is None else rec.job_id,
                "segment": None if rec is None or rec.status is not Phase.PUBLISHED else rec.result.bundle_id,
                "opening": scope == sb.NEW and i == 0 or (rec is not None and str(rec.kind) == "seeded_opening"),
                "direct": b.get("direct"),
                # What an image-model edit of this beat's keyframe starts from by default, and the other choices.
                "edit_sources": sources, "edit_default": sources[0]["id"] if sources else None,
                "preview_from": self._preview_from(scope, i, start, keyframes[:i], real),
            })  # fmt: skip
        if start is not None:
            start = {**start, "other_size": (start["width"], start["height"]) != (width, height)}
        snap = self._coordinator.snapshot()
        scene_ready = scope != sb.NEW and snap.epoch_status in (EpochStatus.READY, EpochStatus.INITIALIZING)
        plain = [s for s, _, _ in states]
        return {"scope": scope, "key": key, "epoch": epoch, "size": {"width": width, "height": height},
                "start": start, "beats": beats, "max_beats": sb.MAX_BEATS,
                "render_all": [board["beats"][i]["id"] for i in sb.renders_all(plain)],
                "can_render": scene_ready or (scope == sb.NEW and start is not None and bool(beats)),
                "sent": any(sb.is_sent(s) for s in plain), "redo_note": sb.NO_REDO_CASCADE,
                "suggest": callable(getattr(self.director, "suggest_movement", None))}  # fmt: skip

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
                            "label": f"Beat {j + 1}'s keyframe"})  # fmt: skip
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
                return {"from_keyframe": earlier[j]["id"], "approximate": True, "label": f"beat {j + 1}'s keyframe"}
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
            try:
                change(board, self._states(board))
            except sb.StoryboardRejected as exc:
                raise SubmissionRejected(str(exc)) from None
            self._save_board(key, epoch, board)
            return self._view(scope, key, epoch, board, size)

    def _checked_keyframe(self, keyframe: Any) -> str | None:
        if keyframe is None:
            return None
        if not kf.is_draft_id(keyframe):
            raise SubmissionRejected("not a keyframe's id")
        try:
            self._keyframes.draft(keyframe)
        except kf.KeyframeMissing as exc:
            raise SubmissionRejected(str(exc)) from None
        with self._lock:
            self._unsent_keyframes.discard(keyframe)  # the storyboard holds it now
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

        return self._keyed(lambda: self._change(scope, size, change))

    def update_beat(self, scope: str, beat_id: str, *, text: Any = _UNSET, keyframe: Any = _UNSET,
                    size: tuple[int, int] | None = None) -> dict[str, Any]:  # fmt: skip
        """Change a beat's words and/or keyframe (None: none). A queued beat is made anew in its place in line; a
        beat being made or already made is not changed (duplicate it)."""
        if keyframe is not _UNSET:
            keyframe = self._checked_keyframe(keyframe)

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
                    raise sb.StoryboardRejected(str(exc)) from None
            elif state == sb.FAILED or b.get("revision") is not None:
                b["revision"] = None  # changed after it failed or left the queue: a draft again
            b["text"], b["keyframe"], b["note"] = new_text, new_keyframe, None

        return self._keyed(lambda: self._change(scope, size, change))

    def duplicate_beat(self, scope: str, beat_id: str, *, size: tuple[int, int] | None = None) -> dict[str, Any]:
        """A draft copy of a beat right after it (the same words and keyframe)."""

        def change(board: dict[str, Any], states: list[Any]) -> None:
            if len(board["beats"]) >= sb.MAX_BEATS:
                raise sb.StoryboardRejected(f"a storyboard has at most {sb.MAX_BEATS} beats")
            i = sb.index_of(board, beat_id)
            source = board["beats"][i]
            board["beats"].insert(i + 1, sb.beat(source.get("text") or "", source.get("keyframe")))

        return self._keyed(lambda: self._change(scope, size, change))

    def delete_beat(self, scope: str, beat_id: str, *, size: tuple[int, int] | None = None) -> dict[str, Any]:
        """Take a beat out of the storyboard; a queued one leaves the queue too (a made one stays in History)."""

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
                    raise sb.StoryboardRejected(str(exc)) from None
            del board["beats"][i]

        return self._keyed(lambda: self._change(scope, size, change))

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

        return self._keyed(lambda: self._change(scope, size, change))

    def clear_storyboard(self, scope: str, *, size: tuple[int, int] | None = None) -> dict[str, Any]:
        """The storyboard goes (its pictures are collected); refused while a beat waits or is being made."""
        self._check_open()
        with self._boards:
            key, epoch = self._board_key(scope)
            board = self._board(key)
            if any(sb.is_sent(s) for s, _, _ in self._states(board)):
                raise SubmissionRejected("beats are waiting or being made: Stop the queue first, or wait")
            self.store.delete_storyboard(key)
            return self._view(scope, key, epoch, sb.empty(), size)

    @staticmethod
    def _keyed(call: Any) -> dict[str, Any]:
        try:
            return call()
        except KeyError as exc:
            raise KeyError(str(exc).strip("'\"")) from None

    # -- the new scene's starting picture -----------------------------------------------------------------------

    def set_storyboard_start(self, *, size: tuple[int, int], image: Path | None = None, start_image: str | None = None,
                             frame: Mapping[str, Any] | None = None) -> dict[str, Any]:  # fmt: skip
        """The new scene's starting picture for its storyboard: an upload (cut as the opening will be: the dragged
        window ``frame``, else around the faces) or a Fit / Generate result ``start_image``, kept at ``size``."""
        self._check_open()
        try:
            width, height = recipe.check_size(*size)
        except (TypeError, ValueError) as exc:
            raise SubmissionRejected(str(exc)) from None
        work_id = kf.new_id("w")
        work = self._keyframes.work_dir(work_id)
        try:
            work.mkdir(parents=True, exist_ok=True)
            how: dict[str, Any] = {}
            if start_image is not None:
                runner = getattr(self, "start_images", None)
                if runner is None:
                    raise SubmissionRejected("starting images are not made in this runtime")
                from i_am_the_director_now.imagegen.start_jobs import StartRejected

                try:
                    made, record = runner.take(start_image, (width, height))
                except StartRejected as exc:
                    raise SubmissionRejected(str(exc)) from None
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
                except AnchorError as exc:
                    raise SubmissionRejected(f"unusable image: {exc}") from None
                how = {"framing": None if framing is None else framing.record()}
            try:
                record = self._keyframes.store_draft(picture, width, height, how, source=kf.START)
            except AnchorError as exc:
                raise SubmissionRejected(f"unusable picture: {exc}") from None
        finally:
            self._keyframes.discard_work(work_id)
        if start_image is not None:
            try:
                self.start_images.discard(start_image)  # the storyboard holds the picture now
            except Exception as exc:  # noqa: BLE001 - a leftover is the Storage tab's to clear
                _log.warning("start image not discarded: %s: %s", type(exc).__name__, exc)
        with self._boards:
            board = self._board(sb.NEW)
            board["start"] = {"draft": record["id"], **how}
            self._save_board(sb.NEW, None, board)
            return self._view(sb.NEW, sb.NEW, None, board, (width, height))

    # -- rendering ---------------------------------------------------------------------------------------------------

    def _waiting_now(self) -> int:
        snap = self._coordinator.snapshot()
        waiting = set()
        for revision in (snap.pending_revision, *snap.queued_revisions):
            rec = None if revision is None else snap.record(revision)
            if rec is None or rec.redo is not None or rec.status not in (Phase.RECEIVED, Phase.QUEUED, Phase.DIRECTING,
                                                                         Phase.DIRECTED):  # fmt: skip
                continue
            waiting.add(int((rec.part or {}).get("direction", rec.revision)))
        return len(waiting)

    def _send_beats(self, key: str, epoch: int | None, board: dict[str, Any], indices: list[int],
                    direct: bool) -> list[int]:  # fmt: skip
        """Send the beats ``indices`` in order as directions (never split); each submitted one is saved at once."""
        sent = []
        for i in indices:
            b = board["beats"][i]
            try:
                revision = self.submit_instruction(b["text"], direct=direct, keyframe=b.get("keyframe"), split=False)
            except SubmissionRejected as exc:
                b["note"] = f"not sent: {exc}"
                self._save_board(key, epoch, board)
                break
            b["revision"], b["direct"], b["note"] = revision, bool(direct), None
            sent.append(revision)
            self._save_board(key, epoch, board)
        return sent

    def _check_beats(self, board: Mapping[str, Any], indices: list[int]) -> None:
        for i in indices:
            b = board["beats"][i]
            if not (b.get("text") or "").strip():
                raise SubmissionRejected(f"beat {i + 1} has no words yet: say what happens")
            if b.get("keyframe") is not None and self._draft_or_none(b["keyframe"]) is None:
                raise SubmissionRejected(f"beat {i + 1}'s keyframe is gone: set it again")

    def render_storyboard(self, *, start: str | None = None, direct: bool = False) -> dict[str, Any]:
        """Render all (``start`` None: every beat not done, waiting or being made) or Render from here (the beat
        ``start`` and every later one not waiting or being made) of the current scene's storyboard; returns the view
        with ``sent``: the revisions queued."""
        self._check_open()
        self._check_renders()
        with self._boards:
            key, epoch = self._board_key("scene")
            snap = self._coordinator.snapshot()
            if snap.epoch_status not in (EpochStatus.READY, EpochStatus.INITIALIZING):
                raise SubmissionRejected("the scene opening failed: start it again first")
            board = self._board(key)
            states = [s for s, _, _ in self._states(board)]
            try:
                indices = sb.renders_all(states) if start is None else sb.renders_from(states, sb.index_of(board, start))
            except KeyError:
                raise KeyError("no such beat") from None
            if not indices:
                raise SubmissionRejected("nothing to render: every beat is waiting, being made or done")
            self._check_beats(board, indices)
            room = MAX_WAITING_DIRECTIONS - self._waiting_now()
            if len(indices) > room:
                raise SubmissionRejected(f"{len(indices)} beats to send but the queue has room for {max(room, 0)}: "
                                         "wait until some are made, or render from a later beat")  # fmt: skip
            sent = self._send_beats(key, epoch, board, indices, direct)
            return {**self._view("scene", key, epoch, board, None), "queued": sent}

    def storyboard_opening(self, size: tuple[int, int]) -> dict[str, Any]:
        """What the new scene's Render all starts the scene with (raises SubmissionRejected when it cannot): the
        starting picture's file and how it was made, beat 1's words and keyframe."""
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
            self._check_beats(board, list(range(len(board["beats"]))))
            if len(board["beats"]) - 1 > MAX_WAITING_DIRECTIONS:
                raise SubmissionRejected(f"at most {MAX_WAITING_DIRECTIONS} beats can wait behind the opening")
            path = self._keyframes.path(self._keyframes.draft(raw["draft"])["file"])
            first = board["beats"][0]
            made = raw.get("start_record") or raw.get("framing")
            return {"path": path, "start": dict(made) if isinstance(made, Mapping) else None, "text": first["text"],
                    "keyframe": first.get("keyframe")}  # fmt: skip

    def storyboard_started(self, epoch: int, revision: int, *, direct: bool) -> dict[str, Any]:
        """The new scene started from its storyboard (its opening is ``revision``): the storyboard becomes the scene's
        and the later beats go into the queue behind the opening; returns the scene storyboard's view."""
        with self._boards:
            board = self._board(sb.NEW)
            if board["beats"]:
                first = board["beats"][0]
                first["revision"], first["direct"], first["note"] = int(revision), bool(direct), None
            key = sb.scene_scope(epoch)
            self.store.move_storyboard(sb.NEW, key, epoch, board)
            sent = self._send_beats(key, epoch, board, list(range(1, len(board["beats"]))), direct)
            return {**self._view("scene", key, epoch, board, None), "queued": [int(revision), *sent]}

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
        """The director's suggestion of the movement from the previous keyframe (or the start) to this beat's keyframe
        (a suggestion only: the page shows it to edit or accept)."""
        self._check_open()
        suggest = getattr(self.director, "suggest_movement", None)
        if not callable(suggest):
            raise SubmissionRejected("this launch's director cannot suggest the movement")
        with self._boards:
            key, _ = self._board_key(scope)
            board = self._board(key)
            try:
                i = sb.index_of(board, beat_id)
            except KeyError:
                raise KeyError("no such beat") from None
            end = self._draft_or_none(board["beats"][i].get("keyframe"))
            if end is None:
                raise SubmissionRejected("set this beat's keyframe first: the suggestion reads it")
            start_path, start_label = self._beat_start(scope, board, i)
        end_path = self._keyframes.path(self._keyframes.draft(end["id"])["file"])
        result = suggest(start_path, end_path)
        text = getattr(result, "text", None)
        return {"text": text, "failure": getattr(result, "failure", None), "from": start_label,
                "ms": getattr(result, "ms", None)}  # fmt: skip

    def _beat_start(self, scope: str, board: Mapping[str, Any], i: int) -> tuple[Path, str]:
        """The picture a beat starts from as far as the storyboard knows: the nearest earlier beat's keyframe, else
        the new scene's starting picture or the current scene's last frame."""
        for j in range(i - 1, -1, -1):
            earlier = self._draft_or_none(board["beats"][j].get("keyframe"))
            if earlier is not None:
                return self._keyframes.path(self._keyframes.draft(earlier["id"])["file"]), f"beat {j + 1}'s keyframe"
        if scope == sb.NEW:
            raw = board.get("start")
            start = self._draft_or_none(raw.get("draft")) if isinstance(raw, Mapping) else None
            if start is None:
                raise SubmissionRejected("choose the starting picture first")
            return self._keyframes.path(self._keyframes.draft(start["id"])["file"]), "the starting picture"
        anchor = self._coordinator.snapshot().head_anchor
        if anchor is None:
            raise SubmissionRejected("the scene has no last frame yet")
        return Path(anchor.path), "the scene's last frame"
