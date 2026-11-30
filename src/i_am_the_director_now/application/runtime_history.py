"""Earlier scenes and deleting them: the scene list, records, and deleting scenes, segments and entries."""

from __future__ import annotations

import dataclasses
import os
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from i_am_the_director_now.domain.coordinator import SubmissionRejected
from i_am_the_director_now.domain.takes import TakeRow
from i_am_the_director_now.application.runtime_gpu import BUSY_PREVIEW
from i_am_the_director_now.domain.types import (
    DELETE_ALL,
    DELETE_ENTRY,
    DELETE_SCENE,
    DELETE_SEGMENT,
    DELETE_TAKE,
    TERMINAL_PHASES,
    AnchorInfo,
    Deletion,
    EpochStatus,
    HistoryDeleted,
    Phase,
    RevisionKind,
    SceneSnapshot,
    SessionRecord,
)
from i_am_the_director_now.media.gc import tree_bytes
from i_am_the_director_now.persistence.store import SessionRow
from i_am_the_director_now.steering.scene_context import SceneContext


WAIT_RENDERING = "Wait until rendering finishes: a scene is being made or has directions waiting. Nothing was removed."
_UPLOAD_FILE = re.compile(r"^(upload_[0-9a-f]{16})\.png$")  # a managed upload (media.gc's pattern)


class HistoryMixin:
    """Lists and deletes scenes for :class:`~.runtime_core.SceneRuntime`."""

    def scene_bundle_ids(self) -> list[str]:
        """Every bundle of the current scene, oldest first: all of them stay playable."""
        with self._lock:
            epoch = self.snapshot().epoch
            return self.store.epoch_bundles(epoch) if epoch else []

    # -- the timeline: every scene, read-only -------------------------------------

    def scene_list(self) -> list[tuple[SessionRow, str]]:
        """Every scene epoch, oldest first, with the time it started (earlier scenes are view-only)."""
        return self.store.scene_list()

    def scene_session(self, epoch: int) -> SessionRow | None:
        return self.store.session(epoch)

    def scene_takes(self, epoch: int) -> list[TakeRow]:
        """The published takes of scene ``epoch`` that carry a segment, as its take lists show them (W46b, F8)."""
        return self.store.published_takes(epoch)

    def scene_records(self, epoch: int | None = None, limit: int | None = None) -> tuple[SessionRecord, ...]:
        """The session records of one scene (``None``: of every scene; the newest ``limit``), oldest first."""
        return self.store.records(epoch=epoch, limit=limit)

    # -- deleting scenes, segments and history --------------------------------------------

    def delete_preview(self, kind: str, *, epoch: int | None = None, slot: int | None = None,
                       revision: int | None = None) -> dict[str, Any]:  # fmt: skip
        """What a delete would remove (counts, size, what is in use now); nothing changes. Raises ``KeyError`` (no such
        scene, segment or entry) or ``SubmissionRejected`` (it cannot be deleted, or not now)."""
        with self._lock:
            self._check_open()
            event = self._delete_event(kind, epoch=epoch, slot=slot, revision=revision)
            plan = event.deletion
            snap = self.snapshot()
            live = snap.epoch if snap.epoch_status is not EpochStatus.NONE else None
            touches_live = live is not None and (live in plan.epochs or plan.epoch == live)
            ends_live = live is not None and live in plan.epochs
            blocked = None
            waiting = self._waiting(snap)
            keyframe_busy = self._keyframe_scene_busy(live) if touches_live and live is not None else None
            if keyframe_busy:  # W45 (F1): an end picture or a preview reads this scene's media
                blocked = keyframe_busy
            elif ends_live and self._scene_making(snap, waiting):  # the waiting directions go with it
                blocked = "Something of this scene is being made: delete it after it is published or has failed."
            elif touches_live and plan.kind in (DELETE_SCENE, DELETE_SEGMENT, DELETE_ALL) and self._scene_busy(snap):
                blocked = ("Something of this scene is queued or being made: delete it after it is published or has "
                           "failed.")  # fmt: skip
            clears = len({(r.part or {}).get("direction", r.revision) for r in snap.records if r.revision in waiting})
            held = self._in_use(plan.assets)
        sizes = self._asset_sizes(plan)
        return {**plan.counts(), "files": len(sizes), "bytes": sum(sizes.values()), "epochs": list(plan.epochs),
                "target": plan.target, "live": touches_live,
                "ends_scene": ends_live, "blocked": blocked, "clears_waiting": clears if ends_live else 0,
                "in_use": {"files": len(held), "bytes": sum(sizes.get(a, 0) for a in held)}}  # fmt: skip

    def history_busy(self) -> str | None:
        """Why Settings > Storage's Delete history waits now (None: it can run): anything rendering, queued or being
        directed, or a running job reading scene media (W26: stricter than Delete all scenes, which clears waiting
        directions with the scene)."""
        with self._lock:
            snap = self.snapshot()
            if self._scene_busy(snap) or snap.queued_revisions or snap.held_revision is not None:
                return WAIT_RENDERING
            busy = self._gpu.claimed()  # W45 (F1): an end picture or a preview reads scene media
            if busy == BUSY_PREVIEW:
                return "Wait until the video-model preview is done: it reads this scene. Nothing was removed."
            if busy is not None or any(role == "keyframe" for role, _ in self._effect_inputs.values()):
                return "Wait until the end picture is made: it reads this scene. Nothing was removed."
            if self._effect_inputs:
                return WAIT_RENDERING
            return None

    def delete_history(self) -> dict[str, Any]:
        """Settings > Storage's Delete history: every scene with its directions, revisions, renders and pictures,
        the scene on screen included, through :meth:`delete` (``all``), refused (``SubmissionRejected``, nothing
        removed) while :meth:`history_busy`. Media a player still holds goes when it lets go (never while held)."""
        return self.delete(DELETE_ALL, idle_only=True)

    # -- W28: uploads no scene has, and the database's space ---------------------------------------------

    def _loose(self) -> list[tuple[Path, int]]:
        """Managed uploads (``upload_<id>.png``) no scene records (no asset row, or a row whose removal completed)
        and nothing holds (a player, the scene, a job); inside the lock."""
        root = Path(self.media.uploads_root)
        rows = {row["id"]: row["state"] for row in self.store.assets() if row["kind"] == "upload"}
        held = set(self._holds()[0])
        found: list[tuple[Path, int]] = []
        try:
            entries = sorted(os.scandir(root), key=lambda e: e.name)
        except OSError:
            return []
        for entry in entries:
            match = _UPLOAD_FILE.match(entry.name)
            if match is None or entry.is_symlink() or entry.is_junction() or not entry.is_file(follow_symlinks=False):
                continue
            asset = f"upload:{match.group(1)}"
            if rows.get(asset, "deleted") != "deleted" or asset in held:
                continue
            try:
                found.append((Path(entry.path), entry.stat(follow_symlinks=False).st_size))
            except OSError:
                continue
        return found

    def loose_uploads(self) -> dict[str, int]:
        """What Delete history removes besides the scenes: the uploaded pictures no scene has (a scene start that did
        not go ahead, a picture left by an earlier build), with their bytes."""
        with self._lock:
            found = self._loose()
        return {"files": len(found), "bytes": sum(size for _, size in found)}

    def delete_loose_uploads(self) -> dict[str, int]:
        """Remove the uploads :meth:`loose_uploads` lists, through the reclaimer's checked removal (a direct child of
        the uploads folder, never a link); refused (``SubmissionRejected``) while :meth:`history_busy`. While a
        submission writes uploads (``runtime_support.writes_uploads``) none is removed: ``kept`` says how many."""
        with self._lock:
            self._check_open()
            if (why := self.history_busy()) is not None:
                raise SubmissionRejected(why)
            with self._writers_lock:  # no submission starts writing while this runs
                found = self._loose()
                if self._upload_writers:
                    return {"files": 0, "bytes": 0, "kept": len(found)}
                files = size = kept = 0
                for path, n in found:
                    self.reclaimer.hidden = self.reclaimer.hidden | {path.stem}
                    outcome, _, _ = self.reclaimer.remove(path, "uploads", label=f"uploads-{path.name}"[:120])
                    if outcome == "deferred":
                        kept += 1
                    else:
                        files, size = files + 1, size + n
        return {"files": files, "bytes": size, "kept": kept}

    def compact_database(self) -> dict[str, Any] | None:
        """Give the space deleted records left in the database back to the disk (``store.compact``), only while
        nothing renders, waits or is directed and no job reads scene media (:meth:`history_busy`; inside the lock, so
        none starts meanwhile). Asked while something does: ``deferred``, and the timer compacts once nothing does.
        Returns the file's bytes before and after (None: closed)."""
        with self._lock:
            if self._closed:
                return None
            if self.history_busy() is not None:
                self._compact_pending = True
                return {"deferred": True, "before": self.store.file_bytes(), "after": self.store.file_bytes()}
            done = self.store.compact()
            self._compact_pending = False
            return {"deferred": False, **done}

    def delete(self, kind: str, *, epoch: int | None = None, slot: int | None = None,
               revision: int | None = None, idle_only: bool = False) -> dict[str, Any]:  # fmt: skip
        """Delete a scene, a segment (and every later one of its scene), a history entry or take, or every scene.

        One SQLite transaction removes the rows and marks the media ``retiring``; the reclaimer then removes the files
        at once, except what a lease or a running job keeps (removed as soon as that ends). Raises ``KeyError`` /
        ``SubmissionRejected`` with nothing changed (``idle_only``: also while :meth:`history_busy`). Returns what went.
        """
        with self._lock:
            self._check_open()
            if idle_only and (why := self.history_busy()) is not None:
                raise SubmissionRejected(why)
            event = self._delete_event(kind, epoch=epoch, slot=slot, revision=revision)
            snap = self.snapshot()
            live = snap.epoch if snap.epoch_status is not EpochStatus.NONE else None
            plan = event.deletion
            if live is not None and (live in plan.epochs or plan.epoch == live):
                busy = self._keyframe_scene_busy(live)  # W45 (F1): never while a keyframe job reads the scene
                if busy:
                    raise SubmissionRejected(busy)
            sizes = self._asset_sizes(event.deletion)
            event = dataclasses.replace(event, deletion=dataclasses.replace(event.deletion, bytes=sum(sizes.values()),
                                                                            files=len(sizes)))  # fmt: skip
            step = self._deliver(event)  # validated, committed in one transaction, then the reclaimer's run planned
            deletion = step.deletion
            assert deletion is not None
            # Until the run's removals are done, every deleted asset counts as pending: a lease released meanwhile
            # starts a run of its own (the run's end keeps only those still retiring).
            self._deleted_pending |= set(deletion.assets)
            sheets = self._remove_sheets(deletion.sheet_keys)
            if deletion.ends_live:
                self._scene_model = None
                self._gpu.drop_early_work()
                self._keyframes_scene_changed()
            snap = self.snapshot()
        # W46b (F4): the run's removals happen after the lock is released; what is still retiring after them is kept
        # by a lease or a running job (or an open handle) and goes when that ends.
        self.wait_reclaimed()
        states = {row["id"]: row["state"] for row in self.store.assets() if row["id"] in set(deletion.assets)}
        deferred = {a for a, state in states.items() if state == "retiring"}
        if deletion.ends_live:
            self._release_stills("the scene was deleted")
        freed = [a for a in deletion.assets if a not in deferred]
        return {
            **deletion.counts(), "epochs": list(deletion.epochs), "target": deletion.target,
            "ended_scene": deletion.ends_live, "bundle_ids": list(deletion.bundle_ids),
            "head_bundle_id": snap.head_bundle_id if snap.epoch_status is not EpochStatus.NONE else None,
            "freed": {"files": len(freed) + sheets[0], "bytes": sum(sizes.get(a, 0) for a in freed) + sheets[1]},
            "deferred": {"files": len(deferred), "bytes": sum(sizes.get(a, 0) for a in deferred)},
        }  # fmt: skip

    def _scene_busy(self, snap: SceneSnapshot) -> bool:
        """Anything of the live scene is queued or rendering (the coordinator decides; this explains it first)."""
        open_records = any(r.epoch == snap.epoch and r.status not in TERMINAL_PHASES for r in snap.records)
        return snap.active is not None or snap.pending_revision is not None or snap.director_busy or open_records

    @staticmethod
    def _waiting(snap: SceneSnapshot) -> set[int]:
        """The waiting revisions (the queue), never the one rendering."""
        return {r for r in (snap.pending_revision, *snap.queued_revisions) if r is not None}

    @staticmethod
    def _scene_making(snap: SceneSnapshot, waiting: set[int]) -> bool:
        """Something of the live scene is being made (its opening, a render); waiting directions alone
        are cleared when the whole scene is deleted (the coordinator decides; this explains it first)."""
        making = [r for r in snap.records
                  if r.epoch == snap.epoch and r.status not in TERMINAL_PHASES and r.revision not in waiting]
        return (snap.active is not None and not snap.active.stale) or bool(making)

    def _delete_event(self, kind: str, *, epoch: int | None, slot: int | None, revision: int | None) -> HistoryDeleted:
        """The planned delete (inside the lock): the rows and media it removes and, for a segment, the head it falls
        back to. Raises ``KeyError`` / ``SubmissionRejected``."""
        at = self._clock()
        if kind == DELETE_ALL:
            epochs = [row.epoch for row, _ in self.store.scene_list()]
            if not epochs:
                raise SubmissionRejected("there are no scenes to delete")
            return HistoryDeleted(self.store.plan_scenes(epochs, DELETE_ALL), at=at)
        if kind == DELETE_SCENE:
            if epoch is None:
                raise KeyError("no scene given")
            return HistoryDeleted(self.store.plan_scenes([int(epoch)]), at=at)
        if kind == DELETE_SEGMENT:
            if epoch is None or slot is None:
                raise KeyError("no segment given")
            return self._segment_event(int(epoch), int(slot), at)
        if kind in (DELETE_ENTRY, DELETE_TAKE):
            if revision is None:
                raise KeyError("no history entry given")
            return self._entry_event(int(revision), at)
        raise SubmissionRejected(f"unknown delete {kind!r}")

    def _segment_event(self, epoch: int, slot: int, at: float) -> HistoryDeleted:
        session = self.store.session(epoch)
        slots = self.store.segment_slots(epoch)
        if session is None or slot not in slots:
            raise KeyError(f"segment {slot} is not part of scene {epoch}")
        index = slots.index(slot)
        if index == 0:  # the opening segment (or the starting image): the whole scene goes
            return HistoryDeleted(dataclasses.replace(self.store.plan_scenes([epoch]), target=slot), at=at)
        plan = self.store.plan_segment(epoch, slot)
        records = self._slots(epoch)
        previous = next(r for r in records if r.slot_id == slots[index - 1])
        snap = self.snapshot()
        live = snap.epoch_status is not EpochStatus.NONE and snap.epoch == epoch
        context = self.store.context_after_slot(epoch, previous.slot_id, previous.result.next_anchor_sha256)
        if live:
            head = self._committed_anchor(previous)  # raises SubmissionRejected when its media does not verify
            if context is None:
                raise SubmissionRejected("the director context after the previous segment is not stored: the segments "
                                         "cannot be deleted")  # fmt: skip
            reference, note = self._reference_before(context, records, previous)
        else:  # an earlier scene: its stored head is rewritten (it is never resumed; its media need not verify)
            try:
                head = self._committed_anchor(previous)
            except SubmissionRejected:
                result = previous.result
                assert result.bundle_id is not None and result.next_anchor_id and result.next_anchor_sha256
                path = os.path.realpath(Path(self.media.published_root) / result.bundle_id / "anchor.png")
                head = AnchorInfo(result.next_anchor_id, result.next_anchor_sha256, path, previous.revision,
                                  "upload" if previous.kind is RevisionKind.LITERAL_ANCHOR else "render_last_frame")
            context = context or SceneContext(epoch=epoch, anchor_revision=previous.revision)
            reference, note = None, None
        return HistoryDeleted(plan, head, previous, context, reference, note, at)

    def _entry_event(self, revision: int, at: float) -> HistoryDeleted:
        record = self.store.load_record(revision)
        session = None if record is None else self.store.session(record.epoch)
        if record is None or session is None:
            raise KeyError(f"no history entry {revision}")
        if record.status not in TERMINAL_PHASES:
            raise SubmissionRejected("this entry is still queued or being made: it can be deleted once it is "
                                     "published or has failed")  # fmt: skip
        opening = record.slot is None and record.revision == session.opening_revision
        if record.status is not Phase.PUBLISHED or not record.result.bundle_id:
            if opening:  # the scene never opened from it: deleting it deletes the scene
                return HistoryDeleted(dataclasses.replace(self.store.plan_scenes([record.epoch]), target=revision),
                                      at=at)  # fmt: skip
            return HistoryDeleted(self.store.plan_revision(revision), at=at)
        active = self.store.active_takes(record.epoch).get(record.slot_id, record.slot_id)
        if record.revision == active:
            what = "the scene" if record.slot_id == session.opening_revision else "its segment"
            raise SubmissionRejected(f"this is the take that plays: delete {what} instead (a segment goes with every "
                                     "later segment of its scene)")  # fmt: skip
        snap = self.snapshot()
        if snap.epoch_status is not EpochStatus.NONE and snap.epoch == record.epoch:
            reference = snap.reference_anchor
            if (reference is not None and Path(reference.path).parent.name == record.result.bundle_id) or \
                    snap.context.appearance_revision == record.revision:  # fmt: skip
                raise SubmissionRejected("this take's last frame is the scene's reference frame (a requested change "
                                         "of look): it cannot be deleted while it is")  # fmt: skip
        return HistoryDeleted(self.store.plan_revision(revision), at=at)

    def _asset_sizes(self, plan: Deletion) -> dict[str, int]:
        """Bytes on disk of each asset the plan removes (with a bundle's end still); absent: not on disk."""
        rows = {row["id"]: row for row in self.store.assets() if row["id"] in set(plan.assets)}
        sizes: dict[str, int] = {}
        for asset_id, row in rows.items():
            try:
                path = self.store.roots.path(row["path"])
            except ValueError:
                continue
            if os.path.lexists(path):
                sizes[asset_id] = tree_bytes(path)
                if asset_id.startswith("bundle:"):
                    sizes[asset_id] += tree_bytes(self._hold_stills.root / asset_id.partition(":")[2])
                    sizes[asset_id] += tree_bytes(self._keyframes.root / asset_id.partition(":")[2])
        return sizes

    def _in_use(self, assets: Sequence[str]) -> set[str]:
        """The assets a browser lease (playing, exporting) or a running job keeps now."""
        kept = set(self.leases.leased_assets())
        for _, paths in self._effect_inputs.values():
            kept.update(a for a in (self.reclaimer.asset_of(p) for p in paths) if a is not None)
        return set(assets) & kept

    def _remove_sheets(self, keys: Sequence[str]) -> tuple[int, int]:
        """Remove composed reference sheets only deleted revisions used (the media root's sheet cache); never while a
        render runs (it may read one). Returns (files, bytes)."""
        if not keys or self.snapshot().active is not None:
            return 0, 0
        root = Path(self._sheets.root)
        files = size = 0
        for key in keys:
            if not re.fullmatch(r"[0-9a-f]{32}", key):
                continue
            path = root / f"{key}.png"
            try:
                if path.is_symlink() or not path.is_file():
                    continue
                n = path.stat().st_size
                path.unlink()
            except OSError:
                continue  # in use or gone: the cache prunes it later
            files, size = files + 1, size + n
        return files, size
