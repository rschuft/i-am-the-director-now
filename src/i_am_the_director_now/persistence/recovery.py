"""Startup recovery (S10): resume the last fully committed scene, never an interrupted job.

Runs once, before the scene runtime starts its lanes (so it is the only writer):

1. **Crash between publish and commit.** The runtime renames a staged bundle into
   ``published/`` and then commits the step to SQLite; a crash in between leaves a published
   bundle whose revision is still ``validated`` in the database. Such a bundle is ADOPTED only
   when it verifies completely (ready manifest, parts, every file's SHA-256), belongs to the
   edited scene (W83: the stored one, :meth:`~.store.SqliteSceneStore.live_epoch`), is that revision's job, and satisfies the same commit rules the coordinator
   applies (a literal A0 is the upload; a seeded opening starts from the upload and ends
   elsewhere; a continuation starts from the committed head anchor). Adoption commits
   exactly what the live path would have committed (session record, head, next context).
2. **Interrupted work.** Every other revision not in a terminal phase was received, directed
   or rendering when the app stopped: it is marked failed with an "interrupted" error -
   non-publishable, its request kept verbatim as requested (it never becomes a beat or a
   fact). An interrupted opening fails its epoch (a new upload starts again). The
   directions waiting in a ready scene's persisted queue (never on the GPU) are not interrupted:
   they wait again in their order, directed anew against the restored head (a direct prompt stays
   as typed). A direction whose render the stop interrupted is failed as before and, when
   directions wait behind it, holds the queue (a failed render keeps the queue: it does not
   advance past it until the user removes it). A queue kept by an earlier build does not exist
   (``queue_json`` NULL): everything unfinished is interrupted exactly as before. A
   direction whose render the stop cut off is still marked interrupted (never resumed, never
   published), and a fresh render of it - a NEW revision with the same words, director setting,
   hold toggle and reference set - runs first in line when the queue resumes (once: an automatic
   re-run that is cut off again holds the queue instead).
3. **Orphans.** Published bundles no scene record refers to, and every staging directory
   (no job runs at startup), are recorded as ``orphan`` assets and reported. Nothing is
   deleted here: the runtime's startup reclaimer (S12, :mod:`..media.gc`) removes them next,
   unless a journaled browser lease still holds them.
4. **Head.** The edited scene's committed head bundle is verified on disk and restored with its own newest
   records and the context rebuilt from SQLite (:func:`restored_scene`, which continuing a scene uses too) (:meth:`~.store.SqliteSceneStore.scene_context`), so the
   scene plays again from its first segment and the next direction continues from the head
   action's tail, with the director input an uninterrupted run would have sent. A head that no longer verifies fails the epoch. The
   scene's reference frame (the opening anchor, or the result of the latest
   requested appearance change) is re-derived from the records and verified the same way; one
   that no longer verifies is not restored (continuations then render without it, recorded). The
   scene's reference images are re-verified by SHA-256: one that is missing or altered
   keeps its slot with that status, every later revision leaves it out and records why.
5. **Ids** continue after the persisted counters and never below the ids in the media tree or
   in the asset journal (a reclaimed bundle's id is never reused).
"""

from __future__ import annotations

import dataclasses
import hashlib
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from i_am_the_director_now.domain.coordinator import anchor_id_for, parse_job_id, published_result
from i_am_the_director_now.domain.types import (
    AnchorInfo,
    DirectionMode,
    EpochStatus,
    Phase,
    QueuedDirection,
    QueueState,
    ReferenceCrop,
    ReferenceImage,
    ReferencePerson,
    RestoredScene,
    RenderProfile,
    RevisionKind,
    SessionRecord,
    Step,
    WaitingDirection,
)
from i_am_the_director_now.inference import recipe
from i_am_the_director_now.media.bundle import KIND_ACTION, KIND_ANCHOR, LEGACY_KINDS
from i_am_the_director_now.persistence.store import OrphanAsset, SessionRow, SqliteSceneStore, StoredState
from i_am_the_director_now.steering.scene_context import APPEARANCE_REQUESTED, SceneContext

_log = logging.getLogger("i_am_the_director_now.recovery")

# A scene committed before render sizes existed (its size is NULL) was rendered at this size.
_PRE_SIZES_SCENE: tuple[int, int] = (576, 320)


def _scene_profile(session: SessionRow) -> RenderProfile:
    """The restored scene's profile: its own size and the current published segment length."""
    width, height = session.size if session.size is not None else _PRE_SIZES_SCENE
    return RenderProfile(width, height, recipe.FPS, recipe.SEGMENT_FRAMES)


# Published bundle kinds: this build's and those an earlier build may have left in the media tree.
_ACTION_KINDS = (KIND_ACTION, LEGACY_KINDS[0])
_ANCHOR_KINDS = (KIND_ANCHOR, LEGACY_KINDS[1])
INTERRUPTED_ERROR = "interrupted: the application stopped before this revision was published; not publishable"
RESTORED_RECORDS = 64  # history shown after a restart (the coordinator's own record bound)
REPORT_NAMES = 16  # orphan names listed in the report (the count is always complete)


class PublishedInfo(Protocol):
    kind: str
    anchor_path: Path
    anchor_sha256: str
    conditioning_sha256: str | None


class RecoverableMedia(Protocol):
    staging_root: Path
    published_root: Path

    def inspect_published(self, bundle_id: str) -> PublishedInfo | None: ...


@dataclass(frozen=True)
class RecoveryReport:
    epoch: int | None
    epoch_status: str
    head_bundle_id: str | None
    head_revision: int | None
    context_revision: int | None
    interrupted: tuple[int, ...]
    adopted: tuple[str, ...]
    orphans: tuple[OrphanAsset, ...]
    first_ids: dict[str, int]
    store: dict[str, Any]
    elapsed_ms: float
    # The restored scene's reference images (ids and hashes only; labels are never reported).
    references: dict[str, Any] | None = None
    # The directions waiting again (queue order) and the failed or interrupted one they wait behind.
    waiting: tuple[int, ...] = ()
    held: int | None = None
    # The directions whose render the stop cut off: each runs again (a fresh render) when the queue resumes.
    reruns: tuple[int, ...] = ()

    def to_json(self) -> dict[str, Any]:
        kinds = {kind: sum(1 for o in self.orphans if o.kind == kind) for kind in ("bundle", "staging")}
        return {
            "epoch": self.epoch,
            "epoch_status": self.epoch_status,
            "head_bundle_id": self.head_bundle_id,
            "head_revision": self.head_revision,
            "context_revision": self.context_revision,
            "interrupted_revisions": list(self.interrupted),
            "adopted_bundles": list(self.adopted),
            "orphans": {**kinds, "first": [o.to_json() for o in self.orphans[:REPORT_NAMES]]},
            "first_ids": dict(self.first_ids),
            "store": dict(self.store),
            "elapsed_ms": self.elapsed_ms,
            "references": self.references,
            "waiting_revisions": list(self.waiting),
            "held_revision": self.held,
            "rerun_revisions": list(self.reruns),
        }


@dataclass(frozen=True)
class Recovery:
    restored: RestoredScene | None
    first_epoch: int
    first_revision: int
    first_context_revision: int
    report: RecoveryReport


def ids_after_existing_media(media: Any) -> tuple[int, int]:
    """``(first_epoch, first_revision)`` past every job/bundle id already in the media tree.

    Job and bundle ids are ``e<epoch>-r<revision>-<kind>`` and published bundles are
    immutable, so a launch must never reuse an id a previous launch published or left in
    staging (observed in S08 before the counters were persisted). Since S10 the counters come
    from SQLite; this scan stays as a floor (a lost or reset database, orphans of a crash).
    """
    epoch = revision = 0
    for name in _dir_names(media.published_root) + _dir_names(media.staging_root):
        parsed = parse_job_id(name)
        if parsed is not None:
            epoch, revision = max(epoch, parsed[0]), max(revision, parsed[1])
    return epoch + 1, revision + 1


def _dir_names(root: Path) -> list[str]:
    try:
        return sorted(entry.name for entry in os.scandir(root) if entry.is_dir())
    except FileNotFoundError:
        return []


# --- adoption ------------------------------------------------------------------------------


def adoption_problems(record: SessionRecord, info: PublishedInfo | None, session: SessionRow) -> list[str]:
    """Why a published bundle without a committed record may NOT be adopted (empty: adopt)."""
    if info is None:
        return ["the published bundle is missing or does not verify"]
    if record.slot is not None or record.redo is not None:
        # A redo commits a take, never a head the scene was waiting for; one interrupted between its
        # publish and its commit is left out (an orphan the reclaimer removes): the segment keeps its active take.
        return ["a redo's take is not adopted after a stop: the segment keeps its active take"]
    problems = []
    if record.epoch != session.epoch:
        problems.append(f"revision {record.revision} is of epoch {record.epoch}, the edited scene is {session.epoch}")
    if record.status is not Phase.VALIDATED:
        problems.append(f"revision {record.revision} is {record.status}, not validated (ready to publish)")
    upload = session.upload.sha256
    if record.kind is RevisionKind.LITERAL_ANCHOR:
        if info.kind not in _ANCHOR_KINDS or info.anchor_sha256 != upload or record.boundary_anchor_sha256 != upload:
            problems.append("an opening that is the image itself must continue from the uploaded image")
    elif record.kind is RevisionKind.SEEDED_OPENING:
        if info.kind not in _ACTION_KINDS or info.conditioning_sha256 != upload or info.anchor_sha256 == upload:
            problems.append("a seeded opening must start from the uploaded image and continue from its own last frame")
        if session.status is not EpochStatus.INITIALIZING:
            problems.append("the epoch's opening is already decided")
    else:
        head = session.head_anchor
        if session.status is not EpochStatus.READY or head is None:
            problems.append("a continuation needs a committed head")
        elif info.kind not in _ACTION_KINDS or not (
            info.conditioning_sha256 == record.boundary_anchor_sha256 == head.sha256
        ):
            problems.append("its conditioning anchor is not the committed head")
        elif session.head_revision is not None and record.revision <= session.head_revision:
            problems.append("it is not newer than the committed head")
    return problems


def _adopt(store: SqliteSceneStore, record: SessionRecord, info: PublishedInfo, session: SessionRow,
           next_context_revision: int) -> int:  # fmt: skip
    """Commit an adoptable bundle exactly as the live publish would have; return the next context revision."""
    assert record.job_id is not None
    literal = record.kind is RevisionKind.LITERAL_ANCHOR
    anchor = AnchorInfo(anchor_id_for(record.revision), info.anchor_sha256, str(info.anchor_path), record.revision,
                        "upload" if literal else "render_last_frame")  # fmt: skip
    context = store.scene_context(session.epoch)
    if not literal:
        assert record.instruction is not None
        context = context.with_committed_beat(
            context_revision=next_context_revision, revision=record.revision, requested=record.instruction,
            appearance=record.appearance, appearance_origin=record.appearance_origin,
            appearance_references=(record.references or {}).get("appearance_references"),
            appearance_people=record.appearance_people,
        )  # fmt: skip
        next_context_revision += 1
    adopted = dataclasses.replace(
        record, status=Phase.PUBLISHED, error=None,
        result=published_result(record.job_id, not literal, anchor),
    )  # fmt: skip
    opening = record.revision == session.opening_revision
    status = (session.epoch, EpochStatus.READY) if opening else None
    store.save_step(Step((), (), (adopted,), commit=(anchor, record.job_id, context), epoch_status=status))
    return next_context_revision


# --- the direction queue --------------------------------------------------------------

# A waiting direction never reached the GPU: received, queued, being directed or directed.
_WAITING_PHASES = frozenset({Phase.RECEIVED, Phase.QUEUED, Phase.DIRECTING, Phase.DIRECTED})
_RENDER_PHASES = frozenset({Phase.RENDERING, Phase.PACKAGED, Phase.VALIDATED})


def _held_revision(store: SqliteSceneStore, session: SessionRow | None, queue: QueueState | None,
                   interrupted: list[SessionRecord]) -> int | None:  # fmt: skip
    """The direction the restored queue waits behind: the failed one that already held it, else a direction whose
    render the stop interrupted (a failed render keeps the queue: the queue does not advance past it)."""
    if session is None or queue is None:
        return None
    if queue.held is not None:
        record = store.load_record(queue.held)
        if record is not None and record.status is Phase.FAILED and record.epoch == session.epoch:
            return queue.held
    rendering = [r.revision for r in interrupted if r.epoch == session.epoch and r.kind is RevisionKind.CONTINUATION
                 and r.redo is None and r.status in _RENDER_PHASES]  # fmt: skip
    return rendering[-1] if rendering else None


def _reruns(store: SqliteSceneStore, session: SessionRow | None, queue: QueueState | None,
            interrupted: list[SessionRecord]) -> list[tuple[SessionRecord, tuple[ReferenceImage, ...]]]:
    """The directions whose render the stop cut off and that run again, with the reference set each was
    made with: only in a ready scene of this build (a kept queue), never an automatic re-run that was cut off again
    (it holds the queue instead), and only when its set is known (kept per revision, or none: the implicit starting
    image)."""
    if session is None or queue is None or session.status is not EpochStatus.READY:
        return []
    out = []
    for record in interrupted:
        if (record.epoch != session.epoch or record.kind is not RevisionKind.CONTINUATION or record.redo is not None
                or record.status not in (*_RENDER_PHASES, Phase.FAILED) or (record.queue or {}).get("auto")
                or record.instruction is None):  # fmt: skip
            continue
        references = store.reference_set(record.revision)
        if references is None and (record.references is None or record.references.get("source") == "implicit"):
            references = ()
        if references is not None:
            out.append((record, references))
    return out


def _rerun_waits(store: SqliteSceneStore, session: SessionRow | None, queue: QueueState | None) -> list[SessionRecord]:
    """The directions an earlier launch marked to run again that still wait (W66: that launch closed before its queue
    went on, as it waited for the user's answer): not made again, retried or cleared since, and no segment was made
    after them."""
    if session is None or queue is None or session.status is not EpochStatus.READY or session.head_revision is None:
        return []
    head = store.load_record(session.head_revision)
    return [r for r in store.records(epoch=session.epoch)
            if r.status is Phase.FAILED and (note := r.queue or {}).get("interrupted") == "restart"
            and not any(note.get(k) for k in ("rerun_by", "retried_by", "cleared"))
            and head is not None and r.revision > head.slot_id]  # fmt: skip


def _waiting_again(record: SessionRecord) -> SessionRecord:
    """A waiting direction as it waits again: a direct prompt stays directed (it is its own prompt); every other one
    is queued, and what a director computed for it before the stop is dropped (it is directed anew against the
    restored head when its turn comes)."""
    if record.direction_mode is DirectionMode.DIRECT:
        return dataclasses.replace(record, status=Phase.DIRECTED, error=None)
    timings = {k: v for k, v in record.timings_ms.items() if k == "split_ms"}
    prompts = {k: v for k, v in (record.prompts or {}).items() if k == "direction_split"} or None
    return dataclasses.replace(
        record, status=Phase.QUEUED, error=None, resolved_prompt=None, direction_mode=None, director_failure=None,
        cpu_director_id=None, director_prompt_sha256=None, context_revision=None, appearance=None,
        appearance_origin=None, appearance_people=None, timings_ms=timings, prompts=prompts,
    )  # fmt: skip


# --- recovery --------------------------------------------------------------------------------


def _reference_anchor(store: SqliteSceneStore, media: RecoverableMedia, session: SessionRow,
                      context: SceneContext, marked: frozenset[str] = frozenset()) -> AnchorInfo | None:  # fmt: skip
    """The scene's reference frame, re-verified on disk (``None``: it cannot be restored).

    The coordinator's live rule, rebuilt from rows: the committed anchor of the revision that wrote
    a *requested* appearance anchor, else the committed anchor of the epoch's opening revision.
    """
    requested = context.appearance_origin == APPEARANCE_REQUESTED and context.appearance_revision
    # The opening's active take holds A0 (a redo of the opening may have replaced its first take).
    opening = store.active_takes(session.epoch).get(session.opening_revision, session.opening_revision)
    record = store.load_record(context.appearance_revision if requested else opening)
    if record is None or record.status is not Phase.PUBLISHED or record.epoch != session.epoch:
        return None
    result = record.result
    if not result.bundle_id or not result.next_anchor_id or not result.next_anchor_sha256:
        return None
    if f"bundle:{result.bundle_id}" in marked:
        return None
    info = media.inspect_published(result.bundle_id)
    if info is None or info.anchor_sha256 != result.next_anchor_sha256:
        return None
    source = "upload" if record.kind is RevisionKind.LITERAL_ANCHOR else "render_last_frame"
    return AnchorInfo(result.next_anchor_id, result.next_anchor_sha256, str(info.anchor_path), record.revision, source)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verified_references(references: tuple[ReferenceImage, ...],
                        marked: frozenset[str] = frozenset()) -> tuple[ReferenceImage, ...]:
    """Each reference re-verified on disk: ``ok``, ``missing`` or ``altered`` (its SHA-256 differs). A person or face
    crop that no longer verifies is dropped (the pick then uses the whole picture, or the person crop). W83: a picture
    the reclaimer marked (``marked``) is missing, whatever is still on disk."""
    out = []
    for ref in references:
        try:
            if f"upload:{Path(ref.path).stem}" in marked:
                raise FileNotFoundError(ref.path)
            status = "ok" if _sha256(Path(ref.path)) == ref.sha256 else "altered"
        except OSError:
            status = "missing"
        out.append(dataclasses.replace(ref, status=status, person=_verified_person(ref.person)))
    return tuple(out)


def _verified_person(person: ReferencePerson | None) -> ReferencePerson | None:
    if person is None:
        return None

    def kept(crop: ReferenceCrop | None) -> ReferenceCrop | None:
        try:
            return crop if crop is not None and _sha256(Path(crop.path)) == crop.sha256 else None
        except OSError:
            return None

    return dataclasses.replace(person, person=kept(person.person), head=kept(person.head))


def verified_head(media: RecoverableMedia, session: SessionRow,
                  marked: frozenset[str] = frozenset()) -> AnchorInfo | None:
    """A ready scene's committed head where it lives now, once its bundle verifies (None: missing or altered, or
    ``marked``: an asset id the reclaimer marked counts as gone, W83)."""
    head = session.head_anchor
    if session.status is not EpochStatus.READY or session.head_bundle_id is None or head is None:
        return None
    if f"bundle:{session.head_bundle_id}" in marked:
        return None
    info = media.inspect_published(session.head_bundle_id)
    if info is None or info.anchor_sha256 != head.sha256:
        return None
    return dataclasses.replace(head, path=str(info.anchor_path))


def restored_scene(store: SqliteSceneStore, media: RecoverableMedia, session: SessionRow,
                   head_anchor: AnchorInfo | None, *, last_error: str | None = None,
                   waiting: tuple[WaitingDirection, ...] = (), held: int | None = None,
                   reruns: tuple[WaitingDirection, ...] = (),
                   marked: frozenset[str] = frozenset()) -> RestoredScene:  # fmt: skip
    """One scene's committed state, rebuilt from the database and re-verified on disk: what a restart restores and
    (W83) what continuing a scene restores, by this one function. ``session.status`` READY needs ``head_anchor``
    (:func:`verified_head`); the scene's own newest records come back (never another scene's), with its context,
    takes, re-verified references (one that is missing or altered keeps its slot and is left out), its reference frame
    (None when its media no longer verifies) and its size. Nothing in flight is resumed: ``waiting`` / ``held`` /
    ``reruns`` are what recovery kept of the scene's queue (continuing a scene has none: leaving it cleared it).
    ``marked``: asset ids the reclaimer marked (W83): gone, whatever is still on disk (a reference picture, the
    reference frame's bundle)."""
    ready = session.status is EpochStatus.READY and head_anchor is not None
    context = store.scene_context(session.epoch) if ready else SceneContext(epoch=session.epoch)
    head_record = store.load_record(session.head_revision) if ready and session.head_revision else None
    return RestoredScene(
        epoch=session.epoch,
        mode=session.mode,
        status=EpochStatus.READY if ready else EpochStatus.FAILED,
        preview=session.upload,
        head_anchor=head_anchor if ready else None,
        head_bundle_id=session.head_bundle_id if ready else None,
        head_revision=session.head_revision if ready else None,
        context=context,
        records=store.records(epoch=session.epoch, limit=RESTORED_RECORDS),
        last_error=last_error,
        reference_anchor=_reference_anchor(store, media, session, context, marked) if ready else None,
        profile=_scene_profile(session),
        references=verified_references(store.references(session.epoch), marked),
        takes=tuple(sorted(store.active_takes(session.epoch).items())),
        head_slot=None if head_record is None else head_record.slot_id,
        waiting=waiting if ready else (),
        held_revision=held if ready and waiting else None,
        reruns=reruns if ready else (),
    )


def recover(store: SqliteSceneStore, media: RecoverableMedia) -> Recovery:
    started = time.perf_counter()
    state: StoredState = store.load_state()
    session = state.session
    next_context = state.max_context_revision + 1
    adopted: list[str] = []
    orphans: list[OrphanAsset] = []
    rejected: dict[str, str] = {}

    # 1. adopt a bundle published just before a crash (at most the one active job).
    unfinished = list(state.unfinished)
    if session is not None:
        for record in list(unfinished):
            job = record.job_id
            if record.epoch != session.epoch or job is None or job in state.known_bundles:
                continue
            if not (media.published_root / job).is_dir():
                continue
            info = media.inspect_published(job)
            problems = adoption_problems(record, info, session)
            if problems:
                rejected[job] = "; ".join(problems)
                continue
            assert info is not None
            next_context = _adopt(store, record, info, session, next_context)
            adopted.append(job)
            unfinished.remove(record)
            refreshed = store.session(session.epoch)
            assert refreshed is not None
            session = refreshed

    # 2. everything else that was in flight is interrupted (non-publishable) - except, the directions that
    #    were waiting in the scene's queue: they never reached the GPU, so they wait again (step 4).
    queue = store.live_queue(session.epoch) if session is not None else None
    keep: list[tuple[SessionRecord, QueuedDirection]] = []
    if session is not None and queue is not None and session.status is EpochStatus.READY:
        by_revision = {r.revision: r for r in unfinished}
        for entry in queue.waiting:
            record = by_revision.get(entry.revision)
            if (record is not None and record.epoch == session.epoch and record.kind is RevisionKind.CONTINUATION
                    and record.redo is None and record.status in _WAITING_PHASES):  # fmt: skip
                # Its images re-verified like the scene's (one missing or altered is left out of its render).
                keep.append((record, dataclasses.replace(entry, references=verified_references(entry.references))))
    kept = {record.revision for record, _ in keep}
    unfinished = [r for r in unfinished if r.revision not in kept]
    # A direction whose render the stop cut off has not failed: it runs again first in line as a fresh
    # render (a new revision, when the queue resumes); this one is marked interrupted like every other, never resumed.
    still = _rerun_waits(store, session, queue)  # an earlier launch's that were never made again
    rerun = _reruns(store, session, queue, [*still, *unfinished])
    rerun_ids = {record.revision for record, _ in rerun}
    held = _held_revision(store, session, queue, [r for r in unfinished if r.revision not in rerun_ids]) if keep else None
    interrupted = tuple(r.revision for r in unfinished)
    if unfinished:
        def note(r: SessionRecord) -> dict[str, Any] | None:
            if r.revision in rerun_ids:
                return {**(r.queue or {}), "interrupted": "restart"}
            if (session is not None and session.status is EpochStatus.INITIALIZING and r.epoch == session.epoch
                    and r.kind is RevisionKind.CONTINUATION):  # fmt: skip
                # W66: it waited behind the opening the stop cut off, as behind one that fails while the app runs.
                return {**(r.queue or {}), "cleared": "opening_failed"}
            return {**(r.queue or {}), "held": True} if r.revision == held else r.queue

        marked = tuple(dataclasses.replace(r, status=Phase.FAILED, error=INTERRUPTED_ERROR, queue=note(r))
                       for r in unfinished)  # fmt: skip
        rerun = [(next((m for m in marked if m.revision == r.revision), r), refs) for r, refs in rerun]
        status = None
        if session is not None and session.status is EpochStatus.INITIALIZING:
            status = (session.epoch, EpochStatus.FAILED)  # its opening never committed
        store.save_step(Step((), (), marked, epoch_status=status))
    elif session is not None and session.status is EpochStatus.INITIALIZING:
        store.save_step(Step((), (), (), epoch_status=(session.epoch, EpochStatus.FAILED)))
    if session is not None:
        refreshed = store.session(session.epoch)
        assert refreshed is not None
        session = refreshed

    # 3. orphans: published bundles without a record, and every staging directory.
    known = state.known_bundles | set(adopted)
    for name in _dir_names(media.published_root):
        if name not in known:
            parsed = parse_job_id(name)
            if name in rejected:
                reason = f"not adopted: {rejected[name]}"
            elif parsed is not None and session is not None and parsed[0] != session.epoch:
                reason = f"no scene record; epoch {parsed[0]} is not the edited scene"
            else:
                reason = "no scene record refers to this published bundle"
            orphans.append(OrphanAsset("bundle", name, reason))
    for name in _dir_names(media.staging_root):
        orphans.append(OrphanAsset("staging", name, "staging left by an interrupted or earlier job"))
    store.record_orphans(orphans)

    # 4. restore the edited scene's committed head. W83: what a reclaimer plan marked before the stop (its removal did
    #    not happen) counts as gone, whatever is still on disk: the startup run removes it.
    marked = frozenset(row["id"] for row in store.assets() if row["state"] in ("retiring", "deleted"))
    restored: RestoredScene | None = None
    if session is not None:
        status, last_error = session.status, None
        head_anchor = None
        if status is EpochStatus.READY:
            head_anchor = verified_head(media, session, marked)
            if head_anchor is None:
                status = EpochStatus.FAILED
                _log.warning("the committed scene %s is missing or does not verify", session.head_bundle_id)
                last_error = "the saved scene is missing or does not verify; upload a starting image to start again"
                store.save_step(Step((), (), (), epoch_status=(session.epoch, status)))
        else:
            last_error = "the scene opening was interrupted before it was committed; upload a starting image again"
        ready = status is EpochStatus.READY
        reruns = tuple(WaitingDirection(record, QueuedDirection(record.revision, verified_references(refs)))
                       for record, refs in rerun) if ready else ()  # fmt: skip
        waiting: tuple[WaitingDirection, ...] = ()
        if keep and ready:  # the queue waits again, in order, directed anew against the restored head
            waiting = tuple(WaitingDirection(_waiting_again(record), entry) for record, entry in keep)
            state = QueueState(session.epoch, tuple(entry for _, entry in keep), held)
            store.save_step(Step((), (), tuple(w.record for w in waiting), queue=(state,)))
        elif keep:  # the scene cannot go on: they are interrupted like the rest
            store.save_step(Step((), (), tuple(dataclasses.replace(r, status=Phase.FAILED, error=INTERRUPTED_ERROR)
                                               for r, _ in keep), queue=(QueueState(session.epoch),)))  # fmt: skip
            interrupted = tuple(sorted((*interrupted, *kept)))
            held = None
        elif queue is not None and (queue.waiting or queue.held is not None):
            store.save_step(Step((), (), (), queue=(QueueState(session.epoch),)))  # nothing of it could wait again
        restored = restored_scene(store, media, dataclasses.replace(session, status=status), head_anchor,
                                  last_error=last_error, waiting=waiting, held=held if waiting else None,
                                  reruns=reruns, marked=marked)  # fmt: skip

    # 5. ids continue after the database and never below the media tree.
    floor_epoch, floor_revision = ids_after_existing_media(media)
    for row in store.assets():
        parsed = parse_job_id(row["id"].partition(":")[2])
        if parsed is not None:
            floor_epoch, floor_revision = max(floor_epoch, parsed[0] + 1), max(floor_revision, parsed[1] + 1)
    after = store.load_state()
    first_epoch = max(after.max_epoch + 1, floor_epoch)
    first_revision = max(after.max_revision + 1, floor_revision)
    first_context = after.max_context_revision + 1
    report = RecoveryReport(
        epoch=None if restored is None else restored.epoch,
        epoch_status=str(EpochStatus.NONE if restored is None else restored.status),
        head_bundle_id=None if restored is None else restored.head_bundle_id,
        head_revision=None if restored is None else restored.head_revision,
        context_revision=None if restored is None else restored.context.context_revision,
        interrupted=interrupted,
        adopted=tuple(adopted),
        orphans=tuple(orphans),
        first_ids={"epoch": first_epoch, "revision": first_revision, "context_revision": first_context},
        store=store.describe(),
        elapsed_ms=round((time.perf_counter() - started) * 1000.0, 1),
        references=None if restored is None else {
            "count": len(restored.references),
            "unavailable": [{"ref_id": r.ref_id, "sha256": r.sha256, "status": r.status}
                            for r in restored.references if r.status != "ok"],
        },  # fmt: skip
        waiting=() if restored is None else tuple(w.record.revision for w in restored.waiting),
        held=None if restored is None else restored.held_revision,
        reruns=() if restored is None else tuple(w.record.revision for w in restored.reruns),
    )
    return Recovery(restored, first_epoch, first_revision, first_context, report)
