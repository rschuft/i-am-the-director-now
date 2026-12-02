"""The pure, single-writer scene coordinator (S06).

A deterministic state machine: :meth:`Coordinator.handle` takes one input event and returns
a :class:`~i_am_the_director_now.domain.types.Step` (effects to execute, ordered state
events, changed session records). It performs no I/O, starts no threads and reads no clock;
the runtime driver executes effects and reports their outcomes as new events.

What it owns:

* **Scene epochs.** Every starting image opens a new epoch and supersedes everything of the
  previous one: the queued opening, the waiting directions (the queue is cleared and the count
  reported), an in-flight director call and the active GPU job (W47: a render is stopped at once, ``StopRender``; a
  job past its render ends by itself; either way its result is discarded when it arrives). W83 (ADR 0032): continuing
  another scene (:class:`SceneResumed`) ends the current scene's work the same way and makes that scene the one edited
  again, restored as a restart restores it; there is still one live epoch, and it need not be the newest.
* **Seed mode.** Image only -> literal anchor: the normalized upload is committed as A0 at
  once, published as an anchor-only bundle (no video). Image + seed prompt -> seeded opening: the
  director resolves the seed prompt against the upload, the opening renders from it (frame-0
  replace), and A0 is the canonical last frame of that render - never the upload.
* **Revisions.** Monotonic across epochs; each submission gets one, with its session record.
* **Concurrency.** One GPU render transaction at a time (render -> package -> publish) and one director call at a
  time; the active transaction is never touched, so current playback is never interrupted.
* **Direction queue** (the Owner's decision "Several entered directions should queue", which replaces
  the earlier rule of one supersedable pending instruction). Directions wait first in, first out: each becomes its
  own segment, in the order typed, and none is dropped silently. The first waiting one is ``_pending`` (the one the
  director works on, or that waits for the GPU); the rest wait in ``_queue``. At most
  :data:`MAX_WAITING_DIRECTIONS` directions wait (a split direction's parts count once); a further one is refused
  and the page keeps its words. A waiting direction is directed only when it is first in line and no continuation
  renders, so it is resolved against the scene description, context and cast exactly as the directions before it
  left them, and its anchor, scene reference frame and motion prefix come from the previous segment's actual render.
  Its reference set (the cast) is the one the scene had when it was typed. The user can remove a waiting direction
  (:class:`QueuedDirectionRemoved`, phase ``removed``); Stop (:class:`QueueCleared`), a new scene, continuing another
  scene and deleting the scene clear the queue (superseded, ``queue.cleared`` names the count); playback (play from a segment,
  Replay, watching another scene) never clears it. A direction that fails first in line while others wait HOLDS the queue (``_held``): it stays first,
  the queue does not advance past it until the user removes it (a later slice adds Retry). A latest redo runs before
  the waiting directions (they continue from its take). The queue (order, held direction, each waiting direction's
  reference set) is persisted per scene, so a restart restores it.
* **A restored queue waits** (W66) until :class:`QueueResumed`: from the restore on, nothing in the line starts, whatever
  event schedules (``_queue_hold``, read in one place: :meth:`Coordinator._startable`). It goes on whole, or only its
  directions typed as-is up to the first that needs the director. New directions and Retries take their place in the
  line and wait with it; a redo is not in the line and runs. The hold ends when nothing of the line is left (removed,
  Stop, a new scene); Stop, a new scene and a Retry of its direction take a cut-off direction's re-run back too.
* **Interrupted renders and Retry**. A render cut off by a GPU worker crash (:class:`JobFailed`
  ``crashed``) or an app stop (recovery: ``RestoredScene.reruns``) has not failed: the revision ends failed (its job
  and media are never resumed or published) and a fresh render of the same direction - a NEW revision with the same
  words, director setting, hold toggle, part and reference set - goes first in line, once (an automatic re-run that is
  cut off again fails and holds the queue). A redo or an opening is not re-run. :class:`DirectionRetried` makes a
  failed direction again the same way: the one holding the queue, or any failed one while nothing waits.
* **Commit rules.** No continuation renders before A0 is published (it is queued; in literal
  mode it may already be directed against the committed A0). A director
  proposal is discarded before GPU dispatch when it was computed on an obsolete epoch,
  anchor, scene context, system prompt or director (and re-resolved), or superseded. A render
  result publishes only when its job, revision, mode, model bundle, profile and conditioning
  anchor still match; the published bundle becomes the head atomically (the driver runs the
  publish inside the coordinator's critical section). Any failure keeps the previously
  published head (the scene keeps playing).
* **Scene reference frame**. Every continuation is also guided by the scene's
  reference frame (an out-of-clip guide, ``recipe.REFERENCE_GUIDE_*``): the committed anchor that
  opened the epoch (A0), replaced by the committed anchor of a revision that carried out a
  *requested* appearance change (``appearance_origin`` ``requested``). The revision carrying out
  such a change renders without the reference (it would pull the people back into the old look).
* **Direct prompts**. A submission with the director switched off is its own
  resolved prompt, as typed: it is Directed at once (``direction_mode`` ``direct``), never sent to
  the director, never checked for director obsolescence, and it writes no appearance description
  (the requested action is the user's text; there is no director-observed change). Everything else
  (one GPU transaction at a time, the queue, the motion prefix and the
  scene reference conditioning, the commit rules) is unchanged.
* **Scene size**. Each epoch has one render profile, chosen when its starting image
  is submitted (``SeedSubmitted.size``); every segment of the epoch renders at it.
* **Scene references** (:mod:`.references`). The scene's ordered reference set (user-supplied
  images with label and role) comes with the starting image or later (:class:`ReferencesChanged`). Each
  revision takes the set as it is when the revision is submitted (a later change applies from the next
  one) and records it (``SessionRecord.references``), marking a set that differs from the previous
  revision's as a user-supplied change; the director describes the references for the scene's
  appearance, and a render's job carries them for its bundle (their actors' identity LoRAs; the images are not
  sent to the worker). No references: the starting image is the implicit
  reference 1 and everything is exactly as before.
* **Identity LoRA bindings** (:mod:`.lora_bindings`). A subject reference may be bound to an
  identity LoRA the launch loaded (``CoordinatorConfig.identity_loras``); the binding is part of the
  reference set (a ``lora`` change, from the next revision) and recorded per revision. With the director
  on, the bound subjects' triggers are inserted into the director's prompt where the subjects are named
  (``resolved_prompt`` is the prompt with them; the director never sees a trigger); direct prompts are
  never changed. Without a binding the prompt, its seed and the request are exactly as before.
* **GPU bundle switch**. :class:`GpuBundleRequested` names the bundle later renders use
  (the models selected again). It takes effect only while no GPU transaction is active, i.e. before the next
  render is dispatched: a transaction always renders, validates and publishes with one bundle.
* **Cast LoRAs per render** (the Owner's decision: "a LoRA enters a scene only with its cast
  actor"). The requested bundle is the scene's BASE bundle (no identity LoRA fused); each render's job names the
  base with the identity LoRAs of its revision's cast actors fused (``CoordinatorConfig.cast_bundles``,
  :func:`.lora_bindings.cast_lora_ids`), so an actor added to or removed from the scene changes the bundle from
  its next revision on (the GPU client switches the worker before that render). A loaded identity
  LoRA given to no actor (``actor_loras``, :class:`ActorLorasObserved`) is fused into every render, as before L1.
  Without ``cast_bundles`` every render uses the base bundle.
* **Takes of a segment**. A segment's slot is the revision that first published it; a redo
  (:class:`RedoSubmitted`, resolved by the runtime from the stored scene) is a new revision of that slot, queued like a
  direction and published only as a validated bundle while the take it replaces is still the slot's active take. The
  scene's latest segment is redone freely (its new anchor becomes the head; it runs before the waiting
  directions, which then continue from the new take; a running render refuses it, and so does a redo that already
  waits); an earlier one keeps its start and its last frames (``RedoMode.BODY``: its package must end on the
  segment's anchor, byte for byte; the head stays). :class:`TakeSelected` switches a slot's active take back (the latest
  segment freely, an earlier one only between takes with the same anchor). A failed or superseded redo changes nothing.
* **Parts of a direction**. With splitting on (``InstructionSubmitted.split``), a direction is first
  split by the director into its ordered beats (:class:`StartDirectionSplit`, a text-only request that does not need
  the anchor, so it runs while an earlier render is still in progress). Each beat is one PART: its own revision (its
  own segment slot, directed, rendered, published, redone and held like any direction; its ``instruction`` is the
  beat, the requested action of that part, and ``part`` records the direction's own words). The first part keeps the
  direction's revision; the others take new revisions in order and wait right behind it in the queue (before every
  later direction; ``queued_revisions``): one part is pending at a time, and the next one is directed against the
  previous part's published result. A new direction waits behind them (a new starting image or a
  cleared queue supersedes them; removing a part removes the parts after it); a part that fails supersedes the parts
  after it. Each part renders with its direction's reference set. A direction the split leaves whole (one beat, or a
  failed split) is exactly the direction it always was. At most ``CoordinatorConfig.max_parts`` parts (extra beats
  join the last part).
* **Segment length**. A render's outcome reports its own published length, which must be one of
  ``CoordinatorConfig.segment_lengths`` (and, for a body redo, the old take's length); the revision's record carries it
  (``render_profile.frames``). The scene profile keeps the scene's size and rate.
* **Deleting history**. :class:`HistoryDeleted` carries a planned :class:`Deletion`: its records leave
  the coordinator's history. When it touches the live scene it is refused while anything of the scene is queued or
  rendering (an opening, a direction, a part, a redo, a director call); deleting the whole live scene
  only waits for what is being made (the opening, a render) and clears the waiting directions. Deleting the live scene
  ends it: no scene,
  epoch 0 and the start state, exactly as before the first upload (the next upload opens the next epoch). Deleting the
  live scene's latest segments makes the segment before them the head again exactly as its publish left it (its anchor,
  the director context committed after it, the scene reference frame it had), committed with a new context revision.
  For another scene the same head fallback rewrites its stored head only.
* **Render progress and prompt revisions**. The worker's progress of the active
  job's render is kept on the active job and emitted as ``job.progress`` (no record changes). Each
  record lists the fingerprint of every built-in prompt it used (``prompts``).
"""

from __future__ import annotations

import hashlib
from typing import Any

import i_am_the_director_now.domain.lora_bindings as bindings
import i_am_the_director_now.domain.references as refs
from i_am_the_director_now.domain.coordinator_directions import DirectionsMixin
from i_am_the_director_now.domain.coordinator_director import DirectorLaneMixin
from i_am_the_director_now.domain.coordinator_gpu import GpuLaneMixin
from i_am_the_director_now.domain.coordinator_observed import ObservedMixin
from i_am_the_director_now.domain.coordinator_records import (
    AppStopping,
    CLEAR_REASONS,
    MAX_PROPOSAL_REDIRECTS,
    MAX_TEXT_CHARS,
    MAX_WAITING_DIRECTIONS,
    QUEUE_FULL,
    REMOVED_BY_USER,
    USER_CLEAR_REASONS,
    CoordinatorConfig,
    SubmissionRejected,
    _Active,
    _DirectorCall,
    _reference_basis,
    _Revision,
    anchor_id_for,
    job_id_for,
    parse_job_id,
    published_result,
    reference_basis,
)
from i_am_the_director_now.domain.coordinator_takes import TakesMixin
from i_am_the_director_now.domain.types import (
    TERMINAL_PHASES,
    ActionPackaged,
    ActionRendered,
    ActiveJobView,
    ActorLorasObserved,
    AnchorInfo,
    AnchorStaged,
    BundlePublished,
    Deletion,
    DirectionFailed,
    DirectionMode,
    DirectionResolved,
    DirectionRetried,
    DirectionSplit,
    DirectorAdopted,
    DirectorPromptObserved,
    Effect,
    EpochStart,
    EpochStatus,
    GpuBundleRequested,
    GpuWorkerObserved,
    HistoryDeleted,
    PicturesObserved,
    InstructionSubmitted,
    JobFailed,
    JobSpec,
    Phase,
    QueueCleared,
    QueuedDirectionEdited,
    QueuedDirectionRemoved,
    QueueHold,
    QueueResumed,
    QueueState,
    RedoSubmitted,
    ReferenceImage,
    ReferencesChanged,
    RenderProgress,
    RestoredScene,
    RevisionKind,
    SceneResumed,
    SceneSnapshot,
    SeedMode,
    SeedSubmitted,
    StateEvent,
    Step,
    TakeSelected,
    UploadRef,
)
from i_am_the_director_now.steering.scene_context import SceneContext

# The coordinator's parts live in the coordinator_* modules beside this one; the names other code imports
# from here stay importable from here.


def job_seed(job_id: str, prompt: str | None) -> int:
    """Deterministic per-job sampling seed (same job and prompt -> same seed)."""
    return int(hashlib.sha256(f"{job_id}\n{prompt or ''}".encode()).hexdigest()[:15], 16)


class Coordinator(DirectionsMixin, TakesMixin, ObservedMixin, DirectorLaneMixin, GpuLaneMixin):
    def __init__(self, config: CoordinatorConfig, restored: RestoredScene | None = None) -> None:
        self.config = config
        self._epoch = 0  # no epoch until the first upload (also after the live scene was deleted)
        self._next_epoch = config.first_epoch
        self._next_revision = config.first_revision
        self._next_context_revision = config.first_context_revision
        self._next_effect = 1
        self._seq = 0
        self._mode: SeedMode | None = None
        self._status = EpochStatus.NONE
        self._preview: UploadRef | None = None
        self._head_anchor: AnchorInfo | None = None
        self._head_bundle: str | None = None
        self._head_revision: int | None = None
        self._reference: AnchorInfo | None = None  # the scene's reference frame
        self._reference_note = "no scene yet"  # which reference it is, or why there is none
        self._references: tuple[ReferenceImage, ...] = ()  # the scene's user-supplied reference set
        self._references_last: str | None = None  # the set fingerprint the epoch's latest revision recorded
        self._bindings_last: str | None = None  # its identity LoRA bindings' fingerprint
        self._views_last: str | None = None  # its actors' and views' fingerprint
        self._loras = {lora.id: lora for lora in config.identity_loras}
        self._references_step: tuple[int, tuple[ReferenceImage, ...]] | None = None
        self._context = SceneContext(epoch=self._epoch)
        self._opening: int | None = None  # the epoch's seed revision until it is published
        self._pending: int | None = None  # the first waiting revision (directed next, or waiting for the GPU)
        self._queue: list[int] = []  # every waiting revision behind it, first in first out
        self._held: int | None = None  # the failed direction the queue waits behind
        self._queue_cleared: dict[str, Any] | None = None  # the last clear of this launch
        self._queue_saved: QueueState | None = None  # the queue as last persisted
        self._ref_sets_step: list[tuple[int, tuple[ReferenceImage, ...]]] = []  # per step
        self._restored_reruns: list[Any] = []  # interrupted directions to re-run when the queue resumes
        self._queue_hold: QueueHold | None = None  # what of the restored line waits for the user's answer (W66)
        self._director: _DirectorCall | None = None
        self._active: _Active | None = None
        self._revisions: dict[int, _Revision] = {}
        self._prompt_sha = config.prompt_sha256
        self._profile = config.profile  # the current scene's render profile
        self._director_id = config.director_id
        self._gpu_bundle = config.gpu_bundle_id  # the scene's base bundle (no identity LoRA fused)
        self._next_gpu_bundle: str | None = None  # a requested bundle switch, applied between transactions
        # W12: the re-selected identity LoRAs and per-cast bundles that come with it (applied with it: a render still
        # running validates and publishes with the models it was dispatched with).
        self._next_models: tuple[dict, Any] | None = None
        self._cast_bundles = config.cast_bundles  # a render's bundle adds its cast's identity LoRAs
        self._actor_loras = frozenset(config.actor_loras)  # the rest are fused into every render
        problem = bindings.cast_bundles_problem(self._cast_bundles, self._gpu_bundle, self._loras)
        if problem is not None:
            raise ValueError(problem)
        self._last_error: str | None = None
        self._effects: list[Effect] = []
        self._events: list[StateEvent] = []
        self._changed: dict[int, None] = {}
        self._commit: tuple[AnchorInfo, str, SceneContext] | None = None
        self._epoch_start: EpochStart | None = None
        # The epoch's active take per slot (absent: the slot's own revision) and the head's slot; per step
        # the active-take changes, a take published without a head change, and a context committed without one.
        self._takes: dict[int, int] = {}
        self._head_slot: int | None = None
        self._take_changes: list[tuple[int, int, int]] = []
        self._take_published: tuple[str, int, int] | None = None
        self._context_step: SceneContext | None = None
        self._deletion: Deletion | None = None  # what this step deletes
        self._edited_step: int | None = None  # W83: the scene edited from this step on (0: none), when it changes
        self._left: set[int] = set()  # W83: the left scene's records, out of the history once this step is saved
        if restored is not None:
            self._restore(restored)

    def _restore(self, r: RestoredScene, *, saved: bool = True) -> None:
        """Resume a persisted scene: its committed head and context, never in-flight work. ``saved`` False (W83,
        :meth:`_on_resumed`): the step that enters the scene persists the queues itself (the left scene's emptied)."""
        self._check_restored(r)
        waiting = {w.record.revision for w in r.waiting}
        for record in r.records:
            if record.revision not in waiting:
                self._revisions[record.revision] = _Revision.restored(record)
        line = []
        for w in r.waiting:  # the queue, in order; each waits again (directed anew, as typed)
            record = w.record
            rec = _Revision.restored(record)
            rec.ref_set, rec.ref_images = w.entry.references, refs.used(w.entry.references)
            rec.split_wanted = w.entry.split and not rec.direct and self.config.max_parts > 1 and rec.part is None
            self._revisions[record.revision] = rec
            line.append(record.revision)
        held = r.held_revision if line else None
        if held is not None and (self._rev(held) is None or self._revisions[held].phase is not Phase.FAILED):
            held = None  # not a failed direction of the restored history: nothing holds the queue
        self._held = held
        self._pending = line[0] if line and held is None else None
        self._queue = line[1:] if self._pending is not None else line
        self._epoch, self._mode, self._status, self._preview = r.epoch, r.mode, r.status, r.preview
        self._head_anchor, self._head_bundle, self._head_revision = r.head_anchor, r.head_bundle_id, r.head_revision
        self._context, self._last_error = r.context, r.last_error
        self._profile = r.profile or self.config.profile
        self._reference = r.reference_anchor
        self._takes = dict(r.takes)
        self._head_slot = r.head_slot if r.head_slot is not None else r.head_revision
        self._references = tuple(r.references)
        self._references_last = self._bindings_last = self._views_last = None
        for record in sorted(r.records, key=lambda rec: rec.revision):
            if record.epoch == r.epoch:
                recorded = (record.references or {}).get("set_sha256")
                # A revision of an earlier build recorded no set: it used the starting image (implicit).
                self._references_last = recorded or refs.effective_sha256((), r.preview.sha256)
                self._bindings_last = (record.references or {}).get("lora_bindings_sha256")
                self._views_last = (record.references or {}).get("views_sha256")
        self._reference_note = (
            _reference_basis(r.reference_anchor, r.context) if r.reference_anchor is not None
            else "the scene's reference frame could not be restored (its media is missing or does not verify)"
        )  # fmt: skip
        if saved:
            self._queue_saved = self._queue_state()  # recovery persisted the restored queue
        self._restored_reruns = list(r.reruns) if r.status is EpochStatus.READY else []
        self._queue_hold = QueueHold.ALL if line or self._restored_reruns else None

    def _check_restored(self, r: RestoredScene) -> None:
        """Raise ValueError when ``r`` cannot be restored here (nothing changes): its epoch, context and records must
        fit the counters, its records be terminal, and only a ready scene's waiting directions wait again."""
        if r.epoch >= self._next_epoch:
            raise ValueError(f"restored epoch {r.epoch} is not below the first new epoch {self._next_epoch}")
        if r.status not in (EpochStatus.READY, EpochStatus.FAILED):
            raise ValueError(f"a restored epoch is ready or failed, not {r.status}")
        if r.status is EpochStatus.READY and (r.head_anchor is None or r.head_bundle_id is None):
            raise ValueError("a ready restored epoch needs its committed head anchor and bundle")
        if r.context.epoch != r.epoch or r.context.context_revision >= self._next_context_revision:
            raise ValueError("the restored context does not belong to the restored epoch and counters")
        waiting = {w.record.revision for w in r.waiting}
        if waiting and r.status is not EpochStatus.READY:
            raise ValueError("only a ready restored epoch has waiting directions")
        for record in r.records:
            if record.revision in waiting:
                continue
            if record.status not in TERMINAL_PHASES or record.revision >= self._next_revision:
                raise ValueError(f"restored revision {record.revision} is not terminal or not below the counters")
        for w in r.waiting:
            record = w.record
            ready = Phase.DIRECTED if record.direction_mode is DirectionMode.DIRECT else Phase.QUEUED
            if (record.status is not ready or record.epoch != r.epoch or record.kind is not RevisionKind.CONTINUATION
                    or record.redo is not None or record.revision >= self._next_revision):  # fmt: skip
                raise ValueError(f"restored waiting revision {record.revision} cannot wait again")

    def _on_resumed(self, ev: SceneResumed) -> None:
        """W83 (ADR 0032): continue another scene, in one step. Checked first (a refused event changes nothing): the
        scene is ready, not the current one, and its state fits the counters; the models are taken with it or both
        refused (as a scene start's, :meth:`_on_seed`). Then the current scene's work in progress ends exactly as a new
        starting picture ends it (:meth:`_supersede_epoch`, with the switch's own words), and the coordinator becomes
        the given scene as a restart restores it (:meth:`_restore`). Its records replace the left scene's in the
        history; revisions, context revisions, effect ids and event numbers go on (nothing may assume that the edited
        scene is the newest). A render of the left scene still running stays stale: its outcome is discarded whenever
        it arrives, also once the user is back in that scene."""
        r = ev.scene
        if r.status is not EpochStatus.READY or r.head_anchor is None or r.head_bundle_id is None:
            raise SubmissionRejected("only a scene that opened can be continued")
        if r.waiting or r.reruns or r.held_revision is not None:
            raise SubmissionRejected("a scene is continued without anything waiting")
        if self._status is not EpochStatus.NONE and r.epoch == self._epoch:
            raise SubmissionRejected("this scene is already the one you are directing")
        if not isinstance(ev.reason, str) or not ev.reason.strip():
            raise SubmissionRejected("why the current scene's work ends is required")
        models = None if ev.gpu is None else self._checked_models(ev.gpu)
        try:
            self._check_restored(r)
        except ValueError as exc:
            raise SubmissionRejected(f"the scene cannot be continued: {exc}") from None
        left = self._epoch if self._status is not EpochStatus.NONE else 0
        self._supersede_epoch(ev.reason, clear="other_scene")
        if ev.gpu is not None and models is not None:
            self._request_bundle(ev.gpu, models)
        entered = {record.revision for record in r.records}
        self._left = {rev for rev, rec in self._revisions.items() if rec.epoch != r.epoch and rev not in entered}
        self._restore(r, saved=False)
        self._edited_step = r.epoch
        self._emit("scene.resumed", r.head_revision, epoch=r.epoch, left=left, head_bundle_id=r.head_bundle_id,
                   context_revision=r.context.context_revision, width=self._profile.width,
                   height=self._profile.height)  # fmt: skip

    # -- public ------------------------------------------------------------------------

    def handle(self, event: object) -> Step:
        """Apply one input event; return the effects and ordered state events it produced.

        A rejected submission raises :class:`SubmissionRejected` and changes nothing.
        """
        self._effects, self._events, self._changed, self._commit = [], [], {}, None
        self._epoch_start = None
        self._references_step = None
        self._take_changes, self._take_published, self._context_step = [], None, None
        self._deletion = None
        self._ref_sets_step = []
        self._edited_step = None
        status_before = (self._epoch, self._status)
        handlers = {
            SeedSubmitted: self._on_seed,
            InstructionSubmitted: self._on_instruction,
            RedoSubmitted: self._on_redo,
            TakeSelected: self._on_take,
            HistoryDeleted: self._on_deleted,
            QueuedDirectionRemoved: self._on_queue_removed,
            QueuedDirectionEdited: self._on_queue_edited,
            QueueCleared: self._on_queue_cleared,
            QueueResumed: self._on_queue_resumed,
            DirectionRetried: self._on_retry,
            SceneResumed: self._on_resumed,
            ReferencesChanged: self._on_references,
            GpuBundleRequested: self._on_bundle_requested,
            GpuWorkerObserved: self._on_worker_observed,
            PicturesObserved: self._on_pictures_observed,
            DirectorPromptObserved: self._on_prompt,
            DirectorAdopted: self._on_director_adopted,
            ActorLorasObserved: self._on_actor_loras,
            RenderProgress: self._on_progress,
            DirectionResolved: self._on_direction_resolved,
            DirectionFailed: self._on_direction_failed,
            DirectionSplit: self._on_direction_split,
            ActionRendered: self._on_rendered,
            ActionPackaged: self._on_packaged,
            AnchorStaged: self._on_anchor_staged,
            BundlePublished: self._on_published,
            JobFailed: self._on_job_failed,
        }
        handler = handlers.get(type(event))
        if handler is None:
            raise TypeError(f"not a coordinator input event: {event!r}")
        revision = handler(event)
        self._advance()
        records = tuple(self._revisions[r].record() for r in self._changed if r in self._revisions)
        for r in self._left:  # W83: after the step's records are taken (the left scene's changes are saved)
            self._revisions.pop(r, None)
        self._left = set()
        status_after = (self._epoch, self._status)
        step = Step(
            tuple(self._effects), tuple(self._events), records, revision, self._commit, self._epoch_start,
            status_after if status_after != status_before else None, self._references_step,
            tuple(self._take_changes), self._take_published, self._context_step, self._deletion,
            self._queue_changes(), reference_sets=tuple(self._ref_sets_step), edited=self._edited_step,
        )  # fmt: skip
        self._prune()
        return step

    @property
    def next_epoch(self) -> int:
        """The epoch the next new scene opens (W83: the edited scene need not be the newest)."""
        return self._next_epoch

    def snapshot(self) -> SceneSnapshot:
        active = self._active
        return SceneSnapshot(
            seq=self._seq,
            epoch=self._epoch,
            mode=self._mode,
            epoch_status=self._status,
            preview=self._preview,
            head_anchor=self._head_anchor,
            head_bundle_id=self._head_bundle,
            head_revision=self._head_revision,
            reference_anchor=self._reference,
            active=None
            if active is None
            else ActiveJobView(
                active.job.job_id, active.job.revision, active.job.epoch, active.job.kind, active.stage, active.stale,
                None if active.progress is None else dict(active.progress),
            ),
            pending_revision=self._pending,
            director_busy=self._director is not None,
            context=self._context,
            director_prompt_sha256=self._prompt_sha,
            director_id=self._director_id,
            gpu_bundle_id=self._gpu_bundle,
            profile=self._profile,
            records=tuple(self._revisions[r].record() for r in sorted(self._revisions)),
            last_error=self._last_error,
            references=self._references,
            takes=tuple(sorted((s, r) for s, r in self._takes.items() if s != r)),
            head_slot=self._head_slot,
            queued_revisions=tuple(self._queue),
            held_revision=self._held,
            queue_cleared=None if self._queue_cleared is None else dict(self._queue_cleared),
            queue_hold=self._queue_hold,
            reruns=tuple(w.record for w in self._restored_reruns),
        )

    # -- bookkeeping -------------------------------------------------------------------

    def _emit(self, event_kind: str, revision: int | None, /, *, epoch: int | None = None, **data: object) -> None:
        self._seq += 1
        if epoch is None:
            rec = self._revisions.get(revision) if revision is not None else None
            epoch = rec.epoch if rec is not None else self._epoch
        self._events.append(StateEvent(self._seq, event_kind, epoch, revision, dict(data)))

    def _set_phase(self, rec: _Revision, phase: Phase, **data: object) -> None:
        rec.phase = phase
        self._changed[rec.revision] = None
        self._emit("revision.phase", rec.revision, phase=str(phase), kind=str(rec.kind), **data)

    def _effect_id(self) -> int:
        eid = self._next_effect
        self._next_effect += 1
        return eid

    def _take_revision(self) -> int:
        revision = self._next_revision
        self._next_revision += 1
        return revision

    def _take_context_revision(self) -> int:
        revision = self._next_context_revision
        self._next_context_revision += 1
        return revision

    def _rev(self, revision: int | None) -> _Revision | None:
        return None if revision is None else self._revisions.get(revision)

    def _ignored(self, event: object) -> None:
        self._emit(
            "event.ignored", None, type=type(event).__name__, effect_id=getattr(event, "effect_id", None),
            reason="no outstanding effect with this id",
        )  # fmt: skip

    def _prune(self) -> None:
        live = {self._opening, self._pending, self._head_revision, self._held, *self._queue}
        if self._director is not None:
            live.add(self._director.revision)
        if self._active is not None:
            live.add(self._active.job.revision)
        done = [r for r, rec in sorted(self._revisions.items()) if rec.phase in TERMINAL_PHASES and r not in live]
        for r in done[: max(0, len(done) - self.config.max_records)]:
            del self._revisions[r]

    def _fail(self, rec: _Revision, stage: str, error: str) -> None:
        rec.error = error
        self._last_error = f"revision {rec.revision} {stage}: {error}"
        self._set_phase(rec, Phase.FAILED, stage=stage, error=error)
        if rec.revision == self._pending:
            self._pending = None
        if rec.part is not None and rec.part.get("count", 1) > 1:
            # The direction's later parts would continue an action that did not happen.
            self._drop_later_parts(rec, Phase.SUPERSEDED, f"part {rec.part.get('index')} of this direction failed")
        if rec.revision == self._opening:
            # The opening could not be committed: there is no A0 to continue from, so no waiting direction can render.
            self._opening = None
            self._status = EpochStatus.FAILED
            failed = []
            for revision in self._line():
                waiting = self._revisions[revision]
                waiting.error = "the scene opening failed; upload a starting image again"
                waiting.queue = {"cleared": "opening_failed"}
                self._set_phase(waiting, Phase.FAILED, stage="opening", error=waiting.error)
                failed.append(revision)
            self._pending, self._queue, self._held = None, [], None
            if failed:
                self._queue_cleared_now("opening_failed", failed)
            return
        if rec.kind is RevisionKind.CONTINUATION and rec.redo is None and rec.epoch == self._epoch and self._directions():
            # A direction that failed first in line holds the queue: it stays first, and nothing behind it
            # is directed or rendered until the user removes it (a later slice adds Retry).
            self._demote_pending()
            self._held = rec.revision
            rec.queue = {**(rec.queue or {}), "held": True}
            self._changed[rec.revision] = None
            self._emit("queue.changed", rec.revision, change="held", waiting=self._waiting_count())
        self._promote_next()


    def _job(self, rec: _Revision, render_mode: str | None, prompt: str | None, cond_path: str, cond_sha: str,
             cond_anchor: str | None, reference: AnchorInfo | None = None,
             reference_note: str | None = None) -> JobSpec:  # fmt: skip
        job_id = job_id_for(rec.epoch, rec.revision, rec.kind)
        rec.job_id = job_id
        rec.gpu_bundle_id = self._render_bundle(rec.ref_images)  # the base + its cast's identity LoRAs
        rec.boundary_anchor_id, rec.boundary_anchor_sha256 = cond_anchor, cond_sha
        return JobSpec(
            job_id, rec.epoch, rec.revision, rec.kind, render_mode, prompt, cond_path, cond_sha, cond_anchor,
            job_seed(job_id, prompt), rec.gpu_bundle_id, rec.profile, reference, reference_note, rec.ref_images,
            rec.redo_spec, rec.keyframe,
        )  # fmt: skip

    # -- scheduling --------------------------------------------------------------------

    def _startable(self) -> _Revision | None:
        """The first in line when it may start now (be split, directed or rendered): the one place that holds a
        restored queue (W66), whatever event scheduled. A redo is the user's own work, made before the line and not
        part of it."""
        rec = self._rev(self._pending)
        if rec is None or rec.redo is not None or self._queue_hold is None:
            return rec
        return rec if self._queue_hold is QueueHold.DIRECTED and rec.direct else None

    def _advance(self) -> None:
        """Start whatever the free lanes can do now (GPU first, then the director)."""
        if self._queue_hold is not None and not self._restored_reruns and not self._directions():
            self._queue_hold = None  # nothing of the line is left to wait
        while True:
            progressed = self._dispatch_gpu()
            progressed = self._dispatch_director() or progressed
            if not progressed:
                return
