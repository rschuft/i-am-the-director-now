"""Starting a scene: the starting image, its framing, starting again after a failed opening, and (W83) continuing
another scene."""

from __future__ import annotations

import dataclasses
import os
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import i_am_the_director_now.application.scene_model as scene_models
import i_am_the_director_now.domain.references as refs
from i_am_the_director_now.domain.coordinator import AppStopping, SubmissionRejected
from i_am_the_director_now.application.runtime_keyframes import LEFT_WORDS
from i_am_the_director_now.application.runtime_ports import ReferenceUpload, or_cannot
from i_am_the_director_now.application.runtime_support import starts_scene, writes_uploads
from i_am_the_director_now.domain.types import (
    DirectionMode,
    EpochStatus,
    NotFound,
    Phase,
    ReferenceImage,
    RestoredScene,
    SceneResumed,
    SceneSnapshot,
    SeedSubmitted,
    Step,
)
from i_am_the_director_now.domain.user_error import words_or_raise
from i_am_the_director_now.inference import recipe
from i_am_the_director_now.media.anchors import AnchorError, PictureRejected
from i_am_the_director_now.persistence.recovery import restored_scene, verified_head

# W83 (ADR 0032): continuing another scene. Its stop's own words (the left scene's work in progress, as History and
# the log show it), and its refusals in plain words.
LEFT_REASON = "stopped: you went on with another scene"
CONTINUE_CURRENT = "This is already the scene you are directing."
CONTINUE_NEVER_OPENED = ("This scene never opened (its opening failed or was stopped), so it cannot be continued. Start "
                         "a new scene from its starting picture instead.")  # fmt: skip
# The app never removes a scene's media by itself (W85, ADR 0011); something outside it can, or change the file.
CONTINUE_HEAD_GONE = ("The video of this scene's last segment is missing or changed on disk, so the scene cannot be "
                      "continued. You can still watch and export what is left of it.")  # fmt: skip
CONTINUE_CLOSING = "The app is closing, so the scene was not changed."

if TYPE_CHECKING:
    from i_am_the_director_now.application.runtime_storyboard import BoardStart


class SeedMixin:
    """Starts scenes for :class:`~.runtime_core.SceneRuntime`."""

    # -- submissions -----------------------------------------------------------------

    @writes_uploads
    @starts_scene
    def submit_seed(
        self,
        image: Path,
        seed_prompt: str | None = None,
        *,
        size: tuple[int, int] | None = None,
        direct: bool = False,
        references: Sequence[ReferenceUpload] = (),
        actors: Sequence[str] = (),
        face_only_actors: Sequence[str] = (),
        keyframe: str | None = None,
        keyframe_request: Mapping[str, Any] | None = None,
        frame: Mapping[str, Any] | None = None,
        start: Mapping[str, Any] | None = None,
        exact: bool = False,
        carried: Sequence[ReferenceImage] = (),
        board: BoardStart | None = None,
        replaces: int | None = None,
        kept_start: str | None = None,
    ) -> int:
        """Normalize a starting image and open a new scene epoch; return its revision.

        ``exact`` (W6, :meth:`start_again`): ``image`` is already a scene's first frame at the scene's size (no cut);
        ``start`` is then that scene's framing record, kept as it was (None: none). ``carried``: reference images of an
        earlier scene, copied into the managed uploads with their actor, views and LoRA (a LoRA not loaded now drops).

        ``start``: ``image`` is a Fit or Generate result (``imagegen/start_jobs.py``) and this is its
        record: the image must already be the scene's size (it becomes the first frame pixel for pixel: no cut), and
        the record is kept as the scene's ``framing`` (its ``mode`` says how the first frame was made).

        ``frame``: the crop window the user dragged (``{x, y, w, h}`` in the image's pixels; checked,
        ``SubmissionRejected``); without it the cut is placed around the image's faces (:meth:`propose_frame`).

        Image only -> literal anchor; image + non-blank seed prompt -> seeded opening. ``size``: the
        new scene's render size (one of ``recipe.SIZES``; default the recipe default): the upload is
        normalized to it and every render of the scene uses it. ``direct``: the seed prompt is sent
        to LTX as typed (no director). ``references``: the scene's reference images in slot order
        , each normalized into the managed uploads (with its Face & hair switch, ``ReferenceUpload.face_only``).
        ``actors``: cast actors filling subject slots after those; ``face_only_actors``: those of them that start
        with the Face & hair switch on. ``keyframe`` (W41): the id of the opening's end keyframe (a draft at the scene's
        size; a seeded opening only); ``keyframe_request``: an earlier opening's keyframe as it was submitted
        (:meth:`start_again`). Raises
        ``AnchorError`` for an unusable image, ``KeyError`` for an unknown actor and
        ``SubmissionRejected`` for an unsupported size or reference set (nothing changes).

        ``board`` (W66): the storyboard the scene starts with; the caller holds the storyboards' lock. It becomes the
        new scene's and its beats are queued behind the opening in the start's own step and transaction. ``replaces``:
        only while this scene, its opening failed, is the current one (:meth:`start_again`).

        W86: a scene started from the starting-image panel (no ``board``, not started again) is the one the next new
        scene's prepared pictures were for: the opening's end-picture place empties (the picture sent stays with the
        opening's record), and ``kept_start`` (the kept Fit / Generate picture ``image`` is, a draft id) leaves the
        next new scene's row.

        W66: the pending video-model picks are planned first and adopted in the start's one step: refused for whatever
        reason, the current scene keeps its models and the picks stay pending. Once it is accepted one failure is left,
        its save (W45): the new scene then runs whole, nothing else can start, and the next start of the app restores
        the scene before from the database.
        """
        self.check_free_space()  # W85: before anything is written (the starting picture, the references)
        if len(references) + len(actors) + len(carried) > refs.MAX_REFERENCES:
            raise SubmissionRejected(f"a scene has at most {refs.MAX_REFERENCES} references")
        for item in references:
            try:
                refs.checked_label(item.label, blank=True), refs.checked_role(item.role)
                refs.checked_face_only(item.face_only, item.role)
            except refs.ReferenceRejected as exc:
                raise SubmissionRejected(words_or_raise(exc)) from None
        if any(actor_id not in actors for actor_id in face_only_actors):
            raise SubmissionRejected(f"{refs.FACE_HAIR} can be set only for an actor the scene starts with")
        if size is None:
            size = (self._coordinator.config.profile.width, self._coordinator.config.profile.height)
        try:
            width, height = recipe.check_size(*size)
        except recipe.ChoiceRejected as exc:
            raise SubmissionRejected(words_or_raise(exc)) from None
        dest = self.media.uploads_root / f"upload_{uuid.uuid4().hex[:16]}.png"  # see UPLOAD_ID_RE
        if start is not None or exact:
            if frame is not None:
                raise SubmissionRejected("a made starting image is not cut: it takes no frame")
            self._check_start_size(Path(image), width, height)
            framing = None
        else:
            framing = self._framing(Path(image), width, height, frame)
        extra = {} if framing is None or (framing.reason == "center" and framing.centred) else {"framing": framing}
        upload = self.media.normalize_upload(Path(image), dest, width=width, height=height, **extra)
        images: list[ReferenceImage] = []
        try:
            for item in references:
                images.append(self._normalized_reference(item.source, item.label, item.role))
                images[-1] = self._with_found(images[-1])  # the faces in it, the only one chosen at once
                images[-1] = dataclasses.replace(images[-1], face_only=item.face_only)
            for actor_id in actors:
                images.append(self._actor_reference(actor_id))
                images[-1] = dataclasses.replace(images[-1], face_only=actor_id in face_only_actors)
            loaded = {lora.id for lora in self.identity_loras}
            for item in carried:  # W6: an earlier scene's images, each a new managed copy
                copy = self._normalized_reference(Path(item.path), item.label, item.role)
                images.append(copy)
                images[-1] = self._carried_person(copy, item)  # with its pick and Face only switch
                images[-1] = dataclasses.replace(images[-1], actor_id=item.actor_id, views=item.views,
                                                 lora_id=item.lora_id if item.lora_id in loaded else None)  # fmt: skip
            try:
                images = list(refs.check_set(refs.labelled(images)))  # blank names filled, persons
            except refs.ReferenceRejected as exc:
                raise SubmissionRejected(words_or_raise(exc)) from None
            request = dict(keyframe_request) if keyframe_request is not None else self._keyframe_request(
                keyframe, width=width, height=height)
            if request is not None and not (isinstance(seed_prompt, str) and seed_prompt.strip()):
                raise SubmissionRejected("an end keyframe needs an opening action: without one the image itself is "
                                         "the scene and nothing is rendered")  # fmt: skip
            # #47: the storyboards' lock first (a caller with a ``board`` holds it already): the next new scene's row
            # changes inside the start's critical section, below.
            with self._boards, self._selecting:  # the models planned here are the ones this step adopts (``ModelsMixin``)
                planned = self._plan_model_picks()  # a video-model pick applies at the scene start
                with self._lock:
                    now = self.snapshot()
                    replaced = now.epoch  # W47s: the scene this start replaces (0: none)
                    if replaces is not None and (replaced, now.epoch_status) != (replaces, EpochStatus.FAILED):
                        raise SubmissionRejected("another scene started meanwhile, so nothing was started again")
                    chosen = self._with_parts(scene_models.SceneModel(self._next_scene_bundle(planned)), planned)

                    def accepted(started: Step) -> None:
                        self._adopt_planned(planned)
                        self._scene_model = chosen
                        # W45: the scene's model and framing records go in the scene start's own transaction: where
                        # the starting image was cut and why, or how a Fit or Generate first frame was made. W66: the
                        # storyboard it starts with too.
                        self._scene_start_rows = {"model": chosen.to_json(),
                                                  "framing": framing.record() if framing is not None else
                                                  (dict(start) if start is not None else None),
                                                  "storyboard": None if board is None else board.moved(started, direct)}  # fmt: skip

                    step = self._deliver(SeedSubmitted(os.path.realpath(upload.path), upload.sha256, seed_prompt,
                                                       self._clock(), (width, height), direct, tuple(images), request,
                                                       self._bundle_request(planned, "scene start (default model)"),
                                                       () if board is None else tuple(d for _, d in board.behind)),
                                         accepted)  # fmt: skip
                    # W47s: the replaced scene's end pictures and previews are for it too: stopped in the same step as
                    # its render (W47), never waiting; work for the scene about to start runs to its end.
                    self._stop_replaced_keyframe_work(replaced)
                    # W86 (#47): the scene the next new scene's pictures were prepared for started: its row empties,
                    # and every page is told, before the runtime lock lets any page see the started scene (another tab
                    # never shows the used starting picture beside it).
                    let_go = self._next_scene_started(kept_start) if board is None and replaces is None else set()
        except (AnchorError, SubmissionRejected, KeyError):
            # Nothing was accepted: the images normalized for this submission are not kept (W45: the starting image's
            # upload too, also without references: before, it stayed until a later start's clean-up).
            files = [path for r in images for path in self._files_of(r)]
            self._drop_files([upload.path, *files])
            raise
        assert step.revision is not None
        # W47s: its storyboard's end pictures (the storyboard lock, after)
        self._stop_replaced_pictures(replaced, moved=board is not None and replaces is not None)
        self._gpu.drop_early_work()  # the next scene started
        self._keyframes_scene_changed()  # every preview goes (W86: no picture: each stays in its scene's row)
        for sent in (request, *(() if board is None else (d.keyframe for _, d in board.behind))):
            self._sent(sent)
        if board is not None:
            self._forget_deleted(board.deleted, board.board)
        self._let_go(let_go)  # the pictures the emptied place held (no storyboard holds them now)
        # klein (resident after a keyframe edit, maybe the new opening's) stays: the render's hand-over decides
        # whether it fits beside the video work (runtime_gpu.GpuOwner.make_room).
        return step.revision

    @starts_scene
    def continue_scene(self, epoch: int) -> int:
        """W83 (ADR 0032): make scene ``epoch`` the one being edited again; returns its epoch.

        Like a scene start it holds a scene start's place on the GPU (``starts_scene``: refused while a starting image
        or a training holds it, and no such job takes the GPU between the check and the step) and takes the selection
        lock before the runtime lock (W80). The pending video-model picks are planned first and adopted in the
        continue's one step (refused for whatever reason, they stay pending and the current scene keeps its models; the
        scene's opening record is never rewritten). Inside the lock the scene is checked against the disk and the
        last segment's bundle (:meth:`_continuable`) and restored exactly as a restart restores it; the step ends the
        current scene's work in progress as a new starting picture does (ADR 0024: its render stops, its waiting
        directions are cleared, its end pictures and previews stop; work for the next new scene runs on). Raises
        ``NotFound`` (no such scene) or ``SubmissionRejected`` (it cannot be continued, or not now: a storage fault,
        the app closing, an exclusive job) and then changes nothing."""
        with self._selecting:  # the models planned here are the ones this step adopts (``ModelsMixin``)
            planned = self._plan_model_picks()
            with self._lock:
                if self._closed:
                    raise AppStopping(CONTINUE_CLOSING)
                snap = self.snapshot()
                left = snap.epoch if snap.epoch_status is not EpochStatus.NONE else 0
                scene = self._continuable(int(epoch), snap)
                session = self.store.session(scene.epoch)
                assert session is not None
                model = scene_models.SceneModel.from_json(session.model)

                def accepted(_: Step) -> None:
                    self._adopt_planned(planned)
                    self._scene_model = model  # the scene's opening record, as a restart restores it

                self._deliver(SceneResumed(scene, LEFT_REASON, self._clock(),
                                           self._bundle_request(planned, "another scene continued")),
                              accepted)  # fmt: skip
                # The left scene's end pictures and previews stop in the same step, never waiting (ADR 0024).
                self._stop_replaced_keyframe_work(left, LEFT_WORDS)
        self._stop_replaced_pictures(left)  # its storyboard's end pictures (the storyboard lock, after)
        self._gpu.drop_early_work()
        self._keyframes_scene_changed(left)  # the left scene's previews go (W83b; W86: its pictures stay in its row)
        return scene.epoch

    def continue_refusal(self, session: Any) -> str | None:
        """W83: why the scene list cannot offer to continue scene ``session`` (None: it can, or it is the current one).
        Cheap (no hashing): a scene that never opened, or a last segment no longer on disk; the continue itself
        verifies the last segment whole (:meth:`_continuable`)."""
        if session.status is not EpochStatus.READY:
            return CONTINUE_NEVER_OPENED
        head = session.head_bundle_id
        if head is None or not (Path(self.media.published_root) / head).is_dir():
            return CONTINUE_HEAD_GONE
        return None

    def continue_view(self, epoch: int) -> dict[str, Any]:
        """W83: what continuing scene ``epoch`` would do, for the page's confirmation (nothing changes): ``can`` and
        ``why`` (its refusal in plain words), and ``notes``, one specific sentence for each thing that stops or
        changes; no notes: no confirmation is needed. Raises ``NotFound`` for an unknown scene."""
        with self._lock:
            snap = self.snapshot()
            try:
                scene = self._continuable(int(epoch), snap)
            except NotFound:
                raise
            except SubmissionRejected as exc:
                return {"epoch": int(epoch), "can": False, "why": words_or_raise(exc), "notes": []}
            notes = [*self._leaving_notes(snap), *self._entering_notes(scene)]
        return {"epoch": scene.epoch, "can": True, "why": None, "notes": notes}

    def _leaving_notes(self, snap: SceneSnapshot) -> list[str]:
        """What stops in the scene the user leaves (inside the lock)."""
        if snap.epoch_status is EpochStatus.NONE or not snap.epoch:
            return []
        left, notes = snap.epoch, []
        if snap.epoch_status is not EpochStatus.READY:  # Start again is offered for the current scene only
            notes.append(f"Scene {left} never opened: once you leave it, it can no longer be continued or started "
                         "again.")  # fmt: skip
        elif snap.active is not None and not snap.active.stale and snap.active.epoch == left:
            notes.append(f"The segment being made in Scene {left} stops; nothing of it is kept.")
        waiting = {r for r in (snap.pending_revision, *snap.queued_revisions) if r is not None}
        count = len({(r.part or {}).get("direction", r.revision) for r in snap.records
                     if r.revision in waiting and r.redo is None})  # fmt: skip
        if count:
            notes.append(f"{'The direction' if count == 1 else f'The {count} directions'} waiting in Scene {left} "
                         f"{'is' if count == 1 else 'are'} cleared; History keeps the words.")  # fmt: skip
        if self._left_pictures(left):
            notes.append(f"The end pictures and previews being made for Scene {left} stop.")
        return notes

    def _entering_notes(self, scene: RestoredScene) -> list[str]:
        """What changes for the scene the user continues (inside the lock). W85: nothing of it is gone (the app keeps
        a scene's media until the user deletes it, ADR 0011)."""
        epoch, notes = scene.epoch, []
        session = self.store.session(epoch)
        opened = scene_models.SceneModel.from_json(None if session is None else session.model)
        ctx = self.models_context
        planned = ctx.planned if ctx is not None and ctx.dirty and ctx.planned is not None else None
        now = self._model_files(planned.bundle_id if planned is not None else self._plain_bundle, planned)
        # W85 (Q51): the model files, one meaning everywhere (``scene_model.model_files``): a strength is no difference,
        # an actor's LoRA switched off is. A record without them is compared through the bundle this launch knows.
        then = None if opened is None else opened.files or self._model_files(opened.bundle_id)
        if then and now and then != now:
            notes.append(f"Scene {epoch} opened with other model files than the ones chosen now: its new segments "
                         "use the ones chosen now (History notes it).")  # fmt: skip
        return notes

    def _left_pictures(self, epoch: int) -> bool:
        """Whether end pictures or previews are being made for scene ``epoch`` that stop when it is left (its keyframe
        jobs, its storyboard's pictures; W86: an image-model edit already running is not stopped, ruling C2)."""
        from i_am_the_director_now.application.runtime_keyframes import DONE, FAILED

        if any(not j.opening and j.epoch == epoch and j.state not in (DONE, FAILED)
               and not (j.kind == "edit" and j.state != "waiting") for j in self._keyframe_jobs.values()):  # fmt: skip
            return True
        return self._board_pictures_pending(epoch)

    def _continuable(self, epoch: int, snap: SceneSnapshot) -> RestoredScene:
        """Scene ``epoch`` as continuing it restores it (inside the lock): ``recovery.restored_scene``, its last
        segment verified on disk. Raises with plain words when it cannot be continued."""
        if snap.epoch_status is not EpochStatus.NONE and epoch == snap.epoch:
            raise SubmissionRejected(CONTINUE_CURRENT)
        session = self.store.session(epoch)
        if session is None:
            raise NotFound("no such scene")
        if session.status is not EpochStatus.READY:
            raise SubmissionRejected(CONTINUE_NEVER_OPENED)
        head = verified_head(self.media, session)
        if head is None:
            raise SubmissionRejected(CONTINUE_HEAD_GONE)
        return restored_scene(self.store, self.media, session, head)

    # -- the starting image's crop --------------------------------------------

    @staticmethod
    def _check_start_size(image: Path, width: int, height: int) -> None:
        """A made starting image must be the scene's size already, so that the normalized upload is it
        pixel for pixel (the cover scale is then 1 and nothing is cut)."""
        from i_am_the_director_now.media.anchors import decode_upload

        decoded = decode_upload(image)
        if decoded.size != (width, height):
            raise SubmissionRejected(f"the made starting image is {decoded.width}x{decoded.height}, not the scene's "
                                     f"{width}x{height}: make it again")  # fmt: skip

    def _face_detector(self) -> Any:
        """The Cast's face detector (built on first use), or None (no cast, or no detector installed)."""
        return None if self.cast is None else or_cannot(self.cast.detector, None)

    def _framing(self, image: Path, width: int, height: int, frame: Mapping[str, Any] | None) -> Any:
        """Where the starting image is cut (``media/framing.py``); None: no cast and no dragged window (a runtime
        without a cast cuts at the centre, as before U4, and records nothing)."""
        from i_am_the_director_now.media.anchors import frame_upload
        from i_am_the_director_now.media.framing import FramingRejected

        if frame is None and self.cast is None:
            return None
        try:
            framing, _ = frame_upload(image, width, height, detector=None if frame is not None else self._face_detector(),
                                      frame=None if frame is None else dict(frame))  # fmt: skip
        except FramingRejected as exc:
            raise SubmissionRejected(words_or_raise(exc)) from None
        return framing

    def propose_frame(self, image: Path, size: tuple[int, int] | None = None) -> dict[str, Any]:
        """The crop the starting-image panel shows before the scene starts (``POST /api/seed/frame``): the window
        around the faces (else centred) in the image's pixels, the faces found and the scene size. Raises
        AnchorError for an unusable image and SubmissionRejected for an unsupported size."""
        from i_am_the_director_now.media.anchors import frame_upload

        if size is None:
            size = (self._coordinator.config.profile.width, self._coordinator.config.profile.height)
        try:
            width, height = recipe.check_size(*size)
        except recipe.ChoiceRejected as exc:
            raise SubmissionRejected(words_or_raise(exc)) from None
        framing, faces = frame_upload(Path(image), width, height, detector=self._face_detector())
        return {**framing.record(), "faces": [{"x": round(f.x, 1), "y": round(f.y, 1), "w": round(f.w, 1),
                                               "h": round(f.h, 1)} for f in faces]}  # fmt: skip

    def start_again(self) -> int:
        """Start a scene whose opening failed again (W6; the supervisor's decision on W4: the failed scene stays failed
        and its opening revision never moves): a NEW scene (a new epoch) from the same starting image (its first frame
        as it was cut), seed prompt, director setting, end keyframe, size and references. W66: its storyboard goes
        along (:meth:`~.runtime_storyboard.StoryboardMixin._again_start`): the beats that only went down with the
        opening are queued behind the new one. Returns the new opening's revision. Raises ``SubmissionRejected`` (no
        failed opening, its starting image is gone, or another scene started meanwhile) and then changes nothing."""
        self._check_open()
        with self._boards:  # one at a time, and its storyboard as it is until it has moved
            found = self._failed_opening()
            if found is None:
                raise SubmissionRejected("only a scene whose opening failed can start again")
            session, record = found
            image = Path(session.upload.path)
            if not image.is_file():
                raise SubmissionRejected("its starting image is gone: add an image again")
            board = self._again_start(session, record)
            keyframe = record.keyframe if board is None or board.keyframe is None else board.keyframe
            try:
                return self.submit_seed(image, session.seed_prompt, size=self._size_of(session),
                                        direct=record.direction_mode == DirectionMode.DIRECT,
                                        keyframe_request=keyframe, start=session.framing, exact=True,
                                        carried=self.store.references(session.epoch), board=board,
                                        replaces=session.epoch)  # fmt: skip
            except PictureRejected as exc:
                raise SubmissionRejected(f"its starting image cannot be used again: {words_or_raise(exc)}") from None

    def _size_of(self, session: Any) -> tuple[int, int]:
        return session.size or (self._coordinator.config.profile.width, self._coordinator.config.profile.height)

    def _failed_opening(self) -> tuple[Any, Any] | None:
        """The current scene's session and opening record when that opening failed, else None."""
        snap = self.snapshot()
        session = self.store.session(snap.epoch) if snap.epoch_status is EpochStatus.FAILED and snap.epoch else None
        record = None if session is None else self.store.load_record(session.opening_revision)
        return None if record is None or record.status is not Phase.FAILED else (session, record)

    def start_again_view(self) -> dict[str, Any] | None:
        """W66: what Start again sends of the failed scene's storyboard (None: no failed opening, or no storyboard):
        the numbers of the ``beats`` it sends (its opening's too) and of those that stay ``planned``, the beat that is
        ``blocked`` with its reason (None: none), whether any beat behind the opening is ``directed``, and (W86, ruling
        C1) the ``bare`` beats it sends without their end picture, which is undone. The same rule decides what is sent."""
        found = self._failed_opening()
        start = None if found is None else self._again_start(*found)
        if start is None:
            return None
        sent = sorted(i + 1 for i in (*(() if start.opening is None else (start.opening,)), *(i for i, _ in start.behind)))
        return {"beats": sent, "planned": [n for n in range(1, len(start.board["beats"]) + 1) if n not in sent],
                "blocked": None if start.blocked is None else {"beat": start.blocked[0] + 1, "reason": start.blocked[1]},
                "directed": any(not d.direct for _, d in start.behind),
                "bare": [i + 1 for i in start.bare]}  # fmt: skip
