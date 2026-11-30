"""Starting a scene: the starting image, its framing and starting again after a failed opening."""

from __future__ import annotations

import dataclasses
import os
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import i_am_the_director_now.domain.references as refs
from i_am_the_director_now.domain.coordinator import SubmissionRejected
from i_am_the_director_now.application.runtime_ports import ReferenceUpload, or_cannot
from i_am_the_director_now.application.runtime_support import writes_uploads
from i_am_the_director_now.domain.types import (
    DirectionMode,
    EpochStatus,
    GpuBundleRequested,
    Phase,
    ReferenceImage,
    SeedSubmitted,
)
from i_am_the_director_now.inference import recipe
from i_am_the_director_now.media.anchors import AnchorError


class SeedMixin:
    """Starts scenes for :class:`~.runtime_core.SceneRuntime`."""

    # -- submissions -----------------------------------------------------------------

    @writes_uploads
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
        starting_faces: bool = True,
    ) -> int:
        """Normalize a starting image and open a new scene epoch; return its revision.

        ``exact`` (W6, :meth:`start_again`): ``image`` is already a scene's first frame at the scene's size (no cut);
        ``start`` is then that scene's framing record, kept as it was (None: none). ``carried``: reference images of an
        earlier scene, copied into the managed uploads with their actor, views and LoRA (a LoRA not loaded now drops);
        W27: a face of that scene's starting image becomes the same face of this one's (``exact``: the same pixels).
        ``starting_faces`` (W27): with identity hold on and no reference at all, the starting image's faces become
        its references (``domain/references.py`` "Faces of the starting image"); False: never (:meth:`start_again`
        of a scene that had them: the user's set as it was, even an emptied one).

        ``start``: ``image`` is a Fit or Generate result (``imagegen/start_jobs.py``) and this is its
        record: the image must already be the scene's size (it becomes the first frame pixel for pixel: no cut), and
        the record is kept as the scene's ``framing`` (its ``mode`` says how the first frame was made).

        ``frame``: the crop window the Owner dragged (``{x, y, w, h}`` in the image's pixels; checked,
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
        """
        self._check_open()
        self._check_renders()
        if len(references) + len(actors) + len(carried) > refs.MAX_REFERENCES:
            raise SubmissionRejected(f"a scene has at most {refs.MAX_REFERENCES} references")
        for item in references:
            try:
                refs.checked_label(item.label, blank=True), refs.checked_role(item.role)
                refs.checked_face_only(item.face_only, item.role)
            except refs.ReferenceRejected as exc:
                raise SubmissionRejected(str(exc)) from None
        if any(actor_id not in actors for actor_id in face_only_actors):
            raise SubmissionRejected(f"{refs.FACE_HAIR} can be set only for an actor the scene starts with")
        if size is None:
            size = (self._coordinator.config.profile.width, self._coordinator.config.profile.height)
        try:
            width, height = recipe.check_size(*size)
        except (TypeError, ValueError) as exc:
            raise SubmissionRejected(str(exc)) from None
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
                if item.from_start:  # W27: its picture is this scene's starting image (no copy of its own)
                    copy = dataclasses.replace(item, ref_id=f"upload_{uuid.uuid4().hex[:16]}",
                                               path=os.path.realpath(upload.path), sha256=upload.sha256,
                                               width=width, height=height, person=None)  # fmt: skip
                else:
                    copy = self._normalized_reference(Path(item.path), item.label, item.role)
                images.append(copy)
                images[-1] = self._carried_person(copy, item)  # with its pick and Face only switch
                images[-1] = dataclasses.replace(images[-1], actor_id=item.actor_id, views=item.views,
                                                 lora_id=item.lora_id if item.lora_id in loaded else None)  # fmt: skip
            try:
                images = list(refs.check_set(refs.labelled(images)))  # blank names filled, persons
            except refs.ReferenceRejected as exc:
                raise SubmissionRejected(str(exc)) from None
            request = dict(keyframe_request) if keyframe_request is not None else self._keyframe_request(
                keyframe, width=width, height=height)
            if request is not None and not (isinstance(seed_prompt, str) and seed_prompt.strip()):
                raise SubmissionRejected("an end keyframe needs an opening action: without one the image itself is "
                                         "the scene and nothing is rendered")  # fmt: skip
            applied = self._apply_model_picks()  # a video-model pick applies at the scene start
            chosen = self._with_parts(self._choose_scene_model())
            if not images and starting_faces and self._holds_identity_from_start(chosen):
                images = self._starting_faces(os.path.realpath(upload.path), upload.sha256, width, height)
                try:
                    images = list(refs.check_set(refs.labelled(images)))  # "Person 1", ... left to right
                except refs.ReferenceRejected as exc:
                    raise SubmissionRejected(str(exc)) from None
            with self._lock:
                replaced = self.snapshot().epoch  # W47s: the scene this start replaces (0: none)
                switch = None
                if chosen.bundle_id != self.snapshot().gpu_bundle_id or applied:
                    switch = self.snapshot().gpu_bundle_id
                    # Re-selected models may load other identity LoRAs (a LoRA switched off or on) with the
                    # same base bundle: the coordinator gets them and their per-cast bundles with the request.
                    self._deliver(GpuBundleRequested(
                        chosen.bundle_id, f"scene start ({chosen.model} model)", self._clock(),
                        tuple(self.identity_loras) if applied else None,
                        self._cast_bundles_now() if applied else None))  # fmt: skip
                # W45: the scene's model and framing records go in the scene start's own transaction (they were two
                # more transactions after it): where the starting image was cut and why, or how a Fit or Generate
                # first frame was made.
                self._scene_start_rows = {"model": chosen.to_json(),
                                          "framing": framing.record() if framing is not None else
                                          (dict(start) if start is not None else None)}  # fmt: skip
                try:
                    step = self._deliver(SeedSubmitted(os.path.realpath(upload.path), upload.sha256, seed_prompt,
                                                       self._clock(), (width, height), direct, tuple(images),
                                                       request))  # fmt: skip
                except BaseException:
                    if switch is not None:  # the scene was refused: the current scene keeps its bundle
                        self._deliver(GpuBundleRequested(switch, "scene start refused", self._clock()))
                    raise
                finally:
                    self._scene_start_rows = None
                self._scene_model = chosen
                # W47s: the replaced scene's end pictures and previews are for it too: stopped in the same step as its
                # render (W47), never waiting; work for the scene about to start runs to its end.
                self._stop_replaced_keyframe_work(replaced)
        except (AnchorError, SubmissionRejected, KeyError):
            # Nothing was accepted: the images normalized for this submission are not kept (W45: the starting image's
            # upload too, also without references: before, it stayed until a later start's clean-up).
            files = [path for r in images for path in self._files_of(r)]
            self._drop_files([upload.path, *files])
            raise
        assert step.revision is not None
        self._stop_replaced_pictures(replaced)  # W47s: its storyboard's end pictures (the storyboard lock, after)
        self._gpu.drop_early_work()  # the next scene started
        self._keyframes_scene_changed()  # drafts made for the earlier scene and every preview go
        self._sent(request)
        # klein (resident after a keyframe edit, maybe the new opening's) stays: the render's hand-over decides
        # whether it fits beside the video work (runtime_gpu.GpuOwner.make_room).
        return step.revision

    def _holds_identity_from_start(self, chosen: Any) -> bool:
        """W27: whether a scene starting now on ``chosen`` runs identity hold (on, with a usable reference adapter):
        only then do the starting image's faces become its references."""
        with self._lock:
            enabled = self._identity_hold
        return enabled and self._hold_usable()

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
            raise SubmissionRejected(str(exc)) from None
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
        except (TypeError, ValueError) as exc:
            raise SubmissionRejected(str(exc)) from None
        framing, faces = frame_upload(Path(image), width, height, detector=self._face_detector())
        return {**framing.record(), "faces": [{"x": round(f.x, 1), "y": round(f.y, 1), "w": round(f.w, 1),
                                               "h": round(f.h, 1)} for f in faces]}  # fmt: skip

    def start_again(self) -> int:
        """Start a scene whose opening failed again (W6; the supervisor's decision on W4: the failed scene stays failed
        and its opening revision never moves): a NEW scene (a new epoch) from the same starting image (its first frame
        as it was cut), seed prompt, director setting, end keyframe, size and references. Returns the new
        opening's revision. Raises ``SubmissionRejected`` (no failed opening, or its starting image is gone)."""
        self._check_open()
        with self._lock:
            snap = self.snapshot()
        if snap.epoch_status != EpochStatus.FAILED or snap.epoch <= 0:
            raise SubmissionRejected("only a scene whose opening failed can start again")
        session = self.store.session(snap.epoch)
        record = None if session is None else self.store.load_record(session.opening_revision)
        if session is None or record is None or record.status != Phase.FAILED:
            raise SubmissionRejected("only a scene whose opening failed can start again")
        image = Path(session.upload.path)
        if not image.is_file():
            raise SubmissionRejected("its starting image is gone: add an image again")
        size = session.size or (self._coordinator.config.profile.width, self._coordinator.config.profile.height)
        # W27: a scene whose opening had the starting image's faces keeps its set as the user left it (even emptied).
        had_faces = any(slot.get("from_start") for slot in (record.references or {}).get("slots") or ())
        try:
            return self.submit_seed(image, session.seed_prompt, size=size,
                                    direct=record.direction_mode == DirectionMode.DIRECT,
                                    keyframe_request=record.keyframe,
                                    start=session.framing, exact=True, carried=self.store.references(snap.epoch),
                                    starting_faces=not had_faces)  # fmt: skip
        except AnchorError as exc:
            raise SubmissionRejected(f"its starting image cannot be used again: {exc}") from None
