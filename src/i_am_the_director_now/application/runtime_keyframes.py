"""Keyframe directions (post-S13 W41): the end keyframe each direction and the opening may carry.

The Owner, 2026-11-29: "offer start and end images each time, or in the case of non-opening segments just the end
image" and "I would make any required keyframes, approve them along with the text for what should happen between
them, as a single action." A direction (or an opening) is sent with an optional **end keyframe**: one submit carries
the words and the keyframe (the approval). The render is then guided toward it at its last frame (the guide item the
end-frame hold used: ``binding: guide`` at ``frames - 1``, strength 1.0) and the director sees both pictures, the start
and the keyframe, with the words. Nothing makes a keyframe automatically (the end-frame hold, H1, is superseded).

A keyframe is set in one of four ways, each giving a picture normalized to the scene's size (a draft,
``media/keyframes.py``):

* **edit** (:meth:`KeyframesMixin.start_keyframe_edit`): FLUX.2 [klein] edits the current keyframe, the previous
  segment's last frame or the starting image from a short description (``imagegen/still.py`` ``KEYFRAME_PROMPT``),
  on the GPU lane, beside the idle LTX worker or in its place (``GpuOwner.make_picture``, ADR 0031); a new seed each
  time (Redo).
* **generate** (:meth:`KeyframesMixin.keep_generated`): the starting images' Generate job (its actors and cut-out
  options) made at the scene's size, kept in its place when it is made (W86), as an edit's result is.
* **upload** (:meth:`KeyframesMixin.keyframe_from_upload`).
* **frame** (:meth:`KeyframesMixin.keyframe_from_frame`): a frame of any published segment of the scene; or a frame
  of a **preview** (:meth:`KeyframesMixin.start_keyframe_preview`): an unheld render of the typed action from the real
  start at the scene's size and the length the segment would get, never published, kept until the direction is
  submitted or discarded.

Lifetimes (W86, ADR 0033): every picture made is placed at once in its scene's storyboard row (:class:`Place`: the
end-picture place of the next direction or of the next new scene's opening, or a beat's pictures) and stays there until
the user removes it; sending it empties the place, and the direction's record holds it from then on, in any scene,
until it is made into a segment (a failed, cleared or stopped direction keeps it: a Retry renders toward it) or its
History entry or scene is deleted. Leaving a scene, a new scene, a restart or closing a panel lets no picture go. A
render copies its keyframe into ``keyframes\\<job id>\\`` (kept exactly as long as its segment's media); previews go
when the direction is submitted or discarded, at a scene change and at the next launch.
"""

from __future__ import annotations

import dataclasses
import os
import secrets
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import i_am_the_director_now.domain.references as refs
import i_am_the_director_now.domain.storyboard as sb
from i_am_the_director_now import page_errors
from i_am_the_director_now.domain.coordinator import SubmissionRejected, job_seed
from i_am_the_director_now.application.runtime_gpu import GpuWork
from i_am_the_director_now.application.runtime_ports import or_cannot
from i_am_the_director_now.application.runtime_support import (
    GPU_LOADING_IMAGE,
    _log,
    clip_error,
    director_references,
)
from i_am_the_director_now.domain.types import EpochStatus, JobSpec, NotFound, RedoMode, RevisionKind
from i_am_the_director_now.domain.user_error import words_or_raise
from i_am_the_director_now.inference import recipe
from i_am_the_director_now.inference.client import RenderCancelled
from i_am_the_director_now.inference.protocol import RenderRequest
from i_am_the_director_now.media import keyframes as kf
from i_am_the_director_now.media.anchors import AnchorError, PictureRejected
from i_am_the_director_now.media.cache_policy import tag
from i_am_the_director_now.steering.director import AnchorRef

RECORD_KEY = "keyframe"  # recipe_json["keyframe"]: what a render did with its keyframe
EDIT_BASES = ("keyframe", "last", "start", "frame")  # what an edit starts from (W42: a frame of a segment)
BASE_LABELS = {"keyframe": "the current end picture", "last": "the previous segment's last frame",
               "start": "the starting image", "frame": "a frame of a segment"}  # fmt: skip
MAX_DESCRIPTION_CHARS = 500
PREVIEW_COST = ("A preview renders this action once on the video model, from the real start at the scene's size and "
                "the length the segment would get. It takes about as long as making the segment, and it is never "
                "published.")  # fmt: skip
# W42: a storyboard beat whose start is not rendered yet previews from the picture before it (an image-to-video render).
APPROXIMATE_NOTE = ("Approximate: rendered from {source} as a starting image, not from the real start (the beats "
                    "before this one are not rendered yet). The real segment starts from the previous segment's last "
                    "frame.")  # fmt: skip
# Why a render's keyframe did not guide it (recipe_json["keyframe"]["reason"]).
PINNED = "a body redo keeps the take's last frames, which already end on its end picture"
DONE, FAILED = "done", "failed"
KEYFRAME_TIMEOUT_S = 1800.0  # a ceiling on one preview render (load included), not an estimate
PREVIEW_AGAIN = "Make the preview again."
PREVIEW_FAILED = f"The preview could not be made. {PREVIEW_AGAIN} If it fails again, restart the app."
PREVIEW_UNDIRECTED = "The director could not write the preview's prompt. Try again, or turn the director off."
FRAME_FAILED = "that frame cannot be taken; choose another one"
# W47s: an end picture or a preview made for a scene that a new starting picture replaced (its failure, as the page
# shows it; nothing of it is kept).
REPLACED = "A new starting picture replaced the scene this was for, so it was stopped."
# W83: the same for a scene the user left to continue another one.
LEFT_WORDS = "You went on with another scene, so this was stopped."
# W86: a picture made for a scene or a beat deleted meanwhile (nothing is kept).
PLACE_GONE = "its scene or its beat was deleted meanwhile, so the picture was not kept"
NOT_THIS_PLACE = "that picture is not this end picture's any more: make it again"
EDITING = "editing"  # an edit's state once klein runs it (W86, ruling C2: from then on it finishes and is kept)


@dataclass(frozen=True)
class Place:
    """W86: where a picture made now is kept: the storyboard row ``key`` (``epoch``: its scene; None: the next new
    scene's row) and in it the end-picture place, or the pictures of its beat ``beat``."""

    key: str
    epoch: int | None
    beat: str | None = None
    trim: bool = True  # False: a beat's own end-picture request (it sets the picture next and trims the history then)


class _KeyframeGpu:
    """A GPU-lane item: one keyframe edit, or the render of one preview (:meth:`KeyframesMixin._run_keyframe_gpu`)."""

    def __init__(self, job_id: str) -> None:
        self.job_id = job_id


@dataclass
class _KeyframeJob:
    id: str
    kind: str  # "edit" | "preview"
    epoch: int
    opening: bool
    width: int
    height: int
    state: str = "waiting"  # waiting | directing | unloading | editing | rendering | done | failed
    error: str | None = None
    error_code: str | None = None  # W48b2: why it failed when the page acts on it (``still.CARD_TOO_SMALL``)
    out_of_memory: bool = False  # a preview whose render ran out of the card's memory (the page says what may help)
    slow: bool = False  # W51: the edit loads the image model offloaded (a small card): it takes longer
    result: dict[str, Any] | None = None  # edit: the draft's view; preview: the preview's view
    # edit
    base: str | None = None
    base_path: str | None = None
    base_sha256: str | None = None
    description: str | None = None
    seed: int | None = None
    # preview
    text: str | None = None
    direct: bool = False
    prompt: str | None = None
    director: dict[str, Any] | None = None
    preview_id: str | None = None
    approximate: bool = False  # W42: an image-to-video preview from a keyframe, not from the real start
    from_label: str | None = None
    # W47s: why the scene it is for was replaced (it ends failed with these words; W83: or left); None: not stopped
    stopped: str | None = None
    swapped: bool = False  # ADR 0031: the video model is unloaded for this edit and loads again for the next segment
    # W57: what the edit did to the video worker to make room (released its optional parts, or stopped it); None: nothing
    video_worker: dict[str, Any] | None = None
    place: Place | None = None  # W86: where the edit's picture is kept (its scene's end-picture place, or a beat)
    # #28: an opening's edit: the actors chosen in the seed panel (ids), whose picture LoRAs it fuses; (): none
    cast: tuple[str, ...] = ()
    started: float = field(default_factory=time.time)
    timings: dict[str, float] = field(default_factory=dict)

    def view(self) -> dict[str, Any]:
        return {"id": self.id, "kind": self.kind, "state": self.state, "error": self.error,
                "error_code": self.error_code, "out_of_memory": self.out_of_memory, "slow": self.slow, "swapped": self.swapped, "result": self.result,
                "base": self.base, "description": self.description, "seed": self.seed, "opening": self.opening,
                "size": {"width": self.width, "height": self.height}, "timings": dict(self.timings),
                "approximate": self.approximate}  # fmt: skip


def draft_url(record: Mapping[str, Any]) -> str:
    return f"/api/keyframes/{record['id']}/keyframe.png?v={tag(str(record['sha256']))}"


def job_url(job_id: str, sha256: str) -> str:
    return f"/api/keyframes/job/{job_id}/keyframe.png?v={tag(sha256)}"


def draft_view(record: Mapping[str, Any]) -> dict[str, Any]:
    """What the page shows of a draft (no paths, nor what its edit did to the video worker)."""
    source = record.get("source")
    made = {k: v for k, v in (record.get("made") or {}).items() if k != "video_worker"}
    return {"id": record["id"], "source": source, "source_label": kf.SOURCE_LABELS.get(str(source), source),
            "sha256": record["sha256"], "width": record.get("width"), "height": record.get("height"),
            "made": made, "url": draft_url(record)}  # fmt: skip


def record_view(record: Mapping[str, Any] | None, job_id: str | None) -> dict[str, Any] | None:
    """What the history shows of a revision's keyframe (``recipe_json["keyframe"]``, else its request)."""
    if not record:
        return None
    source = record.get("source")
    sha = record.get("sha256")
    url = None
    if record.get("bound") and job_id and isinstance(sha, str):
        url = job_url(job_id, sha)
    made = dict(record.get("made") or {})
    return {"source": source, "source_label": kf.SOURCE_LABELS.get(str(source), source), "guided": record.get("guided"),
            "reason": record.get("reason"), "url": url, "description": made.get("description"),
            "seed": made.get("seed"), "guide": record.get("guide")}  # fmt: skip


class KeyframesMixin:
    """Makes and keeps end keyframes for :class:`~.runtime_core.SceneRuntime`."""

    def _init_keyframes(self, media: Any) -> None:
        self._keyframes = kf.KeyframeFiles.for_media(media)
        # Previews the page may still show, each with the scene it is for (0: the next new scene, the starting-image
        # panel's). W83b: continuing another scene lets only the left scene's go. (W86: pictures are kept by their
        # storyboard row, never by this launch.)
        self._live_previews: dict[str, int] = {}
        self._scene_gone_why = REPLACED  # W83: why a scene's keyframe work stops (replaced, or left)
        self._keyframe_jobs: dict[str, _KeyframeJob] = {}

    # -- W45 (F1): keyframe jobs under the GPU exclusion and the media holds -----------------------------
    # W46a: each keyframe job is GPU work of the GPU owner's (``runtime_gpu.GpuOwner``) from its acceptance until it
    # ends (:meth:`_end_keyframe_job`): an edit an end picture, a preview a preview; the owner's one rule decides.

    def _end_keyframe_job(self, job: _KeyframeJob, state: str, error: str | None = None) -> None:
        """The job is done or failed: it no longer counts as GPU work (released first, so whoever sees it ended
        finds the GPU free of it), then its state."""
        self._gpu.release(f"keyframe:{job.id}")
        if error is not None:
            job.error = error
        job.state = state

    def _keyframe_scene_busy(self, epoch: int) -> str | None:
        """Why the scene ``epoch``'s media cannot be deleted now: a keyframe job reads it (an edit of its last frame or
        of a frame of a segment, or a preview from its last frame), else None."""
        with self._lock:
            jobs = [j for j in self._keyframe_jobs.values()
                    if j.state not in (DONE, FAILED) and not j.opening and j.epoch == epoch]  # fmt: skip
        if any(j.kind == "preview" for j in jobs):
            return "A video-model preview is being made from this scene: delete it when the preview is done."
        if jobs:
            return "An end picture is being made from this scene: delete it when the picture is done."
        return None

    def _hold_keyframe(self, job: _KeyframeJob, *paths: str | None) -> None:
        """The media a keyframe job reads stays (the reclaimer and deletes see it) until the job ends."""
        key = f"keyframe:{job.id}"
        with self._lock:
            _, held = self._effect_inputs.get(key, ("keyframe", ()))
            self._effect_inputs[key] = ("keyframe", (*held, *(str(p) for p in paths if p)))

    def _release_keyframe(self, job: _KeyframeJob) -> None:
        with self._lock:
            self._effect_inputs.pop(f"keyframe:{job.id}", None)

    def _forget_keyframe_job(self, job: _KeyframeJob) -> None:
        """The job was not accepted after all: nothing of it counts or is held any more."""
        with self._lock:
            self._gpu.release(f"keyframe:{job.id}")
            self._keyframe_jobs.pop(job.id, None)
            self._release_keyframe(job)

    # -- W47s: the replaced scene's keyframe work ------------------------------------------------------------
    # The Owner's decision of 2026-11-29 (ADR 0024): queued renders finish unless the task is for the current item. A
    # new starting picture replaces the scene; an end picture or a video-model preview made for that scene (not for the
    # scene about to start: ``opening``) is for it, so it stops: dropped while it waits for the GPU lane or the director,
    # cancelled per step (the W47 way, models kept) while its render runs. W86 (ruling C2, ADR 0033): an image-model
    # edit klein already runs is not stopped: it finishes and its picture is kept in its place (its scene's row), shown
    # when the user comes back. Nothing of a stopped job is kept or shown; it ends failed with :data:`REPLACED`.

    def _stop_replaced_keyframe_work(self, epoch: int, why: str = REPLACED) -> list[str]:
        """The scene ``epoch`` was replaced (inline in the scene start, never waiting; W83: or left for another scene,
        ``why``): its keyframe jobs that have not started stop (W86: an edit klein runs goes on). Returns their ids."""
        if not epoch:
            return []
        with self._lock:
            self._scene_gone_why = why
            jobs = [j for j in self._keyframe_jobs.values()
                    if not j.opening and j.epoch == epoch and j.state not in (DONE, FAILED)
                    and not (j.kind == "edit" and j.state != "waiting")]  # fmt: skip
            for job in jobs:
                job.stopped = why
            for job in jobs:
                if job.kind != "preview":
                    continue
                # Its render stops at its next step when it runs; not sent yet, the renderer refuses it later.
                try:
                    sent = or_cannot(lambda j=job: self.renderer.cancel(self._preview_job_id(j)), None)
                except Exception as exc:  # noqa: BLE001 - the render then runs to its end and is discarded
                    _log.warning("preview %s not stopped: %s: %s", job.preview_id, type(exc).__name__, exc)
                    continue
                _log.info("preview %s stopped (its scene was replaced): %s", job.preview_id,
                          "sent to the worker" if sent else "not in flight" if sent is False else
                          "this renderer cannot stop it")  # fmt: skip
        return [j.id for j in jobs]

    @staticmethod
    def _preview_job_id(job: _KeyframeJob) -> str:
        return f"preview-{job.preview_id}"

    def _check_scene_kept(self, job: _KeyframeJob) -> None:
        """Inside the runtime lock, when a job is registered: a job for the current scene whose scene was replaced
        since it was asked for (a storyboard picture waiting for the one before it, a request racing a scene start) is
        refused, so nothing starts for a replaced scene."""
        if not job.opening and job.epoch != self.snapshot().epoch:
            raise SubmissionRejected(self._scene_gone_why)

    def _end_stopped(self, job: _KeyframeJob) -> None:
        """A stopped job ends (:data:`REPLACED`, or W83 :data:`LEFT_WORDS`) and its files go: the edit's work folder,
        the preview's folder."""
        self._end_keyframe_job(job, FAILED, job.stopped or REPLACED)
        if job.kind == "edit":
            self._keyframes.discard_work(job.id)
        else:
            self._discard_stopped_preview(job)

    def _discard_stopped_preview(self, job: _KeyframeJob) -> None:
        with self._lock:
            self._live_previews.pop(str(job.preview_id), None)
        try:
            self._keyframes.discard_preview(str(job.preview_id))
        except kf.KeyframeMissing:
            pass

    # -- the size and the start ------------------------------------------------------------------

    def _keyframe_scene(self) -> Any:
        """The current scene's snapshot, when keyframes can be made for its next direction (raises otherwise)."""
        snap = self.snapshot()
        if not snap.epoch or snap.epoch_status is EpochStatus.NONE:
            raise SubmissionRejected("no scene yet: add a starting image first")
        if snap.epoch_status is EpochStatus.FAILED:
            raise SubmissionRejected("the scene opening failed: start it again first")
        return snap

    def _keyframe_size(self, opening: bool, size: tuple[int, int] | None) -> tuple[int, int]:
        if opening:
            if size is None:
                size = (self._coordinator.config.profile.width, self._coordinator.config.profile.height)
            try:
                return recipe.check_size(*size)
            except recipe.ChoiceRejected as exc:
                raise SubmissionRejected(words_or_raise(exc)) from None
        profile = self._keyframe_scene().profile
        return profile.width, profile.height

    def _place_for(self, opening: bool, beat: str | None = None, epoch: int | None = None) -> Place:
        """W86: where a picture asked for now is kept: the next new scene's row (``opening``) or the scene ``epoch``'s
        (default: the current one); its end-picture place, or the beat ``beat``'s pictures."""
        if beat is not None and not sb.is_beat_id(beat):
            raise SubmissionRejected("not a beat's id")
        if opening:
            return Place(sb.NEW, None, beat)
        scene = self.snapshot().epoch if epoch is None else int(epoch)
        return Place(sb.scene_scope(scene), scene, beat)

    def _new_draft(self, picture: Path, width: int, height: int, source: str, made: Mapping[str, Any], *,
                   place: Place, role: str = "keyframe") -> dict[str, Any]:  # fmt: skip
        """A new draft, kept in ``place`` (W86): the end-picture place's ``role`` (``keyframe``: in use; ``result``: an
        edit's result not used yet), or its beat's pictures. It is released to the collector only once its row is
        saved (until then :meth:`~.media.keyframes.KeyframeFiles.store_draft` keeps it fresh)."""
        try:
            record = self._keyframes.store_draft(picture, width, height, made, source=source)
        except PictureRejected as exc:
            raise SubmissionRejected(f"unusable picture: {words_or_raise(exc)}") from None
        try:
            placed = self._place_draft(place, record["id"], role)
        except BaseException:
            self._keyframes.adopted(record["id"])
            self._discard_unplaced(record["id"])
            raise
        self._keyframes.adopted(record["id"])  # its row holds it now (W86: never before the row is saved)
        if not placed:
            self._discard_unplaced(record["id"])
            raise SubmissionRejected(PLACE_GONE)
        return draft_view(record)

    def _discard_unplaced(self, draft_id: str) -> None:
        try:
            self._keyframes.discard_draft(draft_id)
        except kf.KeyframeMissing:
            pass

    def _opening_base(self, image: Path | None, start_image: str | None, frame: Mapping[str, Any] | None,
                      width: int, height: int, dest: Path, start_picture: str | None = None) -> Path:  # fmt: skip
        """The starting picture of a scene about to start, cut as its opening will be (an upload and its crop, or a
        Fit / Generate result; W86: the kept starting picture ``start_picture``), written to ``dest``."""
        if start_picture is not None:
            try:
                record = self._keyframes.draft(start_picture)
            except kf.KeyframeMissing as exc:
                raise SubmissionRejected(words_or_raise(exc)) from None
            if (record.get("width"), record.get("height")) != (width, height):
                raise SubmissionRejected("the starting picture is for another size: make it again")
            image, framing = self._keyframes.path(record["file"]), None
        elif start_image is not None:
            runner = self.start_images
            if runner is None:
                raise SubmissionRejected("starting images are not made in this runtime")
            from i_am_the_director_now.imagegen.start_jobs import StartRejected

            try:
                made, _ = runner.take(start_image, (width, height))
            except StartRejected as exc:
                raise SubmissionRejected(words_or_raise(exc)) from None
            image = Path(made)
            framing = None
        else:
            if image is None:
                raise SubmissionRejected("the starting picture is needed")
            framing = self._framing(Path(image), width, height, frame)
        extra = {} if framing is None or (framing.reason == "center" and framing.centred) else {"framing": framing}
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            self.media.normalize_upload(Path(image), dest, width=width, height=height, **extra)
        except PictureRejected as exc:
            raise SubmissionRejected(f"unusable image: {words_or_raise(exc)}") from None
        return dest

    # -- the four sources -----------------------------------------------------------------------------

    def keyframe_from_upload(self, picture: Path, *, opening: bool = False, size: tuple[int, int] | None = None,
                             beat: str | None = None) -> dict[str, Any]:  # fmt: skip
        """(c) An uploaded picture as the keyframe (normalized to the scene's size, or the next scene's). W86: it is the
        end picture in use of its place at once (``beat``: it joins that storyboard beat's pictures instead)."""
        self._check_open()
        width, height = self._keyframe_size(opening, size)
        return self._new_draft(Path(picture), width, height, kf.UPLOAD, {}, place=self._place_for(opening, beat),
                               role="keyframe")  # fmt: skip

    def keep_generated(self, path: Path, record: Mapping[str, Any], size: tuple[int, int], *, opening: bool,
                       beat: str | None = None, epoch: int | None = None) -> dict[str, Any]:  # fmt: skip
        """(b) W86: a Generate picture made for an end picture (the starting images' job, ``for=keyframe`` or
        ``opening-keyframe``) is placed when it is made, as an edit's is: the place's result not used yet (Use makes it
        the one in use), or with ``beat`` that beat's pictures; ``epoch``: the scene it was asked for. Returns the draft's
        view (the job's ``kept``)."""
        width, height = int(size[0]), int(size[1])
        made = {k: record.get(k) for k in ("mode", "text", "actors", "seed", "model", "attempt")
                if isinstance(record, Mapping) and record.get(k) is not None}  # fmt: skip
        return self._new_draft(Path(path), width, height, kf.GENERATE, made,
                               place=self._place_for(opening, beat, None if opening else epoch), role="result")  # fmt: skip

    def keyframe_from_frame(self, bundle_id: str, frame: int, *, beat: str | None = None) -> dict[str, Any]:
        """(d) Frame ``frame`` (0-based) of a published segment of the current scene as the keyframe."""
        self._check_open()
        snap = self._keyframe_scene()
        if bundle_id not in set(self.store.epoch_take_bundles(snap.epoch)):
            raise SubmissionRejected("that is not a published segment of this scene")
        video = Path(self.media.published_root) / bundle_id / "action.mp4"
        if not video.is_file():
            raise SubmissionRejected("that segment has no video")
        return self._frame_draft(video, frame, kf.FRAME, {"segment": bundle_id, "frame": int(frame)},
                                 place=self._place_for(False, beat, snap.epoch))  # fmt: skip

    def keyframe_from_preview(self, preview_id: str, frame: int, *, beat: str | None = None) -> dict[str, Any]:
        """A frame of a video-model preview as the keyframe."""
        self._check_open()
        with self._lock:
            live = preview_id in self._live_previews
        video = self._keyframes.preview_dir(preview_id) / kf.PREVIEW_FILE
        if not live or not video.is_file():
            raise SubmissionRejected("that preview is gone: preview again")
        job = next((j for j in self._keyframe_jobs.values() if j.preview_id == preview_id), None)
        made = {"preview": preview_id, "frame": int(frame)}
        if job is not None:
            made.update(prompt=job.prompt, text=job.text)
        opening = bool(job and job.opening)
        place = self._place_for(opening, beat, None if job is None or opening else job.epoch)
        return self._frame_draft(video, frame, kf.PREVIEW_FRAME, made, opening=opening, place=place,
                                 size=None if job is None else (job.width, job.height))  # fmt: skip

    def _frame_draft(self, video: Path, frame: int, source: str, made: dict[str, Any], *, place: Place,
                     opening: bool = False, size: tuple[int, int] | None = None) -> dict[str, Any]:  # fmt: skip
        if not self.media.extracts_frames:
            raise SubmissionRejected("frames cannot be taken from videos in this runtime")
        if not isinstance(frame, int) or isinstance(frame, bool) or frame < 0:
            raise SubmissionRejected("the frame is a whole number from 0")
        width, height = self._keyframe_size(opening, size)
        work_id = kf.new_id("w")
        work = self._keyframes.work_dir(work_id)
        try:
            work.mkdir(parents=True, exist_ok=True)
            try:
                still = self.media.extract_frame(video, frame, work / "frame.png")
            except AnchorError as exc:
                page_errors.log_failure(_log, "a keyframe's frame", exc)
                raise SubmissionRejected(FRAME_FAILED) from None
            return self._new_draft(Path(still), width, height, source, made, place=place)
        finally:
            self._keyframes.discard_work(work_id)

    def discard_keyframe(self, draft_id: str) -> bool:
        """A keyframe no place holds any more goes now (W86: the runtime's own let-go of a replaced or removed picture;
        the page deletes nothing): kept while a storyboard row holds it or a direction record names it."""
        self._check_open()
        with self._lock:
            named = draft_id in self._named_drafts()
        if named or draft_id in self._storyboard_drafts():  # W42: a storyboard's beat or starting picture holds it
            return False
        try:
            return self._keyframes.discard_draft(draft_id)
        except kf.KeyframeMissing as exc:
            raise SubmissionRejected(words_or_raise(exc)) from None

    def keyframe(self, draft_id: str) -> dict[str, Any]:
        try:
            return draft_view(self._keyframes.draft(draft_id))
        except kf.KeyframeMissing as exc:
            raise NotFound(words_or_raise(exc)) from None

    def keyframe_file(self, draft_id: str) -> Path | None:
        try:
            record = self._keyframes.draft(draft_id)
        except kf.KeyframeMissing:
            return None
        return self._keyframes.path(record["file"])

    def keyframe_job_file(self, job_id: str) -> Path | None:
        if not kf.is_job_id(job_id):
            return None
        return self._keyframes.job_file(job_id)

    def preview_file(self, preview_id: str) -> Path | None:
        with self._lock:
            if preview_id not in self._live_previews:
                return None
        path = self._keyframes.preview_dir(preview_id) / kf.PREVIEW_FILE
        return path if path.is_file() else None

    def keyframes_view(self) -> dict[str, Any]:
        """What the keyframe menu needs: whether each source can be used now, and the preview's cost note."""
        model, note = (None, "This launch has no image-edit backend.") if self.stills is None else self.stills.model()
        runner = self.start_images
        generate = None
        if runner is not None:
            try:
                generate = next((m for m in runner.view().get("modes", ()) if m.get("id") == "generate"), None)
            except Exception:  # noqa: BLE001 - display only
                generate = None
        return {"edit": {"available": model is not None, "note": note, "bases": list(EDIT_BASES),
                         "base_labels": dict(BASE_LABELS)},
                "generate": {"available": bool(generate and generate.get("available")),
                             "note": None if generate is None else generate.get("note")},
                "upload": {"available": True}, "frame": {"available": self.media.extracts_frames},
                "preview": {"available": True, "cost": PREVIEW_COST},
                "max_description_chars": MAX_DESCRIPTION_CHARS}  # fmt: skip

    # -- (a) an image-model edit ------------------------------------------------------------------------

    def start_keyframe_edit(self, base: str, description: str, *, keyframe: str | None = None,
                            opening: bool = False, size: tuple[int, int] | None = None, image: Path | None = None,
                            start_image: str | None = None, frame: Mapping[str, Any] | None = None,
                            segment: str | None = None, segment_frame: int | None = None,
                            scene_epoch: int | None = None, beat: str | None = None,
                            beat_request: bool = False, start_picture: str | None = None,
                            cast: Sequence[str] | None = None) -> dict[str, Any]:  # fmt: skip
        """Edit ``base`` (the keyframe ``keyframe``: the current one or, W42, any earlier beat's; the previous segment's
        last frame ``last``; the starting image ``start``; W42: frame ``segment_frame`` of the scene's published segment
        ``segment``, base ``frame``) into ``description`` with the image model; returns the job's view (poll
        :meth:`keyframe_job`).
        For a scene about to start (``opening``) the starting image is ``image`` (with its crop ``frame``) or the
        Fit / Generate result ``start_image``. Each edit takes a new seed (Redo). ``scene_epoch`` (W47s): the scene the
        edit was asked for (a storyboard picture of that scene's storyboard); refused when a new starting picture has
        replaced it since. W86: the request is kept as its place's last one, and the picture made is its place's result
        not used yet (``beat``: it joins that storyboard beat's pictures instead). #28: ``cast``, an opening's only, the
        actors chosen in the seed panel (ids): the edit fuses their picture LoRAs (none sent: none, as before)."""
        self._check_open()
        self._check_gpu(GpuWork.END_PICTURE)  # W45 (F1): not while another job holds the GPU
        if cast is not None and not opening:
            raise SubmissionRejected("a cast goes only with a picture for the next new scene")
        seed_cast = self.checked_seed_cast(cast) or ()
        if base not in EDIT_BASES:
            raise SubmissionRejected(f"an edit starts from {', '.join(EDIT_BASES)}")
        text = description if isinstance(description, str) else ""
        if not text.strip():
            raise SubmissionRejected("say what the picture should show")
        if len(text) > MAX_DESCRIPTION_CHARS:
            raise SubmissionRejected(f"the description is longer than {MAX_DESCRIPTION_CHARS} characters")
        if self.stills is None:
            raise SubmissionRejected("this launch has no image-edit backend")
        model, note = self.stills.model()
        if model is None:
            raise SubmissionRejected(note)
        width, height = self._keyframe_size(opening, size)
        epoch = 0 if opening else self.snapshot().epoch if scene_epoch is None else int(scene_epoch)
        place = self._place_for(opening, beat, None if opening else epoch)
        if beat_request:  # the storyboard's own request for the beat's picture (it sets it, or takes it out, next)
            place = dataclasses.replace(place, trim=False)
        job = _KeyframeJob(kf.new_id("w"), "edit", epoch, opening, width, height, base=base,
                           description=text.strip(), seed=secrets.randbits(63), place=place, cast=seed_cast)  # fmt: skip
        work = self._keyframes.work_dir(job.id)
        try:
            if base == "keyframe":
                if keyframe is None:
                    raise SubmissionRejected("there is no end picture to edit yet")
                try:
                    record = self._keyframes.draft(keyframe)
                except kf.KeyframeMissing as exc:
                    raise SubmissionRejected(words_or_raise(exc)) from None
                if (record.get("width"), record.get("height")) != (width, height):
                    raise SubmissionRejected("that end picture is for another size")
                job.base_path, job.base_sha256 = str(self._keyframes.path(record["file"])), record["sha256"]
            elif base == "frame":
                if opening:
                    raise SubmissionRejected("a scene about to start has no segment yet")
                job.base_path, job.base_sha256 = self._segment_frame_base(segment, segment_frame, work)
            elif base == "last":
                if opening:
                    raise SubmissionRejected("a scene about to start has no previous segment")
                anchor = self._keyframe_scene().head_anchor
                if anchor is None:
                    raise SubmissionRejected("the scene has no committed last frame yet")
                job.base_path, job.base_sha256 = os.path.realpath(anchor.path), anchor.sha256
            elif opening:
                path = self._opening_base(image, start_image, frame, width, height, work / "start.png", start_picture)
                job.base_path, job.base_sha256 = str(path), kf.sha256_file(path)
            else:
                preview = self._keyframe_scene().preview
                if preview is None:
                    raise SubmissionRejected("the scene's starting image is not stored")
                job.base_path, job.base_sha256 = os.path.realpath(preview.path), preview.sha256
            if kf.sha256_file(Path(job.base_path)) != job.base_sha256:
                raise SubmissionRejected(f"{BASE_LABELS[base]} changed or is missing")
            with self._lock:
                self._check_scene_kept(job)  # W47s: nothing starts for a scene a new starting picture replaced
                self._gpu.claim(f"keyframe:{job.id}", GpuWork.END_PICTURE)  # asked again and claimed in one step
                self._keyframe_jobs[job.id] = job
                self._prune_keyframe_jobs()
                self._hold_keyframe(job, job.base_path)
                self._gpu.put_claimed(_KeyframeGpu(job.id))
        except BaseException:
            self._forget_keyframe_job(job)
            self._keyframes.discard_work(job.id)
            raise
        view = job.view()  # as accepted (the lane may end it at once; the page follows it from this state)
        if beat is None:  # W86: the edit panel reopens with its last request
            asked = {"base": base, "description": job.description, "keyframe": keyframe if base == "keyframe" else None,
                     "segment": segment if base == "frame" else None,
                     "segment_frame": segment_frame if base == "frame" else None, "job": job.id}  # fmt: skip
            try:
                self._place_asked(place, asked)
            except Exception as exc:  # noqa: BLE001 - the edit runs on; only its request is not remembered
                _log.warning("the edit's request was not kept: %s: %s", type(exc).__name__, exc)
        return view

    def _segment_frame_base(self, segment: str | None, index: int | None, work: Path) -> tuple[str, str]:
        """W42: frame ``index`` of the scene's published segment ``segment``, taken into the edit's work folder."""
        snap = self._keyframe_scene()
        if segment is None or segment not in set(self.store.epoch_take_bundles(snap.epoch)):
            raise SubmissionRejected("that is not a published segment of this scene")
        if not isinstance(index, int) or isinstance(index, bool) or index < 0:
            raise SubmissionRejected("the frame is a whole number from 0")
        video = Path(self.media.published_root) / segment / "action.mp4"
        if not self.media.extracts_frames or not video.is_file():
            raise SubmissionRejected("that segment's frames cannot be taken")
        work.mkdir(parents=True, exist_ok=True)
        try:
            still = Path(self.media.extract_frame(video, index, work / "base.png"))
        except AnchorError as exc:
            page_errors.log_failure(_log, "an edit's frame", exc)
            raise SubmissionRejected(FRAME_FAILED) from None
        return str(still), kf.sha256_file(still)

    def _run_keyframe_edit(self, job: _KeyframeJob) -> None:
        from i_am_the_director_now.imagegen.still import StillJob, StillUnavailable, description_clause, failed_text

        work = self._keyframes.root / kf.WORK / job.id
        job.slow = or_cannot(self.stills.loads_in_parts, False)  # W51: always offloaded on it (the page says so)
        self._set_activity(GPU_LOADING_IMAGE)
        started = self._clock()
        try:
            # W87: an edit in a scene fuses the picture LoRAs of the scene's cast now (the maker asks); #28: one for the
            # next new scene those of the actors chosen in the seed panel (none chosen: none).
            cast = self.seed_picture_cast(job.cast) if job.opening else None
            still = StillJob(job.id, str(job.base_path), description_clause(job.description or ""), int(job.seed or 0),
                             job.width, job.height, work / "edit", cast=cast)  # fmt: skip
            def unloading() -> None:
                job.swapped, job.state = True, "unloading"
                self._picture_changed()  # a storyboard beat's line says it too

            def make(alone: bool) -> Any:
                job.state = "editing"
                return self.stills.make(still, keep_resident=True, exclusive=alone)

            # W18 ("run sequentially") and ADR 0031: the GPU owner decides whether the image model loads beside the
            # worker, after it released its optional parts, or in its place.
            made, job.video_worker = self._gpu.make_picture(make, "the image model's load", unloading)
            job.timings["edit_ms"] = self._elapsed(started)
            # W86 (ruling C2): its scene may have been replaced or left while klein made it: it is kept all the same.
            out = made.output
            if out is None:
                raise RuntimeError("the image model wrote no picture")
            base = {"kind": job.base, "sha256": job.base_sha256, "label": BASE_LABELS.get(str(job.base))}
            place = job.place or self._place_for(job.opening, None, None if job.opening else job.epoch)
            # #149: "job" says which edit made it: the page tells its edit's picture by it (a 63-bit seed is rounded in
            # JavaScript, so two seeds can look the same there).
            result = self._new_draft(Path(out), job.width, job.height, kf.EDIT, place=place, role="result", made={
                "job": job.id, "description": job.description, "seed": job.seed, "base": base, "model": made.model,
                "loras": list(made.loras), **({"triggers": made.triggers} if made.triggers else {}),
                "residency": made.residency, "seconds": made.seconds,
                "load_s": made.load_s,
                **({"retention": made.figures["retention"]} if made.figures.get("retention") else {}),
                **({"video_worker": job.video_worker} if job.video_worker else {})})  # fmt: skip
            self._keyframes.discard_work(job.id)  # before it says done: whoever sees it done finds nothing left
            with self._lock:
                job.result = result
                self._end_keyframe_job(job, DONE)
        except Exception as exc:  # noqa: BLE001 - the page shows why
            if isinstance(exc, StillUnavailable):
                job.error_code = exc.code
            page_errors.log_failure(_log, "keyframe edit failed", exc)
            self._keyframes.discard_work(job.id)
            self._end_keyframe_job(job, FAILED, clip_error(failed_text(exc)))
        finally:  # (again, for an exit by anything else: nothing is left either way)
            self._keyframes.discard_work(job.id)
            self._set_activity(None)

    # -- the video-model preview -------------------------------------------------------------------------

    def start_keyframe_preview(self, text: str, *, direct: bool = False, opening: bool = False,
                               size: tuple[int, int] | None = None, image: Path | None = None,
                               start_image: str | None = None, frame: Mapping[str, Any] | None = None,
                               from_keyframe: str | None = None, from_label: str | None = None,
                               start_picture: str | None = None) -> dict[str, Any]:  # fmt: skip
        """Render the typed action once from the real start, unheld and never published, to pick a keyframe from;
        returns the job's view (poll :meth:`keyframe_job`). ``from_keyframe`` (W42, a storyboard beat whose start is
        not rendered yet): the render starts from that keyframe draft instead, as an image-to-video render
        (approximate; ``from_label`` names the picture), unless it is the new scene's starting picture (the opening's
        real start)."""
        self._check_open()
        job_id = kf.new_id("w")
        # W45 (F1): the same plain reason as an edit. Claimed before anything is prepared: a preview of the next scene
        # plans its models, as a scene start does (``GpuOwner.starting_scene``). Accepted, it is the job's claim.
        with self._gpu.accepting(f"keyframe:{job_id}", GpuWork.PREVIEW):
            return self._start_keyframe_preview(job_id, text, direct=direct, opening=opening, size=size, image=image,
                                                start_image=start_image, frame=frame, from_keyframe=from_keyframe,
                                                from_label=from_label, start_picture=start_picture)  # fmt: skip

    def _start_keyframe_preview(self, job_id: str, text: str, *, direct: bool, opening: bool,
                                size: tuple[int, int] | None, image: Path | None, start_image: str | None,
                                frame: Mapping[str, Any] | None, from_keyframe: str | None,
                                from_label: str | None, start_picture: str | None = None) -> dict[str, Any]:  # fmt: skip
        words = text if isinstance(text, str) else ""
        if not words.strip():
            raise SubmissionRejected("type the action to preview first")
        width, height = self._keyframe_size(opening, size)
        source = None
        if from_keyframe is not None:
            try:
                source = self._keyframes.draft(from_keyframe)
            except kf.KeyframeMissing as exc:
                raise SubmissionRejected(words_or_raise(exc)) from None
            if (source.get("width"), source.get("height")) != (width, height):
                raise SubmissionRejected("that end picture is for another size")
        preview_id = kf.new_id("p")
        with self._lock:  # W46b: kept from its folder's creation on (the keyframes collector runs beside requests)
            self._live_previews[preview_id] = 0 if opening else self.snapshot().epoch
        folder = self._keyframes.preview_dir(preview_id)
        folder.mkdir(parents=True, exist_ok=True)
        job = _KeyframeJob(job_id, "preview", 0 if opening else self.snapshot().epoch, opening,
                           width, height, text=words, direct=bool(direct), preview_id=preview_id)  # fmt: skip
        try:
            if source is not None:
                path = self._keyframes.path(source["file"])
                job.base_path, job.base_sha256 = str(path), source["sha256"]
                job.approximate = not (opening and source.get("source") == kf.START)
                job.from_label = from_label or ("the starting picture" if source.get("source") == kf.START
                                                else "the end picture before it")  # fmt: skip
            elif opening:
                path = self._opening_base(image, start_image, frame, width, height, folder / "start.png", start_picture)
                job.base_path, job.base_sha256 = str(path), kf.sha256_file(path)
            else:
                anchor = self._keyframe_scene().head_anchor
                if anchor is None:
                    raise SubmissionRejected("the scene has no committed last frame yet")
                job.base_path, job.base_sha256 = os.path.realpath(anchor.path), anchor.sha256
            with self._selecting:  # the models planned here are the ones this step adopts (``ModelsMixin``)
                planned = self._plan_model_picks() if opening and self._no_live_scene() else None
                with self._lock:
                    self._check_scene_kept(job)  # W47s: nothing starts for a scene a new starting picture replaced
                    if opening:
                        self._next_scene_models(planned)
                    self._keyframe_jobs[job.id] = job
                    self._live_previews[preview_id] = job.epoch
                    self._prune_keyframe_jobs()
                    self._hold_keyframe(job, job.base_path)  # W45 (F1): its start is kept until the preview is done
            threading.Thread(target=self._direct_preview, args=(job,), name="keyframe-preview", daemon=True).start()
        except BaseException:
            self._forget_keyframe_job(job)
            with self._lock:
                self._live_previews.pop(preview_id, None)
            self._keyframes.discard_preview(preview_id)
            raise
        return job.view()

    def _no_live_scene(self) -> bool:
        return self.snapshot().epoch_status not in (EpochStatus.READY, EpochStatus.INITIALIZING)

    def _next_scene_models(self, planned: Any) -> None:
        """A preview of a scene about to start renders on the models that scene starts on: with no live scene, the
        video-model picks made since the last scene start (``planned``) are adopted when the preview is accepted (call
        under the lock), exactly as the scene start adopts them (``SeedMixin.submit_seed``; the start then finds nothing
        left to switch): refused, they stay pending. A live scene (also one that started meanwhile) keeps its models
        until the next scene starts, and the preview renders on them. (Found by W42's smoke: an opening preview made
        after the plain LoRAs were switched off still rendered with them, on the launch's bundle.)"""
        if not self._no_live_scene():
            return
        request = self._bundle_request(planned, "keyframe preview of the next scene (default model)")
        if request is not None:
            self._deliver(request, lambda _: self._adopt_planned(planned))

    def _direct_preview(self, job: _KeyframeJob) -> None:
        """The preview's prompt (the director's, as the direction would get it; the words as typed when direct), then
        its render on the GPU lane."""
        try:
            if job.direct:
                job.prompt = " ".join(str(job.text).split())
            else:
                job.state = "directing"
                job.prompt = self._preview_prompt(job)
            if job.stopped:  # W47s: its scene was replaced while the director wrote its prompt
                self._end_stopped(job)
                self._release_keyframe(job)
                return
            job.state = "waiting"
            self._gpu.put_claimed(_KeyframeGpu(job.id))
        except Exception as exc:  # noqa: BLE001 - the page shows why
            page_errors.log_failure(_log, "keyframe preview not directed", exc)
            self._end_keyframe_job(job, FAILED, clip_error(page_errors.page_text(exc, PREVIEW_UNDIRECTED)))
            self._release_keyframe(job)

    def _preview_prompt(self, job: _KeyframeJob) -> str:
        snap = self.snapshot()
        images = refs.used(snap.references) if not job.opening else ()
        extra: dict[str, Any] = {}
        if images:
            extra = {"references": director_references(images), "descriptions": self._descriptions}
        started = self._clock()
        if job.opening or job.approximate:  # W42: an approximate preview starts from a picture, as an opening does
            result = self.director.resolve_opening(Path(str(job.base_path)), str(job.text),
                                                   snap.director_prompt_sha256, **extra)  # fmt: skip
        else:
            anchor = snap.head_anchor
            result = self.director.resolve_direction(AnchorRef(anchor.anchor_id, Path(anchor.path), anchor.revision),
                                                     str(job.text), snap.context, snap.director_prompt_sha256, **extra)  # fmt: skip
        job.timings["director_ms"] = self._elapsed(started)
        job.director = {"enhanced": bool(result.enhanced), "failure": page_errors.stored_words(result.failure_reason)}
        return str(result.prompt)

    def _preview_job(self, job: _KeyframeJob) -> JobSpec:
        snap = self.snapshot()
        job_id = f"preview-{job.preview_id}"
        opening = job.opening
        as_opening = opening or job.approximate  # an image-to-video render from its start picture
        bundle = self._render_target(scene=not opening)
        images = () if opening else refs.used(snap.references)
        return JobSpec(job_id, snap.epoch, 0, RevisionKind.SEEDED_OPENING if as_opening else RevisionKind.CONTINUATION,
                       "seeded_opening" if as_opening else "continuation", job.prompt, str(job.base_path),
                       str(job.base_sha256),
                       None if as_opening or snap.head_anchor is None else snap.head_anchor.anchor_id,
                       job_seed(job_id, job.prompt), bundle,
                       snap.profile if not opening else type(snap.profile)(job.width, job.height, snap.profile.fps,
                                                                           snap.profile.frames),
                       None if as_opening else snap.reference_anchor, None, images)  # fmt: skip

    def _run_keyframe_preview(self, job: _KeyframeJob) -> None:
        from i_am_the_director_now.media.reference import choose_reference

        folder = self._keyframes.preview_dir(str(job.preview_id))
        job.state = "rendering"
        started = self._clock()
        try:
            spec = self._preview_job(job)
            common: dict[str, Any] = dict(job_id=spec.job_id, revision=0, model_bundle_id=spec.gpu_bundle_id,
                                          prompt=spec.prompt, seed=spec.seed, output_dir=os.path.realpath(folder),
                                          width=job.width, height=job.height, fps=spec.profile.fps)  # fmt: skip
            # W45 (F1): what the render reads besides its start is kept until it is done too.
            self._hold_keyframe(job, None if spec.reference is None else spec.reference.path)
            image = str(job.base_path)
            as_opening = job.opening or job.approximate
            choice = None if as_opening else self.media.motion_prefix(Path(image), str(job.base_sha256))
            carries = choice is not None and choice.prefix is not None
            # The hand-over to the video work, as for a render: klein out unless the preview fits beside it, then (W56)
            # the check that a worker filling the video model's weights finds room in the computer's memory, both
            # before the length prediction (which starts the worker and fills the prompt encoder).
            self._make_room(spec.gpu_bundle_id, job.width, job.height, "a keyframe preview")
            self._check_video_memory(spec.gpu_bundle_id, "a keyframe preview")
            frames, length = self._segment_length(None, spec, str(spec.prompt), prefix=carries, quiet=True)
            common["output_frames"] = frames
            if as_opening:
                request = RenderRequest.seeded_opening(image_path=image, **common)
            else:
                ref = spec.reference
                reference = choose_reference(None if ref is None else ref.path, None if ref is None else ref.sha256,
                                             None if ref is None else ref.anchor_id,
                                             None if ref is None else ref.revision, None)  # fmt: skip
                request = RenderRequest.continuation(anchor_path=image, prefix=choice.prefix,
                                                     reference_path=reference.path, **common)  # fmt: skip
            if job.stopped:  # W47s: its scene was replaced while it prepared (the renderer refuses it too)
                raise RenderCancelled(f"{self._preview_job_id(job)} was stopped before it was sent")
            complete = self.renderer.render(request, timeout_s=self.render_timeout_s or KEYFRAME_TIMEOUT_S)
            self._rendered_generation = self._worker_generation()
            if job.stopped:  # a renderer that cannot stop a render: it ran to its end; nothing of it is kept
                raise RenderCancelled(f"{self._preview_job_id(job)} finished after its scene was replaced")
            media = Path(complete.media_path)
            target = folder / kf.PREVIEW_FILE
            if media.resolve() != target.resolve():
                os.replace(media, target)
            job.timings["render_ms"] = self._elapsed(started)
            job.result = {"id": job.preview_id, "url": f"/api/keyframes/previews/{job.preview_id}/preview.mp4",
                          "frames": complete.frames, "fps": complete.fps, "width": complete.width,
                          "height": complete.height, "prompt": job.prompt, "length": length,
                          "bundle": spec.gpu_bundle_id,
                          "director": job.director, "cost": PREVIEW_COST, "approximate": job.approximate,
                          "approximate_note": APPROXIMATE_NOTE.format(source=job.from_label or "an end picture")
                          if job.approximate else None}  # fmt: skip
            with self._lock:  # W47s: made, or stopped by a scene start meanwhile (one or the other, never both)
                if not job.stopped:
                    self._end_keyframe_job(job, DONE)
            if job.stopped:
                job.result = None
                self._end_stopped(job)
        except Exception as exc:  # noqa: BLE001 - the page shows why
            if job.stopped:  # W47s: cancelled per step (or never sent); its folder, partial output included, goes
                self._end_stopped(job)
                _log.info("keyframe preview %s stopped: its scene was replaced", job.preview_id)
                return
            page_errors.log_failure(_log, "keyframe preview failed", exc)
            job.out_of_memory = page_errors.out_of_memory(exc)
            self._end_keyframe_job(job, FAILED, clip_error(page_errors.page_text(exc, PREVIEW_FAILED, PREVIEW_AGAIN)))

    def discard_preview(self, preview_id: str) -> bool:
        self._check_open()
        with self._lock:
            self._live_previews.pop(preview_id, None)
            running = any(j.preview_id == preview_id and j.state not in (DONE, FAILED)
                          for j in self._keyframe_jobs.values())  # fmt: skip
        if running:
            return False  # its render ends first; the collector removes it then
        try:
            return self._keyframes.discard_preview(preview_id)
        except kf.KeyframeMissing as exc:
            raise SubmissionRejected(words_or_raise(exc)) from None

    # -- jobs ------------------------------------------------------------------------------------------

    def keyframe_job(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            job = self._keyframe_jobs.get(job_id)
        if job is None:
            raise NotFound("no such keyframe job")
        return job.view()

    def _prune_keyframe_jobs(self) -> None:
        """Finished jobs older than the newest 20 are forgotten (inside the lock)."""
        done = [j for j in self._keyframe_jobs.values() if j.state in (DONE, FAILED)]
        for job in sorted(done, key=lambda j: j.started)[:-20]:
            self._keyframe_jobs.pop(job.id, None)

    def _run_keyframe_gpu(self, item: _KeyframeGpu) -> None:
        with self._lock:
            job = self._keyframe_jobs.get(item.job_id)
        if job is None or self._gpu.closing:
            self._gpu.release(f"keyframe:{item.job_id}")  # the app closes before it ran: it loads nothing
            if job is not None:
                self._release_keyframe(job)
            return
        try:
            with self._lock:  # W86 (C2): stopped while it waited, or running from here on (never both)
                stopped = job.stopped is not None
                if not stopped and job.kind == "edit":
                    job.state = EDITING
            if stopped:  # W47s: its scene was replaced while it waited on the lane: dropped, nothing runs
                self._end_stopped(job)
                return
            if job.kind == "edit":
                self._run_keyframe_edit(job)
            else:
                self._run_keyframe_preview(job)
        finally:
            self._gpu.release(f"keyframe:{job.id}")  # ended (already released by _end_keyframe_job but for a defect)
            self._release_keyframe(job)

    def wait_keyframe_job(self, job_id: str, timeout_s: float) -> dict[str, Any]:
        """Block until the job is done or failed (tests, harnesses)."""
        deadline = time.monotonic() + timeout_s
        while True:
            view = self.keyframe_job(job_id)
            if view["state"] in (DONE, FAILED):
                return view
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError(f"keyframe job {job_id} still {view['state']} after {timeout_s:g}s")
            with self._changed:
                self._changed.wait(min(left, 0.05))

    # -- what a submission carries ------------------------------------------------------------------------

    def _keyframe_request(self, draft_id: str | None, *, width: int, height: int) -> dict[str, Any] | None:
        """The coordinator's copy of the keyframe a submission names (None: none); raises SubmissionRejected."""
        if draft_id is None:
            return None
        try:
            record = self._keyframes.draft(draft_id)
        except kf.KeyframeMissing as exc:
            raise SubmissionRejected(words_or_raise(exc)) from None
        if (record.get("width"), record.get("height")) != (width, height):
            raise SubmissionRejected(f"the end picture is {record.get('width')}x{record.get('height')}, not the scene's "
                                     f"{width}x{height}: set it again")  # fmt: skip
        return {"source": record["source"], "file": record["file"], "sha256": record["sha256"], "draft": record["id"],
                "width": width, "height": height, "made": dict(record.get("made") or {})}  # fmt: skip

    def _sent(self, request: Mapping[str, Any] | None, place: Place | None = None) -> None:
        """A submission took its keyframe: every preview goes. W86: ``place``, the end-picture place it was sent from:
        sending empties it when it held the picture sent (its direction's record holds that one now; an unused result
        beside it goes with the send, ruling C6)."""
        if place is not None and request is not None and request.get("draft"):
            try:
                self._empty_place(place, str(request["draft"]))
            except Exception as exc:  # noqa: BLE001 - the place keeps it; the user removes it
                _log.warning("the end picture's place was not emptied: %s: %s", type(exc).__name__, exc)
        with self._lock:
            previews, self._live_previews = set(self._live_previews), {}
        for preview_id in previews:
            try:
                self._keyframes.discard_preview(preview_id)
            except kf.KeyframeMissing:
                pass

    def _take_keyframe(self, take: Any) -> dict[str, Any] | None:
        """The keyframe a redo of ``take`` keeps: the one its render was guided by (its job's copy), else None."""
        rec = (take.recipe or {}).get(RECORD_KEY) if take is not None else None
        if not isinstance(rec, Mapping) or not rec.get("bound") or not take.job_id:
            return None
        path = self._keyframes.job_file(take.job_id)
        if path is None:
            return None
        return {"source": rec.get("source"), "file": self._keyframes.rel(path), "sha256": rec.get("sha256"),
                "from_job": take.job_id, "width": rec.get("width"), "height": rec.get("height"),
                "made": dict(rec.get("made") or {})}  # fmt: skip

    # -- a render's keyframe ------------------------------------------------------------------------------

    def _keyframe_plan(self, job: Any) -> tuple[str | None, dict[str, Any] | None]:
        """The render's keyframe: the file guiding its last frame (None: none) and its ``recipe_json["keyframe"]``
        record (None: the direction had none). The picture is copied into the job's keyframe folder first, so it lives
        as long as the segment."""
        request = getattr(job, "keyframe", None)
        if not request:
            return None, None
        rec: dict[str, Any] = {k: request.get(k) for k in ("source", "sha256", "draft", "from_job", "width", "height")}
        rec["made"] = dict(request.get("made") or {})
        try:
            path, sha = self._keyframes.bind(job.job_id, request)
        except (kf.KeyframeMissing, OSError, ValueError) as exc:
            page_errors.log_failure(_log, f"the end picture of {job.job_id}", exc)
            reason = page_errors.page_text(exc, "its file could not be read")[:300]
            return None, {**rec, "bound": False, "guided": False, "reason": reason}
        rec.update(bound=True, file=self._keyframes.rel(path), sha256=sha)
        if (request.get("width"), request.get("height")) != (job.profile.width, job.profile.height):
            return None, {**rec, "guided": False, "reason": "the end picture is for another size"}
        if job.redo is not None and job.redo.mode is RedoMode.BODY:
            return None, {**rec, "guided": False, "reason": PINNED}
        return str(path), {**rec, "guided": True}

    # -- what the collector keeps --------------------------------------------------------------------------

    def _named_drafts(self) -> set[str]:
        """Drafts a direction record names that was not made into a segment (W86: in any scene, the keyframe column
        alone; a failed, cleared or stopped direction keeps its end picture until its History entry or its scene is
        deleted), and those the live scene's waiting and running revisions name (accepted, perhaps not saved yet)."""
        snap = self.snapshot()
        names = set()
        for revision in (snap.pending_revision, *snap.queued_revisions,
                         None if snap.active is None else snap.active.revision):  # fmt: skip
            rec = None if revision is None else snap.record(revision)
            if rec is not None and rec.keyframe:
                names.add(str(rec.keyframe.get("draft")))
        return names | self.store.unmade_keyframe_drafts()

    def _prune_keyframes(self, live_jobs: set[str]) -> dict[str, int]:
        """The keyframes collector (inside the reclaimer run): job folders by the S12 rule, drafts nothing holds,
        previews no page holds, leftover work folders (never one in flight).

        W86: the drafts kept are read in this order, so that a draft moving from one holder to the next is always seen
        in one of them: those just stored and not placed yet (a place saves its row before it releases one), the bases
        of running edits, every storyboard row's (a send names its draft in a record before it empties the place), then
        the records'."""
        keep_drafts = self._keyframes.fresh()
        with self._lock:
            previews = set(self._live_previews)
            for job in self._keyframe_jobs.values():
                if job.state not in (DONE, FAILED):
                    if job.preview_id:
                        previews.add(job.preview_id)
                    if job.base == "keyframe" and job.base_path:
                        keep_drafts.add(Path(job.base_path).parent.name)
        try:
            keep_drafts |= self._storyboard_drafts()  # W42: every picture a saved storyboard holds (W86: and its place)
            keep_drafts |= self._named_drafts()
            drafts = len(self._keyframes.prune_drafts(keep_drafts))
        except Exception as exc:  # noqa: BLE001 - unread storyboards or records: no draft is removed this run
            _log.warning("storyboards or records not read; keyframe drafts kept: %s: %s", type(exc).__name__, exc)
            drafts = 0
        return {"jobs": len(self._keyframes.prune_jobs(live_jobs)),
                "drafts": drafts,
                "previews": len(self._keyframes.prune_previews(previews)),
                "work": len(self._keyframes.prune_work())}  # fmt: skip

    def _keyframes_scene_changed(self, left: int | None = None) -> None:
        """A new scene (or none): every preview goes (the next collector run). W83b: ``left``, the user continued
        another scene: only scene ``left``'s go; the next new scene's (the starting-image panel's) stays. W86: no
        picture goes: each stays in its scene's storyboard row."""
        with self._lock:
            if left is None:
                self._live_previews.clear()
            else:
                self._live_previews = {k: e for k, e in self._live_previews.items() if e != left}
