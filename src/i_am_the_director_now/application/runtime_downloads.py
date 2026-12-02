"""The models the scene's operations need, asked for and downloaded through the app's shared service (W16).

The rule (the Owner, 2026-11-27): an operation that needs a model that is not on disk asks; a yes downloads it,
verifies it and then the operation runs; a no means that operation does not happen. Each operation's gate is here or
in its own runner; the download itself is ``models/downloads.py`` (one at a time for the whole app). What each
operation's question, yes and no are:

* **Automatic segment lengths** (:data:`~..models.downloads.LENGTH`): asked when a scene starts (its opening's length
  is the first one predicted), or at a direction of a scene that has not answered yet (a scene started before, or
  restored). Yes: the start or the direction waits for the download and then runs, with a predicted length. No: this
  scene renders every segment at the longest segment length (W38: the setting, 20 s by default) and each record says
  :data:`LENGTH_DECLINED`; it is asked at most once per scene (the scenes that said no are kept with the preferences).
* **Keyframe edits** (:data:`~..models.downloads.HOLD`; post-S13 W41, before it Preserve styling's switches): an end
  keyframe edited with the image model while no FLUX.2 [klein] is installed. No: no edit is made (the other ways to set
  a keyframe still work).
* **Face detection** (:data:`~..models.downloads.DETECTION`): a Cast photo or a reference picture added while the face
  detector is missing, the starting image's crop proposal (``POST /api/seed/frame``) and a new scene whose crop or
  reference pictures need faces found; once per launch (one answer for all of them). Yes: the pictures waiting get their
  faces found after the download, the proposal is made again around the faces, a new scene starts after it. No: boxes
  are drawn by hand and the starting image's crop is centred (the user drags it), never placed by face.
* **A restored queue** (W16b): directions restored after a restart in a scene that never answered the length question
  wait (:meth:`DownloadsMixin.resume_restored_queue`) until the user answers; yes downloads the
  length model and then renders them with predicted lengths, no renders them at the longest, each record saying so.
  W17: the same when the launch has no director's model and one of them needs it: the question names it too. After a
  no those typed as-is go on up to the first that needs the director; it waits, with everything behind it, until the
  director starts, or it is removed or edited to be sent as typed. The coordinator holds the queue (W66,
  ``SceneSnapshot.queue_hold``), so no other event starts it, and the page says what it waits for and what to do
  (:meth:`DownloadsMixin.queue_wait`). While a training or a starting image holds
  the GPU, an answer is refused (nothing of it is kept, so it can be given afterwards), and a queue that could go on
  by itself (its models arrived) goes on once when the GPU is given back.
* **The director** (W17, :data:`~..models.downloads.DIRECTOR`): a launch without the director's model (not downloaded
  at setup, or deleted) starts without it. A direction or redo with the director on, a scene start whose opening is
  directed, a Retry of a directed direction, a caption draft (a Cast photo added, or drafted again) and a training's
  descriptions ask for it. Yes: it downloads, the director service starts on it (:meth:`DownloadsMixin.adopt_director`:
  the same start as at launch, no restart) and the operation goes ahead; the Cast's photos waiting for a caption get
  theirs. No: that operation does not happen and its message says so (``downloads.DIRECTOR_DECLINED``); the question a
  photo's caption asks is asked once per launch.
"""

from __future__ import annotations

import dataclasses
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, TypeVar

from i_am_the_director_now.domain.coordinator import AppStopping, SubmissionRejected
from i_am_the_director_now.application.model_processes import APP_STOPPING
from i_am_the_director_now.application.runtime_ports import Unsupported
from i_am_the_director_now.application.runtime_support import _log, writes_uploads
from i_am_the_director_now.domain.types import (
    TERMINAL_PHASES,
    DirectionMode,
    NotFound,
    QueueHold,
    SceneSnapshot,
    SessionRecord,
)
from i_am_the_director_now.domain.user_error import words_or_raise
from i_am_the_director_now.models import downloads as dl
from i_am_the_director_now.models.downloads import ModelsNeeded

T = TypeVar("T")

LENGTH_DECLINED_KEY = "length_model_declined"  # preference: the scenes (epochs) whose user said No to the length model
LENGTH_DECLINED_KEEP = 200
LENGTH_DECLINED = ("you declined the length model for this scene, so every segment is the longest (it is asked "
                   "again at the next scene)")  # fmt: skip
HEAD_MODEL = "duration-head"
HOLD_MODEL = "flux2-klein-4b"
OFFICIAL_MODEL = "ltx"
DETECTOR_MODEL = "face-detector"  # models.face_detector.BUNDLE
DIRECTOR_MODEL = "director"  # models.manifest.DIRECTOR

DIRECTOR_FAILED = "the director's server could not be started; try again, and restart the app if it fails again"
VIDEO_FAILED = "The video model is downloaded, but the app could not use it. Restart the app, then try again."

# W66: what a restored queue that does not go on says (user-facing; ``{rest}``: what waits; ``{later}``: while a job has
# the GPU, no answer is taken, so it comes later; the page says why once, in its pause line).
WAIT_ANSWER = "{rest} for your answer about a model that is not downloaded."
WAIT_DOWNLOAD = "{rest} for the model download (the bar at the top shows it)."
WAIT_OTHER_DOWNLOAD = ("{rest} for your answer about a model that is not downloaded. Another download runs: answer when "
                       "it is done.")  # fmt: skip
WAIT_DIRECTOR = ("{rest} for the director: “{words}” needs it, and its model is not downloaded. Download it{later}, or "
                 "{out}")  # fmt: skip
WAIT_START = "{rest} for the director, which did not start: “{words}” needs it. Start it again{later}, or {out}"
WAIT_GPU = "{rest} for the GPU and then goes on by itself."
OUT_OF_LINE = "remove that direction (Stop clears them all)."
OUT_OF_RERUN = "press Stop: that direction was cut off when the app closed and is made again first."
WAIT_WORDS = 60  # the direction's words there, at most


@dataclass(frozen=True)
class Downloading:
    """An operation waits for its models: ``view`` is the download's (the page follows it)."""

    view: dict[str, Any]


@dataclass(frozen=True)
class Gate:
    """One operation's models for a request (``names``: the models it needs that may be missing)."""

    op: str
    names: tuple[str, ...]


class DownloadsMixin:
    """The download gates of :class:`~.runtime_core.SceneRuntime` (see the module)."""

    # -- the shared service ---------------------------------------------------------------------

    def download_view(self) -> dict[str, Any] | None:
        downloads = self.downloads
        return None if downloads is None else downloads.view()

    def _offers(self, gates: Sequence[Gate]) -> list[tuple[Gate, dict[str, Any]]]:
        downloads = self.downloads
        if downloads is None:
            return []
        found = []
        for gate in gates:
            if gate.names:
                offer = downloads.offer(gate.op, names=gate.names)
                if offer is not None:
                    found.append((gate, offer))
        return found

    def needed_offer(self, gates: Sequence[Gate]) -> dict[str, Any] | None:
        """The question for ``gates`` together (each model once; each operation's sentence), or None: nothing missing."""
        found = self._offers(gates)
        if not found:
            return None
        if len(found) == 1:
            return found[0][1]
        names = list(dict.fromkeys(m["name"] for _, offer in found for m in offer["models"]))
        combined = self.downloads.offer(found[0][0].op, names=names)
        if combined is None:  # pragma: no cover - the models were installed meanwhile
            return None
        return {**combined, "operations": [g.op for g, _ in found], "text": " ".join(o["text"] for _, o in found),
                "no_text": " ".join(o["no_text"] for _, o in found)}  # fmt: skip

    def download_optional_model(self, name: str, download: bool | None) -> Any:
        """S14: an optional video model file the user asked for in Settings > Models (``models.downloads.VIDEO_OPTION``):
        asked, downloaded, then the models are selected again (:meth:`~.runtime_models.ModelsMixin.reload_models`) so its
        part's picker offers it; a pick chooses it, at the next scene. ``NotFound``: no such optional file."""
        downloads = self.downloads
        reqs = [] if downloads is None else [r for r in downloads.requirements if dl.VIDEO_OPTION in r.operations]
        if name not in {r.name for r in reqs}:
            raise NotFound("that is not an optional video model file")
        return self.models_gate([Gate(dl.VIDEO_OPTION, (name,))], download, self.reload_models)

    def models_gate(self, gates: Sequence[Gate], download: bool | None, act: Callable[[], T], *,
                    key: str | None = None, who: str | None = None) -> T | Downloading:  # fmt: skip
        if any(g.op == dl.VIDEO and g.names for g in gates):  # W16c: the downloaded video model is selected first
            video_first = act

            def act() -> T:  # type: ignore[no-redef]
                self.adopt_video_model()
                return video_first()

        if any(g.op == dl.DIRECTOR and g.names for g in gates):  # W17: the downloaded director is started first
            director_first = act

            def act() -> T:  # type: ignore[no-redef]
                self.adopt_director()
                return director_first()

        if any(g.op == dl.LENGTH and g.names for g in gates):  # the length answered: a held restored queue goes on
            first, asking = act, threading.get_ident()

            def act() -> T:  # type: ignore[no-redef]
                # At once, on the request's own thread: refused like the request, before anything changes. After a
                # download, on its thread: nobody is there to refuse, so the queue waits for the GPU. (A queue that
                # needs the director too goes on once that started.)
                self._release_length_hold(refuse=threading.get_ident() == asking)
                return first()

        return self._models_gate(gates, download, act, key=key, who=who)

    def _models_gate(self, gates: Sequence[Gate], download: bool | None, act: Callable[[], T], *,
                     key: str | None = None, who: str | None = None) -> T | Downloading:  # fmt: skip
        """Run ``act()`` now when no gate misses a model (or this runtime has no download service). Missing: without an
        answer (``download`` None) raise :class:`ModelsNeeded` with the question; with the user's yes start the download
        (one at a time: ``SubmissionRejected`` when one runs) and run ``act`` when every model verified, returning
        :class:`Downloading`. A no (``download`` False) is the caller's: it decides what the operation does without."""
        offer = self.needed_offer(gates)
        if offer is None:
            return act()
        if download is None or not offer["enough_space"]:
            raise ModelsNeeded(offer)
        if download is False:
            raise ValueError("a declined operation is handled by its caller")
        names = [m["name"] for m in offer["models"]]
        try:
            view = self.downloads.start(offer["operation"], act, names=names, key=key, who=who)
        except dl.DownloadBusy as exc:
            raise SubmissionRejected(words_or_raise(exc)) from None
        except dl.DownloadRefused as exc:  # installed meanwhile, or the space went
            raise SubmissionRejected(words_or_raise(exc)) from None
        return Downloading(view)

    # -- automatic segment lengths ----------------------------------------------------------------

    def _predicts_lengths(self) -> bool:
        """Whether renders ask for a predicted length (W38: not while predicting is off: nothing to download)."""
        return self.fixed_length is None and self._predict_length and self.renderer.predicts_length

    def _declined_epochs(self) -> set[int]:
        stored = self.store.load_preferences().get(LENGTH_DECLINED_KEY)
        return {int(e) for e in stored if isinstance(e, int)} if isinstance(stored, list) else set()

    def length_declined(self, epoch: int) -> bool:
        """Whether the user said No to the length model for scene ``epoch`` (a No given for "the next scene" binds to
        the first scene started after it)."""
        with self._lock:
            if epoch in self._declined_epochs():
                return True
            pending = self._length_next
            if pending is not None and epoch >= pending:
                self._length_next = None
                self._save_declined(epoch)
                return True
        return False

    def _save_declined(self, epoch: int) -> None:
        kept = sorted(self._declined_epochs() | {int(epoch)})[-LENGTH_DECLINED_KEEP:]
        self.store.save_preferences({LENGTH_DECLINED_KEY: kept})

    def decline_length(self, epoch: int | None) -> None:
        """The user said No: scene ``epoch`` (None: the next scene to start) renders every segment at the longest.
        Refused, with nothing kept, when it would let a restored queue go on while an exclusive job holds the GPU."""
        declined = self._director_declined()
        with self._lock:
            if epoch is None:  # W83: the next NEW scene (never an existing one that is continued)
                self._length_next = self._coordinator.next_epoch
                return
            if self.snapshot().queue_hold is not None:
                self._check_renders()
            self._save_declined(epoch)
            self._go_on(declined)  # the restored queue renders at the longest now

    # -- a restored queue that never answered ---------------------------------------------------------

    def resume_restored_queue(self) -> bool:
        """The launch's start of a restored queue (``resume_queue``), unless its scene never answered the length
        question while the length model is missing, or one of its directions needs the director and its model is
        missing: then the queue waits until the user answers (the page asks, ``length_question``). Returns whether it
        waits."""
        with self._lock:
            waits = self.snapshot().queue_hold is not None and self._how_far(False) is None
        if waits:
            _log.info("the restored queue waits for the user's answer about a missing model")
            return True
        self.resume_queue()
        return False

    @staticmethod
    def _held_line(snap: SceneSnapshot) -> list[SessionRecord]:
        """What a held queue makes, in order: the cut-off directions made again first, then those in the line."""
        line = [snap.record(r) for r in (snap.pending_revision, *snap.queued_revisions) if r is not None]
        return [*snap.reruns, *(r for r in line if r is not None and r.redo is None and r.status not in TERMINAL_PHASES)]

    def _directed_waits(self) -> SessionRecord | None:
        """The first direction of the held queue that needs the director (None: every one is sent as typed)."""
        return next((r for r in self._held_line(self.snapshot()) if r.direction_mode is not DirectionMode.DIRECT), None)

    def _held_gates(self) -> list[Gate]:
        """The models a held queue needs that may be missing."""
        return [self.director_gate(self._directed_waits() is not None), self.length_gate(new_scene=False)]

    def _director_declined(self) -> bool:
        """Whether the user said No to the director in this launch. The download service's own lock (it may be held
        while the Hub answers): never ask it under the runtime's."""
        return self.downloads is not None and self.director_missing and self.downloads.declined(dl.DIRECTOR)

    def _how_far(self, declined: bool) -> bool | None:
        """How far a held queue may go on now (call under the lock): whole (True), only its directions typed as-is
        (False: the user said No to the director, ``declined``, and the next one needs none), or not (None)."""
        if self.needed_offer([self.length_gate(new_scene=False)]) is not None:
            return None
        if not self.director_missing or self._directed_waits() is None:
            return True
        first = next(iter(self._held_line(self.snapshot())), None)
        return False if declined and first is not None and first.direction_mode is DirectionMode.DIRECT else None

    def _release_length_hold(self, *, refuse: bool = False) -> None:
        """The held restored queue goes on as far as it may (:meth:`_how_far`), once. While an exclusive job holds the
        GPU it stays held until the job gives it back (:meth:`_resume_waiting_queue`), or, when a request of the user
        would let it go on (``refuse``), the request is refused and nothing changes. Once the app closes, it stays as
        it is stored."""
        if self.snapshot().queue_hold is None:
            return
        declined = self._director_declined()
        with self._lock:
            self._go_on(declined, refuse=refuse)

    def _go_on(self, declined: bool, *, refuse: bool = False) -> None:
        """:meth:`_release_length_hold` under the lock."""
        hold = self.snapshot().queue_hold
        far = None if hold is None else self._how_far(declined)
        if far is None or (far is False and hold is QueueHold.DIRECTED):  # nothing more may go on now
            self._length_release_due = False
            return
        if refuse:
            self._check_renders()
        if self._gpu.closing:
            return
        if self._gpu.paused is not None:
            self._length_release_due = True
            return
        self._length_release_due = False
        if far:
            self.resume_queue()
        else:
            self.resume_queue(directed=False)

    def _resume_waiting_queue(self) -> None:
        """An exclusive job gave the GPU back: a restored queue that could go on meanwhile goes on now. Never fails the
        job that ended."""
        try:
            if self._length_release_due:
                self._release_length_hold()
        except Exception as exc:  # noqa: BLE001 - the queue's own problem, reported
            _log.warning("the restored queue did not go on: %s: %s", type(exc).__name__, exc)

    def length_question(self) -> dict[str, Any] | None:
        """The question a held restored queue asks by itself (None: nothing is held, its download runs, or what is left
        was declined: the queue's own line still offers it, :meth:`queue_wait`)."""
        if self.snapshot().queue_hold is None or self._length_release_due:  # (due: it goes on when the GPU is free)
            return None
        downloads = self.downloads
        if downloads is not None and downloads.running_for(dl.LENGTH):
            return None
        director, length = self._held_gates()
        if director.names and downloads is not None:
            if downloads.running:
                return None
            if downloads.declined(dl.DIRECTOR):
                director = Gate(dl.DIRECTOR, ())  # W17: not asked again by itself
        offer = self.needed_offer([director, length])
        if offer is None:  # installed or answered meanwhile
            self._release_length_hold()
        return offer

    def queue_wait(self) -> dict[str, Any] | None:
        """W66: why a restored queue does not go on and what to do (None: it does): ``text``, and ``action`` (the
        button's words, None: none) with the ``question`` it asks (None: it needs no download, only a yes)."""
        snap = self.snapshot()
        waiting = self._held_line(snap)
        if snap.queue_hold is None or not waiting or (snap.queue_hold is QueueHold.DIRECTED
                                                      and waiting[0].direction_mode is DirectionMode.DIRECT):  # fmt: skip
            return None
        rest = "The direction waits" if len(waiting) == 1 else "The directions wait"

        def view(text: str, action: str | None = None, question: dict[str, Any] | None = None,
                 **more: str) -> dict[str, Any]:  # fmt: skip
            later = "" if self._gpu.paused is None else " later"
            return {"text": text.format(rest=rest, later=later, **more), "action": action, "question": question}

        if self._length_release_due:
            return {"text": WAIT_GPU.format(rest="The queue waits"), "action": None, "question": None}
        downloads = self.downloads
        if downloads is not None and (downloads.running_for(dl.LENGTH) or downloads.running_for(dl.DIRECTOR)):
            return view(WAIT_DOWNLOAD)
        gates = self._held_gates()
        offer = self.needed_offer(gates)
        first = self._directed_waits()
        if gates[0].names and first is not None and self.needed_offer(gates[1:]) is None:
            words = " ".join(str(first.instruction or "").split())
            words = words if len(words) <= WAIT_WORDS else words[: WAIT_WORDS - 1].rstrip() + "…"
            out = OUT_OF_RERUN if any(r.revision == first.revision for r in snap.reruns) else OUT_OF_LINE
            if offer is None:  # its model is there: it did not start
                return view(WAIT_START, "Start the director", words=words, out=out)
            if self._director_declined():
                return view(WAIT_DIRECTOR, "Download the director", offer, words=words, out=out)
        if offer is None:
            return None  # its models arrived: the next read lets it go on
        if downloads is not None and downloads.running:
            return view(WAIT_OTHER_DOWNLOAD)
        return view(WAIT_ANSWER, "Answer", offer)

    def answer_length_question(self, download: bool) -> dict[str, Any] | None:
        """The user's answer for a held restored queue: yes downloads the length model and then lets the queue render
        with predicted lengths; no renders it at the longest (the scene's records say so). Returns the download's view,
        or None (nothing to download, or no)."""
        with self._lock:
            held = self.snapshot().queue_hold is not None
            epoch = self.snapshot().epoch
            if held:  # nothing of the answer is kept: it can be given when the GPU is free (a no asks again below,
                self._check_renders()  # in the step that keeps it; a yes' download lets the queue go on when it is)
        if not held:
            raise SubmissionRejected("no restored direction waits for the length question")
        gates = self._held_gates()
        if not download:
            if gates[0].names:  # W17: nothing that needs the director runs
                self.downloads.decline(dl.DIRECTOR)
            if self.needed_offer([gates[1]]) is not None:
                self.decline_length(epoch)
            else:
                self._release_length_hold()  # those typed as-is, up to the first that needs the director
            return None
        result = self.models_gate(gates, True, lambda: None)
        return result.view if isinstance(result, Downloading) else None

    def length_gate(self, *, new_scene: bool) -> Gate:
        """The length model a scene start (``new_scene``) or a direction of the current scene needs: none when every
        length is fixed, the renderer predicts none, or this scene said No already."""
        if not self._predicts_lengths():
            return Gate(dl.LENGTH, ())
        if not new_scene:
            epoch = self.snapshot().epoch
            if not epoch or self.length_declined(epoch):
                return Gate(dl.LENGTH, ())
        return Gate(dl.LENGTH, (HEAD_MODEL,))

    # -- keyframe edits (W41) --------------------------------------------------------------------------

    def hold_gate(self, wanted: bool | None) -> Gate:
        """The image model a keyframe edit needs when it is ``wanted`` (the id is the end-frame hold's, H1)."""
        if not wanted or self.stills is None:
            return Gate(dl.HOLD, ())
        try:
            model, _ = self.stills.model()
        except Exception as exc:  # noqa: BLE001 - a scan failure asks nothing; the edit then says why it cannot run
            _log.warning("the image models could not be read for a keyframe edit: %s", exc)
            return Gate(dl.HOLD, ())
        return Gate(dl.HOLD, () if model is not None else (HOLD_MODEL,))

    # -- the video model ----------------------------------------------------------------------------

    def video_model_gate(self) -> Gate:
        """W16c: the LTX-2.5 video model a scene needs, when this launch started without it (not downloaded at setup:
        it is gated, so the download asks for the sign-in and the license)."""
        return Gate(dl.VIDEO, (OFFICIAL_MODEL,) if self.video_model_missing else ())

    def adopt_video_model(self) -> None:
        """After the video model was downloaded: the models are selected again (the reload path: the new bundle and its
        variants adopted; the scene's first render starts the worker on them); no restart. Raises ``SubmissionRejected`` when it still
        cannot be selected."""
        if not self.video_model_missing:
            return
        if self._reselect is None:
            raise SubmissionRejected("the video model cannot be selected in this runtime")
        try:
            self.reload_models()
        except Exception as exc:  # noqa: BLE001 - said plainly; the next start asks again
            _log.warning("the downloaded video model could not be selected", exc_info=exc)
            raise SubmissionRejected(VIDEO_FAILED) from None
        with self._lock:
            self.video_model_missing = False

    # -- the director (W17) --------------------------------------------------------------------------

    def director_gate(self, needed: bool = True) -> Gate:
        """The director's model an operation needs (``needed``: it is directed or described), when this launch has no
        director."""
        return Gate(dl.DIRECTOR, (DIRECTOR_MODEL,) if needed and self.director_missing else ())

    def adopt_director(self) -> None:
        """After the director's model was downloaded: the director service starts on it as at launch (no restart), the
        coordinator directs with it from now on, the Cast drafts the captions that waited, and a restored queue held
        only for it goes on. Raises ``SubmissionRejected`` when it does not start (the next operation asks again)."""
        if not self.director_missing:
            return
        with self._director_start:
            if not self.director_missing:
                return
            service = self._start_director_service()
            with self._lock:
                self.director_missing = False
        _log.info("the director started after its model was downloaded (%s)", service.director.bundle_id)
        if self.cast is not None:
            self.cast.captioner = self.director
            drafted = self.cast.draft_waiting()
            if drafted:
                _log.info("%d Cast photo caption(s) are drafted now", drafted)
        self._release_length_hold()

    def start_deferred_director(self) -> None:
        """W59 (ADR 0030): something first needs the director on a computer too small to keep it loaded from the launch:
        it starts as at a launch (an override that fails its check falls back to the default there too), on the thread
        that needs it; the others that need it meanwhile wait for the same start. Raises ``SubmissionRejected`` when it
        does not start (the next need tries again)."""
        with self._director_start:
            if not self.director_deferred:
                return
            service = self._start_director_service()
            with self._lock:
                self.director_deferred = False
        _log.info("the director was loaded at its first use (%s)", service.director.bundle_id)

    def _start_director_service(self) -> Any:
        """Start the director service and direct with it from now on (the caller holds ``_director_start``). Until it is
        attached, the app's close ends its process and this raises ``AppStopping``."""
        with self._processes.loading():
            return self._load_director()

    def _load_director(self) -> Any:
        from i_am_the_director_now.domain.types import DirectorAdopted

        starter = self.start_director
        if starter is None:
            raise SubmissionRejected("the director cannot be started in this runtime")
        try:
            service = starter()
        except Exception as exc:  # noqa: BLE001 - said plainly; the next operation asks again
            _log.warning("the director did not start", exc_info=exc)
            raise SubmissionRejected(DIRECTOR_FAILED) from None
        if self.closed:  # the app closed while it started (its close found no service to stop)
            service.close()
            raise AppStopping(APP_STOPPING)
        # The coordinator first: a direction waiting on the director lane resolves as soon as the port has it.
        self._deliver(DirectorAdopted(service.director.bundle_id, self._clock()))
        self.director.attach(service)
        context = self.models_context
        if context is not None:
            context.director, context.director_fallback = service.selection, service.fallback_reason
        models = self.models
        if isinstance(models, dict):
            self.models = {**models, "director": {**service.selection.to_json(),
                                                  "fallback_reason": service.fallback_reason}}  # fmt: skip
            self.models.pop("director_model", None)
        return service

    def director_offer(self) -> dict[str, Any] | None:
        """The question a Cast photo's caption asks (None: the director is there, the user said No in this launch, or
        a download runs)."""
        downloads = self.downloads
        if downloads is None or not self.director_missing:
            return None
        if downloads.declined(dl.DIRECTOR) or downloads.running_for(dl.DIRECTOR):
            return None
        return downloads.offer(dl.DIRECTOR)

    def download_director(self, download: bool) -> dict[str, Any] | None:
        """The user's answer to the caption's director question: yes downloads the model, starts the director and
        drafts the waiting captions; no is remembered for this launch (no caption is drafted). Returns the download's
        view (None for a no, or when nothing is missing)."""
        downloads = self.downloads
        if downloads is None:
            raise SubmissionRejected("model downloads are not available in this runtime")
        if not download:
            downloads.decline(dl.DIRECTOR)
            return None
        result = self.models_gate([self.director_gate()], True, lambda: None)
        return result.view if isinstance(result, Downloading) else None

    # -- face detection -----------------------------------------------------------------------------

    def detection_gate(self, wanted: bool) -> Gate:
        """The face detector a new scene needs when ``wanted`` (its crop placed by face, or reference pictures whose
        faces are found): asked unless a detector is there or the user said No in this launch. While its download
        runs the start is refused (it would cut without it)."""
        downloads = self.downloads
        finds, detector = self._cast_detector()
        if not wanted or downloads is None or not finds or downloads.declined(dl.DETECTION):
            return Gate(dl.DETECTION, ())
        if detector is not None:
            return Gate(dl.DETECTION, ())
        if downloads.running_for(dl.DETECTION):
            raise SubmissionRejected("The face detector is downloading: start the scene when it is ready (the bar at "
                                     "the top shows it).")  # fmt: skip
        return Gate(dl.DETECTION, (DETECTOR_MODEL,))

    def _cast_detector(self) -> tuple[bool, Any]:
        """Whether the cast finds faces at all (no cast, or a cast that cannot: False), and its detector now (None:
        none installed)."""
        if self.cast is None:
            return False, None
        try:
            return True, self.cast.detector()
        except Unsupported:
            return False, None

    def rearm_detector(self) -> None:
        """After the face detector was downloaded: the cast builds it again at its next use."""
        if self.cast is not None:
            self.cast.rearm_detector()

    def detection_offer(self) -> dict[str, Any] | None:
        """The question a picture added without a face detector asks (None: a detector is there, the user said No
        in this launch, or its download runs)."""
        downloads = self.downloads
        finds, detector = self._cast_detector()
        if downloads is None or not finds or detector is not None:
            return None
        if downloads.declined(dl.DETECTION) or downloads.running_for(dl.DETECTION):
            return None
        return downloads.offer(dl.DETECTION)

    def download_detector(self, download: bool) -> dict[str, Any] | None:
        """The user's answer to the face-detection question: yes downloads the detector, then the waiting pictures
        get their faces found; no is remembered for this launch (boxes are drawn by hand). Returns the download's
        view (None for a no, or when nothing is missing)."""
        downloads = self.downloads
        if downloads is None:
            raise SubmissionRejected("model downloads are not available in this runtime")
        if not download:
            downloads.decline(dl.DETECTION)
            return None
        result = self.models_gate([Gate(dl.DETECTION, (DETECTOR_MODEL,))], True, self.detect_waiting)
        return result.view if isinstance(result, Downloading) else None

    def detect_waiting(self) -> dict[str, int]:
        """After the detector arrived: the Cast photos and the scene's reference pictures that no detector looked at
        get their faces found now (the only face chosen at once, as when they were added)."""
        self.rearm_detector()
        photos = 0 if self.cast is None else self.cast.detect_waiting()
        pictures = self.detect_waiting_references()
        _log.info("face detection after the detector download: %d photo(s), %d reference picture(s)", photos, pictures)
        return {"photos": photos, "references": pictures}

    @writes_uploads
    def detect_waiting_references(self) -> int:
        """The current scene's reference pictures whose faces no detector looked at (and that the user did not pick or
        draw a box in): found now."""
        if self._cast_detector()[1] is None:
            return 0
        waiting = [r for r in self.references() if r.person is not None and r.person.detector is None
                   and r.person.origin is None]  # fmt: skip
        if not waiting:
            return 0
        found = {r.ref_id: self._with_found(dataclasses.replace(r, person=None)) for r in waiting}
        files = [c.path for r in found.values() if r.person is not None for c in r.person.crops()]

        def compute(now: tuple[Any, ...]) -> tuple[Any, ...]:
            return tuple(found.get(r.ref_id, r) for r in now)

        self._change_references("person", compute, files=files)
        return len(found)

