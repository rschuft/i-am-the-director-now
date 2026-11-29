"""The models the scene's operations need, asked for and downloaded through the app's shared service (W16).

The rule (the Owner, 2026-11-27): an operation that needs a model that is not on disk asks; a yes downloads it,
verifies it and then the operation runs; a no means that operation does not happen. Each operation's gate is here or
in its own runner; the download itself is ``models/downloads.py`` (one at a time for the whole app). What each
operation's question, yes and no are:

* **Automatic segment lengths** (:data:`~..models.downloads.LENGTH`): asked when a scene starts (its opening's length
  is the first one predicted), or at a direction of a scene that has not answered yet (a scene started before, or
  restored). Yes: the start or the direction waits for the download and then runs, with a predicted length. No: this
  scene renders every segment at the fixed 10 s length (``recipe.LENGTH_FALLBACK_FRAMES``) and each record says
  :data:`LENGTH_DECLINED`; it is asked at most once per scene (the scenes that said no are kept with the preferences).
* **Preserve styling** (:data:`~..models.downloads.HOLD`): the scene's switch turned on, the new-scene switch turned on,
  or a direction (or a new scene) that asks for it, while no image model that can preserve styling is installed.
* **Identity hold** (:data:`~..models.downloads.IDENTITY`): turned on (or its mechanism chosen) while the mechanism's
  LoRA is not installed. After the download the models are selected again (the trained-LoRA reload path,
  :meth:`~.runtime_models.ModelsMixin.reload_models`): no restart.
* **This scene's model** (:data:`~..models.downloads.SCENE_MODEL`): a scene that starts with identity hold through
  Ingredients needs the official LTX-2.5 transformer; No: the scene does not start.
* **Face detection** (:data:`~..models.downloads.DETECTION`): a Cast photo or a reference picture added while the face
  detector is missing, the starting image's crop proposal (``POST /api/seed/frame``) and a new scene whose crop or
  reference pictures need faces found; once per launch (one answer for all of them). Yes: the pictures waiting get their
  faces found after the download, the proposal is made again around the faces, a new scene starts after it. No: boxes
  are drawn by hand and the starting image's crop is centred (the Owner drags it), never placed by face.
* **A restored queue** (W16b): directions restored after a restart in a scene that never answered the length question
  wait (the queue is held, :meth:`DownloadsMixin.resume_restored_queue`) until the Owner answers; yes downloads the
  length model and then renders them with predicted lengths, no renders them at 10 s, each record saying so. W17: the
  same when the launch has no director's model: the question names it too; no leaves the queue held (nothing that needs
  the director runs) until a later operation's yes starts the director.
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
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, TypeVar

import i_am_the_director_now.domain.references as refs
from i_am_the_director_now.domain.coordinator import SubmissionRejected
from i_am_the_director_now.domain.runtime_support import _log, writes_uploads
from i_am_the_director_now.inference import recipe
from i_am_the_director_now.models import downloads as dl
from i_am_the_director_now.models.downloads import ModelsNeeded

T = TypeVar("T")

LENGTH_DECLINED_KEY = "length_model_declined"  # preference: the scenes (epochs) whose Owner said No to the length model
LENGTH_DECLINED_KEEP = 200
LENGTH_DECLINED = ("the Owner declined the length model for this scene, so every segment is 10 s (it is asked again "
                   "at the next scene)")  # fmt: skip
HEAD_MODEL = "duration-head"
HOLD_MODEL = "flux2-klein-4b"
MECHANISM_MODELS = {refs.MECHANISM_MSR: "licon-msr-v2", refs.MECHANISM_INGREDIENTS: "ic-lora-ingredients"}
OFFICIAL_MODEL = "ltx"
DETECTOR_MODEL = "face-detector"  # models.face_detector.BUNDLE
DIRECTOR_MODEL = "director"  # models.manifest.DIRECTOR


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
        downloads = getattr(self, "downloads", None)
        return None if downloads is None else downloads.view()

    def _offers(self, gates: Sequence[Gate]) -> list[tuple[Gate, dict[str, Any]]]:
        downloads = getattr(self, "downloads", None)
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
        """S14: an optional video model file the Owner asked for in Settings > Models (``models.downloads.VIDEO_OPTION``):
        asked, downloaded, then the models are selected again (:meth:`~.runtime_models.ModelsMixin.reload_models`) so its
        part's picker offers it; a pick chooses it, at the next scene. ``LookupError``: no such optional file."""
        downloads = getattr(self, "downloads", None)
        reqs = [] if downloads is None else [r for r in downloads.requirements if dl.VIDEO_OPTION in r.operations]
        if name not in {r.name for r in reqs}:
            raise LookupError(f"{name!r} is not an optional video model file")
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
            first = act

            def act() -> T:  # type: ignore[no-redef]
                self._release_length_hold()
                return first()

        return self._models_gate(gates, download, act, key=key, who=who)

    def _models_gate(self, gates: Sequence[Gate], download: bool | None, act: Callable[[], T], *,
                     key: str | None = None, who: str | None = None) -> T | Downloading:  # fmt: skip
        """Run ``act()`` now when no gate misses a model (or this runtime has no download service). Missing: without an
        answer (``download`` None) raise :class:`ModelsNeeded` with the question; with the Owner's yes start the download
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
            raise SubmissionRejected(str(exc)) from None
        except ValueError as exc:  # installed meanwhile, or the space went
            raise SubmissionRejected(str(exc)) from None
        return Downloading(view)

    # -- automatic segment lengths ----------------------------------------------------------------

    def _predicts_lengths(self) -> bool:
        return self.fixed_length is None and callable(getattr(self.renderer, "predict_length", None))

    def _declined_epochs(self) -> set[int]:
        stored = self.store.load_preferences().get(LENGTH_DECLINED_KEY)
        return {int(e) for e in stored if isinstance(e, int)} if isinstance(stored, list) else set()

    def length_declined(self, epoch: int) -> bool:
        """Whether the Owner said No to the length model for scene ``epoch`` (a No given for "the next scene" binds to
        the first scene started after it)."""
        with self._lock:
            if epoch in self._declined_epochs():
                return True
            pending = getattr(self, "_length_next", None)
            if pending is not None and epoch >= pending:
                self._length_next = None
                self._save_declined(epoch)
                return True
        return False

    def _save_declined(self, epoch: int) -> None:
        kept = sorted(self._declined_epochs() | {int(epoch)})[-LENGTH_DECLINED_KEEP:]
        self.store.save_preferences({LENGTH_DECLINED_KEY: kept})

    def decline_length(self, epoch: int | None) -> None:
        """The Owner said No: scene ``epoch`` (None: the next scene to start) renders every segment at 10 s."""
        with self._lock:
            if epoch is None:
                self._length_next = self._coordinator.snapshot().epoch + 1
            else:
                self._save_declined(epoch)
        if epoch is not None:
            self._release_length_hold()  # the restored queue renders at 10 s now

    # -- a restored queue that never answered ---------------------------------------------------------

    def resume_restored_queue(self) -> bool:
        """The launch's start of a restored queue (``resume_queue``), unless its scene never answered the length
        question while the length model is missing: then the queue is held until the Owner answers (the page asks,
        ``length_question``). Returns whether it was held."""
        recovery = getattr(self, "recovery", None)
        waiting = bool(recovery is not None and (recovery.waiting or recovery.reruns))
        held = self.director_gate().names or self.needed_offer([self.length_gate(new_scene=False)]) is not None
        if waiting and held:
            with self._lock:
                self._length_held = True
            _log.info("the restored queue waits for the length question (its scene never answered it)")
            return True
        self.resume_queue()
        return False

    def _release_length_hold(self) -> None:
        with self._lock:
            held, self._length_held = getattr(self, "_length_held", False), False
        if held:
            self.resume_queue()

    def length_question(self) -> dict[str, Any] | None:
        """The question a held restored queue asks (None: nothing is held, or its download runs)."""
        if not getattr(self, "_length_held", False):
            return None
        downloads = getattr(self, "downloads", None)
        if downloads is not None and downloads.running_for(dl.LENGTH):
            return None
        director = self.director_gate()
        if director.names and downloads is not None and (downloads.declined(dl.DIRECTOR) or downloads.running):
            return None  # W17: the Owner said No to the director (the queue stays held), or a download runs
        offer = self.needed_offer([director, self.length_gate(new_scene=False)])
        if offer is None and not director.names:  # installed or answered meanwhile
            self._release_length_hold()
        return offer

    def answer_length_question(self, download: bool) -> dict[str, Any] | None:
        """The Owner's answer for a held restored queue: yes downloads the length model and then lets the queue render
        with predicted lengths; no renders it at 10 s (the scene's records say so). Returns the download's view, or
        None (nothing to download, or no)."""
        with self._lock:
            held = getattr(self, "_length_held", False)
            epoch = self._coordinator.snapshot().epoch
        if not held:
            raise SubmissionRejected("no restored direction waits for the length question")
        gates = [self.director_gate(), self.length_gate(new_scene=False)]
        if not download:
            director_missing = bool(gates[0].names)
            if director_missing:  # W17: nothing that needs the director runs; the queue stays held
                self.downloads.decline(dl.DIRECTOR)
            if self.needed_offer([gates[1]]) is not None:
                if director_missing:
                    with self._lock:
                        self._save_declined(epoch)
                else:
                    self.decline_length(epoch)
            return None
        result = self.models_gate(gates, True, lambda: None)
        return result.view if isinstance(result, Downloading) else None

    def length_gate(self, *, new_scene: bool) -> Gate:
        """The length model a scene start (``new_scene``) or a direction of the current scene needs: none when every
        length is fixed, the renderer predicts none, or this scene said No already."""
        if not self._predicts_lengths():
            return Gate(dl.LENGTH, ())
        if not new_scene:
            epoch = self._coordinator.snapshot().epoch
            if not epoch or self.length_declined(epoch):
                return Gate(dl.LENGTH, ())
        return Gate(dl.LENGTH, (HEAD_MODEL,))

    # -- Preserve styling ---------------------------------------------------------------------------

    def hold_gate(self, wanted: bool | None) -> Gate:
        """The image model Preserve styling needs when it is ``wanted`` (switched on, or asked for by a direction)."""
        if not wanted or self.stills is None:
            return Gate(dl.HOLD, ())
        try:
            model, _ = self.stills.model()
        except Exception as exc:  # noqa: BLE001 - a scan failure asks nothing; the hold then releases as before
            _log.warning("the image models could not be read for Preserve styling: %s", exc)
            return Gate(dl.HOLD, ())
        return Gate(dl.HOLD, () if model is not None else (HOLD_MODEL,))

    # -- identity hold ------------------------------------------------------------------------------

    def _wanted_mechanism(self, mechanism: str | None) -> str | None:
        """The mechanism identity hold would use once installed: the one named, else the preferred one offered."""
        if mechanism is not None:
            return mechanism
        if recipe.INGREDIENTS_OFFERED and recipe.INGREDIENTS_PREFERRED:
            return refs.MECHANISM_INGREDIENTS
        return refs.MECHANISM_MSR

    def identity_gate(self, enabled: bool, mechanism: str | None) -> Gate:
        """The LoRA identity hold needs when it is turned on (or ``mechanism`` chosen) and that mechanism is not
        usable in this launch."""
        if mechanism is not None and mechanism not in refs.HOLD_MECHANISMS:
            return Gate(dl.IDENTITY, ())
        if mechanism is not None and mechanism in self._mechanisms():
            return Gate(dl.IDENTITY, ())
        if mechanism is None and (not enabled or self._mechanism() is not None):
            return Gate(dl.IDENTITY, ())
        wanted = self._wanted_mechanism(mechanism)
        if wanted == refs.MECHANISM_INGREDIENTS and not recipe.INGREDIENTS_OFFERED:
            return Gate(dl.IDENTITY, ())
        return Gate(dl.IDENTITY, (MECHANISM_MODELS[wanted],))

    def set_identity_hold_with_models(self, enabled: bool, mechanism: str | None = None) -> dict[str, Any]:
        """:meth:`set_identity_hold`, after the models are selected again when the mechanism is not usable yet (its LoRA
        was just downloaded: the trained-LoRA reload path, no restart)."""
        if self.identity_gate(enabled, mechanism).names and getattr(self, "_reselect", None) is not None:
            self.reload_models()
        return self.set_identity_hold(enabled) if mechanism is None else self.set_identity_hold(enabled, mechanism)

    # -- this scene's model -------------------------------------------------------------------------

    def scene_model_gate(self) -> Gate:
        """The official LTX-2.5 transformer a scene starting now needs: identity hold on through Ingredients while the
        official bundle could not be selected."""
        with self._lock:
            enabled = self._identity_hold
        if not enabled or self.hold_bundles is None or self._mechanism() != refs.MECHANISM_INGREDIENTS:
            return Gate(dl.SCENE_MODEL, ())
        if self.hold_bundles.get(refs.MECHANISM_INGREDIENTS) is not None:
            return Gate(dl.SCENE_MODEL, ())
        return Gate(dl.SCENE_MODEL, (OFFICIAL_MODEL,))

    def reselect_for_scene_model(self) -> None:
        """After the official files were downloaded: select the models again (the reload path) so the scene starts on
        the official bundle."""
        if self.scene_model_gate().names and getattr(self, "_reselect", None) is not None:
            self.reload_models()

    # -- the video model ----------------------------------------------------------------------------

    def video_model_gate(self) -> Gate:
        """W16c: the LTX-2.5 video model a scene needs, when this launch started without it (not downloaded at setup:
        it is gated, so the download asks for the sign-in and the license)."""
        return Gate(dl.VIDEO, (OFFICIAL_MODEL,) if getattr(self, "video_model_missing", False) else ())

    def adopt_video_model(self) -> None:
        """After the video model was downloaded: the models are selected again (the reload path: the new bundle and its
        variants adopted; the scene's first render starts the worker on them); no restart. Raises ``SubmissionRejected`` when it still
        cannot be selected."""
        if not getattr(self, "video_model_missing", False):
            return
        if getattr(self, "_reselect", None) is None:
            raise SubmissionRejected("the video model cannot be selected in this runtime")
        try:
            self.reload_models()
        except Exception as exc:  # noqa: BLE001 - said plainly; the next start asks again
            first = str(exc).splitlines()[0][:200] if str(exc) else type(exc).__name__
            raise SubmissionRejected(f"The video model is downloaded but could not be selected: {first}") from None
        with self._lock:
            self.video_model_missing = False

    # -- the director (W17) --------------------------------------------------------------------------

    def director_gate(self, needed: bool = True) -> Gate:
        """The director's model an operation needs (``needed``: it is directed or described), when this launch has no
        director."""
        return Gate(dl.DIRECTOR, (DIRECTOR_MODEL,) if needed and getattr(self, "director_missing", False) else ())

    def adopt_director(self) -> None:
        """After the director's model was downloaded: the director service starts on it as at launch (no restart), the
        coordinator directs with it from now on, the Cast drafts the captions that waited, and a restored queue held
        only for it goes on. Raises ``SubmissionRejected`` when it does not start (the next operation asks again)."""
        from i_am_the_director_now.domain.types import DirectorAdopted

        if not getattr(self, "director_missing", False):
            return
        with self._director_start:
            if not self.director_missing:
                return
            starter = getattr(self, "start_director", None)
            if starter is None or not callable(getattr(self.director, "attach", None)):
                raise SubmissionRejected("the director cannot be started in this runtime")
            try:
                service = starter()
            except Exception as exc:  # noqa: BLE001 - said plainly; the next operation asks again
                first = str(exc).splitlines()[0][:200] if str(exc) else type(exc).__name__
                raise SubmissionRejected(f"the director's server reported: {first}") from None
            # The coordinator first: a direction waiting on the director lane resolves as soon as the port has it.
            self._deliver(DirectorAdopted(service.director.bundle_id, self._clock()))
            self.director.attach(service)
            context = getattr(self, "models_context", None)
            if context is not None:
                context.director, context.director_fallback = service.selection, service.fallback_reason
            models = getattr(self, "models", None)
            if isinstance(models, dict):
                self.models = {**models, "director": {**service.selection.to_json(),
                                                      "fallback_reason": service.fallback_reason}}  # fmt: skip
                self.models.pop("director_model", None)
            with self._lock:
                self.director_missing = False
        _log.info("the director started after its model was downloaded (%s)", service.director.bundle_id)
        if self.cast is not None:
            self.cast.captioner = self.director
            drafted = self.cast.draft_waiting() if callable(getattr(self.cast, "draft_waiting", None)) else 0
            if drafted:
                _log.info("%d Cast photo caption(s) are drafted now", drafted)
        if getattr(self, "_length_held", False) and self.needed_offer([self.length_gate(new_scene=False)]) is None:
            self._release_length_hold()

    def director_offer(self) -> dict[str, Any] | None:
        """The question a Cast photo's caption asks (None: the director is there, the Owner said No in this launch, or
        a download runs)."""
        downloads = getattr(self, "downloads", None)
        if downloads is None or not getattr(self, "director_missing", False):
            return None
        if downloads.declined(dl.DIRECTOR) or downloads.running_for(dl.DIRECTOR):
            return None
        return downloads.offer(dl.DIRECTOR)

    def download_director(self, download: bool) -> dict[str, Any] | None:
        """The Owner's answer to the caption's director question: yes downloads the model, starts the director and
        drafts the waiting captions; no is remembered for this launch (no caption is drafted). Returns the download's
        view (None for a no, or when nothing is missing)."""
        downloads = getattr(self, "downloads", None)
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
        faces are found): asked unless a detector is there or the Owner said No in this launch. While its download
        runs the start is refused (it would cut without it)."""
        downloads = getattr(self, "downloads", None)
        detector = getattr(self.cast, "detector", None)
        if not wanted or downloads is None or not callable(detector) or downloads.declined(dl.DETECTION):
            return Gate(dl.DETECTION, ())
        if detector() is not None:
            return Gate(dl.DETECTION, ())
        if downloads.running_for(dl.DETECTION):
            raise SubmissionRejected("The face detector is downloading: start the scene when it is ready (the bar at "
                                     "the top shows it).")  # fmt: skip
        return Gate(dl.DETECTION, (DETECTOR_MODEL,))

    def rearm_detector(self) -> None:
        """After the face detector was downloaded: the cast builds it again at its next use."""
        rearm = getattr(self.cast, "rearm_detector", None)
        if callable(rearm):
            rearm()

    def detection_offer(self) -> dict[str, Any] | None:
        """The question a picture added without a face detector asks (None: a detector is there, the Owner said No
        in this launch, or its download runs)."""
        downloads = getattr(self, "downloads", None)
        detector = getattr(self.cast, "detector", None)
        if downloads is None or not callable(detector) or detector() is not None:
            return None
        if downloads.declined(dl.DETECTION) or downloads.running_for(dl.DETECTION):
            return None
        return downloads.offer(dl.DETECTION)

    def download_detector(self, download: bool) -> dict[str, Any] | None:
        """The Owner's answer to the face-detection question: yes downloads the detector, then the waiting pictures
        get their faces found; no is remembered for this launch (boxes are drawn by hand). Returns the download's
        view (None for a no, or when nothing is missing)."""
        downloads = getattr(self, "downloads", None)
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
        photos = self.cast.detect_waiting() if callable(getattr(self.cast, "detect_waiting", None)) else 0
        pictures = self.detect_waiting_references()
        _log.info("face detection after the detector download: %d photo(s), %d reference picture(s)", photos, pictures)
        return {"photos": photos, "references": pictures}

    @writes_uploads
    def detect_waiting_references(self) -> int:
        """The current scene's reference pictures whose faces no detector looked at (and that the Owner did not pick or
        draw a box in): found now."""
        if self.cast is None or getattr(self.cast, "detector", lambda: None)() is None:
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

