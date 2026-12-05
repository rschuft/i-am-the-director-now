"""The models an operation needs, downloaded when the user says yes: one service for the whole app (W11, W16).

The Owner's words of 2026-11-27: "Yes, if we need it for an operation, it needs to be downloaded. It's fine to confirm,
but if they say no, no training will happen." and, for every other operation that needs a model: "Yes, same rule."

* **What can be downloaded** (:data:`APP_REQUIREMENTS`): every model an operation can need and the app can fetch, each
  with its plain name, the operations that need it, and whether it is needed now (missing, or not matching its pin):
  the LTX-2.5 dev transformer (training), BiRefNet (training, Generate with actors), the length model (automatic
  segment lengths), FLUX.2 [klein] 4B (keyframe edits, Generate, Fit's outpaint), its outpaint LoRA (Fit's outpaint),
  the LTX-2.5 video model (a scene), the face detector (face boxes) and, since W17, the
  director's model (a
  direction, a scene start, a caption, a training's descriptions) and the training environment (training; built, not
  downloaded as one file: its size is an estimate). Hub models are the pinned bundles of ``models.lock.json``; the face
  detector is the pinned OpenCV Zoo file (``models/face_detector.py``); the training environment is built by
  ``training/environment.py`` in the download's own process.
* **Asking** (:meth:`ModelDownloads.offer`). An operation that needs a missing model asks first: each model with the
  bytes still to fetch, the free space of the drive that will hold it, and whether that space covers them plus
  :data:`~.downloader.DISK_MARGIN_BYTES`; without it there is no Download, only the space needed and Settings ->
  Storage. No is no: the operation does not happen (each operation says what that means, :data:`OPERATIONS`).
* **Downloading** (:meth:`ModelDownloads.start`). One download at a time for the whole app, in its own windowless
  process (``models/fetch_child.py``, kill-on-close job, never the GPU): the same fetch as ``models fetch`` (pins, size
  and SHA-256 verified in the model's staging folder, then one rename into place; the Hub library's own credentials).
  Progress (bytes, %, the model) is read from its events; Cancel kills it and deletes the staging folder. Rendering,
  scenes and the director keep working.
* **Then the operation.** When every model verifies, the operation that asked runs as it would have with the files
  there (``on_ready``). A failure (network, a gated repository the account cannot open, a checksum mismatch, the disk
  filling up) is said in plain words, nothing is left in a model's place, the operation does not run, and Retry
  (:meth:`ModelDownloads.retry`) downloads again and then runs it.
* **Restarts.** Nothing is persisted: a download the app stopping interrupted leaves only a staging folder, which the
  next start deletes; nothing that waited for it runs after a restart.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from i_am_the_director_now import page_errors
from i_am_the_director_now.childproc import ManagedChild, child_environment, describe_exit_code
from i_am_the_director_now.domain.user_error import UserError
from i_am_the_director_now.models import downloader
from i_am_the_director_now.models.manifest import (
    BIREFNET,
    DIRECTOR as DIRECTOR_SPEC,
    DURATION_HEAD,
    FLUX2_KLEIN,
    FLUX2_KLEIN_BASE_TRANSFORMER,
    FLUX2_KLEIN_OUTPAINT,
    LTX,
    LTX_DEV_TRANSFORMER,
    LTX_NVFP4_TRANSFORMER,
    BundleSpec,
    ModelLock,
    entry_is_pinned,
    local_file,
    read_bundle_manifest,
)

_log = logging.getLogger("i_am_the_director_now.models.downloads")

FOLDER = "model-downloads"  # under .local\cache: the request and the events of the current download
LOG_NAME = "model-downloads.log"
CHILD_MODULE = "i_am_the_director_now.models.fetch_child"

# The operations that ask (W16). Each id is what a route names; the page shows the texts.
TRAINING = "training"
LENGTH = "length"  # a segment's length predicted by the length model (the duration head)
HOLD = "hold"  # keyframe edits' image model (post-S13 W41; the id is the end-frame hold's, H1)
GENERATE = "generate"  # a starting image made from words
FIT = "fit"  # Fit's outpaint
DETECTION = "detection"  # face boxes proposed for Cast photos and reference pictures
VIDEO = "video"  # W16c: a scene needs the LTX-2.5 video model, not downloaded at setup (gated: sign-in and license)
DIRECTOR = "director"  # W17: a direction, a scene start, a caption or a description needs the director's model
VIDEO_OPTION = "video-option"  # S14: an optional video model file the user asked for in Settings > Models


@dataclass(frozen=True)
class Operation:
    """What an operation that needs models says: ``subject`` needs them (``plural``: "need"), what happens when
    they are ready (``then``, one model / several), what No means (``no``), what a failed download did not do
    (``nothing``), what a failed start after the download did not do (``not_started``), and where to try again."""

    id: str
    subject: str
    then: tuple[str, str]
    no: str
    nothing: str
    not_started: str
    again: str = "then try again"
    plural: bool = False


OPERATIONS: dict[str, Operation] = {op.id: op for op in (
    Operation(TRAINING, "Training", ("Training starts when it's ready.", "Training starts when they're ready."),
              "No training starts.", " Nothing was installed and no training started.", "the training did not start",
              "then press Train again"),
    Operation(LENGTH, "Automatic segment lengths",
              ("What is waiting renders when it's ready, with a predicted length.",
               "What is waiting renders when they're ready, with a predicted length."),
              "No: this scene renders every segment at the longest length (Settings), and its notes say so.",
              " Nothing was installed and what was waiting did not start.", "what was waiting did not start",
              plural=True),
    Operation(HOLD, "End pictures", ("Make the end picture again when it's ready.",
                                     "Make the end picture again when they're ready."),
              "No: no end picture is made (the other ways to set one still work).",
              " Nothing was installed and no end picture was made.", "no end picture was made", plural=True),
    Operation(GENERATE, "Generate", ("The picture is made when it's ready.", "The picture is made when they're ready."),
              "No: no picture is made.", " Nothing was installed and no picture was made.", "the picture was not made"),
    Operation(FIT, "Fit with outpaint", ("The picture is made when it's ready.",
                                         "The picture is made when they're ready."),
              "No: Fit does not run (Blurred sides needs no model).", " Nothing was installed and Fit did not run.",
              "Fit did not run"),
    Operation(VIDEO, "A scene", ("The scene starts when it's ready.", "The scene starts when they're ready."),
              "No: no scene starts until the video model is downloaded.",
              " Nothing was installed and the scene did not start.", "the scene did not start", plural=False),
    Operation(DIRECTOR, "The director", ("The director starts when it's ready, and what you asked for goes ahead.",
                                         "The director starts when they're ready, and what you asked for goes ahead."),
              "No: nothing that needs the director happens (a direction or scene with the director off still runs "
              "with your words as typed).", " Nothing was installed and the director did not start.",
              "the director did not start"),
    Operation(VIDEO_OPTION, "This optional video model file",
              ("The transformer's picker in Settings > Models offers it when it's ready (a pick applies at the next "
               "scene).", "The pickers in Settings > Models offer them when they're ready."),
              "No: nothing is downloaded and the video model stays as it is.", " Nothing was installed.",
              "nothing changed"),
    Operation(DETECTION, "Face detection",
              ("The waiting pictures get their face boxes (and the starting image's crop its place by face) when it's "
               "ready.", "The waiting pictures get their face boxes when they're ready."),
              "No: draw the boxes by hand, and place the starting image's crop yourself (it is centred).",
              " Nothing was installed; draw the boxes by hand.",
              "the waiting pictures were not looked at"),
)}  # fmt: skip

# W17: what a No to the director's model means for each operation that asked (said plainly; nothing happened).
DIRECTOR_DECLINED = {
    "direction": "The direction was not sent: it needs the director, whose model is not downloaded. Turn the director "
                 "off to send your words as typed.",
    "scene": "The scene did not start: its opening needs the director, whose model is not downloaded. Turn the "
             "director off to start it with your words as typed.",
    "caption": "No caption was drafted: captions need the director, whose model is not downloaded. Type the caption "
               "yourself, or draft it again to be asked once more.",
}  # fmt: skip


@dataclass(frozen=True)
class EnvironmentBuild:
    """W17: something an operation needs that is built, not one pinned file: the training environment (its pinned
    packages from PyPI and the pinned LTX-2 trainer commit from GitHub, ``training/environment.py``). ``bytes`` is an
    estimate of what the build downloads (shown as "about")."""

    name: str
    bytes: int
    folder: Callable[[Any], Path]


# About what a first build of the training environment downloads with an empty uv cache: the seven pinned packages
# and the trainer's commit (measured at W15: about 78 MB). Shown as an estimate.
TRAINING_ENVIRONMENT_BYTES = 80_000_000
TRAINING_ENVIRONMENT = "training-environment"


@dataclass(frozen=True)
class UrlFile:
    """A model that is not on the Hub: one pinned file from a URL into its folder (the face detector)."""

    name: str  # what the page and the events call it
    url: str
    path: str  # its file name in ``folder``
    bytes: int
    sha256: str
    folder: Callable[[Any], Path]


# The parts of an actor's training (W87): the video LoRA, then the picture LoRA (``training/jobs.py``).
VIDEO_PART, PICTURE_PART = "video", "picture"


@dataclass(frozen=True)
class Requirement:
    """A model an operation may need: its bundle (or ``url`` file), its name on the page, whether it is needed now
    (missing or not matching its pin), the operations that need it and, for a training, for which background
    settings and which of its parts (``parts``: :data:`VIDEO_PART`, :data:`PICTURE_PART`)."""

    spec: BundleSpec | None
    label: str
    needed: Callable[[Any], bool]
    for_mode: Callable[[str], bool] = lambda mode: True
    operations: tuple[str, ...] = (TRAINING,)
    url: UrlFile | None = None
    build: EnvironmentBuild | None = None
    parts: tuple[str, ...] = (VIDEO_PART,)

    def __post_init__(self) -> None:
        if sum(x is not None for x in (self.spec, self.url, self.build)) != 1:
            raise ValueError("a requirement is a Hub bundle, a URL file or an environment build")

    @property
    def name(self) -> str:
        if self.spec is not None:
            return self.spec.name
        return self.url.name if self.url is not None else self.build.name  # type: ignore[union-attr]

    @property
    def repo(self) -> str:
        if self.spec is not None:
            return self.spec.repo_id
        return self.url.url if self.url is not None else "PyPI and GitHub"  # type: ignore[union-attr]

    @property
    def host(self) -> str:
        """Where a failed download could not be reached (plain words)."""
        if self.spec is not None:
            return "Hugging Face"
        return "its download site" if self.url is not None else "PyPI or GitHub"

    @property
    def gated(self) -> bool:
        return bool(self.spec is not None and self.spec.gated)

    def folder(self, settings: Any) -> Path:
        if self.spec is not None:
            return Path(settings.models_downloaded_dir).joinpath(*self.spec.directory.split("/"))
        if self.url is not None:
            return Path(self.url.folder(settings))
        return Path(self.build.folder(settings))  # type: ignore[union-attr]


# -- the app's models -----------------------------------------------------------------------------


def _locked(settings: Any, spec: BundleSpec) -> Any:
    try:
        return ModelLock.load(Path(settings.models_lock_file)).bundles.get(spec.name)
    except (OSError, ValueError):
        return None


def bundle_missing(settings: Any, spec: BundleSpec) -> bool:
    """Whether a file of ``spec`` is not at its place with its pinned size (the fetch verifies the hash)."""
    locked = _locked(settings, spec)
    if locked is None:
        return True
    root = Path(settings.models_downloaded_dir)
    for item in locked.files:
        path = local_file(root, spec, item.path)
        try:
            if path.stat().st_size != item.bytes:
                return True
        except OSError:
            return True
    return False


def bundle_changed(settings: Any, spec: BundleSpec) -> bool:
    """Whether the verified copy of ``spec`` (its ``bundles.json`` entry) is another version than ``models.lock.json``
    pins: an update changed the pin. The app treats that copy as not downloaded (ADR 0017): the launch starts without it
    and the operation that needs it asks for the new files."""
    locked = _locked(settings, spec)
    if locked is None:
        return False
    try:
        entry = read_bundle_manifest(Path(settings.bundle_manifest_file)).get(spec.name)
    except (OSError, ValueError):
        return False
    return entry is not None and not entry_is_pinned(entry, locked)


def bundle_needed(settings: Any, spec: BundleSpec) -> bool:
    """A bundle the launch resolves through ``bundles.json`` (the video model, the director): needed when a file is not
    at its place with its pinned size, or when its verified copy is another version than the pin."""
    return bundle_missing(settings, spec) or bundle_changed(settings, spec)


def _dev_transformer_needed(settings: Any) -> bool:
    from i_am_the_director_now.models.training_assets import status

    return status(settings)["state"] in ("missing", "wrong-size", "mismatch")


def _birefnet_needed(settings: Any) -> bool:
    from i_am_the_director_now.models import birefnet

    return birefnet.pinned(settings) is not None and birefnet.find_model(settings).path is None


def _head_needed(settings: Any) -> bool:
    from i_am_the_director_now.models import duration_head

    return duration_head.pinned(settings) is not None and duration_head.find_head(settings).path is None


def _detector_needed(settings: Any) -> bool:
    from i_am_the_director_now.models import face_detector

    try:
        face_detector.verified_model(Path(settings.face_detector_dir))
    except face_detector.DetectorUnavailable:
        return True
    return False


def _environment_needed(settings: Any) -> bool:
    from i_am_the_director_now.training.environment import build_needed

    return build_needed(settings)


def _training_environment() -> EnvironmentBuild:
    return EnvironmentBuild(TRAINING_ENVIRONMENT, TRAINING_ENVIRONMENT_BYTES,
                            lambda settings: Path(settings.training_venv_dir))  # fmt: skip


def _picture_base_needed(settings: Any) -> bool:
    from i_am_the_director_now.training.picture_assets import base_needed

    return base_needed(settings)


def _picture_trainer_needed(settings: Any) -> bool:
    from i_am_the_director_now.training.picture_assets import script_needed

    return script_needed(settings)


PICTURE_TRAINER = "picture-trainer"  # the picture LoRA's trainer script (W87), a pinned file from GitHub


def _picture_trainer_url() -> UrlFile:
    """The pinned trainer script (``components.lock.toml`` ``[picture_trainer]``) into
    ``.local\\tools\\picture-trainer\\<commit>\\`` (``training/picture_assets.py``)."""
    from i_am_the_director_now.settings import find_repo_root
    from i_am_the_director_now.training import picture_recipe

    pin = picture_recipe.script_pin(find_repo_root() / "components.lock.toml")
    return UrlFile(PICTURE_TRAINER, pin.url, pin.file_name, pin.bytes, pin.sha256,
                   lambda settings: Path(settings.tools_dir) / PICTURE_TRAINER / pin.commit)  # fmt: skip


def _face_detector_url() -> UrlFile:
    from i_am_the_director_now.models import face_detector

    model = face_detector.YUNET
    return UrlFile(face_detector.BUNDLE, model.url, model.name, model.size, model.sha256,
                   lambda settings: Path(settings.face_detector_dir))  # fmt: skip


def app_requirements() -> tuple[Requirement, ...]:
    """Every model an operation of the app can ask to download (see the module)."""
    from i_am_the_director_now.training import backgrounds

    both = (VIDEO_PART, PICTURE_PART)
    return (
        Requirement(LTX_DEV_TRANSFORMER, "LTX-2.5 dev transformer", _dev_transformer_needed, operations=(TRAINING,)),
        Requirement(BIREFNET, "BiRefNet background removal", _birefnet_needed,
                    lambda mode: mode in backgrounds.USES_MODEL, operations=(TRAINING, GENERATE), parts=both),
        Requirement(DURATION_HEAD, "LTX-2.5 length model", _head_needed, operations=(LENGTH,)),
        # W87: the picture LoRA trains with the image model's text encoder, VAE, tokenizer and scheduler, and its
        # with/without pair is made by it.
        Requirement(FLUX2_KLEIN, "FLUX.2 [klein] 4B image model", lambda s: bundle_missing(s, FLUX2_KLEIN),
                    operations=(HOLD, GENERATE, FIT, TRAINING), parts=(PICTURE_PART,)),
        # W87: what the picture LoRA trains on (Apache-2.0, not gated), and its pinned trainer script (Apache-2.0).
        Requirement(FLUX2_KLEIN_BASE_TRANSFORMER, "FLUX.2 [klein] base 4B transformer (for training)",
                    _picture_base_needed, operations=(TRAINING,), parts=(PICTURE_PART,)),
        Requirement(None, "Picture LoRA trainer (diffusers script)", _picture_trainer_needed, operations=(TRAINING,),
                    url=_picture_trainer_url(), parts=(PICTURE_PART,)),
        Requirement(FLUX2_KLEIN_OUTPAINT, "FLUX.2 [klein] outpaint LoRA", lambda s: bundle_missing(s, FLUX2_KLEIN_OUTPAINT),
                    operations=(FIT,)),
        # A training reads its text encoder and VAE: asked for there too, also a new version an update pinned.
        Requirement(LTX, "LTX-2.5 video model", lambda s: bundle_needed(s, LTX), operations=(VIDEO, TRAINING)),
        # S14: optional, only when the user asks for it in Settings > Models (never by an operation on its own).
        Requirement(LTX_NVFP4_TRANSFORMER, "LTX-2.5 NVFP4 transformer (4-bit, optional)",
                    lambda s: bundle_missing(s, LTX_NVFP4_TRANSFORMER), operations=(VIDEO_OPTION,)),
        Requirement(None, "Face detector (YuNet)", _detector_needed, operations=(DETECTION,), url=_face_detector_url()),
        # W17: the director (ungated; fetched at setup when it can be). A training describes what it trains with it,
        # except with the photos' backgrounds kept (then the captions describe the crops as they are).
        Requirement(DIRECTOR_SPEC, "Gemma 4 E2B director model", lambda s: bundle_needed(s, DIRECTOR_SPEC),
                    lambda mode: mode != backgrounds.KEEP, operations=(DIRECTOR, TRAINING)),
        # W17: the training environment, built only after the training's question (never silently).
        Requirement(None, "Training environment (Python packages and the LTX-2 trainer)", _environment_needed,
                    operations=(TRAINING,), build=_training_environment(), parts=both),
    )  # fmt: skip


# -- the words ------------------------------------------------------------------------------------


def size_text(n: int | None) -> str:
    """``1.8 TB`` / ``42.0 GB`` / ``444 MB`` (decimal units)."""
    if n is None:
        return "size unknown"
    if n >= 1e12:
        return f"{n / 1e12:.1f} TB"
    return f"{n / 1e9:.1f} GB" if n >= 1e9 else f"{max(1, round(n / 1e6))} MB"


def _existing(path: Path) -> Path:
    while not path.exists() and path.parent != path:
        path = path.parent
    return path


def _drive(path: Path) -> str:
    drive = os.path.splitdrive(str(path))[0]
    return drive or str(path.anchor) or "/"


def operation(op: str) -> Operation:
    try:
        return OPERATIONS[op]
    except KeyError:
        raise ValueError(f"no operation {op!r}") from None


def offer_text(models: Sequence[dict[str, Any]], op: str = TRAINING) -> str:
    o = operation(op)
    listed = ", ".join(f"{m['label']} ({'about ' if m.get('estimated') else ''}{size_text(m['bytes'])})" for m in models)
    verb = "need" if o.plural else "needs"
    if op == VIDEO_OPTION:  # S14: asked for in Settings > Models, needed by nothing
        return f"Download {listed}? It is optional. {o.then[0 if len(models) == 1 else 1]}"
    changed = sum(bool(m.get("changed")) for m in models)  # downloaded before, but this version pins another one
    if changed and len(models) == 1:
        return (f"{o.subject} {verb} a new version of a model (this version of the app pins it): {listed}. Download "
                f"it now? {o.then[0]}")  # fmt: skip
    if changed:
        what = (f"new versions of {len(models)} models" if changed == len(models)
                else f"{len(models)} models that aren't downloaded yet or have a new version")  # fmt: skip
        return f"{o.subject} {verb} {what} (this version of the app pins them): {listed}. Download them now? {o.then[1]}"
    if len(models) == 1:
        return f"{o.subject} {verb} a model that isn't downloaded yet: {listed}. Download it now? {o.then[0]}"
    return (f"{o.subject} {verb} {len(models)} models that aren't downloaded yet: {listed}. Download them now? "
            f"{o.then[1]}")  # fmt: skip


def space_text(drives: Sequence[dict[str, Any]], op: str = TRAINING) -> str:
    short = [d for d in drives if not d["enough"]]
    parts = [f"{d['needed_text']} free on {d['drive']} (the models plus a {size_text(downloader.DISK_MARGIN_BYTES)} "
             f"margin), and {size_text(d['free_bytes'])} is free" for d in short]  # fmt: skip
    return (f"Not enough free space for the download: it needs {'; '.join(parts)}. Free some space "
            f"(Settings → Storage shows what can go), {operation(op).again}.")  # fmt: skip


FAILURES = {
    "access": "Hugging Face refused access to {label}: the account this PC is signed in with has not accepted its "
              "license (or no account is signed in). Open its license page, accept it, then download again.",
    "network": "Downloading {label} stopped: the connection to {host} failed.",
    "mismatch": "The downloaded {label} did not match its pinned checksum, so it was deleted.",
    "space": "The disk filled up while downloading {label}; the partial file was deleted. Free some space "
             "(Settings → Storage), then download again.",
    "failed": "Downloading {label} failed.",
    "build": "Building {label} failed: one of its install steps did not work (the log says which).",
    "check_stopped": "Checking {label} took too long, so it was stopped. Close other programs, then try again; if it "
                     "happens again, restart the computer.",
    "check_stuck": "Checking {label} took too long and could not be ended. Restart the app, then try again.",
}  # fmt: skip


def environment_paths(settings: Any) -> dict[str, str]:
    """What the download child needs to build the training environment as the app would (``training/environment.py``):
    the folders and files of this clone."""
    return {"training_venv_dir": str(settings.training_venv_dir), "venv_dir": str(settings.venv_dir),
            "tools_dir": str(settings.tools_dir), "cache_dir": str(settings.cache_dir),
            "components_lock_file": str(settings.components_lock_file)}  # fmt: skip
NOTHING_INSTALLED = OPERATIONS[TRAINING].nothing


def failure_text(kind: str, label: str, repo: str, op: str = TRAINING, host: str = "Hugging Face") -> str:
    return FAILURES.get(kind, FAILURES["failed"]).format(label=label, repo=repo, host=host) + operation(op).nothing


class DownloadBusy(UserError, RuntimeError):
    """A download runs already (one at a time); the message is user-facing."""


class DownloadRefused(UserError, ValueError):
    """There is nothing to download, or no room for it; the message is user-facing."""


class NothingToRetry(UserError, LookupError):
    """Retry without a failed download; the message is user-facing."""


class ModelsNeeded(UserError):
    """An operation needs models that are not downloaded: ``offer`` is the question to ask; nothing was done."""

    def __init__(self, offer: dict[str, Any]) -> None:
        super().__init__(offer["text"] if offer["enough_space"] else f"{offer['text']} {offer['space_text']}")
        self.offer = offer


class AccessNeeded(ModelsNeeded):
    """W16c: the user said yes, but Hugging Face would refuse a gated model (this PC is not signed in, a license is not
    accepted, or the check could not be made): ``offer`` is the same question with ``access`` (what to do; Check again
    asks once more). Nothing was staged or downloaded."""

    def __init__(self, offer: dict[str, Any]) -> None:
        super().__init__(offer)
        UserError.__init__(self, offer["access"]["text"])


def access_text(result: dict[str, Any]) -> str:
    """What the question says when the access check did not pass (plain words; the license pages are buttons)."""
    state = result.get("state")
    if state == "not_signed_in":
        return ("This PC is not signed in to Hugging Face, or its sign-in is no longer valid. Sign in below with an "
                "access token of your Hugging Face account, then Check again.")  # fmt: skip
    if state == "license":
        repos = ", ".join(r["repo"] for r in result.get("repos") or () if r.get("accepted") is False)
        who = f" with the account {result['name']}" if result.get("name") else ""
        return (f"The license for {repos} is not accepted yet{who}. Open its license page, accept it, then Check "
                "again.")  # fmt: skip
    return "Hugging Face could not be reached to check the access. Check again when the connection works."


def licenses(reqs: Iterable[Requirement]) -> list[dict[str, str]]:
    """The license page of each gated repository among ``reqs`` (once each)."""
    repos = dict.fromkeys(r.spec.repo_id for r in reqs if r.spec is not None and r.spec.gated)
    return [{"repo": repo, "url": f"https://huggingface.co/{repo}"} for repo in repos]


@dataclass
class _Request:
    """What a download was asked for: retried as it was (the same models, then the same operation)."""

    op: str
    names: tuple[str, ...] | None
    mode: str | None
    key: str | None
    who: str | None
    on_ready: Callable[[], None]


@dataclass
class _Live:
    request: _Request
    models: list[dict[str, Any]]
    state: str = "downloading"  # downloading | verifying
    index: int = 0  # the model being downloaded
    file_done: int = 0
    completed: int = 0  # bytes of the files already verified
    started: float = field(default_factory=time.time)
    failure: dict[str, Any] | None = None
    child: Any = None
    cancel: threading.Event = field(default_factory=threading.Event)


class ModelDownloads:
    """The app's model downloads (one at a time; see the module)."""

    def __init__(self, settings: Any, requirements: Sequence[Requirement] | None = None, *,
                 spawn: Callable[..., Any] = ManagedChild,
                 child_args: Callable[[Path, Path], list[str]] | None = None,
                 env: dict[str, str] | None = None,
                 disk_free: Callable[[Path], int] = lambda p: shutil.disk_usage(p).free,
                 poll_s: float = 0.2,
                 access: Callable[[list[str]], dict[str, Any]] | None = None) -> None:  # fmt: skip
        self.settings = settings
        # W16c: the Hugging Face access check before a gated download stages anything (models.hub_account
        # HubAccount.check_access; None: no check, as in rigs without gated models).
        self._access = access
        self.requirements = tuple(app_requirements() if requirements is None else requirements)
        self._spawn = spawn
        self._child_args = child_args or (lambda request, events: [sys.executable, "-I", "-m", CHILD_MODULE,
                                                                   str(request), str(events)])  # fmt: skip
        self._env = env
        self._disk_free = disk_free
        self.poll_s = poll_s
        self._lock = threading.RLock()
        self._settled = threading.Condition(self._lock)
        self._ending = 0  # downloads whose operation runs now (after their models verified)
        self._live: _Live | None = None
        # The verified download whose operation is starting: the view still says it runs until the operation has
        # started (or failed), so a page that follows what runs never looks in between and stops following.
        self._handing: _Live | None = None
        self._thread: threading.Thread | None = None
        self._last: dict[str, Any] | None = None  # the last download's failure (or cancellation), for the page
        self._retry: _Request | None = None  # what Retry downloads again
        self._declined: set[str] = set()  # operations the user said No to for this launch (only where it lasts)
        self._closed = False
        self.recovered = self._recover()

    # -- what is needed ----------------------------------------------------------------------------

    def requirement(self, name: str) -> Requirement:
        found = next((r for r in self.requirements if r.name == name), None)
        if found is None:
            raise KeyError(name)
        return found

    def _recover(self) -> list[str]:
        """A download the app stopping interrupted left its staging folder: delete it (never installed)."""
        cleared = []
        for req in self.requirements:
            if downloader.staging_dir(req.folder(self.settings)).exists():
                downloader.clear_staging(req.folder(self.settings))
                cleared.append(req.name)
        return cleared

    def missing(self, op: str, *, names: Iterable[str] | None = None, mode: str | None = None) -> list[Requirement]:
        """The models operation ``op`` needs and does not have (verified): those named (``names``, default: every
        model the operation can need), for a training's background setting ``mode``."""
        wanted = None if names is None else set(names)
        return [r for r in self.requirements
                if (r.name in wanted if wanted is not None else op in r.operations)
                and (mode is None or r.for_mode(mode)) and r.needed(self.settings)]  # fmt: skip

    def _bytes(self, req: Requirement) -> int | None:
        """The bytes a download of ``req`` fetches: its files that are not at their place with their size (all of
        them when each is there but one does not verify)."""
        if req.url is not None:
            return req.url.bytes
        if req.build is not None:
            return req.build.bytes
        locked = _locked(self.settings, req.spec)  # type: ignore[arg-type]
        if locked is None:
            return None
        root = Path(self.settings.models_downloaded_dir)
        absent = 0
        for item in locked.files:
            try:
                if local_file(root, req.spec, item.path).stat().st_size == item.bytes:  # type: ignore[arg-type]
                    continue
            except OSError:
                pass
            absent += item.bytes
        return absent or sum(f.bytes for f in locked.files)

    def offer(self, op: str, *, names: Iterable[str] | None = None, mode: str | None = None) -> dict[str, Any] | None:
        """The question operation ``op`` asks when models are missing (None: nothing to download)."""
        o = operation(op)
        missing = self.missing(op, names=names, mode=mode)
        if not missing:
            return None
        models, drives = [], {}
        for req in missing:
            where = _existing(req.folder(self.settings))
            drive = _drive(where)
            if drive not in drives:
                drives[drive] = {"drive": drive, "free_bytes": self._disk_free(where), "bytes": 0}
            size = self._bytes(req)
            drives[drive]["bytes"] += size or 0
            estimated = req.build is not None  # a build's download is an estimate
            changed = req.spec is not None and bundle_changed(self.settings, req.spec)
            models.append({"name": req.name, "label": req.label, "bytes": size, "estimated": estimated, "changed": changed,
                           "size_text": ("about " if estimated else "") + size_text(size), "gated": req.gated, "drive": drive, "free_bytes": drives[drive]["free_bytes"],
                           "repo": req.repo if req.gated else None,
                           "license_url": f"https://huggingface.co/{req.repo}" if req.gated else None})  # fmt: skip
        for d in drives.values():
            d["needed_bytes"] = d["bytes"] + downloader.DISK_MARGIN_BYTES
            d["needed_text"] = size_text(d["needed_bytes"])
            d["enough"] = d["free_bytes"] >= d["needed_bytes"]
        enough = all(d["enough"] for d in drives.values())
        total = sum(m["bytes"] or 0 for m in models)
        return {"operation": op, "subject": o.subject, "models": models, "bytes": total, "size_text": size_text(total),
                "drives": list(drives.values()), "enough_space": enough, "text": offer_text(models, op), "no_text": o.no,
                "space_text": None if enough else space_text(list(drives.values()), op), "licenses": licenses(missing)}  # fmt: skip

    # -- an answer that lasts for this launch ------------------------------------------------------

    def decline(self, op: str) -> None:
        """The user said No to ``op`` (face detection): not asked again in this launch."""
        operation(op)
        with self._lock:
            self._declined.add(op)

    def declined(self, op: str) -> bool:
        with self._lock:
            return op in self._declined

    # -- the download -----------------------------------------------------------------------------

    @property
    def running(self) -> bool:
        with self._lock:
            return self._live is not None

    def wait_idle(self, timeout: float) -> bool:
        """Wait until no download runs and the operation the last one was for has run (or failed); False on timeout."""
        with self._settled:
            return self._settled.wait_for(lambda: self._live is None and not self._ending, timeout)

    def running_for(self, op: str) -> bool:
        with self._lock:
            return self._live is not None and self._live.request.op == op

    def busy_text(self) -> str:
        """Why another download cannot start, naming the one that runs: as :meth:`view` does, a verified download
        whose operation is starting still runs (#152)."""
        with self._lock:
            live = self._live or self._handing
        if live is not None and live.request.op == TRAINING:
            who = f"{live.request.who}'s training" if live.request.who else "a training"
            return f"The models for {who} are downloading; one download runs at a time."
        what = "" if live is None else f" for {operation(live.request.op).subject.lower()}"
        return f"A model download{what} is running; one download runs at a time."

    def start(self, op: str, on_ready: Callable[[], None], *, names: Iterable[str] | None = None,
              mode: str | None = None, key: str | None = None, who: str | None = None) -> dict[str, Any]:  # fmt: skip
        """Download what operation ``op`` needs (``names`` / ``mode`` as in :meth:`missing`), then call ``on_ready()``
        (raises :class:`DownloadBusy`, or :class:`DownloadRefused` when nothing is missing or the space does not cover it).
        ``key``: who asked (an actor id), ``who``: a name the page shows (never logged)."""
        request = _Request(op, None if names is None else tuple(names), mode, key, who, on_ready)
        return self._start(request)

    def _start(self, request: _Request) -> dict[str, Any]:
        with self._lock:
            if self._closed:
                raise DownloadBusy("the app is stopping")
            if self._live is not None:
                raise DownloadBusy(self.busy_text())
            offer = self.offer(request.op, names=request.names, mode=request.mode)
            if offer is None:
                raise DownloadRefused("nothing to download")
            if not offer["enough_space"]:
                raise DownloadRefused(offer["space_text"])
            missing = {r.name: r for r in self.missing(request.op, names=request.names, mode=request.mode)}
            self._check_access(offer, list(missing.values()))  # before anything is staged (W16c)
            folder = Path(self.settings.cache_dir) / FOLDER
            folder.mkdir(parents=True, exist_ok=True)
            request_file, events = folder / "request.json", folder / "events.jsonl"
            from i_am_the_director_now.models.fetch_child import spec_to_json

            chosen = [missing[m["name"]] for m in offer["models"]]
            request_file.write_text(json.dumps({
                "bundles": [spec_to_json(r.spec) for r in chosen if r.spec is not None],
                "urls": [{"name": r.url.name, "url": r.url.url, "path": r.url.path, "bytes": r.url.bytes,
                          "sha256": r.url.sha256, "folder": str(r.folder(self.settings))}
                         for r in chosen if r.url is not None],
                "builds": [{"name": r.build.name, "bytes": r.build.bytes, **environment_paths(self.settings)}
                           for r in chosen if r.build is not None],
                "lock": str(self.settings.models_lock_file),
                "downloaded_root": str(self.settings.models_downloaded_dir),
                "manifest": str(self.settings.bundle_manifest_file),
                "hub_cache": str(Path(self.settings.cache_dir) / "huggingface"),
                "repo_root": str(self.settings.repo_root),
            }, indent=1) + "\n", encoding="utf-8")  # fmt: skip
            events.write_bytes(b"")
            # The child fetches the Hub bundles first, then the URL files, then builds: the models in that order.
            ordered = ([r for r in chosen if r.spec is not None] + [r for r in chosen if r.url is not None]
                       + [r for r in chosen if r.build is not None])  # fmt: skip
            by_name = {m["name"]: m for m in offer["models"]}
            live = _Live(request, [dict(by_name[r.name], repo=r.repo) for r in ordered])
            env = self._env if self._env is not None else child_environment(
                drop_names=("PYTHONPATH", "PYTHONHOME"), extra={"CUDA_VISIBLE_DEVICES": "-1"})  # fmt: skip
            Path(self.settings.logs_dir).mkdir(parents=True, exist_ok=True)
            live.child = self._spawn(self._child_args(request_file, events), env=env, cwd=folder,
                                     log_file=Path(self.settings.logs_dir) / LOG_NAME)  # fmt: skip
            self._live = live
            self._last = None
            self._retry = None
            self._thread = threading.Thread(target=self._run, args=(live, events), name="model-download", daemon=True)
            self._thread.start()
            _log.info("model download (%s) started: %s", request.op, ", ".join(m["name"] for m in live.models))
            return self.view()  # type: ignore[return-value]

    def _check_access(self, offer: dict[str, Any], reqs: list[Requirement]) -> None:
        """W16c: the gated repositories this download needs must be readable with the stored sign-in (raises
        :class:`AccessNeeded`: not signed in, a license not accepted, or no answer)."""
        repos = [item["repo"] for item in licenses(reqs)]
        if self._access is None or not repos:
            return
        result = self._access(repos)
        if result.get("state") != "ok":
            raise AccessNeeded({**offer, "access": {**result, "text": access_text(result)}})

    def retry(self) -> dict[str, Any]:
        """Download again what the last failed download was for, then run its operation (raises
        :class:`DownloadBusy`, :class:`NothingToRetry`, :class:`DownloadRefused` as :meth:`start`)."""
        with self._lock:
            request = self._retry
            if request is None:
                raise NothingToRetry("no download failed")
        return self._start(request)

    def cancel(self) -> dict[str, Any] | None:
        """Stop the download (its process is killed, its staging folder deleted); nothing that waited for it runs.
        Without one, forget the last failure or cancellation. Returns the view, or None when there was nothing."""
        with self._lock:
            live = self._live
            if live is None:
                if self._last is None:
                    return None
                self._last = None
                self._retry = None
                return {"state": "dismissed", "running": False}
        live.cancel.set()
        self._kill(live)
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(30.0)
        return self.view()

    def close(self) -> None:
        """The app is stopping: kill a running download (nothing is installed half-way, nothing runs after it)."""
        with self._lock:
            self._closed = True
            live = self._live
        if live is not None:
            live.cancel.set()
            self._kill(live)
        thread = self._thread
        if thread is not None:
            thread.join(30.0)

    def _kill(self, live: _Live) -> None:
        child = live.child
        if child is not None:
            try:
                child.terminate_tree()
            except Exception:  # noqa: BLE001 - the run loop notices the exit either way
                pass

    def _run(self, live: _Live, events: Path) -> None:
        offset = 0
        code: int | None = None
        try:
            while True:
                try:
                    code = live.child.wait(self.poll_s)
                except subprocess.TimeoutExpired:
                    code = None
                offset = self._follow(live, events, offset)
                if code is not None or live.cancel.is_set():
                    break
            if not live.cancel.is_set():
                live.child.drain(5.0)
                offset = self._follow(live, events, offset)
        except Exception as exc:  # noqa: BLE001 - reported plainly below
            _log.warning("model download: following it failed: %s: %s", type(exc).__name__, str(exc)[:300])
            code = code if code is not None else -1
        self._kill(live)  # an ended child's job and pipes are closed too
        self._end(live, code)

    def _offer_again(self, request: _Request) -> dict[str, Any] | None:
        try:
            return self.offer(request.op, names=request.names, mode=request.mode)
        except Exception as exc:  # noqa: BLE001 - the page then asks through the operation
            _log.warning("model download: the question could not be prepared again: %s", str(exc)[:300])
            return None

    def _end(self, live: _Live, code: int | None) -> None:
        request = live.request
        for model in live.models:  # whatever did not reach its place is deleted (never reused)
            downloader.clear_staging(self.requirement(model["name"]).folder(self.settings))
        ready = False
        base = {"operation": request.op, "key": request.key}
        if request.op == TRAINING:
            base["actor_id"] = request.key
        retry = None
        if live.cancel.is_set():
            last = None if self._closed else {**base, "state": "cancelled",
                                              "message": "Download cancelled;" + operation(request.op).nothing[:-1]
                                              .replace(" Nothing", " nothing", 1) + "."}  # fmt: skip
            _log.info("model download (%s) cancelled", request.op)
        elif live.failure is not None or code != 0:
            failure = live.failure or {}
            model = next((m for m in live.models if m["name"] == failure.get("bundle")), live.models[live.index]
                         if live.index < len(live.models) else live.models[-1])  # fmt: skip
            kind = failure.get("kind") or "failed"
            host = self.requirement(model["name"]).host
            message = failure_text(kind, model["label"], model["repo"], request.op, host)
            if not failure:
                message = f"Downloading {model['label']} stopped before it was done." + operation(request.op).nothing
            _log.warning("model download (%s) failed (%s, %s): %s", request.op, model["name"], kind,
                         str(failure.get("detail") or describe_exit_code(code))[:300])  # fmt: skip
            last = {**base, "state": "failed", "kind": kind, "message": message,
                    "offer": self._offer_again(request),  # the same question again
                    "licenses": licenses(self.requirement(m["name"]) for m in live.models) if kind == "access" else []}  # fmt: skip
            retry = request
        else:
            last, ready = None, True
            _log.info("model download (%s) verified: %s", request.op, ", ".join(m["name"] for m in live.models))
        with self._lock:
            self._last = last
            self._retry = retry
            self._live = None  # before the operation runs: it may start a download or a training itself
            run = ready and not self._closed
            self._ending += 1 if run else 0
            self._handing = live if run else None
            self._settled.notify_all()
        if not run:
            return
        try:
            request.on_ready()
        except Exception as exc:  # noqa: BLE001 - said on the page
            page_errors.log_failure(_log, f"model download ({request.op}): the operation did not run", exc)
            said = page_errors.words(exc)
            with self._lock:
                self._last = {**base, "state": "failed", "kind": "start",
                              "message": f"The models are downloaded, but {operation(request.op).not_started}"
                                         f"{f': {said}' if said else f'. {page_errors.TRY_AGAIN}'}"}  # fmt: skip
        finally:
            with self._lock:
                self._ending -= 1
                self._handing = None
                self._settled.notify_all()

    def _follow(self, live: _Live, events: Path, offset: int) -> int:
        try:
            with open(events, "rb") as fh:
                fh.seek(offset)
                data = fh.read()
        except OSError:
            return offset
        end = data.rfind(b"\n")
        if end < 0:
            return offset
        for raw in data[: end + 1].splitlines():
            try:
                event = json.loads(raw)
            except ValueError:
                continue
            self._on_event(live, event)
        return offset + end + 1

    def _on_event(self, live: _Live, event: dict[str, Any]) -> None:
        kind = event.get("event")
        index = next((i for i, m in enumerate(live.models) if m["name"] == event.get("bundle")), None)
        with self._lock:
            if kind == "downloading" and index is not None:
                live.index, live.state, live.file_done = index, "downloading", 0
            elif kind == "progress" and index == live.index:
                live.file_done = max(live.file_done, int(event.get("done") or 0))
            elif kind == "verifying" and index is not None:
                live.state, live.file_done = "verifying", int(event.get("bytes") or 0)
            elif kind == "verified" and index is not None:
                live.completed += int(event.get("bytes") or 0)
                live.file_done = 0
            elif kind == "failed" and live.failure is None:
                live.failure = {"bundle": event.get("bundle"), "kind": event.get("kind"), "detail": event.get("detail")}

    # -- the view ---------------------------------------------------------------------------------

    def view(self) -> dict[str, Any] | None:
        """The running download (bytes, %, the model, the operation it is for; still running while that operation
        starts after it verified) or the last one's failure; None when there is neither."""
        with self._lock:
            live, last = self._live or self._handing, self._last
            if live is None:
                return None if last is None else {**last, "running": False,
                                                  "subject": operation(last["operation"]).subject}  # fmt: skip
            request = live.request
            total = sum(m["bytes"] or 0 for m in live.models)
            done = min(total, live.completed + live.file_done) if total else 0
            model = live.models[min(live.index, len(live.models) - 1)]
            view = {"running": True, "state": live.state, "operation": request.op,
                    "subject": operation(request.op).subject, "key": request.key, "model": model["label"],
                    "index": live.index + 1, "count": len(live.models), "done_bytes": done, "total_bytes": total,
                    "file_done": live.file_done, "file_bytes": model["bytes"],
                    "percent": None if not total else round(100 * done / total, 1),
                    "elapsed_s": round(time.time() - live.started, 1), "busy": self.busy_text(),
                    "models": [{k: m[k] for k in ("name", "label", "bytes", "size_text")} for m in live.models]}  # fmt: skip
            if request.op == TRAINING:
                view["actor_id"] = request.key
            return view
