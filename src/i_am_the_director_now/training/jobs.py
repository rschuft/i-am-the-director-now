"""The actor LoRA training job: "Train" on the Cast screen -> a trained, bound identity LoRA.

One job at a time, in its own thread; each heavy step is a separate windowless process (``childproc.ManagedChild``,
kill-on-close job object) running ``training/driver.py`` in the training environment. The states, persisted in
``training_jobs`` (migration 11) so a restart shows the last job:

``queued`` -> ``preparing`` (the dev transformer verified, the training environment there: since W17 it is built only
by the download after Train's question, never here; the actor's
cropped and captioned photos copied into the job folder, the trainer's config written) -> ``pausing`` (new renders
refused, early GPU work finished, klein released and the GPU worker stopped: the RTX 5090 and ~30 GB of host RAM it
holds are the trainer's now; the CPU director stays up, the trainer's host RAM is small, see the driver's block-wise
load; host RAM and VRAM measured before and after the stop and checked against what the trainer needs,
``training/handoff.py``) -> ``preprocessing`` (first, when the background setting replaces them, the
photos' backgrounds in their own GPU process, ``training/backgrounds.py``, kept with a recorded reason when that is
not possible; or, for ``mask``, the same process makes each crop's loss mask, which the ``train`` step
gets (for ``face``, "Face and hair only", the mask of the head: the photos without a face large enough are left out
before, and those whose head the step cannot find after it; with too few left, or without masks, the job fails);
then, when the backgrounds were replaced or masked, the CPU director describes what is trained
(:meth:`TrainingRunner._describe_trained`); then latents and caption embeddings) -> ``loading`` (the quantized
transformer, block by block) -> ``training`` (step / total, loss, ETA; the health hint of
``training/health.py`` from the run's loss history, which the progress line shows instead of the loss; a
result sample at step 0 and every ``recipe.VALIDATION_EVERY`` steps) -> ``exporting`` (the last checkpoint with its
metadata into ``training\\loras\\<actor id>-<n>``, atomically; then the LoRA detection must find an identity LoRA
with the actor's trigger; the loss curve and the samples into ``training\\results\\<lora id>``) ->
``restarting`` (the models re-selected with the new LoRA, the LoRA bound to the actor; before it, one of the photos
it trained on saved as the LoRA's reference image, ``cast/lora_references.py``) -> ``done``. No worker start, bundle
switch or klein load happens while the job runs: renders and the runtime's early GPU work are paused, and since W18 the
worker is not started again at the end either (the next video job starts it on the new selection).
``cancelled`` (the user, or the app stopping) and ``failed`` (with a plain message) end a job from any state;
a job that had the GPU then selects the models again (except when the app closes) and gives the GPU back, and rendering
goes on; the next video job starts the worker. A job found unfinished at startup was interrupted by the app stopping and
is marked failed. The view says that rendering is paused only while the job holds the GPU (``_Live.paused``).

**Two parts (W87, #26).** One press of Train runs the video LoRA's part (above), then the picture LoRA's
(:meth:`TrainingRunner._picture_part`, ``training/picture_part.py``), under the one GPU hold, each part with its own
``training_jobs`` row and folder (told apart by the recipe's id). The video part ends completely (export, reference image,
bind, models re-selected) before the picture part starts; a video part that fails or is cancelled starts no picture
part. A picture part that fails, is cancelled or is cut off by the app's close leaves the video LoRA trained, bound and
selected, and the actor keeps the picture LoRA they had; its row ends with its own words. "Train the picture LoRA"
(``start(picture_only=True)``, for an actor who has a video LoRA; also the retry) runs the picture part alone. The picture
part: ``preparing`` (the base transformer's SHA-256 verified, the trainer's imports probed, the pictures cut) ->
``pausing`` (alone: the hand-off with the picture trainer's needs; after the video part: its needs checked again) ->
``preprocessing`` (the background step at the picture size) -> ``loading`` -> ``training`` -> ``exporting`` (the LoRA
into ``overrides\\image\\flux2-klein-4b\\trained\\<id>\\``, checked as the image jobs read it, bound; then the
with/without pair made by the app's image model) -> ``done``. Both parts check free commit too (#72).

Files: ``<state>\\training\\jobs\\<job id>\\`` holds the crops (``stills``), ``dataset.json``, ``config.json`` and the
progress events (and ``prepared.json`` with, when backgrounds were replaced, ``prepared\\`` - the images
as they were trained - and the step's request); the precomputed latents and the checkpoints are removed when the job
ends, the whole folder when its actor is deleted. The trainer's console
output goes to ``<logs>\\training.log`` (no captions or user photo paths are logged by the app).
"""

from __future__ import annotations

import dataclasses
import json
import logging
import math
import re
import shutil
import subprocess
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Protocol

from i_am_the_director_now.childproc import (
    ManagedChild,
    ProcessStuckError,
    StepProcess,
    child_environment,
    crash_excerpt,
    describe_exit_code,
)
from i_am_the_director_now import page_errors
from i_am_the_director_now.cast.lora_references import PICTURE_KIND
from i_am_the_director_now.domain.coordinator import AppStopping
from i_am_the_director_now.domain.types import NotFound
from i_am_the_director_now.domain.user_error import UserError, words_or_raise
from i_am_the_director_now.media import cache_policy
from i_am_the_director_now.models.downloads import PICTURE_PART, VIDEO_PART
from i_am_the_director_now.models.downloads import TRAINING as TRAINING_OP
from i_am_the_director_now.models.downloads import AccessNeeded
from i_am_the_director_now.persistence.training import TERMINAL, TrainingRows
from i_am_the_director_now.safe_paths import inside
from i_am_the_director_now.training import backgrounds, dataset, export, health, picture_part, picture_recipe, recipe

_log = logging.getLogger("i_am_the_director_now.training")

STATES = ("queued", "preparing", "pausing", "preprocessing", "loading", "training", "exporting", "restarting", "done",
          "failed", "cancelled")  # fmt: skip
LABELS = {
    "queued": "Queued",
    "preparing": "Preparing the training set",
    "pausing": "Pausing rendering",
    "preprocessing": "Encoding the photos",
    "loading": "Loading the model",
    "training": "Training",
    "exporting": "Saving the LoRA",
    "restarting": "Updating the models",
    "done": "Done",
    "failed": "Failed",
    "cancelled": "Cancelled",
}
ACTIVE = tuple(s for s in STATES if s not in TERMINAL)
PAUSED_NOTE = "Rendering is paused while {name}'s LoRA trains (about {minutes} min); new segments start after it."
INTERRUPTED = "Interrupted: the app stopped while this LoRA trained. Press Train to start again."
LOG_NAME = "training.log"
TRAIN_AGAIN = "Press Train again; if it fails again, restart the app."  # user-facing
# A job's stats say that its message is words for the page (every job this build starts). A failed job of an earlier
# build has technical text there (a class, an exit code, a log's path): the page gets these words instead.
PAGE_MESSAGE = "page_message"
EARLIER_FAILURE = f"Training failed. {TRAIN_AGAIN}"
CHECK_FAILED = "the training setup did not pass its check, so nothing was trained; restart the app, then train again"
# User-facing: a step's process of before may still be there, so the next step starts none beside it (ADR 0031).
STEP_STUCK = "the training step before could not be ended, so this step did not start; restart the app"
PERSIST_EVERY_S = 5.0
LOSS_POINTS = 60  # loss curve samples kept in the job record
TRAINER = "ltx-trainer 1.6.2 (Lightricks/LTX-2 f0f2f86), flexible LoRA"
# W87: the picture LoRA's part. Its rows' own words (user-facing); the recipe id tells its rows from the video LoRA's.
PART_NAMES = {VIDEO_PART: "Video LoRA", PICTURE_PART: "Picture LoRA"}
PICTURE_LABELS = {**LABELS, "preparing": "Preparing the pictures", "preprocessing": "Preparing the pictures' backgrounds"}
PAIR_LABEL = "Making the with and without pictures"
PICTURE_AGAIN = "Press Train the picture LoRA to train it again; if it fails again, restart the app."
PICTURE_INTERRUPTED = "Interrupted: the app stopped while this picture LoRA trained. " + PICTURE_AGAIN
PICTURE_CANCELLED = "Cancelled. The video LoRA is kept."
PICTURE_DRIVER = "i_am_the_director_now.training.picture_driver"
VIDEO_DRIVER = "i_am_the_director_now.training.driver"
IMAGE_DRIVER = "i_am_the_director_now.imagegen.driver"
NO_VIDEO_LORA = "{name} has no video LoRA yet: press Train LoRAs, which trains the video LoRA, then the picture LoRA."
NO_PICTURE_PART = "picture LoRA training is not available in this runtime"


def while_label(label: str) -> str:
    """A step label inside "Training failed while ...": only its first letter lowercased, so a name in it keeps its
    spelling ("Saving the LoRA" -> "saving the LoRA")."""
    return label[:1].lower() + label[1:]


def part_of(recipe_record: Any) -> str:
    """Which part a job's row is (its recorded recipe's id)."""
    found = recipe_record.get("id") if isinstance(recipe_record, dict) else None
    return PICTURE_PART if found == picture_recipe.RECIPE_ID else VIDEO_PART


def interrupted_text(part: str) -> str:
    return PICTURE_INTERRUPTED if part == PICTURE_PART else INTERRUPTED


def exception_line(lines: list[str]) -> str | None:
    """The exception line of the last Python traceback in ``lines`` (library noise printed after it,
    such as OpenImageIO's nanobind leak report at exit, is not the reason), or None without a traceback."""
    start = None
    for index, line in enumerate(lines):
        if line.startswith("Traceback (most recent call last):"):
            start = index
    if start is None:
        return None
    for line in lines[start + 1:]:
        if line.strip() and not line.startswith((" ", "\t")):
            return line.strip()
    return None


class TrainingRejected(UserError, ValueError):
    """A training cannot start (nothing changed); the message is user-facing."""


class ModelsNeeded(TrainingRejected):
    """The training needs models that are not downloaded: ``offer`` is the question to ask
    (``training/downloads.py``); nothing was created, queued or downloaded."""

    def __init__(self, offer: dict[str, Any]) -> None:
        super().__init__(offer["text"] if offer["enough_space"] else f"{offer['text']} {offer['space_text']}")
        self.offer = offer


class TrainingFailed(UserError, RuntimeError):
    """A step of the job failed; the message is user-facing."""


class StepStopped(TrainingFailed):
    """A step's process ended without its result; the message is technical (its exit code and its last error)."""

    def __init__(self, detail: str) -> None:
        super().__init__(None, detail)


class _Cancelled(Exception):
    pass


class TrainingHost(Protocol):
    """What the job needs from the running app (the scene runtime implements it)."""

    def training_busy_reason(self) -> str | None: ...  # None: rendering can be paused now
    def pause_renders(self, reason: str) -> Any: ...  # take the GPU: the hold stop_renderer and resume_renders get
    def stop_renderer(self, hold: Any) -> dict[str, Any] | None: ...  # once the GPU is the hold's: what it released
    def reload_models(self) -> dict[str, Any]: ...  # re-select the models (no worker start): {loaded}
    def resume_renders(self, hold: Any) -> None: ...  # give the GPU back (only this hold's)


@dataclass
class _Live:
    job_id: str
    actor_id: str
    name: str  # the actor's name: shown to the user, never logged
    trigger: str
    state: str = "queued"
    paused: bool = False  # rendering is paused: the job has the GPU's hold
    step: int | None = None
    total: int | None = None
    loss: float | None = None
    message: str | None = None
    lora_id: str | None = None
    started: float = field(default_factory=time.time)
    step_times: deque[float] = field(default_factory=lambda: deque(maxlen=50))
    losses: list[tuple[int, float]] = field(default_factory=list)  # finite losses only (JSON-safe)
    tracker: health.HealthTracker | None = None  # the health hint, fed every step's loss
    memory: dict[str, float] = field(default_factory=dict)
    phases: dict[str, float] = field(default_factory=dict)  # state -> seconds spent
    phase_started: float = field(default_factory=time.time)
    handoff: dict[str, Any] = field(default_factory=dict)  # the GPU hand-off's numbers
    sampling: int | None = None  # the step whose result sample renders now
    samples: list[dict[str, Any]] = field(default_factory=list)  # {step, file, s}
    validation_setup_s: float | None = None
    # The photos' backgrounds step (inside "preprocessing"), its progress and what it made.
    preparing_backgrounds: bool = False
    matted: int = 0
    matte_total: int = 0
    masking: bool = False  # the step makes loss masks
    face: bool = False  # ... of the face and the hair
    describing: bool = False  # the director describes what is trained
    described: int = 0
    prepared: dict[str, Any] | None = None
    refused: str | None = None  # why the running step says in plain words that it does not start
    child: ManagedChild | None = None
    cancel: threading.Event = field(default_factory=threading.Event)
    persisted: float = 0.0
    part: str = VIDEO_PART  # W87: which LoRA this job trains
    then: str | None = None  # the part the same press trains next (None: the last)
    press: _Press | None = None
    step_label: str | None = None  # a step inside a state that has its own words (the picture pair)


@dataclass
class _Press:
    """One press of Train (its parts in order) or of Train the picture LoRA: the GPU hold its parts share, whether the
    models were selected again, the background setting at its start and what the video part trained on (W87)."""

    parts: tuple[str, ...]
    mode: str
    hold: Any = None
    reloaded: bool = False
    photos: list[dict[str, Any]] | None = None  # the photo rows the video part read (one snapshot for both)
    video_job: str | None = None  # the video part's job id, once it is done


@dataclass(frozen=True)
class PictureTools:
    """What the picture part reads beyond the runner's own collaborators (W87; tests replace each):

    * ``assets(settings)``: the verified files (``picture_assets.verified``: the base's SHA-256 checked each time);
    * ``check(settings, folder, actor_id, name, lora_id)``: the exported LoRA as an image job reads it
      (``imagegen/actor_loras.read``): its job entry (the eight keys of ``imagegen/recipe.job_loras``), or raises;
    * ``image_model(settings)``: the installed image model the pair is made with (``to_json``) and its sampling;
    * ``shape(path)``: the trained transformer's (blocks, width), from its folder's config;
    * ``probe(settings, script, check=, python=)``: the picture trainer's imports in the training environment
      (``environment.picture_probe``); None: not probed (rigs whose training environment is a stand-in)."""

    assets: Callable[[Any], Any]
    check: Callable[..., dict[str, Any]]
    image_model: Callable[[Any], tuple[dict[str, Any], dict[str, Any]]]
    shape: Callable[[Path], tuple[int, int]]
    probe: Callable[..., Any] | None = None

    @classmethod
    def default(cls) -> PictureTools:
        from i_am_the_director_now.training.environment import picture_probe

        return cls(default_picture_assets, default_picture_check, default_image_model, default_transformer_shape,
                   picture_probe)  # fmt: skip


def default_picture_assets(settings: Any) -> Any:
    from i_am_the_director_now.models.training_assets import TrainingAssetUnavailable
    from i_am_the_director_now.training import picture_assets

    try:
        return picture_assets.verified(settings)
    except TrainingAssetUnavailable as exc:
        raise TrainingFailed(words_or_raise(exc)) from None


def _installed_klein(settings: Any) -> Any:
    from i_am_the_director_now.imagegen import detect
    from i_am_the_director_now.models import layout

    found = detect.scan(Path(settings.models_downloaded_dir) / layout.IMAGE)
    model = next((m for m in found.models if m.id == layout.PICTURE_TRAINING_BASE), None)
    if model is None:
        raise TrainingFailed("the FLUX.2 [klein] 4B image model is not downloaded; train the picture LoRA again: the app "
                             "asks to download it")  # fmt: skip
    return model


def default_image_model(settings: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    from i_am_the_director_now.imagegen import recipe as image_recipe

    model = _installed_klein(settings)
    return model.to_json(), image_recipe.sampling(model.family)


def default_picture_check(settings: Any, folder: Path, actor_id: str, name: str, lora_id: str) -> dict[str, Any]:
    from i_am_the_director_now.imagegen import actor_loras
    from i_am_the_director_now.imagegen import recipe as image_recipe

    model = _installed_klein(settings)
    member = actor_loras.CastMember(actor_id, name, lora_id)
    found, why = actor_loras.read(Path(folder), member, model, actor_loras.shape_of(model))
    if found is None:
        raise TrainingFailed(f"the saved picture LoRA did not pass the app's checks ({why}); train it again")
    # The pair shows the LoRA at its own full strength (1.0, an actor's default), whatever the actor's strength is set
    # to; the detection leaves it unset (an image job sets the actor's, actor_loras.choose).
    found = dataclasses.replace(found, lora=dataclasses.replace(found.lora, strength=1.0))
    chosen = SimpleNamespace(extra=(), outpaint=None, cast=(found,), use="generate")
    return image_recipe.job_loras(chosen)[0]


def default_transformer_shape(path: Path) -> tuple[int, int]:
    from i_am_the_director_now.imagegen import detect

    return detect.transformer_dir_shape(Path(path))


PICTURE_SAVING_FAILED = "the picture LoRA could not be saved; check that the disk has free space, then train it again"
LTX_CHANGED = "the video model's files are from an earlier version; press Train again to download the new ones"


def pinned_ltx_files(settings: Any) -> dict[str, Any]:
    """The downloaded LTX bundle's files (verified at download; read-only), only at the version the app pins: a copy an
    update pinned anew is not downloaded for a training either (``models.downloads.bundle_changed``; Train asks for it
    with the training's download question)."""
    from i_am_the_director_now.models.downloads import bundle_changed
    from i_am_the_director_now.models.manifest import LTX
    from i_am_the_director_now.models.resolver import resolve_bundle

    if bundle_changed(settings, LTX):
        raise TrainingRejected(LTX_CHANGED)
    return resolve_bundle(settings, "ltx").files


def default_base_files(settings: Any) -> tuple[Path, Path]:
    """The downloaded LTX bundle's text encoder and video VAE (:func:`pinned_ltx_files`)."""
    files = pinned_ltx_files(settings)
    encoder = next(p for k, p in files.items() if k.startswith("text_encoders/"))
    vae = next(p for k, p in files.items() if k.startswith("vae/") and "video" in k)
    return Path(encoder), Path(vae)


def default_environment(settings: Any, log: Callable[[str], None], check: Any = None) -> Path:
    from i_am_the_director_now.training.environment import ensure_environment

    return ensure_environment(settings, log, check=check).python


def default_assets(settings: Any) -> Path:
    from i_am_the_director_now.models.training_assets import verified_transformer

    return verified_transformer(settings)


def default_backgrounds_model(settings: Any) -> Any:
    """The verified background-removal model: ``models.birefnet.ModelState``."""
    from i_am_the_director_now.models.birefnet import find_model

    return find_model(settings)


def default_detect(settings: Any, folder: Path) -> Any:
    """The LoRA detection of one exported folder, against the default transformer's keys (raises LoraRejected)."""
    from i_am_the_director_now.models.formats import read_safetensors_header
    from i_am_the_director_now.models.lora import _validate_folder, transformer_model_keys
    from i_am_the_director_now.models.layout import TRAINED, TRAINING_BASE
    from i_am_the_director_now.models.training_assets import sha256_file

    transformer = next(p for k, p in pinned_ltx_files(settings).items() if k.startswith("diffusion_models/"))
    return _validate_folder(Path(folder), lambda: transformer_model_keys(read_safetensors_header(transformer)),
                            sha256_file, f"overrides/video/{TRAINING_BASE}/{TRAINED}")  # fmt: skip


class TrainingRunner:
    def __init__(self, settings: Any, store: Any, cast: Any, host: TrainingHost, *,
                 spawn: Callable[..., Any] = ManagedChild,
                 environment: Callable[[Any, Callable[[str], None]], Path] | None = None,
                 assets: Callable[[Any], Path] = default_assets,
                 base_files: Callable[[Any], tuple[Path, Path]] = default_base_files,
                 detect: Callable[[Any, Path], Any] = default_detect,
                 measure: Callable[[], dict[str, Any]] | None = None,
                 backgrounds_model: Callable[[Any], Any] = default_backgrounds_model,
                 downloads: Any = None,
                 steps: int | None = None, checkpoint_every: int | None = None,
                 picture: PictureTools | None | str = "default", picture_steps: int | None = None,
                 poll_s: float = 0.5) -> None:  # fmt: skip
        """``picture``: the picture part's tools (W87; default :meth:`PictureTools.default`); None: no picture part
        (rigs that test the video LoRA's part alone: Train then trains the video LoRA only). ``picture_steps``: the
        picture recipe's steps (default ``picture_recipe.STEPS``; a short run for tests and the smoke)."""
        self.settings = settings
        self.picture = PictureTools.default() if picture == "default" else picture
        self.picture_steps = picture_steps or picture_recipe.STEPS
        self.store = store
        self.rows = TrainingRows(store)
        self._backgrounds_model = backgrounds_model
        self.cast = cast
        self.host = host
        self._spawn = spawn
        self._environment = environment
        self._assets = assets
        self._base_files = base_files
        self._detect = detect
        if measure is None:
            from i_am_the_director_now.training.handoff import measure
        self._measure = measure
        self.steps = steps or recipe.STEPS
        self.checkpoint_every = min(checkpoint_every or recipe.CHECKPOINT_EVERY, self.steps)
        self.poll_s = poll_s
        self._lock = threading.RLock()
        self._live: _Live | None = None
        self._thread: threading.Thread | None = None
        self._closed = False
        self._process = StepProcess("the training's")  # of an ended step, while its exit is not confirmed
        self.recovered = self._recover()
        if downloads is None:  # the models a training needs, downloaded after the user says yes
            from i_am_the_director_now.models.downloads import ModelDownloads

            downloads = ModelDownloads(settings)  # the app passes its shared service (models/downloads.py)
        self.downloads = downloads

    # -- lifecycle -------------------------------------------------------------------------------

    def _recover(self) -> list[str]:
        """Mark jobs a previous run left unfinished as interrupted and remove their heavy files."""
        ids = []
        for job in self.rows.unfinished():
            self.rows.update(job["job_id"], {"state": "failed", "message": interrupted_text(part_of(job["recipe"]))})
            self._cleanup(job["job_id"])
            ids.append(job["job_id"])
        return ids

    def close(self, timeout_s: float = 30.0) -> None:
        """The app is stopping: cancel a running job (its child is killed) and wait for its thread."""
        with self._lock:
            self._closed = True
            live = self._live
        self.downloads.close()  # a download is stopped (nothing installed half-way) and never trains later
        if live is not None:
            live.message = interrupted_text(live.part)
            self._cancel(live)
        thread = self._thread
        if thread is not None:
            thread.join(timeout_s)

    @property
    def running(self) -> bool:
        return self._live is not None  # no lock: the GPU owner reads it while the other runner holds its own

    def training_actor(self) -> str | None:
        """The actor whose LoRA trains now, or None."""
        with self._lock:
            return None if self._live is None else self._live.actor_id

    def actor_deleted(self, actor_id: str, lora_id: str | None = None,
                      image_lora_id: str | None = None) -> tuple[list[str], list[str]]:  # fmt: skip
        """An actor was deleted (``lora_id``: the video LoRA they had, ``image_lora_id``: their picture LoRA): their
        trained LoRAs, video and picture (W87, #27), are deleted now (``export.delete_loras``: one whose files are in use
        is hidden and deleted when they are let go); its jobs' folders (the copied crops and the prepared images, the
        picture part's cut pictures and pair) are removed now (none of its jobs runs). Returns ``(removed, pending)``
        LoRA folder names.

        Theirs (post-S13 W23): the current and retired LoRAs trained for them (their header or sidecar names them) and
        the trained LoRA they had (a restored actor's LoRA names the actor it was trained for), with that LoRA's own
        actor's retired versions when that actor is gone too. A LoRA another actor of the cast has now is never
        deleted (it is that actor's)."""
        training_dir = Path(self.settings.training_dir)
        loras_dir = Path(self.settings.trained_lora_dir)  # in the video model it was trained on
        pictures_dir = Path(self.settings.trained_picture_lora_dir)  # in the image model it was trained for
        try:
            actors = list(self.cast.rows.actors())
        except Exception:  # noqa: BLE001 - a cast that cannot be read: nothing another actor has is known, keep all
            return [], []
        chosen = export.actor_deletion_folders(loras_dir, actors, actor_id, lora_id,
                                               pictures=(pictures_dir, image_lora_id))  # W26: shared with Storage
        gone = _deleted_in(training_dir, chosen, loras_dir, pictures_dir) if chosen else ([], [])
        with self._lock:
            running = None if self._live is None else self._live.job_id
        for job in self.rows.jobs(actor_id, limit=10_000):
            if job["job_id"] != running and JOB_ID.match(job["job_id"]):
                shutil.rmtree(Path(self.settings.training_jobs_dir) / job["job_id"], ignore_errors=True)
        return gone

    def delete_orphan_lora(self, lora_id: str) -> tuple[list[str], list[str]]:
        """W23b: delete a trained LoRA no actor has (the Cast's "LoRAs without an actor"; raises KeyError for another
        id), with the retired versions of the actor it was trained for when that actor is gone too. Returns
        ``(removed, pending)`` folder names (``export.delete_loras``)."""
        entry = next((e for e in self.cast.orphan_loras() if e["lora_id"] == lora_id), None)
        if entry is None:
            raise NotFound("no such LoRA without an actor")
        picture = entry.get("kind") == PICTURE_KIND  # W87 (#27): a picture LoRA, in the image model's trained folder
        loras_dir = Path(self.settings.trained_picture_lora_dir if picture else self.settings.trained_lora_dir)
        folders = [loras_dir / entry["lora_id"]]
        owner = entry.get("actor_id")
        if owner and entry.get("owner") is None:  # its actor is gone: its older versions go with it
            folders += export.actor_loras(loras_dir / export.RETIRED, owner)
        return export.delete_loras(loras_dir, Path(self.settings.training_dir), folders)

    def finish_deletes(self) -> tuple[list[str], list[str]]:
        """Delete the trained LoRAs, video and picture, whose files were in use when their deletion was asked for, as
        far as they are let go now (the runtime's minute timer; every start does it too). Returns
        ``(removed, pending)``."""
        training_dir = Path(self.settings.training_dir)
        removed, pending = export.finish_deletes(Path(self.settings.trained_lora_dir), training_dir)
        more, waiting = export.finish_deletes(Path(self.settings.trained_picture_lora_dir), training_dir)
        return removed + more, pending + waiting

    # -- the photos' backgrounds ---------------------------------------------------------------

    def background_mode(self) -> str:
        """The background setting new trainings use (``training/backgrounds.py``)."""
        return backgrounds.normalized_mode(self.store.load_preferences().get(backgrounds.PREFERENCE_KEY))

    def set_background_mode(self, mode: str) -> dict[str, Any]:
        if mode not in backgrounds.MODES:
            raise TrainingRejected(f"the background setting is one of {', '.join(backgrounds.MODES)}")
        self.store.save_preferences({backgrounds.PREFERENCE_KEY: mode})
        return self.backgrounds_view()

    def backgrounds_view(self) -> dict[str, Any]:
        """The setting, its choices and whether the model is installed (its size only here; a job verifies the hash)."""
        from i_am_the_director_now.models import birefnet

        pin = birefnet.pinned(self.settings)
        try:
            size = birefnet.model_path(self.settings).stat().st_size
        except OSError:
            size = None
        available = pin is not None and size == pin[0]
        mode = self.background_mode()
        note = None if available else ("The background-removal model is not downloaded yet: Train asks to download it "
                                       "first.")  # fmt: skip
        return {"mode": mode, "default": backgrounds.DEFAULT_MODE, "available": available,
                "note": note, "modes": [{"id": m, "label": backgrounds.LABELS[m]} for m in backgrounds.MODES]}  # fmt: skip

    def _background_plan(self, mode: str | None = None) -> dict[str, Any]:
        """What this job does with the backgrounds: the setting (``mode``: as read at the job's start), and the model
        when it replaces or masks them."""
        mode = self.background_mode() if mode is None else mode
        plan: dict[str, Any] = {"mode": mode, "used": mode, "reason": None, "model": None, "model_id": None}
        if mode == backgrounds.KEEP:
            return plan
        state = self._backgrounds_model(self.settings)
        if state.path is None:
            plan.update(used=backgrounds.KEEP, reason=state.reason)
        else:
            plan.update(model=state, model_id=state.id)
        return plan

    def face_plan(self, actor_id: str, photos: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        """What Face and hair only would do with an actor's photos now (geometry only, ``backgrounds.head_plan``):
        the usable photos, how many train, the ones left out with their reasons, the Cast's line about them and, when
        too few are left, the refusal."""
        rows = [p for p in (self.cast.rows.photos(actor_id) if photos is None else photos) if dataset.usable(p)]
        plans = [backgrounds.head_plan(p) for p in rows]
        left = [{"photo_id": p["photo_id"], "reason": p["reason"], "text": backgrounds.LEFT_OUT_REASONS[p["reason"]]}
                for p in plans if p["reason"]]  # fmt: skip
        kept = len(rows) - len(left)
        can = kept >= recipe.MIN_PHOTOS
        return {"photos": len(rows), "kept": kept, "left_out": left, "note": backgrounds.left_out_note(len(left)),
                "can_train": can,
                "refusal": None if can else backgrounds.too_few_text(kept, recipe.MIN_PHOTOS)}  # fmt: skip

    def _face_plans(self) -> dict[str, dict[str, Any]] | None:
        """Every actor's :meth:`face_plan` while the setting is Face and hair only (None otherwise)."""
        if self.background_mode() != backgrounds.FACE:
            return None
        by_actor: dict[str, list[dict[str, Any]]] = {}
        for photo in self.cast.rows.photos():
            by_actor.setdefault(photo["actor_id"], []).append(photo)
        return {actor_id: self.face_plan(actor_id, photos) for actor_id, photos in by_actor.items()}

    def _prepare_backgrounds(self, live: _Live, python: Path, paths: recipe.Paths, stills: list[dataset.Still],
                             plan: dict[str, Any], summary: dict[str, Any]) -> dict[str, Any]:  # fmt: skip
        """Run the backgrounds step when the plan replaces them; write ``prepared.json`` (and, when it worked, the
        trainer's ``dataset.json`` over the prepared images with the caption rule); returns the set's summary.
        ``face``: the photos the step leaves out are dropped from the set and the masks; without masks, or with too
        few photos left, the job fails (after the record is written)."""
        job_dir = paths.job_dir
        record = {"schema": backgrounds.PREPARED_SCHEMA, "mode": plan["mode"], "used": plan["used"],
                  "reason": plan["reason"], "model": plan["model_id"], "s": None, "images": []}  # fmt: skip
        masks_file = job_dir / backgrounds.LOSS_MASKS_FILE
        face = plan["mode"] == backgrounds.FACE
        if face:  # the photos left out before the step (no face box, a face too small)
            record["left_out"] = list(plan.get("left_out") or ())
        heads = plan.get("heads") or {}
        request: dict[str, Any] | None = None
        if plan["used"] != backgrounds.KEEP:
            items = [{"photo_id": s.photo_id, "src": job_dir / dataset.STILLS_DIR / f"{s.photo_id}.png",
                      "media": f"{dataset.STILLS_DIR}/{s.photo_id}.png",
                      **({"head": heads[s.photo_id]} if face else {})} for s in stills]  # fmt: skip
            request = backgrounds.request_for(job_dir, items, plan["used"], plan["model"].path, plan["model"].sha256)
            request_file = job_dir / backgrounds.REQUEST_FILE
            request_file.write_text(json.dumps(request, indent=1) + "\n", encoding="utf-8")
            started = time.time()
            live.preparing_backgrounds, live.matted, live.matte_total = True, 0, len(items)
            live.masking = plan["used"] in backgrounds.MASKING
            live.face = plan["used"] == backgrounds.FACE
            self._persist(live, force=True)
            try:
                self._phase(live, python, "backgrounds", paths, config=request_file)
                if plan["used"] in backgrounds.MASKING:  # the loss masks and their overlays
                    record["images"], record["loss_masks"] = self._check_masks(request, stills, masks_file,
                                                                               plan["used"])  # fmt: skip
                else:
                    record["images"] = self._check_prepared(request, stills)
            except (_Cancelled, AppStopping):
                raise
            except Exception as exc:  # noqa: BLE001 - the backgrounds are optional: kept, with the reason
                if live.cancel.is_set():
                    raise _Cancelled() from None
                page_errors.log_failure(_log, f"training job {live.job_id}: the background step failed", exc)
                said = page_errors.words(exc)
                record.update(used=backgrounds.KEEP, images=[],
                              reason=f"the background step failed{f': {said}' if said else ''}"[:600])  # fmt: skip
                record.pop("loss_masks", None)
                masks_file.unlink(missing_ok=True)  # never handed to the trainer: it trains unmasked
            finally:
                live.preparing_backgrounds = False
                record["s"] = round(time.time() - started, 1)
        refusal = None
        if face:  # never trained unmasked; the photos the step left out are dropped
            stills, request, refusal = self._face_kept(record, stills, request, masks_file)
        captions = None if refusal else self._describe_trained(
            live, stills, record, request if plan["used"] != backgrounds.KEEP else None)  # fmt: skip
        if captions is not None:
            record["captions"] = captions["record"]
        if backgrounds.replaces(record["used"]):
            texts = captions["texts"] if captions is not None else [
                backgrounds.training_caption(s.caption, record["used"], i) for i, s in enumerate(stills)]  # fmt: skip
            rows = [(f"{backgrounds.PREPARED_DIR}/{s.photo_id}.png", text)
                    for s, text in zip(stills, texts, strict=True)]  # fmt: skip
            paths.dataset_file.write_text(json.dumps(recipe.dataset_rows(rows), indent=1, ensure_ascii=False) + "\n",
                                          encoding="utf-8")  # fmt: skip
            summary = {**summary, "set_sha256": dataset.set_digest(
                [(img["sha256"], caption) for img, (_path, caption) in zip(record["images"], rows, strict=True)])}  # fmt: skip
        elif record["used"] in backgrounds.MASKING and captions is not None:  # the crops, new captions
            rows = [(f"{dataset.STILLS_DIR}/{s.photo_id}.png", text) for s, text in zip(stills, captions["texts"],
                                                                                         strict=True)]  # fmt: skip
            paths.dataset_file.write_text(json.dumps(recipe.dataset_rows(rows), indent=1, ensure_ascii=False) + "\n",
                                          encoding="utf-8")  # fmt: skip
            summary = {**summary, "set_sha256": dataset.set_digest(
                [(s.sha256, text) for s, text in zip(stills, captions["texts"], strict=True)])}  # fmt: skip
            if face:  # the set the trainer gets: the photos left after the step
                landscape = sum(1 for s in stills if s.width > s.height)
                summary.update(photos=len(stills), landscape=landscape, portrait=len(stills) - landscape)
        (job_dir / backgrounds.PREPARED_FILE).write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
        summary = {**summary, "backgrounds": {k: record[k] for k in ("mode", "used", "reason", "model", "s")}}
        if "captions" in record:  # what the captions describe, and why
            summary["backgrounds"]["captions"] = {k: v for k, v in record["captions"].items() if k != "images"}
        if record.get("loss_masks"):
            summary["backgrounds"]["loss_masks"] = record["loss_masks"]
        if face:  # each photo left out, and why
            summary["backgrounds"]["left_out"] = record["left_out"]
        live.prepared = self.prepared_view(live.job_id)
        self.rows.update(live.job_id, {"dataset_json": summary})
        if refusal:
            raise TrainingFailed(refusal)
        return summary

    def _face_kept(self, record: dict[str, Any], stills: list[dataset.Still], request: dict[str, Any] | None,
                   masks_file: Path) -> tuple[list[dataset.Still], dict[str, Any] | None, str | None]:  # fmt: skip
        """``face`` after the step: ``(the photos that train, their request, the refusal or None)``. Without masks
        (no model, a failed step) nothing trains; a photo whose trained cells are under the minimum is left out
        (recorded) and dropped from the masks file; fewer than the training's minimum left: refused."""
        if record["used"] != backgrounds.FACE or request is None:
            return stills, request, FACE_NO_MASKS.format(reason=record["reason"] or "no masks were made")
        data = backgrounds.read_masks(masks_file)
        keep = [i for i, entry in enumerate(data["items"]) if not entry.get("left_out")]
        for entry in data["items"]:
            if entry.get("left_out"):
                reason = entry.get("reason") or backgrounds.NOT_FOUND
                record["left_out"].append({"photo_id": entry["photo_id"], "reason": reason,
                                           "head_tokens": entry.get("head_tokens"),
                                           "loss_tokens": entry.get("loss_tokens")})  # fmt: skip
        stills = [stills[i] for i in keep]
        request = {**request, "items": [request["items"][i] for i in keep]}
        record["images"] = [record["images"][i] for i in keep]
        if len(stills) < recipe.MIN_PHOTOS:
            record["loss_masks"] = None
            return stills, request, backgrounds.too_few_text(len(stills), recipe.MIN_PHOTOS)
        if len(keep) != len(data["items"]):  # the trainer gets the masks of the photos it trains on only
            backgrounds.write_masks(masks_file, [data["items"][i] for i in keep], data["rule"])
        record["loss_masks"] = _masks_summary(record["images"], masks_file, data["rule"])
        return stills, request, None

    def _describe_trained(self, live: _Live, stills: list[dataset.Still], record: dict[str, Any],
                          request: dict[str, Any] | None) -> dict[str, Any] | None:  # fmt: skip
        """The captions of what the trainer learns, described by the CPU director (see
        ``training/backgrounds.py``): ``grey`` / ``varied``: each prepared image; ``mask``: each crop's person cut out
        onto a plain background. Returns None for ``keep`` by choice (today's captions); else ``texts`` (the trainer's
        captions, without the trigger, in the set's order) and ``record`` (what each caption describes, and why).

        A caption the user wrote, a photo the director could not describe, and every photo of a job whose backgrounds
        were kept (no model, a failed step) or without a director get today's caption (with the caption rule of the
        mode used), and the record says why."""
        used = record["used"]
        if record["mode"] == backgrounds.KEEP:
            return None
        todays = [_todays_caption(s, used, i) for i, s in enumerate(stills)]
        source = {backgrounds.MASK: "person", backgrounds.FACE: "head"}.get(used, "prepared")
        if used == backgrounds.KEEP:
            return {"texts": todays, "record": {
                "source": "crop", "described": 0, "kept": len(stills),
                "reason": "the backgrounds were kept, so the captions describe the crops as they are"}}  # fmt: skip
        captioner = getattr(self.cast, "captioner", None)
        if captioner is None:
            return {"texts": todays, "record": {
                "source": "crop", "described": 0, "kept": len(stills),
                "reason": "the director is not running, so the captions describe the crops as they are"}}  # fmt: skip
        assert request is not None
        texts: list[str] = []
        images: list[dict[str, Any]] = []
        cut = 0  # face: the user's captions the clothing rule changed
        previous: str | None = None
        started = time.time()
        live.describing, live.described = True, 0
        self._persist(live, force=True)
        try:
            for index, (still, item) in enumerate(zip(stills, request["items"], strict=True)):
                if live.cancel.is_set():
                    raise _Cancelled()
                why = None
                text = ""
                image = Path(item["person"] if used in backgrounds.MASKING else item["dest"])
                users = still.origin == "edited"
                if users and used == backgrounds.FACE:  # kept, with the clothing taken out
                    kept = backgrounds.user_face_caption(still.caption)
                    cut += kept != " ".join(still.caption.split())
                    users = bool(kept)  # nothing but clothing: the director describes the photo instead
                if users:
                    why = "the user's caption"
                elif not image.is_file():
                    why = "the background step left no image to describe"
                else:
                    try:
                        result = captioner.caption_image(image, previous, note=backgrounds.caption_note(used, index))
                        description, failure = result.text, result.failure
                    except Exception as exc:  # noqa: BLE001 - one photo keeps its caption; the job goes on
                        description, failure = None, type(exc).__name__
                    if description:
                        text = backgrounds.described_caption(description, used, index)
                        why = None if text else "the description said nothing about the person"
                        previous = previous or (description if text else None)
                    else:
                        why = f"the director could not describe it ({failure})"[:200]
                texts.append(text if why is None else todays[index])
                images.append({"photo_id": still.photo_id, "described": why is None, "reason": why})
                live.described = index + 1
        finally:
            live.describing = False
        described = sum(1 for i in images if i["described"])
        _log.info("training job %s: %d of %d captions describe what is trained", live.job_id, described, len(stills))
        out = {"source": source, "described": described, "kept": len(stills) - described, "reason": None,
               "s": round(time.time() - started, 1), "images": images}  # fmt: skip
        if used == backgrounds.FACE:
            out["clothing_cut"] = cut
        return {"texts": texts, "record": out}

    def _check_prepared(self, request: dict[str, Any], stills: list[dataset.Still]) -> list[dict[str, Any]]:
        """Every prepared image exists and is a PNG at its crop's size; their records (file, SHA-256, background)."""
        from PIL import Image

        out = []
        for item, still in zip(request["items"], stills, strict=True):
            dest = Path(item["dest"])
            try:
                with Image.open(dest) as image:
                    size, kind = image.size, image.format
            except OSError:
                raise TrainingFailed(f"the background step left no image for a photo ({dest.name})") from None
            if kind != "PNG" or size != (still.width, still.height):
                raise TrainingFailed(f"the background step made a {size[0]}x{size[1]} {kind}, not the crop's "
                                     f"{still.width}x{still.height} PNG")  # fmt: skip
            out.append({"photo_id": still.photo_id, "file": dest.name, "sha256": dataset._sha256(dest),
                        "background": item["background"]})  # fmt: skip
        return out

    def _check_masks(self, request: dict[str, Any], stills: list[dataset.Still], masks_file: Path,
                     mode: str = backgrounds.MASK) -> tuple[list[dict[str, Any]], dict[str, Any]]:  # fmt: skip
        """The loss masks file names every training image once, in order, with a grid of the crop's
        latent cells (``backgrounds.MASK_BLOCK_PX``), and every overlay is a PNG at the crop's size; returns the
        images' records (with each mask's numbers) and the masks' summary."""
        from PIL import Image

        try:
            data = backgrounds.read_masks(masks_file)
        except (OSError, ValueError) as exc:
            _log.warning("the loss masks are not usable: %s: %s", type(exc).__name__, exc)
            raise TrainingFailed("the background step left no usable loss masks") from None
        block = backgrounds.MASK_BLOCK_PX
        if data["rule"] != backgrounds.rule_for(mode) or len(data["items"]) != len(stills):
            raise TrainingFailed("the loss masks do not match this training set")
        images = []
        for item, entry, still in zip(request["items"], data["items"], stills, strict=True):
            if entry.get("photo_id") != still.photo_id or entry.get("media") != item["media"] or \
                    (entry.get("width"), entry.get("height")) != (still.width, still.height):  # fmt: skip
                raise TrainingFailed("the loss masks do not match this training set")
            left_out = mode == backgrounds.FACE and bool(entry.get("left_out"))  # face: never trained, not parsed
            try:
                if not left_out:
                    backgrounds.parse_rows(entry.get("rows"), still.height // block, still.width // block)
            except ValueError as exc:
                _log.warning("a loss mask is not usable: %s", exc)
                raise TrainingFailed("the background step left a loss mask that is not usable") from None
            dest = Path(item["dest"])
            try:
                with Image.open(dest) as image:
                    size, kind = image.size, image.format
            except OSError:
                raise TrainingFailed(f"the background step left no mask overlay for a photo ({dest.name})") from None
            if kind != "PNG" or size != (still.width, still.height):
                raise TrainingFailed(f"the background step made a {size[0]}x{size[1]} {kind} overlay, not the crop's "
                                     f"{still.width}x{still.height} PNG")  # fmt: skip
            keys = ("fraction", "person_tokens", "loss_tokens", "tokens", "guarded")
            if mode == backgrounds.FACE:
                keys += ("head_tokens", "left_out")
            mask = {k: entry.get(k) for k in keys}
            images.append({"photo_id": still.photo_id, "file": dest.name, "sha256": dataset._sha256(dest),
                           "background": None, "mask": mask})  # fmt: skip
        return images, _masks_summary(images, masks_file, data["rule"])

    def prepared_view(self, job_id: str | None) -> dict[str, Any] | None:
        """A job's background record with the prepared images' URLs (the cut-outs as they are trained), or None."""
        record = self._prepared_record(job_id)
        if record is None:
            return None
        url = f"/training/jobs/{job_id}/prepared/"
        left_out = record.get("left_out")  # face: each photo left out, and why
        if left_out is not None:
            left_out = [{**i, "text": backgrounds.LEFT_OUT_REASONS.get(i.get("reason"), i.get("reason"))}
                        for i in left_out]  # fmt: skip
        return {"job_id": job_id, "mode": record.get("mode"), "used": record.get("used"), "reason": record.get("reason"),
                "model": record.get("model"), "s": record.get("s"), "loss_masks": record.get("loss_masks"),
                "left_out": left_out, "left_out_note": backgrounds.left_out_note(len(left_out or ())),
                "images": [{"photo_id": i["photo_id"], "url": url + i["file"], "background": i.get("background"),
                            "mask": i.get("mask")} for i in record.get("images") or ()]}  # fmt: skip

    def _prepared_record(self, job_id: str | None) -> dict[str, Any] | None:
        if not job_id or not JOB_ID.fullmatch(job_id):
            return None
        try:
            data = json.loads((Path(self.settings.training_jobs_dir) / job_id / backgrounds.PREPARED_FILE)
                              .read_text(encoding="utf-8"))  # fmt: skip
        except (OSError, ValueError):
            return None
        return data if isinstance(data, dict) and data.get("schema") == backgrounds.PREPARED_SCHEMA else None

    def prepared_file(self, job_id: str, name: str) -> Path | None:
        """A prepared image its job's record names (the file route), or None."""
        path = inside(self.settings.training_jobs_dir, job_id, backgrounds.PREPARED_DIR, name)
        record = None if path is None else self._prepared_record(job_id)
        if path is None or record is None or name not in {i.get("file") for i in record.get("images") or ()}:
            return None
        return path if path.is_file() else None

    # -- commands ------------------------------------------------------------------------------

    def start(self, actor_id: str, *, download: bool = False, picture_only: bool = False) -> dict[str, Any]:
        """Start training ``actor_id``'s identity LoRAs (raises KeyError / :class:`TrainingRejected`): the video LoRA,
        then the picture LoRA (W87), or with ``picture_only`` the picture LoRA alone ("Train the picture LoRA", for an
        actor who has a video LoRA). When the training needs models that are not downloaded it raises
        :class:`ModelsNeeded` (the question: the models of the parts it trains), unless ``download`` (the user said
        yes): then they download and the training starts when they verify.

        A card that cannot hold the trainer is refused before that question (``handoff.card_refusal``; the picture
        LoRA alone needs less of it). It is read with no lock held (the reading can take 15 s), after the cheaper
        checks, which are then made again in the step that starts the job: another press, a download, a render or the
        app's close may have come meanwhile."""
        from i_am_the_director_now.training import handoff

        parts = self._parts(picture_only)
        with self._lock:
            self._startable(actor_id, parts)
        if parts == (PICTURE_PART,):
            refused = handoff.card_refusal(handoff.read_card(), picture_recipe.HANDOFF_VRAM_FREE_GIB, "a picture LoRA")
        else:
            refused = handoff.card_refusal(handoff.read_card())
        with self._lock:
            actor = self._startable(actor_id, parts)
            if refused:
                raise TrainingRejected(refused)
            mode = self.background_mode()
            offer = self.models_offer(mode, parts)
            if offer is not None:
                if not download or not offer["enough_space"]:
                    raise ModelsNeeded(offer)
                try:
                    view = self.downloads.start(TRAINING_OP, lambda: self._downloaded(actor_id, picture_only),
                                                names=self._names(parts), mode=mode, key=actor_id,
                                                who=actor["name"])  # fmt: skip
                except AccessNeeded as exc:  # W16c: sign in or accept the license first; nothing staged
                    raise ModelsNeeded(exc.offer) from None
                return {"download": view}
            live = self._new_part(_Press(parts, mode), parts[0], actor)
            self._live = live
            self._thread = threading.Thread(target=self._run, args=(live,), name="lora-training", daemon=True)
            self._thread.start()
            _log.info("training job %s started", live.job_id)
            return self.job_view(live)

    def _parts(self, picture_only: bool) -> tuple[str, ...]:
        """The parts one press trains (W87)."""
        if picture_only:
            if self.picture is None:
                raise TrainingRejected(NO_PICTURE_PART)
            return (PICTURE_PART,)
        return (VIDEO_PART,) if self.picture is None else (VIDEO_PART, PICTURE_PART)

    def _new_part(self, press: _Press, part: str, actor: dict[str, Any]) -> _Live:
        """A part's job: its row (its own recipe) and its live state (call with the lock held)."""
        job_id = f"train_{uuid.uuid4().hex[:16]}"
        steps = self.picture_steps if part == PICTURE_PART else self.steps
        summary = picture_recipe.recipe_summary(steps) if part == PICTURE_PART else recipe.recipe_summary(steps)
        self.rows.insert(job_id, actor["actor_id"], summary, {PAGE_MESSAGE: True})
        later = press.parts[press.parts.index(part) + 1:]
        return _Live(job_id, actor["actor_id"], actor["name"], actor["trigger"], total=steps, part=part,
                     then=later[0] if later else None, press=press)  # fmt: skip

    def _startable(self, actor_id: str, parts: tuple[str, ...] = (VIDEO_PART,)) -> dict[str, Any]:
        """The actor, when their training may start by what is known without reading the card (call with the lock held);
        otherwise raises as :meth:`start`."""
        if self._closed:
            raise TrainingRejected("the app is stopping")
        if self._live is not None:
            raise TrainingRejected("a LoRA is training already; one training runs at a time")
        if self.downloads.running:
            raise TrainingRejected(self.downloads.busy_text())
        actor = self.cast.rows.actor(actor_id)
        if actor is None:
            raise NotFound("no such actor in the cast")
        if parts == (PICTURE_PART,) and not actor.get("lora_id"):
            raise TrainingRejected(NO_VIDEO_LORA.format(name=actor["name"]))
        ready = dataset.readiness(self.cast.rows.photos(actor_id))
        if not ready["can_train"]:
            raise TrainingRejected(ready["note"])
        if self.background_mode() == backgrounds.FACE:  # too few faces large enough: refused before anything
            face = self.face_plan(actor_id)
            if not face["can_train"]:
                raise TrainingRejected(face["refusal"])
        busy = self.host.training_busy_reason()
        if busy:
            raise TrainingRejected(busy)
        return actor

    def models_offer(self, mode: str, parts: tuple[str, ...] | None = None) -> dict[str, Any] | None:
        """The question Train asks when a training with background setting ``mode`` needs models (None: none):
        the models of ``parts`` (default: every part Train trains)."""
        return self.downloads.offer(TRAINING_OP, names=self._names(parts or self._parts(False)), mode=mode)

    def _names(self, parts: tuple[str, ...]) -> list[str]:
        """The training's requirements that ``parts`` need (``models.downloads.Requirement.parts``)."""
        return [r.name for r in self.downloads.requirements
                if TRAINING_OP in r.operations and set(r.parts) & set(parts)]  # fmt: skip

    def _downloaded(self, actor_id: str, picture_only: bool = False) -> None:
        """Every model the training needed verified: start it as Train would have, its checks and the card's made again
        (raises TrainingRejected, which the page shows with the download). W17: a
        director model downloaded for its descriptions starts the director first."""
        adopt = getattr(self.host, "adopt_director", None)
        if callable(adopt):
            adopt()
        try:
            self.start(actor_id, picture_only=picture_only)
        except NotFound:
            raise TrainingRejected("the actor was deleted") from None

    def cancel(self) -> dict[str, Any] | None:
        """Cancel the running job (its process tree is killed), or the models' download before it (or forget the
        last download's failure); returns its view, None when there is nothing."""
        with self._lock:
            live = self._live
        if live is None:
            download = self.downloads.cancel()
            return None if download is None else {"download": download}
        live.message = PICTURE_CANCELLED if live.part == PICTURE_PART else "Cancelled."
        self._cancel(live)
        return self.job_view(live)

    def _cancel(self, live: _Live) -> None:
        live.cancel.set()
        child = live.child
        if child is not None:
            try:
                child.terminate_tree()
            except Exception:  # noqa: BLE001 - the step ends it again, and keeps it while it may still be there
                pass

    def end_process(self) -> bool:
        """Whether no process of an ended step is left, after one more bounded attempt to end one that is (the running
        step's is not meant). Until then no model loads (``GpuOwner``, and each step here)."""
        return self._process.gone()

    # -- views ---------------------------------------------------------------------------------

    def job_view(self, live: _Live | None = None) -> dict[str, Any]:
        live = live or self._live
        assert live is not None
        eta = None
        if live.state == "training" and live.step and live.total and live.step_times:
            per = sum(live.step_times) / len(live.step_times)
            eta = round(per * (live.total - live.step), 1)
        label = (PICTURE_LABELS if live.part == PICTURE_PART else LABELS)[live.state]
        step, total = live.step, live.total
        if live.step_label is not None:
            label = live.step_label
        if live.state == "training" and live.sampling is not None:
            label = SAMPLING_LABEL
        if live.preparing_backgrounds:  # inside "preprocessing", before the encoding
            label = FACE_MASKS_LABEL if live.face else MASKS_LABEL if live.masking else BACKGROUNDS_LABEL
            step, total = live.matted, live.matte_total
        elif live.describing:  # after the backgrounds, before the encoding
            label, step, total = DESCRIBING_LABEL, live.described, live.matte_total
        return {"job_id": live.job_id, "actor_id": live.actor_id, "state": live.state, "label": label,
                "step": step, "total": total, "loss": live.loss, "health": training_health(live), "eta_s": eta,
                "elapsed_s": round(time.time() - live.started, 1), "message": live.message, "lora_id": live.lora_id,
                "running": live.state in ACTIVE, "rendering_paused": live.paused,
                "prepared": live.prepared, "part": live.part, "then": live.then}  # fmt: skip

    def view(self) -> dict[str, Any]:
        """The running job (or None) and each actor's last job of each part (``last``: the video LoRA's,
        ``last_picture``: the picture LoRA's, W87), for the Cast screen."""
        with self._lock:
            live = self._live
        latest = self.job_view(live) if live is not None else None
        current = latest if latest is not None and latest["running"] else None  # ended: only its cleanup is left
        last: dict[str, dict[str, Any]] = {}
        last_picture: dict[str, dict[str, Any]] = {}
        for job in self.rows.jobs(limit=200):
            if part_of(job["recipe"]) == PICTURE_PART:
                last_picture.setdefault(job["actor_id"], _row_view(job))
            elif job["actor_id"] not in last:
                last[job["actor_id"]] = {**_row_view(job), "prepared": self.prepared_view(job["job_id"])}
        if latest is not None:
            (last_picture if latest["part"] == PICTURE_PART else last)[latest["actor_id"]] = latest
        return {"running": current, "last": last, "last_picture": last_picture,
                "recipe": recipe.recipe_summary(self.steps), "picture": self.picture is not None,
                "backgrounds": self.backgrounds_view(), "face_plans": self._face_plans(),
                "download": self.downloads.view(),
                "min_photos": recipe.MIN_PHOTOS, "good_photos": recipe.GOOD_PHOTOS,
                "paused_note": None if current is None or not current["rendering_paused"] else PAUSED_NOTE.format(
                    name=current_name(live), minutes=self._minutes(live))}  # fmt: skip

    def _minutes(self, live: _Live | None) -> int:
        """The rough duration of what the running press still trains (each part's measured step time and cost)."""
        later = () if live is None or live.press is None else live.press.parts[live.press.parts.index(live.part):]
        if not later:
            return minutes(self.steps)
        return sum(minutes(self.steps) if p == VIDEO_PART else picture_minutes(self.picture_steps) for p in later)

    # -- the job -------------------------------------------------------------------------------

    def _set(self, live: _Live, state: str, **changes: Any) -> None:
        now = time.time()
        live.phases[live.state] = round(live.phases.get(live.state, 0.0) + (now - live.phase_started), 1)
        live.phase_started = now
        live.state = state
        for key, value in changes.items():
            setattr(live, key, value)
        self._persist(live, force=True)
        _log.info("training job %s: %s", live.job_id, state)

    def _persist(self, live: _Live, *, force: bool = False) -> None:
        now = time.time()
        if not force and now - live.persisted < PERSIST_EVERY_S:
            return
        live.persisted = now
        self.rows.update(live.job_id, {"state": live.state, "step": live.step, "total": live.total, "loss": live.loss,
                                       "message": live.message, "lora_id": live.lora_id})  # fmt: skip

    def _check(self, live: _Live) -> None:
        if live.cancel.is_set():
            raise _Cancelled()

    def _run(self, first: _Live) -> None:
        """One press: its parts in order under one GPU hold (W87). A part that does not end done starts no later part;
        the hold is given back, and the models selected again when no part did, after the last part that ran."""
        press = first.press or _Press((first.part,), self.background_mode())
        live = first
        outcome = ("failed", "the job ended without a result")
        try:
            while True:
                outcome = self._run_part(live, press)
                following = self._following(live, outcome)
                if following is None:
                    break
                self._cleanup(live.job_id)
                self._finish(live, *outcome)  # the video LoRA's part has ended before the picture LoRA's starts
                live = following
        finally:
            try:
                if press.hold is not None and not self._closed and not press.reloaded:
                    self._set(live, "restarting")
                    self.host.reload_models()  # the models selected again (no worker start)
            except Exception as exc:  # noqa: BLE001 - reported; the next render selects and starts as it can
                _log.warning("training job %s: selecting the models again failed: %s", live.job_id, str(exc)[:300])
            if press.hold is not None:
                try:
                    self.host.resume_renders(press.hold)
                except Exception as exc:  # noqa: BLE001 - the job still ends
                    _log.warning("training job %s: giving the GPU back: %s", live.job_id, str(exc)[:300])
                live.paused = False
            self._cleanup(live.job_id)
            self._finish(live, *outcome)  # after rendering resumed: an ended job means rendering is back
            with self._lock:
                if self._live is live:
                    self._live = None

    def _following(self, live: _Live, outcome: tuple[str, str]) -> _Live | None:
        """The press's next part, its row made and its job the running one; None when there is none or it may not
        start: the part before did not end done, the app is closing, or the part before was cancelled."""
        if outcome[0] != "done" or live.then is None or live.press is None:
            return None
        with self._lock:
            if self._closed or live.cancel.is_set():
                return None
            actor = self.cast.rows.actor(live.actor_id)
            if actor is None:
                return None
            following = self._new_part(live.press, live.then, actor)
            following.paused = live.paused
            self._live = following
        _log.info("training job %s (the picture LoRA) follows %s", following.job_id, live.job_id)
        return following

    def _run_part(self, live: _Live, press: _Press) -> tuple[str, str]:
        """One part to its end: ``(state, message)``; every failure ends it with plain words of its own part."""
        picture = live.part == PICTURE_PART
        try:
            message = self._picture_part(live, press) if picture else self._video_part(live, press)
            return ("done", message)
        except _Cancelled:
            return ("cancelled", live.message or (PICTURE_CANCELLED if picture else "Cancelled."))
        except AppStopping:  # the close refuses the GPU and every process start just before it cancels the job
            return ("cancelled", live.message or interrupted_text(live.part))
        except Exception as exc:  # noqa: BLE001 - every failure ends the job with a plain message
            if live.cancel.is_set():
                return ("cancelled", live.message or (PICTURE_CANCELLED if picture else "Cancelled."))
            page_errors.log_failure(_log, f"training job {live.job_id} failed in {live.state}", exc)
            said = page_errors.words(exc)
            if picture:
                return ("failed", f"Training failed while {while_label(PICTURE_LABELS[live.state])}"
                                  f"{f': {said}. The video LoRA is kept.' if said else f'. {PICTURE_AGAIN}'}"[:1500])
            return ("failed", f"Training failed while {while_label(LABELS[live.state])}"
                              f"{f': {said}' if said else f'. {TRAIN_AGAIN}'}"[:1500])  # fmt: skip

    def _video_part(self, live: _Live, press: _Press) -> str:
        """The video LoRA's part (the job of before W87, unchanged): returns its message."""
        job_dir = Path(self.settings.training_jobs_dir) / live.job_id
        self._set(live, "preparing")
        transformer = self._assets(self.settings)
        encoder, vae = self._base_files(self.settings)
        self._check(live)
        python = self._python(live)
        self._check(live)
        photos = self.cast.rows.photos(live.actor_id)
        press.photos = photos
        stills = dataset.stills_of(photos, Path(self.cast.root) / live.actor_id)
        mode = self.background_mode()
        heads: dict[str, list[float]] = {}
        left_out: list[dict[str, Any]] = []
        if mode == backgrounds.FACE:  # the photos without a face box, or with a face too small, are left out
            stills, heads, left_out = face_stills(stills, photos)
            if len(stills) < recipe.MIN_PHOTOS:
                raise TrainingFailed(backgrounds.too_few_text(len(stills), recipe.MIN_PHOTOS))
        try:
            summary = dataset.write_dataset(stills, job_dir)
        except dataset.DatasetRejected as exc:
            raise TrainingFailed(words_or_raise(exc)) from None
        self.rows.update(live.job_id, {"dataset_json": summary})
        plan = self._background_plan(mode)  # kept, or replaced after the hand-off
        if mode == backgrounds.FACE:  # never trained unmasked: no model, no training (before the pause)
            if plan["used"] != backgrounds.FACE:
                raise TrainingFailed(FACE_NO_MASKS.format(reason=plan["reason"]))
            plan.update(heads=heads, left_out=left_out)
        paths = recipe.Paths(job_dir, Path(transformer), Path(encoder), Path(vae))
        config = recipe.trainer_config(paths, live.trigger, steps=self.steps, checkpoint_every=self.checkpoint_every)
        paths.config_file.write_text(json.dumps(config, indent=1) + "\n", encoding="utf-8")
        self._check(live)
        self._set(live, "pausing")
        self._take_gpu(live, press)
        self._hand_off(live, press.hold)
        self._check(live)
        self._set(live, "preprocessing", step=None)
        summary = self._prepare_backgrounds(live, python, paths, stills, plan, summary)
        self._check(live)
        self._phase(live, python, "preprocess", paths)
        self._set(live, "loading", step=None)
        masked = summary["backgrounds"]["used"] in backgrounds.MASKING  # the loss counts the person (or head) only
        done = self._phase(live, python, "train", paths,
                           extra=(str(job_dir / backgrounds.LOSS_MASKS_FILE),) if masked else ())  # fmt: skip
        self._check(live)
        self._set(live, "exporting", step=live.total)
        lora_id = self._export(live, done, summary)
        self._save_reference(live, lora_id, [s.photo_id for s in stills])
        self.cast.bind_trained_lora(live.actor_id, lora_id)
        self._set(live, "restarting", lora_id=lora_id)
        reload = self.host.reload_models()
        press.reloaded = True
        press.video_job = live.job_id
        if lora_id in reload.get("loaded", ()):
            return f"Bound: {lora_id}. Scenes with {live.name} use it from the next segment."
        return (f"Bound: {lora_id}, but not loaded now: at most two identity LoRAs load at once "
                "(see Settings → Models).")  # fmt: skip

    def _take_gpu(self, live: _Live, press: _Press) -> None:
        """The press takes the GPU (once: its later parts keep the same hold); rendering is paused while it holds it."""
        if press.hold is None:
            press.hold = self.host.pause_renders(PAUSED_NOTE.format(name=live.name, minutes=self._minutes(live)))
        live.paused = True

    # -- the picture LoRA's part (W87) -----------------------------------------------------------

    def _picture_part(self, live: _Live, press: _Press) -> str:
        """The picture LoRA's part (``training/picture_part.py``): returns its message. Nothing of the actor changes
        until the new LoRA passed its checks and its pair is made (or failed): then the actor's earlier picture LoRA is
        retired and the new one bound."""
        assert self.picture is not None
        job_dir = Path(self.settings.training_jobs_dir) / live.job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        self._set(live, "preparing")
        assets = self.picture.assets(self.settings)  # the base's SHA-256 verified now, before each training
        self._check(live)
        python = self._python(live)
        self._check(live)
        self._probe_picture(live, python, assets.script)
        self._check(live)
        photos = press.photos if press.photos is not None else self.cast.rows.photos(live.actor_id)
        if press.video_job is not None:  # what the video LoRA trained on, with its captions
            items, mode = picture_part.video_set(Path(self.settings.training_jobs_dir) / press.video_job)
            plan = self._background_plan(mode)
        else:
            mode = press.mode
            plan = self._background_plan(mode)
            stills = dataset.stills_of(photos, Path(self.cast.root) / live.actor_id)
            if mode == backgrounds.FACE:
                stills, _heads, _left = face_stills(stills, photos)
            items = picture_part.rule_captions(stills, plan["used"])
        if mode == backgrounds.FACE and plan["used"] != backgrounds.FACE:  # never the whole picture: no model, no LoRA
            raise TrainingFailed(FACE_NO_MASKS.format(reason=plan["reason"]))
        pictures, left = picture_part.cut_pictures({p["photo_id"]: p for p in photos}, items, Path(self.cast.root),
                                                   job_dir, heads=plan["used"] == backgrounds.FACE)  # fmt: skip
        if len(pictures) < recipe.MIN_PHOTOS:
            raise TrainingFailed(f"{len(pictures)} of the photos could be cut again for the picture LoRA; it needs at "
                                 f"least {recipe.MIN_PHOTOS} (a photo whose file changed is left out)")  # fmt: skip
        summary = picture_part.set_summary(pictures, plan["used"], left)
        self.rows.update(live.job_id, {"dataset_json": summary})
        self._check(live)
        if press.hold is None:  # the picture LoRA alone: the hand-off with its own needs
            self._set(live, "pausing")
            self._take_gpu(live, press)
            self._hand_off(live, press.hold)
        else:  # after the video LoRA: the GPU is the press's already; what this trainer needs is checked again
            live.paused = True
            self._check_needs(live, self._measure())
        self._check(live)
        self._set(live, "preprocessing", step=None)
        paths = recipe.Paths(job_dir, Path(assets.base_transformer), Path(assets.model), Path(assets.model))
        trained, used = self._picture_backgrounds(live, python, paths, pictures, plan)
        if used != plan["used"]:
            summary = {**summary, "backgrounds": used}
            self.rows.update(live.job_id, {"dataset_json": summary})
        picture_recipe.write_job(job_dir, script=Path(assets.script), model=Path(assets.model),
                                 base_transformer=Path(assets.base_transformer), items=trained, trigger=live.trigger,
                                 steps=self.picture_steps)  # fmt: skip
        self._check(live)
        self._set(live, "loading", step=None)
        done = self._phase(live, python, "train", paths, module=PICTURE_DRIVER)
        self._check(live)
        self._set(live, "exporting", step=live.total)
        lora_id, entry = self._export_picture(live, assets, done, summary)
        steps = int(done.get("step") or self.picture_steps)
        try:
            pair = self._pair(live, entry, job_dir,
                              picture_part.pair_prompt(live.trigger, picture_part.pair_caption(pictures)))
        except BaseException:  # cancelled or cut off before it was bound: the actor keeps the picture LoRA they had
            export.withdraw(Path(self.settings.trained_picture_lora_dir), Path(self.settings.training_dir), lora_id)
            raise
        had, taken = self._bindings(live.actor_id, "image_lora_id")
        try:
            export.retire_earlier(Path(self.settings.trained_picture_lora_dir), live.actor_id, keep=lora_id, had=had,
                                  taken=taken)  # fmt: skip
        except OSError as exc:  # #82, as the video export (#80): the new picture LoRA is withdrawn, nothing bound
            export.withdraw(Path(self.settings.trained_picture_lora_dir), Path(self.settings.training_dir), lora_id)
            page_errors.log_failure(_log, f"training job {live.job_id}: the earlier picture LoRA was not retired", exc)
            raise TrainingFailed(PICTURE_SAVING_FAILED) from None
        self.cast.bind_picture_lora(live.actor_id, lora_id)
        live.lora_id = lora_id
        self._persist(live, force=True)
        try:
            self._save_picture_result(live, lora_id, steps, pair)
        except (OSError, export.ExportError, ValueError) as exc:  # the LoRA is good; only its result view is missing
            _log.warning("training job %s: the training result was not saved: %s", live.job_id, str(exc)[:300])
        return f"Bound: {lora_id}. Pictures with {live.name} use it from the next one."

    def _probe_picture(self, live: _Live, python: Path, script: Path) -> None:
        """The picture trainer's imports, in the training environment, in a step of this job (cancellable)."""
        if self.picture is None or self.picture.probe is None:
            return
        from i_am_the_director_now.training import environment

        def check(args: Any, env: dict[str, str]) -> tuple[int, str]:
            return environment.run_check(args, env, child=lambda a, **kw: self._step(live, a, **kw),
                                         cancelled=live.cancel.is_set)  # fmt: skip

        try:
            self.picture.probe(self.settings, script, check=check, python=python)
        except environment.TrainingEnvironmentError as exc:
            page_errors.log_failure(_log, f"training job {live.job_id}: the picture trainer's probe", exc)
            raise TrainingFailed(page_errors.page_text(exc, CHECK_FAILED)) from None

    def _picture_backgrounds(self, live: _Live, python: Path, paths: recipe.Paths, pictures: list[Any],
                             plan: dict[str, Any]) -> tuple[list[tuple[str, str]], str]:  # fmt: skip
        """The background step once more, at the pictures' size (``picture_part``): ``(picture, caption)`` as trained
        and the setting used. A failed step trains the cuts as they are, with the reason logged; Face and hair only
        then trains nothing (never the whole picture)."""
        used = plan["used"]
        cuts = [(str(p.path), p.caption) for p in pictures]
        if used == backgrounds.KEEP:
            return cuts, used
        mode = used if backgrounds.replaces(used) else backgrounds.GREY  # Mask, Face: the person on plain grey
        items = [{"photo_id": p.photo_id, "src": p.path, "media": f"{picture_part.PICTURES_DIR}/{p.photo_id}.png"}
                 for p in pictures]  # fmt: skip
        request = backgrounds.request_for(paths.job_dir, items, mode, plan["model"].path, plan["model"].sha256)
        request_file = paths.job_dir / backgrounds.REQUEST_FILE
        request_file.write_text(json.dumps(request, indent=1) + "\n", encoding="utf-8")
        live.preparing_backgrounds, live.matted, live.matte_total = True, 0, len(items)
        live.masking, live.face = used in backgrounds.MASKING, used == backgrounds.FACE
        self._persist(live, force=True)
        try:
            self._phase(live, python, "backgrounds", paths, config=request_file)
            out = []
            for picture, item in zip(pictures, request["items"], strict=True):
                dest = Path(item["dest"])
                _check_png(dest, (picture.width, picture.height))
                if used == backgrounds.FACE:
                    picture_part.grey_outside(dest, picture.head)
                out.append((str(dest), picture.caption))
            return out, used
        except (_Cancelled, AppStopping):
            raise
        except Exception as exc:  # noqa: BLE001 - the backgrounds are optional, except for Face and hair only
            if live.cancel.is_set():
                raise _Cancelled() from None
            page_errors.log_failure(_log, f"training job {live.job_id}: the pictures' background step failed", exc)
            if used == backgrounds.FACE:
                raise TrainingFailed(FACE_NO_MASKS.format(reason="the background step failed")) from None
            return cuts, backgrounds.KEEP
        finally:
            live.preparing_backgrounds = False

    def _export_picture(self, live: _Live, assets: Any, done: dict[str, Any],
                        summary: dict[str, Any]) -> tuple[str, dict[str, Any]]:  # fmt: skip
        """The trained picture LoRA into ``overrides\\image\\flux2-klein-4b\\trained\\<id>\\`` with its metadata, checked
        as an image job reads it (else withdrawn). The actor's earlier picture LoRA is not retired here. Returns its id
        and its job entry."""
        from i_am_the_director_now.imagegen.detect import KLEIN_FAMILY
        from i_am_the_director_now.models import layout
        from i_am_the_director_now.settings import find_repo_root

        assert self.picture is not None
        loras_dir = Path(self.settings.trained_picture_lora_dir)
        training_dir = Path(self.settings.training_dir)
        lora_id = export.new_lora_id(loras_dir, live.name, also=(Path(self.settings.trained_lora_dir),))
        pin = picture_recipe.script_pin(find_repo_root() / "components.lock.toml")
        metadata = export.picture_metadata_for(
            trigger=live.trigger, actor_id=live.actor_id, job_id=live.job_id,
            steps=int(done.get("step") or self.picture_steps), recipe=picture_recipe.recipe_summary(self.picture_steps),
            trainer=picture_recipe.trainer_label(pin), dataset=summary, base_model=picture_recipe.BASE_MODEL_LABEL,
            base_image_model=layout.PICTURE_TRAINING_BASE, family=KLEIN_FAMILY,
            transformer=self.picture.shape(Path(assets.base_transformer)), actor_name=live.name)  # fmt: skip
        try:
            export.install(loras_dir, live.actor_id, lora_id, Path(done["checkpoint"]), metadata, retire=False)
        except (OSError, export.ExportError) as exc:
            page_errors.log_failure(_log, f"training job {live.job_id}: the picture LoRA was not saved", exc)
            raise TrainingFailed(PICTURE_SAVING_FAILED) from None
        try:
            entry = self.picture.check(self.settings, loras_dir, live.actor_id, live.name, lora_id)
        except Exception as exc:
            export.withdraw(loras_dir, training_dir, lora_id)
            page_errors.log_failure(_log, f"training job {live.job_id}: the saved picture LoRA was refused", exc)
            raise TrainingFailed(page_errors.words(exc) or "the saved picture LoRA did not pass the app's checks; train "
                                 "it again") from None  # fmt: skip
        return lora_id, entry

    def _pair(self, live: _Live, entry: dict[str, Any], job_dir: Path, prompt: str) -> dict[str, Any] | None:
        """The with/without pair (``picture_part.pair_job``) with ``prompt``, each picture by the app's image model in
        its own step; None when it could not be made (the LoRA is good: its result has no pair then). A cancel or the
        app's close is raised."""
        assert self.picture is not None
        live.step_label = PAIR_LABEL
        self._persist(live, force=True)
        started = time.time()
        try:
            model, sampling = self.picture.image_model(self.settings)
            folder = job_dir / picture_part.PAIR_DIR
            folder.mkdir(parents=True, exist_ok=True)
            made: dict[str, Any] = {"model": model.get("id"), "prompt": prompt}
            for name, loras in (("without", []), ("with", [entry])):
                output = folder / f"{name}.png"
                job = picture_part.pair_job(model, loras, prompt=prompt, output=output, sampling=sampling)
                job_file = folder / f"{name}.json"
                job_file.write_text(json.dumps(job, indent=1) + "\n", encoding="utf-8")
                self._render(live, job_file, folder / f"{name}.events.jsonl")
                _check_png(output, picture_part.PAIR_SIZE)
                made[name] = output
            made["s"] = round(time.time() - started, 1)
            return made
        except (_Cancelled, AppStopping):
            raise
        except Exception as exc:  # noqa: BLE001 - the LoRA is good; only its pair is missing
            if live.cancel.is_set():
                raise _Cancelled() from None
            page_errors.log_failure(_log, f"training job {live.job_id}: the with/without pair was not made", exc)
            return None
        finally:
            live.step_label = None

    def _render(self, live: _Live, job_file: Path, events: Path) -> None:
        """One picture by the image model (``imagegen/driver.py render`` in the app's ``.venv``), a step of this job."""
        from i_am_the_director_now.imagegen.jobs import LOG_NAME as IMAGE_LOG
        from i_am_the_director_now.imagegen.jobs import follow_events

        python = Path(self.settings.venv_dir) / "Scripts" / "python.exe"
        env = child_environment(drop_names=("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "CONDA_PREFIX"),
                                extra={"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})  # fmt: skip
        args = [str(python), "-I", "-m", IMAGE_DRIVER, "render", str(job_file), str(events)]
        Path(self.settings.logs_dir).mkdir(parents=True, exist_ok=True)
        refused: list[str] = []

        def each(event: dict[str, Any]) -> None:
            if event.get("event") == "refused":
                refused.append(str(event.get("reason")))

        offset = 0
        with self._step(live, args, env=env, cwd=job_file.parent, log_file=Path(self.settings.logs_dir) / IMAGE_LOG
                        ) as child:  # fmt: skip
            while True:
                try:
                    code = child.wait(self.poll_s)
                except subprocess.TimeoutExpired:
                    code = None
                offset = follow_events(events, offset, each)
                if code is not None:
                    break
                if live.cancel.is_set():
                    raise _Cancelled()
            child.drain(5.0)
            follow_events(events, offset, each)
        self._check(live)
        if code != 0:
            reason = refused[0] if refused else (exception_line(child.output.lines()) or "no output")
            raise StepStopped(f"the image model stopped (exit {describe_exit_code(code)}): {reason[:400]}")

    def _save_picture_result(self, live: _Live, lora_id: str, steps: int, pair: dict[str, Any] | None) -> None:
        """The picture LoRA's loss and its with/without pair (``step-00000.png``: without, ``step-<steps>.png``: with)
        into ``training\\results\\<lora id>``."""
        files: list[tuple[Path, str]] = []
        samples: list[dict[str, Any]] = []
        comparison = None
        if pair is not None:
            without, with_ = "step-00000.png", f"step-{steps:05d}.png"
            files = [(Path(pair["without"]), without), (Path(pair["with"]), with_)]
            samples = [{"step": 0, "file": without, "s": None}, {"step": steps, "file": with_, "s": None}]
            width, height = picture_part.PAIR_SIZE
            comparison = {"media": "image", "prompt": pair["prompt"],
                          "seed": picture_part.PAIR_SEED, "width": width, "height": height, "frames": None,
                          "without": without, "without_step": 0, "with": with_, "with_step": steps,
                          "made_with": pair.get("model")}  # fmt: skip
        result = {"schema": export.RESULT_SCHEMA, "kind": PICTURE_PART, "lora_id": lora_id, "job_id": live.job_id,
                  "actor_id": live.actor_id, "steps": steps, "loss": [[step, loss] for step, loss in live.losses],
                  "samples": samples, "comparison": comparison, "validation_setup_s": None,
                  "added_s": None if pair is None else pair.get("s"), "model": picture_recipe.BASE_MODEL_LABEL}  # fmt: skip
        export.install_result(Path(self.settings.training_dir), lora_id, result, files)

    def _save_reference(self, live: _Live, lora_id: str, photo_ids: list[str]) -> None:
        """The new LoRA's sidecar (its actor) and reference image, one of the photos it trained on (never
        fails the training)."""
        save = getattr(self.cast, "save_training_reference", None)
        if save is None:
            return
        from i_am_the_director_now.models import layout

        try:
            saved = save(live.actor_id, lora_id, photo_ids, {
                "trained_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "job_id": live.job_id,
                "base_model": recipe.BASE_MODEL_LABEL, "base_video_model": layout.TRAINING_BASE,
                "family": layout.LTX_FAMILY})  # fmt: skip
            _log.info("training job %s: reference image %s", live.job_id, "saved" if saved else "none (no cropped photo)")
        except Exception as exc:  # noqa: BLE001 - the LoRA is good; the Cast asks for a reference image instead
            _log.warning("training job %s: the reference image was not saved: %s", live.job_id, str(exc)[:300])

    def _hand_off(self, live: _Live, hold: Any) -> None:
        """Stop the video model (and klein) and check that what the trainer needs is free (``_needs`` of its part)."""
        from i_am_the_director_now.training import handoff

        before = self._measure()
        try:
            released = self.host.stop_renderer(hold)
        except ProcessStuckError as exc:  # ADR 0031: the video or the image model may still be there
            raise TrainingFailed(words_or_raise(exc)) from None
        after = self._measure()
        live.handoff = {"before": before, "after": after, "freed": handoff.freed(before, after), "released": released}
        self._check_needs(live, after)

    def _check_needs(self, live: _Live, after: dict[str, Any]) -> None:
        """What is free now (``after``) against what this part's trainer needs: card, RAM and commit (#72); its
        figures are kept with the job's stats."""
        from i_am_the_director_now.training import handoff

        vram, host, commit = _needs(live.part)
        live.handoff.update(after=after, need={"vram_free_gib": vram, "host_avail_gib": host,
                                               "commit_avail_gib": commit})  # fmt: skip
        _log.info("training job %s: hand-off %s", live.job_id, json.dumps(live.handoff, default=str))
        short = handoff.shortfall(after, vram, host, commit)
        if short:
            raise TrainingFailed(f"not enough memory for the trainer: {short}")

    def _finish(self, live: _Live, state: str, message: str) -> None:
        live.message = message
        stats = self._stats(live)
        self._set(live, state)
        self.rows.update(live.job_id, {"stats_json": stats})
        _log.info("training job %s %s after %.0f s", live.job_id, state, time.time() - live.started)

    def _stats(self, live: _Live) -> dict[str, Any]:
        losses = live.losses
        stride = max(1, len(losses) // LOSS_POINTS)
        tail = [v for _, v in losses[-50:]]
        return {"phases_s": live.phases, "total_s": round(time.time() - live.started, 1),
                "step_s": round(sum(live.step_times) / len(live.step_times), 3) if live.step_times else None,
                "loss_first": losses[0][1] if losses else None,
                "loss_last50_mean": round(sum(tail) / len(tail), 4) if tail else None,
                "loss_curve": losses[::stride], "memory": live.memory, "handoff": live.handoff,
                "samples": [{k: v for k, v in s.items() if k != "file"} for s in live.samples],
                "validation_setup_s": live.validation_setup_s, "samples_added_s": samples_added_s(live),
                PAGE_MESSAGE: True}  # fmt: skip

    @contextmanager
    def _step(self, live: _Live, args: list[str], **kwargs: Any) -> Iterator[Any]:
        """A step's process: however the block ends (an exit, a cancel, a time limit, an error), it is ended, and
        forgotten only once its exit is confirmed; none starts while one of before may still be there."""
        self._check(live)
        if not self.end_process():
            raise TrainingFailed(STEP_STUCK)
        child = self._spawn(args, **kwargs)
        live.child = child
        try:
            yield child
        finally:
            live.child = None
            self._process.end(child)  # (a cancel may be ending it too: both may)

    def _python(self, live: _Live) -> Path:
        """The training environment's Python. Its check is a step of this job (:meth:`_step`), so a cancel or the app's
        close ends it."""
        from i_am_the_director_now.training import environment

        def log(line: str) -> None:
            _log.info("%s", line)

        if self._environment is not None:
            return self._environment(self.settings, log)

        def check(args: Any, env: dict[str, str]) -> tuple[int, str]:
            return environment.run_check(args, env, child=lambda a, **kw: self._step(live, a, **kw),
                                         cancelled=live.cancel.is_set)  # fmt: skip

        try:
            return default_environment(self.settings, log, check)
        except environment.TrainingEnvironmentError as exc:
            page_errors.log_failure(_log, f"training job {live.job_id}: the training environment", exc)
            raise TrainingFailed(page_errors.page_text(exc, CHECK_FAILED)) from None

    def _phase(self, live: _Live, python: Path, command: str, paths: recipe.Paths, *,
               config: Path | None = None, extra: tuple[str, ...] = (),
               module: str = VIDEO_DRIVER) -> dict[str, Any]:  # fmt: skip
        """Run one driver command to its end, following its events; returns the ``done`` event (train). ``config``:
        the command's input file (default: the trainer's config); ``extra``: arguments after the events file
        (``train``'s loss masks file); ``module``: the driver (the picture LoRA's, W87)."""
        env = child_environment(drop_names=("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "CONDA_PREFIX"),
                                extra={"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})  # fmt: skip
        args = [str(python), "-I", "-m", module, command,
                str(config or paths.config_file), str(paths.events_file), *extra]  # fmt: skip
        Path(self.settings.logs_dir).mkdir(parents=True, exist_ok=True)
        offset = paths.events_file.stat().st_size if paths.events_file.exists() else 0
        live.refused = None
        done: dict[str, Any] = {}
        with self._step(live, args, env=env, cwd=paths.job_dir,
                        log_file=Path(self.settings.logs_dir) / LOG_NAME) as child:  # fmt: skip
            while True:
                try:
                    code = child.wait(self.poll_s)
                except subprocess.TimeoutExpired:
                    code = None
                offset = self._follow(live, paths.events_file, offset, done)
                if code is not None:
                    break
                if live.cancel.is_set():
                    raise _Cancelled()
            child.drain(5.0)
        self._check(live)
        if code != 0:
            refused = next((h for h in live.handoff.get("driver", ()) if not h.get("ok", True)), None)
            if refused is not None:
                raise TrainingFailed(f"not enough memory for the trainer: {refused.get('reason')}")
            if live.refused:
                raise TrainingFailed(live.refused)
            excerpt = crash_excerpt(child.output.lines()).strip().splitlines()
            reason = exception_line(child.output.lines()) or next(
                (line.strip() for line in reversed(excerpt) if line.strip() and not line.startswith(" ")), "no output")
            raise StepStopped(f"the {command} step stopped (exit {describe_exit_code(code)}): {reason[:400]}; "
                              f"see logs\\{LOG_NAME}")  # fmt: skip
        if command == "train" and "checkpoint" not in done:
            raise StepStopped("the trainer ended without a checkpoint; see logs\\" + LOG_NAME)
        return done

    def _follow(self, live: _Live, events: Path, offset: int, done: dict[str, Any]) -> int:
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
            self._on_event(live, event, done)
        self._persist(live)
        return offset + end + 1

    def _on_event(self, live: _Live, event: dict[str, Any], done: dict[str, Any]) -> None:
        kind = event.get("event")
        for key in ("host_avail_gib", "commit_avail_gib"):
            if key in event:
                live.memory[f"min_{key}"] = min(live.memory.get(f"min_{key}", 1e9), float(event[key]))
        for key in ("vram_peak_gib", "vram_reserved_gib"):
            if key in event:
                live.memory[f"max_{key}"] = max(live.memory.get(f"max_{key}", 0.0), float(event[key]))
        if kind == "handoff":
            live.handoff.setdefault("driver", []).append({k: v for k, v in event.items() if k not in ("event", "t")})
        elif kind == "refused":
            live.refused = str(event.get("reason"))
        elif kind == "validation_setup":
            live.validation_setup_s = float(event.get("s") or 0.0)
        elif kind == "sampling":
            live.sampling = int(event.get("step") or 0)
        elif kind == "sample":
            live.sampling = None
            live.samples.append({"step": int(event.get("step") or 0), "file": str(event.get("file")),
                                 "s": float(event.get("s") or 0.0)})  # fmt: skip
        elif kind == "matte":  # one photo's background replaced
            live.matted, live.matte_total = int(event.get("index") or 0), int(event.get("total") or live.matte_total)
        elif kind == "load":  # the video trainer's blocks; the picture trainer's loads count tensors ("done")
            live.step, live.total = int(event.get("blocks", event.get("done", 0))), int(event.get("total", 0))
        elif kind == "phase" and event.get("phase") == "train":
            self._set(live, "training", step=0, total=int(event.get("total") or self.steps))
            live.tracker = health.HealthTracker(live.total)
        elif kind == "step":
            live.step, live.total = int(event["step"]), int(event.get("total") or live.total or self.steps)
            if event.get("loss") is not None:
                value = float(event["loss"])
                if live.tracker is None:
                    live.tracker = health.HealthTracker(live.total)
                live.tracker.add(live.step, value)  # NaN / inf included (the hint says "wrong")
                if math.isfinite(value):
                    live.loss = round(value, 5)
                    live.losses.append((live.step, live.loss))
                else:  # no JSON view, record or result can carry it
                    live.loss = None
            if event.get("step_s") is not None:
                live.step_times.append(float(event["step_s"]))
        elif kind == "done":
            done.update(event)

    def _export(self, live: _Live, done: dict[str, Any], summary: dict[str, Any]) -> str:
        from i_am_the_director_now.models import layout
        from i_am_the_director_now.models.lora import IDENTITY, LoraRejected

        weights = Path(done["checkpoint"])
        training_dir = Path(self.settings.training_dir)
        loras_dir = Path(self.settings.trained_lora_dir)  # overrides\video\ltx-2.5\trained
        # Named after the actor (unique suffix), in one id space with the picture LoRAs (W87).
        lora_id = export.new_lora_id(loras_dir, live.name, also=(Path(self.settings.trained_picture_lora_dir),))
        metadata = export.metadata_for(trigger=live.trigger, actor_id=live.actor_id, job_id=live.job_id,
                                       steps=int(done.get("step") or self.steps), recipe=recipe.recipe_summary(self.steps),
                                       trainer=TRAINER, dataset=summary, base_model=recipe.BASE_MODEL_LABEL,
                                       base_video_model=layout.TRAINING_BASE, family=layout.LTX_FAMILY,
                                       actor_name=live.name)  # fmt: skip
        saving_failed = "the LoRA could not be saved; check that the disk has free space, then train again"
        try:  # #80: the actor's earlier LoRA stays bound and in place until the new one passed its checks
            folder = export.install(loras_dir, live.actor_id, lora_id, weights, metadata, retire=False)
        except (OSError, export.ExportError) as exc:
            page_errors.log_failure(_log, f"training job {live.job_id}: the LoRA was not saved", exc)
            raise TrainingFailed(saving_failed) from None
        try:
            found = self._detect(self.settings, folder)
        except (LoraRejected, OSError) as exc:
            export.withdraw(loras_dir, training_dir, lora_id)
            page_errors.log_failure(_log, f"training job {live.job_id}: the saved LoRA was refused", exc)
            raise TrainingFailed("the saved LoRA did not pass the app's checks; train again") from None
        if found.kind != IDENTITY or found.trigger != live.trigger:
            export.withdraw(loras_dir, training_dir, lora_id)
            raise TrainingFailed(f"the saved LoRA was detected as {found.kind} with trigger {found.trigger!r}")
        had, taken = self._bindings(live.actor_id, "lora_id")
        try:
            export.retire_earlier(loras_dir, live.actor_id, keep=lora_id, had=had, taken=taken)
        except OSError as exc:  # as when the install itself retired them: the new LoRA is withdrawn, nothing bound
            export.withdraw(loras_dir, training_dir, lora_id)
            page_errors.log_failure(_log, f"training job {live.job_id}: the earlier LoRA was not retired", exc)
            raise TrainingFailed(saving_failed) from None
        try:
            self._save_result(live, lora_id, int(done.get("step") or self.steps))
        except (OSError, export.ExportError, ValueError) as exc:  # the LoRA is good; only its result view is missing
            _log.warning("training job %s: the training result was not saved: %s", live.job_id, str(exc)[:300])
        return lora_id

    def _bindings(self, actor_id: str, key: str) -> tuple[str | None, set[str]]:
        """#83: the LoRA the actor is bound to now (``key``: ``lora_id``, or ``image_lora_id`` for the picture LoRA),
        which a new one replaces, and the LoRAs the cast's other actors are bound to now (never retired)."""
        actors = list(self.cast.rows.actors())
        had = next((a.get(key) for a in actors if a["actor_id"] == actor_id), None) or None
        return had, {str(a[key]) for a in actors if a.get(key) and a["actor_id"] != actor_id}

    def _save_result(self, live: _Live, lora_id: str, steps: int) -> None:
        """The loss curve and the result samples into ``training\\results\\<lora id>``."""
        files: list[tuple[Path, str]] = []
        samples = []
        for sample in sorted(live.samples, key=lambda s: s["step"]):
            source = Path(sample["file"])
            if not source.is_file() or any(s["step"] == sample["step"] for s in samples):
                continue
            name = f"step-{sample['step']:05d}{source.suffix.lower()}"
            files.append((source, name))
            samples.append({"step": sample["step"], "file": name, "s": sample["s"]})
        comparison = None
        if len(samples) >= 2 and samples[0]["step"] == 0:
            width, height, frames = recipe.SAMPLE_SIZE
            comparison = {"prompt": recipe.sample_prompt(live.trigger), "seed": recipe.SAMPLE_SEED, "width": width,
                          "height": height, "frames": frames, "without": samples[0]["file"],
                          "without_step": 0, "with": samples[-1]["file"], "with_step": samples[-1]["step"]}  # fmt: skip
        result = {"schema": export.RESULT_SCHEMA, "lora_id": lora_id, "job_id": live.job_id, "actor_id": live.actor_id,
                  "steps": steps, "loss": [[step, loss] for step, loss in live.losses], "samples": samples,
                  "comparison": comparison, "validation_setup_s": live.validation_setup_s,
                  "added_s": samples_added_s(live), "model": recipe.BASE_MODEL_LABEL}  # fmt: skip
        export.install_result(Path(self.settings.training_dir), lora_id, result, files)

    def result_view(self, actor_id: str, lora_id: str | None) -> dict[str, Any] | None:
        """The Cast's view of the training result of ``lora_id`` (the actor's bound LoRA, when one of its own
        trainings made it), with file URLs; None without one."""
        if not lora_id:
            return None
        result = export.read_result(Path(self.settings.training_dir), lora_id)
        if result is None or result.get("actor_id") != actor_id:  # by the result, whatever the LoRA's name
            return None
        training_dir = Path(self.settings.training_dir)

        def url(name: str) -> str:
            # The clip's content tag in its URL (the route serves it immutable only for these bytes): a
            # LoRA id can come back with other samples after a reset or on another install.
            plain = f"/training/results/{lora_id}/{name}"
            path = export.result_file(training_dir, lora_id, name)
            sha = None if path is None else _RESULT_DIGESTS.sha256(path)
            return plain if sha is None else cache_policy.versioned(plain, sha)

        loss = [p for p in result.get("loss") or [] if _finite(p[1]) is not None]  # JSON-safe
        stride = max(1, len(loss) // RESULT_LOSS_POINTS)
        comparison = result.get("comparison")
        if comparison:
            comparison = {**{k: v for k, v in comparison.items() if k not in ("with", "without")},
                          "without_url": url(comparison["without"]), "with_url": url(comparison["with"])}  # fmt: skip
        return {"lora_id": lora_id, "job_id": result.get("job_id"), "steps": result.get("steps"),
                "prepared": self.prepared_view(result.get("job_id")),  # the images it trained on
                "loss": loss[::stride], "samples": [{"step": s["step"], "url": url(s["file"])}
                                                    for s in result.get("samples") or ()],
                "comparison": comparison, "added_s": result.get("added_s"), "model": result.get("model"),
                "kind": result.get("kind") or VIDEO_PART}  # fmt: skip

    def _cleanup(self, job_id: str) -> None:
        job_dir = Path(self.settings.training_jobs_dir) / job_id
        for name in ("precomputed", "out"):
            shutil.rmtree(job_dir / name, ignore_errors=True)


SAMPLING_LABEL = "Rendering a result sample"
BACKGROUNDS_LABEL = "Removing the photos' backgrounds"
MASKS_LABEL = "Finding the person in each photo"  # the loss masks
FACE_MASKS_LABEL = "Finding the face and hair in each photo"  # the loss masks of Face and hair only
FACE_NO_MASKS = ("Face and hair only trains only on the face and hair, and they could not be found ({reason}). Nothing "
                 "was trained, so the outfit was not learned either. Train again, or choose another Photo backgrounds "
                 "setting.")  # fmt: skip
DESCRIBING_LABEL = "Describing what is trained"  # the captions of the prepared images
JOB_ID = re.compile(r"^train_[0-9a-f]{16}$")
RESULT_LOSS_POINTS = 300  # loss points the Cast's curve gets
_RESULT_DIGESTS = cache_policy.FileDigests()  # the samples' content tags for their URLs


def _deleted_in(training_dir: Path, folders: list[Path], *roots: Path) -> tuple[list[str], list[str]]:
    """Delete trained LoRA folders of several trained folders (``roots``: the video and the picture LoRAs'), each
    through its own folder's record (``export.delete_loras``). Returns ``(removed, pending)``."""
    removed: list[str] = []
    pending: list[str] = []
    for root in roots:
        mine = [f for f in folders if Path(f).is_relative_to(root)]
        if mine:
            gone, waiting = export.delete_loras(root, training_dir, mine)
            removed += gone
            pending += waiting
    return removed, pending


def samples_added_s(live: _Live) -> float | None:
    """The training time the result samples added: the prompt caching and every validation."""
    if live.validation_setup_s is None and not live.samples:
        return None
    per_step = {s["step"]: s["s"] for s in live.samples}
    return round((live.validation_setup_s or 0.0) + sum(per_step.values()), 1)


def face_stills(stills: list[dataset.Still], photos: list[dict[str, Any]]
                ) -> tuple[list[dataset.Still], dict[str, list[float]], list[dict[str, Any]]]:  # fmt: skip
    """``face`` before the step (``backgrounds.head_plan``): (the stills that train, each one's head region in crop
    pixels, the photos left out with their reasons)."""
    plans = {p["photo_id"]: backgrounds.head_plan(p) for p in photos}
    kept, heads, left = [], {}, []
    for still in stills:
        plan = plans.get(still.photo_id) or {"reason": backgrounds.NO_FACE, "head_tokens": 0, "head": None}
        if plan["reason"]:
            left.append({"photo_id": still.photo_id, "reason": plan["reason"], "head_tokens": plan["head_tokens"]})
        else:
            kept.append(still)
            heads[still.photo_id] = plan["head"]
    return kept, heads, left


def _todays_caption(still: dataset.Still, used: str, index: int) -> str:
    """The caption a photo keeps when it is not described (see :meth:`TrainingRunner._describe_trained`)."""
    if backgrounds.replaces(used):
        return backgrounds.training_caption(still.caption, used, index)
    if used == backgrounds.FACE:  # the user's: the clothing rule; a draft: as a description
        own = backgrounds.user_face_caption(still.caption) if still.origin == "edited" else ""
        return own or backgrounds.face_caption(still.caption)
    return still.caption


def _masks_summary(images: list[dict[str, Any]], masks_file: Path, rule: dict[str, Any]) -> dict[str, Any]:
    """The loss masks' summary of a job: the file and its SHA-256, the rule, the guarded crops, the masked fractions."""
    fractions = [i["mask"]["fraction"] for i in images]
    return {"file": backgrounds.LOSS_MASKS_FILE, "sha256": dataset._sha256(masks_file), "rule": rule,
            "guarded": [i["photo_id"] for i in images if i["mask"]["guarded"]],
            "person_fraction_mean": round(sum(fractions) / len(fractions), 4),
            "person_fraction_min": min(fractions)}  # fmt: skip


def minutes(steps: int) -> int:
    """The rough duration of a training on the target machine (measured), for the paused note."""
    return max(5, round((steps * recipe.MEASURED_STEP_S + recipe.MEASURED_OVERHEAD_S) / 60))


def picture_minutes(steps: int) -> int:
    """The same for the picture LoRA's part (W87)."""
    return max(1, round((steps * picture_recipe.MEASURED_STEP_S + picture_recipe.MEASURED_OVERHEAD_S) / 60))


def _needs(part: str) -> tuple[float, float, float]:
    """What a part's trainer needs free when it starts (GiB): the card, RAM and commit (#72); its recipe's figures."""
    if part == PICTURE_PART:
        return (picture_recipe.HANDOFF_VRAM_FREE_GIB, picture_recipe.HANDOFF_HOST_FREE_GIB,
                picture_recipe.HANDOFF_COMMIT_FREE_GIB)  # fmt: skip
    return recipe.HANDOFF_VRAM_FREE_GIB, recipe.HANDOFF_HOST_FREE_GIB, recipe.HANDOFF_COMMIT_FREE_GIB


def _check_png(path: Path, size: tuple[int, int]) -> None:
    """A step's picture exists and is a PNG of ``size`` (else :class:`TrainingFailed`)."""
    from PIL import Image

    try:
        with Image.open(path) as image:
            found, kind = image.size, image.format
    except OSError:
        raise TrainingFailed(f"a step left no picture ({Path(path).name})") from None
    if kind != "PNG" or found != tuple(size):
        raise TrainingFailed(f"a step made a {found[0]}x{found[1]} {kind}, not a {size[0]}x{size[1]} PNG")


def _finite(value: Any) -> float | None:
    """``value`` when it is a finite number, else None (a NaN or infinite loss recorded before T2 must
    not break the JSON views)."""
    return value if isinstance(value, (int, float)) and math.isfinite(value) else None


def training_health(live: _Live) -> str | None:
    """The training's health hint (``training/health.py``) while it trains; None in other states."""
    if live.state != "training":
        return None
    return health.EARLY if live.tracker is None else live.tracker.state


def current_name(live: _Live | None) -> str:
    return live.name if live is not None else "an actor"


def shown_message(job: dict[str, Any]) -> str | None:
    """What the page shows of a stored job's ``message``: it as it is, unless the job failed in an earlier build, whose
    message may be technical (see :data:`PAGE_MESSAGE`; a job the app's stop cut off says :data:`INTERRUPTED`)."""
    message = job["message"]
    if job["state"] != "failed" or message in (INTERRUPTED, PICTURE_INTERRUPTED) or \
            (job.get("stats") or {}).get(PAGE_MESSAGE) is True:  # fmt: skip
        return message
    return EARLIER_FAILURE


def _row_view(job: dict[str, Any]) -> dict[str, Any]:
    part = part_of(job.get("recipe"))
    labels = PICTURE_LABELS if part == PICTURE_PART else LABELS
    return {"job_id": job["job_id"], "actor_id": job["actor_id"], "state": job["state"], "label": labels[job["state"]],
            "step": job["step"], "total": job["total"], "loss": _finite(job["loss"]), "health": None, "eta_s": None,
            "elapsed_s": None, "message": shown_message(job), "lora_id": job["lora_id"],
            "running": job["state"] in ACTIVE, "rendering_paused": False, "finished_at": job["finished_at"],
            "part": part, "then": None}  # fmt: skip

