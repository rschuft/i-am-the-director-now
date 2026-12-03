"""Three ways to begin a scene (the Owner's requests of 2026-11-24): Fill, Fit and Generate.

"It might be good to allow 'fill' vs 'fit' approaches as options. Then a vertical photo could be used without zooming,
but the image edit model would need to engage to fill in the blanks." and "There's still one last option which is text
to image where there's no starting upload at all, it just generates."

* **Fill** (the default) is the U4 cut (``media/framing.py``): no job here; ``POST /api/seed`` cuts the upload.
* **Fit** (:data:`FIT`): the whole photo scaled to fit inside the scene, centred (``media/fitting.py``), its original
  pixels in its box exactly. (the project owner's decision, after four outpaint rounds failed their
  predeclared tests: "allow Fit to be set to blurred sides or attempt the outpaint"), the
  empty margins are filled by one of :data:`FIT_MODES`: :data:`BLURRED` (the default before F4, :data:`DEFAULT_FIT_MODE`) a
  darkened, blurred copy of the photo, made at once on the CPU (no model, no GPU, no job thread:
  ``start_compose.blurred_sides``); :data:`OUTPAINT` (experimental, :data:`FIT_CAVEAT`) the installed image-edit model
  paints them, and the photo's original pixels are put back over its box with a narrow seam blend inside the margins
  only (``imagegen/start_compose.py``; S1's method, unchanged); when FLUX.2 [klein] and its outpaint LoRA
  are installed, the green-border path instead (:data:`FIT_GREEN`, :func:`green_choice`: the green canvas, the LoRA,
  the output matched to the photo, the blend band). (the Owner's decision of 2026-11-25: "Outpaint worked
  great for me and should be the default"): on the green path outpaint is the default (:func:`default_fit_mode`),
  labelled :data:`GREEN_LABEL` with :data:`GREEN_CAVEAT`; without it blurred sides stays the default and the earlier
  outpaint stays experimental. The user's last choice is a preference (:data:`FIT_MODE_PREFERENCE_KEY`) and wins
  (:func:`effective_fit_mode`); a request that names none gets :data:`BLURRED`. A photo of the scene's own shape
  needs no margins: it is done at once without the model (an exact fit), in either mode.
* **Generate** (:data:`GENERATE`): the Owner's words become the starting image (FLUX.2 [klein]'s text-to-image), at the edit size (about one megapixel with the scene's shape) and scaled down to
  the scene's.
  Picked cast actors go with it as reference images: per actor its best face picture (``imagegen/sources.py``, chosen
  and scaled to a head-and-shoulders picture; cut out on the studio grey when the Cast's "Actors' photos for Generate"
  says ``cutout`` and BiRefNet verifies, ``imagegen/cutouts.py``), and the prompt says who is in which picture.

The user sees the result before *Start scene*, makes it again with a new seed (*Fill again* / *Generate again*: the
``attempt`` number, :func:`seed_for`), and starts the scene from it (``POST /api/seed`` with ``start_image``: the
result becomes the scene's normalized upload, its first frame, and its record is kept with the scene).

**The GPU** (the image job's mechanism, ``imagegen/jobs.py``): one job at a time, never beside a training (the
runtime's ``training_busy_reason`` covers both); new renders are refused and the LTX worker stopped (the GPU hand-off,
``SceneRuntime.stop_renderer``: whatever was on the GPU lane before has ended, then klein is released and the worker
stopped) while the image driver's windowless child runs (``imagegen/driver.py render``, torch limited to leave the
headroom free), then rendering resumed, whatever the outcome; the worker is not started again (the next video job starts
it, W18). Cancel kills the child. The keyframe edits' resident klein (``imagegen/still.py``) is not used: it is kept for
the edits that follow, and a starting image's job holds the GPU alone. Both load klein by the same rule when nothing else
is on the card (``still.exclusive_mode``, ADR 0031).

**Which model** (the U5 picks and fallback chain, ``detect.ImageModels.choose``): the user's image-model pick when it
is installed, else the first found (``detect.ImageModels.ranked_models``). Without a usable model the mode is unavailable, with
the reason. Each mode takes the model's LoRAs that are on for it (``detect.default_use``: by default Fit takes no LoRA
that changes the look; Generate takes the user's own LoRAs), at the family's recipe (``recipe.sampling``). W87:
Generate also fuses its actors' picture LoRAs after them (``actor_loras``; Fit none), their triggers put in the prompt.
The record lists each LoRA applied and each one skipped, why.

**Files**: ``<media root>\\start-images\\<job id>\\`` (inputs, ``job.json``, events, the model's output and the
result ``image.png``). Only the latest finished result is kept (a new result replaces it, a failed or cancelled job
keeps it); a result is removed when a scene starts from it, and the whole folder when the app starts again. W86 (ADR
0033, ruling C4): a job started with ``keep`` (a starting picture of the panel) hands its finished picture to it before
it says it is done (the runtime keeps it as the next new scene's starting picture), and is then no result here.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from PIL import Image

from i_am_the_director_now import page_errors
from i_am_the_director_now.childproc import ManagedChild, StepProcess
from i_am_the_director_now.domain.coordinator import AppStopping
from i_am_the_director_now.domain.user_error import UserError, words_or_raise
from i_am_the_director_now.host_memory import ran_out
from i_am_the_director_now.imagegen import actor_loras, cutouts, detect, jobs, recipe, sources, start_compose
from i_am_the_director_now.imagegen import start_prompts
from i_am_the_director_now.imagegen.still import (
    HOST_RAN_OUT, edit_size, host_busy_text, loads_in_parts, vram_busy_text,
)  # fmt: skip
from i_am_the_director_now.inference import vram_cap
from i_am_the_director_now.media.anchors import PictureRejected
from i_am_the_director_now.media.fitting import FitBox
from i_am_the_director_now.media.trees import remove_tree

_log = logging.getLogger("i_am_the_director_now.imagegen.start")

FILL, FIT, GENERATE = "fill", "fit", "generate"
MODES = (FILL, FIT, GENERATE)
JOB_MODES = (FIT, GENERATE)
MODE_LABELS = {FILL: "Fill", FIT: "Fit", GENERATE: "Generate"}
RECIPE_ID = "iatdn-start-image-v1"
# How Fit fills the margins (see the module). S1's outpaint path did not pass its predeclared tests (S1,
# S1b, F1, F1b; 6 of 6 seams again in F3): it is offered, as the experimental choice marked with its result
# (FIT_CAVEAT), when the green-border LoRA path is not installed. The green-border path with the tone
# match passed (no seam in 6 of 6, F3b) and is Fit's outpaint when installed. Per the
# Owner's decision of 2026-11-25, after using it: "Outpaint worked great for me and should be the default"): when Fit's
# outpaint takes the green path it is the default (GREEN_FIT_MODE, :func:`default_fit_mode`), labelled "Outpaint"
# (GREEN_LABEL) with a short note (GREEN_CAVEAT); without it the earlier path stays "Outpaint (experimental)" with
# FIT_CAVEAT and blurred sides stays the default (DEFAULT_FIT_MODE: the earlier path is nobody's default).
BLURRED, OUTPAINT = "blurred", "outpaint"
FIT_MODES = (BLURRED, OUTPAINT)
DEFAULT_FIT_MODE = BLURRED  # without the green path, and for a request that names no Fit mode (older pages)
GREEN_FIT_MODE = OUTPAINT  # the default when Fit's outpaint takes the green path
FIT_MODE_LABELS = {BLURRED: "Blurred sides", OUTPAINT: "Outpaint (experimental)"}
GREEN_LABEL = "Outpaint"  # Fit's outpaint on the green path
FIT_MODE_PREFERENCE_KEY = "start_fit_mode"
FIT_CAVEAT = ("Experimental: in its tests the edge between the photo and the painted sides showed in 4 of 4 pictures "
              "with the image model (6 of 6 again in a later test), also when the model repainted only the sides "
              "(the photo's own pixels were kept exactly), and no later variant passed, a dedicated outpainting LoRA "
              "included (3 of 6). Blurred sides is the reliable option.")  # fmt: skip
GREEN_CAVEAT = "If the sides look wrong, try Blurred sides."
# Generate with actors passed S1b's test with the reworded prompt file (the actor once in 4 of 4, identity S >= T in
# 4 of 4): no caveat (None; the panel shows one only when this names one).
ACTORS_CAVEAT: str | None = None
# Fit's outpaint with fal's green-border outpainting LoRA for FLUX.2 [klein] (``detect.OUTPAINT``,
# ``recipe.OUTPAINT_*``): the photo on a pure-green canvas (``start_compose.green_canvas``), the klein edit pipeline with
# the LoRA fused at the card's scale, its instance prompt, the family's steps; margins wider than
# FIT_GREEN_MAX_MARGIN grown in passes (``start_compose.outpaint_passes``; None: one pass); the blend-band composite
# (FIT_GREEN_BLEND_PX canvas pixels). FIT_GREEN: whether Fit's outpaint takes this path when the LoRA and its klein
# model are installed (else S1's edit path, unchanged); set by F3's predeclared measurement. A runner can switch it on
# (``fit_green``), as the measurement does. F3's result: no arm passed (a visible seam in 3 of 6 pictures with one pass and with passes of at most 25 %; the LoRA
# re-tones the photo, so the restored photo shows as a sky-tone column). F3b: with the
# output matched to the photo first (FIT_GREEN_TONE "global", the winner; "lowfreq" passed too) one pass showed no
# seam in 6 of 6: the green path is on, one pass (the stepped path is not used).
FIT_GREEN = True
FIT_GREEN_MAX_MARGIN: float | None = None
# The model's output matched to the photo before it is restored (``start_compose.tone_match``: None,
# "global" or "lowfreq"); set by F3b's predeclared rule.
FIT_GREEN_TONE: str | None = start_compose.GLOBAL
FIT_GREEN_BLEND_PX = 64
_UNSET: Any = object()
BASE_SEED = 20261124
REDO_STRIDE = 7919
MAX_ATTEMPT = 9999
MAX_ACTORS = 4  # cast actors sent to Generate (one picture each)
ROOT_DIR = "start-images"
RESULT_FILE = "image.png"
SOURCE_FILE = "source.png"

STATES = ("queued", "preparing", "pausing", "cutting", "loading", "rendering", "composing", "done", "failed",
          "cancelled")  # fmt: skip
TERMINAL = ("done", "failed", "cancelled")
ACTIVE = tuple(s for s in STATES if s not in TERMINAL)
LABELS = {
    "queued": "Queued",
    "preparing": "Preparing",
    "pausing": "Pausing rendering",
    "cutting": "Cutting out the actors' photos",
    "loading": "Loading the image model",
    "rendering": "Making the picture",
    "composing": "Putting the photo back in",
    "done": "Done",
    "failed": "Failed",
    "cancelled": "Cancelled",
}
# W51: the picture is made with the image model offloaded (W54: its layers brought to the GPU one at a time): slower. The
# label names the fact: a card too small for the whole model, or (a larger card) too little of it free now.
SLOW_LABELS = {"small": "Making the picture (this card is small, so it takes longer)",
               "busy": "Making the picture (other programs use the graphics card's memory, so it takes longer)",
               "unread": "Making the picture (the graphics card's free memory could not be read, so it takes longer)"}
PAUSED_NOTE = "Rendering is paused while the starting image is made; it resumes when the picture is done."
INTERRUPTED = "Interrupted: the app stopped while the starting image was made."
NO_IMAGE_MODEL = (f"No image model is installed: making the picture asks to download one ({detect.KLEIN_LABEL}); your "
                  f"own image-edit model (a diffusers folder) goes in {detect.OWN_IMAGE_MODEL_PLACE}")  # fmt: skip
NO_CUTOUT = ("The actors' photos are set to be cut out, but the background-removal model (BiRefNet) is not installed: "
             "press Generate again to download it, or choose Original photos in the Cast.")  # fmt: skip
KLEIN_MODEL = "flux2-klein-4b"  # W16: what Generate and Fit's outpaint download (models/downloads.py)
OUTPAINT_MODEL = "flux2-klein-4b-outpaint"
CUTOUT_MODEL = "birefnet"


def out_of_memory_text(mode: str, total_gib: float) -> str:
    """W48b2: the plain failure when the image model ran out of the graphics card's memory, with what to do instead
    (Fit has a mode that needs no model; Generate's picture can be uploaded)."""
    from i_am_the_director_now.imagegen.still import gb

    card = f"The graphics card ({gb(total_gib)} GB) " if total_gib > 0 else "The graphics card "
    if mode == FIT:
        return (f"{card}ran out of memory while the image model filled the sides. Choose "
                f"{FIT_MODE_LABELS[BLURRED]} instead.")  # fmt: skip
    return f"{card}ran out of memory while the image model made the picture. Upload a starting image instead."


class StartRejected(UserError, ValueError):
    """A starting-image job cannot start, or a result cannot be used (nothing changed); the message is user-facing."""


def seed_for(mode: str, attempt: int = 0) -> int:
    """The seed of a mode's ``attempt`` (0: the first picture; each *again* adds one)."""
    return (BASE_SEED + JOB_MODES.index(mode) + REDO_STRIDE * int(attempt)) % 2**31


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@dataclass
class _Live:
    job_id: str
    mode: str
    size: tuple[int, int]
    attempt: int
    folder: Path
    text: str | None = None
    actors: tuple[str, ...] = ()
    fit: FitBox | None = None
    fit_mode: str | None = None  # Fit's BLURRED or OUTPAINT (None for Generate)
    source_sha256: str | None = None
    state: str = "queued"
    step: int | None = None
    steps: int | None = None
    message: str | None = None
    model: dict[str, Any] | None = None
    started: float = field(default_factory=time.time)
    perf: float = field(default_factory=time.perf_counter)
    child: Any = None
    cancel: threading.Event = field(default_factory=threading.Event)
    record: dict[str, Any] = field(default_factory=dict)
    load_s: float | None = None
    render_s: float | None = None
    memory: dict[str, float] = field(default_factory=dict)
    cut_done: int | None = None
    cut_total: int | None = None
    picked: list[tuple[sources.SourcePhoto, Path]] = field(default_factory=list)  # Generate: (photo, its picture)
    sources_plan: dict[str, Any] | None = None
    cut_model: Any = None
    out_of_memory: float | None = None  # W48b2: the image model ran out of the card's memory (its GiB; 0.0 unknown)
    slow: str | None = None  # W51: offloaded on a "small" card, a "busy" or an "unread" one (SLOW_LABELS); None: whole
    retention: str | None = None  # W58: how the offloaded model keeps its text encoder (full | lean); None: whole
    host_ran_out: bool = False  # the image model's process said that the computer ran out of memory
    host_short: dict[str, Any] | None = None  # W51: an offloaded load found too little host RAM (its figures)
    card_short: float | None = None  # ADR 0031: not even an offloaded load fitted the card (its free GiB)
    keep: Callable[[Any], Any] | None = None  # W86 (C4): who keeps the finished picture (it is then no result here)
    kept: dict[str, Any] | None = None  # W86: what the keeper made of it (an end picture's draft view; the job's ``kept``)


@dataclass(frozen=True)
class Result:
    job_id: str
    mode: str
    size: tuple[int, int]
    path: Path
    record: dict[str, Any]

    def view(self) -> dict[str, Any]:
        r = self.record
        return {"job_id": self.job_id, "mode": self.mode, "url": f"/api/seed/start-image/{self.job_id}/{RESULT_FILE}",
                "size": list(self.size), "attempt": r.get("attempt"), "seed": r.get("seed"),
                "model": r.get("model"), "prompt": r.get("prompt"), "text": r.get("text"),
                "actors": [a.get("actor_id") for a in r.get("actors") or []], "box": r.get("box"),
                "exact": bool(r.get("exact")), "fit_mode": r.get("fit_mode"), "notes": r.get("selection_notes") or [],
                "sources_mode": r.get("sources_mode"), "sources_reason": r.get("sources_reason"),
                "sha256": r.get("sha256")}  # fmt: skip


def default_fit_mode(green: bool) -> str:
    """Fit's mode when the user has chosen none (the Owner's decision of 2026-11-25: "Outpaint worked
    great for me and should be the default"): :data:`GREEN_FIT_MODE` (outpaint) when Fit's outpaint takes the
    green-border path (``green``: FLUX.2 [klein] and its outpaint LoRA installed and :data:`FIT_GREEN`,
    :func:`green_choice`), else :data:`DEFAULT_FIT_MODE` (blurred sides: the earlier outpaint path failed its tests)."""
    return GREEN_FIT_MODE if green else DEFAULT_FIT_MODE


def effective_fit_mode(stored: Any, green: bool) -> str:
    """The Fit mode in use: the user's stored choice (the preference :data:`FIT_MODE_PREFERENCE_KEY`, their last choice)
    when it is one of :data:`FIT_MODES`, else :func:`default_fit_mode` (nothing stored is migrated)."""
    return stored if stored in FIT_MODES else default_fit_mode(green)


def green_choice(found: detect.ImageModels, picks: dict[str, str]) -> detect.Chosen | None:
    """What Fit's green-border outpaint uses, or None when no FLUX.2 [klein] model with an outpaint LoRA is
    installed: the user's picked image model when it is such a klein model, else the first found; its LoRAs that are
    on for Fit (``detect.default_use``: by default none of the look-changing ones) and its first outpaint LoRA."""
    able = [m for m in found.ranked_models() if found.outpaint_loras(m)]
    if not able:
        return None
    wanted = picks.get(detect.IMAGE_MODEL_PICK)
    model = next((m for m in able if m.id == wanted), able[0])
    chosen = found.choose({**picks, detect.IMAGE_MODEL_PICK: model.id}, detect.FIT)
    if chosen is None or chosen.model.id != model.id:
        return None
    lora = detect.with_app_strength(found.outpaint_loras(model)[0], picks)  # W12: a strength set in the app wins
    assert lora is not None
    notes = list(chosen.notes)
    if wanted is not None and wanted != model.id:
        notes.append(f"Fit's outpaint uses {model.id} with its outpaint LoRA {lora.id} (the picked image model "
                     f"{wanted} has none)")  # fmt: skip
    skipped = tuple((i, w) for i, w in chosen.skipped if i != lora.id)
    return replace(chosen, outpaint=lora, notes=tuple(notes), skipped=skipped)


def choose_for(found: detect.ImageModels, mode: str, picks: dict[str, str],
               green: bool | None = None) -> tuple[detect.Chosen | None, list[str], str | None]:  # fmt: skip
    """(what ``mode`` uses, notes, why nothing) of the installed image models under the user's picks (see the
    module; also for Settings > Models, which shows what each use takes). ``green`` (default
    :data:`FIT_GREEN`): Fit's outpaint takes the green-border LoRA path when it is installed (:func:`green_choice`)."""
    if mode == FIT:
        if FIT_GREEN if green is None else green:
            chosen = green_choice(found, picks)
            if chosen is not None:
                return chosen, list(chosen.notes), None
    elif mode != GENERATE:
        raise ValueError(mode)
    chosen = found.choose(picks, detect.FIT if mode == FIT else detect.GENERATE)
    return chosen, list(chosen.notes) if chosen else [], None if chosen else NO_IMAGE_MODEL


class StartImageRunner:
    """The Fit and Generate jobs (see the module). ``host``: the runtime (``jobs.ImageJobHost``); ``actors``: the
    cast's names and cropped photos (``sources.ActorPhotos``; None: Generate takes no actors); ``store``: the app's
    preferences (the image picks, the actors' photos setting)."""

    def __init__(self, settings: Any, host: Any, *, root: Path, actors: Any = None,
                 spawn: Callable[..., Any] = ManagedChild, scan: Callable[[Any], detect.ImageModels] | None = None,
                 python: Path | None = None, poll_s: float = 0.5, store: Any = None,
                 cutout_model: Callable[[Any], Any] = jobs.default_cutout_model,
                 cutout_installed: Callable[[Any], bool] = jobs.default_cutout_installed,
                 fit_green: bool | None = None, fit_green_max_margin: Any = _UNSET,
                 fit_green_blend_px: int | None = None, fit_green_tone: Any = _UNSET) -> None:  # fmt: skip
        self.settings = settings
        self.fit_green_tone = FIT_GREEN_TONE if fit_green_tone is _UNSET else fit_green_tone
        if self.fit_green_tone is not None and self.fit_green_tone not in start_compose.TONE_MODES:
            raise ValueError(f"no tone match {self.fit_green_tone!r}")
        self.fit_green = FIT_GREEN if fit_green is None else bool(fit_green)
        self.fit_green_max_margin = FIT_GREEN_MAX_MARGIN if fit_green_max_margin is _UNSET else fit_green_max_margin
        if self.fit_green_max_margin is not None and not 0 < float(self.fit_green_max_margin) < 0.5:
            raise ValueError("the outpaint's largest margin per pass is between 0 and 0.5")
        self.fit_green_blend_px = FIT_GREEN_BLEND_PX if fit_green_blend_px is None else int(fit_green_blend_px)
        if self.fit_green_blend_px < 0:
            raise ValueError("the blend band is not negative")
        self.host = host
        self.root = Path(root)
        self.actors = actors
        self._spawn = spawn
        self._scan = scan or detect.installed
        self._python = python
        self.poll_s = poll_s
        self._store = store
        self._preferences: dict[str, Any] = {}
        self._cutout_model = cutout_model
        self._cutout_installed = cutout_installed
        self._lock = threading.RLock()
        self._live: _Live | None = None
        self._last: dict[str, Any] | None = None
        self._result: Result | None = None
        self._thread: threading.Thread | None = None
        self._closed = False
        self._process = StepProcess("the image model's")  # of an ended step, while its exit is not confirmed
        remove_tree(self.root, root=self.root.parent)  # a previous launch's previews (never a scene's media)

    # -- lifecycle -------------------------------------------------------------------------------

    @property
    def running(self) -> bool:
        return self._live is not None  # no lock: the GPU owner reads it while the other runner holds its own

    def close(self, timeout_s: float = 30.0) -> None:
        with self._lock:
            self._closed = True
            live = self._live
        if live is not None:
            live.message = INTERRUPTED
            self._cancel(live)
        if self._thread is not None:
            self._thread.join(timeout_s)

    def cancel(self) -> dict[str, Any] | None:
        with self._lock:
            live = self._live
        if live is None:
            return None
        live.message = "Cancelled."
        self._cancel(live)
        return self.job_view(live)

    @staticmethod
    def _cancel(live: _Live) -> None:
        live.cancel.set()
        child = live.child
        if child is not None:
            try:
                child.terminate_tree()
            except Exception:  # noqa: BLE001 - the run loop notices the exit either way
                pass

    def end_child(self, child: Any) -> None:
        """A step's child is over: end it, and keep it when its exit is not confirmed. Never raises."""
        self._process.end(child)

    def end_process(self) -> bool:
        """Whether no image child of an ended step is left, after one more bounded attempt to end one that is (the
        running step's is not meant). Until then no model loads (``GpuOwner``, and :func:`jobs.run_driver`)."""
        return self._process.gone()

    # -- what is installed ---------------------------------------------------------------------------

    def _stored(self) -> dict[str, Any]:
        return self._store.load_preferences() if self._store is not None else self._preferences

    def models_needed(self, mode: str, fit_mode: str | None = None, actors: Sequence[str] = ()) -> tuple[str, ...]:
        """W16: the models ``mode`` needs that are not installed: Generate FLUX.2 [klein] (the one model that makes a
        picture from words) and, with actors whose photos are set to be cut out, BiRefNet; Fit's outpaint klein and
        its outpaint LoRA (the green-border path); Fit's blurred sides none."""
        found = self._scan(self.settings)
        picks = jobs.image_picks(self._stored())
        names: list[str] = []
        if mode == FIT:
            if (BLURRED if fit_mode is None else fit_mode) != OUTPAINT:
                return ()
            if self.fit_green:
                if green_choice(found, picks) is None:
                    if not found.models:
                        names.append(KLEIN_MODEL)
                    names.append(OUTPAINT_MODEL)  # counted only when its file is missing
            elif choose_for(found, FIT, picks, False)[0] is None:
                names.append(KLEIN_MODEL)
            return tuple(names)
        if mode != GENERATE:
            return ()
        if choose_for(found, GENERATE, picks)[0] is None:
            names.append(KLEIN_MODEL)
        mode_set = cutouts.normalized_mode(self._stored().get(cutouts.PREFERENCE_KEY))
        if actors and mode_set == cutouts.CUTOUT and self._cutout_model(self.settings).path is None:
            names.append(CUTOUT_MODEL)
        return tuple(names)

    def choose(self, mode: str) -> tuple[detect.Chosen | None, list[str], str | None]:
        """(what ``mode`` uses, notes, why nothing) under the user's picks (see the module)."""
        return choose_for(self._scan(self.settings), mode, jobs.image_picks(self._stored()), self.fit_green)

    def _choices(self) -> dict[str, dict[str, Any]]:
        """Per model-using choice (Fit's outpaint, Generate): available or why not, the model, the notes."""
        out = {}
        for mode in JOB_MODES:
            try:
                chosen, notes, why = self.choose(mode)
            except Exception as exc:  # noqa: BLE001 - display only
                _log.warning("image models not read: %s: %s", type(exc).__name__, exc)
                chosen, notes, why = None, [], "the image models could not be read (the log has the details)"
            model = None
            if chosen is not None:
                m = chosen.model
                model = {"id": m.id, "family": m.family, "label": detect.FAMILIES[m.family].label}
            # W16: not installed, but making the picture asks to download its model first (the page lets it be pressed).
            download = chosen is None and why != "the image models could not be read (the log has the details)"
            out[mode] = {"available": chosen is not None, "note": why, "model": model, "notes": notes,
                         "green": chosen is not None and chosen.outpaint is not None, "download": download}  # fmt: skip
        return out

    def modes_view(self, choices: dict[str, dict[str, Any]] | None = None) -> list[dict[str, Any]]:
        """Fill, Fit and Generate. Fit is always available (its default, blurred sides, needs no model);
        what its outpaint uses is in :meth:`fit_modes_view`."""
        choices = choices if choices is not None else self._choices()
        return [{"id": FILL, "label": MODE_LABELS[FILL], "available": True, "note": None, "model": None, "notes": []},
                {"id": FIT, "label": MODE_LABELS[FIT], "available": True, "note": None, "model": None, "notes": [],
                 "caveat": None},
                {"id": GENERATE, "label": MODE_LABELS[GENERATE], **choices[GENERATE], "caveat": None}]  # fmt: skip

    def fit_modes_view(self, choices: dict[str, dict[str, Any]] | None = None) -> list[dict[str, Any]]:
        """Fit's two ways to fill the sides: blurred sides (always) and outpaint (with an image model). On
        the green path outpaint is labelled :data:`GREEN_LABEL` with :data:`GREEN_CAVEAT`; on the earlier
        path it stays experimental (:data:`FIT_CAVEAT`)."""
        choices = choices if choices is not None else self._choices()
        green = bool(choices[FIT].get("green"))
        return [{"id": BLURRED, "label": FIT_MODE_LABELS[BLURRED], "available": True, "note": None, "model": None,
                 "notes": [], "caveat": None},
                {"id": OUTPAINT, **choices[FIT], "label": GREEN_LABEL if green else FIT_MODE_LABELS[OUTPAINT],
                 "caveat": GREEN_CAVEAT if green else FIT_CAVEAT}]  # fmt: skip

    def fit_mode(self, choices: dict[str, dict[str, Any]] | None = None) -> str:
        """The Fit mode in use (:func:`effective_fit_mode`): the user's last choice when one is stored, else outpaint
        when Fit's outpaint takes the green path and blurred sides when not."""
        choices = choices if choices is not None else self._choices()
        return effective_fit_mode(self._stored().get(FIT_MODE_PREFERENCE_KEY), bool(choices[FIT].get("green")))

    def set_fit_mode(self, mode: str) -> dict[str, Any]:
        """Keep ``mode`` as the user's Fit mode (a preference, so it outlives the launch); the view."""
        if mode not in FIT_MODES:
            raise StartRejected(f"Fit fills the sides by {' or '.join(FIT_MODES)}")
        if self._store is not None:
            self._store.save_preferences({FIT_MODE_PREFERENCE_KEY: mode})
        else:
            self._preferences[FIT_MODE_PREFERENCE_KEY] = mode
        return self.view()

    def photos_view(self) -> dict[str, Any]:
        """The Cast's "Actors' photos for Generate": the setting, its choices and whether BiRefNet looks installed."""
        return cutouts.photos_view(self._stored(), self._cutout_installed(self.settings))

    def set_photos_mode(self, mode: str) -> dict[str, Any]:
        """Keep ``mode`` (``cutouts.MODES``) as what Generate sends of the actors' photos (a preference)."""
        if mode not in cutouts.MODES:
            raise StartRejected(f"the actors' photos are one of {', '.join(cutouts.MODES)}")
        if self._store is not None:
            self._store.save_preferences({cutouts.PREFERENCE_KEY: mode})
        else:
            self._preferences[cutouts.PREFERENCE_KEY] = mode
        return self.photos_view()

    # -- views ---------------------------------------------------------------------------------

    def job_view(self, live: _Live | None = None) -> dict[str, Any]:
        live = live or self._live
        assert live is not None
        fraction = None
        if live.state == "rendering" and live.steps:
            fraction = round(min(1.0, (live.step or 0) / live.steps), 3)
        label = SLOW_LABELS[live.slow] if live.slow and live.state == "rendering" else LABELS[live.state]
        return {"job_id": live.job_id, "mode": live.mode, "state": live.state, "label": label,
                "attempt": live.attempt, "seed": seed_for(live.mode, live.attempt), "step": live.step,
                "steps": live.steps, "fraction": fraction, "message": live.message,
                "model": None if live.model is None else {k: live.model.get(k) for k in ("id", "family", "revision")},
                "elapsed_s": round(time.time() - live.started, 1), "running": live.state in ACTIVE,
                "rendering_paused": live.state in ACTIVE and live.state not in ("queued", "preparing"),
                "cut_done": live.cut_done, "cut_total": live.cut_total, "size": list(live.size),
                "fit_mode": live.fit_mode, "kept": live.kept}  # fmt: skip

    def view(self) -> dict[str, Any]:
        """The modes (available or why not), the running job, the last job of this launch and the latest result."""
        with self._lock:
            live, last, result = self._live, self._last, self._result
        current = self.job_view(live) if live is not None else None
        choices = self._choices()
        return {"modes": self.modes_view(choices), "fit_modes": self.fit_modes_view(choices),
                "fit_mode": self.fit_mode(choices), "running": current if current and current["running"] else None,
                "last": current or last, "result": None if result is None else result.view(),
                "paused_note": PAUSED_NOTE if current and current["rendering_paused"] else None,
                "max_actors": MAX_ACTORS, "max_text_chars": start_prompts.MAX_TEXT_CHARS,
                "actors_caveat": ACTORS_CAVEAT}  # fmt: skip

    def result_file(self, job_id: str) -> Path | None:
        with self._lock:
            result = self._result
        if result is None or result.job_id != job_id or not result.path.is_file():
            return None
        return result.path

    def take(self, job_id: str, size: tuple[int, int]) -> tuple[Path, dict[str, Any]]:
        """The finished result ``job_id`` for a scene of ``size`` (raises :class:`StartRejected`)."""
        with self._lock:
            result = self._result
            if self._live is not None:
                raise StartRejected("the starting image is being made; start the scene when it is done")
        if result is None or result.job_id != job_id or not result.path.is_file():
            raise StartRejected("that starting image is not here any more: make it again")
        if tuple(result.size) != tuple(size):
            raise StartRejected(f"that starting image was made for {result.size[0]}x{result.size[1]}; the scene size "
                                f"is now {size[0]}x{size[1]}: make it again")  # fmt: skip
        if _sha(result.path) != result.record.get("sha256"):
            raise StartRejected("that starting image changed on disk: make it again")
        return result.path, dict(result.record)

    def discard(self, job_id: str) -> bool:
        """Remove a result once a scene started from it, or when the user closes the starting-image panel without
        using it (W7: it no longer waits for the next launch); False when ``job_id`` is not the result shown."""
        with self._lock:
            if self._result is not None and self._result.job_id == job_id:
                remove_tree(self._result.path.parent, root=self.root)
                self._result = None
                return True
        return False

    def forget_cleared(self) -> None:
        """Settings > Storage cleared the previews (W7): the result whose file is gone is no longer offered."""
        with self._lock:
            if self._result is not None and not self._result.path.is_file():
                self._result = None

    # -- commands ------------------------------------------------------------------------------

    def start(self, mode: str, *, size: tuple[int, int], image: Path | None = None, text: str | None = None,
              actors: Sequence[str] = (), attempt: int = 0, fit_mode: str | None = None,
              keep: Callable[[Result], Any] | None = None) -> dict[str, Any]:  # fmt: skip
        """Make a starting image (raises :class:`StartRejected`, ``KeyError`` for an unknown actor). ``image``: Fit's
        photo (read before this returns); ``text`` and ``actors``: Generate's words and cast; ``attempt``: 0 for the
        first picture, one more for each *again* (the seed); ``fit_mode``: how Fit fills the sides, one of
        :data:`FIT_MODES` (None: :data:`BLURRED`, made at once without a model). ``keep`` (W86): called with the
        finished result before the job says it is done; once it returned, the result is no longer this runner's (it
        raised: the result stays here, as before)."""
        if mode not in JOB_MODES:
            raise StartRejected(f"a starting image is made by {' or '.join(JOB_MODES)} ({FILL} needs no job)")
        if isinstance(attempt, bool) or not isinstance(attempt, int) or not 0 <= attempt <= MAX_ATTEMPT:
            raise StartRejected(f"the attempt is a whole number from 0 to {MAX_ATTEMPT}")
        actors = tuple(actors)
        if mode == FIT:
            if image is None or text is not None or actors:
                raise StartRejected("Fit takes the photo alone")
            fit_mode = BLURRED if fit_mode is None else fit_mode
            if fit_mode not in FIT_MODES:
                raise StartRejected(f"Fit fills the sides by {' or '.join(FIT_MODES)}")
        else:
            if fit_mode is not None:
                raise StartRejected("Generate makes the whole picture; it takes no Fit mode")
            if image is not None:
                raise StartRejected("Generate makes the picture from words; it takes no photo")
            try:
                text = start_prompts.text_of(text)
            except start_prompts.TextRejected as exc:
                raise StartRejected(words_or_raise(exc)) from None
            if len(set(actors)) != len(actors):
                raise StartRejected("an actor appears once")
            if len(actors) > MAX_ACTORS:
                raise StartRejected(f"Generate takes at most {MAX_ACTORS} actors")
            if actors and self.actors is None:
                raise StartRejected("the cast is not available in this runtime")
        with self._lock:
            if self._closed:
                raise StartRejected("the app is stopping")
            if self._live is not None:
                raise StartRejected("a starting image is being made already; one at a time")
            if mode == GENERATE:
                for actor_id in actors:
                    name = self.actors.actor_name(actor_id)  # KeyError: no such actor
                    if not self._actor_sources(actor_id):
                        raise StartRejected(f"{name} has no cropped photo yet: add one in the Cast first (or a reference "
                                            "image for their LoRA)")  # fmt: skip
            live = _Live(f"start_{uuid.uuid4().hex[:16]}", mode, tuple(size), attempt, Path(), text, actors, keep=keep)
            live.folder = self.root / live.job_id
            made_now = False
            if mode == FIT:
                live.fit_mode = fit_mode
                self._read_photo(live, Path(image))  # raises StartRejected for an unusable photo
                if live.fit is not None and live.fit.exact:
                    self._exact_fit(live)
                    made_now = True
                elif fit_mode == BLURRED:
                    self._blurred_fit(live)
                    made_now = True
            if not made_now:
                chosen, _notes, why = self.choose(mode)
                if chosen is None:
                    remove_tree(live.folder, root=self.root)
                    raise StartRejected(why or NO_IMAGE_MODEL)
                busy = self.host.training_busy_reason()
                if busy:
                    remove_tree(live.folder, root=self.root)
                    raise StartRejected(busy)
                self._live = live
                accepted = self.job_view(live)  # as accepted (the thread moves on at once)
                self._thread = threading.Thread(target=self._run, args=(live,), name="start-image", daemon=True)
                self._thread.start()
                _log.info("start image job %s started (%s)", live.job_id, mode)
                return accepted
        # Made at once, without a model: kept (outside this runner's lock: the keeper takes the runtime's), then done.
        self._kept(live)
        with self._lock:
            self._last = self.job_view(live)
            return self._last

    def _kept(self, live: _Live) -> None:
        """W86 (C4): the finished result goes to ``live.keep`` (the runtime keeps it as the next new scene's starting
        picture), and is then no longer this runner's result. A keeper that fails leaves it here, as before."""
        if live.keep is None:
            return
        with self._lock:
            result = self._result
        if result is None or result.job_id != live.job_id:
            return
        try:
            kept = live.keep(result)
            live.kept = kept if isinstance(kept, dict) else None
        except Exception as exc:  # noqa: BLE001 - the picture stays the runner's result (the panel shows it as before)
            _log.warning("start image job %s: the picture was not kept: %s: %s", live.job_id, type(exc).__name__, exc)
            return
        self.discard(live.job_id)

    def _read_photo(self, live: _Live, image: Path) -> None:
        try:
            decoded = start_compose.decoded(image)
        except PictureRejected as exc:
            raise StartRejected(f"unusable image: {words_or_raise(exc)}") from None
        live.source_sha256 = _sha(image)
        live.fit = start_compose.fitted(decoded, *live.size)
        start_compose.save_png(decoded, live.folder / SOURCE_FILE)

    def _exact_fit(self, live: _Live) -> None:
        """A photo of the scene's own shape: its pixels are the first frame; no margins, no model, no GPU."""
        assert live.fit is not None
        with Image.open(live.folder / SOURCE_FILE) as opened:
            original = start_compose.original_pixels(opened.convert("RGB"), live.fit)
        path = start_compose.save_png(original, live.folder / RESULT_FILE)
        live.record = {"mode": FIT, "reason": FIT, "recipe": RECIPE_ID, **live.fit.record(), "exact": True,
                       "fit_mode": live.fit_mode, "model": None, "seed": None, "attempt": live.attempt, "prompt": None,
                       "source_sha256": live.source_sha256, "selection_notes": [],
                       "note": "the photo has the scene's shape: no margins, the image model was not used",
                       "timings": {"wall_s": round(time.perf_counter() - live.perf, 2)}}  # fmt: skip
        self._finish_result(live, path)
        live.state, live.message = "done", "The photo has the scene's shape: it fits exactly, nothing to fill."

    def _blurred_fit(self, live: _Live) -> None:
        """Fit with blurred sides: the photo's pixels in its box, the margins a darkened, blurred copy of
        it (``start_compose.blurred_sides``); made at once on the CPU: no model, no GPU, rendering never paused."""
        assert live.fit is not None
        with Image.open(live.folder / SOURCE_FILE) as opened:
            final = start_compose.blurred_sides(opened.convert("RGB"), live.fit)
        path = start_compose.save_png(final, live.folder / RESULT_FILE)
        live.record = {"mode": FIT, "reason": FIT, "recipe": RECIPE_ID, **live.fit.record(), "exact": False,
                       "fit_mode": BLURRED, "blurred": start_compose.blurred_record(live.fit), "model": None,
                       "seed": None, "attempt": live.attempt, "prompt": None, "source_sha256": live.source_sha256,
                       "selection_notes": [], "note": "the sides are a blurred copy of the photo: no image model",
                       "timings": {"wall_s": round(time.perf_counter() - live.perf, 2)}}  # fmt: skip
        self._finish_result(live, path)
        live.state, live.message = "done", "The whole photo, with blurred sides."

    def _finish_result(self, live: _Live, path: Path) -> None:
        live.record["sha256"] = _sha(path)
        if live.fit is not None:
            with Image.open(path) as opened:
                live.record["original_sha256"] = start_compose.box_sha256(opened, live.fit.box())
        live.record["size"] = list(live.size)
        with self._lock:
            old = self._result
            self._result = Result(live.job_id, live.mode, live.size, path, dict(live.record))
        if old is not None and old.job_id != live.job_id:
            remove_tree(old.path.parent, root=self.root)

    # -- the job -------------------------------------------------------------------------------

    def _set(self, live: _Live, state: str) -> None:
        live.state = state
        _log.info("start image job %s: %s", live.job_id, state)

    def _check(self, live: _Live) -> None:
        if live.cancel.is_set():
            raise jobs.JobCancelled()

    def _run(self, live: _Live) -> None:
        hold: Any = None  # the GPU, once taken
        outcome = ("failed", "the job ended without a result")
        try:
            self._set(live, "preparing")
            job = self._prepare(live)
            self._check(live)
            self._set(live, "pausing")
            hold = self.host.pause_renders(PAUSED_NOTE)
            self.host.stop_renderer(hold)
            self._check(live)
            self._cut_out(live)
            self._check(live)
            self._set(live, "loading")
            jobs.run_driver(self, live, "render", live.folder / "job.json", live.folder / "events.jsonl",
                            lambda event: self._on_event(live, event), "the image model")  # fmt: skip
            self._check(live)
            self._set(live, "composing")
            path = self._compose(live, job)
            self._finish_result(live, path)
            self._kept(live)  # W86: kept before the job says it is done
            outcome = ("done", f"Made with {live.model['id']} (seed {live.record['seed']}).")  # type: ignore[index]
            plan = live.sources_plan or {}
            if plan.get("asked") == cutouts.CUTOUT and plan.get("used") != cutouts.CUTOUT and live.actors:
                outcome = ("done", f"{outcome[1]} The actors' original photos were used: {plan.get('reason')}.")
        except jobs.JobCancelled:
            outcome = ("cancelled", live.message or "Cancelled.")
        except AppStopping:  # the close refuses the GPU and every process start just before it cancels the job
            outcome = ("cancelled", live.message or INTERRUPTED)
        except Exception as exc:  # noqa: BLE001 - every failure ends the job with a plain message
            if live.cancel.is_set():
                outcome = ("cancelled", live.message or "Cancelled.")
            else:
                page_errors.log_failure(_log, f"start image job {live.job_id} failed in {live.state}", exc)
                said = page_errors.words(exc)
                outcome = ("failed", f"The starting image failed while {LABELS[live.state].lower()}"
                                     f"{f': {said}' if said else f'. {page_errors.TRY_AGAIN}'}"[:1500])  # fmt: skip
                if live.out_of_memory is not None:
                    outcome = ("failed", out_of_memory_text(live.mode, live.out_of_memory))
                elif live.host_ran_out or ran_out(exc):
                    outcome = ("failed", f"{HOST_RAN_OUT[:1].upper()}{HOST_RAN_OUT[1:]}.")
                elif live.host_short is not None:
                    text = host_busy_text(float(live.host_short["avail_gib"]), float(live.host_short["need_gib"]))
                    outcome = ("failed", f"{text[:1].upper()}{text[1:]}.")
                elif live.card_short is not None:
                    text = vram_busy_text(live.card_short)
                    outcome = ("failed", f"{text[:1].upper()}{text[1:]}.")
        finally:
            if hold is not None:
                try:
                    self.host.resume_renders(hold)  # the next video job starts the worker (W18: none ahead of need)
                except Exception as exc:  # noqa: BLE001 - the job still ends
                    _log.warning("start image job %s: giving the GPU back: %s", live.job_id, str(exc)[:300])
            if outcome[0] != "done":
                remove_tree(live.folder, root=self.root)
            else:
                for name in ("inputs", "cutouts"):
                    remove_tree(live.folder / name, root=self.root)
            live.message = outcome[1]
            self._set(live, outcome[0])
            with self._lock:
                self._last = self.job_view(live)
                if self._live is live:
                    self._live = None

    def _prepare(self, live: _Live) -> dict[str, Any]:
        chosen, notes, why = self.choose(live.mode)
        if chosen is None:
            raise StartRejected(why or NO_IMAGE_MODEL)
        if live.mode == GENERATE:  # W87: the actors' picture LoRAs (Fit takes none)
            chosen = self._with_picture_loras(chosen, live.actors)
        model = chosen.model
        live.model = model.to_json()
        fam = recipe.FAMILY_RECIPES[model.family]
        loras = recipe.job_loras(chosen)  # the LoRAs on for this mode
        sample = recipe.sampling(model.family)
        steps = sample["steps"]
        library = start_prompts.library_for(self.settings)
        width, height = live.size
        ew, eh = edit_size(width, height)
        inputs = live.folder / "inputs"
        inputs.mkdir(parents=True, exist_ok=True)
        images: list[str] = []
        names: list[str] = []
        green = live.mode == FIT and chosen.outpaint is not None  # the green-border LoRA path
        passes: list[start_compose.OutpaintPass] = []
        if green:
            assert live.fit is not None
            template = None
            prompt = recipe.OUTPAINT_PROMPT
            passes = start_compose.outpaint_passes(live.fit, self.fit_green_max_margin)
        elif live.mode == FIT:
            assert live.fit is not None
            template = start_prompts.load(library, start_prompts.FIT_TASK)
            with Image.open(live.folder / SOURCE_FILE) as opened:
                canvas = start_compose.model_canvas(opened.convert("RGB"), live.fit, (ew, eh))
            images.append(str(start_compose.save_png(canvas, inputs / "canvas.png")))
            prompt = start_prompts.fit_prompt(template, fam.picture_word, live.fit.sides or "")
        else:
            template = start_prompts.load(library, start_prompts.GENERATE_TASK)
            live.sources_plan = self._sources_plan(live)
            refs = []
            for index, actor_id in enumerate(live.actors):
                names.append(self.actors.actor_name(actor_id))
                photo, dest, rec = self._actor_picture(actor_id, inputs / f"actor-{index}.png")
                live.picked.append((photo, dest))
                images.append(str(dest))
                refs.append({"actor_id": actor_id, "name": names[-1], **rec})
            live.record["actors"] = refs
            prompt = start_prompts.generate_prompt(template, fam.picture_word, live.text or "", names)
            prompt, triggers = actor_loras.with_triggers(prompt, chosen.cast)
            if triggers is not None:
                live.record["triggers"] = triggers
        seed = seed_for(live.mode, live.attempt)
        view = {"kind": live.mode, "seed": seed, "prompt": prompt, "width": ew, "height": eh, "steps": steps,
                "guidance": fam.guidance, "images": images,
                "output": str(live.folder / f"model-{live.mode}.png")}  # fmt: skip
        views = [view]
        if green:  # one view per pass; each pass's canvas is built by the driver from the photo or the previous output
            views, previous = [], str(live.folder / SOURCE_FILE)
            for index, step in enumerate(passes):
                last = index == len(passes) - 1
                cw, ch = step.canvas
                views.append({**view, "kind": f"{live.mode}-pass{index + 1}" if len(passes) > 1 else live.mode,
                              "width": cw, "height": ch, "images": [],
                              "canvas": {"source": previous, "size": [cw, ch], "box": list(step.canvas_box()),
                                         "fill": list(recipe.OUTPAINT_FILL),
                                         "save": str(live.folder / f"canvas-{index + 1}.png")},
                              "output": str(live.folder / (f"model-{live.mode}.png" if last else
                                                           f"model-{live.mode}-pass{index + 1}.png"))})  # fmt: skip
                previous = views[-1]["output"]
            live.steps = steps * len(passes)
        job = {"family": model.family, "model": model.to_json(), "loras": loras, "views": views,
               "scheduler_from": sample["scheduler_from"],
               "use": chosen.use, "loras_skipped": recipe.skipped_record(chosen),
               "recipe": {"id": RECIPE_ID, "mode": live.mode, "family": model.family, "steps": steps,
                          "guidance": fam.guidance, "sampling_source": sample["source"]},
               "prompts": None if template is None else template.to_json(), "selection_notes": list(notes)}  # fmt: skip
        if (cap := vram_cap.cap_gib()) is not None:  # W51: the measurement-only cap reaches Generate and Fit too
            job["vram_cap_gib"] = cap
        (live.folder / "job.json").write_text(json.dumps(job, indent=1) + "\n", encoding="utf-8")
        live.steps = steps * len(views)
        live.record.update({
            "mode": live.mode, "reason": live.mode, "recipe": RECIPE_ID, "exact": False,
            "model": {k: model.to_json().get(k) for k in ("id", "family", "layout", "revision", "pipeline")},
            "loras": recipe.lora_record(loras), "use": chosen.use, "loras_skipped": recipe.skipped_record(chosen),
            "scheduler_from": sample["scheduler_from"], "sampling_source": sample["source"],
            "seed": seed, "attempt": live.attempt, "prompt": prompt,
            "prompt_files": None if template is None else template.to_json()["files"],
            "prompt_errors": [] if template is None else list(template.errors), "steps": steps,
            "guidance": fam.guidance, "edit_size": [ew, eh], "selection_notes": list(notes),
        })  # fmt: skip
        if green:
            assert live.fit is not None
            live.record.update(live.fit.record(), fit_mode=OUTPAINT, source_sha256=live.source_sha256, fit_path="green",
                               outpaint={"fill": list(recipe.OUTPAINT_FILL), "max_margin": self.fit_green_max_margin,
                                         "passes": [p.record() for p in passes], "source": recipe.OUTPAINT_SOURCE,
                                         "lora_strength": next((x["strength"] for x in loras if x["role"] == detect.OUTPAINT),
                                                               recipe.OUTPAINT_LORA_STRENGTH)},  # W12: as fused
                               edit_size=list(passes[-1].canvas))  # fmt: skip
        elif live.mode == FIT:
            assert live.fit is not None
            live.record.update(live.fit.record(), fit_mode=OUTPAINT)
            live.record.update(source_sha256=live.source_sha256, fill=list(start_compose.FILL),
                               canvas_box=list(live.fit.scaled(ew, eh)), fit_path="edit")  # fmt: skip
        else:
            live.record["text"] = live.text
        return job

    # -- Generate: the actors' pictures ------------------------------------------------------------------

    def _with_picture_loras(self, chosen: detect.Chosen, actor_ids: Sequence[str]) -> detect.Chosen:
        """W87: ``chosen`` with the picture LoRAs of the job's actors (``actor_loras.with_cast``, each with its SHA-256:
        #74); unchanged, and nothing read, when none of them has one. ``actors.picture_loras``: actor id -> picture LoRA
        id (or None)."""
        bound = getattr(self.actors, "picture_loras", None)
        if not actor_ids or bound is None:
            return chosen
        loras = bound(list(actor_ids))
        if not any(loras.get(a) for a in actor_ids):
            return chosen
        from i_am_the_director_now.models.overrides import disabled_slots

        cast = [actor_loras.CastMember(a, self.actors.actor_name(a), loras.get(a)) for a in actor_ids]
        return actor_loras.with_cast(chosen, Path(self.settings.trained_picture_lora_dir), cast,
                                     jobs.image_picks(self._stored()), disabled_slots(),
                                     actor_loras.hash_cache(self.settings))  # fmt: skip

    def _sources_plan(self, live: _Live) -> dict[str, Any]:
        mode = cutouts.normalized_mode(self._stored().get(cutouts.PREFERENCE_KEY))
        plan: dict[str, Any] = {"asked": mode, "used": mode, "reason": None, "model": None, "s": None}
        if not live.actors:
            return plan | {"used": None}
        if mode == cutouts.CUTOUT:
            state = self._cutout_model(self.settings)
            if state.path is None:  # W16: never the original photos instead (Generate asked for the model)
                raise StartRejected(f"{NO_CUTOUT} ({state.reason})")
            live.cut_model = state
            plan["model"] = state.id
        return plan

    def _actor_picture(self, actor_id: str, dest: Path) -> tuple[sources.SourcePhoto, Path, dict[str, Any]]:
        """The actor's best face picture (``sources.choose_face`` / ``prepare``)."""
        photos = self._actor_sources(actor_id)
        if not photos:
            raise StartRejected("an actor has no cropped photo")
        quality = {}
        for photo in photos:
            with Image.open(photo.photo) as image:
                quality[(photo.photo_id, sources.CLOSE)] = sources.measure(photo, sources.CLOSE, image)
        first = sources.choose_face(photos, quality)
        prepared = sources.prepare(first.photo, sources.CLOSE, dest)
        return first.photo, dest, sources.record(first, prepared, quality[(first.photo.photo_id, sources.CLOSE)])

    def _actor_sources(self, actor_id: str) -> list[sources.SourcePhoto]:
        """The actor's cropped photos, else the reference image of their LoRA."""
        scene_sources = getattr(self.actors, "scene_sources", None)
        return scene_sources(actor_id) if scene_sources is not None else self.actors.sources(actor_id)

    def _cut_out(self, live: _Live) -> None:
        """Generate with actors and the photos setting ``cutout``: the chosen photos cut out onto the studio grey (the
        driver's ``cutout`` command) and their pictures prepared again; on failure the original photos stay."""
        plan = live.sources_plan
        if plan is None or plan.get("used") != cutouts.CUTOUT or not live.picked:
            if plan is not None:
                live.record.update(sources_setting=plan["asked"], sources_mode=plan["used"],
                                   sources_reason=plan["reason"])  # fmt: skip
            return
        photos = list({photo.photo_id: photo for photo, _dest in live.picked}.values())
        started = time.perf_counter()
        self._set(live, "cutting")
        live.cut_done, live.cut_total = 0, len(photos)
        try:
            items = cutouts.write_inputs(live.folder / cutouts.CUT_DIR, photos)
            request = cutouts.request_for(items, live.cut_model.path, live.cut_model.sha256)
            request_file = live.folder / cutouts.REQUEST_FILE
            request_file.write_text(json.dumps(request, indent=1) + "\n", encoding="utf-8")

            def on_cut(event: dict[str, Any]) -> None:
                if event.get("event") == "matte":
                    live.cut_done = int(event.get("index") or 0)

            jobs.run_driver(self, live, "cutout", request_file, live.folder / cutouts.EVENTS_FILE, on_cut,
                            "the cut-out step")  # fmt: skip
            cut = {photo.photo_id: cutouts.cut_photo(photo, Path(item["dest"])) for photo, item in zip(photos, items)}
            for photo, dest in live.picked:
                sources.prepare(photo, sources.CLOSE, dest, image=cut[photo.photo_id])
        except jobs.JobCancelled:
            raise
        except Exception as exc:  # noqa: BLE001 - the cut-outs are optional: the original photos, with the reason
            if live.cancel.is_set():
                raise jobs.JobCancelled() from None
            page_errors.log_failure(_log, f"start image job {live.job_id}: the cut-out step failed", exc)
            for photo, dest in live.picked:
                sources.prepare(photo, sources.CLOSE, dest)
            said = page_errors.words(exc)
            plan.update(used=cutouts.ORIGINAL, reason=f"the cut-out step failed{f': {said}' if said else ''}"[:600])
        finally:
            plan["s"] = round(time.perf_counter() - started, 1)
            live.record.update(sources_setting=plan["asked"], sources_mode=plan["used"], sources_reason=plan["reason"],
                               cutout_model=plan["model"], cutout_s=plan["s"])  # fmt: skip

    # -- events and the result -------------------------------------------------------------------

    def _on_event(self, live: _Live, event: dict[str, Any]) -> None:
        kind = event.get("event")
        for key in ("host_avail_gib", "commit_avail_gib"):
            if key in event:
                live.memory[f"min_{key}"] = min(live.memory.get(f"min_{key}", 1e9), float(event[key]))
        for key in ("vram_peak_gib", "vram_reserved_gib"):
            if key in event:
                live.memory[f"max_{key}"] = max(live.memory.get(f"max_{key}", 0.0), float(event[key]))
        if kind == "phase" and event.get("phase") == "loading" and event.get("mode") == "offload":
            total = event.get("vram_total_gib")
            live.slow = "unread" if event.get("card_unreadable") else "small" if loads_in_parts(total) else "busy"
            live.retention = event.get("retention")
            _log.info("start image job %s: the image model loads offloaded, %s (host RAM %s GiB available)",
                      live.job_id, live.retention, event.get("host_avail_gib"))  # fmt: skip
        elif kind == "host_out_of_memory":
            live.host_ran_out = True
        elif kind == "card_short":
            live.card_short = float(event.get("free_gib") or 0.0)
        elif kind == "host_short":
            live.host_short = {"avail_gib": event.get("avail_gib"), "need_gib": event.get("need_gib")}
        elif kind == "phase" and event.get("phase") == "rendering":
            live.load_s = event.get("load_s")
            live.step = 0
            self._set(live, "rendering")
        elif kind == "step":
            live.step, live.steps = int(event["step"]), int(event.get("total") or live.steps or 0)
        elif kind == "view_done":
            live.render_s = event.get("seconds")
        elif kind == "out_of_memory":
            total = event.get("vram_total_gib")
            live.out_of_memory = float(total) if isinstance(total, int | float) else 0.0

    def _compose(self, live: _Live, job: dict[str, Any]) -> Path:
        started = time.perf_counter()
        out = Path(job["views"][-1]["output"])  # the last pass's
        if not out.is_file():
            raise jobs.JobFailed("the image model reported a picture but wrote none")
        width, height = live.size
        with Image.open(out) as opened:
            made = opened.convert("RGB")
        if live.mode == FIT:
            assert live.fit is not None
            with Image.open(live.folder / SOURCE_FILE) as opened:
                original = start_compose.original_pixels(opened.convert("RGB"), live.fit)
            green = live.record.get("fit_path") == "green"
            blend = self.fit_green_blend_px if green else 0  # the edit path: the seam blend, no band
            if green:  # scaled to the scene, matched to the photo when FIT_GREEN_TONE says so
                final, info = start_compose.green_composite(made, original, live.fit, blend, self.fit_green_tone)
                band, seam = info["band"], info["seam"]
                if "tone" in info:
                    live.record["tone"] = info["tone"]
            else:
                band = 0
                final, seam = start_compose.composite(made, original, live.fit)
            live.record["seam"] = seam
            if blend:  # the green path's band (an edit-path record has no blend)
                live.record["blend"] = {"canvas_px": blend, "scene_px": band, "ramp": start_compose.RAMP}
        else:
            final = start_compose.generated(made, width, height)
        live.record["model_output_size"] = [made.width, made.height]
        path = start_compose.save_png(final, live.folder / RESULT_FILE)
        live.record["timings"] = {"load_s": live.load_s, "render_s": live.render_s,
                                  "compose_s": round(time.perf_counter() - started, 2),
                                  "wall_s": round(time.perf_counter() - live.perf, 2)}  # fmt: skip
        live.record["memory"] = dict(live.memory)
        if live.retention is not None:
            live.record["retention"] = live.retention
        return path
