"""The reference sheet job: "Make reference sheet" on the Cast screen -> the actor's views.

One job at a time (and never beside a LoRA training: both need the GPU), in its own thread; the render is one
windowless child process (``childproc.ManagedChild``, kill-on-close job object) running ``imagegen/driver.py`` in
the app's own ``.venv``. The states (in memory; the views it made are stored as they finish):

``queued`` -> ``preparing`` (the installed image model chosen, ``imagegen/detect.py``; per view the actor's photos
chosen and scaled into the job folder, ``imagegen/sources.py``, with the pose guides; the prompt files read,
``imagegen/sheet_prompts.py``; each view planned, ``imagegen/recipe.py``) -> ``pausing`` (new renders
refused, the LTX GPU worker stopped: the RTX 5090 is the image model's now) -> ``cutting`` (only with
the sheet setting ``cutout``: the chosen photos cut out onto the studio grey and the pictures prepared again from
them, ``imagegen/cutouts.py``; without the model or when the step fails the original photos stay, and the result
says so) -> ``loading`` (the image model) ->
``rendering`` (view k of n, step s of t; each finished view is stored at once through the sheet store) ->
``restarting`` (the GPU worker started again) -> ``done``. ``cancelled`` (the user, or the app stopping) and
``failed`` (with a plain message) end a job from any state; rendering is resumed and the worker restarted either way,
and the views stored before the end are kept.

A job renders either every view ("Make reference sheet") or one view ("Redo"). A view's seed follows its attempt
number (``recipe.seed_for``): a redo, or making the sheet again, gives each view a new seed. A redo may name the photos
the view is made from (the user's pick, ``{"face": photo id, "outfit": photo id or None}``); otherwise
they are chosen (``sources.choose``). Each view records the photos it was made from, how each was scaled and whether
one is a low-detail source.

**Outfit.** "Make reference sheet" may carry an outfit text (``start(..., outfit=...)``, normalized by
``sheet_prompts.outfit_text``): every view is dressed in it (the template's ``[new-outfit]`` lines) and records it;
blank keeps the photos' clothes. A redo keeps the outfit its view was made with (:data:`SAME_OUTFIT`). With an outfit
text the outfit picture is sent only when ``recipe.OUTFIT_PHOTO_WITH_TEXT`` says so (C2g's rule); otherwise each view
gets the face picture alone and records that the outfit photo was left out. A template override without a
``{new_outfit}`` line stops such a job while preparing (``sheet_prompts.NO_OUTFIT_LINE``).

Files: ``<cast>\\<actor id>\\sheet-jobs\\<job id>\\`` (the inputs, ``job.json``, the progress events and the
rendered PNGs) is removed when the job ends; the stored views live beside the actor's photos (``imagegen/sheets.py``).
The driver's console output goes to ``<logs>\\imagegen.log`` (the app logs no names or photo paths).
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
import threading
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Protocol

from i_am_the_director_now.childproc import ManagedChild, child_environment, crash_excerpt, describe_exit_code
from PIL import Image

from i_am_the_director_now.imagegen import cutouts, detect, poses, recipe, sheet_prompts, sources

_log = logging.getLogger("i_am_the_director_now.imagegen")

STATES = ("queued", "preparing", "pausing", "cutting", "loading", "rendering", "restarting", "done", "failed",
          "cancelled")  # fmt: skip
TERMINAL = ("done", "failed", "cancelled")
ACTIVE = tuple(s for s in STATES if s not in TERMINAL)
LABELS = {
    "queued": "Queued",
    "preparing": "Preparing",
    "pausing": "Pausing rendering",
    "cutting": "Cutting out the photos",
    "loading": "Loading the image model",
    "rendering": "Rendering the views",
    "restarting": "Restarting rendering",
    "done": "Done",
    "failed": "Failed",
    "cancelled": "Cancelled",
}
PAUSED_NOTE = "Rendering is paused while {name}'s reference sheet is made; new segments start after it."
INTERRUPTED = "Interrupted: the app stopped while this reference sheet was made."
LOG_NAME = "imagegen.log"
JOBS_DIR = "sheet-jobs"
HEADROOM_GIB = 2.0  # VRAM the driver leaves free (torch's cap), so at least 1.5 GiB stays free
NO_MODEL = (f"No image model is installed. Press Make reference sheet: it asks to download one ({detect.KLEIN_LABEL}); "
            f"your own image-edit model (a diffusers folder) goes in {detect.OWN_IMAGE_MODEL_PLACE}")  # fmt: skip
NO_CUTOUT = ("The photos are set to be cut out, but the background-removal model (BiRefNet) is not installed: press "
             "Make reference sheet again to download it, or choose Original photos.")  # fmt: skip
KLEIN_MODEL = "flux2-klein-4b"  # W16: the image model a sheet downloads when none is installed (models/downloads.py)
CUTOUT_MODEL = "birefnet"
# A LoRA of no known role that is on (an override one by default, a system one when
# switched on) is fused at full strength (its image-model.toml strength when it gives one). Both
# recipes take LoRAs (the FLUX.2 [klein] driver fuses them into its BF16 transformer).
EXTRA_LORA_STRENGTH = recipe.EXTRA_LORA_STRENGTH
EXTRA_LORA_FAMILIES = ("qwen-image-edit", "flux2-klein")


SAME_OUTFIT = "same"  # a redo keeps the outfit text its view was made with


class SheetRejected(ValueError):
    """A sheet job cannot start (nothing changed); the message is user-facing."""


class SheetFailed(RuntimeError):
    """A step of the job failed; the message is user-facing."""


class JobCancelled(Exception):
    """A GPU image job was cancelled (the user, or the app stopping); shares it with the start images."""


_Cancelled = JobCancelled


class SheetHost(Protocol):
    """What the job needs from the running app (the scene runtime implements it)."""

    def training_busy_reason(self) -> str | None: ...  # None: rendering can be paused now
    def pause_renders(self, reason: str) -> None: ...
    def stop_renderer(self) -> None: ...
    def restart_renderer(self) -> str | None: ...  # None, or why the worker did not start (the next render retries)
    def resume_renders(self) -> None: ...


class SheetSink(Protocol):
    """Where the job's inputs come from and its views go (``imagegen/sheets.py``)."""

    def actor_name(self, actor_id: str) -> str: ...  # raises KeyError
    def sources(self, actor_id: str) -> list[sources.SourcePhoto]: ...  # the cropped photos
    def attempts(self, actor_id: str) -> dict[str, int]: ...  # the stored views' attempt numbers
    def outfits(self, actor_id: str) -> dict[str, str | None]: ...  # the stored views' outfit texts
    def save_view(self, actor_id: str, kind: str, png: Path, record: dict[str, Any]) -> None: ...
    def actor_folder(self, actor_id: str) -> Path: ...


@dataclass
class _Live:
    job_id: str
    actor_id: str
    name: str  # shown to the user, never logged
    kinds: tuple[str, ...]
    picks: dict[str, dict[str, str | None]] = field(default_factory=dict)  # view kind -> the user's source photos
    outfit: str | None = None  # the outfit text every view is dressed in (None: the photos' clothes)
    state: str = "queued"
    view_index: int | None = None
    view_kind: str | None = None
    step: int | None = None
    steps: int | None = None
    done_kinds: list[str] = field(default_factory=list)
    message: str | None = None
    model: dict[str, Any] | None = None
    started: float = field(default_factory=time.time)
    view_seconds: dict[str, float] = field(default_factory=dict)
    memory: dict[str, float] = field(default_factory=dict)
    load_s: float | None = None
    child: Any = None
    cancel: threading.Event = field(default_factory=threading.Event)
    # The photos as they are or cut out: what was asked, used and why (recorded with every view) ...
    sources_plan: dict[str, Any] | None = None
    cut_model: Any = None  # ... the verified BiRefNet when cutting out
    prepared_items: list[tuple[sources.SourcePhoto, str, Path]] = field(default_factory=list)  # (photo, canvas, file)
    cut_done: int | None = None
    cut_total: int | None = None


def default_python(settings: Any) -> Path:
    return Path(settings.venv_dir) / "Scripts" / "python.exe"


def image_picks(stored: Any) -> dict[str, str]:
    """The Owner's image-model and image-LoRA picks among the stored preferences (``stored``: the app's
    preferences mapping). The starting-image jobs read the same picks."""
    from i_am_the_director_now.models import layout, picks

    ltx = f"{picks.LORA_ON_PREFIX}{layout.LTX_BASE}:"  # an image LoRA's switch names its model
    ltx_strength = picks.strength_key(layout.LTX_BASE, "")  # W12: an image LoRA's strength names its model too
    return picks.subset(picks.normalized((stored or {}).get(picks.PREFERENCE_KEY)),
                        lambda k: k == picks.IMAGE_MODEL or k.startswith((picks.IMAGE_LORA_PREFIX, picks.LORA_USE_PREFIX))
                        or (k.startswith(picks.LORA_ON_PREFIX) and not k.startswith(ltx))
                        or (k.startswith(picks.STRENGTH_PREFIX) and not k.startswith(ltx_strength)))  # fmt: skip


def follow_events(events: Path, offset: int, handle: Callable[[dict[str, Any]], None]) -> int:
    """Hand the complete JSON lines written to ``events`` after ``offset`` to ``handle``; return the new offset."""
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
        handle(event)
    return offset + end + 1


def run_driver(runner: Any, live: Any, command: str, request: Path, events: Path,
               handle: Callable[[dict[str, Any]], None], what: str) -> None:  # fmt: skip
    """One image driver command in its windowless child, to its end, its events handed to ``handle``; raises
    :class:`SheetFailed` (``what`` stopped) unless it exits 0, :class:`JobCancelled` when ``live.cancel`` is set.

    ``runner``: its ``settings``, ``_spawn``, ``_python`` and ``poll_s``; ``live``: the job's ``cancel`` event and its
    ``child`` slot (the reference sheet's job and a starting image's)."""
    python = runner._python or default_python(runner.settings)
    env = child_environment(drop_names=("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "CONDA_PREFIX"),
                            extra={"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})  # fmt: skip
    args = [str(python), "-I", "-m", "i_am_the_director_now.imagegen.driver", command, str(request), str(events)]
    Path(runner.settings.logs_dir).mkdir(parents=True, exist_ok=True)
    if live.cancel.is_set():
        raise JobCancelled()
    child = runner._spawn(args, env=env, cwd=request.parent, log_file=Path(runner.settings.logs_dir) / LOG_NAME)
    live.child = child
    offset = 0
    try:
        while True:
            try:
                code = child.wait(runner.poll_s)
            except subprocess.TimeoutExpired:
                code = None
            offset = follow_events(events, offset, handle)
            if code is not None:
                break
            if live.cancel.is_set():
                child.terminate_tree()
                raise JobCancelled()
        child.drain(5.0)
        follow_events(events, offset, handle)
    finally:
        live.child = None
    if live.cancel.is_set():
        raise JobCancelled()
    if code != 0:
        excerpt = crash_excerpt(child.output.lines()).strip().splitlines()
        reason = next((line.strip() for line in reversed(excerpt) if line.strip() and not line.startswith(" ")),
                      "no output")  # fmt: skip
        raise SheetFailed(f"{what} stopped (exit {describe_exit_code(code)}): {reason[:400]}; "
                          f"see logs\\{LOG_NAME}")  # fmt: skip


def default_cutout_model(settings: Any) -> Any:
    """The verified background-removal model: ``models.birefnet.ModelState``."""
    from i_am_the_director_now.models.birefnet import find_model

    return find_model(settings)


def default_cutout_installed(settings: Any) -> bool:
    """Whether BiRefNet looks installed (its pinned size; a job verifies the hash): the panel's note."""
    from i_am_the_director_now.models import birefnet

    pin = birefnet.pinned(settings)
    try:
        size = birefnet.model_path(settings).stat().st_size
    except OSError:
        return False
    return pin is not None and size == pin[0]


class SheetRunner:
    """``store``: where the sheet setting (``cutouts.PREFERENCE_KEY``) is kept (the scene store's
    preferences); without one (test rigs) it lives in memory. ``cutout_model``: the verified BiRefNet, or why not;
    ``cutout_installed``: whether it looks installed (cheap, for the panel)."""

    def __init__(self, settings: Any, sink: SheetSink, host: SheetHost, *, spawn: Callable[..., Any] = ManagedChild,
                 scan: Callable[[Any], detect.ImageModels] | None = None, python: Path | None = None,
                 poll_s: float = 0.5, store: Any = None,
                 cutout_model: Callable[[Any], Any] = default_cutout_model,
                 cutout_installed: Callable[[Any], bool] = default_cutout_installed) -> None:  # fmt: skip
        self.settings = settings
        self.sink = sink
        self.host = host
        self._store = store
        self._preferences: dict[str, Any] = {}  # without a store
        self._cutout_model = cutout_model
        self._cutout_installed = cutout_installed
        self._spawn = spawn
        self._scan = scan or detect.installed  # overrides\image\ over downloaded\image\, the old places
        self._python = python
        self.poll_s = poll_s
        self._lock = threading.RLock()
        self._live: _Live | None = None
        self._last: dict[str, dict[str, Any]] = {}
        self._thread: threading.Thread | None = None
        self._closed = False

    # -- lifecycle -------------------------------------------------------------------------------

    def close(self, timeout_s: float = 30.0) -> None:
        with self._lock:
            self._closed = True
            live = self._live
        if live is not None:
            live.message = INTERRUPTED
            self._cancel(live)
        thread = self._thread
        if thread is not None:
            thread.join(timeout_s)

    @property
    def running(self) -> bool:
        with self._lock:
            return self._live is not None

    def sheet_actor(self) -> str | None:
        with self._lock:
            return None if self._live is None else self._live.actor_id

    def models(self) -> detect.ImageModels:
        return self._scan(self.settings)

    def picks(self) -> dict[str, str]:
        """The Owner's image-model and image-LoRA picks (read at each job, so a pick applies at the next
        reference sheet)."""
        stored = self._store.load_preferences() if self._store is not None else self._preferences
        return image_picks(stored)

    # -- the photos as they are or cut out ------------------------------------------------------

    def sources_mode(self) -> str:
        """The sheet setting new jobs use (``imagegen/cutouts.py``)."""
        stored = self._store.load_preferences() if self._store is not None else self._preferences
        return cutouts.normalized_mode(stored.get(cutouts.PREFERENCE_KEY))

    def set_sources_mode(self, mode: str) -> dict[str, Any]:
        if mode not in cutouts.MODES:
            raise SheetRejected(f"the photos setting is one of {', '.join(cutouts.MODES)}")
        if self._store is not None:
            self._store.save_preferences({cutouts.PREFERENCE_KEY: mode})
        else:
            self._preferences[cutouts.PREFERENCE_KEY] = mode
        return self.sources_view()

    def models_needed(self) -> tuple[str, ...]:
        """W16: the models a sheet needs that are not installed: an image-edit model when none can make the views
        (FLUX.2 [klein] is offered), BiRefNet when the photos are set to be cut out."""
        names = []
        if self.models().choose(recipe.PREFERRED_FAMILIES, recipe.FAST_STEPS, self.picks()) is None:
            names.append(KLEIN_MODEL)
        if self.sources_mode() == cutouts.CUTOUT and not self._cutout_installed(self.settings):
            names.append(CUTOUT_MODEL)
        return tuple(names)

    def sources_view(self) -> dict[str, Any]:
        """The setting, its choices and whether the model is installed (its size only here; a job verifies the hash)."""
        available = self._cutout_installed(self.settings)
        note = None if available else ("The background-removal model is not downloaded yet: making a sheet with cut-out "
                                       "photos asks to download it first.")  # fmt: skip
        return {"mode": self.sources_mode(), "default": cutouts.DEFAULT_MODE, "available": available, "note": note,
                "modes": [{"id": m, "label": cutouts.LABELS[m]} for m in cutouts.MODES]}  # fmt: skip

    def _sources_plan(self, live: _Live) -> dict[str, Any]:
        """What this job sends the image model: the photos as they are, or cut out when the model verifies."""
        mode = self.sources_mode()
        plan: dict[str, Any] = {"asked": mode, "used": mode, "reason": None, "model": None, "s": None}
        if mode == cutouts.CUTOUT:
            state = self._cutout_model(self.settings)
            if state.path is None:  # W16: never the original photos instead (the start asked for the model)
                raise SheetFailed(f"{NO_CUTOUT} ({state.reason})")
            live.cut_model = state
            plan["model"] = state.id
        return plan

    # -- commands ------------------------------------------------------------------------------

    def start(self, actor_id: str, kinds: Sequence[str] | None = None,
              picks: dict[str, dict[str, str | None]] | None = None,
              outfit: str | None = SAME_OUTFIT) -> dict[str, Any]:  # fmt: skip
        """Render ``kinds`` (default: every view) of ``actor_id`` (raises KeyError / :class:`SheetRejected`);
        ``picks``: per view kind the user's source photos (``{"face": id, "outfit": id or None}``); ``outfit``:
        the outfit text every view is dressed in, None or blank for the photos' clothes,
        :data:`SAME_OUTFIT` (the default) for the outfit the views were made with (a whole new sheet: none)."""
        whole = kinds is None
        kinds = tuple(recipe.VIEWS if kinds is None else kinds)
        if not kinds or any(k not in recipe.VIEWS for k in kinds) or len(set(kinds)) != len(kinds):
            raise SheetRejected(f"a view is one of {', '.join(recipe.VIEWS)}")
        picks = dict(picks or {})
        if any(k not in kinds for k in picks):
            raise SheetRejected("source photos can be picked only for the view being made")
        if outfit == SAME_OUTFIT:
            recorded = {} if whole else self._recorded_outfits(actor_id)
            kept = {recorded.get(k) for k in kinds}
            if len(kept) > 1:
                raise SheetRejected("these views were made in different outfits; redo them one at a time")
            outfit = kept.pop()
        try:
            outfit = sheet_prompts.outfit_text(outfit)
        except sheet_prompts.OutfitRejected as exc:
            raise SheetRejected(str(exc)) from None
        if outfit and not recipe.OUTFIT_OFFERED:
            raise SheetRejected("an outfit for the reference sheet is not offered in this version")
        if outfit and not recipe.OUTFIT_PHOTO_WITH_TEXT and any(p.get(sources.OUTFIT_ROLE) for p in picks.values()):
            raise SheetRejected("a view dressed in an outfit text is made without an outfit photo: pick only the face photo")
        with self._lock:
            if self._closed:
                raise SheetRejected("the app is stopping")
            if self._live is not None:
                raise SheetRejected("a reference sheet is being made already; one runs at a time")
            name = self.sink.actor_name(actor_id)
            photos = self.sink.sources(actor_id)
            if not photos:
                raise SheetRejected("add a photo and choose its box first: the views are made from the actor's crops")
            ids = {p.photo_id for p in photos}
            for pick in picks.values():
                face, outfit = pick.get(sources.FACE_ROLE), pick.get(sources.OUTFIT_ROLE)
                if face not in ids or (outfit is not None and outfit not in ids):
                    raise SheetRejected("pick the view's photos among the actor's cropped photos")
            if self.models().choose(recipe.PREFERRED_FAMILIES, recipe.FAST_STEPS, self.picks()) is None:
                raise SheetRejected(NO_MODEL)
            busy = self.host.training_busy_reason()
            if busy:
                raise SheetRejected(busy)
            live = _Live(f"sheet_{uuid.uuid4().hex[:16]}", actor_id, name, kinds, picks, outfit)
            self._live = live
            self._thread = threading.Thread(target=self._run, args=(live,), name="reference-sheet", daemon=True)
            self._thread.start()
            _log.info("sheet job %s started (%d view(s))", live.job_id, len(kinds))
            return self.job_view(live)

    def _recorded_outfits(self, actor_id: str) -> dict[str, str | None]:
        """The outfit text each stored view was made with (a sink without them: none)."""
        read = getattr(self.sink, "outfits", None)
        return dict(read(actor_id)) if read is not None else {}

    def cancel(self) -> dict[str, Any] | None:
        with self._lock:
            live = self._live
        if live is None:
            return None
        live.message = "Cancelled."
        self._cancel(live)
        return self.job_view(live)

    def _cancel(self, live: _Live) -> None:
        live.cancel.set()
        child = live.child
        if child is not None:
            try:
                child.terminate_tree()
            except Exception:  # noqa: BLE001 - the run loop notices the exit either way
                pass

    # -- views ---------------------------------------------------------------------------------

    def job_view(self, live: _Live | None = None) -> dict[str, Any]:
        live = live or self._live
        assert live is not None
        fraction = None
        if live.state == "rendering" and live.view_index is not None:
            within = (live.step or 0) / live.steps if live.steps else 0.0
            fraction = round(min(1.0, (live.view_index + within) / len(live.kinds)), 3)
        plan = live.sources_plan
        return {"job_id": live.job_id, "actor_id": live.actor_id, "state": live.state, "label": LABELS[live.state],
                "kinds": list(live.kinds), "view_index": live.view_index, "view_kind": live.view_kind,
                "view_label": recipe.VIEW_LABELS.get(live.view_kind or ""), "step": live.step, "steps": live.steps,
                "done": list(live.done_kinds), "fraction": fraction, "message": live.message,
                "model": None if live.model is None else {k: live.model.get(k) for k in ("id", "family", "revision")},
                "elapsed_s": round(time.time() - live.started, 1), "running": live.state in ACTIVE,
                "rendering_paused": live.state in ACTIVE and live.state not in ("queued", "preparing"),
                "cut_done": live.cut_done, "cut_total": live.cut_total, "outfit": live.outfit,
                "sources": None if plan is None else {k: plan[k] for k in ("asked", "used", "reason")}}  # fmt: skip

    @staticmethod
    def outfit_view() -> dict[str, Any]:
        """The Outfit box: offered, the text's limit, whether the outfit photo is sent with a text."""
        return {"offered": bool(recipe.OUTFIT_OFFERED), "max_chars": sheet_prompts.MAX_OUTFIT_CHARS,
                "photo_with_text": bool(recipe.OUTFIT_PHOTO_WITH_TEXT)}  # fmt: skip

    def view(self) -> dict[str, Any]:
        """The running job (or None), each actor's last job this launch, and what the image slot holds."""
        with self._lock:
            live = self._live
            last = dict(self._last)
        current = self.job_view(live) if live is not None else None
        if current is not None:
            last[current["actor_id"]] = current
        found = self.models()
        chosen = found.choose(recipe.PREFERRED_FAMILIES, recipe.FAST_STEPS, self.picks())
        model = None
        if chosen is not None:
            m = chosen.model
            model = {"id": m.id, "family": m.family, "label": detect.FAMILIES[m.family].label, "revision": m.revision,
                     "lora": None if chosen.angle is None else chosen.angle.id,
                     "fast": None if chosen.fast is None else {"id": chosen.fast.id, "steps": chosen.fast.steps},
                     "notes": list(chosen.notes)}  # fmt: skip
        return {"running": current if current is not None and current["running"] else None, "last": last,
                "model": model, "available": chosen is not None, "note": None if chosen is not None else NO_MODEL,
                "download": chosen is None,  # W16: no image model, but Make reference sheet asks to download one
                "rejected": [r.to_json() for r in found.rejected], "sources": self.sources_view(),
                "outfit": self.outfit_view(),
                "paused_note": None if current is None or not current["running"] else PAUSED_NOTE.format(name=live.name)}  # fmt: skip

    # -- the job -------------------------------------------------------------------------------

    def _set(self, live: _Live, state: str, **changes: Any) -> None:
        live.state = state
        for key, value in changes.items():
            setattr(live, key, value)
        _log.info("sheet job %s: %s", live.job_id, state)

    def _check(self, live: _Live) -> None:
        if live.cancel.is_set():
            raise _Cancelled()

    def _run(self, live: _Live) -> None:
        paused = False
        outcome = ("failed", "the job ended without a result")
        job_dir = self.sink.actor_folder(live.actor_id) / JOBS_DIR / live.job_id
        try:
            self._set(live, "preparing")
            job = self._prepare(live, job_dir)
            self._check(live)
            self._set(live, "pausing")
            self.host.pause_renders(PAUSED_NOTE.format(name=live.name))
            paused = True
            self.host.stop_renderer()
            self._check(live)
            self._cut_out(live, job_dir)  # only with the setting "cutout"
            self._check(live)
            self._set(live, "loading")
            self._render(live, job, job_dir)
            missing = [k for k in live.kinds if k not in live.done_kinds]
            if missing:
                raise SheetFailed(f"the render ended without the {', '.join(missing)} view(s); see logs\\{LOG_NAME}")
            outcome = ("done", f"{len(live.done_kinds)} view(s) made with {live.model['id']}: use each, or redo it.")  # type: ignore[index]
            plan = live.sources_plan or {}
            if plan.get("asked") == cutouts.CUTOUT and plan.get("used") != cutouts.CUTOUT:
                outcome = ("done", f"{outcome[1]} The original photos were used: {plan.get('reason')}.")
        except _Cancelled:
            outcome = ("cancelled", live.message or "Cancelled.")
        except Exception as exc:  # noqa: BLE001 - every failure ends the job with a plain message
            if live.cancel.is_set():
                outcome = ("cancelled", live.message or "Cancelled.")
            else:
                text = str(exc) if isinstance(exc, (SheetFailed, SheetRejected)) else f"{type(exc).__name__}: {exc}"
                _log.warning("sheet job %s failed in %s: %s", live.job_id, live.state, text.splitlines()[0][:300])
                outcome = ("failed", f"The reference sheet failed while {LABELS[live.state].lower()}: {text}"[:1500])
        finally:
            if paused:
                error = None
                try:
                    if not self._closed:
                        self._set(live, "restarting")
                        error = self.host.restart_renderer()
                finally:
                    self.host.resume_renders()
                if error and outcome[0] == "done":
                    outcome = (outcome[0], outcome[1] + f" Rendering did not restart ({error}); the next segment tries again.")
            shutil.rmtree(job_dir, ignore_errors=True)
            live.message = outcome[1]
            self._set(live, outcome[0])
            _log.info("sheet job %s %s after %.0f s", live.job_id, outcome[0], time.time() - live.started)
            with self._lock:
                self._last[live.actor_id] = self.job_view(live)
                if self._live is live:
                    self._live = None

    def _prepare(self, live: _Live, job_dir: Path) -> dict[str, Any]:
        picked = self.models().choose(recipe.PREFERRED_FAMILIES, recipe.FAST_STEPS, self.picks(), detect.SHEETS)
        if picked is None:
            raise SheetFailed(NO_MODEL)
        model, lora, fast = picked.model, picked.angle, picked.fast
        chosen_notes = list(picked.notes)  # a pick that fell back is recorded with the job
        if picked.extra and model.family not in EXTRA_LORA_FAMILIES:
            picked = replace(picked, extra=(), skipped=(*picked.skipped, *(
                (x.id, f"the {detect.FAMILIES[model.family].label} recipe takes no LoRA") for x in picked.extra)))  # fmt: skip
        fast_steps = None if fast is None else fast.steps
        sample = recipe.sampling(model.family, fast_steps)  # the steps follow the fast LoRA applied
        live.model = model.to_json()
        live.sources_plan = self._sources_plan(live)
        shutil.rmtree(job_dir, ignore_errors=True)
        inputs = job_dir / "inputs"
        inputs.mkdir(parents=True)
        photos = self.sink.sources(live.actor_id)
        if not photos:
            raise SheetFailed("the actor has no cropped photo")
        try:
            templates = sheet_prompts.load(sheet_prompts.library_for(self.settings))
        except sheet_prompts.SheetPromptError as exc:
            raise SheetFailed(str(exc)) from None
        if live.outfit and not sheet_prompts.takes_outfit(templates):  # e.g. an override from before
            raise SheetFailed(sheet_prompts.NO_OUTFIT_LINE.format(file=templates.files[0]))
        omit_outfit_photo = bool(live.outfit) and not recipe.OUTFIT_PHOTO_WITH_TEXT
        quality: dict[tuple[str, str], sources.Quality] = {}
        for photo in photos:
            with Image.open(photo.photo) as image:
                for canvas in sources.CANVAS:
                    quality[(photo.photo_id, canvas)] = sources.measure(photo, canvas, image)
        guides = poses.write_guides(inputs, live.kinds)
        attempts = self.sink.attempts(live.actor_id)
        angle = lora is not None
        prepared: dict[tuple[str, str], sources.Prepared] = {}
        views = []
        for kind in live.kinds:
            try:
                chosen = sources.choose(kind, photos, quality, live.picks.get(kind))
            except sources.SourceRejected as exc:
                raise SheetFailed(str(exc)) from None
            omitted = omit_outfit_photo and any(item.role == sources.OUTFIT_ROLE for item in chosen)
            if omit_outfit_photo:
                chosen = [item for item in chosen if item.role != sources.OUTFIT_ROLE]
            identity, used = [], []
            for item in chosen:
                key = (item.photo.photo_id, item.canvas)
                if key not in prepared:
                    prepared[key] = sources.prepare(item.photo, item.canvas, inputs / f"src-{key[0]}-{key[1]}.png")
                    live.prepared_items.append((item.photo, item.canvas, prepared[key].path))
                identity.append(str(prepared[key].path))
                used.append(sources.record(item, prepared[key], quality[key]))
            attempt = attempts[kind] + 1 if kind in attempts else 0
            plan = recipe.plan_view(kind, model.family, identity, str(guides[kind]), angle_lora=angle, attempt=attempt,
                                    fast_steps=fast_steps, templates=templates, new_outfit=live.outfit)  # fmt: skip
            images = [*plan.identity, *([plan.guide] if plan.guide else [])]
            views.append(plan.to_json() | {"images": images, "attempt": attempt, "sources": used,
                                           "outfit_photo_omitted": omitted,
                                           "output": str(job_dir / f"view-{kind}.png")})  # fmt: skip
        job = {"family": model.family, "model": model.to_json(), "loras": recipe.job_loras(picked), "views": views,
               "loras_skipped": recipe.skipped_record(picked), "use": picked.use,
               "scheduler": sample["scheduler"], "scheduler_from": sample["scheduler_from"],
               "headroom_gib": HEADROOM_GIB, "recipe": recipe.recipe_summary(model.family, angle, fast_steps),
               "prompts": templates.to_json(), "sources_setting": live.sources_plan["asked"],
               "outfit": live.outfit, "selection_notes": list(chosen_notes)}  # fmt: skip
        (job_dir / "job.json").write_text(json.dumps(job, indent=1) + "\n", encoding="utf-8")
        return job

    def _cut_out(self, live: _Live, job_dir: Path) -> None:
        """With the setting ``cutout`` (and a verified model), each chosen photo's subject box cut out
        onto the studio grey by the driver's ``cutout`` command and every picture prepared again from the cut photo
        (the same geometry: only the pixels around the person change). When the step fails, the pictures of the
        original photos are written again and the plan records why."""
        plan = live.sources_plan
        if plan is None or plan["used"] != cutouts.CUTOUT:
            return
        photos = list({photo.photo_id: photo for photo, _canvas, _dest in live.prepared_items}.values())
        started = time.perf_counter()
        self._set(live, "cutting", cut_done=0, cut_total=len(photos))
        try:
            items = cutouts.write_inputs(job_dir / cutouts.CUT_DIR, photos)
            request = cutouts.request_for(items, live.cut_model.path, live.cut_model.sha256)
            request_file = job_dir / cutouts.REQUEST_FILE
            request_file.write_text(json.dumps(request, indent=1) + "\n", encoding="utf-8")
            self._child(live, "cutout", request_file, job_dir / cutouts.EVENTS_FILE,
                        lambda event: self._on_cut_event(live, event), "the cut-out step")  # fmt: skip
            cut = {photo.photo_id: cutouts.cut_photo(photo, Path(item["dest"])) for photo, item in zip(photos, items)}
            for photo, canvas, dest in live.prepared_items:
                sources.prepare(photo, canvas, dest, image=cut[photo.photo_id])
        except _Cancelled:
            raise
        except Exception as exc:  # noqa: BLE001 - the cut-outs are optional: the original photos, with the reason
            if live.cancel.is_set():
                raise _Cancelled() from None
            text = str(exc) if isinstance(exc, SheetFailed) else f"{type(exc).__name__}: {exc}"
            _log.warning("sheet job %s: the cut-out step failed: %s", live.job_id, text.splitlines()[0][:300])
            for photo, canvas, dest in live.prepared_items:
                sources.prepare(photo, canvas, dest)
            plan.update(used=cutouts.ORIGINAL, reason=f"the cut-out step failed: {text}"[:600])
        finally:
            plan["s"] = round(time.perf_counter() - started, 1)

    def _on_cut_event(self, live: _Live, event: dict[str, Any]) -> None:
        if event.get("event") == "matte":
            live.cut_done = int(event.get("index") or 0)
        for key in ("vram_peak_gib", "vram_reserved_gib"):
            if key in event:
                live.memory[f"max_cut_{key}"] = max(live.memory.get(f"max_cut_{key}", 0.0), float(event[key]))

    def _render(self, live: _Live, job: dict[str, Any], job_dir: Path) -> None:
        plans = {v["kind"]: v for v in job["views"]}
        self._child(live, "render", job_dir / "job.json", job_dir / "events.jsonl",
                    lambda event: self._on_event(live, event, job, plans), "the image model")  # fmt: skip

    def _child(self, live: _Live, command: str, request: Path, events: Path, handle: Callable[[dict[str, Any]], None],
               what: str) -> None:  # fmt: skip
        """One driver command in its windowless child (:func:`run_driver`)."""
        run_driver(self, live, command, request, events, handle, what)

    def _follow(self, events: Path, offset: int, handle: Callable[[dict[str, Any]], None]) -> int:
        return follow_events(events, offset, handle)

    def _on_event(self, live: _Live, event: dict[str, Any], job: dict[str, Any], plans: dict[str, Any]) -> None:
        kind = event.get("event")
        for key in ("host_avail_gib", "commit_avail_gib"):
            if key in event:
                live.memory[f"min_{key}"] = min(live.memory.get(f"min_{key}", 1e9), float(event[key]))
        for key in ("vram_peak_gib", "vram_reserved_gib"):
            if key in event:
                live.memory[f"max_{key}"] = max(live.memory.get(f"max_{key}", 0.0), float(event[key]))
        if kind == "phase" and event.get("phase") == "rendering":
            live.load_s = event.get("load_s")
            self._set(live, "rendering")
        elif kind == "view":
            live.view_index, live.view_kind, live.step = int(event["index"]), str(event["view_kind"]), 0
            live.steps = int(plans[live.view_kind]["steps"])
        elif kind == "step":
            live.step, live.steps = int(event["step"]), int(event.get("total") or live.steps or 0)
        elif kind == "view_done":
            view_kind = str(event["view_kind"])
            plan = plans[view_kind]
            png = Path(plan["output"])
            record = {"job_id": live.job_id, "seed": plan["seed"], "attempt": plan["attempt"], "prompt": plan["prompt"],
                      "model": {k: job["model"].get(k) for k in ("id", "family", "layout", "revision", "pipeline")},
                      "loras": recipe.lora_record(job["loras"]), "use": job.get("use", detect.SHEETS),
                      "loras_skipped": job.get("loras_skipped") or [], "scheduler_from": job.get("scheduler_from"),
                      "recipe": job["recipe"], "steps": plan["steps"], "true_cfg": plan["true_cfg"],
                      "guidance": plan["guidance"], "negative": plan["negative"], "width": plan["width"],
                      "height": plan["height"], "pose_guide": plan["guide"] is not None,
                      "identity_inputs": len(plan["identity"]), "sources": plan.get("sources") or [],
                      "picked": any(s.get("picked") for s in plan.get("sources") or []),
                      "prompt_files": (job.get("prompts") or {}).get("files"),
                      "prompt_errors": (job.get("prompts") or {}).get("errors"), "seconds": event.get("seconds"),
                      "vram_reserved_gib": event.get("vram_reserved_gib"), "load_s": live.load_s}  # fmt: skip
            plan_sources = live.sources_plan or {}
            record.update(sources_setting=plan_sources.get("asked", cutouts.ORIGINAL),
                          sources_mode=plan_sources.get("used", cutouts.ORIGINAL),
                          sources_reason=plan_sources.get("reason"), cutout_model=plan_sources.get("model"),
                          cutout_s=plan_sources.get("s"))  # fmt: skip
            record.update(outfit=live.outfit, outfit_photo_omitted=bool(plan.get("outfit_photo_omitted")))
            self.sink.save_view(live.actor_id, view_kind, png, record)
            live.done_kinds.append(view_kind)
            if event.get("seconds") is not None:
                live.view_seconds[view_kind] = float(event["seconds"])
