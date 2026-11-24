"""The reference sheet job (post-S13 L1c): "Make reference sheet" on the Cast screen -> the actor's views.

One job at a time (and never beside a LoRA training: both need the GPU), in its own thread; the render is one
windowless child process (``childproc.ManagedChild``, kill-on-close job object) running ``imagegen/driver.py`` in
the app's own ``.venv``. The states (in memory; the views it made are stored as they finish):

``queued`` -> ``preparing`` (the installed image model chosen, ``imagegen/detect.py``; per view the actor's photos
chosen and scaled into the job folder, ``imagegen/sources.py``, with the pose guides; the prompt files read,
``imagegen/sheet_prompts.py``; each view planned, ``imagegen/recipe.py``) -> ``pausing`` (new renders
refused, the LTX GPU worker stopped: the RTX 5090 is the image model's now) -> ``loading`` (the image model) ->
``rendering`` (view k of n, step s of t; each finished view is stored at once through the sheet store) ->
``restarting`` (the GPU worker started again) -> ``done``. ``cancelled`` (the user, or the app stopping) and
``failed`` (with a plain message) end a job from any state; rendering is resumed and the worker restarted either way,
and the views stored before the end are kept.

A job renders either every view ("Make reference sheet") or one view ("Redo"). A view's seed follows its attempt
number (``recipe.seed_for``): a redo, or making the sheet again, gives each view a new seed. A redo may name the photos
the view is made from (post-S13 C2b: the user's pick, ``{"face": photo id, "outfit": photo id or None}``); otherwise
they are chosen (``sources.choose``). Each view records the photos it was made from, how each was scaled and whether
one is a low-detail source.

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
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from i_am_the_director_now.childproc import ManagedChild, child_environment, crash_excerpt, describe_exit_code
from PIL import Image

from i_am_the_director_now.imagegen import detect, poses, recipe, sheet_prompts, sources

_log = logging.getLogger("i_am_the_director_now.imagegen")

STATES = ("queued", "preparing", "pausing", "loading", "rendering", "restarting", "done", "failed", "cancelled")
TERMINAL = ("done", "failed", "cancelled")
ACTIVE = tuple(s for s in STATES if s not in TERMINAL)
LABELS = {
    "queued": "Queued",
    "preparing": "Preparing",
    "pausing": "Pausing rendering",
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
NO_MODEL = ("No image model is installed. Put an image-edit model (a diffusers folder such as Qwen-Image-Edit-2511 or "
            "FLUX.2 [klein] 4B) in .local\\models\\overrides\\image\\<name>\\ and press Make reference sheet again.")  # fmt: skip


class SheetRejected(ValueError):
    """A sheet job cannot start (nothing changed); the message is user-facing."""


class SheetFailed(RuntimeError):
    """A step of the job failed; the message is user-facing."""


class _Cancelled(Exception):
    pass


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
    def sources(self, actor_id: str) -> list[sources.SourcePhoto]: ...  # the cropped photos (post-S13 C2b)
    def attempts(self, actor_id: str) -> dict[str, int]: ...  # the stored views' attempt numbers
    def save_view(self, actor_id: str, kind: str, png: Path, record: dict[str, Any]) -> None: ...
    def actor_folder(self, actor_id: str) -> Path: ...


@dataclass
class _Live:
    job_id: str
    actor_id: str
    name: str  # shown to the user, never logged
    kinds: tuple[str, ...]
    picks: dict[str, dict[str, str | None]] = field(default_factory=dict)  # view kind -> the user's source photos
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


def default_python(settings: Any) -> Path:
    return Path(settings.venv_dir) / "Scripts" / "python.exe"


class SheetRunner:
    def __init__(self, settings: Any, sink: SheetSink, host: SheetHost, *, spawn: Callable[..., Any] = ManagedChild,
                 scan: Callable[[Any], detect.ImageModels] | None = None, python: Path | None = None,
                 poll_s: float = 0.5) -> None:  # fmt: skip
        self.settings = settings
        self.sink = sink
        self.host = host
        self._spawn = spawn
        self._scan = scan or (lambda s: detect.scan(Path(s.models_overrides_dir) / detect.IMAGE_SLOT))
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

    # -- commands ------------------------------------------------------------------------------

    def start(self, actor_id: str, kinds: Sequence[str] | None = None,
              picks: dict[str, dict[str, str | None]] | None = None) -> dict[str, Any]:  # fmt: skip
        """Render ``kinds`` (default: every view) of ``actor_id`` (raises KeyError / :class:`SheetRejected`);
        ``picks``: per view kind the user's source photos (``{"face": id, "outfit": id or None}``)."""
        kinds = tuple(recipe.VIEWS if kinds is None else kinds)
        if not kinds or any(k not in recipe.VIEWS for k in kinds) or len(set(kinds)) != len(kinds):
            raise SheetRejected(f"a view is one of {', '.join(recipe.VIEWS)}")
        picks = dict(picks or {})
        if any(k not in kinds for k in picks):
            raise SheetRejected("source photos can be picked only for the view being made")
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
            if self.models().choose(recipe.PREFERRED_FAMILIES, recipe.FAST_STEPS) is None:
                raise SheetRejected(NO_MODEL)
            busy = self.host.training_busy_reason()
            if busy:
                raise SheetRejected(busy)
            live = _Live(f"sheet_{uuid.uuid4().hex[:16]}", actor_id, name, kinds, picks)
            self._live = live
            self._thread = threading.Thread(target=self._run, args=(live,), name="reference-sheet", daemon=True)
            self._thread.start()
            _log.info("sheet job %s started (%d view(s))", live.job_id, len(kinds))
            return self.job_view(live)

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
        return {"job_id": live.job_id, "actor_id": live.actor_id, "state": live.state, "label": LABELS[live.state],
                "kinds": list(live.kinds), "view_index": live.view_index, "view_kind": live.view_kind,
                "view_label": recipe.VIEW_LABELS.get(live.view_kind or ""), "step": live.step, "steps": live.steps,
                "done": list(live.done_kinds), "fraction": fraction, "message": live.message,
                "model": None if live.model is None else {k: live.model.get(k) for k in ("id", "family", "revision")},
                "elapsed_s": round(time.time() - live.started, 1), "running": live.state in ACTIVE,
                "rendering_paused": live.state in ACTIVE and live.state not in ("queued", "preparing")}  # fmt: skip

    def view(self) -> dict[str, Any]:
        """The running job (or None), each actor's last job this launch, and what the image slot holds."""
        with self._lock:
            live = self._live
            last = dict(self._last)
        current = self.job_view(live) if live is not None else None
        if current is not None:
            last[current["actor_id"]] = current
        found = self.models()
        chosen = found.choose(recipe.PREFERRED_FAMILIES, recipe.FAST_STEPS)
        model = None
        if chosen is not None:
            m = chosen.model
            model = {"id": m.id, "family": m.family, "label": detect.FAMILIES[m.family].label, "revision": m.revision,
                     "lora": None if chosen.angle is None else chosen.angle.id,
                     "fast": None if chosen.fast is None else {"id": chosen.fast.id, "steps": chosen.fast.steps}}  # fmt: skip
        return {"running": current if current is not None and current["running"] else None, "last": last,
                "model": model, "available": chosen is not None, "note": None if chosen is not None else NO_MODEL,
                "rejected": [r.to_json() for r in found.rejected],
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
            self._set(live, "loading")
            self._render(live, job, job_dir)
            missing = [k for k in live.kinds if k not in live.done_kinds]
            if missing:
                raise SheetFailed(f"the render ended without the {', '.join(missing)} view(s); see logs\\{LOG_NAME}")
            outcome = ("done", f"{len(live.done_kinds)} view(s) made with {live.model['id']}: use each, or redo it.")  # type: ignore[index]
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
        chosen = self.models().choose(recipe.PREFERRED_FAMILIES, recipe.FAST_STEPS)
        if chosen is None:
            raise SheetFailed(NO_MODEL)
        model, lora, fast = chosen.model, chosen.angle, chosen.fast
        fast_steps = None if fast is None else fast.steps
        live.model = model.to_json()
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
            identity, used = [], []
            for item in chosen:
                key = (item.photo.photo_id, item.canvas)
                if key not in prepared:
                    prepared[key] = sources.prepare(item.photo, item.canvas, inputs / f"src-{key[0]}-{key[1]}.png")
                identity.append(str(prepared[key].path))
                used.append(sources.record(item, prepared[key], quality[key]))
            attempt = attempts[kind] + 1 if kind in attempts else 0
            plan = recipe.plan_view(kind, model.family, identity, str(guides[kind]), angle_lora=angle, attempt=attempt,
                                    fast_steps=fast_steps, templates=templates)  # fmt: skip
            images = [*plan.identity, *([plan.guide] if plan.guide else [])]
            views.append(plan.to_json() | {"images": images, "attempt": attempt, "sources": used,
                                           "output": str(job_dir / f"view-{kind}.png")})  # fmt: skip
        family = recipe.FAMILY_RECIPES[model.family]
        loras = []
        for item, role_strength in ((lora, family.lora_strength), (fast, recipe.FAST_LORA_STRENGTH)):
            if item is not None:
                strength = item.strength if item.strength is not None else role_strength
                loras.append({"id": item.id, "role": item.role, "path": item.path, "strength": strength,
                              "alpha": item.alpha, "steps": item.steps, "sha256": item.sha256, "revision": item.revision})  # fmt: skip
        job = {"family": model.family, "model": model.to_json(), "loras": loras, "views": views,
               "scheduler": recipe.LIGHTNING_SCHEDULER if fast is not None else None,
               "headroom_gib": HEADROOM_GIB, "recipe": recipe.recipe_summary(model.family, angle, fast_steps),
               "prompts": templates.to_json()}  # fmt: skip
        (job_dir / "job.json").write_text(json.dumps(job, indent=1) + "\n", encoding="utf-8")
        return job

    def _render(self, live: _Live, job: dict[str, Any], job_dir: Path) -> None:
        python = self._python or default_python(self.settings)
        events = job_dir / "events.jsonl"
        env = child_environment(drop_names=("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "CONDA_PREFIX"),
                                extra={"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})  # fmt: skip
        args = [str(python), "-I", "-m", "i_am_the_director_now.imagegen.driver", "render", str(job_dir / "job.json"),
                str(events)]  # fmt: skip
        Path(self.settings.logs_dir).mkdir(parents=True, exist_ok=True)
        self._check(live)
        child = self._spawn(args, env=env, cwd=job_dir, log_file=Path(self.settings.logs_dir) / LOG_NAME)
        live.child = child
        offset = 0
        plans = {v["kind"]: v for v in job["views"]}
        try:
            while True:
                try:
                    code = child.wait(self.poll_s)
                except subprocess.TimeoutExpired:
                    code = None
                offset = self._follow(live, events, offset, job, plans)
                if code is not None:
                    break
                if live.cancel.is_set():
                    child.terminate_tree()
                    raise _Cancelled()
            child.drain(5.0)
            self._follow(live, events, offset, job, plans)
        finally:
            live.child = None
        self._check(live)
        if code != 0:
            excerpt = crash_excerpt(child.output.lines()).strip().splitlines()
            reason = next((line.strip() for line in reversed(excerpt) if line.strip() and not line.startswith(" ")),
                          "no output")  # fmt: skip
            raise SheetFailed(f"the image model stopped (exit {describe_exit_code(code)}): {reason[:400]}; "
                              f"see logs\\{LOG_NAME}")  # fmt: skip

    def _follow(self, live: _Live, events: Path, offset: int, job: dict[str, Any], plans: dict[str, Any]) -> int:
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
            self._on_event(live, event, job, plans)
        return offset + end + 1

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
                      "loras": [{k: x[k] for k in ("id", "role", "strength", "steps", "sha256", "revision")} for x in job["loras"]],
                      "recipe": job["recipe"], "steps": plan["steps"], "true_cfg": plan["true_cfg"],
                      "guidance": plan["guidance"], "negative": plan["negative"], "width": plan["width"],
                      "height": plan["height"], "pose_guide": plan["guide"] is not None,
                      "identity_inputs": len(plan["identity"]), "sources": plan.get("sources") or [],
                      "picked": any(s.get("picked") for s in plan.get("sources") or []),
                      "prompt_files": (job.get("prompts") or {}).get("files"),
                      "prompt_errors": (job.get("prompts") or {}).get("errors"), "seconds": event.get("seconds"),
                      "vram_reserved_gib": event.get("vram_reserved_gib"), "load_s": live.load_s}  # fmt: skip
            self.sink.save_view(live.actor_id, view_kind, png, record)
            live.done_kinds.append(view_kind)
            if event.get("seconds") is not None:
                live.view_seconds[view_kind] = float(event["seconds"])
