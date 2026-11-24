"""The actor LoRA training job (post-S13 L1b): "Train" on the Cast screen -> a trained, bound identity LoRA.

One job at a time, in its own thread; each heavy step is a separate windowless process (``childproc.ManagedChild``,
kill-on-close job object) running ``training/driver.py`` in the training environment. The states, persisted in
``training_jobs`` (migration 11) so a restart shows the last job:

``queued`` -> ``preparing`` (the dev transformer verified, the training environment built on first use, the actor's
cropped and captioned photos copied into the job folder, the trainer's config written) -> ``pausing`` (new renders
refused, early GPU work finished, klein released and the GPU worker stopped: the RTX 5090 and ~30 GB of host RAM it
holds are the trainer's now; the CPU director stays up, the trainer's host RAM is small, see the driver's block-wise
load; post-S13 C2a: host RAM and VRAM measured before and after the stop and checked against what the trainer needs,
``training/handoff.py``) -> ``preprocessing`` (latents and caption embeddings) -> ``loading`` (the quantized
transformer, block by block) -> ``training`` (step / total, loss, ETA; post-S13 C2a: a result sample at step 0 and every
``recipe.VALIDATION_EVERY`` steps) -> ``exporting`` (the last checkpoint with its metadata into
``training\\loras\\<actor id>-<n>``, atomically; then the LoRA detection must find an identity LoRA with the actor's
trigger; post-S13 C2a: the loss curve and the samples into ``training\\results\\<lora id>``) -> ``restarting`` (the
models re-selected with the new LoRA, the GPU worker started again and warmed, the LoRA bound to the actor) ->
``done``. No worker start, warm-up, bundle switch or klein load happens between ``pausing`` and ``restarting``: renders
and the runtime's early GPU work are paused, and the warm-up runs with the restart. ``cancelled`` (the user, or the app
stopping) and ``failed`` (with a plain message) end a job from any state; rendering is resumed and the worker restarted
either way. A job found unfinished at startup was interrupted by the app stopping and is marked failed.

Files: ``<state>\\training\\jobs\\<job id>\\`` holds the crops (``stills``), ``dataset.json``, ``config.json`` and the
progress events; the precomputed latents and the checkpoints are removed when the job ends. The trainer's console
output goes to ``<logs>\\training.log`` (no captions or user photo paths are logged by the app).
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from i_am_the_director_now.childproc import ManagedChild, child_environment, crash_excerpt, describe_exit_code
from i_am_the_director_now.persistence.training import TERMINAL, TrainingRows
from i_am_the_director_now.training import dataset, export, recipe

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
    "restarting": "Restarting rendering",
    "done": "Done",
    "failed": "Failed",
    "cancelled": "Cancelled",
}
ACTIVE = tuple(s for s in STATES if s not in TERMINAL)
PAUSED_NOTE = "Rendering is paused while {name}'s LoRA trains (about {minutes} min); new segments start after it."
INTERRUPTED = "Interrupted: the app stopped while this LoRA trained. Press Train to start again."
LOG_NAME = "training.log"
PERSIST_EVERY_S = 5.0
LOSS_POINTS = 60  # loss curve samples kept in the job record
TRAINER = "ltx-trainer 1.6.2 (Lightricks/LTX-2 f0f2f86), flexible LoRA"


def exception_line(lines: list[str]) -> str | None:
    """The exception line of the last Python traceback in ``lines`` (post-S13 C2a: library noise printed after it,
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


class TrainingRejected(ValueError):
    """A training cannot start (nothing changed); the message is user-facing."""


class TrainingFailed(RuntimeError):
    """A step of the job failed; the message is user-facing."""


class _Cancelled(Exception):
    pass


class TrainingHost(Protocol):
    """What the job needs from the running app (the scene runtime implements it)."""

    def training_busy_reason(self) -> str | None: ...  # None: rendering can be paused now
    def pause_renders(self, reason: str) -> None: ...
    def stop_renderer(self) -> dict[str, Any] | None: ...  # post-S13 C2a: what it released
    def reload_models(self) -> dict[str, Any]: ...  # re-select the models, restart the worker: {loaded, worker_error}
    def resume_renders(self) -> None: ...


@dataclass
class _Live:
    job_id: str
    actor_id: str
    name: str  # the actor's name: shown to the user, never logged
    trigger: str
    state: str = "queued"
    step: int | None = None
    total: int | None = None
    loss: float | None = None
    message: str | None = None
    lora_id: str | None = None
    started: float = field(default_factory=time.time)
    step_times: deque[float] = field(default_factory=lambda: deque(maxlen=50))
    losses: list[tuple[int, float]] = field(default_factory=list)
    memory: dict[str, float] = field(default_factory=dict)
    phases: dict[str, float] = field(default_factory=dict)  # state -> seconds spent
    phase_started: float = field(default_factory=time.time)
    handoff: dict[str, Any] = field(default_factory=dict)  # post-S13 C2a: the GPU hand-off's numbers
    sampling: int | None = None  # post-S13 C2a: the step whose result sample renders now
    samples: list[dict[str, Any]] = field(default_factory=list)  # post-S13 C2a: {step, file, s}
    validation_setup_s: float | None = None
    child: ManagedChild | None = None
    cancel: threading.Event = field(default_factory=threading.Event)
    persisted: float = 0.0


def default_base_files(settings: Any) -> tuple[Path, Path]:
    """The downloaded LTX bundle's text encoder and video VAE (verified at download; read-only)."""
    from i_am_the_director_now.models.resolver import resolve_bundle

    files = resolve_bundle(settings, "ltx").files
    encoder = next(p for k, p in files.items() if k.startswith("text_encoders/"))
    vae = next(p for k, p in files.items() if k.startswith("vae/") and "video" in k)
    return Path(encoder), Path(vae)


def default_environment(settings: Any, log: Callable[[str], None]) -> Path:
    from i_am_the_director_now.training.environment import ensure_environment

    return ensure_environment(settings, log).python


def default_assets(settings: Any) -> Path:
    from i_am_the_director_now.models.training_assets import verified_transformer

    return verified_transformer(settings)


def default_detect(settings: Any, folder: Path) -> Any:
    """The LoRA detection of one exported folder, against the default transformer's keys (raises LoraRejected)."""
    from i_am_the_director_now.models.formats import read_safetensors_header
    from i_am_the_director_now.models.lora import _validate_folder, transformer_model_keys
    from i_am_the_director_now.models.overrides import TRAINED_REF_ROOT
    from i_am_the_director_now.models.resolver import resolve_bundle
    from i_am_the_director_now.models.training_assets import sha256_file

    transformer = next(p for k, p in resolve_bundle(settings, "ltx").files.items() if k.startswith("diffusion_models/"))
    return _validate_folder(Path(folder), lambda: transformer_model_keys(read_safetensors_header(transformer)),
                            sha256_file, TRAINED_REF_ROOT)  # fmt: skip


class TrainingRunner:
    def __init__(self, settings: Any, store: Any, cast: Any, host: TrainingHost, *,
                 spawn: Callable[..., Any] = ManagedChild,
                 environment: Callable[[Any, Callable[[str], None]], Path] = default_environment,
                 assets: Callable[[Any], Path] = default_assets,
                 base_files: Callable[[Any], tuple[Path, Path]] = default_base_files,
                 detect: Callable[[Any, Path], Any] = default_detect,
                 measure: Callable[[], dict[str, Any]] | None = None,
                 steps: int | None = None, checkpoint_every: int | None = None,
                 poll_s: float = 0.5) -> None:  # fmt: skip
        self.settings = settings
        self.rows = TrainingRows(store)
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
        self.recovered = self._recover()

    # -- lifecycle -------------------------------------------------------------------------------

    def _recover(self) -> list[str]:
        """Mark jobs a previous run left unfinished as interrupted and remove their heavy files."""
        ids = []
        for job in self.rows.unfinished():
            self.rows.update(job["job_id"], {"state": "failed", "message": INTERRUPTED})
            self._cleanup(job["job_id"])
            ids.append(job["job_id"])
        return ids

    def close(self, timeout_s: float = 30.0) -> None:
        """The app is stopping: cancel a running job (its child is killed) and wait for its thread."""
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

    def training_actor(self) -> str | None:
        """The actor whose LoRA trains now, or None."""
        with self._lock:
            return None if self._live is None else self._live.actor_id

    def actor_deleted(self, actor_id: str) -> None:
        """An actor was deleted: its trained LoRAs are removed at the next app start (``training/export.py``)."""
        training_dir = Path(self.settings.training_dir)
        if export.earlier_loras(training_dir / "loras", actor_id) or \
                export.earlier_loras(training_dir / export.RETIRED, actor_id):  # fmt: skip
            export.schedule_removal(training_dir, actor_id)

    # -- commands ------------------------------------------------------------------------------

    def start(self, actor_id: str) -> dict[str, Any]:
        """Start training ``actor_id``'s identity LoRA (raises KeyError / :class:`TrainingRejected`)."""
        with self._lock:
            if self._closed:
                raise TrainingRejected("the app is stopping")
            if self._live is not None:
                raise TrainingRejected("a LoRA is training already; one training runs at a time")
            actor = self.cast.rows.actor(actor_id)
            if actor is None:
                raise KeyError(actor_id)
            ready = dataset.readiness(self.cast.rows.photos(actor_id))
            if not ready["can_train"]:
                raise TrainingRejected(ready["note"])
            busy = self.host.training_busy_reason()
            if busy:
                raise TrainingRejected(busy)
            job_id = f"train_{uuid.uuid4().hex[:16]}"
            self.rows.insert(job_id, actor_id, recipe.recipe_summary(self.steps))
            live = _Live(job_id, actor_id, actor["name"], actor["trigger"], total=self.steps)
            self._live = live
            self._thread = threading.Thread(target=self._run, args=(live,), name="lora-training", daemon=True)
            self._thread.start()
            _log.info("training job %s started", job_id)
            return self.job_view(live)

    def cancel(self) -> dict[str, Any] | None:
        """Cancel the running job (its process tree is killed); returns its view, None when none runs."""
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
        eta = None
        if live.state == "training" and live.step and live.total and live.step_times:
            per = sum(live.step_times) / len(live.step_times)
            eta = round(per * (live.total - live.step), 1)
        label = LABELS[live.state]
        if live.state == "training" and live.sampling is not None:
            label = SAMPLING_LABEL
        return {"job_id": live.job_id, "actor_id": live.actor_id, "state": live.state, "label": label,
                "step": live.step, "total": live.total, "loss": live.loss, "eta_s": eta,
                "elapsed_s": round(time.time() - live.started, 1), "message": live.message, "lora_id": live.lora_id,
                "running": live.state in ACTIVE, "rendering_paused": live.state in ACTIVE and live.state != "queued"}  # fmt: skip

    def view(self) -> dict[str, Any]:
        """The running job (or None) and each actor's last job, for the Cast screen."""
        with self._lock:
            live = self._live
        latest = self.job_view(live) if live is not None else None
        current = latest if latest is not None and latest["running"] else None  # ended: only its cleanup is left
        last: dict[str, dict[str, Any]] = {}
        for job in self.rows.jobs(limit=200):
            if job["actor_id"] not in last:
                last[job["actor_id"]] = _row_view(job)
        if latest is not None:
            last[latest["actor_id"]] = latest
        return {"running": current, "last": last, "recipe": recipe.recipe_summary(self.steps),
                "min_photos": recipe.MIN_PHOTOS, "good_photos": recipe.GOOD_PHOTOS,
                "paused_note": None if current is None else PAUSED_NOTE.format(name=current_name(live),
                                                                              minutes=minutes(self.steps))}  # fmt: skip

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

    def _run(self, live: _Live) -> None:
        paused = reloaded = False
        outcome = ("failed", "the job ended without a result")
        job_dir = Path(self.settings.training_jobs_dir) / live.job_id
        try:
            self._set(live, "preparing")
            transformer = self._assets(self.settings)
            encoder, vae = self._base_files(self.settings)
            self._check(live)
            python = self._environment(self.settings, lambda line: _log.info("%s", line))
            self._check(live)
            photos = self.cast.rows.photos(live.actor_id)
            stills = dataset.stills_of(photos, Path(self.cast.root) / live.actor_id)
            try:
                summary = dataset.write_dataset(stills, job_dir)
            except dataset.DatasetRejected as exc:
                raise TrainingFailed(str(exc)) from None
            self.rows.update(live.job_id, {"dataset_json": summary})
            paths = recipe.Paths(job_dir, Path(transformer), Path(encoder), Path(vae))
            config = recipe.trainer_config(paths, live.trigger, steps=self.steps, checkpoint_every=self.checkpoint_every)
            paths.config_file.write_text(json.dumps(config, indent=1) + "\n", encoding="utf-8")
            self._check(live)
            self._set(live, "pausing")
            self.host.pause_renders(PAUSED_NOTE.format(name=live.name, minutes=minutes(self.steps)))
            paused = True
            self._hand_off(live)
            self._check(live)
            self._set(live, "preprocessing", step=None)
            self._phase(live, python, "preprocess", paths)
            self._set(live, "loading", step=None)
            done = self._phase(live, python, "train", paths)
            self._check(live)
            self._set(live, "exporting", step=live.total)
            lora_id = self._export(live, done, summary)
            self.cast.bind_trained_lora(live.actor_id, lora_id)
            self._set(live, "restarting", lora_id=lora_id)
            reload = self.host.reload_models()
            reloaded = True
            if lora_id in reload.get("loaded", ()):
                message = f"Bound: {lora_id}. Scenes with {live.name} use it from the next segment."
            else:
                message = (f"Bound: {lora_id}, but not loaded now: at most two identity LoRAs load at once "
                           "(see Settings → Models).")  # fmt: skip
            if reload.get("worker_error"):
                message += f" Rendering did not restart ({reload['worker_error']}); the next segment tries again."
            outcome = ("done", message)
        except _Cancelled:
            outcome = ("cancelled", live.message or "Cancelled.")
        except Exception as exc:  # noqa: BLE001 - every failure ends the job with a plain message
            if live.cancel.is_set():
                outcome = ("cancelled", live.message or "Cancelled.")
            else:
                text = str(exc) if isinstance(exc, TrainingFailed) else f"{type(exc).__name__}: {exc}"
                _log.warning("training job %s failed in %s: %s", live.job_id, live.state, text.splitlines()[0][:300])
                outcome = ("failed", f"Training failed while {LABELS[live.state].lower()}: {text}"[:1500])
        finally:
            try:
                if paused and not self._closed:
                    if not reloaded:
                        self._set(live, "restarting")
                        self.host.reload_models()  # the worker restarts on the same models (warm)
                    self.host.resume_renders()
                elif paused:
                    self.host.resume_renders()
            except Exception as exc:  # noqa: BLE001 - reported; the next render starts the worker lazily
                _log.warning("training job %s: restarting rendering failed: %s", live.job_id, str(exc)[:300])
                try:
                    self.host.resume_renders()
                except Exception:  # noqa: BLE001
                    pass
            self._cleanup(live.job_id)
            self._finish(live, *outcome)  # after rendering resumed: an ended job means rendering is back
            with self._lock:
                if self._live is live:
                    self._live = None

    def _hand_off(self, live: _Live) -> None:
        """Stop the video model (and klein) and check that what the trainer needs is free (post-S13 C2a)."""
        from i_am_the_director_now.training import handoff

        before = self._measure()
        released = self.host.stop_renderer()
        after = self._measure()
        live.handoff = {"before": before, "after": after, "freed": handoff.freed(before, after),
                        "released": released, "need": {"vram_free_gib": recipe.HANDOFF_VRAM_FREE_GIB,
                                                       "host_avail_gib": recipe.HANDOFF_HOST_FREE_GIB}}  # fmt: skip
        _log.info("training job %s: hand-off %s", live.job_id, json.dumps(live.handoff, default=str))
        short = handoff.shortfall(after, recipe.HANDOFF_VRAM_FREE_GIB, recipe.HANDOFF_HOST_FREE_GIB)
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
                "validation_setup_s": live.validation_setup_s, "samples_added_s": samples_added_s(live)}  # fmt: skip

    def _phase(self, live: _Live, python: Path, command: str, paths: recipe.Paths) -> dict[str, Any]:
        """Run one driver command to its end, following its events; returns the ``done`` event (train)."""
        env = child_environment(drop_names=("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "CONDA_PREFIX"),
                                extra={"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})  # fmt: skip
        args = [str(python), "-I", "-m", "i_am_the_director_now.training.driver", command, str(paths.config_file),
                str(paths.events_file)]  # fmt: skip
        Path(self.settings.logs_dir).mkdir(parents=True, exist_ok=True)
        offset = paths.events_file.stat().st_size if paths.events_file.exists() else 0
        self._check(live)
        child = self._spawn(args, env=env, cwd=paths.job_dir, log_file=Path(self.settings.logs_dir) / LOG_NAME)
        live.child = child
        done: dict[str, Any] = {}
        try:
            while True:
                try:
                    code = child.wait(self.poll_s)
                except subprocess.TimeoutExpired:
                    code = None
                offset = self._follow(live, paths.events_file, offset, done)
                if code is not None:
                    break
                if live.cancel.is_set():
                    child.terminate_tree()
                    raise _Cancelled()
            child.drain(5.0)
        finally:
            live.child = None
        self._check(live)
        if code != 0:
            refused = next((h for h in live.handoff.get("driver", ()) if not h.get("ok", True)), None)
            if refused is not None:
                raise TrainingFailed(f"not enough memory for the trainer: {refused.get('reason')}")
            excerpt = crash_excerpt(child.output.lines()).strip().splitlines()
            reason = exception_line(child.output.lines()) or next(
                (line.strip() for line in reversed(excerpt) if line.strip() and not line.startswith(" ")), "no output")
            raise TrainingFailed(f"the {command} step stopped (exit {describe_exit_code(code)}): {reason[:400]}; "
                                 f"see logs\\{LOG_NAME}")  # fmt: skip
        if command == "train" and "checkpoint" not in done:
            raise TrainingFailed("the trainer ended without a checkpoint; see logs\\" + LOG_NAME)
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
        elif kind == "validation_setup":
            live.validation_setup_s = float(event.get("s") or 0.0)
        elif kind == "sampling":
            live.sampling = int(event.get("step") or 0)
        elif kind == "sample":
            live.sampling = None
            live.samples.append({"step": int(event.get("step") or 0), "file": str(event.get("file")),
                                 "s": float(event.get("s") or 0.0)})  # fmt: skip
        elif kind == "load":
            live.step, live.total = int(event.get("blocks", 0)), int(event.get("total", 0))
        elif kind == "phase" and event.get("phase") == "train":
            self._set(live, "training", step=0, total=int(event.get("total") or self.steps))
        elif kind == "step":
            live.step, live.total = int(event["step"]), int(event.get("total") or live.total or self.steps)
            if event.get("loss") is not None:
                live.loss = round(float(event["loss"]), 5)
                live.losses.append((live.step, live.loss))
            if event.get("step_s") is not None:
                live.step_times.append(float(event["step_s"]))
        elif kind == "done":
            done.update(event)

    def _export(self, live: _Live, done: dict[str, Any], summary: dict[str, Any]) -> str:
        from i_am_the_director_now.models.lora import IDENTITY, LoraRejected

        weights = Path(done["checkpoint"])
        training_dir = Path(self.settings.training_dir)
        lora_id = export.lora_id_for(live.actor_id, export.next_version(training_dir, live.actor_id))
        metadata = export.metadata_for(trigger=live.trigger, actor_id=live.actor_id, job_id=live.job_id,
                                       steps=int(done.get("step") or self.steps), recipe=recipe.recipe_summary(self.steps),
                                       trainer=TRAINER, dataset=summary, base_model=recipe.BASE_MODEL_LABEL)  # fmt: skip
        try:
            folder = export.install(training_dir, live.actor_id, lora_id, weights, metadata)
        except (OSError, export.ExportError) as exc:
            raise TrainingFailed(f"the LoRA could not be saved: {exc}") from None
        try:
            found = self._detect(self.settings, folder)
        except (LoraRejected, OSError) as exc:
            export.withdraw(training_dir, lora_id)
            raise TrainingFailed(f"the saved LoRA did not pass the LoRA checks: {exc}") from None
        if found.kind != IDENTITY or found.trigger != live.trigger:
            export.withdraw(training_dir, lora_id)
            raise TrainingFailed(f"the saved LoRA was detected as {found.kind} with trigger {found.trigger!r}")
        try:
            self._save_result(live, lora_id, int(done.get("step") or self.steps))
        except (OSError, export.ExportError, ValueError) as exc:  # the LoRA is good; only its result view is missing
            _log.warning("training job %s: the training result was not saved: %s", live.job_id, str(exc)[:300])
        return lora_id

    def _save_result(self, live: _Live, lora_id: str, steps: int) -> None:
        """The loss curve and the result samples into ``training\\results\\<lora id>`` (post-S13 C2a)."""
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
        trainings made it), with file URLs; None without one (post-S13 C2a)."""
        if not lora_id or not lora_id.startswith(f"{actor_id}-"):
            return None
        result = export.read_result(Path(self.settings.training_dir), lora_id)
        if result is None:
            return None
        url = f"/training/results/{lora_id}/"
        loss = result.get("loss") or []
        stride = max(1, len(loss) // RESULT_LOSS_POINTS)
        comparison = result.get("comparison")
        if comparison:
            comparison = {**{k: v for k, v in comparison.items() if k not in ("with", "without")},
                          "without_url": url + comparison["without"], "with_url": url + comparison["with"]}  # fmt: skip
        return {"lora_id": lora_id, "job_id": result.get("job_id"), "steps": result.get("steps"),
                "loss": loss[::stride], "samples": [{"step": s["step"], "url": url + s["file"]}
                                                    for s in result.get("samples") or ()],
                "comparison": comparison, "added_s": result.get("added_s"), "model": result.get("model")}  # fmt: skip

    def _cleanup(self, job_id: str) -> None:
        job_dir = Path(self.settings.training_jobs_dir) / job_id
        for name in ("precomputed", "out"):
            shutil.rmtree(job_dir / name, ignore_errors=True)


SAMPLING_LABEL = "Rendering a result sample"
RESULT_LOSS_POINTS = 300  # loss points the Cast's curve gets


def samples_added_s(live: _Live) -> float | None:
    """The training time the result samples added: the prompt caching and every validation (post-S13 C2a)."""
    if live.validation_setup_s is None and not live.samples:
        return None
    per_step = {s["step"]: s["s"] for s in live.samples}
    return round((live.validation_setup_s or 0.0) + sum(per_step.values()), 1)


def minutes(steps: int) -> int:
    """The rough duration of a training on the target machine (measured, post-S13 L1b), for the paused note."""
    return max(5, round((steps * recipe.MEASURED_STEP_S + recipe.MEASURED_OVERHEAD_S) / 60))


def current_name(live: _Live | None) -> str:
    return live.name if live is not None else "an actor"


def _row_view(job: dict[str, Any]) -> dict[str, Any]:
    return {"job_id": job["job_id"], "actor_id": job["actor_id"], "state": job["state"], "label": LABELS[job["state"]],
            "step": job["step"], "total": job["total"], "loss": job["loss"], "eta_s": None, "elapsed_s": None,
            "message": job["message"], "lora_id": job["lora_id"], "running": job["state"] in ACTIVE,
            "rendering_paused": False, "finished_at": job["finished_at"]}  # fmt: skip

