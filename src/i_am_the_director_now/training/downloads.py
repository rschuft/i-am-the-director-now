"""The models an actor LoRA training needs, downloaded when the Owner says yes.

The Owner's words of 2026-11-27: "Yes, if we need it for an operation, it needs to be downloaded. It's fine to confirm,
but if they say no, no training will happen."

* **What a training needs** (:data:`REQUIREMENTS`): the LTX-2.5 dev transformer, always (``models.training_assets``);
  BiRefNet when the background setting uses it (``backgrounds.USES_MODEL``, every setting but "keep": it finds the
  person for the mask, for "Face and hair only" and for the replaced backgrounds, ``models.birefnet``). A model is
  needed when it is missing or does not match its pin (``status`` of the dev transformer: missing, wrong size, a
  recorded hash mismatch; BiRefNet: ``find_model``).
* **Asking** (:meth:`ModelDownloads.offer`). Train asks first (``TrainingRunner.start`` raises ``ModelsNeeded`` with the
  offer): each model with its size, the free space on the drive that will hold it, and whether that space covers the
  sizes plus :data:`~..models.downloader.DISK_MARGIN_BYTES`; without it there is no Download, only the space needed and
  Settings -> Storage. No is no: nothing is created, queued or downloaded.
* **Downloading** (:meth:`ModelDownloads.start`). One download at a time, in its own windowless process
  (``models/fetch_child.py``, kill-on-close job): the same fetch as ``models fetch`` (pins, size and SHA-256 verified in
  the bundle's staging folder, then one rename into place, the lock and the verified manifest updated, the Hub
  library's own credentials). Progress (bytes, %, the model) is read from its events; Cancel kills it and deletes the
  staging folder. Rendering, scenes and the director keep working: nothing is paused, the GPU is never used.
* **Then training.** When every model verifies, the training starts exactly as Train would have started it with the
  files there. A failure (network, a gated repository the account cannot open, a checksum mismatch, the disk filling up)
  is said in plain words, nothing is left in a model's place, no training starts, and the same question is asked again.
* **Restarts.** Nothing is persisted: a download the app stopping interrupted leaves only a staging folder, which the
  next start deletes; the training is not started after a restart (Train asks again).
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
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from i_am_the_director_now.childproc import ManagedChild, child_environment, describe_exit_code
from i_am_the_director_now.models import downloader
from i_am_the_director_now.models.manifest import BIREFNET, LTX_DEV_TRANSFORMER, BundleSpec, ModelLock
from i_am_the_director_now.training import backgrounds

_log = logging.getLogger("i_am_the_director_now.training")

FOLDER = "model-downloads"  # under .local\cache: the request and the events of the current download
LOG_NAME = "model-downloads.log"
CHILD_MODULE = "i_am_the_director_now.models.fetch_child"


@dataclass(frozen=True)
class Requirement:
    """A model a training may need: its bundle, its name on the page, whether it is needed now (missing or not
    matching its pin) and for which background settings."""

    spec: BundleSpec
    label: str
    needed: Callable[[Any], bool]
    for_mode: Callable[[str], bool] = lambda mode: True


def _dev_transformer_needed(settings: Any) -> bool:
    from i_am_the_director_now.models.training_assets import status

    return status(settings)["state"] in ("missing", "wrong-size", "mismatch")


def _birefnet_needed(settings: Any) -> bool:
    from i_am_the_director_now.models import birefnet

    return birefnet.pinned(settings) is not None and birefnet.find_model(settings).path is None


REQUIREMENTS = (
    Requirement(LTX_DEV_TRANSFORMER, "LTX-2.5 dev transformer", _dev_transformer_needed),
    Requirement(BIREFNET, "BiRefNet background removal", _birefnet_needed,
                lambda mode: mode in backgrounds.USES_MODEL),
)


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


def offer_text(models: Sequence[dict[str, Any]]) -> str:
    listed = ", ".join(f"{m['label']} ({size_text(m['bytes'])})" for m in models)
    if len(models) == 1:
        return (f"Training needs a model that isn't downloaded yet: {listed}. Download it now? "
                "Training starts when it's ready.")  # fmt: skip
    return (f"Training needs {len(models)} models that aren't downloaded yet: {listed}. Download them now? "
            "Training starts when they're ready.")  # fmt: skip


def space_text(drives: Sequence[dict[str, Any]]) -> str:
    short = [d for d in drives if not d["enough"]]
    parts = [f"{d['needed_text']} free on {d['drive']} (the models plus a {size_text(downloader.DISK_MARGIN_BYTES)} "
             f"margin), and {size_text(d['free_bytes'])} is free" for d in short]  # fmt: skip
    return (f"Not enough free space for the download: it needs {'; '.join(parts)}. Free some space "
            "(Settings → Storage shows what can go), then press Train again.")  # fmt: skip


FAILURES = {
    "access": "Hugging Face refused access to {label}: the account this PC is signed in with has not accepted its "
              "license (or no account is signed in). Accept it at https://huggingface.co/{repo}, then download again.",
    "network": "Downloading {label} stopped: the connection to Hugging Face failed.",
    "mismatch": "The downloaded {label} did not match its pinned checksum, so it was deleted.",
    "space": "The disk filled up while downloading {label}; the partial file was deleted. Free some space "
             "(Settings → Storage), then download again.",
    "failed": "Downloading {label} failed.",
}  # fmt: skip
NOTHING_INSTALLED = " Nothing was installed and no training started."


def failure_text(kind: str, label: str, repo: str) -> str:
    return FAILURES.get(kind, FAILURES["failed"]).format(label=label, repo=repo) + NOTHING_INSTALLED


class DownloadBusy(RuntimeError):
    """A download runs already (one at a time); the message is user-facing."""


@dataclass
class _Live:
    actor_id: str
    name: str  # the actor's name: shown to the user, never logged
    mode: str  # the background setting the models were chosen for
    models: list[dict[str, Any]]
    on_ready: Callable[[str], None]
    state: str = "downloading"  # downloading | verifying | starting
    index: int = 0  # the model being downloaded
    file_done: int = 0
    completed: int = 0  # bytes of the files already verified
    started: float = field(default_factory=time.time)
    failure: dict[str, Any] | None = None
    child: Any = None
    cancel: threading.Event = field(default_factory=threading.Event)


class ModelDownloads:
    """The Cast training's model downloads (one at a time)."""

    def __init__(self, settings: Any, requirements: Sequence[Requirement] = REQUIREMENTS, *,
                 spawn: Callable[..., Any] = ManagedChild,
                 child_args: Callable[[Path, Path], list[str]] | None = None,
                 env: dict[str, str] | None = None,
                 disk_free: Callable[[Path], int] = lambda p: shutil.disk_usage(p).free,
                 poll_s: float = 0.2) -> None:  # fmt: skip
        self.settings = settings
        self.requirements = tuple(requirements)
        self._spawn = spawn
        self._child_args = child_args or (lambda request, events: [sys.executable, "-I", "-m", CHILD_MODULE,
                                                                   str(request), str(events)])  # fmt: skip
        self._env = env
        self._disk_free = disk_free
        self.poll_s = poll_s
        self._lock = threading.RLock()
        self._live: _Live | None = None
        self._thread: threading.Thread | None = None
        self._last: dict[str, Any] | None = None  # the last download's failure (or cancellation), for the page
        self._closed = False
        self.recovered = self._recover()

    # -- what is needed ----------------------------------------------------------------------------

    def _bundle_dir(self, spec: BundleSpec) -> Path:
        return Path(self.settings.models_downloaded_dir).joinpath(*spec.directory.split("/"))

    def _recover(self) -> list[str]:
        """A download the app stopping interrupted left its staging folder: delete it (never installed)."""
        cleared = []
        for req in self.requirements:
            if downloader.staging_dir(self._bundle_dir(req.spec)).exists():
                downloader.clear_staging(self._bundle_dir(req.spec))
                cleared.append(req.spec.name)
        return cleared

    def missing(self, mode: str) -> list[Requirement]:
        """The models a training with background setting ``mode`` needs and does not have (verified)."""
        return [r for r in self.requirements if r.for_mode(mode) and r.needed(self.settings)]

    def _sizes(self) -> dict[str, int]:
        try:
            lock = ModelLock.load(Path(self.settings.models_lock_file))
        except (OSError, ValueError):
            return {}
        return {name: sum(f.bytes for f in b.files) for name, b in lock.bundles.items()}

    def offer(self, mode: str) -> dict[str, Any] | None:
        """The question Train asks when models are missing (None: nothing to download)."""
        missing = self.missing(mode)
        if not missing:
            return None
        sizes = self._sizes()
        models, drives = [], {}
        for req in missing:
            where = _existing(self._bundle_dir(req.spec))
            drive = _drive(where)
            if drive not in drives:
                drives[drive] = {"drive": drive, "free_bytes": self._disk_free(where), "bytes": 0}
            size = sizes.get(req.spec.name)
            drives[drive]["bytes"] += size or 0
            models.append({"name": req.spec.name, "label": req.label, "bytes": size, "size_text": size_text(size),
                           "gated": req.spec.gated, "drive": drive, "free_bytes": drives[drive]["free_bytes"]})  # fmt: skip
        for d in drives.values():
            d["needed_bytes"] = d["bytes"] + downloader.DISK_MARGIN_BYTES
            d["needed_text"] = size_text(d["needed_bytes"])
            d["enough"] = d["free_bytes"] >= d["needed_bytes"]
        enough = all(d["enough"] for d in drives.values())
        total = sum(m["bytes"] or 0 for m in models)
        return {"models": models, "bytes": total, "size_text": size_text(total), "drives": list(drives.values()),
                "enough_space": enough, "text": offer_text(models),
                "space_text": None if enough else space_text(list(drives.values()))}  # fmt: skip

    # -- the download -----------------------------------------------------------------------------

    @property
    def running(self) -> bool:
        with self._lock:
            return self._live is not None

    def busy_text(self) -> str:
        with self._lock:
            live = self._live
        who = f"{live.name}'s training" if live is not None else "a training"
        return f"The models for {who} are downloading; one download runs at a time."

    def start(self, actor_id: str, name: str, mode: str, on_ready: Callable[[str], None]) -> dict[str, Any]:
        """Download what a training of ``actor_id`` needs, then call ``on_ready(actor_id)`` (raises
        :class:`DownloadBusy`, or ``ValueError`` when nothing is missing or the space does not cover it)."""
        with self._lock:
            if self._closed:
                raise DownloadBusy("the app is stopping")
            if self._live is not None:
                raise DownloadBusy(self.busy_text())
            offer = self.offer(mode)
            if offer is None:
                raise ValueError("nothing to download")
            if not offer["enough_space"]:
                raise ValueError(offer["space_text"])
            missing = {r.spec.name: r for r in self.missing(mode)}
            folder = Path(self.settings.cache_dir) / FOLDER
            folder.mkdir(parents=True, exist_ok=True)
            request, events = folder / "request.json", folder / "events.jsonl"
            from i_am_the_director_now.models.fetch_child import spec_to_json

            request.write_text(json.dumps({
                "bundles": [spec_to_json(missing[m["name"]].spec) for m in offer["models"]],
                "lock": str(self.settings.models_lock_file),
                "downloaded_root": str(self.settings.models_downloaded_dir),
                "manifest": str(self.settings.bundle_manifest_file),
                "hub_cache": str(Path(self.settings.cache_dir) / "huggingface"),
                "repo_root": str(self.settings.repo_root),
            }, indent=1) + "\n", encoding="utf-8")  # fmt: skip
            events.write_bytes(b"")
            live = _Live(actor_id, name, mode, [dict(m, repo=missing[m["name"]].spec.repo_id) for m in offer["models"]],
                         on_ready)  # fmt: skip
            env = self._env if self._env is not None else child_environment(
                drop_names=("PYTHONPATH", "PYTHONHOME"), extra={"CUDA_VISIBLE_DEVICES": "-1"})  # fmt: skip
            Path(self.settings.logs_dir).mkdir(parents=True, exist_ok=True)
            live.child = self._spawn(self._child_args(request, events), env=env, cwd=folder,
                                     log_file=Path(self.settings.logs_dir) / LOG_NAME)  # fmt: skip
            self._live = live
            self._last = None
            self._thread = threading.Thread(target=self._run, args=(live, events), name="model-download", daemon=True)
            self._thread.start()
            _log.info("model download for a training started: %s", ", ".join(m["name"] for m in live.models))
            return self.view()

    def cancel(self) -> dict[str, Any] | None:
        """Stop the download (its process is killed, its staging folder deleted); no training starts. Without one,
        forget the last failure or cancellation. Returns the view, or None when there was nothing."""
        with self._lock:
            live = self._live
            if live is None:
                if self._last is None:
                    return None
                self._last = None
                return {"state": "dismissed", "running": False}
        live.cancel.set()
        self._kill(live)
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(30.0)
        return self.view()

    def close(self) -> None:
        """The app is stopping: kill a running download (nothing is installed half-way, no training starts)."""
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

    def _offer_again(self, mode: str) -> dict[str, Any] | None:
        try:
            return self.offer(mode)
        except Exception as exc:  # noqa: BLE001 - the page then asks through Train
            _log.warning("model download: the question could not be prepared again: %s", str(exc)[:300])
            return None

    def _end(self, live: _Live, code: int | None) -> None:
        for model in live.models:  # whatever did not reach its place is deleted (never reused)
            downloader.clear_staging(self._bundle_dir(next(r.spec for r in self.requirements
                                                           if r.spec.name == model["name"])))  # fmt: skip
        ready = False
        if live.cancel.is_set():
            last = None if self._closed else {"state": "cancelled", "actor_id": live.actor_id,
                                              "message": "Download cancelled; nothing was installed and no training "
                                                         "started."}  # fmt: skip
            _log.info("model download for a training cancelled")
        elif live.failure is not None or code != 0:
            failure = live.failure or {}
            model = next((m for m in live.models if m["name"] == failure.get("bundle")), live.models[live.index]
                         if live.index < len(live.models) else live.models[-1])  # fmt: skip
            kind = failure.get("kind") or "failed"
            message = failure_text(kind, model["label"], model["repo"])
            if not failure:
                message = (f"Downloading {model['label']} stopped (exit {describe_exit_code(code)})."
                           + NOTHING_INSTALLED)  # fmt: skip
            _log.warning("model download for a training failed (%s, %s): %s", model["name"], kind,
                         str(failure.get("detail") or describe_exit_code(code))[:300])  # fmt: skip
            last = {"state": "failed", "actor_id": live.actor_id, "kind": kind, "message": message,
                    "offer": self._offer_again(live.mode)}  # the same question again
        else:
            last, ready = None, True
            _log.info("model download for a training verified: %s", ", ".join(m["name"] for m in live.models))
        with self._lock:
            self._last = last
            self._live = None
        if ready and not self._closed:
            try:
                live.on_ready(live.actor_id)
            except Exception as exc:  # noqa: BLE001 - said on the page
                with self._lock:
                    self._last = {"state": "failed", "actor_id": live.actor_id, "kind": "start",
                                  "message": f"The models are downloaded, but the training did not start: {exc}"}  # fmt: skip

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
        """The running download (bytes, %, the model) or the last one's failure; None when there is neither."""
        with self._lock:
            live, last = self._live, self._last
            if live is None:
                return None if last is None else {**last, "running": False}
            total = sum(m["bytes"] or 0 for m in live.models)
            done = min(total, live.completed + live.file_done) if total else 0
            model = live.models[min(live.index, len(live.models) - 1)]
            return {"running": True, "state": live.state, "actor_id": live.actor_id, "model": model["label"],
                    "index": live.index + 1, "count": len(live.models), "done_bytes": done, "total_bytes": total,
                    "file_done": live.file_done, "file_bytes": model["bytes"],
                    "percent": None if not total else round(100 * done / total, 1),
                    "elapsed_s": round(time.time() - live.started, 1),
                    "models": [{k: m[k] for k in ("name", "label", "bytes", "size_text")} for m in live.models]}  # fmt: skip
