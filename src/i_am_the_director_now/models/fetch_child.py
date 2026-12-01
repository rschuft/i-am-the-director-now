"""A confirmed model download in its own process: ``python -I -m i_am_the_director_now.models.fetch_child
<request.json> <events.jsonl>`` (started by ``training/downloads.py`` after the user said yes).

* **The same fetch.** :func:`downloader.run_fetch` with the request's bundles, every one required (an optional bundle's
  failure fails the download): the same pins, size and SHA-256 verification in the staging folder, the same move into
  place, lock and verified-manifest update as ``models fetch``. The Hub library finds the account's credentials by its
  own defaults; nothing here reads, logs or passes them.
* **URL files** (W16): a model that is not on the Hub (the face detector, from the OpenCV Zoo) is fetched the same way:
  into its folder's staging folder, its size and SHA-256 verified there, then one rename into place.
* **Builds** (W17): the training environment is built here, after the files, by the app's own
  ``training.environment.ensure_environment`` (pinned packages with their hashes, the pinned trainer commit, the import
  probe); its progress is one step at a time over the estimated size, and a failure deletes the half-built venv.
* **Events.** JSON lines appended to ``events.jsonl``: ``downloading`` (a file starts: bundle, path, bytes),
  ``progress`` (``done`` bytes of that file, read from its staging folder about twice a second), ``verifying``,
  ``verified``, ``failed`` (bundle, ``kind``: ``access`` / ``network`` / ``mismatch`` / ``space`` / ``failed`` / a
  build's (:class:`BuildFailed`), and the technical ``detail`` for the log) and ``done`` (the exit code, and whether torch was ever imported: never).
* **Stopping.** Its own process so the app can stop it at any byte (Cancel, the app stopping): the app kills it and
  deletes the staging folder; a file is only ever in its place after it verified. Never touches the GPU.
"""

from __future__ import annotations

import errno
import json
import sys
import threading
import time
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

from i_am_the_director_now.models import downloader
from i_am_the_director_now.models.manifest import BundleSpec

PROGRESS_EVERY_S = 0.5


def spec_to_json(spec: BundleSpec) -> dict[str, Any]:
    return {"name": spec.name, "label": spec.label, "repo_id": spec.repo_id, "revision": spec.revision,
            "files": list(spec.files), "gated": spec.gated, "optional": spec.optional, "target": spec.target,
            "on_request": spec.on_request, "placement": [list(p) for p in spec.placement], "legacy": spec.legacy}  # fmt: skip


def spec_from_json(data: dict[str, Any]) -> BundleSpec:
    return BundleSpec(name=str(data["name"]), label=str(data["label"]), repo_id=str(data["repo_id"]),
                      revision=data.get("revision"), files=tuple(data["files"]), gated=bool(data.get("gated")),
                      optional=bool(data.get("optional")), target=data.get("target"),
                      on_request=bool(data.get("on_request")),
                      placement=tuple((str(a), str(b)) for a, b in data.get("placement") or ()),
                      legacy=data.get("legacy"))  # fmt: skip


class Events:
    """Appends one JSON line per event (thread-safe: the progress reader writes too)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()

    def emit(self, event: str, **data: Any) -> None:
        line = json.dumps({"event": event, **data}) + "\n"
        with self._lock, open(self.path, "a", encoding="utf-8") as fh:
            fh.write(line)
            fh.flush()


def staged_bytes(staging: Path) -> int:
    """Bytes written so far in a staging folder (the partial file, or the finished one)."""
    total = 0
    try:
        for path in staging.rglob("*"):
            try:
                if path.is_file() and not path.name.endswith(".metadata") and not path.name.endswith(".lock"):
                    total += path.stat().st_size
            except OSError:
                continue
    except OSError:
        return 0
    return total


class _Progress:
    """Reports the file being downloaded, about twice a second, until it is told to stop."""

    def __init__(self, events: Events, every_s: float = PROGRESS_EVERY_S) -> None:
        self.events = events
        self.every_s = every_s
        self._current: dict[str, Any] | None = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="download-progress", daemon=True)
        self._thread.start()

    def __call__(self, event: dict[str, Any]) -> None:
        kind = event.pop("event")
        staging = event.pop("staging", None)
        with self._lock:
            self._current = {**event, "staging": staging} if kind == "downloading" else None
        self.events.emit(kind, **event)

    def _loop(self) -> None:
        while not self._stop.wait(self.every_s):
            with self._lock:
                current = self._current
            if current is None or current.get("staging") is None:
                continue
            done = min(staged_bytes(Path(current["staging"])), int(current["bytes"]))
            self.events.emit("progress", bundle=current["bundle"], path=current["path"], done=done,
                             total=int(current["bytes"]))  # fmt: skip

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(5.0)


URL_TIMEOUT_S = 120.0  # a ceiling on one stalled read, not an estimate


def fetch_url(item: dict[str, Any], progress: Callable[[dict[str, Any]], None],
              opener: Callable[..., Any] = urllib.request.urlopen) -> None:  # fmt: skip
    """Fetch one URL file (``name``, ``url``, ``path``, ``bytes``, ``sha256``, ``folder``) into its folder's staging
    folder, verify it there and move it into place (raises :class:`downloader.ModelAssetError`). Already there and
    verified: nothing is fetched."""
    folder = Path(item["folder"])
    target = folder / item["path"]
    locked = downloader.LockedFile(item["path"], int(item["bytes"]), str(item["sha256"]), downloader.VERIFIED)
    if downloader.check_file(target, locked) is None:
        progress({"event": "verified", "bundle": item["name"], "path": item["path"], "bytes": 0})
        return
    downloader.clear_staging(folder)
    staging = downloader.staging_dir(folder)
    staging.mkdir(parents=True, exist_ok=True)
    staged = staging / item["path"]
    progress({"event": "downloading", "bundle": item["name"], "path": item["path"], "bytes": int(item["bytes"]),
              "staging": str(staging)})  # fmt: skip
    try:
        with opener(item["url"], timeout=URL_TIMEOUT_S) as response, open(staged, "wb") as out:
            while block := response.read(1 << 16):
                out.write(block)
    except OSError as exc:
        downloader.clear_staging(folder)
        if getattr(exc, "errno", None) == errno.ENOSPC:
            raise downloader.InsufficientDiskSpaceError(f"{item['name']}: the disk filled up") from None
        raise downloader.ModelNetworkError(f"{item['url']}: {type(exc).__name__}: {exc}") from None
    progress({"event": "verifying", "bundle": item["name"], "path": item["path"], "bytes": int(item["bytes"])})
    problem = downloader.check_file(staged, locked)
    if problem is not None:
        downloader.clear_staging(folder)
        raise downloader.DownloadMismatchError(f"{item['url']}: downloaded bytes do not match the pin ({problem})")
    downloader.place_verified(staged, target)
    downloader.clear_staging(folder)
    progress({"event": "verified", "bundle": item["name"], "path": item["path"], "bytes": int(item["bytes"])})


class BuildFailed(Exception):
    """A build did not finish (``kind``: ``network`` when a package or the trainer could not be fetched,
    ``check_stopped`` / ``check_stuck`` when its check took too long and was ended / could not be, else ``build``);
    nothing it made is used (the half-built environment is deleted)."""

    def __init__(self, message: str, kind: str) -> None:
        super().__init__(message)
        self.kind = kind


BUILD_STEPS = 4  # the venv, the hashed packages, the trainer, the import probe (training/environment.py)
_NETWORK_WORDS = ("failed to fetch", "failed to download", "connect", "network", "dns", "timed out", "resolve host")


def build_environment(item: dict[str, Any], progress: Callable[[dict[str, Any]], None],
                      log: Callable[[str], None], *, ensure: Callable[..., Any] | None = None) -> None:  # fmt: skip
    """W17: build the training environment exactly as the app would (``training.environment.ensure_environment``, its
    pinned packages and trainer commit); each finished step is reported as progress over the estimate ``bytes``.
    Raises :class:`BuildFailed`."""
    from types import SimpleNamespace

    from i_am_the_director_now.training import environment

    ensure = ensure or environment.ensure_environment
    settings = SimpleNamespace(**{k: Path(item[k]) for k in ("training_venv_dir", "venv_dir", "tools_dir", "cache_dir",
                                                                 "components_lock_file")})  # fmt: skip
    total = int(item.get("bytes") or 0)
    name = str(item["name"])
    progress({"event": "downloading", "bundle": name, "path": "training-venv", "bytes": total, "staging": None})
    steps = 0

    def step(line: str) -> None:
        nonlocal steps
        log(line)
        if line.startswith("training environment: ") and not line.startswith("training environment: building"):
            steps = min(BUILD_STEPS, steps + 1)
            progress({"event": "progress", "bundle": name, "path": "training-venv",
                      "done": total * steps // (BUILD_STEPS + 1), "total": total})  # fmt: skip

    try:
        ensure(settings, step, build=True)
    except environment.CheckStopped as exc:
        raise BuildFailed(str(exc), "check_stopped" if exc.gone else "check_stuck") from None
    except environment.TrainingEnvironmentError as exc:
        text = str(exc)
        kind = "network" if any(w in text.lower() for w in _NETWORK_WORDS) else "build"
        raise BuildFailed(text, kind) from None
    progress({"event": "verifying", "bundle": name, "path": "training-venv", "bytes": total})
    progress({"event": "verified", "bundle": name, "path": "training-venv", "bytes": total})


def main(argv: list[str] | None = None, *, hub: Any = None, every_s: float = PROGRESS_EVERY_S) -> int:
    """``hub``: the Hub client (default: ``huggingface_hub``'s; a test hands in its own)."""
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 2:
        print("usage: python -I -m i_am_the_director_now.models.fetch_child <request.json> <events.jsonl>",
              file=sys.stderr)  # fmt: skip
        return 2
    request = json.loads(Path(args[0]).read_text(encoding="utf-8"))
    events = Events(Path(args[1]))
    specs = [spec_from_json(s) for s in request["bundles"]]
    urls = list(request.get("urls") or [])
    builds = list(request.get("builds") or [])
    log: Callable[[str], None] = lambda line: print(line, flush=True)  # noqa: E731
    if hub is None and specs:
        downloader.configure_hub_environment(Path(request["hub_cache"]))
        from huggingface_hub.utils import disable_progress_bars

        disable_progress_bars()  # the progress is the events'; the log keeps the fetch's own lines
        hub = downloader.HfHubClient(Path(request["repo_root"]))
    progress = _Progress(events, every_s)

    def failed(spec: BundleSpec, exc: downloader.ModelAssetError) -> None:
        events.emit("failed", bundle=spec.name, kind=exc.kind, detail=str(exc)[:1000])

    started = time.perf_counter()
    code = downloader.EXIT_OK
    try:
        if specs:
            code = downloader.run_fetch(specs, lock_path=Path(request["lock"]),
                                        downloaded_root=Path(request["downloaded_root"]),
                                        manifest_path=Path(request["manifest"]), hub=hub, log=log, error=log,
                                        required=True, progress=progress, failed=failed)  # fmt: skip
        for item in urls if code == downloader.EXIT_OK else ():
            try:
                fetch_url(item, progress)
                log(f"[models] {item['name']}: {item['path']} verified ({item['bytes']} bytes)")
            except downloader.ModelAssetError as exc:
                events.emit("failed", bundle=item["name"], kind=exc.kind, detail=str(exc)[:1000])
                log(f"[models] {item['name']}: ERROR: {exc}")
                code = exc.exit_code
                break
        for item in builds if code == downloader.EXIT_OK else ():
            try:
                build_environment(item, progress, log)
                log(f"[models] {item['name']}: built")
            except BuildFailed as exc:
                events.emit("failed", bundle=item["name"], kind=exc.kind, detail=str(exc)[:1000])
                log(f"[models] {item['name']}: ERROR: {exc}")
                code = downloader.EXIT_FAILED
                break
    finally:
        progress.stop()
    events.emit("done", code=code, s=round(time.perf_counter() - started, 2), torch_loaded="torch" in sys.modules)
    return code


if __name__ == "__main__":
    sys.exit(main())
