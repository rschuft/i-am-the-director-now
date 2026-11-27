"""The fixture models, lock and fake Hub of the training-download tests (W11): the unit tests import it, the browser
contract loads it by path (no relative imports).

Two fixture requirements shaped like the real ones (``training/downloads.py``): a gated "dev transformer" in the system
video model's training folder, and a "background removal" model every background setting but "keep" needs; a lock
pinning their sizes and SHA-256; a local HTTP server serving them (``FakeHub``); and the downloads of a training wired to
the app's own download child through ``fake_hub_child.py`` (no Hugging Face, no token).
"""

from __future__ import annotations

import hashlib
import http.server
import sys
import threading
from pathlib import Path

from i_am_the_director_now.childproc import child_environment
from i_am_the_director_now.models import training_assets as assets
from i_am_the_director_now.models.manifest import METADATA_ONLY, BundleSpec, LockedBundle, LockedFile, ModelLock
from i_am_the_director_now.training import backgrounds
from i_am_the_director_now.training.downloads import ModelDownloads, Requirement

TIMEOUT = 30.0

HERE = Path(__file__).resolve().parent
REV = "d" * 40
DEV_BYTES = bytes(range(256)) * (3 * 4096)  # 3 MiB: slow enough to cancel mid-way
BG_BYTES = b"birefnet-fixture-" * 6000
DEV_PATH = "diffusion_models/dev-fixture.safetensors"
DEV_SPEC = BundleSpec("fixture-dev", "fixture-dev", "org/dev", REV, (DEV_PATH,), gated=True, optional=True,
                      target="video/ltx-2.5/training", on_request=True)  # fmt: skip
BG_SPEC = BundleSpec("fixture-bg", "fixture-bg", "org/bg", REV, ("model.safetensors",), optional=True)
DEV_ASSET = assets.TrainingAsset("fixture-dev", DEV_PATH, REV, len(DEV_BYTES), hashlib.sha256(DEV_BYTES).hexdigest(),
                                 "test")  # fmt: skip


def bg_path(settings) -> Path:
    return Path(settings.models_downloaded_dir) / "fixture-bg" / "model.safetensors"


def _bg_needed(settings) -> bool:
    path = bg_path(settings)
    return not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != hashlib.sha256(BG_BYTES).hexdigest()


REQUIREMENTS = (
    Requirement(DEV_SPEC, "Dev transformer", lambda s: assets.status(s, DEV_ASSET)["state"] in
                ("missing", "wrong-size", "mismatch")),  # fmt: skip
    Requirement(BG_SPEC, "Background removal", _bg_needed, lambda mode: mode != backgrounds.KEEP),
)


# --- the fake Hub ---------------------------------------------------------------------------------------------------


class FakeHub(http.server.ThreadingHTTPServer):
    """Serves ``/<repo>/resolve/<rev>/<path>`` and ``/api/models/<repo>/auth-check`` from memory. ``hold_after``: bytes
    sent before the response waits for ``release``; ``drop_after``: bytes after which the connection is closed;
    ``corrupt``: paths served with one byte changed; ``denied``: repositories refusing access."""

    daemon_threads = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)
        self.files = {f"org/dev/resolve/{REV}/{DEV_PATH}": DEV_BYTES, f"org/bg/resolve/{REV}/model.safetensors": BG_BYTES}
        self.hold_after: int | None = None
        self.release = threading.Event()
        self.drop_after: int | None = None
        self.corrupt: set[str] = set()
        self.denied: set[str] = set()
        self.requests: list[str] = []
        self.sent = 0
        threading.Thread(target=self.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()

    @property
    def base(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}"


class _Handler(http.server.BaseHTTPRequestHandler):
    server: FakeHub

    def log_message(self, *args) -> None:
        pass

    def do_GET(self) -> None:  # noqa: N802
        hub = self.server
        path = self.path.lstrip("/")
        hub.requests.append(path)
        if path.startswith("api/models/"):
            repo = path[len("api/models/"):].rsplit("/auth-check", 1)[0]
            self.send_response(403 if repo in hub.denied else 200)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        repo = "/".join(path.split("/")[:2])
        data = hub.files.get(path)
        if repo in hub.denied:
            self.send_response(403)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if data is None:
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if path.split("/resolve/")[-1].split("/", 1)[-1] in hub.corrupt:
            data = bytes([data[0] ^ 0xFF]) + data[1:]  # same size, another hash
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        sent = 0
        try:
            while sent < len(data):
                if hub.drop_after is not None and sent >= hub.drop_after:
                    self.close_connection = True
                    return
                if hub.hold_after is not None and sent >= hub.hold_after:
                    hub.release.wait(TIMEOUT)
                chunk = data[sent:sent + 32 * 1024]
                self.wfile.write(chunk)
                sent += len(chunk)
                hub.sent += len(chunk)
        except OSError:
            return  # the child was killed


def write_lock(settings) -> None:
    def entry(spec, data):
        f = LockedFile(spec.files[0], len(data), hashlib.sha256(data).hexdigest(), METADATA_ONLY)
        return LockedBundle(spec.label, spec.repo_id, REV, spec.gated, (f,))

    Path(settings.repo_root).mkdir(parents=True, exist_ok=True)
    ModelLock({"fixture-dev": entry(DEV_SPEC, DEV_BYTES), "fixture-bg": entry(BG_SPEC, BG_BYTES)}).save(
        Path(settings.models_lock_file))


def make_downloads(settings, hub: FakeHub, *, quota: int = 0, free: int = 10**15, spawned: list | None = None):
    def args(request: Path, events: Path) -> list[str]:
        if spawned is not None:
            spawned.append(request)
        return [sys.executable, "-I", str(HERE / "fake_hub_child.py"), hub.base, str(quota), str(request), str(events)]

    env = child_environment(drop_names=("PYTHONPATH", "PYTHONHOME"), extra={"CUDA_VISIBLE_DEVICES": "-1"})
    return ModelDownloads(settings, REQUIREMENTS, child_args=args, env=env, disk_free=lambda p: free, poll_s=0.02)
