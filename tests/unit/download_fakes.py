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


# --- W16: one fixture model per operation (the shared download service) --------------------------------------------
#
# Shaped like the app's requirements (``models/downloads.py`` ``app_requirements``): the same names (the gates ask for
# them by name), the same operations, each a small file from the fake Hub; the face detector is a URL file served by
# the same server. A model is "installed" when its file is at its place (the fetch verified it).


def _app_spec(name: str, path: str, target: str | None = None, gated: bool = False) -> BundleSpec:
    return BundleSpec(name, name, f"org/{name}", REV, (path,), gated=gated, optional=True, target=target, on_request=True)


APP_SPECS = {
    "duration-head": _app_spec("duration-head", "model_patches/head-fixture.safetensors"),
    "birefnet": _app_spec("birefnet", "model.safetensors"),
    "flux2-klein-4b": _app_spec("flux2-klein-4b", "transformer/klein-fixture.safetensors", "image/flux2-klein-4b"),
    "flux2-klein-4b-outpaint": _app_spec("flux2-klein-4b-outpaint", "outpaint-fixture.safetensors",
                                         "image/flux2-klein-4b/lora/outpaint"),
    "licon-msr-v2": _app_spec("licon-msr-v2", "msr-fixture.safetensors", "video/ltx-2.5/lora/licon-msr-v2"),
    "ic-lora-ingredients": _app_spec("ic-lora-ingredients", "ingredients-fixture.safetensors",
                                     "video/ltx-2.5/lora/ic-lora-ingredients", gated=True),
    "ltx": _app_spec("ltx", "transformer/official-fixture.safetensors", "video/ltx-2.5", gated=True),
    "director": _app_spec("director", "director-fixture.gguf", "language/gemma-4-E2B"),  # W17 (ungated)
}  # fmt: skip
APP_OPERATIONS = {"duration-head": ("length",), "birefnet": ("sheet", "generate"),  # training: W11's fixture-bg
                  "flux2-klein-4b": ("hold", "sheet", "generate", "fit"), "flux2-klein-4b-outpaint": ("fit",),
                  "licon-msr-v2": ("identity",), "ic-lora-ingredients": ("identity",), "ltx": ("scene-model", "video"),
                  "face-detector": ("detection",), "director": ("director",)}  # fmt: skip
DETECTOR_FILE = "face-fixture.onnx"
ZOO_PATH = f"zoo/{DETECTOR_FILE}"


def app_bytes(name: str) -> bytes:
    return f"{name}-fixture-".encode() * 90_000  # 1.5-2.5 MB: its progress shows in MB


def app_path(settings, name: str) -> Path:
    if name == "face-detector":
        return Path(settings.models_downloaded_dir) / "face-detector" / DETECTOR_FILE
    spec = APP_SPECS[name]
    return Path(settings.models_downloaded_dir).joinpath(*spec.directory.split("/"), *spec.files[0].split("/"))


def installed(settings, name: str) -> bool:
    path = app_path(settings, name)
    return path.is_file() and path.stat().st_size == len(app_bytes(name))


def install(settings, name: str) -> None:
    """A model already on disk (as a download would have left it)."""
    path = app_path(settings, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(app_bytes(name))


def write_app_lock(settings) -> None:
    """The fixture lock: W11's two training models and one model per W16 operation."""
    write_lock(settings)
    lock = ModelLock.load(Path(settings.models_lock_file))
    for name, spec in APP_SPECS.items():
        data = app_bytes(name)
        f = LockedFile(spec.files[0], len(data), hashlib.sha256(data).hexdigest(), METADATA_ONLY)
        lock.bundles[name] = LockedBundle(spec.label, spec.repo_id, REV, spec.gated, (f,))
    lock.save(Path(settings.models_lock_file))


def serve_app_models(hub: FakeHub) -> None:
    for name, spec in APP_SPECS.items():
        hub.files[f"{spec.repo_id}/resolve/{REV}/{spec.files[0]}"] = app_bytes(name)
    hub.files[ZOO_PATH] = app_bytes("face-detector")


def app_requirements(hub: FakeHub) -> tuple:
    from i_am_the_director_now.models.downloads import Requirement, UrlFile

    data = app_bytes("face-detector")
    out = [Requirement(spec, f"Fixture {name}", lambda s, n=name: not installed(s, n), operations=APP_OPERATIONS[name])
           for name, spec in APP_SPECS.items()]  # fmt: skip
    out.append(Requirement(None, "Fixture face detector", lambda s: not installed(s, "face-detector"),
                           operations=APP_OPERATIONS["face-detector"],
                           url=UrlFile("face-detector", f"{hub.base}/{ZOO_PATH}", DETECTOR_FILE, len(data),
                                       hashlib.sha256(data).hexdigest(),
                                       lambda s: Path(s.models_downloaded_dir) / "face-detector")))  # fmt: skip
    return (*REQUIREMENTS, *out)


class FakeHubLibrary:
    """W16c: the Hub library's sign-in calls (models.hub_account.HubLibrary), in memory: the real sign-in is never read
    or touched. ``valid``: the tokens Hugging Face accepts; ``accepted``: the repositories whose license the account
    accepted; ``calls``: what was asked (tokens are never kept elsewhere)."""

    NAME = "fixture-user"

    def __init__(self, *, signed_in: bool = False, accepted=(), valid=("good-token-0001",)) -> None:  # noqa: ANN001
        self.token = "stored-token" if signed_in else None
        self.accepted = set(accepted)
        self.valid = set(valid) | ({"stored-token"} if signed_in else set())
        self.calls: list[str] = []
        self.unreachable = False

    @staticmethod
    def _response(status: int):  # noqa: ANN205
        import httpx

        return httpx.Response(status, request=httpx.Request("GET", "https://huggingface.co/api/fixture"))

    def whoami(self, token=None):  # noqa: ANN001, ANN201
        from huggingface_hub.errors import HfHubHTTPError, LocalTokenNotFoundError

        self.calls.append("whoami")
        if self.unreachable:
            raise ConnectionError("no route")
        used = token if token is not None else self.token
        if used is None:
            raise LocalTokenNotFoundError("no token is stored")
        if used not in self.valid:
            raise HfHubHTTPError("Invalid credentials in Authorization header", response=self._response(401))
        return {"name": self.NAME, "type": "user"}

    def auth_check(self, repo_id: str) -> None:
        from huggingface_hub.errors import GatedRepoError

        self.calls.append(f"auth_check:{repo_id}")
        if repo_id not in self.accepted:
            raise GatedRepoError(f"Access to {repo_id} is restricted", response=self._response(403))

    def login(self, token: str) -> None:
        self.calls.append("login")
        self.token = token

    def logout(self) -> None:
        self.calls.append("logout")
        self.token = None


def make_app_downloads(settings, hub: FakeHub, *, quota: int = 0, free: int = 10**15, access=None):  # noqa: ANN001
    """The app's shared download service over every fixture model, its child pointed at the fake Hub."""
    from i_am_the_director_now.models.downloads import ModelDownloads as AppDownloads

    serve_app_models(hub)
    write_app_lock(settings)

    def args(request: Path, events: Path) -> list[str]:
        return [sys.executable, "-I", str(HERE / "fake_hub_child.py"), hub.base, str(quota), str(request), str(events)]

    env = child_environment(drop_names=("PYTHONPATH", "PYTHONHOME"), extra={"CUDA_VISIBLE_DEVICES": "-1"})
    return AppDownloads(settings, app_requirements(hub), child_args=args, env=env, disk_free=lambda p: free,
                        poll_s=0.02, access=access)  # fmt: skip
