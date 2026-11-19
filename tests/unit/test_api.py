"""Loopback API contracts with fake director/renderer and real bundle manifests (no GPU, no model).

The app runs the real :class:`SceneRuntime` and coordinator; only the services are fakes. Media
publish through the real :func:`publish_bundle`, so ``/media`` serves real ready manifests and the
uploads go through the real :func:`normalize_upload`. Most tests use the in-process TestClient;
the SSE tests run the app under a real uvicorn server on a free loopback port, because event
streams never end on their own.
"""

import hashlib
import io
import os
import shutil
import socket
import struct
import subprocess
import sys
import threading
import time
import zlib
from pathlib import Path

import httpx
import pytest
import uvicorn
from fastapi.testclient import TestClient
from PIL import Image

from i_am_the_director_now import __version__
from i_am_the_director_now.domain.runtime import NormalizedUpload, Published, SceneRuntime, StagedAnchor, StagedIdle
from i_am_the_director_now.inference.protocol import MEDIA_FORMAT_MP4, Complete
from i_am_the_director_now.media import anchors
from i_am_the_director_now.media.bundle import (
    inspect_published_bundle,
    publish_bundle,
    stage_file_record,
    write_part_manifest,
)
from i_am_the_director_now.media.prefix import first_frame
from i_am_the_director_now.persistence.migrations import SCHEMA_VERSION
from i_am_the_director_now.persistence.store import MediaRoots, SqliteSceneStore
from i_am_the_director_now.server import api
from i_am_the_director_now.server.api import create_app, uvicorn_config
from i_am_the_director_now.server.security import LoopbackGuard, token_cookie_name
from i_am_the_director_now.settings import Settings, load_settings
from i_am_the_director_now.inference import recipe
from i_am_the_director_now.inference.protocol import Progress
from i_am_the_director_now.steering.director import DirectorResult, DirectorSource, DirectorStatus, DirectorTimings
from i_am_the_director_now.steering.prompt_loader import prompt_sha256
from i_am_the_director_now.steering.prompts import PromptCatalog
from i_am_the_director_now.steering.scene_context import ObservedFact, SceneBeat, SceneContext

GPU = "ltx25-distilled@0123456789ab"
DIRECTOR = "gemma4-e2b-qat@abcdef012345"
PROMPT_SHA = hashlib.sha256(b"prompt").hexdigest()
SEED = "he smiles and slowly turns his head toward the window"
PORT = 8765
BASE = f"http://127.0.0.1:{PORT}"
TIMEOUT = 30.0
ACTION_BYTES = bytes(range(256)) * 800  # 204800 bytes of "video"
IDLE_BYTES = b"idle-loop-bytes" * 1000
IMAGES = Path(__file__).resolve().parents[1] / "fixtures" / "images"
REPO = Path(__file__).resolve().parents[2]


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# --- fakes -------------------------------------------------------------------------------


class FakeDirector:
    def __init__(self, with_status: bool = True) -> None:
        self.bundle_id = DIRECTOR
        self.calls: list[tuple] = []
        if not with_status:
            self.status = None  # type: ignore[assignment]

    def current_prompt_sha(self) -> str:
        return PROMPT_SHA

    def status(self) -> DirectorStatus:
        return DirectorStatus(DIRECTOR, DIRECTOR, True, "image-grounded reply ok", PROMPT_SHA, True, None, True,
                              4242, 8, 8192, 0)  # fmt: skip

    def _result(self, mode, text, image, anchor, epoch, ctx_rev, sha) -> DirectorResult:
        source = DirectorSource("anchor" if anchor else "upload", str(image), _sha(image), anchor and anchor.anchor_id,
                                anchor and anchor.revision, epoch, ctx_rev, sha, self.bundle_id)  # fmt: skip
        prompt = f"Test prompt for: {text}. The camera holds a static frame."
        return DirectorResult(mode, text, prompt, True, None, None, source, DirectorTimings(12.0), None)

    def resolve_opening(self, image, seed_prompt, prompt_sha):
        self.calls.append(("opening", seed_prompt))
        return self._result("seeded_opening", seed_prompt, image, None, 0, None, prompt_sha)

    def resolve_direction(self, anchor, instruction, context, prompt_sha):
        self.calls.append(("continuation", instruction))
        return self._result("continuation", instruction, anchor.path, anchor, context.epoch, context.context_revision,
                            prompt_sha)  # fmt: skip


class FakeRenderer:
    def __init__(self) -> None:
        self.requests: list = []
        self.gates: dict[str, threading.Event] = {}
        # mode -> progress messages reported before the render's gate (post-S13 D-ui)
        self.progress: dict[str, list[Progress]] = {}

    def render(self, request, *, timeout_s: float, on_progress=None) -> Complete:
        self.requests.append(request)
        for item in self.progress.get(request.mode, ()):
            if on_progress is not None:
                on_progress(Progress(request.job_id, item.phase, item.step, item.steps))
        gate = self.gates.get(request.mode)
        if gate is not None:
            assert gate.wait(TIMEOUT)
        out = Path(request.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        media = out / f"{request.job_id}.mp4"
        media.write_bytes(ACTION_BYTES)
        return Complete(
            request.job_id, request.revision, request.mode, request.model_bundle_id, os.path.realpath(media),
            MEDIA_FORMAT_MP4, request.width, request.height, request.width // 2, request.height // 2, request.fps,
            request.frames, True, 48000, request.frames / request.fps,
            {"conditioning_ms": 1.0, "diffusion_ms": 2.0, "decode_ms": 1.0, "encode_ms": 1.0, "total_ms": 5.0},
            1, 1, 1, 1, 1, 0, 4242, 1, 1, len(self.requests),
        )  # fmt: skip


class BundleMedia:
    """Fake FFmpeg work, real normalize_upload and real staged/published bundle manifests."""

    def __init__(self, root: Path) -> None:
        self.uploads_root, self.staging_root = root / "uploads", root / "staging"
        self.published_root = root / "published"
        for d in (self.uploads_root, self.staging_root, self.published_root):
            d.mkdir(parents=True)
        self.idle_gate: threading.Event | None = None
        self.idle_renderers: list = []  # the IdleRenderer of every idle built (its prompt and size)

    def normalize_upload(self, source, dest, *, width=576, height=320):
        image = anchors.normalize_upload(Path(source), Path(dest), width=width, height=height)
        return NormalizedUpload(image.path, image.sha256)

    def package(self, request, result, direction):
        staging = self.staging_root / request.job_id
        action = staging / "action.mp4"
        Path(result.media_path).rename(action)
        anchor = staging / "anchor.png"
        anchor.write_bytes(f"last frame of {request.job_id}".encode())
        files = (stage_file_record(action, "action_video"), stage_file_record(anchor, "next_anchor"))
        ref = {"file": "anchor.png", "sha256": _sha(anchor)}
        frame0 = {"frame_idx": 0, "sha256": _sha(request.conditioning[0].path)}
        body = {"job_id": request.job_id, "provenance": {"conditioning": [frame0]}}
        write_part_manifest(staging, "action", files=files, anchor=ref, body=body)
        return StagedAnchor(anchor, ref["sha256"])

    def _idle(self, staging: Path, anchor_sha: str, extra: list) -> StagedIdle:
        if self.idle_gate is not None:
            assert self.idle_gate.wait(TIMEOUT)
        idle = staging / "idle.mp4"
        idle.write_bytes(IDLE_BYTES)
        files = [stage_file_record(idle, "idle_video"), *extra]
        ref = {"file": "anchor.png", "sha256": anchor_sha}
        write_part_manifest(staging, "idle", files=files, anchor=ref, body={"job_id": staging.name})
        return StagedIdle(anchor_sha, "ltx")

    def build_initial_idle(self, anchor, staging_dir, renderer):
        self.idle_renderers.append(renderer)
        staging_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(anchor, staging_dir / "anchor.png")
        record = stage_file_record(staging_dir / "anchor.png", "canonical_anchor")
        return self._idle(staging_dir, record.sha256, [record])

    def build_idle(self, staging_dir, anchor, renderer):
        self.idle_renderers.append(renderer)
        return self._idle(staging_dir, _sha(anchor), [])

    def motion_prefix(self, anchor, anchor_sha256):
        return first_frame("anchor", "fake media: no idle part")

    def publish(self, staging_dir, bundle_id):
        done = publish_bundle(staging_dir, self.published_root, bundle_id)
        ref = done.manifest["anchor"]
        return Published(done.path, done.manifest["kind"], done.path / ref["file"], ref["sha256"])

    def inspect_published(self, bundle_id):
        found = inspect_published_bundle(self.published_root, bundle_id)
        if found is None:
            return None
        return Published(found.path, found.kind, found.path / found.anchor_file, found.anchor_sha256,
                         found.conditioning_sha256)  # fmt: skip

    def discard(self, staging_dir):
        shutil.rmtree(staging_dir, ignore_errors=True)


class Rig:
    def __init__(self, root: Path, *, director_status: bool = True) -> None:
        self.director = FakeDirector(director_status)
        self.renderer = FakeRenderer()
        self.media = BundleMedia(root / "media")
        self.runtime: SceneRuntime | None = None
        self.settings = Settings(repo_root=root, port=PORT)
        self.persistent = False  # True: scene memory in settings.state_db_file (survives app restarts)
        self.ceiling: int | None = None  # S12: a small managed-media ceiling for reclaim tests

    def factory(self, settings: Settings) -> SceneRuntime:
        store = SqliteSceneStore.open(settings.state_db_file, MediaRoots.of(self.media)) if self.persistent else None
        extra = {} if self.ceiling is None else {"media_ceiling_bytes": self.ceiling}
        # The editable prompts under this rig's own .local/config (the tracked default director prompt).
        prompts = PromptCatalog.open(settings.config_dir, REPO / "config" / "director.system.default.md")
        self.runtime = SceneRuntime(director=self.director, renderer=self.renderer, media=self.media,
                                    gpu_bundle_id=GPU, store=store, prompts=prompts, **extra)  # fmt: skip
        return self.runtime

    def app(self, **kwargs):
        return create_app(self.settings, runtime_factory=self.factory, **kwargs)

    def wait_published(self, revision: int):
        rt = self.runtime
        assert rt is not None
        record = rt.wait_for_revision(revision, TIMEOUT)
        assert record.status == "published", record
        return record


@pytest.fixture
def rig(tmp_path):
    return Rig(tmp_path)


@pytest.fixture
def client(rig):
    with TestClient(rig.app(web_dist=rig.settings.repo_root / "no-dist"), base_url=BASE) as c:
        assert c.get("/").status_code == 200  # receives the launch token cookie
        yield c
    assert rig.runtime is not None and rig.runtime.closed and rig.runtime.faults == []


def _jpeg(width=800, height=600, color=(180, 120, 60), exif: bool = False) -> bytes:
    image = Image.new("RGB", (width, height), color)
    buf = io.BytesIO()
    if exif:
        data = Image.Exif()
        data[0x010F] = "SecretCam"  # Make
        data[0x0131] = "private-software"  # Software
        image.save(buf, "JPEG", exif=data.tobytes())
    else:
        image.save(buf, "JPEG")
    return buf.getvalue()


def _seed(client, image: bytes | None = None, prompt: str | None = None, key: str | None = None,
          direct: bool | None = None, **kw):  # fmt: skip
    files = {"image": ("photo.jpg", image if image is not None else _jpeg(), "image/jpeg")}
    data = {} if prompt is None else {"seed_prompt": prompt}
    if direct is not None:
        data["direct"] = "true" if direct else "false"
    headers = {} if key is None else {"Idempotency-Key": key}
    return client.post("/api/seed", files=files, data=data, headers=headers, **kw)


# --- page, health, binding ---------------------------------------------------------------


def test_health_and_placeholder_page_set_the_token_cookie(rig) -> None:
    with TestClient(rig.app(web_dist=rig.settings.repo_root / "no-dist"), base_url=BASE) as c:
        assert c.get("/api/health").json() == {"status": "ok", "version": __version__}
        page = c.get("/")
    assert page.status_code == 200 and "I Am the Director Now" in page.text
    cookie = page.headers["set-cookie"]
    assert cookie.startswith(f"{token_cookie_name(PORT)}=")
    assert "HttpOnly" in cookie and "SameSite=Strict" in cookie and "Path=/" in cookie
    assert page.headers["cache-control"] == "no-store"
    assert "frame-ancestors 'none'" in page.headers["content-security-policy"]


def test_built_web_dist_is_served_with_the_cookie(rig, tmp_path) -> None:
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<!doctype html><title>player</title>", encoding="utf-8")
    (dist / "assets" / "app.js").write_text("console.log(1)", encoding="utf-8")
    with TestClient(rig.app(web_dist=dist), base_url=BASE) as c:
        page = c.get("/")
        asset = c.get("/assets/app.js")
        assert c.get("/api/health").status_code == 200  # routes win over the static mount
    assert page.text == "<!doctype html><title>player</title>" and "set-cookie" in page.headers
    assert asset.status_code == 200 and asset.text == "console.log(1)"


def test_server_binds_ipv4_loopback_only() -> None:
    config = uvicorn_config(load_settings(port=8766))
    assert config.host == "127.0.0.1"
    assert config.port == 8766
    assert config.uds is None
    assert config.fd is None
    assert config.timeout_graceful_shutdown is not None


def test_api_process_never_imports_torch() -> None:
    code = (
        "import sys, i_am_the_director_now.__main__, i_am_the_director_now.server.api,"
        " i_am_the_director_now.domain.runtime, i_am_the_director_now.inference.client,"
        " i_am_the_director_now.media.ffmpeg, i_am_the_director_now.steering.director;"
        "print('torch' in sys.modules, 'ltx_core' in sys.modules)"
    )
    out = subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, check=True, creationflags=0x08000000
    )
    assert out.stdout.strip() == "False False"


# --- seed uploads -------------------------------------------------------------------------


def test_literal_anchor_upload_publishes_the_a0_idle_and_strips_metadata(client, rig) -> None:
    response = _seed(client, _jpeg(exif=True))
    assert response.status_code == 202
    body = response.json()
    assert body["mode"] == "literal_anchor" and body["epoch"] == 1 and body["status"] in ("queued", "rendering")
    preview = body["preview"]
    assert preview["url"] == f"/media/{preview['id']}/image.png"

    still = client.get(preview["url"])  # immediately previewable, before A0's idle exists
    assert still.status_code == 200 and still.headers["content-type"] == "image/png"
    assert still.headers["etag"] == f'"{preview["sha256"]}"' == f'"{hashlib.sha256(still.content).hexdigest()}"'
    image = Image.open(io.BytesIO(still.content))
    assert image.size == (576, 320) and "exif" not in image.info and not image.getexif()

    rig.wait_published(body["revision"])
    state = client.get("/api/state").json()
    assert state["epoch_status"] == "ready" and state["mode"] == "literal_anchor"
    current = state["current"]
    assert current["kind"] == "initial-idle" and current["revision"] == body["revision"]
    assert current["action_url"] is None
    assert current["idle_url"] == f"/media/{current['bundle_id']}/idle.mp4"
    assert client.get(current["idle_url"]).content == IDLE_BYTES
    assert state["head_anchor"]["sha256"] == preview["sha256"] == current["anchor_sha256"]  # A0 = the upload
    assert "path" not in state["head_anchor"]
    assert [r.mode for r in rig.renderer.requests] == []  # the fake media builds the idle itself
    assert rig.director.calls == []


def test_seeded_opening_upload_renders_the_opening_first(client, rig) -> None:
    response = _seed(client, prompt=SEED)
    assert response.status_code == 202
    body = response.json()
    assert body["mode"] == "seeded_opening"
    rig.wait_published(body["revision"])
    assert rig.director.calls == [("opening", SEED)]
    assert [r.mode for r in rig.renderer.requests] == ["seeded_opening"]
    state = client.get("/api/state").json()
    current = state["current"]
    assert current["kind"] == "action+idle"
    assert client.get(current["action_url"]).content == ACTION_BYTES
    assert state["head_anchor"]["sha256"] != body["preview"]["sha256"]  # A0 = the opening's last frame
    opening = state["revisions"][-1]
    assert opening["instruction"] == SEED and opening["kind"] == "seeded_opening"
    assert opening["media"]["action_url"] == current["action_url"]


def test_blank_seed_prompt_means_literal_anchor(client, rig) -> None:
    body = _seed(client, prompt="   ").json()
    assert body["mode"] == "literal_anchor"
    rig.wait_published(body["revision"])


def test_continuation_before_a0_queues_and_the_initial_idle_stays_visible(client, rig) -> None:
    rig.media.idle_gate = idle_gate = threading.Event()
    seed = _seed(client).json()
    scene = client.post("/api/scene", json={"instruction": "set the table"})
    assert scene.status_code == 202
    queued = scene.json()
    # Literal mode: directed against A0 while the A0 idle renders, but never rendered before it.
    assert queued["status"] in ("queued", "directing", "directed") and queued["instruction"] == "set the table"

    state = client.get("/api/state").json()
    assert state["epoch_status"] == "initializing" and state["current"] is None
    assert state["preview"]["sha256"] == seed["preview"]["sha256"]
    assert all(r.mode != "continuation" for r in rig.renderer.requests)  # nothing renders before A0

    rig.renderer.gates["continuation"] = render_gate = threading.Event()
    idle_gate.set()
    rig.wait_published(seed["revision"])
    rig.runtime.wait_until(lambda s: s.active is not None and s.active.revision == queued["revision"], TIMEOUT)
    state = client.get("/api/state").json()
    # The committed A0 idle is what plays while the continuation renders.
    assert state["epoch_status"] == "ready" and state["current"]["kind"] == "initial-idle"
    assert state["rendering"]["active"]["revision"] == queued["revision"]
    assert client.get(state["current"]["idle_url"]).status_code == 200

    render_gate.set()
    rig.wait_published(queued["revision"])
    state = client.get("/api/state").json()
    assert state["current"]["kind"] == "action+idle" and state["current"]["revision"] == queued["revision"]
    directions = [(r["revision"], r["kind"], r["status"]) for r in state["revisions"]]
    assert directions == [(seed["revision"], "literal_anchor", "published"),
                          (queued["revision"], "continuation", "published")]  # fmt: skip
    a0_idle = state["revisions"][0]["media"]
    assert a0_idle["kind"] == "initial-idle" and client.get(a0_idle["idle_url"]).content == IDLE_BYTES


def test_scene_is_refused_without_a_scene_and_validates_text(client) -> None:
    assert client.post("/api/scene", json={"instruction": "set the table"}).status_code == 409
    assert client.post("/api/scene", json={"instruction": ""}).status_code == 422
    assert client.post("/api/scene", json={"instruction": "   "}).status_code == 422
    assert client.post("/api/scene", json={"instruction": "x" * 2001}).status_code == 422
    assert client.post("/api/scene", json={"instruction": "a", "extra": 1}).status_code == 422


def test_idempotent_repeat_returns_the_same_revision(client, rig) -> None:
    first = _seed(client, key="seed-1")
    again = _seed(client, key="seed-1", image=None)  # same default JPEG bytes
    assert first.status_code == again.status_code == 202
    assert again.json() == first.json() and again.headers["idempotent-replayed"] == "true"
    rig.wait_published(first.json()["revision"])

    a = client.post("/api/scene", json={"instruction": "set the table"}, headers={"Idempotency-Key": "k-1"})
    b = client.post("/api/scene", json={"instruction": "set the table"}, headers={"Idempotency-Key": "k-1"})
    assert a.json() == b.json() and "idempotent-replayed" not in a.headers
    other = client.post("/api/scene", json={"instruction": "clear it"}, headers={"Idempotency-Key": "k-1"})
    assert other.status_code == 422
    bad = client.post("/api/scene", json={"instruction": "x"}, headers={"Idempotency-Key": "bad key!"})
    assert bad.status_code == 400
    revisions = [r["revision"] for r in client.get("/api/state").json()["revisions"]]
    assert revisions == [first.json()["revision"], a.json()["revision"]]  # one seed, one continuation


def test_seed_rejects_oversize_invalid_and_malformed_uploads(client, rig, monkeypatch) -> None:
    garbage = _seed(client, b"definitely not an image")
    assert garbage.status_code == 422 and "unusable image" in garbage.json()["detail"]
    assert _seed(client, b"").status_code == 422

    # A PNG header announcing 20000 x 20000 pixels: refused from the header, never decoded.
    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    bomb = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 20000, 20000, 8, 2, 0, 0, 0))
    bomb += chunk(b"IDAT", zlib.compress(b"\0" * 64)) + chunk(b"IEND", b"")
    pixels = _seed(client, bomb)
    assert pixels.status_code == 422 and "pixels" in pixels.json()["detail"]

    monkeypatch.setattr(api, "MAX_UPLOAD_BYTES", 1000)  # the in-stream cap
    assert _seed(client).status_code == 413
    monkeypatch.setattr(api, "SEED_BODY_LIMIT", 500)  # the declared-length cap, before any read
    assert _seed(client).status_code == 413
    monkeypatch.undo()

    assert client.post("/api/seed", data={"seed_prompt": SEED}).status_code in (415, 422)
    assert client.post("/api/seed", content=b"{}", headers={"Content-Type": "application/json"}).status_code == 415
    files = {"image": ("a.jpg", _jpeg(), "image/jpeg"), "other": ("b.txt", b"x", "text/plain")}
    assert client.post("/api/seed", files=files).status_code == 400
    assert client.post("/api/seed", files={"seed_prompt": ("p", SEED.encode(), "text/plain")}).status_code == 422
    assert _seed(client, prompt="x" * 2001).status_code == 422
    truncated = b"--b\r\nContent-Disposition: form-data; name=\"image\"\r\n\r\nabc"
    assert client.post("/api/seed", content=truncated,
                       headers={"Content-Type": "multipart/form-data; boundary=b"}).status_code == 400  # fmt: skip
    assert rig.runtime.snapshot().epoch == 0  # nothing above created a scene
    assert sorted(p.name for p in rig.media.uploads_root.iterdir()) == []  # no incoming leftovers


# --- preferences and playback ----------------------------------------------------------------


def test_preferences_accept_only_the_validated_profiles(client) -> None:
    state = client.get("/api/state").json()
    assert state["preferences"] == {"width": 576, "height": 320, "fps": 24}
    assert state["profiles"] == [
        {"width": 576, "height": 320, "fps": 24, "action_frames": 241, "idle_frames": 49, "action_s": 15.0, "default": True},
        {"width": 768, "height": 448, "fps": 24, "action_frames": 241, "idle_frames": 49, "action_s": 21.0, "default": False},
        {"width": 1024, "height": 576, "fps": 24, "action_frames": 241, "idle_frames": 49, "action_s": 32.0,
         "default": False},
    ]  # fmt: skip
    ok = client.patch("/api/preferences", json={"width": 768, "height": 448, "fps": 24})
    assert ok.status_code == 200 and ok.json()["applies_to"] == "the next new scene"
    for bad in ({"fps": 30}, {"width": 1280, "height": 720}, {"width": 448, "height": 256}, {"width": 800, "height": 448},
                {"quality": "max"}):  # fmt: skip
        response = client.patch("/api/preferences", json=bad)
        assert response.status_code == 422, bad
    assert client.get("/api/state").json()["preferences"] == {"width": 768, "height": 448, "fps": 24}
    assert all(w % 64 == 0 and h % 64 == 0 for w, h in recipe.SIZES)  # two-stage sizes (stage 1 = half)


def test_a_size_change_applies_to_the_next_new_scene_only(client, rig) -> None:
    first = _seed(client).json()
    assert first["size"] == {"width": 576, "height": 320}
    rig.wait_published(first["revision"])
    assert client.patch("/api/preferences", json={"width": 1024, "height": 576, "fps": 24}).status_code == 200
    # The running scene keeps its size: its next action renders at 576x320.
    cont = client.post("/api/scene", json={"instruction": "she waves"}).json()
    rig.wait_published(cont["revision"])
    assert (rig.renderer.requests[-1].width, rig.renderer.requests[-1].height) == (576, 320)
    state = client.get("/api/state").json()
    assert state["scene_size"] == {"width": 576, "height": 320}
    assert state["preferences"] == {"width": 1024, "height": 576, "fps": 24}
    # The next new scene renders every part at the new size: the upload, the opening and its idle.
    second = _seed(client, prompt=SEED).json()
    assert second["size"] == {"width": 1024, "height": 576}
    assert Image.open(io.BytesIO(client.get(second["preview"]["url"]).content)).size == (1024, 576)
    rig.wait_published(second["revision"])
    opening = rig.renderer.requests[-1]
    assert (opening.mode, opening.width, opening.height, opening.frames) == ("seeded_opening", 1024, 576, 241)
    idle = rig.media.idle_renderers[-1]
    assert (idle.width, idle.height) == (1024, 576)
    cont2 = client.post("/api/scene", json={"instruction": "he sits down"}).json()
    rig.wait_published(cont2["revision"])
    assert (rig.renderer.requests[-1].width, rig.renderer.requests[-1].height) == (1024, 576)
    state = client.get("/api/state").json()
    assert state["scene_size"] == {"width": 1024, "height": 576}
    sizes = {r["revision"]: r["size"] for r in state["revisions"]}
    assert sizes[first["revision"]] == sizes[cont["revision"]] == {"width": 576, "height": 320}
    assert sizes[second["revision"]] == sizes[cont2["revision"]] == {"width": 1024, "height": 576}
    settings = client.get("/api/settings").json()["size"]
    assert settings["next"] == {"width": 1024, "height": 576} and settings["scene"] == {"width": 1024, "height": 576}


def test_director_off_sends_the_typed_text_as_is(client, rig) -> None:
    seed = _seed(client).json()
    rig.wait_published(seed["revision"])
    typed = "  A woman lifts a red cup; the camera holds a static frame.  "
    response = client.post("/api/scene", json={"instruction": typed, "direct": True})
    assert response.status_code == 202 and response.json()["direct"] is True
    rig.wait_published(response.json()["revision"])
    assert rig.director.calls == []  # the director never ran for it
    request = rig.renderer.requests[-1]
    assert request.mode == "continuation" and request.prompt == typed  # exactly as typed, no appearance prefix
    record = next(r for r in client.get("/api/state").json()["revisions"] if r["revision"] == response.json()["revision"])
    assert record["direct"] is True and record["direction_mode"] == "direct"
    assert record["instruction"] == typed and record["resolved_prompt"] == typed
    assert set(record["prompts"]) == {"idle"}  # no director prompt was used
    # Director on (default) for the next submission: the director runs again.
    on = client.post("/api/scene", json={"instruction": "she sits down"}).json()
    rig.wait_published(on["revision"])
    assert rig.director.calls == [("continuation", "she sits down")]
    record = next(r for r in client.get("/api/state").json()["revisions"] if r["revision"] == on["revision"])
    assert record["direct"] is False and record["direction_mode"] == "image_grounded_enhancement"
    assert set(record["prompts"]) == {"director_system", "idle"}
    # The idempotency fingerprint covers the switch: the same key with another switch is another request.
    headers = {"Idempotency-Key": "k-direct"}
    assert client.post("/api/scene", json={"instruction": "x y", "direct": True}, headers=headers).status_code == 202
    assert client.post("/api/scene", json={"instruction": "x y", "direct": False}, headers=headers).status_code == 422


def test_seeded_opening_with_the_director_off(client, rig) -> None:
    body = _seed(client, prompt=SEED, direct=True).json()
    assert body["mode"] == "seeded_opening" and body["direct"] is True
    rig.wait_published(body["revision"])
    assert rig.director.calls == []
    opening = rig.renderer.requests[-1]
    assert opening.mode == "seeded_opening" and opening.prompt == SEED
    assert opening.conditioning[0].path.endswith(".png")  # the opening protocol is unchanged: the upload is frame 0
    state = client.get("/api/state").json()
    assert state["head_anchor"]["sha256"] != body["preview"]["sha256"]  # A0 is still the opening's last frame
    record = state["revisions"][-1]
    assert record["direct"] is True and record["resolved_prompt"] == SEED
    # No scene description was written; the next director-on direction describes the anchor itself.
    assert client.get("/api/director/context").json()["director_input"].count("Fixed appearance description") == 1
    files = {"image": ("photo.jpg", _jpeg(), "image/jpeg")}
    bad = client.post("/api/seed", files=files, data={"seed_prompt": SEED, "direct": "maybe"})
    assert bad.status_code == 422 and "direct" in bad.json()["detail"]


def test_render_progress_reaches_the_state_and_the_event_log(client, rig) -> None:
    seed = _seed(client).json()
    rig.wait_published(seed["revision"])
    rig.renderer.progress["continuation"] = [Progress("x", "accepted"), Progress("x", "diffusion"),
                                             Progress("x", "diffusion", 3, 11)]  # fmt: skip
    rig.renderer.gates["continuation"] = gate = threading.Event()
    cont = client.post("/api/scene", json={"instruction": "she waves"}).json()
    rt = rig.runtime
    snap = rt.wait_until(lambda s: s.active is not None and (s.active.progress or {}).get("step") == 3, TIMEOUT)
    assert snap.active.progress == {"render": "action", "phase": "diffusion", "step": 3, "steps": 11}
    active = client.get("/api/state").json()["rendering"]["active"]
    assert active["revision"] == cont["revision"] and active["stage"] == "render"
    assert active["progress"] == {"render": "action", "phase": "diffusion", "step": 3, "steps": 11}
    gate.set()
    rig.wait_published(cont["revision"])
    kinds = [(e.kind, e.data.get("phase"), e.data.get("step"), e.data.get("stage")) for e in rt.events_after(0)
             if e.kind in ("job.progress", "job.stage") and e.revision == cont["revision"]]  # fmt: skip
    assert kinds == [("job.progress", "accepted", None, "render"), ("job.progress", "diffusion", None, "render"),
                     ("job.progress", "diffusion", 3, "render"), ("job.stage", None, None, "package"),
                     ("job.stage", None, None, "idle"), ("job.stage", None, None, "publish")]  # fmt: skip
    assert client.get("/api/state").json()["rendering"]["active"] is None  # cleared on publish


def test_settings_list_edit_restore_and_record_prompt_fingerprints(client, rig) -> None:
    settings = client.get("/api/settings").json()
    prompts = {p["id"]: p for p in settings["prompts"]}
    assert list(prompts) == ["director_system", "appearance_request", "idle"]
    idle = prompts["idle"]
    assert idle["text"] == idle["default_text"] == recipe.IDLE_PROMPT and not idle["edited"] and idle["editable"]
    assert idle["sha256"] == prompt_sha256(recipe.IDLE_PROMPT) and idle["max_chars"] == recipe.MAX_LTX_PROMPT_CHARS
    edit_file = rig.settings.config_dir / "idle.prompt.md"
    assert not edit_file.exists()

    seed = _seed(client).json()
    rig.wait_published(seed["revision"])
    first = client.post("/api/scene", json={"instruction": "she waves"}).json()
    rig.wait_published(first["revision"])

    edited_text = "The people breathe calmly. The camera holds a static frame."
    saved = client.put("/api/settings/prompts/idle", json={"text": edited_text + "\r\n"})
    assert saved.status_code == 200
    view = saved.json()
    assert view["edited"] and view["text"] == edited_text and view["sha256"] == prompt_sha256(edited_text)
    assert edit_file.read_text(encoding="utf-8") == edited_text + "\n"
    second = client.post("/api/scene", json={"instruction": "she sits down"}).json()
    rig.wait_published(second["revision"])
    assert rig.media.idle_renderers[-1].prompt == edited_text  # the next direction's idle renders with the edit

    restored = client.post("/api/settings/prompts/idle/restore", content=b"{}",
                           headers={"Content-Type": "application/json"})  # fmt: skip
    assert restored.status_code == 200 and not restored.json()["edited"] and not edit_file.exists()
    third = client.post("/api/scene", json={"instruction": "she stands up"}).json()
    rig.wait_published(third["revision"])
    assert rig.media.idle_renderers[-1].prompt == recipe.IDLE_PROMPT

    records = {r["revision"]: r for r in client.get("/api/state").json()["revisions"]}
    default_sha, edited_sha = prompt_sha256(recipe.IDLE_PROMPT), prompt_sha256(edited_text)
    assert records[seed["revision"]]["prompts"] == {"idle": default_sha}
    assert records[first["revision"]]["prompts"]["idle"] == default_sha
    assert records[second["revision"]]["prompts"]["idle"] == edited_sha  # the fingerprint change is recorded
    assert records[third["revision"]]["prompts"]["idle"] == default_sha
    assert rig.runtime.store.load_record(second["revision"]).prompts["idle"] == edited_sha  # persisted too
    assert any(e.kind == "idle.prompt" and e.data["sha256"] == edited_sha for e in rig.runtime.events_after(0))


def test_settings_reject_invalid_prompts_and_unknown_ids(client, rig) -> None:
    for bad in ("", "   ", "x" * (recipe.MAX_LTX_PROMPT_CHARS + 1), "<|turn>system", "bad \x00 byte"):
        response = client.put("/api/settings/prompts/idle", json={"text": bad})
        assert response.status_code == 422, bad
    assert not (rig.settings.config_dir / "idle.prompt.md").exists()
    assert client.put("/api/settings/prompts/nope", json={"text": "x"}).status_code == 404
    assert client.post("/api/settings/prompts/nope/restore", content=b"{}").status_code == 404
    assert client.put("/api/settings/prompts/idle", json={"text": "ok", "extra": 1}).status_code == 422
    # Saving the shipped text is no edit (no file); a director prompt edit is long but within its limit.
    assert not client.put("/api/settings/prompts/idle", json={"text": recipe.IDLE_PROMPT}).json()["edited"]
    long = "# Director\n" + "Keep every sentence short and visual. " * 300
    view = client.put("/api/settings/prompts/director_system", json={"text": long}).json()
    assert view["edited"] and len(view["text"]) <= view["max_chars"] == 12_000
    restored = client.post("/api/settings/prompts/director_system/restore", content=b"{}").json()
    assert not restored["edited"] and restored["text"] == restored["default_text"]


def test_settings_writes_need_the_launch_token(rig) -> None:
    with TestClient(rig.app(web_dist=rig.settings.repo_root / "no-dist"), base_url=BASE) as c:
        # No GET / first: no token cookie.
        assert c.get("/api/settings").status_code == 200  # reads are allowed (same-origin page)
        assert c.put("/api/settings/prompts/idle", json={"text": "x y z"}).status_code == 403
        assert c.post("/api/settings/prompts/idle/restore", content=b"{}").status_code == 403
        assert c.put("/api/settings/prompts/idle", json={"text": "x y z"},
                     headers={"Origin": "http://evil.example"}).status_code == 403  # fmt: skip
    assert not (rig.settings.config_dir / "idle.prompt.md").exists()


def test_playback_leases_are_idempotent_and_media_must_exist(client, rig) -> None:
    body = _seed(client).json()
    rig.wait_published(body["revision"])
    idle = client.get("/api/state").json()["current"]["idle_url"].removeprefix("/media/")
    beat = {"holder": "tab-1", "action": "heartbeat", "media": [idle]}
    assert client.post("/api/playback", json=beat).json() == {"holder": "tab-1", "leases": [idle]}
    assert client.post("/api/playback", json=beat).json() == {"holder": "tab-1", "leases": [idle]}
    assert idle in client.app.state.leases.leased()
    unknown = client.post("/api/playback", json={**beat, "media": ["e9999-r000001-a0idle/idle.mp4"]})
    assert unknown.status_code == 404
    release = {"holder": "tab-1", "action": "release", "media": [idle]}
    assert client.post("/api/playback", json=release).json() == {"holder": "tab-1", "leases": []}
    assert client.post("/api/playback", json=release).json() == {"holder": "tab-1", "leases": []}
    assert client.app.state.leases.leased() == set()
    assert client.post("/api/playback", json={**beat, "holder": "../x"}).status_code == 422


def test_reclaimed_bundles_404_and_leave_state_while_leased_ones_are_kept(rig) -> None:
    # Ceiling for 3.5 bundles: the seeded A0 bundle (kept: current A0) and the head are
    # always kept; older history goes first unless a player leases it.
    rig.ceiling = int(3.5 * (len(ACTION_BYTES) + len(IDLE_BYTES)))
    with TestClient(rig.app(web_dist=rig.settings.repo_root / "no-dist"), base_url=BASE) as client:
        assert client.get("/").status_code == 200
        a0 = rig.wait_published(_seed(client, prompt=SEED).json()["revision"]).result.bundle_id

        def direct(text: str) -> str:
            revision = client.post("/api/scene", json={"instruction": text}).json()["revision"]
            return rig.wait_published(revision).result.bundle_id

        b2 = direct("set the table")
        leased = f"{b2}/idle.mp4"  # a player keeps b2 ...
        beat = {"holder": "tab-1", "action": "heartbeat", "media": [leased], "ttl_s": 60}
        assert client.post("/api/playback", json=beat).status_code == 200
        rows = rig.runtime.store.lease_rows()
        assert [(r["holder"], r["media"], r["asset_id"], r["kind"]) for r in rows if r["kind"] == "browser"] == [
            ("tab-1", leased, f"bundle:{b2}", "browser")]  # fmt: skip  # journaled in SQLite
        assert {r["holder"] for r in rows if r["kind"] == "server"} >= {"server:head", "server:a0"}
        b3 = direct("pour the wine")
        b4 = direct("light the candles")  # over the ceiling: b3 (oldest unleased history) goes
        published = rig.media.published_root
        assert (published / a0).is_dir() and (published / b2).is_dir() and (published / b4).is_dir()
        assert not (published / b3).exists()
        assert client.get(f"/media/{b3}/idle.mp4").status_code == 404
        assert client.get(f"/media/{b2}/idle.mp4", headers={"Range": "bytes=0-9"}).status_code == 206
        state = client.get("/api/state").json()
        views = {v["revision"]: v["media"] for v in state["revisions"]}
        by_bundle = {r.result.bundle_id: r.revision for r in rig.runtime.snapshot().records}
        assert views[by_bundle[b3]] is None and views[by_bundle[b2]]["bundle_id"] == b2  # live media only
        assert state["revisions"][-2]["instruction"] == "pour the wine"  # history keeps the words
        assert client.post("/api/playback", json={**beat, "media": [f"{b3}/idle.mp4"]}).status_code == 404
        media = state["diagnostics"]["media"]
        assert media["ceiling_bytes"] == rig.ceiling and media["last"]["reclaimed"]["first"] == [f"bundle:{b3}"]
        assert media["last"]["managed_bytes"] <= rig.ceiling and media["startup"]["trigger"] == "startup"

        # Release: b2 is unprotected history now; the next publish reclaims it.
        client.post("/api/playback", json={"holder": "tab-1", "action": "release", "media": []})
        assert [r for r in rig.runtime.store.lease_rows() if r["kind"] == "browser"] == []
        b5 = direct("blow them out")
        assert not (published / b2).exists() and (published / b5).is_dir() and (published / a0).is_dir()
        states = {a["id"]: a["state"] for a in rig.runtime.store.assets()}
        assert states[f"bundle:{b2}"] == states[f"bundle:{b3}"] == "deleted"


# --- media ----------------------------------------------------------------------------------


@pytest.fixture
def published(client, rig):
    body = _seed(client, prompt=SEED).json()
    rig.wait_published(body["revision"])
    return client.get("/api/state").json()["current"]


def test_media_ranges_etag_and_cache_headers(client, published) -> None:
    url, size = published["action_url"], len(ACTION_BYTES)
    sha = hashlib.sha256(ACTION_BYTES).hexdigest()

    full = client.get(url)
    assert full.status_code == 200 and full.content == ACTION_BYTES
    assert full.headers["content-type"] == "video/mp4" and full.headers["accept-ranges"] == "bytes"
    assert full.headers["etag"] == f'"{sha}"' and full.headers["cache-control"].startswith("private")

    part = client.get(url, headers={"Range": "bytes=100-1123"})
    assert part.status_code == 206 and part.content == ACTION_BYTES[100:1124]
    assert part.headers["content-range"] == f"bytes 100-1123/{size}" and part.headers["content-length"] == "1024"
    assert part.headers["etag"] == f'"{sha}"'
    tail = client.get(url, headers={"Range": "bytes=-500"})
    assert tail.status_code == 206 and tail.content == ACTION_BYTES[-500:]
    rest = client.get(url, headers={"Range": f"bytes={size - 10}-"})
    assert rest.status_code == 206 and rest.content == ACTION_BYTES[-10:]

    unsatisfiable = client.get(url, headers={"Range": f"bytes={size}-{size + 10}"})
    assert unsatisfiable.status_code == 416 and unsatisfiable.headers["content-range"] == f"bytes */{size}"

    stale = client.get(url, headers={"Range": "bytes=0-9", "If-Range": '"0000"'})
    assert stale.status_code == 200 and stale.content == ACTION_BYTES  # If-Range mismatch: whole file
    fresh = client.get(url, headers={"Range": "bytes=0-9", "If-Range": f'"{sha}"'})
    assert fresh.status_code == 206 and fresh.content == ACTION_BYTES[:10]
    cached = client.get(url, headers={"If-None-Match": f'"{sha}"'})
    assert cached.status_code == 304 and cached.content == b""
    head = client.head(url)
    assert head.status_code == 200 and head.content == b"" and head.headers["content-length"] == str(size)

    anchor = client.get(published["anchor_url"])
    assert anchor.status_code == 200 and anchor.headers["content-type"] == "image/png"
    assert anchor.headers["etag"] == f'"{published["anchor_sha256"]}"'


@pytest.mark.parametrize(
    "path",
    [
        "/media/{bundle}/manifest.json",  # present on disk, not a listed file
        "/media/{bundle}/action.part.json",
        "/media/{bundle}/missing.mp4",
        "/media/{bundle}/.action.mp4",
        "/media/e9999-r000001-action/action.mp4",
        "/media/{bundle}/..%2Fmanifest.json",
        "/media/..%2F{bundle}/action.mp4",
        "/media/%2E%2E/pyproject.toml",
        "/media/..%5C..%5Cpyproject.toml/x",
        "/media/{bundle}/..%5C..%5C..%5Cpyproject.toml",
        "/media/{bundle}",
        "/media/{bundle}/action.mp4/extra",
        "/media/staging/{bundle}",
        "/media/upload_0123456789abcdef/image.png",
        "/media/{upload}/manifest.json",
        "/media/{upload}.png/image.png",
        "/media/incoming_x/image.png",
        "/media/C:%5CWindows/win.ini",
    ],
)
def test_media_rejects_unknown_ids_files_and_traversal(client, published, path) -> None:
    upload = client.get("/api/state").json()["preview"]["id"]
    url = path.format(bundle=published["bundle_id"], upload=upload)
    response = client.get(url)
    assert response.status_code == 404, (url, response.status_code)


def test_staging_bundles_and_tampered_bundles_are_not_served(client, rig, published) -> None:
    staging = rig.media.staging_root / "e0042-r000099-action"
    staging.mkdir()
    (staging / "action.mp4").write_bytes(b"partial")
    assert client.get("/media/e0042-r000099-action/action.mp4").status_code == 404
    # A directory under published/ whose ready manifest does not verify for that id is never served.
    copy = rig.media.published_root / "e0042-r000100-action"
    shutil.copytree(rig.media.published_root / published["bundle_id"], copy)
    assert client.get("/media/e0042-r000100-action/action.mp4").status_code == 404  # manifest names another id
    # A published bundle whose bytes changed after publish (same size) fails verification on first access.
    body = _seed(client, prompt=SEED).json()
    rig.wait_published(body["revision"])
    bundle = rig.runtime.snapshot().head_bundle_id
    action = rig.media.published_root / bundle / "action.mp4"
    action.write_bytes(bytes(reversed(action.read_bytes())))
    assert client.get(f"/media/{bundle}/action.mp4").status_code == 404
    assert client.get(f"/media/{bundle}/idle.mp4").status_code == 404


# --- security ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("headers", "status"),
    [
        ({"Host": "evil.example"}, 400),
        ({"Host": "127.0.0.1"}, 400),
        ({"Host": "127.0.0.1:9999"}, 400),
        ({"Host": "rebind.example:8765"}, 400),
        ({"Origin": "http://evil.example"}, 403),
        ({"Origin": "null"}, 403),
        ({"Origin": "http://localhost:8765"}, 403),  # another origin than the Host's
        ({"Origin": "http://127.0.0.1:9999"}, 403),
        ({"Sec-Fetch-Site": "cross-site"}, 403),
        ({"Sec-Fetch-Site": "same-site"}, 403),
        ({"Origin": "http://127.0.0.1:8765"}, 200),
        ({"Sec-Fetch-Site": "same-origin"}, 200),
        ({"Sec-Fetch-Site": "none"}, 200),
        ({"Host": "localhost:8765"}, 200),
        ({"Host": "LOCALHOST:8765", "Origin": "http://localhost:8765"}, 200),
    ],
)
def test_host_origin_and_fetch_site_checks(client, headers, status) -> None:
    assert client.get("/api/state", headers=headers).status_code == status
    assert client.get("/media/x/image.png", headers=headers).status_code == (404 if status == 200 else status)
    if status != 200:  # (a permitted event stream never ends; covered by the live-server test)
        assert client.get("/api/events", headers=headers).status_code == status


def test_state_changing_requests_need_the_launch_token(rig) -> None:
    with TestClient(rig.app(web_dist=rig.settings.repo_root / "no-dist"), base_url=BASE) as c:
        assert c.post("/api/scene", json={"instruction": "x"}).status_code == 403  # no page visit, no cookie
        assert c.patch("/api/preferences", json={"fps": 24}).status_code == 403
        assert _seed(c).status_code == 403
        c.cookies.set(token_cookie_name(PORT), "forged", domain="127.0.0.1")
        assert c.post("/api/scene", json={"instruction": "x"}).status_code == 403
        c.cookies.clear()
        c.get("/")
        assert c.patch("/api/preferences", json={"fps": 24}).status_code == 200
        token = c.cookies.get(token_cookie_name(PORT))
        # Right token, wrong origin: still refused.
        cross = c.post("/api/scene", json={"instruction": "x"}, headers={"Origin": "http://evil.example"})
        assert cross.status_code == 403
        # Reads need no token.
        c.cookies.clear()
        assert c.get("/api/state").status_code == 200
    assert token and len(token) >= 40
    with TestClient(rig.app(web_dist=rig.settings.repo_root / "no-dist"), base_url=BASE) as c2:
        c2.cookies.set(token_cookie_name(PORT), token, domain="127.0.0.1")
        assert c2.patch("/api/preferences", json={"fps": 24}).status_code == 403  # a new launch, a new token


def test_guard_requires_a_declared_bounded_body() -> None:
    guard = LoopbackGuard(lambda *a: None, port=PORT, token="t0k", body_limit=lambda path: 10)

    def scope(method: str, headers: dict[str, str]) -> dict:
        raw = [(k.lower().encode(), v.encode()) for k, v in {"host": f"127.0.0.1:{PORT}", **headers}.items()]
        return {"type": "http", "method": method, "path": "/api/scene", "headers": raw}

    cookie = {"cookie": f"{token_cookie_name(PORT)}=t0k"}
    assert guard.check(scope("POST", cookie)) == (411, "Content-Length is required")
    assert guard.check(scope("POST", {**cookie, "content-length": "11"}))[0] == 413
    assert guard.check(scope("POST", {**cookie, "content-length": "10"})) is None
    assert guard.check(scope("POST", {"cookie": "other=1; " + cookie["cookie"], "content-length": "1"})) is None
    assert guard.check(scope("POST", {"cookie": f"{token_cookie_name(PORT)}=t0K", "content-length": "1"}))[0] == 403
    assert guard.check(scope("PUT", {"content-length": "1"}))[0] == 403
    assert guard.check(scope("GET", {})) is None


# --- diagnostics ------------------------------------------------------------------------------


def test_diagnostics_keep_requested_and_observed_apart(client, rig) -> None:
    body = _seed(client, prompt=SEED).json()
    rig.wait_published(body["revision"])
    coordinator = rig.runtime._coordinator
    ctx = coordinator._context
    coordinator._context = SceneContext(
        epoch=ctx.epoch, context_revision=ctx.context_revision, anchor_revision=ctx.anchor_revision,
        summary="An old man by a window.", user_constraints=("keep him seated",),
        observed=(ObservedFact("a window on the right", "visual"), ObservedFact("a cat, maybe", "uncertain")),
        recent_beats=(*ctx.recent_beats, SceneBeat(99, "wave", "committed", "his hand is raised")),
    )  # fmt: skip

    scene = client.get("/api/scene-context").json()
    assert scene["user_stated"]["seed_prompt"] == SEED and scene["user_stated"]["constraints"] == ["keep him seated"]
    assert {i["requested"] for i in scene["rendered"]["items"]} == {SEED, "wave"}
    assert "not proof" in scene["rendered"]["label"]
    observed = scene["visually_observed"]["items"]
    assert {"fact": "a cat, maybe", "confidence": "uncertain"} in observed
    assert any(o["fact"] == "his hand is raised" for o in observed)
    assert all(o["fact"] != "wave" for o in observed)  # a request is never an observation

    director = client.get("/api/director/context").json()
    assert director["visible"] == ["a window on the right"]
    assert director["uncertain"] == [{"fact": "a cat, maybe", "confidence": "uncertain"}]
    assert director["user_specified"] == ["keep him seated"]
    assert [r["text"] for r in director["requested"]] == [SEED, "wave"]
    assert "a request is not proof" in director["director_input"]
    assert director["limits"]["recent_beats"] == 4 and director["prompt_revision"] == PROMPT_SHA

    status = client.get("/api/director/status").json()
    assert status["model_id"] == DIRECTOR and status["multimodal_validated"] is True
    assert status["prompt_revision"] == PROMPT_SHA and status["context_health"]["recent_beats"] == 2
    assert not any(isinstance(v, str) and ("\\" in v or v.endswith(".gguf")) for v in status.values())


def test_director_status_without_a_resident_service(tmp_path) -> None:
    rig = Rig(tmp_path, director_status=False)
    with TestClient(rig.app(web_dist=tmp_path / "no-dist"), base_url=BASE) as c:
        status = c.get("/api/director/status").json()
    assert status["model_id"] == DIRECTOR and status["multimodal_validated"] is None


# --- server-sent events (real uvicorn on a free loopback port) ------------------------------


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class LiveServer:
    def __init__(self, rig: Rig) -> None:
        port = _free_port()
        rig.settings = Settings(repo_root=rig.settings.repo_root, port=port)
        app = rig.app(web_dist=rig.settings.repo_root / "no-dist", heartbeat_s=0.2)
        self.server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning",
                                                    timeout_graceful_shutdown=1))  # fmt: skip
        self.thread = threading.Thread(target=self.server.run, daemon=True)
        self.base = f"http://127.0.0.1:{port}"

    def __enter__(self) -> httpx.Client:
        self.thread.start()
        deadline = time.monotonic() + TIMEOUT
        while not self.server.started:  # uvicorn exposes no completion signal but this flag
            assert time.monotonic() < deadline and self.thread.is_alive(), "uvicorn did not start"
            time.sleep(0.01)
        self.client = httpx.Client(base_url=self.base, timeout=TIMEOUT)
        assert self.client.get("/").status_code == 200
        return self.client

    def __exit__(self, *exc) -> None:
        self.client.close()
        self.server.should_exit = True
        self.thread.join(TIMEOUT)
        assert not self.thread.is_alive()


def _read_events(response: httpx.Response, until) -> tuple[list[dict], int]:
    """Parse SSE messages until ``until(message)``; returns (messages, keepalive comments)."""
    messages, current, comments = [], {}, 0
    for line in response.iter_lines():
        if line.startswith(":"):
            comments += 1
        elif line == "":
            if "id" in current:  # (the leading "retry:" block carries no event)
                messages.append(current)
                if until(current):
                    return messages, comments
            current = {}
        else:
            field, _, value = line.partition(": ")
            current[field] = value
    raise AssertionError(f"stream ended early: {messages}")


def test_events_are_ordered_published_with_media_and_resume_after_last_event_id(rig) -> None:
    import json

    with LiveServer(rig) as client:
        state = client.get("/api/state").json()
        stream_id = state["stream"]
        revision = None

        def published(m) -> bool:
            if m.get("event") != "bundle.published":
                return False
            return json.loads(m["data"])["revision"] == revision

        with client.stream("GET", f"/api/events?after={state['seq']}") as events:
            assert events.headers["content-type"].startswith("text/event-stream")
            revision = _seed(client).json()["revision"]
            messages, _ = _read_events(events, published)
        seqs = [int(m["id"].split(".")[1]) for m in messages]
        assert all(m["id"].startswith(f"{stream_id}.") for m in messages)
        assert seqs == list(range(1, len(seqs) + 1))  # strictly ordered, gap-free
        kinds = [m["event"] for m in messages]
        assert kinds[0] == "scene.epoch" and kinds[-1] == "bundle.published"
        first = json.loads(messages[0]["data"])
        assert first["preview"]["url"].endswith("/image.png")
        done = json.loads(messages[-1]["data"])
        assert done["media"]["idle_url"].endswith("/idle.mp4") and done["media"]["kind"] == "initial-idle"
        assert all(len(m["data"]) < 4096 for m in messages)  # small state events, never media bytes

        # Reconnect with Last-Event-ID from the middle: exactly the rest, in order.
        middle = messages[len(messages) // 2]["id"]
        with client.stream("GET", "/api/events", headers={"Last-Event-ID": middle}) as resumed:
            rest, _ = _read_events(resumed, published)
        assert [m["id"] for m in rest] == [m["id"] for m in messages[len(messages) // 2 + 1:]]

        # Nothing new: keepalive comments flow; a continuation then arrives in order.
        with client.stream("GET", "/api/events", headers={"Last-Event-ID": messages[-1]["id"]}) as live:
            revision = client.post("/api/scene", json={"instruction": "set the table"}).json()["revision"]
            more, _ = _read_events(live, published)
        assert int(more[0]["id"].split(".")[1]) == seqs[-1] + 1
        assert json.loads(more[-1]["data"])["media"]["action_url"].endswith("/action.mp4")

        # An id from another launch (or a future seq) -> resync, then live events.
        with client.stream("GET", "/api/events", headers={"Last-Event-ID": "deadbeef.3"}) as other:
            first_message, comments = _read_events(other, lambda m: True)
        assert first_message[0]["event"] == "resync"
        with client.stream("GET", "/api/events?after=999999") as future:
            assert _read_events(future, lambda m: True)[0][0]["event"] == "resync"
        with client.stream("GET", "/api/events") as idle:  # from now: only keepalives while nothing happens
            lines = idle.iter_lines()
            assert next(lines) == "retry: 2000"
            assert next(line for line in lines if line) == ": keepalive"
        assert client.get("/api/events", headers={"Last-Event-ID": "garbage"}).status_code == 400


def test_shutdown_ends_open_event_streams_at_once_without_cancelling_them(rig, caplog) -> None:
    """Ctrl+C with a page open: the AppServer ends the SSE stream (``closed``) when shutdown begins,
    so uvicorn never hits its graceful timeout, cancels nothing and logs no error (D-b)."""
    port = _free_port()
    rig.settings = Settings(repo_root=rig.settings.repo_root, port=port)
    app = rig.app(web_dist=rig.settings.repo_root / "no-dist", heartbeat_s=30.0)  # a stream blocked in its wait
    graceful_s = 20.0
    server = api.AppServer(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="info",
                                          timeout_graceful_shutdown=graceful_s))  # fmt: skip
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + TIMEOUT
    while not server.started:  # uvicorn exposes no completion signal but this flag
        assert time.monotonic() < deadline and thread.is_alive(), "uvicorn did not start"
        time.sleep(0.01)
    caplog.set_level("INFO", logger="uvicorn.error")
    with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=TIMEOUT) as client:
        assert client.get("/").status_code == 200
        with client.stream("GET", "/api/events") as events:
            lines = events.iter_lines()
            assert next(lines) == "retry: 2000"
            stop_at = time.monotonic()
            server.should_exit = True
            rest = [line for line in lines if line]
        thread.join(TIMEOUT)
        stopped_s = time.monotonic() - stop_at
    assert not thread.is_alive()
    assert any(line == "event: closed" for line in rest), rest
    assert stopped_s < graceful_s / 2, stopped_s  # not the graceful timeout
    errors = [r for r in caplog.records if r.levelno >= 40 or r.exc_info]
    assert errors == [], [r.getMessage() for r in errors]
    assert not any("Cancel" in r.getMessage() for r in caplog.records)


# --- restart (S10) ------------------------------------------------------------------------------

DEFAULT_PREFERENCES = {"width": 576, "height": 320, "fps": 24}


def _launch(rig: Rig) -> TestClient:
    return TestClient(rig.app(web_dist=rig.settings.repo_root / "no-dist"), base_url=BASE)


def test_state_after_a_restart_serves_the_committed_head_and_preferences_persist(tmp_path) -> None:
    rig = Rig(tmp_path)
    rig.persistent = True
    with _launch(rig) as c:
        assert c.get("/").status_code == 200
        rig.wait_published(_seed(c).json()["revision"])
        scene = c.post("/api/scene", json={"instruction": "set the table"}).json()
        rig.wait_published(scene["revision"])
        assert c.patch("/api/preferences", json=DEFAULT_PREFERENCES).status_code == 200
        before = c.get("/api/state").json()
        context_before = c.get("/api/director/context").json()
    assert rig.runtime.closed and rig.runtime.faults == []
    store = SqliteSceneStore.open(rig.settings.state_db_file, MediaRoots.of(rig.media))
    try:
        assert store.load_preferences() == DEFAULT_PREFERENCES
    finally:
        store.close()

    with _launch(rig) as c:  # a new launch: new token, new runtime, the same database and media
        assert c.get("/").status_code == 200
        state = c.get("/api/state").json()
        assert state["current"] == before["current"] and state["current"]["kind"] == "action+idle"
        assert state["head_anchor"] == before["head_anchor"] and state["epoch"] == before["epoch"]
        assert state["epoch_status"] == "ready" and state["stream"] != before["stream"] and state["seq"] == 0
        assert state["rendering"] == {"active": None, "pending_revision": None, "director_busy": False}
        assert state["preferences"] == DEFAULT_PREFERENCES
        assert [r["revision"] for r in state["revisions"]] == [r["revision"] for r in before["revisions"]]
        assert state["revisions"][-1]["media"] == before["revisions"][-1]["media"]
        idle = c.get(state["current"]["idle_url"])  # the player resumes the head's idle loop
        assert idle.status_code == 200 and idle.content == IDLE_BYTES
        recovery = state["recovery"]
        assert recovery["head_bundle_id"] == before["current"]["bundle_id"] and recovery["interrupted_revisions"] == []
        assert recovery["store"]["file"] == "state.sqlite3" and recovery["store"]["schema_version"] == SCHEMA_VERSION

        context = c.get("/api/director/context").json()
        assert context["director_input"] == context_before["director_input"]
        beat = {"revision": scene["revision"], "text": "set the table", "outcome": "committed"}
        assert context["requested"] == [beat]
        assert context["visible"] == [] and context["uncertain"] == []  # the request was never asserted
        scene_context = c.get("/api/scene-context").json()
        assert scene_context["visually_observed"]["items"] == [] and scene_context["planned"]["items"] == []

        nxt = c.post("/api/scene", json={"instruction": "pour the wine"}).json()
        assert nxt["revision"] == scene["revision"] + 1  # ids continue
        record = rig.wait_published(nxt["revision"])
        assert record.boundary_anchor_sha256 == before["current"]["anchor_sha256"]


def test_a_stored_preference_that_is_no_longer_validated_is_ignored(tmp_path) -> None:
    rig = Rig(tmp_path)
    rig.persistent = True
    store = SqliteSceneStore.open(rig.settings.state_db_file, MediaRoots.of(rig.media))
    store.save_preferences({"fps": 30})
    store.close()
    with _launch(rig) as c:
        assert c.get("/api/state").json()["preferences"] == DEFAULT_PREFERENCES


def test_scene_context_lists_planned_requests_apart_from_rendered_ones(client, rig) -> None:
    rig.wait_published(_seed(client).json()["revision"])
    rig.renderer.gates["continuation"] = gate = threading.Event()
    try:
        first = client.post("/api/scene", json={"instruction": "set the table"}).json()["revision"]
        rig.runtime.wait_until(lambda s: s.active is not None and s.active.revision == first, TIMEOUT)
        second = client.post("/api/scene", json={"instruction": "pour the wine"}).json()["revision"]
        view = client.get("/api/scene-context").json()
        assert [(i["revision"], i["requested"]) for i in view["planned"]["items"]] == [
            (first, "set the table"), (second, "pour the wine")]  # fmt: skip
        assert view["rendered"]["items"] == [] and view["visually_observed"]["items"] == []
        assert "not asserted" in view["planned"]["label"]
    finally:
        gate.set()
    rig.wait_published(second)
    view = client.get("/api/scene-context").json()
    assert view["planned"]["items"] == []
    assert [i["requested"] for i in view["rendered"]["items"]] == ["set the table", "pour the wine"]


def test_model_selection_is_read_only_diagnostics_with_the_last_known_good(tmp_path) -> None:
    """S11: each launch's model selection is recorded in SQLite and served read-only."""
    rig = Rig(tmp_path)
    rig.persistent = True
    base_factory = rig.factory
    reports = [
        {"director": {"bundle_id": DIRECTOR, "source": "default", "slots": []}, "gpu": {"bundle_id": GPU, "slots": []}},
        {"director": {"bundle_id": DIRECTOR, "source": "default", "fallback_reason": "probe failed",
                      "slots": [{"slot": "director", "status": "rejected", "reason": "probe failed"}]},
         "gpu": {"bundle_id": "ltx25-distilled@ffffffffffff", "source": "override",
                 "slots": [{"slot": "video_vae", "status": "selected", "reason": None}]}},
    ]  # fmt: skip

    def factory(settings):
        runtime = base_factory(settings)
        report = reports.pop(0)
        runtime.record_model_launch(report["director"]["bundle_id"], report["gpu"]["bundle_id"], report)
        return runtime

    rig.factory = factory
    with _launch(rig) as c:
        assert c.get("/").status_code == 200
        first = c.get("/api/state").json()["diagnostics"]["models"]
        assert first["last_known_good"] is None and first["gpu"]["bundle_id"] == GPU
    with _launch(rig) as c:
        assert c.get("/").status_code == 200
        models = c.get("/api/state").json()["diagnostics"]["models"]
        assert models["launch_id"] == first["launch_id"] + 1
        lkg = models["last_known_good"]
        assert (lkg["launch_id"], lkg["director_bundle_id"], lkg["gpu_bundle_id"]) == (first["launch_id"], DIRECTOR, GPU)
        assert (lkg["director_changed"], lkg["gpu_changed"]) == (False, True)
        assert models["gpu"]["slots"][0] == {"slot": "video_vae", "status": "selected", "reason": None}
        status = c.get("/api/director/status").json()
        assert status["models"]["fallback_reason"] == "probe failed"
        assert status["models"]["slots"][0]["status"] == "rejected" and status["models"]["last_known_good"] == lkg
        # read-only: there is no route to choose or upload models
        assert c.post("/api/models", json={}).status_code in (404, 405)
        assert c.patch("/api/preferences", json={"model": "x"}).status_code == 422
    store = SqliteSceneStore.open(rig.settings.state_db_file, MediaRoots.of(rig.media))
    try:
        assert store.last_model_launch()["gpu_bundle_id"] == "ltx25-distilled@ffffffffffff"
    finally:
        store.close()
