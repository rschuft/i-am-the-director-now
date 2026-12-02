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
import re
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
from i_am_the_director_now.application.runtime import NormalizedUpload, Published, SceneRuntime, StagedAnchor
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
from i_am_the_director_now.server import api, forms
from i_am_the_director_now.server.api import create_app, uvicorn_config
from i_am_the_director_now.server.security import LoopbackGuard, token_cookie_name
from i_am_the_director_now.settings import Settings, load_settings
from i_am_the_director_now.inference import recipe
from i_am_the_director_now.inference.protocol import Progress
from i_am_the_director_now.steering.director import DirectorResult, DirectorSource, DirectorStatus, DirectorTimings
from i_am_the_director_now.steering.prompt_loader import prompt_sha256
from i_am_the_director_now.steering.prompts import PromptCatalog
from i_am_the_director_now.steering.scene_context import ObservedFact, SceneBeat, SceneContext
from i_am_the_director_now.application.runtime_ports import DirectorCannot, MediaCannot, RendererCannot, Unsupported

GPU = "ltx25-distilled@0123456789ab"
DIRECTOR = "gemma4-e2b-qat@abcdef012345"
PROMPT_SHA = hashlib.sha256(b"prompt").hexdigest()
SEED = "he smiles and slowly turns his head toward the window"
PORT = 8765
BASE = f"http://127.0.0.1:{PORT}"
TIMEOUT = 30.0
ACTION_BYTES = bytes(range(256)) * 800  # 204800 bytes of "video"
IMAGES = Path(__file__).resolve().parents[1] / "fixtures" / "images"
REPO = Path(__file__).resolve().parents[2]


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# --- fakes -------------------------------------------------------------------------------


class FakeDirector(DirectorCannot):
    def __init__(self, with_status: bool = True) -> None:
        self.bundle_id = DIRECTOR
        self.calls: list[tuple] = []
        self.with_status = with_status

    def current_prompt_sha(self) -> str:
        return PROMPT_SHA

    def status(self) -> DirectorStatus:
        if not self.with_status:  # W46a: the explicit "cannot" of the director port
            raise Unsupported("this director has no status")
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


class FakeRenderer(RendererCannot):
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
            request.output_frames, True, 48000, request.output_frames / request.fps,
            {"conditioning_ms": 1.0, "diffusion_ms": 2.0, "decode_ms": 1.0, "encode_ms": 1.0, "total_ms": 5.0},
            1, 1, 1, 1, 1, 0, 4242, 1, 1, len(self.requests),
        )  # fmt: skip


class BundleMedia(MediaCannot):
    """Fake FFmpeg work, real normalize_upload and real staged/published bundle manifests."""

    def __init__(self, root: Path) -> None:
        self.uploads_root, self.staging_root = root / "uploads", root / "staging"
        self.published_root = root / "published"
        for d in (self.uploads_root, self.staging_root, self.published_root):
            d.mkdir(parents=True)
        self.anchor_gate: threading.Event | None = None  # holds an image-only opening while it stages

    def normalize_upload(self, source, dest, *, width=576, height=320, framing=None):
        image = anchors.normalize_upload(Path(source), Path(dest), width=width, height=height, framing=framing)
        return NormalizedUpload(image.path, image.sha256)

    def normalize_reference(self, source, dest):  # post-S13 I4: the real reference normalization
        image = anchors.normalize_reference(Path(source), Path(dest))
        return NormalizedUpload(image.path, image.sha256, image.width, image.height)

    def package(self, request, result, direction):
        staging = self.staging_root / request.job_id
        action = staging / "action.mp4"
        Path(result.media_path).rename(action)
        anchor = staging / "anchor.png"
        anchor.write_bytes(f"last frame of {request.job_id}".encode())
        files = (stage_file_record(action, "action_video"), stage_file_record(anchor, "next_anchor"))
        ref = {"file": "anchor.png", "sha256": _sha(anchor)}
        frame0 = {"frame_idx": 0, "sha256": _sha(request.conditioning[0].path)}
        body = {"job_id": request.job_id, "provenance": {"conditioning": [frame0]},
                "media": {"action": {"video": {"frames": request.output_frames, "frame_rate": "24/1"}}}}  # fmt: skip
        write_part_manifest(staging, "action", files=files, anchor=ref, body=body)
        return StagedAnchor(anchor, ref["sha256"])

    def stage_anchor(self, job_id, anchor, *, width, height):
        if self.anchor_gate is not None:
            assert self.anchor_gate.wait(TIMEOUT)
        staging = self.staging_root / job_id
        staging.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(anchor, staging / "anchor.png")
        record = stage_file_record(staging / "anchor.png", "next_anchor")
        ref = {"file": "anchor.png", "sha256": record.sha256}
        write_part_manifest(staging, "anchor", files=(record,), anchor=ref, body={"job_id": job_id})
        return StagedAnchor(staging / "anchor.png", record.sha256)

    def motion_prefix(self, anchor, anchor_sha256):
        return first_frame("anchor", "fake media: no action tail")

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
                                    gpu_bundle_id=GPU, store=store, prompts=prompts,
                                    **{"fixed_length": recipe.SEGMENT_FRAMES, **extra})  # fmt: skip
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


def test_storage_is_measured_on_request_and_a_cleanup_says_what_goes_then_removes_it(client, rig) -> None:
    """W7: Settings > Storage over the API (tests/unit/test_storage.py covers each category and cleanup)."""
    media = Path(rig.runtime.media.published_root).parent
    preview = media / "start-images" / "start_0123456789abcdef" / "image.png"
    preview.parent.mkdir(parents=True)
    preview.write_bytes(b"x" * 1234)
    view = client.get("/api/settings/storage").json()
    got = {c["id"]: c for c in view["categories"]}
    assert got["previews"]["bytes"] == 1234 and got["previews"]["action"] == "previews-caches"
    assert got["trained-loras"]["action"] == "delete-actors" and view["measured_ms"] >= 0  # W26: Delete all actors
    assert [t["id"] for t in view["tabs"]] == ["actors", "history", "logs", "caches"]
    plan = client.get("/api/settings/storage/clean/previews-caches").json()
    assert plan["title"] == "Clear starting-image previews" and plan["bytes"] == 1234 and preview.is_file()  # only listed
    assert client.get("/api/settings/storage/clean/everything").status_code == 404
    done = client.post("/api/settings/storage/clean", json={"action": "previews-caches"}).json()
    assert done["removed"] == 1 and done["freed"] == 1234 and not preview.exists()
    assert client.post("/api/settings/storage/clean", json={"action": "everything"}).status_code == 404


def test_start_again_is_refused_plainly_without_a_failed_opening(client) -> None:
    """W6: POST /api/scene/start-again (tests/unit/test_start_again.py covers the runtime)."""
    r = client.post("/api/scene/start-again", json={})
    assert r.status_code == 409 and r.json()["detail"] == "only a scene whose opening failed can start again"


def test_the_page_has_an_icon_so_no_page_load_asks_for_a_missing_favicon(rig, tmp_path) -> None:
    """W4: every page load's /favicon.ico was a 404 (built or not)."""
    for dist in (rig.settings.repo_root / "no-dist", tmp_path / "dist"):
        dist.mkdir(parents=True, exist_ok=True)
        with TestClient(rig.app(web_dist=dist), base_url=BASE) as c:
            ico, svg = c.get("/favicon.ico"), c.get("/favicon.svg")
        for icon in (ico, svg):
            assert icon.status_code == 200 and icon.headers["content-type"].startswith("image/svg+xml")
            assert icon.content.startswith(b"<svg ") and len(icon.content) < 2048
    assert '<link rel="icon" type="image/svg+xml" href="/favicon.svg" />' in (REPO / "web" / "index.html").read_text("utf-8")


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
        " i_am_the_director_now.application.runtime, i_am_the_director_now.inference.client,"
        " i_am_the_director_now.media.ffmpeg, i_am_the_director_now.steering.director;"
        "print('torch' in sys.modules, 'ltx_core' in sys.modules)"
    )
    out = subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, check=True, creationflags=0x08000000
    )
    assert out.stdout.strip() == "False False"


# --- seed uploads -------------------------------------------------------------------------


def test_literal_anchor_upload_publishes_its_anchor_and_strips_metadata(client, rig) -> None:
    response = _seed(client, _jpeg(exif=True))
    assert response.status_code == 202
    body = response.json()
    assert body["mode"] == "literal_anchor" and body["epoch"] == 1
    # A literal anchor renders nothing: its A0 may already be published when the answer is built (a race the test
    # once lost about one run in five).
    assert body["status"] in ("queued", "rendering", "published")
    preview = body["preview"]
    assert preview["url"] == f"/media/{preview['id']}/{preview['sha256'][:16]}/image.png"  # post-S13 MC1: its tag

    still = client.get(preview["url"])  # immediately previewable
    assert still.status_code == 200 and still.headers["content-type"] == "image/png"
    assert still.headers["etag"] == f'"{preview["sha256"]}"' == f'"{hashlib.sha256(still.content).hexdigest()}"'
    image = Image.open(io.BytesIO(still.content))
    assert image.size == (768, 448) and "exif" not in image.info and not image.getexif()

    rig.wait_published(body["revision"])
    state = client.get("/api/state").json()
    assert state["epoch_status"] == "ready" and state["mode"] == "literal_anchor"
    current = state["current"]
    assert current["kind"] == "anchor" and current["revision"] == body["revision"]
    assert current["action_url"] is None and "idle_url" not in current
    assert client.get(current["anchor_url"]).status_code == 200
    assert state["head_anchor"]["sha256"] == preview["sha256"] == current["anchor_sha256"]  # A0 = the upload
    assert "path" not in state["head_anchor"]
    assert [r.mode for r in rig.renderer.requests] == []  # nothing renders for an image-only opening
    assert rig.director.calls == [] and state["segments"] == []  # nothing to play yet: the still stays up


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
    assert current["kind"] == "action"
    assert client.get(current["action_url"]).content == ACTION_BYTES
    assert state["head_anchor"]["sha256"] != body["preview"]["sha256"]  # A0 = the opening's last frame
    opening = state["revisions"][-1]
    assert opening["instruction"] == SEED and opening["kind"] == "seeded_opening"
    assert opening["media"]["action_url"] == current["action_url"]


def test_blank_seed_prompt_means_literal_anchor(client, rig) -> None:
    body = _seed(client, prompt="   ").json()
    assert body["mode"] == "literal_anchor"
    rig.wait_published(body["revision"])


def test_continuation_before_a0_queues_and_the_starting_image_stays_visible(client, rig) -> None:
    rig.media.anchor_gate = anchor_gate = threading.Event()
    seed = _seed(client).json()
    scene = client.post("/api/scene", json={"instruction": "set the table"})
    assert scene.status_code == 202
    queued = scene.json()
    # Literal mode: directed against A0 while it is staged, but never rendered before it.
    assert queued["status"] in ("queued", "directing", "directed") and queued["instruction"] == "set the table"

    state = client.get("/api/state").json()
    assert state["epoch_status"] == "initializing" and state["current"] is None
    assert state["preview"]["sha256"] == seed["preview"]["sha256"]
    assert all(r.mode != "continuation" for r in rig.renderer.requests)  # nothing renders before A0

    rig.renderer.gates["continuation"] = render_gate = threading.Event()
    anchor_gate.set()
    rig.wait_published(seed["revision"])
    rig.runtime.wait_until(lambda s: s.active is not None and s.active.revision == queued["revision"], TIMEOUT)
    state = client.get("/api/state").json()
    # The committed A0 is shown (as the still) while the continuation renders.
    assert state["epoch_status"] == "ready" and state["current"]["kind"] == "anchor"
    assert state["rendering"]["active"]["revision"] == queued["revision"]
    assert client.get(state["current"]["anchor_url"]).status_code == 200

    render_gate.set()
    rig.wait_published(queued["revision"])
    state = client.get("/api/state").json()
    assert state["current"]["kind"] == "action" and state["current"]["revision"] == queued["revision"]
    directions = [(r["revision"], r["kind"], r["status"]) for r in state["revisions"]]
    assert directions == [(seed["revision"], "literal_anchor", "published"),
                          (queued["revision"], "continuation", "published")]  # fmt: skip
    a0 = state["revisions"][0]["media"]
    assert a0["kind"] == "anchor" and a0["action_url"] is None
    assert [v["revision"] for v in state["segments"]] == [queued["revision"]]  # the only playable segment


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

    monkeypatch.setattr(forms, "MAX_UPLOAD_BYTES", 1000)  # the in-stream cap
    assert _seed(client).status_code == 413
    monkeypatch.setattr(forms, "SEED_BODY_LIMIT", 500)  # the declared-length cap, before any read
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
    assert state["preferences"] == {"width": 768, "height": 448, "fps": 24}  # a new scene's default, no stored choice
    assert state["profiles"] == [
        {"width": 576, "height": 320, "fps": 24, "action_frames": 288, "action_s": recipe.MEASURED_ACTION_S[(576, 320)],
         "action_s_per_10s": round(recipe.MEASURED_ACTION_S[(576, 320)] * 265 / 313),
         "default": False},
        {"width": 768, "height": 448, "fps": 24, "action_frames": 288, "action_s": recipe.MEASURED_ACTION_S[(768, 448)],
         "action_s_per_10s": round(recipe.MEASURED_ACTION_S[(768, 448)] * 265 / 313),
         "default": True},
        {"width": 1024, "height": 576, "fps": 24, "action_frames": 288, "action_s": recipe.MEASURED_ACTION_S[(1024, 576)],
         "action_s_per_10s": round(recipe.MEASURED_ACTION_S[(1024, 576)] * 265 / 313),
         "default": False},
        {"width": 1280, "height": 704, "fps": 24, "action_frames": 288, "action_s": recipe.MEASURED_ACTION_S[(1280, 704)],
         "action_s_per_10s": round(recipe.MEASURED_ACTION_S[(1280, 704)] * 265 / 313),
         "default": False},
        {"width": 1536, "height": 896, "fps": 24, "action_frames": 288, "action_s": recipe.MEASURED_ACTION_S[(1536, 896)],
         "action_s_per_10s": round(recipe.MEASURED_ACTION_S[(1536, 896)] * 265 / 313),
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


def test_the_largest_size_renders_a_whole_new_scene_at_that_size(client, rig) -> None:
    """Post-S13 R1: 1536x896 is a preference like any other; upload, opening and continuation all use it."""
    assert client.patch("/api/preferences", json={"width": 1536, "height": 896, "fps": 24}).status_code == 200
    seeded = _seed(client, prompt=SEED).json()
    assert seeded["size"] == {"width": 1536, "height": 896}
    assert Image.open(io.BytesIO(client.get(seeded["preview"]["url"]).content)).size == (1536, 896)
    rig.wait_published(seeded["revision"])
    opening = rig.renderer.requests[-1]
    assert (opening.mode, opening.width, opening.height, opening.frames) == ("seeded_opening", 1536, 896, 289)
    cont = client.post("/api/scene", json={"instruction": "he sits down"}).json()
    rig.wait_published(cont["revision"])
    last = rig.renderer.requests[-1]
    assert (last.mode, last.width, last.height) == ("continuation", 1536, 896)
    assert client.get("/api/state").json()["scene_size"] == {"width": 1536, "height": 896}


def test_a_size_change_applies_to_the_next_new_scene_only(client, rig) -> None:
    first = _seed(client).json()
    assert first["size"] == {"width": 768, "height": 448}
    rig.wait_published(first["revision"])
    assert client.patch("/api/preferences", json={"width": 1024, "height": 576, "fps": 24}).status_code == 200
    # The running scene keeps its size: its next action renders at 768x448.
    cont = client.post("/api/scene", json={"instruction": "she waves"}).json()
    rig.wait_published(cont["revision"])
    assert (rig.renderer.requests[-1].width, rig.renderer.requests[-1].height) == (768, 448)
    state = client.get("/api/state").json()
    assert state["scene_size"] == {"width": 768, "height": 448}
    assert state["preferences"] == {"width": 1024, "height": 576, "fps": 24}
    # The next new scene renders every part at the new size: the upload and the opening.
    second = _seed(client, prompt=SEED).json()
    assert second["size"] == {"width": 1024, "height": 576}
    assert Image.open(io.BytesIO(client.get(second["preview"]["url"]).content)).size == (1024, 576)
    rig.wait_published(second["revision"])
    opening = rig.renderer.requests[-1]
    assert (opening.mode, opening.width, opening.height, opening.frames) == ("seeded_opening", 1024, 576, 289)
    cont2 = client.post("/api/scene", json={"instruction": "he sits down"}).json()
    rig.wait_published(cont2["revision"])
    assert (rig.renderer.requests[-1].width, rig.renderer.requests[-1].height) == (1024, 576)
    state = client.get("/api/state").json()
    assert state["scene_size"] == {"width": 1024, "height": 576}
    sizes = {r["revision"]: r["size"] for r in state["revisions"]}
    assert sizes[first["revision"]] == sizes[cont["revision"]] == {"width": 768, "height": 448}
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
    assert not record["prompts"]  # no director prompt was used
    # Director on (default) for the next submission: the director runs again.
    on = client.post("/api/scene", json={"instruction": "she sits down"}).json()
    rig.wait_published(on["revision"])
    assert rig.director.calls == [("continuation", "she sits down")]
    record = next(r for r in client.get("/api/state").json()["revisions"] if r["revision"] == on["revision"])
    assert record["direct"] is False and record["direction_mode"] == "image_grounded_enhancement"
    assert set(record["prompts"]) == {"director_system"}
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
    # (post-S13 W1e: the scene context leaves an empty section out, so no description line at all.)
    assert "Fixed appearance description" not in client.get("/api/director/context").json()["director_input"]
    files = {"image": ("photo.jpg", _jpeg(), "image/jpeg")}
    bad = client.post("/api/seed", files=files, data={"seed_prompt": SEED, "direct": "maybe"})
    assert bad.status_code == 422 and "direct" in bad.json()["detail"]


def test_a_direction_of_several_lines_is_kept_and_sent_on_by_the_director_switch(client, rig) -> None:
    """W20: the record keeps the lines as sent; director off, LTX gets them as one paragraph; on, the director gets
    them verbatim."""
    seed = _seed(client).json()
    rig.wait_published(seed["revision"])
    words = "she looks up\nThe camera slowly pushes in."
    off = client.post("/api/scene", json={"instruction": words, "direct": True})
    assert off.status_code == 202, off.text
    rig.wait_published(off.json()["revision"])
    assert rig.renderer.requests[-1].prompt == "she looks up. The camera slowly pushes in."
    on = client.post("/api/scene", json={"instruction": words}).json()
    rig.wait_published(on["revision"])
    assert rig.director.calls[-1] == ("continuation", words)
    records = {r["revision"]: r for r in client.get("/api/state").json()["revisions"]}
    assert records[off.json()["revision"]]["instruction"] == words == records[on["revision"]]["instruction"]
    assert records[off.json()["revision"]]["resolved_prompt"] == "she looks up. The camera slowly pushes in."


def test_render_progress_reaches_the_state_and_the_event_log(client, rig) -> None:
    seed = _seed(client).json()
    rig.wait_published(seed["revision"])
    rig.renderer.progress["continuation"] = [Progress("x", "accepted"), Progress("x", "diffusion"),
                                             Progress("x", "diffusion", 3, 11)]  # fmt: skip
    rig.renderer.gates["continuation"] = gate = threading.Event()
    cont = client.post("/api/scene", json={"instruction": "she waves"}).json()
    rt = rig.runtime
    snap = rt.wait_until(lambda s: s.active is not None and (s.active.progress or {}).get("step") == 3, TIMEOUT)
    assert snap.active.progress == {"render": "action", "phase": "diffusion", "step": 3, "steps": 11, "frames": 288}
    active = client.get("/api/state").json()["rendering"]["active"]
    assert active["revision"] == cont["revision"] and active["stage"] == "render"
    assert active["progress"] == {"render": "action", "phase": "diffusion", "step": 3, "steps": 11, "frames": 288}
    gate.set()
    rig.wait_published(cont["revision"])
    kinds = [(e.kind, e.data.get("phase"), e.data.get("step"), e.data.get("stage")) for e in rt.events_after(0)
             if e.kind in ("job.progress", "job.stage") and e.revision == cont["revision"]]  # fmt: skip
    assert kinds == [("job.progress", "length", None, "render"),  # post-S13 D6: the chosen length first
                     ("job.progress", "accepted", None, "render"), ("job.progress", "diffusion", None, "render"),
                     ("job.progress", "diffusion", 3, "render"), ("job.stage", None, None, "package"),
                     ("job.stage", None, None, "publish")]  # fmt: skip
    assert client.get("/api/state").json()["rendering"]["active"] is None  # cleared on publish


def test_the_split_setting_and_each_revisions_length_are_served(client, rig) -> None:
    """Post-S13 D6: ``split`` in the state and the settings, ``PUT /api/settings/split-directions`` (strict bool), and
    every rendered revision's ``length`` and ``frames`` (this rig pins the pre-D6 12 s length)."""
    state = client.get("/api/state").json()
    assert state["split"]["enabled"] is False and state["split"]["max_parts"] == 4 and state["queued_revisions"] == []
    assert state["split"]["default"] is False  # D6's predeclared rule: off by default
    on = client.put("/api/settings/split-directions", json={"enabled": True})
    assert on.status_code == 200 and on.json()["split"]["enabled"] is True
    # W38: the longest segment is the setting (20 s by default), also the fallback; lengths are predicted by default.
    assert state["split"]["lengths"] == {"min_s": 2.0, "max_s": 20.0, "fallback_s": 20.0, "predicted": True}
    off = client.put("/api/settings/split-directions", json={"enabled": False})
    assert off.status_code == 200 and off.json()["split"]["enabled"] is False
    assert client.get("/api/settings").json()["split"]["enabled"] is False
    for bad in ({"enabled": "no"}, {"enabled": 1}, {}, {"enabled": True, "x": 1}):
        assert client.put("/api/settings/split-directions", json=bad).status_code == 422
    seed = _seed(client, prompt=SEED).json()
    rig.wait_published(seed["revision"])
    view = next(r for r in client.get("/api/state").json()["revisions"] if r["revision"] == seed["revision"])
    assert view["part"] is None and view["frames"] == 288
    assert view["length"] == {"frames": 288, "seconds": 12.0, "source": "fixed", "reason": "a fixed length (test or harness)"}


def test_settings_list_edit_restore_and_record_prompt_fingerprints(client, rig) -> None:
    settings = client.get("/api/settings").json()
    prompts = {p["id"]: p for p in settings["prompts"]}
    assert list(prompts) == ["director_system", "appearance_request"]
    appearance = prompts["appearance_request"]
    assert appearance["text"] == appearance["default_text"] and not appearance["edited"] and appearance["editable"]
    edit_file = rig.settings.config_dir / "appearance.request.md"
    assert not edit_file.exists()

    edited_text = "Describe only the people in the frame."
    saved = client.put("/api/settings/prompts/appearance_request", json={"text": edited_text + "\r\n"})
    assert saved.status_code == 200
    view = saved.json()
    assert view["edited"] and view["text"] == edited_text and view["sha256"] == prompt_sha256(edited_text)
    assert edit_file.read_text(encoding="utf-8") == edited_text + "\n"

    restored = client.post("/api/settings/prompts/appearance_request/restore", content=b"{}",
                           headers={"Content-Type": "application/json"})  # fmt: skip
    assert restored.status_code == 200 and not restored.json()["edited"] and not edit_file.exists()


def test_a_leftover_idle_prompt_edit_file_is_inert(client, rig) -> None:
    leftover = rig.settings.config_dir / "idle.prompt.md"
    leftover.parent.mkdir(parents=True, exist_ok=True)
    leftover.write_text("An idle prompt edited in an earlier build.\n", encoding="utf-8")
    assert [p["id"] for p in client.get("/api/settings").json()["prompts"]] == ["director_system", "appearance_request"]
    assert client.get("/api/settings/prompts/idle").status_code in (404, 405)
    assert client.put("/api/settings/prompts/idle", json={"text": "x y z"}).status_code == 404
    seed = _seed(client).json()
    rig.wait_published(seed["revision"])
    assert leftover.read_text(encoding="utf-8") == "An idle prompt edited in an earlier build.\n"  # kept, never read


def test_settings_reject_invalid_prompts_and_unknown_ids(client, rig) -> None:
    for bad in ("", "   ", "x" * 4001, "<|turn>system", "bad \x00 byte"):
        response = client.put("/api/settings/prompts/appearance_request", json={"text": bad})
        assert response.status_code == 422, bad
    assert not (rig.settings.config_dir / "appearance.request.md").exists()
    assert client.put("/api/settings/prompts/nope", json={"text": "x"}).status_code == 404
    assert client.post("/api/settings/prompts/nope/restore", content=b"{}").status_code == 404
    assert client.put("/api/settings/prompts/appearance_request", json={"text": "ok", "extra": 1}).status_code == 422
    # Saving the shipped text is no edit (no file); a director prompt edit is long but within its limit.
    shipped = client.get("/api/settings").json()["prompts"][1]["default_text"]
    assert not client.put("/api/settings/prompts/appearance_request", json={"text": shipped}).json()["edited"]
    # W22: a director prompt edit keeps the reply form's labels; without them it is refused (nothing is written).
    formless = client.put("/api/settings/prompts/director_system", json={"text": "# Director\nBe brief."})
    assert formless.status_code == 422 and "reply form" in formless.json()["detail"]
    assert not (rig.settings.config_dir / "director.system.md").exists()
    long = "# Director\nChanges: People: Place: Prompt:\n## Scene description task\n" + "Keep it short and visual. " * 400
    view = client.put("/api/settings/prompts/director_system", json={"text": long}).json()
    assert view["edited"] and len(view["text"]) <= view["max_chars"] == 12_000 and not view["outdated"]
    restored = client.post("/api/settings/prompts/director_system/restore", content=b"{}").json()
    assert not restored["edited"] and restored["text"] == restored["default_text"]


def test_settings_writes_need_the_launch_token(rig) -> None:
    with TestClient(rig.app(web_dist=rig.settings.repo_root / "no-dist"), base_url=BASE) as c:
        # No GET / first: no token cookie.
        assert c.get("/api/settings").status_code == 200  # reads are allowed (same-origin page)
        assert c.put("/api/settings/prompts/appearance_request", json={"text": "x y z"}).status_code == 403
        assert c.post("/api/settings/prompts/appearance_request/restore", content=b"{}").status_code == 403
        assert c.put("/api/settings/prompts/appearance_request", json={"text": "x y z"},
                     headers={"Origin": "http://evil.example"}).status_code == 403  # fmt: skip
    assert not (rig.settings.config_dir / "appearance.request.md").exists()


def test_playback_leases_are_idempotent_and_media_must_exist(client, rig) -> None:
    body = _seed(client).json()
    rig.wait_published(body["revision"])
    bundle, _tag, name = client.get("/api/state").json()["current"]["anchor_url"].removeprefix("/media/").split("/")
    anchor = f"{bundle}/{name}"  # a lease names the file by its id (post-S13 MC1: the URL also carries its tag)
    beat = {"holder": "tab-1", "action": "heartbeat", "media": [anchor]}
    assert client.post("/api/playback", json=beat).json() == {"holder": "tab-1", "leases": [anchor]}
    assert client.post("/api/playback", json=beat).json() == {"holder": "tab-1", "leases": [anchor]}
    assert anchor in client.app.state.leases.leased()
    unknown = client.post("/api/playback", json={**beat, "media": ["e9999-r000001-anchor/anchor.png"]})
    assert unknown.status_code == 404
    release = {"holder": "tab-1", "action": "release", "media": [anchor]}
    assert client.post("/api/playback", json=release).json() == {"holder": "tab-1", "leases": []}
    assert client.post("/api/playback", json=release).json() == {"holder": "tab-1", "leases": []}
    assert client.app.state.leases.leased() == set()
    assert client.post("/api/playback", json={**beat, "holder": "../x"}).status_code == 422


def test_an_earlier_scene_is_reclaimed_while_the_current_scene_and_leases_are_kept(rig) -> None:
    # Ceiling for 3.5 action bundles: every bundle of the CURRENT scene is always kept; an earlier
    # scene's bundles go oldest first unless a player leases them.
    rig.ceiling = int(3.5 * len(ACTION_BYTES))
    with TestClient(rig.app(web_dist=rig.settings.repo_root / "no-dist"), base_url=BASE) as client:
        assert client.get("/").status_code == 200

        def direct(text: str) -> str:
            revision = client.post("/api/scene", json={"instruction": text}).json()["revision"]
            return rig.wait_published(revision).result.bundle_id

        a0 = rig.wait_published(_seed(client, prompt=SEED).json()["revision"]).result.bundle_id
        b2 = direct("set the table")
        b3 = direct("pour the wine")
        leased = f"{b2}/action.mp4"  # a page still holds b2 of the first scene ...
        beat = {"holder": "tab-1", "action": "heartbeat", "media": [leased], "ttl_s": 60}
        assert client.post("/api/playback", json=beat).status_code == 200
        rows = rig.runtime.store.lease_rows()
        assert [(r["holder"], r["media"], r["asset_id"], r["kind"]) for r in rows if r["kind"] == "browser"] == [
            ("tab-1", leased, f"bundle:{b2}", "browser")]  # fmt: skip  # journaled in SQLite

        # A new scene: the previous one is history now, reclaimed once the tree is over the ceiling.
        c0 = rig.wait_published(_seed(client, prompt=SEED).json()["revision"]).result.bundle_id
        c2 = direct("the new scene goes on")
        rig.runtime.wait_reclaimed()  # W46b: the removals run after the runtime's lock is released
        published = rig.media.published_root
        assert (published / c0).is_dir() and (published / c2).is_dir()  # the current scene is whole
        assert (published / b2).is_dir()  # leased
        assert not (published / a0).exists() and not (published / b3).exists()
        assert client.get(f"/media/{a0}/action.mp4").status_code == 404
        assert client.get(f"/media/{b2}/action.mp4", headers={"Range": "bytes=0-9"}).status_code == 206
        state = client.get("/api/state").json()
        assert [v["bundle_id"] for v in state["segments"]] == [c0, c2]
        views = {r["revision"]: r["media"] for r in state["revisions"]}
        by_bundle = {r.result.bundle_id: r.revision for r in rig.runtime.snapshot().records}
        assert views[by_bundle[b3]] is None and views[by_bundle[b2]]["bundle_id"] == b2  # live media only
        assert client.post("/api/playback", json={**beat, "media": [f"{b3}/action.mp4"]}).status_code == 404
        media = state["diagnostics"]["media"]
        assert media["ceiling_bytes"] == rig.ceiling and media["startup"]["trigger"] == "startup"
        assert state["scene_media"]["bundles"] == 2 and state["scene_media"]["over_ceiling"] is False

        # Release: b2 is unprotected history now; the next publish reclaims it.
        client.post("/api/playback", json={"holder": "tab-1", "action": "release", "media": []})
        assert [r for r in rig.runtime.store.lease_rows() if r["kind"] == "browser"] == []
        c3 = direct("and on")
        rig.runtime.wait_reclaimed()
        assert not (published / b2).exists() and (published / c3).is_dir() and (published / c0).is_dir()
        states = {a["id"]: a["state"] for a in rig.runtime.store.assets()}
        assert states[f"bundle:{b2}"] == "deleted"  # removed by this run
        assert f"bundle:{b3}" not in states  # W46b (F8): removed by an earlier run, its row purged by a later one


def test_the_segments_list_is_the_whole_scene_in_order(client, rig) -> None:
    opening = rig.wait_published(_seed(client, prompt=SEED).json()["revision"])
    second = rig.wait_published(client.post("/api/scene", json={"instruction": "set the table"}).json()["revision"])
    state = client.get("/api/state").json()
    segments = state["segments"]
    assert [s["bundle_id"] for s in segments] == [opening.result.bundle_id, second.result.bundle_id]
    first = segments[0]
    action_tag = hashlib.sha256(ACTION_BYTES).hexdigest()[:16]  # post-S13 MC1: the remux carries its source's tag
    assert first["action_url"] == f"/media/{first['bundle_id']}/{action_tag}/action.mp4"
    assert first["stream_url"] == f"/media/{first['bundle_id']}/{action_tag}/action.fmp4" and first["frames"] == 288
    assert first["fps"] == 24 and first["duration_s"] == 12.0 and first["revision"] == opening.revision
    assert client.get(first["action_url"]).status_code == 200
    # This rig's fake media has no FFmpeg tools; the real remux is covered by the browser contract.
    assert client.get(first["stream_url"]).status_code == 503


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
    assert full.headers["etag"] == f'"{sha}"' and full.headers["cache-control"] == "private, max-age=31536000, immutable"
    assert url == f"/media/{published['bundle_id']}/{sha[:16]}/action.mp4"  # post-S13 MC1: the URL names the bytes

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


def test_media_urls_carry_their_content_tag_and_the_old_shape_is_only_revalidated(client, published) -> None:
    """Post-S13 MC1: ids like e0001-r000001 restart after a reset, so only a URL naming the bytes is immutable."""
    sha = hashlib.sha256(ACTION_BYTES).hexdigest()
    bundle, tag, name = published["action_url"].removeprefix("/media/").split("/")
    assert (bundle, tag, name) == (published["bundle_id"], sha[:16], "action.mp4")
    assert published["anchor_url"] == f"/media/{bundle}/{published['anchor_sha256'][:16]}/anchor.png"

    old = client.get(f"/media/{bundle}/action.mp4")  # the shape before MC1: still answers, never immutable
    assert old.status_code == 200 and old.content == ACTION_BYTES
    assert old.headers["cache-control"] == "no-cache" and old.headers["etag"] == f'"{sha}"'
    assert client.get(f"/media/{bundle}/action.mp4", headers={"If-None-Match": f'"{sha}"'}).status_code == 304
    assert client.head(f"/media/{bundle}/action.mp4").headers["cache-control"] == "no-cache"
    head = client.head(published["action_url"])
    assert head.status_code == 200 and head.headers["cache-control"] == "private, max-age=31536000, immutable"

    preview = client.get("/api/state").json()["preview"]
    image = client.get(preview["url"])
    assert image.status_code == 200 and hashlib.sha256(image.content).hexdigest() == preview["sha256"]
    assert image.headers["cache-control"] == "private, max-age=31536000, immutable"
    plain = client.get(f"/media/{preview['id']}/image.png")
    assert plain.status_code == 200 and plain.headers["cache-control"] == "no-cache"


def _urls(value) -> list[str]:
    if isinstance(value, dict):
        return [u for v in value.values() for u in _urls(v)]
    if isinstance(value, list):
        return [u for v in value for u in _urls(v)]
    return [value] if isinstance(value, str) and value.startswith(("/media/", "/cast/", "/lora-references/",
                                                                    "/training/")) else []  # fmt: skip


def test_every_immutable_response_is_named_by_its_url(client, rig, published) -> None:
    """Post-S13 MC1, the rule: a response marked immutable has a URL that names exactly its bytes (their content tag);
    every media URL the views hand out carries one."""
    rig.wait_published(client.post("/api/scene", json={"instruction": "set the table"}).json()["revision"])
    views = [client.get("/api/state").json(), client.get("/api/scenes").json()]
    views += [client.get(f"/api/scenes/{s['epoch']}").json() for s in views[1]["scenes"]]
    urls = sorted({u for view in views for u in _urls(view)})
    assert any(u.endswith("/action.mp4") for u in urls) and any(u.endswith("/anchor.png") for u in urls)
    assert any(u.endswith("/image.png") for u in urls) and any(u.endswith("/action.fmp4") for u in urls)
    for url in urls:
        assert re.fullmatch(r"/media/[A-Za-z0-9_-]+/[0-9a-f]{16}/[A-Za-z0-9][A-Za-z0-9._-]*", url), url
        got = client.get(url)
        if url.endswith("/action.fmp4"):
            assert got.status_code == 503  # this rig has no FFmpeg (the remux is the browser contract's)
            continue
        assert got.status_code == 200, url
        assert got.headers["cache-control"] == "private, max-age=31536000, immutable", url
        assert url.split("/")[3] == hashlib.sha256(got.content).hexdigest()[:16], url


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
        # Post-S13 MC1: a tag names one file's bytes: another file's, another tag, a malformed one is not served.
        "/media/{bundle}/{tag}/manifest.json",
        "/media/{bundle}/{tag}/anchor.png",
        "/media/{upload}/{tag}/image.png",
        "/media/{bundle}/0000000000000000/action.mp4",
        "/media/{bundle}/{TAG}/action.mp4",
        "/media/{bundle}/{tag}0/action.mp4",
        "/media/{bundle}/{short}/action.mp4",
        "/media/{bundle}/{tag}/..%2Fmanifest.json",
        "/media/e9999-r000001-action/{tag}/action.mp4",
        "/media/{bundle}/{tag}/action.mp4/extra",
    ],
)
def test_media_rejects_unknown_ids_files_and_traversal(client, published, path) -> None:
    upload = client.get("/api/state").json()["preview"]["id"]
    tag = published["action_url"].split("/")[3]
    url = path.format(bundle=published["bundle_id"], upload=upload, tag=tag, TAG=tag.upper(), short=tag[:15])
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
    assert client.get(f"/media/{bundle}/anchor.png").status_code == 404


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


def test_a_page_open_across_a_restart_gets_the_new_token_by_fetching_the_page_again(rig) -> None:
    """W43: the token refusal carries its code (the page then fetches ``/`` again, as it does on a new launch); no
    other refusal does, and the checks are unchanged."""
    with TestClient(rig.app(web_dist=rig.settings.repo_root / "no-dist"), base_url=BASE) as c:
        c.get("/")
        old = c.cookies.get(token_cookie_name(PORT))
    with TestClient(rig.app(web_dist=rig.settings.repo_root / "no-dist"), base_url=BASE) as c:
        c.cookies.set(token_cookie_name(PORT), old, domain="127.0.0.1")
        refused = c.patch("/api/preferences", json={"fps": 24})
        assert refused.status_code == 403 and refused.json()["code"] == "launch_token"
        assert refused.headers["cache-control"] == "no-store"
        cross = c.patch("/api/preferences", json={"fps": 24}, headers={"Origin": "http://evil.example"})
        assert cross.status_code == 403 and "code" not in cross.json()
        assert c.get("/", headers={"Sec-Fetch-Site": "cross-site"}).status_code == 403  # no token for another site
        page = c.get("/", headers={"Sec-Fetch-Site": "same-origin", "Sec-Fetch-Mode": "cors"})  # the page's fetch
        assert page.status_code == 200 and page.headers["cache-control"] == "no-store"
        assert "HttpOnly" in page.headers["set-cookie"] and "SameSite=Strict" in page.headers["set-cookie"]
        assert c.cookies.get(token_cookie_name(PORT)) != old
        assert c.patch("/api/preferences", json={"fps": 24}).status_code == 200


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
        assert done["media"]["anchor_url"].endswith("/anchor.png") and done["media"]["kind"] == "anchor"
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

STORED_PREFERENCES = {"width": 576, "height": 320, "fps": 24}  # a stored choice other than the default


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
        assert c.patch("/api/preferences", json=STORED_PREFERENCES).status_code == 200
        before = c.get("/api/state").json()
        context_before = c.get("/api/director/context").json()
    assert rig.runtime.closed and rig.runtime.faults == []
    store = SqliteSceneStore.open(rig.settings.state_db_file, MediaRoots.of(rig.media))
    try:
        # The stored render choice, and (W83) the scene a restart resumes, written by the scene start's own step.
        assert store.load_preferences() == {**STORED_PREFERENCES, "edited_scene": 1}
    finally:
        store.close()

    with _launch(rig) as c:  # a new launch: new token, new runtime, the same database and media
        assert c.get("/").status_code == 200
        state = c.get("/api/state").json()
        assert state["current"] == before["current"] and state["current"]["kind"] == "action"
        assert state["head_anchor"] == before["head_anchor"] and state["epoch"] == before["epoch"]
        assert state["epoch_status"] == "ready" and state["stream"] != before["stream"] and state["seq"] == 0
        assert state["rendering"] == {"active": None, "pending_revision": None, "director_busy": False}
        assert state["preferences"] == STORED_PREFERENCES
        assert [r["revision"] for r in state["revisions"]] == [r["revision"] for r in before["revisions"]]
        assert state["revisions"][-1]["media"] == before["revisions"][-1]["media"]
        assert state["segments"] == before["segments"]  # every segment of the scene is playable again
        action = c.get(state["current"]["action_url"])
        assert action.status_code == 200 and action.content == ACTION_BYTES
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
        assert c.get("/api/state").json()["preferences"] == {"width": 768, "height": 448, "fps": 24}  # the default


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


# --- data of earlier builds (post-S13 E) ----------------------------------------------------


def test_a_scene_of_an_earlier_build_resumes_whole_and_continues_from_its_action_tail(tmp_path) -> None:
    """A database and action+idle bundles exactly as a build with the idle loop left them."""
    from i_am_the_director_now.domain.coordinator import anchor_id_for
    from i_am_the_director_now.domain.types import (
        AnchorInfo,
        DirectionMode,
        EpochStart,
        EpochStatus,
        Phase,
        RenderProfile,
        RevisionKind,
        RevisionResult,
        SeedMode,
        SessionRecord,
        Step,
        UploadRef,
    )
    from i_am_the_director_now.media.prefix import choose_motion_prefix
    from i_am_the_director_now.steering.scene_context import SceneContext

    from .legacy_media import legacy_action_bundle

    rig = Rig(tmp_path)
    rig.persistent = True
    rig.media.motion_prefix = choose_motion_prefix  # the real decision over the old bundle's parts
    upload_path = rig.media.uploads_root / "upload_00112233445566aa.png"
    Image.new("RGB", (576, 320), (40, 50, 60)).save(upload_path)
    upload = UploadRef(str(upload_path), _sha(upload_path))
    old_profile = RenderProfile(576, 320, 24, 241)  # what the earlier build recorded for its scenes
    store = SqliteSceneStore.open(rig.settings.state_db_file, MediaRoots.of(rig.media))
    context = SceneContext(epoch=1, context_revision=1)
    store.save_step(Step((), (), (), epoch_start=EpochStart(1, SeedMode.SEEDED_OPENING, 1, SEED, upload, context, old_profile)))
    for revision, kind, words in ((1, RevisionKind.SEEDED_OPENING, SEED), (2, RevisionKind.CONTINUATION, "set the table")):
        job = f"e0001-r{revision:06d}-{'opening' if revision == 1 else 'action'}"
        png = io.BytesIO()
        Image.new("RGB", (576, 320), (revision * 20, 90, 120)).save(png, "PNG")
        directory = legacy_action_bundle(rig.media.published_root, job, anchor_bytes=png.getvalue(), frames=217,
                                         conditioning_sha256=upload.sha256)  # fmt: skip
        anchor = AnchorInfo(anchor_id_for(revision), hashlib.sha256(png.getvalue()).hexdigest(),
                            str(directory / "anchor.png"), revision, "render_last_frame")  # fmt: skip
        context = context.with_committed_beat(context_revision=revision + 1, revision=revision, requested=words,
                                              appearance=None, appearance_origin=None)  # fmt: skip
        result = RevisionResult(job, f"{job}/action.mp4", anchor.anchor_id, anchor.sha256)
        record = SessionRecord(revision=revision, epoch=1, kind=kind, instruction=words, resolved_prompt=words,
                               direction_mode=DirectionMode.DIRECT, director_failure=None, gpu_bundle_id=GPU,
                               cpu_director_id=None, director_prompt_sha256=None, context_revision=context.context_revision,
                               render_profile=old_profile, boundary_anchor_id=None, boundary_anchor_sha256=upload.sha256,
                               job_id=job, status=Phase.PUBLISHED, result=result, error=None, timings_ms={})  # fmt: skip
        store.save_step(Step((), (), (record,), commit=(anchor, job, context),
                             epoch_status=(1, EpochStatus.READY) if revision == 1 else None))  # fmt: skip
    store.close()

    with _launch(rig) as c:
        assert c.get("/").status_code == 200
        state = c.get("/api/state").json()
        assert state["epoch_status"] == "ready" and state["recovery"]["interrupted_revisions"] == []
        assert state["current"]["kind"] == "action+idle" and "idle_url" not in state["current"]
        assert state["scene_size"] == {"width": 576, "height": 320}  # the old scene keeps its size
        segments = state["segments"]
        assert [s["bundle_id"] for s in segments] == ["e0001-r000001-opening", "e0001-r000002-action"]
        assert segments[1]["frames"] == 217 and segments[1]["duration_s"] == 217 / 24  # plays its own length
        assert c.get(segments[0]["action_url"]).content == b"old action frames"

        nxt = c.post("/api/scene", json={"instruction": "she sits down", "direct": True}).json()
        record = rig.wait_published(nxt["revision"])
        request = rig.renderer.requests[-1]
        assert request.prefix is not None and request.prefix.path.endswith(r"e0001-r000002-action\action.mp4")
        assert (request.prefix.start_frame, request.prefix.frames) == (217 - 25, 24)  # the old action's tail
        assert (request.frames, request.output_frames, request.width, request.height) == (313, 288, 576, 320)
        assert record.conditioning["mode"] == "motion_prefix" and record.conditioning["source"] == "action_tail"
        after = c.get("/api/state").json()
        assert len(after["segments"]) == 3 and after["segments"][-1]["frames"] == 288
        assert after["current"]["kind"] == "action"
    assert rig.runtime.faults == []


# --- the direction queue (post-S13 W2) ---------------------------------------------------------------------------


def test_the_queue_is_served_in_order_removed_cleared_and_full(client, rig) -> None:
    rig.wait_published(_seed(client).json()["revision"])
    rig.renderer.gates["continuation"] = gate = threading.Event()
    first = client.post("/api/scene", json={"instruction": "rendering now", "direct": True}).json()
    rig.runtime.wait_until(lambda s: s.active is not None and s.active.revision == first["revision"], TIMEOUT)
    accepted = [client.post("/api/scene", json={"instruction": f"later {n}", "direct": True}).json() for n in range(8)]
    assert [a["queue_place"] for a in accepted] == list(range(1, 9))
    queue = client.get("/api/state").json()["queue"]
    assert (queue["max"], queue["count"], queue["full"], queue["held"]) == (8, 8, True, None)
    assert [(w["revision"], w["place"], w["instruction"], w["direct"]) for w in queue["waiting"]] == [
        (a["revision"], n + 1, f"later {n}", True) for n, a in enumerate(accepted)]  # fmt: skip
    full = client.post("/api/scene", json={"instruction": "one too many"})
    assert full.status_code == 409 and full.json()["detail"].startswith("The queue is full (8 waiting)")

    removed = client.post("/api/scene/queue/remove", json={"revision": accepted[2]["revision"]})
    assert removed.status_code == 200 and removed.json()["removed"] == [accepted[2]["revision"]]
    assert removed.json()["queue"]["count"] == 7
    history = client.get("/api/state").json()["revisions"]
    entry = next(r for r in history if r["revision"] == accepted[2]["revision"])
    assert (entry["status"], entry["queue"]) == ("removed", {"removed": "you"})
    again = client.post("/api/scene/queue/remove", json={"revision": accepted[2]["revision"]})
    assert again.status_code == 409 and "not waiting" in again.json()["detail"]
    rendering = client.post("/api/scene/queue/remove", json={"revision": first["revision"]})
    assert rendering.status_code == 409 and "never interrupted" in rendering.json()["detail"]

    assert client.post("/api/scene/queue/clear", json={"reason": "later"}).status_code == 422
    for playback in ("play_from", "switch_scene"):  # post-S13 W3: playback never clears the queue
        assert client.post("/api/scene/queue/clear", json={"reason": playback}).status_code == 422
    cleared = client.post("/api/scene/queue/clear", json={"reason": "stop"}).json()
    assert cleared["cleared"] == 7 and cleared["queue"]["waiting"] == []
    assert cleared["queue"]["cleared"]["count"] == 7 and cleared["queue"]["cleared"]["reason"] == "stop"
    gate.set()
    rig.wait_published(first["revision"])  # the segment being made still finished
    state = client.get("/api/state").json()
    assert state["queue"]["waiting"] == [] and state["queue"]["cleared"]["revisions"] == [
        a["revision"] for n, a in enumerate(accepted) if n != 2]  # fmt: skip
    statuses = {r["revision"]: (r["status"], r["queue"]) for r in state["revisions"]}
    assert statuses[accepted[0]["revision"]] == ("superseded", {"cleared": "stop"})
    assert any(e.kind == "queue.changed" for e in rig.runtime.events_after(0))
