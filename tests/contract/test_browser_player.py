"""Browser contract (S08): the built page (``web/dist``) in headless Microsoft Edge against the real
app, the real :class:`SceneRuntime` and coordinator, and real playable media; only the director and
the GPU renderer are fakes.

Rendering is replaced by copies of short synthetic H.264/AAC clips made with the recorded FFmpeg
(a 2 s "action", a 1 s "idle"); bundles are staged and published through the real manifests, so
the page plays real files over the real ``/media`` ranges. Gates (``threading.Event``) hold the
A0 idle and the renders, so each visible state is observed deterministically.

Playwright drives the system-installed Edge (``channel="msedge"``), headless, with a profile and
temp directory under the test's tmp_path; no browser binary is downloaded. Skips without Windows,
Edge, the Playwright dev dependency, a built ``web/dist`` (``scripts\\bootstrap.ps1``) or FFmpeg.
"""

import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
import uvicorn

from i_am_the_director_now.domain.runtime import NormalizedUpload, Published, SceneRuntime, StagedAnchor, StagedIdle
from i_am_the_director_now.inference.protocol import MEDIA_FORMAT_MP4, Complete
from i_am_the_director_now.media import anchors
from i_am_the_director_now.media.bundle import publish_bundle, stage_file_record, write_part_manifest
from i_am_the_director_now.media.ffmpeg import FFmpegError, FFmpegTools, ffmpeg_args, run_tool
from i_am_the_director_now.server.api import create_app
from i_am_the_director_now.settings import Settings, load_settings
from i_am_the_director_now.steering.director import DirectorResult, DirectorSource, DirectorStatus, DirectorTimings

REPO = Path(__file__).resolve().parents[2]
DIST = REPO / "web" / "dist"
IMAGE = REPO / "tests" / "fixtures" / "images" / "person_beside_table.jpg"
GPU = "ltx25-distilled@0123456789ab"
DIRECTOR = "gemma4-e2b-qat@abcdef012345"
PROMPT_SHA = hashlib.sha256(b"prompt").hexdigest()
TIMEOUT = 30.0
UI_MS = 20_000  # a hang bound for page-side waits, not an expected duration
ACTION_FRAMES, IDLE_FRAMES, FPS = 48, 24, 24  # 2 s action, 1 s idle

try:
    from playwright.sync_api import Error as PlaywrightError
    from playwright.sync_api import expect, sync_playwright
except ImportError:  # the dev group is not installed
    sync_playwright = None

try:
    TOOLS = FFmpegTools.from_settings(load_settings())
    FFMPEG_SKIP = None
except FFmpegError as exc:
    TOOLS, FFMPEG_SKIP = None, str(exc)

pytestmark = [
    pytest.mark.skipif(sys.platform != "win32", reason="system Microsoft Edge on Windows"),
    pytest.mark.skipif(sync_playwright is None, reason="playwright (dev group) is not installed"),
    pytest.mark.skipif(not (DIST / "index.html").is_file(), reason="web/dist is not built; run scripts\\bootstrap.ps1"),
    pytest.mark.skipif(FFMPEG_SKIP is not None, reason=FFMPEG_SKIP or ""),
]


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# --- media ---------------------------------------------------------------------------------


def _clip(path: Path, video: str, frames: int, tone_hz: int, volume: float) -> Path:
    args = [
        "-y", "-f", "lavfi", "-i", f"{video}=s=576x320:r={FPS}",
        "-f", "lavfi", "-t", f"{frames / FPS:.6f}", "-i", f"sine=frequency={tone_hz}:sample_rate=48000",
        "-frames:v", str(frames), "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
        "-af", f"volume={volume}", "-c:a", "aac", "-ac", "2", "-movflags", "+faststart", str(path),
    ]  # fmt: skip
    run_tool(ffmpeg_args(TOOLS, *args), cwd=path.parent)
    return path


@pytest.fixture(scope="module")
def clips(tmp_path_factory) -> dict[str, Path]:
    root = tmp_path_factory.mktemp("clips")
    return {
        "action": _clip(root / "action.mp4", "testsrc2", ACTION_FRAMES, 440, 0.2),
        "idle": _clip(root / "idle.mp4", "smptebars", IDLE_FRAMES, 220, 0.02),
    }


# --- fakes ---------------------------------------------------------------------------------


class FakeDirector:
    bundle_id = DIRECTOR

    def current_prompt_sha(self) -> str:
        return PROMPT_SHA

    def status(self) -> DirectorStatus:
        return DirectorStatus(DIRECTOR, DIRECTOR, True, "image-grounded reply ok", PROMPT_SHA, True, None, True,
                              4242, 8, 8192, 0)  # fmt: skip

    def _result(self, mode, text, image, anchor, epoch, ctx_rev, sha) -> DirectorResult:
        source = DirectorSource("anchor" if anchor else "upload", str(image), _sha(image), anchor and anchor.anchor_id,
                                anchor and anchor.revision, epoch, ctx_rev, sha, self.bundle_id)  # fmt: skip
        return DirectorResult(mode, text, f"Test prompt for: {text}.", True, None, None, source, DirectorTimings(12.0), None)

    def resolve_opening(self, image, seed_prompt, prompt_sha):
        return self._result("seeded_opening", seed_prompt, image, None, 0, None, prompt_sha)

    def resolve_direction(self, anchor, instruction, context, prompt_sha):
        return self._result("continuation", instruction, anchor.path, anchor, context.epoch, context.context_revision,
                            prompt_sha)  # fmt: skip


class ClipRenderer:
    """Every action render "produces" the synthetic action clip; ``gates[mode]`` holds a render."""

    def __init__(self, action: Path) -> None:
        self.action = action
        self.requests: list = []
        self.gates: dict[str, threading.Event] = {}

    def render(self, request, *, timeout_s: float) -> Complete:
        self.requests.append(request)
        gate = self.gates.get(request.mode)
        if gate is not None:
            assert gate.wait(TIMEOUT)
        out = Path(request.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        media = out / f"{request.job_id}.mp4"
        shutil.copyfile(self.action, media)
        return Complete(
            request.job_id, request.revision, request.mode, request.model_bundle_id, os.path.realpath(media),
            MEDIA_FORMAT_MP4, request.width, request.height, request.width // 2, request.height // 2, request.fps,
            request.frames, True, 48000, request.frames / request.fps,
            {"conditioning_ms": 1.0, "diffusion_ms": 2.0, "decode_ms": 1.0, "encode_ms": 1.0, "total_ms": 5.0},
            1, 1, 1, 1, 1, 0, 4242, 1, 1, len(self.requests),
        )  # fmt: skip


class ClipMedia:
    """Real normalize_upload and real staged/published manifests; idles copy the idle clip."""

    def __init__(self, root: Path, idle: Path) -> None:
        self.uploads_root, self.staging_root = root / "uploads", root / "staging"
        self.published_root = root / "published"
        for d in (self.uploads_root, self.staging_root, self.published_root):
            d.mkdir(parents=True)
        self.idle = idle
        self.idle_gate: threading.Event | None = None

    def normalize_upload(self, source, dest):
        image = anchors.normalize_upload(Path(source), Path(dest))
        return NormalizedUpload(image.path, image.sha256)

    def package(self, request, result, direction):
        staging = self.staging_root / request.job_id
        action = staging / "action.mp4"
        Path(result.media_path).rename(action)
        anchor = staging / "anchor.png"
        anchor.write_bytes(f"last frame of {request.job_id}".encode())
        files = (stage_file_record(action, "action_video"), stage_file_record(anchor, "next_anchor"))
        ref = {"file": "anchor.png", "sha256": _sha(anchor)}
        write_part_manifest(staging, "action", files=files, anchor=ref, body={"job_id": request.job_id})
        return StagedAnchor(anchor, ref["sha256"])

    def _idle(self, staging: Path, anchor_sha: str, extra: list) -> StagedIdle:
        if self.idle_gate is not None:
            assert self.idle_gate.wait(TIMEOUT)
        idle = staging / "idle.mp4"
        shutil.copyfile(self.idle, idle)
        files = [stage_file_record(idle, "idle_video"), *extra]
        ref = {"file": "anchor.png", "sha256": anchor_sha}
        write_part_manifest(staging, "idle", files=files, anchor=ref, body={"job_id": staging.name})
        return StagedIdle(anchor_sha, "ltx")

    def build_initial_idle(self, anchor, staging_dir, renderer):
        staging_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(anchor, staging_dir / "anchor.png")
        record = stage_file_record(staging_dir / "anchor.png", "canonical_anchor")
        return self._idle(staging_dir, record.sha256, [record])

    def build_idle(self, staging_dir, anchor, renderer):
        return self._idle(staging_dir, _sha(anchor), [])

    def publish(self, staging_dir, bundle_id):
        done = publish_bundle(staging_dir, self.published_root, bundle_id)
        ref = done.manifest["anchor"]
        return Published(done.path, done.manifest["kind"], done.path / ref["file"], ref["sha256"])

    def discard(self, staging_dir):
        shutil.rmtree(staging_dir, ignore_errors=True)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class App:
    """The real app (fake services) under a real uvicorn on a free loopback port, serving web/dist."""

    def __init__(self, root: Path, clips: dict[str, Path]) -> None:
        self.renderer = ClipRenderer(clips["action"])
        self.media = ClipMedia(root / "media", clips["idle"])
        self.runtime: SceneRuntime | None = None
        port = _free_port()
        self.app = create_app(Settings(repo_root=root, port=port), runtime_factory=self._factory, web_dist=DIST,
                              heartbeat_s=1.0)  # fmt: skip
        self.server = uvicorn.Server(uvicorn.Config(self.app, host="127.0.0.1", port=port, log_level="warning",
                                                    timeout_graceful_shutdown=1))  # fmt: skip
        self.thread = threading.Thread(target=self.server.run, daemon=True)
        self.base = f"http://127.0.0.1:{port}"

    def _factory(self, settings: Settings) -> SceneRuntime:
        self.runtime = SceneRuntime(director=FakeDirector(), renderer=self.renderer, media=self.media,
                                    gpu_bundle_id=GPU)  # fmt: skip
        return self.runtime

    def __enter__(self) -> "App":
        self.thread.start()
        deadline = time.monotonic() + TIMEOUT
        while not self.server.started:  # uvicorn exposes no completion signal but this flag
            assert time.monotonic() < deadline and self.thread.is_alive(), "uvicorn did not start"
            time.sleep(0.01)
        return self

    def __exit__(self, *exc) -> None:
        self.server.should_exit = True
        self.thread.join(TIMEOUT)
        assert not self.thread.is_alive()
        assert self.runtime is not None and self.runtime.faults == []

    def record(self, predicate):
        assert self.runtime is not None
        snap = self.runtime.wait_until(lambda s: any(predicate(r) for r in s.records), TIMEOUT)
        return next(r for r in snap.records if predicate(r))

    def published(self, revision: int) -> str:
        assert self.runtime is not None
        record = self.runtime.wait_for_revision(revision, TIMEOUT)
        assert record.status == "published", record
        return record.result.bundle_id


# --- browser ---------------------------------------------------------------------------------


def _edge_processes(marker: str) -> list[int]:
    """PIDs of msedge.exe processes whose command line contains ``marker`` (our profile dir)."""
    script = ("Get-CimInstance Win32_Process -Filter \"Name='msedge.exe'\" | "
              "Select-Object ProcessId, CommandLine | ConvertTo-Json -Compress")  # fmt: skip
    out = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script], capture_output=True,
                         text=True, creationflags=0x08000000, check=True).stdout.strip()  # fmt: skip
    rows = json.loads(out) if out else []
    rows = [rows] if isinstance(rows, dict) else rows
    return [r["ProcessId"] for r in rows if marker.lower() in (r.get("CommandLine") or "").lower()]


@pytest.fixture(scope="module")
def edge(tmp_path_factory):
    """One headless Edge (persistent profile in tmp) for the module; Playwright's temp files too."""
    root = tmp_path_factory.mktemp("edge")
    profile, temp = root / "profile", root / "temp"
    temp.mkdir()
    saved = {k: os.environ.get(k) for k in ("TEMP", "TMP")}
    os.environ["TEMP"] = os.environ["TMP"] = str(temp)  # the driver and Edge inherit it
    playwright = sync_playwright().start()
    try:
        try:
            context = playwright.chromium.launch_persistent_context(
                str(profile), channel="msedge", headless=True, viewport={"width": 1280, "height": 800},
                args=["--autoplay-policy=no-user-gesture-required"],
            )  # fmt: skip
        except PlaywrightError as exc:
            pytest.skip(f"system Microsoft Edge could not be launched: {str(exc).splitlines()[0]}")
        yield context
        context.close()
    finally:
        playwright.stop()
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    assert _edge_processes(str(profile)) == [], "an Edge process of this test outlived it"


def _player(page):
    return page.get_by_test_id("player")


def _wait_showing(page, showing: str, bundle: str | None = None) -> None:
    page.wait_for_function(
        """([showing, bundle]) => {
            const el = document.querySelector('[data-testid=player]');
            return el && el.dataset.showing === showing && (!bundle || el.dataset.bundle === bundle);
        }""",
        arg=[showing, bundle],
        timeout=UI_MS,
    )


def _video(page) -> dict:
    return page.evaluate(
        """() => { const v = document.querySelector('video');
            return {t: v.currentTime, paused: v.paused, loop: v.loop, src: v.getAttribute('src'),
                    width: v.videoWidth, height: v.videoHeight, error: v.error && v.error.code}; }"""
    )


def _loops(page, window_ms: int = 2600) -> dict:
    """Sample the playing element for ``window_ms``: it must advance and wrap to its start."""
    return page.evaluate(
        """async (windowMs) => {
            const v = document.querySelector('video');
            let last = v.currentTime, max = last, wraps = 0, paused = 0;
            const end = performance.now() + windowMs;
            while (performance.now() < end) {
                await new Promise((r) => setTimeout(r, 40));
                if (v.paused) paused += 1;
                if (v.currentTime + 0.2 < last) wraps += 1;
                last = v.currentTime; max = Math.max(max, last);
            }
            return {wraps, max, paused, src: v.getAttribute('src')};
        }""",
        window_ms,
    )


def _shown(page) -> list[tuple[str, str | None, str | None, float | None, float | None]]:
    """The player's show/ended log as (kind, showing, url, position, duration)."""
    log = page.evaluate("window.__iatdnPlayback || []")
    return [(e["kind"], e.get("showing"), e["url"], e.get("position"), e.get("duration"))
            for e in log if e["kind"] in ("show", "ended")]  # fmt: skip


def _shot(page, name: str) -> None:
    """Optional evidence: ``IATDN_SHOTS_DIR=<folder>`` saves page screenshots there."""
    folder = os.environ.get("IATDN_SHOTS_DIR")
    if folder:
        page.screenshot(path=str(Path(folder) / f"{name}.png"))


def _url(bundle: str, role: str) -> str:
    return f"/media/{bundle}/{role}.mp4"


def _upload(page, prompt: str | None = None) -> None:
    page.get_by_test_id("seed-file").set_input_files(str(IMAGE))
    if prompt is not None:
        page.get_by_test_id("seed-prompt").fill(prompt)
    page.get_by_test_id("seed-start").click()


def _direct(page, text: str) -> None:
    box = page.get_by_test_id("direction")
    box.fill(text)
    box.press("Enter")


# --- flows -----------------------------------------------------------------------------------


def test_image_only_still_then_a0_loop_then_directions_play_whole_actions(edge, clips, tmp_path) -> None:
    with App(tmp_path, clips) as app:
        app.media.idle_gate = idle_gate = threading.Event()
        app.renderer.gates["continuation"] = render_gate = threading.Event()
        page = edge.new_page()
        page.goto(app.base + "/")
        status, player = page.get_by_test_id("status"), _player(page)
        expect(status).to_contain_text("Add a starting image")
        expect(player).to_have_attribute("data-showing", "empty")
        expect(page.get_by_test_id("resolution")).to_have_text("576×320 · 24 FPS")

        # Image only: the normalized upload is shown at once as a labelled still, never as video.
        _upload(page)
        expect(player).to_have_attribute("data-showing", "preview")
        still = player.get_by_role("img", name="Starting image")
        expect(still).to_be_visible()
        expect(player).to_contain_text("Starting image")
        expect(status).to_contain_text("Initializing")
        expect(page.locator("video")).to_be_hidden()
        seed = app.record(lambda r: r.kind == "literal_anchor")
        preview_url = still.get_attribute("src")
        assert preview_url.startswith("/media/upload_") and preview_url.endswith("/image.png")

        # A direction before A0 is ready is accepted and shown as queued; nothing renders yet.
        _direct(page, "set the table")
        expect(page.get_by_test_id("direction-note")).to_contain_text("Queued")
        expect(status).to_contain_text("1 direction queued")
        page.locator("[data-testid=history] summary").click()
        first = page.locator(".history-item", has_text="set the table")
        expect(first.locator(".pill")).to_have_text("queued")
        assert all(r.mode != "continuation" for r in app.renderer.requests)
        rev2 = app.record(lambda r: r.instruction == "set the table").revision
        expect(player).to_have_attribute("data-showing", "preview")  # still initializing
        _shot(page, "fake-1-starting-image")

        # The A0 idle is published: the still gives way to the moving, looping idle.
        idle_gate.set()
        a0 = app.published(seed.revision)
        _wait_showing(page, "idle", a0)
        expect(player).to_have_attribute("data-loop", "true")
        sample = _loops(page)
        assert sample["src"] == _url(a0, "idle") and sample["wraps"] >= 1 and sample["paused"] == 0, sample
        video = _video(page)
        assert (video["width"], video["height"], video["error"]) == (576, 320, None)
        app.runtime.wait_until(lambda s: s.active is not None and s.active.revision == rev2, TIMEOUT)
        expect(status).to_contain_text("Rendering next scene")
        expect(player).to_contain_text("Idling while the next scene renders")
        _shot(page, "fake-2-a0-idle-rendering")

        # A second direction while the first renders; both publish while the idle still loops,
        # and the second publishes while the first action is still queued or playing.
        _direct(page, "now pour the tea")
        rev3 = app.record(lambda r: r.instruction == "now pour the tea").revision
        render_gate.set()
        b2, b3 = app.published(rev2), app.published(rev3)
        _wait_showing(page, "idle", b3)

        shown = _shown(page)
        steps = [(kind, showing, url) for kind, showing, url, _, _ in shown]
        assert steps == [
            ("show", "empty", None),
            ("show", "preview", preview_url),
            ("show", "idle", _url(a0, "idle")),
            ("ended", None, _url(a0, "idle")),  # left at the A0 loop seam, not mid-loop
            ("show", "action", _url(b2, "action")),
            ("ended", None, _url(b2, "action")),
            ("show", "idle", _url(b2, "idle")),
            ("ended", None, _url(b2, "idle")),
            ("show", "action", _url(b3, "action")),
            ("ended", None, _url(b3, "action")),
            ("show", "idle", _url(b3, "idle")),
        ], steps
        for kind, _, url, position, duration in shown:
            if kind == "ended":  # every segment ran to its last frame
                assert duration and position >= duration - 0.05, (url, position, duration)
        expect(status).to_contain_text("Ready")
        expect(player).to_have_attribute("data-loop", "true")

        # History: verbatim directions with their resolved prompts.
        expect(page.locator(".history-item")).to_have_count(3)
        expect(first.locator(".pill")).to_have_text("published")
        expect(first).to_contain_text("Rendered as: Test prompt for: set the table.")
        _shot(page, "fake-3-ready-history")
        # Playback leases name exactly what the page holds.
        deadline = time.monotonic() + TIMEOUT
        while _url(b3, "idle")[7:] not in app.app.state.leases.leased():
            assert time.monotonic() < deadline, app.app.state.leases.leased()
            time.sleep(0.05)

        # A reload adopts the current scene in its steady state: the head idle loop.
        page.reload()
        _wait_showing(page, "idle", b3)
        expect(_player(page)).to_have_attribute("data-loop", "true")
        page.close()


def test_image_with_seed_prompt_plays_the_opening_then_the_a0_loop(edge, clips, tmp_path) -> None:
    seed_prompt = "he smiles and slowly turns his head toward the window"
    with App(tmp_path, clips) as app:
        app.renderer.gates["seeded_opening"] = opening_gate = threading.Event()
        page = edge.new_page()
        page.goto(app.base + "/")
        player, status = _player(page), page.get_by_test_id("status")
        _upload(page, seed_prompt)

        # The upload IS the opening's first frame: shown as the starting image while it renders.
        expect(player).to_have_attribute("data-showing", "preview")
        expect(player).to_contain_text("the opening action renders from this exact frame")
        expect(status).to_contain_text("Initializing")
        state = page.evaluate("fetch('/api/state').then((r) => r.json())")
        assert state["mode"] == "seeded_opening" and state["current"] is None
        preview_url = state["preview"]["url"]
        expect(player.get_by_role("img", name="Starting image")).to_have_attribute("src", preview_url)
        app.runtime.wait_until(lambda s: s.active is not None, TIMEOUT)
        expect(player).to_have_attribute("data-showing", "preview")

        opening_gate.set()
        rev = app.record(lambda r: r.kind == "seeded_opening").revision
        bundle = app.published(rev)
        _wait_showing(page, "idle", bundle)
        steps = [(kind, showing, url) for kind, showing, url, _, _ in _shown(page)]
        assert steps == [
            ("show", "empty", None),
            ("show", "preview", preview_url),
            ("show", "action", _url(bundle, "action")),
            ("ended", None, _url(bundle, "action")),
            ("show", "idle", _url(bundle, "idle")),
        ], steps
        sample = _loops(page)
        assert sample["src"] == _url(bundle, "idle") and sample["wraps"] >= 1 and sample["paused"] == 0, sample
        expect(status).to_contain_text("Ready")
        page.locator("[data-testid=history] summary").click()
        item = page.locator(".history-item").first
        expect(item).to_contain_text("Starting image + opening")
        expect(item).to_contain_text(f"“{seed_prompt}”")
        expect(item.locator(".pill")).to_have_text("published")
        page.close()
