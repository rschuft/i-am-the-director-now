"""Browser contract (S08, S09): the built page (``web/dist``) in headless Microsoft Edge against the
real app, the real :class:`SceneRuntime` and coordinator, and real playable media; only the director
and the GPU renderer are fakes.

S09 checks the two-element player frame by frame (``requestVideoFrameCallback`` log, a canvas
sampler of the visible element) under a DELAYED producer: publications held by gates and released
at chosen moments of the idle loop or the action, and media served slowly by a test-only ASGI
throttle in front of the app.

Rendering is replaced by copies of short synthetic H.264/AAC clips made with the recorded FFmpeg
(a 2 s "action", a 1 s "idle"); bundles are staged and published through the real manifests, so
the page plays real files over the real ``/media`` ranges. Gates (``threading.Event``) hold the
A0 idle and the renders, so each visible state is observed deterministically.

Playwright drives the system-installed Edge (``channel="msedge"``), headless, with a profile and
temp directory under the test's tmp_path; no browser binary is downloaded. Skips without Windows,
Edge, the Playwright dev dependency, a built ``web/dist`` (``scripts\\bootstrap.ps1``) or FFmpeg.
"""

import asyncio
import hashlib
import json
import os
import re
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
from i_am_the_director_now.media.prefix import first_frame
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

    def render(self, request, *, timeout_s: float, on_progress=None) -> Complete:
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
        # revision -> (reached, release): holds that revision's publication (a delayed producer)
        self.publish_gates: dict[int, tuple[threading.Event, threading.Event]] = {}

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

    def motion_prefix(self, anchor, anchor_sha256):
        return first_frame("anchor", "fake media: no idle part")

    def publish(self, staging_dir, bundle_id):
        match = re.search(r"-r(\d+)-", bundle_id)
        gate = self.publish_gates.get(int(match.group(1))) if match else None
        if gate is not None:
            gate[0].set()
            assert gate[1].wait(TIMEOUT)
        done = publish_bundle(staging_dir, self.published_root, bundle_id)
        ref = done.manifest["anchor"]
        return Published(done.path, done.manifest["kind"], done.path / ref["file"], ref["sha256"])

    def discard(self, staging_dir):
        shutil.rmtree(staging_dir, ignore_errors=True)


class Throttle:
    """Test-only ASGI wrapper: delays the first byte of chosen ``/media`` responses and paces their
    body (``rules[path] = (first_byte_delay_s, bytes_per_s or None)``), like a slow producer disk."""

    def __init__(self, app) -> None:
        self.app = app
        self.rules: dict[str, tuple[float, float | None]] = {}
        self.requests: list[tuple[float, str, str | None]] = []  # (monotonic, path, range)

    async def __call__(self, scope, receive, send) -> None:
        rule = self.rules.get(scope.get("path", "")) if scope["type"] == "http" else None
        if scope["type"] == "http" and scope["path"].startswith("/media/"):
            headers = dict(scope.get("headers") or [])
            self.requests.append((time.monotonic(), scope["path"], (headers.get(b"range") or b"").decode() or None))
        if rule is None:
            await self.app(scope, receive, send)
            return
        delay_s, rate = rule

        async def paced(message) -> None:
            if message["type"] == "http.response.start":
                await asyncio.sleep(delay_s)
            elif message["type"] == "http.response.body" and rate:
                await asyncio.sleep(len(message.get("body", b"")) / rate)
            await send(message)

        await self.app(scope, receive, paced)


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
        self.throttle = Throttle(self.app)
        self.server = uvicorn.Server(uvicorn.Config(self.throttle, host="127.0.0.1", port=port, log_level="warning",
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
        """() => { const v = document.querySelector('video[data-active=true]');
            return {t: v.currentTime, paused: v.paused, loop: v.loop, src: v.getAttribute('src'),
                    width: v.videoWidth, height: v.videoHeight, error: v.error && v.error.code}; }"""
    )


def _loops(page, window_ms: int = 2600) -> dict:
    """Sample the playing element for ``window_ms``: it must advance and wrap to its start."""
    return page.evaluate(
        """async (windowMs) => {
            const v = document.querySelector('video[data-active=true]');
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
        page.add_init_script(BLANK_SAMPLER)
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
        for video in page.locator("video").all():
            expect(video).to_be_hidden()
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
                assert duration and position >= duration - 1.5 / FPS, (url, position, duration)
        _check_playback(page, "s08-image-only", expect_actions=2)  # two elements: no stall, seams on time, never blank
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
        page.add_init_script(BLANK_SAMPLER)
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
        # The opening action ran whole, then its A0 idle took over at its end and repeats.
        summary = _check_playback(page, "s08-seeded-opening", expect_actions=1)
        assert [s["to"] for s in summary["switches"]] == [_url(bundle, "action"), _url(bundle, "idle")]
        assert next(r for r in summary["runs"] if r["url"] == _url(bundle, "idle"))["wraps"] >= 1
        expect(status).to_contain_text("Ready")
        page.locator("[data-testid=history] summary").click()
        item = page.locator(".history-item").first
        expect(item).to_contain_text("Starting image + opening")
        expect(item).to_contain_text(f"“{seed_prompt}”")
        expect(item.locator(".pill")).to_have_text("published")
        page.close()


# --- S09: two-element playback under a delayed producer ---------------------------------------
#
# The page logs every presented frame of both elements (requestVideoFrameCallback,
# ``window.__iatdnFrames``) and its playback events (``window.__iatdnPlayback``); a sampler
# installed before the page loads draws the active element into a small canvas on every
# animation frame and counts frames where it shows nothing (no decoded frame, or black).

FRAME_MS = 1000 / FPS
STALL_MS = 2 * FRAME_MS + 1000 / 120  # > 2 frame intervals, plus half a 60 Hz vsync of rounding
SEAM_MS = FRAME_MS + 1000 / 60  # last frame -> next element's first frame: one frame interval (+ vsync)
# An element's media clock starts within its first frames after play(): headless Edge 157 was
# observed (S12, 1 of 10 runs) to hold frame 1 for 100 ms on the page's first action. Gaps that
# start before frame 4 are play() start latency, bounded like a switch's start (4 frame intervals);
# every later gap must stay under STALL_MS.
STARTUP_FRAMES = 4
START_MS = 4 * FRAME_MS
SEAM_ACTION_FRAMES, SEAM_IDLE_FRAMES = 60, 48  # 2.5 s action; a 2 s idle like the real ones

BLANK_SAMPLER = """
(() => {
  const S = (window.__iatdnBlank = { samples: 0, blank: 0, events: [], twoActive: 0, seeking: 0 });
  const presented = new Set();  // "slot url" pairs that have presented a frame
  let seen = 0;
  const hasPresented = (v) => {
    const frames = window.__iatdnFrames || [];
    if (seen > frames.length) seen = 0;  // the ring buffer was trimmed
    for (; seen < frames.length; seen++) presented.add(frames[seen].slot + ' ' + frames[seen].url);
    return presented.has(v.dataset.slot + ' ' + v.getAttribute('src'));
  };
  const canvas = document.createElement('canvas');
  canvas.width = 16; canvas.height = 9;
  const g = canvas.getContext('2d', { willReadFrequently: true });
  const tick = (t) => {
    const player = document.querySelector('[data-testid=player]');
    const shown = document.querySelectorAll('video[data-active=true]');
    if (shown.length > 1) S.twoActive += 1;
    const v = shown[0];
    if (player && player.dataset.role && v) {  // a segment is on screen
      // Below HAVE_CURRENT_DATA an element that already presented a frame of this source keeps
      // showing it (a loop's seek back to 0); one that never did shows nothing.
      let blank = v.readyState < 2 && !hasPresented(v);
      if (v.readyState < 2 && !blank) S.seeking += 1;
      if (v.readyState >= 2) {
        g.drawImage(v, 0, 0, 16, 9);
        const d = g.getImageData(0, 0, 16, 9).data;
        let sum = 0;
        for (let i = 0; i < d.length; i += 4) sum += d[i] + d[i + 1] + d[i + 2];
        blank = sum / (16 * 9 * 3) < 8;
      }
      S.samples += 1;
      if (blank) S.events.push({ t, src: v.getAttribute('src'), readyState: v.readyState });
      if (blank) S.blank += 1;
    }
    requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
})();
"""


@pytest.fixture(scope="module")
def seam_clips(tmp_path_factory) -> dict[str, Path]:
    root = tmp_path_factory.mktemp("seam_clips")
    return {
        "action": _clip(root / "action.mp4", "testsrc2", SEAM_ACTION_FRAMES, 440, 0.2),
        "idle": _clip(root / "idle.mp4", "testsrc", SEAM_IDLE_FRAMES, 220, 0.02),
    }


def _bundle_id(epoch: int, revision: int) -> str:
    return f"e{epoch:04d}-r{revision:06d}-action"


def _logs(page) -> tuple[list[dict], list[dict], dict]:
    return page.evaluate("[window.__iatdnFrames || [], window.__iatdnPlayback || [], window.__iatdnBlank]")


def _wait_phase(page, url: str, low: float, high: float) -> float:
    """Wait (on animation frames) until the active element plays ``url`` within [low, high] s."""
    handle = page.wait_for_function(
        """([url, low, high]) => {
            const v = document.querySelector('video[data-active=true]');
            if (!v || v.getAttribute('src') !== url || v.paused) return false;
            return v.currentTime >= low && v.currentTime <= high ? v.currentTime : false;
        }""",
        arg=[url, low, high],
        polling="raf",
        timeout=UI_MS,
    )
    return handle.json_value()


def _runs(frames: list[dict]) -> list[dict]:
    """Consecutive frames presented by the ACTIVE element, grouped by what it played."""
    runs: list[dict] = []
    for f in frames:
        if not f["active"] or f["role"] == "standby":
            continue
        if runs and runs[-1]["url"] == f["url"] and runs[-1]["slot"] == f["slot"]:
            runs[-1]["frames"].append(f)
        else:
            runs.append({"url": f["url"], "role": f["role"], "slot": f["slot"], "frames": [f]})
    for run in runs:
        fs = run["frames"]
        startup = (STARTUP_FRAMES - 0.5) / FPS  # mediaTime of an earlier frame inside frames 0-3
        gaps = [b["t"] - a["t"] for a, b in zip(fs, fs[1:]) if a["mediaTime"] >= startup]
        start_gaps = [b["t"] - a["t"] for a, b in zip(fs, fs[1:]) if a["mediaTime"] < startup]
        run.update(
            first=fs[0]["mediaTime"], last=fs[-1]["mediaTime"], count=len(fs), max_gap=max(gaps, default=0.0),
            stalls=sum(g > STALL_MS for g in gaps), max_start_gap=max(start_gaps, default=0.0),
            wraps=sum(b["mediaTime"] + 0.5 < a["mediaTime"] for a, b in zip(fs, fs[1:])),
            wrap_gaps=[round(b["t"] - a["t"], 1) for a, b in zip(fs, fs[1:]) if b["mediaTime"] + 0.5 < a["mediaTime"]],
        )  # fmt: skip
    return runs


def _wraps_between(frames: list[dict], url: str, start: float, end: float) -> int:
    fs = [f for f in frames if f["active"] and f["url"] == url and start <= f["t"] <= end]
    return sum(b["mediaTime"] + 0.5 < a["mediaTime"] for a, b in zip(fs, fs[1:]))


def _phase_at(frames: list[dict], t: float) -> tuple[str | None, float | None]:
    """What the active element showed at page time ``t``: (url, media seconds)."""
    before = [f for f in frames if f["active"] and f["role"] != "standby" and f["t"] <= t]
    if not before:
        return None, None
    f = before[-1]
    return f["url"], f["mediaTime"] + (t - f["t"]) / 1000


def _switches(frames: list[dict], log: list[dict]) -> list[dict]:
    """Each switch with the last frame the element it left presented before it."""
    out = []
    for s in (e for e in log if e["kind"] == "switch"):
        left = [f for f in frames if f["url"] == s["from"] and f["active"] and f["t"] <= s["t"]]
        last = left[-1] if left else None
        out.append({
            "from": s["from"], "to": s["url"], "t": s["t"], "painted": s.get("painted"),
            "from_position": s["position"], "from_duration": s["duration"], "to_ready_state": s["readyState"],
            "to_buffered": s["buffered"], "last_from_media": last and last["mediaTime"],
            "gap_ms": (s["painted"] - last["t"]) if last and s.get("painted") else None,
            # play() start latency: the pre-rolled first frame is up at ``painted``; the next one
            # the element presents comes ``start_ms`` later
            "start_ms": (s["firstFrame"] - s["painted"]) if s.get("firstFrame") and s.get("painted") else None,
            "first_media": s.get("firstMedia"),
        })  # fmt: skip
    return out


def _check_playback(page, name: str, *, expect_actions: int, held: frozenset = frozenset()) -> dict:
    """The S09 playback invariants over everything the page showed; returns the measurements."""
    page.wait_for_function(  # the element switched to last has presented a new frame
        """() => { const s = (window.__iatdnPlayback || []).filter((e) => e.kind === 'switch');
                  return s.length === 0 || s[s.length - 1].firstFrame !== undefined; }""",
        timeout=UI_MS,
    )
    _evidence(name, page, {})  # the raw logs, also when a check below fails
    frames, log, blank = _logs(page)
    runs = _runs(frames)
    actions = [r for r in runs if r["role"] == "action"]
    switches = _switches(frames, log)
    durations = {e["url"]: e["duration"] for e in log if e["kind"] == "ended"}
    assert len(actions) == expect_actions, [(r["url"], r["count"]) for r in runs]
    for r in actions:  # every action played from its start to its end without a stall
        # (its first frame is up at the switch, pre-rolled; the next one it presents is frame 1,
        # or a later one of its first four when play() started slowly - an element's first play
        # on the page - and it caught up)
        assert r["first"] <= 3.5 / FPS, (r["url"], r["first"])
        assert r["last"] >= durations[r["url"]] - 1.5 / FPS, (r["url"], r["last"], durations[r["url"]])
        assert r["stalls"] == 0 and r["max_gap"] <= STALL_MS, (r["url"], r["max_gap"])
        assert r["max_start_gap"] <= START_MS, (r["url"], r["max_start_gap"])
        assert r["wraps"] == 0, r["url"]
    action_urls = {r["url"] for r in actions}
    stalls = [e for e in log if e["kind"] == "stall" or (e["kind"] == "waiting" and e["url"] in action_urls)]
    assert stalls == [], stalls
    first, switches = [s for s in switches if s["from"] is None], [s for s in switches if s["from"] is not None]
    assert len(first) == 1, first  # the scene's first segment, after the still: preloaded, not a cut
    for s in switches:  # each switch left an element at its end: an idle's seam or an action's end
        assert s["from_position"] >= s["from_duration"] - 1.5 / FPS, s  # on its last frame
        assert s["last_from_media"] is not None and s["last_from_media"] >= s["from_duration"] - 1.5 / FPS, s
        assert s["to_ready_state"] == 4, s
    for s in switches:  # the next element's first frame is up within one frame interval of the wrap
        if (s["from"], s["to"]) not in held:
            assert s["gap_ms"] is not None and s["gap_ms"] <= SEAM_MS, s
        # then it plays on (a hang guard; the measured start latency is reported)
        assert s["start_ms"] is not None and s["start_ms"] <= 4 * FRAME_MS, s
    assert blank["blank"] == 0 and blank["twoActive"] == 0, blank
    return {
        "runs": [{k: round(v, 3) if isinstance(v, float) else v for k, v in r.items() if k != "frames"} for r in runs],
        "switches": first + switches,
        "blank_samples": blank["samples"],
        "seeking_samples": blank["seeking"],
        "holds": [e for e in log if e["kind"] in ("hold", "hold-end")],
    }


def _evidence(name: str, page, summary: dict) -> None:
    """Optional evidence: ``IATDN_EVIDENCE_DIR=<folder>`` saves the summary and the raw logs."""
    folder = os.environ.get("IATDN_EVIDENCE_DIR")
    if folder:
        frames, log, blank = _logs(page)
        data = {"summary": summary, "log": log, "frames": frames, "blank": blank}
        (Path(folder) / f"{name}.json").write_text(json.dumps(data, indent=1), encoding="utf-8")


def test_delayed_producer_never_stalls_an_action_and_cuts_only_at_idle_seams(edge, seam_clips, tmp_path) -> None:
    idle_s = SEAM_IDLE_FRAMES / FPS
    with App(tmp_path, seam_clips) as app:
        gates = app.media.publish_gates
        page = edge.new_page()
        page.add_init_script(BLANK_SAMPLER)
        page.goto(app.base + "/")
        _upload(page)
        seed = app.record(lambda r: r.kind == "literal_anchor")
        a0 = app.published(seed.revision)
        _wait_showing(page, "idle", a0)
        epoch = seed.epoch
        page_now = "performance.now()"
        notes: dict[str, dict] = {}

        def direct(text: str) -> tuple[int, str]:
            _direct(page, text)
            rev = app.record(lambda r: r.instruction == text).revision
            gates[rev] = (threading.Event(), threading.Event())
            return rev, _bundle_id(epoch, rev)

        def release(rev: int) -> float:
            assert gates[rev][0].wait(TIMEOUT), f"revision {rev} never reached its publication"
            t = page.evaluate(page_now)
            gates[rev][1].set()
            return t

        # 1. Published early in an A0 idle loop: the idle finishes its loop, then the action starts.
        rev, b1 = direct("one")
        assert gates[rev][0].wait(TIMEOUT)
        _wait_phase(page, _url(a0, "idle"), 0.10, 0.50)
        notes["early_in_loop"] = {"released": release(rev)}
        _wait_showing(page, "action", b1)

        # 2. Published while the action plays: the action ends, its idle plays once, then the cut.
        rev, b2 = direct("two")
        assert gates[rev][0].wait(TIMEOUT)
        _wait_phase(page, _url(b1, "action"), 0.50, 1.50)
        notes["during_action"] = {"released": release(rev)}
        _wait_showing(page, "action", b2)

        # 3. Published right before an idle seam (the cut is that seam or the next one).
        rev, b3 = direct("three")
        assert gates[rev][0].wait(TIMEOUT)
        _wait_showing(page, "idle", b2)
        _wait_phase(page, _url(b2, "idle"), idle_s - 0.20, idle_s - 0.08)
        notes["before_seam"] = {"released": release(rev)}
        _wait_showing(page, "action", b3)

        # 4. Slow successor media (4.5 s to the first byte, then about 1.5x real time): the idle
        #    repeats while it buffers, and no GPU work is started meanwhile.
        rev, b4 = direct("four")
        assert gates[rev][0].wait(TIMEOUT)
        size = seam_clips["action"].stat().st_size
        app.throttle.rules[_url(b4, "action")] = (4.5, 1.5 * size / (SEAM_ACTION_FRAMES / FPS))
        _wait_showing(page, "idle", b3)
        _wait_phase(page, _url(b3, "idle"), 0.10, 0.50)
        renders = len(app.renderer.requests)
        notes["slow_successor"] = {"released": release(rev)}
        _wait_showing(page, "action", b4)
        assert len(app.renderer.requests) == renders  # the idle repeats; the GPU is not asked again

        # 5. Slow idle media (4 s to the first byte): the 2.5 s action ends before its idle is
        #    ready, so its last frame is held, then the idle starts and loops.
        rev, b5 = direct("five")
        assert gates[rev][0].wait(TIMEOUT)
        app.throttle.rules[_url(b5, "idle")] = (4.0, None)
        _wait_showing(page, "idle", b4)
        _wait_phase(page, _url(b4, "idle"), 0.10, 0.50)
        notes["slow_idle"] = {"released": release(rev)}
        _wait_showing(page, "action", b5)
        page.wait_for_function("document.querySelector('[data-testid=player]').dataset.held === 'true'", timeout=UI_MS)
        _wait_showing(page, "idle", b5)
        _wait_phase(page, _url(b5, "idle"), 0.10, 0.50)
        page.wait_for_function(  # the idle loops on: wait for its first wrap
            """(url) => (window.__iatdnFrames || []).filter((f) => f.active && f.url === url)
                 .some((f, i, a) => i > 0 && f.mediaTime + 0.5 < a[i - 1].mediaTime)""",
            arg=_url(b5, "idle"),
            timeout=UI_MS,
        )
        _shot(page, "s09-delayed-producer")

        held = frozenset({(_url(b5, "action"), _url(b5, "idle"))})  # the hold's end is no seam cut
        summary = _check_playback(page, "s09-delayed-producer", expect_actions=5, held=held)
        frames, log, _ = _logs(page)
        order = [s["to"] for s in summary["switches"]]
        assert order == [_url(a0, "idle"), _url(b1, "action"), _url(b1, "idle"), _url(b2, "action"), _url(b2, "idle"),
                         _url(b3, "action"), _url(b3, "idle"), _url(b4, "action"), _url(b4, "idle"),
                         _url(b5, "action"), _url(b5, "idle")], order  # fmt: skip
        by_to = {s["to"]: s for s in summary["switches"]}
        published = {e["bundleId"]: e["t"] for e in log if e["kind"] == "published"}
        for key, bundle, left in (("early_in_loop", b1, a0), ("during_action", b2, b1), ("before_seam", b3, b2),
                                  ("slow_successor", b4, b3), ("slow_idle", b5, b4)):  # fmt: skip
            cut = by_to[_url(bundle, "action")]
            assert cut["from"] == _url(left, "idle"), cut  # every action starts at the previous idle's seam
            shown, phase = _phase_at(frames, published[bundle])
            notes[key].update(
                published_at=(shown, phase and round(phase, 3)), cut_gap_ms=cut["gap_ms"],
                waited_ms=round(cut["t"] - published[bundle], 1),
                repeats=_wraps_between(frames, _url(left, "idle"), published[bundle], cut["t"]),
            )  # fmt: skip
        # Published early in a loop: that same loop ends at the seam (no extra repeat needed).
        assert notes["early_in_loop"]["published_at"][0] == _url(a0, "idle")
        # Published during the action: its idle played exactly one loop, then the cut.
        assert notes["during_action"]["published_at"][0] == _url(b1, "action")
        assert next(r for r in summary["runs"] if r["url"] == _url(b1, "idle"))["wraps"] == 0
        # Slow successor media: the idle repeated while the successor buffered.
        assert notes["slow_successor"]["repeats"] >= 2, notes["slow_successor"]
        # Slow idle media: the action's last frame was held, then its idle.
        holds = summary["holds"]
        assert [(h["kind"], h["url"]) for h in holds] == [("hold", _url(b5, "action")),
                                                          ("hold-end", _url(b5, "action"))]  # fmt: skip
        assert holds[0]["position"] >= holds[0]["duration"] - 1.5 / FPS  # held on its last frame, not mid-action
        notes["slow_idle"]["held_ms"] = round(holds[1]["gapMs"], 1)
        summary["scenarios"] = notes
        print(json.dumps({k: summary[k] for k in ("scenarios", "runs", "switches", "blank_samples", "seeking_samples")},
                         indent=1))  # fmt: skip
        _evidence("s09-delayed-producer", page, summary)
        page.close()
