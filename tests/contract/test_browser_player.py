"""Browser contract (post-S13 E): the built page (``web/dist``) in headless Microsoft Edge against the
real app, the real :class:`SceneRuntime` and coordinator, and real playable media; only the director
and the GPU renderer are fakes.

The player appends every segment's fragmented MP4 (the real ``action.fmp4`` remux of the real
``action.mp4``) to one Media Source Extensions timeline. These tests read that timeline frame by frame
(``requestVideoFrameCallback`` log) and sample the audio the element actually outputs: every join between
segments must be continuous, the wrap back to the start of the scene and the repeat of a segment
must happen where the machine says, and a new segment must arrive without interrupting playback.

Rendering is replaced by copies of short synthetic H.264/AAC clips made with the recorded FFmpeg (a 3 s
segment each, a different picture per segment, one continuous 440 Hz tone across all of them). The tone
fits a whole number of cycles in 3 s, so a segment boundary is inaudible in the source; a gap or a click in
the output is the player's.

Playwright drives the system-installed Edge (``channel="msedge"``), headless, with a profile and
temp directory under the test's tmp_path; no browser binary is downloaded. Skips without Windows,
Edge, the Playwright dev dependency or a built ``web/dist`` (``scripts\\bootstrap.ps1``); fails without FFmpeg
(``tests/checkout.py``).
``IATDN_SHOTS_DIR=<folder>`` saves page screenshots; ``IATDN_EVIDENCE_DIR=<folder>`` the measurements.
"""

import asyncio
import hashlib
import importlib.util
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

from i_am_the_director_now.application.runtime import NormalizedUpload, Published, SceneRuntime, StagedAnchor
from i_am_the_director_now.inference.protocol import MEDIA_FORMAT_MP4, Complete
from i_am_the_director_now.media import anchors
from i_am_the_director_now.media.bundle import publish_bundle, stage_file_record, write_part_manifest
from i_am_the_director_now.media.ffmpeg import ffmpeg_args, run_tool
from i_am_the_director_now.media.prefix import first_frame
from i_am_the_director_now.persistence.store import MediaRoots, SqliteSceneStore
from i_am_the_director_now.server.api import create_app
from i_am_the_director_now.settings import Settings
from i_am_the_director_now.steering.director import DirectorResult, DirectorSource, DirectorStatus, DirectorTimings
from i_am_the_director_now.application.runtime_ports import DirectorCannot, MediaCannot, RendererCannot

REPO = Path(__file__).resolve().parents[2]
DIST = REPO / "web" / "dist"
IMAGE = REPO / "tests" / "fixtures" / "images" / "person_beside_table.jpg"
GPU = "ltx25-distilled@0123456789ab"
DIRECTOR = "gemma4-e2b-qat@abcdef012345"
PROMPT_SHA = hashlib.sha256(b"prompt").hexdigest()
TIMEOUT = 30.0
UI_MS = 45_000  # a hang bound for page-side waits, not an expected duration
FPS = 24
CLIP_FRAMES = 72  # 3 s per synthetic segment
CLIP_S = CLIP_FRAMES / FPS
CLIPS = 6  # different pictures, reused in order
FRAME_S = 1 / FPS
# A join is continuous when the next presented frame is the next frame of the timeline, or the one
# after it if the headless compositor dropped a single frame (it also drops frames inside a clip).
MAX_MEDIA_STEP_S = 2 * FRAME_S + 0.006
MAX_JOIN_WALL_MS = 125.0  # three 24 fps frame intervals: the join never freezes the picture
MIN_TONE_PEAK = 0.05  # the tone's peak is about 0.2; a silent block means an audible gap

try:
    from playwright.sync_api import Error as PlaywrightError
    from playwright.sync_api import expect, sync_playwright
except ImportError:  # the dev group is not installed
    sync_playwright = None

_checkout_spec = importlib.util.spec_from_file_location("iatdn_tests_checkout", Path(__file__).parents[1] / "checkout.py")
checkout = importlib.util.module_from_spec(_checkout_spec)
_checkout_spec.loader.exec_module(checkout)
TOOLS = checkout.ffmpeg_tools()  # this checkout's FFmpeg (never PATH); without one the module is skipped, saying why

pytestmark = [
    pytest.mark.skipif(sys.platform != "win32", reason="system Microsoft Edge on Windows"),
    pytest.mark.skipif(sync_playwright is None, reason="playwright (dev group) is not installed"),
    pytest.mark.skipif(not (DIST / "index.html").is_file(), reason="web/dist is not built; run scripts\\bootstrap.ps1"),
]


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# --- media ---------------------------------------------------------------------------------


def _clip(path: Path, hue: int) -> Path:
    tone = f"aevalsrc=0.2*sin(2*PI*440*t):s=48000:c=stereo:d={CLIP_S}"
    args = [
        "-y", "-f", "lavfi", "-i", f"testsrc2=s=768x448:r={FPS}", "-f", "lavfi", "-i", tone,
        "-frames:v", str(CLIP_FRAMES), "-vf", f"hue=h={hue}", "-c:v", "libx264", "-preset", "veryfast", "-crf", "19",
        "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(path),
    ]  # fmt: skip
    run_tool(ffmpeg_args(TOOLS, *args), cwd=path.parent)
    return path


@pytest.fixture(scope="module")
def clips(tmp_path_factory) -> list[Path]:
    root = tmp_path_factory.mktemp("clips")
    return [_clip(root / f"segment{i}.mp4", i * 60) for i in range(CLIPS)]


# --- fakes ---------------------------------------------------------------------------------


class FakeDirector(DirectorCannot):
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


class ClipRenderer(RendererCannot):
    """Every render "produces" the next synthetic clip; ``gates[mode]`` holds a render."""

    def __init__(self, clips_: list[Path]) -> None:
        self.clips = clips_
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
        shutil.copyfile(self.clips[(len(self.requests) - 1) % len(self.clips)], media)
        return Complete(
            request.job_id, request.revision, request.mode, request.model_bundle_id, os.path.realpath(media),
            MEDIA_FORMAT_MP4, request.width, request.height, request.width // 2, request.height // 2, request.fps,
            request.output_frames, True, 48000, request.output_frames / request.fps,
            {"conditioning_ms": 1.0, "diffusion_ms": 2.0, "decode_ms": 1.0, "encode_ms": 1.0, "total_ms": 5.0},
            1, 1, 1, 1, 1, 0, 4242, 1, 1, len(self.requests),
        )  # fmt: skip


class ClipMedia(MediaCannot):
    """Real normalize_upload and real staged/published manifests; the part records the clip's real length."""

    def __init__(self, root: Path) -> None:
        self.uploads_root, self.staging_root = root / "uploads", root / "staging"
        self.published_root = root / "published"
        for d in (self.uploads_root, self.staging_root, self.published_root):
            d.mkdir(parents=True, exist_ok=True)
        self.tools = TOOLS  # the real fragmented-MP4 remux of /media/<id>/action.fmp4
        self.anchor_gate: threading.Event | None = None
        # revision -> (reached, release): holds that revision's publication (a delayed producer)
        self.publish_gates: dict[int, tuple[threading.Event, threading.Event]] = {}

    def normalize_upload(self, source, dest, *, width=768, height=448, framing=None):
        image = anchors.normalize_upload(Path(source), Path(dest), width=width, height=height, framing=framing)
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
        body = {"job_id": request.job_id, "provenance": {"conditioning": [frame0]},
                "media": {"action": {"video": {"frames": CLIP_FRAMES, "frame_rate": "24/1"}}}}  # fmt: skip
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
        return first_frame("anchor", "fake media: the synthetic clips carry no real action tail")

    def publish(self, staging_dir, bundle_id):
        match = re.search(r"-r(\d+)-", bundle_id)
        gate = self.publish_gates.get(int(match.group(1))) if match else None
        if gate is not None:
            gate[0].set()
            assert gate[1].wait(TIMEOUT)
        done = publish_bundle(staging_dir, self.published_root, bundle_id)
        ref = done.manifest["anchor"]
        return Published(done.path, done.manifest["kind"], done.path / ref["file"], ref["sha256"])

    def inspect_published(self, bundle_id):
        from i_am_the_director_now.media.bundle import inspect_published_bundle

        found = inspect_published_bundle(self.published_root, bundle_id)
        if found is None:
            return None
        return Published(found.path, found.kind, found.path / found.anchor_file, found.anchor_sha256,
                         found.conditioning_sha256)  # fmt: skip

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

    def __init__(self, root: Path, clips_: list[Path], *, persistent: bool = False, port: int | None = None) -> None:
        self.renderer = ClipRenderer(clips_)
        self.media = ClipMedia(root / "media")
        self.db = root / "state.sqlite3" if persistent else None
        self.runtime: SceneRuntime | None = None
        self.port = port or _free_port()
        self.app = create_app(Settings(repo_root=root, port=self.port), runtime_factory=self._factory, web_dist=DIST,
                              heartbeat_s=1.0)  # fmt: skip
        self.throttle = Throttle(self.app)
        self.server = uvicorn.Server(uvicorn.Config(self.throttle, host="127.0.0.1", port=self.port, log_level="warning",
                                                    timeout_graceful_shutdown=1))  # fmt: skip
        self.thread = threading.Thread(target=self.server.run, daemon=True)
        self.base = f"http://127.0.0.1:{self.port}"

    def _factory(self, settings: Settings) -> SceneRuntime:
        store = None if self.db is None else SqliteSceneStore.open(self.db, MediaRoots.of(self.media))
        self.runtime = SceneRuntime(director=FakeDirector(), renderer=self.renderer, media=self.media,
                                    gpu_bundle_id=GPU, store=store)  # fmt: skip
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


# W78: every page of the browser tests reports a Content-Security-Policy violation as a console error; the browser
# says it in its own words too. ``edge`` collects both in ``context.csp_violations``, and tests/contract/conftest.py
# fails the test during which one arrived. A picture's blob: address opened as a tab of its own (only
# test_browser_file_previews.py does that) is the browser's picture viewer, not the page: it inherits the page's
# policy, which refuses the viewer's own inline style (the picture still shows). Those go to ``csp_blob_documents``.
CSP_WATCH = """
document.addEventListener("securitypolicyviolation", (e) => console.error(
  `CSP violation: ${e.effectiveDirective} refused ${e.blockedURI || "inline"} (${e.disposition}) at ${location.href}` +
  ` from ${e.sourceFile || "?"}:${e.lineNumber}:${e.columnNumber}${e.sample ? " sample " + e.sample : ""}`));
"""


def _watch_csp(context) -> None:  # noqa: ANN001
    context.csp_violations = []
    context.csp_blob_documents = []

    def seen(message) -> None:  # noqa: ANN001
        text = message.text
        if message.type == "error" and ("CSP violation:" in text or "Content Security Policy" in text):
            where = message.page.url if message.page is not None else "?"
            viewer = where.startswith("blob:") or " at blob:" in text
            (context.csp_blob_documents if viewer else context.csp_violations).append(f"[{where}] {text}")

    context.add_init_script(CSP_WATCH)
    context.on("console", seen)


@pytest.fixture(scope="module")
def edge(tmp_path_factory):
    """One headless Edge (persistent profile in tmp) for the module; Playwright's temp files too. Its pages report
    Content-Security-Policy violations (:func:`_watch_csp`)."""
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
        _watch_csp(context)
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


def _shot(page, name: str) -> None:
    """Optional evidence: ``IATDN_SHOTS_DIR=<folder>`` saves page screenshots there."""
    folder = os.environ.get("IATDN_SHOTS_DIR")
    if folder:
        page.screenshot(path=str(Path(folder) / f"{name}.png"))


def _evidence(name: str, data: dict) -> None:
    folder = os.environ.get("IATDN_EVIDENCE_DIR")
    if folder:
        (Path(folder) / f"{name}.json").write_text(json.dumps(data, indent=1), encoding="utf-8")


def _upload(page, prompt: str | None = None) -> None:
    page.get_by_test_id("seed-file").set_input_files(str(IMAGE))
    if prompt is not None:
        page.get_by_test_id("seed-prompt").fill(prompt)
    page.get_by_test_id("seed-start").click()


def _direct(page, text: str) -> None:
    box = page.get_by_test_id("direction")
    box.fill(text)
    box.press("Enter")


def _frames(page) -> list[dict]:
    return page.evaluate("window.__iatdnFrames || []")


def _log(page, kind: str | None = None) -> list[dict]:
    entries = page.evaluate("window.__iatdnPlayback || []")
    return [e for e in entries if kind is None or e["kind"] == kind]


def _order(page) -> list[str]:
    """The segments that reached the screen, in order (each pass of a repeat included)."""
    return [e["bundleId"] for e in _log(page, "segment")]


def _wait_order(page, count: int) -> list[str]:
    page.wait_for_function(
        "(n) => (window.__iatdnPlayback || []).filter((e) => e.kind === 'segment').length >= n", arg=count, timeout=UI_MS
    )
    return _order(page)


def _wait_frames_of(page, count: int) -> list[str]:
    """Like ``_wait_order``, and until the frame log also holds a frame of the ``count``-th segment.

    A ``segment`` event does not imply that its frame is already in ``__iatdnFrames``: the player also marks a
    segment started from its playback clock (``stream.ts`` ``pump``, so that a hidden page, which presents no
    frames, still moves on), and when a frame callback is late at a join the clock gets there first. A test that
    counts the joins in the frame log waits for the frame itself. Positions identify a timeline entry only on one
    continuous timeline (no page load, no play-from-here in between).
    """
    page.wait_for_function(
        """(n) => {
            const shown = (window.__iatdnPlayback || []).filter((e) => e.kind === 'segment');
            return shown.length >= n && (window.__iatdnFrames || []).some((f) => f.segmentStart === shown[n - 1].position);
        }""",
        arg=count, timeout=UI_MS,
    )  # fmt: skip
    return _order(page)


def _wait_playing(page, bundle: str) -> None:
    page.wait_for_function(
        "(b) => { const el = document.querySelector('[data-testid=player]'); return el && el.dataset.bundle === b; }",
        arg=bundle, timeout=UI_MS,
    )  # fmt: skip


def _wait_position(page, bundle: str, before_end_s: float) -> None:
    """Until ``bundle`` is on screen with at most ``before_end_s`` of it left."""
    page.wait_for_function(
        """([bundle, left]) => {
            const log = window.__iatdnFrames || [];
            const last = log[log.length - 1];
            return last && last.bundleId === bundle && last.segmentStart + 3 - last.mediaTime <= left;
        }""",
        arg=[bundle, before_end_s], timeout=UI_MS,
    )  # fmt: skip


def _start_audio_probe(page) -> None:
    """Sample what the element actually outputs: the peak of each 1024-sample block, with the timeline time."""
    page.evaluate(
        """async () => {
            const video = document.querySelector('[data-testid=scene-video]');
            const context = new AudioContext({ sampleRate: 48000 });
            const source = context.createMediaStreamSource(video.captureStream());
            const probe = context.createScriptProcessor(1024, 1, 1);
            window.__audioBlocks = [];
            probe.onaudioprocess = (e) => {
                const data = e.inputBuffer.getChannelData(0);
                let peak = 0;
                for (const v of data) peak = Math.max(peak, Math.abs(v));
                window.__audioBlocks.push([video.currentTime, peak]);
            };
            source.connect(probe);
            probe.connect(context.destination);
            window.__audioProbe = { context, source, probe };
            await context.resume();
        }"""
    )


def _joins(frames: list[dict]) -> list[dict]:
    """Every crossing between two timeline entries: the last frame before it and the first after it."""
    joins = []
    for before, after in zip(frames, frames[1:]):
        if before["segmentStart"] != after["segmentStart"]:
            joins.append({"from": before["bundleId"], "to": after["bundleId"], "at": after["segmentStart"],
                          "media_step_s": after["mediaTime"] - before["mediaTime"], "wall_gap_ms": after["t"] - before["t"],
                          "first_frame_offset_s": after["mediaTime"] - after["segmentStart"]})  # fmt: skip
    return joins


def _check_joins(joins: list[dict]) -> None:
    for join in joins:
        assert join["media_step_s"] <= MAX_MEDIA_STEP_S, join  # no frame of the timeline went missing at the join
        assert join["media_step_s"] > 0, join  # no frame repeats
        assert join["wall_gap_ms"] <= MAX_JOIN_WALL_MS, join  # the picture never froze
        assert join["first_frame_offset_s"] <= FRAME_S + 0.006, join  # the segment starts on its first frame


def _check_audio(blocks: list, joins: list[dict]) -> dict:
    around = [b for b in blocks if any(abs(b[0] - j["at"]) < 0.4 for j in joins)]
    assert around, "the audio probe saw no block around any join"
    low = min(b[1] for b in around)
    assert low >= MIN_TONE_PEAK, (low, [b for b in around if b[1] < MIN_TONE_PEAK][:8])
    return {"blocks_around_joins": len(around), "min_peak_around_joins": low}


def _stalls(page) -> list[dict]:
    """Stalls after the very first frames (the first frames of a page load settle the decoder)."""
    return [e for e in _log(page, "stall") if e["position"] > 0.5]


def _assert_no_stall(page) -> None:
    """No stall, or the failure states every stall in full (wall gap, media advance, position, segment).

    Measured on the target PC (post-S13 E-verify): another browser that loads a page with GPU acceleration on the same
    machine while this one plays stalls its presentation once by 100-183 ms; with that browser's GPU use disabled it
    does not. These timings therefore hold on a machine where no other browser starts meanwhile.
    """
    stalls = _stalls(page)
    assert stalls == [], json.dumps(stalls)


def _quiet_log(page) -> None:
    assert _log(page, "error") == [], _log(page, "error")
    assert _log(page, "waiting") == [] or all(e["position"] < 0.2 for e in _log(page, "waiting")), _log(page, "waiting")


# --- flows -----------------------------------------------------------------------------------


def _scene(page, app: App, directions: int) -> list[str]:
    """A seeded opening and ``directions`` continuations, all published; returns the bundle ids in order."""
    _upload(page, "He smiles and slowly turns his head toward the window.")
    opening = app.record(lambda r: r.kind == "seeded_opening")
    bundles = [app.published(opening.revision)]
    for i in range(directions):
        _direct(page, f"direction {i}")
        expect(page.get_by_test_id("direction")).to_have_value("")
        record = app.record(lambda r: r.instruction == f"direction {i}")
        bundles.append(app.published(record.revision))
    return bundles


@pytest.mark.serial  # the join check measures wall-clock gaps: other browsers on the GPU stall it
def test_every_join_is_gapless_and_repeat_scene_wraps_through_all_segments(edge, clips, tmp_path) -> None:
    with App(tmp_path, clips) as app:
        page = edge.new_page()
        page.goto(app.base + "/")
        bundles = _scene(page, app, 3)
        _wait_playing(page, bundles[0])
        _start_audio_probe(page)
        expect(page.get_by_test_id("repeat-scene")).to_have_attribute("aria-checked", "true")  # the default
        order = _wait_frames_of(page, 9)  # two whole passes of four segments, and the start of the third
        assert order[:9] == bundles + bundles + [bundles[0]], order
        expect(_player(page)).to_have_attribute("data-position", re.compile(r"[1-4]/4"))
        frames = _frames(page)
        joins = _joins(frames)
        assert len(joins) >= 8
        _check_joins(joins)
        wraps = [j for j in joins if j["from"] == bundles[-1] and j["to"] == bundles[0]]
        assert len(wraps) >= 2  # the jump back to the start is on the same continuous timeline
        audio = _check_audio(page.evaluate("window.__audioBlocks"), joins)
        _quiet_log(page)
        _assert_no_stall(page)
        _shot(page, "e-repeat-scene-playing")
        gaps = sorted(j["wall_gap_ms"] for j in joins)
        _evidence("repeat-scene", {"order": order, "joins": joins, "audio": audio,
                                   "wall_gap_ms": {"min": gaps[0], "median": gaps[len(gaps) // 2], "max": gaps[-1]}})  # fmt: skip
        page.close()


@pytest.mark.serial  # the join check measures wall-clock gaps: other browsers on the GPU stall it
def test_repeat_segment_loops_and_a_new_segment_takes_over_after_the_pass(edge, clips, tmp_path) -> None:
    with App(tmp_path, clips) as app:
        page = edge.new_page()
        page.goto(app.base + "/")
        bundles = _scene(page, app, 1)  # two segments: the second one is new when it arrives, so it plays next
        _wait_playing(page, bundles[1])
        page.get_by_test_id("repeat-segment").click()
        expect(page.get_by_test_id("repeat-segment")).to_have_attribute("aria-checked", "true")
        expect(_player(page)).to_have_attribute("data-mode", "segment")
        _shot(page, "e-repeat-segment-selected")
        started = len(_order(page))
        order = _wait_order(page, started + 3)
        assert order[started:started + 3] == [bundles[1]] * 3, order  # the segment on screen loops

        # A segment published mid-pass plays right after this pass, then becomes the loop.
        app.renderer.gates["continuation"] = render_gate = threading.Event()
        _direct(page, "a new segment arrives")
        record = app.record(lambda r: r.instruction == "a new segment arrives")
        _wait_position(page, bundles[1], 2.5)
        render_gate.set()
        fresh = app.published(record.revision)
        _wait_playing(page, fresh)
        before = _order(page).index(fresh)
        assert _order(page)[before - 1] == bundles[1]  # it follows the pass that was playing
        looped = _wait_order(page, before + 3)
        assert looped[before:before + 3] == [fresh] * 3, looped  # the new segment is the one that loops now
        joins = _joins(_frames(page))
        _check_joins(joins)
        _quiet_log(page)
        _evidence("repeat-segment", {"order": looped, "joins": joins})
        page.close()


@pytest.mark.serial  # the join check measures wall-clock gaps: other browsers on the GPU stall it
def test_a_segment_published_during_repeat_scene_plays_when_the_pass_reaches_it(edge, clips, tmp_path) -> None:
    with App(tmp_path, clips) as app:
        page = edge.new_page()
        page.goto(app.base + "/")
        bundles = _scene(page, app, 1)
        _wait_playing(page, bundles[0])

        # Published while the opening plays: the pass reaches it after the second segment.
        app.renderer.gates["continuation"] = gate = threading.Event()
        _direct(page, "the third segment")
        third = app.record(lambda r: r.instruction == "the third segment")
        gate.set()
        c = app.published(third.revision)
        order = _wait_order(page, 6)
        assert order[:6] == [bundles[0], bundles[1], c, bundles[0], bundles[1], c], order

        # Published while the LAST segment plays, once the wrap to the first segment was already
        # committed to the buffer: the new segment replaces it and plays right after the last.
        gate = threading.Event()
        app.renderer.gates["continuation"] = gate
        _direct(page, "the fourth segment")
        fourth = app.record(lambda r: r.instruction == "the fourth segment")
        count = len(_order(page))
        page.wait_for_function(
            """(n) => { const log = (window.__iatdnPlayback || []).filter((e) => e.kind === 'segment');
                        return log.length > n && log[log.length - 1].bundleId === arguments[0]; }""".replace(
                "arguments[0]", json.dumps(c)
            ),
            arg=count,
            timeout=UI_MS,
        )
        _wait_position(page, c, 2.0)  # the wrap to the first segment is in the buffer by now
        gate.set()
        d = app.published(fourth.revision)
        _wait_playing(page, d)
        order = _order(page)
        assert order[order.index(d) - 1] == c  # no wrap in between: it played right after the last segment
        assert any(e["bundleId"] == d for e in _log(page, "replanned")), _log(page)
        _check_joins(_joins(_frames(page)))
        _quiet_log(page)
        page.close()


@pytest.mark.serial  # the join check measures wall-clock gaps: other browsers on the GPU stall it
def test_playback_never_stops_while_the_next_segment_renders(edge, clips, tmp_path) -> None:
    with App(tmp_path, clips) as app:
        page = edge.new_page()
        page.goto(app.base + "/")
        bundles = _scene(page, app, 0)
        _wait_playing(page, bundles[0])
        app.renderer.gates["continuation"] = gate = threading.Event()
        _direct(page, "something new")
        record = app.record(lambda r: r.instruction == "something new")
        expect(page.get_by_test_id("status")).to_contain_text("Rendering next segment")
        started = len(_order(page))
        order = _wait_order(page, started + 3)  # the one segment keeps repeating while the render runs
        assert order[started:started + 3] == [bundles[0]] * 3
        assert not page.evaluate("document.querySelector('[data-testid=scene-video]').paused")
        gate.set()
        fresh = app.published(record.revision)
        _wait_playing(page, fresh)
        _check_joins(_joins(_frames(page)))
        _assert_no_stall(page)
        page.close()


@pytest.mark.serial  # the join check measures wall-clock gaps: other browsers on the GPU stall it
def test_image_only_shows_the_still_until_the_first_direction_plays(edge, clips, tmp_path) -> None:
    with App(tmp_path, clips) as app:
        app.media.anchor_gate = anchor_gate = threading.Event()
        app.renderer.gates["continuation"] = render_gate = threading.Event()
        page = edge.new_page()
        page.goto(app.base + "/")
        status, player = page.get_by_test_id("status"), _player(page)
        expect(status).to_contain_text("Add a starting image")
        expect(player).to_have_attribute("data-showing", "empty")
        expect(page.get_by_test_id("resolution")).to_have_text("768×448 · 24 FPS")  # the default for a new scene

        _upload(page)
        expect(player).to_have_attribute("data-showing", "preview")
        expect(player.get_by_role("img", name="Starting image")).to_be_visible()
        expect(status).to_contain_text("Preparing the starting image")  # post-S13 P2: what the opening does
        expect(page.locator("video")).to_be_hidden()

        # A direction before A0 is ready is accepted and shown as queued; nothing renders yet.
        _direct(page, "set the table")
        expect(page.get_by_test_id("direction-note")).to_contain_text("Queued")
        expect(status).to_contain_text("1 direction queued")
        record = app.record(lambda r: r.instruction == "set the table")
        assert all(r.mode != "continuation" for r in app.renderer.requests)
        anchor_gate.set()
        app.runtime.wait_until(lambda s: s.active is not None and s.active.revision == record.revision, TIMEOUT)

        # A0 is committed (an anchor, no video): the still stays up while the first segment renders.
        expect(player).to_have_attribute("data-showing", "preview")
        expect(status).to_contain_text("Rendering next segment")
        expect(page.locator("[data-testid=progress]")).to_be_visible()
        _shot(page, "e-image-only-still-rendering")
        render_gate.set()
        bundle = app.published(record.revision)
        _wait_playing(page, bundle)
        expect(player).to_have_attribute("data-showing", "playing")
        expect(page.locator("video")).to_be_visible()
        expect(player.get_by_role("img", name="Starting image")).to_have_count(0)
        expect(page.get_by_test_id("segment-position")).to_have_text("Segment 1 of 1")
        assert page.evaluate("document.querySelector('video').videoWidth") == 768
        _wait_order(page, 3)  # the only segment repeats (Repeat scene on a one-segment scene)
        _check_joins(_joins(_frames(page)))
        _quiet_log(page)
        page.close()


@pytest.mark.serial  # the join check measures wall-clock gaps: other browsers on the GPU stall it
def test_the_repeat_toggle_is_remembered_and_a_restart_resumes_the_whole_scene(edge, clips, tmp_path) -> None:
    app = App(tmp_path, clips, persistent=True)
    with app:
        page = edge.new_page()
        page.goto(app.base + "/")
        bundles = _scene(page, app, 2)
        _wait_playing(page, bundles[0])
        page.get_by_test_id("repeat-segment").click()
        expect(_player(page)).to_have_attribute("data-mode", "segment")
        page.reload()  # remembered in this browser, like the director switch
        expect(page.get_by_test_id("repeat-segment")).to_have_attribute("aria-checked", "true")
        _wait_playing(page, bundles[0])  # a page load starts the scene from its first segment
        page.get_by_test_id("repeat-scene").click()
        expect(page.get_by_test_id("repeat-scene")).to_have_attribute("aria-checked", "true")
        _shot(page, "e-repeat-scene-selected")

    # A new launch: the scene is restored from the database and the media tree.
    app = App(tmp_path, clips, persistent=True, port=app.port)
    with app:
        page.goto(app.base + "/")
        _wait_playing(page, bundles[0])
        expect(page.get_by_test_id("segment-position")).to_have_text(re.compile(r"Segment 1 of 3"))
        order = _wait_order(page, 4)
        assert order[:4] == bundles + [bundles[0]], order  # every segment is playable again
        state = page.evaluate("fetch('/api/state').then((r) => r.json())")
        assert [s["bundle_id"] for s in state["segments"]] == bundles

        # The next direction continues the restored scene and joins the pass.
        _direct(page, "after the restart")
        record = app.record(lambda r: r.instruction == "after the restart")
        fresh = app.published(record.revision)
        _wait_playing(page, fresh)
        _check_joins(_joins(_frames(page)))
        _quiet_log(page)
        page.close()
