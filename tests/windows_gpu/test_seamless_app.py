"""Real end-to-end smoke (post-S13 E): the real app (real CPU director, real GPU worker) with every state, media,
log and prompt-edit path redirected under the test's temp directory, driven by a headless Edge page.

A seeded opening and three directions in Repeat scene; one whole pass with every join measured frame by frame;
Repeat segment looping; a direction arriving while it loops; a restart (a new app on the same roots); the page
resumes the whole scene and the next direction continues from the last action's tail.

Nothing under ``.local\\data``, ``.local\\media`` or ``.local\\logs`` is touched. Opt-in, one foreground run under
``tests\\windows_gpu\\memwatch.py`` (about 8 minutes):
    .venv\\Scripts\\python.exe -I -m pytest -m windows_gpu tests/windows_gpu/test_seamless_app.py -s
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import os
import socket
import sys
import threading
import time
from pathlib import Path

import pytest
import uvicorn

from i_am_the_director_now.models.resolver import BundleUnavailableError, resolve_bundle, select_bundle
from i_am_the_director_now.server.api import create_app, default_runtime_factory
from i_am_the_director_now.settings import Settings, load_settings

pytestmark = [pytest.mark.windows_gpu, pytest.mark.skipif(sys.platform != "win32", reason="Windows GPU worker")]

REPO = Path(__file__).resolve().parents[2]
SEED = "The person rests a hand on the table and slowly looks around the room."
DIRECTIONS = ["she turns her head toward the window and takes a slow breath",
              "she slides the cup a little to the side and lifts her hand",
              "she looks back toward the camera and nods once"]  # fmt: skip
WHILE_LOOPING = "she walks slowly along the table and pauses"
AFTER_RESTART = "she rests both hands on the table and looks down"
RENDER_CEILING_S = 600.0  # a hang bound per revision, not an expected duration
PAGE_CEILING_MS = 180_000

SETTINGS = load_settings()
try:
    select_bundle(SETTINGS, "ltx")
    resolve_bundle(SETTINGS, "director")
    SKIP = None
except BundleUnavailableError as exc:
    SKIP = f"model bundle not verified ({exc}); run bootstrap -Models"

_spec = importlib.util.spec_from_file_location("browser_player", REPO / "tests" / "contract" / "test_browser_player.py")
player = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(player)


@dataclasses.dataclass(frozen=True)
class ScratchSettings(Settings):
    """The app's settings with every path it writes redirected under ``scratch``."""

    scratch: Path = Path(".")

    @property
    def config_dir(self) -> Path:
        return self.scratch / "config"

    @property
    def ffmpeg_config_file(self) -> Path:
        return self.repo_root / ".local" / "config" / "ffmpeg.json"

    @property
    def data_dir(self) -> Path:
        return self.scratch / "data"

    @property
    def media_dir(self) -> Path:
        return self.scratch / "media"

    @property
    def logs_dir(self) -> Path:
        return self.scratch / "logs"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Launch:
    def __init__(self, scratch: Path, port: int) -> None:
        self.settings = ScratchSettings(repo_root=REPO, port=port, scratch=scratch)
        for path in (self.settings.state_db_file, self.settings.gpu_worker_log, self.settings.director_log,
                     self.settings.config_dir, self.settings.media_dir):  # fmt: skip
            assert Path(path).is_relative_to(scratch), path
        self.app = create_app(self.settings, runtime_factory=lambda s: default_runtime_factory(s, warm_up=True),
                              web_dist=REPO / "web" / "dist")  # fmt: skip
        self.server = uvicorn.Server(uvicorn.Config(self.app, host="127.0.0.1", port=port, log_level="warning",
                                                    timeout_graceful_shutdown=3))  # fmt: skip
        self.thread = threading.Thread(target=self.server.run, daemon=True)
        self.base = f"http://127.0.0.1:{port}"

    def start(self) -> None:
        self.thread.start()
        while not self.server.started:  # uvicorn exposes no completion signal but this flag
            assert self.thread.is_alive(), "uvicorn did not start"
            time.sleep(0.05)

    def stop(self) -> None:
        self.server.should_exit = True
        self.thread.join(120)
        assert not self.thread.is_alive()

    def published(self, predicate):
        deadline = time.monotonic() + RENDER_CEILING_S
        while time.monotonic() < deadline:
            for record in self.app.state.runtime.snapshot().records:
                if predicate(record) and record.status in ("published", "failed", "superseded"):
                    assert record.status == "published", record.error
                    return record
            time.sleep(0.2)
        raise AssertionError("the revision was not published in time")


def _direct(page, launch: Launch, text: str):
    player._direct(page, text)
    return launch.published(lambda r: r.instruction == text)


def _wait_segments(page, count: int) -> None:
    page.wait_for_function("(n) => (window.__iatdnPlayback||[]).filter((e)=>e.kind==='segment').length >= n", arg=count,
                           timeout=PAGE_CEILING_MS)  # fmt: skip


@pytest.mark.skipif(SKIP is not None, reason=SKIP or "")
def test_a_real_scene_plays_gaplessly_repeats_and_survives_a_restart(tmp_path) -> None:
    from playwright.sync_api import sync_playwright

    for sub in ("config", "data", "media", "logs", "edge-temp"):
        (tmp_path / sub).mkdir()
    os.environ["TEMP"] = os.environ["TMP"] = str(tmp_path / "edge-temp")
    port = _free_port()
    launch = Launch(tmp_path, port)
    launch.start()
    evidence: dict = {"port": port}
    with sync_playwright() as p:
        context = p.chromium.launch_persistent_context(str(tmp_path / "profile"), channel="msedge", headless=True,
                                                       viewport={"width": 1280, "height": 800},
                                                       args=["--autoplay-policy=no-user-gesture-required"])  # fmt: skip
        page = context.new_page()
        page.goto(launch.base + "/")
        try:
            player._upload(page, SEED)
            bundles = [launch.published(lambda r: r.kind == "seeded_opening").result.bundle_id]
            player._wait_playing(page, bundles[0])
            bundles += [_direct(page, launch, text).result.bundle_id for text in DIRECTIONS]

            # A whole pass through the four segments, ending in the wrap to the first one.
            _wait_segments(page, len(player._order(page)) + 8)
            joins = player._joins(player._frames(page))
            player._check_joins(joins)
            assert any(j["from"] == bundles[-1] and j["to"] == bundles[0] for j in joins)
            evidence["joins"] = joins

            # Repeat segment: the segment on screen loops; a new direction takes over after the pass.
            page.get_by_test_id("repeat-segment").click()
            looped = page.get_by_test_id("player").get_attribute("data-bundle")
            start = len(player._order(page))
            _wait_segments(page, start + 2)
            assert player._order(page)[start:start + 2] == [looped, looped]
            fresh = _direct(page, launch, WHILE_LOOPING).result.bundle_id
            bundles.append(fresh)
            player._wait_playing(page, fresh)
            order = player._order(page)
            assert order[order.index(fresh) - 1] == looped
            page.get_by_test_id("repeat-scene").click()
            assert [e for e in player._log(page, "stall") if e["position"] > 0.5] == []
            assert player._log(page, "error") == []

            # A restart resumes the whole scene; the next direction continues from the last action's tail.
            launch.stop()
            launch = Launch(tmp_path, port)
            launch.start()
            page.goto(launch.base + "/")
            player._wait_playing(page, bundles[0])
            state = page.evaluate("fetch('/api/state').then((r) => r.json())")
            assert [s["bundle_id"] for s in state["segments"]] == bundles
            record = _direct(page, launch, AFTER_RESTART)
            assert record.conditioning["mode"] == "motion_prefix" and record.conditioning["bundle_id"] == bundles[-1]
            player._wait_playing(page, record.result.bundle_id)
        finally:
            (tmp_path / "seamless-app.json").write_text(json.dumps(evidence, indent=1), encoding="utf-8")
            page.close()
            context.close()
    launch.stop()
