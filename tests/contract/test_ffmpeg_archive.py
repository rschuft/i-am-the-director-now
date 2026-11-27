"""W17, opt-in: setup's FFmpeg download over the real pinned archive, served from a local file (no network).

``IATDN_TEST_FFMPEG_ARCHIVE`` names a copy of the pinned archive (``components.lock.toml`` ``[ffmpeg]`` ``archive_url``,
``archive_bytes``, ``archive_sha256``); it is served by a local HTTP server and the real ``media/ffmpeg_setup.py``
downloads it, verifies it, takes the two binaries out, verifies them against the pins and then runs only them (their
real ``-version`` and ``-encoders``, windowless). Skipped without the variable.
"""

from __future__ import annotations

import functools
import http.server
import os
import threading
import tomllib
from pathlib import Path

import pytest

from i_am_the_director_now.media import ffmpeg_setup as setup

REPO = Path(__file__).resolve().parents[2]
ARCHIVE = os.environ.get("IATDN_TEST_FFMPEG_ARCHIVE")

pytestmark = pytest.mark.skipif(not ARCHIVE, reason="IATDN_TEST_FFMPEG_ARCHIVE names no copy of the pinned archive")


@pytest.fixture
def served():
    folder = Path(ARCHIVE).parent
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(folder))
    handler.log_message = lambda *a, **k: None  # type: ignore[attr-defined]
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}/{Path(ARCHIVE).name}"
    server.shutdown()
    server.server_close()


def test_the_pinned_archive_downloads_verifies_and_installs_only_the_verified_binaries(tmp_path, served) -> None:
    pin = dict(tomllib.loads((REPO / "components.lock.toml").read_text(encoding="utf-8"))["ffmpeg"])
    assert Path(ARCHIVE).stat().st_size == pin["archive_bytes"]
    pin.update(archive_url=served, default_dir=str(tmp_path / "nowhere"))  # nothing found: it must download
    ran: list[str] = []

    def run(args):  # noqa: ANN001, ANN202
        ran.append(args[0])
        return setup.run_tool(args)

    repo = tmp_path / "repo"
    record = setup.resolve(repo, pin, run=run, which=lambda name: None)
    target = repo / ".local" / "tools" / "ffmpeg"
    assert record["source"] == "downloaded" and record["matches_pinned"] is True, record
    assert record["version_line"].startswith(f"ffmpeg version {pin['version']}")
    assert record["ffmpeg_sha256"] == pin["ffmpeg_sha256"] and record["ffprobe_sha256"] == pin["ffprobe_sha256"]
    assert sorted(p.name for p in target.rglob("*") if p.is_file()) == ["LICENSE", "ffmpeg.exe", "ffprobe.exe"]
    assert set(ran) == {str(target / "bin" / "ffmpeg.exe")}
    assert not list(target.parent.glob(".ffmpeg-staging-*"))
