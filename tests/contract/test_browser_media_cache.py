"""Browser contract (post-S13 MC1): a cached segment of an earlier state never plays in a later one.

The Owner's report: after his database and media were reset, the page played segments of earlier scenes. The cause
(BLEED1): the media URLs were ``/media/e0001-r000001-opening/action.fmp4`` and the like, marked ``immutable`` for a
year, while those ids are unique only within one database and media tree; a fresh state starts at ``e0001-r000001``
again, so the browser played its cached copy of the earlier state's segment under the same URL without asking.

Here the real app (real uvicorn, the real :class:`SceneRuntime`, real bundle publishing and the real fragmented-MP4
remux; fake director and renderer) runs twice on the same loopback port, each time on a fresh state (state root A,
then state root B: its own database and media tree), and one headless Edge profile (persistent, closed and launched
again between the two, like the Owner's browser) plays each state's opening. The renders are the bar-coded clips of
``test_export_ffmpeg.py`` (clip ``k`` frame ``n`` shows ``1000 * k + n``): state A renders clip 1, state B clip 2.
The picture on screen is read back from the ``<video>`` element (drawn into a canvas), so the test sees exactly what
the Owner sees: in state B it must be clip 2, whatever Edge cached in state A.

Skips like the other browser contracts (Windows, Edge, Playwright, ``web/dist``, FFmpeg).
``IATDN_EVIDENCE_DIR=<folder>`` saves what each state served and showed.
"""

import contextlib
import importlib.util
import os
from pathlib import Path

import pytest

_here = Path(__file__).parent


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"mc1_{name}", _here / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ffx = _load("test_export_ffmpeg")  # the bar-coded clips
player = _load("test_browser_player")  # the real app under uvicorn with fake director and renderer, Edge helpers

pytestmark = player.pytestmark
FRAMES = player.CLIP_FRAMES

# The clip on screen: the <video> frame drawn into a canvas, the bar code read along its middle row (white bar = 1).
_READ_CODE = f"""() => {{
    const v = document.querySelector('[data-testid=player] video');
    if (!v || v.readyState < 2 || v.currentTime <= 0.1 || !v.videoWidth) return null;
    const c = document.createElement('canvas');
    c.width = v.videoWidth; c.height = v.videoHeight;
    const g = c.getContext('2d', {{ willReadFrequently: true }});
    g.drawImage(v, 0, 0);
    const row = g.getImageData(0, Math.floor(c.height / 2), c.width, 1).data;
    let value = 0;
    for (let b = 0; b < {ffx.BITS}; b += 1) {{
        const x = Math.floor((b + 0.5) * c.width / {ffx.BITS});
        value = value * 2 + (row[4 * x] > 128 ? 1 : 0);
    }}
    return value;
}}"""


@pytest.fixture(scope="module")
def coded(tmp_path_factory) -> list[Path]:
    root = tmp_path_factory.mktemp("coded")
    return [ffx._clip(root / f"clip{k}.mp4", k, FRAMES).path for k in (1, 2)]  # noqa: SLF001


@contextlib.contextmanager
def _edge(profile: Path, temp: Path):
    """One headless Edge on ``profile`` (kept between launches: its HTTP cache too); Playwright's temp files in
    ``temp``. Every Edge process of the launch is gone when it ends."""
    temp.mkdir(parents=True, exist_ok=True)
    saved = {k: os.environ.get(k) for k in ("TEMP", "TMP")}
    os.environ["TEMP"] = os.environ["TMP"] = str(temp)  # the driver and Edge inherit it
    playwright = player.sync_playwright().start()
    try:
        try:
            context = playwright.chromium.launch_persistent_context(
                str(profile), channel="msedge", headless=True, viewport={"width": 1280, "height": 800},
                args=["--autoplay-policy=no-user-gesture-required"],
            )  # fmt: skip
        except player.PlaywrightError as exc:
            pytest.skip(f"system Microsoft Edge could not be launched: {str(exc).splitlines()[0]}")
        player._watch_csp(context)  # noqa: SLF001 - W78: its pages report policy violations
        try:
            yield context
        finally:
            context.close()
    finally:
        playwright.stop()
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    assert player._edge_processes(str(profile)) == [], "an Edge process of this test outlived it"  # noqa: SLF001


def _clip_on_screen(page) -> int:
    """The bar-coded clip the player shows (``k`` of clip ``k``), once a frame of it is on screen."""
    handle = page.wait_for_function(_READ_CODE, timeout=player.UI_MS)
    return int(handle.json_value()) // 1000


def test_a_fresh_state_on_the_same_port_plays_its_own_segment_not_the_earlier_states_cached_one(coded, tmp_path) -> None:
    port = player._free_port()  # noqa: SLF001 - one origin for both states, as the Owner's app always has
    profile = tmp_path / "edge-profile"
    seen: dict[str, dict] = {}
    for name, clip in (("A", coded[0]), ("B", coded[1])):
        with player.App(tmp_path / f"state-{name}", [clip], persistent=True, port=port) as app, \
                _edge(profile, tmp_path / f"edge-temp-{name}") as context:  # fmt: skip
            page = context.new_page()
            page.goto(app.base + "/")
            player._upload(page, "He opens the scene.")  # noqa: SLF001
            opening = app.record(lambda r: r.kind == "seeded_opening")
            bundle = app.published(opening.revision)
            player._wait_playing(page, bundle)  # noqa: SLF001
            state = page.evaluate("fetch('/api/state').then((r) => r.json())")
            stream_url = next(s["stream_url"] for s in state["segments"] if s["bundle_id"] == bundle)
            served = [path for _, path, _ in app.throttle.requests if path == stream_url]
            seen[name] = {"bundle": bundle, "stream_url": stream_url, "server_served_stream": len(served),
                          "clip_on_screen": _clip_on_screen(page)}  # fmt: skip
            player._quiet_log(page)  # noqa: SLF001
            page.close()
            assert context.csp_violations == [], context.csp_violations  # W78: none under the page's policy
    player._evidence("mc1-media-cache", seen)  # noqa: SLF001

    # The precondition of the Owner's case: both fresh states give their first segment the same id.
    assert seen["A"]["bundle"] == seen["B"]["bundle"], seen
    assert seen["A"]["clip_on_screen"] == 1, seen
    # State B plays its own render, never the copy Edge kept of state A's segment.
    assert seen["B"]["clip_on_screen"] == 2, seen
    assert seen["A"]["stream_url"] != seen["B"]["stream_url"], seen  # different bytes, different URL
