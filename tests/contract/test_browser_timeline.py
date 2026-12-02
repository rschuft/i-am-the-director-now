"""Browser contract of the timeline (post-S13 D7): the built page in headless Microsoft Edge against the real app
and the real :class:`SceneRuntime`, with the synthetic clips and fake services of ``test_browser_player.py``.

Pause and resume (the Pause button and the space bar), Replay and play from any segment, the scene list, the
history of this scene or of every scene, another scene opened in the player, and the scene export: running, done
(the download holds exactly the frames the player shows, bit-identical to the segments), the temporary file
removed after the download, and an export with a missing segment reported plainly.

Skips like ``test_browser_player.py`` (Windows, Edge, Playwright, a built ``web/dist``, FFmpeg).
``IATDN_SHOTS_DIR=<folder>`` saves full-page screenshots of each state; ``IATDN_EVIDENCE_DIR=<folder>`` the
export measurements.
"""

import importlib.util
import json
import os
import shutil
import subprocess
import threading
from pathlib import Path

from i_am_the_director_now.media import export as ex

_spec = importlib.util.spec_from_file_location("browser_player", Path(__file__).with_name("test_browser_player.py"))
player = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(player)

pytestmark = player.pytestmark
edge = player.edge  # the module's headless Edge and synthetic clips (fixtures)
clips = player.clips
expect = player.expect
App = player.App
TIMEOUT, UI_MS = player.TIMEOUT, player.UI_MS
CLIP_FRAMES = player.CLIP_FRAMES
NO_WINDOW = 0x08000000


def _shot(page, name: str) -> None:
    folder = os.environ.get("IATDN_SHOTS_DIR")
    if folder:
        page.wait_for_function("() => document.getAnimations().every((a) => a.playState !== 'running' || "
                               "a.effect?.getTiming().iterations === Infinity)", timeout=UI_MS)  # fmt: skip
        page.screenshot(path=str(Path(folder) / f"d7-{name}.png"), full_page=True)


def _evidence(name: str, data: dict) -> None:
    folder = os.environ.get("IATDN_EVIDENCE_DIR")
    if folder:
        (Path(folder) / f"{name}.json").write_text(json.dumps(data, indent=1), encoding="utf-8")


def _published(app, epoch: int, count: int) -> list[str]:
    """The bundle ids of scene ``epoch``'s first ``count`` published revisions, once they are published."""

    def ready(snap) -> bool:
        return sum(1 for r in snap.records if r.epoch == epoch and r.status == "published") >= count

    snap = app.runtime.wait_until(ready, TIMEOUT)
    records = sorted((r for r in snap.records if r.epoch == epoch and r.status == "published"), key=lambda r: r.revision)
    return [r.result.bundle_id for r in records][:count]


def _scene(page, app, epoch: int, directions: int) -> list[str]:
    """A seeded opening and ``directions`` continuations (each published before the next is sent)."""
    if epoch > 1:
        page.get_by_role("button", name="New scene", exact=True).click()  # W6: was "Add image"
    player._upload(page, f"Scene {epoch} opens.")
    _published(app, epoch, 1)
    for i in range(directions):
        player._direct(page, f"scene {epoch}, direction {i + 1}")
        expect(page.get_by_test_id("direction")).to_have_value("")
        _published(app, epoch, i + 2)
    return _published(app, epoch, directions + 1)


def _two_scenes(page, app) -> tuple[list[str], list[str]]:
    first = _scene(page, app, 1, 1)
    player._wait_playing(page, first[0])
    second = _scene(page, app, 2, 2)
    return first, second


def _blur(page) -> None:
    page.evaluate("() => document.activeElement && document.activeElement.blur()")


def _video_paused(page) -> bool:
    return page.evaluate("() => document.querySelector('[data-testid=scene-video]').paused")


def _frames_pass(page, n: int = 20) -> float:
    """``currentTime`` after ``n`` animation frames (a bounded wait on the page's own frame signal)."""
    return page.evaluate(
        """(n) => new Promise((done) => {
            let left = n;
            const step = () => (--left <= 0 ? done(document.querySelector('[data-testid=scene-video]').currentTime)
                                            : requestAnimationFrame(step));
            requestAnimationFrame(step);
        })""",
        n,
    )


def _open(page, test_id: str) -> None:
    details = page.get_by_test_id(test_id)
    if details.get_attribute("open") is None:
        details.locator("summary").first.click()


def _framemd5(path: Path) -> list[str]:
    out = subprocess.run(
        [str(player.TOOLS.ffmpeg), "-nostdin", "-v", "error", "-i", str(path), "-map", "0:v:0", "-f", "framemd5", "-"],
        capture_output=True, text=True, check=True, creationflags=NO_WINDOW,
    ).stdout  # fmt: skip
    return [line.rsplit(",", 1)[1].strip() for line in out.splitlines() if line and not line.startswith("#")]


def test_pause_play_from_scene_list_history_and_another_scene_on_screen(edge, clips, tmp_path) -> None:
    with App(tmp_path, clips) as app:
        page = edge.new_page()
        page.goto(app.base + "/")
        first, second = _two_scenes(page, app)
        player._wait_playing(page, second[0])
        stage = player._player(page)

        # Pause and resume with the space bar (not while typing), and with the button.
        _blur(page)
        page.keyboard.press("Space")
        expect(page.get_by_test_id("paused-badge")).to_be_visible()
        expect(page.get_by_test_id("pause-toggle")).to_have_text("Play")
        page.wait_for_function("() => document.querySelector('[data-testid=scene-video]').paused", timeout=UI_MS)
        held = _frames_pass(page)
        assert _frames_pass(page) == held  # the picture stands still
        _shot(page, "paused")
        page.get_by_test_id("direction").press("Space")  # typing a space does not resume
        assert _video_paused(page)
        page.get_by_test_id("direction").fill("")
        _blur(page)
        page.keyboard.press("Space")
        expect(page.get_by_test_id("paused-badge")).to_have_count(0)
        page.wait_for_function("() => !document.querySelector('[data-testid=scene-video]').paused", timeout=UI_MS)
        page.get_by_test_id("pause-toggle").click()
        page.wait_for_function("() => document.querySelector('[data-testid=scene-video]').paused", timeout=UI_MS)
        page.get_by_test_id("pause-toggle").click()
        page.wait_for_function("() => !document.querySelector('[data-testid=scene-video]').paused", timeout=UI_MS)
        log = player._log(page)
        assert [e["kind"] for e in log if e["kind"] in ("paused", "resumed")] == ["paused", "resumed"] * 2

        # Play from segment 3, then the scene carries on in order (Repeat scene wraps to segment 1).
        seen = len(player._order(page))
        page.get_by_test_id("play-from-3").click()
        player._wait_playing(page, second[2])
        expect(stage).to_have_attribute("data-position", "3/3")
        expect(page.get_by_test_id("play-from-3")).to_have_attribute("aria-current", "true")
        _shot(page, "play-from-3")
        order = player._wait_order(page, seen + 2)
        assert order[seen : seen + 2] == [second[2], second[0]], order
        page.get_by_test_id("replay").click()
        order = player._wait_order(page, seen + 3)
        assert order[seen + 2] == second[0]

        # The scene list: both scenes, the one being directed marked; the other can be continued (W83: nothing says
        # "view only" any more, and no reason why it cannot be).
        _open(page, "scenes")
        items = page.get_by_test_id("scene-item")
        expect(items).to_have_count(2)
        expect(items.nth(0)).to_have_attribute("data-epoch", "2")
        expect(items.nth(0)).to_contain_text("current")
        expect(items.nth(1)).not_to_contain_text("view only")
        expect(items.nth(1).get_by_test_id("scene-continue-why")).to_have_count(0)
        expect(items.nth(1).get_by_test_id("scene-line")).to_contain_text("2 segments · 0:06")
        _shot(page, "scene-list")

        # History: this scene, then every scene.
        _open(page, "history")
        history = page.get_by_test_id("history")
        expect(history.locator(".history-item")).to_have_count(3)
        expect(history.locator(".history-item").first).to_contain_text("scene 2, direction 2")
        _shot(page, "history-this-scene")
        page.get_by_test_id("history-scope-all").click()
        expect(history.get_by_test_id("history-group")).to_have_count(2)
        expect(history.locator(".history-item")).to_have_count(5)
        _shot(page, "history-all-scenes")

        # Another scene on screen: its own segments in the same player; directions stay with the one being directed
        # until the user continues the one on screen (test_browser_continue.py).
        page.get_by_test_id("scene-open-1").click()
        expect(page.get_by_test_id("other-scene")).to_be_visible()
        expect(page.get_by_test_id("continue-scene")).to_have_text("Continue Scene 1")
        expect(page.get_by_test_id("direction")).to_be_disabled()
        player._wait_playing(page, first[0])
        player._wait_playing(page, first[1])
        expect(stage).to_have_attribute("data-position", "2/2")
        leased = app.runtime.leases.leased()
        assert any(m.startswith(first[1]) for m in leased), leased  # the page holds what it plays
        page.evaluate("() => window.scrollTo(0, 0)")
        _shot(page, "another-scene-on-screen")
        # Play from here in the history of the earlier scene.
        page.get_by_test_id("history-scope-scene").click()
        expect(history.locator(".history-item")).to_have_count(2)
        seen = len(player._order(page))
        history.locator(".history-item").last.get_by_test_id("history-play-from").click()  # its opening
        assert player._wait_order(page, seen + 1)[seen] == first[0]

        expect(page.get_by_test_id("view-current")).to_have_text("Back to Scene 2")
        page.get_by_test_id("view-current").click()
        expect(page.get_by_test_id("other-scene")).to_have_count(0)
        expect(page.get_by_test_id("direction")).to_be_enabled()
        page.wait_for_function(  # the current scene plays again, from where it was
            "(ids) => ids.includes(document.querySelector('[data-testid=player]').dataset.bundle)", arg=second,
            timeout=UI_MS)  # fmt: skip
        player._quiet_log(page)
        page.close()


def test_export_running_done_downloaded_and_with_a_missing_segment(edge, clips, tmp_path) -> None:
    downloads = tmp_path / "downloads"
    downloads.mkdir()
    with App(tmp_path, clips) as app:
        page = edge.new_page()
        page.goto(app.base + "/")
        first, second = _two_scenes(page, app)
        player._wait_playing(page, second[0])

        # Export the current scene; hold the join so the running state can be seen.
        exports = app.app.state.exports
        gate = threading.Event()
        exports.on_start = lambda job: gate.wait(TIMEOUT)
        page.get_by_test_id("export-start").click()
        report = page.get_by_test_id("export")
        expect(report).to_have_attribute("data-state", "running")
        expect(page.get_by_test_id("export-text")).to_have_text(
            f"Exporting Scene 2: joining 3 segments ({3 * CLIP_FRAMES} frames)…")
        expect(page.get_by_test_id("export-start")).to_be_disabled()
        _shot(page, "export-running")
        gate.set()
        expect(report).to_have_attribute("data-state", "done", timeout=UI_MS)
        text = page.get_by_test_id("export-text").inner_text()
        assert text.startswith(f"Scene 2 is ready: 3 segments, {3 * CLIP_FRAMES} frames (0:09 at 24 FPS"), text
        assert "video copied, not re-encoded" in text
        _shot(page, "export-done")
        job = next(j for j in exports._jobs.values() if j.state == "done")
        on_disk = job.path
        assert on_disk.is_file() and on_disk.parent.name == ex.EXPORT_DIR

        with page.expect_download(timeout=UI_MS) as info:
            page.get_by_test_id("export-download").click()
        download = info.value
        assert download.suggested_filename == "scene-2.mp4"
        saved = downloads / "scene-2.mp4"
        download.save_as(str(saved))
        streams = ex.probe_streams(player.TOOLS, saved, downloads)
        expected = sum(seg["frames"] for seg in page.evaluate(
            "() => fetch('/api/state').then((r) => r.json()).then((s) => s.segments)"))  # fmt: skip
        assert streams.video_packets == expected == 3 * CLIP_FRAMES  # export frames == player frames
        rendered = [Path(app.media.published_root / b / "action.mp4") for b in second]
        assert _framemd5(saved) == [h for clip in rendered for h in _framemd5(clip)]  # bit-identical, in order
        expect(report).to_have_attribute("data-state", "downloaded", timeout=UI_MS)
        assert not on_disk.exists()  # the temporary file went with the download
        expect(page.get_by_test_id("export-text")).to_have_text("Scene 2 was downloaded; the temporary file was removed.")

        # An earlier scene loses a segment's video (as the reclaimer would, once nothing holds it).
        gone = first[1]
        assert not any(m.startswith(gone) for m in app.runtime.leases.leased())
        shutil.rmtree(app.media.published_root / gone)
        _open(page, "scenes")
        page.get_by_test_id("scene-open-1").click()
        expect(page.get_by_test_id("view-missing")).to_contain_text("1 segment is missing")
        revision = next(r.revision for r in app.runtime.snapshot().records if r.result.bundle_id == gone)
        expect(page.get_by_test_id("view-missing")).to_contain_text(f"#{revision}")
        player._wait_playing(page, first[0])
        expect(player._player(page)).to_have_attribute("data-position", "1/1")
        page.get_by_test_id("export-start").click()
        expect(report).to_have_attribute("data-state", "done", timeout=UI_MS)
        expect(page.get_by_test_id("export-missing")).to_contain_text("1 segment is missing")
        expect(page.get_by_test_id("export-missing")).to_contain_text("The export joins the 1 segment that remains.")
        expect(page.get_by_test_id("export-text")).to_contain_text(f"1 segment, {CLIP_FRAMES} frames")
        page.evaluate("() => window.scrollTo(0, 0)")
        _shot(page, "export-missing")
        view = next(j for j in exports._jobs.values() if j.state == "done").view()
        assert view["frames"] == view["expected_frames"] == CLIP_FRAMES and [m["bundle_id"] for m in view["missing"]] == [gone]
        _evidence("d7-browser-export", {"current_scene": {"segments": len(second), "player_frames": expected,
                                                          "exported_frames": streams.video_packets,
                                                          "bit_identical": True},
                                        "earlier_scene_missing": view})  # fmt: skip
        player._quiet_log(page)
        page.close()
