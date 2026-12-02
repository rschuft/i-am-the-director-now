"""Browser contract (W78): the real page works under its Content-Security-Policy and reports no violation.

The built page in headless Microsoft Edge against the real app (``test_browser_player.py``'s rig: real runtime, real
playable clips, fake director and renderer). One walk through what the page loads: the page and its policy header, the
icon, a picture chosen for upload and its preview (a ``blob:`` address), the upload, the player playing the opening and
then the scene of two segments (its Media Source timeline is a ``blob:`` address too), the History, and the scene's
export downloaded; screenshots at desktop and phone width. Every page of every browser test reports a violation
(``test_browser_player.py`` ``CSP_WATCH``, ``tests/contract/conftest.py``), so the storyboard's pictures
(``test_browser_storyboard.py``) and the Cast window's videos (``test_browser_training.py``) are checked where they are
shown. The meaning of each directive: ``tests/unit/test_page_csp.py``.

Skips like ``test_browser_player.py``. ``IATDN_SHOTS_DIR=<folder>`` saves the screenshots.
"""

import importlib.util
import os
from pathlib import Path

_spec = importlib.util.spec_from_file_location("browser_player", Path(__file__).with_name("test_browser_player.py"))
player = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(player)

pytestmark = player.pytestmark
edge = player.edge
clips = player.clips
expect = player.expect
App = player.App
TIMEOUT, UI_MS = player.TIMEOUT, player.UI_MS


def _published(app, count: int) -> list[str]:  # noqa: ANN001
    snap = app.runtime.wait_until(lambda s: sum(r.status == "published" for r in s.records) >= count, TIMEOUT)
    return [r.result.bundle_id for r in sorted(snap.records, key=lambda r: r.revision) if r.status == "published"]


def _settled(page) -> None:  # noqa: ANN001
    page.wait_for_function("() => document.getAnimations().every((a) => a.playState !== 'running' || "
                           "a.effect?.getTiming().iterations === Infinity)", timeout=UI_MS)  # fmt: skip


def _shot(page, name: str) -> None:  # noqa: ANN001
    folder = os.environ.get("IATDN_SHOTS_DIR")
    if folder:
        _settled(page)
        page.screenshot(path=str(Path(folder) / f"w78-csp-{name}.png"))


def _open(page, test_id: str) -> None:  # noqa: ANN001
    details = page.get_by_test_id(test_id)
    if details.get_attribute("open") is None:
        details.locator("summary").first.click()


def test_the_page_works_under_its_policy_with_no_violation(edge, clips, tmp_path) -> None:  # noqa: ANN001
    violations = edge.csp_violations
    before = len(violations)
    downloads = tmp_path / "downloads"
    downloads.mkdir()
    with App(tmp_path / "app", clips) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": 1280, "height": 900})
        response = page.goto(app.base + "/")
        policy = response.headers["content-security-policy"]
        assert "default-src 'none'" in policy and "'unsafe-inline'" not in policy and "'unsafe-eval'" not in policy

        # The icon the page names, as the browser loads a picture.
        icon = page.evaluate("""() => new Promise((done) => {
            const img = new Image(); img.onload = () => done(img.naturalWidth); img.onerror = () => done(-1);
            img.src = document.querySelector("link[rel=icon]").href; })""")  # fmt: skip
        assert icon > 0

        # A picture chosen for the opening: its preview is a blob: address, shown.
        page.get_by_test_id("seed-file").set_input_files(str(player.IMAGE))
        preview = page.locator(".seed-frame-stage img")
        expect(preview).to_have_js_property("complete", True)
        assert preview.get_attribute("src").startswith("blob:")
        assert preview.evaluate("(img) => img.naturalWidth") > 0
        _shot(page, "preview-1280")

        # The upload and the opening, played (the player's timeline is a blob: address).
        page.get_by_test_id("seed-prompt").fill("She looks up from the table.")
        page.get_by_test_id("seed-start").click()
        first = _published(app, 1)
        player._wait_playing(page, first[0])
        assert page.evaluate("document.querySelector('[data-testid=scene-video]').src").startswith("blob:")

        # A second segment: the scene plays both.
        player._direct(page, "She stands and walks to the window.")
        scene = _published(app, 2)
        seen = len(player._order(page))
        player._wait_playing(page, scene[1])
        assert player._wait_order(page, seen + 1)[-1] in scene

        # The History of the scene.
        _open(page, "history")
        expect(page.get_by_test_id("history").locator(".history-item")).to_have_count(2)
        _shot(page, "scene-1280")

        # The scene's export, downloaded.
        page.get_by_test_id("export-start").click()
        expect(page.get_by_test_id("export")).to_have_attribute("data-state", "done", timeout=UI_MS)
        with page.expect_download(timeout=UI_MS) as info:
            page.get_by_test_id("export-download").click()
        saved = downloads / info.value.suggested_filename
        info.value.save_as(str(saved))
        assert saved.stat().st_size > 0

        # The phone width: the same page, nothing wider than the screen.
        page.set_viewport_size({"width": 390, "height": 844})
        page.evaluate("() => window.scrollTo(0, 0)")
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
        _shot(page, "scene-390")
        player._quiet_log(page)
        page.close()
    assert violations[before:] == []
