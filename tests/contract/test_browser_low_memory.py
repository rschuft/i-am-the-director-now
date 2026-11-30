"""Browser contract of a PC with little memory (post-S13 W59, ADR 0030), in headless Microsoft Edge.

The user's tasks. (a) Settings > Models > Video: "my PC is short of memory; which video model loads here, what does it
cost, and how do I get it?" (b) Beside the direction box: "why is the director off, what happens to my words, and can I
turn it on?"

The app is the real one (real SceneRuntime, API and built ``web/dist``) with the fake services of
``test_browser_player.py``; the computer's memory is injected (``runtime.host_memory``), the small PC's director is the
real deferred port around a fake service that counts its starts, and the models are real selections of tiny synthetic
files. Nothing is downloaded: the download question is asked and answered No. The starting picture is drawn here (a
lamp on a table), never a photo. Skips like ``test_browser_player.py``.
``IATDN_SHOTS_DIR=<folder>`` saves screenshots of every state.
"""

import importlib.util
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

_spec = importlib.util.spec_from_file_location("browser_models_video",
                                               Path(__file__).with_name("test_browser_models_video.py"))  # fmt: skip
video_tests = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(video_tests)
models_tests = video_tests.models_tests
player = video_tests.player

from i_am_the_director_now import host_memory  # noqa: E402
from i_am_the_director_now.application.runtime_ports import PlannedDirector, ServiceDirector  # noqa: E402

pytestmark = player.pytestmark
edge = player.edge
clips = player.clips
lora_structures = video_tests.lora_structures
expect = player.expect
TIMEOUT, UI_MS = player.TIMEOUT, player.UI_MS
KEY = "iatdn.director"
REPO = Path(__file__).resolve().parents[2]
OFF_NOTE, ON_NOTE = host_memory.director_notes(host_memory.Memory(31.7, 18.0, 13.0, 50.0))

# Every state the director's switches were shown in, from the page's first render on.
WATCH = """
window.__switches = [];
const note = () => document.querySelectorAll('[data-testid$=director-switch]').forEach((s) =>
  window.__switches.push(s.getAttribute('aria-checked')));
new MutationObserver(note).observe(document, {subtree: true, childList: true, attributes: true});
"""
BLOCKED = "Object.defineProperty(window, 'localStorage', {get() { throw new DOMException('blocked', 'SecurityError'); }});"


def memory(total: float) -> host_memory.Memory:
    return host_memory.Memory(total_gib=total, avail_gib=total - 14.0, commit_gib=14.0, commit_limit_gib=total + 20.0)


def _shot(page, name: str) -> None:
    folder = os.environ.get("IATDN_SHOTS_DIR")
    if folder:
        page.wait_for_function("() => document.getAnimations().every((a) => a.playState !== 'running' || "
                               "a.effect?.getTiming().iterations === Infinity)", timeout=UI_MS)  # fmt: skip
        page.screenshot(path=str(Path(folder) / f"w59-{name}.png"))


class App(player.App):
    """The player's app on a PC with ``total`` GiB of RAM. Below the threshold its director is the real deferred port:
    ``starts`` counts how often it was loaded."""

    def __init__(self, root: Path, clips_: list[Path], total: float) -> None:
        super().__init__(root, clips_)
        self.total = total
        self.starts = 0

    def _factory(self, settings):  # noqa: ANN001, ANN202
        runtime = super()._factory(settings)
        runtime.host_memory = lambda: memory(self.total)
        if host_memory.director_starts_off(memory(self.total)):
            fake = runtime.director
            prompts = SimpleNamespace(current=lambda: SimpleNamespace(sha256=fake.current_prompt_sha()))
            selection = SimpleNamespace(bundle_id=fake.bundle_id, picks={}, slots=(), to_json=lambda: {})
            port = ServiceDirector(None, prompts, planned=PlannedDirector(selection))
            port.splits_directions = False

            def start():  # noqa: ANN202
                self.starts += 1
                return SimpleNamespace(director=fake, prompts=prompts, selection=selection, fallback_reason=None,
                                       close=lambda: None, status=fake.status)  # fmt: skip

            runtime.director = port
            runtime.director_deferred, runtime.start_director = True, start
            port.start_on_demand = runtime.start_deferred_director
        return runtime


def _new_page(edge, script: str = WATCH):  # noqa: ANN001, ANN202
    page = edge.new_page()
    page.set_viewport_size({"width": 1280, "height": 900})
    page.add_init_script(script)
    return page


def _picture(folder: Path) -> Path:
    """The starting picture: a lamp on a table, drawn here."""
    from PIL import Image, ImageDraw

    path = folder / "lamp.png"
    if not path.is_file():
        image = Image.new("RGB", (1152, 672), (58, 78, 104))
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 470, 1152, 672), fill=(112, 74, 46))
        draw.rectangle((560, 300, 592, 480), fill=(210, 200, 180))
        draw.polygon([(480, 310), (672, 310), (620, 170), (532, 170)], fill=(236, 190, 92))
        image.save(path)
    return path


def _upload(page, folder: Path, prompt: str | None = None) -> None:  # noqa: ANN001
    page.get_by_test_id("seed-file").set_input_files(str(_picture(folder)))
    if prompt is not None:
        page.get_by_test_id("seed-prompt").fill(prompt)
    page.get_by_test_id("seed-start").click()


def _stored(page) -> str | None:  # noqa: ANN001
    return page.evaluate(f"localStorage.getItem('{KEY}')")


def test_a_large_pc_shows_nothing_new(edge, clips, tmp_path) -> None:  # noqa: ANN001
    with App(tmp_path, clips, 61.6) as app:
        page = _new_page(edge)
        page.goto(app.base + "/")
        expect(page.get_by_test_id("seed-director-switch")).to_have_attribute("aria-checked", "true")
        expect(page.get_by_test_id("director-note")).to_have_count(0)
        page.get_by_test_id("seed-start").scroll_into_view_if_needed()
        _shot(page, "01-large-start")
        _upload(page, tmp_path)
        expect(page.get_by_test_id("director-switch")).to_have_attribute("aria-checked", "true")
        expect(page.get_by_test_id("director-note")).to_have_count(0)
        assert set(page.evaluate("window.__switches")) == {"true"} and _stored(page) is None
        _shot(page, "02-large-direction-bar")
        page.close()


def test_an_extremely_small_pc_starts_with_the_director_off_and_keeps_the_users_choice(edge, clips, tmp_path) -> None:
    with App(tmp_path, clips, 31.7) as app:
        page = _new_page(edge)
        page.goto(app.base + "/")
        # No stored choice: off in the starting image's panel, why beside it, nothing stored.
        switch = page.get_by_test_id("seed-director-switch")
        expect(switch).to_have_attribute("aria-checked", "false")
        expect(page.get_by_test_id("director-note")).to_have_text(OFF_NOTE)
        page.get_by_test_id("seed-start").scroll_into_view_if_needed()
        _shot(page, "10-small-start-off")
        _upload(page, tmp_path, "she waves")
        opening = app.record(lambda r: r.kind == "seeded_opening")
        app.published(opening.revision)
        # The direction bar agrees; the opening went as typed and the director was never loaded.
        switch = page.get_by_test_id("director-switch")
        expect(switch).to_have_attribute("aria-checked", "false")
        expect(page.get_by_test_id("director-note")).to_have_text(OFF_NOTE)
        expect(page.get_by_test_id("director-note")).to_be_in_viewport(ratio=0.99)
        expect(page.get_by_test_id("direction")).to_have_attribute("placeholder", "Your LTX prompt, sent exactly as typed…")
        _shot(page, "11-small-direction-bar-off")
        player._direct(page, "she smiles")
        typed = app.record(lambda r: r.instruction == "she smiles")
        app.published(typed.revision)
        record = app.record(lambda r: r.revision == typed.revision)
        assert record.resolved_prompt == "she smiles" and app.starts == 0
        assert set(page.evaluate("window.__switches")) == {"false"} and _stored(page) is None

        # A redo's own switch starts as the page's.
        player_open = page.get_by_test_id("history")
        player_open.locator("summary").first.click()
        page.locator("[data-testid=redo-open]").first.click()
        expect(page.get_by_test_id("redo-director")).to_have_attribute("aria-checked", "false")
        page.get_by_role("button", name="Cancel").first.click()

        # On (never blocked): stored, kept over a reload, and its first use loads the director.
        switch.click()
        expect(switch).to_have_attribute("aria-checked", "true")
        expect(page.get_by_test_id("director-note")).to_have_text(ON_NOTE)
        assert _stored(page) == "on"
        page.reload()
        expect(page.get_by_test_id("director-switch")).to_have_attribute("aria-checked", "true")
        expect(page.get_by_test_id("director-note")).to_have_text(ON_NOTE)
        assert set(page.evaluate("window.__switches")) == {"true"} and app.starts == 0
        _shot(page, "12-small-on-after-reload")
        player._direct(page, "she nods")
        directed = app.record(lambda r: r.instruction == "she nods")
        app.published(directed.revision)
        record = app.record(lambda r: r.revision == directed.revision)
        assert record.resolved_prompt == "Test prompt for: she nods." and app.starts == 1

        # Off again: stored, kept over a reload; the user's own choice needs no explanation.
        page.get_by_test_id("director-switch").click()
        expect(page.get_by_test_id("director-note")).to_have_count(0)
        assert _stored(page) == "off"
        page.reload()
        expect(page.get_by_test_id("director-switch")).to_have_attribute("aria-checked", "false")
        expect(page.get_by_test_id("director-note")).to_have_count(0)
        assert set(page.evaluate("window.__switches")) == {"false"}
        _shot(page, "13-small-off-after-reload")
        page.close()


def test_the_switch_waits_for_the_server_and_never_flips(edge, clips, tmp_path) -> None:  # noqa: ANN001
    """Without a stored choice nothing that uses the switch shows, so nothing can be sent, until the server answered; a
    failed answer is asked for again. A stored choice does not wait."""
    with App(tmp_path, clips, 31.7) as app:
        page = _new_page(edge)
        held: list = []
        page.route("**/api/page-rules", lambda route: held.append(route))
        with page.expect_request("**/api/page-rules"):
            page.goto(app.base + "/")
        expect(page.get_by_test_id("status")).to_be_visible()
        with page.expect_response("**/api/state"):  # the page knows the app's state, but not the switch's default yet
            page.evaluate("fetch('/api/state')")
        expect(page.get_by_test_id("seed-start")).to_have_count(0)
        expect(page.locator("[data-testid$=director-switch]")).to_have_count(0)
        held[0].abort()  # it fails: asked again at the server's next state, here a new scene's
        page.unroute("**/api/page-rules")
        app.published(app.runtime.submit_seed(_picture(tmp_path), None))
        expect(page.get_by_test_id("director-switch")).to_have_attribute("aria-checked", "false")
        assert set(page.evaluate("window.__switches")) == {"false"}
        page.close()

        stored = _new_page(edge)
        stored.add_init_script(f"localStorage.setItem('{KEY}', 'on');")
        waiting: list = []
        stored.route("**/api/page-rules", lambda route: waiting.append(route))
        stored.goto(app.base + "/")
        expect(stored.get_by_test_id("director-switch")).to_have_attribute("aria-checked", "true")
        for route in waiting:
            route.continue_()
        expect(stored.get_by_test_id("director-note")).to_have_text(ON_NOTE)
        assert set(stored.evaluate("window.__switches")) == {"true"}
        stored.evaluate(f"localStorage.removeItem('{KEY}')")
        stored.close()


def test_blocked_site_data_uses_the_servers_default(edge, clips, tmp_path) -> None:  # noqa: ANN001
    with App(tmp_path, clips, 31.7) as app:
        page = _new_page(edge, WATCH + BLOCKED)
        page.goto(app.base + "/")
        switch = page.get_by_test_id("seed-director-switch")
        expect(switch).to_have_attribute("aria-checked", "false")
        expect(page.get_by_test_id("director-note")).to_have_text(OFF_NOTE)
        switch.click()  # it applies to this page, also after the panel gives way to the direction bar
        expect(switch).to_have_attribute("aria-checked", "true")
        _upload(page, tmp_path)
        expect(page.get_by_test_id("director-switch")).to_have_attribute("aria-checked", "true")
        page.close()


# --- Settings > Models > Video ------------------------------------------------------------------------------------------


class ModelsApp(video_tests.App):
    """Settings > Models over real selections, on a PC with ``total`` GiB of RAM. ``four_bit``: whether the user has a
    4-bit file; without one the optional download (with the repository's own lock) is offered."""

    def __init__(self, root: Path, clips_: list[Path], total: float, *, four_bit: bool) -> None:
        super().__init__(root, clips_)
        self.total = total
        if not four_bit:
            (self.site.slot("transformer") / video_tests.STURGEON).unlink()
        lock = self.site.settings.models_lock_file
        lock.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO / lock.relative_to(self.site.settings.repo_root), lock)

    def _factory(self, settings):  # noqa: ANN001, ANN202
        from i_am_the_director_now.models.downloads import ModelDownloads

        runtime = super()._factory(settings)
        runtime.host_memory = lambda: memory(self.total)

        def never(*_a, **_k):  # noqa: ANN002, ANN003, ANN202
            raise AssertionError("nothing is downloaded here")

        runtime.downloads = ModelDownloads(self.site.settings, spawn=never, access=never)
        return runtime


def test_a_low_memory_pc_is_recommended_the_4_bit_model_and_asked_before_its_download(
        edge, clips, tmp_path, lora_structures) -> None:  # noqa: ANN001
    with ModelsApp(tmp_path, clips, 40.0, four_bit=False) as app:
        page = _new_page(edge)
        page.goto(app.base + "/")
        expect(page.get_by_test_id("seed-director-switch")).to_have_attribute("aria-checked", "true")  # above 39.4
        section = models_tests._open_models(page)
        box = section.get_by_test_id("video-recommendation")
        expect(box).to_contain_text("This PC has 40 GB of memory. The 4-bit video model needs 24 GB available to load, "
                                    "instead of 30 GB. Videos made with it look different and take longer to make.")
        expect(section.get_by_test_id("video-recommendation-pick")).to_have_count(0)
        download = section.get_by_role("button", name="Download (")
        expect(download).to_have_count(1)
        expect(box.get_by_role("button", name="Download (")).to_be_in_viewport(ratio=0.99)
        _shot(page, "20-low-memory-recommendation")
        download.click()
        gate = page.get_by_test_id("models-gate")
        expect(gate).to_be_visible()
        expect(gate).to_contain_text("LTX-2.5 NVFP4 transformer (4-bit, optional)")
        _shot(page, "21-low-memory-download-question")
        gate.get_by_test_id("models-question-cancel").click()
        expect(gate).to_have_count(0)
        expect(box).to_be_visible()
        assert app.runtime.downloads.view() is None and "transformer" not in app.runtime.model_picks()
        page.close()


def test_the_recommended_4_bit_file_is_picked_by_a_click_only(edge, clips, tmp_path, lora_structures) -> None:  # noqa: ANN001
    with ModelsApp(tmp_path, clips, 31.7, four_bit=True) as app:
        page = _new_page(edge)
        page.goto(app.base + "/")
        section = models_tests._open_models(page)
        box = section.get_by_test_id("video-recommendation")
        expect(box).to_contain_text("Even the 4-bit model may need other programs closed first.")
        expect(section.get_by_test_id("video-model-file-picker")).to_have_value("")  # automatic: nothing picked
        pick = section.get_by_test_id("video-recommendation-pick")
        expect(pick).to_have_text("Use Sturgeon-nvfp4")
        _shot(page, "22-small-recommended-pick")
        pick.focus()
        page.keyboard.press("Enter")
        expect(section.get_by_test_id("video-model-file-saved")).to_have_text("Saved · used from the next scene")
        expect(section.get_by_test_id("video-model-file-picker")).to_have_value(video_tests.STURGEON)
        expect(section.get_by_test_id("video-model-file-picker")).to_be_focused()  # the button went: the list it changed
        expect(box).to_have_count(0)
        assert app.runtime.model_picks()["transformer"] == video_tests.STURGEON
        _shot(page, "23-small-picked")
        page.close()


def test_a_large_pc_is_recommended_nothing_in_settings(edge, clips, tmp_path, lora_structures) -> None:  # noqa: ANN001
    with ModelsApp(tmp_path, clips, 61.6, four_bit=False) as app:
        page = _new_page(edge)
        page.goto(app.base + "/")
        section = models_tests._open_models(page)
        expect(section.get_by_role("button", name="Download (")).to_have_count(1)  # the optional download as before
        expect(section.get_by_test_id("video-recommendation")).to_have_count(0)
        _shot(page, "03-large-video-settings")
        page.close()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
