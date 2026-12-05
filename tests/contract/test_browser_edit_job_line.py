"""Browser contract for #88: an end-picture edit's status line states the current fact, in headless Microsoft Edge.

The user's task: "I asked the image model for the next new scene's end picture; is it made, and can I use it?" The edit
panel shows the edit's status line while the picture is being made and the picture with Redo and Use once it is made:
never both for the same edit. The picture reaches the panel by two ways, the place the server keeps it in (read again
on ``pictures.changed``) and the edit's own job (read every 300 ms); whichever comes first, the line goes when the
edit's picture shows. A Redo's line stays beside the earlier picture while the Redo runs (that is the current fact).

The app is ``test_browser_seed_cast_pictures.py``'s (the real runtime and API with a fake image editor that writes a
real picture at once: the image model's early load never starts, no video worker is ready). The page's polls of the
edit's job are held until the page has read the place with the edit's picture, so the place always comes first; an
observer in the page records every moment the line and the same edit's picture show together. At 1280 and 390 px.
``IATDN_SHOTS_DIR=<folder>`` saves the screenshots.
"""

import importlib.util
import os
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from i_am_the_director_now.application import runtime_keyframes

HERE = Path(__file__).resolve().parent


def _load(name: str, path: Path):  # noqa: ANN202
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


pictures = _load("browser_seed_cast_pictures", HERE / "test_browser_seed_cast_pictures.py")
player = pictures.player
pytestmark = player.pytestmark
edge = player.edge
clips = player.clips
expect = player.expect
UI_MS = player.UI_MS
ENDS_ON = "she stands beside the table, facing the camera"

# The page's own view: each edit's seed (its picture carries it), the seeds of the place's pictures it read, and every
# moment the edit's status line showed beside the picture that edit made.
WATCH = """
window.__edits = [];
window.__placed = [];
window.__both = [];
const realFetch = window.fetch.bind(window);
window.fetch = async (input, init) => {
  const response = await realFetch(input, init);
  const path = String(input).split("?")[0];
  if (path === "/api/keyframes/edit" && response.ok) {
    window.__edits.push(String((await response.clone().json()).seed));
  } else if (path === "/api/keyframes/place" && response.ok) {
    const result = (await response.clone().json()).result;
    if (result) window.__placed.push(String(result.made.seed));
  }
  return response;
};
new MutationObserver(() => {
  const line = document.querySelector('[data-testid="seed-keyframe-job"]');
  const picture = document.querySelector('[data-testid="seed-keyframe-result"]');
  const latest = window.__edits[window.__edits.length - 1];
  if (line && picture && latest !== undefined && picture.dataset.seed === latest) {
    window.__both.push(line.textContent);
  }
}).observe(document, { subtree: true, childList: true, attributes: true, characterData: true });
"""


class HeldPolls:
    """The page's polls of an edit's job wait until :meth:`release` (then each goes on to the server as sent)."""

    def __init__(self, page) -> None:  # noqa: ANN001
        self.held: list = []
        self.open = True
        page.route("**/api/keyframes/jobs/**", self._route)

    def _route(self, route) -> None:  # noqa: ANN001
        if self.open:
            route.continue_()
        else:
            self.held.append(route)

    def hold(self) -> None:
        self.open = False

    def release(self) -> None:
        self.open = True
        held, self.held = self.held, []
        for route in held:
            route.continue_()


def _placed_from_the_last_edit(page) -> None:  # noqa: ANN001
    """Wait until the page has read the place holding the picture of the edit it asked last."""
    page.wait_for_function(
        "() => window.__edits.length > 0 && window.__placed.includes(window.__edits[window.__edits.length - 1])",
        timeout=UI_MS,
    )


def _shot(page, name: str) -> None:  # noqa: ANN001
    folder = os.environ.get("IATDN_SHOTS_DIR")
    if folder:
        pictures._settle(page)
        page.screenshot(path=str(Path(folder) / f"{name}.png"), full_page=True)


@pytest.mark.parametrize("width", [1280, 390])
def test_the_edit_line_goes_when_its_picture_shows(edge, clips, tmp_path, width) -> None:  # noqa: ANN001
    with pictures.App(tmp_path / "app", clips) as app:
        page = edge.new_page()
        page.add_init_script(WATCH)
        page.set_viewport_size({"width": width, "height": 1000})
        polls = HeldPolls(page)
        page.goto(app.base + "/")
        page.get_by_test_id("seed-file").set_input_files(str(player.IMAGE))
        page.get_by_test_id("seed-prompt").fill(pictures.OPENING)
        page.get_by_test_id("seed-keyframe-add").click()
        page.get_by_test_id("seed-keyframe-source-edit").click()
        page.get_by_test_id("seed-keyframe-description").fill(ENDS_ON)

        # The edit: its picture reaches the page through its place first.
        polls.hold()
        page.get_by_test_id("seed-keyframe-edit-go").click()
        result, line = page.get_by_test_id("seed-keyframe-result"), page.get_by_test_id("seed-keyframe-job")
        _placed_from_the_last_edit(page)
        expect(result).to_be_visible(timeout=UI_MS)
        expect(line).to_have_count(0)
        expect(page.get_by_test_id("seed-keyframe-redo")).to_be_enabled()
        expect(page.get_by_test_id("seed-keyframe-use")).to_be_enabled()
        assert page.evaluate("() => window.__both") == []
        _shot(page, f"i88-{width}-1-edit-made")
        polls.release()
        assert page.evaluate("() => window.__both") == []

        # Redo: its line beside the earlier picture while it runs, then the new picture alone.
        first = result.get_attribute("data-seed")
        polls.hold()
        page.get_by_test_id("seed-keyframe-redo").click()
        _placed_from_the_last_edit(page)
        expect(result).not_to_have_attribute("data-seed", first or "", timeout=UI_MS)
        expect(line).to_have_count(0)
        expect(page.get_by_test_id("seed-keyframe-use")).to_be_enabled()
        assert page.evaluate("() => window.__both") == []
        _shot(page, f"i88-{width}-2-redo-made")
        polls.release()
        assert page.evaluate("() => window.__both") == []
        assert len(app.stills.jobs) == 2
        player._quiet_log(page)
        page.close()


# #149: two 63-bit seeds that are one number in JavaScript (2^62 + 1 rounds to 2^62).
SEEDS = (2**62, 2**62 + 1)

# From the Redo on: each moment the edit's line or its picture changes (whether the line shows, the picture's address).
FOLLOW = """() => {
  window.__moments = [];
  const note = () => {
    const line = document.querySelector('[data-testid="seed-keyframe-job"]');
    const picture = document.querySelector('[data-testid="seed-keyframe-result"]');
    const now = [line !== null, picture ? picture.getAttribute("src") : null];
    const last = window.__moments[window.__moments.length - 1];
    if (!last || last[0] !== now[0] || last[1] !== now[1]) window.__moments.push(now);
  };
  note();
  new MutationObserver(note).observe(document, { subtree: true, childList: true, attributes: true, characterData: true });
}"""


class HeldEditor(pictures.Editor):
    """The pictures rig's editor; with ``hold`` set, an edit waits there (``entered`` says it is being made)."""

    def __init__(self) -> None:
        super().__init__()
        self.hold: threading.Event | None = None
        self.entered = threading.Event()

    def make(self, job, *, keep_resident, exclusive=False):  # noqa: ANN001, ANN201
        if self.hold is not None:
            self.entered.set()
            assert self.hold.wait(player.TIMEOUT)
        return super().make(job, keep_resident=keep_resident, exclusive=exclusive)


class HeldApp(pictures.App):
    def __init__(self, root: Path, clips_: list[Path]) -> None:
        super().__init__(root, clips_)
        self.stills = HeldEditor()


def test_a_redo_whose_seed_rounds_to_the_earlier_ones_keeps_its_line_until_its_picture_shows(edge, clips, tmp_path, monkeypatch) -> None:  # noqa: ANN001, E501
    seeds = iter(SEEDS)
    monkeypatch.setattr(runtime_keyframes, "secrets", SimpleNamespace(randbits=lambda bits: next(seeds)))
    with HeldApp(tmp_path / "app", clips) as app:
        try:
            page = edge.new_page()
            page.set_viewport_size({"width": 1280, "height": 1000})
            page.goto(app.base + "/")
            page.get_by_test_id("seed-file").set_input_files(str(player.IMAGE))
            page.get_by_test_id("seed-prompt").fill(pictures.OPENING)
            page.get_by_test_id("seed-keyframe-add").click()
            page.get_by_test_id("seed-keyframe-source-edit").click()
            page.get_by_test_id("seed-keyframe-description").fill(ENDS_ON)
            page.get_by_test_id("seed-keyframe-edit-go").click()
            result, line = page.get_by_test_id("seed-keyframe-result"), page.get_by_test_id("seed-keyframe-job")
            expect(result).to_be_visible(timeout=UI_MS)
            expect(line).to_have_count(0)
            first = result.get_attribute("src")

            # The Redo (seed 2^62 + 1) is held while it is made: beside the earlier picture (seed 2^62) its line stays,
            # through the page's polls of its job, and Use waits.
            app.stills.hold = threading.Event()
            page.evaluate(FOLLOW)
            page.get_by_test_id("seed-keyframe-redo").click()
            assert app.stills.entered.wait(player.TIMEOUT)
            expect(line).to_be_visible(timeout=UI_MS)
            for _ in range(2):
                with page.expect_response(lambda r: "/api/keyframes/jobs/" in r.url, timeout=UI_MS):
                    pass
            expect(line).to_be_visible()
            expect(result).to_have_attribute("src", first)
            expect(page.get_by_test_id("seed-keyframe-use")).to_be_disabled()
            _shot(page, "i149-1280-redo-running")

            # Made: the Redo's own picture, and then the line goes.
            app.stills.hold.set()
            expect(result).not_to_have_attribute("src", first, timeout=UI_MS)
            expect(line).to_have_count(0, timeout=UI_MS)
            expect(page.get_by_test_id("seed-keyframe-use")).to_be_enabled()
            moments = page.evaluate("() => window.__moments")
            shown = next(i for i, (on, _) in enumerate(moments) if on)
            assert all(on for on, src in moments[shown:] if src == first), moments  # never gone before its picture
            assert [job.seed for job in app.stills.jobs] == list(SEEDS)
            player._quiet_log(page)
            page.close()
        finally:
            if app.stills.hold is not None:
                app.stills.hold.set()  # a failed check never leaves the edit waiting
