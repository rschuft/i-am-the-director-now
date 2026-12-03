"""Browser contract for #28: the next new scene's pictures carry the cast chosen in its panel, in headless Microsoft Edge.

The real app (runtime, coordinator, store, cast library, API, built ``web/dist``) of ``test_browser_cast.py`` with a fake
image editor that writes a real picture (no image model, no GPU). A fictional actor is added in the Cast with the
generated portrait, then chosen in the seed panel; the opening's end picture made by the image model, the early load of
its edit, and a picture of the next new scene's storyboard are each sent with that actor (the requests, recorded in the
page), and the edits the runtime makes take the actor (``StillJob.cast``). Desktop (1280) and phone (390) widths.

Skips like ``test_browser_player.py``. ``IATDN_SHOTS_DIR=<folder>`` saves the screenshots.
"""

import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest
from PIL import Image

from i_am_the_director_now.application.runtime import SceneRuntime
from i_am_the_director_now.application.runtime_ports import StillsCannot
from i_am_the_director_now.cast.library import CastLibrary
from i_am_the_director_now.imagegen import still as stills
from i_am_the_director_now.imagegen.actor_loras import CastMember
from i_am_the_director_now.persistence.store import MediaRoots, SqliteSceneStore
from i_am_the_director_now.settings import Settings

HERE = Path(__file__).resolve().parent


def _load(name: str, path: Path):  # noqa: ANN202
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


cast_contract = _load("browser_cast", HERE / "test_browser_cast.py")
player = cast_contract.player
pytestmark = player.pytestmark
edge = player.edge
clips = player.clips
expect = player.expect
TIMEOUT = player.TIMEOUT
OPENING = "She stands up and turns to the camera."
ENDS_ON = "she stands beside the table, facing the camera"
BEAT = "She lifts one hand and waves."

# Every request the page sends, with its body (a multipart form's text parts; a JSON body as it is).
RECORD = """
window.__sent = [];
const realFetch = window.fetch.bind(window);
window.fetch = (input, init) => {
  const body = init && init.body;
  let seen = null;
  if (body instanceof FormData) {
    seen = {};
    for (const [key, value] of body.entries()) if (typeof value === "string") seen[key] = value;
  } else if (typeof body === "string") seen = body;
  window.__sent.push({ url: String(input), body: seen });
  return realFetch(input, init);
};
"""


class Editor(StillsCannot):
    """The image editor's port: a real picture per edit, no image model; it keeps each job (with its cast)."""

    def __init__(self) -> None:
        self.jobs: list = []

    def model(self):  # noqa: ANN201
        return object(), "FLUX.2 [klein] (test) makes the keyframe edits."

    def make(self, job, *, keep_resident, exclusive=False):  # noqa: ANN001, ANN201
        self.jobs.append(job)
        job.work_dir.mkdir(parents=True, exist_ok=True)
        out = job.work_dir / "edit.png"
        Image.new("RGB", stills.edit_size(job.width, job.height), (40 + 30 * len(self.jobs), 90, 60)).save(out)
        return stills.StillOutcome(out, stills.RESIDENT if keep_resident else stills.UNLOAD, 1.7, 0.0, 1.8,
                                   {"id": "klein-test"}, {})  # fmt: skip

    def release(self, reason: str) -> None:
        pass

    def resident(self) -> bool:
        return bool(self.jobs)

    def view(self) -> dict:
        return {"available": True, "note": "test", "model": None, "resident": False, "last": None}


class App(cast_contract.App):
    def __init__(self, root: Path, clips_: list[Path], **kw) -> None:  # noqa: ANN003
        super().__init__(root, clips_, **kw)
        self.stills = Editor()

    def _factory(self, settings: Settings) -> SceneRuntime:
        store = SqliteSceneStore.open(self.cast_root.parent / "state.sqlite3", MediaRoots.of(self.media, self.cast_root))
        cast = CastLibrary(self.cast_root, store, detector=cast_contract._detector(), captioner=self.captioner)
        self.runtime = SceneRuntime(director=player.FakeDirector(), renderer=self.renderer, media=self.media,
                                    gpu_bundle_id=player.GPU, store=store, cast=cast, stills=self.stills)  # fmt: skip
        return self.runtime


def _sent(page, path: str) -> list:  # noqa: ANN001
    return [s["body"] for s in page.evaluate("() => window.__sent") if s["url"].split("?")[0] == path]


def _settle(page) -> None:  # noqa: ANN001
    page.wait_for_function("() => document.getAnimations().every((a) => a.effect?.getTiming().iterations === Infinity)")


def _shot(page, name: str) -> None:  # noqa: ANN001
    folder = os.environ.get("IATDN_SHOTS_DIR")
    if folder:
        _settle(page)
        page.screenshot(path=str(Path(folder) / f"{name}.png"), full_page=True)


@pytest.mark.parametrize("width", [1280, 390])
def test_the_next_new_scenes_pictures_are_sent_with_the_cast_chosen_in_its_panel(edge, clips, tmp_path, width) -> None:  # noqa: ANN001
    with App(tmp_path / "app", clips) as app:
        page = edge.new_page()
        page.add_init_script(RECORD)
        page.set_viewport_size({"width": width, "height": 1000})
        page.goto(app.base + "/")
        # A fictional actor in the Cast (the generated portrait: the crop that lets the seed panel choose her).
        page.get_by_test_id("cast-open").click()
        page.get_by_test_id("cast-add-name").fill("Ada")
        page.get_by_test_id("cast-add-submit").click()
        page.get_by_test_id("cast-photo-files").set_input_files(str(cast_contract.PORTRAIT))
        expect(page.get_by_test_id("cast-crop")).to_have_count(1)
        page.get_by_test_id("cast-close").click()
        (ada,) = [a["actor_id"] for a in app.runtime.cast.rows.actors()]

        # The seed panel: the starting image, the opening's words, Ada chosen for the new scene.
        page.get_by_test_id("seed-file").set_input_files(str(player.IMAGE))
        page.get_by_test_id("seed-prompt").fill(OPENING)
        chosen = page.get_by_test_id("seed-actor")
        chosen.click()
        expect(chosen).to_have_attribute("aria-pressed", "true")

        # (1) The opening's end picture, made by the image model: its edit and the early load carry Ada.
        page.get_by_test_id("seed-keyframe-add").click()
        page.get_by_test_id("seed-keyframe-source-edit").click()
        expect(page.get_by_test_id("seed-keyframe-panel")).to_have_attribute("data-source", "edit")
        page.get_by_test_id("seed-keyframe-description").fill(ENDS_ON)
        page.get_by_test_id("seed-keyframe-edit-go").click()
        result = page.get_by_test_id("seed-keyframe-result")
        expect(result).to_be_visible(timeout=TIMEOUT * 1000)
        (edit,) = _sent(page, "/api/keyframes/edit")
        assert edit["opening"] == "true" and json.loads(edit["cast"]) == [ada], edit
        assert [json.loads(b) for b in _sent(page, "/api/keyframes/prepare")] == [{"opening": True, "cast": [ada]}]
        job = app.stills.jobs[-1]
        assert job.cast == (CastMember(ada, "Ada", None),) and job.clause == ENDS_ON
        _shot(page, f"seed-cast-{width}-1-opening-end-picture")

        # (2) The next new scene's storyboard: a beat's end picture carries Ada too.
        page.get_by_test_id("seed-storyboard").click()
        expect(page.get_by_test_id("storyboard")).to_have_attribute("data-scope", "new")
        expect(page.get_by_test_id("storyboard-start-thumb")).to_be_visible()
        expect(chosen).to_have_attribute("aria-pressed", "true")  # the panel's cast is still chosen
        box = page.get_by_test_id("beat-new-input")
        box.press_sequentially(BEAT)
        box.press("Enter")
        card = page.get_by_test_id("beat-card").nth(0)
        expect(card).to_have_attribute("data-picture", "made", timeout=TIMEOUT * 1000)
        expect(card.get_by_test_id("beat-thumb")).to_be_visible()
        asked = [json.loads(b) for b in _sent(page, "/api/storyboard/beats/" +
                                                  app.runtime.storyboard_view("new", size=(768, 448))["beats"][0]["id"]
                                                  + "/picture")]  # fmt: skip
        assert asked and all(b["scope"] == "new" and b["cast"] == [ada] for b in asked), asked
        assert app.stills.jobs[-1].cast == (CastMember(ada, "Ada", None),) and len(app.stills.jobs) == 2
        _shot(page, f"seed-cast-{width}-2-storyboard-picture")
        page.close()
