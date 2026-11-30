"""Browser contract for the scene reference images (post-S13 I4), in headless Microsoft Edge.

The real app (runtime, coordinator, store, API, built ``web/dist``) with the browser fakes of
``test_browser_player.py`` and the real reference normalization. Covers each state of the reference
panel - references with the starting image, none (the starting image is reference 1), added later,
labelled, replaced, reordered and removed, all five slots in use, a refused label, and a reference
missing after a restart - and that the panel never crowds the prompt bar (the direction row keeps its
height and its Director switch and submit button).

Skips like ``test_browser_player.py``. ``IATDN_SHOTS_DIR=<folder>`` saves the screenshots.
"""

import importlib.util
from pathlib import Path

from PIL import Image

from i_am_the_director_now.application.runtime import NormalizedUpload, SceneRuntime
from i_am_the_director_now.media import anchors
from i_am_the_director_now.persistence.store import MediaRoots, SqliteSceneStore
from i_am_the_director_now.settings import Settings

_spec = importlib.util.spec_from_file_location("browser_player", Path(__file__).with_name("test_browser_player.py"))
player = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(player)

pytestmark = player.pytestmark
edge = player.edge
clips = player.clips
expect = player.expect
IMAGES = Path(__file__).resolve().parents[1] / "fixtures" / "images"
PORTRAIT, TABLE = IMAGES / "portrait.jpg", IMAGES / "person_beside_table.jpg"


class RefDirector(player.FakeDirector):
    """The browser fake director, also taking the reference keywords the runtime passes."""

    def __init__(self) -> None:
        self.kwargs: list[dict] = []

    def resolve_opening(self, image, seed_prompt, prompt_sha, **kw):
        self.kwargs.append(kw)
        return super().resolve_opening(image, seed_prompt, prompt_sha)

    def resolve_direction(self, anchor, instruction, context, prompt_sha, **kw):
        self.kwargs.append(kw)
        return super().resolve_direction(anchor, instruction, context, prompt_sha)


class RefMedia(player.ClipMedia):
    def normalize_reference(self, source, dest):
        image = anchors.normalize_reference(Path(source), Path(dest))
        return NormalizedUpload(image.path, image.sha256, image.width, image.height)


class App(player.App):
    def __init__(self, root: Path, clips_: list[Path], **kw) -> None:
        super().__init__(root, clips_, **kw)
        self.media = RefMedia(root / "media")
        self.director = RefDirector()

    def _factory(self, settings: Settings) -> SceneRuntime:
        store = None if self.db is None else SqliteSceneStore.open(self.db, MediaRoots.of(self.media))
        self.runtime = SceneRuntime(director=self.director, renderer=self.renderer, media=self.media,
                                    gpu_bundle_id=player.GPU, store=store)  # fmt: skip
        return self.runtime


def _images(tmp_path: Path) -> dict[str, Path]:
    """Neutral reference images: the two CC0 adults (tests/fixtures) and a background cut from the table photo."""
    background = tmp_path / "room.png"
    with Image.open(TABLE) as table:
        w, h = table.size
        table.crop((0, 0, w // 3, h // 2)).save(background)
    plain = tmp_path / "plain.png"
    Image.new("RGB", (320, 240), (70, 90, 120)).save(plain)
    return {"ben": PORTRAIT, "anna": TABLE, "room": background, "plain": plain}


def _shot(page, name: str) -> None:
    """Optional evidence: ``IATDN_SHOTS_DIR=<folder>`` saves full-page screenshots there."""
    import os

    folder = os.environ.get("IATDN_SHOTS_DIR")
    if folder:
        page.screenshot(path=str(Path(folder) / f"{name}.png"), full_page=True)


def _panel(page):
    return page.get_by_test_id("references")


def _open(page) -> None:
    details = _panel(page)
    if details.get_attribute("open") is None:
        details.locator("summary").click()


def _items(page) -> list[tuple[str, str, str]]:
    rows = page.get_by_test_id("ref-item")
    out = []
    for i in range(rows.count()):
        row = rows.nth(i)
        out.append((row.get_attribute("data-slot"), row.get_attribute("data-role"),
                    row.get_by_test_id("ref-label").input_value()))  # fmt: skip
    return out


def _row_box(page) -> tuple:
    """The prompt bar's size and column (the page may scroll, so not its y): one row, as without references."""
    box = page.locator(".direction-row").bounding_box()
    return round(box["x"], 1), round(box["width"], 1), round(box["height"], 1)


def _add(page, image: Path, label: str, role: str = "subject") -> None:
    adder = page.get_by_test_id("ref-add")
    adder.get_by_test_id("ref-add-file").set_input_files(str(image))
    adder.get_by_test_id("ref-add-label").fill(label)
    adder.locator("select").select_option(role)
    adder.get_by_test_id("ref-add-submit").click()


def test_the_reference_panel_in_each_state(edge, clips, tmp_path) -> None:
    images = _images(tmp_path)
    with App(tmp_path, clips) as app:
        page = edge.new_page()
        page.goto(app.base + "/")

        # 1. With the starting image: two references, labelled, one of them the background.
        page.get_by_test_id("seed-file").set_input_files(str(images["anna"]))
        page.get_by_test_id("seed-prompt").fill("they greet each other")
        page.get_by_test_id("seed-reference-files").set_input_files([str(images["ben"]), str(images["room"])])
        drafts = page.get_by_test_id("draft-item")
        expect(drafts).to_have_count(2)
        expect(page.get_by_test_id("seed-start")).to_be_enabled()  # post-S13 U3: a name is optional
        drafts.nth(0).get_by_test_id("draft-label").fill("Ben")
        drafts.nth(1).get_by_test_id("draft-label").fill("Room")
        drafts.nth(1).locator("select").select_option("background")
        expect(page.get_by_test_id("seed-start")).to_be_enabled()
        _shot(page, "i4-01-seed-with-references")
        page.get_by_test_id("seed-start").click()
        record = app.record(lambda r: r.kind == "seeded_opening")
        app.published(record.revision)
        assert [r.label for r in app.director.kwargs[0]["references"]] == ["Ben", "Room"]

        # 2. The compact summary line under the direction row (collapsed); the prompt bar is untouched.
        panel = _panel(page)
        expect(panel).to_be_visible()
        expect(page.get_by_test_id("references-count")).to_have_text("2/5")
        expect(panel.locator("summary")).to_contain_text("Ben · Room")
        collapsed = _row_box(page)
        assert collapsed[2] == 48  # one row: the input, Add image, the Director switch and the submit button
        for test_id in ("director-switch", "direct-submit", "direction"):
            expect(page.get_by_test_id(test_id)).to_be_visible()
        _shot(page, "i4-02-collapsed-summary")

        _open(page)
        expect(page.get_by_test_id("references-status")).to_contain_text(
            "Identity hold is unavailable: No reference adapter is installed:")  # post-S13 I5: no reference adapter in this rig
        assert _items(page) == [("1", "subject", "Ben"), ("2", "background", "Room")]
        assert _row_box(page) == collapsed  # opening the panel never moves or resizes the prompt bar
        _shot(page, "i4-03-panel-open")

        # 3. Add later, edit a label, reorder, replace.
        _add(page, images["anna"], "Anna")
        expect(page.get_by_test_id("ref-item")).to_have_count(3)
        label = page.get_by_test_id("ref-item").nth(0).get_by_test_id("ref-label")
        label.fill("Benjamin")
        label.press("Enter")
        expect(page.get_by_test_id("ref-item").nth(0).get_by_test_id("ref-label")).to_have_value("Benjamin")
        page.get_by_test_id("ref-item").nth(2).get_by_role("button", name="Move earlier").click()
        expect(page.get_by_test_id("ref-item").nth(1)).to_have_attribute("data-role", "subject")
        page.wait_for_function("document.querySelectorAll('[data-testid=ref-item]')[1]"
                               ".querySelector('input').value === 'Anna'")  # fmt: skip
        before = app.runtime.snapshot().references[1].sha256
        page.get_by_test_id("ref-item").nth(1).get_by_test_id("ref-replace-file").set_input_files(str(images["plain"]))
        app.runtime.wait_until(lambda s: s.references[1].sha256 != before, player.TIMEOUT)
        assert [(r.label, r.role) for r in app.runtime.snapshot().references] == [
            ("Benjamin", "subject"), ("Anna", "subject"), ("Room", "background")]  # fmt: skip
        page.wait_for_function("document.querySelectorAll('[data-testid=ref-item] img').length === 3")
        _shot(page, "i4-04-added-labelled-reordered-replaced")

        # 4. A refused name (the background cannot take a person's name, post-S13 U3) and all five slots in use.
        _add(page, images["plain"], "Carla")
        expect(page.get_by_test_id("ref-item")).to_have_count(4)
        page.get_by_test_id("ref-add-label").fill("anna")  # post-S13 U3: a person's name for the background
        page.get_by_test_id("ref-add").locator("select").select_option("background")
        expect(page.get_by_test_id("ref-add")).to_contain_text("is a person's name")
        expect(page.get_by_test_id("ref-add-submit")).to_be_disabled()
        _shot(page, "i4-05-duplicate-label-refused")
        page.get_by_test_id("ref-add-label").fill("")
        _add(page, images["ben"], "Dora")
        expect(page.get_by_test_id("ref-item")).to_have_count(5)
        expect(page.get_by_test_id("ref-add-reason")).to_have_text(
            "This scene already has 5 references (cast and photos together). Remove one to add a photo.")  # R1: the reason
        expect(page.get_by_test_id("references-limits")).to_have_text(
            "5 of 5 references · 4 of 4 people (cast and photos together)")
        expect(page.get_by_test_id("references-count")).to_have_text("5/5")
        assert _row_box(page) == collapsed
        _shot(page, "i4-06-five-slots-full")

        # R1b: a role a photo cannot change to says why in the option's own text (never a silent disabled choice).
        rows = page.get_by_test_id("ref-item")
        ben_role = rows.nth(0).get_by_test_id("ref-role")  # Benjamin, a subject: the scene has its one background
        expect(ben_role.locator("option[value=subject]")).to_be_enabled()
        expect(ben_role.locator("option[value=background]")).to_be_disabled()
        expect(ben_role.locator("option[value=background]")).to_have_text(
            "Background (not now: this scene already has a background)")
        room_subject = rows.nth(2).get_by_test_id("ref-role").locator("option[value=subject]")  # Room, the background
        expect(room_subject).to_be_disabled()
        expect(room_subject).to_have_text(
            "Subject (not now: this scene already has 4 people; name this photo like one of them)")
        page.wait_for_function("[...document.querySelectorAll('[data-testid=ref-role] option')]"
                               ".every(o => !o.disabled || o.textContent.includes('(not now: '))")  # fmt: skip

        # 5. A direction now records the change (applies from the next segment); the history says so.
        player._direct(page, "they look at each other")
        nxt = app.record(lambda r: r.instruction == "they look at each other")
        done = app.runtime.wait_for_revision(nxt.revision, player.TIMEOUT)
        assert done.references["change"] == "user_supplied" and len(done.references["slots"]) == 5
        assert [r.label for r in app.renderer.requests[-1].references] == ["Benjamin", "Anna", "Room", "Carla", "Dora"]

        # 6. Remove them all: the starting image is reference 1 again.
        for _ in range(5):
            count = page.get_by_test_id("ref-item").count()
            page.get_by_test_id("ref-item").nth(0).get_by_test_id("ref-remove").click()
            expect(page.get_by_test_id("ref-item")).to_have_count(count - 1)
        expect(_panel(page).locator("summary")).to_contain_text("None: the starting image is reference 1")
        page.locator(".history summary").first.click()  # W4: an opening also has its "Model ids"
        expect(page.get_by_test_id("history-references").first).to_contain_text("References changed")
        _shot(page, "i4-07-none-implicit-and-history")
        page.close()


def test_a_reference_missing_after_a_restart_is_shown(edge, clips, tmp_path) -> None:
    images = _images(tmp_path)
    app = App(tmp_path, clips, persistent=True)
    with app:
        page = edge.new_page()
        page.goto(app.base + "/")
        page.get_by_test_id("seed-file").set_input_files(str(images["anna"]))
        page.get_by_test_id("seed-reference-files").set_input_files([str(images["anna"]), str(images["ben"])])
        drafts = page.get_by_test_id("draft-item")
        drafts.nth(0).get_by_test_id("draft-label").fill("Anna")
        drafts.nth(1).get_by_test_id("draft-label").fill("Ben")
        page.get_by_test_id("seed-start").click()
        app.published(app.record(lambda r: r.kind == "literal_anchor").revision)
        gone = Path(app.runtime.snapshot().references[1].path)
        page.close()
    gone.unlink()  # the image is lost while the app is stopped

    again = App(tmp_path, clips, persistent=True, port=app.port)
    with again:
        page = edge.new_page()
        page.goto(again.base + "/")
        _open(page)
        rows = page.get_by_test_id("ref-item")
        expect(rows).to_have_count(2)
        expect(rows.nth(1)).to_contain_text("Image missing: left out of new segments")
        expect(rows.nth(1).locator(".ref-missing")).to_be_visible()
        expect(_panel(page).locator("summary")).to_contain_text("Anna · Ben (missing)")
        _shot(page, "i4-08-missing-after-restart")
        page.close()
