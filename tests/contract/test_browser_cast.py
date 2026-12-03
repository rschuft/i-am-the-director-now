"""Browser contract for the Cast screen (post-S13 L1a), in headless Microsoft Edge.

The real app (runtime, coordinator, store, cast library, API, built ``web/dist``) with the browser fakes of
``test_browser_player.py``, the real reference normalization, the pinned YuNet detector when it is fetched (else a fake
one) and a canned captioner standing in for the CPU director. Covers: the Cast reachable from the main view with its
rights note; adding an actor (trigger generated); a one-person photo boxed and cropped with zero clicks; a two-person
photo waiting for a click on a face; a photo without a face boxed by dragging; moving the box; full body and the
other bucket; caption drafts (progress while drafting), an edited caption with the trigger shown before it; the LoRA
status (no LoRA yet / bound; post-S13 C2e: no "Training later" choice); and picking the actor into a scene (References -> Add actor), which fills a
subject with the actor's name and binds its LoRA (listed under "Cast in this scene", R1).

Skips like ``test_browser_player.py``. ``IATDN_SHOTS_DIR=<folder>`` saves the screenshots (after the page's CSS
transitions and animations have settled).
"""

import importlib.util
import os
import threading
from pathlib import Path

from PIL import Image

from i_am_the_director_now.cast import geometry as geo
from i_am_the_director_now.cast.library import CastLibrary
from i_am_the_director_now.application.runtime import NormalizedUpload, SceneRuntime
from i_am_the_director_now.domain.types import IdentityLora
from i_am_the_director_now.media import anchors
from i_am_the_director_now.models.face_detector import DetectorUnavailable, verified_model
from i_am_the_director_now.persistence.store import MediaRoots, SqliteSceneStore
from i_am_the_director_now.settings import Settings
from i_am_the_director_now.steering.director import CaptionResult, caption_request_sha256

_spec = importlib.util.spec_from_file_location("browser_player", Path(__file__).with_name("test_browser_player.py"))
player = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(player)

pytestmark = player.pytestmark
edge = player.edge
clips = player.clips
expect = player.expect
REPO = Path(__file__).resolve().parents[2]
IMAGES = REPO / "tests" / "fixtures" / "images"
PORTRAIT, TABLE = IMAGES / "portrait.jpg", IMAGES / "person_beside_table.jpg"
MODEL_DIR = REPO / ".local" / "models" / "downloaded" / "face-detector"
BEN_LORA = IdentityLora("ben-v1", "sks man", "1" * 64, 0.8)


def fake_detector():
    """A fake that finds two faces in the wide composite, none in the 900x700 plain photo, one in anything else."""

    class Fake:
        model_id = "fake"

        def detect(self, image):
            w, h = image.size
            if w > 2 * h:
                return [geo.Face(w * 0.1, h * 0.15, w * 0.15, h * 0.45, 0.9), geo.Face(w * 0.75, h * 0.2, w * 0.06,
                                                                                     h * 0.2, 0.9)]  # fmt: skip
            if (w, h) == (900, 700):
                return []
            return [geo.Face(w * 0.35, h * 0.15, w * 0.3, h * 0.4, 0.9)]

    return Fake()


def _detector():
    """The pinned YuNet when fetched; else :func:`fake_detector`."""
    try:
        verified_model(MODEL_DIR)
        from i_am_the_director_now.cast.faces import FaceDetector

        return FaceDetector(MODEL_DIR)
    except DetectorUnavailable:
        return fake_detector()


class Captioner:
    """The director's caption port, canned; each draft waits for ``gate`` (so progress can be seen)."""

    def __init__(self) -> None:
        self.gate = threading.Event()
        self.gate.set()
        self.calls = 0

    def caption_key(self):
        return "director@browser", caption_request_sha256()

    def caption_image(self, image, previous=None):
        self.calls += 1
        assert self.gate.wait(player.TIMEOUT)
        return CaptionResult("A person with short dark hair in a dark jacket, head and shoulders, against a plain "
                             "light background, soft daylight.", None, 1.0, "director@browser", caption_request_sha256())  # fmt: skip


class RefMedia(player.ClipMedia):
    def normalize_reference(self, source, dest):
        image = anchors.normalize_reference(Path(source), Path(dest))
        return NormalizedUpload(image.path, image.sha256, image.width, image.height)


class App(player.App):
    def __init__(self, root: Path, clips_: list[Path], **kw) -> None:
        super().__init__(root, clips_, **kw)
        self.media = RefMedia(root / "media")
        self.captioner = Captioner()
        self.cast_root = root / "cast"

    def _factory(self, settings: Settings) -> SceneRuntime:
        store = SqliteSceneStore.open(self.cast_root.parent / "state.sqlite3", MediaRoots.of(self.media, self.cast_root))
        cast = CastLibrary(self.cast_root, store, detector=_detector(), captioner=self.captioner)
        self.runtime = SceneRuntime(director=player.FakeDirector(), renderer=self.renderer, media=self.media,
                                    gpu_bundle_id=player.GPU, store=store, identity_loras=(BEN_LORA,), cast=cast)  # fmt: skip
        return self.runtime


def _images(tmp_path: Path) -> dict[str, Path]:
    """Neutral adult fixtures: the generated portrait, a two-person composite and a plain photo without a face (the
    table photo's left part: the window and the glass)."""
    two = tmp_path / "two-people.jpg"
    with Image.open(PORTRAIT) as a, Image.open(TABLE) as b:
        h = 600
        a = a.convert("RGB").resize((round(a.width * h / a.height), h))
        b = b.convert("RGB").resize((round(b.width * h / b.height), h))
        out = Image.new("RGB", (a.width + b.width, h), (128, 128, 128))
        out.paste(a, (0, 0))
        out.paste(b, (a.width, 0))
        out.save(two, "JPEG", quality=92)
    plain = tmp_path / "no-face.jpg"
    with Image.open(TABLE) as t:
        t.convert("RGB").crop((0, 0, t.width * 2 // 5, t.height)).resize((900, 700)).save(plain, "JPEG", quality=92)
    return {"portrait": PORTRAIT, "two": two, "plain": plain}


def _settle(page) -> None:
    """Wait until no CSS transition or animation is running (a screenshot then shows the final state)."""
    page.wait_for_function("() => document.getAnimations().length === 0")


def _shot(page, name: str) -> None:
    folder = os.environ.get("IATDN_SHOTS_DIR")
    if folder:
        _settle(page)
        page.screenshot(path=str(Path(folder) / f"{name}.png"))


def _photo(page, index: int):
    """The ``index``-th photo added (post-S13 C2a: the grid shows the newest first; ``data-position`` is the order)."""
    return page.locator(f'[data-testid="cast-photo"][data-position="{index + 1}"]')


def test_the_cast_flow(edge, clips, tmp_path) -> None:
    images = _images(tmp_path)
    with App(tmp_path, clips) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": 1400, "height": 1600})
        page.goto(app.base + "/")

        # 1. Reachable from the main view; the rights note; an actor with a generated trigger.
        page.get_by_test_id("cast-open").click()
        cast = page.get_by_test_id("cast")
        expect(cast).to_be_visible()
        expect(page.get_by_test_id("cast-note")).to_contain_text("right to use")
        _shot(page, "l1a-01-cast-empty")
        page.get_by_test_id("cast-add-name").fill("Ben")
        page.get_by_test_id("cast-add-submit").click()
        expect(page.get_by_test_id("cast-actor")).to_have_count(1)
        trigger = page.get_by_test_id("actor-trigger")
        expect(trigger).to_have_value(app.runtime.cast.rows.actors()[0]["trigger"])
        assert trigger.input_value().startswith("ben")
        # Post-S13 C2e: the trigger says what it is and that the app adds it.
        expect(page.locator(".cast-field", has=trigger)).to_contain_text("Trigger word")
        help_ = page.get_by_test_id("actor-trigger-help")
        expect(help_).to_contain_text(f"Trigger word {trigger.input_value()}: A made-up word the LoRA learns to mean Ben")
        expect(help_).to_contain_text("The app adds it for you")

        # 2. One person: boxed, cropped, captioned without a click (the draft is held to show its progress).
        app.captioner.gate.clear()
        page.get_by_test_id("cast-photo-files").set_input_files(str(images["portrait"]))
        expect(page.get_by_test_id("cast-photo")).to_have_count(1)
        one = _photo(page, 0)
        expect(one).to_have_attribute("data-box-origin", "proposed")
        expect(one.get_by_test_id("cast-box")).to_be_visible()
        expect(one.get_by_test_id("cast-crop")).to_be_visible()
        expect(page.get_by_test_id("cast-progress")).to_contain_text("Drafting captions: 0 of 1 done")
        expect(one.get_by_test_id("cast-caption-status")).to_have_attribute("data-status", "drafting")
        _shot(page, "l1a-02-one-person-proposed-caption-drafting")
        app.captioner.gate.set()
        expect(one.get_by_test_id("cast-caption-status")).to_have_attribute("data-status", "done")
        expect(one.get_by_test_id("cast-caption")).to_have_value(
            "A person with short dark hair in a dark jacket, head and shoulders, against a plain light background, soft daylight.")
        expect(page.get_by_test_id("cast-progress")).to_have_count(0)

        # 3. Two people: the faces are marked and the user clicks one; then a photo without a face: drag a box.
        page.get_by_test_id("cast-photo-files").set_input_files([str(images["two"]), str(images["plain"])])
        expect(page.get_by_test_id("cast-photo")).to_have_count(3)
        two = _photo(page, 1)
        expect(two.get_by_test_id("face-marker")).to_have_count(2)
        expect(two.get_by_test_id("cast-hint")).to_contain_text("2 faces found: click the person")
        expect(two.get_by_test_id("cast-box")).to_have_count(0)
        plain = _photo(page, 2)
        expect(plain.get_by_test_id("cast-hint")).to_contain_text("draw a box")
        _shot(page, "l1a-03-two-faces-and-no-face-waiting")
        markers = two.get_by_test_id("face-marker")
        left = min(range(2), key=lambda i: markers.nth(i).bounding_box()["x"])  # Ben is the man on the left
        markers.nth(left).click()
        expect(two).to_have_attribute("data-box-origin", "user")
        expect(two.get_by_test_id("cast-crop")).to_be_visible()
        plain.locator(".cast-frame").scroll_into_view_if_needed()  # the mouse acts on what is on screen
        frame = plain.locator(".cast-frame").bounding_box()
        page.mouse.move(frame["x"] + frame["width"] * 0.25, frame["y"] + frame["height"] * 0.1)
        page.mouse.down()
        page.mouse.move(frame["x"] + frame["width"] * 0.6, frame["y"] + frame["height"] * 0.9, steps=8)
        page.mouse.up()
        expect(plain).to_have_attribute("data-box-origin", "user")
        expect(plain.get_by_test_id("cast-crop")).to_be_visible()
        drawn = app.runtime.cast.rows.photos()[2]
        assert drawn["orientation"] == "portrait" and drawn["crop_width"] == 448 and drawn["crop_height"] == 768
        _shot(page, "l1a-04-clicked-face-and-drawn-box")

        # 4. Correct a box: move it, then the full-body proposal and the other bucket.
        before = app.runtime.cast.rows.photos()[2]["box_json"]
        plain.get_by_test_id("cast-box").scroll_into_view_if_needed()
        box = plain.get_by_test_id("cast-box").bounding_box()
        page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
        page.mouse.down()
        page.mouse.move(box["x"] + box["width"] / 2 + 40, box["y"] + box["height"] / 2, steps=6)
        page.mouse.up()
        page.wait_for_function(f"() => !document.querySelectorAll('[data-testid=cast-photo]')[2]"
                               f".querySelector('.cast-box.dragging')")  # fmt: skip
        app.runtime.cast.wait_captions(player.TIMEOUT)
        assert app.runtime.cast.rows.photos()[2]["box_json"] != before
        one.get_by_test_id("cast-framing-body").click()
        expect(one.get_by_test_id("cast-framing-body")).to_have_class("secondary small active")
        # Post-S13 L1b fix: a full body is always 448x768 and its crop holds the face; the bucket switch is for head
        # and shoulders.
        expect(one.get_by_test_id("cast-orientation")).to_have_text("448×768")
        expect(one.get_by_test_id("cast-orientation")).to_be_disabled()
        body = app.runtime.cast.rows.photos()[0]
        assert (body["orientation"], body["crop_width"], body["crop_height"]) == ("portrait", 448, 768)
        # Post-S13 C2e: the View dropdown follows the framing (one source of truth): Full body, and nothing to pick.
        expect(one.get_by_test_id("cast-view")).to_have_value("full")
        expect(one.get_by_test_id("cast-view")).to_be_disabled()
        expect(one).to_have_attribute("data-view", "full")
        one.get_by_test_id("cast-framing-head").click()
        expect(one.get_by_test_id("cast-framing-head")).to_have_class("secondary small active")
        expect(one.get_by_test_id("cast-view")).to_be_enabled()
        expect(one.get_by_test_id("cast-view")).not_to_have_value("full")
        assert one.get_by_test_id("cast-view").locator("option[value=full]").count() == 0
        # This close portrait's face is taller than any 768x448 box of the photo: that bucket is refused, plainly.
        one.get_by_test_id("cast-orientation").click()
        expect(page.get_by_test_id("cast-error")).to_contain_text("too large for a 768x448 crop")
        expect(one.get_by_test_id("cast-orientation")).to_have_text("448×768")

        # 5. Captions: edit one (the trigger chip shows what the trainer prepends); a view kind set by hand.
        app.runtime.cast.wait_captions(player.TIMEOUT)
        caption = two.get_by_test_id("cast-caption")
        expect(two.get_by_test_id("cast-caption-status")).to_have_attribute("data-status", "done")
        caption.fill("An old man with a white beard and glasses, another person at the right edge.")
        caption.blur()
        expect(two.get_by_test_id("cast-caption-status")).to_contain_text("Edited")
        two.get_by_test_id("cast-view").select_option("three_quarter")
        expect(two).to_have_attribute("data-view", "three_quarter")
        row = next(p for p in app.runtime.cast.rows.photos() if p["position"] == 2)
        assert row["caption_origin"] == "edited" and row["view_origin"] == "user"

        # 6. The LoRA status: none yet (how to get one; post-S13 C2e: no "Training later" choice, which did nothing),
        # then bound to the loaded identity LoRA.
        lora = page.get_by_test_id("actor-lora")
        expect(lora).to_have_value("none")
        assert lora.locator("option").all_inner_texts()[0] == "No LoRA"
        assert lora.locator("option[value=training]").count() == 0
        expect(page.get_by_test_id("actor-lora-status")).to_have_text(
            "No LoRA yet: the Train button below trains one from these photos and binds it here when it finishes")
        lora.select_option("bound:ben-v1")
        expect(page.get_by_test_id("actor-lora-status")).to_have_text("bound ben-v1")
        page.evaluate("window.scrollTo(0, 0)")
        _shot(page, "l1a-05-actor-corrected-captions-lora")
        page.get_by_test_id("cast-close").click()
        expect(cast).to_have_count(0)

        # 7. A scene picks the actor: References -> Add actor fills a subject and binds the LoRA.
        player._upload(page, "they look up")
        app.published(app.record(lambda r: r.kind == "seeded_opening").revision)
        details = page.get_by_test_id("references")
        details.locator("summary").click()
        page.get_by_test_id("ref-actor").select_option(label="Ben · LoRA ben-v1")
        page.get_by_test_id("ref-actor-submit").click()
        # R1: the actor is listed under "Cast in this scene" with its LoRA read-only, not among the reference images.
        expect(page.get_by_test_id("ref-actor-item")).to_have_count(1)
        expect(page.get_by_test_id("ref-item")).to_have_count(0)
        expect(page.get_by_test_id("ref-actor-name")).to_have_text("Ben")
        expect(page.get_by_test_id("ref-actor-lora")).to_have_text("LoRA ben-v1 · trigger “sks man”")
        expect(page.get_by_test_id("ref-actor-angles")).to_contain_text("angles")
        ref = app.runtime.snapshot().references[0]
        assert ref.actor_id is not None and ref.lora_id == "ben-v1" and ref.label == "Ben"
        assert len(ref.views) >= 2  # the actor's crops by view kind (the reference sheet's panels)
        _shot(page, "l1a-06-scene-reference-from-the-cast")

        # 8. Post-S13 C2e: with a scene running, the actor card points to References (and says what is used).
        page.get_by_test_id("cast-open").click()
        use = page.get_by_test_id("actor-use")
        expect(use).to_have_attribute("data-scene", "running")
        expect(page.get_by_test_id("actor-use-next")).to_have_text(
            'To use Ben in this scene: close the Cast, open References below the direction bar, choose Ben under '
            '"Actor from the cast" and press Add actor. For a new scene: press New scene, then pick Ben under Cast.')
        expect(page.get_by_test_id("actor-use-lora")).to_have_text(
            "LoRA ben-v1: loaded, so the segments Ben is in use it, and only those (the app adds the trigger word).")
        expect(page.get_by_test_id("actor-use-sheet")).to_have_count(0)  # no accepted sheet: nothing to say
        page.close()


def test_an_actor_made_in_the_cast_reaches_the_starting_image_panel(edge, clips, tmp_path) -> None:
    """Post-S13 C2e: the starting-image panel is on screen with an empty cast; an actor made in the Cast shows in its
    Cast row after the Cast closes, without a reload (before, the row read the cast once when the panel mounted and
    stayed hidden); an actor without a cropped photo shows the row with the reason."""
    images = _images(tmp_path)
    with App(tmp_path, clips) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": 1400, "height": 1600})
        page.goto(app.base + "/")
        expect(page.get_by_test_id("seed-panel")).to_be_visible()
        expect(page.get_by_test_id("seed-actors")).to_have_count(0)  # an empty cast: no row

        # The panel stays mounted under the Cast: an actor made and cropped there reaches its row.
        page.get_by_test_id("cast-open").click()
        page.get_by_test_id("cast-add-name").fill("Ada")
        page.get_by_test_id("cast-add-submit").click()
        page.get_by_test_id("cast-photo-files").set_input_files(str(images["portrait"]))
        expect(page.get_by_test_id("cast-crop")).to_be_visible()
        page.get_by_test_id("cast-close").click()
        actor = page.get_by_test_id("seed-actor")
        expect(actor).to_have_text("Ada")
        actor.click()
        expect(actor).to_have_attribute("aria-pressed", "true")
        _shot(page, "c2e-01-new-actor-in-the-starting-image-panel")

        # The actor card says where Ada is used next (no scene: the starting image's Cast row) and what is used.
        page.get_by_test_id("cast-open").click()
        expect(page.get_by_test_id("actor-use")).to_have_attribute("data-scene", "none")
        expect(page.get_by_test_id("actor-use-next")).to_have_text(
            "To use Ada: close the Cast, choose the starting image, pick Ada under Cast below it, then Start scene.")
        expect(page.get_by_test_id("actor-use-lora")).to_have_text(
            "LoRA: none, so scenes with Ada use the photos only (the Train button below makes one).")
        _shot(page, "c2e-02-actor-card-next-step")

        # Without a cropped photo the row stays, with the reason.
        page.get_by_test_id("cast-remove-photo").click()
        expect(page.get_by_test_id("cast-photo")).to_have_count(0)
        expect(page.get_by_test_id("actor-use-next")).to_have_text(
            "Ada can join a scene once a photo is cropped (choose its box above).")
        page.get_by_test_id("cast-close").click()
        expect(page.get_by_test_id("seed-actor")).to_have_count(0)
        expect(page.get_by_test_id("seed-actors-note")).to_have_text(
            "The cast's actor has no cropped photo yet: open Cast and choose a photo's box to use them here.")
        page.close()
