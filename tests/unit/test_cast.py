"""The cast (post-S13 L1a): actors, photos, box proposals, crops, view kinds, triggers, captions and scene use.

Detector tests use the pinned YuNet model in ``.local\\models\\downloaded\\face-detector`` (skipped without it: fetch it
with ``python -I -m i_am_the_director_now.models fetch --bundle face-detector``) on neutral adult fixtures made at test
time from the CC0 images in tests/fixtures (a two-person composite and a large-face enlargement). Everything else uses
a fake detector and a canned captioner.
"""

from __future__ import annotations

import hashlib
import io
import json
import sqlite3
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from PIL import Image

import i_am_the_director_now.domain.references as refs
from i_am_the_director_now.cast import geometry as geo
from i_am_the_director_now.cast import triggers
from i_am_the_director_now.cast.library import CastLibrary, CastRejected
from i_am_the_director_now.domain.runtime import SceneRuntime, _with_verified_views, start_cast
from i_am_the_director_now.domain.types import IdentityLora, ReferenceImage, ReferenceView
from i_am_the_director_now.media import reference_sheet as rs
from i_am_the_director_now.models.face_detector import YUNET, DetectorUnavailable, verified_model
from i_am_the_director_now.persistence.cast import CastRows
from i_am_the_director_now.persistence.migrations import SCHEMA_VERSION
from i_am_the_director_now.persistence.store import MediaRoots, SqliteSceneStore
from i_am_the_director_now.settings import Settings
from i_am_the_director_now.steering.director import (
    CAPTION_SYSTEM,
    CaptionResult,
    caption_messages,
    caption_request_sha256,
    caption_with,
)
from i_am_the_director_now.steering.llama_server import ChatReply
from i_am_the_director_now.steering.prompts import PromptCatalog

from .schema_undo import UNDO_V23, UNDO_V22, UNDO_V21, UNDO_V20, UNDO_V19, UNDO_V18, UNDO_V10, UNDO_V11, UNDO_V12, UNDO_V13, UNDO_V14, UNDO_V15, UNDO_V16, UNDO_V17
from .test_api import BASE, GPU, IMAGES, REPO, SEED, TIMEOUT, Rig, _jpeg, _seed
from .test_lora_binding import ANNA, BEN
from .test_references_api import RefDirector, _delete, _direct

MODEL_DIR = REPO / ".local" / "models" / "downloaded" / "face-detector"
PORTRAIT, TABLE = IMAGES / "portrait.jpg", IMAGES / "person_beside_table.jpg"


def _detector_available() -> bool:
    try:
        verified_model(MODEL_DIR)
    except DetectorUnavailable:
        return False
    return True


needs_detector = pytest.mark.skipif(not _detector_available(), reason="the pinned YuNet model is not fetched")


# --- fixtures ------------------------------------------------------------------------------------


def two_people(path: Path) -> Path:
    """Two neutral adults side by side (the CC0 fixtures scaled to one height)."""
    with Image.open(PORTRAIT) as a, Image.open(TABLE) as b:
        h = 600
        a = a.convert("RGB").resize((round(a.width * h / a.height), h))
        b = b.convert("RGB").resize((round(b.width * h / b.height), h))
        out = Image.new("RGB", (a.width + b.width, h), (128, 128, 128))
        out.paste(a, (0, 0))
        out.paste(b, (a.width, 0))
    out.save(path, "JPEG", quality=92)
    return path


def large_face(path: Path) -> Path:
    """The portrait enlarged 4x: a face over 1000 px (YuNet scores such faces low at full size)."""
    with Image.open(PORTRAIT) as a:
        a.convert("RGB").resize((a.width * 4, a.height * 4), Image.Resampling.LANCZOS).save(path, "JPEG", quality=90)
    return path


class FakeDetector:
    model_id = "fake-detector"

    def __init__(self, faces=None) -> None:
        self.faces = faces  # None: one centred face; else a callable(image) -> faces or a list

    def detect(self, image):
        if callable(self.faces):
            return self.faces(image)
        if self.faces is not None:
            return list(self.faces)
        w, h = image.size
        # A landscape photo: a close portrait; a portrait photo: a standing person (a small face near the top).
        fw, top = (w // 6, h / 4) if w >= h else (h // 16, h / 10)
        return [geo.Face(w / 2 - fw / 2, top, fw, fw * 1.25, 0.9,
                         ((w / 2 - fw / 5, top + fw / 2), (w / 2 + fw / 5, top + fw / 2), (w / 2, top + fw * 0.7),
                          (w / 2 - fw / 6, top + fw), (w / 2 + fw / 6, top + fw)))]  # fmt: skip


class CannedCaptioner:
    """The director's caption port: canned text, every call recorded; ``gate`` holds a draft until released."""

    def __init__(self, text="A woman with short dark hair in a grey sweater, head and shoulders, plain light background.",
                 fail: bool = False) -> None:  # fmt: skip
        self.text, self.fail = text, fail
        self.calls: list[tuple[Path, str | None]] = []
        self.gate: threading.Event | None = None

    def caption_key(self):
        return "director@test", caption_request_sha256()

    def caption_image(self, image, previous=None):
        self.calls.append((Path(image), previous))
        if self.gate is not None:
            assert self.gate.wait(TIMEOUT)
        if self.fail:
            return CaptionResult(None, "timeout", 1.0, "director@test", caption_request_sha256())
        return CaptionResult(self.text, None, 1.0, "director@test", caption_request_sha256())


def _store(tmp_path: Path) -> SqliteSceneStore:
    media = tmp_path / "media"
    roots = MediaRoots(media / "uploads", media / "staging", media / "published", tmp_path / "cast")
    return SqliteSceneStore.open(tmp_path / "data" / "state.sqlite3", roots)


@pytest.fixture
def library(tmp_path):
    store = _store(tmp_path)
    lib = CastLibrary(tmp_path / "cast", store, detector=FakeDetector(), captioner=CannedCaptioner())
    yield lib
    lib.close()
    store.close()


def _photo(path: Path, size=(1200, 900), color=(120, 140, 160)) -> Path:
    Image.new("RGB", size, color).save(path, "JPEG")
    return path


# --- the schema ----------------------------------------------------------------------------------------------


def test_the_cast_schema_and_a_schema_9_database_migrates_with_a_backup(tmp_path) -> None:
    store = _store(tmp_path)
    assert store.schema_version() == SCHEMA_VERSION == 23
    CastLibrary(tmp_path / "cast", store, caption_thread=False).create_actor("Anna")
    store.close()
    db = tmp_path / "data" / "state.sqlite3"
    conn = sqlite3.connect(db, isolation_level=None)
    for statement in (*UNDO_V23, *UNDO_V22, *UNDO_V21, *UNDO_V20, *UNDO_V19, *UNDO_V18, *UNDO_V17, *UNDO_V16, *UNDO_V15, *UNDO_V14, *UNDO_V13, *UNDO_V12, *UNDO_V11, *UNDO_V10):
        conn.execute(statement)
    conn.close()
    store = _store(tmp_path)
    try:
        assert store.migration.from_version == 9 and store.migration.applied == (10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23)
        assert store.migration.backup is not None and store.migration.backup.name.startswith("state.sqlite3.v9-")
        assert CastRows(store).actors() == []  # the table is new and empty
        columns = {r[1] for r in store._query("PRAGMA table_info(scene_references)")}
        assert {"actor_id", "views_json"} <= columns
    finally:
        store.close()


# --- storage ------------------------------------------------------------------------------------------------


def test_the_cast_lives_under_the_state_root_outside_the_media_tree(tmp_path) -> None:
    root = tmp_path / "scratch-state"
    settings = Settings(repo_root=tmp_path / "clone", state_root=root)
    assert settings.cast_dir == root.resolve() / "cast"
    assert not settings.cast_dir.is_relative_to(settings.media_dir)
    assert settings.face_detector_dir == settings.repo_root / ".local" / "models" / "downloaded" / "face-detector"
    store = SqliteSceneStore.open(settings.state_db_file, MediaRoots(settings.media_dir / "uploads", settings.media_dir /
                                  "staging", settings.media_dir / "published", settings.cast_dir))  # fmt: skip
    cast = start_cast(settings, store, captioner=None)
    try:
        actor = cast.create_actor("Anna")
        cast._detector = FakeDetector()
        photo = cast.add_photo(actor["actor_id"], _photo(tmp_path / "in.jpg"))
        files = {p.relative_to(root.resolve()).as_posix() for p in settings.cast_dir.rglob("*") if p.is_file()}
        assert files == {f"cast/{actor['actor_id']}/{photo['photo_id']}.png",
                         f"cast/{actor['actor_id']}/{Path(photo['crop']['url']).name}"}  # fmt: skip
        assert not settings.media_dir.exists() or not any(settings.media_dir.rglob("*.png"))
    finally:
        cast.close()
        store.close()


# --- actors and triggers ----------------------------------------------------------------------------------------


def test_triggers_are_derived_from_the_name_stable_and_unique() -> None:
    first = triggers.generate("Anna Berg")
    assert first == triggers.generate("anna berg") and first.startswith("annab") and len(first) == 8
    assert triggers.TRIGGER_RE.match(first) and not any(v in first[5:] for v in "aeiouy")
    second = triggers.generate("Anna Berg", taken=[first.upper()])
    assert second != first and second.startswith("annab")
    assert triggers.generate("Zoë").startswith("zoe")
    assert triggers.generate("李").startswith("cast")
    assert triggers.checked(" AnnaKZQ ") == "annakzq"
    for bad in ("ann", "anna berg", "9anna", "anna-b", "x" * 25):
        with pytest.raises(triggers.TriggerRejected):
            triggers.checked(bad)
    with pytest.raises(triggers.TriggerRejected, match="already"):
        triggers.checked("annakzq", taken=["AnnaKzq"])


def test_actors_crud_names_triggers_and_loras(library) -> None:
    anna = library.create_actor("  Anna   Berg ")
    assert anna["name"] == "Anna Berg" and anna["trigger_origin"] == "generated" and anna["lora_status"] == "none"
    ben = library.create_actor("Ben")
    assert ben["trigger"] != anna["trigger"]
    with pytest.raises(CastRejected, match="already an actor called"):
        library.create_actor("anna berg")
    with pytest.raises(CastRejected, match="name"):
        library.create_actor("A <b>")
    renamed = library.update_actor(anna["actor_id"], name="Anna B.")
    assert renamed["trigger"] == anna["trigger"]  # stable across a rename
    edited = library.update_actor(anna["actor_id"], trigger="AnnaQx1")
    assert edited["trigger"] == "annaqx1" and edited["trigger_origin"] == "edited"
    with pytest.raises(CastRejected, match="already another actor's"):
        library.update_actor(ben["actor_id"], trigger="annaqx1")
    with pytest.raises(CastRejected, match="not loaded"):
        library.update_actor(anna["actor_id"], lora="anna-v1", loaded=[])
    bound = library.update_actor(anna["actor_id"], lora="anna-v1", loaded=["anna-v1"])
    assert bound["lora_id"] == "anna-v1" and bound["lora_status"].startswith("bound anna-v1")
    with pytest.raises(CastRejected, match="already bound to"):
        library.update_actor(ben["actor_id"], lora="anna-v1", loaded=["anna-v1"])
    later = library.update_actor(ben["actor_id"], lora_training=True)  # post-S13 C2e: the L1a flag is no state
    assert later["lora_status"] == "none" and later["lora_id"] is None
    assert library.view(["anna-v1"])["actors"][0]["lora_status"] == "bound anna-v1"
    library.delete_actor(ben["actor_id"])
    assert [a["name"] for a in library.view()["actors"]] == ["Anna B."]
    with pytest.raises(KeyError):
        library.delete_actor(ben["actor_id"])


# --- photos, boxes, crops ---------------------------------------------------------------------------------------


def test_one_face_is_boxed_and_cropped_with_zero_clicks(library, tmp_path) -> None:
    actor = library.create_actor("Anna")
    photo = library.add_photo(actor["actor_id"], _photo(tmp_path / "a.jpg", (1600, 1200)))
    assert len(photo["faces"]) == 1 and photo["box_origin"] == "proposed" and photo["framing"] == "head"
    assert photo["orientation"] == "landscape" and photo["view"] == "face" and photo["view_origin"] == "detected"
    crop = library.root / actor["actor_id"] / Path(photo["crop"]["url"]).name
    with Image.open(crop) as im:
        assert im.size == (768, 448) and im.format == "PNG" and not im.info.get("exif")
    assert photo["crop"]["sha256"] == hashlib.sha256(crop.read_bytes()).hexdigest()
    with Image.open(library.root / actor["actor_id"] / f"{photo['photo_id']}.png") as stored:
        assert stored.size == (1600, 1200) and stored.format == "PNG"


def test_several_faces_wait_for_a_click_and_no_face_for_a_drawn_box(tmp_path) -> None:
    store = _store(tmp_path)
    faces = [geo.Face(100, 100, 80, 100, 0.9), geo.Face(700, 120, 80, 100, 0.9)]
    lib = CastLibrary(tmp_path / "cast", store, detector=FakeDetector(faces), caption_thread=False)
    try:
        actor = lib.create_actor("Anna")
        photo = lib.add_photo(actor["actor_id"], _photo(tmp_path / "two.jpg", (1000, 600)))
        assert photo["box"] is None and photo["crop"] is None and len(photo["faces"]) == 2
        with pytest.raises(CastRejected, match="click a face"):
            lib.set_box(photo["photo_id"], framing="head")
        chosen = lib.set_box(photo["photo_id"], face=1)
        box = geo.Box.from_json(chosen["box"])
        assert chosen["box_origin"] == "user" and box.x > 180  # the other face stays out of the box
        lib._detector = FakeDetector([])
        bare = lib.add_photo(actor["actor_id"], _photo(tmp_path / "none.jpg", (1000, 800)))
        assert bare["faces"] == [] and bare["box"] is None
        drawn = lib.set_box(bare["photo_id"], box={"x": 100, "y": 50, "w": 300, "h": 520})
        d = geo.Box.from_json(drawn["box"])
        assert drawn["orientation"] == "portrait" and abs(d.w / d.h - 448 / 768) < 0.01 and d.h == 520
        assert drawn["upscaled"] is True and "enlarged" in drawn["upscale_note"]
        assert drawn["view"] == "face"  # no face, head framing
        body = lib.set_box(bare["photo_id"], framing="body")
        assert body["framing"] == "body" and body["view"] == "full"
        flipped = lib.set_box(bare["photo_id"], orientation="landscape")
        assert flipped["orientation"] == "landscape" and flipped["crop"]["width"] == 768
        with pytest.raises(CastRejected):
            lib.set_box(bare["photo_id"], face=0)
        user_view = lib.update_photo(bare["photo_id"], view="profile")
        assert user_view["view"] == "profile" and user_view["view_origin"] == "user"
        assert lib.set_box(bare["photo_id"], framing="head")["view"] == "profile"  # the user's view is kept
    finally:
        lib.close()
        store.close()


def test_the_full_body_button_and_the_view_are_one_choice(library, tmp_path) -> None:
    """Post-S13 C2e (the Owner: "Picking Full Body the button doesn't seem to impact the dropdown where you also have to
    pick full body"): the framing decides the full view, whichever control chose it, and the sheet sees the same."""
    actor = library.create_actor("Anna")
    photo = library.add_photo(actor["actor_id"], _photo(tmp_path / "close.jpg", (1600, 1200)))  # the body is cut off
    pid = photo["photo_id"]
    assert library.update_photo(pid, view="three_quarter")["view_origin"] == "user"  # an angle picked first
    body = library.set_box(pid, framing="body")  # the button: the dropdown follows, even for a cut-off body
    assert (body["framing"], body["view"], body["orientation"]) == ("body", "full", "portrait")
    assert library.actor_view(actor["actor_id"])["views"] == ["full"]
    head = library.set_box(pid, framing="head")  # back to head and shoulders: the angle the crop shows
    assert (head["framing"], head["view"]) == ("head", "face")
    full = library.update_photo(pid, view="full")  # the dropdown's Full body is the button's choice
    assert (full["framing"], full["view"], full["crop"]["height"]) == ("body", "full", 768)
    angle = library.update_photo(pid, view="profile")  # an angle of a full body: head and shoulders at that angle
    assert (angle["framing"], angle["view"], angle["view_origin"]) == ("head", "profile", "user")
    assert library.set_box(pid, framing="head")["view"] == "profile"  # kept while the crop stays head and shoulders
    # A row from before C2e (a head crop marked "full" by hand) reads as the angle its crop shows, everywhere.
    library.rows.update_photo(pid, {"view": "full", "view_origin": "user"})
    assert library.photo_view(pid)["view"] == "face" and library.actor_view(actor["actor_id"])["views"] == ["face"]
    library.rows.update_photo(pid, {"view": "profile"})
    library.rows.update_photo(pid, {"framing": "body"})  # and a body crop with an angle is the full view
    assert library.photo_view(pid)["view"] == "full"
    assert geo.view_of("body", "face", None) == "full" and geo.view_of("head", "full", None) == "face"
    with pytest.raises(CastRejected):
        library.update_photo(pid, view="sideways")


def test_proposal_geometry() -> None:
    face = geo.Face(450, 200, 100, 125, 0.9)
    head = geo.propose(face, 2000, 1500)
    assert head.orientation == "landscape" and head.fits and head.box.h >= 2.8 * 125 - 2
    assert head.box.x <= 450 and head.box.x + head.box.w >= 550  # the face inside, centred
    assert abs((head.box.x + head.box.w / 2) - 500) <= 2
    body = geo.propose(face, 2000, 1500, geo.BODY)
    assert body.orientation == "portrait" and body.fits and body.box.y + body.box.h >= 200 + 9 * 125 - 2
    cut = geo.propose(face, 2000, 900, geo.BODY)  # the feet are below the photo: not a full view
    assert not cut.fits and geo.view_kind(face, geo.BODY, cut.fits) != geo.FULL
    tight = geo.propose(geo.Face(10, 10, 300, 380, 0.9), 400, 600)
    assert tight.box.x >= 0 and tight.box.x + tight.box.w <= 400 and tight.box.y + tight.box.h <= 600
    assert geo.crop_plan(geo.Box(0, 0, 768, 448), "landscape").upscaled is False
    assert geo.crop_plan(geo.Box(0, 0, 447, 261), "landscape").upscaled is True


def test_view_kinds_from_landmarks() -> None:
    def face(nose_x: float, eye_gap: float = 40.0) -> geo.Face:
        return geo.Face(100, 100, 100, 120, 0.9, ((150 - eye_gap / 2, 140), (150 + eye_gap / 2, 140), (nose_x, 170),
                                                  (135, 190), (165, 190)))  # fmt: skip

    assert geo.view_kind(face(151), "head", True) == "face"
    assert geo.view_kind(face(162), "head", True) == "three_quarter"
    assert geo.view_kind(face(180), "head", True) == "profile"
    assert geo.view_kind(face(150, eye_gap=20), "head", True) == "profile"
    assert geo.view_kind(face(151), "body", True) == "full"
    assert geo.view_kind(None, "head", True) == "face" and geo.view_kind(None, "body", False) == "full"


@needs_detector
def test_yunet_on_the_neutral_fixtures(tmp_path) -> None:
    from i_am_the_director_now.cast.faces import FaceDetector

    det = FaceDetector(MODEL_DIR)
    assert det.model_id == YUNET.id
    store = _store(tmp_path)
    lib = CastLibrary(tmp_path / "cast", store, detector=det, caption_thread=False)
    try:
        actor = lib.create_actor("Ben")
        one = lib.add_photo(actor["actor_id"], PORTRAIT)
        assert len(one["faces"]) == 1 and one["box_origin"] == "proposed" and one["orientation"] == "portrait"
        two = lib.add_photo(actor["actor_id"], two_people(tmp_path / "two.jpg"))
        assert len(two["faces"]) == 2 and two["box"] is None  # several people: the user clicks one
        right = max(range(2), key=lambda i: two["faces"][i]["x"])
        other = two["faces"][1 - right]
        picked = geo.Box.from_json(lib.set_box(two["photo_id"], face=right)["box"])
        assert picked.x >= other["x"] + other["w"]  # no part of the other face
        big = lib.add_photo(actor["actor_id"], large_face(tmp_path / "big.jpg"))
        assert len(big["faces"]) == 1 and big["faces"][0]["w"] > 900  # found on the 768-wide copy, in photo pixels
        assert big["box_origin"] == "proposed" and big["upscaled"] is False
    finally:
        lib.close()
        store.close()


def test_without_a_detector_the_cast_still_works(tmp_path) -> None:
    store = _store(tmp_path)

    def broken():
        raise DetectorUnavailable("the face detector (x.onnx) is not installed; run bootstrap")

    lib = CastLibrary(tmp_path / "cast", store, detector_factory=broken, caption_thread=False)
    try:
        view = lib.view()
        assert view["detector"]["available"] is False and "Draw each box by hand" in view["detector"]["note"]
        actor = lib.create_actor("Anna")
        photo = lib.add_photo(actor["actor_id"], _photo(tmp_path / "a.jpg"))
        assert photo["faces"] == [] and photo["box"] is None and "not installed" in photo["detector_note"]
    finally:
        lib.close()
        store.close()


# --- captions ---------------------------------------------------------------------------------------------------


def test_captions_are_drafted_in_the_background_cached_and_editable(tmp_path) -> None:
    store = _store(tmp_path)
    captioner = CannedCaptioner()
    captioner.gate = threading.Event()
    lib = CastLibrary(tmp_path / "cast", store, detector=FakeDetector(), captioner=captioner)
    try:
        actor = lib.create_actor("Anna")
        photo = lib.add_photo(actor["actor_id"], _photo(tmp_path / "a.jpg"))  # returns while the draft waits
        assert photo["caption"] is None and photo["caption_status"] in ("queued", "drafting")
        progress = lib.view()["captions"]
        assert progress["pending"] == 1 and progress["batch"] == 1 and progress["done"] == 0
        captioner.gate.set()
        assert lib.wait_captions(TIMEOUT)
        done = lib.photo_view(photo["photo_id"])
        assert done["caption"] == captioner.text and done["caption_origin"] == "drafted"
        assert done["training_caption"] == f"{actor['trigger']} {captioner.text}" and done["caption_status"] == "done"
        assert captioner.calls[0][1] is None
        # The same pixels again (another photo, the same crop): the cached draft, no director call.
        again = lib.add_photo(actor["actor_id"], _photo(tmp_path / "b.jpg"))
        assert lib.wait_captions(TIMEOUT) and len(captioner.calls) == 1
        assert lib.photo_view(again["photo_id"])["caption"] == captioner.text
        # The user's words win: an edited caption survives a new box; "Draft again" replaces it.
        lib.update_photo(photo["photo_id"], caption="  Anna,   smiling. ")
        lib.set_box(photo["photo_id"], framing="body")
        assert lib.wait_captions(TIMEOUT)
        kept = lib.photo_view(photo["photo_id"])
        assert kept["caption"] == "Anna, smiling." and kept["caption_origin"] == "edited"
        lib.redraft(photo["photo_id"])
        assert lib.wait_captions(TIMEOUT)
        redone = lib.photo_view(photo["photo_id"])
        assert redone["caption_origin"] == "drafted" and captioner.calls[-1][1] == captioner.text  # consistent wording
        with pytest.raises(CastRejected):
            lib.update_photo(photo["photo_id"], caption="a {prompt}")
    finally:
        lib.close()
        store.close()


def test_a_failed_draft_is_reported_and_the_caption_stays_editable(tmp_path) -> None:
    store = _store(tmp_path)
    lib = CastLibrary(tmp_path / "cast", store, detector=FakeDetector(), captioner=CannedCaptioner(fail=True))
    try:
        actor = lib.create_actor("Anna")
        photo = lib.add_photo(actor["actor_id"], _photo(tmp_path / "a.jpg"))
        assert lib.wait_captions(TIMEOUT)
        failed = lib.photo_view(photo["photo_id"])
        assert failed["caption"] is None and failed["caption_status"] == "failed" and "timeout" in failed["caption_error"]
        typed = lib.update_photo(photo["photo_id"], caption="A person in a grey sweater.")
        assert typed["caption_status"] == "done" and typed["caption_origin"] == "edited"
    finally:
        lib.close()
        store.close()


class _Transport:
    def __init__(self, content: str) -> None:
        self.content = content
        self.payloads: list[dict] = []

    def chat(self, payload, timeout_s):
        self.payloads.append(payload)
        return ChatReply(self.content, "stop", {}, 4242)


def test_the_caption_request_and_guard(tmp_path) -> None:
    crop = tmp_path / "crop.png"
    Image.new("RGB", (768, 448), (90, 90, 90)).save(crop)
    transport = _Transport("Caption: A man with a short grey beard and glasses, head and shoulders, against a plain wall.")
    result = caption_with(transport, "director@x", crop, previous="A man with a <short> grey beard.")
    assert result.text == "A man with a short grey beard and glasses, head and shoulders, against a plain wall."
    assert result.director_id == "director@x" and result.request_sha256 == caption_request_sha256()
    payload = transport.payloads[0]
    system = payload["messages"][0]["content"]
    assert system.startswith(CAPTION_SYSTEM) and "part of another person at the right edge" in system
    assert "Reuse its words only for the subject and the lasting features" in system  # the earlier caption's wording
    assert "<short>" not in system  # user-derived text is defused
    user = payload["messages"][1]["content"]
    assert user[0]["type"] == "image_url" and user[0]["image_url"]["url"].startswith("data:image/png;base64,")
    assert "tools" not in payload and payload["max_tokens"] == 200
    refused = caption_with(_Transport("I'm sorry, I can't describe people."), "director@x", crop)
    assert refused.text is None and refused.failure == "guard: refusal"


def test_the_director_drafts_a_caption_in_the_background_line_and_directs_in_the_scene_line(tmp_path) -> None:
    """W4: a caption draft yields the director's one slot to every waiting scene request (``chat_background``)."""
    from i_am_the_director_now.steering.director import Director
    from i_am_the_director_now.steering.prompt_loader import PromptLoader

    class Lines(_Transport):
        def __init__(self) -> None:
            super().__init__("A man with a short grey beard, head and shoulders, against a plain wall.")
            self.lines: list[str] = []

        def chat(self, payload, timeout_s):  # noqa: ANN001, ANN201
            self.lines.append("scene")
            return super().chat(payload, timeout_s)

        def chat_background(self, payload, timeout_s):  # noqa: ANN001, ANN201
            self.lines.append("background")
            return super().chat(payload, timeout_s)

    crop = tmp_path / "crop.png"
    Image.new("RGB", (768, 448), (90, 90, 90)).save(crop)
    default = tmp_path / "default.md"
    default.write_text("# Director\nReturn ONLY a short cinematic prompt.", encoding="utf-8")
    transport = Lines()
    director = Director(transport, PromptLoader(default, tmp_path / "active.md"), "director@x")
    assert director.caption_image(crop).text is not None
    director.prewarm()
    assert transport.lines == ["background", "scene"]


def test_captions_and_descriptions_name_the_subject_by_apparent_age() -> None:
    """Post-S13 C2e (the Owner: "The director will say 'woman' even if the subject is young"): neither the caption
    request nor the director's appearance description offers an adult noun as the only way to name someone."""
    task = caption_messages("data:image/png;base64,AA", None)[0]["content"]
    assert "A woman with ..." not in task  # the one example every draft used to copy
    for word in ("A girl ...", "A teenage boy ...", "A young woman ...", "An older man ..."):
        assert word in task
    assert 'a child or a teenager is never "a woman" or "a man"' in task
    # Post-S13 C2f: the gender word plainly, "person" only when the photo does not show it; "older" needs signs of age.
    assert 'write "person" only when it does not' in task and '"older" only with visible signs of age' in task
    system = (REPO / "config" / "director.system.default.md").read_text(encoding="utf-8")
    # Post-S13 W1: the description's rules live in the description request alone (the appearance request).
    from i_am_the_director_now.steering.director import APPEARANCE_TASK

    assert "a girl, a boy, a teenage girl, a teenage boy" in APPEARANCE_TASK
    assert 'a child or a teenager is never "a woman" or "a man"' in APPEARANCE_TASK
    assert '"the girl", "the boy"' in system  # the action's short reference can follow such a description


# --- scenes use the cast -----------------------------------------------------------------------------------------


class CastRig(Rig):
    """The API rig with a cast (fake detector, canned captioner) and identity LoRAs loaded at launch."""

    def __init__(self, root: Path, loras=(ANNA, BEN)) -> None:
        super().__init__(root)
        self.director = RefDirector()
        self.loras = tuple(loras)
        self.captioner = CannedCaptioner()
        self.detector = FakeDetector()

    def factory(self, settings):
        cast_root = settings.cast_dir
        store = SqliteSceneStore.open(settings.state_db_file, MediaRoots.of(self.media, cast_root))
        cast = CastLibrary(cast_root, store, detector=self.detector, captioner=self.captioner)
        prompts = PromptCatalog.open(settings.config_dir, REPO / "config" / "director.system.default.md")
        self.runtime = SceneRuntime(director=self.director, renderer=self.renderer, media=self.media, gpu_bundle_id=GPU,
                                    store=store, prompts=prompts, identity_loras=self.loras, cast=cast)  # fmt: skip
        return self.runtime


def _client(rig):
    return TestClient(rig.app(web_dist=rig.settings.repo_root / "no-dist"), base_url=BASE)


def _png_bytes(size=(1200, 900), color=(120, 140, 160)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, "PNG")
    return buf.getvalue()


def _actor_with_views(c, name: str) -> dict:
    """An actor with a face crop and a full-body crop (two views), through the API."""
    actor = next(a for a in c.post("/api/cast/actors", json={"name": name}).json()["actors"] if a["name"] == name)
    for size, color in (((1200, 900), (120, 140, 160)), ((1200, 1800), (60, 80, 100))):  # a portrait, a tall full view
        r = c.post(f"/api/cast/actors/{actor['actor_id']}/photos",
                   files={"image": ("p.png", _png_bytes(size, color), "image/png")})  # fmt: skip
        assert r.status_code == 200, r.text
    photos = next(a for a in c.get("/api/cast").json()["actors"] if a["actor_id"] == actor["actor_id"])["photos"]
    r = c.put(f"/api/cast/photos/{photos[1]['photo_id']}/box", json={"framing": "body"})
    assert r.status_code == 200, r.text
    return next(a for a in r.json()["actors"] if a["actor_id"] == actor["actor_id"])


def test_the_cast_api(tmp_path) -> None:
    rig = CastRig(tmp_path)
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        view = c.get("/api/cast").json()
        assert view["available"] is True and view["actors"] == [] and "right to use" in view["note"]
        assert [l["id"] for l in view["loras"]] == ["anna-v1", "ben-v2"]
        assert c.post("/api/cast/actors", json={"name": ""}).status_code == 409
        actor = c.post("/api/cast/actors", json={"name": "Anna"}).json()["actors"][0]
        aid = actor["actor_id"]
        r = c.post(f"/api/cast/actors/{aid}/photos", files={"image": ("a.jpg", _jpeg(1200, 900), "image/jpeg")})
        assert r.status_code == 200, r.text
        photo = r.json()["actors"][0]["photos"][0]
        assert photo["box_origin"] == "proposed" and photo["crop"]["url"].startswith(f"/cast/{aid}/")
        img = c.get(photo["url"])
        assert img.status_code == 200 and img.headers["content-type"] == "image/png"
        assert img.headers["etag"] == f'"{photo["sha256"]}"'
        assert c.get(photo["url"], headers={"If-None-Match": f'"{photo["sha256"]}"'}).status_code == 304
        assert c.get(f"/cast/{aid}/..%2Fstate.sqlite3").status_code == 404
        assert c.get(f"/cast/{aid}/photo_0000000000000000.png").status_code == 404
        bad = c.post(f"/api/cast/actors/{aid}/photos", files={"image": ("a.txt", b"not an image", "text/plain")})
        assert bad.status_code == 422 and "unusable image" in bad.json()["detail"]
        assert c.put(f"/api/cast/photos/{photo['photo_id']}/box", json={"framing": "body"}).status_code == 200
        assert c.patch(f"/api/cast/photos/{photo['photo_id']}", json={"view": "sideways"}).status_code == 422
        edited = c.patch(f"/api/cast/photos/{photo['photo_id']}", json={"caption": "A woman, smiling."}).json()
        assert edited["actors"][0]["photos"][0]["training_caption"] == f"{actor['trigger']} A woman, smiling."
        assert c.patch(f"/api/cast/actors/{aid}", json={"trigger": "bad trigger"}).status_code == 409
        bound = c.patch(f"/api/cast/actors/{aid}", json={"lora": "anna-v1"}).json()["actors"][0]
        assert bound["lora_status"] == "bound anna-v1" and bound["lora_loaded"] is True
        assert c.patch(f"/api/cast/actors/{aid}", json={"lora": "nope"}).status_code == 409
        assert c.post(f"/api/cast/photos/{photo['photo_id']}/caption", content=b"{}",
                      headers={"Content-Type": "application/json"}).status_code == 200  # fmt: skip
        assert c.request("DELETE", f"/api/cast/photos/{photo['photo_id']}", content=b"{}",
                         headers={"Content-Type": "application/json"}).json()["actors"][0]["photos"] == []  # fmt: skip
        assert c.request("DELETE", f"/api/cast/actors/{aid}", content=b"{}",
                         headers={"Content-Type": "application/json"}).json()["actors"] == []  # fmt: skip
        assert c.patch(f"/api/cast/actors/{aid}", json={"name": "x"}).status_code == 404
        assert not (rig.settings.cast_dir / aid).exists()


def test_an_actor_fills_a_subject_with_views_and_binds_its_lora(tmp_path) -> None:
    rig = CastRig(tmp_path)
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        rig.wait_published(_seed(c, prompt=SEED).json()["revision"])
        anna = _actor_with_views(c, "Anna")
        assert anna["views"] == ["face", "full"]
        c.patch(f"/api/cast/actors/{anna['actor_id']}", json={"lora": "anna-v1"})
        r = c.post("/api/references/actor", json={"actor": anna["actor_id"]})
        assert r.status_code == 200, r.text
        slot = r.json()["slots"][0]
        assert (slot["label"], slot["role"], slot["actor_id"], slot["views"]) == ("Anna", "subject", anna["actor_id"],
                                                                                  ["face", "full"])  # fmt: skip
        assert slot["lora"]["status"] == "bound" and slot["lora"]["trigger"] == "ohwx woman"
        again = c.post("/api/references/actor", json={"actor": anna["actor_id"]})
        assert again.status_code == 409 and "once" in again.json()["detail"]
        record = _direct(rig, c, "Anna waves")
        assert rig.renderer.requests[-1].prompt.startswith("Anna (ohwx woman): a person.")
        recorded = record.references["slots"][0]
        assert recorded["actor_id"] == anna["actor_id"] and [v["kind"] for v in recorded["views"]] == ["face", "full"]
        assert record.references["change"] == "user_supplied" and record.references["views_sha256"]
        stored = rig.runtime.store.references(record.epoch)[0]
        assert stored.actor_id == anna["actor_id"] and [v.kind for v in stored.views] == ["face", "full"]
        assert all(Path(v.path).is_relative_to(rig.settings.cast_dir) for v in stored.views)
        # An actor whose LoRA is not loaded in this launch: filled, not bound.
        ben = _actor_with_views(c, "Ben")
        rig.runtime.cast.rows.update_actor(ben["actor_id"], {"lora_id": "gone-v9"})
        slot = c.post("/api/references/actor", json={"actor": ben["actor_id"]}).json()["slots"][1]
        assert slot["label"] == "Ben" and slot["lora"] is None
        empty = c.post("/api/cast/actors", json={"name": "Cleo"}).json()["actors"]
        cleo = next(a for a in empty if a["name"] == "Cleo")
        none = c.post("/api/references/actor", json={"actor": cleo["actor_id"]})
        assert none.status_code == 409 and "no cropped photo" in none.json()["detail"]
        assert c.post("/api/references/actor", json={"actor": "actor_00000000000000ff"}).status_code == 404


def test_a_new_scene_starts_with_cast_actors(tmp_path) -> None:
    rig = CastRig(tmp_path)
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        anna = _actor_with_views(c, "Anna")
        files = {"image": ("photo.jpg", _jpeg(), "image/jpeg")}
        r = c.post("/api/seed", files=files, data={"seed_prompt": SEED, "cast": json.dumps([anna["actor_id"]])})
        assert r.status_code == 202, r.text
        opening = rig.wait_published(r.json()["revision"])
        assert opening.references["source"] == "user" and opening.references["slots"][0]["label"] == "Anna"
        assert c.post("/api/seed", files=files, data={"cast": "[1]"}).status_code == 422
        unknown = c.post("/api/seed", files=files, data={"cast": json.dumps(["actor_00000000000000ff"])})
        assert unknown.status_code == 422 and "no such actor" in unknown.json()["detail"]


def test_views_reach_the_reference_sheet_and_are_verified_at_each_render(tmp_path) -> None:
    face, full = tmp_path / "face.png", tmp_path / "full.png"
    Image.new("RGB", (768, 448), (200, 10, 10)).save(face)
    Image.new("RGB", (448, 768), (10, 200, 10)).save(full)
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
    image = ReferenceImage("upload_00000000000000aa", "subject", "Anna", str(face), sha(face), 768, 448,
                           actor_id="actor_00000000000000aa",
                           views=(ReferenceView("face", str(face), sha(face)), ReferenceView("full", str(full), sha(full))))  # fmt: skip
    slots = refs.msr_slots([(SimpleNamespace(path=str(face)), image)], None)
    assert [v["kind"] for v in slots[0]["views"]] == ["face", "full"]
    source = rs.SheetSource.from_slot(slots[0])
    assert [v.kind for v in source.ordered_views] == ["face", "full"]
    assert _with_verified_views(image) == image
    full.write_bytes(b"changed")  # a re-cropped or deleted view is left out; one view alone is no view set
    assert _with_verified_views(image).views == ()
    plain = ReferenceImage("upload_00000000000000bb", "subject", "Ben", str(face), sha(face), 768, 448)
    assert "views" not in refs.msr_slots([(SimpleNamespace(path=str(face)), plain)], None)[0]
    assert "actor_id" not in plain.to_json() and "views" not in plain.to_json()
    with pytest.raises(refs.ReferenceRejected, match="cannot be the background"):
        refs.check_set([ReferenceImage(image.ref_id, "background", "Anna", image.path, image.sha256, 1, 1,
                                       actor_id=image.actor_id)])  # fmt: skip


def test_a_record_without_actors_is_exactly_as_before() -> None:
    plain = (ReferenceImage("upload_00000000000000aa", "subject", "Anna", "C:\\m\\a.png", "a" * 64, 10, 10),)
    record = refs.record_for(plain, "C:\\m\\u.png", "u" * 64, None)
    assert "views_sha256" not in record and set(record["slots"][0]) == {"slot", "ref_id", "role", "label", "sha256",
                                                                         "description_sha256"}  # fmt: skip
    actor = (plain[0].__class__(*[getattr(plain[0], f) for f in ("ref_id", "role", "label", "path", "sha256", "width",
                                                                 "height")], actor_id="actor_00000000000000aa"),)  # fmt: skip
    changed = refs.record_for(actor, "C:\\m\\u.png", "u" * 64, record["set_sha256"])
    assert changed["change"] == "user_supplied" and changed["views_sha256"]
    same = refs.record_for(actor, "C:\\m\\u.png", "u" * 64, record["set_sha256"], previous_views=changed["views_sha256"])
    assert same["change"] is None


def test_identity_hold_composes_the_actors_views_into_the_reference_sheet(tmp_path) -> None:
    """With Ingredients on, an actor's subject gets one sheet panel per view (face close-up, full body)."""
    from .test_ingredients import HOLD_SHEET, SHEET

    class SheetRig(CastRig):
        def factory(self, settings):
            store = SqliteSceneStore.open(settings.state_db_file, MediaRoots.of(self.media, settings.cast_dir))
            cast = CastLibrary(settings.cast_dir, store, detector=self.detector, captioner=self.captioner)
            prompts = PromptCatalog.open(settings.config_dir, REPO / "config" / "director.system.default.md")
            self.runtime = SceneRuntime(director=self.director, renderer=self.renderer, media=self.media,
                                        gpu_bundle_id=GPU, store=store, prompts=prompts, identity_loras=self.loras,
                                        cast=cast, reference_sheet=SHEET, hold_bundles={False: GPU,
                                                                                        "ingredients": HOLD_SHEET})  # fmt: skip
            return self.runtime

    rig = SheetRig(tmp_path)
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        assert c.put("/api/settings/identity-hold", json={"enabled": True}).status_code == 200
        rig.wait_published(_seed(c, prompt=SEED).json()["revision"])
        for slot in c.get("/api/references").json()["slots"]:  # W27: the starting image's face, removed
            assert slot["from_start"] and _delete(c, slot["ref_id"]).status_code == 200
        anna = _actor_with_views(c, "Anna")
        assert c.post("/api/references/actor", json={"actor": anna["actor_id"]}).status_code == 200
        record = _direct(rig, c, "Anna waves")
    request = rig.renderer.requests[-1]
    assert request.reference_sheet is not None and request.model_bundle_id == HOLD_SHEET
    sheet = record.recipe["sheet"]
    assert [(p["slot"], p["kind"]) for p in sheet["panels"]] == [(1, "face"), (1, "full")] and sheet["views"] == "multi"
    assert request.prompt.startswith("Reference sheet: Black background, no text. Panel 1: Anna, a close-up of the face. "
                                     "Panel 2: Anna, full view.")  # fmt: skip
