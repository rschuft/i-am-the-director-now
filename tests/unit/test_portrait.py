"""An actor's portrait made by their LoRA (post-S13 P1): the frame choice, the job (Make portrait and after a training),
the photo it adds (cropped, marked), the refusals and the API. Fake renderer, fake detector and fake frames: no GPU,
no FFmpeg (``tests/contract/test_portrait_frames.py`` decodes a real clip)."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from i_am_the_director_now.cast import geometry as geo
from i_am_the_director_now.cast import portrait
from i_am_the_director_now.domain.types import IdentityLora

from .test_api import BASE, TIMEOUT, _jpeg, _seed
from .test_cast import CastRig, _png_bytes
from .test_training import TrainRig, _ready_actor, _wait_job
from .training_fakes import train_ok

WREN = IdentityLora("wren-v1", "wrnzq", "3" * 64, 1.0)  # a fictional actor's LoRA


def _frames(indices=(8, 12, 16), size=portrait.SIZE):
    return [(i, Image.new("RGB", size, (150, 150, 150))) for i in indices]


def _face(x, y, w, h, score):
    return geo.Face(x, y, w, h, score, ())


# --- the frame choice ---------------------------------------------------------------------------------------------


def test_the_frame_is_one_whole_large_face_with_the_best_score_later_on_a_tie() -> None:
    w, h = portrait.SIZE
    faces = {
        8: [],  # nobody yet
        12: [_face(400, 100, 150, 190, 0.99), _face(700, 100, 150, 190, 0.99)],  # two faces
        16: [_face(450, 100, 40, 50, 0.99)],  # too small (under 15% of the height)
        20: [_face(-30, 100, 150, 190, 0.99)],  # cut by the edge: still stepping in
        24: [_face(430, 120, 150, 190, 0.80)],
        28: [_face(440, 110, 150, 190, 0.93)],
        32: [_face(445, 112, 150, 190, 0.93)],  # the same score, later: taken
        36: [_face(445, 112, 150, 190, 0.70)],
    }
    frames = _frames(sorted(faces))
    images = {id(img): i for i, img in frames}
    choice, seen = portrait.choose_frame(frames, lambda img: faces[images[id(img)]])
    assert choice is not None and choice.index == 32 and choice.face.score == 0.93
    assert seen == {"sampled": 8, "candidates": 4}
    assert portrait.MIN_FACE_FRACTION * h > 50 and w > 1000  # frame 16's 50 px face is too small
    none, seen = portrait.choose_frame(_frames((8, 12)), lambda img: [])
    assert none is None and seen == {"sampled": 2, "candidates": 0}


def test_the_backdrop_is_a_plain_grey_frame_of_the_render_size(tmp_path) -> None:
    path = portrait.backdrop(tmp_path / "b" / "backdrop.png")
    with Image.open(path) as image:
        assert image.size == portrait.SIZE and image.mode == "RGB"
        pixels = np.asarray(image, dtype=np.int16)
    centre = pixels[portrait.SIZE[1] // 2 - 5:portrait.SIZE[1] // 2 + 5, portrait.SIZE[0] // 2 - 5:portrait.SIZE[0] // 2 + 5]
    assert np.abs(centre - np.array(portrait.BACKDROP_GREY)).max() <= 3
    assert 120 < pixels[0, 0].mean() < pixels[portrait.SIZE[1] // 2, portrait.SIZE[0] // 2].mean()  # darker edges
    assert np.abs(pixels[:, :, 0] - pixels[:, :, 2]).max() <= 10  # neutral: no colour cast
    assert "{trigger}" in portrait.PROMPT and len(portrait.PROMPT.format(trigger="wrnzq")) < 500


# --- the job through the API --------------------------------------------------------------------------------------


class PortraitRig(CastRig):
    """The cast API rig with the Wren LoRA loaded and a portrait runner (fake frames)."""

    def __init__(self, root: Path, loras=(WREN,)) -> None:
        super().__init__(root, loras=loras)
        self.frames = _frames()
        self.extracted: list[Path] = []

    def factory(self, settings):
        runtime = super().factory(settings)
        add_portraits(self, runtime)
        return runtime


def add_portraits(rig, runtime) -> None:
    def extract(video):
        rig.extracted.append(Path(video))
        assert Path(video).is_file()
        return rig.frames

    runtime.portraits = portrait.PortraitRunner(runtime.cast, runtime, work_root=Path(rig.media.uploads_root).parent
                                                / portrait.ROOT_DIR, extract=extract, seeds=iter(range(101, 200)).__next__)


def _client(rig):
    return TestClient(rig.app(web_dist=rig.settings.repo_root / "no-dist"), base_url=BASE)


def _actor(c, name="Wren", lora="wren-v1") -> str:
    aid = next(a for a in c.post("/api/cast/actors", json={"name": name}).json()["actors"] if a["name"] == name)["actor_id"]
    if lora:
        r = c.patch(f"/api/cast/actors/{aid}", json={"lora": lora})
        assert r.status_code == 200, r.text
    return aid


def _wait_portrait(c) -> dict:
    deadline = time.monotonic() + TIMEOUT
    while True:
        view = c.get("/api/cast").json()
        if view["portraits"]["running"] is None:
            return view
        assert time.monotonic() < deadline
        threading.Event().wait(0.02)


def _actor_view(view, aid):
    return next(a for a in view["actors"] if a["actor_id"] == aid)


def test_make_portrait_adds_a_cropped_marked_photo_and_the_actor_can_join_a_scene(tmp_path) -> None:
    rig = PortraitRig(tmp_path)
    gate = threading.Event()
    rig.renderer.gates["seeded_opening"] = gate
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        aid = _actor(c)
        before = _actor_view(c.get("/api/cast").json(), aid)
        assert before["ready"] == 0 and before["photos"] == [] and before["lora_loaded"] is True
        r = c.post(f"/api/cast/actors/{aid}/portrait")
        assert r.status_code == 202, r.text
        running = r.json()["portraits"]["running"]
        assert running["actor_id"] == aid and running["lora_id"] == "wren-v1" and running["running"]
        assert "Wren's portrait" in rig.runtime.renders_paused
        refused = _seed(c, prompt="she waves")  # no new scene while the portrait renders
        assert refused.status_code in (409, 422) and "portrait" in refused.json()["detail"]
        again = c.post(f"/api/cast/actors/{aid}/portrait")
        assert again.status_code == 409 and "one is made at a time" in again.json()["detail"]
        assert c.request("DELETE", f"/api/cast/actors/{aid}", json={}).status_code == 409
        gate.set()
        view = _wait_portrait(c)
        last = view["portraits"]["last"][aid]
        assert last["state"] == "done" and last["frame"] == 16 and "Portrait made by LoRA wren-v1" in last["message"]
        assert rig.runtime.renders_paused is None
        actor = _actor_view(view, aid)
        assert actor["ready"] == 1 and len(actor["photos"]) == 1
        photo = actor["photos"][0]
        assert photo["crop"] is not None and photo["box_origin"] == "proposed" and photo["framing"] == "head"
        assert photo["portrait"]["lora_id"] == "wren-v1" and photo["portrait"]["seed"] == 101
        assert photo["portrait"]["frame"] == 16 and photo["portrait"]["candidates"] == 3
        assert (photo["width"], photo["height"]) == portrait.SIZE
        # The render: one seeded opening outside any scene, on the plain bundle, the LoRA called by its trigger.
        request = rig.renderer.requests[-1]
        assert request.mode == "seeded_opening" and request.model_bundle_id == rig.runtime._plain_bundle
        assert request.prompt.startswith("wrnzq, a person, walks into the frame")
        assert (request.width, request.height, request.output_frames) == (*portrait.SIZE, portrait.FRAMES)
        work = Path(rig.media.uploads_root).parent / portrait.ROOT_DIR
        assert Path(request.conditioning[0].path).is_relative_to(work.resolve())  # the backdrop, in the media root
        assert rig.extracted and not any(work.iterdir())  # the working files are gone
        # The actor now joins a scene (the References picker offers actors with a cropped photo).
        seeded = c.post("/api/seed", files={"image": ("photo.jpg", _jpeg(), "image/jpeg")},
                        data={"seed_prompt": "she waves", "cast": json.dumps([aid])})
        assert seeded.status_code == 202, seeded.text
        record = rig.runtime.wait_for_revision(seeded.json()["revision"], TIMEOUT)
        assert record.status == "published", (record.error, record.result)
        # The portrait is deleted like any photo.
        r = c.request("DELETE", f"/api/cast/photos/{photo['photo_id']}", json={})
        assert r.status_code == 200 and _actor_view(r.json(), aid)["ready"] == 0


def test_no_face_adds_no_photo_and_says_so(tmp_path) -> None:
    rig = PortraitRig(tmp_path)
    rig.detector.faces = []  # the render shows nobody the detector finds
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        aid = _actor(c)
        assert c.post(f"/api/cast/actors/{aid}/portrait").status_code == 202
        view = _wait_portrait(c)
        last = view["portraits"]["last"][aid]
        assert last["state"] == "no_face" and last["label"] == "No face found"
        assert "no photo was added" in last["message"] and "Make portrait" in last["message"]
        assert _actor_view(view, aid)["photos"] == [] and rig.runtime.renders_paused is None
        # Two faces in the frame the choice took (it saw one): nothing is kept either.
        frame_ids = {id(image) for _, image in rig.frames}
        rig.detector.faces = lambda image: ([_face(400, 100, 150, 190, 0.9)] if id(image) in frame_ids
                                            else [_face(300, 100, 150, 190, 0.9), _face(600, 100, 150, 190, 0.9)])
        assert c.post(f"/api/cast/actors/{aid}/portrait").status_code == 202
        view = _wait_portrait(c)
        assert view["portraits"]["last"][aid]["state"] == "no_face" and _actor_view(view, aid)["photos"] == []
        assert rig.renderer.requests[-1].seed != rig.renderer.requests[-2].seed  # each try is a new render


def test_portraits_are_refused_without_a_loaded_lora_or_while_a_segment_renders(tmp_path) -> None:
    rig = PortraitRig(tmp_path)
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        bare = _actor(c, "Bea", lora=None)
        r = c.post(f"/api/cast/actors/{bare}/portrait")
        assert r.status_code == 409 and "has no LoRA" in r.json()["detail"]
        assert c.post("/api/cast/actors/actor_ffffffffffffffff/portrait").status_code == 404
        aid = _actor(c)
        rig.runtime.identity_loras = ()  # the LoRA is bound but not loaded in this launch
        r = c.post(f"/api/cast/actors/{aid}/portrait")
        assert r.status_code == 409 and "not loaded" in r.json()["detail"]
        rig.runtime.identity_loras = (WREN,)
        gate = threading.Event()
        rig.renderer.gates["seeded_opening"] = gate
        assert _seed(c, prompt="she waves").status_code == 202
        r = c.post(f"/api/cast/actors/{aid}/portrait")
        assert r.status_code == 409 and "segment is being made" in r.json()["detail"]
        gate.set()
        assert not any(r.job_id.startswith("portrait_") for r in rig.renderer.requests)


def test_a_view_without_portraits_says_none(tmp_path) -> None:
    rig = CastRig(tmp_path, loras=(WREN,))
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        assert c.get("/api/cast").json()["portraits"] is None
        aid = _actor(c)
        assert c.post(f"/api/cast/actors/{aid}/portrait").status_code == 409


# --- after a training ---------------------------------------------------------------------------------------------


class TrainPortraitRig(TrainRig):
    def __init__(self, root: Path) -> None:
        super().__init__(root)
        self.frames = _frames()
        self.extracted: list[Path] = []

    def factory(self, settings):
        runtime = super().factory(settings)
        add_portraits(self, runtime)
        return runtime


def test_a_finished_training_makes_a_portrait_with_the_new_lora_before_rendering_resumes(tmp_path) -> None:
    rig = TrainPortraitRig(tmp_path)
    rig.script = train_ok
    seen: dict = {}
    original = rig.renderer.render

    def render(request, **kw):
        seen["paused"] = rig.runtime.renders_paused
        seen["label"] = rig.runtime.training.view()["running"]["label"]
        return original(request, **kw)

    rig.renderer.render = render
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        actor = _ready_actor(c, "Wren")
        aid = actor["actor_id"]
        assert c.post(f"/api/cast/actors/{aid}/train").status_code == 202
        view = _wait_job(c)
        assert view["training"]["last"][aid]["state"] == "done"
        assert seen["paused"] and "LoRA trains" in seen["paused"]  # the training's own pause, still held
        assert seen["label"] == "Making a portrait with the new LoRA"
        assert rig.runtime.renders_paused is None
        last = view["portraits"]["last"][aid]
        assert last["state"] == "done" and last["after_training"] is True and last["lora_id"] == f"{aid}-1"
        photos = _actor_view(view, aid)["photos"]
        made = [p for p in photos if p["portrait"]]
        assert len(photos) == 10 and len(made) == 1 and made[0]["portrait"]["lora_id"] == f"{aid}-1"
        request = rig.renderer.requests[-1]
        assert request.prompt.startswith(f"{actor['trigger']}, a person, walks into the frame")
        assert request.model_bundle_id == "ltx25-distilled@7ea1fed00b1b"  # the re-selected bundle with the new LoRA


def test_a_training_whose_lora_is_not_loaded_says_why_there_is_no_portrait(tmp_path) -> None:
    rig = TrainPortraitRig(tmp_path)
    rig.reselect = lambda: __import__("i_am_the_director_now.domain.runtime", fromlist=["GpuSelection"]).GpuSelection(
        "ltx25-distilled@7ea1fed00b1b", (), None, None)  # fmt: skip
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        aid = _ready_actor(c, "Wren")["actor_id"]
        assert c.post(f"/api/cast/actors/{aid}/train").status_code == 202
        view = _wait_job(c)
        assert view["training"]["last"][aid]["state"] == "done"
        last = view["portraits"]["last"][aid]
        assert last["state"] == "failed" and "not loaded" in last["message"]
        assert not any(p["portrait"] for p in _actor_view(view, aid)["photos"])
        assert not any(r.job_id.startswith("portrait_") for r in rig.renderer.requests)


def test_a_stopped_apps_working_files_are_removed(tmp_path) -> None:
    left = tmp_path / "portraits" / "portrait_0123456789abcdef"
    left.mkdir(parents=True)
    (left / "backdrop.png").write_bytes(_png_bytes((64, 64)))
    runner = portrait.PortraitRunner(None, None, work_root=tmp_path / "portraits", extract=lambda v: [])
    assert not (tmp_path / "portraits").exists() and runner.view()["running"] is None


# --- a portrait is never trained on (post-S13 P1b) -----------------------------------------------------------------


def _row(i: int, *, portrait: bool = False, caption: str | None = "a person") -> dict:
    return {"photo_id": f"photo_{i:016x}", "crop_file": f"c{i}.png", "crop_sha256": "ab" * 32, "caption": caption,
            "crop_width": 768, "crop_height": 448, "portrait_json": '{"lora_id": "wren-v1"}' if portrait else None}


def test_portraits_count_nowhere_in_a_training_set(tmp_path) -> None:
    from i_am_the_director_now.training import dataset

    only = dataset.readiness([_row(1, portrait=True, caption=None)])
    assert only["ready"] == 0 and only["cropped"] == 0 and only["portraits"] == 1 and not only["can_train"]
    assert only["note"] == ("Add photos: 0 of the 8 needed are cropped and captioned. The 1 portrait made by the LoRA "
                            "does not count: a LoRA is trained on photos of the actor only.")
    eight = dataset.readiness([_row(i) for i in range(8)] + [_row(9, portrait=True), _row(10, portrait=True)])
    assert eight["ready"] == 8 and eight["can_train"] and eight["portraits"] == 2 and "portrait" not in eight["note"]
    waiting = dataset.readiness([_row(1), _row(2, caption=None), _row(3, portrait=True, caption=None)])
    assert waiting["note"].startswith("1 of 8 photos are ready; 1 still wait for a caption")  # the portrait waits for none
    assert not dataset.usable(_row(1, portrait=True))  # even with a caption (a pre-P1b row)
    for i in (1, 2):
        (tmp_path / f"c{i}.png").write_bytes(b"x")
    rows = [dict(_row(1), crop_sha256=hashlib.sha256(b"x").hexdigest()),
            dict(_row(2, portrait=True), crop_sha256=hashlib.sha256(b"x").hexdigest())]
    assert [s.photo_id for s in dataset.stills_of(rows, tmp_path)] == [rows[0]["photo_id"]]


def test_a_portrait_gets_no_caption_and_the_training_set_leaves_it_out(tmp_path) -> None:
    rig = PortraitRig(tmp_path)
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        aid = _actor(c)
        assert c.post(f"/api/cast/actors/{aid}/portrait").status_code == 202
        view = _wait_portrait(c)
        actor = _actor_view(view, aid)
        photo = actor["photos"][0]
        assert rig.runtime.cast.wait_captions(TIMEOUT) and rig.captioner.calls == []  # nothing was drafted
        assert photo["caption"] is None and photo["caption_status"] is None
        assert actor["training_set"]["ready"] == 0 and actor["training_set"]["portraits"] == 1
        assert "does not count" in actor["training_set"]["note"]
        r = c.patch(f"/api/cast/photos/{photo['photo_id']}", json={"caption": "a man in a blue shirt"})
        assert r.status_code == 409 and "not used for training" in r.json()["detail"]
        r = c.post(f"/api/cast/photos/{photo['photo_id']}/caption", json={})
        assert r.status_code == 409 and "not used for training" in r.json()["detail"]
        r = c.patch(f"/api/cast/photos/{photo['photo_id']}", json={"view": "three_quarter"})  # the view stays editable
        assert r.status_code == 200, r.text


def test_cancel_is_refused_while_the_new_loras_portrait_renders(tmp_path) -> None:
    rig = TrainPortraitRig(tmp_path)
    gate = threading.Event()
    rig.renderer.gates["seeded_opening"] = gate
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        aid = _ready_actor(c, "Wren")["actor_id"]
        assert c.post(f"/api/cast/actors/{aid}/train").status_code == 202
        deadline = time.monotonic() + TIMEOUT
        while True:
            job = c.get("/api/cast").json()["training"]["running"]
            if job is not None and job["label"] == "Making a portrait with the new LoRA":
                break
            assert time.monotonic() < deadline
            threading.Event().wait(0.02)
        assert job["cancellable"] is False and "cannot be stopped" in job["cancel_note"]
        r = c.post("/api/cast/training/cancel")
        assert r.status_code == 409 and "cannot be stopped" in r.json()["detail"]
        gate.set()
        view = _wait_job(c)
        assert view["training"]["last"][aid]["state"] == "done"
        assert view["portraits"]["last"][aid]["state"] == "done"
        actor = _actor_view(view, aid)
        assert actor["training_set"]["ready"] == 9 and actor["training_set"]["portraits"] == 1
