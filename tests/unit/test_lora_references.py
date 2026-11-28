"""The reference image and sidecar saved with an actor's LoRA (post-S13 P3): the photo a training saves, the LoRA's name
from the actor's, the sidecar (atomic, a corrupt one), the LoRA discovery accepting them, an actor joining scenes and
Generate with only the LoRA's image, choosing one in the Cast, LoRAs without an actor (a cleared cast, an actor deleted
on purpose) and Restore actor; and (post-S13 P1b, kept) photos made by a LoRA never counting for training. No GPU."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from i_am_the_director_now.cast import geometry as geo
from i_am_the_director_now.cast import lora_references as lr
from i_am_the_director_now.cast.library import CastLibrary, CastRejected
from i_am_the_director_now.domain.runtime import SceneRuntime
from i_am_the_director_now.imagegen.sheets import SheetLibrary
from i_am_the_director_now.models.overrides import HashCache, select_lora_slot
from i_am_the_director_now.persistence.store import MediaRoots, SqliteSceneStore
from i_am_the_director_now.steering.prompts import PromptCatalog
from i_am_the_director_now.training import dataset, export, jobs

from .test_api import BASE, GPU, REPO, TIMEOUT, _jpeg
from .test_cast import FakeDetector, _png_bytes
from .test_training import JobRig, TrainRig, _metadata, _ready_actor, _transformer_header, _wait_job
from .training_fakes import lora_tensors, write_safetensors


# --- naming (item 6) -------------------------------------------------------------------------------------------


def test_a_new_lora_is_named_after_its_actor_and_never_collides(tmp_path) -> None:
    trained = tmp_path / "trained"
    assert export.slug("Wren") == "wren" and export.slug("Zoë O'Hara-Smith") == "zoe-o-hara-smith"
    assert export.slug("  ") == "actor" and export.slug("李") == "actor" and len(export.slug("x" * 99)) == 40
    assert export.new_lora_id(trained, "Wren", lambda: "3f9a") == "wren-3f9a"
    (trained / "wren-3f9a").mkdir(parents=True)
    (trained / "retired" / "wren-77c1").mkdir(parents=True)  # a retired name stays taken too
    again = iter(["3f9a", "77c1", "0b2e"])
    assert export.new_lora_id(trained, "Wren", lambda: next(again)) == "wren-0b2e"
    upper = iter(["3F9A", "aaaa"])  # names are compared without case
    assert export.new_lora_id(trained, "WREN", lambda: next(upper)) == "wren-aaaa"
    # Two actors called Wren: one folder each, each found by its header, whatever the name says.
    weights = write_safetensors(tmp_path / "w.safetensors", lora_tensors())
    a, b = "actor_00000000000000aa", "actor_00000000000000bb"
    first = export.install(trained, a, "wren-1111", weights, _metadata(actor=a))
    second = export.install(trained, b, "wren-2222", weights, _metadata(actor=b))
    assert [p.name for p in export.actor_loras(trained, a)] == ["wren-1111"]
    assert [p.name for p in export.actor_loras(trained, b)] == ["wren-2222"]
    third = export.install(trained, a, "wren-3333", weights, _metadata(actor=a))  # Train again: the first one retires
    assert (trained / "retired" / "wren-1111").is_dir() and first.name != third.name and second.is_dir()
    # An actor's LoRA of the old naming is still found by its name when its header names nobody.
    old = trained / "actor_00000000000000cc-1"
    old.mkdir()
    write_safetensors(old / "actor_00000000000000cc-1.safetensors", lora_tensors())
    assert export.lora_actor_id(old) == "actor_00000000000000cc"


def test_a_deleted_actors_new_named_loras_are_removed_at_the_next_start(tmp_path) -> None:
    training, trained = tmp_path / "training", tmp_path / "trained"
    weights = write_safetensors(tmp_path / "w.safetensors", lora_tensors())
    a = "actor_00000000000000aa"
    export.install(trained, a, "wren-1111", weights, _metadata(actor=a))
    export.install_result(training, "wren-1111", {"schema": export.RESULT_SCHEMA, "actor_id": a}, [])
    export.install(trained, "actor_00000000000000bb", "ash-2222", weights, _metadata(actor="actor_00000000000000bb"))
    export.schedule_removal(training, a)
    assert export.purge_scheduled(training, trained) == ["wren-1111"]
    assert sorted(p.name for p in trained.iterdir() if not p.name.startswith(".")) == ["ash-2222", "retired"]
    assert not (training / "results" / "wren-1111").exists()


# --- the sidecar and the reference image (items 2, 7) ----------------------------------------------------------


def _row(tmp_path: Path, photo_id: str, *, view_face=True, score=0.9, upscaled=0, position=1, box=None) -> dict:
    folder = tmp_path / "cast" / "actor_00000000000000aa"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{photo_id}.png").write_bytes(_png_bytes((1200, 900), (int(score * 200) % 255, 90, 120)))
    (folder / f"{photo_id}.crop-00000001.png").write_bytes(_png_bytes((768, 448), (position * 9 % 255, 9, 9)))
    box = box or {"x": 100, "y": 50, "w": 900, "h": 525}
    face = {"x": 450, "y": 150, "w": 200, "h": 250, "score": score, "landmarks": []}
    return {"photo_id": photo_id, "actor_id": "actor_00000000000000aa", "position": position, "file": f"{photo_id}.png",
            "crop_file": f"{photo_id}.crop-00000001.png", "box_json": json.dumps(box),
            "faces_json": json.dumps({"faces": [face]}), "framing": "head", "orientation": "landscape",
            "view": "face" if view_face else "profile", "width": 1200, "height": 900, "crop_width": 768,
            "crop_height": 448, "upscaled": upscaled}  # fmt: skip


def test_the_training_saves_the_clearest_face_of_its_set(tmp_path) -> None:
    rows = [_row(tmp_path, "photo_0000000000000001", view_face=False, score=0.99, position=1),
            _row(tmp_path, "photo_0000000000000002", score=0.8, upscaled=1, position=2),
            _row(tmp_path, "photo_0000000000000003", score=0.85, position=3),
            _row(tmp_path, "photo_0000000000000004", score=0.95, position=4),
            {"photo_id": "photo_0000000000000005", "crop_file": None, "box_json": None}]  # fmt: skip
    best = lr.best_photo(rows, lambda r: r["view"])
    assert best["photo_id"] == "photo_0000000000000004"  # a face close-up, not enlarged, the best score
    assert lr.best_photo([rows[4]], lambda r: None) is None


def test_the_sidecar_is_written_atomically_and_a_corrupt_one_is_read_as_none(tmp_path) -> None:
    trained, training = tmp_path / "trained", tmp_path / "training"
    weights = write_safetensors(tmp_path / "w.safetensors", lora_tensors())
    folder = export.install(trained, "actor_00000000000000aa", "wren-1111", weights, _metadata())
    store = lr.LoraStore(trained, training)
    row = _row(tmp_path, "photo_0000000000000001")
    side = store.save_reference("wren-1111", row, tmp_path / "cast" / row["actor_id"], "face", lr.ORIGIN_TRAINING,
                                actor={"actor_id": row["actor_id"], "name": "Wren", "trigger": "wrenkq"},
                                extra={"trained_at": "2026-11-25T10:00:00Z", "family": "ltx"})  # fmt: skip
    assert sorted(p.name for p in folder.iterdir()) == ["actor.json", "reference-crop.png", "reference.png",
                                                        "wren-1111.safetensors"]  # fmt: skip
    assert not any((trained / ".staging").iterdir())  # nothing left half-written
    assert side["actor"] == {"actor_id": row["actor_id"], "name": "Wren", "trigger": "wrenkq"}
    ref = store.get("wren-1111")
    assert ref["box"] == json.loads(row["box_json"]) and ref["face"]["score"] == 0.9 and ref["origin"] == "training"
    assert ref["photo_sha256"] == hashlib.sha256((folder / "reference.png").read_bytes()).hexdigest()
    # The discovery still takes the folder (the sidecar files are allowed in a trained folder only).
    found, reports = select_lora_slot(tmp_path / "overrides", _transformer_header(tmp_path), HashCache(tmp_path / "h.json"),
                                      trained=trained)  # fmt: skip
    assert [lo.id for lo in found] == ["wren-1111"], reports
    # A changed reference file is no reference; a corrupt sidecar reads as none and is listed by its id.
    (folder / "reference.png").write_bytes(_png_bytes((64, 64)))
    assert store.get("wren-1111") is None
    (folder / "actor.json").write_text("{not json", encoding="utf-8")
    assert store.sidecar("wren-1111") == (None, lr.SIDECAR_UNREADABLE)
    entry = store.scan()[0]
    assert entry["lora_id"] == "wren-1111" and entry["sidecar"] == "unreadable" and entry["reference"] is False
    assert entry["actor_id"] == "actor_00000000000000aa" and entry["trigger"] == "adarxk"  # from the LoRA's header
    # Writing again replaces the corrupt sidecar.
    store.write_sidecar("wren-1111", {"actor": {"name": "Wren"}})
    assert store.sidecar("wren-1111")[1] == lr.SIDECAR_OK
    # A LoRA the app did not train keeps its files in the app's own folder.
    store.save_reference("theirs", row, tmp_path / "cast" / row["actor_id"], "face", lr.ORIGIN_CHOSEN)
    assert (training / "lora-references" / "theirs" / "actor.json").is_file() and store.get("theirs") is not None
    with pytest.raises(ValueError):
        store.folder("..")


def test_a_finished_training_saves_the_sidecar_and_one_of_its_photos(tmp_path) -> None:
    rig = JobRig(tmp_path)
    try:
        rig.cast.lora_refs = lr.LoraStore(rig.settings.trained_lora_dir, rig.settings.training_dir)
        aid = rig.actor(name="Wren")
        trigger = rig.cast.rows.actor(aid)["trigger"]
        rig.host.loaded = ["wren-0001"]
        rig.runner.start(aid)
        job = rig.wait()
        assert job["state"] == "done" and job["lora_id"] == "wren-0001", job
        folder = rig.settings.trained_lora_dir / "wren-0001"
        assert sorted(p.name for p in folder.iterdir()) == ["actor.json", "reference-crop.png", "reference.png",
                                                            "wren-0001.safetensors"]  # fmt: skip
        side = json.loads((folder / "actor.json").read_text(encoding="utf-8"))
        assert side["actor"] == {"actor_id": aid, "name": "Wren", "trigger": trigger}
        assert side["family"] == "ltx" and side["base_video_model"] == "ltx-2.5" and side["trained_at"]
        photos = {p["photo_id"]: p for p in rig.cast.rows.photos(aid)}
        assert side["reference"]["photo_id"] in photos and side["reference"]["origin"] == "training"
        source = photos[side["reference"]["photo_id"]]
        assert (folder / "reference-crop.png").read_bytes() == (rig.cast.root / aid / source["crop_file"]).read_bytes()
        assert export.header_metadata(folder / "wren-0001.safetensors")["iatdn.actor_name"] == "Wren"
        view = rig.cast.actor_view(aid, ["wren-0001"])
        assert view["lora_reference"]["origin"] == "training" and view["scene_image"] == "photos"  # own photos win
        # The reference is not another training photo: the set is the actor's photos, as before.
        assert dataset.readiness(rig.cast.rows.photos(aid))["ready"] == 9
    finally:
        rig.close()


# --- an actor joins scenes with the LoRA's image (item 3) ---------------------------------------------------------


def _cast(tmp_path: Path) -> CastLibrary:
    store = SqliteSceneStore.open(tmp_path / "state.sqlite3", MediaRoots(
        tmp_path / "m" / "u", tmp_path / "m" / "s", tmp_path / "m" / "p", tmp_path / "cast"))  # fmt: skip
    cast = CastLibrary(tmp_path / "cast", store, detector=FakeDetector(), caption_thread=False)
    cast.lora_refs = lr.LoraStore(tmp_path / "trained", tmp_path / "training")
    return cast


def test_the_loras_reference_image_is_the_scene_and_generate_picture_without_photos(tmp_path) -> None:
    cast = _cast(tmp_path)
    try:
        donor = cast.create_actor("Donor")["actor_id"]
        (tmp_path / "in.png").write_bytes(_png_bytes())
        photo = cast.add_photo(donor, tmp_path / "in.png")
        aid = cast.create_actor("Wren")["actor_id"]
        cast.rows.update_actor(aid, {"lora_id": "wren-1111"})
        assert cast.actor_view(aid)["can_join"] is False
        with pytest.raises(CastRejected, match="or a reference image for its LoRA"):
            cast.scene_material(aid)
        cast.lora_refs.save_reference("wren-1111", cast.rows.photo(photo["photo_id"]), cast.root / donor, "face",
                                      lr.ORIGIN_CHOSEN)  # fmt: skip
        view = cast.actor_view(aid)
        assert view["can_join"] is True and view["scene_image"] == "lora_reference" and view["ready"] == 0
        material = cast.scene_material(aid)
        assert material.primary == cast.lora_refs.folder("wren-1111") / "reference-crop.png" and material.views == ()
        sheets = SheetLibrary(cast.root, cast.rows.store)
        sheets.lora_refs = cast.lora_refs
        assert sheets.sources(aid) == []
        (source,) = sheets.scene_sources(aid)
        assert source.photo == cast.lora_refs.folder("wren-1111") / "reference.png"
        assert source.box == geo.Box.from_json(json.loads(cast.rows.photo(photo["photo_id"])["box_json"]))
        # Own cropped photos win (scene and Generate).
        own = cast.add_photo(aid, tmp_path / "in.png")
        assert cast.actor_view(aid)["scene_image"] == "photos"
        assert cast.scene_material(aid).primary == cast.root / aid / cast.rows.photo(own["photo_id"])["crop_file"]
        assert [s.photo_id for s in sheets.scene_sources(aid)] == [own["photo_id"]]
    finally:
        cast.close()


# --- the Cast's API: choosing a reference, LoRAs without an actor, Restore actor (items 2, 8) ----------------------


class RefRig(TrainRig):
    """The training API rig with the LoRA store (the scratch state root's trained folder) and the removal schedule."""

    def factory(self, settings):
        runtime = super().factory(settings)
        runtime.cast.lora_refs = lr.LoraStore(settings.trained_lora_dir, settings.training_dir)
        runtime.cast.removal_scheduled = lambda: export.scheduled(settings.training_dir)
        return runtime


def _client(rig):
    return TestClient(rig.app(web_dist=rig.settings.repo_root / "no-dist"), base_url=BASE)


def _actor_of(view, aid):
    return next(a for a in view["actors"] if a["actor_id"] == aid)


def _old_lora(rig, lora_id: str, trigger: str = "wrnzq", actor: str = "actor_00000000000000ee") -> None:
    weights = write_safetensors(rig.settings.state_root / "w.safetensors", lora_tensors())
    export.install(rig.settings.trained_lora_dir, actor, lora_id, weights, _metadata(trigger=trigger, actor=actor))


def test_an_older_lora_gets_a_reference_image_chosen_in_the_cast(tmp_path) -> None:
    rig = RefRig(tmp_path)
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        _old_lora(rig, "actor_00000000000000ee-1")
        rig.runtime.reload_models()
        aid = next(a for a in c.post("/api/cast/actors", json={"name": "Wren"}).json()["actors"])["actor_id"]
        r = c.patch(f"/api/cast/actors/{aid}", json={"lora": "actor_00000000000000ee-1"})
        assert r.status_code == 200, r.text
        actor = _actor_of(r.json(), aid)
        assert actor["lora_reference"] is None and actor["can_join"] is False
        r = c.post(f"/api/cast/actors/{aid}/photos", files={"image": ("p.png", _png_bytes(), "image/png")})
        photo = _actor_of(r.json(), aid)["photos"][0]
        r = c.put(f"/api/cast/actors/{aid}/lora-reference", json={"photo_id": photo["photo_id"]})
        assert r.status_code == 200, r.text
        ref = _actor_of(r.json(), aid)["lora_reference"]
        assert ref["origin"] == "chosen" and ref["photo_id"] == photo["photo_id"]
        assert c.get(ref["crop_url"]).content == c.get(photo["crop"]["url"]).content
        # Post-S13 MC1: each file's URL carries its own content tag (a LoRA id can come back with another image) and
        # is served immutable only under it; untagged it is revalidated; under another tag it is not served.
        for key, name in (("url", "reference.png"), ("crop_url", "reference-crop.png")):
            got = c.get(ref[key])
            sha = hashlib.sha256(got.content).hexdigest()
            assert ref[key] == f"/lora-references/actor_00000000000000ee-1/{name}?v={sha[:16]}"
            assert got.headers["cache-control"] == "private, max-age=31536000, immutable"
            assert got.headers["etag"] == f'"{sha}"'
            plain = c.get(ref[key].split("?")[0])
            assert plain.status_code == 200 and plain.headers["cache-control"] == "no-cache"
            assert c.get(ref[key].split("?")[0], headers={"If-None-Match": f'"{sha}"'}).status_code == 304
            assert c.get(ref[key].split("?")[0] + "?v=" + "f" * 16).status_code == 404
        assert ref["url"] != ref["crop_url"].replace("reference-crop.png", "reference.png")  # each its own tag
        side = json.loads((rig.settings.trained_lora_dir / "actor_00000000000000ee-1" / "actor.json").read_text("utf-8"))
        assert side["actor"]["name"] == "Wren"  # filled where the sidecar had none
        # Deleting the photo: Wren still joins scenes with the LoRA's image.
        r = c.request("DELETE", f"/api/cast/photos/{photo['photo_id']}", json={})
        actor = _actor_of(r.json(), aid)
        assert actor["ready"] == 0 and actor["can_join"] is True and actor["scene_image"] == "lora_reference"
        seeded = c.post("/api/seed", files={"image": ("photo.jpg", _jpeg(), "image/jpeg")},
                        data={"seed_prompt": "she waves", "cast": json.dumps([aid])})
        assert seeded.status_code == 202, seeded.text
        assert rig.runtime.wait_for_revision(seeded.json()["revision"], TIMEOUT).status == "published"
        # Refusals: a photo without a crop, an actor without a LoRA, someone else's photo.
        bare = next(a for a in c.post("/api/cast/actors", json={"name": "Bea"}).json()["actors"] if a["name"] == "Bea")
        r = c.post(f"/api/cast/actors/{bare['actor_id']}/photos", files={"image": ("p.png", _png_bytes(), "image/png")})
        bea_photo = _actor_of(r.json(), bare["actor_id"])["photos"][0]
        r = c.put(f"/api/cast/actors/{bare['actor_id']}/lora-reference", json={"photo_id": bea_photo["photo_id"]})
        assert r.status_code == 409 and "has no LoRA" in r.json()["detail"]
        r = c.put(f"/api/cast/actors/{aid}/lora-reference", json={"photo_id": bea_photo["photo_id"]})
        assert r.status_code == 404


def test_a_cleared_cast_lists_its_loras_and_restores_their_actors(tmp_path) -> None:
    rig = RefRig(tmp_path)
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        actor = _ready_actor(c, "Wren")
        aid = actor["actor_id"]
        assert c.post(f"/api/cast/actors/{aid}/train").status_code == 202
        view = _wait_job(c)
        assert view["training"]["last"][aid]["lora_id"] == "wren-0001" and view["orphan_loras"] == []
        _old_lora(rig, "ash-77c1", trigger="ashqz")  # a LoRA without a sidecar
    # The cast's database is cleared; the LoRAs stay on disk.
    rig.settings.state_db_file.unlink()
    shutil.rmtree(rig.settings.cast_dir)
    shutil.rmtree(tmp_path / "media")  # the rig's fake media tree (made again by the next rig)
    rig2 = RefRig(tmp_path)
    with _client(rig2) as c:
        assert c.get("/").status_code == 200
        view = c.get("/api/cast").json()
        assert view["actors"] == []
        orphans = {o["lora_id"]: o for o in view["orphan_loras"]}
        assert set(orphans) == {"wren-0001", "ash-77c1"}
        assert orphans["wren-0001"]["name"] == "Wren" and orphans["wren-0001"]["reference"] is not None
        assert orphans["ash-77c1"]["sidecar"] == "missing" and orphans["ash-77c1"]["restore_name"] == "Ash"
        r = c.post("/api/cast/loras/wren-0001/restore", json={})
        assert r.status_code == 200, r.text
        restored = next(a for a in r.json()["actors"] if a["lora_id"] == "wren-0001")
        assert restored["name"] == "Wren" and restored["trigger"] == actor["trigger"] and restored["ready"] == 1
        assert restored["trigger_origin"] == "lora"  # W4: the LoRA's own trigger, never "edited"
        photo = restored["photos"][0]
        side = json.loads((rig2.settings.trained_lora_dir / "wren-0001" / "actor.json").read_text("utf-8"))
        assert photo["box"] == side["reference"]["box"] and photo["box_origin"] == "user"
        assert [o["lora_id"] for o in r.json()["orphan_loras"]] == ["ash-77c1"]
        r = c.post("/api/cast/loras/ash-77c1/restore", json={})
        ash = next(a for a in r.json()["actors"] if a["lora_id"] == "ash-77c1")
        assert ash["name"] == "Ash" and ash["photos"] == [] and ash["can_join"] is False and ash["trigger"] == "ashqz"
        assert ash["trigger_origin"] == "lora"
        edited = c.patch(f"/api/cast/actors/{ash['actor_id']}", json={"trigger": "ashzz"}).json()
        assert next(a for a in edited["actors"] if a["actor_id"] == ash["actor_id"])["trigger_origin"] == "edited"
        assert r.json()["orphan_loras"] == [] and c.post("/api/cast/loras/nope/restore", json={}).status_code == 404


def test_an_actor_deleted_on_purpose_does_not_come_back(tmp_path) -> None:
    rig = RefRig(tmp_path)
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        aid = _ready_actor(c, "Wren")["actor_id"]
        assert c.post(f"/api/cast/actors/{aid}/train").status_code == 202
        _wait_job(c)
        # Unbound but the actor exists: listed as theirs (bound in their LoRA list, not restored).
        r = c.patch(f"/api/cast/actors/{aid}", json={"lora": None})
        (orphan,) = r.json()["orphan_loras"]
        assert orphan["owner"] == {"actor_id": aid, "name": "Wren"}
        assert c.post("/api/cast/loras/wren-0001/restore", json={}).status_code == 409
        # Deleted (post-S13 W23): its LoRA is deleted at once and never listed (tests/unit/test_lora_delete.py).
        r = c.request("DELETE", f"/api/cast/actors/{aid}", json={})
        assert r.status_code == 200 and r.json()["orphan_loras"] == []
        assert not (rig.settings.trained_lora_dir / "wren-0001").exists()
        assert export.scheduled(rig.settings.training_dir) == []
    assert export.purge_scheduled(rig.settings.training_dir, rig.settings.trained_lora_dir) == []


# --- photos made by a LoRA never count for training (post-S13 P1b, kept) ------------------------------------------


def _photo_row(i: int, *, portrait: bool = False, caption: str | None = "a person") -> dict:
    return {"photo_id": f"photo_{i:016x}", "crop_file": f"c{i}.png", "crop_sha256": "ab" * 32, "caption": caption,
            "crop_width": 768, "crop_height": 448, "portrait_json": '{"lora_id": "wren-v1"}' if portrait else None}


def test_photos_made_by_a_lora_count_nowhere_in_a_training_set(tmp_path) -> None:
    only = dataset.readiness([_photo_row(1, portrait=True, caption=None)])
    assert only["ready"] == 0 and only["cropped"] == 0 and only["portraits"] == 1 and not only["can_train"]
    assert only["note"] == ("Add photos: 0 of the 8 needed are cropped and captioned. The 1 photo made by the LoRA "
                            "does not count: a LoRA is trained on photos of the actor only.")
    eight = dataset.readiness([_photo_row(i) for i in range(8)] + [_photo_row(9, portrait=True)])
    assert eight["ready"] == 8 and eight["can_train"] and eight["portraits"] == 1
    assert not dataset.usable(_photo_row(1, portrait=True))
    for i in (1, 2):
        (tmp_path / f"c{i}.png").write_bytes(b"x")
    rows = [dict(_photo_row(1), crop_sha256=hashlib.sha256(b"x").hexdigest()),
            dict(_photo_row(2, portrait=True), crop_sha256=hashlib.sha256(b"x").hexdigest())]
    assert [s.photo_id for s in dataset.stills_of(rows, tmp_path)] == [rows[0]["photo_id"]]


def test_a_photo_made_by_a_lora_gets_no_caption(tmp_path) -> None:
    cast = _cast(tmp_path)
    try:
        aid = cast.create_actor("Wren")["actor_id"]
        (tmp_path / "in.png").write_bytes(_png_bytes())
        photo = cast.add_photo(aid, tmp_path / "in.png")
        cast.rows.update_photo(photo["photo_id"], {"portrait_json": json.dumps({"lora_id": "wren-v1"})})
        assert cast.photo_view(photo["photo_id"])["portrait"] == {"lora_id": "wren-v1"}
        with pytest.raises(CastRejected, match="not used for training"):
            cast.update_photo(photo["photo_id"], caption="a man")
        with pytest.raises(CastRejected, match="not used for training"):
            cast.redraft(photo["photo_id"])
    finally:
        cast.close()
