"""W87 (#27): picture LoRAs (an actor's identity LoRA for the image model, ``overrides\\image\\flux2-klein-4b\\trained``,
bound by ``actors.image_lora_id``, retired into that folder's ``retired``) take part in what the video LoRAs do:
Settings > Storage counts and cleans them, deleting an actor deletes their current and retired picture LoRAs (a LoRA in
use is hidden and deleted when let go), "LoRAs without an actor" lists them, Restore actor brings one actor back with
both of their LoRAs, and a picture training job's folder is counted and removed with its job.

Fixture LoRAs and fake trainers only, in scratch state roots; no GPU, no real files.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest

from i_am_the_director_now.application import storage
from i_am_the_director_now.application.storage import DELETE_ACTORS, RETIRED_LORAS, TRAINING_LEFTOVERS, Context, Places
from i_am_the_director_now.cast import deletes
from i_am_the_director_now.cast import lora_references as lr
from i_am_the_director_now.persistence.training import TrainingRows
from i_am_the_director_now.training import export, picture_recipe, recipe

from .test_backup_cleanup import _launch, _settings
from .test_lora_delete import _clear_cast, _trained_actor
from .test_lora_references import RefRig
from .test_picture_training import PictureRig
from .test_training import _client
from .training_fakes import lora_tensors, write_safetensors

ADA, OLD = "actor_00000000000000aa", "actor_00000000000000ee"


def put(path: Path, data: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _places(root: Path) -> Places:
    models = root / "models" / "overrides"
    return Places(root / "media", root / "cast", root / "training", models / "video" / "ltx-2.5" / "trained",
                  root / "logs", root / "data", models / "image" / "flux2-klein-4b" / "trained")  # fmt: skip


def picture_lora(trained: Path, actor: str, lora_id: str, *, name: str = "Wren", trigger: str = "wrnzq",
                 job: str = "train_00000000000000a1", retire: bool = False) -> Path:  # fmt: skip
    """A picture LoRA as the picture part exports it (its header names its actor, their name and trigger)."""
    weights = write_safetensors(Path(trained).parent / f"{lora_id}.weights.safetensors", lora_tensors())
    metadata = export.picture_metadata_for(
        trigger=trigger, actor_id=actor, job_id=job, steps=5, recipe=picture_recipe.recipe_summary(5), trainer="fake",
        dataset={"pictures": 9}, base_model=picture_recipe.BASE_MODEL_LABEL, base_image_model="flux2-klein-4b",
        family="flux2-klein", transformer=(20, 3072), actor_name=name)  # fmt: skip
    try:
        return export.install(trained, actor, lora_id, weights, metadata, retire=retire)
    finally:
        weights.unlink()


class PictureRefRig(RefRig):
    """The LoRA store rig with the picture LoRAs' store, as the app's start wires it."""

    def factory(self, settings):
        runtime = super().factory(settings)
        runtime.cast.picture_refs = lr.LoraStore(settings.trained_picture_lora_dir, settings.training_dir)
        return runtime


def _cast(c) -> dict:
    return c.get("/api/cast").json()


def _actor(view: dict, actor_id: str) -> dict:
    return next(a for a in view["actors"] if a["actor_id"] == actor_id)


def _picture_job(rig, actor_id: str, lora_id: str, job_id: str) -> Path:
    """A finished picture part's row and the folder it leaves: its cut and prepared pictures and its pair."""
    rows = TrainingRows(rig.runtime.store)
    rows.insert(job_id, actor_id, picture_recipe.recipe_summary(5))
    rows.update(job_id, {"state": "done", "lora_id": lora_id})
    folder = rig.settings.training_jobs_dir / job_id
    for name in ("pictures/photo_0000000000000001.png", "prepared/photo_0000000000000001.png", "pair/with.png",
                 "pair/without.png", "pictures.json", "config.json"):  # fmt: skip
        put(folder / name, b"p" * 64)
    return folder


# --- Settings > Storage ---------------------------------------------------------------------------------------


def test_storage_counts_picture_loras_with_the_video_ones(tmp_path) -> None:
    p = _places(tmp_path)
    put(p.trained / "wren-0001" / "wren-0001.safetensors", b"v" * 300)  # Wren's video LoRA
    put(p.trained_pictures / "wren-0002" / "wren-0002.safetensors", b"i" * 200)  # Wren's picture LoRA
    put(p.trained_pictures / "old-0003" / "old-0003.safetensors", b"o" * 40)  # no actor has it
    put(p.trained_pictures / "retired" / "wren-0005" / "wren-0005.safetensors", b"r" * 30)
    put(p.trained / "retired" / "wren-0006" / "wren-0006.safetensors", b"r" * 20)
    gone = put(p.trained_pictures / "gone-0007" / "gone-0007.safetensors", b"g" * 1000).parent
    export._add_pending(p.trained_pictures, [gone])  # deleted while in use: hidden, never counted
    got = {c["id"]: c for c in storage.measure(p, scenes=0, bound={"wren-0001"}, bound_pictures={"wren-0002"})}
    assert (got["trained-loras"]["count"], got["trained-loras"]["bytes"]) == (2, 500)
    assert (got["orphan-loras"]["count"], got["orphan-loras"]["bytes"]) == (1, 40)
    assert (got[RETIRED_LORAS]["count"], got[RETIRED_LORAS]["bytes"]) == (2, 50)
    assert "for pictures" in got["trained-loras"]["purpose"]
    actors_tab = next(t for t in storage.tabs(list(got.values())) if t["id"] == storage.ACTORS_TAB)
    assert actors_tab["bytes"] == 590  # the pending one is not counted
    # Without the picture binding every picture LoRA is an actor's, as with the video ones.
    got = {c["id"]: c for c in storage.measure(p, scenes=0, bound={"wren-0001"})}
    assert (got["trained-loras"]["count"], got["orphan-loras"]["count"]) == (3, 0)


def test_remove_retired_versions_removes_retired_picture_loras_and_their_results(tmp_path) -> None:
    p = _places(tmp_path)
    picture_lora(p.trained_pictures, ADA, "wren-0001", job="train_00000000000000a1")
    picture_lora(p.trained_pictures, ADA, "wren-0002", job="train_00000000000000a2", retire=True)  # retires 0001
    put(p.results / "wren-0001" / "result.json", b"{}")
    picture_lora(p.trained_pictures, OLD, "kept-0003", name="Kept", job="train_00000000000000a3")
    export.retire_earlier(p.trained_pictures, OLD)  # retired, but an actor is bound to it
    picture_lora(p.trained_pictures, OLD, "else-0004", name="Else", job="train_00000000000000ff")
    export.retire_earlier(p.trained_pictures, OLD)  # retired, made by another install's training
    assert sorted(d.name for d in p.retired_folders()) == ["else-0004", "kept-0003", "wren-0001"]
    jobs = {f"train_00000000000000a{n}": {"state": "done", "actor_id": ADA} for n in (1, 2, 3)}
    ctx = Context(jobs=jobs, actors={ADA: "Wren"}, bound=frozenset(), bound_pictures=frozenset({"kept-0003"}))
    plan = storage.plan(RETIRED_LORAS, p, ctx).to_json()
    assert [i["label"] for i in plan["items"]] == ["Wren's earlier picture LoRA wren-0001"]
    assert {k["label"]: k["reason"] for k in plan["kept"]} == {"LoRA else-0004": storage.NOT_OURS,
                                                              "LoRA kept-0003": "an actor is bound to it"}  # fmt: skip
    report = storage.run(RETIRED_LORAS, p, ctx)
    assert (report["removed"], report["failed"]) == (1, [])
    assert not (p.retired_pictures / "wren-0001").exists() and not (p.results / "wren-0001").exists()
    assert (p.trained_pictures / "wren-0002").is_dir() and (p.retired_pictures / "kept-0003").is_dir()


def test_a_picture_training_s_job_folder_is_counted_and_removed_whole_with_the_leftovers(tmp_path) -> None:
    """The picture part leaves its cut and prepared pictures and its pair in its job folder: Storage counts them, and
    Remove finished trainings' leftovers removes all of it (nothing of it is shown: its pair is in its result), while
    a video job whose LoRA exists keeps the prepared images the Cast shows."""
    p = _places(tmp_path)
    put(p.trained / "wren-0001" / "wren-0001.safetensors", b"v" * 10)
    put(p.trained_pictures / "wren-0002" / "wren-0002.safetensors", b"i" * 10)
    video = tmp_path / "training" / "jobs" / "train_00000000000000b1"
    for name in ("prepared.json", "prepared/photo_0000000000000001.png", "stills/photo_0000000000000001.png",
                 "config.json"):  # fmt: skip
        put(video / name, b"v" * 100)
    picture = tmp_path / "training" / "jobs" / "train_00000000000000b2"
    for name in ("pictures/photo_0000000000000001.png", "prepared/photo_0000000000000001.png", "pair/with.png",
                 "pair/without.png", "pictures.json", "config.json"):  # fmt: skip
        put(picture / name, b"p" * 50)
    got = {c["id"]: c for c in storage.measure(p, scenes=0)}
    assert (got[TRAINING_LEFTOVERS]["count"], got[TRAINING_LEFTOVERS]["bytes"]) == (2, 700)
    assert "with/without pair" in got[TRAINING_LEFTOVERS]["purpose"]
    done = {"state": "done", "actor_id": ADA, "finished_at": "2026-12-01T10:00:00Z"}
    jobs = {"train_00000000000000b1": {**done, "lora_id": "wren-0001", "recipe": recipe.recipe_summary()},
            "train_00000000000000b2": {**done, "lora_id": "wren-0002", "recipe": picture_recipe.recipe_summary()}}
    ctx = Context(jobs=jobs, actors={ADA: "Wren"}, bound=frozenset({"wren-0001"}),
                  bound_pictures=frozenset({"wren-0002"}))  # fmt: skip
    plan = storage.plan(TRAINING_LEFTOVERS, p, ctx).to_json()
    assert [(i["label"], i["bytes"]) for i in plan["items"]] == [
        ("Wren's training (2026-12-01 10:00): kept its prepared images (shown with its LoRA)", 200),
        ("Wren's training (2026-12-01 10:00)", 300)]  # fmt: skip
    storage.run(TRAINING_LEFTOVERS, p, ctx)
    assert not picture.exists()
    assert sorted(x.name for x in video.iterdir()) == ["prepared", "prepared.json"]


def test_delete_all_actors_deletes_their_picture_loras_and_picture_loras_without_an_actor(tmp_path) -> None:
    rig = PictureRefRig(tmp_path)
    pictures, results = rig.settings.trained_picture_lora_dir, rig.settings.training_dir / export.RESULTS
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        wren = _trained_actor(c, "Wren")
        video = _actor(_cast(c), wren)["lora_id"]
        picture_lora(pictures, wren, "wren-0101")
        picture_lora(pictures, wren, "wren-0102", retire=True)  # Train again: the first one retired
        rig.runtime.cast.bind_picture_lora(wren, "wren-0102")
        export.install_result(rig.settings.training_dir, "wren-0102", {"schema": export.RESULT_SCHEMA}, [])
        job = _picture_job(rig, wren, "wren-0102", "train_00000000000000c1")
        picture_lora(pictures, OLD, "old-0103", name="Old")  # its actor's records are gone
        orphans = _cast(c)["orphan_loras"]
        assert [(o["lora_id"], o["kind"], o["owner"]) for o in orphans] == [("old-0103", "picture", None)]
        got = {cat["id"]: cat for cat in c.get("/api/settings/storage").json()["categories"]}
        assert (got["trained-loras"]["count"], got["orphan-loras"]["count"], got[RETIRED_LORAS]["count"]) == (2, 1, 1)

        plan = c.get(f"/api/settings/storage/clean/{DELETE_ACTORS}").json()
        assert [i["label"] for i in plan["items"]] == [
            f"Wren: 9 photos, LoRA {video}, picture LoRA wren-0102, 1 earlier LoRA version",
            "Picture LoRA old-0103 (Old), without an actor",
            "The actors' records in the database (their space is given back)"]  # fmt: skip
        old_size = sum(f.stat().st_size for f in (pictures / "old-0103").rglob("*") if f.is_file())
        assert plan["items"][1]["bytes"] == old_size > 0  # measured in the picture LoRAs' folder
        r = c.post("/api/settings/storage/clean", json={"action": DELETE_ACTORS})
        assert r.status_code == 200 and r.json()["failed"] == [], r.text
        assert _cast(c)["actors"] == [] and _cast(c)["orphan_loras"] == []
        for folder in (pictures / "wren-0102", pictures / "retired" / "wren-0101", pictures / "old-0103",
                       results / "wren-0102", job):  # fmt: skip
            assert not folder.exists(), folder
        assert export.pending_deletes(pictures) == []
        got = {cat["id"]: cat for cat in c.get("/api/settings/storage").json()["categories"]}
        assert (got["trained-loras"]["count"], got["orphan-loras"]["count"], got[RETIRED_LORAS]["count"]) == (0, 0, 0)


# --- deleting an actor ------------------------------------------------------------------------------------------


def test_deleting_an_actor_deletes_their_current_and_retired_picture_loras_and_jobs(tmp_path) -> None:
    rig = PictureRefRig(tmp_path)
    pictures = rig.settings.trained_picture_lora_dir
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        wren, ash = _trained_actor(c, "Wren"), _trained_actor(c, "Ash")
        picture_lora(pictures, wren, "wren-0101")
        picture_lora(pictures, wren, "wren-0102", retire=True)
        rig.runtime.cast.bind_picture_lora(wren, "wren-0102")
        picture_lora(pictures, ash, "ash-0103", name="Ash", trigger="ashzq")
        rig.runtime.cast.bind_picture_lora(ash, "ash-0103")
        job = _picture_job(rig, wren, "wren-0102", "train_00000000000000c1")
        r = c.request("DELETE", f"/api/cast/actors/{wren}", json={})
        assert r.status_code == 200, r.text
        assert r.json()["orphan_loras"] == [] and _actor(r.json(), ash)["image_lora_id"] == "ash-0103"
        assert not (pictures / "wren-0102").exists() and not (pictures / "retired" / "wren-0101").exists()
        assert not job.exists() and (pictures / "ash-0103" / "ash-0103.safetensors").is_file()
        assert c.post("/api/cast/loras/wren-0102/restore", json={}).status_code == 404
    shutil.rmtree(tmp_path / "media")  # the next start (as _restart): nothing of Wren's to restore
    with _client(PictureRefRig(tmp_path)) as c:
        assert c.get("/").status_code == 200
        assert [o["lora_id"] for o in _cast(c)["orphan_loras"]] == []


def test_a_picture_lora_another_actor_has_is_never_deleted(tmp_path) -> None:
    rig = PictureRefRig(tmp_path)
    pictures = rig.settings.trained_picture_lora_dir
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        wren, ash = _trained_actor(c, "Wren"), _trained_actor(c, "Ash")
        picture_lora(pictures, wren, "wren-0101")
        rig.runtime.cast.bind_picture_lora(ash, "wren-0101")  # trained for Wren, Ash has it now
        r = c.request("DELETE", f"/api/cast/actors/{wren}", json={})
        assert r.status_code == 200, r.text
        assert (pictures / "wren-0101" / "wren-0101.safetensors").is_file() and export.pending_deletes(pictures) == []
        assert _actor(r.json(), ash)["image_lora_id"] == "wren-0101"


def test_training_both_then_deleting_the_actor_leaves_nothing_of_theirs(tmp_path) -> None:
    """The real parts (fake trainers): trained twice, each part retiring its own earlier LoRA, then deleted."""
    rig = PictureRig(tmp_path)
    try:
        rig.runner.set_background_mode("keep")
        aid = rig.actor()
        for _ in range(2):
            rig.runner.start(aid)
            rig.wait()
        rows = rig.rows()
        assert [r["state"] for r in rows] == ["done"] * 4
        pictures, videos = rig.settings.trained_picture_lora_dir, rig.settings.trained_lora_dir
        assert len(export.actor_loras(pictures / export.RETIRED, aid)) == 1
        p = Places.of(rig.settings, tmp_path / "media")
        actor = rig.actor_row(aid)
        got = {c["id"]: c for c in storage.measure(p, scenes=0, bound={actor["lora_id"]},
                                                   bound_pictures={actor["image_lora_id"]})}  # fmt: skip
        assert (got["trained-loras"]["count"], got[RETIRED_LORAS]["count"], got[TRAINING_LEFTOVERS]["count"]) == (2, 2, 4)
        picture_jobs = [rig.settings.training_jobs_dir / r["job_id"] for r in rows if r["recipe"]["id"] ==
                        picture_recipe.RECIPE_ID]  # fmt: skip
        assert all((job / "pictures").is_dir() and (job / "pair").is_dir() for job in picture_jobs)
        removed, pending = deletes.delete_actor(rig.cast, rig.runner, aid)
        assert pending == [] and len(removed) == 4
        for root in (pictures, videos):
            assert [d for d in root.rglob("*.safetensors")] == []
        assert not any(rig.settings.training_jobs_dir.iterdir())
        assert not any((rig.settings.training_dir / export.RESULTS).iterdir())
    finally:
        rig.close()


@pytest.mark.skipif(os.name != "nt", reason="Windows refuses to rename a folder whose file is open")
def test_a_picture_lora_in_use_is_hidden_at_once_and_deleted_when_let_go(tmp_path) -> None:
    rig = PictureRefRig(tmp_path)
    pictures = rig.settings.trained_picture_lora_dir
    held = None
    try:
        with _client(rig) as c:
            assert c.get("/").status_code == 200
            wren = _trained_actor(c, "Wren")
            picture_lora(pictures, wren, "wren-0101")
            rig.runtime.cast.bind_picture_lora(wren, "wren-0101")
            held = open(pictures / "wren-0101" / "wren-0101.safetensors", "rb")  # the image model holds it
            r = c.request("DELETE", f"/api/cast/actors/{wren}", json={})
            assert r.status_code == 200 and r.json()["orphan_loras"] == []  # hidden at once, never restorable
            assert export.pending_deletes(pictures) == ["wren-0101"]
            got = {cat["id"]: cat for cat in c.get("/api/settings/storage").json()["categories"]}
            assert (got["trained-loras"]["count"], got["orphan-loras"]["count"]) == (0, 0)
            held.close()
            held = None
            rig.runtime._finish_lora_deletes()  # let go: the runtime's timer deletes it
            assert not (pictures / "wren-0101").exists() and export.pending_deletes(pictures) == []
    finally:
        if held is not None:
            held.close()


def test_the_start_finishes_picture_lora_deletes_and_lists_picture_loras_without_an_actor(tmp_path, monkeypatch) -> None:
    settings = _settings(tmp_path)
    pictures = settings.trained_picture_lora_dir
    gone = picture_lora(pictures, OLD, "gone-0101", name="Gone")
    export._add_pending(pictures, [gone])  # its deletion waited for the image model to let it go
    picture_lora(pictures, OLD, "old-0102", name="Old")
    runtime = _launch(settings, monkeypatch)
    try:
        assert not gone.exists() and export.pending_deletes(pictures) == []
        orphans = runtime.cast.orphan_loras()
        assert [(o["lora_id"], o["kind"], o["name"]) for o in orphans] == [("old-0102", "picture", "Old")]
    finally:
        runtime.close()


# --- LoRAs without an actor and Restore actor --------------------------------------------------------------------


@pytest.mark.parametrize("pressed", ["video", "picture"])
def test_restore_actor_brings_one_actor_back_with_both_of_their_loras(tmp_path, pressed) -> None:
    """A cleared cast leaves Wren's video and picture LoRAs without an actor: Restore actor on either brings Wren back
    once, with both bound, the name, trigger and reference image the video LoRA's."""
    rig = PictureRefRig(tmp_path)
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        wren = _trained_actor(c, "Wren")
        video, trigger = _actor(_cast(c), wren)["lora_id"], _actor(_cast(c), wren)["trigger"]
        picture_lora(rig.settings.trained_picture_lora_dir, wren, "wren-0101", trigger=trigger)
        rig.runtime.cast.bind_picture_lora(wren, "wren-0101")
    _clear_cast(rig, tmp_path)
    rig2 = PictureRefRig(tmp_path)
    with _client(rig2) as c:
        assert c.get("/").status_code == 200
        orphans = _cast(c)["orphan_loras"]
        assert [(o["lora_id"], o["kind"], o["restores_with"], o["owner"]) for o in orphans] == [
            (video, "video", "wren-0101", None), ("wren-0101", "picture", video, None)]  # fmt: skip
        assert orphans[1]["reference"] is None and orphans[1]["name"] == "Wren"
        r = c.post(f"/api/cast/loras/{video if pressed == 'video' else 'wren-0101'}/restore", json={})
        assert r.status_code == 200, r.text
        (actor,) = r.json()["actors"]
        assert (actor["name"], actor["trigger"], actor["lora_id"], actor["image_lora_id"]) == (
            "Wren", trigger, video, "wren-0101")  # fmt: skip
        assert len(actor["photos"]) == 1  # the video LoRA's reference image
        assert r.json()["orphan_loras"] == []


def test_a_restored_actor_deleted_takes_both_of_their_loras(tmp_path) -> None:
    """A restored actor's LoRA names the actor whose records were cleared: deleting the restored actor deletes the
    picture LoRA they have and that actor's retired picture LoRAs, and nothing comes back at the next start."""
    rig = PictureRefRig(tmp_path)
    pictures = rig.settings.trained_picture_lora_dir
    picture_lora(pictures, OLD, "wren-0101")
    picture_lora(pictures, OLD, "wren-0102", retire=True)  # the records of OLD are gone
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        r = c.post("/api/cast/loras/wren-0102/restore", json={})
        assert r.status_code == 200, r.text
        (restored,) = r.json()["actors"]
        assert restored["image_lora_id"] == "wren-0102" and export.lora_actor_id(pictures / "wren-0102") == OLD
        r = c.request("DELETE", f"/api/cast/actors/{restored['actor_id']}", json={})
        assert r.status_code == 200 and r.json()["orphan_loras"] == [], r.text
        assert not (pictures / "wren-0102").exists() and not (pictures / "retired" / "wren-0101").exists()
    shutil.rmtree(tmp_path / "media")
    with _client(PictureRefRig(tmp_path)) as c:
        assert c.get("/").status_code == 200
        assert _cast(c)["orphan_loras"] == []


def test_a_picture_lora_alone_restores_an_actor_with_it(tmp_path) -> None:
    rig = PictureRefRig(tmp_path)
    picture_lora(rig.settings.trained_picture_lora_dir, OLD, "old-0101", name="Old", trigger="oldzq")
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        (orphan,) = _cast(c)["orphan_loras"]
        assert (orphan["kind"], orphan["restores_with"], orphan["restore_name"], orphan["trigger"]) == (
            "picture", None, "Old", "oldzq")  # fmt: skip
        r = c.post("/api/cast/loras/old-0101/restore", json={})
        assert r.status_code == 200, r.text
        (actor,) = r.json()["actors"]
        assert (actor["name"], actor["trigger"], actor["lora_id"], actor["image_lora_id"]) == (
            "Old", "oldzq", None, "old-0101")  # fmt: skip
        assert actor["photos"] == [] and r.json()["orphan_loras"] == []


def test_a_picture_lora_whose_actor_has_a_newer_one_is_not_restored_and_can_be_deleted(tmp_path) -> None:
    """As a video LoRA whose actor is in the cast, Restore actor makes no second actor of it. Its Delete deletes it
    alone: the actor's retired versions stay while the actor is in the cast."""
    rig = PictureRefRig(tmp_path)
    pictures = rig.settings.trained_picture_lora_dir
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        wren = _trained_actor(c, "Wren")
        picture_lora(pictures, wren, "wren-0101")
        picture_lora(pictures, wren, "wren-0102", retire=True)
        picture_lora(pictures, wren, "wren-0103")  # left unbound (Wren has wren-0102)
        rig.runtime.cast.bind_picture_lora(wren, "wren-0102")
        (orphan,) = _cast(c)["orphan_loras"]
        assert (orphan["lora_id"], orphan["kind"], orphan["owner"], orphan["restores_with"]) == (
            "wren-0103", "picture", {"actor_id": wren, "name": "Wren"}, None)  # fmt: skip
        r = c.post("/api/cast/loras/wren-0103/restore", json={})
        assert r.status_code == 409 and r.json()["detail"].startswith("this picture LoRA belongs to Wren")
        assert len(_cast(c)["actors"]) == 1 and _actor(_cast(c), wren)["image_lora_id"] == "wren-0102"
        r = c.request("DELETE", "/api/cast/loras/wren-0103", json={})
        assert r.status_code == 200 and r.json()["orphan_loras"] == [], r.text
        assert not (pictures / "wren-0103").exists() and (pictures / "retired" / "wren-0101").is_dir()
        assert (pictures / "wren-0102").is_dir()


def test_deleting_a_picture_lora_whose_actor_is_gone_deletes_their_retired_ones_too(tmp_path) -> None:
    rig = PictureRefRig(tmp_path)
    pictures = rig.settings.trained_picture_lora_dir
    picture_lora(pictures, OLD, "old-0101", name="Old")
    picture_lora(pictures, OLD, "old-0102", name="Old", retire=True)
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        assert [o["lora_id"] for o in _cast(c)["orphan_loras"]] == ["old-0102"]
        r = c.request("DELETE", "/api/cast/loras/old-0102", json={})
        assert r.status_code == 200 and r.json()["orphan_loras"] == [], r.text
        assert not (pictures / "old-0102").exists() and not (pictures / "retired" / "old-0101").exists()
