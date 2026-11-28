"""Deleting really deletes (post-S13 W23).

The Owner: "It's good to be able to restore if the lora gets disconnected from the rest of the data by manual cleanup,
but removal by asking for deletion should work." Deleting an actor deletes the LoRAs the app trained for them at once;
one whose file is in use (a render or the GPU worker holds it) is hidden at once, recorded and deleted when the file is
let go (the runtime's timer, at the latest the next start); a deleted LoRA is never a Restore candidate. Restore actor
stays for LoRAs whose records are gone. Fixture LoRAs only, in scratch state roots; no GPU.
"""

from __future__ import annotations

import os
import shutil

import pytest
from fastapi.testclient import TestClient

from i_am_the_director_now.cast import lora_references as lr
from i_am_the_director_now.models import layout
from i_am_the_director_now.models.overrides import HashCache, select_lora_slot
from i_am_the_director_now.training import export

from .test_api import BASE
from .test_lora_references import RefRig
from .test_training import _metadata, _ready_actor, _transformer_header, _wait_job
from .training_fakes import lora_tensors, write_safetensors


def _client(rig):
    return TestClient(rig.app(web_dist=rig.settings.repo_root / "no-dist"), base_url=BASE)


def _trained_actor(c, name: str = "Wren") -> str:
    aid = _ready_actor(c, name)["actor_id"]
    assert c.post(f"/api/cast/actors/{aid}/train").status_code == 202
    _wait_job(c)
    return aid


def _restart(tmp_path) -> RefRig:
    """The next start on the same state root (the rig's fake media tree is made again)."""
    shutil.rmtree(tmp_path / "media")
    return RefRig(tmp_path)


def _clear_cast(rig, tmp_path) -> None:
    """Manual cleanup: the cast's records go, the trained LoRAs stay on disk."""
    rig.settings.state_db_file.unlink()
    shutil.rmtree(rig.settings.cast_dir)
    shutil.rmtree(tmp_path / "media")


def test_deleting_an_actor_deletes_their_trained_lora_at_once(tmp_path) -> None:
    rig = RefRig(tmp_path)
    trained = rig.settings.trained_lora_dir
    results = rig.settings.training_dir / export.RESULTS
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        aid = _trained_actor(c)
        assert (trained / "wren-0001" / "wren-0001.safetensors").is_file() and (results / "wren-0001").is_dir()
        r = c.request("DELETE", f"/api/cast/actors/{aid}", json={})
        assert r.status_code == 200, r.text
        assert r.json()["orphan_loras"] == [] and r.json()["actors"] == []
        # The files are gone now, not at the next start; nothing is left pending or scheduled.
        assert not (trained / "wren-0001").exists() and not (results / "wren-0001").exists()
        assert export.pending_deletes(trained) == [] and export.scheduled(rig.settings.training_dir) == []
        assert c.post("/api/cast/loras/wren-0001/restore", json={}).status_code == 404
    rig2 = _restart(tmp_path)  # the next start: still nothing to restore
    with _client(rig2) as c:
        assert c.get("/").status_code == 200
        assert c.get("/api/cast").json()["orphan_loras"] == []


def test_a_restored_actor_deleted_does_not_come_back(tmp_path) -> None:
    """The case that left a deleted LoRA restorable: a restored actor's LoRA names the actor it was trained for (the
    one whose records were cleared), so a deletion that looked for the deleted actor's own LoRAs found none."""
    rig = RefRig(tmp_path)
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        _trained_actor(c)
    _clear_cast(rig, tmp_path)
    rig2 = RefRig(tmp_path)
    trained = rig2.settings.trained_lora_dir
    with _client(rig2) as c:
        assert c.get("/").status_code == 200
        assert [o["lora_id"] for o in c.get("/api/cast").json()["orphan_loras"]] == ["wren-0001"]  # manual cleanup
        r = c.post("/api/cast/loras/wren-0001/restore", json={})
        assert r.status_code == 200, r.text
        restored = next(a for a in r.json()["actors"] if a["lora_id"] == "wren-0001")
        assert export.lora_actor_id(trained / "wren-0001") != restored["actor_id"]  # it names the cleared actor
        r = c.request("DELETE", f"/api/cast/actors/{restored['actor_id']}", json={})
        assert r.status_code == 200 and r.json()["orphan_loras"] == []
        assert not (trained / "wren-0001").exists()
        assert c.post("/api/cast/loras/wren-0001/restore", json={}).status_code == 404
    rig3 = _restart(tmp_path)
    with _client(rig3) as c:
        assert c.get("/").status_code == 200
        assert c.get("/api/cast").json()["orphan_loras"] == []


def test_a_lora_another_actor_has_is_never_deleted(tmp_path) -> None:
    rig = RefRig(tmp_path)
    trained = rig.settings.trained_lora_dir
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        wren = _trained_actor(c)
        ash = next(a for a in c.post("/api/cast/actors", json={"name": "Ash"}).json()["actors"] if a["name"] == "Ash")
        assert c.patch(f"/api/cast/actors/{wren}", json={"lora": None}).status_code == 200
        r = c.patch(f"/api/cast/actors/{ash['actor_id']}", json={"lora": "wren-0001"})
        assert r.status_code == 200, r.text
        r = c.request("DELETE", f"/api/cast/actors/{wren}", json={})
        assert r.status_code == 200
        assert (trained / "wren-0001" / "wren-0001.safetensors").is_file() and export.pending_deletes(trained) == []
        assert next(a for a in r.json()["actors"] if a["actor_id"] == ash["actor_id"])["lora_id"] == "wren-0001"


@pytest.mark.skipif(os.name != "nt", reason="Windows refuses to rename a folder whose file is open")
def test_a_lora_in_use_is_hidden_at_once_and_deleted_when_let_go(tmp_path) -> None:
    rig = RefRig(tmp_path)
    trained = rig.settings.trained_lora_dir
    held = None
    try:
        with _client(rig) as c:
            assert c.get("/").status_code == 200
            aid = _trained_actor(c)
            held = open(trained / "wren-0001" / "wren-0001.safetensors", "rb")  # a render holds the file
            r = c.request("DELETE", f"/api/cast/actors/{aid}", json={})
            assert r.status_code == 200, r.text
            # Hidden at once: in place, recorded, never listed for Restore, never offered by the model selection.
            assert (trained / "wren-0001" / "wren-0001.safetensors").is_file()
            assert export.pending_deletes(trained) == ["wren-0001"] and layout.pending_deletes(trained) == {"wren-0001"}
            assert r.json()["orphan_loras"] == [] and lr.LoraStore(trained, rig.settings.training_dir).scan() == []
            assert c.post("/api/cast/loras/wren-0001/restore", json={}).status_code == 404
            found, reports = select_lora_slot(tmp_path / "no-overrides", _transformer_header(tmp_path),
                                              HashCache(tmp_path / "h.json"), trained=trained)  # fmt: skip
            assert found == () and not any("wren-0001" in s.slot for s in reports)
            # Still held: the runtime's timer tries again and keeps it hidden.
            rig.runtime._finish_lora_deletes()
            assert (trained / "wren-0001").exists() and export.pending_deletes(trained) == ["wren-0001"]
        rig2 = _restart(tmp_path)  # the next start while it is still held: still hidden, still pending
        with _client(rig2) as c:
            assert c.get("/").status_code == 200
            export.purge_scheduled(rig2.settings.training_dir, trained)  # the start's step (the rig skips startup)
            assert c.get("/api/cast").json()["orphan_loras"] == [] and export.pending_deletes(trained) == ["wren-0001"]
            held.close()
            held = None
            rig2.runtime._finish_lora_deletes()  # let go: the next tick deletes it
            assert not (trained / "wren-0001").exists()
            assert not (rig2.settings.training_dir / export.RESULTS / "wren-0001").exists()
            assert export.pending_deletes(trained) == [] and layout.pending_deletes(trained) == frozenset()
            assert c.get("/api/cast").json()["orphan_loras"] == []
    finally:
        if held is not None:
            held.close()


@pytest.mark.skipif(os.name != "nt", reason="Windows refuses to rename a folder whose file is open")
def test_the_next_start_finishes_a_pending_delete(tmp_path) -> None:
    trained, training = tmp_path / "trained", tmp_path / "training"
    weights = write_safetensors(tmp_path / "w.safetensors", lora_tensors())
    export.install(trained, "actor_00000000000000aa", "wren-1111", weights, _metadata(actor="actor_00000000000000aa"))
    export.install(trained, "actor_00000000000000bb", "ash-2222", weights, _metadata(actor="actor_00000000000000bb"))
    with open(trained / "wren-1111" / "wren-1111.safetensors", "rb"):
        removed, pending = export.delete_loras(trained, training, [trained / "wren-1111"])
        assert (removed, pending) == ([], ["wren-1111"])
    assert export.purge_scheduled(training, trained) == ["wren-1111"]  # the start, after the file was let go
    assert sorted(p.name for p in trained.iterdir() if not p.name.startswith(".")) == ["ash-2222", "retired"]
    assert export.pending_deletes(trained) == []


def test_a_deletion_scheduled_by_an_earlier_build_is_finished_and_never_restorable(tmp_path) -> None:
    trained, training = tmp_path / "trained", tmp_path / "training"
    weights = write_safetensors(tmp_path / "w.safetensors", lora_tensors())
    export.install(trained, "actor_00000000000000aa", "wren-1111", weights, _metadata(actor="actor_00000000000000aa"))
    export.schedule_removal(training, "actor_00000000000000aa")  # an earlier build's remove.json
    assert export.purge_scheduled(training, trained) == ["wren-1111"]
    assert export.scheduled(training) == [] and lr.LoraStore(trained, training).scan() == []


@pytest.mark.skipif(os.name != "nt", reason="Windows refuses to rename a folder whose file is open")
def test_the_models_are_selected_again_without_a_deleted_lora_still_in_use(tmp_path, monkeypatch) -> None:
    """The app wiring: after a deletion the route selects the models again with the same picks (``force``), and the
    selection, as the GPU worker's own, no longer loads or offers the LoRA even while its file is still held."""
    from i_am_the_director_now.models import lora as lora_module
    from i_am_the_director_now.models import overrides as ov
    from i_am_the_director_now.models import picks as model_picks

    from . import test_model_overrides as tmo
    from .test_lora_slot import CONNECTOR_CONFIG, GOOD, TRANSFORMER
    from .test_lora_strength import StrengthRig

    monkeypatch.setitem(tmo.STRUCTURES, "transformer", TRANSFORMER)
    monkeypatch.delenv(lora_module.LORA_DIR_ENV, raising=False)
    monkeypatch.delenv(ov.DISABLE_ENV, raising=False)
    monkeypatch.delenv(model_picks.PICKS_ENV, raising=False)
    write = tmo.write_safetensors
    with monkeypatch.context() as m:
        m.setattr(tmo, "write_safetensors", lambda path, tensors, fill=0, metadata=None: write(
            path, tensors, fill, metadata or CONNECTOR_CONFIG))  # fmt: skip
        site = tmo.Site(tmp_path / "clone")
    trained = site.settings.trained_lora_dir
    weights = tmo.write_safetensors(tmp_path / "w.safetensors", GOOD)
    export.install(trained, "actor_00000000000000aa", "wren-0001", weights, _metadata(actor="actor_00000000000000aa"))
    rig = StrengthRig(tmp_path / "app", site)
    rt = rig.start()
    try:
        assert [lo.id for lo in rt.identity_loras] == ["wren-0001"]
        assert rt.cast_loras_changed() is False  # the same picks: nothing to select again
        with open(trained / "wren-0001" / "wren-0001.safetensors", "rb"):
            assert export.delete_loras(trained, tmp_path / "training", [trained / "wren-0001"]) == ([], ["wren-0001"])
            assert rt.cast_loras_changed(force=True) is True
            assert rt.identity_loras == () and len(rig.selections) == 2  # no longer loaded, nor offered to an actor
        assert export.finish_deletes(trained, tmp_path / "training") == (["wren-0001"], [])
    finally:
        rt.close()


# --- W23b: Delete beside Restore under "LoRAs without an actor" ---------------------------------------------------


def test_a_lora_without_an_actor_can_be_deleted_for_good(tmp_path) -> None:
    rig = RefRig(tmp_path)
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        _trained_actor(c)
    _clear_cast(rig, tmp_path)  # an actor deleted before W23, or a cleared cast: its LoRA is left without an actor
    rig2 = RefRig(tmp_path)
    trained, results = rig2.settings.trained_lora_dir, rig2.settings.training_dir / export.RESULTS
    with _client(rig2) as c:
        assert c.get("/").status_code == 200
        assert [o["lora_id"] for o in c.get("/api/cast").json()["orphan_loras"]] == ["wren-0001"]
        assert c.request("DELETE", "/api/cast/loras/nope", json={}).status_code == 404
        r = c.request("DELETE", "/api/cast/loras/wren-0001", json={})
        assert r.status_code == 200, r.text
        assert r.json()["orphan_loras"] == [] and not (trained / "wren-0001").exists()
        assert not (results / "wren-0001").exists() and export.pending_deletes(trained) == []
        assert c.post("/api/cast/loras/wren-0001/restore", json={}).status_code == 404
    rig3 = _restart(tmp_path)
    with _client(rig3) as c:
        assert c.get("/").status_code == 200
        assert c.get("/api/cast").json()["orphan_loras"] == []


def test_a_lora_an_actor_has_cannot_be_deleted_from_the_list(tmp_path) -> None:
    rig = RefRig(tmp_path)
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        _trained_actor(c)  # Wren has wren-0001: it is no LoRA without an actor
        assert c.request("DELETE", "/api/cast/loras/wren-0001", json={}).status_code == 404
        assert (rig.settings.trained_lora_dir / "wren-0001" / "wren-0001.safetensors").is_file()


@pytest.mark.skipif(os.name != "nt", reason="Windows refuses to rename a folder whose file is open")
def test_a_lora_without_an_actor_in_use_is_hidden_at_once_and_deleted_when_let_go(tmp_path) -> None:
    rig = RefRig(tmp_path)
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        _trained_actor(c)
    _clear_cast(rig, tmp_path)
    rig2 = RefRig(tmp_path)
    trained = rig2.settings.trained_lora_dir
    with _client(rig2) as c:
        assert c.get("/").status_code == 200
        with open(trained / "wren-0001" / "wren-0001.safetensors", "rb"):
            r = c.request("DELETE", "/api/cast/loras/wren-0001", json={})
            assert r.status_code == 200 and r.json()["orphan_loras"] == []
            assert export.pending_deletes(trained) == ["wren-0001"] and (trained / "wren-0001").exists()
            assert c.post("/api/cast/loras/wren-0001/restore", json={}).status_code == 404
        rig2.runtime._finish_lora_deletes()
        assert not (trained / "wren-0001").exists() and export.pending_deletes(trained) == []
