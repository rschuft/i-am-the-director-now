"""Post-S13 W26: Settings > Storage's sub-tabs and its three deletes - Delete all actors, Delete history, Delete logs.

The Owner: "The storage section of settings ought to be able to delete all actor loras if requested." / "On the actor
loras, I meant clean up the actor itself as well." / "The settings should be able to delete the logs and history if the
user requests it." / "Override directory contents don't need to be cleaned up in settings." Each delete is the W7 plan,
confirm, run and report: the plan removes nothing, the run plans again and removes exactly that.

Fixture state under ``tmp_path`` only (scratch state roots, fixture LoRAs, fake services); no GPU, no real files.
"""

from __future__ import annotations

import os
import threading
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from i_am_the_director_now import childproc
from i_am_the_director_now.application import storage
from i_am_the_director_now.application.runtime_history import WAIT_RENDERING
from i_am_the_director_now.application.storage import DELETE_ACTORS, DELETE_HISTORY, DELETE_LOGS, Context, Places
from i_am_the_director_now.models import layout
from i_am_the_director_now.server import routes_storage
from i_am_the_director_now.training import export

from .test_api import BASE, SEED as API_SEED, FakeRenderer, Rig, _seed
from .test_lora_delete import _client, _restart, _trained_actor
from .test_lora_references import RefRig, _old_lora
from .test_scene_runtime import TIMEOUT
from .test_timeline import FakeJoin


def put(path: Path, data: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _places(root: Path) -> Places:
    return Places(root / "media", root / "cast", root / "training",
                  root / "models" / "overrides" / "video" / "ltx-2.5" / "trained", root / "logs", root / "data")  # fmt: skip


def _files(root: Path) -> dict[str, bytes]:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


# --- the sub-tabs ------------------------------------------------------------------------------------------------


def test_every_category_sits_on_one_sub_tab_and_each_tab_offers_its_clean_ups(tmp_path) -> None:
    p = _places(tmp_path)
    put(p.cast / "actor_a" / "photo.png", b"x" * 200)
    put(p.trained / "wren-0001" / "wren-0001.safetensors", b"x" * 300)  # an actor has it
    put(p.trained / "old-0001" / "old-0001.safetensors", b"x" * 50)  # no actor has it
    put(p.logs / "gpu-worker.log", b"x" * 15)
    put(p.media / "published" / "e0001-r000001-opening" / "anchor.png", b"x" * 1000)
    categories = storage.measure(p, scenes=1, bound={"wren-0001"})
    got = {c["id"]: c for c in categories}
    assert (got["trained-loras"]["count"], got["trained-loras"]["bytes"]) == (1, 300)
    assert (got["orphan-loras"]["count"], got["orphan-loras"]["bytes"]) == (1, 50)
    assert got["orphan-loras"]["label"] == "LoRAs without an actor"
    tabs = storage.tabs(categories)
    assert [(t["id"], t["label"]) for t in tabs] == [("actors", "Actors & LoRAs"), ("history", "Scenes & history"),
                                                     ("logs", "Logs"), ("caches", "Caches & leftovers")]  # fmt: skip
    assert [[a["id"] for a in t["actions"]] for t in tabs] == [
        [DELETE_ACTORS, storage.RETIRED_LORAS], [DELETE_HISTORY], [DELETE_LOGS],
        [storage.PREVIEWS_CACHES, storage.TRAINING_LEFTOVERS]]  # fmt: skip
    assert [t["bytes"] for t in tabs] == [550, 1000, 15, 0] and all(t["holds"] for t in tabs)
    assert {c["tab"] for c in categories} == {t["id"] for t in tabs}
    # Every action of a tab is a known clean-up with a plain title; the deletes confirm with their own words.
    assert all(a["id"] in storage.ACTIONS and a["title"] for t in tabs for a in t["actions"])
    assert storage.plan(DELETE_LOGS, p, Context(jobs={}, actors={}, bound=frozenset())).to_json()["confirm"] == \
        "Delete logs"  # fmt: skip


def test_no_category_or_clean_up_reaches_into_the_overrides(tmp_path) -> None:
    """The overrides (the Owner's own model files and LoRAs) are never measured, offered or touched; the trained-LoRA
    folder is the one place under it the app writes."""
    p = _places(tmp_path)
    overrides = p.trained.parent.parent.parent  # <state>\models\overrides
    mine = {"video/ltx-2.5/lora/sunbeam/sunbeam.safetensors": b"sunbeam", "video/ltx-2.5/text_encoder/te.safetensors":
            b"te", "language/gemma/model.gguf": b"gguf"}  # fmt: skip
    for name, data in mine.items():
        put(overrides / name, data)
    put(p.logs / "app.log", b"log")
    before = _files(overrides)
    measured = sum(c["bytes"] for c in storage.measure(p, scenes=0, bound=set()))
    assert measured == 3  # only the log: nothing under the overrides is counted
    ctx = Context(jobs={}, actors={}, bound=frozenset())
    for action in storage.ACTIONS:
        storage.run(action, p, ctx)
    assert _files(overrides) == before


# --- Delete logs -------------------------------------------------------------------------------------------------


def test_delete_logs_deletes_the_log_files_and_empties_the_one_being_written(tmp_path) -> None:
    p = _places(tmp_path)
    current = put(p.logs / "gpu-worker.log", b"started\n")
    put(p.logs / "gpu-worker.log.1", b"x" * 50)
    put(p.logs / "director-llama-server.log", b"y" * 20)
    put(p.logs / "update.log", b"z" * 10)
    put(p.logs / "more" / "imagegen.log", b"w" * 5)
    sink = childproc._acquire_sink(current, childproc.LOG_CAP_BYTES, childproc.LOG_BACKUPS)  # a helper writes it now
    try:
        sink.write(b"working\n")
        ctx = Context(jobs={}, actors={}, bound=frozenset())
        plan = storage.plan(DELETE_LOGS, p, ctx).to_json()
        assert [i["label"] for i in plan["items"]] == [
            "director-llama-server.log", "gpu-worker.log (being written now: emptied, not deleted)", "gpu-worker.log.1",
            "more/imagegen.log", "update.log"]  # fmt: skip
        assert plan["bytes"] == 20 + 16 + 50 + 5 + 10 and plan["blocked"] is None
        assert len(_files(p.logs)) == 5  # the plan removed nothing
        report = storage.run(DELETE_LOGS, p, ctx)
        assert (report["removed"], report["freed"], report["failed"]) == (5, plan["bytes"], [])
        assert report["notes"] == ["gpu-worker.log is being written now: it was emptied, not deleted."]
        # The open log is the same file, empty, and its writer goes on writing to it; every other log is gone.
        assert current.is_file() and current.stat().st_size == 0
        assert _files(p.logs) == {"gpu-worker.log": b""}
        sink.write(b"after\n")
        assert current.read_bytes() == b"after\n"
    finally:
        childproc._release_sink(sink)


@pytest.mark.skipif(os.name != "nt", reason="Windows refuses to delete a file another program holds open")
def test_a_log_another_program_holds_open_is_emptied_in_place(tmp_path) -> None:
    p = _places(tmp_path)
    held = put(p.logs / "update.log", b"z" * 10)
    with open(held, "rb"):
        report = storage.run(DELETE_LOGS, p, Context(jobs={}, actors={}, bound=frozenset()))
        assert report["removed"] == 1 and held.is_file() and held.stat().st_size == 0
    assert report["notes"] == ["update.log is open in another program: it was emptied, not deleted."]


# --- Delete all actors -------------------------------------------------------------------------------------------


def _cast(c) -> dict:
    return c.get("/api/cast").json()


@pytest.mark.skipif(os.name != "nt", reason="Windows refuses to rename a folder whose file is open")
def test_delete_all_actors_goes_through_delete_actor_and_a_lora_in_use_is_hidden_then_deleted(tmp_path) -> None:
    rig = RefRig(tmp_path)
    trained, training = rig.settings.trained_lora_dir, rig.settings.training_dir
    results = training / export.RESULTS
    # The Owner's own files: an installed video LoRA (Sunbeam) and a part override, and a reference image saved for
    # his LoRA. Never touched.
    overrides = trained.parent.parent  # <state>\models\overrides\video
    own = {overrides / "ltx-2.5" / "lora" / "sunbeam" / "sunbeam.safetensors": b"sunbeam",
           overrides / "ltx-2.5" / "text_encoder" / "te.safetensors": b"te",
           training / "lora-references" / "sunbeam" / "reference.png": b"png"}  # fmt: skip
    for path, data in own.items():
        put(path, data)
    held = None
    try:
        with _client(rig) as c:
            assert c.get("/").status_code == 200
            wren, ash = _trained_actor(c, "Wren"), _trained_actor(c, "Ash")
            loras = {a["actor_id"]: a["lora_id"] for a in _cast(c)["actors"]}
            _old_lora(rig, "actor_00000000000000ee-1")  # trained for an actor deleted long ago: without an actor
            assert [o["lora_id"] for o in _cast(c)["orphan_loras"]] == ["actor_00000000000000ee-1"]
            follows: list[bool] = []
            changed = rig.runtime.cast_loras_changed
            rig.runtime.cast_loras_changed = lambda force=False: follows.append(force) or changed(force=force)
            view = c.get("/api/settings/storage").json()
            got = {cat["id"]: cat for cat in view["categories"]}
            assert (got["cast"]["count"], got["trained-loras"]["count"], got["orphan-loras"]["count"]) == (2, 2, 1)
            held = open(trained / loras[wren] / f"{loras[wren]}.safetensors", "rb")  # a render holds Wren's LoRA

            plan = c.get(f"/api/settings/storage/clean/{DELETE_ACTORS}").json()
            labels = [i["label"] for i in plan["items"]]
            assert labels == [f"Ash: 9 photos, LoRA {loras[ash]}", f"Wren: 9 photos, LoRA {loras[wren]}",
                              "LoRA actor_00000000000000ee-1, without an actor",
                              "The actors' records in the database (their space is given back)"]  # fmt: skip
            assert plan["bytes"] > 0 and plan["blocked"] is None and plan["confirm"] == "Delete all actors"
            assert plan["kept"] == []  # W28: the models folder is not storage; no kept note names it
            assert len(_cast(c)["actors"]) == 2 and follows == []  # the plan removed nothing

            r = c.post("/api/settings/storage/clean", json={"action": DELETE_ACTORS})
            assert r.status_code == 200, r.text
            report = r.json()
            files = sum(i["bytes"] for i in plan["items"][:3])
            assert (report["removed"], report["failed"]) == (4, [])
            shrank = report["database"]["before"] - report["database"]["after"]  # W28: the file shrank
            assert shrank > 0 and 0 < report["freed"] - shrank < files  # Wren's LoRA, in use, is not freed yet
            assert report["notes"] == [f"LoRA {loras[wren]} is in use by a render: it is hidden now and deleted as "
                                       "soon as the render lets go of it (never offered for Restore)."]  # fmt: skip
            assert follows == [True]  # the models are selected again, as after the Cast's Delete actor
            cast = _cast(c)
            assert cast["actors"] == [] and cast["orphan_loras"] == []
            assert not any(rig.settings.cast_dir.iterdir())
            # Ash's LoRA and the LoRA without an actor are gone now; Wren's, in use, is hidden, never restorable.
            assert not (trained / loras[ash]).exists() and not (results / loras[ash]).exists()
            assert not (trained / "actor_00000000000000ee-1").exists()
            assert (trained / loras[wren] / f"{loras[wren]}.safetensors").is_file()
            assert export.pending_deletes(trained) == [loras[wren]]
            assert layout.pending_deletes(trained) == {loras[wren]}
            for lora_id in (*loras.values(), "actor_00000000000000ee-1"):
                assert c.post(f"/api/cast/loras/{lora_id}/restore", json={}).status_code == 404
            after = {cat["id"]: cat for cat in c.get("/api/settings/storage").json()["categories"]}
            assert (after["cast"]["count"], after["trained-loras"]["count"], after["orphan-loras"]["count"]) == (0, 0, 0)
            assert c.get(f"/api/settings/storage/clean/{DELETE_ACTORS}").json()["items"] == []  # nothing more

            held.close()
            held = None
            rig.runtime._finish_lora_deletes()  # let go: the runtime's timer deletes it
            assert not (trained / loras[wren]).exists() and not (results / loras[wren]).exists()
            assert export.pending_deletes(trained) == []
        assert all(path.read_bytes() == data for path, data in own.items())  # the Owner's own files stay
        rig2 = _restart(tmp_path)
        with _client(rig2) as c:
            assert c.get("/").status_code == 200
            assert _cast(c)["orphan_loras"] == [] and _cast(c)["actors"] == []
    finally:
        if held is not None:
            held.close()


def test_delete_all_actors_waits_for_a_training_and_changes_nothing(tmp_path, monkeypatch) -> None:
    rig = RefRig(tmp_path)
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        _trained_actor(c, "Wren")
        monkeypatch.setattr(type(rig.runtime.training), "running", property(lambda self: True))
        plan = c.get(f"/api/settings/storage/clean/{DELETE_ACTORS}").json()
        assert plan["items"] == [] and plan["blocked"] == routes_storage.TRAINING_NOW
        r = c.post("/api/settings/storage/clean", json={"action": DELETE_ACTORS})
        assert r.status_code == 409 and r.json()["detail"] == routes_storage.TRAINING_NOW
        assert [a["name"] for a in _cast(c)["actors"]] == ["Wren"]


# --- Delete history ----------------------------------------------------------------------------------------------


class FailingRenderer(FakeRenderer):
    """The API rig's renderer; a render of a revision in ``fail`` raises (its direction fails and holds the queue)."""

    def __init__(self) -> None:
        super().__init__()
        self.fail: set[int] = set()

    def render(self, request, *, timeout_s: float, on_progress=None):  # noqa: ANN001, ANN201
        gate = self.gates.get(request.mode)
        if gate is not None:
            assert gate.wait(TIMEOUT)  # the render runs until the test lets it end (then the parent passes the gate)
        if request.revision in self.fail:
            raise RuntimeError("the render failed")
        return super().render(request, timeout_s=timeout_s, on_progress=on_progress)


@pytest.fixture
def api(tmp_path):
    rig, join = Rig(tmp_path), FakeJoin()
    rig.renderer = FailingRenderer()
    with TestClient(rig.app(web_dist=rig.settings.repo_root / "no-dist", export_join=join), base_url=BASE) as client:
        assert client.get("/").status_code == 200
        yield client, rig, join
    assert rig.runtime is not None and rig.runtime.faults == []


def _direct(client, text: str) -> int:
    r = client.post("/api/scene", json={"instruction": text})
    assert r.status_code in (200, 202), r.text
    return r.json()["revision"]


def _refused(client, rig, detail: str) -> None:
    """The plan says why it waits and offers nothing; the run is refused; nothing was removed."""
    scenes = len(rig.runtime.scene_list())
    plan = client.get(f"/api/settings/storage/clean/{DELETE_HISTORY}").json()
    assert plan["items"] == [] and plan["blocked"] == detail
    r = client.post("/api/settings/storage/clean", json={"action": DELETE_HISTORY})
    assert r.status_code == 409 and r.json()["detail"] == detail and r.json()["removed"] == 0
    assert len(rig.runtime.scene_list()) == scenes and rig.runtime.store.deletions() == []


def test_delete_history_waits_for_rendering_queued_directions_and_an_export_then_deletes_every_scene(api) -> None:
    client, rig, join = api
    rt = rig.runtime
    first = [rig.wait_published(_seed(client, prompt=API_SEED).json()["revision"])]
    first.append(rig.wait_published(_direct(client, "set the table")))
    live = rig.wait_published(_seed(client).json()["revision"])
    # W28: an uploaded picture no scene has is history too (Delete history removes it); a file being received is
    # not an upload yet. Not history: the Cast (Delete all actors removes it), settings and prompt edits.
    spare = put(rig.media.uploads_root / "upload_feedfacefeedface.png", b"\x89PNG spare")
    incoming = put(rig.media.uploads_root / "incoming_0123.bin", b"being received")
    rt.save_preferences({"width": 768, "height": 448, "fps": 24})
    now = "2026-11-28T00:00:00.000+00:00"
    with rt.store._transaction() as db:  # noqa: SLF001 - a cast row as the Cast writes it
        db.execute("INSERT INTO actors (actor_id, name, trigger, trigger_origin, created_at, updated_at)"
                   " VALUES ('actor_0123456789abcdef', 'Ann', 'ann1', 'generated', ?, ?)", (now, now))
    prompt = client.get("/api/settings").json()["prompts"][0]
    edited = client.put(f"/api/settings/prompts/{prompt['id']}", json={"text": prompt["text"] + " Keep it calm."})
    assert edited.status_code == 200, edited.text
    config = _files(rig.settings.config_dir)
    assert config  # the prompt edit

    # Rendering: refused, nothing removed.
    rig.renderer.gates["continuation"] = gate = threading.Event()
    rendering = _direct(client, "pour the wine")
    rt.wait_until(lambda s: s.active is not None and s.active.revision == rendering, TIMEOUT)
    _refused(client, rig, WAIT_RENDERING)
    # Rendering with a direction waiting behind it; then that render fails: the queue holds the waiting direction,
    # nothing renders, and it still waits.
    waiting = _direct(client, "light the candles")
    rt.wait_until(lambda s: waiting in (s.pending_revision, *s.queued_revisions), TIMEOUT)
    _refused(client, rig, WAIT_RENDERING)
    rig.renderer.fail.add(rendering)
    gate.set()
    snap = rt.wait_until(lambda s: s.held_revision == rendering, TIMEOUT)
    assert snap.active is None and {snap.pending_revision, *snap.queued_revisions} - {None} == {waiting}
    _refused(client, rig, WAIT_RENDERING)
    assert client.post("/api/scene/queue/remove", json={"revision": waiting}).status_code == 200
    rt.wait_until(lambda s: not s.queued_revisions and s.pending_revision is None and s.held_revision is None, TIMEOUT)

    # An export reads the scenes' videos (it leases them): refused until it ends.
    join.gate = threading.Event()
    started = client.post("/api/scenes/1/export", json={}).json()
    assert join.entered.wait(TIMEOUT)
    _refused(client, rig, routes_storage.EXPORT_RUNNING)
    join.gate.set()
    job = client.app.state.exports.get(started["id"])
    assert job.done.wait(TIMEOUT) and job.state == "done"

    plan = client.get(f"/api/settings/storage/clean/{DELETE_HISTORY}").json()
    assert plan["blocked"] is None and plan["confirm"] == "Delete history"
    item, loose, records = plan["items"]
    assert item["label"].startswith("2 scenes with their uploaded pictures, directions, renders and history (")
    assert "1 exported video" in item["label"] and item["label"].endswith("; the scene on screen ends")
    assert loose == {"label": "1 uploaded picture no scene has", "bytes": len(b"\x89PNG spare")}
    assert records["label"] == "The history's records in the database (their space is given back)"
    assert item["bytes"] > 0 and records["bytes"] > 0 and len(rt.scene_list()) == 2  # the plan removed nothing
    # W28: what stays is named only when another clean-up removes it; never the settings.
    assert plan["kept"] == [{"label": "The Cast: the actors, their photos and LoRAs",
                             "reason": "Delete all actors removes them"}]  # fmt: skip

    r = client.post("/api/settings/storage/clean", json={"action": DELETE_HISTORY})
    assert r.status_code == 200, r.text
    report = r.json()
    shrank = report["database"]["before"] - report["database"]["after"]
    assert (report["removed"], report["failed"]) == (3, []) and shrank > 0
    assert report["freed"] == item["bytes"] + loose["bytes"] + shrank
    assert "The scene on screen ended: the page starts fresh." in report["notes"]
    assert report["history"]["kind"] == "all" and report["history"]["ended_scene"] is True
    # A fresh start: no scene, no history; the rows went through the app's own delete of every scene.
    state = client.get("/api/state").json()
    assert state["epoch"] == 0 and state["epoch_status"] == "none"
    assert client.get("/api/scenes").json() == {"current": 0, "scenes": []}
    count = lambda table: rt.store._query(f"SELECT COUNT(*) FROM {table}")[0][0]  # noqa: E731, SLF001
    for table in ("sessions", "scenes", "contexts", "takes", "scene_references"):
        assert count(table) == 0, table
    assert [row["kind"] for row in rt.store.deletions()] == ["all"]
    published = rig.media.published_root
    assert not any((published / rec.result.bundle_id).exists() for rec in (*first, live))
    assert job.state == "deleted" and not job.path.exists()  # its export went with it
    # Every uploaded picture went (the scenes' and the spare one); the file being received, the Cast, the settings and
    # the prompt files stay.
    assert not spare.exists() and incoming.read_bytes() == b"being received"
    assert sorted(f.name for f in rig.media.uploads_root.iterdir()) == ["incoming_0123.bin"]
    assert count("actors") == 1
    assert rt.load_preferences()["width"] == 768 and _files(rig.settings.config_dir) == config
    assert client.get(f"/api/settings/storage/clean/{DELETE_HISTORY}").json()["items"] == []  # nothing more
    view = {c["id"]: c for c in client.get("/api/settings/storage").json()["categories"]}
    assert view["history-records"]["count"] == 0 and view["history-records"]["bytes"] < 4096
    assert view["uploads"]["count"] == 1 and view["scenes"]["count"] == 0  # the file being received
    # The start state works: a new scene opens.
    rig.wait_published(_seed(client).json()["revision"])
