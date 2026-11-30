"""Post-S13 W28: Settings > Storage shows personal work and its byproducts only, and Delete history really clears it.

The Owner: "The storage section of settings shows me that I have history and settings taking up 567 but delete history
says it leaves things behind. The settings aren't really a storage concern, they're configuration vs artifacts we're
keeping or dumping. I should be able to clear history and leave only the app settings, so maybe the settings should be
removed from storage concerns but history should remain and be clearable. Uploaded photos, trained LoRA, all valid for
removal. Settings are part of the app and don't reflect personal work or byproducts of work."

A fixture database grown to tens of MB of scene history (fictional observed facts), a real SQLite file in WAL mode, the
API rig's fake services; no GPU. ``IATDN_EVIDENCE_DIR=<folder>`` writes the measured sizes (``w28-space.json``).
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from i_am_the_director_now.application import storage
from i_am_the_director_now.application.runtime_history import WAIT_RENDERING
from i_am_the_director_now.application.storage import DELETE_HISTORY
from i_am_the_director_now.domain.types import DELETE_ALL

from .test_api import BASE, Rig, _jpeg, _seed
from .test_scene_runtime import TIMEOUT
from .test_storage_deletes import FailingRenderer, _direct, put

FACT = "The woman in the green coat sets a blue cup on the table and looks toward the window. " * 24  # ~2 KB
FACTS = 16_000  # ~33 MB of history


@pytest.fixture
def app(tmp_path):
    rig = Rig(tmp_path)
    rig.persistent = True  # a real database file (WAL), as the app keeps it
    rig.renderer = FailingRenderer()
    with TestClient(rig.app(web_dist=rig.settings.repo_root / "no-dist"), base_url=BASE) as client:
        assert client.get("/").status_code == 200
        yield client, rig
    assert rig.runtime is not None and rig.runtime.faults == []


def _grow_history(rt, n: int = FACTS) -> None:
    """Scene history as a long session leaves it: many observed facts of the scenes' context revisions."""
    contexts = [row[0] for row in rt.store._query("SELECT context_revision FROM contexts")]  # noqa: SLF001
    assert contexts
    with rt.store._transaction() as db:  # noqa: SLF001
        db.executemany("INSERT INTO facts (context_revision, kind, text, confidence, provenance)"
                       " VALUES (?, 'observed', ?, 'visual', 'visual_check')",
                       ((contexts[i % len(contexts)], f"{i}: {FACT}") for i in range(n)))  # fmt: skip


def _grow_app_records(rt, n: int = 400) -> None:
    """The app's own records (not storage): many launches with their model selection reports, and settings."""
    for i in range(n):
        rt.store.record_model_launch("director@x", "gpu@y", {"launch": i, "files": ["models/x.safetensors"] * 60})
    rt.save_preferences({"width": 768, "height": 448, "fps": 24})


def _view(client) -> dict:
    view = client.get("/api/settings/storage").json()
    return {"categories": {c["id"]: c for c in view["categories"]}, "tabs": {t["id"]: t for t in view["tabs"]}}


def _evidence(name: str, data: dict) -> None:
    folder = os.environ.get("IATDN_EVIDENCE_DIR")
    if folder:
        Path(folder).mkdir(parents=True, exist_ok=True)
        (Path(folder) / name).write_text(json.dumps(data, indent=2), encoding="utf-8")


def test_delete_history_returns_the_database_space_and_storage_shows_no_settings(app) -> None:
    client, rig = app
    rt = rig.runtime
    for _ in range(2):
        rig.wait_published(_seed(client).json()["revision"])
    rig.wait_published(_direct(client, "set the table"))
    _grow_history(rt)
    _grow_app_records(rt)
    db = rig.settings.state_db_file
    wal = db.with_name(db.name + "-wal")
    disk_before = {"db": db.stat().st_size, "wal": wal.stat().st_size if wal.exists() else 0}

    before = _view(client)
    cats = before["categories"]
    # Storage: no category names the settings; the database's history is shown as history, the cast's records as the
    # actors' (none here); the app's own records (settings, launches) are in no category.
    assert "database" not in cats and not any("setting" in c["label"].lower() for c in cats.values())
    history = cats["history-records"]
    assert history["tab"] == "history" and history["count"] >= 3 and history["action"] == DELETE_HISTORY
    file_bytes = rt.store.file_bytes()
    assert history["bytes"] > 30 * 1024**2 and history["bytes"] <= file_bytes
    assert cats["actor-records"]["bytes"] == 0 and cats["uploads"]["count"] >= 2  # the starting images
    history_tab = before["tabs"]["history"]["bytes"]

    plan = client.get(f"/api/settings/storage/clean/{DELETE_HISTORY}").json()
    records = plan["items"][-1]
    assert records["label"] == "The history's records in the database (their space is given back)"
    assert records["bytes"] >= history["bytes"] - rt.store.usage()["free_bytes"]
    assert plan["kept"] == []  # nothing another clean-up removes is left, and never the settings
    r = client.post("/api/settings/storage/clean", json={"action": DELETE_HISTORY})
    assert r.status_code == 200, r.text
    report = r.json()
    assert report["failed"] == [] and report["database"]["after"] < report["database"]["before"]
    disk_after = {"db": db.stat().st_size, "wal": wal.stat().st_size if wal.exists() else 0}
    assert disk_after["db"] + disk_after["wal"] < 2 * 1024**2  # the file shrank: settings and launches only
    after = _view(client)
    cats = after["categories"]
    assert cats["history-records"]["count"] == 0 and cats["history-records"]["bytes"] < 16 * 1024
    assert cats["uploads"]["count"] == 0 and cats["scenes"]["count"] == 0
    assert after["tabs"]["history"]["bytes"] < 16 * 1024  # ~0: what is left is not history
    # The settings stay.
    assert rt.load_preferences()["width"] == 768
    assert rt.store.last_model_launch()["director_bundle_id"] == "director@x"
    _evidence("w28-space.json", {"disk_before": disk_before, "disk_after": disk_after,
                                 "history_records_before": history["bytes"], "history_tab_before": history_tab,
                                 "history_tab_after": after["tabs"]["history"]["bytes"],
                                 "history_records_after": cats["history-records"]["bytes"],
                                 "report": {k: report[k] for k in ("freed", "removed", "database", "notes")}})  # fmt: skip


def test_compaction_never_runs_while_something_renders_and_the_timer_runs_it_after(app) -> None:
    client, rig = app
    rt = rig.runtime
    rig.wait_published(_seed(client).json()["revision"])
    _grow_history(rt, 3000)
    with rt.store._transaction() as db:  # noqa: SLF001 - deleted rows leave free pages
        db.execute("DELETE FROM facts")
    rig.renderer.gates["continuation"] = gate = threading.Event()
    rendering = _direct(client, "pour the wine")
    rt.wait_until(lambda s: s.active is not None and s.active.revision == rendering, TIMEOUT)
    size = rt.store.file_bytes()
    done = rt.compact_database()
    assert done["deferred"] is True and rt.store.file_bytes() == size and rt._compact_pending  # noqa: SLF001
    gate.set()
    rig.wait_published(rendering)
    # W54: and until the published render's effect has let its inputs go (it does so after the state change)
    rt.wait_until(lambda s: s.active is None and s.pending_revision is None and rt.history_busy() is None, TIMEOUT)
    rt._compact_later()  # noqa: SLF001 - the timer's tick
    assert not rt._compact_pending and rt.store.file_bytes() < size  # noqa: SLF001


def test_delete_history_with_no_scene_still_removes_loose_uploads_and_free_space(app) -> None:
    client, rig = app
    rt = rig.runtime
    rig.wait_published(_seed(client).json()["revision"])
    _grow_history(rt, 2000)
    rt.delete(DELETE_ALL)  # Delete all scenes: the rows go, the file keeps its size
    assert rt.scene_list() == []
    spare = put(rt.media.uploads_root / "upload_00000000000000aa.png", b"\x89PNG spare")
    plan = client.get(f"/api/settings/storage/clean/{DELETE_HISTORY}").json()
    assert [i["label"] for i in plan["items"]] == ["1 uploaded picture no scene has",
                                                   "The history's records in the database (their space is given back)"]
    assert plan["items"][1]["bytes"] >= storage.COMPACT_MIN_BYTES
    size = rt.store.file_bytes()
    report = client.post("/api/settings/storage/clean", json={"action": DELETE_HISTORY}).json()
    assert report["removed"] == 2 and not spare.exists() and rt.store.file_bytes() < size // 2
    assert client.get(f"/api/settings/storage/clean/{DELETE_HISTORY}").json()["items"] == []


def test_an_upload_being_written_or_held_by_a_player_is_never_removed(app) -> None:
    client, rig = app
    rt = rig.runtime
    root = rt.media.uploads_root
    writing = put(root / "upload_00000000000000bb.png", b"\x89PNG being written")
    playing = put(root / "upload_00000000000000cc.png", b"\x89PNG on screen")
    rt.playback_heartbeat("browser-1", ["upload_00000000000000cc/image.png"], 30.0)  # a player holds it
    assert rt.loose_uploads() == {"files": 1, "bytes": writing.stat().st_size}
    with rt._writers_lock:  # noqa: SLF001 - a submission is writing uploads now (runtime_support.writes_uploads)
        rt._upload_writers += 1  # noqa: SLF001
    try:
        assert rt.delete_loose_uploads() == {"files": 0, "bytes": 0, "kept": 1}
        assert writing.is_file()
    finally:
        with rt._writers_lock:  # noqa: SLF001
            rt._upload_writers -= 1  # noqa: SLF001
    assert rt.delete_loose_uploads()["files"] == 1 and not writing.exists() and playing.is_file()
    rt.playback_release("browser-1")
    assert rt.loose_uploads()["files"] == 1  # let go: the next Delete history removes it


def test_every_method_that_writes_uploads_is_counted(app, tmp_path) -> None:
    """The methods that write managed uploads before a scene records them hold the writers' count while they run."""
    _, rig = app
    rt = rig.runtime
    seen: list[int] = []
    real = rt._normalized_reference  # noqa: SLF001

    def spy(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
        seen.append(rt._upload_writers)  # noqa: SLF001
        return real(*args, **kwargs)

    rt._normalized_reference = spy  # noqa: SLF001
    names = ("submit_seed", "add_reference", "add_actor_reference", "replace_reference", "pick_reference_person",
             "detect_waiting_references")  # fmt: skip
    assert all(getattr(type(rt), n).__wrapped__ for n in names)  # runtime_support.writes_uploads
    picture = put(tmp_path / "start.jpg", _jpeg())  # synthetic pictures, no person
    reference = put(tmp_path / "reference.jpg", _jpeg(color=(40, 90, 200)))
    rig.wait_published(rt.submit_seed(picture, references=[_upload(reference)]))
    assert seen and all(n == 1 for n in seen) and rt._upload_writers == 0  # noqa: SLF001


def _upload(path: Path):  # noqa: ANN202
    from i_am_the_director_now.application.runtime_ports import ReferenceUpload

    return ReferenceUpload(path, "", "subject")


def test_delete_history_is_still_refused_while_rendering(app) -> None:
    client, rig = app
    rt = rig.runtime
    rig.wait_published(_seed(client).json()["revision"])
    rig.renderer.gates["continuation"] = gate = threading.Event()
    rendering = _direct(client, "pour the wine")
    rt.wait_until(lambda s: s.active is not None and s.active.revision == rendering, TIMEOUT)
    put(rt.media.uploads_root / "upload_00000000000000dd.png", b"\x89PNG spare")
    plan = client.get(f"/api/settings/storage/clean/{DELETE_HISTORY}").json()
    assert plan["items"] == [] and plan["blocked"] == WAIT_RENDERING
    with pytest.raises(Exception, match="Wait until rendering finishes"):
        rt.delete_loose_uploads()
    assert (rt.media.uploads_root / "upload_00000000000000dd.png").is_file()
    gate.set()
    rig.wait_published(rendering)
