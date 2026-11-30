"""W7: Settings > Storage - every kind of file the app writes, measured on request, and the cleanups that keep what
must stay (an actor's current LoRA, a LoRA an actor is bound to, a running job's files, the face-sheet cache
during a render, a scene's media, and anything whose ownership is not the app's).

Synthetic folders under ``tmp_path`` (the layout of one install's state root); no app, no GPU.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from i_am_the_director_now.application import storage
from i_am_the_director_now.application.storage import PREVIEWS_CACHES, RETIRED_LORAS, TRAINING_LEFTOVERS, Context, Places

JOB_A, JOB_B, JOB_C, JOB_OLD = (f"train_{c * 16}" for c in "abcd")


def put(path: Path, size: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x" * size)
    return path


def lora(folder: Path, lora_id: str, meta: dict[str, str], pad: int = 100) -> Path:
    """A LoRA folder with a safetensors file whose header carries ``meta`` (no tensors needed here)."""
    header = json.dumps({"__metadata__": meta}).encode()
    path = folder / lora_id / f"{lora_id}.safetensors"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(header)) + header + b"\0" * pad)
    return path.parent


@pytest.fixture
def site(tmp_path: Path):  # noqa: ANN201
    root = tmp_path / "state"
    p = Places(root / "media", root / "cast", root / "training",
               root / "models" / "overrides" / "video" / "ltx-2.5" / "trained", root / "logs", root / "data")  # fmt: skip
    put(p.media / "published" / "e0001-r000001-opening" / "anchor.png", 1000)  # a scene's media
    put(p.media / "uploads" / "upload_0123456789abcdef.png", 500)
    put(p.exports / "scene-1.mp4", 300)
    put(p.cast / "actor_a" / "photo.png", 200)
    put(p.cast / "actor_b" / "photo.png", 50)
    # Training: A made the current LoRA wren-0002 (its prepared images are shown with it), B failed, C is training,
    # OLD made the retired wren-0001; a folder not named like a job is not the app's.
    for job in (JOB_A, JOB_B, JOB_C, JOB_OLD):
        put(p.jobs / job / "stills" / "p1.png", 400)
        put(p.jobs / job / "dataset.json", 10)
    put(p.jobs / JOB_A / "prepared.json", 20)
    put(p.jobs / JOB_A / "prepared" / "p1.png", 40)
    put(p.jobs / "notes" / "mine.txt", 5)
    current = lora(p.trained, "wren-0002", {"iatdn.job_id": JOB_A, "iatdn.actor_id": "actor_a"})
    put(current / "reference.png", 60)
    lora(p.retired, "wren-0001", {"iatdn.job_id": JOB_OLD, "iatdn.actor_id": "actor_a"})
    lora(p.retired, "hand-1", {"iatdn.actor_id": "actor_a"})  # no training job of this install: not the app's
    lora(p.retired, "ben-0001", {"iatdn.job_id": JOB_B, "iatdn.actor_id": "actor_b"})  # bound below
    put(p.results / "wren-0001" / "result.json", 30)
    put(p.results / "wren-0002" / "result.json", 30)
    put(p.lora_references / "other-lora" / "reference.png", 70)
    put(p.previews / "start_0123456789abcdef" / "image.png", 80)
    put(p.keyframes / "e0001-r000002-action" / "keyframe.png", 100)  # W41: a segment's end keyframe
    put(p.keyframes / "drafts" / "k_0123456789ab" / "keyframe.png", 10)
    put(p.remux / "k1.fmp4", 90)  # stream files being written (W49: the face sheets went with identity hold)
    put(p.remux / "k2.fmp4", 90)
    put(p.logs / "app.log", 15)
    put(p.data / "state.sqlite3", 25)
    put(p.data / "state.sqlite3.v22-20261127T101500123456Z.bak", 40)  # a backup taken before a migration
    put(p.data / "notes.bak", 7)  # not a backup the app wrote
    jobs ={JOB_A: {"job_id": JOB_A, "actor_id": "actor_a", "state": "done", "lora_id": "wren-0002",
                    "finished_at": "2026-11-27T10:00:00"},
            JOB_B: {"job_id": JOB_B, "actor_id": "actor_b", "state": "failed", "lora_id": None},
            JOB_C: {"job_id": JOB_C, "actor_id": "actor_b", "state": "training", "lora_id": None},
            JOB_OLD: {"job_id": JOB_OLD, "actor_id": "actor_a", "state": "done", "lora_id": "wren-0001"}}  # fmt: skip
    cleared: list[bool] = []
    ctx = Context(jobs=jobs, actors={"actor_a": "Wren", "actor_b": "Ben"}, bound=frozenset({"wren-0002", "ben-0001"}),
                  clear_previews=lambda: cleared.append(True))  # fmt: skip
    return p, ctx, cleared


def by_id(categories: list[dict]) -> dict[str, dict]:
    return {c["id"]: c for c in categories}


def test_every_category_is_measured_with_its_size_and_count(site) -> None:
    p, _, _ = site
    got = by_id(storage.measure(p, scenes=1))
    assert list(got) == ["scenes", "keyframes", "uploads", "exports", "history-records", "database-backups", "cast",
                         "actor-records", "trained-loras", "orphan-loras", "retired-loras", "training-results",
                         "lora-references", "logs", "training-leftovers", "previews", "caches"]  # fmt: skip
    # W26: each category sits on its sub-tab, in tab order.
    assert [c["tab"] for c in got.values()] == ["history"] * 6 + ["actors"] * 7 + ["logs"] + ["caches"] * 3
    # W41: the end keyframes, one folder per segment (drafts, previews and work folders count in bytes only).
    assert (got["keyframes"]["bytes"], got["keyframes"]["count"], got["keyframes"]["unit"]) == (110, 1, "segments")
    assert got["keyframes"]["action"] == storage.DELETE_HISTORY
    assert (got["scenes"]["bytes"], got["scenes"]["count"], got["scenes"]["unit"]) == (1000, 1, "scenes")
    # W28: the uploaded pictures are a category of their own; the database file is not one (settings are not
    # storage): its history and actor records count from its usage, here none was given.
    assert (got["uploads"]["bytes"], got["uploads"]["count"], got["uploads"]["unit"]) == (500, 1, "pictures")
    assert got["uploads"]["action"] == storage.DELETE_HISTORY
    assert got["history-records"]["bytes"] == got["actor-records"]["bytes"] == 0
    assert (got["database-backups"]["bytes"], got["database-backups"]["count"]) == (40, 1)
    assert (got["exports"]["bytes"], got["exports"]["count"]) == (300, 1)
    assert (got["cast"]["bytes"], got["cast"]["count"], got["cast"]["unit"]) == (250, 2, "actors")
    assert (got["training-leftovers"]["bytes"], got["training-leftovers"]["count"]) == (4 * 410 + 60 + 5, 5)
    retired = storage.walk(p.retired)[0]
    assert got["retired-loras"]["count"] == 3 and got["retired-loras"]["bytes"] == retired
    assert got["trained-loras"]["count"] == 1 and got["trained-loras"]["action"] == storage.DELETE_ACTORS  # W26
    assert got["orphan-loras"]["count"] == 0  # without the actors' LoRAs known, every trained LoRA is an actor's
    assert got["trained-loras"]["bytes"] == storage.walk(p.trained / "wren-0002")[0]
    assert (got["training-results"]["bytes"], got["training-results"]["count"]) == (60, 2)
    assert (got["lora-references"]["bytes"], got["lora-references"]["count"]) == (70, 1)
    assert (got["previews"]["bytes"], got["previews"]["count"], got["previews"]["action"]) == (80, 1, PREVIEWS_CACHES)
    assert (got["caches"]["bytes"], got["caches"]["count"]) == (180, 2)
    assert got["logs"]["bytes"] == 15
    assert all(c["purpose"] for c in got.values())
    # No category, label, purpose or note names the settings, the prompt edits or the models folder (W28).
    words = " ".join(f"{c['label']} {c['purpose']} {c['note'] or ''}" for c in got.values()).lower()
    assert not any(w in words for w in ("setting", "prompt edit", "override", "models folder", "model file"))
    # A missing folder is zero, not an error.
    empty = Places(*(p.media.parent / "nothing" / n for n in ("m", "c", "t", "tr", "l", "d")))
    assert all(c["bytes"] == 0 and c["count"] == 0 for c in storage.measure(empty, scenes=0))


def test_a_junction_is_never_counted_or_removed(site, tmp_path) -> None:
    import _winapi

    p, ctx, _ = site
    outside = put(tmp_path / "outside" / "big.bin", 10_000).parent
    _winapi.CreateJunction(str(outside), str(p.previews / "start_fedcba9876543210"))
    assert by_id(storage.measure(p, scenes=1))["previews"]["bytes"] == 80
    storage.run(PREVIEWS_CACHES, p, ctx)
    assert (outside / "big.bin").is_file()  # the junction's target is untouched


def test_training_leftovers_go_and_what_must_stay_stays(site) -> None:
    p, ctx, _ = site
    plan = storage.plan(TRAINING_LEFTOVERS, p, ctx).to_json()
    labels = [i["label"] for i in plan["items"]]
    assert labels == ["Wren's training (2026-11-27 10:00): kept its prepared images (shown with its LoRA)",
                      "Ben's training (an earlier launch)", "Wren's training (an earlier launch)"]  # fmt: skip
    # JOB_OLD's LoRA is a retired version that still exists: its folder stays (no prepared images to keep here).
    assert plan["bytes"] == 3 * 410 and plan["blocked"] is None
    assert {"label": "The folder notes", "reason": storage.NOT_OURS} in plan["kept"]
    assert {"label": "The training of Ben", "reason": "not finished"} in plan["kept"]
    report = storage.run(TRAINING_LEFTOVERS, p, ctx)
    assert (report["removed"], report["freed"], report["failed"]) == (3, 3 * 410, [])
    assert sorted(x.name for x in (p.jobs / JOB_A).iterdir()) == ["prepared", "prepared.json"]  # shown with its LoRA
    assert not (p.jobs / JOB_B).exists() and not any((p.jobs / JOB_OLD).iterdir())
    storage.run(RETIRED_LORAS, p, ctx)  # its LoRA gone, the job folder goes whole next time
    after = storage.plan(TRAINING_LEFTOVERS, p, ctx).to_json()["items"]
    assert after == [{"label": "Wren's training (an earlier launch)", "bytes": 0}]  # its empty folder goes too
    assert (p.jobs / JOB_C / "stills" / "p1.png").is_file() and (p.jobs / "notes" / "mine.txt").is_file()
    storage.run(TRAINING_LEFTOVERS, p, ctx)
    assert storage.plan(TRAINING_LEFTOVERS, p, ctx).items == []  # nothing more to remove
    busy = storage.plan(TRAINING_LEFTOVERS, p, Context(**{**ctx.__dict__, "training_running": JOB_C}))
    assert busy.items == [] and "training now" in busy.blocked


def test_retired_versions_go_but_never_a_bound_one_or_one_this_app_did_not_make(site) -> None:
    p, ctx, _ = site
    plan = storage.plan(RETIRED_LORAS, p, ctx).to_json()
    assert [i["label"] for i in plan["items"]] == ["Wren's earlier LoRA wren-0001"]
    assert {"label": "LoRA ben-0001", "reason": "an actor is bound to it"} in plan["kept"]
    assert {"label": "LoRA hand-1", "reason": storage.NOT_OURS} in plan["kept"]
    report = storage.run(RETIRED_LORAS, p, ctx)
    assert report["removed"] == 1 and report["freed"] == plan["bytes"] > 0
    assert not (p.retired / "wren-0001").exists() and not (p.results / "wren-0001").exists()  # its results go too
    assert (p.retired / "hand-1").is_dir() and (p.retired / "ben-0001").is_dir()
    assert (p.trained / "wren-0002" / "wren-0002.safetensors").is_file()  # the current LoRA: never
    assert (p.results / "wren-0002" / "result.json").is_file()
    busy = storage.run(RETIRED_LORAS, p, Context(**{**ctx.__dict__, "training_running": JOB_C}))
    assert busy["removed"] == 0 and busy["blocked"]


def test_previews_are_cleared_unless_in_use(site) -> None:
    p, ctx, cleared = site
    making = Context(**{**ctx.__dict__, "preview_job_running": True})
    held = storage.plan(PREVIEWS_CACHES, p, making).to_json()
    assert held["items"] == [] and {k["label"] for k in held["kept"]} == {"Starting-image previews"}
    report = storage.run(PREVIEWS_CACHES, p, ctx)
    assert [i["label"] for i in report["items"]] == ["Starting-image previews (1)"]
    assert report["freed"] == 80 and cleared == [True]  # the runner forgets its preview
    assert not any(p.previews.iterdir()) and len(list(p.remux.iterdir())) == 2  # stream files go at a start


def test_no_cleanup_touches_a_scene_the_cast_the_logs_or_the_database(site) -> None:
    p, ctx, _ = site
    before = {c["id"]: c["bytes"] for c in storage.measure(p, scenes=1)}
    for action in (TRAINING_LEFTOVERS, RETIRED_LORAS, PREVIEWS_CACHES):  # the W7 cleanups (W26's delete on purpose)
        storage.run(action, p, ctx)
    after = {c["id"]: c["bytes"] for c in storage.measure(p, scenes=1)}
    for kept in ("scenes", "uploads", "exports", "cast", "trained-loras", "lora-references", "logs",
                 "database-backups"):  # fmt: skip
        assert after[kept] == before[kept], kept
    assert (p.media / "published" / "e0001-r000001-opening" / "anchor.png").is_file()
    with pytest.raises(KeyError):
        storage.plan("everything", p, ctx)
