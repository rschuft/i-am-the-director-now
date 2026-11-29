"""Settings > Storage: what the clone's files hold, by sub-tab, and the clean-ups."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from i_am_the_director_now.server.bodies import StorageCleanBody
from i_am_the_director_now.server.routes_common import RouteContext, _json

EXPORT_RUNNING = "Wait until the export finishes: it reads the scenes' videos. Nothing was removed."
TRAINING_NOW = "A LoRA is training now: delete the actors when it is done (or cancel it in the Cast)."
SHEET_NOW = "A reference sheet is being made now: delete the actors when it is done (or cancel it in the Cast)."


def storage_context(rt: Any, exports: Any) -> Any:
    """What the clean-ups must respect and the app's own removal paths, read from the running runtime now."""
    from i_am_the_director_now.cast.deletes import delete_actor
    from i_am_the_director_now.domain import storage
    from i_am_the_director_now.domain.coordinator import SubmissionRejected
    from i_am_the_director_now.persistence.cast import CastRows
    from i_am_the_director_now.persistence.training import TrainingRows

    jobs = {row["job_id"]: row for row in TrainingRows(rt.store).jobs(limit=1_000_000)}
    actors = CastRows(rt.store).actors()
    snap = rt.snapshot()
    training = getattr(rt, "training", None)
    runner = getattr(rt, "start_images", None)
    sheets = getattr(rt, "sheets", None)
    cast = getattr(rt, "cast", None)
    photos: dict[str, int] = {}
    for photo in CastRows(rt.store).photos():
        photos[photo["actor_id"]] = photos.get(photo["actor_id"], 0) + 1
    cast_busy = None
    if training is not None and training.running:
        cast_busy = TRAINING_NOW
    elif sheets is not None and getattr(sheets, "sheet_actor", lambda: None)() is not None:
        cast_busy = SHEET_NOW

    def delete_one(actor_id: str) -> tuple[list[str], list[str]]:
        return delete_actor(cast, training, sheets, actor_id)

    def delete_orphan(lora_id: str) -> tuple[list[str], list[str]]:
        removed, pending = training.delete_orphan_lora(lora_id)
        return list(removed), list(pending)

    def actors_deleted() -> None:
        follow = getattr(rt, "cast_loras_changed", None)  # W23: their LoRAs left the trained folder: select again
        if follow is not None:
            follow(force=True)

    history = None
    if hasattr(rt, "delete_preview"):
        try:
            view = rt.delete_preview("all")
        except (KeyError, SubmissionRejected):
            view = None  # no scene
        if view is not None:
            files, size = exports.epoch_files(None)
            history = {**view, "exports": {"files": files, "bytes": size}, "bytes": view["bytes"] + size}
    history_busy = rt.history_busy() if hasattr(rt, "history_busy") else None
    if history_busy is None and exports.running:
        history_busy = EXPORT_RUNNING

    def delete_history() -> dict[str, Any]:
        if exports.running:
            raise SubmissionRejected(EXPORT_RUNNING)
        report = rt.delete_history()  # refused (nothing removed) when something renders, waits or is directed now
        files, size = exports.discard_epochs(None)  # every scene went: their exported files are stale
        freed = report["freed"]
        return {**report, "freed": {"files": freed["files"] + files, "bytes": freed["bytes"] + size}}

    orphans = tuple(cast.orphan_loras()) if cast is not None and training is not None else ()
    # W28: the uploads no scene has, the database's usage and its compaction (each a delete's own plan item).
    loose = getattr(rt, "loose_uploads", None)
    usage = getattr(rt.store, "usage", None)
    return storage.Context(
        jobs=jobs, actors={a["actor_id"]: a["name"] for a in actors},
        bound=frozenset(a["lora_id"] for a in actors if a["lora_id"]),
        training_running="running" if training is not None and training.running else None,
        preview_job_running=runner is not None and runner.running,
        rendering=snap.active is not None, clear_previews=None if runner is None else runner.forget_cleared,
        cast_actors=tuple(actors) if cast is not None else (), photos=photos, orphans=orphans, cast_busy=cast_busy,
        delete_actor=delete_one if cast is not None else None,
        delete_orphan=delete_orphan if training is not None else None, actors_deleted=actors_deleted,
        forget_actors=CastRows(rt.store).forget_removed_actors if cast is not None else None,
        history=history, history_busy=history_busy,
        delete_history=delete_history if hasattr(rt, "delete_history") else None,
        loose_uploads=None if loose is None else loose(), delete_uploads=getattr(rt, "delete_loose_uploads", None),
        database=None if usage is None else usage(), compact_database=getattr(rt, "compact_database", None))  # fmt: skip


def register(app: FastAPI, context: RouteContext) -> None:
    """The storage view, a clean-up's plan and running it."""
    settings = context.settings
    runtime = context.runtime
    holder = context.holder

    # -- Settings > Storage (W7; sub-tabs and the deletes since W26) ------------------------------------------------

    def storage_parts(rt: Any) -> tuple[Any, Any]:
        from i_am_the_director_now.domain import storage

        places = storage.Places.of(settings, Path(rt.media.published_root).parent)
        return places, storage_context(rt, holder["exports"])

    @app.get("/api/settings/storage")
    def storage_view() -> JSONResponse:
        """W7: every kind of file the app writes, its size and count (measured now, on request), by sub-tab."""
        from i_am_the_director_now.domain import storage

        rt = runtime()
        places, ctx = storage_parts(rt)
        started = time.perf_counter()
        categories = storage.measure(places, scenes=len(rt.store.scene_list()), bound=ctx.bound, database=ctx.database)
        return _json({"categories": categories, "tabs": storage.tabs(categories),
                      "measured_ms": round((time.perf_counter() - started) * 1000, 1)})  # fmt: skip

    @app.get("/api/settings/storage/clean/{action}")
    def storage_plan(action: str) -> JSONResponse:
        """W7: what a cleanup would remove now and the space it frees (nothing is removed)."""
        from i_am_the_director_now.domain import storage

        if action not in storage.ACTIONS:
            raise HTTPException(404, "no such cleanup")
        places, ctx = storage_parts(runtime())
        return _json(storage.plan(action, places, ctx).to_json())

    @app.post("/api/settings/storage/clean")
    def storage_clean(body: StorageCleanBody) -> JSONResponse:
        """W7: run a cleanup (planned again now; the report says what went and the space freed)."""
        from i_am_the_director_now.domain import storage

        if body.action not in storage.ACTIONS:
            raise HTTPException(404, "no such cleanup")
        places, ctx = storage_parts(runtime())
        report = storage.run(body.action, places, ctx)
        if report["blocked"]:
            return _json({"detail": report["blocked"], **report}, 409)
        return _json(report)
