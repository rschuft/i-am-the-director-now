"""Settings > Storage: what the clone's files hold and the clean-ups."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from i_am_the_director_now.server.bodies import StorageCleanBody
from i_am_the_director_now.server.routes_common import RouteContext, _json


def register(app: FastAPI, context: RouteContext) -> None:
    """The storage view, a clean-up's plan and running it."""
    settings = context.settings
    runtime = context.runtime

    # -- Settings > Storage (W7) -----------------------------------------------------------------

    def storage_parts(rt: Any) -> tuple[Any, Any]:
        from i_am_the_director_now.domain import storage
        from i_am_the_director_now.persistence.cast import CastRows
        from i_am_the_director_now.persistence.training import TrainingRows

        places = storage.Places.of(settings, Path(rt.media.published_root).parent)
        jobs = {row["job_id"]: row for row in TrainingRows(rt.store).jobs(limit=1_000_000)}
        actors = CastRows(rt.store).actors()
        snap = rt.snapshot()
        training = getattr(rt, "training", None)
        runner = getattr(rt, "start_images", None)
        ctx = storage.Context(
            jobs=jobs, actors={a["actor_id"]: a["name"] for a in actors},
            bound=frozenset(a["lora_id"] for a in actors if a["lora_id"]),
            training_running="running" if training is not None and training.running else None,
            preview_job_running=runner is not None and runner.running,
            rendering=snap.active is not None, clear_previews=None if runner is None else runner.forget_cleared)  # fmt: skip
        return places, ctx

    @app.get("/api/settings/storage")
    def storage_view() -> JSONResponse:
        """W7: every kind of file the app writes, its size and count (measured now, on request)."""
        from i_am_the_director_now.domain import storage

        rt = runtime()
        places, _ = storage_parts(rt)
        started = time.perf_counter()
        categories = storage.measure(places, scenes=len(rt.store.scene_list()))
        return _json({"categories": categories, "measured_ms": round((time.perf_counter() - started) * 1000, 1)})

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
