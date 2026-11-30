"""Diagnostics: the scene context and the director's context and status."""

from __future__ import annotations

from dataclasses import asdict

from fastapi import FastAPI
from fastapi.responses import JSONResponse

from i_am_the_director_now.application.runtime_ports import DIRECTOR_DEFERRED, or_cannot
from i_am_the_director_now.server.routes_common import RouteContext, _json
from i_am_the_director_now.server.views import context_health, director_context_view, scene_context_view


def register(app: FastAPI, context: RouteContext) -> None:
    """The scene context and the director's context and status."""
    runtime = context.runtime

    # -- diagnostics -------------------------------------------------------------------------

    @app.get("/api/scene-context")
    def scene_context() -> JSONResponse:
        return _json(scene_context_view(runtime().snapshot()))

    @app.get("/api/director/context")
    def director_context() -> JSONResponse:
        return _json(director_context_view(runtime().snapshot()))

    @app.get("/api/director/status")
    def director_status() -> JSONResponse:
        rt = runtime()
        snap = rt.snapshot()
        found = or_cannot(rt.director.status, None) if rt.director.running else None
        if found is not None:
            status = asdict(found)
        else:
            status = {"model_id": snap.director_id, "bundle_id": snap.director_id, "multimodal_validated": None,
                      "prompt_revision": snap.director_prompt_sha256}  # fmt: skip
        if rt.director_missing:  # W17: no director yet (its model is asked for when needed)
            from i_am_the_director_now.application.runtime_ports import DIRECTOR_NOT_DOWNLOADED

            status = {**status, "not_downloaded": DIRECTOR_NOT_DOWNLOADED, "server_alive": False}
        if rt.director_deferred:  # W59: a computer with little memory: its first use loads it
            status = {**status, "deferred": DIRECTOR_DEFERRED, "server_alive": False}
        models = rt.models or {}
        director_models = None
        if models:
            director_models = {**(models.get("director") or {}), "last_known_good": models.get("last_known_good"),
                               "launch_id": models.get("launch_id")}  # fmt: skip
        return _json({**status, "models": director_models, "context_health": context_health(snap)})
