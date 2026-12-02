"""The timeline: the scene list, another scene (watched, or continued: W83), history, exports and deleting."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse, Response
from starlette.background import BackgroundTask

import i_am_the_director_now.application.scene_model as scene_models
import i_am_the_director_now.domain.takes as takes
from i_am_the_director_now.domain.coordinator import SubmissionRejected
from i_am_the_director_now.domain.types import NotFound, RuntimeClosed, SessionRecord
from i_am_the_director_now.domain.user_error import words_or_raise
from i_am_the_director_now.media.export import ExportBusy, ExportError, ExportJobs
from i_am_the_director_now.server.bodies import DeleteBody
from i_am_the_director_now.server.routes_common import NO_STORE, RouteContext, _json
from i_am_the_director_now.server.views import (
    _revision_view,
    _with_takes,
    active_takes,
    scene_media,
    scene_models_of,
    scene_summary,
)


HISTORY_LIMIT = 500  # the newest revisions of every scene (History, all scenes)


def register(app: FastAPI, context: RouteContext) -> None:
    """Scenes, history, exports and deletion."""
    holder = context.holder
    runtime = context.runtime
    library = context.library

    # -- the timeline: the scene list, another scene (watched or continued), history, export -------------

    def exports() -> ExportJobs:
        runtime()
        return holder["exports"]

    def row_model(row: Any) -> dict[str, Any] | None:
        return scene_models.view(scene_models.SceneModel.from_json(getattr(row, "model", None)))

    def scene_or_404(rt: Any, epoch: int) -> tuple[Any, str]:
        found = next(((row, started) for row, started in rt.scene_list() if row.epoch == epoch), None)
        if found is None:
            raise HTTPException(404, "no such scene")
        return found

    @app.get("/api/scenes")
    def scenes() -> JSONResponse:
        rt, lib = runtime(), library()
        current = rt.snapshot().epoch
        by_epoch: dict[int, list[SessionRecord]] = {}
        for record in rt.scene_records():
            by_epoch.setdefault(record.epoch, []).append(record)
        chosen = active_takes(rt)
        items = [scene_summary(lib, row, started, by_epoch.get(row.epoch, []), current, chosen,
                               None if row.epoch == current else rt.continue_refusal(row))
                 for row, started in rt.scene_list()]  # fmt: skip
        return _json({"current": current, "scenes": items[::-1]})  # newest first

    @app.get("/api/scenes/{epoch}")
    def scene_detail(epoch: int) -> JSONResponse:
        rt, lib = runtime(), library()
        row, started = scene_or_404(rt, epoch)
        records = rt.scene_records(epoch)
        chosen = active_takes(rt, epoch)
        segments, _, missing = scene_media(lib, records, chosen)
        snap = rt.snapshot()
        current = epoch == snap.epoch
        return _json({
            "scene": scene_summary(lib, row, started, records, snap.epoch, chosen,
                                   None if current else rt.continue_refusal(row)),
            "segments": segments,  # every playable segment, oldest first (the player's timeline)
            "missing": [m.to_json() for m in missing],  # published segments whose video is gone
            "revisions": _with_takes([_revision_view(r, lib, light=True, scene_model=row_model(row))
                                      for r in records], chosen),  # fmt: skip
            # Each segment's takes (another scene's are listed, never switched, until it is continued).
            "takes": takes.slot_views(takes.take_rows(records), chosen, snap.head_slot if current else None,
                                      live=current and str(snap.epoch_status) == "ready"),
        })  # fmt: skip

    # -- W83 (ADR 0032): continue another scene ------------------------------------------------------

    @app.get("/api/scenes/{epoch}/continue")
    def continue_preview(epoch: int) -> JSONResponse:
        """What continuing scene ``epoch`` would stop and what of it is gone (the page's confirmation); nothing
        changes."""
        try:
            return _json(runtime().continue_view(epoch))
        except NotFound as exc:
            return _json({"detail": words_or_raise(exc)}, 404)

    @app.post("/api/scenes/{epoch}/continue")
    def continue_scene(epoch: int) -> JSONResponse:
        """Make scene ``epoch`` the one being directed (its work goes on from its last segment; the current scene's
        work in progress stops). 409 with the reason in plain words when it cannot be done now."""
        try:
            done = runtime().continue_scene(epoch)
        except NotFound as exc:
            return _json({"detail": words_or_raise(exc)}, 404)
        except SubmissionRejected as exc:
            return _json({"detail": words_or_raise(exc)}, 409)
        except RuntimeClosed:
            raise HTTPException(503, "the scene runtime is not running") from None
        return _json({"epoch": done})

    @app.get("/api/history")
    def history(limit: int = HISTORY_LIMIT) -> JSONResponse:
        rt, lib = runtime(), library()
        records = rt.scene_records(limit=min(max(int(limit), 1), HISTORY_LIMIT))
        models = scene_models_of(rt)
        return _json({"current": rt.snapshot().epoch,
                      "revisions": _with_takes([_revision_view(r, lib, light=True, scene_model=models.get(r.epoch))
                                                for r in records], active_takes(rt))})  # fmt: skip

    @app.post("/api/scenes/{epoch}/export")
    def export_scene(epoch: int) -> JSONResponse:
        rt, lib = runtime(), library()
        scene_or_404(rt, epoch)
        _, clips, missing = scene_media(lib, rt.scene_records(epoch), active_takes(rt, epoch))
        try:
            job = exports().start(epoch, clips, missing)
        except ExportBusy as exc:
            return _json({"detail": words_or_raise(exc)}, 409)
        except ExportError as exc:
            return _json({"detail": words_or_raise(exc)}, 422)
        return _json(job.view(), 202)

    @app.get("/api/exports/{export_id}")
    def export_status(export_id: str) -> JSONResponse:
        job = exports().get(export_id)
        if job is None:
            raise HTTPException(404, "no such export")
        return _json(job.view())

    @app.get("/api/exports/{export_id}/file")
    def export_file(export_id: str) -> Response:
        jobs = exports()
        path, job = jobs.download_path(export_id), jobs.get(export_id)
        if path is None or job is None:
            raise HTTPException(404, "this export is not ready, or it was already downloaded (export the scene again)")
        # Removed once it was sent completely (a temporary file); an interrupted download can be retried.
        return FileResponse(path, media_type="video/mp4", filename=job.view()["file_name"],
                            headers={**NO_STORE, "X-Content-Type-Options": "nosniff"},
                            background=BackgroundTask(jobs.downloaded, export_id))  # fmt: skip

    # -- deleting scenes, segments and history ---------------------------------------------

    def _deletion(change: Callable[[], dict[str, Any]], status: int = 200) -> JSONResponse:
        try:
            return _json(change(), status)
        except NotFound as exc:
            return _json({"detail": words_or_raise(exc)}, 404)
        except SubmissionRejected as exc:
            return _json({"detail": words_or_raise(exc)}, 409)
        except RuntimeClosed:
            raise HTTPException(503, "the scene runtime is not running") from None

    def _export_epochs(view: Mapping[str, Any]) -> set[int] | None:
        return None if view["kind"] == "all" else {*view["epochs"], *([view["epoch"]] if view["epoch"] else [])}

    @app.get("/api/deletion")
    def deletion_preview(kind: str, epoch: int | None = None, slot: int | None = None,
                         revision: int | None = None) -> JSONResponse:  # fmt: skip
        """What a delete would remove (counts, disk space, what is in use now); nothing changes."""

        def preview() -> dict[str, Any]:
            view = runtime().delete_preview(kind, epoch=epoch, slot=slot, revision=revision)
            files, size = exports().epoch_files(_export_epochs(view))
            return {**view, "exports": {"files": files, "bytes": size}, "files": view["files"] + files,
                    "bytes": view["bytes"] + size}  # fmt: skip

        return _deletion(preview)

    def _delete(kind: str, body: DeleteBody, **target: int) -> JSONResponse:
        if not body.confirm:
            return _json({"detail": "a delete needs the page's confirmation"}, 422)

        def run() -> dict[str, Any]:
            report = runtime().delete(kind, **target)
            files, size = exports().discard_epochs(_export_epochs(report))  # its scene changed: the export is stale
            freed = report["freed"]
            return {**report, "freed": {"files": freed["files"] + files, "bytes": freed["bytes"] + size}}

        return _deletion(run)

    @app.delete("/api/scenes")
    def delete_all_scenes(body: DeleteBody) -> JSONResponse:
        return _delete("all", body)

    @app.delete("/api/scenes/{epoch}")
    def delete_scene(epoch: int, body: DeleteBody) -> JSONResponse:
        return _delete("scene", body, epoch=epoch)

    @app.delete("/api/scenes/{epoch}/segments/{slot}")
    def delete_segment(epoch: int, slot: int, body: DeleteBody) -> JSONResponse:
        return _delete("segment", body, epoch=epoch, slot=slot)

    @app.delete("/api/history/{revision}")
    def delete_history_entry(revision: int, body: DeleteBody) -> JSONResponse:
        return _delete("entry", body, revision=revision)
