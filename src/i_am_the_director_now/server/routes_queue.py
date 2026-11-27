"""The direction queue: removing a waiting direction, clearing the queue and Retry."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from i_am_the_director_now.domain.coordinator import SubmissionRejected
from i_am_the_director_now.server.bodies import QueueClearBody, QueueRemoveBody, RetryBody
from i_am_the_director_now.server.routes_common import RouteContext, _json
from i_am_the_director_now.server.views import queue_view


def register(app: FastAPI, context: RouteContext) -> None:
    """Removing, clearing and retrying directions."""
    runtime = context.runtime

    # -- the direction queue -------------------------------------------------------------

    @app.post("/api/scene/queue/remove")
    def queue_remove(body: QueueRemoveBody) -> JSONResponse:
        rt = runtime()
        try:
            removed = rt.remove_queued(body.revision)
        except SubmissionRejected as exc:
            return _json({"detail": str(exc)}, 409)
        return _json({"removed": removed, "queue": queue_view(rt.snapshot())})

    @app.post("/api/scene/queue/clear")
    def queue_clear(body: QueueClearBody) -> JSONResponse:
        rt = runtime()
        try:
            cleared = rt.clear_queue(body.reason)
        except SubmissionRejected as exc:
            return _json({"detail": str(exc)}, 409)
        return _json({"cleared": cleared, "reason": body.reason, "queue": queue_view(rt.snapshot())})

    @app.post("/api/scene/retry")
    def retry(body: RetryBody) -> JSONResponse:
        """Make a failed direction again (a new revision, first in line); 409 with the reason."""
        rt = runtime()
        try:
            revision = rt.retry(body.revision)
        except KeyError:
            raise HTTPException(404, "no such direction") from None
        except SubmissionRejected as exc:
            return _json({"detail": str(exc)}, 409)
        return _json({"revision": revision, "retry_of": body.revision, "queue": queue_view(rt.snapshot())}, 202)
