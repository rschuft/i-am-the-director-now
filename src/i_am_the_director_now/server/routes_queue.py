"""The direction queue: removing a waiting direction, clearing the queue and Retry."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from i_am_the_director_now.domain.coordinator import SubmissionRejected
from i_am_the_director_now.domain.types import NotFound
from i_am_the_director_now.domain.user_error import words_or_raise
from i_am_the_director_now.models import downloads as dl
from i_am_the_director_now.server.bodies import QueueClearBody, QueueRemoveBody, RetryBody
from i_am_the_director_now.server.routes_common import RouteContext, _json, gated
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
            return _json({"detail": words_or_raise(exc)}, 409)
        return _json({"removed": removed, "queue": queue_view(rt.snapshot())})

    @app.post("/api/scene/queue/clear")
    def queue_clear(body: QueueClearBody) -> JSONResponse:
        rt = runtime()
        try:
            cleared = rt.clear_queue(body.reason)
        except SubmissionRejected as exc:
            return _json({"detail": words_or_raise(exc)}, 409)
        return _json({"cleared": cleared, "reason": body.reason, "queue": queue_view(rt.snapshot())})

    @app.post("/api/scene/retry")
    def retry(body: RetryBody) -> JSONResponse:
        """Make a failed direction again (a new revision, first in line); 409 with the reason. W17: a directed one asks
        for the director's model when the launch has none (``download``: the user's answer; No: no retry)."""
        rt = runtime()
        record = rt.snapshot().record(body.revision)
        directed = record is None or record.direction_mode != "direct"
        gates = [rt.director_gate(directed)]
        if body.download is False and gates and gates[0].names:
            return _json({"detail": dl.DIRECTOR_DECLINED["direction"]}, 409)
        try:
            status, result = gated(lambda: rt.models_gate(gates, body.download, lambda: rt.retry(body.revision))
                                   if gates else rt.retry(body.revision), lambda r: (200, {"revision": r}))  # fmt: skip
        except NotFound:
            raise HTTPException(404, "no such direction") from None
        if status != 200:
            return _json({**result, "retry_of": body.revision}, status)
        revision = result["revision"]
        return _json({"revision": revision, "retry_of": body.revision, "queue": queue_view(rt.snapshot())}, 202)
