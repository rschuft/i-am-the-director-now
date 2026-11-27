"""The app's model download (W16): its state, Cancel, Retry, and the face-detection question's answer.

Every operation that needs a model asks through its own route (409 ``models_needed``, then the same request with
``download``); these routes serve the one download all of them share (``models/downloads.py``).
"""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from i_am_the_director_now.domain.coordinator import SubmissionRejected
from i_am_the_director_now.models.downloads import DownloadBusy
from i_am_the_director_now.server.bodies import AnswerBody
from i_am_the_director_now.server.routes_common import RouteContext, _json


def register(app: FastAPI, context: RouteContext) -> None:
    """The download's state and its buttons."""
    runtime = context.runtime

    def service() -> Any:
        downloads = getattr(runtime(), "downloads", None)
        if downloads is None:
            raise HTTPException(409, "model downloads are not available in this runtime")
        return downloads

    @app.get("/api/downloads")
    def get_download() -> JSONResponse:
        """The running download (the model, bytes, %, what it is for) or how the last one failed; null: neither."""
        downloads = getattr(runtime(), "downloads", None)
        return _json({"download": None if downloads is None else downloads.view()})

    @app.post("/api/downloads/cancel")
    def cancel_download() -> JSONResponse:
        """Cancel the download (nothing is installed, nothing that waited for it runs), or dismiss how the last one
        ended. 409 when there is neither."""
        downloads = service()
        view = downloads.cancel()
        if view is None:
            return _json({"detail": "no model is downloading", "download": None}, 409)
        return _json({"download": downloads.view()})

    @app.post("/api/downloads/retry")
    def retry_download() -> JSONResponse:
        """Download again what the last failed download was for, then run what waited for it."""
        downloads = service()
        try:
            view = downloads.retry()
        except LookupError:
            return _json({"detail": "no download failed", "download": downloads.view()}, 409)
        except (DownloadBusy, ValueError) as exc:
            return _json({"detail": str(exc), "download": downloads.view()}, 409)
        return _json({"download": view}, 202)

    @app.post("/api/downloads/length")
    def answer_length(body: AnswerBody) -> JSONResponse:
        """W16b: the length question of a queue restored after a restart (its scene never answered): yes downloads the
        length model, then the queue renders with predicted lengths; no renders it at 10 s (each record says so)."""
        if body.download is None:
            raise HTTPException(422, "'download' is the answer: true or false")
        rt = runtime()
        answer = getattr(rt, "answer_length_question", None)
        if answer is None:
            return _json({"detail": "model downloads are not available in this runtime"}, 409)
        try:
            view = answer(body.download)
        except SubmissionRejected as exc:
            return _json({"detail": str(exc), "download": rt.download_view()}, 409)
        return _json({"download": view, "declined": not body.download}, 202 if view is not None else 200)

    @app.post("/api/downloads/detection")
    def answer_detection(body: AnswerBody) -> JSONResponse:
        """The face-detection question's answer: yes downloads the detector, then the waiting pictures get their faces
        found; no is remembered until the app restarts (the boxes are drawn by hand)."""
        if body.download is None:
            raise HTTPException(422, "'download' is the answer: true or false")
        rt = runtime()
        answer = getattr(rt, "download_detector", None)
        if answer is None:
            return _json({"detail": "model downloads are not available in this runtime"}, 409)
        try:
            view = answer(body.download)
        except SubmissionRejected as exc:
            return _json({"detail": str(exc), "download": rt.download_view()}, 409)
        return _json({"download": view, "declined": not body.download}, 202 if view is not None else 200)
