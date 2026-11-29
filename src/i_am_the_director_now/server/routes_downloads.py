"""The app's model download (W16): its state, Cancel, Retry, and the face-detection question's answer.

Every operation that needs a model asks through its own route (409 ``models_needed``, then the same request with
``download``); these routes serve the one download all of them share (``models/downloads.py``).
"""

from __future__ import annotations

from typing import Any

import json

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from i_am_the_director_now.domain.coordinator import SubmissionRejected
from i_am_the_director_now.models.downloads import DownloadBusy, ModelsNeeded
from i_am_the_director_now.server.bodies import AnswerBody, OptionalModelBody
from i_am_the_director_now.server.routes_common import RouteContext, _json, gated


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
        except ModelsNeeded as exc:  # W16c: sign in or accept a license first (nothing staged)
            return _json({"detail": str(exc), "models_needed": exc.offer, "download": downloads.view()}, 409)
        except LookupError:
            return _json({"detail": "no download failed", "download": downloads.view()}, 409)
        except (DownloadBusy, ValueError) as exc:
            return _json({"detail": str(exc), "download": downloads.view()}, 409)
        return _json({"download": view}, 202)

    # -- the Hugging Face sign-in (W16c) ----------------------------------------------------------

    def account() -> Any:
        hub = getattr(runtime(), "hub_account", None)
        if hub is None:
            raise HTTPException(409, "the Hugging Face sign-in is not available in this runtime")
        return hub

    @app.get("/api/settings/hub")
    def hub_status() -> JSONResponse:
        """Signed in to Hugging Face (and the account name) or not; never the token."""
        hub = getattr(runtime(), "hub_account", None)
        if hub is None:
            return _json({"available": False, "signed_in": False, "name": None})
        return _json({"available": True, **hub.status()})

    @app.post("/api/settings/hub/sign-in")
    async def hub_sign_in(request: Request) -> JSONResponse:
        """JSON ``{"token": "..."}``: validated with Hugging Face, then stored by the Hub library's own login. The body
        is read here (never validated by the framework, whose errors echo input) and the token is never logged,
        returned or put in an error."""
        from starlette.concurrency import run_in_threadpool

        from i_am_the_director_now.models.hub_account import SignInRejected

        hub = account()
        try:
            body = json.loads(await request.body() or b"{}")
        except ValueError:
            return _json({"detail": "The sign-in needs a JSON body with the token.", "signed_in": False}, 422)
        token = body.get("token") if isinstance(body, dict) else None
        try:
            view = await run_in_threadpool(hub.sign_in, token)
        except SignInRejected as exc:
            return _json({"detail": str(exc), "signed_in": False}, 422)
        finally:
            token = body = None  # noqa: F841 - dropped at once
        return _json({"available": True, **view})

    @app.post("/api/settings/hub/sign-out")
    def hub_sign_out() -> JSONResponse:
        return _json({"available": True, **account().sign_out()})

    @app.post("/api/settings/models/download")
    def download_optional_model(body: OptionalModelBody) -> JSONResponse:
        """S14: Download for an optional video model file (the official NVFP4 transformer): asked first (409
        ``models_needed``: its size, the drive's free space, the sign-in it needs), then downloaded by the one download
        service (202) and the models selected again, so its part's picker offers it (never chosen on its own). No: nothing
        happens. Already downloaded: 200 with the panel."""
        rt = runtime()
        answer = getattr(rt, "download_optional_model", None)
        if answer is None:
            return _json({"detail": "model downloads are not available in this runtime"}, 409)
        if body.download is False:
            return _json({"declined": True, "download": rt.download_view()})
        try:
            status, result = gated(lambda: answer(body.model, body.download),
                                   lambda _view: (200, {"models": rt.models_in_use()}),
                                   extra=lambda: {"download": rt.download_view()})  # fmt: skip
        except LookupError as exc:
            return _json({"detail": str(exc)}, 404)
        return _json(result, status)

    @app.post("/api/downloads/length")
    def answer_length(body: AnswerBody) -> JSONResponse:
        """W16b: the length question of a queue restored after a restart (its scene never answered): yes downloads the
        length model, then the queue renders with predicted lengths; no renders it at the longest (each record says
        so)."""
        if body.download is None:
            raise HTTPException(422, "'download' is the answer: true or false")
        rt = runtime()
        answer = getattr(rt, "answer_length_question", None)
        if answer is None:
            return _json({"detail": "model downloads are not available in this runtime"}, 409)
        try:
            view = answer(body.download)
        except ModelsNeeded as exc:  # W16c: sign in or accept a license first (nothing staged)
            return _json({"detail": str(exc), "models_needed": exc.offer, "download": rt.download_view()}, 409)
        except SubmissionRejected as exc:
            return _json({"detail": str(exc), "download": rt.download_view()}, 409)
        return _json({"download": view, "declined": not body.download}, 202 if view is not None else 200)

    @app.post("/api/downloads/director")
    def answer_director(body: AnswerBody) -> JSONResponse:
        """W17: the director question a Cast photo's caption asked: yes downloads the director's model, starts the
        director and drafts the waiting captions; no is remembered until the app restarts (no caption is drafted)."""
        if body.download is None:
            raise HTTPException(422, "'download' is the answer: true or false")
        rt = runtime()
        answer = getattr(rt, "download_director", None)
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
