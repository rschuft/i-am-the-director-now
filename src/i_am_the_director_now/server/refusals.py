"""The answers the framework would give itself: to a request it cannot take, and to a defect."""

from __future__ import annotations

import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from i_am_the_director_now import page_errors
from i_am_the_director_now.server.routes_common import _json

_log = logging.getLogger("i_am_the_director_now.server")

# The page says the same when an answer has no words of its own (``web/src/apiCore.ts``).
NOT_ACCEPTED = "The app did not accept that. Reload the page, then try again."
NOT_DONE = f"The app could not do that. {page_errors.TRY_AGAIN}"
# Where a request's scope keeps the defect :func:`register`'s 500 logged whole (``api.LoggedOnce`` ends it there).
LOGGED = "i_am_the_director_now.logged"


def _name(request: Request) -> str:
    """The request's method and its route's path as it is written in the code (never the address itself)."""
    return f"{request.method} {getattr(request.scope.get('route'), 'path', 'an unknown address')}"


def register(app: FastAPI) -> None:
    """Each answer is in plain words. The log says what was wrong, without what the request sent."""

    @app.exception_handler(RequestValidationError)
    async def not_accepted(request: Request, error: RequestValidationError) -> JSONResponse:
        wrong = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['type']}" for e in error.errors())
        _log.warning("%s was not accepted: %s", _name(request), wrong)
        return _json({"detail": NOT_ACCEPTED}, 422)

    @app.exception_handler(Exception)
    async def not_done(request: Request, error: Exception) -> JSONResponse:
        _log.error("%s failed: %s: %s", _name(request), type(error).__name__, error, exc_info=error)
        request.scope[LOGGED] = error  # Starlette raises it again for the server after this answer
        return _json({"detail": page_errors.page_text(error, NOT_DONE)}, 500)
