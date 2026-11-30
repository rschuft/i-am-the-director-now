"""The page, its icon and health, and the rules and limits the page reads."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response

from i_am_the_director_now import __version__
from i_am_the_director_now.server.routes_common import RouteContext, _json
from i_am_the_director_now.server.security import token_cookie_header


_PLACEHOLDER_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>I Am the Director Now</title></head>
<body><h1>I Am the Director Now</h1><p>Placeholder loopback application: the player
(web/dist) is not built yet. The API is available under /api/.</p></body></html>
"""
FAVICON_FILE = Path(__file__).with_name("favicon.svg")  # W4: served as /favicon.ico and /favicon.svg


def register(app: FastAPI, context: RouteContext) -> None:
    """The page (with this launch's token cookie), its icon and the health check."""
    settings = context.settings
    token = context.token
    index_file = context.index_file

    # -- page ----------------------------------------------------------------------------

    @app.get("/", response_class=HTMLResponse)
    def index() -> Response:
        headers = {
            "Set-Cookie": token_cookie_header(settings.port, token),
            "Cache-Control": "no-store",
            "Content-Security-Policy": "frame-ancestors 'none'",
            "X-Content-Type-Options": "nosniff",
        }
        if index_file.is_file():
            return FileResponse(index_file, media_type="text/html", headers=headers)
        return HTMLResponse(_PLACEHOLDER_PAGE, headers=headers)

    # W4: the page's icon (every page load asked for /favicon.ico and got a 404); one small SVG, both names.
    @app.get("/favicon.ico", include_in_schema=False)
    @app.get("/favicon.svg", include_in_schema=False)
    def favicon() -> Response:
        return FileResponse(FAVICON_FILE, media_type="image/svg+xml",
                            headers={"Cache-Control": "max-age=86400", "X-Content-Type-Options": "nosniff"})  # fmt: skip

    @app.get("/api/health")
    def health() -> JSONResponse:
        return _json({"status": "ok", "version": __version__})


def register_rules(app: FastAPI, context: RouteContext) -> None:
    """The upload limits and the page rules the page reads."""

    @app.get("/api/uploads/limits")
    def get_upload_limits() -> JSONResponse:
        """The size each kind of upload is reduced to in the page before it is sent, and the server's
        per-image limits (``server/upload_limits.py``)."""
        from i_am_the_director_now.server import upload_limits

        return _json(upload_limits.limits())

    @app.get("/api/page-rules")
    def get_page_rules() -> JSONResponse:
        """The rules the page checks before it sends (reference limits, the trigger pattern, the crop buckets) and the
        director switch's default (W59), from the code that enforces them (``server/page_rules.py``)."""
        from i_am_the_director_now.server import page_rules

        return _json(page_rules.rules(context.runtime().host_memory()))
