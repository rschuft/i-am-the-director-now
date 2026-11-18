"""Loopback FastAPI application (S00 placeholder: health route only)."""

from __future__ import annotations

import uvicorn
from fastapi import FastAPI
from fastapi.responses import HTMLResponse

from i_am_the_director_now import __version__
from i_am_the_director_now.settings import Settings

_PLACEHOLDER_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>I Am the Director Now</title></head>
<body><h1>I Am the Director Now</h1><p>Placeholder loopback application.</p></body></html>
"""


def create_app(settings: Settings) -> FastAPI:
    app = FastAPI(title="I Am the Director Now", version=__version__, docs_url=None, redoc_url=None)
    app.state.settings = settings

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return _PLACEHOLDER_PAGE

    return app


def uvicorn_config(settings: Settings) -> uvicorn.Config:
    """Server configuration; the bind host is always the IPv4 loopback address."""
    return uvicorn.Config(
        create_app(settings),
        host=settings.host,
        port=settings.port,
        log_level="info",
        proxy_headers=False,
        server_header=False,
    )
