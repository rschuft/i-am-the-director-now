"""Media for the player: playback leases and the media files themselves."""

from __future__ import annotations

import logging
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response

from i_am_the_director_now.domain.types import RuntimeClosed
from i_am_the_director_now.domain.user_error import words_or_raise
from i_am_the_director_now.media import cache_policy
from i_am_the_director_now.media.ffmpeg import FFmpegError
from i_am_the_director_now.media.leases import LeaseRefused
from i_am_the_director_now.media.stream import STREAM_FILE, fragmented_mp4
from i_am_the_director_now.server.bodies import PlaybackBody
from i_am_the_director_now.server.media_library import ACTION_FILE
from i_am_the_director_now.server.routes_common import RouteContext, _json

_log = logging.getLogger("i_am_the_director_now.server")


def register_playback(app: FastAPI, context: RouteContext) -> None:
    """Playback leases (heartbeat and release)."""
    runtime = context.runtime
    library = context.library

    @app.post("/api/playback")
    def playback(body: PlaybackBody) -> JSONResponse:
        rt, lib = runtime(), library()
        try:
            if body.action == "heartbeat":
                unknown = [m for m in body.media if not lib.known(m)]
                if unknown:
                    return _json({"detail": "unknown media", "unknown": unknown}, 404)
                try:
                    held = rt.playback_heartbeat(body.holder, body.media, body.ttl_s)
                except LeaseRefused as exc:
                    return _json({"detail": words_or_raise(exc)}, 429)
            else:
                held = rt.playback_release(body.holder, body.media or None)
        except RuntimeClosed:  # closed between the check and the call
            raise HTTPException(503, "the scene runtime is not running") from None
        return _json({"holder": body.holder, "leases": [lease.media_id for lease in held]})


def register(app: FastAPI, context: RouteContext) -> None:
    """Published media and uploads, with or without their content tag."""
    runtime = context.runtime
    library = context.library

    # -- media -----------------------------------------------------------------------------

    @app.api_route("/media/{media_id}/{content}/{file_name}", methods=["GET", "HEAD"])
    def media(media_id: str, content: str, file_name: str, request: Request) -> Response:
        """The URL the views hand out; ``content`` is the file's content tag (``action.fmp4``: of
        ``action.mp4``). Immutable, and served only while the file has that hash."""
        return _media(media_id, file_name, request, content)

    @app.api_route("/media/{media_id}/{file_name}", methods=["GET", "HEAD"])
    def media_untagged(media_id: str, file_name: str, request: Request) -> Response:
        """The URL shape before MC1 (no content tag): still served, but revalidated (``no-cache``), never immutable,
        because its ids are unique only within one database and media tree."""
        return _media(media_id, file_name, request, None)

    def _media(media_id: str, file_name: str, request: Request, content: str | None) -> Response:
        stream = file_name == STREAM_FILE
        resolved = library().resolve(media_id, ACTION_FILE if stream else file_name)
        if resolved is None or (content is not None and not cache_policy.names(content, resolved.sha256)):
            raise HTTPException(404, "no such media")
        etag = f'"{resolved.sha256}-fmp4"' if stream else f'"{resolved.sha256}"'
        headers = cache_policy.headers(etag, immutable=content is not None)
        if cache_policy.not_modified(request.headers.get("if-none-match"), etag):
            return Response(status_code=304, headers=headers)
        if stream:
            tools = runtime().media.tools
            if tools is None:
                raise HTTPException(503, "the media tools are not available")
            try:
                body = fragmented_mp4(tools, resolved.path, Path(runtime().media.published_root).parent)
            except (FFmpegError, OSError) as exc:
                _log.warning("segment %s not prepared for the page: %s: %s", media_id, type(exc).__name__, exc)
                raise HTTPException(503, "the segment could not be prepared") from None
            return Response(body, media_type="video/mp4", headers=headers)
        return FileResponse(resolved.path, media_type=resolved.content_type, headers=headers)
