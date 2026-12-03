"""End keyframes (post-S13 W41): the four ways to set one, the video-model preview, and their files.

``GET  /api/keyframes``                  what the keyframe menu can do now (each source, the preview's cost).
``GET  /api/keyframes/place?scope=``     W86: the end-picture place of the current scene's next direction (``scene``) or
                                         of the next new scene's opening (``new``): the picture in use, an edit's result
                                         not used yet, the last edit's request.
``PUT  /api/keyframes/place``            W86 ``{"scope", "keyframe"}``: use the place's result (or keep its picture);
                                         ``null``: Remove (the picture replaced or removed goes).
``POST /api/keyframes/upload``           multipart ``image`` (+ ``opening``): an uploaded picture as the keyframe.
                                         W86: every way below keeps the picture in its place at once (an edit's: as its
                                         result); with ``beat`` it joins that storyboard beat's pictures instead.
W86: a Generate picture for an end picture (``/api/seed/start-image`` with ``for=keyframe``) is kept in its place by
that job when it is made.
``POST /api/keyframes/frame``            ``{"bundle_id" | "preview_id", "frame"}``: a frame of a published segment of
                                         the scene, or of a preview.
``POST /api/keyframes/edit``             multipart ``base`` (keyframe | last | start | frame), ``description``,
                                         ``keyframe`` (for ``keyframe``: the current one, or W42 any storyboard
                                         beat's), W42 ``segment`` + ``segment_frame`` (for ``frame``: a frame of a
                                         published segment), ``opening`` with the scene-to-be's
                                         ``image`` + ``frame`` or ``start_image``, ``download``: an image-model edit
                                         (202, a job to poll; a new seed each time). W16: without the image model it
                                         asks to download it first. #28 ``cast`` (with ``opening``): the seed panel's
                                         actors (a JSON list of actor ids), whose picture LoRAs the edit fuses.
``POST /api/keyframes/preview``          multipart ``text``, ``direct``, ``opening`` (+ the scene-to-be's picture): an
                                         unheld render of the action, never published (202, a job to poll); W42
                                         ``from_keyframe`` (+ ``from_label``): from that keyframe draft instead, as an
                                         image-to-video render (approximate: a storyboard beat whose start is not
                                         rendered yet).
``GET  /api/keyframes/jobs/{id}``        an edit's or a preview's state and result.
``POST /api/keyframes/previews/discard`` ``{"id"}``.
``PUT  /api/keyframes/prepare``          ``{"opening", "cast"?}``: an edit was opened: the image model may load early
                                         (#28 ``cast``, with ``opening``: with the seed panel's actors' picture LoRAs).
``GET  /api/keyframes/{id}/keyframe.png``, ``/api/keyframes/job/{job_id}/keyframe.png``,
``GET  /api/keyframes/previews/{id}/preview.mp4``: the files (``no-cache``; an ETag).

The size is the current scene's, or the next new scene's for ``opening`` (the size preference).
"""

from __future__ import annotations

import re
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from starlette.concurrency import run_in_threadpool

from i_am_the_director_now.domain.coordinator import SubmissionRejected
from i_am_the_director_now.domain.types import NotFound
from i_am_the_director_now.domain.user_error import words_or_raise
from i_am_the_director_now.media.anchors import PictureRejected
from i_am_the_director_now.models import downloads as dl
from i_am_the_director_now.server.bodies import (
    EndPictureBody,
    KeyframeFrameBody,
    KeyframePrepareBody,
    PreviewIdBody,
)
from i_am_the_director_now.server.forms import (
    KEYFRAME_RE,
    REFERENCE_BODY_LIMIT,
    START_JOB_RE,
    _cast_part,
    _flag,
    _frame_part,
    _text_field,
    read_multipart,
)
from i_am_the_director_now.server.routes_common import NO_STORE, RouteContext, _json, declined_ops, gated

_JOB_RE = re.compile(r"^w_[0-9a-f]{12}$")
_PREVIEW_RE = re.compile(r"^p_[0-9a-f]{12}$")
_BUNDLE_RE = re.compile(r"^e\d{4,}-r\d{6,}-[A-Za-z0-9_-]{1,40}$")
_BEAT_RE = re.compile(r"^b_[0-9a-f]{10}$")
_FILE_HEADERS = {"Cache-Control": "no-cache", "X-Content-Type-Options": "nosniff"}


def register(app: FastAPI, context: RouteContext) -> None:
    preferences_lock = context.preferences_lock
    preferences = context.preferences
    runtime = context.runtime
    _incoming = context.incoming

    def next_size() -> tuple[int, int]:
        with preferences_lock:
            return preferences["width"], preferences["height"]  # the size the next new scene renders at

    def opening_size(opening: bool) -> tuple[int, int] | None:
        return next_size() if opening else None

    def refused(call: Any) -> tuple[int, dict[str, Any]]:
        try:
            return 200, call()
        except SubmissionRejected as exc:
            return 409, {"detail": words_or_raise(exc)}
        except PictureRejected as exc:
            return 422, {"detail": f"unusable picture: {words_or_raise(exc)}"}
        except NotFound as exc:
            return 404, {"detail": words_or_raise(exc)}

    def beat_field(parts: dict[str, Any]) -> str | None:
        """W86: ``beat``, the storyboard beat whose card asked for the picture (it joins that beat's pictures)."""
        beat = (_text_field(parts["beat"], "beat") if "beat" in parts else "").strip() or None
        if beat is not None and not _BEAT_RE.match(beat):
            raise HTTPException(422, "'beat' must be a storyboard beat's id")
        return beat

    @app.get("/api/keyframes")
    def keyframes_state() -> JSONResponse:
        return _json(runtime().keyframes_view())

    # -- W86: the end-picture place (the next direction's, or the next new scene's opening's) ------------------------

    @app.get("/api/keyframes/place")
    def place(scope: str = "scene") -> JSONResponse:
        if scope not in ("new", "scene"):
            raise HTTPException(422, "scope is new or scene")
        rt = runtime()
        status, out = refused(lambda: rt.end_picture_view(scope, size=opening_size(scope == "new")))
        return _json(out, status)

    @app.put("/api/keyframes/place")
    def use_place(body: EndPictureBody) -> JSONResponse:
        rt = runtime()
        status, out = refused(lambda: rt.use_end_picture(body.scope, body.keyframe,
                                                         size=opening_size(body.scope == "new")))  # fmt: skip
        return _json(out, status)

    # -- (c) upload -----------------------------------------------------------------------------------

    @app.post("/api/keyframes/upload")
    async def upload(request: Request) -> JSONResponse:
        rt = runtime()
        parts = dict(await read_multipart(request, files={"image": 1}, fields=("opening", "beat"),
                                          route="POST /api/keyframes/upload", limit=REFERENCE_BODY_LIMIT))  # fmt: skip
        image = parts.get("image")
        if not image:
            raise HTTPException(422, "an 'image' file is required")
        opening = bool(_flag(parts, "opening"))
        beat = beat_field(parts)

        def make() -> tuple[int, dict[str, Any]]:
            incoming = _incoming(rt)
            try:
                incoming.write_bytes(image)
                return refused(lambda: rt.keyframe_from_upload(incoming, opening=opening, size=opening_size(opening),
                                                               beat=beat))  # fmt: skip
            finally:
                incoming.unlink(missing_ok=True)

        status, body = await run_in_threadpool(make)
        return _json(body, status)

    # -- (d) a frame -----------------------------------------------------------------------------------

    @app.post("/api/keyframes/frame")
    def frame(body: KeyframeFrameBody) -> JSONResponse:
        rt = runtime()
        if (body.bundle_id is None) == (body.preview_id is None):
            raise HTTPException(422, "name a segment ('bundle_id') or a preview ('preview_id')")
        if body.bundle_id is not None:
            status, out = refused(lambda: rt.keyframe_from_frame(body.bundle_id, body.frame, beat=body.beat))
        else:
            status, out = refused(lambda: rt.keyframe_from_preview(body.preview_id, body.frame, beat=body.beat))
        return _json(out, status)

    # -- (a) edit and the preview ------------------------------------------------------------------------

    async def scene_to_be(request: Request, route: str, fields: tuple[str, ...], *,
                          with_cast: bool = False) -> dict[str, Any]:  # fmt: skip
        """The form's own ``fields`` and the scene-to-be's picture; ``with_cast`` (#28, an edit): its ``cast`` part, the
        seed panel's actors (a JSON list of actor ids, with ``opening`` only; absent: None)."""
        parts = dict(await read_multipart(request, files={"image": 1},
                                          fields=(*fields, "opening", "frame", "start_image", "start_picture",
                                                  "download", *(("cast",) if with_cast else ())),
                                          route=route, limit=REFERENCE_BODY_LIMIT))  # fmt: skip
        out: dict[str, Any] = {"opening": bool(_flag(parts, "opening")), "download": _flag(parts, "download"),
                               "image": parts.get("image") or None, "frame": _frame_part(parts.get("frame")),
                               "start_image": None, "start_picture": None}  # fmt: skip
        if "start_image" in parts:
            job_id = _text_field(parts["start_image"], "start image").strip()
            if not START_JOB_RE.match(job_id):
                raise HTTPException(422, "'start_image' must be a starting image's job id")
            out["start_image"] = job_id
        if "start_picture" in parts:  # W86 (C4): the kept starting picture (a draft id)
            draft = _text_field(parts["start_picture"], "start picture").strip()
            if not KEYFRAME_RE.match(draft):
                raise HTTPException(422, "'start_picture' must be a kept starting picture's id")
            out["start_picture"] = draft
        if not out["opening"] and (out["image"] or out["start_image"] or out["start_picture"] or out["frame"]):
            raise HTTPException(422, "a starting picture goes with 'opening' only")
        out["cast"] = _cast_part(parts["cast"]) if "cast" in parts else None
        if out["cast"] is not None and not out["opening"]:
            raise HTTPException(422, "'cast' goes with 'opening' only (the next new scene's actors)")
        for name in fields:
            out[name] = _text_field(parts[name], name) if name in parts else None
        return out

    def with_picture(rt: Any, form: dict[str, Any], call: Any) -> tuple[int, dict[str, Any]]:
        incoming = None
        try:
            if form["image"]:
                incoming = _incoming(rt)
                incoming.write_bytes(form["image"])
            return refused(lambda: call(incoming))
        finally:
            if incoming is not None:
                incoming.unlink(missing_ok=True)

    @app.post("/api/keyframes/edit")
    async def edit(request: Request) -> JSONResponse:
        rt = runtime()
        form = await scene_to_be(request, "POST /api/keyframes/edit",
                                 ("base", "description", "keyframe", "segment", "segment_frame", "beat"),
                                 with_cast=True)  # fmt: skip
        beat = (form["beat"] or "").strip() or None
        if beat is not None and not _BEAT_RE.match(beat):
            raise HTTPException(422, "'beat' must be a storyboard beat's id")
        base = (form["base"] or "").strip()
        keyframe = (form["keyframe"] or "").strip() or None
        if keyframe is not None and not KEYFRAME_RE.match(keyframe):
            raise HTTPException(422, "'keyframe' must be a keyframe's id")
        segment = (form["segment"] or "").strip() or None
        if segment is not None and not _BUNDLE_RE.match(segment):
            raise HTTPException(422, "'segment' must be a published segment's id")
        segment_frame = None
        if form["segment_frame"] is not None:
            try:
                segment_frame = int(form["segment_frame"].strip())
            except ValueError:
                raise HTTPException(422, "'segment_frame' is a whole number") from None
        located = {} if segment is None else {"segment": segment, "segment_frame": segment_frame}

        def make(incoming: Any) -> dict[str, Any]:
            return rt.start_keyframe_edit(base, form["description"] or "", keyframe=keyframe, opening=form["opening"],
                                          size=opening_size(form["opening"]), image=incoming,
                                          start_image=form["start_image"], frame=form["frame"], beat=beat,
                                          start_picture=form["start_picture"], cast=form["cast"],
                                          **located)  # fmt: skip

        def run() -> tuple[int, dict[str, Any]]:
            # W16: the edit asks for the image model first when it is not installed (No: no edit is made).
            gates = [rt.hold_gate(True)]
            if form["download"] is False:
                if gates and dl.HOLD in declined_ops(rt.needed_offer(gates)):
                    return 409, {"detail": dl.OPERATIONS[dl.HOLD].no}
                gates = []
            if gates and rt.needed_offer(gates) is not None:
                return gated(lambda: rt.models_gate(gates, form["download"], lambda: None), lambda _: (200, {}))
            status, out = with_picture(rt, form, make)
            return (202, out) if status == 200 else (status, out)

        status, body = await run_in_threadpool(run)
        return _json(body, status)

    @app.post("/api/keyframes/preview")
    async def preview(request: Request) -> JSONResponse:
        rt = runtime()
        form = await scene_to_be(request, "POST /api/keyframes/preview", ("text", "direct", "from_keyframe",
                                                                           "from_label"))  # fmt: skip
        direct = (form["direct"] or "").strip().lower() in ("true", "1")
        from_keyframe = (form["from_keyframe"] or "").strip() or None
        if from_keyframe is not None and not KEYFRAME_RE.match(from_keyframe):
            raise HTTPException(422, "'from_keyframe' must be a keyframe's id")
        if from_keyframe is not None and (form["image"] or form["start_image"] or form["start_picture"]):
            raise HTTPException(422, "a preview starts from a keyframe or from the starting picture, not both")
        label = (form["from_label"] or "").strip()[:80] or None
        start = {} if from_keyframe is None else {"from_keyframe": from_keyframe, "from_label": label}

        def make(incoming: Any) -> dict[str, Any]:
            return rt.start_keyframe_preview(form["text"] or "", direct=direct, opening=form["opening"],
                                             size=opening_size(form["opening"]), image=incoming,
                                             start_image=form["start_image"], frame=form["frame"],
                                             start_picture=form["start_picture"], **start)  # fmt: skip

        def run() -> tuple[int, dict[str, Any]]:
            status, out = with_picture(rt, form, make)
            return (202, out) if status == 200 else (status, out)

        status, body = await run_in_threadpool(run)
        return _json(body, status)

    @app.get("/api/keyframes/jobs/{job_id}")
    def job(job_id: str) -> JSONResponse:
        if not _JOB_RE.match(job_id):
            raise HTTPException(404, "no such keyframe job")
        status, out = refused(lambda: runtime().keyframe_job(job_id))
        return _json(out, status)

    @app.put("/api/keyframes/prepare")
    def prepare(body: KeyframePrepareBody) -> JSONResponse:
        rt = runtime()
        if body.cast is not None and not body.opening:
            raise HTTPException(422, "'cast' goes with 'opening' only (the next new scene's actors)")
        status, out = refused(lambda: {"gpu": rt.prepare_keyframe_edit(opening_size(body.opening), body.cast)})
        return _json(out, status)

    # -- letting go of a preview ------------------------------------------------------------------------

    @app.post("/api/keyframes/previews/discard")
    def discard_preview(body: PreviewIdBody) -> JSONResponse:
        rt = runtime()
        status, out = refused(lambda: {"removed": rt.discard_preview(body.id)})
        return _json(out, status)

    # -- the files ------------------------------------------------------------------------------------------

    @app.get("/api/keyframes/{draft_id}/keyframe.png")
    def draft_file(draft_id: str) -> Response:
        if not KEYFRAME_RE.match(draft_id):
            raise HTTPException(404, "no such keyframe")
        path = runtime().keyframe_file(draft_id)
        if path is None:
            raise HTTPException(404, "no such keyframe")
        return FileResponse(path, media_type="image/png", headers=dict(_FILE_HEADERS))

    @app.get("/api/keyframes/job/{job_id}/keyframe.png")
    def job_file(job_id: str) -> Response:
        if not _BUNDLE_RE.match(job_id):
            raise HTTPException(404, "no such keyframe")
        path = runtime().keyframe_job_file(job_id)
        if path is None:
            raise HTTPException(404, "no such keyframe")
        return FileResponse(path, media_type="image/png", headers=dict(_FILE_HEADERS))

    @app.get("/api/keyframes/previews/{preview_id}/preview.mp4")
    def preview_file(preview_id: str) -> Response:
        if not _PREVIEW_RE.match(preview_id):
            raise HTTPException(404, "no such preview")
        path = runtime().preview_file(preview_id)
        if path is None:
            raise HTTPException(404, "no such preview")
        return FileResponse(path, media_type="video/mp4", headers={**NO_STORE, "X-Content-Type-Options": "nosniff"})
