"""Storyboards (post-S13 W42): the beats of the next new scene and of the current scene, and rendering them.

``GET  /api/storyboard?scope=new|scene``            the storyboard (beats with their states, the starting picture).
``POST /api/storyboard/beats``                      ``{"scope", "text", "keyframe", "after"}``: a new draft beat.
``PATCH /api/storyboard/beats/{id}``                ``{"scope", "text"?, "keyframe"?, "keep_picture"?}``: change its
                                                    words or end picture (``null``: none; W44: one of its history);
                                                    a queued beat is made anew in its place in line.
``POST /api/storyboard/beats/{id}/picture``         W44 ``{"scope", "end"?, "again"?, "direct", "download"?}``: its end
                                                    picture (202: made in the background; the view follows it);
                                                    #28 ``"cast"?`` (scope ``new``): the seed panel's actors.
``POST /api/storyboard/beats/{id}/duplicate``, ``.../delete``, ``.../restore`` (W44: Undo of the last Delete),
``.../move`` (``{"delta": -1 | 1}``), ``.../suggest`` (the director's movement suggestion; a suggestion only).
``PUT  /api/storyboard/start``                      multipart ``image`` + ``frame``, or ``start_image``: the new
                                                    scene's starting picture, at the next scene's size.
``POST /api/storyboard/start/remove``               W86 ``{}``: Remove the new scene's starting picture (also the
                                                    kept Fit / Generate picture of the starting-image panel).
``POST /api/storyboard/clear``                      ``{"scope"}``.
``POST /api/storyboard/render``                     ``{"start"?, "direct", "download"?}``: Render all / Render from here
                                                    of the current scene's storyboard (W16 asks for its models first).
The new scene's Render all is the starting-image submission (``POST /api/seed`` with ``storyboard=new``).
``GET/PUT /api/settings/tips``                      ``{"shown"}``: Settings > General "Show tips".
"""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from i_am_the_director_now.domain.coordinator import SubmissionRejected
from i_am_the_director_now.domain.types import NotFound
from i_am_the_director_now.domain.user_error import words_or_raise
from i_am_the_director_now.media.anchors import PictureRejected
from i_am_the_director_now.models import downloads as dl
from i_am_the_director_now.server.bodies import (
    BeatAddBody,
    BeatMoveBody,
    BeatPatchBody,
    BeatPictureBody,
    BeatScopeBody,
    EmptyBody,
    StoryboardRenderBody,
    TipsBody,
)
from i_am_the_director_now.server.forms import (
    REFERENCE_BODY_LIMIT,
    START_JOB_RE,
    _frame_part,
    _text_field,
    read_multipart,
)
from i_am_the_director_now.server.routes_common import RouteContext, _json, declined_ops, direction_gates, gated
from i_am_the_director_now.server.views import queue_view

_BEAT_RE = r"^b_[0-9a-f]{10}$"


def register(app: FastAPI, context: RouteContext) -> None:
    preferences_lock = context.preferences_lock
    preferences = context.preferences
    runtime = context.runtime
    _incoming = context.incoming

    def next_size() -> tuple[int, int]:
        with preferences_lock:
            return preferences["width"], preferences["height"]  # the size the next new scene renders at

    def size_for(scope: str) -> tuple[int, int] | None:
        return next_size() if scope == "new" else None

    def answer(call: Any, status: int = 200) -> JSONResponse:
        try:
            return _json(call(), status)
        except SubmissionRejected as exc:
            return _json({"detail": words_or_raise(exc)}, 409)
        except PictureRejected as exc:
            return _json({"detail": f"unusable picture: {words_or_raise(exc)}"}, 422)
        except NotFound as exc:
            return _json({"detail": words_or_raise(exc)}, 404)

    def beat_id(value: str) -> str:
        import re

        if not re.match(_BEAT_RE, value):
            raise HTTPException(404, "no such beat")
        return value

    @app.get("/api/storyboard")
    def storyboard(scope: str = "scene") -> JSONResponse:
        if scope not in ("new", "scene"):
            raise HTTPException(422, "scope is new or scene")
        rt = runtime()
        return answer(lambda: rt.storyboard_view(scope, size=size_for(scope)))

    @app.post("/api/storyboard/beats")
    def add_beat(body: BeatAddBody) -> JSONResponse:
        rt = runtime()
        return answer(lambda: rt.add_beat(body.scope, text=body.text, keyframe=body.keyframe, after=body.after,
                                          size=size_for(body.scope)))  # fmt: skip

    @app.patch("/api/storyboard/beats/{beat}")
    def patch_beat(beat: str, body: BeatPatchBody) -> JSONResponse:
        rt = runtime()
        changes = {k: getattr(body, k) for k in ("text", "keyframe", "keep_picture") if k in body.model_fields_set}
        if not changes:
            raise HTTPException(422, "name text, keyframe or keep_picture")
        return answer(lambda: rt.update_beat(body.scope, beat_id(beat), size=size_for(body.scope), **changes))

    @app.post("/api/storyboard/beats/{beat}/duplicate")
    def duplicate_beat(beat: str, body: BeatScopeBody) -> JSONResponse:
        rt = runtime()
        return answer(lambda: rt.duplicate_beat(body.scope, beat_id(beat), size=size_for(body.scope)))

    @app.post("/api/storyboard/beats/{beat}/delete")
    def delete_beat(beat: str, body: BeatScopeBody) -> JSONResponse:
        rt = runtime()
        return answer(lambda: rt.delete_beat(body.scope, beat_id(beat), size=size_for(body.scope)))

    @app.post("/api/storyboard/beats/{beat}/restore")
    def restore_beat(beat: str, body: BeatScopeBody) -> JSONResponse:
        rt = runtime()
        return answer(lambda: rt.restore_beat(body.scope, beat_id(beat), size=size_for(body.scope)))

    @app.post("/api/storyboard/beats/{beat}/picture")
    def make_picture(beat: str, body: BeatPictureBody) -> JSONResponse:
        """W44: the beat's end picture (the image model through the keyframe edit path; the director describes the end
        first unless ``end`` is given or ``direct``). The image model and the director's model are asked for first."""
        rt = runtime()
        name = beat_id(beat)
        if body.cast is not None and body.scope != "new":
            raise HTTPException(422, "'cast' goes with the next new scene's storyboard only (scope 'new')")
        direct = body.direct
        gates = [rt.hold_gate(True)]
        if body.end is None and not body.again and not direct:
            gates.append(rt.director_gate(True))
        if body.download is False:
            declined = declined_ops(rt.needed_offer(gates)) if gates else set()
            if dl.HOLD in declined:
                return _json({"detail": dl.OPERATIONS[dl.HOLD].no}, 409)
            direct = direct or dl.DIRECTOR in declined  # no director: the words describe the end picture
            gates = []

        def make() -> dict[str, Any]:
            return rt.make_beat_picture(body.scope, name, end=body.end, direct=direct, again=body.again,
                                        size=size_for(body.scope), cast=body.cast)  # fmt: skip

        if gates and rt.needed_offer(gates) is not None:
            status, result = gated(lambda: rt.models_gate(gates, body.download, make), lambda view: (202, view))
            return _json(result, status)
        return answer(make, 202)

    @app.post("/api/storyboard/beats/{beat}/move")
    def move_beat(beat: str, body: BeatMoveBody) -> JSONResponse:
        rt = runtime()
        return answer(lambda: rt.move_beat(body.scope, beat_id(beat), body.delta, size=size_for(body.scope)))

    @app.post("/api/storyboard/beats/{beat}/suggest")
    async def suggest(beat: str, body: BeatScopeBody) -> JSONResponse:
        rt = runtime()
        name = beat_id(beat)
        # The director answers in seconds (after any scene request waiting for its slot): off the event loop.
        return await run_in_threadpool(lambda: answer(lambda: rt.suggest_movement(body.scope, name,
                                                                                  size=size_for(body.scope))))

    @app.post("/api/storyboard/clear")
    def clear(body: BeatScopeBody) -> JSONResponse:
        rt = runtime()
        return answer(lambda: rt.clear_storyboard(body.scope, size=size_for(body.scope)))

    @app.put("/api/storyboard/start")
    async def put_start(request: Request) -> JSONResponse:
        rt = runtime()
        parts = dict(await read_multipart(request, files={"image": 1}, fields=("frame", "start_image"),
                                          route="PUT /api/storyboard/start", limit=REFERENCE_BODY_LIMIT))  # fmt: skip
        image = parts.get("image") or None
        start_image = None
        if "start_image" in parts:
            start_image = _text_field(parts["start_image"], "start image").strip()
            if not START_JOB_RE.match(start_image):
                raise HTTPException(422, "'start_image' must be a starting image's job id")
        if (image is None) == (start_image is None):
            raise HTTPException(422, "send an 'image' or a 'start_image'")
        frame = _frame_part(parts.get("frame"))

        def make() -> JSONResponse:
            incoming = None
            try:
                if image is not None:
                    incoming = _incoming(rt)
                    incoming.write_bytes(image)
                return answer(lambda: rt.set_storyboard_start(size=next_size(), image=incoming,
                                                              start_image=start_image, frame=frame))  # fmt: skip
            finally:
                if incoming is not None:
                    incoming.unlink(missing_ok=True)

        return await run_in_threadpool(make)

    @app.post("/api/storyboard/start/remove")
    def remove_start(body: EmptyBody) -> JSONResponse:
        """W86: Remove the next new scene's starting picture (the kept Fit / Generate picture, the storyboard's)."""
        rt = runtime()
        return answer(lambda: rt.remove_storyboard_start(size=next_size()))

    @app.post("/api/storyboard/render")
    def render(body: StoryboardRenderBody) -> JSONResponse:
        """Render all / Render from here: the beats go into the direction queue as directions, in order (W16: their
        models are asked for first; a yes sends them after the download)."""
        rt = runtime()
        try:
            gates = direction_gates(rt, body.download, body.direct)
        except SubmissionRejected as exc:
            return _json({"detail": words_or_raise(exc)}, 409)

        def send() -> dict[str, Any]:
            return rt.render_storyboard(start=None if body.start is None else beat_id(body.start), direct=body.direct,
                                        without_undone=body.without_undone)  # fmt: skip

        try:
            status, result = gated(lambda: rt.models_gate(gates, body.download, send) if gates else send(),
                                   lambda view: (202, view))  # fmt: skip
        except NotFound as exc:
            return _json({"detail": words_or_raise(exc)}, 404)
        if status == 202 and "beats" in result:
            result = {**result, "queue": queue_view(rt.snapshot())}
        return _json(result, status)

    # -- Show tips (Settings > General) -------------------------------------------------------------

    @app.get("/api/settings/tips")
    def get_tips() -> JSONResponse:
        return _json(runtime().tips_view())

    @app.put("/api/settings/tips")
    def put_tips(body: TipsBody) -> JSONResponse:
        return _json(runtime().set_tips(body.shown))
