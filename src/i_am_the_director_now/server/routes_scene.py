"""The scene: directions, redos, takes, starting again, the state and its event stream."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

import i_am_the_director_now.domain.takes as takes
from i_am_the_director_now.domain.coordinator import SubmissionRejected
from i_am_the_director_now.domain.types import SceneSnapshot, StateEvent
from i_am_the_director_now.inference import recipe
from i_am_the_director_now.server.bodies import RedoBody, SceneBody, TakeBody
from i_am_the_director_now.server.events import StaleResumePoint, event_stream, parse_resume_point
from i_am_the_director_now.server.idempotency import _fingerprint, _idempotency_key
from i_am_the_director_now.server.media_library import MediaLibrary
from i_am_the_director_now.server.routes_common import PROFILES, RouteContext, _json
from i_am_the_director_now.server.views import (
    _media_status,
    _revision_view,
    _segments,
    active_takes,
    gpu_view,
    identity_hold_view,
    identity_loras,
    queue_view,
    references_view,
    scene_hold_view,
    scene_model_view,
    split_view,
    tone_hold_view,
)


RECENT_REVISIONS = 16


def register(app: FastAPI, context: RouteContext) -> None:
    """Directions, redos and takes, and the scene's state."""
    stream = context.stream
    heartbeat_s = context.heartbeat_s
    idempotency = context.idempotency
    preferences_lock = context.preferences_lock
    preferences = context.preferences
    holder = context.holder
    runtime = context.runtime
    library = context.library

    def submit_scene(text: str, direct: bool, hold: bool | None = None) -> tuple[int, dict[str, Any]]:
        rt = runtime()
        try:
            extra = {} if hold is None else {"hold": hold}
            revision = rt.submit_instruction(text, direct=direct, **extra)
        except SubmissionRejected as exc:
            return 409, {"detail": str(exc)}
        snap = rt.snapshot()
        record = snap.record(revision)
        view = queue_view(snap)
        place = next((w["place"] for w in view["waiting"] if w["revision"] == revision), None)
        return 202, {
            "revision": revision,
            "epoch": None if record is None else record.epoch,
            "status": None if record is None else str(record.status),
            "instruction": text,
            "direct": direct,
            "hold": hold,
            # Its place in the queue (1: next; None: it already left the queue) and what waits before it.
            "queue_place": place,
            "queue": view,
        }

    @app.post("/api/scene/start-again")
    def start_again() -> JSONResponse:
        """W6: a scene whose opening failed starts again as a new scene (the same starting image, seed prompt and
        settings); the failed scene stays failed. 409 with the plain reason."""
        rt = runtime()
        try:
            revision = rt.start_again()
        except SubmissionRejected as exc:
            return _json({"detail": str(exc)}, 409)
        snap = rt.snapshot()
        record = snap.record(revision)
        epoch = record.epoch if record is not None else snap.epoch
        return _json({
            "revision": revision,
            "epoch": epoch,
            "mode": None if record is None else str(record.kind),
            "status": None if record is None else str(record.status),
            "direct": None if record is None else record.direction_mode == "direct",
            "instruction": None if record is None else record.instruction,
            "preview": holder["library"].upload_view(snap.preview) if snap.epoch == epoch else None,
        }, 202)  # fmt: skip

    @app.post("/api/scene")
    def scene(body: SceneBody, request: Request) -> JSONResponse:
        key = _idempotency_key(request)
        if not body.instruction.strip():
            raise HTTPException(422, "the instruction is empty")
        fingerprint = _fingerprint(body.instruction.encode("utf-8"), b"direct" if body.direct else b"director",
                                   *([] if body.hold is None else [b"hold=%d" % body.hold]))  # fmt: skip
        status, payload, replayed = idempotency.run("scene", key, fingerprint,
                                                    lambda: submit_scene(body.instruction, body.direct, body.hold))  # fmt: skip
        return _json(payload, status, {"Idempotent-Replayed": "true"} if replayed else None)

    # -- redo a segment ------------------------------------------------------

    def submit_redo(body: RedoBody) -> tuple[int, dict[str, Any]]:
        rt = runtime()
        try:
            revision = rt.submit_redo(body.slot, body.instruction, direct=body.direct, hold=body.hold)
        except KeyError:
            return 404, {"detail": "that segment is not part of the current scene"}
        except SubmissionRejected as exc:
            return 409, {"detail": str(exc)}
        record = rt.snapshot().record(revision)
        return 202, {
            "revision": revision,
            "epoch": None if record is None else record.epoch,
            "status": None if record is None else str(record.status),
            "slot": body.slot,
            "mode": None if record is None or record.redo is None else record.redo.get("mode"),
            "instruction": body.instruction,
            "direct": body.direct,
            "hold": body.hold,
        }

    @app.post("/api/scene/redo")
    def redo(body: RedoBody, request: Request) -> JSONResponse:
        key = _idempotency_key(request)
        if not body.instruction.strip():
            raise HTTPException(422, "the direction is empty")
        fingerprint = _fingerprint(b"redo:%d" % body.slot, body.instruction.encode("utf-8"),
                                   b"direct" if body.direct else b"director",
                                   *([] if body.hold is None else [b"hold=%d" % body.hold]))  # fmt: skip
        status, payload, replayed = idempotency.run("redo", key, fingerprint, lambda: submit_redo(body))
        return _json(payload, status, {"Idempotent-Replayed": "true"} if replayed else None)

    @app.put("/api/scene/takes/{slot}")
    def select_take(slot: int, body: TakeBody) -> JSONResponse:
        rt = runtime()
        try:
            rt.select_take(slot, body.revision)
        except KeyError:
            raise HTTPException(404, "no such take of a segment of the current scene") from None
        except SubmissionRejected as exc:
            return _json({"detail": str(exc)}, 409)
        snap = rt.snapshot()
        return _json({"slot": slot, "active": body.revision, "takes": scene_takes(rt, snap)})

    def scene_takes(rt: Any, snap: SceneSnapshot) -> list[dict[str, Any]]:
        """The current scene's segments and their takes, as the history's take lists show them."""
        if not snap.epoch:
            return []
        records = rt.scene_records(snap.epoch) if hasattr(rt, "scene_records") else snap.records
        return takes.slot_views(records, active_takes(rt, snap.epoch), snap.head_slot,
                                live=str(snap.epoch_status) == "ready")  # fmt: skip

    # -- state and events ----------------------------------------------------------------

    @app.get("/api/state")
    def state() -> JSONResponse:
        rt, lib = runtime(), library()
        snap: SceneSnapshot = rt.snapshot()
        with preferences_lock:
            prefs = dict(preferences)
        active = snap.active
        model = scene_model_view(rt)  # this scene's GPU bundle (official for Ingredients)
        return _json(
            {
                "stream": stream,
                "seq": snap.seq,
                "epoch": snap.epoch,
                "mode": None if snap.mode is None else str(snap.mode),
                "epoch_status": str(snap.epoch_status),
                "preview": lib.upload_view(snap.preview),
                "references": references_view(snap, lib, identity_hold_view(rt), identity_loras(rt)),
                "tone_hold": tone_hold_view(rt),  # the direction hint (director off) reads it
                "split": split_view(rt),  # whether directions are split into parts
                "queued_revisions": list(snap.queued_revisions),  # every waiting revision behind
                "queue": queue_view(snap),  # the waiting directions near the direction bar
                "hold": scene_hold_view(rt),  # the scene's "Hold" switch and the image model
                "gpu": gpu_view(rt),  # warming up, switching early, loading the image model early
                # Why new segments are refused now (an actor's LoRA trains), or None.
                "renders_paused": getattr(rt, "renders_paused", None),
                "segments": _segments(rt, lib, snap),
                # Each segment's takes (which one plays; which can be switched to) and the redo notes.
                "takes": scene_takes(rt, snap),
                "redo": {"body_experimental": recipe.REDO_BODY_EXPERIMENTAL, "body_note": recipe.REDO_BODY_NOTE,
                         "tail_frames": recipe.REDO_TAIL_FRAMES},  # fmt: skip
                "scene_media": (_media_status(rt) or {}).get("scene"),
                "current": None
                if snap.head_bundle_id is None
                else {**(lib.bundle_view(snap.head_bundle_id) or {"bundle_id": snap.head_bundle_id}),
                      "revision": snap.head_revision},  # fmt: skip
                "head_anchor": None
                if snap.head_anchor is None
                else {k: v for k, v in snap.head_anchor.to_json().items() if k != "path"},
                "rendering": {
                    "active": None
                    if active is None
                    else {**asdict(active), "kind": str(active.kind)},
                    "pending_revision": snap.pending_revision,
                    "director_busy": snap.director_busy,
                },
                "revisions": [_revision_view(r, lib, scene_model=model if r.epoch == snap.epoch else None)
                              for r in snap.records[-RECENT_REVISIONS:]],  # fmt: skip
                "scene_model": model,
                "preferences": prefs,  # the size the next new scene renders at
                "profiles": list(PROFILES),
                "scene_size": {"width": snap.profile.width, "height": snap.profile.height},  # this scene's
                "director": {"id": snap.director_id, "prompt_sha256": snap.director_prompt_sha256},
                "gpu_bundle_id": snap.gpu_bundle_id,
                "last_error": snap.last_error,
                "recovery": rt.recovery.to_json(),
                # Read-only (S11): this launch's model selection; there is no API to choose models.
                "diagnostics": {"models": getattr(rt, "models", None), "media": _media_status(rt)},
            }
        )

    def enrich(event: StateEvent) -> dict[str, Any]:
        lib: MediaLibrary = holder["library"]
        if event.kind in ("bundle.published", "take.selected"):  # a take switch plays another bundle
            bundle_id = event.data.get("bundle_id")
            return {"media": lib.bundle_view(bundle_id), "segment": lib.segment_view(bundle_id, event.revision)}
        if event.kind == "scene.epoch":
            preview = holder["runtime"].snapshot().preview
            if preview is not None and preview.sha256 == event.data.get("upload_sha256"):
                return {"preview": lib.upload_view(preview)}
        return {}

    @app.get("/api/events")
    def events(request: Request, after: str | None = None) -> StreamingResponse:
        rt = runtime()
        stale = False
        try:
            resume = parse_resume_point(stream, request.headers.get("last-event-id"), after)
        except StaleResumePoint:
            resume, stale = None, True
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None
        body = event_stream(rt, stream, resume, stale=stale, heartbeat_s=heartbeat_s, enrich=enrich,
                            stopping=holder.get("stopping"))  # fmt: skip
        return StreamingResponse(
            body,
            media_type="text/event-stream",
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no", "X-Content-Type-Options": "nosniff"},
        )
