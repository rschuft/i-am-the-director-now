"""The current scene's reference images."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from i_am_the_director_now.domain.coordinator import SubmissionRejected
from i_am_the_director_now.domain.runtime import UPLOAD_ID_RE
from i_am_the_director_now.media.anchors import AnchorError
from i_am_the_director_now.server.bodies import (
    ActorReferenceBody,
    ReferenceEdit,
    ReferenceFaceOnlyBody,
    ReferenceLora,
    ReferenceOrder,
    ReferencePersonBody,
)
from i_am_the_director_now.server.forms import read_reference_form
from i_am_the_director_now.server.routes_common import RouteContext, _json
from i_am_the_director_now.server.views import identity_hold_view, identity_loras, references_view


def register(app: FastAPI, context: RouteContext) -> None:
    """Adding, changing and ordering the scene's references."""
    holder = context.holder
    runtime = context.runtime
    library = context.library
    _incoming = context.incoming

    # -- scene references ----------------------------------------------------

    def _references_body(rt: Any) -> dict[str, Any]:
        return references_view(rt.snapshot(), holder["library"], identity_hold_view(rt), identity_loras(rt))

    def _reference_change(change: Callable[[], Any], ask: bool = False) -> JSONResponse:
        """One reference operation; ``ask`` (a picture added or replaced): W16's face-detection question when no
        detector is installed (``models_needed``; the picture is in already)."""
        rt = runtime()
        try:
            change()
        except KeyError:
            return _json({"detail": "no such reference in the current scene"}, 404)
        except AnchorError as exc:
            return _json({"detail": f"unusable image: {exc}"}, 422)
        except SubmissionRejected as exc:
            return _json({"detail": str(exc)}, 409)
        except RuntimeError:  # closed between the check and the call
            raise HTTPException(503, "the scene runtime is not running") from None
        offer = rt.detection_offer() if ask and hasattr(rt, "detection_offer") else None
        return _json({**_references_body(rt), **({"models_needed": offer} if offer is not None else {})})

    def _with_incoming(image: bytes, use: Callable[[Path], Any]) -> Callable[[], Any]:
        def run() -> Any:
            rt = runtime()
            incoming = _incoming(rt)
            try:
                incoming.write_bytes(image)
                return use(incoming)
            finally:
                incoming.unlink(missing_ok=True)

        return run

    @app.get("/api/references")
    def get_references() -> JSONResponse:
        rt = runtime()
        library()
        return _json(_references_body(rt))

    @app.post("/api/references")
    async def add_reference(request: Request) -> JSONResponse:
        runtime()
        image, label, role = await read_reference_form(request, with_meta=True)
        face_only = request.state.reference_face_only  # the subject's Face & hair switch, set when adding
        change = _with_incoming(image, lambda path: runtime().add_reference(path, label or "", role or "subject",
                                                                            face_only=face_only))  # fmt: skip
        return await run_in_threadpool(_reference_change, change, True)

    @app.put("/api/references/order")
    def reorder_references(body: ReferenceOrder) -> JSONResponse:
        return _reference_change(lambda: runtime().reorder_references(body.order))

    @app.put("/api/references/{ref_id}/image")
    async def replace_reference(ref_id: str, request: Request) -> JSONResponse:
        runtime()
        if not UPLOAD_ID_RE.match(ref_id):
            raise HTTPException(404, "no such reference in the current scene")
        image, _, _ = await read_reference_form(request, with_meta=False)
        change = _with_incoming(image, lambda path: runtime().replace_reference(ref_id, path))
        return await run_in_threadpool(_reference_change, change, True)

    @app.patch("/api/references/{ref_id}")
    def edit_reference(ref_id: str, body: ReferenceEdit) -> JSONResponse:
        if body.label is None and body.role is None:
            raise HTTPException(422, "nothing to change: give a label or a role")
        return _reference_change(lambda: runtime().edit_reference(ref_id, label=body.label, role=body.role))

    @app.delete("/api/references/{ref_id}")
    def remove_reference(ref_id: str) -> JSONResponse:
        return _reference_change(lambda: runtime().remove_reference(ref_id))

    @app.put("/api/references/{ref_id}/lora")
    def bind_reference_lora(ref_id: str, body: ReferenceLora) -> JSONResponse:
        return _reference_change(lambda: runtime().bind_reference_lora(ref_id, body.lora))

    @app.put("/api/references/{ref_id}/person")
    def pick_reference_person(ref_id: str, body: ReferencePersonBody) -> JSONResponse:
        """Choose the person the picture is for (a face, or a drawn box), from the next segment."""
        if (body.face is None) == (body.box is None):
            raise HTTPException(422, "give a face or a box")
        return _reference_change(lambda: runtime().pick_reference_person(ref_id, face=body.face, box=body.box))

    @app.put("/api/references/{ref_id}/face-only")
    def set_reference_face_only(ref_id: str, body: ReferenceFaceOnlyBody) -> JSONResponse:
        """A subject's Face & hair switch, from the next segment."""
        return _reference_change(lambda: runtime().set_reference_face_only(ref_id, body.on))

    @app.post("/api/references/actor")
    def add_actor_reference(body: ActorReferenceBody) -> JSONResponse:
        rt = runtime()
        if getattr(rt, "add_actor_reference", None) is None:
            return _json({"detail": "the cast is not available in this runtime"}, 409)
        return _reference_change(lambda: rt.add_actor_reference(body.actor, face_only=body.face_only))
