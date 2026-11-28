"""The cast: actors, their photos, reference sheets, LoRA training and their files."""

from __future__ import annotations

import re
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from starlette.concurrency import run_in_threadpool

from i_am_the_director_now.media import cache_policy
from i_am_the_director_now.media.anchors import AnchorError
from i_am_the_director_now.server.bodies import (
    ActorBody,
    ActorEdit,
    AnswerBody,
    BackgroundsBody,
    BoxBody,
    LoraReferenceBody,
    PhotoEdit,
    SheetMakeBody,
    SheetRedoBody,
    SheetSourcesBody,
    TrainBody,
)
from i_am_the_director_now.server.forms import read_reference_form
from i_am_the_director_now.server.routes_common import RouteContext, _json, gated
from i_am_the_director_now.server.views import identity_loras


def register(app: FastAPI, context: RouteContext) -> None:
    """Everything the Cast screen asks for."""
    settings = context.settings
    runtime = context.runtime

    # -- the cast -------------------------------------------------------------

    def cast_library() -> Any:
        cast = getattr(runtime(), "cast", None)
        if cast is None:
            raise HTTPException(409, "the cast is not available in this runtime")
        return cast

    def loaded_loras() -> list[str]:
        return [lora.id for lora in identity_loras(runtime())]

    def cast_body() -> dict[str, Any]:
        rt = runtime()
        view = rt.cast_view() if getattr(rt, "cast_view", None) is not None else None
        return {"available": False} if view is None else {"available": True, **view}

    def _cast_change(change: Callable[[], Any], *, reselect: Callable[[], bool] | None = None) -> JSONResponse:
        """``reselect``: after the change, whether the models must be selected again even with the same picks (W23: a
        deleted actor's trained LoRA left the trained folder)."""
        from i_am_the_director_now.cast.library import CastRejected

        cast_library()
        try:
            change()
        except KeyError:
            return _json({"detail": "no such actor or photo in the cast"}, 404)
        except AnchorError as exc:
            return _json({"detail": f"unusable image: {exc}"}, 422)
        except CastRejected as exc:
            return _json({"detail": str(exc)}, 409)
        except RuntimeError:
            raise HTTPException(503, "the scene runtime is not running") from None
        follow = getattr(runtime(), "cast_loras_changed", None)  # W12: an actor's strength follows their LoRA
        if follow is not None:
            follow(force=True) if reselect is not None and reselect() else follow()
        return _json(cast_body())

    @app.get("/api/cast")
    def get_cast() -> JSONResponse:
        return _json(cast_body())

    @app.post("/api/cast/actors")
    def create_actor(body: ActorBody) -> JSONResponse:
        return _cast_change(lambda: cast_library().create_actor(body.name))

    @app.patch("/api/cast/actors/{actor_id}")
    def edit_actor(actor_id: str, body: ActorEdit) -> JSONResponse:
        changes: dict[str, Any] = {k: v for k, v in body.model_dump(exclude_unset=True).items()}
        if not changes:
            raise HTTPException(422, "nothing to change")
        if "lora" not in changes:
            changes["lora"] = ...
        return _cast_change(lambda: cast_library().update_actor(actor_id, loaded=loaded_loras(), **changes))

    def training_runner() -> Any:
        runner = getattr(runtime(), "training", None)
        if runner is None:
            raise HTTPException(409, "LoRA training is not available in this runtime")
        return runner

    @app.delete("/api/cast/actors/{actor_id}")
    def delete_actor(actor_id: str) -> JSONResponse:
        from i_am_the_director_now.cast.library import CastRejected

        runner = getattr(runtime(), "training", None)
        sheets = getattr(runtime(), "sheets", None)
        deleted: list[str] = []

        def change() -> None:
            if runner is not None and runner.training_actor() == actor_id:
                raise CastRejected("this actor's LoRA is training; cancel the training first")
            if sheets is not None and sheets.sheet_actor() == actor_id:
                raise CastRejected("this actor's reference sheet is being made; cancel it first")
            lora_id = cast_library().delete_actor(actor_id)
            if runner is not None:  # W23: their trained LoRAs are deleted now (hidden at once when in use)
                removed, pending = runner.actor_deleted(actor_id, lora_id)
                deleted.extend((*removed, *pending))

        return _cast_change(change, reselect=lambda: bool(deleted))

    @app.post("/api/cast/actors/{actor_id}/train")
    def train_actor(actor_id: str, body: TrainBody | None = None) -> JSONResponse:
        """Train the actor's identity LoRA (the job runs in the background). When it needs models that are not
        downloaded: 409 with ``models_needed`` (the question; nothing started), or with ``download`` the models download
        first and the training starts when they verify (``training/downloads.py``)."""
        from i_am_the_director_now.training.jobs import ModelsNeeded, TrainingRejected

        runner = training_runner()
        try:
            runner.start(actor_id, download=body is not None and body.download)
        except KeyError:
            return _json({"detail": "no such actor in the cast"}, 404)
        except ModelsNeeded as exc:
            return _json({"detail": str(exc), "models_needed": exc.offer, **cast_body()}, 409)
        except TrainingRejected as exc:
            return _json({"detail": str(exc), **cast_body()}, 409)
        return _json(cast_body(), 202)

    @app.post("/api/cast/training/cancel")
    def cancel_training() -> JSONResponse:
        """Cancel the training, or the download of the models it needs (or dismiss that download's failure)."""
        if training_runner().cancel() is None:
            return _json({"detail": "no LoRA is training", **cast_body()}, 409)
        return _json(cast_body())

    @app.put("/api/cast/training/backgrounds")
    def set_training_backgrounds(body: BackgroundsBody) -> JSONResponse:
        """What the next trainings do with the photos' backgrounds (a running job keeps its own)."""
        training_runner().set_background_mode(body.mode)
        return _json(cast_body())

    # -- reference sheets -------------------------------------------------------

    def sheet_runner() -> Any:
        runner = getattr(runtime(), "sheets", None)
        if runner is None:
            raise HTTPException(409, "reference sheets are not available in this runtime")
        return runner

    def _start_sheet(actor_id: str, kinds: list[str] | None, picks: dict[str, Any] | None = None,
                     outfit: str | None = None, download: bool | None = None) -> JSONResponse:  # fmt: skip
        """W16: a sheet asks first for the models it needs (the image-edit model; BiRefNet when the photos are cut out);
        a yes makes it after the download, a no makes none."""
        from i_am_the_director_now.domain.runtime_downloads import Gate
        from i_am_the_director_now.imagegen.jobs import SheetRejected
        from i_am_the_director_now.models import downloads as dl

        runner = sheet_runner()
        rt = runtime()

        def make() -> Any:
            if kinds is None:  # a whole sheet: the outfit typed
                return runner.start(actor_id, kinds, outfit=outfit)
            if picks:  # a redo keeps its view's outfit
                return runner.start(actor_id, kinds, picks)
            return runner.start(actor_id, kinds)

        needs = getattr(runner, "models_needed", None)
        names = tuple(needs()) if needs is not None else ()
        gates = [Gate(dl.SHEET, names)] if names and hasattr(rt, "models_gate") else []
        if download is False and gates and rt.needed_offer(gates) is not None:
            return _json({"detail": dl.OPERATIONS[dl.SHEET].no, **cast_body()}, 409)
        try:
            if gates:
                cast_library()._actor_row(actor_id)  # an unknown actor is refused before asking (KeyError)
            status, body = gated(lambda: rt.models_gate(gates, download, make) if gates else make(),
                                 lambda _: (202, {}), extra=cast_body)  # fmt: skip
        except KeyError:
            return _json({"detail": "no such actor in the cast"}, 404)
        except SheetRejected as exc:
            return _json({"detail": str(exc), **cast_body()}, 409)
        return _json({**cast_body(), **body}, status)

    @app.post("/api/cast/actors/{actor_id}/sheet")
    def make_sheet(actor_id: str, body: SheetMakeBody | None = None) -> JSONResponse:
        """Make the actor's reference sheet: every view, in the background (in ``outfit``, if given)."""
        return _start_sheet(actor_id, None, outfit=None if body is None else body.outfit,
                            download=None if body is None else body.download)

    @app.post("/api/cast/actors/{actor_id}/sheet/views/{kind}/redo")
    def redo_sheet_view(actor_id: str, kind: str, body: SheetRedoBody | None = None) -> JSONResponse:
        """Render one view again; with ``face`` (and ``outfit``) from the photos the user picked."""
        if body is not None and body.face is None and body.outfit is not None:
            raise HTTPException(422, "pick the photo for the face too")
        picks = None if body is None or body.face is None else {kind: {"face": body.face, "outfit": body.outfit}}
        return _start_sheet(actor_id, [kind], picks, download=None if body is None else body.download)

    @app.post("/api/cast/actors/{actor_id}/sheet/use-all")
    def use_all_sheet_views(actor_id: str) -> JSONResponse:
        return use_sheet_view(actor_id, None)

    @app.post("/api/cast/actors/{actor_id}/sheet/views/{kind}/use")
    def use_sheet_view(actor_id: str, kind: str | None) -> JSONResponse:
        from i_am_the_director_now.imagegen.sheets import SheetChangeRejected

        runner = sheet_runner()
        library = getattr(cast_library(), "sheets", None)
        if library is None:
            raise HTTPException(409, "reference sheets are not available in this runtime")
        if runner.sheet_actor() == actor_id:
            return _json({"detail": "this actor's reference sheet is being made; use its views when it is done",
                          **cast_body()}, 409)  # fmt: skip
        try:
            if kind is None:
                library.use_all(actor_id)
            else:
                library.use_view(actor_id, kind)
        except KeyError:
            return _json({"detail": "no such actor in the cast"}, 404)
        except SheetChangeRejected as exc:
            return _json({"detail": str(exc), **cast_body()}, 409)
        return _json(cast_body())

    @app.put("/api/cast/sheets/sources")
    def set_sheet_sources(body: SheetSourcesBody) -> JSONResponse:
        """Whether the next reference sheets are made from the photos as they are or cut out (a running
        job keeps its own)."""
        sheet_runner().set_sources_mode(body.mode)
        return _json(cast_body())

    @app.post("/api/cast/sheets/cancel")
    def cancel_sheet() -> JSONResponse:
        if sheet_runner().cancel() is None:
            return _json({"detail": "no reference sheet is being made", **cast_body()}, 409)
        return _json(cast_body())

    @app.post("/api/cast/actors/{actor_id}/photos")
    async def add_cast_photo(actor_id: str, request: Request) -> JSONResponse:
        cast_library()
        image, _, _ = await read_reference_form(request, with_meta=False)

        def change() -> Any:
            incoming = runtime().media.uploads_root / f"incoming_{uuid.uuid4().hex}.bin"
            try:
                incoming.write_bytes(image)
                return cast_library().add_photo(actor_id, incoming)
            finally:
                incoming.unlink(missing_ok=True)

        def added() -> JSONResponse:
            response = _cast_change(change)
            ask = getattr(runtime(), "detection_offer", None)  # W16: no face detector: one question (Yes / No)
            offer = ask() if response.status_code == 200 and ask is not None else None
            if offer is None and response.status_code == 200:  # W17: its caption needs the director's model
                offer = director_offer()
            if offer is None:
                return response
            import json

            return _json({**json.loads(response.body), "models_needed": offer})

        return await run_in_threadpool(added)

    @app.put("/api/cast/photos/{photo_id}/box")
    def set_cast_box(photo_id: str, body: BoxBody) -> JSONResponse:
        if body.face is not None and body.box is not None:
            raise HTTPException(422, "give a face or a box, not both")
        return _cast_change(lambda: cast_library().set_box(photo_id, face=body.face, framing=body.framing,
                                                           orientation=body.orientation, box=body.box))  # fmt: skip

    def director_offer() -> dict[str, Any] | None:
        """W17: the question a caption asks when the launch has no director's model (once per launch)."""
        ask = getattr(runtime(), "director_offer", None)
        return ask() if ask is not None else None

    def asking(response: JSONResponse, offer: dict[str, Any] | None) -> JSONResponse:
        if offer is None or response.status_code != 200:
            return response
        import json

        return _json({**json.loads(response.body), "models_needed": offer})

    @app.patch("/api/cast/photos/{photo_id}")
    def edit_cast_photo(photo_id: str, body: PhotoEdit) -> JSONResponse:
        if body.caption is None and body.view is None:
            raise HTTPException(422, "nothing to change: give a caption or a view")
        response = _cast_change(lambda: cast_library().update_photo(photo_id, caption=body.caption, view=body.view))
        # An emptied caption asks for a new draft (W17: by the director, whose model may not be downloaded yet).
        return asking(response, director_offer() if body.caption is not None and not body.caption.strip() else None)

    @app.post("/api/cast/photos/{photo_id}/caption")
    def redraft_cast_caption(photo_id: str, body: AnswerBody | None = None) -> JSONResponse:
        """Draft the photo's caption again. W17: without the director's model this asks first (409 ``models_needed``;
        ``download``: the Owner's answer); a yes drafts it after the download, a no drafts nothing."""
        rt = runtime()
        download = None if body is None else body.download
        gate = rt.director_gate() if hasattr(rt, "director_gate") else None
        if gate is None or not gate.names:
            return _cast_change(lambda: cast_library().redraft(photo_id))
        from i_am_the_director_now.models import downloads as dl

        if download is False:
            return _json({"detail": dl.DIRECTOR_DECLINED["caption"], **cast_body()}, 409)
        status, result = gated(lambda: rt.models_gate([gate], download, lambda: cast_library().redraft(photo_id)),
                               lambda _: (200, cast_body()), extra=cast_body)  # fmt: skip
        return _json(result, status)

    @app.delete("/api/cast/photos/{photo_id}")
    def remove_cast_photo(photo_id: str) -> JSONResponse:
        return _cast_change(lambda: cast_library().remove_photo(photo_id))

    @app.get("/cast/{actor_id}/{file_name}")
    def cast_file(actor_id: str, file_name: str, request: Request) -> Response:
        found = cast_library().file(actor_id, file_name)
        if found is None:
            raise HTTPException(404, "no such cast image")
        path, sha = found
        # Immutable as before: every name the cast serves is written once and never reused (an actor's
        # id and a photo's are 64 random bits; a crop's and a view's file name adds 64 more since MC1, 32 before; a
        # card's names 64 bits of its hash), and it is served only while the cast's record names it with this hash.
        etag = f'"{sha}"'
        headers = cache_policy.headers(etag, immutable=True)
        if cache_policy.not_modified(request.headers.get("if-none-match"), etag):
            return Response(status_code=304, headers=headers)
        return FileResponse(path, media_type="image/png", headers=headers)

    @app.put("/api/cast/actors/{actor_id}/lora-reference")
    def set_lora_reference(actor_id: str, body: LoraReferenceBody) -> JSONResponse:
        """Make one of the actor's cropped photos the reference image of their LoRA."""
        return _cast_change(lambda: cast_library().set_lora_reference(actor_id, body.photo_id))

    @app.post("/api/cast/loras/{lora_id}/restore")
    def restore_lora_actor(lora_id: str) -> JSONResponse:
        """"Restore actor" for a trained LoRA no actor is bound to."""
        return _cast_change(lambda: cast_library().restore_lora_actor(lora_id, loaded_loras()))

    @app.delete("/api/cast/loras/{lora_id}")
    def delete_orphan_lora(lora_id: str) -> JSONResponse:
        """W23b: delete a trained LoRA without an actor (one listed under "LoRAs without an actor"): removed at once, or
        hidden and removed when a render lets go of its file; never offered for Restore afterwards."""
        runner = training_runner()
        deleted: list[str] = []

        def change() -> None:
            removed, pending = runner.delete_orphan_lora(lora_id)
            deleted.extend((*removed, *pending))

        return _cast_change(change, reselect=lambda: bool(deleted))

    @app.get("/lora-references/{lora_id}/{file_name}")
    def lora_reference_file(lora_id: str, file_name: str, request: Request) -> Response:
        """A LoRA's reference image (the photo or its crop).

        A LoRA's id can come back with another image (another install, a reset, a replaced reference), so
        the URL the views hand out carries the file's content tag (``?v=<tag>``, ``cast/library.py``): served
        immutable only under the tag of the file's current hash (another tag: 404); without one, ``no-cache``."""
        from i_am_the_director_now.cast.lora_references import PHOTO_FILE

        lora_refs = getattr(getattr(runtime(), "cast", None), "lora_refs", None)
        try:
            path = None if lora_refs is None else lora_refs.file(lora_id, file_name)
            ref = None if path is None else lora_refs.get(lora_id)  # the sidecar's hashes, verified against the files
        except ValueError:
            path = ref = None
        sha = None if ref is None else ref.get("photo_sha256" if file_name == PHOTO_FILE else "crop_sha256")
        if path is None or not isinstance(sha, str):
            raise HTTPException(404, "no such reference image")
        return _tagged_file(request, path, "image/png", sha)

    def _tagged_file(request: Request, path: Path, media_type: str, sha256: str) -> Response:
        """A file whose URL may carry its content tag as ``?v=``: with the tag of ``sha256``,
        immutable; without one, revalidated (``no-cache``); with another tag, 404 (the URL names other bytes)."""
        version = request.query_params.get(cache_policy.VERSION_PARAM)
        if version is not None and not cache_policy.names(version, sha256):
            raise HTTPException(404, "no such file version")
        etag = f'"{sha256}"'
        headers = cache_policy.headers(etag, immutable=version is not None)
        if cache_policy.not_modified(request.headers.get("if-none-match"), etag):
            return Response(status_code=304, headers=headers)
        return FileResponse(path, media_type=media_type, headers=headers)

    @app.get("/training/results/{lora_id}/{file_name}")
    def training_result_file(lora_id: str, file_name: str, request: Request) -> Response:
        """A sample clip of a trained LoRA's result (only the files its result.json names).

        A LoRA id (``<name>-<4 hex>``) can come back with other samples after a reset or on another
        install, so the views' URLs carry the clip's content tag (``?v=``, ``training/jobs.py``); the clip served is
        hashed here, so a tag is honoured only for exactly these bytes (:func:`_tagged_file`)."""
        from i_am_the_director_now.training import export

        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._ -]{0,63}", lora_id):  # any LoRA id
            raise HTTPException(404, "no such training result")
        path = export.result_file(Path(settings.training_dir), lora_id, file_name)
        sha = None if path is None else cache_policy.sha256_file(path)
        if path is None or sha is None:
            raise HTTPException(404, "no such training result")
        media = "video/mp4" if path.suffix == ".mp4" else "image/png"
        return _tagged_file(request, path, media, sha)

    @app.get("/training/jobs/{job_id}/prepared/{file_name}")
    def training_prepared_file(job_id: str, file_name: str) -> Response:
        """A training job's prepared image (only the files its prepared.json names)."""
        runner = getattr(runtime(), "training", None)
        if runner is None or not re.fullmatch(r"train_[0-9a-f]{16}", job_id) or \
                not re.fullmatch(r"photo_[0-9a-f]{16}\.png", file_name):  # fmt: skip
            raise HTTPException(404, "no such prepared image")
        path = runner.prepared_file(job_id, file_name)
        if path is None:
            raise HTTPException(404, "no such prepared image")
        # Immutable as before: a job id is 64 random bits and its prepared images are written once by its
        # own background step (removed with the job, never rewritten), so the URL names these bytes on any state.
        return FileResponse(path, media_type="image/png", headers={"Cache-Control": cache_policy.IMMUTABLE,
                                                                   "X-Content-Type-Options": "nosniff"})  # fmt: skip
