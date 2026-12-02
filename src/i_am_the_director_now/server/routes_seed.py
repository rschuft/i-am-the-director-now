"""Starting a scene: the seed form, the framing preview and the Fit and Generate starting images."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from starlette.concurrency import run_in_threadpool

from i_am_the_director_now.domain.coordinator import SubmissionRejected
from i_am_the_director_now.application.runtime import ReferenceUpload
from i_am_the_director_now.domain.types import NotFound
from i_am_the_director_now.domain.user_error import UserError, words_or_raise
from i_am_the_director_now.media.anchors import NO_DETECTOR_NOTE, PictureRejected
from i_am_the_director_now.server.bodies import FitModeBody
from i_am_the_director_now.server.forms import (
    REFERENCE_BODY_LIMIT,
    START_JOB_RE,
    FormReference,
    _cast_part,
    _flag,
    _text_field,
    read_multipart,
    read_seed_form,
)
from i_am_the_director_now.server.idempotency import _fingerprint, _idempotency_key
from i_am_the_director_now.models import downloads as dl
from i_am_the_director_now.server.routes_common import NO_STORE, RouteContext, _json, declined_ops, gated


def register(app: FastAPI, context: RouteContext) -> None:
    """Starting a scene and making its starting image."""
    idempotency = context.idempotency
    preferences_lock = context.preferences_lock
    preferences = context.preferences
    holder = context.holder
    runtime = context.runtime
    _incoming = context.incoming

    # -- submissions ---------------------------------------------------------------------

    def submit_seed(image: bytes, prompt: str | None, direct: bool, references: list[FormReference],
                    actors: list[str] | None = None, keyframe: str | None = None,
                    frame: dict[str, float] | None = None, start_image: str | None = None,
                    download: bool | None = None,
                    face_only_actors: list[str] | None = None,
                    storyboard: bool = False, start_picture: str | None = None,
                    without_undone: bool = False) -> tuple[int, dict[str, Any]]:  # fmt: skip
        """W16: a new scene asks first for the models it needs (the length model); a yes starts the scene after the
        download, a no starts it without (the longest segments). W41: ``keyframe``: the opening's end keyframe. W42:
        ``storyboard``: the new scene's storyboard starts it (its picture, beat 1's words and keyframe). W86:
        ``start_picture``: the kept starting picture (a Fit or Generate picture) starts it."""
        rt = runtime()
        if storyboard:
            try:
                prompt = rt.storyboard_opening(next_size(), without_undone=without_undone)["text"]
            except SubmissionRejected as exc:
                return 409, {"detail": words_or_raise(exc)}
        # The crop is placed by face (Fill without a dragged window) and reference pictures get their faces found:
        # both need the face detector (W16b; one answer per launch with the Cast's photos). A storyboard's
        # starting picture is cut already.
        faces = bool(references) or (start_image is None and start_picture is None and frame is None and not storyboard)
        try:
            # W17: an opening with words and the director on is directed.
            directed = bool(prompt and prompt.strip()) and not direct
            gates = [rt.video_model_gate(), rt.director_gate(directed), rt.length_gate(new_scene=True),
                     rt.detection_gate(faces)]  # fmt: skip
        except SubmissionRejected as exc:
            return 409, {"detail": words_or_raise(exc)}
        if download is False and gates:
            ops = declined_ops(rt.needed_offer(gates))
            if dl.DIRECTOR in ops:  # W17: its opening is directed: without the director it does not start
                return 409, {"detail": dl.DIRECTOR_DECLINED["scene"]}
            if dl.VIDEO in ops:  # without the video model the scene does not start
                return 409, {"detail": dl.OPERATIONS[dl.VIDEO].no}
            if dl.LENGTH in ops:
                rt.decline_length(None)
            if dl.DETECTION in ops:  # no: a centred crop (or the dragged one), boxes drawn by hand
                rt.downloads.decline(dl.DETECTION)
            gates = []
        if gates and rt.needed_offer(gates) is not None:
            def start_later() -> None:  # after the download (the models are there now)
                rt.rearm_detector()
                status, body = start_seed(image, prompt, direct, references, actors, keyframe, frame, start_image,
                                          face_only_actors, storyboard, start_picture, without_undone)  # fmt: skip
                if status >= 400:  # its words are the user's (the download's line says them); its code is the log's
                    detail = body.get("detail")
                    raise UserError(detail if isinstance(detail, str) else None,
                                    f"the new scene was refused ({status}): {detail}")  # fmt: skip

            return gated(lambda: rt.models_gate(gates, download, start_later), lambda _: (202, {"started": True}))
        if gates:  # nothing to download, but a model downloaded earlier may still need starting (W17) or selecting
            try:
                rt.models_gate(gates, None, lambda: None)
            except SubmissionRejected as exc:
                return 409, {"detail": words_or_raise(exc)}
        return start_seed(image, prompt, direct, references, actors, keyframe, frame, start_image, face_only_actors,
                          storyboard, start_picture, without_undone)

    def next_size() -> tuple[int, int]:
        with preferences_lock:
            return preferences["width"], preferences["height"]  # the size chosen for the next new scene

    def start_seed(image: bytes, prompt: str | None, direct: bool, references: list[FormReference],
                   actors: list[str] | None = None, keyframe: str | None = None,
                   frame: dict[str, float] | None = None,
                   start_image: str | None = None,
                   face_only_actors: list[str] | None = None,
                   storyboard: bool = False, start_picture: str | None = None,
                    without_undone: bool = False) -> tuple[int, dict[str, Any]]:  # fmt: skip
        rt = runtime()
        size = next_size()
        start_record = None
        exact = False
        board: dict[str, Any] | None = None
        if start_picture is not None:  # W86 (C4): the kept starting picture, cut already (no cut now), with its record
            try:
                kept = rt.kept_start(start_picture, size)
            except SubmissionRejected as exc:
                return 409, {"detail": words_or_raise(exc)}
            image, start_record, exact = Path(kept["path"]).read_bytes(), kept["start"], True
        if storyboard:  # W42: it brings its own picture (the first frame as it was cut: no cut now), words and keyframe
            try:
                rt.storyboard_opening(size, without_undone=without_undone)
            except SubmissionRejected as exc:
                return 409, {"detail": words_or_raise(exc)}
        if start_image is not None:  # a Fit or Generate result is the first frame
            from i_am_the_director_now.imagegen.start_jobs import StartRejected

            runner = rt.start_images
            if runner is None:
                return 409, {"detail": "starting images are not made in this runtime"}
            try:
                made, start_record = runner.take(start_image, size)
            except StartRejected as exc:
                return 409, {"detail": words_or_raise(exc)}
            image = made.read_bytes()
        incoming = _incoming(rt)
        received = [(_incoming(rt), ref) for ref in references]
        try:
            incoming.write_bytes(image)
            uploads = []
            for path, ref in received:
                path.write_bytes(ref.image)
                uploads.append(ReferenceUpload(path, ref.label, ref.role, ref.face_only))
            extra: dict[str, Any] = {"references": uploads} if uploads else {}
            if actors:
                extra["actors"] = actors
            if face_only_actors:  # those of them that start with Face & hair on
                extra["face_only_actors"] = face_only_actors
            if keyframe is not None:
                extra["keyframe"] = keyframe
            if frame is not None:
                extra["frame"] = frame
            if start_record is not None:
                extra["start"] = start_record
            if start_picture is not None:
                extra.update(exact=exact, kept_start=start_picture)
            if storyboard:  # the later beats queue behind the opening; the storyboard is the scene's now
                board = rt.start_storyboard(size, direct=direct, without_undone=without_undone, **extra)
                revision = board["queued"][0]
            else:
                revision = rt.submit_seed(incoming, prompt, size=size, direct=direct, **extra)
            if start_image is not None:
                rt.start_images.discard(start_image)  # the scene's upload holds it now
        except PictureRejected as exc:
            return 422, {"detail": f"unusable image: {words_or_raise(exc)}"}
        except SubmissionRejected as exc:
            return 422, {"detail": words_or_raise(exc)}
        except NotFound:
            return 422, {"detail": "no such actor in the cast"}
        finally:
            incoming.unlink(missing_ok=True)
            for path, _ in received:
                path.unlink(missing_ok=True)
        snap = rt.snapshot()
        record = snap.record(revision)
        epoch = record.epoch if record is not None else snap.epoch
        return 202, {
            **({} if board is None else {"storyboard": board}),
            "revision": revision,
            "epoch": epoch,
            "mode": None if record is None else str(record.kind),
            "status": None if record is None else str(record.status),
            "direct": None if record is None else record.direction_mode == "direct",
            "size": {"width": size[0], "height": size[1]},
            "preview": holder["library"].upload_view(snap.preview) if snap.epoch == epoch else None,
        }

    @app.post("/api/seed")
    async def seed(request: Request) -> JSONResponse:
        key = _idempotency_key(request)
        runtime()
        image, prompt, direct, references, actors = await read_seed_form(request)
        keyframe, frame, start = request.state.seed_keyframe, request.state.seed_frame, request.state.seed_start
        download = request.state.seed_download
        face_only_actors = request.state.seed_cast_face_only
        storyboard = request.state.seed_storyboard
        without_undone = request.state.seed_without_undone  # W86 (C1): the user went on without the undone pictures
        start_picture = request.state.seed_start_picture
        fingerprint = _fingerprint(image, *([b"storyboard=new"] if storyboard else []),
                                   *([b"without_undone"] if without_undone else []),
                                   *([] if start is None else [b"start=" + start.encode()]),
                                   *([] if start_picture is None else [b"start_picture=" + start_picture.encode()]),
                                   *([] if download is None else [b"download=%d" % download]),
                                   b"-" if prompt is None else b"+" + prompt.encode("utf-8"),
                                   b"direct" if direct else b"director",
                                   *(part for r in references for part in (r.image, r.label.encode(), r.role.encode(),
                                                                           *([b"face_only"] if r.face_only else []))),
                                   *(a.encode() for a in actors),
                                   *([] if keyframe is None else [b"keyframe=" + keyframe.encode()]),
                                   *(b"face_only=" + a.encode() for a in face_only_actors),
                                   *([] if frame is None else [json.dumps(frame, sort_keys=True).encode()]))  # fmt: skip
        status, body, replayed = await run_in_threadpool(
            idempotency.run, "seed", key, fingerprint,
            lambda: submit_seed(image, prompt, direct, references, actors, keyframe, frame, start, download,
                                face_only_actors, storyboard, start_picture, without_undone),
        )
        return _json(body, status, {"Idempotent-Replayed": "true"} if replayed else None)

    def propose_frame(image: bytes) -> tuple[int, dict[str, Any]]:
        rt = runtime()
        incoming = _incoming(rt)
        with preferences_lock:
            size = (preferences["width"], preferences["height"])  # the size the next new scene renders at
        try:
            incoming.write_bytes(image)
            proposal = rt.propose_frame(incoming, size)
            # W16b: centred because no face detector is installed: the face-detection question (once per launch).
            offer = rt.detection_offer() if proposal.get("note") == NO_DETECTOR_NOTE else None
            return 200, {**proposal, **({"models_needed": offer} if offer is not None else {})}
        except PictureRejected as exc:
            return 422, {"detail": f"unusable image: {words_or_raise(exc)}"}
        except SubmissionRejected as exc:
            return 422, {"detail": words_or_raise(exc)}
        finally:
            incoming.unlink(missing_ok=True)

    @app.post("/api/seed/frame")
    async def seed_frame(request: Request) -> JSONResponse:
        """Where a starting image would be cut (around its faces, else centred) before the scene starts:
        the window in the image's pixels, the image and scene sizes, the faces found and why. Nothing is kept."""
        runtime()
        parts = dict(await read_multipart(request, files={"image": 1}, fields=(), route="POST /api/seed/frame",
                                          limit=REFERENCE_BODY_LIMIT))  # fmt: skip
        image = parts.get("image")
        if not image:
            raise HTTPException(422, "an 'image' file is required")
        status, body = await run_in_threadpool(propose_frame, image)
        return _json(body, status)

    # -- Fit and Generate starts ----------------------------------------------------

    def start_runner() -> Any:
        runner = runtime().start_images
        if runner is None:
            raise HTTPException(409, "starting images are not made in this runtime")
        return runner

    @app.get("/api/seed/start-image")
    def start_image_view() -> JSONResponse:
        runner = runtime().start_images
        if runner is None:  # a runtime without the image jobs: Fill only (the page greys the others out)
            off = "not available in this launch"
            return _json({"modes": [{"id": "fill", "label": "Fill", "available": True, "note": None, "model": None,
                                     "notes": []},
                                    *({"id": m, "label": m.capitalize(), "available": False, "note": off,
                                       "model": None, "notes": []} for m in ("fit", "generate"))],
                          "fit_modes": [], "fit_mode": "blurred", "running": None, "last": None, "result": None,
                          "paused_note": None, "max_actors": 0, "max_text_chars": 0})  # fmt: skip
        return _json(runner.view())

    def start_image_job(mode: str, image: bytes | None, text: str | None, actors: list[str],
                        attempt: int, fit_mode: str | None = None,
                        download: bool | None = None, purpose: str = "start",
                        beat: str | None = None) -> tuple[int, dict[str, Any]]:  # fmt: skip
        """W16: Generate and Fit's outpaint ask first for the models they need; a yes makes the picture after the
        download, a no makes none (Fit's Blurred sides needs no model). ``purpose`` ``keyframe`` (W41): a picture for the
        current scene's next keyframe, made at the scene's size. W86: once made, every picture is kept in its place: the
        panel's starting picture as the next new scene's starting picture (ruling C4), an end picture's in its
        end-picture place as its result not used yet (``beat``: in that storyboard beat's pictures); none stays the
        runner's."""
        from i_am_the_director_now.application.runtime_downloads import Gate
        from i_am_the_director_now.imagegen.start_jobs import StartRejected

        rt = runtime()
        runner = start_runner()
        with preferences_lock:
            size = (preferences["width"], preferences["height"])  # the size the next new scene renders at
        snap = rt.snapshot()
        if purpose == "keyframe":
            size = (snap.profile.width, snap.profile.height)
        if purpose == "start":
            def keep(result: Any) -> Any:
                rt.keep_start_image(result.path, result.record, tuple(result.size), result.job_id)
        else:
            opening, epoch = purpose == "opening-keyframe", snap.epoch

            def keep(result: Any) -> Any:
                try:
                    return rt.keep_generated(result.path, result.record, tuple(result.size), opening=opening, beat=beat,
                                             epoch=None if opening else epoch)  # fmt: skip
                except Exception as exc:  # noqa: BLE001 - its scene or beat is gone: nothing is kept, nor left behind
                    logging.getLogger(__name__).warning("generated end picture not kept: %s: %s", type(exc).__name__,
                                                        exc)  # fmt: skip
                    return None

        def make() -> dict[str, Any]:
            incoming = None
            try:
                if image is not None:
                    incoming = _incoming(rt)
                    incoming.write_bytes(image)
                return runner.start(mode, size=size, image=incoming, text=text, actors=actors, attempt=attempt,
                                    fit_mode=fit_mode, keep=keep)  # fmt: skip
            finally:
                if incoming is not None:
                    incoming.unlink(missing_ok=True)

        names = tuple(runner.models_needed(mode, fit_mode, actors))
        gates = [Gate(dl.GENERATE if mode == "generate" else dl.FIT, names)] if names else []
        if download is False:
            if gates and rt.needed_offer(gates) is not None:
                return 409, {"detail": dl.OPERATIONS[gates[0].op].no, **runner.view()}
            gates = []
        try:
            if gates:
                status, body = gated(lambda: rt.models_gate(gates, download, make), lambda _: (202, {}),
                                     extra=runner.view)  # fmt: skip
                if status != 202 or "download" in body:
                    return status, {**runner.view(), **body}
            else:
                make()
        except NotFound:
            return 422, {"detail": "no such actor in the cast"}
        except StartRejected as exc:
            return 409, {"detail": words_or_raise(exc), **runner.view()}
        return 202, runner.view()

    @app.post("/api/seed/start-image")
    async def make_start_image(request: Request) -> JSONResponse:
        """Make a Fit or Generate starting image (one job at a time; the result is shown before the
        scene starts)."""
        runtime()
        parts = dict(await read_multipart(request, files={"image": 1},
                                          fields=("mode", "text", "cast", "attempt", "fit_mode", "download", "for",
                                                  "beat"),
                                          route="POST /api/seed/start-image", limit=REFERENCE_BODY_LIMIT))  # fmt: skip
        mode = _text_field(parts.get("mode", b""), "mode").strip()
        if mode not in ("fit", "generate"):
            raise HTTPException(422, "'mode' must be fit or generate")
        raw_attempt = _text_field(parts.get("attempt", b"0"), "attempt").strip()
        if not re.fullmatch(r"\d{1,4}", raw_attempt):
            raise HTTPException(422, "'attempt' must be a whole number from 0 to 9999")
        image = parts.get("image")
        if mode == "fit" and not image:
            raise HTTPException(422, "Fit needs an 'image' file")
        text = _text_field(parts["text"], "text") if "text" in parts else None
        fit_mode = None  # absent = blurred (the runner's default; older pages send none)
        if "fit_mode" in parts:
            fit_mode = _text_field(parts["fit_mode"], "fit mode").strip()
            if mode != "fit":
                raise HTTPException(422, "'fit_mode' is Fit's alone")
            if fit_mode not in ("blurred", "outpaint"):
                raise HTTPException(422, "'fit_mode' must be blurred or outpaint")
        download = _flag(parts, "download")  # W16: the answer to downloading the models it needs (absent: ask)
        purpose = _text_field(parts["for"], "for").strip() if "for" in parts else "start"
        if purpose not in ("start", "keyframe", "opening-keyframe"):
            raise HTTPException(422, "'for' must be start, keyframe or opening-keyframe")
        beat = (_text_field(parts["beat"], "beat").strip() if "beat" in parts else "") or None  # W86: its card's beat
        if beat is not None and (purpose == "start" or not re.fullmatch(r"b_[0-9a-f]{10}", beat)):
            raise HTTPException(422, "'beat' is a storyboard beat's id, for an end picture")
        status, body = await run_in_threadpool(start_image_job, mode, image or None, text,
                                               _cast_part(parts.get("cast")), int(raw_attempt), fit_mode, download,
                                               purpose, beat)  # fmt: skip
        return _json(body, status)

    @app.put("/api/seed/start-image/fit-mode")
    def set_fit_mode(body: FitModeBody) -> JSONResponse:
        """Keep the user's Fit mode (blurred sides or outpaint) for the next Fit; the view."""
        return _json(start_runner().set_fit_mode(body.mode))

    @app.post("/api/seed/start-image/cancel")
    def cancel_start_image() -> JSONResponse:
        runner = start_runner()
        if runner.cancel() is None:
            return _json({"detail": "no starting image is being made", **runner.view()}, 409)
        return _json(runner.view())

    @app.get("/api/seed/start-image/{job_id}/image.png")
    def start_image_file(job_id: str) -> Response:
        if not START_JOB_RE.match(job_id):
            raise HTTPException(404, "no such starting image")
        path = start_runner().result_file(job_id)
        if path is None:
            raise HTTPException(404, "no such starting image")
        return FileResponse(path, media_type="image/png", headers={**NO_STORE, "X-Content-Type-Options": "nosniff"})
