"""Loopback FastAPI application (S07): scene submissions, state, SSE and ranged media.

The app owns ONE :class:`~..application.runtime.SceneRuntime` for its lifetime (started in the
lifespan, closed on shutdown). The CPU director and the GPU worker stay child processes of
that runtime; this process never imports torch and never renders. Routes (architecture
"API and GPU-worker contracts"):

=======================  ================================================================
``GET /``                The app page (``web/dist`` when built, else a placeholder); sets
                         the per-launch request token cookie (:mod:`.security`).
``GET /api/health``      Liveness and version.
``POST /api/seed``       Multipart ``image`` (+ optional ``seed_prompt``; blank = literal
                         anchor; + optional ``direct`` ``true``: the seed prompt goes to LTX as
                         typed; + up to five ``reference`` images with a ``references`` JSON part
                         ``[{"label", "role"}]``, + an optional ``frame`` JSON part, the
                         dragged crop window ``{x, y, w, h}``). Starts a new scene epoch at the
                         size preference; 202.
``POST /api/seed/frame``  Multipart ``image``: where it would be cut for the next scene (around its
                         faces, else centred): the window, the faces, why. Nothing is kept.
``/api/seed/start-image``  (the Owner's requests of 2026-11-24) Fit and Generate starts:
                         ``GET`` the modes (available or why not), the running job and the latest result;
                         ``POST`` multipart ``mode`` (``fit``: + ``image`` and an optional ``fit_mode``
                         ``blurred`` (absent: blurred, made at once without a model) or ``outpaint``;
                         ``generate``: + ``text`` and an optional ``cast`` JSON list of actor ids) + ``attempt`` (0, one
                         more for each *again*): 202 with the job (409 with the reason); ``POST .../cancel``;
                         ``GET .../{job}/image.png`` the result; ``PUT .../fit-mode`` JSON ``{"mode"}`` keeps the
                         user's Fit mode (a preference; the view's ``fit_mode``: it, else outpaint when Fit's outpaint takes the
                         green path and blurred when not).
                         ``POST /api/seed`` takes ``start_image`` (a result's job id) instead of ``image``: the
                         result is the first frame and its record the scene's ``framing``.
``/api/references``      The current scene's reference images: ``GET`` the set;
                         ``POST`` multipart ``image`` + ``label`` + ``role`` adds one;
                         ``PATCH /{id}`` JSON ``{"label", "role"}``; ``PUT /{id}/image`` multipart
                         ``image`` replaces its image; ``DELETE /{id}``; ``PUT /api/references/order``
                         JSON ``{"order": [ids]}``; ``PUT /{id}/lora`` JSON ``{"lora": id | null}`` binds a
                         subject to a loaded identity LoRA; (the Owner's decision of
                         2026-11-25) a new binding only on a cast actor's slot (409 on a reference photo),
                         unbinding anywhere. A change applies from the next revision.
``POST /api/scene``      JSON ``{"instruction": "...", "direct": false}``: a continuation (kept
                         verbatim; ``direct``: sent to LTX as typed, no director); 202 with its
                         revision. Queued, not started, before A0 is ready. Directions queue first in,
                         first out (``queue_place``: its place in line); 409 when 8 already wait (the page keeps the
                         words). ``POST /api/scene/queue/remove`` JSON ``{"revision"}`` takes a waiting direction out
                         ("removed by you"; the failed direction holding the queue: the queue goes on);
                         ``POST /api/scene/queue/clear`` JSON ``{"reason": "stop"}`` clears it (the count;
                         Stop is the only reason, playback never clears the queue). ``POST /api/scene/retry``
                         JSON ``{"revision"}`` makes a failed direction again (a new revision, first in line: the one
                         holding the queue, or any failed one while nothing waits); ``GET /api/state`` ``gpu.recovery``
                         follows a GPU worker crash (restarting, ready, the re-run). W6: ``POST
                         /api/scene/start-again`` ``{}``: a scene whose opening failed starts again as a new scene
                         (same starting image, seed prompt and settings). ``GET /api/state`` ``queue``: the waiting directions in order, the
                         held one and the last clear.
``POST /api/scene/redo`` JSON ``{"slot", "instruction", "direct", "download"}``: a new take of a
                         segment of the current scene (the latest: free; an earlier one: both ends pinned);
                         ``PUT /api/scene/takes/{slot}`` JSON ``{"revision"}`` switches its active take.
``GET /api/state``       Snapshot: the scene's segments (every published action in order, with
                         its fragmented-MP4 stream), the head bundle's URLs, preview, phase,
                         pending work, recent directions, preferences and the startup recovery
                         report (S10: after a restart the scene is playable again as it was).
``GET /api/events``      SSE of the ordered state log (:mod:`.events`); no media bytes.
``PATCH /api/preferences`` Render size (``recipe.SIZES``) for the NEXT new scene (a running
                         scene keeps its size); persisted in SQLite, restored at the next launch.
``GET /api/settings``    The editable prompts (text, shipped default, edited or not) and the
                         size choices with their measured action time.
``PUT /api/settings/prompts/{id}``  ``{"text": ...}``: save an edit (validated); it applies at
                         the next direction. ``POST .../{id}/restore``: back to the shipped default.
``GET /api/settings/models`` Settings > Models in use (the Owner's requests of 2026-11-24): every model
                         component's file or folder (relative to the clone), its source, loaded vs planned (the GPU
                         worker's report), refusal and fallback reasons, "move to" flags and the pickers.
``PUT /api/settings/model-pick`` ``{"key": str, "choice": str | null}``: pick one candidate of a slot (null: back to
                         the first found); persisted; a video pick applies at the next scene, an image pick at the
                         next image job, the director's at the next launch. 409 with the reason for a key or
                         choice that is not offered.
``PUT /api/settings/lora-strength`` ``{"key": str, "value": number | null}``: a LoRA's strength set in the app
                         (``lora-strength:<model>:<name>``, ``actor-strength:<actor id>``; null: Reset, the LoRA's
                         file or the default applies), a number from -10 to 10 kept to 3 decimals (W12b); a video
                         LoRA's applies from the next segment (the video model reloads), an image LoRA's at the next
                         image job. 422 with the reason for a value outside -10..10 (never clamped) or not a number,
                         409 for a key that names no LoRA.
``PUT /api/settings/split-directions`` ``{"enabled": bool}``: split director-on directions into parts
                         , persisted, applied from the next direction. ``GET /api/state`` ``split`` and every
                         revision's ``part`` (the direction it belongs to, its index and count) and ``length``
                         (its predicted and chosen length, or why it fell back to the longest).
``PUT /api/settings/segment-length`` ``{"longest_s": 2..20, "predict": bool}`` (either or both): the longest
                         segment in whole seconds (20 by default) and whether each segment's length is predicted
                         from its prompt (on by default; off: every segment is the longest); persisted, applied from
                         the next segment. ``GET /api/settings`` ``segment_length``.
``/api/keyframes/...``   (post-S13 W41, ``routes_keyframes.py``) end keyframes: made by an image-model edit,
                         Generate, an upload, a frame of a segment or of a video-model preview; ``POST /api/scene``
                         ``"keyframe"`` and ``POST /api/seed`` ``keyframe`` send one with the words. Each revision's
                         ``keyframe``: what its render did with it (its thumbnail). ``hold`` (H1, superseded) is read
                         for an earlier build's revisions only. ``GET /api/state`` ``gpu``: what the GPU lane does
                         ahead (``indicator``: loading_image_model | restarting | null, its words, the bundle the
                         worker serves and the last early action).
``/api/storyboard...``   (post-S13 W42, ``routes_storyboard.py``) storyboards: the next new scene's and the current
                         scene's planned beats (words + optional end keyframe), Render all / Render from here into the
                         direction queue; the new scene's Render all is ``POST /api/seed`` ``storyboard=new``.
                         ``GET/PUT /api/settings/tips``: Settings > General "Show tips".
``POST /api/playback``   Browser lease heartbeat/release (:mod:`..media.leases`), journaled
                         in SQLite by the runtime; the S12 reclaimer never retires leased media.
``GET /media/{id}/{tag}/{file}`` Published bundle files (manifest-listed names only) and the
                         normalized upload (``upload_<hex>/image.png``); HTTP ranges, SHA-256 ETag.
                         ``tag`` is the file's content tag (:mod:`..media.cache_policy`, the first 16
                         hex digits of its SHA-256; ``action.fmp4``: of ``action.mp4``), the only URL shape the views
                         hand out, served ``immutable`` and only while the file has that hash (else 404). The old
                         ``/media/{id}/{file}`` still answers, ``no-cache`` (its ids restart after a reset).
                         ``action.fmp4`` is the bundle's action remuxed for the player's gapless buffer
                         (:mod:`..media.stream`).
``/api/cast``             The cast: ``GET`` every actor with its photos, boxes, crops,
                         captions and caption progress; ``POST /api/cast/actors`` ``{"name"}``; ``PATCH
                         /api/cast/actors/{id}`` ``{"name", "trigger", "lora", "lora_training"}``; ``DELETE``
                         it; ``POST /api/cast/actors/{id}/photos`` multipart ``image``; ``PUT
                         /api/cast/photos/{id}/box`` ``{"face" | "box", "framing", "orientation"}``; ``PATCH
                         /api/cast/photos/{id}`` ``{"caption", "view"}``; ``POST .../caption`` redrafts;
                         ``DELETE`` a photo. ``GET /cast/{actor}/{file}`` serves a photo or crop.
                         ``POST /api/cast/actors/{id}/train`` trains the actor's identity LoRA (one job at a
                         time; 409 with the reason when it cannot start), ``POST /api/cast/training/cancel``
                         cancels it; ``GET /api/cast`` carries ``training`` (the running job, each actor's
                         last job) and each actor's ``training_set`` (photos ready / needed), and
                         each actor's ``training_result`` (the loss, the samples, the with/without pair of its
                         bound trained LoRA); ``GET /training/results/{lora}/{file}`` serves those samples.
                         ``PUT /api/cast/training/backgrounds`` ``{"mode": "keep" | "grey" |
                         "varied" | "mask" | "face"}`` sets what trainings do with the photos' backgrounds
                         (``training.backgrounds``; ``mask``: the loss counts the person only; ``face``: only the
                         person's face and hair, ``training.face_plans`` lists each actor's photos it leaves out);
                         ``GET /training/jobs/{job}/prepared/{file}`` serves a job's prepared images (the photos
                         as they were trained).
                         ``PUT /api/cast/generate-photos`` ``{"mode": "original" | "cutout"}``: whether Generate
                         sends the actors' photos as they are or cut out; ``GET /api/cast`` carries
                         ``generate_photos`` (the setting, its choices, whether BiRefNet is installed). (Post-S13 W37
                         removed the reference sheet maker's routes.)
                         ``POST /api/references/actor`` ``{"actor"}`` fills a subject of the current scene from
                         an actor; ``POST /api/seed`` takes a ``cast`` part (a JSON list of actor ids).
                         ``PUT /api/cast/actors/{id}/lora-reference`` ``{"photo_id"}`` makes a cropped
                         photo the reference image of the actor's LoRA; each actor carries ``lora_reference``,
                         ``scene_image`` and ``can_join``; ``GET /lora-references/{lora}/{file}`` serves the image;
                         ``GET /api/cast`` carries ``orphan_loras`` (trained LoRAs no actor is bound to) and
                         ``POST /api/cast/loras/{lora}/restore`` recreates the actor of one.
``GET /api/scenes``      The timeline: every scene epoch, newest first (words, starting image,
                         playable and missing segments, duration); ``GET /api/scenes/{epoch}`` one scene's
                         segments (as the player loads them), missing segments and history; ``GET /api/history``
                         every scene's history. Another scene is watched in the player. W83: GET and POST
                         ``/api/scenes/{epoch}/continue`` say what continuing it would do, and do it.
``POST /api/scenes/{epoch}/export``  Join a scene into one temporary MP4 exactly as the player joins it
                         (:mod:`..media.export`); ``GET /api/exports/{id}`` follows it (expected and verified frames,
                         missing segments); ``GET /api/exports/{id}/file`` downloads it, after which it is removed.
``GET /api/scene-context``, ``GET /api/director/context``, ``GET /api/director/status``
                         Bounded diagnostics; requested and observed stay separate.
=======================  ================================================================

Submissions accept an ``Idempotency-Key`` header: a repeat with the same key and the same
request returns the first (successful) response without creating another revision.
"""

from __future__ import annotations

import os
import secrets
import threading
import uuid
from collections.abc import Callable, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import anyio
import anyio.to_thread
import uvicorn
from fastapi import FastAPI, HTTPException
from starlette.staticfiles import StaticFiles

from i_am_the_director_now import __version__
from i_am_the_director_now.media.export import (
    EXPORT_DIR,
    LEASE_TTL_S as EXPORT_LEASE_TTL_S,
    ExportClip,
    ExportError,
    ExportJobs,
    join_clips,
)
from i_am_the_director_now.safe_paths import inside
from i_am_the_director_now.server import (
    refusals,
    routes_cast,
    routes_diagnostics,
    routes_downloads,
    routes_keyframes,
    routes_media,
    routes_page,
    routes_queue,
    routes_references,
    routes_scene,
    routes_seed,
    routes_settings,
    routes_storage,
    routes_storyboard,
    routes_timeline,
)
from i_am_the_director_now.server.bodies import (
    ActorBody,
    ActorEdit,
    ActorReferenceBody,
    BackgroundsBody,
    BoxBody,
    DeleteBody,
    FitModeBody,
    LoraReferenceBody,
    LoraStrengthBody,
    ModelPickBody,
    PhotoEdit,
    PlaybackBody,
    PreferencesPatch,
    PromptBody,
    QueueClearBody,
    QueueRemoveBody,
    RedoBody,
    ReferenceEdit,
    ReferenceLora,
    ReferenceOrder,
    RetryBody,
    SceneBody,
    SplitBody,
    StartDiscardBody,
    StorageCleanBody,
    TakeBody,
)
from i_am_the_director_now.server.events import HEARTBEAT_S
from i_am_the_director_now.server.forms import (
    JSON_BODY_LIMIT,
    PROMPT_BODY_LIMIT,
    REFERENCE_BODY_LIMIT,
    SEED_BODY_LIMIT,
    SEED_PROMPT_MAX_BYTES,
    START_JOB_RE,
    FormReference,
    body_limit,
    read_multipart,
    read_reference_form,
    read_seed_form,
)
from i_am_the_director_now.server.idempotency import IDEMPOTENCY_CACHE, IDEMPOTENCY_HEADER, Idempotency
from i_am_the_director_now.server.media_library import (
    ACTION_FILE,
    CONTENT_TYPES,
    MANIFEST_CACHE,
    UPLOAD_FILE,
    MediaLibrary,
    ResolvedMedia,
    media_url,
)
from i_am_the_director_now.server.routes_common import NO_STORE, PROFILES, RouteContext
from i_am_the_director_now.server.routes_page import FAVICON_FILE
from i_am_the_director_now.server.routes_scene import RECENT_REVISIONS
from i_am_the_director_now.server.routes_timeline import HISTORY_LIMIT
from i_am_the_director_now.server.security import LoopbackGuard, new_launch_token, page_headers
from i_am_the_director_now.server.views import (
    active_takes,
    context_health,
    director_context_view,
    gpu_view,
    identity_loras,
    length_view,
    queue_view,
    references_view,
    scene_context_view,
    keyframes_view,
    scene_media,
    scene_model_view,
    scene_models_of,
    scene_summary,
    split_view,
    start_summary,
)
from i_am_the_director_now.settings import Settings

# The app's parts live in the modules beside this one (request forms and bodies, the media library,
# idempotency, the JSON views and the routes_* modules); the names other code imports from here stay importable.


# --- application -------------------------------------------------------------------------


RuntimeFactory = Callable[[Settings], Any]


def _export_jobs(rt: Any, join: Callable[[Sequence[ExportClip], Path], Any] | None) -> ExportJobs:
    """The scene exports: files under the media root's ``exports/``, clips held by playback leases."""
    if join is None:
        tools = rt.media.tools

        def join(clips: Sequence[ExportClip], output: Path) -> Any:
            if tools is None:
                raise ExportError("FFmpeg is not available to this app, so scenes cannot be exported.")
            return join_clips(tools, clips, output)

    return ExportJobs(
        Path(rt.media.published_root).parent / EXPORT_DIR,
        join,
        hold=lambda holder, media: rt.playback_heartbeat(holder, list(media), EXPORT_LEASE_TTL_S),
        release=lambda holder: rt.playback_release(holder),
    )


def default_runtime_factory(settings: Settings) -> Any:
    from i_am_the_director_now.application.runtime import start_scene_runtime

    return start_scene_runtime(settings)


class PageFiles(StaticFiles):
    """The built page's files. Starlette resolves a requested path, which asks Windows about it, before it checks that
    the path is inside the folder; here the text is checked first."""

    def lookup_path(self, path: str) -> tuple[str, os.stat_result | None]:
        if self.directory is None or inside(self.directory, *path.split(os.sep)) is None:
            return "", None
        return super().lookup_path(path)

    def file_response(self, full_path: Any, stat_result: os.stat_result, scope: Any, status_code: int = 200) -> Any:
        """A file of the page; the page itself (``/index.html``) with the headers ``GET /`` sends it with."""
        response = super().file_response(full_path, stat_result, scope, status_code)
        if str(full_path).lower().endswith(".html"):
            response.headers.update(page_headers())
        return response


def create_app(
    settings: Settings,
    *,
    runtime_factory: RuntimeFactory = default_runtime_factory,
    web_dist: Path | None = None,
    heartbeat_s: float = HEARTBEAT_S,
    token: str | None = None,
    export_join: Callable[[Sequence[ExportClip], Path], Any] | None = None,
) -> FastAPI:
    """Build the app; the runtime starts in the lifespan (``runtime_factory(settings)``).

    ``export_join`` replaces the FFmpeg join of a scene export (tests); by default it is
    :func:`..media.export.join_clips` with the runtime's FFmpeg tools.
    """
    token = token or new_launch_token()
    stream = secrets.token_hex(4)  # this launch's SSE id namespace
    dist = Path(web_dist) if web_dist is not None else settings.repo_root / "web" / "dist"
    index_file = dist / "index.html"
    idempotency = Idempotency()
    preferences_lock = threading.Lock()
    default_profile = next(p for p in PROFILES if p["default"])
    preferences: dict[str, int] = {k: default_profile[k] for k in ("width", "height", "fps")}
    holder: dict[str, Any] = {}

    supported = [{k: p[k] for k in ("width", "height", "fps")} for p in PROFILES]

    @asynccontextmanager
    async def lifespan(app: FastAPI):  # noqa: ANN202 - FastAPI lifespan protocol
        holder["stopping"] = anyio.Event()  # set by end_event_streams when the server shuts down
        runtime = await anyio.to_thread.run_sync(runtime_factory, settings)
        holder["runtime"] = runtime
        holder["library"] = MediaLibrary(runtime.media.uploads_root, runtime.media.published_root,
                                         runtime.media_hidden, runtime.scene_media_ids)  # fmt: skip
        stored = await anyio.to_thread.run_sync(runtime.load_preferences)
        restored = {**preferences, **{k: v for k, v in stored.items() if k in preferences}}
        if restored in supported:  # a stored profile that is no longer validated is ignored
            with preferences_lock:
                preferences.update(restored)
        app.state.runtime = runtime
        app.state.leases = runtime.leases
        holder["exports"] = app.state.exports = _export_jobs(runtime, export_join)
        try:
            yield
        finally:
            holder["exports"].close()
            await anyio.to_thread.run_sync(runtime.close)

    app = FastAPI(
        title="I Am the Director Now", version=__version__, docs_url=None, redoc_url=None, openapi_url=None,
        lifespan=lifespan,
    )  # fmt: skip
    app.state.settings = settings
    app.state.stream = stream

    def end_streams() -> None:
        stopping = holder.get("stopping")
        if stopping is not None:
            stopping.set()

    app.state.end_event_streams = end_streams
    app.add_middleware(LoopbackGuard, port=settings.port, token=token, body_limit=body_limit)

    def runtime() -> Any:
        rt = holder.get("runtime")
        if rt is None or rt.closed:
            raise HTTPException(503, "the scene runtime is not running")
        return rt

    def library() -> MediaLibrary:
        runtime()
        return holder["library"]

    def _incoming(rt: Any) -> Path:
        return rt.media.uploads_root / f"incoming_{uuid.uuid4().hex}.bin"

    refusals.register(app)
    context = RouteContext(
        settings=settings, token=token, stream=stream, index_file=index_file, heartbeat_s=heartbeat_s,
        idempotency=idempotency, preferences_lock=preferences_lock, preferences=preferences,
        supported=supported, holder=holder, runtime=runtime, library=library, incoming=_incoming,
    )
    routes_page.register(app, context)
    routes_seed.register(app, context)
    routes_keyframes.register(app, context)
    routes_storyboard.register(app, context)
    routes_queue.register(app, context)
    routes_storage.register(app, context)
    routes_scene.register(app, context)
    routes_page.register_rules(app, context)
    routes_references.register(app, context)
    routes_cast.register(app, context)
    routes_settings.register(app, context)
    routes_media.register_playback(app, context)
    routes_timeline.register(app, context)
    routes_media.register(app, context)
    routes_diagnostics.register(app, context)
    routes_downloads.register(app, context)

    if dist.is_dir():
        app.mount("/", PageFiles(directory=dist), name="web")
    return app


def end_event_streams(app: Any) -> None:
    """End every open ``GET /api/events`` stream now (each sends a final ``closed`` event).

    Call it on the event loop when the server begins to shut down: the streams would otherwise
    only end when the runtime closes, which the lifespan does after the connections drained.
    """
    end = getattr(getattr(app, "state", None), "end_event_streams", None)
    if end is not None:
        end()


class AppServer(uvicorn.Server):
    """uvicorn's server that ends the open event streams as soon as its shutdown begins.

    Without this, Ctrl+C with a page open waits ``timeout_graceful_shutdown`` for the SSE stream,
    then cancels it ("Cancel 1 running task(s)" and a ``CancelledError`` traceback).
    """

    async def shutdown(self, sockets: Any = None) -> None:
        end_event_streams(self.config.app)
        await super().shutdown(sockets=sockets)


class LoggedOnce:
    """The app as the server runs it. Starlette answers a defect with the app's 500, whose log line holds the whole
    error (``refusals``), and then raises that error again so that a server can log it: uvicorn would log the same
    traceback a second time ("Exception in ASGI application"). That one error ends here; any other is raised as
    before."""

    def __init__(self, app: FastAPI) -> None:
        self.app = app

    @property
    def state(self) -> Any:  # what :func:`end_event_streams` reads
        return self.app.state

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        try:
            await self.app(scope, receive, send)
        except Exception as exc:
            if scope.get(refusals.LOGGED) is not exc:
                raise


def uvicorn_config(settings: Settings) -> uvicorn.Config:
    """Server configuration; the bind host is always the IPv4 loopback address.

    The GPU worker is not started with the app (post-S13 W18): the first operation that needs the video model starts
    it. Run it with :class:`AppServer`, which ends the open event streams
    when shutdown begins; ``timeout_graceful_shutdown`` only bounds a request that still hangs.
    """
    return uvicorn.Config(
        LoggedOnce(create_app(settings, runtime_factory=default_runtime_factory)),
        host=settings.host,
        port=settings.port,
        log_level="info",
        proxy_headers=False,
        server_header=False,
        timeout_graceful_shutdown=3,
    )
