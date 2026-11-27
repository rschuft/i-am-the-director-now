"""Loopback FastAPI application (S07): scene submissions, state, SSE and ranged media.

The app owns ONE :class:`~..domain.runtime.SceneRuntime` for its lifetime (started in the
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
                         ``[{"label", "role"}]``, post-S13 I4; + an optional ``frame`` JSON part, the
                         dragged crop window ``{x, y, w, h}``, post-S13 U4). Starts a new scene epoch at the
                         size preference; 202.
``POST /api/seed/frame``  Multipart ``image``: where it would be cut for the next scene (around its
                         faces, else centred; post-S13 U4): the window, the faces, why. Nothing is kept.
``/api/seed/start-image``  (post-S13 S1, the Owner's requests of 2026-11-24) Fit and Generate starts:
                         ``GET`` the modes (available or why not), the running job and the latest result;
                         ``POST`` multipart ``mode`` (``fit``: + ``image`` and, post-S13 F2, an optional ``fit_mode``
                         ``blurred`` (absent: blurred, made at once without a model) or ``outpaint``;
                         ``generate``: + ``text`` and an optional ``cast`` JSON list of actor ids) + ``attempt`` (0, one
                         more for each *again*): 202 with the job (409 with the reason); ``POST .../cancel``;
                         ``GET .../{job}/image.png`` the result; ``PUT .../fit-mode`` JSON ``{"mode"}`` keeps the
                         Owner's Fit mode (a preference; the view's ``fit_mode``: it, else outpaint when Fit's outpaint takes the
                         green path and blurred when not, post-S13 F4).
                         ``POST /api/seed`` takes ``start_image`` (a result's job id) instead of ``image``: the
                         result is the first frame and its record the scene's ``framing``.
``/api/references``      The current scene's reference images (post-S13 I4): ``GET`` the set;
                         ``POST`` multipart ``image`` + ``label`` + ``role`` adds one;
                         ``PATCH /{id}`` JSON ``{"label", "role"}``; ``PUT /{id}/image`` multipart
                         ``image`` replaces its image; ``DELETE /{id}``; ``PUT /api/references/order``
                         JSON ``{"order": [ids]}``; ``PUT /{id}/lora`` JSON ``{"lora": id | null}`` binds a
                         subject to a loaded identity LoRA (post-S13 I6); since R1 (the Owner's decision of
                         2026-11-25) a new binding only on a cast actor's slot (409 on a reference photo),
                         unbinding anywhere. A change applies from the next revision.
``POST /api/scene``      JSON ``{"instruction": "...", "direct": false}``: a continuation (kept
                         verbatim; ``direct``: sent to LTX as typed, no director); 202 with its
                         revision. Queued, not started, before A0 is ready. Post-S13 W2: directions queue first in,
                         first out (``queue_place``: its place in line); 409 when 8 already wait (the page keeps the
                         words). ``POST /api/scene/queue/remove`` JSON ``{"revision"}`` takes a waiting direction out
                         ("removed by you"; the failed direction holding the queue: the queue goes on);
                         ``POST /api/scene/queue/clear`` JSON ``{"reason": "stop"}`` clears it (the count; post-S13 W3:
                         Stop is the only reason, playback never clears the queue). Post-S13 W3: ``POST /api/scene/retry``
                         JSON ``{"revision"}`` makes a failed direction again (a new revision, first in line: the one
                         holding the queue, or any failed one while nothing waits); ``GET /api/state`` ``gpu.recovery``
                         follows a GPU worker crash (restarting, loading, the re-run). W6: ``POST
                         /api/scene/start-again`` ``{}``: a scene whose opening failed starts again as a new scene
                         (same starting image, seed prompt and settings). ``GET /api/state`` ``queue``: the waiting directions in order, the
                         held one and the last clear.
``POST /api/scene/redo``  (post-S13 R1) JSON ``{"slot", "instruction", "direct", "hold"}``: a new take of a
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
                         size choices with their measured action time (post-S13 D-ui).
``PUT /api/settings/prompts/{id}``  ``{"text": ...}``: save an edit (validated); it applies at
                         the next direction. ``POST .../{id}/restore``: back to the shipped default.
``PUT /api/settings/identity-hold`` ``{"enabled": bool}``: identity hold (post-S13 I5), persisted,
                         applied from the next segment; 409 with the plain reason when no usable
                         reference adapter is loaded.
``PUT /api/settings/tone-hold`` ``{"enabled": bool}``: hold opening look (post-S13 T1), persisted, applied
                         from the next segment (no reload).
``GET /api/settings/models`` Settings > Models in use (post-S13 U5, the Owner's requests of 2026-11-24): every model
                         component's file or folder (relative to the clone), its source, loaded vs planned (the GPU
                         worker's report), refusal and fallback reasons, "move to" flags and the pickers.
``PUT /api/settings/model-pick`` ``{"key": str, "choice": str | null}``: pick one candidate of a slot (null: back to
                         the first found); persisted; a video pick applies at the next scene, an image pick at the
                         next reference sheet, the director's at the next launch. 409 with the reason for a key or
                         choice that is not offered.
``PUT /api/settings/split-directions`` ``{"enabled": bool}``: split director-on directions into parts (post-S13
                         D6), persisted, applied from the next direction. ``GET /api/state`` ``split`` and every
                         revision's ``part`` (the direction it belongs to, its index and count) and ``length``
                         (its predicted and chosen length, or why it fell back to 10 s).
``PUT /api/scene/hold``  ``{"enabled": bool}``: the current scene's "Hold" switch (post-S13 H1, experimental,
                         off by default; persisted with the scene). ``POST /api/scene`` may carry ``"hold"``
                         (the direction's toggle; absent: the switch decides) and ``POST /api/seed`` a ``hold``
                         field (the new scene's switch). ``GET /api/state`` ``hold``: the switch and the image
                         model; each revision's ``hold``: what its render did (held, or released and why).
``PUT /api/next-scene``  ``{"preparing": bool, "hold": bool}`` (post-S13 W1): the page opened (``preparing``) or
                         closed the starting-image panel and its Hold choice: while it is open the idle GPU worker
                         switches early to the next scene's bundle (and klein loads early for a held new scene);
                         closed without starting, the current scene's bundle again. ``GET /api/state`` ``gpu``: what
                         the GPU lane does ahead (``indicator``: warming_up | switching | loading_image_model | null,
                         its words, the worker's warm-up and the last early action).
``POST /api/playback``   Browser lease heartbeat/release (:mod:`..media.leases`), journaled
                         in SQLite by the runtime; the S12 reclaimer never retires leased media.
``GET /media/{id}/{tag}/{file}`` Published bundle files (manifest-listed names only) and the
                         normalized upload (``upload_<hex>/image.png``); HTTP ranges, SHA-256 ETag.
                         Post-S13 MC1: ``tag`` is the file's content tag (:mod:`..media.cache_policy`, the first 16
                         hex digits of its SHA-256; ``action.fmp4``: of ``action.mp4``), the only URL shape the views
                         hand out, served ``immutable`` and only while the file has that hash (else 404). The old
                         ``/media/{id}/{file}`` still answers, ``no-cache`` (its ids restart after a reset).
                         ``action.fmp4`` is the bundle's action remuxed for the player's gapless buffer
                         (:mod:`..media.stream`).
``/api/cast``             The cast (post-S13 L1a): ``GET`` every actor with its photos, boxes, crops,
                         captions and caption progress; ``POST /api/cast/actors`` ``{"name"}``; ``PATCH
                         /api/cast/actors/{id}`` ``{"name", "trigger", "lora", "lora_training"}``; ``DELETE``
                         it; ``POST /api/cast/actors/{id}/photos`` multipart ``image``; ``PUT
                         /api/cast/photos/{id}/box`` ``{"face" | "box", "framing", "orientation"}``; ``PATCH
                         /api/cast/photos/{id}`` ``{"caption", "view"}``; ``POST .../caption`` redrafts;
                         ``DELETE`` a photo. ``GET /cast/{actor}/{file}`` serves a photo or crop. Post-S13 L1b:
                         ``POST /api/cast/actors/{id}/train`` trains the actor's identity LoRA (one job at a
                         time; 409 with the reason when it cannot start), ``POST /api/cast/training/cancel``
                         cancels it; ``GET /api/cast`` carries ``training`` (the running job, each actor's
                         last job) and each actor's ``training_set`` (photos ready / needed). Post-S13 C2a:
                         each actor's ``training_result`` (the loss, the samples, the with/without pair of its
                         bound trained LoRA); ``GET /training/results/{lora}/{file}`` serves those samples.
                         Post-S13 C2c: ``PUT /api/cast/training/backgrounds`` ``{"mode": "keep" | "grey" |
                         "varied" | "mask"}`` sets what trainings do with the photos' backgrounds
                         (``training.backgrounds``; post-S13 C2d ``mask``: the loss counts the person only);
                         ``GET /training/jobs/{job}/prepared/{file}`` serves a job's prepared images (the photos
                         as they were trained).
                         Post-S13 L1c: ``POST /api/cast/actors/{id}/sheet`` makes the actor's reference sheet
                         (post-S13 C2g: ``{"outfit": text}`` dresses every view in that outfit; blank keeps the
                         photos' clothes; a redo keeps its view's outfit)
                         with the local image model (every view; one job at a time, never beside a training; 409
                         with the reason), ``POST .../sheet/views/{kind}/redo`` renders one view again
                         (post-S13 C2b: optionally from the photos the user picked, ``{"face", "outfit"}``),
                         ``POST .../sheet/views/{kind}/use`` uses it (all five used: the sheet is accepted),
                         ``POST .../sheet/use-all`` uses every view at once,
                         ``POST /api/cast/sheets/cancel`` cancels; ``GET /api/cast`` carries ``sheets`` (the job,
                         the image model or where to put one) and each actor's ``sheet`` (views, card).
                         ``POST /api/references/actor`` ``{"actor"}`` fills a subject of the current scene from
                         an actor; ``POST /api/seed`` takes a ``cast`` part (a JSON list of actor ids).
                         Post-S13 P3: ``PUT /api/cast/actors/{id}/lora-reference`` ``{"photo_id"}`` makes a cropped
                         photo the reference image of the actor's LoRA; each actor carries ``lora_reference``,
                         ``scene_image`` and ``can_join``; ``GET /lora-references/{lora}/{file}`` serves the image;
                         ``GET /api/cast`` carries ``orphan_loras`` (trained LoRAs no actor is bound to) and
                         ``POST /api/cast/loras/{lora}/restore`` recreates the actor of one.
``GET /api/scenes``      The timeline (post-S13 D7): every scene epoch, newest first (words, starting image,
                         playable and missing segments, duration); ``GET /api/scenes/{epoch}`` one scene's
                         segments (as the player loads them), missing segments and history; ``GET /api/history``
                         every scene's history. Earlier scenes are view-only (watched and exported, never continued).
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

import functools
import hashlib
import json
import math
import os
import re
import secrets
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal

import anyio
import anyio.to_thread
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictStr
from python_multipart.exceptions import MultipartParseError
from python_multipart.multipart import MultipartParser, parse_options_header
from starlette.background import BackgroundTask
from starlette.concurrency import run_in_threadpool
from starlette.staticfiles import StaticFiles

from i_am_the_director_now import __version__
import i_am_the_director_now.domain.end_hold as end_hold
import i_am_the_director_now.domain.references as refs
import i_am_the_director_now.domain.scene_model as scene_models
import i_am_the_director_now.domain.takes as takes
from i_am_the_director_now.domain.coordinator import MAX_TEXT_CHARS, MAX_WAITING_DIRECTIONS, SubmissionRejected
from i_am_the_director_now.domain.runtime import UPLOAD_ID_RE, ReferenceUpload
from i_am_the_director_now.domain.types import (
    TERMINAL_PHASES,
    IdentityLora,
    ReferenceImage,
    SceneSnapshot,
    SessionRecord,
    StateEvent,
    UploadRef,
)
from i_am_the_director_now.inference import recipe
from i_am_the_director_now.media.anchors import (
    MAX_REFERENCE_SIDE,
    MAX_UPLOAD_BYTES,
    MAX_UPLOAD_PIXELS,
    AnchorError,
    sha256_file,
)
from i_am_the_director_now.media import cache_policy
from i_am_the_director_now.media.bundle import BundleError, read_published_bundle
from i_am_the_director_now.media.export import (
    EXPORT_DIR,
    LEASE_TTL_S as EXPORT_LEASE_TTL_S,
    ExportBusy,
    ExportClip,
    ExportError,
    ExportJobs,
    MissingClip,
    join_clips,
)
from i_am_the_director_now.media.ffmpeg import FFmpegError
from i_am_the_director_now.media.leases import DEFAULT_TTL_S, MAX_MEDIA_PER_HOLDER
from i_am_the_director_now.media.stream import STREAM_FILE, fragmented_mp4
from i_am_the_director_now.server.events import HEARTBEAT_S, StaleResumePoint, event_stream, parse_resume_point
from i_am_the_director_now.server.security import LoopbackGuard, new_launch_token, token_cookie_header
from i_am_the_director_now.settings import Settings
from i_am_the_director_now.steering import scene_context as ctx_limits
from i_am_the_director_now.steering.prompt_loader import PromptRejected

_PLACEHOLDER_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>I Am the Director Now</title></head>
<body><h1>I Am the Director Now</h1><p>Placeholder loopback application: the player
(web/dist) is not built yet. The API is available under /api/.</p></body></html>
"""
FAVICON_FILE = Path(__file__).with_name("favicon.svg")  # W4: served as /favicon.ico and /favicon.svg

JSON_BODY_LIMIT = 64 << 10
PROMPT_BODY_LIMIT = 256 << 10  # a 12000-character prompt, JSON-escaped (\uXXXX) at worst 6 bytes a character
# The image, up to five reference images (post-S13 I4), multipart framing, the prompt and the labels.
SEED_BODY_LIMIT = (1 + refs.MAX_REFERENCES) * MAX_UPLOAD_BYTES + (256 << 10)
REFERENCE_BODY_LIMIT = MAX_UPLOAD_BYTES + (64 << 10)  # one reference image, its label and role
SEED_PROMPT_MAX_BYTES = MAX_TEXT_CHARS * 4
RECENT_REVISIONS = 16
HISTORY_LIMIT = 500  # post-S13 D7: the newest revisions of every scene (History, all scenes)
MANIFEST_CACHE = 256
IDEMPOTENCY_CACHE = 256
IDEMPOTENCY_HEADER = "Idempotency-Key"
_KEY_RE = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")
_BUNDLE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")  # media.bundle publish rule
_FILE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
UPLOAD_FILE = "image.png"
ACTION_FILE = "action.mp4"
CONTENT_TYPES = {".mp4": "video/mp4", ".png": "image/png"}
NO_STORE = {"Cache-Control": "no-store"}

# The validated render profiles, one per size (post-S13 D-ui; R1 had exactly one). A preference is
# one of these, never free-form; ``action_s`` is the measured warm action render time on the target
# PC (recipe.MEASURED_ACTION_S, docs/build-provenance.md D5d), for a ``action_frames`` (12 s) segment.
# Post-S13 D6: segments are 2-10 s long; ``action_s_per_10s`` scales that time to a 10 s part by its frame count
# (an estimate the page labels as such; the real time of each part is in its record).
PROFILES: tuple[dict[str, Any], ...] = tuple(
    {
        "width": w,
        "height": h,
        "fps": recipe.FPS,
        "action_frames": recipe.SEGMENT_FRAMES,
        "action_s": recipe.MEASURED_ACTION_S[(w, h)],
        "action_s_per_10s": round(recipe.MEASURED_ACTION_S[(w, h)] * recipe.render_frames(
            prefix=True, output_frames=recipe.LENGTH_FALLBACK_FRAMES) / recipe.CONTINUATION_RENDER_FRAMES),
        "default": (w, h) == recipe.DEFAULT_SIZE,
    }
    for w, h in recipe.SIZES
)
_SETTINGS_PROMPT_RE = re.compile(r"^/api/settings/prompts/[a-z_]{1,64}$")
_REFERENCE_IMAGE_RE = re.compile(r"^/api/references(?:/upload_[0-9a-f]{16}/image)?$")
_CAST_PHOTO_RE = re.compile(r"^/api/cast/actors/actor_[0-9a-f]{16}/photos$")
START_JOB_RE = re.compile(r"^start_[0-9a-f]{16}$")  # post-S13 S1: a starting image's job id


def body_limit(path: str) -> int:
    if path == "/api/seed":
        return SEED_BODY_LIMIT
    if _REFERENCE_IMAGE_RE.match(path) or _CAST_PHOTO_RE.match(path) or path in ("/api/seed/frame",
                                                                                  "/api/seed/start-image"):  # one image
        return REFERENCE_BODY_LIMIT
    return PROMPT_BODY_LIMIT if _SETTINGS_PROMPT_RE.match(path) else JSON_BODY_LIMIT


def _json(body: Any, status: int = 200, headers: dict[str, str] | None = None) -> JSONResponse:
    return JSONResponse(body, status_code=status, headers={**NO_STORE, **(headers or {})})


def media_url(media_id: str, file_name: str, sha256: str) -> str:
    """The URL of a media file whose bytes have the SHA-256 ``sha256`` (post-S13 MC1: it carries their content tag;
    ``action.fmp4``: the tag of ``action.mp4``, the bytes it is remuxed from)."""
    return f"/media/{media_id}/{cache_policy.tag(sha256)}/{file_name}"


# --- media resolution --------------------------------------------------------------------


@dataclass(frozen=True)
class ResolvedMedia:
    path: Path
    sha256: str
    content_type: str


class MediaLibrary:
    """Resolves ``/media/{id}/{file}`` by id: published bundles and normalized uploads only.

    A bundle is served only after its ready manifest and every listed file verify
    (:func:`read_published_bundle`, once per bundle; published bundles are immutable), and
    only the file names that manifest lists. An upload id is ``upload_<16 hex>`` with the
    single file :data:`UPLOAD_FILE`. Anything else - other names, traversal, ids of staging
    directories - does not resolve.
    """

    def __init__(
        self, uploads_root: Path, published_root: Path, hidden: Callable[[str], bool] = lambda _: False
    ) -> None:
        self.uploads_root = Path(uploads_root)
        self.published_root = Path(published_root)
        self.hidden = hidden  # S12: media the reclaimer retired never resolve, even mid-removal
        self._lock = threading.Lock()
        self._manifests: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._upload_sha: OrderedDict[str, str] = OrderedDict()
        self._timing: OrderedDict[str, tuple[int, int]] = OrderedDict()

    def manifest(self, bundle_id: str) -> dict[str, Any] | None:
        if not _BUNDLE_ID_RE.match(bundle_id) or UPLOAD_ID_RE.match(bundle_id):
            return None
        with self._lock:
            cached = self._manifests.get(bundle_id)
        directory = self.published_root / bundle_id
        if cached is not None:
            return cached if directory.is_dir() else self._forget(bundle_id)
        if not directory.is_dir():
            return None
        try:
            manifest = read_published_bundle(directory)
        except BundleError:
            return None
        with self._lock:
            self._manifests[bundle_id] = manifest
            while len(self._manifests) > MANIFEST_CACHE:
                self._manifests.popitem(last=False)
        return manifest

    def _forget(self, bundle_id: str) -> None:
        with self._lock:
            self._manifests.pop(bundle_id, None)
        return None

    def resolve(self, media_id: str, file_name: str) -> ResolvedMedia | None:
        if not _FILE_RE.match(file_name) or self.hidden(media_id):
            return None
        if UPLOAD_ID_RE.match(media_id):
            return self._resolve_upload(media_id, file_name)
        manifest = self.manifest(media_id)
        if manifest is None:
            return None
        record = manifest["files"].get(file_name)
        if record is None:
            return None
        root = self.published_root / media_id
        return self._inside(root, root / file_name, record["sha256"])

    def _resolve_upload(self, upload_id: str, file_name: str, sha256: str | None = None) -> ResolvedMedia | None:
        if file_name != UPLOAD_FILE:
            return None
        path = self.uploads_root / f"{upload_id}.png"
        if not path.is_file():
            return None
        with self._lock:
            sha256 = sha256 or self._upload_sha.get(upload_id)
        if sha256 is None:
            sha256 = sha256_file(path)  # normalized uploads are written once and never rewritten
        with self._lock:
            self._upload_sha[upload_id] = sha256
            while len(self._upload_sha) > MANIFEST_CACHE:
                self._upload_sha.popitem(last=False)
        return self._inside(self.uploads_root, path, sha256)

    def _inside(self, root: Path, path: Path, sha256: str) -> ResolvedMedia | None:
        real_root, real = os.path.realpath(root), os.path.realpath(path)
        if os.path.dirname(real) != real_root or not os.path.isfile(real):
            return None
        content_type = CONTENT_TYPES.get(Path(real).suffix.lower(), "application/octet-stream")
        return ResolvedMedia(Path(real), sha256, content_type)

    def known(self, media: str) -> bool:
        media_id, slash, file_name = media.partition("/")
        return bool(slash) and self.resolve(media_id, file_name) is not None

    # -- views ---------------------------------------------------------------------------

    def bundle_view(self, bundle_id: str | None) -> dict[str, Any] | None:
        """URLs of a published bundle's action (if any) and canonical anchor."""
        if bundle_id is None or self.hidden(bundle_id):
            return None
        manifest = self.manifest(bundle_id)
        if manifest is None:
            return None
        files = manifest["files"]
        by_role = {record.get("role"): name for name, record in files.items()}
        action = by_role.get("action_video")
        anchor = manifest["anchor"]
        return {
            "bundle_id": bundle_id,
            "kind": manifest["kind"],
            "action_url": media_url(bundle_id, action, files[action]["sha256"]) if action else None,
            "anchor_url": media_url(bundle_id, anchor["file"], anchor["sha256"]),
            "anchor_sha256": anchor["sha256"],
        }

    def segment_view(self, bundle_id: str, revision: int | None = None) -> dict[str, Any] | None:
        """One playable segment of the scene (its action; a bundle without one is none), or ``None``."""
        view = self.bundle_view(bundle_id)
        if view is None or view["action_url"] is None:
            return None
        timing = self._action_timing(bundle_id)
        manifest = self.manifest(bundle_id)
        if timing is None or manifest is None:
            return None
        frames, fps = timing
        # Post-S13 MC1: the fragmented MP4 is remuxed from the action file, so its URL carries that file's content tag.
        action_sha = next(r["sha256"] for r in manifest["files"].values() if r.get("role") == "action_video")
        return {"bundle_id": bundle_id, "revision": revision, "action_url": view["action_url"],
                "stream_url": media_url(bundle_id, STREAM_FILE, action_sha), "frames": frames, "fps": fps,
                "duration_s": frames / fps}  # fmt: skip

    def segment_timing(self, bundle_id: str) -> tuple[int, int] | None:
        """A cheap availability check for lists (post-S13 D7): ``(frames, fps)`` of a bundle whose action file is
        still there and not retired, without verifying its hashes (a scene's detail and its export verify)."""
        if not _BUNDLE_ID_RE.match(bundle_id) or self.hidden(bundle_id):
            return None
        if not (self.published_root / bundle_id / ACTION_FILE).is_file():
            return None
        return self._action_timing(bundle_id)

    def _action_timing(self, bundle_id: str) -> tuple[int, int] | None:
        """The action's decoded frame count and rate, as its (verified) part manifest recorded them."""
        with self._lock:
            cached = self._timing.get(bundle_id)
        if cached is not None:
            return cached
        try:
            part = json.loads((self.published_root / bundle_id / "action.part.json").read_text(encoding="utf-8"))
            video = part["media"]["action"]["video"]
            timing = (int(video["frames"]), int(Fraction(str(video["frame_rate"]))))
        except (OSError, ValueError, KeyError, TypeError, ZeroDivisionError):
            return None
        if timing[0] <= 0 or timing[1] <= 0:
            return None
        with self._lock:
            self._timing[bundle_id] = timing
            while len(self._timing) > MANIFEST_CACHE:
                self._timing.popitem(last=False)
        return timing

    def upload_view(self, preview: UploadRef | None) -> dict[str, Any] | None:
        if preview is None:
            return None
        upload_id = Path(preview.path).stem
        if not UPLOAD_ID_RE.match(upload_id) or Path(preview.path).name != f"{upload_id}.png":
            return None
        # Post-S13 MC1: the record's hash only names the URL; what is served under it is hashed from the file itself
        # (once per upload, :meth:`_resolve_upload`), so an upload that no longer has that hash is not served there.
        return {"id": upload_id, "url": media_url(upload_id, UPLOAD_FILE, preview.sha256), "sha256": preview.sha256}


# --- idempotent submissions --------------------------------------------------------------


class Idempotency:
    """Replays the first successful response for a repeated ``(route, Idempotency-Key)``.

    Keyed submissions run one at a time, so two concurrent repeats cannot both create a
    revision. Failures are not stored: they changed nothing, so a retry is a fresh attempt.
    """

    def __init__(self, limit: int = IDEMPOTENCY_CACHE) -> None:
        self._lock = threading.Lock()
        self._limit = limit
        self._done: OrderedDict[tuple[str, str], tuple[str, int, dict[str, Any]]] = OrderedDict()

    def run(
        self, route: str, key: str | None, fingerprint: str, submit: Callable[[], tuple[int, dict[str, Any]]]
    ) -> tuple[int, dict[str, Any], bool]:
        if key is None:
            return (*submit(), False)
        with self._lock:
            hit = self._done.get((route, key))
            if hit is not None:
                seen, status, body = hit
                if seen != fingerprint:
                    return 422, {"detail": f"{IDEMPOTENCY_HEADER} was already used for a different request"}, False
                return status, body, True
            status, body = submit()
            if 200 <= status < 300:
                self._done[(route, key)] = (fingerprint, status, body)
                while len(self._done) > self._limit:
                    self._done.popitem(last=False)
            return status, body, False


def _idempotency_key(request: Request) -> str | None:
    key = request.headers.get(IDEMPOTENCY_HEADER)
    if key is None:
        return None
    if not _KEY_RE.match(key):
        raise HTTPException(400, f"{IDEMPOTENCY_HEADER} must be 1-128 characters of [A-Za-z0-9._:-]")
    return key


def _fingerprint(*parts: bytes) -> str:
    digest = hashlib.sha256()
    for part in parts:
        digest.update(hashlib.sha256(part).digest())
    return digest.hexdigest()


# --- multipart seed form -----------------------------------------------------------------


@dataclass
class _Part:
    name: str | None = None
    data: bytearray | None = None
    header_field: bytearray | None = None
    header_value: bytearray | None = None


async def read_multipart(request: Request, *, files: dict[str, int], fields: tuple[str, ...], route: str,
                         limit: int) -> list[tuple[str, bytes]]:  # fmt: skip
    """Stream-parse ``multipart/form-data`` into ``(name, bytes)`` parts in body order.

    ``files``: image part names and how many of each may appear (each at most :data:`MAX_UPLOAD_BYTES`);
    ``fields``: small text parts (each at most :data:`SEED_PROMPT_MAX_BYTES`, at most once). Bounded in
    memory; nothing touches the disk here and no part is spooled to a system temp directory.
    """
    content_type, params = parse_options_header(request.headers.get("content-type"))
    boundary = params.get(b"boundary")
    if content_type != b"multipart/form-data" or not boundary:
        raise HTTPException(415, f"{route} takes multipart/form-data with an 'image' file")
    max_parts = sum(files.values()) + len(fields)
    parts: list[_Part] = []
    state: dict[str, Any] = {"part": None, "ended": False}

    def part_begin() -> None:
        if len(parts) >= max_parts:
            raise HTTPException(400, "too many form fields")
        state["part"] = _Part(data=bytearray(), header_field=bytearray(), header_value=bytearray())

    def header_field(data: bytes, start: int, end: int) -> None:
        state["part"].header_field += data[start:end]

    def header_value(data: bytes, start: int, end: int) -> None:
        state["part"].header_value += data[start:end]

    def header_end() -> None:
        part: _Part = state["part"]
        if bytes(part.header_field).lower() == b"content-disposition":
            disposition, options = parse_options_header(bytes(part.header_value))
            if disposition == b"form-data" and b"name" in options:
                part.name = options[b"name"].decode("utf-8", "replace")
        part.header_field, part.header_value = bytearray(), bytearray()

    def part_data(data: bytes, start: int, end: int) -> None:
        part: _Part = state["part"]
        assert part.data is not None
        part.data += data[start:end]
        if part.name in files and len(part.data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, f"the image exceeds {MAX_UPLOAD_BYTES} bytes")
        if part.name not in files and len(part.data) > SEED_PROMPT_MAX_BYTES:
            raise HTTPException(422, f"the seed prompt is longer than {MAX_TEXT_CHARS} characters")

    def part_end() -> None:
        parts.append(state["part"])

    def end() -> None:
        state["ended"] = True

    parser = MultipartParser(
        boundary,
        {"on_part_begin": part_begin, "on_part_data": part_data, "on_part_end": part_end,
         "on_header_field": header_field, "on_header_value": header_value, "on_header_end": header_end,
         "on_end": end},
        max_size=limit,
    )  # fmt: skip
    try:
        async for chunk in request.stream():
            if chunk:
                parser.write(chunk)
        parser.finalize()
    except MultipartParseError as exc:
        raise HTTPException(400, f"malformed multipart body: {exc}") from None
    if not state["ended"]:
        raise HTTPException(400, "incomplete multipart body")
    names = (*files, *fields)
    counts: dict[str, int] = {}
    out: list[tuple[str, bytes]] = []
    for part in parts:
        if part.name not in names:
            expected = ", ".join(f"'{n}'" for n in names)
            raise HTTPException(400, f"unexpected form field {part.name!r}; expected {expected}")
        counts[part.name] = counts.get(part.name, 0) + 1
        if counts[part.name] > files.get(part.name, 1):
            raise HTTPException(400, f"form field {part.name!r} given more than once")
        assert part.data is not None
        out.append((part.name, bytes(part.data)))
    return out


def _text_field(value: bytes, what: str) -> str:
    try:
        return value.decode("utf-8")
    except UnicodeDecodeError:
        raise HTTPException(422, f"the {what} is not valid UTF-8") from None


@dataclass(frozen=True)
class FormReference:
    """A reference image as received (post-S13 I4): its bytes, label and role (checked by the runtime)."""

    image: bytes
    label: str
    role: str


def _reference_meta(raw: bytes | None, count: int) -> list[dict[str, str]]:
    """The ``references`` part of a seed form: a JSON list of ``{"label", "role"}``, one per ``reference`` image."""
    if raw is None:
        if count:
            raise HTTPException(422, "reference images need a 'references' part with their labels and roles")
        return []
    try:
        meta = json.loads(_text_field(raw, "references part"))
    except json.JSONDecodeError:
        raise HTTPException(422, "'references' must be a JSON list of {label, role}") from None
    if not isinstance(meta, list) or not all(
        isinstance(m, dict) and set(m) <= {"label", "role"} and isinstance(m.get("label"), str)
        and m.get("role", "subject") in ("subject", "background") for m in meta
    ):  # fmt: skip
        raise HTTPException(422, "'references' must be a JSON list of {label, role}")
    if len(meta) != count:
        raise HTTPException(422, f"'references' lists {len(meta)} labels for {count} reference images")
    return meta


def _cast_part(raw: bytes | None) -> list[str]:
    """The ``cast`` part of a seed form (post-S13 L1a): a JSON list of actor ids."""
    if raw is None:
        return []
    try:
        ids = json.loads(_text_field(raw, "cast part"))
    except json.JSONDecodeError:
        ids = None
    if not isinstance(ids, list) or len(ids) > refs.MAX_REFERENCES or not all(
            isinstance(i, str) and re.match(r"^actor_[0-9a-f]{16}$", i) for i in ids) or len(set(ids)) != len(ids):  # fmt: skip
        raise HTTPException(422, "'cast' must be a JSON list of distinct actor ids")
    return ids


def _flag(fields: dict[str, bytes], name: str) -> bool | None:
    if name not in fields:
        return None
    flag = fields[name].strip().lower()
    if flag not in (b"true", b"false", b"1", b"0"):
        raise HTTPException(422, f"'{name}' must be true or false")
    return flag in (b"true", b"1")


def _frame_part(raw: bytes | None) -> dict[str, float] | None:
    """The ``frame`` part of a seed form (post-S13 U4): ``{"x", "y", "w", "h"}``, the dragged crop window in the
    image's pixels (checked against the image by the runtime); absent: the app places it."""
    if raw is None:
        return None
    try:
        frame = json.loads(_text_field(raw, "frame part"))
    except json.JSONDecodeError:
        frame = None
    if not (isinstance(frame, dict) and set(frame) == {"x", "y", "w", "h"} and all(
            isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in frame.values())):  # fmt: skip
        raise HTTPException(422, "'frame' must be a JSON object {x, y, w, h} of numbers")
    return {k: float(v) for k, v in frame.items()}


async def read_seed_form(request: Request) -> tuple[bytes, str | None, bool, list[FormReference], list[str]]:
    """Fields ``image`` (required), ``seed_prompt``, ``direct`` (``true``/``false``: the director switch,
    default on = not direct) and, post-S13 I4, up to five ``reference`` images with one ``references``
    part (a JSON list of ``{"label", "role"}`` in the same order); post-S13 L1a a ``cast`` part (actor ids);
    post-S13 U4 a ``frame`` part (the dragged crop window, :func:`_frame_part`)."""
    parts = await read_multipart(request, files={"image": 1, "reference": refs.MAX_REFERENCES},
                                 fields=("seed_prompt", "direct", "references", "cast", "hold", "frame", "start_image"),
                                 route="POST /api/seed", limit=SEED_BODY_LIMIT)  # fmt: skip
    fields = {name: data for name, data in parts if name != "reference"}
    images = [data for name, data in parts if name == "reference"]
    image = fields.get("image")
    start = fields.get("start_image")  # post-S13 S1: a Fit or Generate result instead of an image
    request.state.seed_start = None
    if start is not None:
        if image:
            raise HTTPException(422, "send an 'image' or a 'start_image', not both")
        job_id = _text_field(start, "start image").strip()
        if not START_JOB_RE.match(job_id):
            raise HTTPException(422, "'start_image' must be a starting image's job id")
        request.state.seed_start = job_id
        image = b""
    elif not image:
        raise HTTPException(422, "an 'image' file is required")
    prompt: str | None = None
    if "seed_prompt" in fields:
        prompt = _text_field(fields["seed_prompt"], "seed prompt")
        if len(prompt) > MAX_TEXT_CHARS:
            raise HTTPException(422, f"the seed prompt is longer than {MAX_TEXT_CHARS} characters")
    direct = False
    if "direct" in fields:
        flag = fields["direct"].strip().lower()
        if flag not in (b"true", b"false", b"1", b"0"):
            raise HTTPException(422, "'direct' must be true or false")
        direct = flag in (b"true", b"1")
    meta = _reference_meta(fields.get("references"), len(images))
    if any(not data for data in images):
        raise HTTPException(422, "a reference image is empty")
    references = [FormReference(data, m["label"], m.get("role", "subject")) for data, m in zip(images, meta)]
    request.state.seed_hold = _flag(fields, "hold")  # post-S13 H1: the new scene's "Hold" switch (absent: off)
    request.state.seed_frame = _frame_part(fields.get("frame"))  # post-S13 U4: the dragged crop window
    return image, prompt, direct, references, _cast_part(fields.get("cast"))


async def read_reference_form(request: Request, *, with_meta: bool) -> tuple[bytes, str | None, str | None]:
    """``image`` (required) and, when adding, ``label`` (required) and ``role`` (default subject)."""
    fields = ("label", "role") if with_meta else ()
    parts = dict(await read_multipart(request, files={"image": 1}, fields=fields, route="this route",
                                      limit=REFERENCE_BODY_LIMIT))  # fmt: skip
    image = parts.get("image")
    if not image:
        raise HTTPException(422, "an 'image' file is required")
    if not with_meta:
        return image, None, None
    label = _text_field(parts["label"], "label") if "label" in parts else ""
    role = _text_field(parts["role"], "role") if "role" in parts else "subject"
    return image, label, role


# --- request bodies ----------------------------------------------------------------------


class SceneBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    instruction: str = Field(min_length=1, max_length=MAX_TEXT_CHARS)
    direct: bool = False  # the director switch is off: the instruction is the LTX prompt as typed
    hold: StrictBool | None = None  # post-S13 H1: the direction's hold toggle (None: the scene's "Hold" switch decides)


class RedoBody(BaseModel):
    """Post-S13 R1: a new take of segment ``slot`` of the current scene (its direction, editable)."""

    model_config = ConfigDict(extra="forbid")
    slot: int = Field(ge=1)
    instruction: str = Field(min_length=1, max_length=MAX_TEXT_CHARS)
    direct: bool = False
    hold: StrictBool | None = None  # the latest segment only (an earlier one keeps its own end)


class QueueRemoveBody(BaseModel):
    """Post-S13 W2: the waiting direction to take out of the queue."""

    model_config = ConfigDict(extra="forbid")
    revision: int = Field(ge=1)


class QueueClearBody(BaseModel):
    """Post-S13 W2: why every waiting direction leaves the queue: the Stop button (post-S13 W3: the only reason;
    playing from a segment and watching another scene are playback and never clear it)."""

    model_config = ConfigDict(extra="forbid")
    reason: Literal["stop"]


class StartDiscardBody(BaseModel):
    """W7: the starting-image preview the Owner did not use."""

    model_config = ConfigDict(extra="forbid")
    job_id: str = Field(pattern=r"^start_[0-9a-f]{16}$")


class StorageCleanBody(BaseModel):
    """W7: one Settings > Storage cleanup."""

    model_config = ConfigDict(extra="forbid")
    action: str


class RetryBody(BaseModel):
    """Post-S13 W3: the failed direction to make again."""

    model_config = ConfigDict(extra="forbid")
    revision: int = Field(ge=1)


class TakeBody(BaseModel):
    """Post-S13 R1: the take to make active."""

    model_config = ConfigDict(extra="forbid")
    revision: int = Field(ge=1)


class HoldBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enabled: StrictBool


class DeleteBody(BaseModel):
    """Post-S13 X1: a delete is sent only after the page's confirmation (``confirm`` must be true)."""

    model_config = ConfigDict(extra="forbid")
    confirm: StrictBool


class NextSceneBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    preparing: StrictBool
    hold: StrictBool = False


class PromptBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(max_length=64_000)


class PreferencesPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    width: int | None = None
    height: int | None = None
    fps: int | None = None


class IdentityHoldBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enabled: StrictBool
    mechanism: StrictStr | None = None  # post-S13 I7: "ingredients" | "msr" (None: keep the current choice)


class ToneHoldBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enabled: StrictBool


class SplitBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enabled: StrictBool


class ModelPickBody(BaseModel):
    """Post-S13 U5: one picker's choice (None: no pick, the first found)."""

    model_config = ConfigDict(extra="forbid")
    key: str = Field(min_length=1, max_length=80)
    choice: str | None = Field(default=None, min_length=1, max_length=200)


class ReferenceEdit(BaseModel):
    model_config = ConfigDict(extra="forbid")
    label: str | None = Field(default=None, max_length=200)
    role: Literal["subject", "background"] | None = None


class ReferenceOrder(BaseModel):
    model_config = ConfigDict(extra="forbid")
    order: list[str] = Field(max_length=refs.MAX_REFERENCES)


class ReferenceLora(BaseModel):
    model_config = ConfigDict(extra="forbid")
    lora: str | None = Field(max_length=64)  # a loaded identity LoRA's id (its folder name); null: unbind


class ActorBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: StrictStr = Field(max_length=200)


class LoraReferenceBody(BaseModel):
    """Post-S13 P3: the actor's cropped photo that becomes their LoRA's reference image."""

    model_config = ConfigDict(extra="forbid")
    photo_id: StrictStr = Field(max_length=64)


class ActorEdit(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: StrictStr | None = Field(default=None, max_length=200)
    trigger: StrictStr | None = Field(default=None, max_length=64)
    lora: StrictStr | None = Field(default=None, max_length=64)  # a loaded identity LoRA id; null: unbind
    lora_training: StrictBool | None = None


class BoxBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    face: int | None = Field(default=None, ge=0, le=999)
    box: dict[str, float] | None = None
    framing: Literal["head", "body"] | None = None
    orientation: Literal["landscape", "portrait"] | None = None


class SheetMakeBody(BaseModel):
    """Post-S13 C2g: "Make reference sheet". ``outfit``: the outfit text every view is dressed in (blank or None: the
    photos' clothes)."""

    model_config = ConfigDict(extra="forbid")
    outfit: StrictStr | None = Field(default=None, max_length=400)


class SheetRedoBody(BaseModel):
    """Post-S13 C2b: a sheet view's redo. ``face``: the photo the view's face comes from (None: the app chooses both);
    ``outfit``: the photo for its clothes and build (None: none)."""

    model_config = ConfigDict(extra="forbid")
    face: StrictStr | None = Field(default=None, max_length=64)
    outfit: StrictStr | None = Field(default=None, max_length=64)


class BackgroundsBody(BaseModel):
    """Post-S13 C2c: the training photos' background setting."""

    model_config = ConfigDict(extra="forbid")
    mode: Literal["keep", "grey", "varied", "mask"]  # post-S13 C2d: mask


class FitModeBody(BaseModel):
    """Post-S13 F2: how Fit fills the sides (the Owner's last choice, a preference)."""

    model_config = ConfigDict(extra="forbid")
    mode: Literal["blurred", "outpaint"]


class SheetSourcesBody(BaseModel):
    """Post-S13 C2f: the reference sheet's photos as they are, or cut out."""

    model_config = ConfigDict(extra="forbid")
    mode: Literal["original", "cutout"]


class PhotoEdit(BaseModel):
    model_config = ConfigDict(extra="forbid")
    caption: StrictStr | None = Field(default=None, max_length=4000)
    view: Literal["face", "three_quarter", "profile", "full"] | None = None


class ActorReferenceBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    actor: StrictStr = Field(pattern=r"^actor_[0-9a-f]{16}$")


class PlaybackBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    holder: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")
    action: Literal["heartbeat", "release"]
    media: list[str] = Field(default_factory=list, max_length=MAX_MEDIA_PER_HOLDER)
    ttl_s: float = Field(default=DEFAULT_TTL_S, gt=0)


# --- views -------------------------------------------------------------------------------


def queue_view(snap: SceneSnapshot) -> dict[str, Any]:
    """Post-S13 W2: the direction queue as the page shows it near the direction bar: each waiting direction in order
    (its words, its place in line, how far it is), the failed direction holding the queue, and the last clear."""
    waiting: list[dict[str, Any]] = []
    for revision in (snap.pending_revision, *snap.queued_revisions):
        record = None if revision is None else snap.record(revision)
        if record is None or record.status in TERMINAL_PHASES:
            continue
        part = record.part if record.part and record.part.get("count", 1) > 1 else None
        waiting.append({
            "revision": record.revision,
            "place": len(waiting) + 1,
            "instruction": record.instruction,  # the user's words (a part: its beat)
            "status": str(record.status),
            "direct": record.direction_mode == "direct",
            "part": None if part is None else {k: part.get(k) for k in ("direction", "index", "count", "text")},
            "redo": None if record.redo is None else {k: record.redo.get(k) for k in ("mode", "slot", "position")},
        })  # fmt: skip
    held = None
    record = None if snap.held_revision is None else snap.record(snap.held_revision)
    if record is not None:
        held = {"revision": record.revision, "instruction": record.instruction, "error": record.error,
                "interrupted": (record.error or "").startswith("interrupted")}  # fmt: skip
    count = len({(w["part"] or {}).get("direction") or w["revision"] for w in waiting if w["redo"] is None})
    return {"max": MAX_WAITING_DIRECTIONS, "count": count, "full": count >= MAX_WAITING_DIRECTIONS,
            "waiting": waiting, "held": held, "cleared": snap.queue_cleared}  # fmt: skip


def _revision_view(record: SessionRecord, library: MediaLibrary, *, light: bool = False,
                   scene_model: dict[str, Any] | None = None) -> dict[str, Any]:  # fmt: skip
    """A session record for the page. ``light`` (post-S13 D7, history lists): no verified media view, only the
    bundle id and whether its segment can still be played (checked without hashing). ``scene_model`` (post-S13 I8):
    the GPU bundle its scene was given when it started (``scene_model.view``)."""
    published = record.status == "published" and record.result.bundle_id is not None
    bundle = library.bundle_view(record.result.bundle_id) if published and not light else None
    extra: dict[str, Any] = {}
    if light:
        playable = published and record.kind != "literal_anchor"
        there = playable and library.segment_timing(record.result.bundle_id or "") is not None
        extra = {"bundle_id": record.result.bundle_id if published else None, "segment": there,
                 "segment_missing": playable and not there}  # fmt: skip
    return {**extra,
        "revision": record.revision,
        "epoch": record.epoch,
        "kind": str(record.kind),
        "status": str(record.status),
        "instruction": record.instruction,  # the user's words, verbatim (seed prompt for an opening)
        "resolved_prompt": record.resolved_prompt,
        "direction_mode": None if record.direction_mode is None else str(record.direction_mode),
        "direct": record.direction_mode == "direct",  # the director was off: rendered as typed
        "director_failure": record.director_failure,
        "error": record.error,
        "media": bundle,
        "timings_ms": record.timings_ms,
        "size": {"width": record.render_profile.width, "height": record.render_profile.height},
        "prompts": record.prompts,  # the fingerprint of every built-in prompt it used
        "references": record.references,  # its effective reference set (post-S13 I4); None: an earlier build's
        # Post-S13 H1: the direction's hold toggle as submitted, and what its render did (no paths).
        "hold_requested": record.hold_requested,
        "hold": end_hold.view_of((record.recipe or {}).get(end_hold.RECORD_KEY)),
        # Post-S13 R1: the segment slot it belongs to, and how a redo made it (latest | body; no paths).
        "slot": record.slot_id,
        "redo": record.redo,
        # Post-S13 I8: the GPU bundle this revision rendered with (name@hash), and its scene's bundle choice.
        "gpu_bundle_id": record.gpu_bundle_id,
        "scene_model": scene_model,
        # Post-S13 D6: the direction part it is (None: not split) and its segment length (None: none yet / pre-D6).
        "part": record.part,
        # Post-S13 W2: what the queue did with it (removed by you, cleared and why, held the queue); None: nothing.
        "queue": record.queue,
        "length": length_view(record),
        "frames": record.render_profile.frames if record.recipe and "length" in record.recipe else None,
    }


def scene_models_of(rt: Any) -> dict[int, dict[str, Any] | None]:
    """Every scene's GPU bundle choice by epoch (post-S13 I8; None: an earlier build's scene)."""
    rows = getattr(rt, "scene_list", None)
    if rows is None:
        return {}
    return {row.epoch: scene_models.view(scene_models.SceneModel.from_json(getattr(row, "model", None)))
            for row, _ in rows()}  # fmt: skip


def scene_model_view(rt: Any) -> dict[str, Any] | None:
    """The current scene's GPU bundle choice (post-S13 I8); None without a scene or for a runtime without one."""
    view = getattr(rt, "scene_model_view", None)
    return None if view is None else view()


def _with_takes(views: list[dict[str, Any]], active: Mapping[int, int]) -> list[dict[str, Any]]:
    """History entries marked with whether each published take is its segment's active take (post-S13 R1)."""
    for view in views:
        if view.get("bundle_id"):
            view["active_take"] = view["revision"] == active.get(view["slot"], view["slot"])
    return views


def _reference_view(slot: int, ref: ReferenceImage, loras: dict[str, IdentityLora] | None = None) -> dict[str, Any]:
    view = _reference_fields(slot, ref, loras)
    if ref.actor_id is not None:  # post-S13 L1a: filled from a cast actor (and its view kinds)
        view["actor_id"] = ref.actor_id
        view["views"] = [v.kind for v in ref.views]
    return view


def _reference_fields(slot: int, ref: ReferenceImage, loras: dict[str, IdentityLora] | None) -> dict[str, Any]:
    return {
        "ref_id": ref.ref_id, "slot": slot, "role": ref.role, "label": ref.label, "sha256": ref.sha256,
        "width": ref.width, "height": ref.height, "status": ref.status,
        "url": None if ref.status == refs.STATUS_MISSING else media_url(ref.ref_id, UPLOAD_FILE, ref.sha256),
        # Post-S13 I6: the bound identity LoRA (bound with its trigger, or unavailable and why); None: unbound.
        "lora": None if ref.lora_id is None else refs.binding_record(ref.lora_id, loras or {}),
    }  # fmt: skip


_NO_HOLD = {"enabled": False, "available": False, "active": False, "status": refs.USE_NOTE}


def identity_hold_view(rt: Any) -> dict[str, Any]:
    """The runtime's identity-hold view (post-S13 I5); a runtime without one has no adapter."""
    view = getattr(rt, "identity_hold_view", None)
    return dict(_NO_HOLD) if view is None else view()


def gpu_view(rt: Any) -> dict[str, Any] | None:
    """The GPU lane's early work as the page shows it (post-S13 W1); None for a runtime without it."""
    view = getattr(rt, "gpu_view", None)
    return None if view is None else view()


def scene_hold_view(rt: Any) -> dict[str, Any] | None:
    """The runtime's end-frame hold switch (post-S13 H1); None for a runtime without one."""
    view = getattr(rt, "hold_view", None)
    return None if view is None else view()


def tone_hold_view(rt: Any) -> dict[str, Any] | None:
    """The runtime's hold-opening-look switch (post-S13 T1); None for a runtime without one."""
    view = getattr(rt, "tone_hold_view", None)
    return None if view is None else view()


def split_view(rt: Any) -> dict[str, Any] | None:
    """The runtime's "Split directions into parts" setting (post-S13 D6); None for a runtime without one."""
    view = getattr(rt, "split_view", None)
    return None if view is None else view()


def length_view(record: SessionRecord) -> dict[str, Any] | None:
    """A revision's segment length (post-S13 D6, its ``recipe["length"]``: predicted, chosen, source, why it fell
    back); None: no render yet, or a segment made before D6 (12 s)."""
    length = (record.recipe or {}).get("length")
    if not isinstance(length, dict):
        return None
    keys = ("frames", "seconds", "source", "predicted_s", "reason", "head", "ms")
    return {k: length.get(k) for k in keys if k in length}


def identity_loras(rt: Any) -> tuple[IdentityLora, ...]:
    """The runtime's loaded identity LoRAs (post-S13 I6); a runtime without them has none."""
    return tuple(getattr(rt, "identity_loras", ()) or ())


def references_view(snap: SceneSnapshot, library: MediaLibrary, hold: dict[str, Any] | None = None,
                    loras: tuple[IdentityLora, ...] = ()) -> dict[str, Any]:  # fmt: skip
    """The scene's reference images (post-S13 I4), the plain status line, the limits and the bindable LoRAs."""
    hold = hold or dict(_NO_HOLD)
    loaded = {lora.id: lora for lora in loras}
    items = [_reference_view(slot, ref, loaded) for slot, ref in enumerate(snap.references, 1)]
    usable = [r for r in snap.references if r.status == refs.STATUS_OK]
    scene = snap.epoch_status in ("initializing", "ready")
    return {
        "slots": items,
        # No usable references: the starting image is the implicit reference 1.
        "implicit": scene and not usable,
        "implicit_label": refs.IMPLICIT_LABEL,
        "editable": scene,
        "attached": bool(hold.get("active")),  # identity hold conditions the next segment on them (post-S13 I5)
        "status": hold.get("status", refs.USE_NOTE),
        "identity_hold": hold,
        "applies_to": "the next segment",
        # Post-S13 I6: the identity LoRAs this launch loaded a subject can be bound to (post-S13 L1: each is fused only
        # into the segments its actor is in).
        "loras": [{"id": lora.id, "trigger": refs.usable_trigger(lora.trigger)[0], "strength": lora.strength,
                   "note": refs.usable_trigger(lora.trigger)[1]} for lora in loras],
        "lora_note": refs.LORA_EFFECT_NOTE,
        "limits": {"references": refs.MAX_REFERENCES, "subjects": refs.MAX_SUBJECTS,
                   "backgrounds": refs.MAX_BACKGROUNDS, "label_chars": refs.MAX_LABEL_CHARS,
                   "image_bytes": MAX_UPLOAD_BYTES, "image_pixels": MAX_UPLOAD_PIXELS,
                   "long_side": MAX_REFERENCE_SIDE},
    }  # fmt: skip


def _seed_prompt(snap: SceneSnapshot) -> str | None:
    for record in snap.records:
        if record.epoch == snap.epoch and record.kind == "seeded_opening":
            return record.instruction
    return None


def _planned(snap: SceneSnapshot) -> list[dict[str, Any]]:
    """This epoch's directions that are requested but not rendered yet (never asserted)."""
    return [
        {"revision": r.revision, "requested": r.instruction, "status": str(r.status)}
        for r in snap.records
        if r.epoch == snap.epoch and r.kind == "continuation" and r.status not in TERMINAL_PHASES
    ]


def scene_context_view(snap: SceneSnapshot) -> dict[str, Any]:
    """User-stated, planned, rendered and visually observed facts as distinct, labelled fields."""
    c = snap.context
    seed = _seed_prompt(snap)
    return {
        "epoch": snap.epoch,
        "mode": None if snap.mode is None else str(snap.mode),
        "context_revision": c.context_revision,
        "anchor_revision": c.anchor_revision,
        "summary": c.summary,
        "user_stated": {
            "label": "stated by the user; requested, not visually verified",
            "seed_prompt": seed,
            "constraints": list(c.user_constraints),
        },
        "planned": {
            "label": "requested by the user, not rendered yet; planned, not asserted",
            "items": _planned(snap),
        },
        "rendered": {
            "label": "requests that produced a committed render; not proof that the video shows them",
            "items": [
                {"revision": b.revision, "requested": b.requested, "outcome": b.outcome}
                for b in c.recent_beats
            ],
        },
        "visually_observed": {
            "label": "seen in a committed frame; probabilistic, with its confidence",
            "items": [{"fact": o.fact, "confidence": o.confidence} for o in c.observed]
            + [
                {"fact": b.observed, "confidence": "visual", "revision": b.revision}
                for b in c.recent_beats
                if b.observed
            ],
        },
    }


def director_context_view(snap: SceneSnapshot) -> dict[str, Any]:
    """The bounded context the director receives, with visible / user-specified / requested /
    uncertain facts in separate lists (no media bytes, no paths)."""
    c = snap.context
    seed = _seed_prompt(snap)
    requested = [{"revision": b.revision, "text": b.requested, "outcome": b.outcome} for b in c.recent_beats]
    if seed is not None and snap.head_revision is None:
        requested.insert(0, {"revision": None, "text": seed, "outcome": "seed prompt (opening not committed)"})
    return {
        "epoch": snap.epoch,
        "context_revision": c.context_revision,
        "anchor_revision": c.anchor_revision,
        "anchor_id": None if snap.head_anchor is None else snap.head_anchor.anchor_id,
        "prompt_revision": snap.director_prompt_sha256,
        "summary": c.summary,
        "visible": [o.fact for o in c.observed if o.confidence == "visual"],
        "uncertain": [{"fact": o.fact, "confidence": o.confidence} for o in c.observed if o.confidence != "visual"],
        "user_specified": list(c.user_constraints),
        "requested": requested,
        "director_input": c.render(),
        "limits": _context_limits(),
    }


def _segments(rt: Any, lib: MediaLibrary, snap: SceneSnapshot) -> list[dict[str, Any]]:
    """Every playable segment of the current scene, oldest first (the player's whole timeline)."""
    bundle_ids = getattr(rt, "scene_bundle_ids", lambda: [])()
    records = {r.result.bundle_id: r.revision for r in snap.records if r.result.bundle_id}
    views = (lib.segment_view(bundle_id, records.get(bundle_id)) for bundle_id in bundle_ids)
    return [view for view in views if view is not None]


# --- the timeline (post-S13 D7): every scene, earlier ones view-only, and the scene export ------------


def _segment_records(records: Sequence[SessionRecord], active: Mapping[int, int] | None = None) -> list[SessionRecord]:
    """The scene's segments: each slot's active take (post-S13 R1) that carries a segment (an image-only opening has no
    video), in slot order."""
    return takes.active_segments(records, active or {})


def active_takes(rt: Any, epoch: int | None = None) -> dict[int, int]:
    """The runtime's active take per slot (post-S13 R1); a runtime without takes has only first takes."""
    view = getattr(rt, "active_takes", None)
    return {} if view is None else view(epoch)


def scene_media(lib: MediaLibrary, records: Sequence[SessionRecord], active: Mapping[int, int] | None = None,
                ) -> tuple[list[dict[str, Any]], list[ExportClip], list[MissingClip]]:  # fmt: skip
    """One scene's playable segments (verified, as the player gets them), the same as export clips, and the
    published segments whose video is gone (reclaimed): the player skips those and the export reports them.
    Post-S13 R1: each segment is its slot's active take."""
    segments: list[dict[str, Any]] = []
    clips: list[ExportClip] = []
    missing: list[MissingClip] = []
    for record in _segment_records(records, active):
        bundle_id = record.result.bundle_id
        assert bundle_id is not None
        view = lib.segment_view(bundle_id, record.revision)
        resolved = None if view is None else lib.resolve(bundle_id, ACTION_FILE)
        if view is None or resolved is None:
            missing.append(MissingClip(bundle_id, record.revision))
            continue
        segments.append(view)
        try:
            size = resolved.path.stat().st_size
        except OSError:
            size = 0
        clips.append(ExportClip(bundle_id, record.revision, resolved.path, view["frames"], view["fps"], size))
    return segments, clips, missing


def _scene_title(row: Any, records: Sequence[SessionRecord]) -> str | None:
    """The scene's words: its seed prompt, else its first direction; ``None`` for an image alone."""
    if row.seed_prompt:
        return row.seed_prompt
    first = next((r.instruction for r in records if r.kind == "continuation" and r.instruction), None)
    return first


def scene_summary(lib: MediaLibrary, row: Any, started_at: str, records: Sequence[SessionRecord],
                  current_epoch: int, active: Mapping[int, int] | None = None) -> dict[str, Any]:  # fmt: skip
    """One entry of the scene list (cheap: segment files are checked, not hashed)."""
    frames = fps = available = missing = 0
    for record in _segment_records(records, active):
        timing = lib.segment_timing(record.result.bundle_id or "")
        if timing is None:
            missing += 1
            continue
        available += 1
        frames += timing[0]
        fps = fps or timing[1]
    upload = row.upload
    preview = lib.upload_view(upload) if upload is not None and Path(upload.path).is_file() else None
    size = row.size or (576, 320)
    return {
        "epoch": row.epoch,
        "current": row.epoch == current_epoch,
        "view_only": row.epoch != current_epoch,  # continuing an earlier scene is not offered
        "status": str(row.status),
        "mode": str(row.mode),
        "started_at": started_at,
        "title": _scene_title(row, records),
        "size": {"width": size[0], "height": size[1]},
        "segments": available,
        "missing": missing,
        "frames": frames,
        "fps": fps or recipe.FPS,
        "duration_s": frames / (fps or recipe.FPS),
        "directions": sum(1 for r in records if r.kind == "continuation" and r.slot is None),
        "redos": sum(1 for r in records if r.slot is not None),  # post-S13 R1: new takes of its segments
        "preview": preview,
        # Post-S13 I8: the GPU bundle the scene was given when it started (None: an earlier build's scene).
        "model": scene_models.view(scene_models.SceneModel.from_json(getattr(row, "model", None))),
        # Post-S13 U4: where its starting image was cut and why (None: an earlier build's scene, centred).
        "framing": getattr(row, "framing", None),
        # Post-S13 S1: how its first frame was made (fill | fit | generate; an earlier build's scene: fill).
        "start": start_summary(getattr(row, "framing", None)),
    }


def start_summary(framing: Mapping[str, Any] | None) -> dict[str, Any]:
    """The scene's start mode and, for Fit and Generate, the model, seed and prompt (post-S13 S1)."""
    record = framing or {}
    mode = record.get("mode") if record.get("mode") in ("fit", "generate") else "fill"
    if mode == "fill":
        return {"mode": "fill"}
    out = {"mode": mode, "model": (record.get("model") or {}).get("id"), "seed": record.get("seed"),
           "prompt": record.get("prompt"), "text": record.get("text"), "box": record.get("box"),
           "exact": bool(record.get("exact"))}  # fmt: skip
    if mode == "fit":  # post-S13 F2: blurred or outpaint (a Fit before F2 with a model was an outpaint)
        out["fit_mode"] = record.get("fit_mode") or ("outpaint" if record.get("model") else None)
    return out


def _media_status(rt: Any) -> dict[str, Any] | None:
    status = getattr(rt, "media_status", None)
    return None if status is None else status()


def _context_limits() -> dict[str, int]:
    return {
        "summary_chars": ctx_limits.MAX_SUMMARY_CHARS,
        "items": ctx_limits.MAX_ITEMS,
        "item_chars": ctx_limits.MAX_ITEM_CHARS,
        "recent_beats": ctx_limits.MAX_RECENT_BEATS,
    }


def context_health(snap: SceneSnapshot) -> dict[str, Any]:
    c = snap.context
    return {
        "context_revision": c.context_revision,
        "summary_chars": len(c.summary),
        "user_constraints": len(c.user_constraints),
        "observed": len(c.observed),
        "recent_beats": len(c.recent_beats),
        "limits": _context_limits(),
        "director_busy": snap.director_busy,
    }


# --- application -------------------------------------------------------------------------


RuntimeFactory = Callable[[Settings], Any]


def _export_jobs(rt: Any, join: Callable[[Sequence[ExportClip], Path], Any] | None) -> ExportJobs:
    """The scene exports (post-S13 D7): files under the media root's ``exports/``, clips held by playback leases."""
    if join is None:
        tools = getattr(rt.media, "tools", None)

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


def default_runtime_factory(settings: Settings, *, warm_up: bool = False) -> Any:
    from i_am_the_director_now.domain.runtime import start_scene_runtime

    return start_scene_runtime(settings, warm_up=warm_up)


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

    ``export_join`` replaces the FFmpeg join of a scene export (post-S13 D7; tests); by default it is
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
                                         getattr(runtime, "media_hidden", lambda _: False))  # fmt: skip
        stored = await anyio.to_thread.run_sync(runtime.load_preferences)
        restored = {**preferences, **{k: v for k, v in stored.items() if k in preferences}}
        if restored in supported:  # a stored profile that is no longer validated is ignored
            with preferences_lock:
                preferences.update(restored)
        app.state.runtime = runtime
        app.state.leases = getattr(runtime, "leases", None)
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

    # -- submissions ---------------------------------------------------------------------

    def _incoming(rt: Any) -> Path:
        return rt.media.uploads_root / f"incoming_{uuid.uuid4().hex}.bin"

    def submit_seed(image: bytes, prompt: str | None, direct: bool, references: list[FormReference],
                    actors: list[str] | None = None, hold: bool | None = None, frame: dict[str, float] | None = None,
                    start_image: str | None = None) -> tuple[int, dict[str, Any]]:  # fmt: skip
        rt = runtime()
        with preferences_lock:
            size = (preferences["width"], preferences["height"])  # the size chosen for the next new scene
        start_record = None
        if start_image is not None:  # post-S13 S1: a Fit or Generate result is the first frame
            from i_am_the_director_now.imagegen.start_jobs import StartRejected

            runner = getattr(rt, "start_images", None)
            if runner is None:
                return 409, {"detail": "starting images are not made in this runtime"}
            try:
                made, start_record = runner.take(start_image, size)
            except StartRejected as exc:
                return 409, {"detail": str(exc)}
            image = made.read_bytes()
        incoming = _incoming(rt)
        received = [(_incoming(rt), ref) for ref in references]
        try:
            incoming.write_bytes(image)
            uploads = []
            for path, ref in received:
                path.write_bytes(ref.image)
                uploads.append(ReferenceUpload(path, ref.label, ref.role))
            extra: dict[str, Any] = {"references": uploads} if uploads else {}
            if actors:
                extra["actors"] = actors
            if hold is not None:
                extra["hold"] = hold
            if frame is not None:
                extra["frame"] = frame
            if start_record is not None:
                extra["start"] = start_record
            revision = rt.submit_seed(incoming, prompt, size=size, direct=direct, **extra)
            if start_image is not None:
                rt.start_images.discard(start_image)  # the scene's upload holds it now
        except AnchorError as exc:
            return 422, {"detail": f"unusable image: {exc}"}
        except SubmissionRejected as exc:
            return 422, {"detail": str(exc)}
        except KeyError:
            return 422, {"detail": "no such actor in the cast"}
        finally:
            incoming.unlink(missing_ok=True)
            for path, _ in received:
                path.unlink(missing_ok=True)
        snap = rt.snapshot()
        record = snap.record(revision)
        epoch = record.epoch if record is not None else snap.epoch
        return 202, {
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
        hold, frame, start = request.state.seed_hold, request.state.seed_frame, request.state.seed_start
        fingerprint = _fingerprint(image, *([] if start is None else [b"start=" + start.encode()]),
                                   b"-" if prompt is None else b"+" + prompt.encode("utf-8"),
                                   b"direct" if direct else b"director",
                                   *(part for r in references for part in (r.image, r.label.encode(), r.role.encode())),
                                   *(a.encode() for a in actors), *([] if hold is None else [b"hold=%d" % hold]),
                                   *([] if frame is None else [json.dumps(frame, sort_keys=True).encode()]))  # fmt: skip
        status, body, replayed = await run_in_threadpool(
            idempotency.run, "seed", key, fingerprint,
            lambda: submit_seed(image, prompt, direct, references, actors, hold, frame, start),
        )
        return _json(body, status, {"Idempotent-Replayed": "true"} if replayed else None)

    def propose_frame(image: bytes) -> tuple[int, dict[str, Any]]:
        rt = runtime()
        incoming = _incoming(rt)
        with preferences_lock:
            size = (preferences["width"], preferences["height"])  # the size the next new scene renders at
        try:
            incoming.write_bytes(image)
            return 200, rt.propose_frame(incoming, size)
        except AnchorError as exc:
            return 422, {"detail": f"unusable image: {exc}"}
        except SubmissionRejected as exc:
            return 422, {"detail": str(exc)}
        finally:
            incoming.unlink(missing_ok=True)

    @app.post("/api/seed/frame")
    async def seed_frame(request: Request) -> JSONResponse:
        """Post-S13 U4: where a starting image would be cut (around its faces, else centred) before the scene starts:
        the window in the image's pixels, the image and scene sizes, the faces found and why. Nothing is kept."""
        runtime()
        parts = dict(await read_multipart(request, files={"image": 1}, fields=(), route="POST /api/seed/frame",
                                          limit=REFERENCE_BODY_LIMIT))  # fmt: skip
        image = parts.get("image")
        if not image:
            raise HTTPException(422, "an 'image' file is required")
        status, body = await run_in_threadpool(propose_frame, image)
        return _json(body, status)

    # -- Fit and Generate starts (post-S13 S1) ----------------------------------------------------

    def start_runner() -> Any:
        runner = getattr(runtime(), "start_images", None)
        if runner is None:
            raise HTTPException(409, "starting images are not made in this runtime")
        return runner

    @app.get("/api/seed/start-image")
    def start_image_view() -> JSONResponse:
        runner = getattr(runtime(), "start_images", None)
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
                        attempt: int, fit_mode: str | None = None) -> tuple[int, dict[str, Any]]:  # fmt: skip
        from i_am_the_director_now.imagegen.start_jobs import StartRejected

        rt = runtime()
        runner = start_runner()
        with preferences_lock:
            size = (preferences["width"], preferences["height"])  # the size the next new scene renders at
        incoming = None
        try:
            if image is not None:
                incoming = _incoming(rt)
                incoming.write_bytes(image)
            runner.start(mode, size=size, image=incoming, text=text, actors=actors, attempt=attempt, fit_mode=fit_mode)
        except KeyError:
            return 422, {"detail": "no such actor in the cast"}
        except StartRejected as exc:
            return 409, {"detail": str(exc), **runner.view()}
        finally:
            if incoming is not None:
                incoming.unlink(missing_ok=True)
        return 202, runner.view()

    @app.post("/api/seed/start-image")
    async def make_start_image(request: Request) -> JSONResponse:
        """Post-S13 S1: make a Fit or Generate starting image (one job at a time; the result is shown before the
        scene starts)."""
        runtime()
        parts = dict(await read_multipart(request, files={"image": 1},
                                          fields=("mode", "text", "cast", "attempt", "fit_mode"),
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
        fit_mode = None  # post-S13 F2: absent = blurred (the runner's default; older pages send none)
        if "fit_mode" in parts:
            fit_mode = _text_field(parts["fit_mode"], "fit mode").strip()
            if mode != "fit":
                raise HTTPException(422, "'fit_mode' is Fit's alone")
            if fit_mode not in ("blurred", "outpaint"):
                raise HTTPException(422, "'fit_mode' must be blurred or outpaint")
        status, body = await run_in_threadpool(start_image_job, mode, image or None, text,
                                               _cast_part(parts.get("cast")), int(raw_attempt), fit_mode)  # fmt: skip
        return _json(body, status)

    @app.put("/api/seed/start-image/fit-mode")
    def set_fit_mode(body: FitModeBody) -> JSONResponse:
        """Post-S13 F2: keep the Owner's Fit mode (blurred sides or outpaint) for the next Fit; the view."""
        return _json(start_runner().set_fit_mode(body.mode))

    @app.post("/api/seed/start-image/cancel")
    def cancel_start_image() -> JSONResponse:
        runner = start_runner()
        if runner.cancel() is None:
            return _json({"detail": "no starting image is being made", **runner.view()}, 409)
        return _json(runner.view())

    @app.post("/api/seed/start-image/discard")
    def discard_start_image(body: StartDiscardBody) -> JSONResponse:
        """W7: the Owner closed the starting-image panel without using its preview: it is removed now."""
        runner = start_runner()
        runner.discard(body.job_id)
        return _json(runner.view())

    @app.get("/api/seed/start-image/{job_id}/image.png")
    def start_image_file(job_id: str) -> Response:
        if not START_JOB_RE.match(job_id):
            raise HTTPException(404, "no such starting image")
        path = start_runner().result_file(job_id)
        if path is None:
            raise HTTPException(404, "no such starting image")
        return FileResponse(path, media_type="image/png", headers={**NO_STORE, "X-Content-Type-Options": "nosniff"})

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
            # Post-S13 W2: its place in the queue (1: next; None: it already left the queue) and what waits before it.
            "queue_place": place,
            "queue": view,
        }

    # -- the direction queue (post-S13 W2) -------------------------------------------------------------

    @app.post("/api/scene/queue/remove")
    def queue_remove(body: QueueRemoveBody) -> JSONResponse:
        rt = runtime()
        try:
            removed = rt.remove_queued(body.revision)
        except SubmissionRejected as exc:
            return _json({"detail": str(exc)}, 409)
        return _json({"removed": removed, "queue": queue_view(rt.snapshot())})

    @app.post("/api/scene/queue/clear")
    def queue_clear(body: QueueClearBody) -> JSONResponse:
        rt = runtime()
        try:
            cleared = rt.clear_queue(body.reason)
        except SubmissionRejected as exc:
            return _json({"detail": str(exc)}, 409)
        return _json({"cleared": cleared, "reason": body.reason, "queue": queue_view(rt.snapshot())})

    @app.post("/api/scene/retry")
    def retry(body: RetryBody) -> JSONResponse:
        """Post-S13 W3: make a failed direction again (a new revision, first in line); 409 with the reason."""
        rt = runtime()
        try:
            revision = rt.retry(body.revision)
        except KeyError:
            raise HTTPException(404, "no such direction") from None
        except SubmissionRejected as exc:
            return _json({"detail": str(exc)}, 409)
        return _json({"revision": revision, "retry_of": body.revision, "queue": queue_view(rt.snapshot())}, 202)

    # -- Settings > Storage (W7) -----------------------------------------------------------------

    def storage_parts(rt: Any) -> tuple[Any, Any]:
        from i_am_the_director_now.domain import storage
        from i_am_the_director_now.persistence.cast import CastRows
        from i_am_the_director_now.persistence.training import TrainingRows

        places = storage.Places.of(settings, Path(rt.media.published_root).parent)
        jobs = {row["job_id"]: row for row in TrainingRows(rt.store).jobs(limit=1_000_000)}
        actors = CastRows(rt.store).actors()
        snap = rt.snapshot()
        training = getattr(rt, "training", None)
        runner = getattr(rt, "start_images", None)
        ctx = storage.Context(
            jobs=jobs, actors={a["actor_id"]: a["name"] for a in actors},
            bound=frozenset(a["lora_id"] for a in actors if a["lora_id"]),
            training_running="running" if training is not None and training.running else None,
            preview_job_running=runner is not None and runner.running,
            rendering=snap.active is not None, clear_previews=None if runner is None else runner.forget_cleared)  # fmt: skip
        return places, ctx

    @app.get("/api/settings/storage")
    def storage_view() -> JSONResponse:
        """W7: every kind of file the app writes, its size and count (measured now, on request)."""
        from i_am_the_director_now.domain import storage

        rt = runtime()
        places, _ = storage_parts(rt)
        started = time.perf_counter()
        categories = storage.measure(places, scenes=len(rt.store.scene_list()))
        return _json({"categories": categories, "measured_ms": round((time.perf_counter() - started) * 1000, 1)})

    @app.get("/api/settings/storage/clean/{action}")
    def storage_plan(action: str) -> JSONResponse:
        """W7: what a cleanup would remove now and the space it frees (nothing is removed)."""
        from i_am_the_director_now.domain import storage

        if action not in storage.ACTIONS:
            raise HTTPException(404, "no such cleanup")
        places, ctx = storage_parts(runtime())
        return _json(storage.plan(action, places, ctx).to_json())

    @app.post("/api/settings/storage/clean")
    def storage_clean(body: StorageCleanBody) -> JSONResponse:
        """W7: run a cleanup (planned again now; the report says what went and the space freed)."""
        from i_am_the_director_now.domain import storage

        if body.action not in storage.ACTIONS:
            raise HTTPException(404, "no such cleanup")
        places, ctx = storage_parts(runtime())
        report = storage.run(body.action, places, ctx)
        if report["blocked"]:
            return _json({"detail": report["blocked"], **report}, 409)
        return _json(report)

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

    # -- redo a segment (post-S13 R1) ------------------------------------------------------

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
        """The current scene's segments and their takes (post-S13 R1), as the history's take lists show them."""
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
        model = scene_model_view(rt)  # post-S13 I8: this scene's GPU bundle (official for Ingredients)
        return _json(
            {
                "stream": stream,
                "seq": snap.seq,
                "epoch": snap.epoch,
                "mode": None if snap.mode is None else str(snap.mode),
                "epoch_status": str(snap.epoch_status),
                "preview": lib.upload_view(snap.preview),
                "references": references_view(snap, lib, identity_hold_view(rt), identity_loras(rt)),
                "tone_hold": tone_hold_view(rt),  # post-S13 T1: the direction hint (director off) reads it
                "split": split_view(rt),  # post-S13 D6: whether directions are split into parts
                "queued_revisions": list(snap.queued_revisions),  # post-S13 D6 / W2: every waiting revision behind
                "queue": queue_view(snap),  # post-S13 W2: the waiting directions near the direction bar
                "hold": scene_hold_view(rt),  # post-S13 H1: the scene's "Hold" switch and the image model
                "gpu": gpu_view(rt),  # post-S13 W1: warming up, switching early, loading the image model early
                # Post-S13 L1b: why new segments are refused now (an actor's LoRA trains), or None.
                "renders_paused": getattr(rt, "renders_paused", None),
                "segments": _segments(rt, lib, snap),
                # Post-S13 R1: each segment's takes (which one plays; which can be switched to) and the redo notes.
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
        if event.kind in ("bundle.published", "take.selected"):  # post-S13 R1: a take switch plays another bundle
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

    # -- scene references (post-S13 I4) ----------------------------------------------------

    def _references_body(rt: Any) -> dict[str, Any]:
        return references_view(rt.snapshot(), holder["library"], identity_hold_view(rt), identity_loras(rt))

    def _reference_change(change: Callable[[], Any]) -> JSONResponse:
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
        return _json(_references_body(rt))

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

    @app.get("/api/uploads/limits")
    def get_upload_limits() -> JSONResponse:
        """Post-S13 U2: the size each kind of upload is reduced to in the page before it is sent, and the server's
        per-image limits (``server/upload_limits.py``)."""
        from i_am_the_director_now.server import upload_limits

        return _json(upload_limits.limits())

    @app.get("/api/page-rules")
    def get_page_rules() -> JSONResponse:
        """The rules the page checks before it sends (reference limits, the trigger pattern, the crop buckets), from
        the code that enforces them (``server/page_rules.py``)."""
        from i_am_the_director_now.server import page_rules

        return _json(page_rules.rules())

    @app.get("/api/references")
    def get_references() -> JSONResponse:
        rt = runtime()
        library()
        return _json(_references_body(rt))

    @app.post("/api/references")
    async def add_reference(request: Request) -> JSONResponse:
        runtime()
        image, label, role = await read_reference_form(request, with_meta=True)
        change = _with_incoming(image, lambda path: runtime().add_reference(path, label or "", role or "subject"))
        return await run_in_threadpool(_reference_change, change)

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
        return await run_in_threadpool(_reference_change, change)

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

    @app.post("/api/references/actor")
    def add_actor_reference(body: ActorReferenceBody) -> JSONResponse:
        rt = runtime()
        if getattr(rt, "add_actor_reference", None) is None:
            return _json({"detail": "the cast is not available in this runtime"}, 409)
        return _reference_change(lambda: rt.add_actor_reference(body.actor))

    # -- the cast (post-S13 L1a) -------------------------------------------------------------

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

    def _cast_change(change: Callable[[], Any]) -> JSONResponse:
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

        def change() -> None:
            if runner is not None and runner.training_actor() == actor_id:
                raise CastRejected("this actor's LoRA is training; cancel the training first")
            if sheets is not None and sheets.sheet_actor() == actor_id:
                raise CastRejected("this actor's reference sheet is being made; cancel it first")
            cast_library().delete_actor(actor_id)
            if runner is not None:
                runner.actor_deleted(actor_id)

        return _cast_change(change)

    @app.post("/api/cast/actors/{actor_id}/train")
    def train_actor(actor_id: str) -> JSONResponse:
        """Post-S13 L1b: train the actor's identity LoRA (the job runs in the background)."""
        from i_am_the_director_now.training.jobs import TrainingRejected

        runner = training_runner()
        try:
            runner.start(actor_id)
        except KeyError:
            return _json({"detail": "no such actor in the cast"}, 404)
        except TrainingRejected as exc:
            return _json({"detail": str(exc), **cast_body()}, 409)
        return _json(cast_body(), 202)

    @app.post("/api/cast/training/cancel")
    def cancel_training() -> JSONResponse:
        if training_runner().cancel() is None:
            return _json({"detail": "no LoRA is training", **cast_body()}, 409)
        return _json(cast_body())

    @app.put("/api/cast/training/backgrounds")
    def set_training_backgrounds(body: BackgroundsBody) -> JSONResponse:
        """Post-S13 C2c: what the next trainings do with the photos' backgrounds (a running job keeps its own)."""
        training_runner().set_background_mode(body.mode)
        return _json(cast_body())

    # -- reference sheets (post-S13 L1c) -------------------------------------------------------

    def sheet_runner() -> Any:
        runner = getattr(runtime(), "sheets", None)
        if runner is None:
            raise HTTPException(409, "reference sheets are not available in this runtime")
        return runner

    def _start_sheet(actor_id: str, kinds: list[str] | None, picks: dict[str, Any] | None = None,
                     outfit: str | None = None) -> JSONResponse:  # fmt: skip
        from i_am_the_director_now.imagegen.jobs import SheetRejected

        runner = sheet_runner()
        try:
            if kinds is None:  # a whole sheet: the outfit typed (post-S13 C2g)
                runner.start(actor_id, kinds, outfit=outfit)
            elif picks:  # a redo keeps its view's outfit
                runner.start(actor_id, kinds, picks)
            else:
                runner.start(actor_id, kinds)
        except KeyError:
            return _json({"detail": "no such actor in the cast"}, 404)
        except SheetRejected as exc:
            return _json({"detail": str(exc), **cast_body()}, 409)
        return _json(cast_body(), 202)

    @app.post("/api/cast/actors/{actor_id}/sheet")
    def make_sheet(actor_id: str, body: SheetMakeBody | None = None) -> JSONResponse:
        """Make the actor's reference sheet: every view, in the background (post-S13 C2g: in ``outfit``, if given)."""
        return _start_sheet(actor_id, None, outfit=None if body is None else body.outfit)

    @app.post("/api/cast/actors/{actor_id}/sheet/views/{kind}/redo")
    def redo_sheet_view(actor_id: str, kind: str, body: SheetRedoBody | None = None) -> JSONResponse:
        """Render one view again; with ``face`` (and ``outfit``) from the photos the user picked (post-S13 C2b)."""
        if body is not None and body.face is None and body.outfit is not None:
            raise HTTPException(422, "pick the photo for the face too")
        picks = None if body is None or body.face is None else {kind: {"face": body.face, "outfit": body.outfit}}
        return _start_sheet(actor_id, [kind], picks)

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
        """Post-S13 C2f: whether the next reference sheets are made from the photos as they are or cut out (a running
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

        return await run_in_threadpool(_cast_change, change)

    @app.put("/api/cast/photos/{photo_id}/box")
    def set_cast_box(photo_id: str, body: BoxBody) -> JSONResponse:
        if body.face is not None and body.box is not None:
            raise HTTPException(422, "give a face or a box, not both")
        return _cast_change(lambda: cast_library().set_box(photo_id, face=body.face, framing=body.framing,
                                                           orientation=body.orientation, box=body.box))  # fmt: skip

    @app.patch("/api/cast/photos/{photo_id}")
    def edit_cast_photo(photo_id: str, body: PhotoEdit) -> JSONResponse:
        if body.caption is None and body.view is None:
            raise HTTPException(422, "nothing to change: give a caption or a view")
        return _cast_change(lambda: cast_library().update_photo(photo_id, caption=body.caption, view=body.view))

    @app.post("/api/cast/photos/{photo_id}/caption")
    def redraft_cast_caption(photo_id: str) -> JSONResponse:
        return _cast_change(lambda: cast_library().redraft(photo_id))

    @app.delete("/api/cast/photos/{photo_id}")
    def remove_cast_photo(photo_id: str) -> JSONResponse:
        return _cast_change(lambda: cast_library().remove_photo(photo_id))

    @app.get("/cast/{actor_id}/{file_name}")
    def cast_file(actor_id: str, file_name: str, request: Request) -> Response:
        found = cast_library().file(actor_id, file_name)
        if found is None:
            raise HTTPException(404, "no such cast image")
        path, sha = found
        # Post-S13 MC1: immutable as before: every name the cast serves is written once and never reused (an actor's
        # id and a photo's are 64 random bits; a crop's and a view's file name adds 64 more since MC1, 32 before; a
        # card's names 64 bits of its hash), and it is served only while the cast's record names it with this hash.
        etag = f'"{sha}"'
        headers = cache_policy.headers(etag, immutable=True)
        if cache_policy.not_modified(request.headers.get("if-none-match"), etag):
            return Response(status_code=304, headers=headers)
        return FileResponse(path, media_type="image/png", headers=headers)

    @app.put("/api/cast/actors/{actor_id}/lora-reference")
    def set_lora_reference(actor_id: str, body: LoraReferenceBody) -> JSONResponse:
        """Post-S13 P3: make one of the actor's cropped photos the reference image of their LoRA."""
        return _cast_change(lambda: cast_library().set_lora_reference(actor_id, body.photo_id))

    @app.post("/api/cast/loras/{lora_id}/restore")
    def restore_lora_actor(lora_id: str) -> JSONResponse:
        """Post-S13 P3: "Restore actor" for a trained LoRA no actor is bound to."""
        return _cast_change(lambda: cast_library().restore_lora_actor(lora_id, loaded_loras()))

    @app.get("/lora-references/{lora_id}/{file_name}")
    def lora_reference_file(lora_id: str, file_name: str, request: Request) -> Response:
        """Post-S13 P3: a LoRA's reference image (the photo or its crop).

        Post-S13 MC1: a LoRA's id can come back with another image (another install, a reset, a replaced reference), so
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
        """A file whose URL may carry its content tag as ``?v=`` (post-S13 MC1): with the tag of ``sha256``,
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
        """Post-S13 C2a: a sample clip of a trained LoRA's result (only the files its result.json names).

        Post-S13 MC1: a LoRA id (``<name>-<4 hex>``) can come back with other samples after a reset or on another
        install, so the views' URLs carry the clip's content tag (``?v=``, ``training/jobs.py``); the clip served is
        hashed here, so a tag is honoured only for exactly these bytes (:func:`_tagged_file`)."""
        from i_am_the_director_now.training import export

        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._ -]{0,63}", lora_id):  # post-S13 P3: any LoRA id
            raise HTTPException(404, "no such training result")
        path = export.result_file(Path(settings.training_dir), lora_id, file_name)
        sha = None if path is None else cache_policy.sha256_file(path)
        if path is None or sha is None:
            raise HTTPException(404, "no such training result")
        media = "video/mp4" if path.suffix == ".mp4" else "image/png"
        return _tagged_file(request, path, media, sha)

    @app.get("/training/jobs/{job_id}/prepared/{file_name}")
    def training_prepared_file(job_id: str, file_name: str) -> Response:
        """Post-S13 C2c: a training job's prepared image (only the files its prepared.json names)."""
        runner = getattr(runtime(), "training", None)
        if runner is None or not re.fullmatch(r"train_[0-9a-f]{16}", job_id) or \
                not re.fullmatch(r"photo_[0-9a-f]{16}\.png", file_name):  # fmt: skip
            raise HTTPException(404, "no such prepared image")
        path = runner.prepared_file(job_id, file_name)
        if path is None:
            raise HTTPException(404, "no such prepared image")
        # Post-S13 MC1: immutable as before: a job id is 64 random bits and its prepared images are written once by its
        # own background step (removed with the job, never rewritten), so the URL names these bytes on any state.
        return FileResponse(path, media_type="image/png", headers={"Cache-Control": cache_policy.IMMUTABLE,
                                                                   "X-Content-Type-Options": "nosniff"})  # fmt: skip

    # -- preferences and playback ---------------------------------------------------------

    @app.patch("/api/preferences")
    def patch_preferences(body: PreferencesPatch) -> JSONResponse:
        changes = body.model_dump(exclude_none=True)
        rt = runtime()
        with preferences_lock:
            merged = {**preferences, **changes}
            if merged not in supported:
                return _json(
                    {"detail": "only validated render profiles can be selected", "supported": supported}, 422
                )  # fmt: skip
            rt.save_preferences(merged)  # durable first; the runtime is the single writer
            preferences.update(merged)
            prefs = dict(preferences)
        # A running scene keeps its size: a mid-scene change would condition the next action on
        # frames of another size than what just played (post-S13 D-ui).
        return _json({"preferences": prefs, "applies_to": "the next new scene"})

    # -- settings: the editable prompts (post-S13 D-ui) ------------------------------------

    def catalog() -> Any:
        prompts = getattr(runtime(), "prompts", None)
        if prompts is None:
            raise HTTPException(503, "the editable prompts are not available in this runtime")
        return prompts

    def prompt_view(prompt_id: str) -> dict[str, Any]:
        try:
            return catalog().view(prompt_id)
        except KeyError:
            raise HTTPException(404, f"no prompt {prompt_id!r}") from None

    @app.get("/api/settings")
    def get_settings() -> JSONResponse:
        rt = runtime()
        snap = rt.snapshot()
        with preferences_lock:
            prefs = dict(preferences)
        return _json({
            "prompts": catalog().views(),
            "size": {
                "next": {"width": prefs["width"], "height": prefs["height"]},
                "scene": None if not snap.epoch else {"width": snap.profile.width, "height": snap.profile.height},
                "choices": list(PROFILES),
                "applies_to": "the next new scene",
            },
            "prompts_apply_to": "the next direction",
            "identity_hold": identity_hold_view(rt),
            "tone_hold": tone_hold_view(rt),
            "split": split_view(rt),
        })  # fmt: skip

    @app.put("/api/settings/identity-hold")
    def put_identity_hold(body: IdentityHoldBody) -> JSONResponse:
        rt = runtime()
        setter = getattr(rt, "set_identity_hold", None)
        if setter is None:
            return _json({"detail": "identity hold is not available in this runtime"}, 409)
        try:
            view = setter(body.enabled) if body.mechanism is None else setter(body.enabled, body.mechanism)
        except SubmissionRejected as exc:
            return _json({"detail": str(exc), "identity_hold": identity_hold_view(rt)}, 409)
        except RuntimeError:
            raise HTTPException(503, "the scene runtime is not running") from None
        return _json({"identity_hold": view})

    @app.put("/api/scene/hold")
    def put_scene_hold(body: HoldBody) -> JSONResponse:
        rt = runtime()
        setter = getattr(rt, "set_scene_hold", None)
        if setter is None:
            return _json({"detail": "the end-frame hold is not available in this runtime"}, 409)
        try:
            view = setter(body.enabled)
        except SubmissionRejected as exc:
            return _json({"detail": str(exc), "hold": scene_hold_view(rt)}, 409)
        except RuntimeError:
            raise HTTPException(503, "the scene runtime is not running") from None
        return _json({"hold": view})

    @app.put("/api/next-scene")
    def put_next_scene(body: NextSceneBody) -> JSONResponse:
        rt = runtime()
        prepare = getattr(rt, "prepare_next_scene", None)
        if prepare is None:
            return _json({"gpu": None})
        with preferences_lock:
            size = (preferences["width"], preferences["height"])  # the size the next new scene renders at
        try:
            view = prepare(body.preparing, hold=body.hold, size=size)
        except SubmissionRejected as exc:
            return _json({"detail": str(exc), "gpu": gpu_view(rt)}, 409)
        except RuntimeError:
            raise HTTPException(503, "the scene runtime is not running") from None
        return _json({"gpu": view})

    @app.put("/api/settings/tone-hold")
    def put_tone_hold(body: ToneHoldBody) -> JSONResponse:
        rt = runtime()
        setter = getattr(rt, "set_tone_hold", None)
        if setter is None:
            return _json({"detail": "hold opening look is not available in this runtime"}, 409)
        try:
            view = setter(body.enabled)
        except SubmissionRejected as exc:
            return _json({"detail": str(exc), "tone_hold": tone_hold_view(rt)}, 409)
        except RuntimeError:
            raise HTTPException(503, "the scene runtime is not running") from None
        return _json({"tone_hold": view})

    @app.get("/api/settings/models")
    def get_models_in_use() -> JSONResponse:
        rt = runtime()
        view = getattr(rt, "models_in_use", None)
        return _json({"models": None if view is None else view()})

    @app.put("/api/settings/model-pick")
    def put_model_pick(body: ModelPickBody) -> JSONResponse:
        rt = runtime()
        setter = getattr(rt, "set_model_pick", None)
        if setter is None:
            return _json({"detail": "model picks are not available in this runtime"}, 409)
        try:
            view = setter(body.key, body.choice)
        except SubmissionRejected as exc:
            return _json({"detail": str(exc)}, 409)
        except RuntimeError:
            raise HTTPException(503, "the scene runtime is not running") from None
        return _json({"models": view})

    @app.put("/api/settings/split-directions")
    def put_split_directions(body: SplitBody) -> JSONResponse:
        rt = runtime()
        setter = getattr(rt, "set_split_directions", None)
        if setter is None:
            return _json({"detail": "splitting directions is not available in this runtime"}, 409)
        try:
            view = setter(body.enabled)
        except SubmissionRejected as exc:
            return _json({"detail": str(exc), "split": split_view(rt)}, 409)
        except RuntimeError:
            raise HTTPException(503, "the scene runtime is not running") from None
        return _json({"split": view})

    def _changed_prompt(prompt_id: str, change: Callable[[Any], Any]) -> JSONResponse:
        rt = runtime()
        try:
            loader = catalog().loader(prompt_id)
        except KeyError:
            raise HTTPException(404, f"no prompt {prompt_id!r}") from None
        try:
            change(loader)
        except PromptRejected as exc:
            return _json({"detail": str(exc)}, 422)
        refresh = getattr(rt, "refresh_prompts", None)
        if refresh is not None:
            refresh()  # the runtime observes the new revision now (it applies at the next direction)
        return _json(prompt_view(prompt_id))

    @app.put("/api/settings/prompts/{prompt_id}")
    def put_prompt(prompt_id: str, body: PromptBody) -> JSONResponse:
        return _changed_prompt(prompt_id, lambda loader: loader.save(body.text))

    @app.post("/api/settings/prompts/{prompt_id}/restore")
    def restore_prompt(prompt_id: str) -> JSONResponse:
        return _changed_prompt(prompt_id, lambda loader: loader.restore())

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
                except ValueError as exc:
                    return _json({"detail": str(exc)}, 429)
            else:
                held = rt.playback_release(body.holder, body.media or None)
        except RuntimeError:  # closed between the check and the call
            raise HTTPException(503, "the scene runtime is not running") from None
        return _json({"holder": body.holder, "leases": [lease.media_id for lease in held]})

    # -- the timeline (post-S13 D7): the scene list, earlier scenes view-only, history, export -------------

    def exports() -> ExportJobs:
        runtime()
        return holder["exports"]

    def row_model(row: Any) -> dict[str, Any] | None:
        return scene_models.view(scene_models.SceneModel.from_json(getattr(row, "model", None)))

    def scene_or_404(rt: Any, epoch: int) -> tuple[Any, str]:
        found = next(((row, started) for row, started in rt.scene_list() if row.epoch == epoch), None)
        if found is None:
            raise HTTPException(404, "no such scene")
        return found

    @app.get("/api/scenes")
    def scenes() -> JSONResponse:
        rt, lib = runtime(), library()
        current = rt.snapshot().epoch
        by_epoch: dict[int, list[SessionRecord]] = {}
        for record in rt.scene_records():
            by_epoch.setdefault(record.epoch, []).append(record)
        chosen = active_takes(rt)
        items = [scene_summary(lib, row, started, by_epoch.get(row.epoch, []), current, chosen)
                 for row, started in rt.scene_list()]  # fmt: skip
        return _json({"current": current, "scenes": items[::-1]})  # newest first

    @app.get("/api/scenes/{epoch}")
    def scene_detail(epoch: int) -> JSONResponse:
        rt, lib = runtime(), library()
        row, started = scene_or_404(rt, epoch)
        records = rt.scene_records(epoch)
        chosen = active_takes(rt, epoch)
        segments, _, missing = scene_media(lib, records, chosen)
        snap = rt.snapshot()
        current = epoch == snap.epoch
        return _json({
            "scene": scene_summary(lib, row, started, records, snap.epoch, chosen),
            "segments": segments,  # every playable segment, oldest first (the player's timeline)
            "missing": [m.to_json() for m in missing],  # published segments whose video is gone
            "revisions": _with_takes([_revision_view(r, lib, light=True, scene_model=row_model(row))
                                      for r in records], chosen),  # fmt: skip
            # Post-S13 R1: each segment's takes (an earlier scene's are listed, never switched).
            "takes": takes.slot_views(records, chosen, snap.head_slot if current else None,
                                      live=current and str(snap.epoch_status) == "ready"),
        })  # fmt: skip

    @app.get("/api/history")
    def history(limit: int = HISTORY_LIMIT) -> JSONResponse:
        rt, lib = runtime(), library()
        records = rt.scene_records(limit=min(max(int(limit), 1), HISTORY_LIMIT))
        models = scene_models_of(rt)
        return _json({"current": rt.snapshot().epoch,
                      "revisions": _with_takes([_revision_view(r, lib, light=True, scene_model=models.get(r.epoch))
                                                for r in records], active_takes(rt))})  # fmt: skip

    @app.post("/api/scenes/{epoch}/export")
    def export_scene(epoch: int) -> JSONResponse:
        rt, lib = runtime(), library()
        scene_or_404(rt, epoch)
        _, clips, missing = scene_media(lib, rt.scene_records(epoch), active_takes(rt, epoch))
        try:
            job = exports().start(epoch, clips, missing)
        except ExportBusy as exc:
            return _json({"detail": str(exc)}, 409)
        except ExportError as exc:
            return _json({"detail": str(exc)}, 422)
        return _json(job.view(), 202)

    @app.get("/api/exports/{export_id}")
    def export_status(export_id: str) -> JSONResponse:
        job = exports().get(export_id)
        if job is None:
            raise HTTPException(404, "no such export")
        return _json(job.view())

    @app.get("/api/exports/{export_id}/file")
    def export_file(export_id: str) -> Response:
        jobs = exports()
        path, job = jobs.download_path(export_id), jobs.get(export_id)
        if path is None or job is None:
            raise HTTPException(404, "this export is not ready, or it was already downloaded (export the scene again)")
        # Removed once it was sent completely (a temporary file); an interrupted download can be retried.
        return FileResponse(path, media_type="video/mp4", filename=job.view()["file_name"],
                            headers={**NO_STORE, "X-Content-Type-Options": "nosniff"},
                            background=BackgroundTask(jobs.downloaded, export_id))  # fmt: skip

    # -- deleting scenes, segments and history (post-S13 X1) ---------------------------------------------

    def _deletion(change: Callable[[], dict[str, Any]], status: int = 200) -> JSONResponse:
        try:
            return _json(change(), status)
        except KeyError as exc:
            detail = exc.args[0] if exc.args and isinstance(exc.args[0], str) else "no such scene, segment or entry"
            return _json({"detail": detail}, 404)
        except SubmissionRejected as exc:
            return _json({"detail": str(exc)}, 409)
        except RuntimeError:
            raise HTTPException(503, "the scene runtime is not running") from None

    def _export_epochs(view: Mapping[str, Any]) -> set[int] | None:
        return None if view["kind"] == "all" else {*view["epochs"], *([view["epoch"]] if view["epoch"] else [])}

    @app.get("/api/deletion")
    def deletion_preview(kind: str, epoch: int | None = None, slot: int | None = None,
                         revision: int | None = None) -> JSONResponse:  # fmt: skip
        """What a delete would remove (counts, disk space, what is in use now); nothing changes."""

        def preview() -> dict[str, Any]:
            view = runtime().delete_preview(kind, epoch=epoch, slot=slot, revision=revision)
            files, size = exports().epoch_files(_export_epochs(view))
            return {**view, "exports": {"files": files, "bytes": size}, "files": view["files"] + files,
                    "bytes": view["bytes"] + size}  # fmt: skip

        return _deletion(preview)

    def _delete(kind: str, body: DeleteBody, **target: int) -> JSONResponse:
        if not body.confirm:
            return _json({"detail": "a delete needs the page's confirmation"}, 422)

        def run() -> dict[str, Any]:
            report = runtime().delete(kind, **target)
            files, size = exports().discard_epochs(_export_epochs(report))  # its scene changed: the export is stale
            freed = report["freed"]
            return {**report, "freed": {"files": freed["files"] + files, "bytes": freed["bytes"] + size}}

        return _deletion(run)

    @app.delete("/api/scenes")
    def delete_all_scenes(body: DeleteBody) -> JSONResponse:
        return _delete("all", body)

    @app.delete("/api/scenes/{epoch}")
    def delete_scene(epoch: int, body: DeleteBody) -> JSONResponse:
        return _delete("scene", body, epoch=epoch)

    @app.delete("/api/scenes/{epoch}/segments/{slot}")
    def delete_segment(epoch: int, slot: int, body: DeleteBody) -> JSONResponse:
        return _delete("segment", body, epoch=epoch, slot=slot)

    @app.delete("/api/history/{revision}")
    def delete_history_entry(revision: int, body: DeleteBody) -> JSONResponse:
        return _delete("entry", body, revision=revision)

    # -- media -----------------------------------------------------------------------------

    @app.api_route("/media/{media_id}/{content}/{file_name}", methods=["GET", "HEAD"])
    def media(media_id: str, content: str, file_name: str, request: Request) -> Response:
        """Post-S13 MC1: the URL the views hand out; ``content`` is the file's content tag (``action.fmp4``: of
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
            tools = getattr(runtime().media, "tools", None)
            if tools is None:
                raise HTTPException(503, "the media tools are not available")
            try:
                body = fragmented_mp4(tools, resolved.path, Path(runtime().media.published_root).parent)
            except (FFmpegError, OSError) as exc:
                raise HTTPException(503, f"the segment could not be prepared: {exc}"[:200]) from None
            return Response(body, media_type="video/mp4", headers=headers)
        return FileResponse(resolved.path, media_type=resolved.content_type, headers=headers)

    # -- diagnostics -------------------------------------------------------------------------

    @app.get("/api/scene-context")
    def scene_context() -> JSONResponse:
        return _json(scene_context_view(runtime().snapshot()))

    @app.get("/api/director/context")
    def director_context() -> JSONResponse:
        return _json(director_context_view(runtime().snapshot()))

    @app.get("/api/director/status")
    def director_status() -> JSONResponse:
        rt = runtime()
        snap = rt.snapshot()
        status_fn = getattr(rt.director, "status", None)
        if status_fn is not None:
            status = asdict(status_fn())
        else:
            status = {"model_id": snap.director_id, "bundle_id": snap.director_id, "multimodal_validated": None,
                      "prompt_revision": snap.director_prompt_sha256}  # fmt: skip
        models = getattr(rt, "models", None) or {}
        director_models = None
        if models:
            director_models = {**models.get("director", {}), "last_known_good": models.get("last_known_good"),
                               "launch_id": models.get("launch_id")}  # fmt: skip
        return _json({**status, "models": director_models, "context_health": context_health(snap)})

    if dist.is_dir():
        app.mount("/", StaticFiles(directory=dist), name="web")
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


def uvicorn_config(settings: Settings, *, warm_up: bool = True) -> uvicorn.Config:
    """Server configuration; the bind host is always the IPv4 loopback address.

    ``warm_up`` (the default for a launch) starts the GPU worker with the app (S13). Run it with :class:`AppServer`, which ends the open event streams
    when shutdown begins; ``timeout_graceful_shutdown`` only bounds a request that still hangs.
    """
    return uvicorn.Config(
        create_app(settings, runtime_factory=functools.partial(default_runtime_factory, warm_up=warm_up)),
        host=settings.host,
        port=settings.port,
        log_level="info",
        proxy_headers=False,
        server_header=False,
        timeout_graceful_shutdown=3,
    )
