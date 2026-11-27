"""What the route modules share: the state create_app passes them, the JSON response and the render profiles."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastapi.responses import JSONResponse

from i_am_the_director_now.inference import recipe
from i_am_the_director_now.server.idempotency import Idempotency
from i_am_the_director_now.server.media_library import MediaLibrary
from i_am_the_director_now.settings import Settings


NO_STORE = {"Cache-Control": "no-store"}

# The validated render profiles, one per size. A preference is
# one of these, never free-form; ``action_s`` is the measured warm action render time on the target
# PC (recipe.MEASURED_ACTION_S, docs/build-provenance.md D5d), for a ``action_frames`` (12 s) segment.
# Segments are 2-10 s long; ``action_s_per_10s`` scales that time to a 10 s part by its frame count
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


def _json(body: Any, status: int = 200, headers: dict[str, str] | None = None) -> JSONResponse:
    return JSONResponse(body, status_code=status, headers={**NO_STORE, **(headers or {})})


@dataclass(frozen=True)
class RouteContext:
    """The state create_app shares with every route module, passed to each ``register`` function.

    The launch's settings, token, SSE id namespace, page file and heartbeat; the idempotency cache; the size
    preference, its lock and the supported sizes; ``holder``, which the lifespan fills (the runtime, the media
    library, the exports, the stop event); the accessors of the running runtime and its media library; and
    ``incoming``, a fresh path for a received file in the runtime's uploads folder.
    """

    settings: Settings
    token: str
    stream: str
    index_file: Path
    heartbeat_s: float
    idempotency: Idempotency
    preferences_lock: Any
    preferences: dict[str, int]
    supported: list[dict[str, int]]
    holder: dict[str, Any]
    runtime: Callable[[], Any]
    library: Callable[[], MediaLibrary]
    incoming: Callable[[Any], Path]
