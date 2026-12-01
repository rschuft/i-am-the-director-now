"""What the route modules share: the state create_app passes them, the JSON response and the render profiles."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from fastapi.responses import JSONResponse

from i_am_the_director_now.domain.user_error import words_or_raise
from i_am_the_director_now.inference import recipe
from i_am_the_director_now.server.idempotency import Idempotency
from i_am_the_director_now.server.media_library import MediaLibrary
from i_am_the_director_now.settings import Settings

if TYPE_CHECKING:
    from i_am_the_director_now.application.runtime_core import SceneRuntime


NO_STORE = {"Cache-Control": "no-store"}

# The validated render profiles, one per size. A preference is
# one of these, never free-form; ``action_s`` is the measured warm action render time on the target
# PC (recipe.MEASURED_ACTION_S), for a ``action_frames`` (12 s) segment.
# Segments are 2 s up to the longest-segment setting (W38: 20 s by default); ``action_s_per_10s`` scales that time to a
# 10 s part by its frame count, a fixed unit (an estimate the page labels as such; the real time of each part is in its
# record).
ESTIMATE_PART_FRAMES = 10 * recipe.FPS
PROFILES: tuple[dict[str, Any], ...] = tuple(
    {
        "width": w,
        "height": h,
        "fps": recipe.FPS,
        "action_frames": recipe.SEGMENT_FRAMES,
        "action_s": recipe.MEASURED_ACTION_S[(w, h)],
        "action_s_per_10s": round(recipe.MEASURED_ACTION_S[(w, h)] * recipe.render_frames(
            prefix=True, output_frames=ESTIMATE_PART_FRAMES) / recipe.CONTINUATION_RENDER_FRAMES),
        "default": (w, h) == recipe.DEFAULT_SIZE,
    }
    for w, h in recipe.SIZES
)


def _json(body: Any, status: int = 200, headers: dict[str, str] | None = None) -> JSONResponse:
    return JSONResponse(body, status_code=status, headers={**NO_STORE, **(headers or {})})


def gated(call: Callable[[], Any], done: Callable[[Any], tuple[int, dict[str, Any]]],
          refused: Callable[[str], tuple[int, dict[str, Any]]] | None = None,
          extra: Callable[[], dict[str, Any]] | None = None) -> tuple[int, dict[str, Any]]:  # fmt: skip
    """W16: run an operation through its model gate (``runtime_downloads.models_gate``): 409 with ``models_needed`` (the
    question; nothing happened), 202 with ``download`` (the user said yes: the operation runs after the download),
    ``done(result)`` when it ran now, ``refused(text)`` (default 409) for a rule it broke. ``extra``: more of the body."""
    from i_am_the_director_now.domain.coordinator import SubmissionRejected
    from i_am_the_director_now.application.runtime_downloads import Downloading
    from i_am_the_director_now.models.downloads import ModelsNeeded

    more = extra or (lambda: {})
    try:
        result = call()
    except ModelsNeeded as exc:
        return 409, {"detail": words_or_raise(exc), "models_needed": exc.offer, **more()}
    except SubmissionRejected as exc:
        return refused(words_or_raise(exc)) if refused is not None else (409, {"detail": words_or_raise(exc), **more()})
    if isinstance(result, Downloading):
        return 202, {"download": result.view, "waiting": True, **more()}
    return done(result)


def declined_ops(offer: dict[str, Any] | None) -> set[str]:
    """The operations a question asked for (a combined question names several)."""
    if offer is None:
        return set()
    return set(offer.get("operations") or [offer["operation"]])


def direction_gates(rt: Any, download: bool | None, direct: bool = False) -> list[Any]:
    """W16: a direction's models: the length model when this scene has not answered yet; W17: the director's model
    when the direction is directed (``direct``: the words as typed need no director). A No is applied here (the
    scene renders at the longest; without the director or the video model it is not sent) and leaves no gate.
    (A direction, a redo, W42: a storyboard's beats.)"""
    from i_am_the_director_now.domain.coordinator import SubmissionRejected
    from i_am_the_director_now.models import downloads as dl

    gates = [rt.video_model_gate(), rt.director_gate(not direct), rt.length_gate(new_scene=False)]
    if download is False:
        ops = declined_ops(rt.needed_offer(gates))
        if dl.VIDEO in ops:
            raise SubmissionRejected(dl.OPERATIONS[dl.VIDEO].no)
        if dl.DIRECTOR in ops:
            raise SubmissionRejected(dl.DIRECTOR_DECLINED["direction"])
        if dl.LENGTH in ops:
            rt.decline_length(rt.snapshot().epoch)
        return []
    return gates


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
    runtime: Callable[[], SceneRuntime]  # W46a: every route calls the runtime's declared methods directly
    library: Callable[[], MediaLibrary]
    incoming: Callable[[Any], Path]
