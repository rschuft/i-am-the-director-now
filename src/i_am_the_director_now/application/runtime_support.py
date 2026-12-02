"""The scene runtime's shared pieces: its constants, small helpers, the worker lanes and the GPU labels."""

from __future__ import annotations

import functools
import hashlib
import logging
import queue
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import i_am_the_director_now.domain.references as refs
from i_am_the_director_now import page_errors
from i_am_the_director_now.domain.types import (
    Effect,
    Proposal,
    ReferenceImage,
    SessionRecord,
)
from i_am_the_director_now.domain.user_error import words_or_none
from i_am_the_director_now.inference import recipe
from i_am_the_director_now.inference.protocol import Complete, RenderRequest
from i_am_the_director_now.media.leases import UPLOAD_ID_RE
from i_am_the_director_now.steering.director import DescriptionKey, DirectorReference, DirectorResult

if TYPE_CHECKING:
    from i_am_the_director_now.application.runtime_core import SceneRuntime


DEFAULT_RENDER_TIMEOUT_S = 1800.0
# Split director-on directions into parts when the user turns it on. OFF by default, by a predeclared measured
# rule: on the target PC the director split both multi-beat directions into their beats, but
# it also split one single long action in two ("... leading it by its rope" / "the yak plods after her step by step").
# Off, every direction is one segment whose length still follows its action.
SPLIT_PREFERENCE_KEY = "split_directions"
# Post-S13 W38: the segment length settings (preferences; recipe.LONGEST_DEFAULT_S / PREDICT_LENGTH_DEFAULT when
# none is stored): the longest segment in whole seconds, and whether each segment's length is predicted from its
# prompt. Both apply from the next segment's render.
LONGEST_PREFERENCE_KEY = "longest_segment_s"
PREDICT_PREFERENCE_KEY = "predict_length"
# A segment's ``recipe_json["length"]["source"]`` when predicting is off (it renders the longest), and its reason.
LENGTH_LONGEST = "longest"
PREDICTION_FAILED = "the prediction failed (the log has the details)"
PREDICT_OFF = "Predict length from the prompt is off (Settings), so every segment is the longest"
# Render steps the runtime itself reports as progress phases (the worker reports its own), so the header
# names what runs between a render's start and the worker's first phase.
PROMPT_PHASE = "encoding_prompt"  # the length prediction: the worker encodes the prompt, then the duration head
# The render will load the video model (post-S13 W18: nothing loads it ahead of need): no worker serves its bundle yet
# (the first render of a run, a switch), or the worker serving it has not rendered yet (the eager restart after a
# crash, an early I8 switch: it loads nothing until a render needs it).
LOADING_MODEL_PHASE = "loading_model"
SPLIT_DEFAULT = False
EVENT_LOG_LIMIT = 2048
# The reclaimer also runs on this timer: browser leases expire and deferred (open-handle)
# removals are retried even when no publish happens. Each run scans a bounded tree (ms).
GC_INTERVAL_S = 60.0
_STOP = object()


def starts_scene(method: Callable[..., Any]) -> Callable[..., Any]:
    """The runtime method prepares and delivers a scene start: it holds its place on the GPU meanwhile
    (``GpuOwner.starting_scene``), or is refused before anything changes."""

    @functools.wraps(method)
    def call(self: Any, *args: Any, **kwargs: Any) -> Any:
        self._check_open()
        with self._gpu.starting_scene():
            return method(self, *args, **kwargs)

    return call


def writes_uploads(method: Callable[..., Any]) -> Callable[..., Any]:
    """A runtime method that writes managed uploads before the scene takes them (normalized pictures, cut crops):
    while it runs, Settings > Storage's Delete history removes no upload without a scene (W28: one of these may be
    its file, written but not yet recorded). The count changes under ``_writers_lock``, which the removal holds."""

    @functools.wraps(method)
    def counted(self: Any, *args: Any, **kwargs: Any) -> Any:
        with self._writers_lock:
            self._upload_writers += 1
        try:
            return method(self, *args, **kwargs)
        finally:
            with self._writers_lock:
                self._upload_writers -= 1

    return counted


MAX_JOB_ERROR_CHARS = 4000


def take_frames(record: SessionRecord) -> int:
    """A published take's length (its record's ``render_profile.frames``; a take made before D6 has the
    fixed 288)."""
    frames = record.render_profile.frames
    return frames if frames in recipe.SEGMENT_LENGTHS else recipe.SEGMENT_FRAMES


def clip_error(text: str, limit: int = MAX_JOB_ERROR_CHARS) -> str:
    """Bound a failure text, keeping its first line (the summary) and its END (a crash report's
    exception line comes last), never just the head."""
    if len(text) <= limit:
        return text
    head = text.split("\n", 1)[0][: limit // 4]
    marker = "\n[...]\n"
    return head + marker + text[-(limit - len(head) - len(marker)) :]


def proposal_from(result: DirectorResult) -> Proposal:
    src = result.source
    return Proposal(
        mode=result.mode,
        original_text=result.original_text,
        prompt=result.prompt,
        enhanced=result.enhanced,
        failure_reason=result.failure_reason,
        image_sha256=src.image_sha256,
        anchor_id=src.anchor_id,
        epoch=src.epoch,
        context_revision=src.context_revision,
        prompt_sha256=src.system_prompt_sha256,
        director_id=src.director_bundle_id,
        director_ms=result.timings.total_ms,
        appearance=result.appearance,
        appearance_origin=result.appearance_origin,
        appearance_prompt_sha256=result.appearance_prompt_sha256,
        appearance_references=getattr(result, "appearance_references", None),
        reference_descriptions=getattr(result, "reference_descriptions", None),
        appearance_people=getattr(result, "appearance_people", None),
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class StoreDescriptionCache:
    """The director's reference descriptions, cached in SQLite; writes go through the runtime."""

    def __init__(self, runtime: SceneRuntime) -> None:
        self._runtime = runtime

    def get(self, key: DescriptionKey) -> str | None:
        if self._runtime.closed:
            return None
        return self._runtime.store.reference_description(key.sha256, key.role, key.request_sha256, key.director_id)

    def put(self, key: DescriptionKey, text: str) -> None:
        with self._runtime._lock:
            if not self._runtime.closed:
                self._runtime.store.save_reference_description(key.sha256, key.role, key.request_sha256,
                                                               key.director_id, text)  # fmt: skip


def director_references(references: Sequence[ReferenceImage]) -> tuple[DirectorReference, ...]:
    """The director's view of a revision's references (as used: a person or face crop), each marked Face only when its
    switch is on."""
    return tuple(DirectorReference(slot, r.role, r.label, Path(r.path), r.sha256, refs.face_only(r))
                 for slot, r in enumerate(references, 1))  # fmt: skip


# --- runtime -----------------------------------------------------------------------------


class _Lane:
    """One worker thread executing one lane's effects in order."""

    def __init__(
        self,
        name: str,
        run: Callable[[Effect], None],
        on_fault: Callable[[str], None],
        on_done: Callable[[Effect], None] = lambda _: None,
    ) -> None:
        self._queue: queue.Queue[Any] = queue.Queue()
        self.running: Any = None  # W45: the item being run now (None: idle)
        self._run = run
        self._on_fault = on_fault
        self._on_done = on_done
        self.thread = threading.Thread(target=self._loop, name=f"scene-{name}", daemon=True)
        self.thread.start()

    def put(self, effect: Effect) -> None:
        self._queue.put(effect)

    def pending(self) -> bool:
        """True while an item waits (not the one running)."""
        return not self._queue.empty()

    def items(self) -> list[Any]:
        """W45: the items waiting now (not the one running), in order."""
        with self._queue.mutex:
            return [item for item in self._queue.queue if item is not _STOP]

    def stop(self) -> None:
        self._queue.put(_STOP)

    def _loop(self) -> None:
        while True:
            item = self._queue.get()
            if item is _STOP:
                return
            self.running = item
            try:
                self._run(item)
            except Exception as exc:  # noqa: BLE001 - a driver defect; surfaced, the lane keeps serving
                self._on_fault(f"{self.thread.name}: {type(exc).__name__}: {exc}"[:1000])
            finally:
                self.running = None
                self._on_done(item)  # the effect no longer uses its inputs (server holds)


@dataclass
class _JobState:
    request: RenderRequest | None = None
    complete: Complete | None = None


class _RestartGpu:
    """A GPU-lane item that starts the GPU worker again right after a crash, ahead of the re-run's render (the re-run
    is first in line, so the worker is needed at once; its render loads the video model)."""


class _PrepareGpu:
    """A GPU-lane item that does the outstanding early work (:meth:`SceneRuntime._run_prepare`)."""


# What the page shows while the GPU lane works ahead (``gpu.indicator``), and its words.
GPU_LOADING_IMAGE = "loading_image_model"
GPU_UNLOADING_VIDEO = "unloading_video_model"  # ADR 0031: the worker stops so the image model can load
GPU_RESTARTING = "restarting"  # the worker crashed; it is started again at once
GPU_HANDOFF_WAIT_S = 120.0  # how long an exclusive job waits for the lane's grant (a klein load may be in flight)
GPU_LABELS = {
    GPU_LOADING_IMAGE: "The image model is making an end picture…",
    GPU_UNLOADING_VIDEO: "Unloading the video model for the end picture; it loads again for the next segment…",
    GPU_RESTARTING: "Restarting the video worker…",
}


def device_free_gib() -> float | None:
    """The card's free memory now (GiB), device-wide (``device_memory.read``, ADR 0031), or None when it cannot be read.
    The GPU owner's hand-overs use it. Under the measurement-only VRAM cap (``inference/vram_cap.py``) it is the capped
    card's free memory."""
    from i_am_the_director_now.inference import vram_cap

    card = vram_cap.read_card(vram_cap.cap_gib())
    return None if card is None else card.free_gib


def director_failure(exc: Exception) -> str:
    """Why a director call failed, for its record: the plain words of a director that could not be started at its first
    use as they are, anything else with its class. The page shows ``page_errors.stored_words`` of it."""
    from i_am_the_director_now.domain.coordinator import SubmissionRejected

    words = words_or_none(exc) if isinstance(exc, SubmissionRejected) else None
    return words or page_errors.recorded(exc)


def host_memory_now() -> Any:
    """W56: the computer's memory now (``host_memory.Memory``: RAM available, commit and its limit), or None when it
    cannot be read. The GPU lane's check before the video worker fills its weights (``GpuOwner.check_video_memory``)
    uses it."""
    from i_am_the_director_now import host_memory

    return host_memory.read()


_startup_log = logging.getLogger("i_am_the_director_now.startup")
_log = logging.getLogger("i_am_the_director_now.runtime")  # W4: what a plain note leaves out
