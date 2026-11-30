"""Runtime driver: runs the pure coordinator's effects against the real services (S06).

:class:`SceneRuntime` is the single writer around one :class:`~..domain.coordinator.Coordinator`:
every input event is handled under one lock, in arrival order, and produces ordered
:class:`~..domain.types.StateEvent` values (kept in a bounded log for SSE, S07) plus effects. Effects
run off the caller's thread on two lanes, each one worker thread:

* ``director`` - :class:`DirectorPort` (the resident CPU llama.cpp director);
* ``gpu`` - one render transaction step at a time: :class:`RendererPort` (the resident LTX
  worker client) and :class:`MediaPort` (FFmpeg packaging).

``commit`` effects (the atomic bundle publish) run synchronously inside the critical section,
so no event (a new upload, say) can interleave between the coordinator's last stale check and
the rename; ``inline`` housekeeping (removing a superseded or failed job's staging directory,
a few files) also runs there, before the step's state events are signalled.

Nothing here imports torch. The FastAPI app (S07) calls :meth:`SceneRuntime.submit_seed`,
:meth:`SceneRuntime.submit_instruction`, :meth:`SceneRuntime.snapshot` and
:meth:`SceneRuntime.events_after` from its worker threads, never from the event loop.

The GPU worker's progress (phases and diffusion steps) is delivered to the
coordinator as :class:`~..domain.types.RenderProgress` events (``job.progress`` on the SSE stream); a
submission carries the scene size (a new scene) and whether the director is off (a direct prompt).

Scene references: reference images come with a starting image (:meth:`SceneRuntime.submit_seed`)
or later (:meth:`SceneRuntime.add_reference` and the other reference operations). Each is normalized into
the managed uploads (no metadata, long side at most 2048, never cropped) before the coordinator sees the
change; the current set is held for the scene's life, its director descriptions are cached in SQLite, and
a render request carries the revision's set in its optional ``references`` key (verified by SHA-256 first;
not attached to the render). Nothing here logs a label.

Identity hold: a server-side preference (``preferences`` key ``identity_hold``, default
``references.IDENTITY_HOLD_DEFAULT``). The reference adapter's LoRA is fused only into the identity-hold GPU
bundle (I5b): the runtime knows both bundle ids (``hold_bundles``), switching the preference asks the
coordinator for the other bundle (applied between transactions) and the GPU client starts a worker for it
before the next render, so a change applies from the next segment and the plain bundle is exactly the one
without the adapter. When it is on and the launch loaded a usable MSR reference adapter, the request names the adapter
(``reference_adapter``), carries the references in MSR slot order (the user's usable set, else the starting
image as reference 1), its prompt gets the slot convention (``references.reference_prompt``) and a
continuation carries no scene reference guide. Every render's choice is recorded in its recipe record
(``RenderOutcome.recipe`` -> ``scenes.recipe_json``).

Identity hold has one mechanism, I5's Licon MSR adapter (as above). Post-S13 W37 removed the second one,
Lightricks' IC-LoRA Ingredients (I7), with its per-scene switch to the official LTX transformer (I8): the Owner's
stored choice of mechanism (``identity_hold_mechanism``) was dropped by migration 24, and a scene of an earlier build
that rendered on the official transformer reads and shows as it was recorded (``application/scene_model.py``).

Identity LoRA bindings: ``identity_loras`` are the identity LoRAs the launch loaded;
:meth:`SceneRuntime.bind_reference_lora` binds one to a subject reference from the next revision. The
coordinator inserts the bound triggers into director prompts (``domain/lora_bindings.py``); the worker request has no
new key, and without a binding it is exactly what it was.

Cast LoRAs per segment (the Owner's decision "a LoRA enters a scene only with its cast actor" and his
agreement that "the video model and lora being segment based"): an identity LoRA given to a cast actor is fused only
into the renders whose revision's reference set holds that actor (``lora_bindings.cast_lora_ids``); a
loaded one given to no actor is fused into every render, as before L1, except a trained (person) LoRA, which only its
actor's segments fuse (L1c; the actors' LoRAs are observed from the cast at each step, ``ActorLorasObserved``, so giving
a LoRA to an actor or taking it away applies from the next render). Every model selection derives, for each base bundle
(the plain one and each identity-hold one, selected without identity LoRAs), the bundle of every set of loaded identity
LoRAs (``cast_bundles``, ``resolver.with_cast``, the worker variants naming the set in ``IATDN_GPU_WORKER_CAST_LORAS``);
the coordinator names it in each job. The scene's MODEL (its base bundle) never changes inside a scene; an
actor added to or removed from a running scene changes the LoRAs from its next revision on: before that render the GPU
lane reports ``switching_model`` and switches the worker (one reload). The reason
this is safe: like MSR's per-segment switch (I5b) a transaction renders, validates and publishes with one bundle, the
switch runs between transactions (the client's job lock; never two workers), and a continuation is conditioned on
published media (the anchor and the motion prefix), never on worker state.

Hold opening look: a server-side preference (``preferences`` key ``tone_hold``, default
``tone_hold.DEFAULT``, :meth:`SceneRuntime.set_tone_hold`). Every render's tone plan (``application/tone_hold.py``:
the scene's anchor look, from the upload or the latest requested lighting change, tracked whether the switch is
on or off) is recorded under ``recipe_json["tone_hold"]``; with the switch on, the request carries the anchor
look in its optional ``tone_hold`` key and the worker's report is recorded as ``applied``. A direction the director
marks ``lighting_requested`` is not held and re-anchors the look. Off: the request is exactly what it was.

The cast: ``cast`` is the launch's :class:`~..cast.library.CastLibrary` (actors, photos, boxes,
crops, captions drafted by the director in the background). :meth:`SceneRuntime.add_actor_reference` (and
``submit_seed(actors=...)``) fills a subject slot from an actor: its primary crop normalized into the managed uploads,
the actor's name as the label, its crops as the slot's views (verified by SHA-256 at each render; a view whose crop
changed or is gone is left out) and its LoRA bound through the I6 binding when this
launch loaded it. Without actors nothing differs from before.

Keyframe directions (post-S13 W41, ``application/runtime_keyframes.py``; they supersede the end-frame hold, H1): a
direction or an opening is sent with an optional end keyframe the Owner made (an image-model edit, Generate, an upload,
or a frame of a segment or of a video-model preview), approved with the words in one submit. The director sees the
start and the keyframe with the words; the render carries the keyframe as its last conditioning item (a guide at the
last render frame, strength 1.0), copied into ``<media>\\keyframes\\<job id>`` so that it lives as long as its segment;
``recipe_json["keyframe"]`` records what was done with it. A direction without one renders exactly as before. An
earlier build's held segments keep their ``recipe_json["hold"]`` record and their stills under ``<media>\\holds``
(read and pruned only). klein, resident after a keyframe edit, is released when the scene ends, when video work needs
its room, rendering is paused for a starting image or a training, and at close.

The scene's GPU bundle (``application/scene_model.py``): recorded when a scene starts (:meth:`SceneRuntime
.submit_seed`): the launch's bundle, or MSR's identity-hold bundle, and what it is made of (``sessions.model_json``).

Segment length and parts: inside a render's GPU turn, before the request is built, the runtime asks the
worker for the duration head's prediction for the exact prompt it will render (``predict_length``; the render then
reuses the prompt's encoding) and snaps it to a recipe length (``recipe.snap_length``); without a head, or when the
prediction fails, the segment renders the longest segment and ``recipe_json["length"]`` says why. W38: the longest
segment (whole seconds, 2-20 s, 20 by default) and predicting the length (on by default; off: every segment is the
longest) are preferences (:meth:`SceneRuntime.set_segment_length`), read at each render, and the director is told the
longest as context (``Director.set_shot_length``). A body
redo keeps its take's length. ``fixed_length`` (tests and harnesses) renders every new segment at one length. A
server-side preference (``preferences`` key ``split_directions``, default :data:`SPLIT_DEFAULT`,
:meth:`SceneRuntime.set_split_directions`) makes each director-on direction a split request first
(``Director.split_direction``); the coordinator makes the beats parts (see ``domain/coordinator.py``).

Scene memory (S10) is SQLite (:class:`~..persistence.store.SqliteSceneStore`): every step's
changes are saved in one transaction inside the same critical section, so a publish (the
rename) is followed by its commit before any other event is handled. On construction,
:func:`~..persistence.recovery.recover` restores the last fully committed head and context
and marks interrupted work non-publishable before the lanes start.
"""

from __future__ import annotations

# The runtime's parts live in the runtime_* modules beside this one; these are the names other code imports from here.
from i_am_the_director_now.domain.coordinator import SubmissionRejected
from i_am_the_director_now.application.runtime_bundles import (
    GpuSelection,
    HoldOptions,
    add_cast_variants,
    identity_hold_options,
    identity_loras_of,
    picks_subset,
)
from i_am_the_director_now.application.runtime_core import SceneRuntime
from i_am_the_director_now.application.runtime_ports import (
    DirectorPort,
    FFmpegMedia,
    MediaPort,
    NormalizedUpload,
    Published,
    ReferenceUpload,
    RendererPort,
    ServiceDirector,
    StagedAnchor,
)
from i_am_the_director_now.application.runtime_startup import (
    record_lora_detections,
    start_cast,
    start_scene_runtime,
)
from i_am_the_director_now.application.runtime_support import (
    DEFAULT_RENDER_TIMEOUT_S,
    EVENT_LOG_LIMIT,
    GC_INTERVAL_S,
    GPU_HANDOFF_WAIT_S,
    GPU_LABELS,
    GPU_LOADING_IMAGE,
    GPU_RESTARTING,
    LOADING_MODEL_PHASE,
    MAX_JOB_ERROR_CHARS,
    PROMPT_PHASE,
    SPLIT_DEFAULT,
    SPLIT_PREFERENCE_KEY,
    UPLOAD_ID_RE,
    StoreDescriptionCache,
    _with_verified_views,
    clip_error,
    director_references,
    proposal_from,
    take_frames,
)
from i_am_the_director_now.persistence.recovery import ids_after_existing_media
from i_am_the_director_now.persistence.store import SqliteSceneStore

__all__ = [
    "DirectorPort",
    "FFmpegMedia",
    "MediaPort",
    "RendererPort",
    "SceneRuntime",
    "ServiceDirector",
    "SqliteSceneStore",
    "SubmissionRejected",
    "ids_after_existing_media",
    "proposal_from",
    "start_scene_runtime",
]
