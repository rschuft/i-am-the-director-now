"""An actor's portrait made by their LoRA (post-S13 P1, the Owner's decision of 2026-11-25).

An actor whose identity LoRA is bound but who has no cropped photo cannot join a scene: a scene slot is filled from a
cropped photo (``CastLibrary.scene_material``), and Generate sends the actor's face picture. So, when an actor's LoRA
training finishes, the app renders ONE portrait with that LoRA, locally, and adds a frame of it to the actor's photos,
already cropped; for an actor whose LoRA already exists the Cast offers "Make portrait", which does the same.

**How it is rendered.** The LoRA is an LTX video LoRA (the image models cannot use it), so the portrait is one render
on the resident LTX GPU worker through the existing render path (:meth:`SceneRuntime.render_portrait`): a seeded opening
whose first frame is a plain studio backdrop the app draws (:func:`backdrop`, no person in it) and whose prompt has the
actor, called by the LoRA's trigger, step in front of it and face the camera (:data:`PROMPT`), at :data:`SIZE` for
:data:`FRAMES` published frames on the plain GPU bundle (the launch's models, the trained LoRAs fused). No scene is
involved: the render runs while rendering is paused (a training holds the pause through its restart; "Make portrait"
takes it itself and is refused, like every GPU job, while a segment is being made or another GPU job runs).

**Which frame.** Every :data:`SAMPLE_EVERY`-th decoded frame from frame :data:`FIRST_FRAME` on is given to the Cast's
face detector (YuNet, ``cast/faces.py``). A frame is a candidate when the detector finds exactly one face, the face is
at least :data:`MIN_FACE_FRACTION` of the frame's height and lies wholly inside the frame (a person still stepping in is
cut by the edge). The candidate with the highest detector score is taken (a later frame on a tie): the face the
detector is surest of, which is the clearest frontal face. Without a candidate no photo is added and the Cast says so.

**What it becomes.** The frame is added like an uploaded photo (``CastLibrary.add_portrait``: stored, the face
detector's head-and-shoulders box and crop, a caption drafted) and marked in ``actor_photos.portrait_json`` with the
LoRA id, the seed, the size, the length, the frame and its face score; the Cast shows it as "Portrait made by LoRA
<id>" and it is deleted like any photo. Each try renders with a new seed.

Working files live in ``<media root>\\portraits\\<job id>\\`` (inside the worker's allowed root, outside the areas the
media reclaimer manages) and are removed when the job ends (and the whole folder at the next start). Nothing here logs a
name, a trigger or a path of the cast.
"""

from __future__ import annotations

import logging
import random
import shutil
import threading
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from i_am_the_director_now.cast import geometry as geo

_log = logging.getLogger("i_am_the_director_now.cast")

ROOT_DIR = "portraits"  # under the media root
SIZE = (1024, 576)  # a recipe size (inference/recipe.SIZES): a head-and-shoulders box of a close portrait is not enlarged
FRAMES = 120  # published frames (5 s): time to step in and settle
SAMPLE_EVERY = 4
FIRST_FRAME = 8  # frame 0 is the backdrop itself
MIN_FACE_FRACTION = 0.15  # of the frame's height
BACKDROP_GREY = (178, 176, 172)  # a light, slightly warm studio grey (centre); the edges fall off by EDGE_FALLOFF
EDGE_FALLOFF = 0.22
PROMPT = ("{trigger}, a person, walks into the frame from the side, stops in the centre and turns to face the camera, then stands "
          "still and looks straight into the lens. A head-and-shoulders portrait in front of a plain light grey studio "
          "backdrop, soft even light, the face sharp and fully visible.")  # fmt: skip

STATES = ("queued", "pausing", "rendering", "choosing", "done", "no_face", "failed")
TERMINAL = ("done", "no_face", "failed")
LABELS = {
    "queued": "Queued",
    "pausing": "Pausing rendering",
    "rendering": "Rendering the portrait",
    "choosing": "Choosing a frame",
    "done": "Portrait added",
    "no_face": "No face found",
    "failed": "Failed",
}
PAUSED_NOTE = "Rendering is paused while {name}'s portrait is made (about two minutes); new segments start after it."
DONE = "Portrait made by LoRA {lora} added to {name}'s photos: {name} can join scenes now."
NO_FACE = ("No face was found in the portrait LoRA {lora} rendered, so no photo was added. Press Make portrait to try "
           "again (each try is a new render).")  # fmt: skip
NOT_LOADED = "No portrait: LoRA {lora} is not loaded in this launch (at most two identity LoRAs load at once)."
NO_TRIGGER = "No portrait: LoRA {lora} has no usable trigger word, so a render cannot call it."
NO_DETECTOR = "No portrait: the face detector is not available, and it chooses the portrait's frame."


class PortraitRejected(ValueError):
    """A portrait cannot be made now (nothing changed); the message is user-facing."""


@dataclass(frozen=True)
class Choice:
    """The frame :func:`choose_frame` took: its index in the render, the image and its one face."""

    index: int
    image: Image.Image
    face: geo.Face


def backdrop(dest: Path, size: tuple[int, int] = SIZE) -> Path:
    """The portrait's first frame: a plain studio backdrop (light grey, a little darker towards the edges), no person."""
    width, height = size
    ys, xs = np.mgrid[0:height, 0:width].astype(np.float32)
    r = np.sqrt(((xs - width / 2) / (width / 2)) ** 2 + ((ys - height * 0.45) / (height / 2)) ** 2) / np.sqrt(2)
    shade = 1.0 - EDGE_FALLOFF * np.clip(r, 0.0, 1.0) ** 1.5
    rgb = np.clip(np.asarray(BACKDROP_GREY, np.float32)[None, None, :] * shade[:, :, None], 0, 255).astype(np.uint8)
    dest.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb, "RGB").save(dest, "PNG")
    return dest


def sample_frames(tools: Any, video: Path, *, every: int = SAMPLE_EVERY, first: int = FIRST_FRAME,
                  timeout_s: float | None = None) -> list[tuple[int, Image.Image]]:  # fmt: skip
    """Every ``every``-th decoded frame of ``video`` from frame ``first`` on, as (frame index, RGB image)."""
    from i_am_the_director_now.media.anchors import AnchorError, rgb24_filter
    from i_am_the_director_now.media.ffmpeg import DEFAULT_TIMEOUT_S, ffmpeg_args, probe, run_tool

    timeout = DEFAULT_TIMEOUT_S if timeout_s is None else timeout_s
    info = probe(tools, video, timeout_s=timeout)
    if info.video is None:
        raise AnchorError(f"{video.name} has no video stream")
    v = info.video
    raw = video.with_name(video.name + ".frames.rgb")
    vf = f"select=gte(n\\,{first})*not(mod(n\\,{every})),{rgb24_filter(v.color_space)}"
    try:
        run_tool(ffmpeg_args(tools, "-y", "-i", str(video), "-map", "0:v:0", "-an", "-sn", "-dn", "-fps_mode",
                             "passthrough", "-vf", vf, "-f", "rawvideo", "-pix_fmt", "rgb24", str(raw)),
                 cwd=video.parent, timeout_s=timeout)  # fmt: skip
        data = raw.read_bytes() if raw.exists() else b""
    finally:
        raw.unlink(missing_ok=True)
    size = v.width * v.height * 3
    indices = [n for n in range(first, v.frames) if n % every == 0]
    if not size or len(data) != size * len(indices):
        raise AnchorError(f"{video.name}: decoding every {every}th frame gave {len(data)} bytes, expected "
                          f"{len(indices)} {v.width}x{v.height} RGB frames")  # fmt: skip
    return [(n, Image.frombytes("RGB", (v.width, v.height), data[i * size:(i + 1) * size]))
            for i, n in enumerate(indices)]  # fmt: skip


def choose_frame(frames: Sequence[tuple[int, Image.Image]], detect: Callable[[Image.Image], list[geo.Face]]
                 ) -> tuple[Choice | None, dict[str, Any]]:  # fmt: skip
    """The frame to keep (see the module: one face, large enough, wholly inside, the best score; a later frame on a tie)
    and what the choice saw (``sampled``, ``candidates``)."""
    best: Choice | None = None
    candidates = 0
    for index, image in frames:
        faces = detect(image)
        if len(faces) != 1:
            continue
        face = faces[0]
        width, height = image.size
        if face.h < MIN_FACE_FRACTION * height:
            continue
        if face.x < 0 or face.y < 0 or face.x + face.w > width or face.y + face.h > height:
            continue
        candidates += 1
        if best is None or (face.score, index) >= (best.face.score, best.index):
            best = Choice(index, image, face)
    return best, {"sampled": len(frames), "candidates": candidates}


@dataclass
class _Live:
    job_id: str
    actor_id: str
    name: str  # shown to the user, never logged
    lora_id: str
    trigger: str
    after_training: bool
    state: str = "queued"
    phase: str | None = None
    step: int | None = None
    steps: int | None = None
    message: str | None = None
    started: float = field(default_factory=time.time)
    record: dict[str, Any] = field(default_factory=dict)


class PortraitRunner:
    """One portrait job at a time (see the module). ``host``: the scene runtime (``training_busy_reason``,
    ``pause_renders``, ``resume_renders``, ``identity_loras``, ``render_portrait``); ``extract``: a rendered video ->
    sampled frames (:func:`sample_frames` with the app's FFmpeg); ``seeds``: a new seed per try."""

    def __init__(self, cast: Any, host: Any, *, work_root: Path, extract: Callable[[Path], Sequence[tuple[int, Image.Image]]],
                 seeds: Callable[[], int] | None = None) -> None:  # fmt: skip
        self.cast = cast
        self.host = host
        self.work_root = Path(work_root)
        shutil.rmtree(self.work_root, ignore_errors=True)  # a stopped app's working files
        self._extract = extract
        self._seeds = seeds or (lambda: random.SystemRandom().randrange(1, 2**31))
        self._lock = threading.RLock()
        self._live: _Live | None = None
        self._last: dict[str, dict[str, Any]] = {}  # actor id -> the last job's view (this launch)
        self._thread: threading.Thread | None = None
        self._closed = False

    # -- state --------------------------------------------------------------------------------------------------

    @property
    def running(self) -> bool:
        with self._lock:
            return self._live is not None

    def portrait_actor(self) -> str | None:
        """The actor whose portrait is being made now, or None."""
        with self._lock:
            return None if self._live is None else self._live.actor_id

    def close(self, timeout_s: float = 30.0) -> None:
        with self._lock:
            self._closed = True
        thread = self._thread
        if thread is not None:
            thread.join(timeout_s)

    # -- starting -----------------------------------------------------------------------------------------------

    def _lora(self, lora_id: str) -> tuple[str | None, str | None]:
        """(the LoRA's usable trigger, None) or (None, why no portrait can be made with it)."""
        from i_am_the_director_now.domain.references import usable_trigger

        lora = next((x for x in getattr(self.host, "identity_loras", ()) if x.id == lora_id), None)
        if lora is None:
            return None, NOT_LOADED.format(lora=lora_id)
        trigger, _ = usable_trigger(lora.trigger)
        if trigger is None:
            return None, NO_TRIGGER.format(lora=lora_id)
        if self.cast.detector() is None:
            return None, NO_DETECTOR
        return trigger, None

    def start(self, actor_id: str) -> dict[str, Any]:
        """"Make portrait" (raises KeyError / :class:`PortraitRejected`): pause rendering, render, resume."""
        from i_am_the_director_now.domain.coordinator import SubmissionRejected

        with self._lock:
            if self._closed:
                raise PortraitRejected("the app is stopping")
            if self._live is not None:
                raise PortraitRejected("a portrait is being made already; one is made at a time")
            actor = self.cast.rows.actor(actor_id)
            if actor is None:
                raise KeyError(actor_id)
            if not actor["lora_id"]:
                raise PortraitRejected(f"{actor['name']} has no LoRA: a portrait is rendered with the actor's LoRA")
            trigger, why = self._lora(actor["lora_id"])
            if trigger is None:
                raise PortraitRejected(str(why).removeprefix("No portrait: "))
            busy = self.host.training_busy_reason()
            if busy:
                raise PortraitRejected(busy)
            live = _Live(f"portrait_{uuid.uuid4().hex[:16]}", actor_id, actor["name"], actor["lora_id"], trigger, False)
            try:
                self.host.pause_renders(PAUSED_NOTE.format(name=actor["name"]))
            except SubmissionRejected as exc:
                raise PortraitRejected(str(exc)) from None
            live.state = "pausing"
            self._live = live
            self._thread = threading.Thread(target=self._run_alone, args=(live,), name="actor-portrait", daemon=True)
            self._thread.start()
            _log.info("portrait job %s started", live.job_id)
            return self.job_view(live)

    def _run_alone(self, live: _Live) -> None:
        try:
            self._make(live)
        finally:
            try:
                self.host.resume_renders()
            except Exception as exc:  # noqa: BLE001 - logged; the next render starts the worker lazily
                _log.warning("portrait job %s: resuming rendering failed: %s", live.job_id, str(exc)[:300])
            self._end(live)

    def make_now(self, actor_id: str, lora_id: str) -> dict[str, Any]:
        """The portrait after a training (on the training's thread, while the training holds the render pause and the
        worker has restarted with the new LoRA). Never raises: returns the job's view (its state and message)."""
        with self._lock:
            actor = self.cast.rows.actor(actor_id)
            name = actor["name"] if actor is not None else "the actor"
            live = _Live(f"portrait_{uuid.uuid4().hex[:16]}", actor_id, name, lora_id, "", True)
            if self._closed or self._live is not None or actor is None:
                live.state, live.message = "failed", "No portrait: " + (
                    "the app is stopping" if self._closed else "another portrait is being made" if self._live is not None
                    else "the actor was deleted")  # fmt: skip
                self._last[actor_id] = self.job_view(live)
                return self._last[actor_id]
            trigger, why = self._lora(lora_id)
            if trigger is None:
                live.state, live.message = "failed", why
                self._last[actor_id] = self.job_view(live)
                return self._last[actor_id]
            live.trigger = trigger
            self._live = live
        try:
            self._make(live)
        finally:
            self._end(live)
        return self._last[actor_id]

    # -- the job ------------------------------------------------------------------------------------------------

    def _set(self, live: _Live, state: str) -> None:
        live.state, live.phase, live.step, live.steps = state, None, None, None
        _log.info("portrait job %s: %s", live.job_id, state)

    def _progress(self, live: _Live, progress: Any) -> None:
        live.phase, live.step, live.steps = progress.phase, progress.step, progress.steps

    def _make(self, live: _Live) -> None:
        """Render, choose a frame, add it; sets the job's end state and message (never raises)."""
        work = self.work_root / live.job_id
        seed = self._seeds()
        try:
            image = backdrop(work / "backdrop.png")
            prompt = PROMPT.format(trigger=live.trigger)
            self._set(live, "rendering")
            started = time.perf_counter()
            video = self.host.render_portrait(live.job_id, prompt, image, work / "out", seed=seed, size=SIZE,
                                              frames=FRAMES, on_progress=lambda p: self._progress(live, p))  # fmt: skip
            render_s = round(time.perf_counter() - started, 1)
            self._set(live, "choosing")
            detector = self.cast.detector()
            if detector is None:
                raise RuntimeError(NO_DETECTOR)
            choice, seen = choose_frame(self._extract(Path(video)), detector.detect)
            live.record = {"lora_id": live.lora_id, "seed": seed, "width": SIZE[0], "height": SIZE[1],
                           "frames": FRAMES, "render_s": render_s, **seen}  # fmt: skip
            photo = None
            if choice is not None:
                live.record.update(frame=choice.index, score=round(choice.face.score, 4))
                frame = work / "portrait.png"
                choice.image.save(frame, "PNG")
                photo = self.cast.add_portrait(live.actor_id, frame, dict(live.record))
            if photo is None:
                live.state, live.message = "no_face", NO_FACE.format(lora=live.lora_id)
            else:
                live.record["photo_id"] = photo["photo_id"]
                live.state, live.message = "done", DONE.format(lora=live.lora_id, name=live.name)
        except KeyError:
            live.state, live.message = "failed", "The portrait was not added: the actor was deleted."
        except Exception as exc:  # noqa: BLE001 - every failure ends the job with a plain message
            text = str(exc).splitlines()[0][:300] if str(exc) else type(exc).__name__
            _log.warning("portrait job %s failed in %s: %s", live.job_id, live.state, text)
            live.state, live.message = "failed", f"The portrait could not be made: {text}"
        finally:
            shutil.rmtree(work, ignore_errors=True)
        _log.info("portrait job %s %s after %.0f s (%s)", live.job_id, live.state, time.time() - live.started,
                  {k: v for k, v in live.record.items() if k != "photo_id"})  # fmt: skip

    def _end(self, live: _Live) -> None:
        with self._lock:
            self._last[live.actor_id] = self.job_view(live)
            if self._live is live:
                self._live = None

    # -- views --------------------------------------------------------------------------------------------------

    def job_view(self, live: _Live | None = None) -> dict[str, Any]:
        live = live or self._live
        assert live is not None
        return {"job_id": live.job_id, "actor_id": live.actor_id, "lora_id": live.lora_id, "state": live.state,
                "label": LABELS[live.state], "phase": live.phase, "step": live.step, "steps": live.steps,
                "message": live.message, "running": live.state not in TERMINAL, "after_training": live.after_training,
                "elapsed_s": round(time.time() - live.started, 1),
                "frame": live.record.get("frame"), "score": live.record.get("score")}  # fmt: skip

    def view(self) -> dict[str, Any]:
        """The running job (or None), each actor's last job of this launch, and the pause note."""
        with self._lock:
            live = self._live
            running = self.job_view(live) if live is not None else None
            last = dict(self._last)
        return {"available": True, "running": running, "last": last,
                "paused_note": None if live is None or live.after_training else PAUSED_NOTE.format(name=live.name)}
