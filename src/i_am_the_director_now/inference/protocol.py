"""Versioned server <-> GPU-worker protocol: newline-delimited JSON, one persistent child.

Server -> worker (stdin): ``render``, ``length`` (post-S13 D6) and ``shutdown``.
Worker -> server (stdout): ``ready``, ``progress``, ``complete``, ``length_result`` (post-S13 D6), ``warm_up`` (post-S13
W1) and ``error``. Logs go to stderr only; stdout carries nothing but these lines.

A worker started with ``--warm-up`` (post-S13 W1) warms itself right after ``ready``: it reports ``warm_up`` with
``state`` ``running``, fills the weights a first render would fill (:class:`WarmUp`), and reports one final ``warm_up``
(``done``, ``preempted`` when a request arrived and the warm-up yielded to it, ``stopped`` when a memory guard ended it,
``failed`` or ``unsupported``). The requests are unchanged: one that arrives while the worker warms up is served as soon
as the warm-up yields, at its next step. A worker started without the flag never sends ``warm_up``.

Only small metadata crosses the pipe: prompts, ids, numbers and local file paths. Media
and tensors never do (each line is capped at ``MAX_LINE_BYTES``). Every message is parsed
strictly: unknown or missing fields, wrong types (``bool`` is not an ``int``), unsafe
paths and recipe violations are rejected with :class:`ProtocolError`.

Request ``width``/``height`` are FINAL decoded pixels; upstream derives the half-size stage
1 itself. Each mode has one locked profile per size and segment length (``recipe.profile_for``): a
segment renders its published length + 1 frames, or + 25 with a motion prefix, at 24 FPS and one of
``recipe.SIZES`` (768x448 by default; a scene's renders all share its size). Post-S13 D6 the published
length is per segment, one of ``recipe.SEGMENT_LENGTHS`` (48..240 frames in steps of 8, 2-10 s, chosen by
the app from a ``length`` prediction; 288 frames only for a segment made before D6, whose request is the
one it always was: 289 or 313 render frames). Conditioning images are upstream ``ImageConditioningInput`` values: ``binding``
``replace`` (``ImageReplace``, a latent-start pixel frame) or ``guide`` (``ImageGuide``,
any pixel frame), each at a recipe-locked strength:

* ``seeded_opening``: the normalized upload replaces frame 0 (it is the literal first
  frame; the seed prompt describes the motion that starts from it).
* ``continuation``: the committed anchor replaces frame 0; optionally (post-S13 D5c) the scene's
  reference frame follows as an out-of-clip guide (``guide`` at the negative
  ``recipe.REFERENCE_GUIDE_FRAME_IDX``: RoPE time before the clip, never an output frame). A
  continuation without that second item is exactly the request it always was.

A continuation may also carry an optional ``prefix`` (:class:`MotionPrefix`, post-S13 D5): the
last frames of the previous action, which, with the anchor as their last frame, are pinned at the
start of the render and dropped from its output, so the published segment starts on the frame
right after the anchor. ``complete.frames`` is the produced media's frame count
(``RenderRequest.output_frames``, always ``recipe.SEGMENT_FRAMES`` for a new segment).

A request may also carry an optional ``references`` list (:class:`ReferenceInput`, post-S13 I4): the
scene's reference images in slot order, each with its role and the user's label. Alone, the worker
validates the key and ignores it (the render is exactly the render of the same request without it), and the
worker never logs a label. Absent means the request it always was, byte for byte.

With the optional ``reference_adapter`` key (:class:`ReferenceAdapterRef`, post-S13 I5: identity hold) the
references condition the render through the worker's loaded MSR reference adapter
(``inference/msr.py``): the key names that adapter (LoRA id and SHA-256) and the worker refuses the job
(``BAD_REQUEST``) unless it holds exactly that adapter. Such a request carries 1..5 references in MSR slot
order (subjects first, the background, if any, last), and a continuation then carries no scene reference
guide: the adapter replaces it. Absent: the references are ignored as before.

With the optional ``reference_sheet`` key (:class:`ReferenceSheetRef`, post-S13 I7: identity hold through the
Ingredients IC-LoRA) the render is also conditioned on one composite reference sheet (a local PNG built by the
app from the references, at the request's size): the worker verifies the sheet's SHA-256, refuses the job unless
it loaded exactly the named reference-sheet LoRA, and appends the sheet, looped as a static video, as upstream
IC-LoRA reference tokens (``recipe.INGREDIENTS_*``). The motion prefix and the scene reference guide stay. It
excludes ``reference_adapter``. Absent: the request it always was.

With the optional ``tone_hold`` key (:class:`ToneHold`, post-S13 T1: hold opening look) the worker holds the
published frames' global tone and colour to the scene's anchor look (``media/tone.py``: one global L* tone curve
and a*/b* affine map per frame, weighted from 0 at the first frame to 1 at the last, bounded per segment), and
its ``complete`` carries an optional ``tone`` report (the map and the statistics before and after). Absent: the
frames are written as decoded, and the request and ``complete`` are the ones they always were, byte for byte.

With an optional last conditioning item (post-S13 H1: the end-frame hold) a held render is also guided toward the
direction's end still: ``guide`` at the render's last pixel frame (``recipe.hold_guide_frame_idx``), strength
``recipe.HOLD_GUIDE_STRENGTH``, after every other item (in a seeded opening after the upload, in a continuation after
the anchor and, if present, the scene reference guide). The worker passes it to the pipeline like any other image
input; it never becomes an anchor (the canonical next anchor is still the packaged action's exact last frame). It
excludes ``reference_adapter`` and ``reference_sheet`` (identity hold): the two holds are not combined. Absent: the
request is the one it always was, byte for byte.

With the optional ``tail`` key (:class:`PinnedTail`, post-S13 R1: a body redo) the render is also end-conditioned on
the old take's last ``recipe.REDO_TAIL_FRAMES`` published frames, each a ``guide`` at its own render frame (strength
``recipe.REDO_TAIL_STRENGTH``), and the produced media keeps the new frames before them and the old take's frames from
``recipe.REDO_TAIL_START`` on, bit for bit (their H.264 packets copied; ``complete`` then carries an optional ``splice``
report). It excludes the end-frame hold. Absent: the request and ``complete`` are the ones they always were. Every
render encodes an IDR at published frame ``recipe.REDO_TAIL_START`` so that its tail can later be kept this way.

``progress`` names the phase a job entered; inside ``diffusion`` it may also carry ``step`` and
``steps`` (post-S13 D-ui): the denoising steps finished so far out of the distilled schedule's total
(stage 1 plus the stage-2 refinement). A progress line without them is the protocol-1 line it always
was.

The upstream ``DistilledPipeline.__call__`` returns ``PipelineOutput(video, audio, ...)``;
the worker writes it with upstream ``encode_video`` into one H.264/AAC MP4, so ``complete``
names one synchronized A/V file (``media_path``) rather than separate video/audio files.
"""

from __future__ import annotations

import json
import math
import ntpath
import re
from dataclasses import dataclass, field
from typing import Any, ClassVar

from i_am_the_director_now.domain.references import MAX_LABEL_CHARS as MAX_REFERENCE_LABEL_CHARS
from i_am_the_director_now.domain.references import MAX_REFERENCES
from i_am_the_director_now.domain.references import ROLES as REFERENCE_ROLES
from i_am_the_director_now.inference import recipe
from i_am_the_director_now.media.tone import ToneStats

PROTOCOL_VERSION = 1
MAX_LINE_BYTES = 64 * 1024
MAX_PROMPT_CHARS = recipe.MAX_LTX_PROMPT_CHARS
MAX_MESSAGE_CHARS = 2000
MAX_PATH_CHARS = 1024

MODES = recipe.ACTION_MODES
BINDINGS = ("replace", "guide")
# Post-S13 W3: "loading" - the render is filling a model into host RAM / VRAM (a cold transformer after a start, a crash
# or a model switch); it ends at the next reported phase or diffusion step.
PHASES = ("accepted", "loading", "conditioning", "diffusion", "decode", "encode")
ERROR_CODES = (
    "OOM",  # CUDA out of memory during a job; ``fatal`` says whether the worker survived
    "BAD_REQUEST",  # the request failed validation (protocol, paths, bundle, recipe)
    "BUNDLE_UNAVAILABLE",  # startup: the model bundle is missing or unverified
    "CUDA_UNAVAILABLE",  # startup: no usable CUDA device
    "CUDA_FATAL",  # the CUDA context is no longer usable; the worker exits
    "INTERNAL",  # anything else
)
MEDIA_FORMAT_MP4 = "mp4/h264+aac"
MEDIA_FORMAT_FAKE = "fake/json"  # test-only fake pipeline, never a playable file
MEDIA_FORMATS = (MEDIA_FORMAT_MP4, MEDIA_FORMAT_FAKE)
TIMING_KEYS = ("conditioning_ms", "diffusion_ms", "decode_ms", "encode_ms", "total_ms")

_JOB_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_BUNDLE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9.-]{0,63}@[0-9a-f]{12}$")
_IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg")
_VIDEO_SUFFIXES = (".mp4",)
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_MAX_SEED = 2**63 - 1


class ProtocolError(ValueError):
    """A line or message violates the worker protocol."""


# --- field checks ------------------------------------------------------------------------


def _int(data: dict[str, Any], key: str, *, low: int | None = None, high: int | None = None) -> int:
    value = data[key]
    if not isinstance(value, int) or isinstance(value, bool):
        raise ProtocolError(f"{key} must be an integer")
    if (low is not None and value < low) or (high is not None and value > high):
        raise ProtocolError(f"{key} out of range: {value}")
    return value


def _float(data: dict[str, Any], key: str, *, low: float = 0.0) -> float:
    value = data[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < low:
        raise ProtocolError(f"{key} must be a finite number >= {low}")
    return float(value)


def _bool(data: dict[str, Any], key: str) -> bool:
    value = data[key]
    if not isinstance(value, bool):
        raise ProtocolError(f"{key} must be a boolean")
    return value


def _str(data: dict[str, Any], key: str, *, max_chars: int, allow_empty: bool = False) -> str:
    value = data[key]
    if not isinstance(value, str):
        raise ProtocolError(f"{key} must be a string")
    if (not allow_empty and not value.strip()) or len(value) > max_chars:
        raise ProtocolError(f"{key} must be 1..{max_chars} characters")
    return value


def _choice(data: dict[str, Any], key: str, choices: tuple[str, ...]) -> str:
    value = data[key]
    if value not in choices:
        raise ProtocolError(f"{key} must be one of {choices}, got {value!r}")
    return value


def _job_id(value: Any) -> str:
    if not isinstance(value, str) or not _JOB_ID_RE.match(value):
        raise ProtocolError(f"job_id must match {_JOB_ID_RE.pattern}")
    return value


def _bundle_id(value: Any) -> str:
    if not isinstance(value, str) or not _BUNDLE_ID_RE.match(value):
        raise ProtocolError(f"model_bundle_id must look like label@<12 hex>, got {value!r}")
    return value


def checked_prompt(value: Any) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > MAX_PROMPT_CHARS:
        raise ProtocolError(f"prompt must be 1..{MAX_PROMPT_CHARS} characters")
    if _CONTROL_RE.search(value):
        raise ProtocolError("prompt contains control characters")
    return value


def checked_local_path(value: Any, what: str) -> str:
    """A canonical absolute local Windows path: drive-rooted, normalized, no ``..``/UNC/ADS."""
    if not isinstance(value, str) or not value or len(value) > MAX_PATH_CHARS:
        raise ProtocolError(f"{what} must be a path of 1..{MAX_PATH_CHARS} characters")
    if _CONTROL_RE.search(value) or "\x00" in value:
        raise ProtocolError(f"{what} contains control characters")
    drive, rest = ntpath.splitdrive(value)
    if len(drive) != 2 or drive[1] != ":" or not drive[0].isalpha() or not rest.startswith("\\"):
        raise ProtocolError(f"{what} must be an absolute drive path like C:\\...: {value!r}")
    if ntpath.normpath(value) != value or "/" in value:
        raise ProtocolError(f"{what} must be normalized with backslashes: {value!r}")
    parts = rest.split("\\")[1:]
    if any(part in ("", ".", "..") for part in parts) or ":" in rest:
        raise ProtocolError(f"{what} must not contain '..', empty parts or streams: {value!r}")
    return value


def is_within(path: str, root: str) -> bool:
    """Whether canonical ``path`` is ``root`` or below it (case-insensitive, Windows)."""
    p, r = ntpath.normcase(path), ntpath.normcase(root).rstrip("\\")
    return p == r or p.startswith(r + "\\")


def _exact_keys(data: dict[str, Any], required: tuple[str, ...], what: str, optional: tuple[str, ...] = ()) -> None:
    keys = set(data)
    missing = [k for k in required if k not in keys]
    extra = sorted(keys - set(required) - set(optional))
    if missing or extra:
        raise ProtocolError(f"{what}: missing {missing} unexpected {extra}")


# --- conditioning ------------------------------------------------------------------------


@dataclass(frozen=True)
class Conditioning:
    """One upstream ``ImageConditioningInput``: a still bound at a decoded pixel frame."""

    path: str
    frame_idx: int
    binding: str  # "replace" (ImageReplace) | "guide" (ImageGuide)
    strength: float

    KEYS: ClassVar[tuple[str, ...]] = ("path", "frame_idx", "binding", "strength")

    def __post_init__(self) -> None:
        checked_local_path(self.path, "conditioning path")
        if not self.path.lower().endswith(_IMAGE_SUFFIXES):
            raise ProtocolError(f"conditioning image must be one of {_IMAGE_SUFFIXES}: {self.path!r}")
        if self.binding not in BINDINGS:
            raise ProtocolError(f"binding must be one of {BINDINGS}")
        if isinstance(self.frame_idx, bool) or not isinstance(self.frame_idx, int):
            raise ProtocolError("frame_idx must be an integer")
        if self.frame_idx < 0 and self.binding != "guide":
            # Upstream: a guide's index only sets its RoPE time and may lie before the clip.
            raise ProtocolError("frame_idx must be non-negative (only a guide may sit before the clip)")
        if self.binding == "replace" and self.frame_idx != 0 and (self.frame_idx - 1) % 8:
            raise ProtocolError("replace frame_idx must be 0 or 1 + 8k (a causal latent start)")
        if isinstance(self.strength, bool) or not isinstance(self.strength, (int, float)):
            raise ProtocolError("strength must be a number")
        if not 0.0 < float(self.strength) <= 1.0:
            raise ProtocolError("strength must be in (0, 1]")

    def to_json(self) -> dict[str, Any]:
        return {"path": self.path, "frame_idx": self.frame_idx, "binding": self.binding, "strength": self.strength}

    @classmethod
    def from_json(cls, data: Any) -> Conditioning:
        if not isinstance(data, dict):
            raise ProtocolError("conditioning entries must be objects")
        _exact_keys(data, cls.KEYS, "conditioning")
        return cls(data["path"], data["frame_idx"], data["binding"], data["strength"])


@dataclass(frozen=True)
class ReferenceInput:
    """One user-supplied reference image (post-S13 I4): accepted and ignored by this build's worker."""

    path: str
    role: str
    label: str
    slot: int

    KEYS: ClassVar[tuple[str, ...]] = ("path", "role", "label", "slot")

    def __post_init__(self) -> None:
        checked_local_path(self.path, "reference path")
        if not self.path.lower().endswith(_IMAGE_SUFFIXES):
            raise ProtocolError(f"reference image must be one of {_IMAGE_SUFFIXES}: {self.path!r}")
        if self.role not in REFERENCE_ROLES:
            raise ProtocolError(f"reference role must be one of {REFERENCE_ROLES}")
        if not isinstance(self.label, str) or not self.label.strip() or len(self.label) > MAX_REFERENCE_LABEL_CHARS:
            raise ProtocolError(f"reference label must be 1..{MAX_REFERENCE_LABEL_CHARS} characters")
        if _CONTROL_RE.search(self.label):
            raise ProtocolError("reference label contains control characters")
        _int({"slot": self.slot}, "slot", low=1, high=MAX_REFERENCES)

    def to_json(self) -> dict[str, Any]:
        return {"path": self.path, "role": self.role, "label": self.label, "slot": self.slot}

    @classmethod
    def from_json(cls, data: Any) -> ReferenceInput:
        if not isinstance(data, dict):
            raise ProtocolError("a reference must be an object")
        _exact_keys(data, cls.KEYS, "reference")
        return cls(data["path"], data["role"], data["label"], data["slot"])


_ADAPTER_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._ -]{0,63}$")  # a LoRA folder name (models/lora.py)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class ReferenceAdapterRef:
    """The reference adapter a request's references condition through (post-S13 I5: identity hold)."""

    id: str
    sha256: str

    KEYS: ClassVar[tuple[str, ...]] = ("id", "sha256")

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not _ADAPTER_ID_RE.match(self.id):
            raise ProtocolError("reference_adapter id must be a LoRA folder name")
        if not isinstance(self.sha256, str) or not _SHA256_RE.match(self.sha256):
            raise ProtocolError("reference_adapter sha256 must be 64 lowercase hex characters")

    def to_json(self) -> dict[str, Any]:
        return {"id": self.id, "sha256": self.sha256}

    @classmethod
    def from_json(cls, data: Any) -> ReferenceAdapterRef:
        if not isinstance(data, dict):
            raise ProtocolError("reference_adapter must be an object")
        _exact_keys(data, cls.KEYS, "reference_adapter")
        return cls(data["id"], data["sha256"])


@dataclass(frozen=True)
class ReferenceSheetRef:
    """The reference sheet a request is conditioned on, and the IC-LoRA it goes through (post-S13 I7)."""

    path: str
    sha256: str
    lora_id: str
    lora_sha256: str

    KEYS: ClassVar[tuple[str, ...]] = ("path", "sha256", "lora")

    def __post_init__(self) -> None:
        checked_local_path(self.path, "reference sheet path")
        if not self.path.lower().endswith(".png"):
            raise ProtocolError(f"reference sheet must be a .png: {self.path!r}")
        for key in ("sha256", "lora_sha256"):
            value = getattr(self, key)
            if not isinstance(value, str) or not _SHA256_RE.match(value):
                raise ProtocolError(f"reference_sheet {key} must be 64 lowercase hex characters")
        if not isinstance(self.lora_id, str) or not _ADAPTER_ID_RE.match(self.lora_id):
            raise ProtocolError("reference_sheet lora id must be a LoRA folder name")

    def to_json(self) -> dict[str, Any]:
        return {"path": self.path, "sha256": self.sha256, "lora": {"id": self.lora_id, "sha256": self.lora_sha256}}

    @classmethod
    def from_json(cls, data: Any) -> ReferenceSheetRef:
        if not isinstance(data, dict):
            raise ProtocolError("reference_sheet must be an object")
        _exact_keys(data, cls.KEYS, "reference_sheet")
        lora = data["lora"]
        if not isinstance(lora, dict):
            raise ProtocolError("reference_sheet lora must be an object")
        _exact_keys(lora, ("id", "sha256"), "reference_sheet lora")
        return cls(data["path"], data["sha256"], lora["id"], lora["sha256"])


@dataclass(frozen=True)
class ToneHold:
    """Hold the render's published frames to the scene's anchor look (post-S13 T1, ``media/tone.py``)."""

    anchor: ToneStats

    KEYS: ClassVar[tuple[str, ...]] = ("anchor",)

    def __post_init__(self) -> None:
        if not isinstance(self.anchor, ToneStats):
            raise ProtocolError("tone_hold anchor must be ToneStats")

    def to_json(self) -> dict[str, Any]:
        return {"anchor": self.anchor.to_json()}

    @classmethod
    def from_json(cls, data: Any) -> ToneHold:
        if not isinstance(data, dict):
            raise ProtocolError("tone_hold must be an object")
        _exact_keys(data, cls.KEYS, "tone_hold")
        try:
            return cls(ToneStats.from_json(data["anchor"]))
        except ValueError as exc:
            raise ProtocolError(f"tone_hold anchor: {exc}") from None


@dataclass(frozen=True)
class MotionPrefix:
    """The previous action's last frames before its anchor (video extend, ``recipe.MOTION_PREFIX_*``).

    Decoded frames ``start_frame .. start_frame + frames - 1`` of the local MP4 ``path`` (the
    previous segment's published action), followed by the request's frame-0 anchor still (that
    action's exact last frame), form one pixel clip of ``frames + 1`` frames on the causal grid. The
    worker encodes it and pins it at latent 0 (upstream ``VideoConditionByLatentIndex``, the chunk-carry
    mechanism), then drops the first ``frames + 1`` decoded frames: they reproduce frames that
    already played. The output therefore starts on the frame that follows the anchor and holds
    ``request.frames - frames - 1`` frames.
    """

    path: str
    start_frame: int
    frames: int
    strength: float

    KEYS: ClassVar[tuple[str, ...]] = ("path", "start_frame", "frames", "strength")

    def __post_init__(self) -> None:
        checked_local_path(self.path, "motion prefix path")
        if not self.path.lower().endswith(_VIDEO_SUFFIXES):
            raise ProtocolError(f"motion prefix must be one of {_VIDEO_SUFFIXES}: {self.path!r}")
        for key in ("start_frame", "frames"):
            _int({key: getattr(self, key)}, key, low=0)
        if isinstance(self.strength, bool) or not isinstance(self.strength, (int, float)):
            raise ProtocolError("motion prefix strength must be a number")

    def to_json(self) -> dict[str, Any]:
        return {"path": self.path, "start_frame": self.start_frame, "frames": self.frames, "strength": self.strength}

    @classmethod
    def from_json(cls, data: Any) -> MotionPrefix:
        if not isinstance(data, dict):
            raise ProtocolError("prefix must be an object")
        _exact_keys(data, cls.KEYS, "prefix")
        return cls(data["path"], data["start_frame"], data["frames"], data["strength"])


@dataclass(frozen=True)
class PinnedTail:
    """A body redo's pinned end (post-S13 R1): the slot's old take and the last frames it keeps.

    Decoded frames ``start_frame .. start_frame + frames - 1`` of the local MP4 ``path`` (the old take's published
    action) guide the render at their own frames (``recipe.redo_tail_frame_indices``), strength ``strength``; after
    the encode the worker replaces the new render's frames from ``start_frame`` on with the old take's H.264 packets
    (a closed GOP starts there), so the produced media ends on exactly the old take's frames and anchor.
    """

    path: str
    start_frame: int
    frames: int
    strength: float

    KEYS: ClassVar[tuple[str, ...]] = ("path", "start_frame", "frames", "strength")

    def __post_init__(self) -> None:
        checked_local_path(self.path, "pinned tail path")
        if not self.path.lower().endswith(_VIDEO_SUFFIXES):
            raise ProtocolError(f"pinned tail must be one of {_VIDEO_SUFFIXES}: {self.path!r}")
        for key in ("start_frame", "frames"):
            _int({key: getattr(self, key)}, key, low=0)
        if self.frames != recipe.REDO_TAIL_FRAMES:  # post-S13 D6: its start depends on the segment's length
            raise ProtocolError(f"a pinned tail is the last {recipe.REDO_TAIL_FRAMES} frames, got {self.frames}")
        if isinstance(self.strength, bool) or not isinstance(self.strength, (int, float)):
            raise ProtocolError("pinned tail strength must be a number")
        if float(self.strength) != recipe.REDO_TAIL_STRENGTH:
            raise ProtocolError(f"pinned tail strength must be {recipe.REDO_TAIL_STRENGTH}")

    def to_json(self) -> dict[str, Any]:
        return {"path": self.path, "start_frame": self.start_frame, "frames": self.frames, "strength": self.strength}

    @classmethod
    def from_json(cls, data: Any) -> PinnedTail:
        if not isinstance(data, dict):
            raise ProtocolError("tail must be an object")
        _exact_keys(data, cls.KEYS, "tail")
        return cls(data["path"], data["start_frame"], data["frames"], data["strength"])


def expected_conditioning_shape(mode: str, frames: int, *, reference: bool = False,
                                hold: bool = False) -> tuple[tuple[str, int, float], ...]:  # fmt: skip
    """(binding, frame_idx, strength) per item, as the locked recipe requires for ``mode``.

    ``reference``: a continuation that also carries the scene's reference frame as an
    out-of-clip guide (post-S13 D5c, ``recipe.REFERENCE_GUIDE_*``). ``hold``: a held render's end still,
    the last item (post-S13 H1, ``recipe.HOLD_GUIDE_STRENGTH`` at ``recipe.hold_guide_frame_idx(frames)``).
    """
    if reference and mode != "continuation":
        raise ProtocolError(f"only a continuation carries a reference guide, not {mode}")
    if mode in ("seeded_opening", "continuation"):
        shape: tuple[tuple[str, int, float], ...] = (("replace", 0, recipe.ANCHOR_REPLACE_STRENGTH),)
        if reference:
            shape += (("guide", recipe.REFERENCE_GUIDE_FRAME_IDX, recipe.REFERENCE_GUIDE_STRENGTH),)
        if hold:
            shape += (("guide", recipe.hold_guide_frame_idx(frames), recipe.HOLD_GUIDE_STRENGTH),)
        return shape
    raise ProtocolError(f"mode must be one of {MODES}")


def allowed_conditioning_shapes(mode: str, frames: int) -> tuple[tuple[tuple[str, int, float], ...], ...]:
    """Every conditioning shape a ``mode`` request may carry (a continuation: with or without a reference; either
    mode: with or without the end-frame hold's guide, post-S13 H1)."""
    shapes = (expected_conditioning_shape(mode, frames),)
    if mode == "continuation":
        shapes += (expected_conditioning_shape(mode, frames, reference=True),)
    held = tuple(expected_conditioning_shape(mode, frames, reference=len(s) > 1, hold=True) for s in shapes)
    return shapes + held


# --- server -> worker --------------------------------------------------------------------


@dataclass(frozen=True)
class RenderRequest:
    job_id: str
    revision: int
    mode: str
    model_bundle_id: str
    prompt: str
    conditioning: tuple[Conditioning, ...]
    width: int
    height: int
    fps: int
    frames: int
    seed: int
    output_dir: str
    prefix: MotionPrefix | None = None  # continuation only: the motion prefix (video extend)
    # Post-S13 I4: the scene's reference images (slot order); None: the key is absent.
    references: tuple[ReferenceInput, ...] | None = None
    # Post-S13 I5: the references condition the render through this adapter (identity hold); None: absent.
    reference_adapter: ReferenceAdapterRef | None = None
    # Post-S13 T1: hold the published frames to the scene's anchor look; None: the key is absent.
    tone_hold: ToneHold | None = None
    # Post-S13 I7: condition on this reference sheet through the loaded IC-LoRA (identity hold); None: absent.
    reference_sheet: ReferenceSheetRef | None = None
    # Post-S13 R1: a body redo's pinned end (the old take's last frames, guided and then kept); None: absent.
    tail: PinnedTail | None = None
    type: str = field(default="render", init=False)

    KEYS: ClassVar[tuple[str, ...]] = (
        "protocol", "type", "job_id", "revision", "mode", "model_bundle_id", "prompt", "conditioning",
        "width", "height", "fps", "frames", "seed", "output_dir",
    )  # fmt: skip
    # Absent means no prefix / no references: a request without them is exactly the protocol-1 request it
    # always was.
    OPTIONAL_KEYS: ClassVar[tuple[str, ...]] = ("prefix", "references", "reference_adapter", "tone_hold",
                                                "reference_sheet", "tail")

    def __post_init__(self) -> None:
        _job_id(self.job_id)
        _int({"revision": self.revision}, "revision", low=0)
        if self.mode not in MODES:
            raise ProtocolError(f"mode must be one of {MODES}")
        _bundle_id(self.model_bundle_id)
        checked_prompt(self.prompt)
        for key in ("width", "height", "fps", "frames"):
            _int({key: getattr(self, key)}, key, low=1)
        try:
            recipe.assert_profile(self.mode, self.width, self.height, self.fps, self.frames,
                                  prefix=self.prefix is not None,
                                  prefix_frames=recipe.MOTION_PREFIX_FRAMES if self.prefix is None else
                                  self.prefix.frames if isinstance(self.prefix, MotionPrefix) else recipe.MOTION_PREFIX_FRAMES)  # fmt: skip
        except ValueError as exc:
            raise ProtocolError(str(exc)) from None
        _int({"seed": self.seed}, "seed", low=0, high=_MAX_SEED)
        checked_local_path(self.output_dir, "output_dir")
        items = tuple(self.conditioning)
        if not all(isinstance(item, Conditioning) for item in items):
            raise ProtocolError("conditioning must hold Conditioning items")
        object.__setattr__(self, "conditioning", items)
        shapes = allowed_conditioning_shapes(self.mode, self.frames)
        actual = tuple((c.binding, c.frame_idx, float(c.strength)) for c in items)
        if actual not in shapes:
            wanted = " or ".join(map(str, shapes))
            raise ProtocolError(f"{self.mode} conditioning must be {wanted} (binding, frame_idx, strength), got {actual}")
        if self.prefix is not None:
            if not isinstance(self.prefix, MotionPrefix):
                raise ProtocolError("prefix must be a MotionPrefix")
            if self.mode != "continuation":
                raise ProtocolError(f"only a continuation carries a motion prefix, not {self.mode}")
            try:
                recipe.check_motion_prefix_frames(self.prefix.frames, self.frames)
            except ValueError as exc:
                raise ProtocolError(str(exc)) from None
            if float(self.prefix.strength) != recipe.MOTION_PREFIX_STRENGTH:
                raise ProtocolError(f"motion prefix strength must be {recipe.MOTION_PREFIX_STRENGTH}")
        if self.references is not None:
            refs = tuple(self.references)
            if not 1 <= len(refs) <= MAX_REFERENCES or not all(isinstance(r, ReferenceInput) for r in refs):
                raise ProtocolError(f"references must hold 1..{MAX_REFERENCES} ReferenceInput items when present")
            if [r.slot for r in refs] != list(range(1, len(refs) + 1)):
                raise ProtocolError("reference slots must be 1..n in order")
            if sum(1 for r in refs if r.role == "background") > 1:
                raise ProtocolError("at most one reference is a background")
            object.__setattr__(self, "references", refs)
        if self.reference_adapter is not None:
            if not isinstance(self.reference_adapter, ReferenceAdapterRef):
                raise ProtocolError("reference_adapter must be a ReferenceAdapterRef")
            if not self.references:
                raise ProtocolError("a reference_adapter needs the references it conditions on")
            roles = [r.role for r in self.references]
            if "background" in roles[:-1]:
                raise ProtocolError("with a reference_adapter the background reference is the last slot (MSR order)")
            if self.reference is not None:
                raise ProtocolError("with a reference_adapter a continuation carries no scene reference guide")
        if self.end_guide is not None and (self.reference_adapter is not None or self.reference_sheet is not None):
            raise ProtocolError("the end-frame hold is not combined with identity hold (reference_adapter, "
                                "reference_sheet)")
        if self.tone_hold is not None and not isinstance(self.tone_hold, ToneHold):
            raise ProtocolError("tone_hold must be a ToneHold")
        if self.reference_sheet is not None:
            if not isinstance(self.reference_sheet, ReferenceSheetRef):
                raise ProtocolError("reference_sheet must be a ReferenceSheetRef")
            if self.reference_adapter is not None:
                raise ProtocolError("a request conditions through a reference adapter or a reference sheet, not both")
        if self.tail is not None:
            if not isinstance(self.tail, PinnedTail):
                raise ProtocolError("tail must be a PinnedTail")
            if self.end_guide is not None:
                raise ProtocolError("a pinned tail already fixes the end: it is not combined with the end-frame hold")
            start = recipe.redo_tail_start(self.output_frames)  # post-S13 D6: the segment's own last frames
            if self.tail.start_frame != start:
                raise ProtocolError(f"a {self.output_frames}-frame segment's pinned tail starts at frame {start}, "
                                    f"got {self.tail.start_frame}")
            try:
                self.tail_frame_indices
            except ValueError as exc:
                raise ProtocolError(str(exc)) from None

    @property
    def tail_frame_indices(self) -> tuple[int, ...]:
        """The render frames a pinned tail's frames guide (post-S13 R1); empty without one."""
        if self.tail is None:
            return ()
        return recipe.redo_tail_frame_indices(self.frames, None if self.prefix is None else self.prefix.frames)

    @property
    def output_frames(self) -> int:
        """Frames of the produced media: a prefix's frames and the anchor after it are dropped (the
        output starts on the frame after the anchor); without a prefix, the render's last frame is."""
        return self.frames - (self.prefix.frames + 1 if self.prefix is not None else 1)

    @property
    def reference(self) -> Conditioning | None:
        """A continuation's scene reference guide (post-S13 D5c), or ``None``."""
        if self.mode == "continuation" and len(self.conditioning) >= 2:
            item = self.conditioning[1]
            if item.binding == "guide" and item.frame_idx == recipe.REFERENCE_GUIDE_FRAME_IDX:
                return item
        return None

    @property
    def end_guide(self) -> Conditioning | None:
        """A held render's end still (post-S13 H1: the last item, a guide at the last render frame), or ``None``."""
        last = self.conditioning[-1] if len(self.conditioning) >= 2 else None
        if last is not None and last.binding == "guide" and last.frame_idx == recipe.hold_guide_frame_idx(self.frames):
            return last
        return None

    # Recipe-locked constructors used by the coordinator.
    @classmethod
    def seeded_opening(cls, *, image_path: str, end_still_path: str | None = None, **kw: Any) -> RenderRequest:
        cond = (Conditioning(image_path, 0, "replace", recipe.ANCHOR_REPLACE_STRENGTH),)
        profile = _profile_defaults("seeded_opening", kw)
        return cls(mode="seeded_opening", conditioning=cond + _end_guide(end_still_path, profile["frames"]), **profile)

    @classmethod
    def continuation(cls, *, anchor_path: str, prefix: MotionPrefix | None = None, reference_path: str | None = None,
                     end_still_path: str | None = None, **kw: Any) -> RenderRequest:  # fmt: skip
        cond: tuple[Conditioning, ...] = (Conditioning(anchor_path, 0, "replace", recipe.ANCHOR_REPLACE_STRENGTH),)
        if reference_path is not None:
            cond += (Conditioning(reference_path, recipe.REFERENCE_GUIDE_FRAME_IDX, "guide",
                                  recipe.REFERENCE_GUIDE_STRENGTH),)  # fmt: skip
        profile = _profile_defaults("continuation", kw, prefix=prefix is not None,
                                    prefix_frames=recipe.MOTION_PREFIX_FRAMES if prefix is None else prefix.frames)
        return cls(mode="continuation", conditioning=cond + _end_guide(end_still_path, profile["frames"]),
                   prefix=prefix, **profile)  # fmt: skip

    def to_json(self) -> dict[str, Any]:
        data = {
            "protocol": PROTOCOL_VERSION,
            "type": "render",
            "job_id": self.job_id,
            "revision": self.revision,
            "mode": self.mode,
            "model_bundle_id": self.model_bundle_id,
            "prompt": self.prompt,
            "conditioning": [c.to_json() for c in self.conditioning],
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
            "frames": self.frames,
            "seed": self.seed,
            "output_dir": self.output_dir,
        }
        if self.prefix is not None:
            data["prefix"] = self.prefix.to_json()
        if self.references is not None:
            data["references"] = [r.to_json() for r in self.references]
        if self.reference_adapter is not None:
            data["reference_adapter"] = self.reference_adapter.to_json()
        if self.tone_hold is not None:
            data["tone_hold"] = self.tone_hold.to_json()
        if self.reference_sheet is not None:
            data["reference_sheet"] = self.reference_sheet.to_json()
        if self.tail is not None:
            data["tail"] = self.tail.to_json()
        return data

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> RenderRequest:
        _exact_keys(data, cls.KEYS, "render", optional=cls.OPTIONAL_KEYS)
        items = data["conditioning"]
        if not isinstance(items, list) or not 1 <= len(items) <= 4:
            raise ProtocolError("conditioning must be a list of 1..4 items")
        if "prefix" in data and data["prefix"] is None:
            raise ProtocolError("prefix must be an object when present")
        references = None
        if "references" in data:
            if not isinstance(data["references"], list):
                raise ProtocolError("references must be a list when present")
            references = tuple(ReferenceInput.from_json(item) for item in data["references"])
        if "reference_adapter" in data and data["reference_adapter"] is None:
            raise ProtocolError("reference_adapter must be an object when present")
        if "tone_hold" in data and data["tone_hold"] is None:
            raise ProtocolError("tone_hold must be an object when present")
        if "reference_sheet" in data and data["reference_sheet"] is None:
            raise ProtocolError("reference_sheet must be an object when present")
        if "tail" in data and data["tail"] is None:
            raise ProtocolError("tail must be an object when present")
        return cls(
            tail=PinnedTail.from_json(data["tail"]) if "tail" in data else None,
            reference_sheet=ReferenceSheetRef.from_json(data["reference_sheet"]) if "reference_sheet" in data else None,
            tone_hold=ToneHold.from_json(data["tone_hold"]) if "tone_hold" in data else None,
            references=references,
            reference_adapter=ReferenceAdapterRef.from_json(data["reference_adapter"]) if "reference_adapter" in data else None,
            prefix=MotionPrefix.from_json(data["prefix"]) if "prefix" in data else None,
            job_id=_job_id(data["job_id"]),
            revision=_int(data, "revision", low=0),
            mode=_choice(data, "mode", MODES),
            model_bundle_id=_bundle_id(data["model_bundle_id"]),
            prompt=checked_prompt(data["prompt"]),
            conditioning=tuple(Conditioning.from_json(item) for item in items),
            width=_int(data, "width", low=1),
            height=_int(data, "height", low=1),
            fps=_int(data, "fps", low=1),
            frames=_int(data, "frames", low=1),
            seed=_int(data, "seed", low=0, high=_MAX_SEED),
            output_dir=checked_local_path(data["output_dir"], "output_dir"),
        )


def _end_guide(path: str | None, frames: int) -> tuple[Conditioning, ...]:
    """The end-frame hold's guide item (post-S13 H1), or nothing."""
    if path is None:
        return ()
    return (Conditioning(path, recipe.hold_guide_frame_idx(frames), "guide", recipe.HOLD_GUIDE_STRENGTH),)


def _profile_defaults(mode: str, kw: dict[str, Any], *, prefix: bool = False,
                      prefix_frames: int = recipe.MOTION_PREFIX_FRAMES) -> dict[str, Any]:
    """The mode's locked profile at the requested size (default size when none is given) for a segment of
    ``kw["output_frames"]`` published frames (post-S13 D6; default the pre-D6 ``recipe.SEGMENT_FRAMES``)."""
    size = (kw.get("width", recipe.WIDTH), kw.get("height", recipe.HEIGHT))
    output = kw.pop("output_frames", recipe.SEGMENT_FRAMES)
    try:
        width, height, fps, frames = recipe.profile_for(mode, *size, prefix=prefix, output_frames=output,
                                                        prefix_frames=prefix_frames)  # fmt: skip
    except ValueError as exc:
        raise ProtocolError(str(exc)) from None
    out = {"width": width, "height": height, "fps": fps, "frames": frames}
    out.update(kw)
    return out


@dataclass(frozen=True)
class LengthRequest:
    """Post-S13 D6: predict a segment's length from its LTX ``prompt`` (``type`` ``length``).

    The worker encodes the prompt exactly as a render of it would (the prompt-encoding cache then serves the render)
    and runs the official LTX-2.5 duration head on the encoding. It answers :class:`LengthResult`: the head's raw
    prediction in seconds, or why there is none (the app then uses ``recipe.LENGTH_FALLBACK_FRAMES``). ``job_id``
    names the render it is for; nothing is written.
    """

    job_id: str
    model_bundle_id: str
    prompt: str
    fps: int
    type: str = field(default="length", init=False)

    KEYS: ClassVar[tuple[str, ...]] = ("protocol", "type", "job_id", "model_bundle_id", "prompt", "fps")

    def __post_init__(self) -> None:
        _job_id(self.job_id)
        _bundle_id(self.model_bundle_id)
        checked_prompt(self.prompt)
        _int({"fps": self.fps}, "fps", low=1)

    def to_json(self) -> dict[str, Any]:
        return {"protocol": PROTOCOL_VERSION, "type": "length", "job_id": self.job_id,
                "model_bundle_id": self.model_bundle_id, "prompt": self.prompt, "fps": self.fps}  # fmt: skip

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> LengthRequest:
        _exact_keys(data, cls.KEYS, "length")
        return cls(_job_id(data["job_id"]), _bundle_id(data["model_bundle_id"]), checked_prompt(data["prompt"]),
                   _int(data, "fps", low=1))  # fmt: skip


@dataclass(frozen=True)
class LengthResult:
    """Post-S13 D6: the answer to :class:`LengthRequest` (``type`` ``length_result``).

    ``seconds``: the duration head's raw prediction (unclamped, unsnapped), or ``None`` with ``failure`` saying why
    (no head installed, or the prediction failed). ``head``: the head file's identity (``name@sha256[:12]``) when one
    is loaded. ``ms``: the prediction's time, prompt encoding included.
    """

    job_id: str
    seconds: float | None
    failure: str | None
    head: str | None
    ms: float
    type: str = field(default="length_result", init=False)

    KEYS: ClassVar[tuple[str, ...]] = ("protocol", "type", "job_id", "seconds", "failure", "head", "ms")

    def __post_init__(self) -> None:
        _job_id(self.job_id)
        if (self.seconds is None) == (self.failure is None):
            raise ProtocolError("a length result carries seconds or a failure, not both")
        if self.seconds is not None:
            _float({"seconds": self.seconds}, "seconds")
        if self.failure is not None:
            _str({"failure": self.failure}, "failure", max_chars=MAX_MESSAGE_CHARS)
        if self.head is not None:
            _str({"head": self.head}, "head", max_chars=200)
        _float({"ms": self.ms}, "ms")

    def to_json(self) -> dict[str, Any]:
        return {"protocol": PROTOCOL_VERSION, "type": "length_result", "job_id": self.job_id, "seconds": self.seconds,
                "failure": self.failure, "head": self.head, "ms": self.ms}  # fmt: skip

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> LengthResult:
        _exact_keys(data, cls.KEYS, "length_result")
        return cls(_job_id(data["job_id"]), None if data["seconds"] is None else _float(data, "seconds"),
                   data["failure"], data["head"], _float(data, "ms"))  # fmt: skip


@dataclass(frozen=True)
class ShutdownRequest:
    type: str = field(default="shutdown", init=False)

    def to_json(self) -> dict[str, Any]:
        return {"protocol": PROTOCOL_VERSION, "type": "shutdown"}

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> ShutdownRequest:
        _exact_keys(data, ("protocol", "type"), "shutdown")
        return cls()


# --- worker -> server --------------------------------------------------------------------


@dataclass(frozen=True)
class DeviceInfo:
    name: str
    capability: str
    total_vram_bytes: int

    def to_json(self) -> dict[str, Any]:
        return {"name": self.name, "capability": self.capability, "total_vram_bytes": self.total_vram_bytes}

    @classmethod
    def from_json(cls, data: Any) -> DeviceInfo | None:
        if data is None:
            return None
        if not isinstance(data, dict):
            raise ProtocolError("device must be an object or null")
        _exact_keys(data, ("name", "capability", "total_vram_bytes"), "device")
        return cls(
            _str(data, "name", max_chars=200),
            _str(data, "capability", max_chars=16),
            _int(data, "total_vram_bytes", low=0),
        )


@dataclass(frozen=True)
class Ready:
    worker_pid: int
    generation: int
    model_bundle_id: str
    recipe_id: str
    fake: bool
    device: DeviceInfo | None
    load_ms: float
    load_count: int
    cuda_init_count: int
    type: str = field(default="ready", init=False)

    KEYS: ClassVar[tuple[str, ...]] = (
        "protocol", "type", "worker_pid", "generation", "model_bundle_id", "recipe_id", "fake", "device",
        "load_ms", "load_count", "cuda_init_count",
    )  # fmt: skip

    def to_json(self) -> dict[str, Any]:
        return {
            "protocol": PROTOCOL_VERSION,
            "type": "ready",
            "worker_pid": self.worker_pid,
            "generation": self.generation,
            "model_bundle_id": self.model_bundle_id,
            "recipe_id": self.recipe_id,
            "fake": self.fake,
            "device": None if self.device is None else self.device.to_json(),
            "load_ms": self.load_ms,
            "load_count": self.load_count,
            "cuda_init_count": self.cuda_init_count,
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> Ready:
        _exact_keys(data, cls.KEYS, "ready")
        return cls(
            worker_pid=_int(data, "worker_pid", low=1),
            generation=_int(data, "generation", low=1),
            model_bundle_id=_bundle_id(data["model_bundle_id"]),
            recipe_id=_str(data, "recipe_id", max_chars=100),
            fake=_bool(data, "fake"),
            device=DeviceInfo.from_json(data["device"]),
            load_ms=_float(data, "load_ms"),
            load_count=_int(data, "load_count", low=0),
            cuda_init_count=_int(data, "cuda_init_count", low=0),
        )


MAX_STEPS = 1000


@dataclass(frozen=True)
class Progress:
    """A job entered ``phase``; in ``diffusion`` optionally ``step`` of ``steps`` denoising steps done."""

    job_id: str
    phase: str
    step: int | None = None
    steps: int | None = None
    type: str = field(default="progress", init=False)

    def __post_init__(self) -> None:
        if (self.step is None) != (self.steps is None):
            raise ProtocolError("progress step and steps go together")
        if self.step is not None:
            if self.phase != "diffusion":
                raise ProtocolError("only diffusion progress counts steps")
            _int({"steps": self.steps}, "steps", low=1, high=MAX_STEPS)
            _int({"step": self.step}, "step", low=0, high=self.steps)

    def to_json(self) -> dict[str, Any]:
        data: dict[str, Any] = {"protocol": PROTOCOL_VERSION, "type": "progress", "job_id": self.job_id,
                                "phase": self.phase}  # fmt: skip
        if self.step is not None:
            data["step"], data["steps"] = self.step, self.steps
        return data

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> Progress:
        _exact_keys(data, ("protocol", "type", "job_id", "phase"), "progress", optional=("step", "steps"))
        step = _int(data, "step", low=0) if "step" in data else None
        steps = _int(data, "steps", low=1) if "steps" in data else None
        return cls(_job_id(data["job_id"]), _choice(data, "phase", PHASES), step, steps)


@dataclass(frozen=True)
class Complete:
    """One finished render; ``media_path`` is a synchronized A/V file inside ``output_dir``."""

    job_id: str
    revision: int
    mode: str
    model_bundle_id: str
    media_path: str
    media_format: str
    width: int
    height: int
    stage1_width: int
    stage1_height: int
    fps: int
    frames: int
    has_audio: bool
    audio_sample_rate: int
    duration_s: float
    timings: dict[str, float]
    peak_vram_bytes: int  # peak allocated during the job
    peak_vram_reserved_bytes: int
    vram_allocated_after_bytes: int
    vram_reserved_after_bytes: int
    host_rss_bytes: int
    io_read_bytes: int  # bytes this process read from files during the job (checkpoint rereads)
    worker_pid: int
    load_count: int
    cuda_init_count: int
    jobs_completed: int
    # Post-S13 T1: what the tone hold did (only for a request with ``tone_hold``); None: the key is absent.
    tone: dict[str, Any] | None = None
    # Post-S13 R1: how a pinned-tail render was spliced (only for a request with ``tail``); None: the key is absent.
    splice: dict[str, Any] | None = None
    type: str = field(default="complete", init=False)

    KEYS: ClassVar[tuple[str, ...]] = (
        "protocol", "type", "job_id", "revision", "mode", "model_bundle_id", "media_path", "media_format",
        "width", "height", "stage1_width", "stage1_height", "fps", "frames", "has_audio", "audio_sample_rate",
        "duration_s", "timings", "peak_vram_bytes", "peak_vram_reserved_bytes", "vram_allocated_after_bytes",
        "vram_reserved_after_bytes", "host_rss_bytes", "io_read_bytes", "worker_pid", "load_count",
        "cuda_init_count", "jobs_completed",
    )  # fmt: skip

    def to_json(self) -> dict[str, Any]:
        data: dict[str, Any] = {"protocol": PROTOCOL_VERSION}
        for key in self.KEYS[1:]:
            data[key] = getattr(self, key)
        data["timings"] = dict(self.timings)
        if self.tone is not None:
            data["tone"] = self.tone
        if self.splice is not None:
            data["splice"] = self.splice
        return data

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> Complete:
        _exact_keys(data, cls.KEYS, "complete", optional=("tone", "splice"))
        if "tone" in data and not isinstance(data["tone"], dict):
            raise ProtocolError("tone must be an object when present")
        if "splice" in data and not isinstance(data["splice"], dict):
            raise ProtocolError("splice must be an object when present")
        timings = data["timings"]
        if not isinstance(timings, dict) or set(timings) != set(TIMING_KEYS):
            raise ProtocolError(f"timings must have exactly {TIMING_KEYS}")
        return cls(
            job_id=_job_id(data["job_id"]),
            revision=_int(data, "revision", low=0),
            mode=_choice(data, "mode", MODES),
            model_bundle_id=_bundle_id(data["model_bundle_id"]),
            media_path=checked_local_path(data["media_path"], "media_path"),
            media_format=_choice(data, "media_format", MEDIA_FORMATS),
            width=_int(data, "width", low=1),
            height=_int(data, "height", low=1),
            stage1_width=_int(data, "stage1_width", low=1),
            stage1_height=_int(data, "stage1_height", low=1),
            fps=_int(data, "fps", low=1),
            frames=_int(data, "frames", low=1),
            has_audio=_bool(data, "has_audio"),
            audio_sample_rate=_int(data, "audio_sample_rate", low=0),
            duration_s=_float(data, "duration_s"),
            timings={k: _float(timings, k) for k in TIMING_KEYS},
            peak_vram_bytes=_int(data, "peak_vram_bytes", low=0),
            peak_vram_reserved_bytes=_int(data, "peak_vram_reserved_bytes", low=0),
            vram_allocated_after_bytes=_int(data, "vram_allocated_after_bytes", low=0),
            vram_reserved_after_bytes=_int(data, "vram_reserved_after_bytes", low=0),
            host_rss_bytes=_int(data, "host_rss_bytes", low=0),
            io_read_bytes=_int(data, "io_read_bytes", low=0),
            worker_pid=_int(data, "worker_pid", low=1),
            load_count=_int(data, "load_count", low=0),
            cuda_init_count=_int(data, "cuda_init_count", low=0),
            jobs_completed=_int(data, "jobs_completed", low=1),
            tone=data.get("tone"),
            splice=data.get("splice"),
        )


@dataclass(frozen=True)
class ErrorMessage:
    job_id: str | None
    code: str
    message: str
    fatal: bool
    type: str = field(default="error", init=False)

    def __post_init__(self) -> None:
        if self.code not in ERROR_CODES:
            raise ProtocolError(f"code must be one of {ERROR_CODES}")
        object.__setattr__(self, "message", (self.message or self.code)[:MAX_MESSAGE_CHARS])

    def to_json(self) -> dict[str, Any]:
        return {
            "protocol": PROTOCOL_VERSION,
            "type": "error",
            "job_id": self.job_id,
            "code": self.code,
            "message": self.message,
            "fatal": self.fatal,
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> ErrorMessage:
        _exact_keys(data, ("protocol", "type", "job_id", "code", "message", "fatal"), "error")
        job = data["job_id"]
        return cls(
            None if job is None else _job_id(job),
            _choice(data, "code", ERROR_CODES),
            _str(data, "message", max_chars=MAX_MESSAGE_CHARS),
            _bool(data, "fatal"),
        )


WARM_UP_STATES = ("running", "done", "preempted", "stopped", "failed", "unsupported")
WARM_UP_FINAL_STATES = WARM_UP_STATES[1:]
_MAX_WARM_ENTRIES = 16
_WARM_KEY_RE = re.compile(r"^[a-z0-9_]{1,40}$")


def _warm_numbers(value: Any, what: str) -> dict[str, float] | None:
    if value is None:
        return None
    if not isinstance(value, dict) or len(value) > _MAX_WARM_ENTRIES:
        raise ProtocolError(f"{what} must be an object of at most {_MAX_WARM_ENTRIES} numbers")
    out: dict[str, float] = {}
    for key, number in value.items():
        if not isinstance(key, str) or not _WARM_KEY_RE.match(key):
            raise ProtocolError(f"{what} key {key!r} is not a short lower-case name")
        out[key] = _float({key: number}, key)
    return out


@dataclass(frozen=True)
class WarmUp:
    """Post-S13 W1: the worker warming itself after ``ready`` (``type`` ``warm_up``; see the module).

    ``state``: one of :data:`WARM_UP_STATES`. ``ms``: the warm-up's time so far (final states). ``parts``: each warmed
    part's time in ms (``transformer`` = the RAM fill of the streamed transformer, then the other blocks). ``detail``:
    why it stopped, failed or is unsupported. ``waited_ms`` (``preempted``): how long the first request that arrived
    waited for the warm-up to yield. ``figures``: memory minima seen by its guards (GiB) and fill counts.
    """

    state: str
    ms: float | None = None
    parts: dict[str, float] | None = None
    detail: str | None = None
    waited_ms: float | None = None
    figures: dict[str, float] | None = None
    type: str = field(default="warm_up", init=False)

    KEYS: ClassVar[tuple[str, ...]] = ("protocol", "type", "state", "ms", "parts", "detail", "waited_ms", "figures")

    def __post_init__(self) -> None:
        if self.state not in WARM_UP_STATES:
            raise ProtocolError(f"warm_up state must be one of {WARM_UP_STATES}")
        for key in ("ms", "waited_ms"):
            value = getattr(self, key)
            if value is not None:
                _float({key: value}, key)
        object.__setattr__(self, "parts", _warm_numbers(self.parts, "parts"))
        object.__setattr__(self, "figures", _warm_numbers(self.figures, "figures"))
        if self.detail is not None:
            object.__setattr__(self, "detail", _str({"detail": self.detail[:MAX_MESSAGE_CHARS]}, "detail",
                                                    max_chars=MAX_MESSAGE_CHARS, allow_empty=True))  # fmt: skip

    @property
    def final(self) -> bool:
        return self.state in WARM_UP_FINAL_STATES

    def to_json(self) -> dict[str, Any]:
        return {"protocol": PROTOCOL_VERSION, "type": "warm_up", "state": self.state, "ms": self.ms,
                "parts": self.parts, "detail": self.detail, "waited_ms": self.waited_ms,
                "figures": self.figures}  # fmt: skip

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> WarmUp:
        _exact_keys(data, cls.KEYS, "warm_up")
        ms = None if data["ms"] is None else _float(data, "ms")
        waited = None if data["waited_ms"] is None else _float(data, "waited_ms")
        detail = data["detail"]
        if detail is not None:
            detail = _str(data, "detail", max_chars=MAX_MESSAGE_CHARS, allow_empty=True)
        return cls(_choice(data, "state", WARM_UP_STATES), ms, data["parts"], detail, waited, data["figures"])


ServerMessage = RenderRequest | LengthRequest | ShutdownRequest
WorkerMessage = Ready | Progress | Complete | LengthResult | WarmUp | ErrorMessage

_SERVER_TYPES: dict[str, Any] = {"render": RenderRequest, "length": LengthRequest, "shutdown": ShutdownRequest}
_WORKER_TYPES: dict[str, Any] = {"ready": Ready, "progress": Progress, "complete": Complete,
                                 "length_result": LengthResult, "warm_up": WarmUp, "error": ErrorMessage}  # fmt: skip


# --- framing -----------------------------------------------------------------------------


def encode(message: ServerMessage | WorkerMessage) -> bytes:
    """One JSON line (ASCII, so no raw newline can appear inside it)."""
    line = json.dumps(message.to_json(), ensure_ascii=True, allow_nan=False, separators=(",", ":")).encode("ascii")
    if len(line) + 1 > MAX_LINE_BYTES:
        raise ProtocolError(f"message exceeds {MAX_LINE_BYTES} bytes")
    return line + b"\n"


def _decode(line: bytes | str, types: dict[str, Any]) -> Any:
    raw = line.encode("utf-8") if isinstance(line, str) else line
    if len(raw) > MAX_LINE_BYTES:
        raise ProtocolError(f"line exceeds {MAX_LINE_BYTES} bytes")
    try:
        data = json.loads(raw.decode("utf-8"), parse_constant=_reject_constant)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ProtocolError(f"not a JSON line: {exc}") from None
    if not isinstance(data, dict):
        raise ProtocolError("a message must be a JSON object")
    if data.get("protocol") != PROTOCOL_VERSION or isinstance(data.get("protocol"), bool):
        raise ProtocolError(f"unsupported protocol version {data.get('protocol')!r}; expected {PROTOCOL_VERSION}")
    kind = types.get(data.get("type"))  # type: ignore[arg-type]
    if kind is None:
        raise ProtocolError(f"unexpected message type {data.get('type')!r}")
    try:
        return kind.from_json(data)
    except KeyError as exc:
        raise ProtocolError(f"missing field {exc}") from None
    except TypeError as exc:
        raise ProtocolError(str(exc)) from None


def _reject_constant(name: str) -> Any:
    raise ProtocolError(f"non-finite number {name} is not allowed")


def decode_server_message(line: bytes | str) -> ServerMessage:
    return _decode(line, _SERVER_TYPES)


def decode_worker_message(line: bytes | str) -> WorkerMessage:
    return _decode(line, _WORKER_TYPES)


def peek_job_id(line: bytes | str) -> str | None:
    """Best-effort job id of a rejected request, so its error can be correlated."""
    try:
        data = json.loads(line)
        job = data.get("job_id") if isinstance(data, dict) else None
        return job if isinstance(job, str) and _JOB_ID_RE.match(job) else None
    except (ValueError, TypeError):
        return None
