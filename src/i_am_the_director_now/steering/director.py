"""CPU visual director: image-grounded opening and continuation prompts.

Two narrow tasks, both served by one resident CPU llama.cpp service:

* :meth:`Director.resolve_opening` - the uploaded image (the literal first frame of the
  seeded opening) plus the user's seed prompt become the scene's description and one grounded LTX
  prompt that starts from that image. There is no prior scene context.
* :meth:`Director.resolve_direction` - the committed boundary anchor, the scene's description and
  compact context, and the user's short instruction become the updated description and one grounded
  LTX prompt.

Messages use the model's native chat template through llama.cpp's multimodal chat path:
a system turn holding the editable system prompt, then the (stable-per-scene) task mode
and scene context, followed by one user turn whose content is the image first and the
user's words second. What stays the same comes before what changes, so the
server's prompt cache can reuse it: an opening's two requests (the description and the
direction) send the system prompt alone, then the image they share, then the task text and
the words (``build_messages(image_first=True)``); a continuation keeps the scene context in
the system turn; one tiny pre-warm request after the startup probe caches the system
prompt (:meth:`Director.prewarm`). No tools, no JSON mode, no thinking turn.

The director leads the prompt (W22, the Owner's decision of 2026-11-27). Every direction (and every part of a split
one) is first ONE prompt request: the frame, the scene's current description (who is in it, how they look, the place
and the light), the Cast the user put in the scene (names, their descriptions, Face only), the last few directions, the
user's words and the guidance (the system prompt). Its reply has a fixed form (:func:`parse_prompt_reply`): a
``Changes:`` line (what this direction changes: people, look, place, light, or none) and the full LTX prompt
(``Prompt:``). Post-S13 W24 (the Owner: "That's fine if two is needed to successfully direct the movie"): when the
Changes line names anything, or the scene has no stored description yet (an opening, whose observed description is
only its context, or a scene started from a picture alone), a second, short request asks for the scene
description as that prompt leaves it (:func:`scene_task_text`, the system prompt's "Scene description task"): the
previous description, the frame, the Cast and the prompt just written; its reply is ``People: N``, one sentence per
person, ``Place:`` (:func:`parse_scene_reply`). The application stores the description as the scene's state for the
next direction and sends the prompt to LTX as written; nothing in the application decides from the user's words what
the model may attempt (no word lists, no notes, no app-written sentences). A malformed reply (of either request) is
asked for once more, then the direction fails plainly (the literal user text, ``enhancement_failed``).

The scene's first description is observed: an opening first describes the upload in its own short request (the
editable appearance request, a counted three-part reply, :func:`parse_scene_description`), and the opening's direction
request gets it as context. A description that a direction changes (its ``Changes:`` line lists anything) is
``requested`` by that revision and becomes the scene's state; a continuation whose reply changes nothing keeps the
scene's description exactly (``kept``: no second request, no rewording drifts into the state), as does a failed
direction; the first description the director writes (an opening's, from its observed one, or a scene's without one)
is ``observed``. The changes also tell the identity
hold (a requested change renders without the scene's reference frame) and the tone hold (a requested light change
re-anchors the look).

The Cast. When the user supplied reference images, each is described through the same appearance request (one image
per call, once per reference; the description is cached by the image's SHA-256, its role, the request revision and the
director), and the descriptions, labelled with the user's names, reach every direction request as the Cast
(:func:`compose_reference_appearance`). A Face only subject is described without clothing (:data:`FACE_ONLY_ROLE`, the
code rule ``clothing.without_clothing``); the director is told which people are Face only, and the reply's description
and prompt are cleaned of any garment only that person's picture shows and of any "no glasses" mention
(:func:`face_only_backstop`).

End states (the end-frame hold). :meth:`Director.end_state` is a third, separate task: the scene's hold
reference image and the direction's prompt become one sentence describing the visible end pose (the image edit's
target, ``imagegen/still.py``). Its system text is its own shipped default, ``config/guidance/requests/hold-end-still.md``
(not editable; the director system prompt and its edits are not involved), one request, no retry. Since PE the request
is composed with prompting guidance for the task and for the image model the app detected (``steering/guidance.py``):
the guides the evaluation adopted, and any guide the Owner overrides; with none, the request is unchanged byte for byte.

Every result keeps the user's original text verbatim and separate from the description and the prompt,
records its source attribution (image, anchor, prompt revision, director bundle) and
timings. On timeout, server error or a reply that fails its form twice, the prompt is the
literal user text (or seed prompt) with the ``enhancement_failed`` diagnostic; nothing
here publishes scenes, mutates persistent state or fabricates scene facts.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Protocol

from i_am_the_director_now.steering.llama_server import (
    ChatReply,
    LlamaRequestTimeout,
    LlamaServer,
    LlamaServerConfig,
    LlamaServerError,
    MultimodalValidation,
    image_data_url,
    resolve_llama_server,
)
from i_am_the_director_now.steering.clothing import (
    clothing_words,
    without_clothing,
    without_garments,
    without_negated_glasses,
)
from i_am_the_director_now.steering.guidance import HOLD_END_STILL, GuideLibrary
from i_am_the_director_now.steering.prompt_loader import SPECIAL_TOKEN_RE, PromptLoader
from i_am_the_director_now.steering.scene_context import (
    APPEARANCE_OBSERVED,
    APPEARANCE_REQUESTED,
    MAX_APPEARANCE_CHARS,
    MAX_DESCRIPTION_CHARS,
    MAX_SCENE_APPEARANCE_CHARS,
    SceneContext,
    reference_key,
    reference_set_sha256,
)
from i_am_the_director_now.steering.typed_words import as_sent

MODE_OPENING = "seeded_opening"
MODE_CONTINUATION = "continuation"
ENHANCEMENT_FAILED = "enhancement_failed"
APPEARANCE_KEPT = "kept"  # the reply changes nothing, or the director failed: the scene keeps its description

DIRECTOR_BUNDLE = "director"
DIRECTOR_MODEL_FILE = "gemma-4-E2B-it-UD-Q4_K_XL.gguf"
DIRECTOR_MMPROJ_FILE = "mmproj-F16.gguf"

# The model's published default sampling (Gemma 4 generation config). min_p is pinned to
# 0 because llama.cpp would otherwise add its own 0.05 min-p on top of the model defaults.
DEFAULT_SAMPLING: dict[str, float | int] = {"temperature": 1.0, "top_p": 0.95, "top_k": 64, "min_p": 0.0}
DEFAULT_MAX_OUTPUT_TOKENS = 256
DEFAULT_REQUEST_TIMEOUT_S = 60.0
MAX_OUTPUT_CHARS = 1200
MAX_USER_TEXT_CHARS = 2000
MAX_IMAGE_BYTES = 16 << 20
_MIN_WORDS = 5

_IMAGE_TYPES = ((b"\x89PNG\r\n\x1a\n", "image/png"), (b"\xff\xd8\xff", "image/jpeg"))


class DirectorInputError(ValueError):
    """The caller supplied an unusable image or text (a contract error, not a model failure)."""


class GuardRejected(ValueError):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class ChatTransport(Protocol):
    def chat(self, payload: dict[str, Any], timeout_s: float) -> ChatReply: ...


class BackgroundTransport:
    """The director's transport for requests that yield to scene directions (W4): ``chat_background`` where the
    transport has it (:class:`~.llama_server.LlamaServer`), else its plain ``chat``."""

    def __init__(self, transport: Any) -> None:
        self._transport = transport

    def chat(self, payload: dict[str, Any], timeout_s: float) -> ChatReply:
        background = getattr(self._transport, "chat_background", None)
        if background is None:
            return self._transport.chat(payload, timeout_s)
        return background(payload, timeout_s)


@dataclass(frozen=True)
class AnchorRef:
    """The committed boundary frame the next scene continues from."""

    anchor_id: str
    path: Path
    revision: int


@dataclass(frozen=True)
class DirectorReference:
    """One user-supplied reference image; ``sha256`` is the recorded, verified identity. ``face_only``: a subject
    described by its face, hair, age and build only (:data:`FACE_ONLY_ROLE`), never its clothing."""

    slot: int
    role: str  # "subject" | "background"
    label: str
    path: Path
    sha256: str
    face_only: bool = False


@dataclass(frozen=True)
class DescriptionKey:
    """What a cached reference description depends on: the image, its role, the request and the director."""

    sha256: str
    role: str
    request_sha256: str
    director_id: str


class DescriptionCache(Protocol):
    def get(self, key: DescriptionKey) -> str | None: ...

    def put(self, key: DescriptionKey, text: str) -> None: ...


class MemoryDescriptionCache:
    """A process-local :class:`DescriptionCache` (the runtime passes its persistent one)."""

    def __init__(self) -> None:
        self._items: dict[DescriptionKey, str] = {}

    def get(self, key: DescriptionKey) -> str | None:
        return self._items.get(key)

    def put(self, key: DescriptionKey, text: str) -> None:
        self._items[key] = text


@dataclass(frozen=True)
class DirectorSource:
    image_role: str  # "upload" (seeded-opening first frame) or "anchor" (committed boundary frame)
    image_path: str
    image_sha256: str
    anchor_id: str | None
    anchor_revision: int | None
    epoch: int
    context_revision: int | None
    system_prompt_sha256: str
    director_bundle_id: str


@dataclass(frozen=True)
class DirectorTimings:
    total_ms: float
    prompt_ms: float | None = None
    generation_ms: float | None = None
    prompt_tokens: int | None = None
    cached_tokens: int | None = None
    generated_tokens: int | None = None
    appearance_ms: float | None = None  # the description requests (the opening's upload, the Cast; part of total_ms)
    replies: int | None = None  # direction replies asked for (2: the first did not have the reply form)
    # W24: the scene description request after the prompt (None: not asked: nothing changed, or the prompt failed).
    description_ms: float | None = None  # part of total_ms
    description_replies: int | None = None


@dataclass(frozen=True)
class DirectorResult:
    mode: str
    original_text: str  # the user's words, verbatim and never rewritten
    prompt: str  # the LTX prompt as the director wrote it (the literal user text on fallback)
    enhanced: bool
    diagnostic: str | None  # ENHANCEMENT_FAILED on fallback
    failure_reason: str | None
    source: DirectorSource
    timings: DirectorTimings
    server_pid: int | None
    appearance: str | None = None  # the scene description after this direction (None: none)
    appearance_origin: str | None = None  # observed | requested (changed now) | kept | None
    appearance_failure: str | None = None  # why the opening's or a Cast description could not be written now
    # The appearance-description request revision sent for this result (None: no description was requested).
    appearance_prompt_sha256: str | None = None
    # The fingerprint of the Cast (the reference set) the director was given (None: none), and each described
    # image's description SHA-256 by image SHA-256.
    appearance_references: str | None = None
    reference_descriptions: dict[str, str] | None = None
    # The director's reply says this direction changes the light (a requested change of the scene's look: the tone
    # hold takes the look it produces as the scene's new anchor look). Never for an opening.
    lighting_requested: bool = False
    # How many people the scene description counts (None: unknown: a scene from before W1 on fallback).
    appearance_people: int | None = None
    # What the director's reply says this direction changes (CHANGE_KINDS, in that order; empty: nothing or a failure).
    changes: tuple[str, ...] = ()


# -- input preparation ----------------------------------------------------------------

# What the director is sent of a reference image. A stored reference keeps up to 2048 px on its long side
# (media/anchors.MAX_REFERENCE_SIDE) for the image models; the director sees a copy at about the scene's size (the
# area of the frame it is grounded on: the normalized upload or the anchor), never enlarged.
DEFAULT_IMAGE_AREA = 768 * 448
PREWARM_TEXT = "Ready."
PREWARM_TIMEOUT_S = 60.0


def image_area(data: bytes) -> int | None:
    """The pixel area of a PNG or JPEG (``None``: unreadable)."""
    import io

    from PIL import Image, UnidentifiedImageError

    try:
        with Image.open(io.BytesIO(data)) as image:
            return image.width * image.height
    except (UnidentifiedImageError, OSError, ValueError):
        return None


def scaled_for_director(data: bytes, mime: str, area: int) -> tuple[bytes, str]:
    """``data`` scaled down to about ``area`` pixels (its shape kept) as a PNG; unchanged when it is not larger."""
    import io
    import math

    from PIL import Image, UnidentifiedImageError

    try:
        with Image.open(io.BytesIO(data)) as image:
            width, height = image.size
            if width * height <= area:
                return data, mime
            k = math.sqrt(area / (width * height))
            size = (max(1, round(width * k)), max(1, round(height * k)))
            scaled = image.convert("RGB").resize(size, Image.Resampling.LANCZOS)
    except (UnidentifiedImageError, OSError, ValueError):
        return data, mime
    out = io.BytesIO()
    scaled.save(out, format="PNG")
    return out.getvalue(), "image/png"


def read_image(path: Path) -> tuple[bytes, str]:
    try:
        data = Path(path).read_bytes()
    except OSError as exc:
        raise DirectorInputError(f"cannot read image {path}: {exc}") from None
    if not data or len(data) > MAX_IMAGE_BYTES:
        raise DirectorInputError(f"image {path} is empty or larger than {MAX_IMAGE_BYTES} bytes")
    for magic, mime in _IMAGE_TYPES:
        if data.startswith(magic):
            return data, mime
    raise DirectorInputError(f"image {path} is not PNG or JPEG")


def _user_text(text: str, what: str) -> str:
    if not isinstance(text, str) or not text.strip():
        raise DirectorInputError(f"{what} is empty")
    if len(text) > MAX_USER_TEXT_CHARS:
        raise DirectorInputError(f"{what} is longer than {MAX_USER_TEXT_CHARS} characters")
    return as_sent(text, director=True)  # the user's words verbatim, line breaks kept


_TAG_RE = re.compile(r"<(/?[^<>\s]{1,40})>")


def neutralize_markup(text: str) -> str:
    """Defuse tag-like sequences in user-supplied text so it can never alter turn
    structure (the original stays verbatim in the result; only the model copy changes)."""
    return _TAG_RE.sub(lambda m: "‹" + m.group(1) + "›", text)


# The shipped appearance-description request (the default of the editable prompt,
# an edit lives in .local/config/appearance.request.md, see steering/prompts.py). Self-contained:
# it holds every rule of the description (the system prompt has none: they leaked
# into action replies) and asks for a counted three-part reply the application parses
# (:func:`parse_scene_description`): the People line, one sentence per person, the Place line.
APPEARANCE_TASK = (
    "## Current task: appearance description mode\n"
    "The attached image is the scene's opening image. This task writes the scene's fixed description from it, from "
    "what you can clearly see. It is not a video prompt: no action, movement, camera, sound or closing shot.\n"
    "Answer in this form:\n"
    "People: how many people are clearly visible, as a digit. Many images show nobody (a room, a street, a landscape, "
    "objects): then the line is \"People: 0\".\n"
    "Then one short present-tense sentence for each visible person, and none when nobody is visible: name the person "
    "by the gender and age as they appear (a woman, a man, a girl, a boy, a teenage girl, a teenage boy; a child or a "
    "teenager is never \"a woman\" or \"a man\"), then build, face (glasses, beard or moustache when visible), hair "
    "and each visible garment with its colour and type.\n"
    "Place: always, also when nobody is visible: one or two short sentences on what kind of place it is, its main "
    "objects, the background and the light.\n"
    "- Never name a person, garment, object or body part that the image does not show or that the frame cuts off or "
    "hides, and never hedge with \"or\", \"possibly\" or \"suggesting\".\n"
    "- Leave out how much of a person the frame shows, where they stand, what they do or look at, the camera, sound, "
    "feelings, names and story: those change from shot to shot."
)


def appearance_task_text() -> str:
    return APPEARANCE_TASK


# The user turn of a description request (one per reference image, by its role). The
# scene's own description names the three parts of the reply.
DESCRIBE_SCENE_TEXT = "Write the People line, the people's sentences and the Place line."
DESCRIBE_TEXT = {
    "subject": (
        "Write the fixed appearance description of the person in this reference image: only that person, as "
        "visible (face, hair, clothing). Leave out the background: the reference image is not a frame of the scene."
    ),
    "background": (
        "Write the fixed appearance description of the place in this reference image: the setting and the light "
        "only, leaving out any people. The reference image is not a frame of the scene."
    ),
}
# A subject with Face only on (``domain/references.py``): its own request and cache role. The person's clothing comes
# from the scene's frames or the user's words, never from this picture; the code rule ``clothing.without_clothing``
# takes out whatever clothing the reply still names (the shared description request asks for each garment).
FACE_ONLY_ROLE = "face_only"
DESCRIBE_TEXT[FACE_ONLY_ROLE] = (
    "Write the fixed appearance description of the person in this reference image: only that person's face, hair, "
    "apparent age, build and glasses. For this person, leave out everything they wear, even though the task asks for "
    "garments: no clothes, hats, jewellery, bags or other accessories. Leave out the background: the reference image "
    "is not a frame of the scene."
)


def _description_role(ref: DirectorReference) -> str:
    """The request (and cache role) a reference is described with."""
    return FACE_ONLY_ROLE if ref.face_only and ref.role == "subject" else ref.role


# -- the scene description's typed parts ---------------------------------

_COUNT_WORDS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten".split())}
# "People: 2" first (bold or bulleted, alone on its line or followed by the first sentence on the same line).
_PEOPLE_LINE_RE = re.compile(
    r"^[\s*_#>-]{0,6}people[\s*_]{0,4}:[\s*_]{0,4}(?P<n>\d{1,2}|" + "|".join(_COUNT_WORDS) + r")\b[\s*_]{0,4}\.?",
    re.IGNORECASE,
)
# "Place:" where a line or a sentence starts; "Person 1:" labels the small director may add before a person.
_PLACE_LABEL_RE = re.compile(r"(?:^|(?<=[\s.!?]))[*_#>-]{0,4}place[\s*_]{0,4}:[\s*_]{0,4}", re.IGNORECASE | re.MULTILINE)
_PERSON_LABEL_RE = re.compile(r"(?:^|(?<=[\s.!?]))[*_#>-]{0,4}person\s*\d{1,2}[\s*_]{0,4}:[\s*_]{0,4}",
                              re.IGNORECASE | re.MULTILINE)  # fmt: skip


@dataclass(frozen=True)
class SceneDescription:
    """A scene description reply's three parts: the typed count, one sentence per person, the place.

    The LTX text (:attr:`text`) is the people's sentences, then the place, with no labels.
    """

    people: int
    persons: tuple[str, ...]
    place: str

    @property
    def text(self) -> str:
        return " ".join(part for part in (*self.persons, self.place) if part)

    def canonical(self) -> str:
        """The reply form again (what the description cache keeps, so a cached description keeps its count)."""
        return f"People: {self.people}\n{' '.join(self.persons)}\nPlace: {self.place}".replace("\n\n", "\n")


def _tidy_sentences(text: str) -> list[str]:
    """``text`` as clean sentences (a line break ends one too): no list or emphasis marks, a capital first letter,
    a closing full stop."""
    out = []
    for line in text.replace("**", " ").replace("__", " ").splitlines():
        for raw in _SENTENCE_SPLIT_RE.split(" ".join(line.split())):
            sentence = raw.strip(" *_#>-\t")
            if not sentence:
                continue
            sentence = sentence[:1].upper() + sentence[1:]
            out.append(sentence if re.search(r"[.!?][\"')\]]*$", sentence) else sentence + ".")
    return out


def parse_scene_description(content: str) -> SceneDescription | None:
    """The three parts of a description reply, or ``None`` for a reply without the "People:" line (free prose: an
    edited request that drops the form is handled as before W1).

    The place is what follows "Place:"; without that label, the sentences after the first ``People`` ones. With
    ``People: 0`` any sentence before the place belongs to the place. Labels never reach the LTX text.
    """
    if not isinstance(content, str):
        return None
    text = _THOUGHT_BLOCK_RE.sub("", content).strip()
    fenced = _FENCE_RE.match(text)
    if fenced:
        text = fenced.group(1).strip()
    match = _PEOPLE_LINE_RE.match(text)
    if match is None:
        return None
    word = match.group("n").lower()
    people = _COUNT_WORDS[word] if word in _COUNT_WORDS else int(word)
    rest = text[match.end() :]
    label = _PLACE_LABEL_RE.search(rest)
    if label is not None:
        persons_text, place_text = rest[: label.start()], rest[label.end() :]
    else:
        sentences = _tidy_sentences(rest)
        persons_text, place_text = " ".join(sentences[:people]), " ".join(sentences[people:])
    persons = _tidy_sentences(_PERSON_LABEL_RE.sub(" ", persons_text))
    place = _tidy_sentences(_PLACE_LABEL_RE.sub(" ", place_text))
    if people == 0:
        persons, place = [], [*persons, *place]
    return SceneDescription(people, tuple(persons), " ".join(place))


# -- the direction request -------------------------------------------------------------
#
# The task text names the mode and hands the director its context: the scene description (the scene's state, given as
# context and never pasted into the prompt by the application), the Cast and the recent directions. The reply form is
# the system prompt's own ("## Reply form", prompts.REPLY_FORM_LABELS): the task text only asks for it.

NO_DESCRIPTION = ("Scene description: none yet. The attached image shows the scene as it is: exactly the people it "
                  "shows (or nobody), the place and the light.")
OBSERVED_HEADER = "Scene description (the scene as observed in this image, before the seed prompt):"
CAST_HEADER = ("Cast (the people the user put in this scene, as their pictures show them; a name before a colon is "
               "the user's name for that person):")
FACE_ONLY_NOTE = ("Face only: {names}. Their Cast description gives only the face, hair, age and build; what they wear "
                  "comes from the scene description, the frame and the user's words, never from their Cast picture.")
REPLY_NOTE = "Reply in the reply form: the Changes line, then the Prompt."

# W24: the scene description request (after the prompt request, when its Changes line names anything or the scene has
# no description yet). The system prompt's section of that name holds its rules and its form; the task text names it.
SCENE_TASK_HEADING = "## Scene description task"
SCENE_FRAME = {
    MODE_OPENING: "the uploaded image: the exact first frame of the opening shot",
    MODE_CONTINUATION: "the last frame of the scene so far: the exact first frame of this shot",
}
PREVIOUS_HEADER = "Scene description before this shot:"
NO_PREVIOUS = ("Scene description before this shot: none yet. Start from the attached image: exactly the people it "
               "clearly shows (or nobody), the place and the light.")
SCENE_REPLY_NOTE = ("This task writes no shot: no Changes line and no Prompt. Reply in the scene description task's form "
                    "only: \"People:\" and the number of people on one line, then one sentence for each person on its "
                    "own line, then \"Place:\" and the place and the light.")
SCENE_USER_LABEL = "Prompt of this shot (what the video model renders from the attached image)"


@dataclass(frozen=True)
class ShotLength:
    """W38: how long the shot can be, as the director is told it (context, not a rule): the longest segment in
    whole seconds, and whether the video model's length follows the prompt's action (predicted) or every shot is the
    longest."""

    longest_s: int
    predicted: bool

    def text(self, shot: str = "This shot") -> str:
        """One sentence for a direction request (``shot`` "This shot") or the split request ("Each shot")."""
        if self.predicted:
            return f"{shot} lasts as long as its action takes, up to {self.longest_s} seconds."
        return f"{shot} lasts {self.longest_s} seconds."


@dataclass(frozen=True)
class CastContext:
    """The Cast as a direction request gets it: the composed descriptions and the Face only people's names."""

    text: str  # compose_reference_appearance of the described references ("": none could be described)
    face_only: tuple[str, ...] = ()


def cast_block(cast: CastContext | None) -> str:
    """The Cast part of a task text ("" without a Cast)."""
    if cast is None or not (cast.text or cast.face_only):
        return ""
    lines = [CAST_HEADER, neutralize_markup(cast.text)] if cast.text else [CAST_HEADER]
    if cast.face_only:
        lines.append(FACE_ONLY_NOTE.format(names=", ".join(neutralize_markup(n) for n in cast.face_only)))
    return "\n".join(lines)


def _with_length(task: str, length: ShotLength | None) -> str:
    """A task's first paragraph, then the shot's length (W38; none: the paragraph exactly as before)."""
    return task if length is None else f"{task} {length.text()}"


# W41: a direction the Owner sent with an end keyframe: the second image of the user turn is the shot's last frame.
KEYFRAME_NOTE = ("The second attached image is the last frame the user chose for this shot: the shot ends on it. The "
                 "prompt tells how the shot gets from the first frame to that one.")  # fmt: skip
SCENE_KEYFRAME_NOTE = "The second attached image is the shot's last frame, as the user chose it."


def _with_keyframe(task: str, keyframe: bool, note: str = KEYFRAME_NOTE) -> str:
    """A task's first paragraph, then the keyframe's sentence (W41; without one: the paragraph exactly as before)."""
    return f"{task}\n{note}" if keyframe else task


def opening_task_text(description: str | None, cast: CastContext | None = None,
                      length: ShotLength | None = None, keyframe: bool = False) -> str:  # fmt: skip
    """The opening task: the frame (and the shot's length; W41: the chosen last frame), the description observed in
    it (when there is one), the Cast, the reply form."""
    parts = [
        _with_keyframe(_with_length("## Current task: opening shot\nThe attached image is the uploaded image: the "
                                    "exact first frame of the opening shot. The seed prompt says what happens; it "
                                    "cannot change the place or the light.", length), keyframe),
        f"{OBSERVED_HEADER}\n{neutralize_markup(description)}" if description else NO_DESCRIPTION,
        cast_block(cast),
        REPLY_NOTE,
    ]
    return "\n\n".join(part for part in parts if part)


def continuation_task_text(context: SceneContext, cast: CastContext | None = None,
                           length: ShotLength | None = None, keyframe: bool = False) -> str:  # fmt: skip
    """The continuation task: the frame (and the shot's length; W41: the chosen last frame), the scene context (the
    description and the recent directions), the Cast."""
    parts = [
        _with_keyframe(_with_length("## Current task: next shot\nThe attached image is the last frame of the scene so "
                                    "far: the exact first frame of the next shot.", length), keyframe),
        neutralize_markup(context.render()),
        "" if context.appearance else NO_DESCRIPTION,
        cast_block(cast),
        REPLY_NOTE,
    ]
    return "\n\n".join(part for part in parts if part)


def scene_task_text(mode: str, previous: str | None, cast: CastContext | None = None, keyframe: bool = False) -> str:
    """The scene description task (W24): the frame (W41: and the chosen last frame), the description before the shot
    (when there is one), the Cast. The prompt the shot's first request wrote follows in the user turn
    (:data:`SCENE_USER_LABEL`)."""
    header = OBSERVED_HEADER if mode == MODE_OPENING else PREVIOUS_HEADER
    parts = [
        _with_keyframe(f"## Current task: scene description\nThe attached image is {SCENE_FRAME[mode]}. The prompt "
                       "below is this shot. Write the scene description as it stands at the end of that prompt.",
                       keyframe, SCENE_KEYFRAME_NOTE),
        f"{header}\n{neutralize_markup(previous)}" if previous else NO_PREVIOUS,
        cast_block(cast),
        SCENE_REPLY_NOTE,
    ]
    return "\n\n".join(part for part in parts if part)


def references_sha256(references: Sequence[DirectorReference]) -> str:
    """The fingerprint of the ordered reference set (as ``SceneContext.appearance_references`` holds it); a Face only
    subject is marked, so that switching it composes the description again."""
    return reference_set_sha256((r.role, r.label, reference_key(r.sha256, r.face_only and r.role == "subject"))
                                for r in references)  # fmt: skip


def _shortened(text: str, limit: int) -> str:
    """``text`` cut to whole sentences within ``limit`` characters (else at a word boundary)."""
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    cut = _cut_to_sentence(text, limit)
    if cut:
        return cut
    head = text[: max(1, limit - 1)].rsplit(" ", 1)[0].rstrip(",;:")
    return head + "\u2026"


# A free-prose subject description's sentences about the reference photo's surroundings ("The setting is ...",
# "The light is bright."): a reference image is not a frame of the scene, so they are left out of the scene's
# description (the background reference, or the frame itself, gives the setting). A description in
# the request's form is taken by its parts instead (a subject's people sentences, a background's place); this filter
# is only the handling of a reply without the form (an edited request that drops it).
_SURROUNDINGS_RE = re.compile(r"^(?:the\s+)?(?:setting|background|backdrop|lighting|light|scene|room)\b", re.I)


def _person_only(text: str) -> str:
    parsed = parse_scene_description(text)
    if parsed is not None:
        return " ".join(parsed.persons) or parsed.text
    kept = [s for s in _SENTENCE_SPLIT_RE.split(text.strip()) if s.strip() and not _SURROUNDINGS_RE.match(s.strip())]
    return " ".join(kept) or text


def _place_only(text: str) -> str:
    parsed = parse_scene_description(text)
    if parsed is None:
        return text
    return parsed.place or parsed.text


def compose_reference_appearance(parts: Sequence[tuple[str, str, str]]) -> str:
    """The Cast's text from ``(role, label, description)`` per reference, in slot order (W22: the Cast part of a
    direction request; before, the scene's fixed appearance).

    Subjects become "Label: description" joined with "; " (one sentence), without the sentences about the
    reference photo's surroundings; the background reference describes the setting, "Setting (Label):
    description". Each person's entry is shortened to its share of :data:`MAX_SCENE_APPEARANCE_CHARS`.

    Subject parts with the same label (trimmed, case-insensitive) are one person with several
    photos: ONE entry, named once, at the person's first photo, written from all of them (each photo's
    description shortened to its part of the person's share, joined as sentences). With every label different
    the text is exactly what it was before.
    """
    if not parts:
        return ""
    people: dict[str, list[tuple[str, str]]] = {}
    places: list[tuple[str, str]] = []
    for role, label, text in parts:
        if role == "background":
            places.append((label, text))
        else:
            people.setdefault(" ".join(label.split()).casefold(), []).append((label, text))
    entries = len(people) + len(places)
    share = max(80, (MAX_SCENE_APPEARANCE_CHARS - 16 * entries) // entries - 48)
    subjects = []
    for photos in people.values():
        each = share if len(photos) == 1 else max(80, share // len(photos))
        texts = [_shortened(_person_only(text), each).rstrip(" .;") for _, text in photos]
        body = ". ".join(t for t in texts if t)
        subjects.append(f"{photos[0][0]}: {body}" if body else photos[0][0])  # Face only can leave nothing to say
    settings = []
    for label, text in places:
        short = _shortened(_place_only(text), share)
        if not re.search(r"[.!?][\"')\]]*$", short):
            short += "."
        settings.append(f"Setting ({label}): {short}")
    out = "; ".join(subjects) + "." if subjects else ""
    return " ".join(part for part in (out, *settings) if part)


def build_messages(system_prompt: str, task_text: str, image_url: str, user_label: str, user_text: str, *,
                   image_first: bool = False, keyframe_url: str | None = None) -> list[dict]:  # fmt: skip
    """System turn (stable prompt, then mode/context) before one image-first user turn.

    ``image_first``: the system turn holds the stable prompt alone and the user turn the image, then the
    task text and the user's words, so requests that share the image (an opening's description and action) share
    everything up to the end of the image and the server reuses it (prompt cache) instead of encoding it again.
    ``keyframe_url`` (W41): the shot's chosen last frame, right after the first image (None: one image, as before).
    """
    images = [{"type": "image_url", "image_url": {"url": image_url}}]
    if keyframe_url is not None:
        images.append({"type": "image_url", "image_url": {"url": keyframe_url}})
    if image_first:
        return [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    *images,
                    {"type": "text", "text": f"{task_text}\n\n{user_label}: {neutralize_markup(user_text)}"},
                ],
            },
        ]
    return [
        {"role": "system", "content": f"{system_prompt}\n\n{task_text}"},
        {
            "role": "user",
            "content": [
                *images,
                {"type": "text", "text": f"{user_label}: {neutralize_markup(user_text)}"},
            ],
        },
    ]


def build_payload(model_id: str, messages: list[dict], max_tokens: int) -> dict[str, Any]:
    # Deliberately no "tools", "tool_choice", "response_format" or "grammar".
    return {
        "model": model_id,
        "messages": messages,
        "max_tokens": max_tokens,
        **DEFAULT_SAMPLING,
        "cache_prompt": True,
        "stream": False,
    }


# -- output guard ---------------------------------------------------------------------

_THOUGHT_BLOCK_RE = re.compile(
    r"<\|channel>.*?<channel\|>|<think>.*?</think>|<thinking>.*?</thinking>|<thought>.*?</thought>",
    re.DOTALL | re.IGNORECASE,
)
_UNTERMINATED_THOUGHT_RE = re.compile(r"<\|channel>|<think>|<thinking>|<thought>", re.IGNORECASE)
_FENCE_RE = re.compile(r"^```[\w-]*\s*\n?(.*?)\n?```$", re.DOTALL)
_LABEL_RE = re.compile(
    r"^(?:#+\s*)?(?:\*\*|__)?(?:here(?:'s| is)\b[^:\n]{0,80}|sure\b[^:\n]{0,60}|okay\b[^:\n]{0,60}"
    r"|(?:(?:final|generation|cinematic|video|action|opening(?:[- ]scene)?|ltx|appearance)\s+)*"
    r"(?:prompt|caption|output|answer|description|action|appearance))(?:\*\*|__)?\s*:\s*(?:\*\*|__)?",
    re.IGNORECASE,
)
_COMMENTARY_RE = re.compile(
    r"^(?:\(?\s*)(?:\*\*)?(?:note|notes|explanation|reasoning|rationale|this prompt|this caption|i (?:have|chose|kept|"
    r"focused|added|made)|let me|feel free|hope this|alternatively)\b",
    re.IGNORECASE,
)
_REFUSAL_RE = re.compile(r"^(?:i'?m sorry|sorry,|i cannot|i can'?t|as an ai|i am unable|i'?m unable)\b", re.IGNORECASE)
_JSON_KEYS = ("prompt", "caption", "generation_prompt", "text", "output")
# A leading "The image shows ..." / "In this frame, ..." framing: the policy asks for a direct start,
# and the small director (an override especially) keeps opening with it.
_FRAMING_RE = re.compile(
    r"^(?:(?:the|this)\s+(?:image|photo|photograph|picture|frame|scene|shot)\s+"
    r"(?:shows|displays|depicts|features|captures|presents|contains)\s+(?:us\s+)?"
    r"|in\s+(?:the|this)\s+(?:image|photo|photograph|picture|frame)\s*,\s*)",
    re.IGNORECASE,
)
_SENTENCE_END_RE = re.compile(r"[.!?](?=\s|$)")
# Count/label preambles the small director sometimes writes before the paragraph, such as
# "[Person 1: ...]", "[Count: 1 person]", "[1] The person ..." or a "Count: 1" line.
_BRACKET_LEAD_RE = re.compile(r"\[([^\[\]{}\"]{1,600})\]\s*")
_LABEL_LINE_RE = re.compile(
    r"(?:count|people(?:\s+count)?|number of people|visible people|person\s*\d+)\s*:[^\n]{0,300}\n\s*", re.IGNORECASE
)
# XML/HTML-like tags such as "<video> <frame> <action>...</action>": a letter must follow "<", so
# "<3" or "a < b" in prose is not a tag. Special tokens are matched by SPECIAL_TOKEN_RE first.
_MARKUP_TAG_RE = re.compile(r"</?[A-Za-z][\w.:-]{0,40}(?:\s[^<>]{0,200})?/?>")
_MARKUP_ELEMENT_RE = re.compile(r"<([A-Za-z][\w.:-]{0,40})(?:\s[^<>]{0,200})?>([^<>]*)</\1\s*>")
_MIN_PROSE_ELEMENT_WORDS = 3


def _strip_preamble(text: str) -> str:
    """Drop leading count/label preambles; a whole reply in brackets is unwrapped only if it is prose.

    A bracketed list or JSON array (``[1, 2, 3]``, ``[{...}]``) is left as is for the JSON checks.
    """
    for _ in range(3):
        match = _BRACKET_LEAD_RE.match(text)
        if match and match.end() == len(text):
            inner = match.group(1).strip()
            prose = len(inner.split()) >= _MIN_WORDS and _SENTENCE_END_RE.search(inner) is not None
            return inner if prose else text
        match = match or _LABEL_LINE_RE.match(text)
        if match is None:
            return text
        text = text[match.end() :]
    return text


def _from_json(text: str) -> str:
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        raise GuardRejected("json_like") from None
    if isinstance(data, dict):
        for key in _JSON_KEYS:
            if isinstance(data.get(key), str):
                return data[key]
    raise GuardRejected("json")


def _cut_to_sentence(text: str, limit: int) -> str:
    window = text[:limit]
    ends = [m.end() for m in _SENTENCE_END_RE.finditer(window)]
    return window[: ends[-1]].strip() if ends else ""


def _strip_markup(text: str) -> str:
    """Remove XML/HTML-like tags, keeping their prose; elements holding no prose are dropped whole."""

    def drop_thin(match: re.Match[str]) -> str:
        return match.group(0) if len(match.group(2).split()) >= _MIN_PROSE_ELEMENT_WORDS else " "

    previous = None
    while previous != text:  # innermost first: <url>image_0.jpg</url>, <duration>10s</duration>, then empty parents
        previous, text = text, _MARKUP_ELEMENT_RE.sub(drop_thin, text)
    return _MARKUP_TAG_RE.sub(" ", text)


def guard_output(content: str, finish_reason: str | None = None, max_chars: int = MAX_OUTPUT_CHARS) -> str:
    """Return the cleaned single prompt, or raise :class:`GuardRejected` with a reason.

    A reply in XML/HTML-like markup is accepted only as the prose left after removing its tags,
    and only if that prose passes every check; otherwise it is rejected as ``markup``.
    """
    if not isinstance(content, str):
        raise GuardRejected("no_text")
    text = _THOUGHT_BLOCK_RE.sub("", content).strip()
    if _UNTERMINATED_THOUGHT_RE.search(text):
        raise GuardRejected("reasoning")
    if _MARKUP_TAG_RE.search(text) and not SPECIAL_TOKEN_RE.search(text):
        try:
            return _guard_text(_strip_markup(text), finish_reason, max_chars)
        except GuardRejected:
            raise GuardRejected("markup") from None
    return _guard_text(text, finish_reason, max_chars)


def _guard_text(text: str, finish_reason: str | None, max_chars: int) -> str:
    fenced = _FENCE_RE.match(text)
    if fenced:
        text = fenced.group(1).strip()
    text = _strip_preamble(text)
    if text.startswith(("{", "[")):
        text = _from_json(text).strip()

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if len(paragraphs) > 1 and paragraphs[0].rstrip("*_ ").endswith(":") and len(paragraphs[0]) <= 100:
        paragraphs = paragraphs[1:]  # a lead-in line such as "Here is the prompt:"
    paragraphs = [p for p in paragraphs if not _COMMENTARY_RE.match(p)]
    text = " ".join(" ".join(line.strip().lstrip("#>-* ").strip() for line in p.splitlines()) for p in paragraphs)
    while True:
        stripped = _LABEL_RE.sub("", text, count=1).strip()
        if stripped == text:
            break
        text = stripped
    text = text.replace("**", "").replace("__", "")
    text = " ".join(text.split())
    if len(text) >= 2 and text[0] in "\"'“" and text[-1] in "\"'”":
        text = text[1:-1].strip()
    framing = _FRAMING_RE.match(text)
    if framing:
        text = text[framing.end() :]
        text = text[:1].upper() + text[1:]

    if not text:
        raise GuardRejected("empty")
    if SPECIAL_TOKEN_RE.search(text) or "<|" in text or "|>" in text:
        raise GuardRejected("special_tokens")
    if "{" in text or "}" in text:
        raise GuardRejected("json_like")
    if _REFUSAL_RE.match(text):
        raise GuardRejected("refusal")
    letters = sum(ch.isalpha() for ch in text)
    if letters < 0.6 * len(text.replace(" ", "")):
        raise GuardRejected("garbage")
    words = text.split()
    if any(len(set(words[i : i + 6])) == 1 for i in range(max(0, len(words) - 5))):
        raise GuardRejected("repetition")
    if finish_reason == "length" or len(text) > max_chars:
        text = _cut_to_sentence(text, max_chars)
        if len(text.split()) < _MIN_WORDS:
            raise GuardRejected("truncated")
    if len(text.split()) < _MIN_WORDS:
        raise GuardRejected("too_short")
    return text


_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def guard_description(content: str, finish_reason: str | None = None) -> tuple[str, int | None, str]:
    """A description reply as ``(LTX text, typed count, what the cache keeps)``.

    The reply's three parts are parsed BEFORE the generic guard (which would drop a leading "People:" line), and the
    guard then checks the text (the people's sentences and the place, without labels). A reply without the
    "People:" line is free prose, handled as before (count unknown). A description in the direction reply's form (a
    ``Changes:`` line, a ``Prompt:`` part: the system prompt defines that form, W22) is taken by its description part.
    Raises :class:`GuardRejected`.
    """
    content = _description_part(content)
    parsed = parse_scene_description(content)
    if parsed is None:
        text = guard_output(content, finish_reason, max_chars=MAX_APPEARANCE_CHARS)
        return text, None, text
    text = guard_output(parsed.text, finish_reason, max_chars=MAX_APPEARANCE_CHARS)
    # The guard may have cut a long reply: the cache then keeps the cut text (its count is unknown when re-read).
    return text, parsed.people, parsed.canonical() if text == parsed.text else text


# -- the direction's two replies ---------------------------------------------------------
#
# The forms the system prompt defines. W24: a direction is two requests (the Owner's decision). The prompt request's
# reply ("## Reply form"):
#
#     Changes: none | people, look, place, light
#     Prompt: <the LTX prompt, one paragraph>
#
# and, when its Changes line names anything or the scene has no description yet, the scene description request's
# reply ("## Scene description task"), the scene as it stands at the end of that prompt:
#
#     People: N
#     <one sentence per person>
#     Place: <the place and the light>
#
# A prompt reply that still carries a description (the one-request forms of W22 and W23b, before or after the prompt)
# is read by its Changes line and its prompt alone; a description reply in the prompt reply's form by its description
# part. A saved edit of the system prompt written for one request (without the scene description task) is outdated.
#
# Only the form is checked here (its labels, a count, a place, a usable prompt within its bound); what the description
# and the prompt say is the director's.

CHANGE_KINDS = ("people", "look", "place", "light")
# The labels the reply forms name and the task section the scene description request switches to by name (an edited
# system prompt must keep them: prompts.SPECS, PromptLoader.required).
REPLY_FORM_LABELS = ("Changes:", "People:", "Place:", "Prompt:", SCENE_TASK_HEADING)
# How the reply may spell each kind (its words, not the user's): the parse of the director's own Changes line.
_CHANGE_SPELLINGS = (
    ("people", re.compile(r"^(?:people|person|persons|cast)$")),
    ("look", re.compile(r"^(?:looks?|clothing|clothes|outfits?|appearance)$")),
    ("place", re.compile(r"^(?:places?|setting|location)$")),
    ("light", re.compile(r"^(?:light|lights|lighting)$")),
)
_NO_CHANGE_RE = re.compile(r"^(?:none|nothing|no|n/a|-)$")
# What a shot may change that is no part of the scene description (the real director wrote "Changes: camera" for a
# camera move in the W22 smoke): read as no change of the description, never as a malformed line.
_NOT_DESCRIBED_RE = re.compile(r"^(?:camera|cameras|framing|frame|shot|zoom|action|actions|motion|movement|sound|"
                               r"moves?|only|just|the)$")  # fmt: skip
MAX_DIRECTION_PROMPT_CHARS = 2400  # within the LTX bound (recipe.MAX_LTX_PROMPT_CHARS) with room for LoRA triggers
DIRECTION_MAX_TOKENS = 900  # the prompt reply (typically 100 to 250 tokens; room for one written in the old form)
SCENE_MAX_TOKENS = 600  # the scene description reply (MAX_DESCRIPTION_CHARS, typically 60 to 200 tokens)
DIRECTION_ATTEMPTS = 2  # a malformed reply is asked for once more, then the direction fails plainly
_CHANGES_LINE_RE = re.compile(r"^[ \t*_#>-]{0,6}changes?[ \t*_]{0,4}:[ \t*_]*(?P<what>[^\n]*)$",
                              re.IGNORECASE | re.MULTILINE)  # fmt: skip
_PROMPT_LINE_RE = re.compile(r"^[ \t*_#>-]{0,6}(?:video\s+|ltx\s+)?prompt[ \t*_]{0,4}:[ \t*_]*", re.I | re.M)
# W23b: the description's "People: N" line after the Prompt line (the reply form's order since W23b).
# W41b: the system prompt's next section title, sometimes written after the prompt (seen in 2 of 8 W41b samples of a
# direction sent with a keyframe, none without): it ends the prompt like a description's People line does.
_SECTION_AFTER_PROMPT_RE = re.compile(r"^[ \t*_#>-]{0,6}scene description task\b", re.IGNORECASE | re.MULTILINE)
_PEOPLE_AFTER_PROMPT_RE = re.compile(r"^[ \t*_#>-]{0,6}(?:updated\s+)?"
                                     r"(?:scene(?:\s+description)?[ \t*_]{0,4}:?[ \t*_]*\n"
                                     r"[ \t*_#>-]{0,6})?people[ \t*_]{0,4}:[ \t*_]{0,4}(?:\d{1,2}|"
                                     + "|".join(_COUNT_WORDS) + r")\b", re.IGNORECASE | re.MULTILINE)  # fmt: skip
_SCENE_HEADING_RE = re.compile(r"^[ \t*_#>-]{0,6}(?:updated\s+)?scene(?:\s+description)?[ \t*_]{0,4}:?[ \t*_]*\n",
                               re.IGNORECASE)  # fmt: skip


@dataclass(frozen=True)
class DirectionReply:
    """What a direction's replies give: the changes and the prompt (the prompt request), the updated scene description
    (the scene description request; ``None``: not asked, the scene keeps its description)."""

    changes: tuple[str, ...]  # CHANGE_KINDS in that order (empty: nothing changes)
    scene: SceneDescription | None  # the updated scene description (None: the scene description request did not run)
    prompt: str  # the LTX prompt (guarded: one paragraph, within MAX_DIRECTION_PROMPT_CHARS)

    @property
    def description(self) -> str | None:
        return self.scene.canonical() if self.scene is not None else None


def parse_changes(text: str) -> tuple[str, ...]:
    """The kinds a Changes line names, in :data:`CHANGE_KINDS` order; :class:`GuardRejected` when it names none of
    them and does not say "none" (or only names what the description does not hold: the camera, the action)."""
    words = [w for w in re.split(r"[\s,;/&.]+|\band\b", text.casefold().replace("*", "")) if w]
    found = {kind for word in words for kind, spelled in _CHANGE_SPELLINGS if spelled.match(word)}
    if not found and not (words and all(_NO_CHANGE_RE.match(w) or _NOT_DESCRIBED_RE.match(w) for w in words)):
        raise GuardRejected("reply_form: the Changes line names no change and not none")
    return tuple(kind for kind in CHANGE_KINDS if kind in found)


def _description_part(content: str) -> str:
    """``content`` without a ``Changes:`` line and without anything from a ``Prompt:`` line on (a description request
    answered in the direction reply's form); other content unchanged."""
    if not isinstance(content, str):
        return content
    label = _PROMPT_LINE_RE.search(content)
    after = _PEOPLE_AFTER_PROMPT_RE.search(content, label.end()) if label is not None else None
    if after is not None:  # W23b's order: the description after the prompt
        text = f"{content[: label.start()]}\n{content[after.start() :]}"
    else:
        text = content[: label.start()] if label is not None else content
    line = _CHANGES_LINE_RE.search(text)
    text = f"{text[: line.start()]}\n{text[line.end() :]}" if line is not None else text
    return text.strip() if (label is not None or line is not None) else content


def _unusable(text: str) -> bool:
    return bool(SPECIAL_TOKEN_RE.search(text) or _MARKUP_TAG_RE.search(text) or any(c in text for c in "{}")
                or "<|" in text or "|>" in text)


def _reply_text(content: str) -> str:
    """``content`` without thought blocks and a code fence, or :class:`GuardRejected`."""
    if not isinstance(content, str):
        raise GuardRejected("no_text")
    text = _THOUGHT_BLOCK_RE.sub("", content).strip()
    if _UNTERMINATED_THOUGHT_RE.search(text):
        raise GuardRejected("reasoning")
    fenced = _FENCE_RE.match(text)
    return fenced.group(1).strip() if fenced else text


def parse_prompt_reply(content: str, finish_reason: str | None = None) -> DirectionReply:
    """The prompt request's reply: its Changes line and its prompt (``scene`` is ``None``), or :class:`GuardRejected`
    (``reply_form: ...`` or the prompt guard's reason) when the reply does not have the form. A scene description the
    reply still carries (before the Prompt line, or from a ``People:`` line after it) is no part of the prompt."""
    text = _reply_text(content)
    label = _PROMPT_LINE_RE.search(text)
    if label is None:
        raise GuardRejected("reply_form: no Prompt line")
    changes_line = _CHANGES_LINE_RE.search(text)
    if changes_line is None:
        raise GuardRejected("reply_form: no Changes line")
    changes = parse_changes(changes_line.group("what"))
    after = _PEOPLE_AFTER_PROMPT_RE.search(text, label.end())
    end = after.start() if after is not None else len(text)
    section = _SECTION_AFTER_PROMPT_RE.search(text, label.end())
    if section is not None:
        end = min(end, section.start())
    if label.end() <= changes_line.start() < end:  # the Changes line after the prompt
        end = changes_line.start()
    prompt = guard_output(text[label.end() : end], finish_reason, max_chars=MAX_DIRECTION_PROMPT_CHARS)
    return DirectionReply(changes, None, prompt)


def parse_scene_reply(content: str, finish_reason: str | None = None) -> SceneDescription:
    """The scene description request's reply (``People: N``, one sentence per person, ``Place:``), or
    :class:`GuardRejected` (``reply_form: ...``) when it does not have the form. A reply in the prompt reply's form
    is read by its description part."""
    del finish_reason  # only the form is read (as the one-request reply's description was): its labels and its cap
    text =_SCENE_HEADING_RE.sub("", _description_part(_reply_text(content)), count=1).strip()
    scene = parse_scene_description(text)
    if scene is None:
        raise GuardRejected("reply_form: no People line")
    if not scene.place:
        raise GuardRejected("reply_form: no Place line")
    if scene.people and not scene.persons:
        raise GuardRejected("reply_form: no sentence for the people counted")
    if _unusable(scene.text):
        raise GuardRejected("reply_form: the scene description holds markup, braces or special tokens")
    if len(scene.canonical()) > MAX_DESCRIPTION_CHARS:
        raise GuardRejected("reply_form: the scene description is too long")
    return scene


# -- Face only: the clothing backstop and the glasses rule -----------------------------------------
#
# The Owner's two code rules for a Face only person (W13, W17) on the director-led reply: a garment that only that
# person's Cast picture shows (its raw description names it; the scene's description before this direction and the
# user's words do not) is taken out of the reply's description and prompt, and so is any mention of glasses being
# absent (a video model reads the word, not the "no").


def picture_garments(picture_descriptions: Sequence[str], allowed: str) -> frozenset[str]:
    """The clothing words the Face only pictures' raw descriptions name and ``allowed`` (the scene's description
    before this direction and the user's words) does not."""
    seen = {w.casefold() for text in picture_descriptions for w in clothing_words(text)}
    return frozenset(seen - {w.casefold() for w in clothing_words(allowed)})


def face_only_backstop(reply: DirectionReply, garments: frozenset[str]) -> DirectionReply:
    """``reply`` with the Face only rules applied to its description and its prompt (:func:`picture_garments`)."""

    def clean(text: str) -> str:
        text = without_negated_glasses(text)
        return without_garments(text, garments) if garments else text

    scene = reply.scene
    if scene is not None:
        persons = tuple(s for s in (clean(p) for p in scene.persons) if s)
        scene = replace(scene, persons=persons, place=clean(scene.place) or scene.place)
    prompt = clean(reply.prompt)
    if len(prompt.split()) < _MIN_WORDS:
        raise GuardRejected("face_only: nothing of the prompt is left")
    return replace(reply, scene=scene, prompt=prompt)


# -- director -------------------------------------------------------------------------


@dataclass(frozen=True)
class _Described:
    text: str | None  # the description (None: none could be written)
    origin: str | None  # APPEARANCE_OBSERVED (written now) | APPEARANCE_KEPT (the scene's) | None
    failure: str | None
    ms: float | None
    prompt_sha256: str | None = None  # the appearance request revision sent (None: none sent)
    descriptions: dict[str, str] | None = None  # image SHA-256 -> description SHA-256
    people: int | None = None  # the description's typed count of people (None: unknown)
    stored: str | None = None  # the reply form (what the description cache keeps, so the count survives)


@dataclass(frozen=True)
class _Cast:
    context: CastContext | None  # what the direction request gets (None: no references)
    fingerprint: str | None  # references_sha256 of the set ("partial:..." when one was not described; None: none)
    descriptions: dict[str, str] | None  # image SHA-256 -> description SHA-256
    pictures: tuple[str, ...]  # the Face only pictures' raw descriptions (picture_garments)
    failure: str | None
    ms: float
    prompt_sha256: str | None  # the appearance request revision the descriptions come from


def _text_sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _ms(value: Any) -> float | None:
    return round(float(value), 1) if isinstance(value, int | float) else None


def _count(value: Any) -> int | None:
    return int(value) if isinstance(value, int | float) else None


class Director:
    def __init__(
        self,
        transport: ChatTransport,
        prompts: PromptLoader,
        bundle_id: str,
        *,
        request_timeout_s: float = DEFAULT_REQUEST_TIMEOUT_S,
        max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
        clock: Any = time.perf_counter,
        appearance: PromptLoader | None = None,
        descriptions: DescriptionCache | None = None,
        end_state: PromptLoader | None = None,
        guidance: GuideLibrary | None = None,
        split: Any = None,
        movement: Any = None,
        endframe: Any = None,
    ) -> None:
        self._transport = transport
        # W44: the storyboard's end-frame request (steering/endframe.py EndFrameRequest; None: the words are used).
        self._endframe = endframe
        # W42: the movement suggestion request (steering/movement.py MovementRequest; None: no suggestions).
        self._movement = movement
        # The direction split request (steering/split.py SplitRequest; None: directions are never split).
        self._split = split
        # The end-state request (None: this director writes no end states).
        self._end_state = end_state
        # Prompting guidance by task and model (None: requests without guides).
        self._guidance = guidance
        # Reference descriptions; a call may pass the runtime's persistent cache instead.
        self._descriptions = descriptions if descriptions is not None else MemoryDescriptionCache()
        self._prompts = prompts
        # The editable appearance-description request (None: the shipped APPEARANCE_TASK).
        self._appearance = appearance
        self.bundle_id = bundle_id
        self.request_timeout_s = request_timeout_s
        self.max_output_tokens = max_output_tokens
        self._clock = clock
        # W38: the shot's length as context in each direction and split request (None: requests exactly as before).
        self.shot_length: ShotLength | None = None

    def set_shot_length(self, length: ShotLength | None) -> None:
        """The longest segment and whether lengths are predicted, from the next request on."""
        self.shot_length = length

    def resolve_opening(
        self,
        image: Path,
        seed_prompt: str,
        system_prompt_sha: str,
        *,
        timeout_s: float | None = None,
        references: Sequence[DirectorReference] | None = None,
        descriptions: DescriptionCache | None = None,
        keyframe: Path | None = None,
    ) -> DirectorResult:
        """A new scene: the upload's observed description, then the opening's direction request (its updated
        description and its prompt). ``keyframe`` (W41): the shot's chosen last frame, seen after the first."""
        seed = _user_text(seed_prompt, "seed prompt")
        data, mime = read_image(image)
        keyframe_url = None if keyframe is None else image_data_url(*read_image(keyframe))
        revision = self._prompts.revision(system_prompt_sha)
        source = DirectorSource(
            "upload", str(image), hashlib.sha256(data).hexdigest(), None, None, 0, None, revision.sha256, self.bundle_id
        )  # fmt: skip
        url = image_data_url(data, mime)
        started = self._clock()
        described = self._observed(self._describe(revision.text, url, timeout_s), source.image_sha256)
        cast = self._cast(revision.text, references or (), descriptions, timeout_s, image_area(data))
        task = opening_task_text(described.stored or described.text, cast.context, self.shot_length,
                                 keyframe_url is not None)  # fmt: skip
        messages = build_messages(revision.text, task, url, "Seed prompt (the user's exact words)", seed,
                                  image_first=True, keyframe_url=keyframe_url)  # fmt: skip
        return self._resolve(MODE_OPENING, seed, messages, source, timeout_s, started, described, cast,
                             previous=described.stored or described.text, system_prompt=revision.text,
                             image_url=url, keyframe_url=keyframe_url)  # fmt: skip

    def resolve_direction(
        self,
        anchor: AnchorRef,
        original_instruction: str,
        context: SceneContext,
        system_prompt_sha: str,
        *,
        timeout_s: float | None = None,
        references: Sequence[DirectorReference] | None = None,
        descriptions: DescriptionCache | None = None,
        keyframe: Path | None = None,
    ) -> DirectorResult:
        """The next shot: the scene's description and context, the Cast (``references``: the revision's reference
        set) and the user's words become the updated description and the prompt. ``keyframe`` (W41): the shot's
        chosen last frame, seen after the first."""
        instruction = _user_text(original_instruction, "instruction")
        data, mime = read_image(anchor.path)
        keyframe_url = None if keyframe is None else image_data_url(*read_image(keyframe))
        revision = self._prompts.revision(system_prompt_sha)
        source = DirectorSource(
            "anchor", str(anchor.path), hashlib.sha256(data).hexdigest(), anchor.anchor_id, anchor.revision,
            context.epoch, context.context_revision, revision.sha256, self.bundle_id,
        )  # fmt: skip
        url = image_data_url(data, mime)
        started = self._clock()
        kept = _Described(context.appearance or None, APPEARANCE_KEPT, None, None, people=context.appearance_people)
        cast = self._cast(revision.text, references or (), descriptions, timeout_s, image_area(data))
        task = continuation_task_text(context, cast.context, self.shot_length, keyframe_url is not None)
        messages = build_messages(revision.text, task, url, "Direction (the user's exact words)", instruction,
                                  keyframe_url=keyframe_url)  # fmt: skip
        return self._resolve(MODE_CONTINUATION, instruction, messages, source, timeout_s, started, kept, cast,
                             previous=context.appearance, system_prompt=revision.text, image_url=url,
                             keyframe_url=keyframe_url)  # fmt: skip

    def prewarm(self, timeout_s: float = PREWARM_TIMEOUT_S) -> float | None:
        """One tiny request after the startup probe: the stable system prompt, a one-word user turn and
        one output token, so the first real request finds the system prompt in the server's prompt cache instead of
        processing it. Best effort: the milliseconds it took, or ``None`` when it failed (the start never fails)."""
        prompt = self._prompts.current().text
        messages = [{"role": "system", "content": prompt}, {"role": "user", "content": PREWARM_TEXT}]
        started = self._clock()
        try:
            self._transport.chat(build_payload(self.bundle_id, messages, 1), timeout_s)
        except Exception:  # noqa: BLE001 - best effort: a failed pre-warm never fails the start
            return None
        return round((self._clock() - started) * 1000.0, 1)

    def caption_image(self, image: Path, previous: str | None = None, *, note: str | None = None,
                      timeout_s: float | None = None) -> CaptionResult:  # fmt: skip
        """A training caption of a cast crop: what is visible only; ``previous`` keeps the wording of
        the same actor's lasting features consistent; ``note``: what the image is when a training job
        describes what it trains. One request; nothing is cached here."""
        # W4: a caption draft (Cast, training) waits behind every waiting scene request for the director's one slot.
        return caption_with(BackgroundTransport(self._transport), self.bundle_id, image, previous, note=note,
                            timeout_s=CAPTION_TIMEOUT_S if timeout_s is None else timeout_s, clock=self._clock)

    def split_direction(self, text: str, *, timeout_s: float | None = None) -> Any:
        """The direction's ordered beats (``steering/split.py`` SplitResult); without a split request,
        or on any failure, one beat: the direction as typed."""
        from i_am_the_director_now.steering import split as splitting

        direction = _user_text(text, "direction")
        if self._split is None:
            return splitting.SplitResult((direction,), "this director has no split request", 0.0, self.bundle_id, None)
        return splitting.split_with(
            self._transport, self.bundle_id, self._split, neutralize_markup(direction), build_payload=build_payload,
            timeout_s=splitting.SPLIT_TIMEOUT_S if timeout_s is None else timeout_s, clock=self._clock,
            errors=(LlamaRequestTimeout, LlamaServerError, DirectorInputError),
            length=None if self.shot_length is None else self.shot_length.text("Each shot"),
        )  # fmt: skip

    def suggest_movement(self, start: Path, end: Path, *, timeout_s: float | None = None) -> Any:
        """W42: the movement words from ``start`` to the chosen last frame ``end`` (``steering/movement.py``
        MovementResult): a suggestion the Owner edits or accepts; on any failure, none and why."""
        from i_am_the_director_now.steering import movement

        def guard(content: str, finish_reason: str | None, max_chars: int) -> str:
            return guard_output(content, finish_reason, max_chars=max_chars)

        # It waits behind every waiting scene request for the director's one slot (as a caption does).
        return movement.suggest_with(
            BackgroundTransport(self._transport), self.bundle_id, self._movement, start, end,
            build_payload=build_payload, image_url=lambda path: image_data_url(*read_image(path)), guard=guard,
            timeout_s=movement.MOVEMENT_TIMEOUT_S if timeout_s is None else timeout_s, clock=self._clock,
            errors=(LlamaRequestTimeout, LlamaServerError, DirectorInputError, GuardRejected),
        )  # fmt: skip

    def describe_end_frame(self, start: Path, words: str, *, scene: str | None = None,
                           timeout_s: float | None = None) -> Any:  # fmt: skip
        """W44: the moment a storyboard beat ends on, read from its starting picture ``start`` and its words
        (``steering/endframe.py`` EndFrameResult): the end picture's description; on any failure, none and why."""
        from i_am_the_director_now.steering import endframe

        def guard(content: str, finish_reason: str | None, max_chars: int) -> str:
            return guard_output(content, finish_reason, max_chars=max_chars)

        try:
            text = neutralize_markup(_user_text(words, "the beat's words"))
        except DirectorInputError as exc:
            return endframe.EndFrameResult(None, f"input: {exc}"[:300], 0.0, self.bundle_id,
                                           None if self._endframe is None else self._endframe.sha256)  # fmt: skip
        # It waits behind every waiting scene request for the director's one slot (as a caption does).
        return endframe.describe_with(
            BackgroundTransport(self._transport), self.bundle_id, self._endframe, start, text,
            build_payload=build_payload, image_url=lambda path: image_data_url(*read_image(path)), guard=guard,
            scene=neutralize_markup(scene) if scene else None,
            timeout_s=endframe.ENDFRAME_TIMEOUT_S if timeout_s is None else timeout_s, clock=self._clock,
            errors=(LlamaRequestTimeout, LlamaServerError, DirectorInputError, GuardRejected),
        )  # fmt: skip

    def end_state(self, image: Path, action: str, *, family: str | None = None,
                  timeout_s: float | None = None) -> EndStateResult:  # fmt: skip
        """The visible end state of ``action`` performed from ``image``: one sentence, or why none.

        ``family``: the image-edit model family that will edit the still (its guide is composed)."""
        if self._end_state is None:
            return EndStateResult(None, "this director has no end-state request", 0.0, self.bundle_id, None)
        return end_state_with(self._transport, self.bundle_id, self.end_state_request(family), image, action,
                              timeout_s=END_STATE_TIMEOUT_S if timeout_s is None else timeout_s, clock=self._clock)

    def end_state_request(self, family: str | None = None) -> Any:
        """The end-state request's system text as it is now: the shipped request, then its guides."""
        assert self._end_state is not None
        request = self._end_state.current()
        if self._guidance is None:
            return request
        return self._guidance.compose(request.text, HOLD_END_STILL, family)

    def _request(self) -> tuple[str, str]:
        """The appearance-description request (task text, SHA-256) as it is now."""
        if self._appearance is not None:
            request = self._appearance.current()
            return request.text, request.sha256
        return APPEARANCE_TASK, hashlib.sha256(APPEARANCE_TASK.encode("utf-8")).hexdigest()

    @staticmethod
    def _observed(described: _Described, image_sha256: str) -> _Described:
        """A description written now from the image ``image_sha256``, with its fingerprint."""
        if described.text is None:
            return described
        return replace(described, descriptions={image_sha256: _text_sha(described.text)})

    def _describe_one(self, system_prompt: str, path: Path, sha256: str, role: str, cache: DescriptionCache,
                      timeout_s: float | None, area: int | None = None) -> tuple[str | None, str | None, float]:  # fmt: skip
        """``(description, failure, ms)`` of one reference image: from the cache, else one request (then cached)."""
        task, task_sha = self._request()
        key = DescriptionKey(sha256, role, task_sha, self.bundle_id)
        cached = cache.get(key)
        if cached is not None:
            return cached, None, 0.0
        try:
            data, mime = read_image(path)
        except DirectorInputError:
            return None, "its image cannot be read", 0.0
        if hashlib.sha256(data).hexdigest() != sha256:
            return None, "its image does not match its SHA-256", 0.0
        data, mime = scaled_for_director(data, mime, area or DEFAULT_IMAGE_AREA)  # up to 2048 px: about the scene's
        described = self._describe(system_prompt, image_data_url(data, mime), timeout_s, DESCRIBE_TEXT[role])
        if described.stored is not None:
            cache.put(key, described.stored)
        return described.stored, described.failure, described.ms or 0.0

    def _cast(self, system_prompt: str, references: Sequence[DirectorReference], cache: DescriptionCache | None,
              timeout_s: float | None, area: int | None = None) -> _Cast:  # fmt: skip
        """The Cast a direction request gets: one description per reference (cached), composed with the names."""
        if not references:
            return _Cast(None, None, None, (), None, 0.0, None)
        cache = cache if cache is not None else self._descriptions
        _, task_sha = self._request()
        parts: list[tuple[str, str, str]] = []
        descriptions: dict[str, str] = {}
        failures: list[str] = []
        pictures: list[str] = []
        face_only: dict[str, str] = {}
        ms = 0.0
        for ref in references:
            role = _description_role(ref)
            if role == FACE_ONLY_ROLE:
                face_only.setdefault(" ".join(ref.label.split()).casefold(), ref.label)
            text, failure, spent = self._describe_one(system_prompt, Path(ref.path), ref.sha256, role, cache,
                                                      timeout_s, area)  # fmt: skip
            ms += spent
            if text is None:
                failures.append(f"reference {ref.slot}: {failure}")
                continue
            descriptions[ref.sha256] = _text_sha(text)
            if role == FACE_ONLY_ROLE:  # the code rule: no clothing from this picture, whatever the reply says
                pictures.append(text)
                text = without_clothing(_person_only(text))
            parts.append((ref.role, ref.label, text))
        # A set with an undescribed reference is described again at the next direction (cached ones cost nothing).
        fingerprint = references_sha256(references) if not failures else f"partial:{references_sha256(references)}"
        return _Cast(CastContext(compose_reference_appearance(parts), tuple(face_only.values())), fingerprint,
                     descriptions or None, tuple(pictures), "; ".join(failures)[:300] or None, round(ms, 1),
                     task_sha)  # fmt: skip

    def _describe(self, system_prompt: str, image_url: str, timeout_s: float | None,
                  user_text: str = DESCRIBE_SCENE_TEXT) -> _Described:  # fmt: skip
        """A description of one image (the opening's upload, or a reference) in one short request, or why not."""
        task, task_sha = self._request()
        messages = build_messages(system_prompt, task, image_url, "Task", user_text, image_first=True)
        payload = build_payload(self.bundle_id, messages, self.max_output_tokens)
        started = self._clock()
        try:
            reply = self._transport.chat(payload, self.request_timeout_s if timeout_s is None else timeout_s)
            text, people, stored = guard_description(reply.content, reply.finish_reason)
            return _Described(text, APPEARANCE_OBSERVED, None, round((self._clock() - started) * 1000.0, 1), task_sha,
                              people=people, stored=stored)  # fmt: skip
        except LlamaRequestTimeout:
            failure = "timeout"
        except LlamaServerError as exc:
            failure = f"server_error: {exc}"[:300]
        except GuardRejected as exc:
            failure = f"guard: {exc.reason}"
        return _Described(None, None, failure, round((self._clock() - started) * 1000.0, 1), task_sha)

    def _ask(self, payload: dict[str, Any], timeout_s: float | None, parse: Any = parse_prompt_reply,
             ) -> tuple[Any, ChatReply | None, str | None, int]:  # fmt: skip
        """``(parsed reply, its chat reply, failure, replies asked for)``: a malformed reply is asked for once more
        (:data:`DIRECTION_ATTEMPTS`); a timeout or a server error is not. ``parse``: the reply's form."""
        reply: ChatReply | None = None
        failure: str | None = None
        for attempt in range(1, DIRECTION_ATTEMPTS + 1):
            try:
                reply = self._transport.chat(payload, self.request_timeout_s if timeout_s is None else timeout_s)
                return parse(reply.content, reply.finish_reason), reply, None, attempt
            except LlamaRequestTimeout:
                return None, reply, "timeout", attempt
            except LlamaServerError as exc:
                return None, reply, f"server_error: {exc}"[:300], attempt
            except GuardRejected as exc:
                failure = f"guard: {exc.reason}"
        return None, reply, failure, DIRECTION_ATTEMPTS

    @staticmethod
    def _backstopped(parsed: DirectionReply | None, failure: str | None,
                     garments: frozenset[str] | None) -> tuple[DirectionReply | None, str | None]:  # fmt: skip
        """``parsed`` with the Face only rules applied (``garments`` None: no Face only person in the Cast)."""
        if parsed is None or garments is None:
            return parsed, failure
        try:
            return face_only_backstop(parsed, garments), failure
        except GuardRejected as exc:
            return None, f"guard: {exc.reason}"

    def _resolve(self, mode: str, original: str, messages: list[dict], source: DirectorSource,
                 timeout_s: float | None, started: float, described: _Described, cast: _Cast, *,
                 previous: str | None, system_prompt: str, image_url: str,
                 keyframe_url: str | None = None) -> DirectorResult:  # fmt: skip
        """The prompt request, then (when its Changes line names anything or there is no description yet) the scene
        description request, each retried once on a malformed reply, and their result. ``described``: the scene's
        description before it (the opening's observed one, or the context's, ``kept``), which a failure and a reply
        that changes nothing keep; ``previous``: that description's text (what the Face only rule allows besides the
        user's words, and the description the scene description request starts from)."""
        payload = build_payload(self.bundle_id, messages, DIRECTION_MAX_TOKENS)
        parsed, reply, failure, attempts = self._ask(payload, timeout_s)
        garments = None
        if cast.context is not None and cast.context.face_only:
            garments = picture_garments(cast.pictures, f"{previous or ''} {original}")
        parsed, failure = self._backstopped(parsed, failure, garments)
        scene_ms = scene_replies = None
        # An opening's scene has no stored description yet (the observed one is its context), as a scene without one.
        if parsed is not None and (parsed.changes or not previous or mode == MODE_OPENING):
            # W24: the scene as that prompt leaves it, in its own short request (the prompt as LTX gets it).
            scene_started = self._clock()
            scene_messages = build_messages(system_prompt,
                                            scene_task_text(mode, previous, cast.context, keyframe_url is not None),
                                            image_url, SCENE_USER_LABEL, parsed.prompt, image_first=True,
                                            keyframe_url=keyframe_url)  # fmt: skip
            scene, _, scene_failure, scene_replies = self._ask(
                build_payload(self.bundle_id, scene_messages, SCENE_MAX_TOKENS), timeout_s, parse_scene_reply)
            scene_ms = round((self._clock() - scene_started) * 1000.0, 1)
            if scene is None:  # the plain fallback, as for a failed prompt reply: never a prompt without its scene
                parsed, failure = None, scene_failure
            else:
                parsed, failure = self._backstopped(replace(parsed, scene=scene), failure, garments)
        if parsed is None:  # the literal fallback: the user's words go to LTX as with the director off
            prompt, changes = as_sent(original, director=False), ()
            appearance, origin, people = described.stored or described.text, described.origin, described.people
        elif parsed.scene is None:
            # The director says this shot changes nothing: the scene keeps its description exactly (no rewording
            # drifts into the state), and its origin and revision (the latest requested change) stay as they are.
            prompt, changes = parsed.prompt, ()
            appearance, origin, people = described.stored or described.text, described.origin, described.people
        else:
            prompt, changes = parsed.prompt, parsed.changes
            appearance, people = parsed.description, parsed.scene.people
            origin = APPEARANCE_REQUESTED if changes else APPEARANCE_OBSERVED
        total_ms = round((self._clock() - started) * 1000.0, 1)
        t = reply.timings if reply is not None else {}
        timings = DirectorTimings(
            total_ms,
            _ms(t.get("prompt_ms")),
            _ms(t.get("predicted_ms")),
            _count(t.get("prompt_n")),
            _count(t.get("cache_n")),
            _count(t.get("predicted_n")),
            round((described.ms or 0.0) + cast.ms, 1) if described.ms is not None or cast.context is not None else None,
            attempts,
            scene_ms,
            scene_replies,
        )
        found = {**(described.descriptions or {}), **(cast.descriptions or {})}
        failures = "; ".join(f for f in (described.failure, cast.failure) if f)[:300] or None
        return DirectorResult(
            mode=mode,
            original_text=original,
            prompt=prompt,
            enhanced=failure is None,
            diagnostic=ENHANCEMENT_FAILED if failure is not None else None,
            failure_reason=failure,
            source=source,
            timings=timings,
            server_pid=reply.pid if reply is not None else None,
            appearance=appearance or None,
            appearance_origin=origin if appearance else None,
            appearance_failure=failures,
            appearance_prompt_sha256=described.prompt_sha256 or cast.prompt_sha256,
            appearance_references=cast.fingerprint if appearance else None,
            reference_descriptions=found or None,
            lighting_requested=mode == MODE_CONTINUATION and "light" in changes,
            appearance_people=people if appearance else None,
            changes=changes,
        )


# -- cast captions -------------------------------------------------------

# A caption is training data for an identity LoRA (L1b prepends the actor's trigger), not a video prompt: its own
# short system text (the editable director prompt is about LTX prompts) and one image-first user turn per crop.
# (the Owner: "The director will say 'woman' even if the subject is young"): the subject is named by the
# apparent age and gender the photo shows; the only example used to be "A woman with ...", which every draft copied.
# (live on the fixture actor): the real director still wrote "A young person" (13 of 16 drafts, one "An
# older person" for a woman of about 30), and later drafts copy the first one's subject: the gender word is asked for
# plainly and "older" needs visible signs of age (sampled: 14 of 16 drafts named her "a (young) woman", none older).
# Not editable (no file under .local\config): the shipped text is always the one sent.
CAPTION_SYSTEM = (
    "You write literal, accurate captions of photos for training an image model. You describe only what is "
    "visible and never name or identify anyone."
)
CAPTION_TASK = (
    "Write the training caption of this photo crop. The subject is the main person in the crop.\n"
    "- One to three plain sentences, starting directly with the subject, named by the apparent age and gender the "
    "photo shows (for example \"A girl ...\", \"A teenage boy ...\", \"A young woman ...\", \"An older man ...\"). "
    "Say \"woman\", \"man\", \"girl\" or \"boy\" whenever the photo shows which; write \"person\" only when it does "
    "not. Judge the age from the face and hair: \"older\" only with visible signs of age such as grey hair or deep "
    "wrinkles. Never default to an adult word: a child or a teenager is never \"a woman\" or \"a man\".\n"
    "- First the subject's lasting features that are visible: apparent age range, hair colour and style, facial "
    "hair, glasses, build. Then clothing, expression, pose and framing (close-up, head and shoulders, half body or "
    "full body), then the lighting and the background.\n"
    "- Mention another person only if part of one is actually visible in the crop, and then only by where they are "
    "(for example \"part of another person at the right edge\"). Most crops show nobody else: then say nothing about "
    "other people.\n"
    "- No names, no guesses about who anyone is, nothing that is not visible, no preamble, no lists, no quotes."
)
CAPTION_CONTEXT = (
    "Another caption of the same person reads: \"{previous}\". Reuse its words only for the subject and the lasting "
    "features (age range, hair, facial hair, glasses), and only where this crop shows the same. Describe the clothing, pose, framing, lighting, "
    "background and any other person from this crop alone; do not copy them from that caption."
)
CAPTION_USER_TEXT = "Caption this crop."
MAX_CAPTION_CHARS = 600
CAPTION_MAX_TOKENS = 200
CAPTION_TIMEOUT_S = 120.0


@dataclass(frozen=True)
class CaptionResult:
    """One drafted caption (``text``) or why none (``failure``), with its cache key parts."""

    text: str | None
    failure: str | None
    ms: float
    director_id: str
    request_sha256: str


def _caption_task(note: str | None) -> str:
    return CAPTION_TASK if not note else f"{CAPTION_TASK}\n\n{note}"


def caption_request_sha256(note: str | None = None) -> str:
    """The caption request revision (its system text and task; with the note about what the image is,
    when there is one), part of a draft's cache key."""
    return hashlib.sha256(f"{CAPTION_SYSTEM}\n\n{_caption_task(note)}".encode("utf-8")).hexdigest()


def caption_messages(image_url: str, previous: str | None, note: str | None = None) -> list[dict]:
    """The caption request; ``note``: what the image is when it is not the crop as it is (a training
    job's prepared image or a masked crop's person, ``training/backgrounds.caption_note``)."""
    task = _caption_task(note)
    if previous:
        task = f"{task}\n\n{CAPTION_CONTEXT.format(previous=previous)}"
    return build_messages(CAPTION_SYSTEM, task, image_url, "Task", CAPTION_USER_TEXT)


def guard_caption(content: str, finish_reason: str | None = None) -> str:
    """The cleaned caption (one paragraph, bounded), or :class:`GuardRejected` (the director's output guard)."""
    return guard_output(content, finish_reason, max_chars=MAX_CAPTION_CHARS)


def caption_with(transport: ChatTransport, director_id: str, image: Path, previous: str | None = None, *,
                 note: str | None = None, timeout_s: float = CAPTION_TIMEOUT_S,
                 clock: Any = time.perf_counter) -> CaptionResult:  # fmt: skip
    """Draft one caption of ``image`` through the director's chat ``transport`` (one request; ``note``: see
    :func:`caption_messages`)."""
    request = caption_request_sha256(note)
    started = clock()
    failure = None
    try:
        data, mime = read_image(image)
        previous = neutralize_markup(previous)[:MAX_CAPTION_CHARS] if previous else None
        messages = caption_messages(image_data_url(data, mime), previous, note)
        payload = build_payload(director_id, messages, CAPTION_MAX_TOKENS)
        reply = transport.chat(payload, timeout_s)
        text = guard_caption(reply.content, reply.finish_reason)
        return CaptionResult(text, None, round((clock() - started) * 1000.0, 1), director_id, request)
    except DirectorInputError:
        failure = "the crop cannot be read"
    except LlamaRequestTimeout:
        failure = "timeout"
    except LlamaServerError as exc:
        failure = f"server_error: {exc}"[:300]
    except GuardRejected as exc:
        failure = f"guard: {exc.reason}"
    return CaptionResult(None, failure, round((clock() - started) * 1000.0, 1), director_id, request)


# -- end states ---------------------------------------------------------

END_STATE_TASK = "Write the end state of the action below."
END_STATE_USER_LABEL = "Action"
END_STATE_MAX_TOKENS = 160  # AM M3's
END_STATE_MAX_CHARS = 400
END_STATE_TIMEOUT_S = 60.0


@dataclass(frozen=True)
class EndStateResult:
    """One end-state sentence (``text``) or why none (``failure``), with the request revision it came from."""

    text: str | None
    failure: str | None
    ms: float
    director_id: str
    request_sha256: str | None  # SHA-256 of the end-state system text sent
    guides: tuple[str, ...] = ()  # the guides composed into it (empty: the request alone)


def end_state_messages(system_text: str, image_url: str, action: str) -> list[dict]:
    return build_messages(system_text, END_STATE_TASK, image_url, END_STATE_USER_LABEL, action)


def end_state_with(transport: ChatTransport, director_id: str, request: Any, image: Path, action: str, *,
                   timeout_s: float = END_STATE_TIMEOUT_S, clock: Any = time.perf_counter) -> EndStateResult:  # fmt: skip
    """One end-state request through the director's chat ``transport`` (``request``: the prompt revision, or a
    :class:`~.guidance.ComposedRequest`)."""
    started = clock()
    failure = None
    guides = tuple(getattr(request, "guides", ()) or ())
    try:
        text = _user_text(action, "action")
        data, mime = read_image(image)
        payload = build_payload(director_id, end_state_messages(request.text, image_data_url(data, mime), text),
                                END_STATE_MAX_TOKENS)  # fmt: skip
        reply = transport.chat(payload, timeout_s)
        sentence = guard_output(reply.content, reply.finish_reason, max_chars=END_STATE_MAX_CHARS)
        return EndStateResult(sentence, None, round((clock() - started) * 1000.0, 1), director_id, request.sha256,
                              guides)  # fmt: skip
    except DirectorInputError as exc:
        failure = f"input: {exc}"[:300]
    except LlamaRequestTimeout:
        failure = "timeout"
    except LlamaServerError as exc:
        failure = f"server_error: {exc}"[:300]
    except GuardRejected as exc:
        failure = f"guard: {exc.reason}"
    return EndStateResult(None, failure, round((clock() - started) * 1000.0, 1), director_id, request.sha256, guides)


# -- resident service -----------------------------------------------------------------


@dataclass(frozen=True)
class DirectorStatus:
    """Backs ``GET /api/director/status``; no paths a user could select."""

    model_id: str
    bundle_id: str
    multimodal_validated: bool
    multimodal_detail: str
    prompt_revision: str
    prompt_is_default: bool
    prompt_error: str | None
    server_alive: bool
    server_pid: int | None
    threads: int
    ctx_size: int
    restarts: int
    bundle_source: str = "default"  # "default" | "override" (S11)
    fallback_reason: str | None = None  # why an override was not used after its real validation


class DirectorService:
    """The resident CPU director: one supervised llama-server, prompt loader, director."""

    def __init__(
        self,
        server: LlamaServer,
        prompts: PromptLoader,
        director: Director,
        *,
        selection: Any = None,
        fallback_reason: str | None = None,
    ) -> None:
        self.server = server
        self.prompts = prompts
        self.director = director
        self.selection = selection  # the SelectedBundle the server runs (S11)
        self.fallback_reason = fallback_reason
        self.prewarm_ms: float | None = None  # the pre-warm request (None: none, or it failed)

    def status(self) -> DirectorStatus:
        revision = self.prompts.current()
        validation = self.server.multimodal or MultimodalValidation(False, "not validated")
        return DirectorStatus(
            model_id=validation.model_id or self.director.bundle_id,
            bundle_id=self.director.bundle_id,
            multimodal_validated=validation.ok,
            multimodal_detail=validation.detail,
            prompt_revision=revision.sha256,
            prompt_is_default=revision.is_default,
            prompt_error=self.prompts.last_error,
            server_alive=self.server.alive,
            server_pid=self.server.pid,
            threads=self.server.cfg.threads,
            ctx_size=self.server.cfg.ctx_size,
            restarts=self.server.restarts,
            bundle_source=getattr(self.selection, "source", "default"),
            fallback_reason=self.fallback_reason,
        )

    def close(self) -> None:
        self.server.stop()

    def __enter__(self) -> DirectorService:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def start_director_service(
    settings: Any,
    *,
    threads: int | None = None,
    server_exe: Path | None = None,
    server_factory: Any = LlamaServer,
    disabled: frozenset[str] | None = None,
    catalog: Any = None,
    picks: dict[str, str] | None = None,
    prewarm: bool = True,
    **director_options: Any,
) -> DirectorService:
    """Select the director bundle (overrides read once, here), start and validate the service.

    A director override that passed its header checks must still pass the server's real
    image-grounded startup probe; if it does not, the override is rejected with that reason and
    the service starts on the verified downloaded default (the last-known-good director) instead.
    A failure of the default itself is raised. ``disabled``: override slots to ignore (``None``
    reads ``IATDN_DISABLE_OVERRIDES``). ``catalog``: the editable prompts
    (:class:`~.prompts.PromptCatalog`; default: the ones under ``settings.config_dir``). ``picks``: the
    Owner's director pick (``{"director": <candidate>}``; None: none), read at each launch.
    """
    from i_am_the_director_now.models.overrides import rejected_by_validation
    from i_am_the_director_now.models.resolver import select_bundle
    from i_am_the_director_now.steering.prompts import APPEARANCE_REQUEST, DIRECTOR_SYSTEM, PromptCatalog

    selection = select_bundle(settings, DIRECTOR_BUNDLE, disabled=disabled, picks=picks or {})
    settings.local_dir.mkdir(parents=True, exist_ok=True)
    catalog = catalog if catalog is not None else PromptCatalog.for_settings(settings)
    prompts = catalog.loader(DIRECTOR_SYSTEM)
    director_options.setdefault("appearance", catalog.loader(APPEARANCE_REQUEST))
    # The end-state request is its own shipped default (never an edit file under .local\config).
    end_state_default = getattr(settings, "default_end_state_prompt", None)
    if end_state_default is not None and Path(end_state_default).is_file():
        director_options.setdefault("end_state", PromptLoader(Path(end_state_default), None))
        # Its guides (shipped where adopted; the Owner's overrides under <config>\guidance).
        if getattr(settings, "default_guidance_dir", None) is not None:
            director_options.setdefault("guidance", GuideLibrary.for_settings(settings))
    # The direction split request (shipped default, never an edit file under .local\config).
    split_default = getattr(settings, "default_split_prompt", None)
    if split_default is not None and Path(split_default).is_file():
        from i_am_the_director_now.steering.split import SplitRequest

        director_options.setdefault("split", SplitRequest.load(Path(split_default)))
    # W42: the movement suggestion request (shipped default, never an edit file under .local\config).
    movement_default = getattr(settings, "default_movement_prompt", None)
    if movement_default is not None and Path(movement_default).is_file():
        from i_am_the_director_now.steering.movement import MovementRequest

        director_options.setdefault("movement", MovementRequest.load(Path(movement_default)))
    # W44: the storyboard's end-frame request (shipped default, never an edit file under .local\config).
    endframe_default = getattr(settings, "default_endframe_prompt", None)
    if endframe_default is not None and Path(endframe_default).is_file():
        from i_am_the_director_now.steering.endframe import EndFrameRequest

        director_options.setdefault("endframe", EndFrameRequest.load(Path(endframe_default)))
    exe = server_exe or resolve_llama_server(settings)
    fallback_reason = None
    try:
        server = _start_server(settings, exe, selection, threads, server_factory)
    except LlamaServerError as exc:
        if not selection.overridden:
            raise
        fallback_reason = f"the director override failed its startup validation: {exc}"[:1000]
        slots = tuple(rejected_by_validation(s, fallback_reason) if s.status == "selected" else s for s in selection.slots)
        selection = replace(select_bundle(settings, DIRECTOR_BUNDLE, use_overrides=False, disabled=disabled,
                                          picks=picks or {}), slots=slots)  # fmt: skip
        server = _start_server(settings, exe, selection, threads, server_factory)
    director = Director(server, prompts, selection.bundle_id, **director_options)
    service = DirectorService(server, prompts, director, selection=selection, fallback_reason=fallback_reason)
    if prewarm:
        service.prewarm_ms = director.prewarm()  # after the startup probe, before any real request
    return service


def _start_server(settings: Any, exe: Path, selection: Any, threads: int | None, factory: Any) -> LlamaServer:
    cfg_kwargs: dict[str, Any] = {} if threads is None else {"threads": threads}
    cfg = LlamaServerConfig(
        server_exe=exe,
        model=selection.files[DIRECTOR_MODEL_FILE],
        mmproj=selection.files[DIRECTOR_MMPROJ_FILE],
        model_alias=selection.bundle_id,
        cwd=settings.local_dir,
        log_file=settings.director_log,
        **cfg_kwargs,
    )
    server = factory(cfg)
    server.start()
    return server
