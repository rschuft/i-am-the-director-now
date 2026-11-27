"""CPU visual director: image-grounded opening and continuation prompts.

Two narrow tasks, both served by one resident CPU llama.cpp service:

* :meth:`Director.resolve_opening` - the uploaded image (the literal first frame of the
  seeded opening) plus the user's seed prompt become one grounded LTX action prompt that
  starts from that image. There is no prior scene context.
* :meth:`Director.resolve_direction` - the committed boundary anchor, compact scene
  context and the user's short instruction become one grounded LTX action prompt.

Messages use the model's native chat template through llama.cpp's multimodal chat path:
a system turn holding the editable system prompt, then the (stable-per-scene) task mode
and scene context, followed by one user turn whose content is the image first and the
user's words second. What stays the same comes before what changes, so the
server's prompt cache can reuse it: an opening's two requests (the description and the
action) send the system prompt alone, then the image they share, then the task text and
the words (``build_messages(image_first=True)``); a continuation keeps the scene context in
the system turn; one tiny pre-warm request after the startup probe caches the system
prompt (:meth:`Director.prewarm`). No tools, no JSON mode, no thinking turn.

Appearance anchor. A scene's LTX prompts all begin with the same fixed description of its
people and setting (:class:`SceneContext.appearance`): the first director call of a scene writes
it from the scene's opening image (a separate, short request), and every action request then
writes only the action, which is appended to that description verbatim. The description
reply is counted and typed ("People: N", one sentence per person, "Place:"; the count is kept per
context and revision); the action task shows the description once, as something the video model
already has; a direction that brings in a new person, changes a look or the light gets a note asking
for ONE typed line ("New person:", "Changed look:", "Changed light:") that the application applies to
the description itself; that change is ``requested``, the first description ``observed``. The camera
sentences and the closing shot are the application's constants, appended after the director's action
(:func:`with_constants`; ``DirectorResult.action`` stays the director's text).

Scene references. When the user supplied reference images, the appearance anchor is
composed of one short description per reference instead: each reference is described through the same
appearance request (one image per call, once per reference; the description is cached by the image's
SHA-256, its role, the request revision and the director), and the descriptions are joined with the
user's labels ("Anna: ...; Ben: ...", the background reference as the setting). A changed set is
composed again at the next direction; an unchanged one keeps the scene's anchor (including a requested
change). Without references nothing differs from before.

End states (the end-frame hold). :meth:`Director.end_state` is a third, separate task: the scene's hold
reference image and the direction's action become one sentence describing the visible end pose (the image edit's
target, ``imagegen/still.py``). Its system text is its own shipped default, ``config/guidance/requests/hold-end-still.md``
(not editable; the director system prompt and its edits are not involved), one request, no retry. Since PE the request
is composed with prompting guidance for the task and for the image model the app detected (``steering/guidance.py``):
the guides the evaluation adopted, and any guide the Owner overrides; with none, the request is unchanged byte for byte.

Every result keeps the user's original text verbatim and separate from the prompt,
records its source attribution (image, anchor, prompt revision, director bundle) and
timings. On timeout, server error or an output that fails the guard, the prompt is the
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
from i_am_the_director_now.steering.clothing import without_clothing
from i_am_the_director_now.steering.guidance import HOLD_END_STILL, GuideLibrary
from i_am_the_director_now.steering.prompt_loader import SPECIAL_TOKEN_RE, PromptLoader
from i_am_the_director_now.steering.scene_context import (
    APPEARANCE_OBSERVED,
    APPEARANCE_REQUESTED,
    MAX_APPEARANCE_CHARS,
    MAX_SCENE_APPEARANCE_CHARS,
    SceneContext,
    reference_key,
    reference_set_sha256,
)

MODE_OPENING = "seeded_opening"
MODE_CONTINUATION = "continuation"
ENHANCEMENT_FAILED = "enhancement_failed"
APPEARANCE_KEPT = "kept"  # the prompt starts with the scene's existing appearance anchor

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
    appearance_ms: float | None = None  # the appearance-description request (part of total_ms)


@dataclass(frozen=True)
class DirectorResult:
    mode: str
    original_text: str  # the user's words, verbatim and never rewritten
    prompt: str  # the LTX prompt: appearance anchor + action (the literal user text as action on fallback)
    enhanced: bool
    diagnostic: str | None  # ENHANCEMENT_FAILED on fallback
    failure_reason: str | None
    source: DirectorSource
    timings: DirectorTimings
    server_pid: int | None
    action: str = ""  # the director's action text (or the literal user text on fallback)
    appearance: str | None = None  # the scene's appearance anchor the prompt starts with (None: none)
    appearance_origin: str | None = None  # observed (written now) | requested (changed now) | kept | None
    appearance_failure: str | None = None  # why no anchor could be written now (the action still renders)
    # The appearance-description request revision sent for this result (None: no description was requested).
    appearance_prompt_sha256: str | None = None
    # The reference set fingerprint the appearance was composed from (None or "": the original
    # way, from the scene's opening image) and each described image's description SHA-256 by image SHA-256.
    appearance_references: str | None = None
    reference_descriptions: dict[str, str] | None = None
    # The user's direction requests a lighting or colour change (``changes_lighting``): a requested
    # change of the scene's look, so the tone hold takes the look it produces as the scene's new anchor look.
    lighting_requested: bool = False
    # How many people the appearance anchor describes, as the description request typed it (None:
    # unknown: free prose, a whole rewrite, or a scene from before W1).
    appearance_people: int | None = None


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
    return text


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
ROLE_SCENE = "scene"  # the cache role of a description of the starting image (the implicit reference 1)
LABELS_NOTE = "A name before a colon is the user's label for the person described after it."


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


NO_DESCRIPTION_NOTE = (
    "\n\nNo fixed appearance description is available for this scene: begin your paragraph by "
    "establishing the shot as the image shows it (the people in frame, if any, the place and the light)."
)
# (the description echo): the description is shown ONCE, as something the video model already has, and
# the task closes by asking for the action alone; without it the small director re-wrote the description first.
SCENE_DESCRIPTION_HEADER = "Scene description (the video model already has it; for your reference only):"
ACTION_ONLY = ("Your reply is the action paragraph alone. Never write the scene description again, in these or in other "
               "words: start directly with what happens.")


def opening_task_text(appearance: str | None = None, labelled: bool = False, seed_prompt: str = "",
                      people: int | None = None) -> str:  # fmt: skip
    """The opening task: the scene description first (when there is one), then the request for the action alone.

    ``people``: the scene description's typed count (None: unknown); ``seed_prompt`` selects the notes."""
    notes = direction_notes(seed_prompt, people, opening=True)
    if not appearance:
        return (
            "## Current task: opening mode\n"
            "The attached image is the uploaded image and the exact first frame of the opening scene; there is "
            "no prior scene context. Write the prompt for the opening action requested by the user's seed prompt."
            + NO_DESCRIPTION_NOTE + notes
        )
    labels = f"\n{LABELS_NOTE}" if labelled else ""
    return (
        f"## Current task: opening mode\n{SCENE_DESCRIPTION_HEADER}\n{neutralize_markup(appearance)}{labels}\n\n"
        "The attached image is the uploaded image and the exact first frame of the opening scene; there is no prior "
        f"scene context. Write the action paragraph for the opening action requested by the user's seed prompt. "
        f"{ACTION_ONLY}{notes}"
    )


# A person in words: a person noun, a personal pronoun, or a body part. In a scene whose description
# counts nobody, a direction without such a word brings nobody in, and an action holding one invents a person.
_PERSON_WORD_RE = re.compile(
    r"\b(?:person|people|man|men|woman|women|girl|girls|boy|boys|child|children|kid|kids|figure|figures|someone"
    r"|somebody|he|she|him|his|her|hers|hand|hands|face|faces|hair|shoulder"
    r"|shoulders|head|fingers|posture|gaze)\b",
    re.IGNORECASE,
)
NOBODY_NOTE = (
    "Nobody is in this scene. Write only what the user's words ask for, as something that happens to the place "
    "itself: its light, weather, objects or the camera. Write no person, hand, face, figure or voice."
)


def names_a_person(text: str) -> bool:
    return bool(_PERSON_WORD_RE.search(text))


def nobody_scene(people: int | None, user_text: str) -> bool:
    """The scene description counts nobody and the user's words bring nobody in (the people-free note applies)."""
    return people == 0 and not brings_new_person(user_text) and not names_a_person(user_text)


# A direction that brings a new person into the scene: "a second person walks in",
# "a woman steps into the frame", "a child enters". A new person is a requested appearance change.
# A modifier phrase may stand between the person and the verb ("a woman in a green coat walks in").
_NEWCOMER_RE = re.compile(
    r"\b(?:a|an|another|second|third|new|some|two|three)\s+(?:[a-z-]+\s+){0,2}?"
    r"(?:person|people|man|men|woman|women|girl|boy|child|children|kid|stranger|friend|waiter|waitress|figure|guest)"
    r"(?:\s+(?:in|with|wearing|carrying|holding)\s+(?:[a-z-]+\s+){1,6}?|\s+)"
    r"(?:[a-z]+ly\s+)?(?:walk|enter|step|come|run|appear|join|arrive|rush|wander|stroll|burst|hurr|sneak|move|lean)"
    r"[a-z]*\b",
    re.IGNORECASE,
)


# A direction that changes what a visible person wears or looks like: "she puts on a scarf",
# "he takes off his glasses", "she changes into a red dress".
_LOOK_CHANGE_RE = re.compile(
    r"\b(?:puts? on|putting on|takes? off|taking off|changes? (?:into|clothes|outfit)|changing into"
    r"|dresse?s? (?:in|up)|now wears|starts? wearing|dons"
    r"|removes? (?:his|her|their) (?:hat|cap|glasses|jacket|coat|scarf|sweater|shirt|tie|shoes|mask|hood|gloves)"
    r"|(?:dyes?|cuts?|shaves?) (?:his|her|their) (?:hair|beard|head))\b",
    re.IGNORECASE,
)


# A direction that changes the scene's light or colour: "the lights dim to a warm evening glow",
# "sunset", "turn on a red lamp", "the room goes dark". A requested change of the setting: the appearance
# description's light is updated, and the tone hold re-anchors on the look it produces.
_LIGHTING_RE = re.compile(
    r"\b(?:"
    r"(?:lights?|lighting|lamps?|lanterns?|candles?|sun|sunlight|daylight|moonlight|neon|spotlights?)\s+"
    r"(?:\w+\s+){0,2}?(?:dims?|dimm(?:ed|ing)|brighten(?:s|ed|ing)?|fades?|faded|fading|flicker(?:s|ed|ing)?"
    r"|goes|go|went|turns?|turned|turning|switch(?:es|ed|ing)?|changes?|changed|changing|glows?|glowed|glowing"
    r"|comes? on|came on|sets?|setting|rises?|rose|rising)\b"
    r"|(?:turns?|turned|turning|switch(?:es|ed|ing)?|flicks?|flicked|flicking)\s+(?:on|off)\s+(?:\w+\s+){0,3}?"
    r"(?:lights?|lamps?|lanterns?|torch|flashlight|neon|spotlights?|candles?)\b"
    r"|(?:turns?|turned|switch(?:es|ed)?|flicks?|flicked)\s+(?:\w+\s+){0,3}?(?:lights?|lamps?|lanterns?)\s+(?:on|off)\b"
    r"|lights?\s+(?:a|the|some)\s+candles?\b"
    r"|sunset|sunrise|sundown|dusk|dawn|twilight|nightfall|nighttime|night\s+falls|darkness\s+falls"
    r"|(?:golden|blue)\s+hour"
    r"|(?:room|scene|place|sky|world|it)\s+(?:\w+\s+)?(?:goes|gets|grows|becomes|turns|went|got|grew|became)\s+"
    r"(?:\w+\s+)?(?:dark|darker|dim|dimmer|bright|brighter|lighter|red|blue|green|orange|golden|warm|warmer|cold"
    r"|colder|cool|cooler)\b"
    r"|bathed\s+in"
    r"|(?:warm|cold|cool|red|blue|green|orange|golden|pink|purple|amber|neon)\s+(?:\w+\s+)?"
    r"(?:glow|light|lighting|hue|tint|cast)\b"
    r")",
    re.IGNORECASE,
)


def changes_lighting(user_text: str) -> bool:
    return bool(_LIGHTING_RE.search(user_text))


def brings_new_person(user_text: str) -> bool:
    return bool(_NEWCOMER_RE.search(user_text))


def changes_a_look(user_text: str) -> bool:
    return bool(_LOOK_CHANGE_RE.search(user_text))


# A direction that changes who is in the scene or how they look gets ONE typed line before the action,
# which the application applies to the scene description itself (apply_typed_line); the whole description is never
# rewritten (without the echo the small director dropped the place from a rewrite).
NEW_PERSON = "new person"
CHANGED_LOOK = "changed look"
CHANGED_LIGHT = "changed light"
NEWCOMER_NOTE = (
    "The user's direction brings a new person into the scene. Begin your reply with one line \"New person:\" followed "
    "by a few words that name that person exactly as the user's words describe them (who they are and what they wear; "
    "nothing the user did not say, and nothing they do), then an empty line, then the action paragraph. In the action, "
    "each person does exactly what the user's words say they do: the one the words name as acting acts, the one it "
    "happens to receives it; never swap them."
)
LOOK_NOTE = (
    "The user's direction changes what a person wears or looks like. Begin your reply with one line \"Changed look:\" "
    "followed by ONE sentence that describes that person completely as they look after the change (their sentence of "
    "the scene description with only that change applied), then an empty line, then the action paragraph."
)
# The light the same way: one sentence for the place (the consultation's look note, applied to the place).
LIGHT_NOTE = (
    "The user's direction changes the light or the colour of the scene. Begin your reply with one line \"Changed "
    "light:\" followed by ONE sentence that describes the place completely as it looks after the change (the place of "
    "the scene description with only its light changed as the user asks), then an empty line, then the action "
    "paragraph, which shows the light changing."
)
CAMERA_NOTE = (
    "The user's direction asks for a camera move or a change of framing: describe exactly that move in one plain "
    "sentence, and do not write that the camera holds or that the framing stays. A camera move changes nothing about "
    "the people or the place. If the user's words ask for nothing else, write only the move and the sound."
)


def note_lines(user_text: str, *, opening: bool = False) -> frozenset[str]:
    """The typed lines the notes ask for (an opening never changes the light: a seed prompt keeps the setting)."""
    lines = set()
    if brings_new_person(user_text):
        lines.add(NEW_PERSON)
    elif changes_a_look(user_text):
        lines.add(CHANGED_LOOK)
    if not opening and changes_lighting(user_text):
        lines.add(CHANGED_LIGHT)
    return frozenset(lines)


def direction_notes(user_text: str, people: int | None = None, *, opening: bool = False) -> str:
    """Notes the application adds for directions the small director tends to get wrong (D5c; the typed
    lines, the opening's notes and, with ``people`` 0 (the description's typed count), the people-free note)."""
    lines = note_lines(user_text, opening=opening)
    notes = [note for line, note in ((NEW_PERSON, NEWCOMER_NOTE), (CHANGED_LOOK, LOOK_NOTE), (CHANGED_LIGHT, LIGHT_NOTE))
             if line in lines]  # fmt: skip
    if asks_for_camera_move(user_text):
        notes.append(CAMERA_NOTE)
    if nobody_scene(people, user_text):
        notes.append(NOBODY_NOTE)
    return "".join(f"\n\n{note}" for note in notes)


def continuation_task_text(context: SceneContext, appearance: str | None = None, instruction: str = "",
                           labelled: bool = False, people: int | None = None) -> str:  # fmt: skip
    """``appearance``: the anchor the prompt will start with (default: the context's); ``people``: its typed count
    (default: the context's). The description is shown once, in the scene context."""
    if appearance is None:
        appearance, people = context.appearance, context.appearance_people
    notes = direction_notes(instruction, people)
    if not appearance:
        return (
            "## Current task: continuation mode\n"
            "The attached image is the current committed visual anchor. Write the prompt for the next "
            "action beat requested by the user's direction.\n\n" + neutralize_markup(context.render())
            + NO_DESCRIPTION_NOTE + notes
        )
    if appearance != context.appearance:  # composed now (references): the context shows the one the prompt uses
        context = replace(context, appearance=appearance, appearance_origin=APPEARANCE_OBSERVED, appearance_people=people,
                          appearance_references="labelled" if labelled else "")  # fmt: skip
    labels = f" {LABELS_NOTE}" if labelled else ""
    return (
        "## Current task: continuation mode\n" + neutralize_markup(context.render()) + "\n\n"
        "The attached image is the current committed visual anchor. The video model already has the fixed appearance "
        f"description above.{labels} Write the action paragraph for the next action beat requested by the user's "
        f"direction. {ACTION_ONLY}{notes}"
    )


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


def described_text(text: str) -> str:
    """A cached description as LTX text (a description in the request's form without its labels)."""
    parsed = parse_scene_description(text)
    return text if parsed is None else parsed.text


def compose_reference_appearance(parts: Sequence[tuple[str, str, str]]) -> str:
    """The scene's appearance from ``(role, label, description)`` per reference, in slot order.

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


def compose_prompt(appearance: str | None, action: str) -> str:
    """The LTX prompt: the fixed appearance description, verbatim, then the action, as ONE paragraph."""
    if not appearance:
        return action
    head = appearance.strip()
    if not re.search(r"[.!?][\"')\]]*$", head):
        head += "."
    action = action.strip()  # a new sentence after the description (the director may echo "she ..." first)
    return f"{head} {action[:1].upper()}{action[1:]}"


def build_messages(system_prompt: str, task_text: str, image_url: str, user_label: str, user_text: str, *,
                   image_first: bool = False) -> list[dict]:  # fmt: skip
    """System turn (stable prompt, then mode/context) before one image-first user turn.

    ``image_first``: the system turn holds the stable prompt alone and the user turn the image, then the
    task text and the user's words, so requests that share the image (an opening's description and action) share
    everything up to the end of the image and the server reuses it (prompt cache) instead of encoding it again.
    """
    if image_first:
        return [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": image_url}},
                    {"type": "text", "text": f"{task_text}\n\n{user_label}: {neutralize_markup(user_text)}"},
                ],
            },
        ]
    return [
        {"role": "system", "content": f"{system_prompt}\n\n{task_text}"},
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": image_url}},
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
# "Updated appearance: <description>" on its line, then (after a line break or a blank line) the action.
_UPDATE_RE = re.compile(
    r"^\W{0,4}updated\s+appearance\W{0,4}:\s*(?P<update>[^\n]+?)\s*\n\s*(?P<action>\S.*)$",
    re.IGNORECASE | re.DOTALL,
)
# The label where a sentence or line starts, anywhere in the reply (it may follow an echoed description).
_UPDATE_LABEL_ANYWHERE_RE = re.compile(r"(?:^|(?<=[.!?\n])\s*)\W{0,4}updated\s+appearance\W{0,4}:", re.IGNORECASE)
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


def split_appearance_update(content: str) -> tuple[str | None, str]:
    """``(updated appearance, action)`` of a reply; ``(None, content)`` without an update section.

    A reply that holds the update label but cannot be split is rejected (``appearance_update``).
    The small director sometimes repeats the fixed description before the label:
    text before the label is kept in front of the action, where the echo guard removes what only
    repeats the description; the label never reaches the action.
    """
    text = _THOUGHT_BLOCK_RE.sub("", content).strip() if isinstance(content, str) else content
    if not isinstance(text, str):
        return None, content
    label = _UPDATE_LABEL_ANYWHERE_RE.search(text)
    if label is None:
        return None, content
    before, text = text[: label.start()].strip(), text[label.start() :].lstrip()
    match = _UPDATE_RE.match(text)
    if match is None:
        raise GuardRejected("appearance_update")
    action = match.group("action").strip()
    return match.group("update").strip(), f"{before} {action}".strip() if before else action


_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _norm(text: str) -> str:
    return " ".join(text.split()).casefold()


_WORD_RE = re.compile(r"[a-z]+(?:-[a-z]+)*")
# Words that carry no content of their own in a description sentence: articles, pronouns,
# prepositions and conjunctions, and the "has / is wearing / is dressed in" verbs that only
# attach an attribute to a person. Movement verbs are deliberately NOT here: a sentence with any
# word of its own beyond these and the description's words is action content and is kept.
_STATIVE_WORDS = frozenset(
    "a an the and or but of in on at to with without by from into onto over under behind beside near "
    "she he they her his their hers him them it its this that these those who which one each both "
    "is are was were be been being has have had wears wear wearing worn dressed clad sporting "
    "appears appear seems seem visible also still there here".split()
)
_MIN_ECHO_WORDS = 3  # description words a paraphrased echo sentence must repeat


def _stem(word: str) -> str:
    return word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word


def _words(text: str) -> list[str]:
    return [_stem(w) for w in _WORD_RE.findall(text.casefold())]


def is_paraphrased_description(sentence: str, appearance: str) -> bool:
    """True when ``sentence`` only restates the description: every word of it is a description word
    or a stative filler ("has", "is wearing", articles, pronouns), and it repeats at least
    :data:`_MIN_ECHO_WORDS` description words. Any word of its own (a movement, an object, a
    direction) makes it action content, which is never removed."""
    known = set(_words(appearance)) - _STATIVE_WORDS
    words = _words(sentence)
    repeated = [w for w in words if w in known]
    own = [w for w in words if w not in known and w not in _STATIVE_WORDS]
    return not own and len(set(repeated)) >= _MIN_ECHO_WORDS


def without_echo(action: str, appearance: str) -> str:
    """``action`` without the sentences that repeat ``appearance``, verbatim or in paraphrase.

    The director (an override especially) tends to copy the fixed description into its
    action paragraph, word for word or reworded ("She has long dark hair and is wearing ...");
    composed after the description, it would appear twice in the LTX prompt. A reworded sentence
    is removed only when it adds no word of its own (:func:`is_paraphrased_description`).
    Raises :class:`GuardRejected` (``echo``) when nothing but the description is left.
    """
    known = {_norm(s) for s in _SENTENCE_SPLIT_RE.split(appearance.strip()) if s.strip()}
    kept = [
        s for s in _SENTENCE_SPLIT_RE.split(action.strip())
        if s.strip() and _norm(s) not in known and not is_paraphrased_description(s, appearance)
    ]  # fmt: skip
    text = " ".join(kept)
    if len(text.split()) < _MIN_WORDS:
        raise GuardRejected("echo")
    return text


# A user's words that ask for a camera move or a change of framing: the default
# static-camera sentences would contradict them, so they are removed from such an action.
_CAMERA_REQUEST_RE = re.compile(
    r"\b(?:camera\s+(?:\w+ly\s+)?(?:zoom|pull|push|pan|tilt|move|track|dolly|dolli|widen|rise|lower|follow|circle"
    r"|crane|drift|orbit|swing|go|come)\w*|zoom(?:s|ed|ing)?|close[- ]?up|wide[- ]?shot"
    r"|widen(?:s|ed|ing)? the (?:shot|frame|framing|view)|(?:wider|tighter) (?:shot|frame|framing|view)"
    r"|show(?:s|ing)? (?:more of|the (?:whole|entire|full)))\b",
    re.IGNORECASE,
)
_STATIC_CAMERA_RE = re.compile(
    r"\bcamera (?:holds|stays|remains) (?:a )?(?:static|still|fixed|steady|locked)\b"
    r"|\bframing (?:stays|remains) (?:exactly )?(?:as|the same|unchanged)\b|\bstatic (?:frame|shot|camera)\b",
    re.IGNORECASE,
)


def asks_for_camera_move(user_text: str) -> bool:
    return bool(_CAMERA_REQUEST_RE.search(user_text))


def without_static_camera(action: str) -> str:
    """``action`` without the sentences that hold the camera still (for a requested camera move)."""
    kept = [s for s in _SENTENCE_SPLIT_RE.split(action.strip()) if s.strip() and not _STATIC_CAMERA_RE.search(s)]
    text = " ".join(kept)
    if len(text.split()) < _MIN_WORDS:
        raise GuardRejected("static_camera")
    return text


# -- the constant sentences ------------------------------------------------
#
# The application appends the camera sentences and the closing shot itself: the director writes only the action and
# its sound. The static-camera pair is left out when a camera move is asked for, by the user's words or by the
# action the director wrote (a move phrase such as "the camera pulls back" or "zoom", never the bare word "camera").
# The closing shot names the typed people: "the scene" with nobody, "them" with several.
STATIC_CAMERA = "The camera holds a static frame. The framing stays exactly as in the first frame."
_CLOSING_RE = re.compile(r"\blingering shot\b", re.IGNORECASE)
_CLOSING_NOUN_RE = re.compile(r"\b(teenage girl|teenage boy|woman|man|girl|boy|person)\b", re.IGNORECASE)


def closing_sentence(people: int | None, appearance: str | None) -> str:
    """The closing shot for ``people`` (the description's typed count; None: from the description's own nouns)."""
    nouns = [n.lower() for n in _CLOSING_NOUN_RE.findall(appearance or "")]
    if people is None:
        people = len(set(nouns))
    if people <= 0 or not nouns and people == 1:
        return "A lingering shot holds on the scene."
    if people > 1:
        return "A lingering shot holds on them."
    return f"A lingering shot holds on the {nouns[0]}."


def with_constants(action: str, user_text: str, people: int | None, appearance: str | None) -> tuple[str, str]:
    """``(the director's action, the prompt's action part)``: the action without any camera-hold or closing sentence
    it wrote anyway, then the application's static-camera pair (no move asked for) and closing shot."""
    kept = [s for s in _SENTENCE_SPLIT_RE.split(action.strip())
            if s.strip() and not _STATIC_CAMERA_RE.search(s) and not _CLOSING_RE.search(s)]  # fmt: skip
    text = " ".join(kept)
    if len(text.split()) < _MIN_WORDS:
        raise GuardRejected("constants_only")
    if not re.search(r"[.!?][\"')\]]*$", text):
        text += "."
    moved = asks_for_camera_move(user_text) or asks_for_camera_move(text)
    return text, " ".join([text, *([] if moved else [STATIC_CAMERA]), closing_sentence(people, appearance)])


# -- typed lines -----------------------------------------------------------

# "New person: ...", "Changed look: ...", "Changed light: ..." where a line or a sentence starts (it may follow an
# echoed description), then the action.
_TYPED_LINE_RE = re.compile(
    r"(?:^[ \t*_#>-]{0,4}|(?<=[.!?])[ \t]+[*_]{0,2})(?P<kind>new\s+person|changed\s+look|changed\s+light)"
    r"[ \t*_]{0,4}:[ \t*_]*",
    re.IGNORECASE | re.MULTILINE,
)
MAX_TYPED_LINE_CHARS = 400


def split_typed_lines(content: str) -> tuple[tuple[tuple[str, str], ...], str]:
    """``(((kind, line), ...), action)`` of a reply; ``((), content)`` without a typed line.

    A line ends at its line break (or, written on one line with the action, at its first sentence end); text before
    a label stays in front of the action, where the echo guard removes what only repeats the description. A label
    never reaches the action. Raises :class:`GuardRejected` (``typed_line``) when a line cannot be split off.
    """
    if not isinstance(content, str):
        return (), content
    text = _THOUGHT_BLOCK_RE.sub("", content).strip()
    found: list[tuple[str, str]] = []
    while (match := _TYPED_LINE_RE.search(text)) is not None:
        if len(found) == 3:
            raise GuardRejected("typed_line")
        before, after = text[: match.start()].strip(), text[match.end() :]
        newline = after.find("\n")
        if newline >= 0:
            line, rest = after[:newline], after[newline + 1 :]
        else:
            end = _SENTENCE_END_RE.search(after)
            if end is None:
                raise GuardRejected("typed_line")
            line, rest = after[: end.end()], after[end.end() :]
        found.append((" ".join(match.group("kind").lower().split()), line.strip()))
        rest = rest.strip()
        text = f"{before} {rest}".strip() if before else rest
    return (tuple(found), text) if found else ((), content)


def _typed_sentence(line: str | None) -> str | None:
    """A typed line's words as one clean sentence, or ``None`` when they are unusable."""
    text = " ".join((line or "").replace("**", " ").replace("__", " ").split()).strip(" \"'“”*_-")
    if len(text.split()) < 2 or len(text) > MAX_TYPED_LINE_CHARS or "{" in text or "}" in text:
        return None
    if SPECIAL_TOKEN_RE.search(text) or _MARKUP_TAG_RE.search(text) or "<|" in text or "|>" in text:
        return None
    text = text[:1].upper() + text[1:]
    return text if re.search(r"[.!?][\"')\]]*$", text) else text + "."


# -- a typed line is a state, never an action -------------------------------------------------------
#
# The applied sentence becomes part of the scene description, which starts every later prompt: an action in it ("...
# and puts on a bright red scarf") would be asked for again in every later segment. A look's change verbs become the
# state they lead to ("puts on" / "changes into" -> "wears", "takes off" / "removes" -> "is without"); any other action
# ends a new person's words before the verb and a look's sentence before the clause holding it; a light sentence that
# describes the change itself ("the lights dim to ..."; "takes on a glow" -> "has a glow"), or a sentence left without a
# usable state, is not applied (the scene keeps its description).
_PUT_ON_RE = re.compile(
    r"\b(?:is\s+|has\s+)?(?:(?:putting|puts|put|pulling|pulls|pulled|slipping|slips|slipped)\s+on"
    r"|(?:changing|changes|changed)\s+(?:into|to)|dons|donning|donned)\b",
    re.IGNORECASE,
)
_TAKE_OFF_RE = re.compile(
    r"\b(?:is\s+|has\s+)?(?:(?:taking|takes|took|taken)\s+off|removing|removes|removed)\b", re.IGNORECASE
)
# A person's action (third person or -ing forms only: "a dim light", "a set table", "the steps" are no actions).
_ACTION_VERB_RE = re.compile(
    r"\b(?:puts|putting|takes|taking|took|changes|changing|removes|removing|pulls|pulling|slips|slipping|ties|tying"
    r"|wraps|wrapping|adjusts|adjusting|walks|walking|walked|enters|entering|entered|comes|coming|runs|running"
    r"|arrives|arriving|appears|appearing|joins|joining|rushes|rushing|wanders|wandering|strolls|strolling|bursts"
    r"|bursting|hurries|hurrying|sneaks|sneaking|moves|moving|leans|leaning|sets|setting|sits|sitting|places|placing"
    r"|picks|picking|reaches|reaching|lifts|lifting|raises|raising|turns|turning|settles|settling)\b",
    re.IGNORECASE,
)
# The light changing (a place sentence holding one describes the change, not the place after it).
_LIGHT_CHANGE_RE = re.compile(
    r"\b(?:dims|dimming|dimmed|brightens|brightening|brightened|fades|fading|faded|flickers|flickering|shifts"
    r"|shifting|grows|growing|goes|going|becomes|becoming|turns|turning|changes|changing|darkens|darkening"
    r"|(?:dim|brighten|fade|darken|turn|change|shift|go|grow)\s+(?:to|into|down|up)\b)\b",
    re.IGNORECASE,
)
_TAKES_ON_RE = re.compile(r"\b(?:is\s+)?(?:takes|taking|took)\s+on\b", re.IGNORECASE)
_CLAUSE_START_RE = re.compile(r"(?:,\s*(?:and\s+|then\s+|while\s+|as\s+)?|\s+(?:and|then|while|as|who|that)\s+)", re.I)
_MIN_STATE_WORDS = 3


def state_sentence(kind: str, sentence: str | None) -> str | None:
    """``sentence`` as a state of the scene for a typed line of ``kind`` (``None``: no usable state is left)."""
    if not sentence:
        return None
    text = sentence.rstrip()
    end = re.search(r"[.!?][\"')\]]*$", text)
    body, tail = (text[: end.start()], text[end.start() :]) if end else (text, ".")
    if kind == CHANGED_LOOK:
        body = _TAKE_OFF_RE.sub("is without", _PUT_ON_RE.sub("wears", body))
    if kind == CHANGED_LIGHT:  # a place's light: only the change itself is no state ("takes on a glow" is one)
        body = _TAKES_ON_RE.sub("has", body)
        return None if _LIGHT_CHANGE_RE.search(body) or len(body.split()) < _MIN_STATE_WORDS else body + tail
    verb = _ACTION_VERB_RE.search(body)
    if verb is not None:
        if kind == NEW_PERSON:
            cut = verb.start()
        else:  # the start of the clause that holds the verb
            starts = [m.start() for m in _CLAUSE_START_RE.finditer(body, 0, verb.start())]
            cut = starts[-1] if starts else 0
        body = body[:cut].rstrip(" ,;:-")
        body = re.sub(r"\s+(?:and|then|while|as|who|that|with)$", "", body, flags=re.IGNORECASE).rstrip(" ,;:-")
        if _ACTION_VERB_RE.search(body):
            return None
    if len(body.split()) < (2 if kind == NEW_PERSON else _MIN_STATE_WORDS):
        return None
    return body + tail


def _overlap(a: str, b: str) -> int:
    return len((set(_words(a)) & set(_words(b))) - _STATIVE_WORDS)


def apply_typed_line(appearance: str, people: int | None, kind: str, line: str | None,
                     labelled: bool = False) -> tuple[str | None, int | None]:  # fmt: skip
    """The scene description with one typed line applied, and its count (``(None, people)``: not applicable).

    A new person's entry goes after the people's sentences and before the place (the count tells where; unknown:
    at the end; a labelled reference description: before its first "Setting (...)" entry); a changed look replaces
    that person's sentence (the one sharing the most words with it); a changed light replaces the place. A labelled
    reference description takes only new people (its entries are not one sentence per person).
    """
    sentence = state_sentence(kind, _typed_sentence(line))
    if sentence is None or not appearance:
        return None, people
    units = [u for u in _SENTENCE_SPLIT_RE.split(appearance.strip()) if u.strip()]
    known = people is not None and people <= len(units)
    if kind == NEW_PERSON:
        grown = None if people is None else people + 1
        if labelled:
            at = appearance.find(" Setting (")
            text = f"{appearance} {sentence}" if at < 0 else f"{appearance[:at]} {sentence}{appearance[at:]}"
            return text, grown
        units.insert(people if known else len(units), sentence)
        return " ".join(units), grown
    if labelled:
        return None, people
    if kind == CHANGED_LIGHT and known:
        return " ".join([*units[:people], sentence]), people
    pool = list(range(people)) if kind == CHANGED_LOOK and known else list(range(len(units)))
    if not pool:
        return None, people
    best = max(pool, key=lambda i: _overlap(units[i], sentence))
    units[best] = sentence
    return " ".join(units), people


# Required sentences of an action prompt: a "description" holding them is a whole video prompt.
_ACTION_PROMPT_RE = re.compile(r"\bholds a static frame\b|\bframing stays exactly\b|\blingering shot holds on\b", re.I)


def guard_appearance(content: str, finish_reason: str | None = None, max_chars: int = MAX_APPEARANCE_CHARS) -> str:
    """The cleaned appearance description (a few sentences, bounded), or :class:`GuardRejected`.

    A reply that is a video prompt instead (camera/framing/closing-shot sentences) is rejected
    (``not_a_description``): baked into every prompt of the scene it would repeat that action.
    ``max_chars``: a scene composed of reference descriptions may be longer.
    """
    text = guard_output(content, finish_reason, max_chars=max_chars)
    if _ACTION_PROMPT_RE.search(text):
        raise GuardRejected("not_a_description")
    return text


def guard_description(content: str, finish_reason: str | None = None) -> tuple[str, int | None, str]:
    """A description reply as ``(LTX text, typed count, what the cache keeps)``.

    The reply's three parts are parsed BEFORE the generic guard (which would drop a leading "People:" line), and the
    guard then checks the LTX text (the people's sentences and the place, without labels). A reply without the
    "People:" line is free prose, handled as before (count unknown). Raises :class:`GuardRejected`.
    """
    parsed = parse_scene_description(content)
    if parsed is None:
        text = guard_appearance(content, finish_reason)
        return text, None, text
    text = guard_appearance(parsed.text, finish_reason)
    # The guard may have cut a long reply: the cache then keeps the cut text (its count is unknown when re-read).
    return text, parsed.people, parsed.canonical() if text == parsed.text else text


# -- director -------------------------------------------------------------------------


@dataclass(frozen=True)
class _Described:
    text: str | None  # the appearance anchor (None: none could be written)
    origin: str | None  # APPEARANCE_OBSERVED (written now) | APPEARANCE_KEPT (the scene's) | None
    failure: str | None
    ms: float | None
    prompt_sha256: str | None = None  # the appearance request revision sent (None: none sent)
    references: str | None = None  # the reference set it was composed from (None/"": none)
    descriptions: dict[str, str] | None = None  # image SHA-256 -> description SHA-256
    people: int | None = None  # the description's typed count of people (None: unknown)
    stored: str | None = None  # what the description cache keeps (the reply form, so the count survives)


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
    ) -> None:
        self._transport = transport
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

    def resolve_opening(
        self,
        image: Path,
        seed_prompt: str,
        system_prompt_sha: str,
        *,
        timeout_s: float | None = None,
        references: Sequence[DirectorReference] | None = None,
        descriptions: DescriptionCache | None = None,
    ) -> DirectorResult:
        """A new scene: its appearance anchor from the upload (or its references), then the opening action."""
        seed = _user_text(seed_prompt, "seed prompt")
        data, mime = read_image(image)
        revision = self._prompts.revision(system_prompt_sha)
        source = DirectorSource(
            "upload", str(image), hashlib.sha256(data).hexdigest(), None, None, 0, None, revision.sha256, self.bundle_id
        )  # fmt: skip
        url = image_data_url(data, mime)
        started = self._clock()
        if references:
            described = self._describe_references(revision.text, references, descriptions, timeout_s,
                                                  image_area(data))  # fmt: skip
        else:
            described = self._observed(self._describe(revision.text, url, timeout_s), source.image_sha256)
        task = opening_task_text(described.text, labelled=bool(described.references), seed_prompt=seed,
                                 people=described.people)  # fmt: skip
        messages = build_messages(revision.text, task, url, "Seed prompt (the user's exact words)", seed,
                                  image_first=True)  # fmt: skip
        return self._resolve(MODE_OPENING, seed, messages, source, timeout_s, described, started)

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
        starting_image: Path | None = None,
    ) -> DirectorResult:
        """The next action. ``references``: the revision's reference set (composed into the scene's appearance
        when it differs from the one the anchor was composed from); ``starting_image``: describe the starting
        image again (every reference was removed after the anchor had been composed from them)."""
        instruction = _user_text(original_instruction, "instruction")
        data, mime = read_image(anchor.path)
        revision = self._prompts.revision(system_prompt_sha)
        source = DirectorSource(
            "anchor", str(anchor.path), hashlib.sha256(data).hexdigest(), anchor.anchor_id, anchor.revision,
            context.epoch, context.context_revision, revision.sha256, self.bundle_id,
        )  # fmt: skip
        url = image_data_url(data, mime)
        started = self._clock()
        kept = _Described(context.appearance, APPEARANCE_KEPT, None, None, references=context.appearance_references,
                          people=context.appearance_people)  # fmt: skip
        if references:
            if context.appearance and context.appearance_references == references_sha256(references):
                described = replace(kept, descriptions=self._cached_descriptions(references, descriptions))
            else:  # a new or changed reference set: compose the scene's appearance from it
                described = self._describe_references(revision.text, references, descriptions, timeout_s,
                                                      image_area(data))  # fmt: skip
                if described.text is None and context.appearance:
                    described = replace(kept, failure=described.failure, ms=described.ms)
        elif starting_image is not None:
            described = self._describe_starting(revision.text, Path(starting_image), descriptions, timeout_s)
            if described.text is None and context.appearance:
                described = replace(kept, failure=described.failure, ms=described.ms)
        elif context.appearance:
            described = kept
        else:  # the scene's first direction (or a scene from before the anchor existed): describe it now
            described = self._observed(self._describe(revision.text, url, timeout_s), source.image_sha256)
        messages = build_messages(
            revision.text,
            continuation_task_text(context, described.text or "", instruction, labelled=bool(described.references),
                                   people=described.people),
            url,
            "Direction (the user's exact words)",
            instruction,
        )
        return self._resolve(MODE_CONTINUATION, instruction, messages, source, timeout_s, described, started,
                             lighting_requested=changes_lighting(instruction))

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

    def _cached_descriptions(self, references: Sequence[DirectorReference],
                             cache: DescriptionCache | None) -> dict[str, str]:  # fmt: skip
        """The fingerprints of the references' cached descriptions (no model call)."""
        cache = cache if cache is not None else self._descriptions
        _, task_sha = self._request()
        found = {}
        for ref in references:
            text = cache.get(DescriptionKey(ref.sha256, _description_role(ref), task_sha, self.bundle_id))
            if text is not None:
                found[ref.sha256] = _text_sha(text)
        return found

    def _describe_one(self, system_prompt: str, path: Path, sha256: str, role: str, cache: DescriptionCache,
                      timeout_s: float | None, area: int | None = None) -> tuple[str | None, str | None, float]:  # fmt: skip
        """``(description, failure, ms)`` of one image: from the cache, else one request (then cached)."""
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
        user_text = DESCRIBE_SCENE_TEXT if role == ROLE_SCENE else DESCRIBE_TEXT[role]
        if role != ROLE_SCENE:  # a reference (up to 2048 px) at about the scene's size
            data, mime = scaled_for_director(data, mime, area or DEFAULT_IMAGE_AREA)
        described = self._describe(system_prompt, image_data_url(data, mime), timeout_s, user_text)
        if described.stored is not None:
            cache.put(key, described.stored)
        return described.stored, described.failure, described.ms or 0.0

    def _describe_references(self, system_prompt: str, references: Sequence[DirectorReference],
                             cache: DescriptionCache | None, timeout_s: float | None,
                             area: int | None = None) -> _Described:  # fmt: skip
        """The scene's appearance composed of one description per reference, or why not."""
        cache = cache if cache is not None else self._descriptions
        _, task_sha = self._request()
        parts: list[tuple[str, str, str]] = []
        descriptions: dict[str, str] = {}
        failures: list[str] = []
        ms = 0.0
        for ref in references:
            role = _description_role(ref)
            text, failure, spent = self._describe_one(system_prompt, Path(ref.path), ref.sha256, role, cache,
                                                      timeout_s, area)  # fmt: skip
            ms += spent
            if text is None:
                failures.append(f"reference {ref.slot}: {failure}")
                continue
            descriptions[ref.sha256] = _text_sha(text)
            if role == FACE_ONLY_ROLE:  # the code rule: no clothing from this picture, whatever the reply says
                text = without_clothing(_person_only(text))
            parts.append((ref.role, ref.label, text))
        failure = "; ".join(failures)[:300] or None
        composed = compose_reference_appearance(parts)
        if not composed:
            return _Described(None, None, failure, round(ms, 1), task_sha, descriptions=descriptions or None)
        # A set with an undescribed reference is composed again at the next direction (cached ones cost nothing).
        fingerprint = references_sha256(references) if not failures else f"partial:{references_sha256(references)}"
        # The people it describes are its subjects (one entry per name); none: unknown.
        subjects = {" ".join(label.split()).casefold() for role, label, _ in parts if role != "background"}
        return _Described(composed, APPEARANCE_OBSERVED, failure, round(ms, 1), task_sha, fingerprint, descriptions,
                          people=len(subjects) or None)  # fmt: skip

    def _describe_starting(self, system_prompt: str, image: Path, cache: DescriptionCache | None,
                           timeout_s: float | None) -> _Described:  # fmt: skip
        """The scene's appearance from its starting image again (the implicit reference 1)."""
        cache = cache if cache is not None else self._descriptions
        _, task_sha = self._request()
        try:
            data, _ = read_image(image)
        except DirectorInputError:
            return _Described(None, None, "the starting image cannot be read", 0.0, task_sha)
        sha256 = hashlib.sha256(data).hexdigest()
        stored, failure, ms = self._describe_one(system_prompt, image, sha256, ROLE_SCENE, cache, timeout_s)
        if stored is None:
            return _Described(None, None, failure, round(ms, 1), task_sha)
        parsed = parse_scene_description(stored)
        return _Described(described_text(stored), APPEARANCE_OBSERVED, None, round(ms, 1), task_sha, "",
                          {sha256: _text_sha(stored)}, None if parsed is None else parsed.people, stored)  # fmt: skip

    def _describe(self, system_prompt: str, image_url: str, timeout_s: float | None,
                  user_text: str = DESCRIBE_SCENE_TEXT) -> _Described:  # fmt: skip
        """The scene's appearance anchor from its opening image (one short request), or why not."""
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

    def _resolve(
        self,
        mode: str,
        original: str,
        messages: list[dict],
        source: DirectorSource,
        timeout_s: float | None,
        described: _Described,
        started: float,
        *,
        lighting_requested: bool = False,
    ) -> DirectorResult:
        payload = build_payload(self.bundle_id, messages, self.max_output_tokens)
        reply: ChatReply | None = None
        failure: str | None = None
        action = original
        spoken = original  # the prompt's action part: the literal user text on fallback
        appearance, origin, people = described.text, described.origin, described.people
        limit = MAX_SCENE_APPEARANCE_CHARS if described.references else MAX_APPEARANCE_CHARS
        asked = note_lines(original, opening=mode == MODE_OPENING)
        try:
            reply = self._transport.chat(payload, self.request_timeout_s if timeout_s is None else timeout_s)
            typed, body = split_typed_lines(reply.content)
            update, body = split_appearance_update(body)
            action = guard_output(body, reply.finish_reason)
            for kind, line in typed:
                if kind not in asked or not appearance:  # a line no note asked for is only dropped
                    continue
                updated, counted = apply_typed_line(appearance, people, kind, line, labelled=bool(described.references))
                if updated and updated != appearance and len(updated) <= limit:
                    try:
                        appearance = guard_appearance(updated, max_chars=limit)
                        origin, people = APPEARANCE_REQUESTED, counted
                    except GuardRejected:
                        pass  # an unusable update keeps the scene's anchor
            if update is not None and not typed:  # a whole rewrite (no note asks for one since W1): applied as before
                try:
                    updated = guard_appearance(update, max_chars=limit)
                except GuardRejected:
                    updated = None  # an unusable update keeps the scene's anchor
                if updated and updated != appearance:
                    appearance, origin, people = updated, APPEARANCE_REQUESTED, None  # it may count other people
            for written in {described.text, appearance} - {None, ""}:
                action = without_echo(action, written)
            if nobody_scene(described.people, original) and names_a_person(action):
                # Backstop: the description counts nobody, the user's words bring nobody in, yet the
                # action names a person: the literal user text renders instead of an invented person.
                raise GuardRejected("person_in_empty_scene")
            action, spoken = with_constants(action, original, people, appearance)
        except LlamaRequestTimeout:
            failure = "timeout"
        except LlamaServerError as exc:
            failure = f"server_error: {exc}"[:300]
        except GuardRejected as exc:
            failure = f"guard: {exc.reason}"
        if failure is not None:
            action = spoken = original
        total_ms = round((self._clock() - started) * 1000.0, 1)
        t = reply.timings if reply is not None else {}
        timings = DirectorTimings(
            total_ms,
            _ms(t.get("prompt_ms")),
            _ms(t.get("predicted_ms")),
            _count(t.get("prompt_n")),
            _count(t.get("cache_n")),
            _count(t.get("predicted_n")),
            described.ms,
        )
        return DirectorResult(
            mode=mode,
            original_text=original,
            prompt=compose_prompt(appearance, spoken),
            enhanced=failure is None,
            diagnostic=ENHANCEMENT_FAILED if failure is not None else None,
            failure_reason=failure,
            source=source,
            timings=timings,
            server_pid=reply.pid if reply is not None else None,
            action=action,
            appearance=appearance or None,
            appearance_origin=origin if appearance else None,
            appearance_failure=described.failure,
            appearance_prompt_sha256=described.prompt_sha256,
            appearance_references=described.references if appearance else None,
            reference_descriptions=described.descriptions,
            lighting_requested=lighting_requested,
            appearance_people=people if appearance else None,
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
