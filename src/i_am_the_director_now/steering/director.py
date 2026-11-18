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
user's words second. No tools, no JSON mode, no thinking turn.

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
from i_am_the_director_now.steering.prompt_loader import SPECIAL_TOKEN_RE, PromptLoader
from i_am_the_director_now.steering.scene_context import SceneContext

MODE_OPENING = "seeded_opening"
MODE_CONTINUATION = "continuation"
ENHANCEMENT_FAILED = "enhancement_failed"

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


@dataclass(frozen=True)
class AnchorRef:
    """The committed boundary frame the next scene continues from."""

    anchor_id: str
    path: Path
    revision: int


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


@dataclass(frozen=True)
class DirectorResult:
    mode: str
    original_text: str  # the user's words, verbatim and never rewritten
    prompt: str  # expanded prompt, or the literal user text on fallback
    enhanced: bool
    diagnostic: str | None  # ENHANCEMENT_FAILED on fallback
    failure_reason: str | None
    source: DirectorSource
    timings: DirectorTimings
    server_pid: int | None


# -- input preparation ----------------------------------------------------------------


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


def opening_task_text() -> str:
    return (
        "## Current task: opening mode\n"
        "The attached image is the uploaded image and the exact first frame of the opening scene; there is "
        "no prior scene context. Write the prompt for the opening action requested by the user's seed prompt."
    )


def continuation_task_text(context: SceneContext) -> str:
    return (
        "## Current task: continuation mode\n"
        "The attached image is the current committed visual anchor. Write the prompt for the next "
        "action beat requested by the user's direction.\n\n" + neutralize_markup(context.render())
    )


def build_messages(system_prompt: str, task_text: str, image_url: str, user_label: str, user_text: str) -> list[dict]:
    """System turn (stable prompt, then mode/context) before one image-first user turn."""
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
    r"|(?:(?:final|generation|cinematic|video|action|opening(?:[- ]scene)?|ltx)\s+)*"
    r"(?:prompt|caption|output|answer|description))(?:\*\*|__)?\s*:\s*(?:\*\*|__)?",
    re.IGNORECASE,
)
_COMMENTARY_RE = re.compile(
    r"^(?:\(?\s*)(?:\*\*)?(?:note|notes|explanation|reasoning|rationale|this prompt|this caption|i (?:have|chose|kept|"
    r"focused|added|made)|let me|feel free|hope this|alternatively)\b",
    re.IGNORECASE,
)
_REFUSAL_RE = re.compile(r"^(?:i'?m sorry|sorry,|i cannot|i can'?t|as an ai|i am unable|i'?m unable)\b", re.IGNORECASE)
_JSON_KEYS = ("prompt", "caption", "generation_prompt", "text", "output")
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


# -- director -------------------------------------------------------------------------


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
    ) -> None:
        self._transport = transport
        self._prompts = prompts
        self.bundle_id = bundle_id
        self.request_timeout_s = request_timeout_s
        self.max_output_tokens = max_output_tokens
        self._clock = clock

    def resolve_opening(
        self, image: Path, seed_prompt: str, system_prompt_sha: str, *, timeout_s: float | None = None
    ) -> DirectorResult:
        seed = _user_text(seed_prompt, "seed prompt")
        data, mime = read_image(image)
        revision = self._prompts.revision(system_prompt_sha)
        source = DirectorSource(
            "upload", str(image), hashlib.sha256(data).hexdigest(), None, None, 0, None, revision.sha256, self.bundle_id
        )  # fmt: skip
        messages = build_messages(
            revision.text, opening_task_text(), image_data_url(data, mime), "Seed prompt (the user's exact words)", seed
        )
        return self._resolve(MODE_OPENING, seed, messages, source, timeout_s)

    def resolve_direction(
        self,
        anchor: AnchorRef,
        original_instruction: str,
        context: SceneContext,
        system_prompt_sha: str,
        *,
        timeout_s: float | None = None,
    ) -> DirectorResult:
        instruction = _user_text(original_instruction, "instruction")
        data, mime = read_image(anchor.path)
        revision = self._prompts.revision(system_prompt_sha)
        source = DirectorSource(
            "anchor", str(anchor.path), hashlib.sha256(data).hexdigest(), anchor.anchor_id, anchor.revision,
            context.epoch, context.context_revision, revision.sha256, self.bundle_id,
        )  # fmt: skip
        messages = build_messages(
            revision.text,
            continuation_task_text(context),
            image_data_url(data, mime),
            "Direction (the user's exact words)",
            instruction,
        )
        return self._resolve(MODE_CONTINUATION, instruction, messages, source, timeout_s)

    def _resolve(
        self, mode: str, original: str, messages: list[dict], source: DirectorSource, timeout_s: float | None
    ) -> DirectorResult:
        payload = build_payload(self.bundle_id, messages, self.max_output_tokens)
        started = self._clock()
        reply: ChatReply | None = None
        failure: str | None = None
        prompt = original
        try:
            reply = self._transport.chat(payload, self.request_timeout_s if timeout_s is None else timeout_s)
            prompt = guard_output(reply.content, reply.finish_reason)
        except LlamaRequestTimeout:
            failure = "timeout"
        except LlamaServerError as exc:
            failure = f"server_error: {exc}"[:300]
        except GuardRejected as exc:
            failure = f"guard: {exc.reason}"
        if failure is not None:
            prompt = original
        total_ms = round((self._clock() - started) * 1000.0, 1)
        t = reply.timings if reply is not None else {}
        timings = DirectorTimings(
            total_ms,
            _ms(t.get("prompt_ms")),
            _ms(t.get("predicted_ms")),
            _count(t.get("prompt_n")),
            _count(t.get("cache_n")),
            _count(t.get("predicted_n")),
        )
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
        )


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
    **director_options: Any,
) -> DirectorService:
    """Select the director bundle (overrides read once, here), start and validate the service.

    A director override that passed its header checks must still pass the server's real
    image-grounded startup probe; if it does not, the override is rejected with that reason and
    the service starts on the verified downloaded default (the last-known-good director) instead.
    A failure of the default itself is raised. ``disabled``: override slots to ignore (``None``
    reads ``IATDN_DISABLE_OVERRIDES``).
    """
    from i_am_the_director_now.models.overrides import rejected_by_validation
    from i_am_the_director_now.models.resolver import select_bundle

    selection = select_bundle(settings, DIRECTOR_BUNDLE, disabled=disabled)
    settings.local_dir.mkdir(parents=True, exist_ok=True)
    prompts = PromptLoader(settings.default_director_prompt, settings.director_prompt_file)
    prompts.current()  # first use creates the editable copy
    exe = server_exe or resolve_llama_server(settings)
    fallback_reason = None
    try:
        server = _start_server(settings, exe, selection, threads, server_factory)
    except LlamaServerError as exc:
        if not selection.overridden:
            raise
        fallback_reason = f"the director override failed its startup validation: {exc}"[:1000]
        slots = tuple(rejected_by_validation(s, fallback_reason) if s.status == "selected" else s for s in selection.slots)
        selection = replace(select_bundle(settings, DIRECTOR_BUNDLE, use_overrides=False, disabled=disabled), slots=slots)
        server = _start_server(settings, exe, selection, threads, server_factory)
    director = Director(server, prompts, selection.bundle_id, **director_options)
    return DirectorService(server, prompts, director, selection=selection, fallback_reason=fallback_reason)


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
