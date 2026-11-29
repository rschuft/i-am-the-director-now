"""The end of a storyboard beat in words (post-S13 W44): one request to the CPU director, for the beat's end picture.

The Owner, 2026-11-29: "The language model can probably help translate from an intended video beat to the final frame
prompt for the image model." In the storyboard the user writes one thing per beat: what happens (the movement, which
the video model gets). The image model makes the beat's end picture by editing the picture the beat starts from
(``imagegen/still.py`` ``KEYFRAME_PROMPT``, whose ``{end}`` asks for the end state, not the movement). This request
turns the beat's words, read against its starting picture, into that end state: the moment the beat ends on (who is
where, pose, facing, expression, framing). The page shows it ("Ends on: ..."), the user can edit it, and the movement
words still go to the video model unchanged.

* **Request.** The system turn is the shipped request (``config/director.endframe.default.md``, not editable; guidance
  only: no word lists, no examples); the user turn is the starting picture, then the words (and the scene's description
  when the scene has one). The director's own sampling, a small token budget, the background slot (it waits behind the
  scene's own director requests).
* **Guard.** The director's output guard (``guard_output``): an empty, markup or refusal reply is a failure; the
  runtime then makes the picture from the words themselves and the card says so.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ENDFRAME_PROMPT_FILE = "director.endframe.default.md"  # under config/
ENDFRAME_TASK = "Describe the last moment of this shot as a still picture."
ENDFRAME_MAX_TOKENS = 160
ENDFRAME_MAX_CHARS = 450  # below the image edit's description bound (runtime_keyframes MAX_DESCRIPTION_CHARS 500)
ENDFRAME_TIMEOUT_S = 90.0


@dataclass(frozen=True)
class EndFrameRequest:
    """The shipped end-frame request (text and SHA-256)."""

    text: str
    sha256: str

    @classmethod
    def load(cls, path: Path) -> EndFrameRequest:
        text = Path(path).read_text(encoding="utf-8").replace("\r\n", "\n").strip()
        if not text:
            raise ValueError(f"the end-frame request {path} is empty")
        return cls(text, hashlib.sha256(text.encode("utf-8")).hexdigest())


@dataclass(frozen=True)
class EndFrameResult:
    """The beat's end in words (``text``) or why none (``failure``)."""

    text: str | None
    failure: str | None
    ms: float
    director_id: str
    prompt_sha256: str | None


def endframe_user_text(words: str, scene: str | None = None) -> str:
    parts = [f"What happens during the shot: {words}"]
    if scene:
        parts.append(f"The scene so far: {scene}")
    parts.append(ENDFRAME_TASK)
    return "\n\n".join(parts)


def endframe_messages(request_text: str, start_url: str, words: str, scene: str | None = None) -> list[dict[str, Any]]:
    return [
        {"role": "system", "content": request_text},
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": start_url}},
                                     {"type": "text", "text": endframe_user_text(words, scene)}]},
    ]  # fmt: skip


def describe_with(transport: Any, director_id: str, request: EndFrameRequest | None, start: Path, words: str, *,
                  build_payload: Any, image_url: Any, guard: Any, scene: str | None = None,
                  timeout_s: float = ENDFRAME_TIMEOUT_S, clock: Any = time.perf_counter,
                  errors: tuple[type[BaseException], ...] = ()) -> EndFrameResult:  # fmt: skip
    """One end-frame request through the director's chat ``transport`` (``image_url(path)``: a picture's data URL;
    ``guard(content, finish_reason, max_chars)``: the director's output guard)."""
    started = clock()
    if request is None:
        return EndFrameResult(None, "this director has no end-frame request", 0.0, director_id, None)
    try:
        messages = endframe_messages(request.text, image_url(Path(start)), words, scene)
        reply = transport.chat(build_payload(director_id, messages, ENDFRAME_MAX_TOKENS), timeout_s)
        text = guard(reply.content, getattr(reply, "finish_reason", None), ENDFRAME_MAX_CHARS)
        return EndFrameResult(text, None, round((clock() - started) * 1000.0, 1), director_id, request.sha256)
    except errors as exc:  # the director's own errors (input, timeout, server, guard)
        reason = getattr(exc, "reason", None)
        failure = f"guard: {reason}" if reason else f"{type(exc).__name__}: {exc}"[:300]
    return EndFrameResult(None, failure, round((clock() - started) * 1000.0, 1), director_id, request.sha256)
