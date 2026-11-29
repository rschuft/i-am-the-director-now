"""Suggest the movement between two pictures (post-S13 W42): one request to the CPU director, a suggestion only.

A storyboard beat ends on a keyframe the Owner made; W41b measured that the render moves toward a keyframe only as far
as the words ask for movement, and that the small director does not read movement off two pictures by itself when it
writes a prompt. "Suggest the movement" is therefore an explicit request the Owner asks for while drafting a beat: the
director proposes movement words from the previous keyframe (or the start) to this beat's keyframe, and the Owner edits
or accepts them. It never runs by itself and never changes a beat on its own.

* **Request.** The system turn is the shipped request (``config/director.movement.default.md``, not editable; its
  SHA-256 is in the result); the user turn is the two pictures, the start first, then a one-line task. The director's
  own sampling, a small token budget, the background slot (it waits behind the scene's own director requests).
* **Guard.** The director's output guard (``guard_output``): an empty, markup or refusal reply is a failure, and the
  page says so (nothing is suggested).
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MOVEMENT_PROMPT_FILE = "director.movement.default.md"  # under config/
MOVEMENT_USER_TEXT = ("The first image is where the shot starts; the second image is its last frame. Write the "
                      "movement that leads from the first to the second.")  # fmt: skip
MOVEMENT_MAX_TOKENS = 220
MOVEMENT_MAX_CHARS = 600
MOVEMENT_TIMEOUT_S = 90.0


@dataclass(frozen=True)
class MovementRequest:
    """The shipped movement request (text and SHA-256)."""

    text: str
    sha256: str

    @classmethod
    def load(cls, path: Path) -> MovementRequest:
        text = Path(path).read_text(encoding="utf-8").replace("\r\n", "\n").strip()
        if not text:
            raise ValueError(f"the movement request {path} is empty")
        return cls(text, hashlib.sha256(text.encode("utf-8")).hexdigest())


@dataclass(frozen=True)
class MovementResult:
    """The suggested movement words (``text``) or why none (``failure``)."""

    text: str | None
    failure: str | None
    ms: float
    director_id: str
    prompt_sha256: str | None


def movement_messages(request_text: str, start_url: str, end_url: str) -> list[dict[str, Any]]:
    return [
        {"role": "system", "content": request_text},
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": start_url}},
                                     {"type": "image_url", "image_url": {"url": end_url}},
                                     {"type": "text", "text": MOVEMENT_USER_TEXT}]},
    ]  # fmt: skip


def suggest_with(transport: Any, director_id: str, request: MovementRequest | None, start: Path, end: Path, *,
                 build_payload: Any, image_url: Any, guard: Any, timeout_s: float = MOVEMENT_TIMEOUT_S,
                 clock: Any = time.perf_counter, errors: tuple[type[BaseException], ...] = ()) -> MovementResult:  # fmt: skip
    """One movement request through the director's chat ``transport`` (``image_url(path)``: a picture's data URL;
    ``guard(content, finish_reason, max_chars)``: the director's output guard)."""
    started = clock()
    if request is None:
        return MovementResult(None, "this director has no movement request", 0.0, director_id, None)
    try:
        messages = movement_messages(request.text, image_url(Path(start)), image_url(Path(end)))
        reply = transport.chat(build_payload(director_id, messages, MOVEMENT_MAX_TOKENS), timeout_s)
        text = guard(reply.content, getattr(reply, "finish_reason", None), MOVEMENT_MAX_CHARS)
        return MovementResult(text, None, round((clock() - started) * 1000.0, 1), director_id, request.sha256)
    except errors as exc:  # the director's own errors (input, timeout, server, guard)
        reason = getattr(exc, "reason", None)
        failure = f"guard: {reason}" if reason else f"{type(exc).__name__}: {exc}"[:300]
    return MovementResult(None, failure, round((clock() - started) * 1000.0, 1), director_id, request.sha256)
