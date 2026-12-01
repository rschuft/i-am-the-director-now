"""Split a direction into its beats: one text-only request to the CPU director.

A direction such as "she stands, walks to the window, then waves" asks for several actions in order. Each one becomes
a PART: its own segment, with its own length (``recipe.LENGTH_*``), directed and rendered after the one before it.

* **Request.** The system turn is the shipped split request (``config/director.split.default.md``, not editable; its
  SHA-256 is recorded per direction as the ``direction_split`` prompt); the user turn is the direction, labelled as the
  user's exact words. No image (the beats come from the words alone, so the split can run while an earlier part is
  still rendering), the director's own sampling, a small token budget.
* **Parse.** One beat per line, ``1.``/``1)``/``-``/``*`` markers stripped. Output that is empty, looks like JSON or
  markup, or is a refusal is a failed split: the direction stays whole (one part, exactly as it always was) and the
  record says why. More than :data:`MAX_DIRECTION_PARTS` beats: the extra ones join the last part, so no requested
  action is dropped.
* **Limit.** :data:`MAX_DIRECTION_PARTS` = 4: a direction of four beats is at most 80 s of video (four renders queued
  behind each other, each a few tens of seconds of GPU time), more than a typed direction usually asks for; a longer
  plan is better typed as further directions, which the user can still steer (a new direction supersedes every part
  that has not started).
"""

from __future__ import annotations

import hashlib
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from i_am_the_director_now import page_errors

MAX_DIRECTION_PARTS = 4
SPLIT_PROMPT_FILE = "director.split.default.md"  # under config/
SPLIT_USER_LABEL = "Direction (the user's exact words)"
SPLIT_MAX_TOKENS = 200
SPLIT_TIMEOUT_S = 30.0
MAX_BEAT_CHARS = 600

_MARKER_RE = re.compile(r"^\s*(?:(?:beat|part|step)\s*)?(?:\d{1,2}\s*[.):\-]|[-*•])\s*", re.IGNORECASE)
_THOUGHT_RE = re.compile(r"<\|channel>.*?<channel\|>|<think>.*?</think>|<thinking>.*?</thinking>", re.DOTALL | re.I)
_REFUSAL_RE = re.compile(r"^(?:i'?m sorry|sorry,|i cannot|i can'?t|as an ai|i am unable|i'?m unable)\b", re.I)
_HEADING_RE = re.compile(r"^(?:#+\s|beats?\s*:?\s*$|here (?:are|is)\b|output\s*:?\s*$)", re.I)


class SplitRejected(ValueError):
    """The director's output is not a usable list of beats."""


def split_prompt_path(config_dir_or_repo: Path) -> Path:
    path = Path(config_dir_or_repo)
    return path / SPLIT_PROMPT_FILE if path.name == "config" else path / "config" / SPLIT_PROMPT_FILE


@dataclass(frozen=True)
class SplitRequest:
    """The shipped split request (text and SHA-256)."""

    text: str
    sha256: str

    @classmethod
    def load(cls, path: Path) -> SplitRequest:
        text = Path(path).read_text(encoding="utf-8").replace("\r\n", "\n").strip()
        if not text:
            raise ValueError(f"the split request {path} is empty")
        return cls(text, hashlib.sha256(text.encode("utf-8")).hexdigest())


def split_messages(request_text: str, direction: str, length: str | None = None) -> list[dict[str, Any]]:
    """System turn (the split request; W38: then the shot's length, ``length``) before one text-only user turn (the
    direction)."""
    return [
        {"role": "system", "content": request_text if length is None else f"{request_text}\n\n{length}"},
        {"role": "user", "content": f"{SPLIT_USER_LABEL}: {direction}"},
    ]


def parse_beats(content: str, direction: str) -> tuple[str, ...]:
    """The beats in ``content`` (raises :class:`SplitRejected`); one beat when the direction is not split."""
    text = _THOUGHT_RE.sub("", content or "").strip()
    if text.startswith("```"):
        text = text.strip("`").split("\n", 1)[-1]
    if not text:
        raise SplitRejected("empty output")
    if text[:1] in "[{" or "<" in text and ">" in text:
        raise SplitRejected("json or markup output")
    if _REFUSAL_RE.match(text):
        raise SplitRejected("refusal")
    beats: list[str] = []
    for raw in text.splitlines():
        line = raw.strip().strip('"').strip()
        if not line or _HEADING_RE.match(line):
            continue
        line = _MARKER_RE.sub("", line).strip().strip('"').strip()
        if not line:
            continue
        if len(line) > MAX_BEAT_CHARS:
            raise SplitRejected("a beat is too long")
        beats.append(line)
    if not beats:
        raise SplitRejected("no beat")
    if len(beats) == 1:
        return (direction,)  # one action: the direction stays as typed
    return tuple(beats)


def merge_beats(beats: tuple[str, ...], limit: int = MAX_DIRECTION_PARTS) -> tuple[tuple[str, ...], int]:
    """At most ``limit`` beats: the extra ones join the last (", then "). Returns (beats, how many were merged)."""
    if len(beats) <= limit:
        return beats, 0
    kept = (*beats[: limit - 1], ", then ".join(b.rstrip(".") for b in beats[limit - 1:]) + ".")
    return kept, len(beats) - limit


@dataclass(frozen=True)
class SplitResult:
    """A direction's beats (one beat: not split), or why the split failed (the direction stays whole)."""

    beats: tuple[str, ...]
    failure: str | None
    ms: float
    director_id: str
    prompt_sha256: str | None
    raw_count: int = 1  # beats the director wrote, before the limit
    merged: int = 0  # beats joined into the last part (over the limit)

    def record(self) -> dict[str, Any]:
        """The ``split`` record of the direction's first part (no user text: the beats are the parts' own words)."""
        return {"ms": round(self.ms, 1), "director_id": self.director_id, "prompt_sha256": self.prompt_sha256,
                "failure": self.failure, "beats": self.raw_count, "merged": self.merged}  # fmt: skip


def split_with(transport: Any, director_id: str, request: SplitRequest, direction: str, *,
               build_payload: Any, timeout_s: float = SPLIT_TIMEOUT_S, clock: Any = time.perf_counter,
               errors: tuple[type[BaseException], ...] = (), length: str | None = None) -> SplitResult:  # fmt: skip
    """One split request through the director's chat ``transport``; a failure leaves the direction whole. ``length``:
    how long one shot can be (W38: :meth:`~.director.ShotLength.text`, context)."""
    started = clock()
    try:
        payload = build_payload(director_id, split_messages(request.text, direction, length), SPLIT_MAX_TOKENS)
        reply = transport.chat(payload, timeout_s)
        if getattr(reply, "finish_reason", None) == "length":
            raise SplitRejected("the output was cut off")
        beats = parse_beats(reply.content, direction)
        kept, merged = merge_beats(beats)
        return SplitResult(kept, None, (clock() - started) * 1000.0, director_id, request.sha256, len(beats), merged)
    except SplitRejected as exc:
        failure = f"guard: {exc}"
    except errors as exc:  # the director's own request errors (timeout, server error)
        failure = page_errors.recorded(exc)[:300]
    return SplitResult((direction,), failure, (clock() - started) * 1000.0, director_id, request.sha256)
