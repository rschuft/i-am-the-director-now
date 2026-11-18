"""The editable director system prompt and its SHA-256 revisions.

``config/director.system.default.md`` (tracked) is the shipped default. On first use the
loader writes ``.local/config/director.system.md`` as a complete copy; that ignored file
is the active prompt. Every :meth:`PromptLoader.current` call re-reads it, so an edit
applies to the next director request only, never to one already in flight (requests
carry the revision SHA they were issued with and the loader serves that exact text).

* deleted active file -> restore the bundled default (a fresh full copy);
* invalid edit (unreadable, empty, oversized, control characters, chat-template special
  tokens or role tags) -> reject it and keep serving the last-known-good revision;
* the revision is the SHA-256 of the normalized prompt text actually sent to the model
  (UTF-8, LF line endings, surrounding whitespace stripped).
"""

from __future__ import annotations

import hashlib
import os
import re
import tempfile
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

MAX_PROMPT_CHARS = 12_000  # well inside the 8K-token context next to image + scene context
_KEPT_REVISIONS = 8

# Chat-template control sequences of Gemma (2/3: <start_of_turn>..., 4: <|turn>, <turn|>,
# <|image|>, <|channel>...), plus generic role/tool tags other templates use. Any of
# these in the system prompt could rewrite turn structure, so they are rejected.
SPECIAL_TOKEN_RE = re.compile(
    r"<\|[^<>\s]{0,40}>"  # <|turn>, <|image|>, <|im_start|>, <|channel>
    r"|<[^<>\s|]{1,40}\|>"  # <turn|>, <channel|>
    r"|</?(?:start_of_turn|end_of_turn|bos|eos|pad|unk|mask|start_of_image|end_of_image"
    r"|image_soft_token|start_of_audio|end_of_audio|audio_soft_token"
    r"|tool_call|tool_response|tool|think|thinking|system|user|assistant|model)>",
    re.IGNORECASE,
)
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


class PromptError(ValueError):
    """The default prompt itself is unusable (a packaging defect, not a user edit)."""


class StalePromptRevision(LookupError):
    """A request named a prompt revision that is no longer being served."""


@dataclass(frozen=True)
class PromptRevision:
    text: str
    sha256: str
    source: Path
    is_default: bool


def normalize_prompt(raw: str) -> str:
    return raw.replace("\r\n", "\n").replace("\r", "\n").strip()


def prompt_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def validate_prompt(text: str) -> str | None:
    """Return a rejection reason for a normalized prompt, or ``None`` when acceptable."""
    if not text:
        return "empty"
    if len(text) > MAX_PROMPT_CHARS:
        return f"longer than {MAX_PROMPT_CHARS} characters"
    if _CONTROL_RE.search(text):
        return "contains control characters"
    match = SPECIAL_TOKEN_RE.search(text)
    if match:
        return f"contains chat-template special token or role tag {match.group(0)!r}"
    return None


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".director-prompt-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


class PromptLoader:
    def __init__(self, default_path: Path, active_path: Path) -> None:
        self._default_path = default_path
        self._active_path = active_path
        self._lock = threading.Lock()
        self._revisions: OrderedDict[str, PromptRevision] = OrderedDict()
        self._last_good: PromptRevision | None = None
        self.last_error: str | None = None

        default_bytes = default_path.read_bytes()
        try:
            default_text = normalize_prompt(default_bytes.decode("utf-8"))
        except UnicodeDecodeError as exc:
            raise PromptError(f"{default_path} is not UTF-8: {exc}") from None
        reason = validate_prompt(default_text)
        if reason:
            raise PromptError(f"{default_path} is invalid: {reason}")
        self._default_bytes = default_bytes
        self._default = PromptRevision(default_text, prompt_sha256(default_text), default_path, True)

    @property
    def active_path(self) -> Path:
        return self._active_path

    @property
    def default(self) -> PromptRevision:
        return self._default

    def current(self) -> PromptRevision:
        """Re-read the active prompt; restore it if deleted, keep last-known-good if invalid."""
        with self._lock:
            if not self._active_path.is_file():
                _atomic_write(self._active_path, self._default_bytes)
            revision = self._read_active()
            if revision is None:
                revision = self._last_good or self._default
            else:
                self.last_error = None
                self._last_good = revision
            self._remember(revision)
            return revision

    def revision(self, sha256: str) -> PromptRevision:
        """The exact prompt text for a revision this loader recently served."""
        with self._lock:
            found = self._revisions.get(sha256)
        if found is None:
            raise StalePromptRevision(f"director prompt revision {sha256[:12]} is not being served")
        return found

    def _read_active(self) -> PromptRevision | None:
        try:
            text = normalize_prompt(self._active_path.read_bytes().decode("utf-8"))
        except (OSError, UnicodeDecodeError) as exc:
            self.last_error = f"cannot read {self._active_path.name}: {exc}"
            return None
        reason = validate_prompt(text)
        if reason:
            self.last_error = f"rejected edit of {self._active_path.name}: {reason}"
            return None
        sha = prompt_sha256(text)
        return PromptRevision(text, sha, self._active_path, sha == self._default.sha256)

    def _remember(self, revision: PromptRevision) -> None:
        self._revisions[revision.sha256] = revision
        self._revisions.move_to_end(revision.sha256)
        while len(self._revisions) > _KEPT_REVISIONS:
            self._revisions.popitem(last=False)
