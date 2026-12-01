"""An editable built-in prompt and its SHA-256 revisions (the director system prompt and others).

Each prompt has a shipped default that stays in the repository (``config/director.system.default.md``
for the director system prompt; a text constant for the others, see :mod:`.prompts`) and an
optional user EDIT, an ignored file under ``.local/config/``. Without that file the prompt is
*unedited* and follows the shipped default automatically, so a new default ships with an update
(before it the loader wrote a full copy on first use, which then hid every later
default). Every :meth:`PromptLoader.current` call re-reads the edit, so a change applies to the
next request only, never to one already in flight (requests carry the revision SHA they were
issued with and the loader serves that exact text).

* no edit file (never edited, deleted, or restored) -> the shipped default;
* an edit file whose text equals the default (the old first-use copy, or a save of the default
  text) is not an edit: it is removed when the loader starts (:meth:`PromptLoader.adopt_unedited`)
  and never written by :meth:`PromptLoader.save`;
* invalid edit (unreadable, empty, oversized, control characters, chat-template special
  tokens or role tags) -> reject it and keep serving the last-known-good revision;
* an OUTDATED edit: a prompt whose reply the application parses names the labels of its reply form
  (``required``, W22: the director system prompt's ``Changes:`` / ``People:`` / ``Place:`` / ``Prompt:``); an
  edit without them was written for an earlier form and cannot produce the reply, so the shipped default is
  served instead. The edit file is kept exactly as it is (never removed or rewritten by the loader):
  :attr:`PromptLoader.outdated` says so and :meth:`PromptLoader.outdated_text` returns it, until the user saves
  a new edit or restores the default. A new edit without the labels is refused;
* the revision is the SHA-256 of the normalized prompt text actually sent to the model
  (UTF-8, LF line endings, surrounding whitespace stripped).
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import tempfile
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

from i_am_the_director_now.domain.user_error import UserError

_log = logging.getLogger("i_am_the_director_now.prompts")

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


class PromptRejected(UserError, ValueError):
    """A proposed edit is not a usable prompt (nothing was changed)."""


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


def validate_prompt(text: str, max_chars: int = MAX_PROMPT_CHARS) -> str | None:
    """Return a rejection reason for a normalized prompt, or ``None`` when acceptable."""
    if not text:
        return "empty"
    if len(text) > max_chars:
        return f"longer than {max_chars} characters"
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
    """One editable prompt: the shipped default (a tracked file, or text) and its optional edit file.

    ``default`` is the tracked default file (a :class:`~pathlib.Path`) or the default text itself;
    ``active_path`` is the edit file (``None``: not editable, always the default). The loader
    removes an edit file that only repeats the default when it is created (:meth:`adopt_unedited`).
    """

    def __init__(
        self,
        default: Path | str,
        active_path: Path | None,
        *,
        max_chars: int = MAX_PROMPT_CHARS,
        adopt: bool = True,
        required: tuple[str, ...] = (),
    ) -> None:
        self._active_path = active_path
        self.max_chars = max_chars
        self.required = required  # the reply form's labels an edit must name (empty: any valid text)
        self.outdated = False  # the edit file lacks them: the default is served and the file is kept
        self._lock = threading.Lock()
        self._revisions: OrderedDict[str, PromptRevision] = OrderedDict()
        self._last_good: PromptRevision | None = None
        self.last_error: str | None = None

        if isinstance(default, Path):
            source = default
            try:
                default_text = normalize_prompt(default.read_bytes().decode("utf-8"))
            except UnicodeDecodeError as exc:
                raise PromptError(f"{default} is not UTF-8: {exc}") from None
        else:
            source = Path("<built-in>")
            default_text = normalize_prompt(default)
        reason = validate_prompt(default_text, max_chars) or self._missing(default_text)
        if reason:
            raise PromptError(f"{source} is invalid: {reason}")
        self._default = PromptRevision(default_text, prompt_sha256(default_text), source, True)
        self.adopted: bool = self.adopt_unedited() if adopt else False

    @property
    def active_path(self) -> Path | None:
        return self._active_path

    @property
    def default(self) -> PromptRevision:
        return self._default

    @property
    def edited(self) -> bool:
        """Whether an edit file exists (an invalid one included: it is what the user wrote)."""
        return self._active_path is not None and self._active_path.is_file()

    def adopt_unedited(self) -> bool:
        """Remove an edit file whose text is exactly the default; return whether one was removed.

        The pre-D-ui loader wrote the default as a full copy on first use; such a copy (byte for
        byte, or after CRLF/whitespace normalization) is no edit, and keeping it would pin today's
        default forever. A file that differs in any character is kept untouched.
        """
        path = self._active_path
        if path is None:
            return False
        with self._lock:
            try:
                text = normalize_prompt(path.read_bytes().decode("utf-8"))
            except (OSError, UnicodeDecodeError):
                return False  # missing (nothing to adopt) or unreadable (current() reports it)
            if text != self._default.text:
                return False
            try:
                path.unlink()
            except OSError:
                return False
            return True

    def _missing(self, text: str) -> str | None:
        """Why ``text`` cannot produce the reply (the labels of the reply form it does not name), or ``None``."""
        folded = text.casefold()
        missing = [label for label in self.required if label.casefold() not in folded]
        return f"it does not name the reply form's {', '.join(missing)}" if missing else None

    def current(self) -> PromptRevision:
        """The prompt in effect: the edit if present and valid, last-known-good if it is invalid,
        the shipped default if it is outdated (:attr:`outdated`) or absent."""
        with self._lock:
            self.outdated = False
            if self._active_path is None or not self._active_path.is_file():
                revision = self._default
                self.last_error = None
                self._last_good = None
            else:
                revision = self._read_active()
                if revision is None:
                    revision = self._last_good or self._default
                else:
                    self.last_error = None
                    self._last_good = revision
            self._remember(revision)
            return revision

    def check(self, raw: str) -> str:
        """The normalized text of a proposed edit, or :class:`PromptRejected` with the reason."""
        if not isinstance(raw, str):
            raise PromptRejected("the prompt must be text")
        text = normalize_prompt(raw)
        reason = validate_prompt(text, self.max_chars)
        if reason:
            raise PromptRejected("the prompt is empty" if reason == "empty" else f"the prompt is invalid: {reason}")
        missing = self._missing(text)
        if missing:
            raise PromptRejected(f"the prompt must keep its reply form: {missing} (the application reads the reply "
                                 "by these labels)")  # fmt: skip
        return text

    def outdated_text(self) -> str | None:
        """The kept text of an outdated edit (``None``: the edit is not outdated, or there is none)."""
        self.current()
        if not self.outdated or self._active_path is None:
            return None
        try:
            return normalize_prompt(self._active_path.read_bytes().decode("utf-8"))
        except (OSError, UnicodeDecodeError):
            return None

    def save(self, raw: str) -> PromptRevision:
        """Store an edit (atomically); the default's own text removes the edit instead."""
        if self._active_path is None:
            raise PromptRejected("this prompt cannot be edited")
        text = self.check(raw)
        with self._lock:
            if text == self._default.text:
                self._active_path.unlink(missing_ok=True)
            else:
                _atomic_write(self._active_path, (text + "\n").encode("utf-8"))
        return self.current()

    def restore(self) -> PromptRevision:
        """Remove the edit: the prompt follows the shipped default again."""
        if self._active_path is not None:
            with self._lock:
                self._active_path.unlink(missing_ok=True)
        return self.current()

    def revision(self, sha256: str) -> PromptRevision:
        """The exact prompt text for a revision this loader recently served."""
        with self._lock:
            found = self._revisions.get(sha256)
        if found is None:
            raise StalePromptRevision(f"director prompt revision {sha256[:12]} is not being served")
        return found

    def _read_active(self) -> PromptRevision | None:
        assert self._active_path is not None
        try:
            text = normalize_prompt(self._active_path.read_bytes().decode("utf-8"))
        except (OSError, UnicodeDecodeError) as exc:
            _log.warning("%s not read: %s: %s", self._active_path.name, type(exc).__name__, exc)
            what = "it is not UTF-8 text" if isinstance(exc, UnicodeDecodeError) else "save it here again"
            self.last_error = f"cannot read {self._active_path.name}: {what}"
            return None
        reason = validate_prompt(text, self.max_chars)
        if reason:
            self.last_error = f"rejected edit of {self._active_path.name}: {reason}"
            return None
        if self._missing(text):
            self.outdated, self.last_error, self._last_good = True, None, None
            return self._default
        sha = prompt_sha256(text)
        return PromptRevision(text, sha, self._active_path, sha == self._default.sha256)

    def _remember(self, revision: PromptRevision) -> None:
        self._revisions[revision.sha256] = revision
        self._revisions.move_to_end(revision.sha256)
        while len(self._revisions) > _KEPT_REVISIONS:
            self._revisions.popitem(last=False)
