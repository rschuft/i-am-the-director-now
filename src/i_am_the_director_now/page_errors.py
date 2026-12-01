"""The words the page shows for an error: one rule for every place where an error reaches it.

What the page may show of an error is data of its own, never the error's text:

* a ``UserError`` (``domain/user_error.py``) has the words it was given when it was made;
* ``page_words`` of a technical error's class: what happened in fixed words; ``None`` when there are none for it.

Every other error has nothing to show. The page then says what failed and what the user can do next, which only the
place that reports it knows (``otherwise``). The class, its message, codes, paths and tracebacks go to the log
(:func:`log_failure`), and a revision's record keeps its ``error``, which the History's Details show.

That ``error`` is text (:func:`recorded`): ``Class: message`` (the worker's own errors ``WorkerJobError: CODE:
message``, a check of the coordinator's own ``Unexpected: message``), the app's own words without a class, or
:data:`INTERRUPTED` and why. :func:`words` and :func:`out_of_memory` take it as they take an error, so a record from
any build reads by the same rule: the message of the few user errors :func:`_classes` names is their words."""

from __future__ import annotations

import logging
import re

from i_am_the_director_now.domain.user_error import UserError, words_or_none

TRY_AGAIN = "Try again; if it fails again, restart the app."
INTERRUPTED = "interrupted"  # how a revision's error starts when the app stopped before it was finished
STOPPED = "The app stopped before it was finished."
OUT_OF_MEMORY = "OOM"  # the worker's code for it
OUT_OF_MEMORY_WORDS = "The GPU ran out of memory."
WORKER_ERROR = "WorkerJobError"

_CLASS = re.compile(r"([A-Za-z_][\w.]*):(?:\s+|$)")


def _classes() -> dict[str, type[BaseException]]:
    """The classes a stored error can name that say something about the page, by their name."""
    from i_am_the_director_now.application.runtime_ports import DirectorNotDownloaded
    from i_am_the_director_now.childproc import ProcessStuckError
    from i_am_the_director_now.host_memory import HostMemoryError
    from i_am_the_director_now.inference import client

    return {c.__name__: c for c in (DirectorNotDownloaded, ProcessStuckError, HostMemoryError, client.WorkerMemoryError,
                                    client.WorkerCrashed, client.WorkerTimeout, client.WorkerUnavailable)}  # fmt: skip


def _says_its_words(name: str) -> bool:
    """Whether a stored error's message is its words for the user: its class ``name`` is a user error's."""
    return issubclass(_classes().get(name, BaseException), UserError)


def _said(text: str) -> str | None:
    """``text``, unless it has no words (nothing, or only punctuation)."""
    text = text.strip()
    return text if any(c.isalnum() for c in text) else None


def _first_line(error: str | None) -> str:
    return next((line.strip() for line in (error or "").splitlines() if line.strip()), "")


def _stored(error: str) -> tuple[str | None, str]:
    """A stored error's class (None: the app's own words) and what comes after it."""
    line = _first_line(error)
    found = _CLASS.match(line)
    return (None, line) if found is None else (found.group(1), line[found.end():])


def words(error: BaseException | str | None, again: str = "") -> str | None:
    """What the page may show of ``error`` (see the module), or None when it is technical or says nothing. ``again``:
    what to do next, after words that only say what happened."""
    if error is None:
        return None
    if isinstance(error, BaseException):
        fixed, said = getattr(error, "page_words", None), words_or_none(error)
    elif _first_line(error).startswith(INTERRUPTED):
        return STOPPED
    else:
        name, message = _stored(error)
        if name is None:
            return _said(message)
        if out_of_memory(error):
            return f"{OUT_OF_MEMORY_WORDS} {again}".strip()
        kind = _classes().get(name)
        fixed, said = getattr(kind, "page_words", None), message if _says_its_words(name) else None
    if fixed:
        return f"{fixed} {again}".strip()
    return None if said is None else _said(said)


def recorded(error: BaseException) -> str:
    """``error`` as a record keeps it: its class, and its words for the user or else its technical text. After a class
    whose stored message is shown (:func:`words`) comes nothing but words, also when this error has none."""
    name = type(error).__name__
    said = words_or_none(error)
    if said is None and _says_its_words(name):
        return f"{name}:"
    return f"{name}: {error if said is None else said}"


def page_text(error: BaseException | str | None, otherwise: str, again: str = "") -> str:
    """What the page shows of ``error``: its :func:`words`, else ``otherwise`` (what failed and what to do next)."""
    return words(error, again) or otherwise


def out_of_memory(error: BaseException | str | None) -> bool:
    """Whether a video render ran out of the card's memory, by the worker's own code for it (the image model's failures
    never carry it)."""
    if isinstance(error, BaseException):
        return getattr(error, "code", None) == OUT_OF_MEMORY and getattr(error, "page_words", None) is not None
    name, message = _stored(error or "")
    code = message.partition(":")[0].strip() if name == WORKER_ERROR else name
    return code == OUT_OF_MEMORY


def log_failure(log: logging.Logger, what: str, error: BaseException) -> None:
    """The full technical error, with its traceback unless the page shows what it says."""
    log.warning("%s: %s: %s", what, type(error).__name__, error, exc_info=None if words(error) else error)
