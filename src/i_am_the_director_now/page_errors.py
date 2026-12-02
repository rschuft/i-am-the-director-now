"""The words the page shows for an error: one rule for every place where an error reaches it.

What the page may show of an error is data of its own, never the error's text:

* a ``UserError`` (``domain/user_error.py``) has the words it was given when it was made;
* ``page_words`` of a technical error's class: what happened in fixed words; ``None`` when there are none for it.

Every other error has nothing to show. The page then says what failed and what the user can do next, which only the
place that reports it knows (``otherwise``). The class, its message, codes, paths and tracebacks go to the log
(:func:`log_failure`), and a revision's record keeps its ``error``, which the History's Details show.

That ``error`` is text (:func:`recorded`): ``Class: message`` (the worker's own errors ``WorkerJobError: CODE:
message``, a check of the coordinator's own ``Unexpected: message``), the app's own words without a class, or
:data:`INTERRUPTED` and why. A director's failure is text of the same form. Such text has functions of its own
(:func:`stored_words`, :func:`stored_page_text`, :func:`stored_out_of_memory`), which read a record from any build by
the same rule: the message of the few user errors :func:`_classes` names is their words. A live error and stored text
never share a function: :func:`words`, :func:`page_text` and :func:`out_of_memory` read only a live error's data, and
neither kind of function shows anything of a value of the other kind."""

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
    from i_am_the_director_now.application.free_space import DiskSpaceLow

    return {c.__name__: c for c in (DirectorNotDownloaded, ProcessStuckError, HostMemoryError, client.WorkerMemoryError,
                                    client.WorkerCrashed, client.WorkerTimeout, client.WorkerUnavailable,
                                    DiskSpaceLow)}  # fmt: skip


def _says_its_words(name: str) -> bool:
    """Whether a stored error's message is its words for the user: its class ``name`` is a user error's."""
    return issubclass(_classes().get(name, BaseException), UserError)


def _said(text: str) -> str | None:
    """``text``, unless it has no words (nothing, or only punctuation)."""
    text = text.strip()
    return text if any(c.isalnum() for c in text) else None


def _shown(fixed: str | None, said: str | None, again: str) -> str | None:
    """Fixed words of what happened with ``again`` (what to do next) after them, else ``said``, words for the user
    (``_said``); None: neither says anything. Both are words already taken from an error's data or a record."""
    if fixed:
        return f"{fixed} {again}".strip()
    return None if said is None else _said(said)


# --- a live error: only its data ---------------------------------------------------------------------------------


def words(error: BaseException, again: str = "") -> str | None:
    """What the page may show of the live ``error`` (see the module), or None when it is technical or says nothing.
    ``again``: what to do next, after words that only say what happened. Anything but an error has nothing to show."""
    return _shown(getattr(error, "page_words", None), words_or_none(error), again)


def page_text(error: BaseException, otherwise: str, again: str = "") -> str:
    """What the page shows of the live ``error``: its :func:`words`, else ``otherwise`` (what failed and what to do
    next)."""
    return words(error, again) or otherwise


def out_of_memory(error: BaseException) -> bool:
    """Whether a video render ran out of the card's memory, by the worker's own code for it (the image model's failures
    never carry it)."""
    return getattr(error, "code", None) == OUT_OF_MEMORY and getattr(error, "page_words", None) is not None


def recorded(error: BaseException) -> str:
    """``error`` as a record keeps it: its class, and its words for the user or else its technical text. After a class
    whose stored message is shown (:func:`stored_words`) comes nothing but words, also when this error has none."""
    name = type(error).__name__
    said = words_or_none(error)
    if said is None and _says_its_words(name):
        return f"{name}:"
    return f"{name}: {error if said is None else said}"


def log_failure(log: logging.Logger, what: str, error: BaseException) -> None:
    """The full technical error, with its traceback unless the page shows what it says."""
    log.warning("%s: %s: %s", what, type(error).__name__, error, exc_info=None if words(error) else error)


# --- stored text: a record's error, a director's failure --------------------------------------------------------------


def _first_line(text: str) -> str:
    return next((line.strip() for line in text.splitlines() if line.strip()), "")


def _stored(text: str) -> tuple[str | None, str]:
    """A stored error's class (None: the app's own words) and what comes after it."""
    line = _first_line(text)
    found = _CLASS.match(line)
    return (None, line) if found is None else (found.group(1), line[found.end():])


def stored_words(text: str | None, again: str = "") -> str | None:
    """What the page may show of a stored error ``text`` (see the module), or None when it is technical or says nothing
    (also for anything that is not text). ``again``: what to do next, after words that only say what happened."""
    if not isinstance(text, str):
        return None
    if _first_line(text).startswith(INTERRUPTED):
        return STOPPED
    name, message = _stored(text)
    if name is None:
        return _said(message)
    if stored_out_of_memory(text):
        return f"{OUT_OF_MEMORY_WORDS} {again}".strip()
    fixed = getattr(_classes().get(name), "page_words", None)
    return _shown(fixed, message if _says_its_words(name) else None, again)


def stored_page_text(text: str | None, otherwise: str, again: str = "") -> str:
    """What the page shows of a stored error ``text``: its :func:`stored_words`, else ``otherwise``."""
    return stored_words(text, again) or otherwise


def stored_out_of_memory(text: str | None) -> bool:
    """Whether a stored error ``text`` says that a video render ran out of the card's memory, by the worker's own code
    (``WorkerJobError: OOM: ...``, or ``OOM: ...`` of an earlier build)."""
    if not isinstance(text, str):
        return False
    name, message = _stored(text)
    code = message.partition(":")[0].strip() if name == WORKER_ERROR else name
    return code == OUT_OF_MEMORY
