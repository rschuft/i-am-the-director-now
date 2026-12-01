"""The words an error has for the user: data of their own, given when the error is made.

Every exception has a text of its own (``str()``, its arguments, notes, cause and traceback), also one that nobody wrote
for the user. That text is for the log. What an answer, another error, or anything kept to be shown later says of an
error is only its :attr:`~UserError.user_words`; a technical error has none, whatever catches it. The module is in
``domain/``, which imports no other package, so that every package can use it."""

from __future__ import annotations


class UserError(Exception):
    """An error written for the user. ``words``: what the page says of it (None for a technical kind of such an error,
    which has nothing to show). ``detail``: the error's own text, for the log, where it is not the same."""

    user_words: str | None = None

    def __init__(self, words: str | None, detail: str | None = None) -> None:
        super().__init__(words if detail is None else detail)
        self.user_words = words


def words_or_none(error: BaseException) -> str | None:
    """The words ``error`` has for the user; None when it is technical, or they say nothing (no letter or digit)."""
    words = error.user_words if isinstance(error, UserError) else None
    return words if isinstance(words, str) and any(c.isalnum() for c in words) else None


def words_or_raise(error: BaseException) -> str:
    """The words ``error`` has for the user. A technical error is raised again as it is: whoever answers it says what
    failed in fixed words (``server/refusals.py``), and the log has it whole."""
    words = words_or_none(error)
    if words is None:
        raise error
    return words
