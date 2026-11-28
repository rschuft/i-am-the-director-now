"""The user's typed words as they are sent on (W20): the one place a direction of several lines is shaped.

The direction box takes several lines (a camera move or a cast change adds its sentence on its own line). The record
always keeps the words exactly as sent, line breaks included. With the director on they reach the director verbatim,
line breaks kept: they are the user's words. Words that go straight to LTX (the director off, or the director's
literal fallback) become one paragraph, as the LTX-2.5 guide asks: the lines joined on single spaces, a period added
only to a line that runs into the next one without sentence punctuation. Nothing else is rewritten, and text of one
line is sent exactly as typed.
"""

from __future__ import annotations

import re

# A line that already ends a sentence or a clause (its closing quotes or brackets after it).
_ENDED = re.compile(r"[.!?…,;:。！？][\"'”’»)\]]*$")


def as_sent(text: str, *, director: bool) -> str:
    """``text`` as it goes on: to the director (``director``) verbatim; to LTX as one paragraph when it has lines."""
    lines = text.splitlines()
    if director or "".join(lines) == text:  # the director's input, or text of one line: exactly as typed
        return text
    kept = [line.strip() for line in lines if line.strip()]
    return " ".join(line if n == len(kept) - 1 or _ENDED.search(line) else f"{line}." for n, line in enumerate(kept))
