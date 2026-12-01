"""Paths made from a name the app did not choose itself: one a request sends, or one read from a file.

Every check decides from the text alone, before anything opens, lists or stats the path. None looks for links: only
someone who can already write to the app's own folders can put one there. Stdlib only."""

from __future__ import annotations

import os
import unicodedata
from pathlib import Path

_RESERVED = frozenset('/\\:*?"<>|')  # ":" names a drive or an alternate data stream
_DEVICES = frozenset({"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$",
                      *(f"{port}{n}" for port in ("COM", "LPT") for n in "123456789¹²³")})  # fmt: skip


def plain_name(name: object) -> bool:
    """Whether ``name`` names one entry of a folder and Windows opens it as it is written: no separator, drive, stream
    or wildcard, no control character, no dot or space at its end (Windows drops them; ``.`` and ``..`` too) and not a
    device, with an extension or without."""
    if not isinstance(name, str) or not name or name[-1] in ". ":
        return False
    if any(c in _RESERVED or unicodedata.category(c) == "Cc" for c in name):
        return False
    return name.partition(".")[0].rstrip(" ").upper() not in _DEVICES


def contained(folder: str | os.PathLike[str], path: str | os.PathLike[str]) -> Path | None:
    """``path`` as Windows would open it, or None unless that is strictly inside ``folder``."""
    base = os.path.join(os.path.abspath(folder), "")  # with its separator: never a folder whose name only starts alike
    full = os.path.abspath(path)
    if not full.startswith(base):
        return None
    return Path(full)


def inside(folder: str | os.PathLike[str], *names: object) -> Path | None:
    """The path of ``names`` (one for each level) under ``folder``, or None unless each is a :func:`plain_name` and the
    whole path is strictly inside ``folder``."""
    if not names or not all(plain_name(name) for name in names):
        return None
    return contained(folder, os.path.join(folder, *(str(name) for name in names)))
