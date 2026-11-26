"""How served files may be cached by the browser (post-S13 MC1); stdlib only.

**The rule.** A response marked ``immutable`` (:data:`IMMUTABLE`: the browser keeps it a year and never asks again) has a
URL that names exactly its bytes on this origin: the URL carries the first :data:`TAG_CHARS` hex digits of the bytes'
SHA-256 (:func:`tag`), and the server serves that URL only while the bytes it holds there have that hash. So a URL stays
unique when the database and the media are reset, when ``IATDN_STATE_ROOT`` changes and across installs: ids such as
``e0001-r000001-opening`` (unique only within one database and media tree, ``persistence/recovery.py``) or a LoRA's
``<name>-<4 hex>`` may come back with other bytes, a content tag does not. A response whose URL does not carry its
bytes' tag is :data:`REVALIDATE` (``no-cache``: the browser may keep it, but asks with its ``ETag`` every time and gets
``304 Not Modified`` while it is unchanged).

BLEED1 found the defect this replaces: ``/media/<id>/<file>`` was immutable while its id restarts at ``e0001`` after a
reset, so Edge played its cached copy of an earlier state's segment under the new state's URL. The media URL therefore
changed shape (``/media/<id>/<tag>/<file>``): the page never asks for an old-shape URL again, so the year-long entries
a browser already holds under the old shape are never used.
"""

from __future__ import annotations

import hashlib
import os
import re
import threading
from collections import OrderedDict
from pathlib import Path

TAG_CHARS = 16  # 64 bits of the SHA-256: the URL's content tag
IMMUTABLE = "private, max-age=31536000, immutable"
REVALIDATE = "no-cache"
VERSION_PARAM = "v"  # the content tag of a route whose path has no place for it: ``?v=<tag>``

_SHA_RE = re.compile(r"^[0-9a-f]{64}$")
_TAG_RE = re.compile(rf"^[0-9a-f]{{{TAG_CHARS}}}$")
_BLOCK = 1 << 20


def tag(sha256: str) -> str:
    """The content tag of the bytes whose SHA-256 (hex) is ``sha256``."""
    if not isinstance(sha256, str) or not _SHA_RE.match(sha256):
        raise ValueError("a content tag is made from a SHA-256 hex digest")
    return sha256[:TAG_CHARS]


def is_tag(value: str | None) -> bool:
    return isinstance(value, str) and bool(_TAG_RE.match(value))


def names(value: str | None, sha256: str) -> bool:
    """Whether the content tag ``value`` names the bytes whose SHA-256 is ``sha256``."""
    return is_tag(value) and isinstance(sha256, str) and sha256 == sha256.lower() and sha256.startswith(value)


def versioned(url: str, sha256: str) -> str:
    """``url`` with the content tag of its bytes as its query (``?v=<tag>``)."""
    return f"{url}?{VERSION_PARAM}={tag(sha256)}"


def headers(etag: str, *, immutable: bool) -> dict[str, str]:
    """The caching headers of a served file: immutable only when its URL carried its content tag."""
    return {"ETag": etag, "Cache-Control": IMMUTABLE if immutable else REVALIDATE, "X-Content-Type-Options": "nosniff"}


def not_modified(if_none_match: str | None, etag: str) -> bool:
    """Whether a request's ``If-None-Match`` already names ``etag`` (or ``*``)."""
    if if_none_match is None:
        return False
    tags = {t.strip().removeprefix("W/") for t in if_none_match.split(",")}
    return etag in tags or "*" in tags


def sha256_file(path: Path) -> str | None:
    """The SHA-256 of the file at ``path`` (None when it cannot be read)."""
    digest = hashlib.sha256()
    try:
        with open(path, "rb") as handle:
            for block in iter(lambda: handle.read(_BLOCK), b""):
                digest.update(block)
    except OSError:
        return None
    return digest.hexdigest()


class FileDigests:
    """SHA-256 of files whose records keep no hash (a LoRA's training samples), for the URLs a view hands out: read
    once per ``(path, file id, size, mtime, ctime)``, bounded. Only for building URLs: a route serving such a file under
    its tag hashes what it serves (:func:`sha256_file`), so a stale entry can only make a URL miss (404), never put
    other bytes under a tag."""

    def __init__(self, capacity: int = 256) -> None:
        self._capacity = capacity
        self._lock = threading.Lock()
        self._entries: OrderedDict[tuple[str, int, int], str] = OrderedDict()

    def sha256(self, path: Path) -> str | None:
        """The file's SHA-256, or None when it cannot be read."""
        try:
            stat = os.stat(path)
        except OSError:
            return None
        key = (os.path.normcase(os.path.abspath(path)), stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        with self._lock:
            found = self._entries.get(key)
            if found is not None:
                self._entries.move_to_end(key)
                return found
        value = sha256_file(path)
        if value is None:
            return None
        with self._lock:
            self._entries[key] = value
            while len(self._entries) > self._capacity:
                self._entries.popitem(last=False)
        return value
