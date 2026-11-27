"""Idempotent submissions: a repeated key with the same request answers as the first time."""

from __future__ import annotations

import hashlib
import re
import threading
from collections import OrderedDict
from collections.abc import Callable
from typing import Any

from fastapi import HTTPException, Request


IDEMPOTENCY_CACHE = 256
IDEMPOTENCY_HEADER = "Idempotency-Key"
_KEY_RE = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")


# --- idempotent submissions --------------------------------------------------------------


class Idempotency:
    """Replays the first successful response for a repeated ``(route, Idempotency-Key)``.

    Keyed submissions run one at a time, so two concurrent repeats cannot both create a
    revision. Failures are not stored: they changed nothing, so a retry is a fresh attempt.
    """

    def __init__(self, limit: int = IDEMPOTENCY_CACHE) -> None:
        self._lock = threading.Lock()
        self._limit = limit
        self._done: OrderedDict[tuple[str, str], tuple[str, int, dict[str, Any]]] = OrderedDict()

    def run(
        self, route: str, key: str | None, fingerprint: str, submit: Callable[[], tuple[int, dict[str, Any]]]
    ) -> tuple[int, dict[str, Any], bool]:
        if key is None:
            return (*submit(), False)
        with self._lock:
            hit = self._done.get((route, key))
            if hit is not None:
                seen, status, body = hit
                if seen != fingerprint:
                    return 422, {"detail": f"{IDEMPOTENCY_HEADER} was already used for a different request"}, False
                return status, body, True
            status, body = submit()
            if 200 <= status < 300:
                self._done[(route, key)] = (fingerprint, status, body)
                while len(self._done) > self._limit:
                    self._done.popitem(last=False)
            return status, body, False


def _idempotency_key(request: Request) -> str | None:
    key = request.headers.get(IDEMPOTENCY_HEADER)
    if key is None:
        return None
    if not _KEY_RE.match(key):
        raise HTTPException(400, f"{IDEMPOTENCY_HEADER} must be 1-128 characters of [A-Za-z0-9._:-]")
    return key


def _fingerprint(*parts: bytes) -> str:
    digest = hashlib.sha256()
    for part in parts:
        digest.update(hashlib.sha256(part).digest())
    return digest.hexdigest()
