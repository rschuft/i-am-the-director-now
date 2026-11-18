"""Browser playback lease intents (S07 seam; S12 enforces them during cleanup).

The browser reports the media it holds (``POST /api/playback``): a *heartbeat* renews a
lease on each named media id for ``ttl_s``; a *release* drops it. Both are idempotent.
Leases are held per ``holder`` (one id per browser tab/player) and expire on their own when
heartbeats stop, so a closed tab never pins media forever.

This module only records intent. Nothing deletes media yet; S12's lease-aware cleanup asks
:meth:`LeaseBook.leased` before retiring a file. State is in memory: a restarted app has no
browser leases until the next heartbeat, which S12 reconciliation accounts for.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass

DEFAULT_TTL_S = 30.0
MAX_TTL_S = 300.0
MAX_HOLDERS = 64
MAX_MEDIA_PER_HOLDER = 32


@dataclass(frozen=True)
class Lease:
    holder: str
    media_id: str
    deadline: float


class LeaseBook:
    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._leases: dict[str, dict[str, float]] = {}  # holder -> media id -> deadline

    def heartbeat(self, holder: str, media_ids: Iterable[str], ttl_s: float = DEFAULT_TTL_S) -> list[Lease]:
        """Renew ``holder``'s leases on ``media_ids`` (added to any it already holds)."""
        ttl_s = min(max(float(ttl_s), 1.0), MAX_TTL_S)
        with self._lock:
            now = self._clock()
            self._expire(now)
            held = self._leases.get(holder)
            if held is None:
                if len(self._leases) >= MAX_HOLDERS:
                    raise ValueError(f"more than {MAX_HOLDERS} playback holders")
                held = self._leases[holder] = {}
            ids = list(dict.fromkeys(media_ids))
            if len(set(held) | set(ids)) > MAX_MEDIA_PER_HOLDER:
                raise ValueError(f"a holder may lease at most {MAX_MEDIA_PER_HOLDER} media files")
            for media_id in ids:
                held[media_id] = now + ttl_s
            return self._view(holder)

    def release(self, holder: str, media_ids: Iterable[str] | None = None) -> list[Lease]:
        """Drop ``holder``'s leases on ``media_ids`` (all of them when ``None``)."""
        with self._lock:
            self._expire(self._clock())
            held = self._leases.get(holder, {})
            for media_id in list(held) if media_ids is None else media_ids:
                held.pop(media_id, None)
            if not held:
                self._leases.pop(holder, None)
            return self._view(holder)

    def leased(self) -> set[str]:
        """Every media id some holder still leases (S12 never retires these)."""
        with self._lock:
            self._expire(self._clock())
            return {media_id for held in self._leases.values() for media_id in held}

    def _view(self, holder: str) -> list[Lease]:
        held = self._leases.get(holder, {})
        return [Lease(holder, media_id, deadline) for media_id, deadline in sorted(held.items())]

    def _expire(self, now: float) -> None:
        for holder in list(self._leases):
            held = self._leases[holder]
            for media_id in [m for m, deadline in held.items() if deadline <= now]:
                del held[media_id]
            if not held:
                del self._leases[holder]
