"""Browser playback leases (S07 intents; durable and enforced by the S12 reclaimer).

The browser reports the media it holds (``POST /api/playback``): a *heartbeat* renews a
lease on each named media file (``<media id>/<file>``) for ``ttl_s``; a *release* drops it.
Both are idempotent. Leases are held per ``holder`` (one id per browser tab/player) and expire
on their own when heartbeats stop, so a closed tab never pins media forever.

Deadlines are wall-clock (UTC seconds) so they survive a restart: the scene runtime - the
single writer - journals each holder's leases in SQLite (:mod:`..persistence.store`) and
reloads the unexpired ones at startup, so a player that keeps running across an app restart
keeps its media. :meth:`LeaseBook.leased_assets` is what the reclaimer (:mod:`.gc`) never
retires: a lease on any file of a bundle keeps the whole bundle.
"""

from __future__ import annotations

import re
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import UTC, datetime

from i_am_the_director_now.domain.user_error import UserError

DEFAULT_TTL_S = 30.0
MAX_TTL_S = 300.0
MAX_HOLDERS = 64
MAX_MEDIA_PER_HOLDER = 32

# A normalized upload is ``<uploads root>/<upload id>.png``; the id is also its media id (S07). The one definition
# (W46b): the runtime, the media library and the routes import it from here.
UPLOAD_ID_RE = re.compile(r"^upload_[0-9a-f]{16}$")
_MEDIA_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def asset_for_media(media: str) -> str | None:
    """The asset a leased media file belongs to: ``upload:<id>`` or ``bundle:<id>``."""
    media_id, slash, file_name = media.partition("/")
    if not slash or not file_name or not _MEDIA_ID_RE.match(media_id):
        return None
    return f"upload:{media_id}" if UPLOAD_ID_RE.match(media_id) else f"bundle:{media_id}"


def iso_utc(ts: float) -> str:
    return datetime.fromtimestamp(ts, UTC).isoformat(timespec="milliseconds")


def from_iso_utc(text: str) -> float:
    return datetime.fromisoformat(text).timestamp()


class LeaseRefused(UserError, ValueError):
    """A player cannot hold more media; the message is user-facing."""


@dataclass(frozen=True)
class Lease:
    holder: str
    media_id: str
    deadline: float  # wall-clock seconds (UTC epoch)


class LeaseBook:
    def __init__(self, clock: Callable[[], float] = time.time) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._leases: dict[str, dict[str, float]] = {}  # holder -> media id -> deadline

    def now(self) -> float:
        return self._clock()

    def restore(self, leases: Iterable[Lease]) -> int:
        """Load journaled leases (startup); expired ones are dropped. Returns how many are live."""
        with self._lock:
            for lease in leases:
                self._leases.setdefault(lease.holder, {})[lease.media_id] = lease.deadline
            self._expire(self._clock())
            return sum(len(held) for held in self._leases.values())

    def heartbeat(self, holder: str, media_ids: Iterable[str], ttl_s: float = DEFAULT_TTL_S, *,
                  refuse: Callable[[str], bool] | None = None) -> list[Lease]:  # fmt: skip
        """Renew ``holder``'s leases on ``media_ids`` (added to any it already holds). ``refuse``: media the holder does
        not hold yet that is not leased now (W46b: media the reclaimer retired); what it holds is renewed."""
        ttl_s = min(max(float(ttl_s), 1.0), MAX_TTL_S)
        with self._lock:
            now = self._clock()
            self._expire(now)
            held = self._leases.get(holder)
            if held is None:
                if len(self._leases) >= MAX_HOLDERS:
                    raise LeaseRefused(f"more than {MAX_HOLDERS} playback holders")
                held = {}
            ids = [m for m in dict.fromkeys(media_ids) if m in held or refuse is None or not refuse(m)]
            if len(set(held) | set(ids)) > MAX_MEDIA_PER_HOLDER:
                raise LeaseRefused(f"a holder may lease at most {MAX_MEDIA_PER_HOLDER} media files")
            for media_id in ids:
                held[media_id] = now + ttl_s
            if held:
                self._leases[holder] = held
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
        """Every media file some holder still leases."""
        with self._lock:
            self._expire(self._clock())
            return {media_id for held in self._leases.values() for media_id in held}

    def leased_assets(self) -> dict[str, list[str]]:
        """Asset id -> the holders leasing any of its files (the reclaimer never retires these)."""
        with self._lock:
            self._expire(self._clock())
            assets: dict[str, list[str]] = {}
            for holder, held in sorted(self._leases.items()):
                for media_id in held:
                    asset = asset_for_media(media_id)
                    if asset is not None and holder not in assets.setdefault(asset, []):
                        assets[asset].append(holder)
            return assets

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
