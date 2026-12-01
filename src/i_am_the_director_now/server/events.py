"""Server-sent events for ``GET /api/events``: the runtime's ordered state log, no media bytes.

Each :class:`~..domain.types.StateEvent` becomes one SSE message::

    id: <stream>.<seq>
    event: <kind>
    data: <StateEvent.to_json() as one JSON line, plus "media" URLs on bundle.published>

``seq`` is strictly increasing within one application launch and ``stream`` names that launch
(``GET /api/state`` reports both), so the browser's automatic ``Last-Event-ID`` on reconnect
resumes exactly after the last event it saw. A first connection starts after ``?after=<seq>``
(the ``seq`` of the ``GET /api/state`` snapshot it just rendered) or, without it, after the
newest event. When the resume point cannot be honoured - the bounded log no longer holds the
events right after it, or the id comes from an earlier launch - a ``resync`` event tells the
client to re-read ``GET /api/state``; the stream then continues from there. While nothing
happens, a comment line (``: keepalive``) every ``heartbeat_s`` keeps the connection alive
and lets the server notice a closed tab.

The runtime's blocking wait (:meth:`SceneRuntime.events_after`) runs in a worker thread; the
event loop never blocks on it. When the server begins to shut down (``stopping`` is set) every
open stream ends at once with a final ``closed`` event, so a graceful shutdown never waits for
(or has to cancel) a long-lived stream.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Callable
from typing import Any, Protocol

import anyio
import anyio.to_thread

from i_am_the_director_now.domain.types import StateEvent
from i_am_the_director_now.domain.user_error import UserError

HEARTBEAT_S = 15.0
RETRY_MS = 2000


class EventSource(Protocol):
    @property
    def closed(self) -> bool: ...

    def events_after(self, seq: int, *, timeout_s: float | None = None) -> list[StateEvent]: ...

    def snapshot(self) -> Any: ...


class InvalidResumePoint(UserError, ValueError):
    """A resume point that is none; the message is user-facing."""

    def __init__(self) -> None:
        super().__init__("invalid event id; reload the page")


class StaleResumePoint(Exception):
    """A ``Last-Event-ID`` of another launch: resume from the present after a resync."""


def _seq(value: str) -> int:
    if not value.isdigit() or len(value) > 18:
        raise InvalidResumePoint
    return int(value)


def parse_resume_point(stream: str, last_event_id: str | None, after: str | None) -> int | None:
    """``Last-Event-ID`` (``<stream>.<seq>``) wins over ``?after=<seq>``; ``None`` = from now.

    Raises :class:`InvalidResumePoint` for a malformed value and :class:`StaleResumePoint` for an id of
    another launch.
    """
    if last_event_id:
        launch, dot, seq = last_event_id.partition(".")
        if not dot:
            raise InvalidResumePoint
        number = _seq(seq)
        if launch != stream:
            raise StaleResumePoint(last_event_id)
        return number
    if after:
        return _seq(after)
    return None


def format_event(stream: str, seq: int, kind: str, data: dict[str, Any]) -> bytes:
    payload = json.dumps(data, separators=(",", ":"), ensure_ascii=True)
    return f"id: {stream}.{seq}\nevent: {kind}\ndata: {payload}\n\n".encode("ascii")


def format_comment(text: str) -> bytes:
    return f": {text}\n\n".encode("ascii")


def _batch(
    source: EventSource, after: int, heartbeat_s: float, enrich: Callable[[StateEvent], dict[str, Any]]
) -> list[tuple[int, str, dict[str, Any]]]:
    events = source.events_after(after, timeout_s=heartbeat_s)
    out: list[tuple[int, str, dict[str, Any]]] = []
    if events and events[0].seq > after + 1:
        # The bounded log dropped events between the resume point and its oldest entry.
        out.append((events[0].seq - 1, "resync", {"after": after, "first_available": events[0].seq}))
    for event in events:
        out.append((event.seq, event.kind, {**event.to_json(), **enrich(event)}))
    return out


async def _next_batch(
    source: EventSource,
    after: int,
    heartbeat_s: float,
    enrich: Callable[[StateEvent], dict[str, Any]],
    stopping: anyio.Event | None,
) -> list[tuple[int, str, dict[str, Any]]] | None:
    """The next batch, or ``None`` when ``stopping`` is set first (the blocked wait is abandoned;
    it returns by itself within ``heartbeat_s`` or when the runtime closes)."""
    if stopping is None:
        return await anyio.to_thread.run_sync(_batch, source, after, heartbeat_s, enrich, abandon_on_cancel=True)
    result: list[tuple[int, str, dict[str, Any]]] | None = None
    async with anyio.create_task_group() as group:

        async def fetch() -> None:
            nonlocal result
            result = await anyio.to_thread.run_sync(_batch, source, after, heartbeat_s, enrich, abandon_on_cancel=True)
            group.cancel_scope.cancel()

        async def watch() -> None:
            await stopping.wait()
            group.cancel_scope.cancel()

        group.start_soon(fetch)
        group.start_soon(watch)
    return result


async def event_stream(
    source: EventSource,
    stream: str,
    resume_after: int | None,
    *,
    stale: bool = False,
    heartbeat_s: float = HEARTBEAT_S,
    enrich: Callable[[StateEvent], dict[str, Any]] = lambda _event: {},
    stopping: anyio.Event | None = None,
) -> AsyncIterator[bytes]:
    """The SSE body; ``stale`` means the client's resume point belongs to another launch.

    The stream ends (with a ``closed`` event) when the runtime closes or ``stopping`` is set.
    """
    yield f"retry: {RETRY_MS}\n\n".encode("ascii")
    current = await anyio.to_thread.run_sync(lambda: source.snapshot().seq)
    if stale or (resume_after is not None and resume_after > current):
        yield format_event(stream, current, "resync", {"after": resume_after, "first_available": current + 1})
        resume_after = current
    position = current if resume_after is None else resume_after
    while not source.closed and not (stopping is not None and stopping.is_set()):
        batch = await _next_batch(source, position, heartbeat_s, enrich, stopping)
        if batch is None:  # the server is shutting down
            break
        if not batch:
            yield format_comment("keepalive")
            continue
        for seq, kind, data in batch:
            yield format_event(stream, seq, kind, data)
            position = max(position, seq)
    yield format_event(stream, position, "closed", {"reason": "the application is shutting down"})
