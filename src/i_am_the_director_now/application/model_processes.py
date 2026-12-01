"""Where every model process of the app starts, in one step with the app's close.

The video worker, the image model (edits, Generate, Fit), each step of a training and the director are started by their
own owners, on several threads, and each owner checks in its own place whether the app closes. Between that check and
the start the close can begin. :meth:`ModelProcesses.start` is the ``spawn`` of all of them: a start and
:meth:`ModelProcesses.close` exclude each other, so once the close has begun no model process starts, whatever asked for
it and whatever it had checked. A refused start raises ``AppStopping``: the work is left as work the close cut off, never
stored as failed.

A process that started before belongs to its owner, which ends it as it does at any close. Only a process whose owner is
not known to anyone yet (the director's, while it loads) is ended by the close itself (:meth:`ModelProcesses.loading`).
The lock is a leaf: nothing else is taken while it is held, and it is held only while one process is created."""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

from i_am_the_director_now.childproc import ManagedChild, end_confirmed
from i_am_the_director_now.domain.coordinator import AppStopping

APP_STOPPING = "the app is stopping"


class ModelProcesses:
    """The starts of one runtime's model processes (see the module). ``spawn`` creates a process."""

    def __init__(self, spawn: Callable[..., Any] = ManagedChild) -> None:
        self._spawn = spawn
        self._lock = threading.Lock()
        self._closed = False
        self._loading: dict[int, list[Any]] = {}  # thread -> what it started inside :meth:`loading`

    @property
    def closed(self) -> bool:
        return self._closed

    def start(self, *args: Any, **kwargs: Any) -> Any:
        """Start a model process, or raise ``AppStopping`` once the app closes."""
        with self._lock:
            if self._closed:
                raise AppStopping(APP_STOPPING)
            child = self._spawn(*args, **kwargs)
            started = self._loading.get(threading.get_ident())
            if started is not None:
                started.append(child)
            return child

    @contextmanager
    def loading(self) -> Iterator[None]:
        """What this thread starts inside has no owner that could end it yet (it gets one before the block ends):
        :meth:`close` ends it, so whoever waits for it to load stops waiting. A failure is ``AppStopping`` then."""
        me = threading.get_ident()
        with self._lock:
            self._loading[me] = []
        try:
            yield
        except Exception:
            if self._closed:
                raise AppStopping(APP_STOPPING) from None
            raise
        finally:
            with self._lock:
                del self._loading[me]

    def close(self) -> bool:
        """The app closes: no model process starts from now on. Whether the exit of what was still loading without an
        owner is confirmed (one bounded attempt each; ``True`` when there is none). Never raises."""
        with self._lock:
            self._closed = True
            left = [child for started in self._loading.values() for child in started]
        return all([end_confirmed(child) for child in left])
