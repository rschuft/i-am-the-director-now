"""W46b: keyed submissions run one at a time per key, never behind another key's (``server/idempotency.py``)."""

from __future__ import annotations

import threading

from i_am_the_director_now.server.idempotency import Idempotency

TIMEOUT = 10.0


def test_a_slow_keyed_submission_does_not_hold_up_another_key() -> None:
    idem = Idempotency()
    entered, go = threading.Event(), threading.Event()

    def slow() -> tuple[int, dict]:
        entered.set()
        assert go.wait(TIMEOUT)
        return 202, {"revision": 1}

    results = []
    seed = threading.Thread(target=lambda: results.append(idem.run("seed", "k-1", "f", slow)))
    seed.start()
    assert entered.wait(TIMEOUT)
    # While the seed runs, a direction with its own key goes through at once (before W46b it waited for the seed).
    assert idem.run("scene", "k-2", "g", lambda: (202, {"revision": 2})) == (202, {"revision": 2}, False)
    go.set()
    seed.join(TIMEOUT)
    assert results == [(202, {"revision": 1}, False)]
    assert idem._keys == {}  # noqa: SLF001 - no per-key lock outlives its submissions


def test_concurrent_repeats_of_one_key_run_once_and_replay() -> None:
    idem = Idempotency()
    entered, go = threading.Event(), threading.Event()
    calls = []

    def submit() -> tuple[int, dict]:
        calls.append(1)
        entered.set()
        assert go.wait(TIMEOUT)
        return 202, {"revision": 7}

    results = []
    threads = [threading.Thread(target=lambda: results.append(idem.run("scene", "same", "f", submit)))
               for _ in range(3)]  # fmt: skip
    for thread in threads:
        thread.start()
    assert entered.wait(TIMEOUT)
    go.set()
    for thread in threads:
        thread.join(TIMEOUT)
    assert len(calls) == 1  # one revision, whatever the repeats
    assert sorted(results, key=lambda r: r[2]) == [(202, {"revision": 7}, False), (202, {"revision": 7}, True),
                                                    (202, {"revision": 7}, True)]  # fmt: skip
    assert idem.run("scene", "same", "other", submit)[0] == 422  # the key was used for a different request
    assert idem._keys == {}  # noqa: SLF001


def test_a_failure_is_not_stored_and_a_retry_runs_again() -> None:
    idem = Idempotency()
    assert idem.run("seed", "k", "f", lambda: (409, {"detail": "busy"})) == (409, {"detail": "busy"}, False)
    assert idem.run("seed", "k", "f", lambda: (202, {"revision": 3})) == (202, {"revision": 3}, False)
    assert idem.run("seed", "k", "f", lambda: (202, {"revision": 4})) == (202, {"revision": 3}, True)
