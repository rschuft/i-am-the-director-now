"""The coordinator is read and changed only under the runtime lock (post-S13 W45, the architecture pass's F6).

``SceneRuntime`` is the coordinator's single writer; about twenty reads took its snapshot without the lock, while a
lane thread could be changing it (a scene change deletes revisions the snapshot iterates). Every read now goes through
the locked ``SceneRuntime.snapshot()``. The test suite turns on an assertion (``tests/conftest.py``): every
``snapshot()`` and ``handle()`` of the coordinator asserts that the calling thread holds the runtime lock, so any test
that reaches an unlocked read fails.
"""

from __future__ import annotations

import re
import threading
from pathlib import Path

import pytest

import i_am_the_director_now.application.runtime_core as runtime_core

from .test_scene_runtime import Site

APPLICATION = Path(runtime_core.__file__).parent


def test_the_suite_checks_the_lock_on_every_coordinator_read_and_change(tmp_path: Path) -> None:
    assert runtime_core.CHECK_COORDINATOR_LOCK is True
    site = Site(tmp_path)
    rt = site.start()
    try:
        assert isinstance(rt._coordinator, runtime_core._LockChecked)  # noqa: SLF001
        with pytest.raises(AssertionError, match=r"snapshot\(\) without the runtime lock"):
            rt._coordinator.snapshot()  # noqa: SLF001
        with pytest.raises(AssertionError, match=r"handle\(\) without the runtime lock"):
            rt._coordinator.handle(object())  # noqa: SLF001
        with rt._lock:  # noqa: SLF001
            assert rt._coordinator.snapshot().seq == rt.snapshot().seq  # noqa: SLF001
        seen: list[int] = []
        reader = threading.Thread(target=lambda: seen.append(rt.snapshot().seq))  # another thread, through the lock
        reader.start()
        reader.join(5)
        assert seen == [rt.snapshot().seq]
        rt.submit_seed(site.image)  # handle() runs under the lock (it would assert otherwise)
        assert rt.faults == []
    finally:
        rt.close()


def test_the_runtime_reads_the_coordinator_only_through_its_locked_snapshot() -> None:
    unlocked = {}
    for path in sorted(APPLICATION.glob("runtime*.py")):
        count = len(re.findall(r"_coordinator\.snapshot\(", path.read_text(encoding="utf-8")))
        if count:
            unlocked[path.name] = count
    assert unlocked == {"runtime_core.py": 1}  # SceneRuntime.snapshot itself, under the lock
