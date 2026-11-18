"""Worker memory telemetry counters (Windows Win32 calls; empty elsewhere)."""

import sys

import pytest

from i_am_the_director_now.inference.engine import host_memory


@pytest.mark.skipif(sys.platform != "win32", reason="Windows process counters")
def test_host_memory_reports_process_and_system_counters() -> None:
    m = host_memory()
    assert set(m) == {"ws", "ws_peak", "private", "avail_phys", "total_phys", "commit", "commit_limit"}
    assert 0 < m["ws"] <= m["ws_peak"]
    assert 0 < m["avail_phys"] <= m["total_phys"]
    assert 0 < m["commit"] <= m["commit_limit"]


def test_host_memory_is_empty_off_windows(monkeypatch) -> None:
    from i_am_the_director_now.inference import engine

    monkeypatch.setattr(engine, "_current_process", lambda: None)
    assert host_memory() == {}
