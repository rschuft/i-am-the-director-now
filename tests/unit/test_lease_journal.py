"""Playback heartbeats and the lease journal (post-S13 W45, the architecture pass's F4, the lease part).

Every open tab renews its leases every 10 s; each renewal was an fsynced transaction inside the runtime lock. Now a
heartbeat whose lease set is unchanged and whose journaled deadline is still more than half a TTL away is not written
again; a changed set, a deadline closer than that, and every release are.
"""

from __future__ import annotations

from pathlib import Path

from i_am_the_director_now.media.leases import from_iso_utc

from .test_scene_runtime import Site

TTL = 30.0


def test_an_unchanged_heartbeat_is_journaled_only_when_its_deadline_comes_near(tmp_path: Path) -> None:
    site = Site(tmp_path)
    rt = site.start()
    now = [1_000_000.0]
    rt.leases._clock = lambda: now[0]  # noqa: SLF001 - a clock the test moves
    writes: list[list[tuple]] = []
    real = rt.store.save_browser_leases

    def counting(holder, rows, at):  # noqa: ANN001, ANN202
        writes.append(list(rows))
        return real(holder, rows, at)

    rt.store.save_browser_leases = counting
    try:
        a, b = "e0001-r000001-anchor/anchor.png", "e0001-r000002-action/action.mp4"
        rt.playback_heartbeat("tab-1", [a], TTL)
        assert len(writes) == 1  # the first one is written
        now[0] += 10.0
        rt.playback_heartbeat("tab-1", [a], TTL)
        assert len(writes) == 1  # unchanged, 20 s of 30 left on the journal: skipped
        now[0] += 6.0
        rt.playback_heartbeat("tab-1", [a], TTL)
        assert len(writes) == 2  # 14 s left (under half a TTL): written, with the renewed deadline
        assert from_iso_utc(writes[-1][0][2]) == now[0] + TTL
        rt.playback_heartbeat("tab-1", [a, b], TTL)
        assert len(writes) == 3  # the set changed
        rt.playback_heartbeat("tab-2", [a], TTL)
        assert len(writes) == 4  # another holder
        rt.playback_release("tab-1", [b])
        assert len(writes) == 5  # a release is always written
        rt.playback_heartbeat("tab-1", [a], TTL)
        assert len(writes) == 5  # the journal already holds exactly this set, far from its deadline
        rt.playback_release("tab-1")
        assert writes[-1] == [] and len(writes) == 6
        rt.playback_heartbeat("tab-1", [a], TTL)
        assert len(writes) == 7  # after a full release the next heartbeat is new again
    finally:
        rt.close()
