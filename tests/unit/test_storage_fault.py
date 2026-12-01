"""A failed database write is a storage fault (post-S13 W45, the architecture pass's F3).

``SceneRuntime._absorb`` saves each coordinator step in one transaction. When that write raises (disk full, I/O,
"database is locked" past its wait), the coordinator is already ahead of the database: from then on the runtime refuses
what would start new work or change the scene with a plain reason, ``GET /api/state`` carries it and the page shows
it; the step's own work goes on, playback goes on (leases are their own writes), Stop stays reachable, and the next
start's recovery converges the database and the media. A store whose ``save_step`` raises once, armed by the test.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from i_am_the_director_now.domain.coordinator import SubmissionRejected
from i_am_the_director_now.persistence.store import SqliteSceneStore

from .test_scene_runtime import SITS, TIMEOUT, Site, _published


STORAGE_FAULT = ("Saving to the app's database failed, so nothing new can start: check that the disk has free space, "
                 "then restart the app to go on. What is already made keeps playing.")


class FailingSave(SqliteSceneStore):
    """``save_step`` raises once when ``fail_next`` is set (the database refusing one write)."""

    fail_next = False

    def save_step(self, step, **kw):  # noqa: ANN001, ANN003, ANN201
        if self.fail_next and (step.records or step.commit):
            type(self).fail_next = False
            raise OSError(28, "No space left on device")
        super().save_step(step, **kw)


def test_a_failed_save_refuses_new_work_plainly_and_playback_goes_on(tmp_path: Path, caplog) -> None:  # noqa: ANN001
    site = Site(tmp_path)
    rt = site.start(FailingSave)
    try:
        opening = _published(rt, rt.submit_seed(site.image))
        assert rt.storage_fault is None
        FailingSave.fail_next = True
        r2 = rt.submit_instruction("set the table")  # its first step is not saved
        assert rt.storage_fault == STORAGE_FAULT
        assert "No space left on device" in caplog.text
        assert "restart the app" in rt.storage_fault
        # The step's own work still runs (decided before the write failed): the segment is made and published.
        assert str(rt.wait_for_revision(r2, TIMEOUT).status) == "published"
        # New work is refused with the plain reason, nothing changes.
        before = rt.snapshot().seq
        for submit in (lambda: rt.submit_instruction(SITS), lambda: rt.submit_seed(site.image)):
            with pytest.raises(SubmissionRejected) as refused:
                submit()
            assert str(refused.value) == rt.storage_fault
        assert rt.snapshot().seq == before
        # Playback goes on: a player's lease is its own write.
        leases = rt.playback_heartbeat("tab-1", [f"{opening.result.bundle_id}/action.mp4"], 30.0)
        assert [lease.media_id for lease in leases] == [f"{opening.result.bundle_id}/action.mp4"]
        rt.clear_queue("stop")  # Stop stays reachable
        assert rt.faults == []
    finally:
        rt.close()
    rt = site.start()  # the next start: recovery converges, nothing is refused
    try:
        assert rt.storage_fault is None
        assert rt.snapshot().head_revision is not None
        _published(rt, rt.submit_instruction(SITS))
    finally:
        rt.close()


def test_the_state_view_and_the_page_carry_the_storage_fault(tmp_path: Path) -> None:
    from .test_api import BASE, Rig, _seed

    rig = Rig(tmp_path)
    with TestClient(rig.app(web_dist=rig.settings.repo_root / "no-dist"), base_url=BASE) as client:
        assert client.get("/").status_code == 200
        body = _seed(client).json()
        rig.wait_published(body["revision"])
        assert client.get("/api/state").json()["storage_fault"] is None
        store = rig.runtime.store
        real = store.save_step

        def refuse(step, **kw):  # noqa: ANN001, ANN003, ANN202
            store.save_step = real
            raise OSError("disk I/O error")

        store.save_step = refuse
        sent = client.post("/api/scene", json={"instruction": "she waves"})
        assert sent.status_code == 202, sent.text
        fault = client.get("/api/state").json()["storage_fault"]
        assert fault == STORAGE_FAULT
        refused = client.post("/api/scene", json={"instruction": "she sits"})
        assert refused.status_code == 409 and refused.json()["detail"] == fault
