"""W85: new segments stop only when the drive that holds the media tree is short of free space (ADR 0011).

The Owner's decision (2026-12-02): "When you are at the cap, stop creating new segments, do not remove the beginning
of the movie." Then: "Disk space only". So the app keeps every scene's media until the user deletes it, and refuses
work that writes new media - a direction's render, a redo, a Retry, a scene start, the storyboard's video - in plain
words while the drive would fall below a margin (``media/free_space.py``): at submission, again before each render
starts (nothing reaches the GPU) and before each publish (a segment that would leave the drive below the floor is not
kept, and the scene stays as it was). The free space is faked through the runtime's own seam
(``SceneRuntime.disk_free``); no test fills a disk.
"""

from __future__ import annotations

import threading
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from i_am_the_director_now.domain.coordinator import SubmissionRejected
from i_am_the_director_now.domain.types import Phase

from .test_api import BASE, _seed
from .test_api import Rig as ApiRig
from .test_scene_runtime import SEED, TIMEOUT, _published, rig  # noqa: F401 - a fixture
from .test_storyboard import BoardRig

GIB = 1 << 30
PLENTY = 10**13  # 10 TB
LOW = 1_200_000_000  # above the floor (1 GiB), below the margin
SHORT = 500_000_000  # below the floor
WHERE = "Delete scenes in Settings > Storage to make room"


def _refusal(drive: str, free: str = "1.2 GB") -> str:
    return f"Only {free} is free on {drive}, and a new segment needs 2.4 GB free. {WHERE}."


def _drive(path: Path) -> str:
    return Path(path).drive


def _free(runtime, value: int) -> list[Path]:
    """Fake the drive's free space (``value`` bytes) through the runtime's seam; returns the paths it was asked for."""
    asked: list[Path] = []
    runtime.disk_free = lambda path: asked.append(Path(path)) or value
    return asked


class Gate(threading.Event):
    """A render gate that says when the render reached it (the renderer called: past every check before the GPU)."""

    def __init__(self) -> None:
        super().__init__()
        self.entered = threading.Event()

    def wait(self, timeout: float | None = None) -> bool:
        self.entered.set()
        return super().wait(timeout)


def _scene(runtime, images: Path) -> list:
    records = [_published(runtime, runtime.submit_seed(images / "portrait.png", SEED))]
    records.append(_published(runtime, runtime.submit_instruction("he waves", direct=True)))
    return records


# --- at submission: refused in plain words, nothing starts ---------------------------------------------------------


def test_a_direction_a_redo_and_a_retry_are_refused_with_the_free_space_and_nothing_starts(rig) -> None:  # noqa: F811
    runtime, _, renderer, media, images = rig
    first, second = _scene(runtime, images)
    renderer.fail_prompts.add("FAILME")
    failed = runtime.wait_for_revision(runtime.submit_instruction("FAILME", direct=True), TIMEOUT)
    assert failed.status is Phase.FAILED
    asked = _free(runtime, LOW)
    requests, seq = len(renderer.requests), runtime.snapshot().seq
    drive = _drive(media.published_root)
    for submit in (lambda: runtime.submit_instruction("he sits down", direct=True),
                   lambda: runtime.submit_redo(second.revision, "he waves again", direct=True),
                   lambda: runtime.retry(failed.revision)):  # fmt: skip
        with pytest.raises(SubmissionRejected) as refused:
            submit()
        assert str(refused.value) == _refusal(drive)
    assert len(renderer.requests) == requests and runtime.snapshot().seq == seq  # no step, nothing rendered
    assert asked and all(p == Path(runtime.reclaimer.root) for p in asked)  # the drive of the media tree
    _free(runtime, PLENTY)  # room again: the same direction goes
    assert _published(runtime, runtime.submit_instruction("he sits down", direct=True)).epoch == first.epoch


def test_a_scene_start_is_refused_before_its_starting_picture_is_written(rig) -> None:  # noqa: F811
    runtime, _, renderer, media, images = rig
    _free(runtime, LOW)
    with pytest.raises(SubmissionRejected) as refused:
        runtime.submit_seed(images / "portrait.png", SEED)
    assert str(refused.value) == _refusal(_drive(media.published_root))
    assert list(media.uploads_root.iterdir()) == [] and renderer.requests == [] and runtime.snapshot().epoch == 0


def test_the_storyboards_video_is_refused(tmp_path) -> None:
    brig = BoardRig(tmp_path)
    rt = brig.start()
    try:
        brig.published(rt.submit_seed(brig.image, SEED))
        rt.add_beat("scene", text="turns")
        rt.add_beat("scene", text="waves")
        requests = len(brig.renderer.requests)
        _free(rt, SHORT)
        with pytest.raises(SubmissionRejected) as refused:
            rt.render_storyboard()
        assert str(refused.value) == _refusal(_drive(rt.reclaimer.root), "500 MB")
        assert [b["state"] for b in rt.storyboard_view("scene")["beats"]] == ["draft", "draft"]
        assert len(brig.renderer.requests) == requests
    finally:
        rt.close()
    assert rt.faults == []


def test_the_page_gets_the_refusal_as_a_conflict_with_its_words(tmp_path) -> None:
    api = ApiRig(tmp_path)
    with TestClient(api.app(web_dist=api.settings.repo_root / "no-dist"), base_url=BASE) as client:
        assert client.get("/").status_code == 200
        api.wait_published(_seed(client, prompt=SEED).json()["revision"])
        _free(api.runtime, LOW)
        refused = client.post("/api/scene", json={"instruction": "he sits down"})
        assert refused.status_code == 409
        assert refused.json()["detail"] == _refusal(_drive(api.media.published_root))


# --- again before the render and before the publish -----------------------------------------------------------------


def test_a_waiting_direction_stops_before_its_render_when_the_drive_fills_meanwhile(rig) -> None:  # noqa: F811
    """Accepted with room; the drive fills while the one before it renders: that one is kept (the drive is still above
    the floor), the waiting one fails before anything is sent to the GPU, with the words, and holds the queue."""
    runtime, _, renderer, media, images = rig
    first, second = _scene(runtime, images)
    gate = renderer.gates["continuation"] = Gate()
    try:
        rendering = runtime.submit_instruction("he sits down", direct=True)
        assert gate.entered.wait(TIMEOUT)  # its render is in the renderer
        waiting = runtime.submit_instruction("he stands up", direct=True)
        _free(runtime, LOW)
    finally:
        gate.set()
    made = _published(runtime, rendering)
    stopped = runtime.wait_for_revision(waiting, TIMEOUT)
    assert stopped.status is Phase.FAILED
    assert [r.revision for r in renderer.requests].count(waiting) == 0  # never reached the renderer
    from i_am_the_director_now import page_errors

    assert page_errors.stored_words(stopped.error) == _refusal(_drive(media.published_root))
    assert runtime.snapshot().head_bundle_id == made.result.bundle_id


def test_a_segment_that_would_leave_the_drive_below_the_floor_is_not_kept_and_the_scene_stays_as_it_was(
        rig) -> None:  # noqa: F811
    runtime, _, renderer, media, images = rig
    first, second = _scene(runtime, images)
    before = runtime.snapshot()
    gate = renderer.gates["continuation"] = Gate()
    try:
        revision = runtime.submit_instruction("he sits down", direct=True)
        assert gate.entered.wait(TIMEOUT)  # its render is in the renderer
        _free(runtime, SHORT)  # the drive fills while it renders
    finally:
        gate.set()
    failed = runtime.wait_for_revision(revision, TIMEOUT)
    assert failed.status is Phase.FAILED and failed.result.bundle_id is None
    from i_am_the_director_now import page_errors

    drive = _drive(media.published_root)
    assert page_errors.stored_words(failed.error) == (
        f"This segment was not kept: only 500 MB was left free on {drive}, and the app keeps 1.1 GB free. "
        f"{WHERE}, then make it again.")  # fmt: skip
    snap = runtime.snapshot()
    assert (snap.head_bundle_id, snap.head_anchor) == (before.head_bundle_id, before.head_anchor)
    assert runtime.scene_bundle_ids() == [first.result.bundle_id, second.result.bundle_id]
    assert runtime.wait_reclaimed() and runtime.collect_media("test") is not None
    assert not any(media.staging_root.iterdir())  # its staging is a leftover: removed
    assert sorted(p.name for p in media.published_root.iterdir()) == sorted(
        r.result.bundle_id for r in (first, second))  # fmt: skip
    _free(runtime, PLENTY)
    again = _published(runtime, runtime.submit_instruction("he sits down", direct=True))
    assert again.boundary_anchor_sha256 == second.result.next_anchor_sha256


# --- Settings > Storage: the scenes' size and the drive's free space ------------------------------------------------


def test_settings_storage_says_the_drives_free_space_and_where_new_segments_stop(tmp_path) -> None:
    api = ApiRig(tmp_path)
    with TestClient(api.app(web_dist=api.settings.repo_root / "no-dist"), base_url=BASE) as client:
        assert client.get("/").status_code == 200
        _free(api.runtime, 412_345_678_901)
        disk = client.get("/api/settings/storage").json()["disk"]
        drive = _drive(api.media.published_root)
        assert disk == {"drive": drive, "free_bytes": 412_345_678_901, "margin_bytes": 2 * GIB + GIB // 4,
                        "low": False, "room_tab": "history",
                        "text": f"{drive} has 412.3 GB free. New segments stop when less than 2.4 GB is free: "
                                "delete scenes to make room."}  # fmt: skip
        _free(api.runtime, LOW)
        low = client.get("/api/settings/storage").json()["disk"]
        assert low["low"] is True and low["text"] == (
            f"{drive} has 1.2 GB free, less than the 2.4 GB new segments need: delete scenes to make room.")


def test_a_free_space_that_cannot_be_read_stops_nothing(rig) -> None:  # noqa: F811
    """The check is a guard, not a gate on a reading: like the memory checks, an unreadable value lets work go on."""
    runtime, _, _, _, images = rig

    def unreadable(path: Path) -> int:
        raise OSError("the drive cannot be read")

    runtime.disk_free = unreadable
    assert len(_scene(runtime, images)) == 2


def test_the_doctor_asks_at_least_the_room_new_segments_need() -> None:
    """A guard: the doctor's disk headroom covers the margin the app keeps for new segments."""
    from i_am_the_director_now import doctor
    from i_am_the_director_now.application import free_space

    assert doctor.DISK_HEADROOM_BYTES >= free_space.MARGIN_BYTES
