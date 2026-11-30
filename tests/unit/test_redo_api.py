"""Post-S13 R1, the API: POST /api/scene/redo, PUT /api/scene/takes/{slot}, the take lists, and the timeline and
export after a redo (the real app and SceneRuntime over the fake services of ``test_api``; the join is a fake)."""

import hashlib
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from i_am_the_director_now.media.bundle import stage_file_record, write_part_manifest
from i_am_the_director_now.application.runtime import StagedAnchor

from .test_api import BASE, SEED, BundleMedia, Rig, _seed
from .test_timeline import FakeJoin, _until_done


class TailBundleMedia(BundleMedia):
    """BundleMedia whose pinned-tail renders end on the old take's anchor (the worker's splice)."""

    def package(self, request, result, direction):
        if request.tail is None:
            return super().package(request, result, direction)
        staging = self.staging_root / request.job_id
        action = staging / "action.mp4"
        Path(result.media_path).rename(action)
        anchor = staging / "anchor.png"
        anchor.write_bytes((Path(request.tail.path).parent / "anchor.png").read_bytes())
        files = (stage_file_record(action, "action_video"), stage_file_record(anchor, "next_anchor"))
        sha = hashlib.sha256(anchor.read_bytes()).hexdigest()
        frame0 = {"frame_idx": 0, "sha256": hashlib.sha256(Path(request.conditioning[0].path).read_bytes()).hexdigest()}
        body = {"job_id": request.job_id, "provenance": {"conditioning": [frame0]},
                "media": {"action": {"video": {"frames": request.output_frames, "frame_rate": "24/1"}}}}  # fmt: skip
        write_part_manifest(staging, "action", files=files, anchor={"file": "anchor.png", "sha256": sha}, body=body)
        return StagedAnchor(anchor, sha)


@pytest.fixture
def rig(tmp_path):
    rig = Rig(tmp_path)
    rig.media = TailBundleMedia(tmp_path / "tail-media")
    return rig


@pytest.fixture
def join() -> FakeJoin:
    return FakeJoin()


@pytest.fixture
def client(rig, join):
    with TestClient(rig.app(web_dist=rig.settings.repo_root / "no-dist", export_join=join), base_url=BASE) as c:
        assert c.get("/").status_code == 200
        yield c
    assert rig.runtime is not None and rig.runtime.closed and rig.runtime.faults == []


def _scene(client, rig) -> list:
    made = [rig.wait_published(_seed(client, prompt=SEED).json()["revision"])]
    for text in ("set the table", "pour the wine"):
        made.append(rig.wait_published(client.post("/api/scene", json={"instruction": text}).json()["revision"]))
    return made


def test_redo_and_take_switch_over_the_api(client, rig, join) -> None:
    first, second, third = _scene(client, rig)
    state = client.get("/api/state").json()
    assert [s["slot"] for s in state["takes"]] == [first.revision, second.revision, third.revision]
    assert [s["latest"] for s in state["takes"]] == [False, False, True]
    assert state["redo"]["tail_frames"] == 25 and isinstance(state["redo"]["body_note"], str)

    # An earlier segment: its middle is made again, its end kept.
    accepted = client.post("/api/scene/redo", json={"slot": second.revision, "instruction": "slower", "direct": True})
    assert accepted.status_code == 202 and accepted.json()["mode"] == "body"
    body = rig.wait_published(accepted.json()["revision"])
    state = client.get("/api/state").json()
    slot = next(s for s in state["takes"] if s["slot"] == second.revision)
    assert slot["active"] == body.revision and [t["take"] for t in slot["takes"]] == [1, 2]
    assert [t["switchable"] for t in slot["takes"]] == [True, False] and all(t["same_end"] for t in slot["takes"])
    assert [s["bundle_id"] for s in state["segments"]] == [
        first.result.bundle_id, body.result.bundle_id, third.result.bundle_id]  # fmt: skip
    redo_view = next(r for r in state["revisions"] if r["revision"] == body.revision)
    assert redo_view["slot"] == second.revision and redo_view["redo"]["mode"] == "body"

    # The export joins the active takes in slot order.
    started = client.post("/api/scenes/1/export", json={}).json()
    done = _until_done(client, client.app, started["id"])
    assert done["state"] == "done" and done["segment_revisions"] == [first.revision, body.revision, third.revision]
    assert join.seen[-1] == [first.result.bundle_id, body.result.bundle_id, third.result.bundle_id]

    # The scene detail and the history mark the active takes.
    detail = client.get("/api/scenes/1").json()
    marks = {r["revision"]: r.get("active_take") for r in detail["revisions"]}
    assert marks[second.revision] is False and marks[body.revision] is True
    assert len(detail["takes"]) == 3

    # Switch back to the first take: 200 and the take lists follow.
    switched = client.put(f"/api/scene/takes/{second.revision}", json={"revision": second.revision})
    assert switched.status_code == 200 and switched.json()["active"] == second.revision
    assert client.get("/api/state").json()["segments"][1]["bundle_id"] == second.result.bundle_id

    # The latest segment is redone freely.
    latest = client.post("/api/scene/redo", json={"slot": third.revision, "instruction": "spill it", "direct": True})
    assert latest.status_code == 202 and latest.json()["mode"] == "latest"
    new = rig.wait_published(latest.json()["revision"])
    assert client.get("/api/state").json()["current"]["bundle_id"] == new.result.bundle_id


def test_redo_errors(client, rig) -> None:
    first, second, _ = _scene(client, rig)
    assert client.post("/api/scene/redo", json={"slot": 999, "instruction": "x"}).status_code == 404
    assert client.post("/api/scene/redo", json={"slot": second.revision, "instruction": " "}).status_code == 422
    assert client.post("/api/scene/redo", json={"slot": second.revision, "instruction": "x", "hold": "yes"}).status_code == 422
    assert client.put(f"/api/scene/takes/{second.revision}", json={"revision": first.revision}).status_code == 404
    assert client.put(f"/api/scene/takes/{second.revision}", json={"revision": 99999}).status_code == 404
