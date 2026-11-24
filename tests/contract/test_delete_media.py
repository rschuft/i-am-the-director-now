"""Real FFmpeg/HTTP contract of deleting (post-S13 X1): a scene built over real HTTP with real published bundles,
a segment deleted through the API, then the scene exported with the real FFmpeg join.

The app is the real one (real uvicorn, the real :class:`SceneRuntime`, real bundle publishing and the real export);
only the director and the GPU renderer are fakes: each render "produces" the next synthetic H.264/AAC clip whose
every frame carries its own number as a bar code (clip ``k`` frame ``n`` shows ``1000 * k + n``,
``test_export_ffmpeg.py``). After segment 3 of 4 is deleted (with segment 4), the export must hold exactly clips 1
and 2, frame for frame and bit for bit, the deleted bundles must be gone from disk and never served, and a segment a
player still leases must stay on disk, unserved, until that lease is released. Skips without FFmpeg.
"""

import importlib.util
from pathlib import Path

import httpx
import pytest

_here = Path(__file__).parent


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"x1_{name}", _here / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ffx = _load("test_export_ffmpeg")  # the bar-coded clips and their readers
player = _load("test_browser_player")  # the real app under uvicorn with fake director and renderer

pytestmark = pytest.mark.skipif(ffx.FFMPEG_SKIP is not None, reason=ffx.FFMPEG_SKIP or "")
TIMEOUT = player.TIMEOUT
FRAMES = player.CLIP_FRAMES  # what the fake packaging records for every segment
NO_WINDOW = 0x08000000


@pytest.fixture(scope="module")
def coded(tmp_path_factory) -> list[Path]:
    root = tmp_path_factory.mktemp("coded")
    return [ffx._clip(root / f"clip{k}.mp4", k, FRAMES).path for k in (1, 2, 3, 4)]  # noqa: SLF001


def _wait(app, revision: int):
    record = app.runtime.wait_for_revision(revision, TIMEOUT)
    assert record.status == "published", record
    return record


def _framemd5(path: Path) -> list[str]:
    return ffx._framemd5(path)  # noqa: SLF001


def test_a_deleted_segment_leaves_the_export_and_the_media_tree(coded, tmp_path) -> None:
    with player.App(tmp_path, coded) as app, httpx.Client(base_url=app.base, timeout=TIMEOUT) as client:
        assert client.get("/").status_code == 200  # the launch token cookie
        image = player.IMAGE.read_bytes()
        seeded = client.post("/api/seed", files={"image": ("photo.jpg", image, "image/jpeg")},
                             data={"seed_prompt": "He opens the scene.", "direct": "true"})  # fmt: skip
        assert seeded.status_code in (200, 202), seeded.text
        records = [_wait(app, seeded.json()["revision"])]
        for n in (2, 3, 4):
            sent = client.post("/api/scene", json={"instruction": f"direction {n}", "direct": True})
            assert sent.status_code in (200, 202), sent.text
            records.append(_wait(app, sent.json()["revision"]))
        epoch = records[0].epoch
        published = app.media.published_root
        bundles = [r.result.bundle_id for r in records]
        # A player still holds segment 4 (its lease), and nothing else.
        held = client.post("/api/playback", json={"holder": "player-x1", "action": "heartbeat",
                                                  "media": [f"{bundles[3]}/action.mp4"], "ttl_s": 60})  # fmt: skip
        assert held.status_code == 200, held.text

        preview = client.get("/api/deletion", params={"kind": "segment", "epoch": epoch, "slot": records[2].revision}).json()
        assert (preview["segments"], preview["in_use"]["files"], preview["live"]) == (2, 1, True)
        report = client.request("DELETE", f"/api/scenes/{epoch}/segments/{records[2].revision}", json={"confirm": True})
        assert report.status_code == 200, report.text
        body = report.json()
        assert (body["freed"]["files"], body["deferred"]["files"]) == (1, 1)
        assert body["head_bundle_id"] == bundles[1] and body["bundle_ids"] == bundles[2:]

        # The media tree: segment 3 is gone; segment 4 stays (leased) but is never served again.
        assert not (published / bundles[2]).exists() and (published / bundles[3]).is_dir()
        for bundle in bundles[2:]:
            assert client.get(f"/media/{bundle}/action.mp4").status_code == 404
        detail = client.get(f"/api/scenes/{epoch}").json()
        assert [s["bundle_id"] for s in detail["segments"]] == bundles[:2]
        assert [r["revision"] for r in detail["revisions"]] == [r.revision for r in records[:2]]
        state = client.get("/api/state").json()
        assert [s["bundle_id"] for s in state["segments"]] == bundles[:2] and state["epoch_status"] == "ready"

        # The export joins exactly what remains: clips 1 and 2, bit for bit.
        started = client.post(f"/api/scenes/{epoch}/export", json={})
        assert started.status_code == 202, started.text
        job = app.app.state.exports.get(started.json()["id"])
        assert job.done.wait(TIMEOUT)
        view = client.get(f"/api/exports/{job.id}").json()
        assert view["state"] == "done", view
        assert (view["segments"], view["frames"], view["expected_frames"], view["video"]) == (2, 2 * FRAMES, 2 * FRAMES, "copy")
        download = client.get(view["url"])
        assert download.status_code == 200
        out = tmp_path / "export.mp4"
        out.write_bytes(download.content)
        codes = [ffx._code(f) for f in ffx._gray_frames(out)]  # noqa: SLF001
        assert codes == [1000 * k + n for k in (1, 2) for n in range(FRAMES)]
        assert _framemd5(out) == _framemd5(coded[0]) + _framemd5(coded[1])  # stream-copied: identical pictures
        assert _framemd5(out) == _framemd5(published / bundles[0] / "action.mp4") + _framemd5(published / bundles[1] / "action.mp4")

        # The lease ends: the deleted segment goes at once.
        released = client.post("/api/playback", json={"holder": "player-x1", "action": "release", "media": []})
        assert released.status_code == 200, released.text
        assert not (published / bundles[3]).exists()
        assert sorted(p.name for p in published.iterdir()) == sorted(bundles[:2])
        trash = published.parent / "trash"
        assert not trash.exists() or list(trash.iterdir()) == []
        assert app.runtime.faults == []
