"""The timeline (post-S13 D7): the scene list, another scene (watched, or continued: W83), history per scene or across all scenes,
and the scene export - its FFmpeg command, its job lifecycle (leases, temporary file) and its API.

No FFmpeg runs here: the export's join is a fake that writes bytes (the real join, frame for frame, is
``tests/contract/test_export_ffmpeg.py``). The app is the real one over the real :class:`SceneRuntime` with the
fake services of ``test_api``.
"""

import shutil
import threading
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from i_am_the_director_now.media import export as ex
from i_am_the_director_now.media.ffmpeg import FFmpegTools
from i_am_the_director_now.media.leases import MAX_MEDIA_PER_HOLDER, MAX_TTL_S

from .test_api import ACTION_BYTES, BASE, SEED, TIMEOUT, Rig, _seed

TOOLS = FFmpegTools(Path("C:/ff/ffmpeg.exe"), Path("C:/ff/ffprobe.exe"))


def _streams(key: str = "h264", *, audio: bool = True, extradata: str = "aa", width: int = 768) -> ex.ClipStreams:
    video_key = (key, "High", "30", str(width), "448", "yuv420p", "24/1", "1/12288", "1:1", "", "", extradata, "0x1")
    return ex.ClipStreams(video_key, "0x1", 288, width, 448, audio, 48000 if audio else 0, 12.0, 12.0)


def _clip(tmp: Path, name: str, revision: int, frames: int = 288) -> ex.ExportClip:
    path = tmp / f"{name}.mp4"
    path.write_bytes(b"clip " + name.encode())
    return ex.ExportClip(name, revision, path, frames, 24, path.stat().st_size)


# --- the FFmpeg command (pure) --------------------------------------------------------------------


def test_the_concat_script_selects_the_video_and_places_each_clip_frames_over_fps_after_the_last(tmp_path) -> None:
    clips = [_clip(tmp_path, "a", 1), _clip(tmp_path, "b", 2, frames=25)]
    odd = ex.ExportClip("c", 3, tmp_path / "it's here.mp4", 288, 24)
    script = ex.concat_list([*clips, odd], "0x1")
    lines = script.splitlines()
    assert lines[:3] == ["ffconcat version 1.0", "stream", "exact_stream_id 0x1"]  # the video alone
    assert lines[3] == f"file '{(tmp_path / 'a.mp4').as_posix()}'" and lines[4] == "duration 12.000000"
    assert lines[6] == "duration 1.041667"  # 25 frames at 24 fps
    assert lines[7] == "file '" + (tmp_path / "it").as_posix() + "'\\''s here.mp4'"  # quoted for the demuxer


def test_the_join_copies_the_video_and_cuts_each_clips_audio_to_its_video(tmp_path) -> None:
    clips = [_clip(tmp_path, "a", 1), _clip(tmp_path, "b", 2, frames=25)]
    args = ex.join_args(TOOLS, clips, [_streams(), _streams(audio=False)], tmp_path / "l.ffconcat", tmp_path / "o.mp4",
                        copy_video=True)  # fmt: skip
    joined = " ".join(args)
    assert args[args.index("-f") + 1] == "concat" and "-safe" in args
    assert args.count("-i") == 3  # the video script, then each clip for its audio
    graph = args[args.index("-filter_complex") + 1]
    assert "[1:a:0]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,atrim=end_sample=576000," in graph
    assert "apad=whole_len=576000[a0]" in graph  # exactly 12 s: the player's append window
    assert "anullsrc=r=48000:cl=stereo,atrim=end_sample=50000[a1]" in graph  # 25/24 s of silence for no audio
    assert graph.endswith("[a0][a1]concat=n=2:v=0:a=1[aout]")
    assert "-map 0:v:0 -map [aout] -c:v copy" in joined and "-c:a aac" in joined
    assert args[args.index("-fs") + 1] == str(ex.MAX_EXPORT_BYTES) and ex.MAX_EXPORT_BYTES < 2 * 1024**3
    assert args[-1] == str(tmp_path / "o.mp4") and "+faststart" in args


def test_a_re_encode_keeps_each_clips_frames_at_the_first_clips_size(tmp_path) -> None:
    clips = [_clip(tmp_path, "a", 1), _clip(tmp_path, "b", 2)]
    args = ex.join_args(TOOLS, clips, [_streams(), _streams(width=640)], tmp_path / "l", tmp_path / "o.mp4",
                        copy_video=False)  # fmt: skip
    graph = args[args.index("-filter_complex") + 1]
    assert "concat" not in args[: args.index("-filter_complex")]  # no concat demuxer: every clip is decoded
    assert "[0:v:0]trim=end_frame=288,setpts=N/(24*TB),scale=768:448" in graph
    assert "[1:v:0]trim=end_frame=288" in graph and graph.endswith("[v0][a0][v1][a1]concat=n=2:v=1:a=1[vout][aout]")
    assert "libx264" in args and args[args.index("-r") + 1] == "24"


def test_only_identical_h264_streams_are_copied() -> None:
    assert ex.copy_compatible([_streams(), _streams()])
    assert not ex.copy_compatible([_streams(), _streams(extradata="bb")])  # other SPS/PPS
    assert not ex.copy_compatible([_streams(), _streams(width=640)])
    assert not ex.copy_compatible([_streams("hevc"), _streams("hevc")])
    assert not ex.copy_compatible([])


def test_a_join_refuses_nothing_and_mixed_frame_rates(tmp_path) -> None:
    with pytest.raises(ex.ExportError, match="nothing to export"):
        ex.join_clips(TOOLS, [], tmp_path / "o.mp4")
    mixed = [_clip(tmp_path, "a", 1), ex.ExportClip("b", 2, tmp_path / "a.mp4", 300, 25)]
    with pytest.raises(ex.ExportError, match="frame rate"):
        ex.join_clips(TOOLS, mixed, tmp_path / "o.mp4")
    assert "2.5 GiB" in ex.too_large_text(int(2.5 * 1024**3), ex.MAX_EXPORT_BYTES)


# --- export jobs (fake join) -------------------------------------------------------------------------


class Leases:
    def __init__(self) -> None:
        self.held: dict[str, list[str]] = {}
        self.calls: list[tuple] = []

    def hold(self, holder: str, media) -> None:
        self.calls.append(("hold", holder, list(media)))
        self.held[holder] = list(media)

    def release(self, holder: str) -> None:
        self.calls.append(("release", holder))
        self.held.pop(holder, None)


class FakeJoin:
    def __init__(self) -> None:
        self.gate: threading.Event | None = None
        self.entered = threading.Event()
        self.error: Exception | None = None
        self.seen: list[list[str]] = []

    def __call__(self, clips, output: Path) -> ex.JoinResult:
        self.seen.append([c.bundle_id for c in clips])
        self.entered.set()
        if self.gate is not None:
            assert self.gate.wait(TIMEOUT)
        if self.error is not None:
            raise self.error
        Path(output).write_bytes(b"".join(Path(c.path).read_bytes() for c in clips))
        frames = sum(c.frames for c in clips)
        return ex.JoinResult(frames, Path(output).stat().st_size, "copy", "aac", frames / 24, 1.0)


def _jobs(tmp_path: Path, join: FakeJoin | None = None) -> tuple[ex.ExportJobs, Leases, FakeJoin]:
    leases, join = Leases(), join or FakeJoin()
    return ex.ExportJobs(tmp_path / "exports", join, leases.hold, leases.release), leases, join


def _wait(job: ex.ExportJob) -> ex.ExportJob:
    assert job.done.wait(TIMEOUT)
    return job


def test_an_export_holds_its_clips_while_it_joins_then_releases_them(tmp_path) -> None:
    jobs, leases, join = _jobs(tmp_path)
    join.gate = threading.Event()
    clips = [_clip(tmp_path, "e1-r1", 1), _clip(tmp_path, "e1-r2", 2)]
    job = jobs.start(1, clips, [ex.MissingClip("e1-r3", 3)])
    assert join.entered.wait(TIMEOUT)
    view = job.view()
    assert view["state"] == "running" and view["expected_frames"] == 576 and view["frames"] is None
    assert view["missing"] == [{"bundle_id": "e1-r3", "revision": 3, "reason": "its video file was removed"}]
    assert list(leases.held.values()) == [["e1-r1/action.mp4", "e1-r2/action.mp4"]]
    with pytest.raises(ex.ExportBusy):
        jobs.start(1, clips, [])
    join.gate.set()
    _wait(job)
    view = job.view()
    assert view["state"] == "done" and view["frames"] == view["expected_frames"] == 576
    assert view["duration_s"] == 24.0 and view["file_name"] == "scene-1.mp4" and view["url"] == f"/api/exports/{job.id}/file"
    assert leases.held == {} and jobs.download_path(job.id) == job.path and job.path.parent == tmp_path / "exports"


def test_a_download_removes_the_file_and_a_new_export_replaces_an_undownloaded_one(tmp_path) -> None:
    jobs, _, _ = _jobs(tmp_path)
    first = _wait(jobs.start(1, [_clip(tmp_path, "a", 1)], []))
    second = _wait(jobs.start(2, [_clip(tmp_path, "b", 2)], []))
    assert first.state == "discarded" and not first.path.exists()  # one temporary file at a time
    assert jobs.download_path(first.id) is None
    jobs.downloaded(second.id)
    assert second.state == "downloaded" and not second.path.exists() and jobs.download_path(second.id) is None
    assert second.view()["url"] is None


def test_a_failed_join_leaves_no_file_and_no_lease(tmp_path, caplog) -> None:
    jobs, leases, join = _jobs(tmp_path)
    join.error = ex.ExportError("the joined file holds 575 frames, expected 576")
    job = _wait(jobs.start(1, [_clip(tmp_path, "a", 1), _clip(tmp_path, "b", 2)], []))
    assert job.state == "failed" and job.error == "the joined file holds 575 frames, expected 576"
    assert not job.path.exists() and leases.held == {}
    join.error = RuntimeError("boom")
    job = _wait(jobs.start(1, [_clip(tmp_path, "a", 1)], []))
    assert job.state == "failed" and job.error == ex.EXPORT_FAILED and "RuntimeError: boom" in caplog.text


def test_a_clip_gone_before_the_join_is_reported_missing(tmp_path) -> None:
    jobs, _, join = _jobs(tmp_path)
    clips = [_clip(tmp_path, "a", 1), _clip(tmp_path, "b", 2)]
    clips[1].path.unlink()
    job = _wait(jobs.start(1, clips, [ex.MissingClip("z", 3)]))
    assert job.state == "done" and join.seen == [["a"]]
    assert [m["bundle_id"] for m in job.view()["missing"]] == ["b", "z"]  # in revision order
    clips[0].path.unlink()
    job = _wait(jobs.start(1, clips[:1], []))
    assert job.state == "failed" and "none of this scene's segments" in job.error


def test_nothing_to_export_is_refused_plainly(tmp_path) -> None:
    jobs, _, _ = _jobs(tmp_path)
    with pytest.raises(ex.ExportError, match="no segments yet"):
        jobs.start(1, [], [])
    with pytest.raises(ex.ExportError, match="none of this scene's segments has its video"):
        jobs.start(1, [], [ex.MissingClip("a", 1)])


def test_a_long_scene_is_leased_in_holders_of_at_most_32_files(tmp_path) -> None:
    jobs, leases, join = _jobs(tmp_path)
    join.gate = threading.Event()
    clips = [_clip(tmp_path, f"b{i:02d}", i) for i in range(40)]
    job = jobs.start(1, clips, [])
    assert join.entered.wait(TIMEOUT)
    assert [len(m) for m in leases.held.values()] == [MAX_MEDIA_PER_HOLDER, 8] == [ex.LEASES_PER_HOLDER, 8]
    assert ex.LEASE_TTL_S == MAX_TTL_S
    join.gate.set()
    _wait(job)
    assert leases.held == {}


def test_leftovers_go_at_the_next_start_and_a_waiting_file_at_close(tmp_path) -> None:
    root = tmp_path / "exports"
    root.mkdir()
    (root / "old.mp4").write_bytes(b"never downloaded")
    (root / "old.part.mp4").write_bytes(b"half written")
    jobs, _, _ = _jobs(tmp_path)
    assert list(root.iterdir()) == []
    job = _wait(jobs.start(1, [_clip(tmp_path, "a", 1)], []))
    jobs.close()
    assert job.state == "discarded" and not job.path.exists()
    with pytest.raises(ex.ExportError, match="stopping"):
        jobs.start(1, [_clip(tmp_path, "a", 1)], [])


# --- the API -------------------------------------------------------------------------------------------


@pytest.fixture
def rig(tmp_path) -> Rig:
    return Rig(tmp_path)


@pytest.fixture
def join() -> FakeJoin:
    return FakeJoin()


@pytest.fixture
def app_client(rig, join):
    with TestClient(rig.app(web_dist=rig.settings.repo_root / "no-dist", export_join=join), base_url=BASE) as c:
        assert c.get("/").status_code == 200
        yield c
    assert rig.runtime is not None and rig.runtime.closed and rig.runtime.faults == []


def _direct(client, rig: Rig, text: str):
    return rig.wait_published(client.post("/api/scene", json={"instruction": text}).json()["revision"])


def _two_scenes(client, rig: Rig) -> dict[str, list]:
    """Scene 1: an opening and two directions; scene 2: an image alone, then one direction."""
    first = [rig.wait_published(_seed(client, prompt=SEED).json()["revision"])]
    first += [_direct(client, rig, "set the table"), _direct(client, rig, "pour the wine")]
    second = [rig.wait_published(_seed(client).json()["revision"])]
    second += [_direct(client, rig, "the new scene goes on")]
    return {"first": first, "second": second}


def _export(client, epoch: int) -> dict:
    started = client.post(f"/api/scenes/{epoch}/export", json={})
    assert started.status_code == 202, started.text
    return started.json()


def _until_done(client, app, export_id: str) -> dict:
    job = app.state.exports.get(export_id)
    assert job.done.wait(TIMEOUT)
    return client.get(f"/api/exports/{export_id}").json()


def test_the_scene_list_has_every_scene_newest_first_and_says_which_can_be_continued(app_client, rig) -> None:
    made = _two_scenes(app_client, rig)
    body = app_client.get("/api/scenes").json()
    assert body["current"] == 2
    two, one = body["scenes"]
    assert (two["epoch"], two["current"], two["continue"]) == (2, True, None)
    assert (one["epoch"], one["current"], one["continue"]) == (1, False, {"can": True, "why": None})
    assert one["title"] == SEED and one["mode"] == "seeded_opening" and one["directions"] == 2
    assert (one["segments"], one["missing"], one["frames"], one["fps"], one["duration_s"]) == (3, 0, 864, 24, 36.0)
    assert two["title"] == "the new scene goes on" and two["mode"] == "literal_anchor"
    assert (two["segments"], two["frames"]) == (1, 288)  # the image-only opening has no video
    assert one["preview"]["url"].startswith("/media/upload_") and one["started_at"] < two["started_at"]
    assert one["size"] == {"width": 768, "height": 448}
    assert made["first"][0].epoch == 1


def test_an_earlier_scene_opens_with_its_segments_and_history(app_client, rig) -> None:
    made = _two_scenes(app_client, rig)
    body = app_client.get("/api/scenes/1").json()
    assert body["scene"]["continue"] == {"can": True, "why": None} and body["missing"] == []
    assert [s["bundle_id"] for s in body["segments"]] == [r.result.bundle_id for r in made["first"]]
    first = body["segments"][0]
    tag = first["action_url"].split("/")[3]  # post-S13 MC1: the action's content tag, which the remux carries too
    assert first["stream_url"] == f"/media/{first['bundle_id']}/{tag}/action.fmp4" and first["frames"] == 288
    assert [r["revision"] for r in body["revisions"]] == [r.revision for r in made["first"]]
    assert all(r["segment"] is True and r["bundle_id"] for r in body["revisions"])
    assert all(r["media"] is None for r in body["revisions"])  # history lists never hash media
    assert app_client.get("/api/scenes/9").status_code == 404
    # Watching another scene is playback only: a direction goes to the scene being directed.
    revision = app_client.post("/api/scene", json={"instruction": "more"}).json()
    assert revision["epoch"] == 2


# --- W83: continuing another scene ------------------------------------------------------------------------


def test_another_scene_is_continued_through_the_api_and_the_state_follows(app_client, rig) -> None:
    made = _two_scenes(app_client, rig)
    view = app_client.get("/api/scenes/1/continue").json()
    assert view == {"epoch": 1, "can": True, "why": None, "notes": []}  # nothing stops, nothing is gone: no dialog
    before = app_client.get("/api/state").json()
    done = app_client.post("/api/scenes/1/continue")
    assert done.status_code == 200 and done.json() == {"epoch": 1}
    state = app_client.get("/api/state").json()
    assert state["epoch"] == 1 and state["epoch_status"] == "ready" and state["removed_segments"] == 0
    assert [s["bundle_id"] for s in state["segments"]] == [r.result.bundle_id for r in made["first"]]
    assert {r["epoch"] for r in state["revisions"]} == {1} and state["seq"] > before["seq"]
    events = rig.runtime.events_after(before["seq"])
    assert [e.kind for e in events if e.kind == "scene.resumed"] == ["scene.resumed"]
    revision = app_client.post("/api/scene", json={"instruction": "she lights a candle"}).json()
    assert revision["epoch"] == 1
    record = rig.wait_published(revision["revision"])
    assert record.boundary_anchor_sha256 == made["first"][-1].result.next_anchor_sha256
    body = app_client.get("/api/scenes").json()
    assert body["current"] == 1 and body["scenes"][0]["continue"] == {"can": True, "why": None}
    # Refusals in plain words: the current scene, no such scene.
    again = app_client.post("/api/scenes/1/continue")
    assert again.status_code == 409 and again.json()["detail"] == "This is already the scene you are directing."
    assert app_client.get("/api/scenes/1/continue").json()["can"] is False
    assert app_client.post("/api/scenes/9/continue").status_code == 404
    assert app_client.get("/api/scenes/9/continue").status_code == 404


def test_the_confirmation_names_what_stops_and_what_is_gone(app_client, rig) -> None:
    made = _two_scenes(app_client, rig)
    rig.renderer.gates["continuation"] = gate = threading.Event()
    try:
        app_client.post("/api/scene", json={"instruction": "he sits down", "direct": True})
        rig.runtime.wait_until(lambda s: s.active is not None, TIMEOUT)
        app_client.post("/api/scene", json={"instruction": "he waves", "direct": True})
        app_client.post("/api/scene", json={"instruction": "he nods", "direct": True})
        Path(rig.runtime.store.session(1).upload.path).unlink()  # scene 1's starting picture is gone
        shutil.rmtree(rig.media.published_root / made["first"][1].result.bundle_id)  # and one of its segments
        view = app_client.get("/api/scenes/1/continue").json()
        assert view["can"] is True and view["notes"] == [
            "The segment being made in Scene 2 stops; nothing of it is kept.",
            "The 2 directions waiting in Scene 2 are cleared; History keeps the words.",
            "The starting picture of Scene 1 is gone, so its first segment cannot be made again.",
            "1 segment of Scene 1 was removed to save space and cannot be played.",
        ]
        assert app_client.post("/api/scenes/1/continue").status_code == 200
        state = app_client.get("/api/state").json()
        assert state["removed_segments"] == 1 and state["preview"] is None  # T9, T8: said, never served
    finally:
        gate.set()
    shutil.rmtree(rig.media.published_root / made["first"][-1].result.bundle_id)  # scene 1's last segment
    app_client.post("/api/scenes/2/continue")
    listed = {s["epoch"]: s["continue"] for s in app_client.get("/api/scenes").json()["scenes"]}
    assert listed[1] == {"can": False, "why": "The video of this scene's last segment was removed to save space, so "
                                             "the scene cannot be continued. You can still watch and export what is "
                                             "left of it."}  # fmt: skip
    refused = app_client.post("/api/scenes/1/continue")
    assert refused.status_code == 409 and refused.json()["detail"] == listed[1]["why"]


def test_history_across_all_scenes(app_client, rig) -> None:
    made = _two_scenes(app_client, rig)
    body = app_client.get("/api/history").json()
    assert body["current"] == 2
    revisions = [(r["epoch"], r["revision"]) for r in body["revisions"]]
    assert revisions == [(r.epoch, r.revision) for r in made["first"] + made["second"]]
    image_only = next(r for r in body["revisions"] if r["kind"] == "literal_anchor")
    assert image_only["segment"] is False and image_only["segment_missing"] is False
    assert app_client.get("/api/history?limit=2").json()["revisions"][-1]["revision"] == made["second"][-1].revision


def test_a_reclaimed_segment_is_reported_missing_everywhere(app_client, rig, join) -> None:
    made = _two_scenes(app_client, rig)
    gone = made["first"][1].result.bundle_id
    shutil.rmtree(rig.media.published_root / gone)  # as if the reclaimer had retired it
    one = next(s for s in app_client.get("/api/scenes").json()["scenes"] if s["epoch"] == 1)
    assert (one["segments"], one["missing"], one["frames"]) == (2, 1, 576)
    detail = app_client.get("/api/scenes/1").json()
    assert detail["missing"] == [{"bundle_id": gone, "revision": made["first"][1].revision,
                                  "reason": "its video file was removed"}]  # fmt: skip
    assert gone not in [s["bundle_id"] for s in detail["segments"]]
    flagged = {r["revision"]: (r["segment"], r["segment_missing"]) for r in detail["revisions"]}
    assert flagged[made["first"][1].revision] == (False, True)
    view = _until_done(app_client, app_client.app, _export(app_client, 1)["id"])
    assert view["state"] == "done" and view["segments"] == 2 and view["expected_frames"] == view["frames"] == 576
    assert [m["bundle_id"] for m in view["missing"]] == [gone]
    assert join.seen == [[made["first"][0].result.bundle_id, made["first"][2].result.bundle_id]]


def test_export_download_then_the_temporary_file_is_gone(app_client, rig, join) -> None:
    made = _two_scenes(app_client, rig)
    started = _export(app_client, 1)
    assert started["state"] in ("running", "done") and started["expected_frames"] == 864 and started["epoch"] == 1
    view = _until_done(app_client, app_client.app, started["id"])
    assert view["state"] == "done" and view["frames"] == 864 and view["segment_revisions"] == [r.revision for r in made["first"]]
    path = app_client.app.state.exports.get(view["id"]).path
    assert path.parent == rig.media.published_root.parent / ex.EXPORT_DIR
    download = app_client.get(view["url"])
    assert download.status_code == 200 and download.headers["content-type"] == "video/mp4"
    assert 'filename="scene-1.mp4"' in download.headers["content-disposition"]
    assert download.content == ACTION_BYTES * 3 and download.headers["cache-control"] == "no-store"
    assert not path.exists()
    assert app_client.get(f"/api/exports/{view['id']}").json()["state"] == "downloaded"
    assert app_client.get(view["url"]).status_code == 404
    assert app_client.get("/api/exports/nope").status_code == 404


def test_export_refusals_are_plain(app_client, rig, join) -> None:
    made = _two_scenes(app_client, rig)
    assert app_client.post("/api/scenes/7/export", json={}).status_code == 404
    join.gate = threading.Event()
    first = _export(app_client, 2)
    assert join.entered.wait(TIMEOUT)
    busy = app_client.post("/api/scenes/1/export", json={})
    assert busy.status_code == 409 and busy.json()["detail"] == "An export is already running; wait for it to finish."
    join.gate.set()
    _until_done(app_client, app_client.app, first["id"])
    for record in made["first"]:
        shutil.rmtree(rig.media.published_root / record.result.bundle_id)
    gone = app_client.post("/api/scenes/1/export", json={})
    assert gone.status_code == 422
    assert gone.json()["detail"] == "Nothing to export: none of this scene's segments has its video any more."


def test_an_export_keeps_an_earlier_scenes_segments_from_the_reclaimer(rig, join) -> None:
    rig.ceiling = int(3.5 * len(ACTION_BYTES))  # the earlier scene is reclaimable history
    with TestClient(rig.app(web_dist=rig.settings.repo_root / "no-dist", export_join=join), base_url=BASE) as client:
        assert client.get("/").status_code == 200
        first = [rig.wait_published(_seed(client, prompt=SEED).json()["revision"])]
        first += [_direct(client, rig, "set the table")]
        join.gate = threading.Event()
        started = _export(client, 1)
        assert join.entered.wait(TIMEOUT)
        holders = {h for holders in rig.runtime.leases.leased_assets().values() for h in holders}
        assert len(holders) == 1 and next(iter(holders)).startswith("export-")
        # A new scene and more segments push the tree over the ceiling: the leased segments stay.
        rig.wait_published(_seed(client, prompt=SEED).json()["revision"])
        _direct(client, rig, "the new scene goes on")
        rig.runtime.collect_media()
        published = rig.media.published_root
        assert all((published / r.result.bundle_id).is_dir() for r in first)
        join.gate.set()
        view = _until_done(client, client.app, started["id"])
        assert view["state"] == "done" and view["frames"] == 576
        assert rig.runtime.leases.leased_assets() == {}
        rig.runtime.collect_media()  # released: ordinary history again, reclaimed under the ceiling
        assert not (published / first[0].result.bundle_id).exists()  # the oldest goes first
    assert rig.runtime.faults == []


def test_an_unfinished_export_is_removed_at_the_next_start(rig, join) -> None:
    leftover = rig.media.published_root.parent / ex.EXPORT_DIR
    leftover.mkdir()
    (leftover / "0123.mp4").write_bytes(b"x")
    with TestClient(rig.app(web_dist=rig.settings.repo_root / "no-dist", export_join=join), base_url=BASE) as client:
        assert client.get("/api/health").status_code == 200
        assert list(leftover.iterdir()) == []
