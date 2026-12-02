"""S12: lease-aware media reclaim, durable leases and startup reconciliation; W85: no scene media is ever reclaimed
by the app itself (ADR 0011).

Synthetic media only: bundle files are sized with ``truncate`` (NTFS allocates them; nothing is
encoded). Runtime tests drive the real coordinator and runtime with fake director/renderer
ports; waits use the runtime's own state-change signal.
"""

import _winapi
import hashlib
import os
import shutil
import sqlite3
import threading
from pathlib import Path

import pytest

from i_am_the_director_now.application.runtime import NormalizedUpload, Published, SceneRuntime, StagedAnchor
from i_am_the_director_now.domain.types import Phase
from i_am_the_director_now.inference.protocol import MEDIA_FORMAT_MP4, Complete, RenderRequest
from i_am_the_director_now.media.gc import USER_DELETED_NOTE, Holds, MediaReclaimer, UnsafePath
from i_am_the_director_now.media.leases import LeaseBook, asset_for_media, iso_utc
from i_am_the_director_now.media.prefix import first_frame
from i_am_the_director_now.persistence.store import MediaRoots, SqliteSceneStore
from i_am_the_director_now.steering.director import DirectorResult, DirectorSource, DirectorTimings
from i_am_the_director_now.application.runtime_ports import DirectorCannot, MediaCannot, RendererCannot

GPU = "ltx25-distilled@0123456789ab"
DIRECTOR = "gemma4-e2b-qat@abcdef012345"
PROMPT = hashlib.sha256(b"p").hexdigest()
TIMEOUT = 30.0
PNG = b"\x89PNG\r\n\x1a\n"


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _sized(path: Path, size: int, head: bytes = b"") -> None:
    with open(path, "wb") as fh:
        fh.write(head)
        fh.truncate(max(size, len(head)))


def _job(revision: int, kind: str = "action", epoch: int = 1) -> str:
    return f"e{epoch:04d}-r{revision:06d}-{kind}"


# --- reclaimer unit tests (synthetic tree, in-memory journal) ---------------------------------


class Tree:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.media = root / ".local" / "media"
        for area in ("published", "staging", "uploads"):
            (self.media / area).mkdir(parents=True)
        roots = MediaRoots(self.media / "uploads", self.media / "staging", self.media / "published")
        self.store = SqliteSceneStore.in_memory(roots)

    def bundle(self, name: str, size: int = 100, *, row: str | None = "published") -> Path:
        d = self.media / "published" / name
        d.mkdir()
        _sized(d / "action.mp4", size - 10)
        (d / "anchor.png").write_bytes(b"0123456789")
        if row:
            self.store.update_assets([{"id": f"bundle:{name}", "kind": "bundle", "path": f"published/{name}",
                                       "state": row}])  # fmt: skip
        return d

    def upload(self, name: str, size: int = 50, *, row: str | None = "active") -> Path:
        p = self.media / "uploads" / f"{name}.png"
        _sized(p, size, PNG)
        if row:
            self.store.update_assets([{"id": f"upload:{name}", "kind": "upload", "path": f"uploads/{name}.png",
                                       "state": row}])  # fmt: skip
        return p

    def states(self) -> dict[str, str]:
        return {a["id"]: a["state"] for a in self.store.assets()}


@pytest.fixture
def tree(tmp_path):
    t = Tree(tmp_path)
    yield t
    t.store.close()


def test_eligibility_head_a0_leases_inflight_and_staging(tree) -> None:
    for r in range(1, 7):
        tree.bundle(_job(r))
    tree.bundle("e0000-r000099-action", row="orphan")  # an S10 orphan: always reclaimed
    up_old, up_now = "upload_000000000000000a", "upload_000000000000000b"
    tree.upload(up_old)
    tree.upload(up_now)
    (tree.media / "staging" / _job(7)).mkdir()  # in flight
    _sized(tree.media / "staging" / _job(7) / "action.mp4.partial", 30)
    (tree.media / "staging" / _job(8)).mkdir()  # superseded (no job writes it)
    _sized(tree.media / "staging" / _job(8) / "action.mp4", 30)
    holds = Holds(
        {f"bundle:{_job(6)}": ["server:head"], f"bundle:{_job(1)}": ["server:a0"],
         f"bundle:{_job(3)}": ["page-1"], f"upload:{up_now}": ["server:epoch-upload"]},
        frozenset({_job(7)}),
    )  # fmt: skip
    gc = MediaReclaimer(tree.media, tree.store)

    report = gc.run(holds, trigger="test")  # only orphans and superseded staging go
    assert report["reclaimed"]["first"] == ["bundle:e0000-r000099-action", f"staging:{_job(8)}"]
    assert sorted(p.name for p in (tree.media / "published").iterdir()) == [_job(r) for r in range(1, 7)]
    assert (tree.media / "staging" / _job(7)).is_dir() and not (tree.media / "staging" / _job(8)).exists()
    assert report["protected"][f"staging:{_job(7)}"] == ["in-flight job"]
    assert report["protected"][f"bundle:{_job(3)}"] == ["page-1"]
    assert (tree.media / "uploads" / f"{up_old}.png").is_file() and (tree.media / "uploads" / f"{up_now}.png").is_file()

    # Media the user deleted goes (unless held); a held one stays and goes once it is let go.
    tree.store.update_assets([{"id": f"bundle:{r}", "kind": "bundle", "path": f"published/{r}", "state": "retiring",
                               "note": USER_DELETED_NOTE} for r in (_job(2), _job(3))])  # fmt: skip
    report = gc.run(holds, trigger="test")
    assert report["reclaimed"]["first"] == [f"bundle:{_job(2)}"] and report["protected"][f"bundle:{_job(3)}"] == ["page-1"]
    assert sorted(p.name for p in (tree.media / "published").iterdir()) == [_job(r) for r in (1, 3, 4, 5, 6)]
    assert tree.states()[f"bundle:{_job(2)}"] == "deleted" and _job(2) in gc.hidden and _job(4) not in gc.hidden
    report = gc.run(Holds({f"bundle:{_job(6)}": ["server:head"]}, frozenset({_job(7)})), trigger="test")
    assert report["reclaimed"]["first"] == [f"bundle:{_job(3)}"]
    assert (tree.media / "staging" / _job(7) / "action.mp4.partial").is_file()


def test_committed_history_stays_however_large_the_tree_is(tree, monkeypatch) -> None:
    """The Owner (2026-12-02): "When you are at the cap, stop creating new segments, do not remove the beginning of
    the movie." No run removes what a scene still has (its segments, takes, starting picture, reference pictures), held
    or not, however much the tree weighs: only leftovers the user never had and what the user deleted go."""
    import i_am_the_director_now.media.gc as gc_module

    for r in range(1, 5):
        tree.bundle(_job(r))
    tree.upload("upload_000000000000000a")
    tree.upload("upload_000000000000000b", row="published")
    monkeypatch.setattr(gc_module, "tree_bytes", lambda path: 64 << 30)  # every entry weighs 64 GiB
    gc = MediaReclaimer(tree.media, tree.store)
    for startup in (True, False):
        report = gc.run(Holds({f"bundle:{_job(4)}": ["server:head"]}), trigger="test", startup=startup)
        assert report["reclaimed"]["count"] == 0 and report["deferred_count"] == 0
    assert sorted(p.name for p in (tree.media / "published").iterdir()) == [_job(r) for r in range(1, 5)]
    assert len(list((tree.media / "uploads").iterdir())) == 2
    assert set(tree.states().values()) == {"published", "active"} and gc.hidden == frozenset()


def test_uncommitted_and_in_progress_files_are_kept_at_run_time_and_reclaimed_at_startup(tree) -> None:
    tree.bundle(_job(2), row=None)  # published, commit failed (startup recovery decides)
    tree.upload("upload_00000000000000aa", row=None)  # normalized, epoch not opened yet
    _sized(tree.media / "uploads" / "incoming_0123.bin", 20)  # a request body being written
    gc = MediaReclaimer(tree.media, tree.store)
    report = gc.run(Holds(), trigger="publish")
    assert report["reclaimed"]["count"] == 0 and report["protected_count"] == 3
    assert report["journal"]["untracked_on_disk"] == [f"bundle:{_job(2)}"]
    report = gc.run(Holds(), trigger="startup", startup=True)
    assert report["reclaimed"]["count"] == 3
    assert not any((tree.media / "uploads").iterdir()) and not any((tree.media / "published").iterdir())


def test_an_open_windows_handle_defers_removal_and_a_later_run_completes_it(tree) -> None:
    old, head = _job(1), _job(2)
    tree.bundle(old, 300, row="retiring")  # the user deleted it (the delete's transaction marked it)
    tree.bundle(head, 300)
    trash_dir = tree.media / "trash" / "leftover"
    trash_dir.mkdir(parents=True)
    _sized(trash_dir / "action.mp4", 10)
    gc = MediaReclaimer(tree.media, tree.store)
    holds = Holds({f"bundle:{head}": ["server:head"]})
    video = open(tree.media / "published" / old / "action.mp4", "rb")  # e.g. a range response in flight
    trash_file = open(trash_dir / "action.mp4", "rb")
    try:
        report = gc.run(holds, trigger="publish")
        deferred = {d["entry"]: d["reason"] for d in report["deferred"]}
        assert "open handle (WinError 5)" in deferred[f"bundle:{old}"]  # the directory rename was refused
        assert "WinError 32" in deferred["trash/leftover"]  # a file inside trash/ is still open
        assert (tree.media / "published" / old / "action.mp4").is_file()  # never blocked, never forced
        assert tree.states()[f"bundle:{old}"] == "retiring" and old in gc.hidden  # not served any more
        again = gc.run(holds, trigger="timer")
        assert again["deferred_count"] == 2 and (tree.media / "published" / old).is_dir()
    finally:
        video.close()
        trash_file.close()
    report = gc.run(holds, trigger="timer")  # handles released: the retry completes
    assert report["deferred_count"] == 0 and set(report["reclaimed"]["first"]) == {f"bundle:{old}", "trash/leftover"}
    assert not (tree.media / "published" / old).exists() and not any((tree.media / "trash").iterdir())
    assert tree.states()[f"bundle:{old}"] == "deleted"
    assert (tree.media / "published" / head).is_dir()


def test_browser_leases_protect_until_their_deadline(tree) -> None:
    old, head = _job(1), _job(2)
    tree.bundle(old, 300, row="retiring")  # the user deleted it while a page played it
    tree.bundle(head, 300)
    now = [1000.0]
    book = LeaseBook(lambda: now[0])
    book.heartbeat("page-1", [f"{old}/anchor.png", f"{old}/action.mp4"], ttl_s=30)
    gc = MediaReclaimer(tree.media, tree.store)

    def holds() -> Holds:
        return Holds({**book.leased_assets(), f"bundle:{head}": ["server:head"]})

    assert gc.run(holds(), trigger="t")["reclaimed"]["count"] == 0
    now[0] += 29.0
    book.heartbeat("page-1", [f"{old}/anchor.png"], ttl_s=30)  # renewed: extends to 1059
    now[0] += 29.0
    assert gc.run(holds(), trigger="t")["protected"][f"bundle:{old}"] == ["page-1"]
    now[0] += 1.0  # 1059: expired (deadline reached), no release needed
    assert book.leased() == set()
    assert gc.run(holds(), trigger="t")["reclaimed"]["first"] == [f"bundle:{old}"]


def test_asset_for_media() -> None:
    assert asset_for_media("e0001-r000002-action/action.mp4") == "bundle:e0001-r000002-action"
    assert asset_for_media("upload_0123456789abcdef/image.png") == "upload:upload_0123456789abcdef"
    assert asset_for_media("no-file") is None and asset_for_media("../x/y") is None


# --- structural safety: nothing outside .local\media ------------------------------------------


def test_the_reclaimer_cannot_delete_outside_the_managed_media_tree(tree) -> None:
    local = tree.root / ".local"
    keep = {
        local / "models" / "downloaded" / "ltx" / "model.safetensors": b"weights" * 100,
        local / "models" / "overrides" / "ltx" / "replacement.safetensors": b"user weights" * 100,
        local / "data" / "state.sqlite3": b"SQLite format 3\x00",
        local / "config" / "director.system.md": b"# Director",
        local / "logs" / "gpu-worker.log": b"log",
    }
    for path, data in keep.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    before = {path: _sha(path) for path in keep}
    # A junction planted as a "bundle", and one nested inside a real bundle, both into the model store.
    _winapi.CreateJunction(str(local / "models" / "downloaded"), str(tree.media / "published" / _job(1)))
    nested = tree.bundle(_job(2), row="orphan")
    _winapi.CreateJunction(str(local / "models" / "overrides"), str(nested / "weights"))
    tree.store.update_assets([{"id": f"bundle:{_job(1)}", "kind": "bundle", "path": f"published/{_job(1)}",
                               "state": "orphan"}])  # fmt: skip
    gc = MediaReclaimer(tree.media, tree.store)

    report = gc.run(Holds(), trigger="startup", startup=True)  # both orphans are due
    assert {r["entry"] for r in report["refused"]} == {f"published/{_job(1)}"}
    assert report["reclaimed"]["first"] == [f"bundle:{_job(2)}"] and not nested.exists()  # link removed, not followed
    assert {path: _sha(path) for path in keep} == before  # model store, overrides, data, config, logs intact
    assert (tree.media / "published" / _job(1) / "ltx" / "model.safetensors").is_file()  # junction left alone

    outside = local / "models" / "downloaded" / "ltx" / "model.safetensors"
    for path, area in ((outside, "uploads"), (outside.parent, "published"), (tree.media / "published", "published"),
                       (tree.media / "published" / ".." / "staging", "published"), (local / "data", "trash"),
                       (tree.media / "published" / _job(1), "published")):  # fmt: skip
        with pytest.raises(UnsafePath):
            gc.remove(path, area, label="x")
    with pytest.raises(UnsafePath):
        gc.checked(tree.media / "published" / _job(1), "models")
    assert {path: _sha(path) for path in keep} == before


def test_a_redirected_managed_area_is_refused(tmp_path) -> None:
    media = tmp_path / "media"
    for area in ("staging", "uploads"):
        (media / area).mkdir(parents=True)
    (tmp_path / "elsewhere").mkdir()
    _winapi.CreateJunction(str(tmp_path / "elsewhere"), str(media / "published"))
    store = SqliteSceneStore.in_memory(MediaRoots(media / "uploads", media / "staging", media / "published"))
    try:
        with pytest.raises(UnsafePath, match="published"):
            MediaReclaimer(media, store)
    finally:
        store.close()


# --- schema ----------------------------------------------------------------------------------


# --- runtime: synthetic sized media, a simulated player, restart -------------------------------


class Director(DirectorCannot):
    bundle_id = DIRECTOR

    def current_prompt_sha(self) -> str:
        return PROMPT

    def _result(self, mode, text, image, anchor, epoch, ctx_rev):
        source = DirectorSource("anchor" if anchor else "upload", str(image), _sha(image), anchor and anchor.anchor_id,
                                anchor and anchor.revision, epoch, ctx_rev, PROMPT, DIRECTOR)  # fmt: skip
        return DirectorResult(mode, text, f"Prompt: {text}.", True, None, None, source, DirectorTimings(1.0), None)

    def resolve_opening(self, image, seed_prompt, prompt_sha):
        return self._result("seeded_opening", seed_prompt, image, None, 0, None)

    def resolve_direction(self, anchor, instruction, context, prompt_sha):
        return self._result("continuation", instruction, anchor.path, anchor, context.epoch, context.context_revision)


class Renderer(RendererCannot):
    def __init__(self) -> None:
        self.gates: dict[str, threading.Event] = {}

    def render(self, request: RenderRequest, *, timeout_s: float, on_progress=None) -> Complete:
        gate = self.gates.get(request.mode)
        if gate is not None:
            assert gate.wait(TIMEOUT)
        out = Path(request.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        media = out / f"{request.job_id}.mp4"
        media.write_bytes(request.job_id.encode())
        return Complete(
            request.job_id, request.revision, request.mode, request.model_bundle_id, os.path.realpath(media),
            MEDIA_FORMAT_MP4, request.width, request.height, request.width // 2, request.height // 2, request.fps,
            request.output_frames, True, 48000, request.output_frames / request.fps, {"total_ms": 1.0},
            1, 1, 1, 1, 1, 0, 4242, 1, 1, 1,
        )  # fmt: skip


class SizedMedia(MediaCannot):
    """FakeMedia whose action files have a scripted size (``sizes(revision)`` in bytes)."""

    def __init__(self, root: Path, sizes=lambda revision: 2000) -> None:
        self.uploads_root, self.staging_root, self.published_root = root / "uploads", root / "staging", root / "published"
        for d in (self.uploads_root, self.staging_root, self.published_root):
            d.mkdir(parents=True, exist_ok=True)
        self.sizes = sizes

    def normalize_upload(self, source, dest, *, width=576, height=320):
        shutil.copyfile(source, dest)
        return NormalizedUpload(Path(dest), _sha(dest))

    def package(self, request, result, direction):
        staging = self.staging_root / request.job_id
        action = staging / "action.mp4"
        Path(result.media_path).rename(action)
        _sized(action, self.sizes(request.revision), request.job_id.encode())
        anchor = staging / "anchor.png"
        anchor.write_bytes(PNG + f"last frame of {request.job_id}".encode())
        (staging / "conditioning.sha256").write_text(_sha(request.conditioning[0].path))
        return StagedAnchor(anchor, _sha(anchor))

    def stage_anchor(self, job_id, anchor, *, width, height):
        staging = self.staging_root / job_id
        staging.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(anchor, staging / "anchor.png")
        return StagedAnchor(staging / "anchor.png", _sha(staging / "anchor.png"))

    def motion_prefix(self, anchor, anchor_sha256):
        return first_frame("anchor", "fake media: no action tail")

    def publish(self, staging_dir, bundle_id):
        target = self.published_root / bundle_id
        kind = "action" if (staging_dir / "action.mp4").exists() else "anchor"
        os.rename(staging_dir, target)
        return Published(target, kind, target / "anchor.png", _sha(target / "anchor.png"))

    def inspect_published(self, bundle_id):
        target = self.published_root / bundle_id
        if not (target / "anchor.png").is_file():
            return None
        action = (target / "action.mp4").exists()
        conditioning = (target / "conditioning.sha256").read_text() if action else None
        return Published(target, "action" if action else "anchor", target / "anchor.png",
                         _sha(target / "anchor.png"), conditioning)  # fmt: skip

    def discard(self, staging_dir):
        shutil.rmtree(staging_dir, ignore_errors=True)


class Site:
    def __init__(self, root: Path, sizes=lambda revision: 2000) -> None:
        self.root = root
        self.media_root = root / ".local" / "media"
        self.media = SizedMedia(self.media_root, sizes)
        self.db = root / ".local" / "data" / "state.sqlite3"
        self.image = root / "table.png"
        self.image.write_bytes(PNG + b"pixels of table")
        self.renderer = Renderer()
        self.wall = [1_800_000_000.0]

    def start(self) -> SceneRuntime:
        store = SqliteSceneStore.open(self.db, MediaRoots.of(self.media))
        return SceneRuntime(director=Director(), renderer=self.renderer, media=self.media, gpu_bundle_id=GPU,
                            store=store, wall_clock=lambda: self.wall[0],
                            gc_interval_s=None)  # fmt: skip


def _published(rt: SceneRuntime, revision: int):
    record = rt.wait_for_revision(revision, TIMEOUT)
    assert record.status is Phase.PUBLISHED, record
    return record


def test_every_scenes_media_stays_however_large_the_tree_is(tmp_path, monkeypatch) -> None:
    """The Owner (2026-12-02): the app never removes a scene's media by itself. Three scenes (the first continued, so
    the current one, a later one left), every entry of the tree reported at 64 GiB: no publish, scene start, continue,
    timer, collection or restart removes a segment, a take or a starting picture of any scene."""
    import i_am_the_director_now.media.gc as gc_module

    monkeypatch.setattr(gc_module, "tree_bytes", lambda path: 64 << 30)
    site = Site(tmp_path)
    rt = site.start()
    try:
        scenes = []
        for scene in range(3):
            bundles = [_published(rt, rt.submit_seed(site.image)).result.bundle_id]
            bundles += [_published(rt, rt.submit_instruction(f"scene {scene} beat {i}")).result.bundle_id
                        for i in range(2)]  # fmt: skip
            scenes.append(bundles)
        rt.continue_scene(1)
        _published(rt, rt.submit_instruction("scene 0 goes on"))
        rt.collect_media("test")
        assert rt.wait_reclaimed()
    finally:
        rt.close()
    rt = site.start()  # the startup run
    try:
        published = {p.name for p in site.media.published_root.iterdir()}
        assert {b for bundles in scenes for b in bundles} <= published
        assert len(list(site.media.uploads_root.iterdir())) == 3  # each scene's starting picture
        assert not any(row["state"] in ("retiring", "deleted") for row in rt.store.assets())
        assert rt.media_status()["reclaimed_total"]["count"] == 0
    finally:
        rt.close()
    assert rt.faults == []


def test_restart_reconciles_interrupted_work_orphans_trash_journal_and_leases(tmp_path) -> None:
    site = Site(tmp_path)
    rt = site.start()
    gate = site.renderer.gates["continuation"] = threading.Event()
    try:
        a0 = _published(rt, rt.submit_seed(site.image)).result.bundle_id
        site.renderer.gates.pop("continuation")
        b2 = _published(rt, rt.submit_instruction("set the table")).result.bundle_id
        site.renderer.gates["continuation"] = gate
        r3 = rt.submit_instruction("pour the wine")
        job = rt.wait_until(lambda s: s.active is not None and s.active.revision == r3, TIMEOUT).active.job_id
        rt.playback_heartbeat("page-a", [f"{b2}/action.mp4"], 60.0)  # valid after the restart
        rt.playback_heartbeat("page-b", [f"{a0}/anchor.png"], 5.0)  # expires before the restart
        rt.collect_media("test")  # server holds are journaled at each reclaimer run
        server_rows = {(r["holder"], r["asset_id"]) for r in rt.store.lease_rows() if r["kind"] == "server"}
        assert ("server:job", f"staging:{job}") in server_rows and ("server:head", f"bundle:{b2}") in server_rows
    finally:
        rt.close(timeout_s=0.05)  # the app stops mid-render; the render finishes after close
        gate.set()
        rt._gpu_lane.thread.join(TIMEOUT)
    media = site.media_root
    assert (media / "staging" / job).is_dir()  # left by the interrupted worker
    # Leftovers of a crash: an uncommitted orphan bundle, request temp files, a trash entry, a row
    # still "retiring", and a row whose bundle vanished (journal says on disk, disk disagrees).
    orphan = media / "published" / "e0009-r000099-action"
    orphan.mkdir()
    _sized(orphan / "action.mp4", 1000)
    _sized(media / "uploads" / "incoming_feedface.bin", 100)
    _sized(media / "uploads" / "upload_00000000000000ff.png.partial", 100)
    (media / "trash" / "published-x-1234").mkdir(parents=True, exist_ok=True)
    _sized(media / "trash" / "published-x-1234" / "action.mp4", 100)
    store = SqliteSceneStore.open(site.db, MediaRoots.of(site.media))
    retiring = media / "published" / "e0000-r000050-action"
    retiring.mkdir()
    store.update_assets([
        {"id": "bundle:e0000-r000050-action", "kind": "bundle", "path": "published/e0000-r000050-action",
         "state": "retiring", "note": "deferred: open handle"},
        {"id": "bundle:e0000-r000051-action", "kind": "bundle", "path": "published/e0000-r000051-action",
         "state": "published"},
    ])  # fmt: skip
    store.close()

    site.wall[0] += 10.0
    rt = site.start()
    try:
        report = rt.gc_startup
        assert rt.recovery.interrupted == (r3,)
        assert rt.lease_reconciliation == {"expired_browser": 1, "previous_server_holds": len(server_rows),
                                           "restored_browser": 1}  # fmt: skip
        assert rt.leases.leased() == {f"{b2}/action.mp4"}
        assert not (media / "staging" / job).exists() and not orphan.exists() and not retiring.exists()
        assert sorted(p.name for p in (media / "uploads").iterdir()) == [Path(rt.snapshot().preview.path).name]
        assert not any((media / "trash").iterdir())
        assert sorted(p.name for p in (media / "published").iterdir()) == sorted([a0, b2])  # A0 + head (leased too)
        assert set(report["reclaimed"]["first"]) >= {f"staging:{job}", "bundle:e0009-r000099-action",
                                                      "bundle:e0000-r000050-action", "trash/published-x-1234"}
        assert report["journal"]["missing_on_disk_repaired"] == ["bundle:e0000-r000051-action"]
        states = {a["id"]: a["state"] for a in rt.store.assets()}
        assert states["bundle:e0000-r000051-action"] == states["bundle:e0000-r000050-action"] == "deleted"
        assert states[f"staging:{job}"] == states["bundle:e0009-r000099-action"] == "deleted"
        holders = {(r["holder"], r["asset_id"]) for r in rt.store.lease_rows() if r["kind"] == "server"}
        assert ("server:head", f"bundle:{b2}") in holders and ("server:scene", f"bundle:{a0}") in holders
        assert not any(asset.startswith("staging:") for _, asset in holders)  # the previous launch's job is gone
        # The head still serves and work continues with fresh ids (never a reclaimed one).
        rt.resume_queue()  # as the launch does: the cut-off direction is made again
        r4 = _published(rt, rt.snapshot().records[-1].revision)
        assert r4.revision > 99 and r4.boundary_anchor_sha256 == _sha(media / "published" / b2 / "anchor.png")
        assert r4.queue == {"rerun_of": r3, "auto": "restart"}
    finally:
        rt.close()
    assert rt.faults == []


def test_a_superseded_job_staging_is_reclaimed_and_the_active_job_staging_is_not(tmp_path) -> None:
    site = Site(tmp_path)
    rt = site.start()
    gate = site.renderer.gates["continuation"] = threading.Event()
    try:
        site.renderer.gates.pop("continuation")
        _published(rt, rt.submit_seed(site.image))
        site.renderer.gates["continuation"] = gate
        r2 = rt.submit_instruction("set the table")
        job = rt.wait_until(lambda s: s.active is not None and s.active.revision == r2, TIMEOUT).active.job_id
        stray = site.media.staging_root / "e0001-r000001-old"  # e.g. a discard that failed earlier
        stray.mkdir()
        report = rt.collect_media("test")
        assert report["protected"][f"staging:{job}"] == ["server:job", "server:gpu", "in-flight job"]
        assert report["reclaimed"]["first"] == ["staging:e0001-r000001-old"] and not stray.exists()
        assert (site.media.staging_root / job).is_dir()
        gate.set()
        _published(rt, r2)
        assert not any(site.media.staging_root.iterdir())
    finally:
        gate.set()
        rt.close()
    assert rt.faults == []


def test_iso_deadlines_are_utc() -> None:
    assert iso_utc(0.0) == "1970-01-01T00:00:00.000+00:00"
