"""Scene runtime driver with fake director, renderer and media: threads, ordering, commit rules.

The fakes stand in for the services only; every scheduling and commit decision is the real
coordinator's. Waits use the runtime's own state-change signal (no sleeps).
"""

import hashlib
import os
import shutil
import threading
from pathlib import Path

import pytest

from i_am_the_director_now.domain.runtime import (
    NormalizedUpload,
    Published,
    SceneRuntime,
    StagedAnchor,
    StagedIdle,
    SubmissionRejected,
)
from i_am_the_director_now.domain.types import TERMINAL_PHASES, EpochStatus, Phase
from i_am_the_director_now.inference import recipe
from i_am_the_director_now.inference.client import WorkerJobError
from i_am_the_director_now.inference.protocol import MEDIA_FORMAT_MP4, Complete, ErrorMessage, RenderRequest
from i_am_the_director_now.steering.director import DirectorResult, DirectorSource, DirectorTimings

GPU = "ltx25-distilled@0123456789ab"
DIRECTOR = "gemma4-e2b-qat@abcdef012345"
PROMPT_1, PROMPT_2 = hashlib.sha256(b"p1").hexdigest(), hashlib.sha256(b"p2").hexdigest()
SEED = "he smiles and slowly turns his head toward the window"
TIMEOUT = 30.0
LIFECYCLE = ["received", "queued", "directing", "directed", "rendering", "packaged", "validated", "published"]


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class FakeDirector:
    def __init__(self) -> None:
        self.bundle_id = DIRECTOR
        self.prompt_sha = PROMPT_1
        self.calls: list[tuple] = []
        self.gate: threading.Event | None = None

    def current_prompt_sha(self) -> str:
        return self.prompt_sha

    def _result(self, mode, text, image, anchor, epoch, ctx_rev, sha) -> DirectorResult:
        if self.gate is not None:
            assert self.gate.wait(TIMEOUT)
        source = DirectorSource("anchor" if anchor else "upload", str(image), _sha(image), anchor and anchor.anchor_id,
                                anchor and anchor.revision, epoch, ctx_rev, sha, self.bundle_id)  # fmt: skip
        prompt = f"Test prompt for: {text}. The camera holds a static frame."
        return DirectorResult(mode, text, prompt, True, None, None, source, DirectorTimings(12.0), None)

    def resolve_opening(self, image, seed_prompt, prompt_sha):
        self.calls.append(("opening", seed_prompt, prompt_sha))
        return self._result("seeded_opening", seed_prompt, image, None, 0, None, prompt_sha)

    def resolve_direction(self, anchor, instruction, context, prompt_sha):
        self.calls.append(("continuation", instruction, prompt_sha, anchor.anchor_id, context.context_revision))
        return self._result("continuation", instruction, anchor.path, anchor, context.epoch, context.context_revision,
                            prompt_sha)  # fmt: skip


class FakeRenderer:
    """Records requests; at most one render may run at a time (asserted)."""

    def __init__(self) -> None:
        self.requests: list[RenderRequest] = []
        self.gates: dict[str, threading.Event] = {}  # mode -> gate
        self.fail_prompts: set[str] = set()
        self._running = threading.Lock()
        self.overlaps = 0

    def render(self, request: RenderRequest, *, timeout_s: float) -> Complete:
        if not self._running.acquire(blocking=False):
            self.overlaps += 1
            raise AssertionError("two GPU renders at once")
        try:
            self.requests.append(request)
            gate = self.gates.get(request.mode)
            if gate is not None:
                assert gate.wait(TIMEOUT)
            if any(p in request.prompt for p in self.fail_prompts):
                raise WorkerJobError(ErrorMessage(request.job_id, "INTERNAL", "scripted render failure", False))
            out = Path(request.output_dir)
            out.mkdir(parents=True, exist_ok=True)
            media = out / f"{request.job_id}.mp4"
            media.write_bytes(f"render {request.job_id} {request.prompt}".encode())
            return Complete(
                request.job_id, request.revision, request.mode, request.model_bundle_id, os.path.realpath(media),
                MEDIA_FORMAT_MP4, request.width, request.height, request.width // 2, request.height // 2, request.fps,
                request.frames, True, 48000, request.frames / request.fps,
                {"conditioning_ms": 1.0, "diffusion_ms": 2.0, "decode_ms": 1.0, "encode_ms": 1.0, "total_ms": 5.0},
                1, 1, 1, 1, 1, 0, 4242, 1, 1, len(self.requests),
            )  # fmt: skip
        finally:
            self._running.release()


class FakeMedia:
    def __init__(self, root: Path) -> None:
        self.uploads_root, self.staging_root = root / "uploads", root / "staging"
        self.published_root = root / "published"
        for d in (self.uploads_root, self.staging_root, self.published_root):
            d.mkdir(parents=True)
        self.packaged: dict[str, DirectorResult | None] = {}

    def normalize_upload(self, source, dest):
        shutil.copyfile(source, dest)
        return NormalizedUpload(Path(dest), _sha(dest))

    def package(self, request, result, direction):
        staging = self.staging_root / request.job_id
        Path(result.media_path).rename(staging / "action.mp4")
        anchor = staging / "anchor.png"
        anchor.write_bytes(f"last frame of {request.job_id}".encode())
        self.packaged[request.job_id] = direction
        return StagedAnchor(anchor, _sha(anchor))

    def _idle(self, staging: Path, anchor: Path, renderer) -> StagedIdle:
        request = RenderRequest.idle(
            anchor_path=os.path.realpath(anchor), job_id=f"{staging.name}-idle", revision=renderer.revision,
            model_bundle_id=renderer.model_bundle_id, prompt=recipe.IDLE_PROMPT, seed=1,
            output_dir=os.path.realpath(renderer.output_dir),
        )  # fmt: skip
        done = renderer.render(request)
        os.replace(done.media_path, staging / "idle.mp4")
        shutil.rmtree(renderer.output_dir)
        return StagedIdle(_sha(anchor), "ltx")

    def build_initial_idle(self, anchor, staging_dir, renderer):
        staging_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(anchor, staging_dir / "anchor.png")
        return self._idle(staging_dir, staging_dir / "anchor.png", renderer)

    def build_idle(self, staging_dir, anchor, renderer):
        return self._idle(staging_dir, anchor, renderer)

    def publish(self, staging_dir, bundle_id):
        target = self.published_root / bundle_id
        kind = "action+idle" if (staging_dir / "action.mp4").exists() else "initial-idle"
        os.rename(staging_dir, target)
        return Published(target, kind, target / "anchor.png", _sha(target / "anchor.png"))

    def discard(self, staging_dir):
        shutil.rmtree(staging_dir, ignore_errors=True)


@pytest.fixture
def rig(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    for name in ("portrait", "table", "kitchen"):
        (images / f"{name}.png").write_bytes(f"pixels of {name}".encode())
    director, renderer, media = FakeDirector(), FakeRenderer(), FakeMedia(tmp_path / "media")
    runtime = SceneRuntime(director=director, renderer=renderer, media=media, gpu_bundle_id=GPU)
    yield runtime, director, renderer, media, images
    runtime.close()
    assert not runtime._director_lane.thread.is_alive() and not runtime._gpu_lane.thread.is_alive()
    assert runtime.faults == []


def _phases(runtime: SceneRuntime, revision: int) -> list[str]:
    return [e.data["phase"] for e in runtime.events_after(0) if e.kind == "revision.phase" and e.revision == revision]


def _status(revision: int, phase: Phase):
    return lambda snap: snap.record(revision) is not None and snap.record(revision).status is phase


def test_seeded_then_literal_then_continuation_with_ordered_events(rig) -> None:
    runtime, director, renderer, media, images = rig
    r0 = runtime.submit_seed(images / "portrait.png", SEED)
    rec0 = runtime.wait_for_revision(r0, TIMEOUT)
    assert rec0.status is Phase.PUBLISHED and rec0.kind == "seeded_opening"
    upload_sha = hashlib.sha256(b"pixels of portrait").hexdigest()
    assert rec0.result.next_anchor_sha256 != upload_sha and rec0.boundary_anchor_sha256 == upload_sha

    # Literal epoch; the continuation arrives before its A0 idle exists.
    renderer.gates["idle"] = gate = threading.Event()
    r1 = runtime.submit_seed(images / "table.png")
    r2 = runtime.submit_instruction("set the table")
    snap = runtime.wait_until(_status(r2, Phase.DIRECTED), TIMEOUT)  # directed against A0 while the idle renders
    assert snap.record(r1).status is Phase.RENDERING and snap.active.stage == "idle"
    assert [r.mode for r in renderer.requests][-1] == "idle"  # no continuation dispatched yet
    gate.set()
    rec2 = runtime.wait_for_revision(r2, TIMEOUT)
    rec1 = runtime.snapshot().record(r1)
    assert rec1.status is Phase.PUBLISHED and rec2.status is Phase.PUBLISHED

    assert [r.mode for r in renderer.requests] == ["seeded_opening", "idle", "idle", "continuation", "idle"]
    assert renderer.overlaps == 0
    cont = renderer.requests[3]
    a0_published = media.published_root / rec1.result.bundle_id / "anchor.png"
    assert cont.conditioning[0].path == os.path.realpath(a0_published)
    assert _sha(a0_published) == rec1.result.next_anchor_sha256 == rec2.boundary_anchor_sha256
    assert cont.prompt == rec2.resolved_prompt and rec2.instruction == "set the table"
    assert media.packaged[rec2.job_id].original_text == "set the table"  # provenance reaches packaging
    assert director.calls[1][3] == rec1.result.next_anchor_id  # the director saw A0

    events = runtime.events_after(0)
    assert [e.seq for e in events] == list(range(1, len(events) + 1))
    for revision in (r0, r2):
        assert _phases(runtime, revision) == LIFECYCLE
    assert _phases(runtime, r1) == ["received", "queued", "rendering", "validated", "published"]
    published = [e.data["bundle_id"] for e in events if e.kind == "bundle.published"]
    assert published == [rec0.result.bundle_id, rec1.result.bundle_id, rec2.result.bundle_id]
    assert sorted(p.name for p in media.published_root.iterdir()) == sorted(published)
    # The in-memory store (S10 seam) holds every record and commit.
    assert {r0, r1, r2} <= set(runtime.store.records) and len(runtime.store.commits) == 3
    snap = runtime.snapshot()
    assert snap.head_bundle_id == rec2.result.bundle_id and snap.context.recent_beats[-1].requested == "set the table"
    assert snap.to_json()["head_anchor"]["anchor_id"] == rec2.result.next_anchor_id


def test_newest_instruction_supersedes_pending_without_interrupting_the_active_render(rig) -> None:
    runtime, _, renderer, media, images = rig
    runtime.wait_for_revision(runtime.submit_seed(images / "table.png"), TIMEOUT)
    renderer.gates["continuation"] = gate = threading.Event()
    ra = runtime.submit_instruction("set the table")
    runtime.wait_until(_status(ra, Phase.RENDERING), TIMEOUT)
    rb = runtime.submit_instruction("pour the wine")
    rc = runtime.submit_instruction("light the candles")
    assert runtime.snapshot().record(rb).status is Phase.SUPERSEDED
    gate.set()
    assert runtime.wait_for_revision(rc, TIMEOUT).status is Phase.PUBLISHED
    snap = runtime.snapshot()
    assert snap.record(ra).status is Phase.PUBLISHED
    prompts = [r.prompt for r in renderer.requests if r.mode == "continuation"]
    assert ["set the table" in prompts[0], "light the candles" in prompts[1], len(prompts)] == [True, True, 2]
    assert snap.record(rc).boundary_anchor_sha256 == snap.record(ra).result.next_anchor_sha256


def test_new_upload_discards_the_stale_in_flight_render(rig) -> None:
    runtime, _, renderer, media, images = rig
    runtime.wait_for_revision(runtime.submit_seed(images / "table.png"), TIMEOUT)
    renderer.gates["continuation"] = gate = threading.Event()
    ra = runtime.submit_instruction("set the table")
    snap = runtime.wait_until(_status(ra, Phase.RENDERING), TIMEOUT)
    stale_job = snap.active.job_id
    r_new = runtime.submit_seed(images / "kitchen.png")
    assert runtime.snapshot().record(ra).status is Phase.SUPERSEDED
    gate.set()
    assert runtime.wait_for_revision(r_new, TIMEOUT).status is Phase.PUBLISHED
    snap = runtime.snapshot()
    assert snap.epoch == 2 and snap.epoch_status is EpochStatus.READY
    assert snap.head_anchor.sha256 == hashlib.sha256(b"pixels of kitchen").hexdigest()
    assert not (media.staging_root / stale_job).exists() and not (media.published_root / stale_job).exists()
    assert any(e.kind == "job.discarded" and e.data["job_id"] == stale_job for e in runtime.events_after(0))


def test_render_failure_keeps_the_published_head(rig) -> None:
    runtime, _, renderer, media, images = rig
    runtime.wait_for_revision(runtime.submit_seed(images / "table.png"), TIMEOUT)
    head = runtime.snapshot().head_anchor
    renderer.fail_prompts.add("set the table")
    ra = runtime.submit_instruction("set the table")
    record = runtime.wait_for_revision(ra, TIMEOUT)
    assert record.status is Phase.FAILED and "scripted render failure" in record.error
    snap = runtime.snapshot()
    assert snap.head_anchor == head and snap.epoch_status is EpochStatus.READY
    assert not (media.staging_root / record.job_id).exists()
    rb = runtime.submit_instruction("pour the wine")
    assert runtime.wait_for_revision(rb, TIMEOUT).boundary_anchor_sha256 == head.sha256


def test_prompt_edit_before_dispatch_re_resolves_the_instruction(rig) -> None:
    runtime, director, renderer, _, images = rig
    renderer.gates["idle"] = gate = threading.Event()
    runtime.submit_seed(images / "table.png")
    r1 = runtime.submit_instruction("set the table")
    runtime.wait_until(_status(r1, Phase.DIRECTED), TIMEOUT)
    director.prompt_sha = PROMPT_2  # the user saves an edited system prompt
    gate.set()
    record = runtime.wait_for_revision(r1, TIMEOUT)
    assert record.status is Phase.PUBLISHED and record.director_prompt_sha256 == PROMPT_2
    assert [c[2] for c in director.calls if c[0] == "continuation"] == [PROMPT_1, PROMPT_2]
    kinds = [e.kind for e in runtime.events_after(0)]
    assert "director.prompt" in kinds and "revision.proposal_discarded" in kinds


def test_submissions_without_a_scene_are_rejected(rig) -> None:
    runtime = rig[0]
    with pytest.raises(SubmissionRejected):
        runtime.submit_instruction("set the table")
    assert runtime.snapshot().records == () and all(e.kind != "revision.phase" for e in runtime.events_after(0))


def test_a_new_launch_never_reuses_ids_already_in_the_media_tree(tmp_path) -> None:
    # A previous launch published e0002-r000005 and left e0003-r000007 in staging; the counters
    # restart with every launch until S10, so ids must continue past them (S08 real-run defect).
    media = FakeMedia(tmp_path / "media")
    (media.published_root / "e0002-r000005-action").mkdir()
    (media.staging_root / "e0003-r000007-a0idle").mkdir()
    (media.published_root / "not-a-job-id").mkdir()
    image = tmp_path / "table.png"
    image.write_bytes(b"pixels of table")
    runtime = SceneRuntime(director=FakeDirector(), renderer=FakeRenderer(), media=media, gpu_bundle_id=GPU)
    try:
        revision = runtime.submit_seed(image)
        record = runtime.wait_for_revision(revision, TIMEOUT)
        assert (record.epoch, record.revision) == (4, 8)
        assert record.status is Phase.PUBLISHED and record.result.bundle_id == "e0004-r000008-a0idle"
        assert (media.published_root / "e0002-r000005-action").is_dir()  # untouched
    finally:
        runtime.close()
    assert runtime.faults == []


def test_wait_and_events_use_the_state_change_signal(rig) -> None:
    runtime, _, _, _, images = rig
    seen = runtime.events_after(0)
    assert seen == []
    revision = runtime.submit_seed(images / "table.png")
    first = runtime.events_after(0, timeout_s=TIMEOUT)
    assert first and first[0].kind == "scene.epoch" and first[0].revision == revision
    runtime.wait_until(lambda s: all(r.status in TERMINAL_PHASES for r in s.records), TIMEOUT)


def test_domain_never_imports_torch() -> None:
    import subprocess
    import sys

    code = (
        "import sys, i_am_the_director_now.domain.coordinator, i_am_the_director_now.domain.runtime;"
        "print('torch' in sys.modules)"
    )
    out = subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, check=True, creationflags=0x08000000
    )
    assert out.stdout.strip() == "False"


def test_coordinator_is_pure() -> None:
    import ast

    import i_am_the_director_now.domain.coordinator as coordinator
    import i_am_the_director_now.domain.types as types

    allowed = {"__future__", "hashlib", "re", "dataclasses", "enum", "typing",
               "i_am_the_director_now.domain.types", "i_am_the_director_now.steering.scene_context"}  # fmt: skip
    for module in (coordinator, types):
        tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
        imported = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        imported |= {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        assert imported <= allowed, imported - allowed



def test_a_driver_defect_on_a_lane_is_surfaced_and_the_lane_survives(rig) -> None:
    runtime, _, _, _, images = rig
    runtime.wait_for_revision(runtime.submit_seed(images / "table.png"), TIMEOUT)
    deliver = runtime._deliver

    def broken(event):
        if type(event).__name__ == "DirectionResolved":
            raise RuntimeError("injected driver defect")
        return deliver(event)

    runtime._deliver = broken  # the director lane's report of its result fails
    runtime.submit_instruction("set the table")
    runtime.wait_until(lambda _: bool(runtime.faults), TIMEOUT)
    assert "scene-director" in runtime.faults[0] and "injected driver defect" in runtime.faults[0]
    assert runtime._director_lane.thread.is_alive()
    runtime.faults.clear()
