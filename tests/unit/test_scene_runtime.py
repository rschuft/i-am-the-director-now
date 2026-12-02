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

from i_am_the_director_now.application.runtime import (
    NormalizedUpload,
    Published,
    SceneRuntime,
    StagedAnchor,
    SubmissionRejected,
)
from i_am_the_director_now.domain.types import TERMINAL_PHASES, EpochStatus, Phase, RenderProfile, SeedMode
from i_am_the_director_now.inference import recipe
from i_am_the_director_now.inference.client import WorkerJobError
from i_am_the_director_now.inference.protocol import MEDIA_FORMAT_MP4, Complete, ErrorMessage, MotionPrefix, RenderRequest
from i_am_the_director_now.media.prefix import PrefixChoice, first_frame
from i_am_the_director_now.persistence.recovery import INTERRUPTED_ERROR
from i_am_the_director_now.persistence.store import MediaRoots, SqliteSceneStore
from i_am_the_director_now.server.views import last_error_text
from i_am_the_director_now.steering.director import Director, DirectorResult, DirectorSource, DirectorTimings
from i_am_the_director_now.steering.llama_server import ChatReply
from i_am_the_director_now.steering.prompt_loader import PromptLoader
from i_am_the_director_now.steering.scene_context import SceneBeat
from i_am_the_director_now.application.runtime_ports import DirectorCannot, MediaCannot, RendererCannot
from tests.unit.director_replies import description, reply

GPU = "ltx25-distilled@0123456789ab"
LEGACY = recipe.SEGMENT_FRAMES  # post-S13 D6: these scenes pin the pre-D6 length (tests/unit/test_length_parts.py covers D6)
DIRECTOR = "gemma4-e2b-qat@abcdef012345"
PROMPT_1, PROMPT_2 = hashlib.sha256(b"p1").hexdigest(), hashlib.sha256(b"p2").hexdigest()
SEED = "he smiles and slowly turns his head toward the window"
TIMEOUT = 30.0
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"  # enough for the real director's image check (no decoding)
LIFECYCLE =["received", "queued", "directing", "directed", "rendering", "packaged", "validated", "published"]


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class FakeDirector(DirectorCannot):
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


class FakeRenderer(RendererCannot):
    """Records requests; at most one render may run at a time (asserted)."""

    def __init__(self) -> None:
        self.requests: list[RenderRequest] = []
        self.gates: dict[str, threading.Event] = {}  # mode -> gate
        self.fail_prompts: set[str] = set()
        self._running = threading.Lock()
        self.overlaps = 0
        self.ignore_prefix = False  # a defective worker that does not drop a motion prefix's frames

    def render(self, request: RenderRequest, *, timeout_s: float, on_progress=None) -> Complete:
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
            frames = request.frames if self.ignore_prefix else request.output_frames
            return Complete(
                request.job_id, request.revision, request.mode, request.model_bundle_id, os.path.realpath(media),
                MEDIA_FORMAT_MP4, request.width, request.height, request.width // 2, request.height // 2, request.fps,
                frames, True, 48000, frames / request.fps,
                {"conditioning_ms": 1.0, "diffusion_ms": 2.0, "decode_ms": 1.0, "encode_ms": 1.0, "total_ms": 5.0},
                1, 1, 1, 1, 1, 0, 4242, 1, 1, len(self.requests),
            )  # fmt: skip
        finally:
            self._running.release()


class FakeMedia(MediaCannot):
    def __init__(self, root: Path) -> None:
        self.uploads_root, self.staging_root = root / "uploads", root / "staging"
        self.published_root = root / "published"
        for d in (self.uploads_root, self.staging_root, self.published_root):
            d.mkdir(parents=True)
        self.packaged: dict[str, DirectorResult | None] = {}
        self.prefix_frames = recipe.MOTION_PREFIX_FRAMES  # 0: the head action's tail is unusable
        self.prefix_calls: list[tuple[Path, str]] = []
        self.anchor_gate: threading.Event | None = None  # holds an image-only opening while it stages

    def normalize_upload(self, source, dest, *, width=576, height=320):
        shutil.copyfile(source, dest)
        return NormalizedUpload(Path(dest), _sha(dest))

    def package(self, request, result, direction):
        staging = self.staging_root / request.job_id
        Path(result.media_path).rename(staging / "action.mp4")
        anchor = staging / "anchor.png"
        anchor.write_bytes(PNG_MAGIC + f"last frame of {request.job_id}".encode())
        (staging / "conditioning.sha256").write_text(_sha(request.conditioning[0].path))
        self.packaged[request.job_id] = direction
        return StagedAnchor(anchor, _sha(anchor))

    def stage_anchor(self, job_id, anchor, *, width, height):
        if self.anchor_gate is not None:
            assert self.anchor_gate.wait(TIMEOUT)
        staging = self.staging_root / job_id
        staging.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(anchor, staging / "anchor.png")
        return StagedAnchor(staging / "anchor.png", _sha(staging / "anchor.png"))

    def motion_prefix(self, anchor, anchor_sha256):
        self.prefix_calls.append((Path(anchor), anchor_sha256))
        action = Path(anchor).parent / "action.mp4"
        if not self.prefix_frames or not action.is_file():
            return first_frame("anchor", "fake: no usable action tail")
        prefix = MotionPrefix(os.path.realpath(action), recipe.SEGMENT_FRAMES - self.prefix_frames - 1,
                              self.prefix_frames, recipe.MOTION_PREFIX_STRENGTH)  # fmt: skip
        return PrefixChoice(prefix, {"mode": "motion_prefix", "frames": self.prefix_frames,
                                     "bundle_id": Path(anchor).parent.name})  # fmt: skip

    def publish(self, staging_dir, bundle_id):
        target = self.published_root / bundle_id
        kind = "action" if (staging_dir / "action.mp4").exists() else "anchor"
        os.rename(staging_dir, target)
        return Published(target, kind, target / "anchor.png", _sha(target / "anchor.png"))

    def inspect_published(self, bundle_id):
        target = self.published_root / bundle_id
        marker = target / "conditioning.sha256"  # present in every action bundle this fake packages
        if not (target / "anchor.png").is_file() or (marker.exists() and not (target / "action.mp4").is_file()):
            return None
        action = (target / "action.mp4").exists()
        conditioning = marker.read_text() if action else None
        kind = "action" if action else "anchor"
        return Published(target, kind, target / "anchor.png", _sha(target / "anchor.png"), conditioning)

    def discard(self, staging_dir):
        shutil.rmtree(staging_dir, ignore_errors=True)


@pytest.fixture
def rig(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    for name in ("portrait", "table", "kitchen"):
        (images / f"{name}.png").write_bytes(f"pixels of {name}".encode())
    director, renderer, media = FakeDirector(), FakeRenderer(), FakeMedia(tmp_path / "media")
    runtime = SceneRuntime(director=director, renderer=renderer, media=media, gpu_bundle_id=GPU, fixed_length=LEGACY)
    yield runtime, director, renderer, media, images
    runtime.close()
    assert not runtime._director_lane.thread.is_alive() and not runtime._gpu_lane.thread.is_alive()
    assert runtime.faults == []


def _without_reference(conditioning: dict) -> dict:
    return {k: v for k, v in conditioning.items() if k != "reference"}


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

    # Literal epoch; the continuation arrives while its A0 is still being staged.
    media.anchor_gate = gate = threading.Event()
    r1 = runtime.submit_seed(images / "table.png")
    r2 = runtime.submit_instruction("set the table")
    snap = runtime.wait_until(_status(r2, Phase.DIRECTED), TIMEOUT)  # directed against A0 while it is staged
    assert snap.record(r1).status is Phase.RENDERING and snap.active.stage == "anchor"
    assert [r.mode for r in renderer.requests] == ["seeded_opening"]  # no continuation dispatched yet
    gate.set()
    rec2 = runtime.wait_for_revision(r2, TIMEOUT)
    rec1 = runtime.snapshot().record(r1)
    assert rec1.status is Phase.PUBLISHED and rec2.status is Phase.PUBLISHED

    assert [r.mode for r in renderer.requests] == ["seeded_opening", "continuation"]  # a literal A0 renders nothing
    assert renderer.overlaps == 0
    cont = renderer.requests[1]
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
    # The store (a private in-memory SQLite database here) holds every record and the head.
    stored = {r.revision: r for r in runtime.store.records()}
    assert {r0, r1, r2} <= set(stored) and stored[r2] == rec2
    assert runtime.store.session(rec2.epoch).head_bundle_id == rec2.result.bundle_id
    snap = runtime.snapshot()
    assert runtime.store.scene_context(snap.epoch) == snap.context  # the builder agrees with the live context
    assert snap.head_bundle_id == rec2.result.bundle_id and snap.context.recent_beats[-1].requested == "set the table"
    assert snap.to_json()["head_anchor"]["anchor_id"] == rec2.result.next_anchor_id


def test_later_instructions_queue_in_order_without_interrupting_the_active_render(rig) -> None:
    # Post-S13 W2 (the Owner's decision): several entered directions queue; each becomes its own segment, in order.
    runtime, _, renderer, media, images = rig
    runtime.wait_for_revision(runtime.submit_seed(images / "table.png"), TIMEOUT)
    renderer.gates["continuation"] = gate = threading.Event()
    ra = runtime.submit_instruction("set the table")
    runtime.wait_until(_status(ra, Phase.RENDERING), TIMEOUT)
    rb = runtime.submit_instruction("pour the wine")
    rc = runtime.submit_instruction("light the candles")
    snap = runtime.snapshot()
    assert snap.record(rb).status is Phase.QUEUED and (snap.pending_revision, snap.queued_revisions) == (rb, (rc,))
    gate.set()
    assert runtime.wait_for_revision(rc, TIMEOUT).status is Phase.PUBLISHED
    snap = runtime.snapshot()
    assert snap.record(ra).status is Phase.PUBLISHED and snap.record(rb).status is Phase.PUBLISHED
    prompts = [r.prompt for r in renderer.requests if r.mode == "continuation"]
    assert len(prompts) == 3 and [w in p for w, p in zip(("set the table", "pour the wine", "light the candles"),
                                                           prompts, strict=True)] == [True] * 3  # fmt: skip
    assert snap.record(rb).boundary_anchor_sha256 == snap.record(ra).result.next_anchor_sha256
    assert snap.record(rc).boundary_anchor_sha256 == snap.record(rb).result.next_anchor_sha256
    assert renderer.overlaps == 0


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


def test_a_continuation_continues_from_the_tail_of_the_previous_action(rig) -> None:
    runtime, _, renderer, media, images = rig
    r0 = runtime.wait_for_revision(runtime.submit_seed(images / "table.png", SEED), TIMEOUT)
    head = runtime.snapshot().head_anchor
    ra = runtime.submit_instruction("set the table")
    record = runtime.wait_for_revision(ra, TIMEOUT)
    assert record.status is Phase.PUBLISHED
    a0_bundle = media.published_root / r0.result.bundle_id
    assert media.prefix_calls == [(Path(os.path.realpath(a0_bundle / "anchor.png")), head.sha256)]
    cont = next(r for r in renderer.requests if r.mode == "continuation")
    # The 24 frames before the previous action's last frame, then that last frame (the anchor).
    assert cont.prefix == MotionPrefix(os.path.realpath(a0_bundle / "action.mp4"), 263, 24, 1.0)
    assert cont.conditioning[0].path == os.path.realpath(a0_bundle / "anchor.png")
    assert (cont.frames, cont.output_frames) == (recipe.CONTINUATION_RENDER_FRAMES, recipe.SEGMENT_FRAMES)
    assert all(r.prefix is None for r in renderer.requests if r.mode != "continuation")
    expected = {"mode": "motion_prefix", "frames": 24, "bundle_id": r0.result.bundle_id}
    assert _without_reference(record.conditioning) == expected and record.render_profile.frames == recipe.SEGMENT_FRAMES
    assert runtime.store.load_record(ra).conditioning == record.conditioning  # recorded per revision
    assert r0.conditioning["mode"] == "first_frame"  # the opening had nothing before it
    # The next continuation continues from the tail of the action just published.
    rb = runtime.submit_instruction("pour the wine")
    assert runtime.wait_for_revision(rb, TIMEOUT).conditioning["bundle_id"] == record.result.bundle_id


def test_without_a_usable_action_tail_the_anchor_alone_conditions(rig) -> None:
    runtime, _, renderer, media, images = rig
    opening = runtime.wait_for_revision(runtime.submit_seed(images / "portrait.png", SEED), TIMEOUT)
    assert opening.conditioning["mode"] == "first_frame" and opening.conditioning["image"] == "upload"
    media.prefix_frames = 0  # e.g. the previous action no longer verifies
    ra = runtime.submit_instruction("he smiles")
    record = runtime.wait_for_revision(ra, TIMEOUT)
    assert record.status is Phase.PUBLISHED
    assert _without_reference(record.conditioning) == {"mode": "first_frame", "image": "anchor",
                                                       "reason": "fake: no usable action tail"}  # fmt: skip
    assert record.conditioning["reference"]["mode"] == "guide"  # the reference guide does not need the prefix
    cont = next(r for r in renderer.requests if r.mode == "continuation")
    assert cont.prefix is None and (cont.frames, cont.output_frames) == (recipe.OPENING_RENDER_FRAMES, recipe.SEGMENT_FRAMES)
    assert RenderRequest.from_json(cont.to_json()) == cont and "prefix" not in cont.to_json()  # protocol 1 as before


def test_a_render_that_keeps_the_prefix_frames_is_not_published(rig) -> None:
    runtime, _, renderer, media, images = rig
    runtime.wait_for_revision(runtime.submit_seed(images / "table.png"), TIMEOUT)
    head = runtime.snapshot().head_anchor
    renderer.ignore_prefix = True
    ra = runtime.submit_instruction("set the table")
    record = runtime.wait_for_revision(ra, TIMEOUT)
    assert record.status is Phase.FAILED and "not a valid segment length" in record.error  # 313 frames kept
    assert runtime.snapshot().head_anchor == head


def test_prompt_edit_before_dispatch_re_resolves_the_instruction(rig) -> None:
    runtime, director, renderer, media, images = rig
    media.anchor_gate = gate = threading.Event()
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
    runtime = SceneRuntime(director=FakeDirector(), renderer=FakeRenderer(), media=media, gpu_bundle_id=GPU,
                           fixed_length=LEGACY)  # fmt: skip
    try:
        revision = runtime.submit_seed(image)
        record = runtime.wait_for_revision(revision, TIMEOUT)
        assert (record.epoch, record.revision) == (4, 8)
        assert record.status is Phase.PUBLISHED and record.result.bundle_id == "e0004-r000008-anchor"
        # S12: the startup reclaimer removed the orphans; their ids stay reserved (asset journal).
        assert not (media.published_root / "e0002-r000005-action").exists()
        assert not (media.staging_root / "e0003-r000007-a0idle").exists()
        assert runtime.store.load_state().max_revision == 8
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
        "import sys, i_am_the_director_now.domain.coordinator, i_am_the_director_now.application.runtime;"
        "print('torch' in sys.modules)"
    )
    out = subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, check=True, creationflags=0x08000000
    )
    assert out.stdout.strip() == "False"


def _imports(path: Path) -> set[str]:
    import ast

    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert node.level == 0, f"{path.name}: a relative import"
            names.add(node.module or "")
            if node.module == "i_am_the_director_now.domain":  # ``from i_am_the_director_now.domain import x``
                names |= {f"i_am_the_director_now.domain.{a.name}" for a in node.names}
    return names


def test_domain_is_pure() -> None:
    """W46b (F2 (b)): every module of ``domain/`` (the coordinator and the pure rules beside it) imports only the
    standard library, ``domain`` itself and the two steering modules it shares types with; so do those two. The
    runtime and the other application modules live in ``application/``. Imports inside functions count too."""
    import sys

    import i_am_the_director_now.domain as domain
    import i_am_the_director_now.steering.scene_context as scene_context
    import i_am_the_director_now.steering.typed_words as typed_words

    shared = {"i_am_the_director_now.steering.scene_context",
              "i_am_the_director_now.steering.typed_words"}  # W20: a direct prompt's lines as one paragraph
    files = sorted(Path(domain.__file__).parent.glob("*.py"))
    assert len(files) >= 13 and "coordinator.py" in {f.name for f in files}
    found = {}
    for path in (*files, Path(scene_context.__file__), Path(typed_words.__file__)):
        outside = {name for name in _imports(path) if name.split(".")[0] not in sys.stdlib_module_names
                   and name != "i_am_the_director_now.domain" and not name.startswith("i_am_the_director_now.domain.")
                   and name not in shared}  # fmt: skip
        if outside:
            found[path.name] = sorted(outside)
    assert found == {}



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


# --- restart recovery (S10) ------------------------------------------------------------------

SITS = "she sits down and looks out the window"
GOOD_PROMPT = "In the same steady shot, the person moves calmly and naturally, with soft room sounds, then settles."
# W22: the reply form (what changes, the scene description, the prompt).
GOOD_REPLY = reply(GOOD_PROMPT, persons=("A person in a grey sweater.",), place="A dim cafe with a round table.")
A1 = "e0001-r000002-action"


class ComposingDirector(DirectorCannot):
    """The real :class:`Director` over a capturing transport: each request's exact chat payload."""

    def __init__(self, root: Path) -> None:
        root.mkdir(parents=True, exist_ok=True)
        default = root / "director.default.md"
        default.write_text("# Director\nReturn ONLY a short cinematic prompt.", encoding="utf-8")
        self.prompts = PromptLoader(default, root / "director.md")
        self.bundle_id = DIRECTOR
        self.payloads: list[dict] = []
        self.director = Director(self, self.prompts, DIRECTOR)

    def chat(self, payload, timeout_s):
        self.payloads.append(payload)
        return ChatReply(GOOD_REPLY, "stop", {}, None)

    def current_prompt_sha(self):
        return self.prompts.current().sha256

    def resolve_opening(self, image, seed_prompt, prompt_sha):
        return self.director.resolve_opening(image, seed_prompt, prompt_sha)

    def resolve_direction(self, anchor, instruction, context, prompt_sha):
        return self.director.resolve_direction(anchor, instruction, context, prompt_sha)


class CrashBeforeCommit(SqliteSceneStore):
    """Fails the database commit of one bundle: the rename happened, the commit did not."""

    crash_bundle: str | None = None

    def save_step(self, step, **kw):
        if step.commit is not None and step.commit[1] == self.crash_bundle:
            raise RuntimeError("simulated crash between the publish rename and the database commit")
        super().save_step(step, **kw)


class Site:
    """One installation's state on disk (media tree + state.sqlite3); runtimes come and go."""

    def __init__(self, root: Path, *, composing: bool = False, director_cls: type | None = None) -> None:
        self.root = root
        self.director_cls = director_cls or ComposingDirector
        self.media = FakeMedia(root / "media")
        self.db = root / "data" / "state.sqlite3"
        self.image, self.portrait = root / "table.png", root / "portrait.png"
        self.image.write_bytes(PNG_MAGIC + b"pixels of table")
        self.portrait.write_bytes(PNG_MAGIC + b"pixels of portrait")
        self.composing = composing
        self.renderer = FakeRenderer()
        self.director = None

    def start(self, store_cls=SqliteSceneStore) -> SceneRuntime:
        """A fresh launch: a new director, the same media tree and database."""
        self.director = self.director_cls(self.root / "prompts") if self.composing else FakeDirector()
        store = store_cls.open(self.db, MediaRoots.of(self.media))
        return SceneRuntime(director=self.director, renderer=self.renderer, media=self.media, gpu_bundle_id=GPU,
                            store=store, fixed_length=LEGACY)  # fmt: skip


def _published(runtime: SceneRuntime, revision: int):
    record = runtime.wait_for_revision(revision, TIMEOUT)
    assert record.status is Phase.PUBLISHED, record
    return record


def _stop_mid_job(runtime: SceneRuntime, gate: threading.Event) -> None:
    """The app stops while the GPU lane still runs a job; that job's result arrives after close."""
    runtime.close(timeout_s=0.05)
    gate.set()
    runtime._gpu_lane.thread.join(TIMEOUT)
    assert not runtime._gpu_lane.thread.is_alive()


def test_restart_restores_the_head_and_the_next_director_input_is_unchanged(tmp_path) -> None:
    # Reference: one uninterrupted launch.
    ref = Site(tmp_path / "ref", composing=True)
    rt = ref.start()
    try:
        _published(rt, rt.submit_seed(ref.image))
        _published(rt, rt.submit_instruction("set the table"))
        r3_ref = rt.submit_instruction(SITS)
        _published(rt, r3_ref)
        reference = ref.director.payloads[-1]
        ref_render = ref.renderer.requests[-1]  # the continuation
    finally:
        rt.close()

    # The same session with a clean stop and a new launch between the two directions.
    site = Site(tmp_path / "site", composing=True)
    rt = site.start()
    try:
        _published(rt, rt.submit_seed(site.image))
        r2 = _published(rt, rt.submit_instruction("set the table"))
        before = rt.snapshot()
    finally:
        rt.close()
    rt = site.start()
    try:
        after = rt.snapshot()
        assert (after.head_bundle_id, after.head_revision, after.head_anchor) == (
            before.head_bundle_id, before.head_revision, before.head_anchor)  # fmt: skip
        assert after.epoch == before.epoch and after.mode is SeedMode.LITERAL_ANCHOR
        assert after.epoch_status is EpochStatus.READY and after.active is None and after.pending_revision is None
        assert after.context == before.context and after.context.render() == before.context.render()
        assert after.record(r2.revision) == r2 and after.preview == before.preview  # history and preview restored
        report = rt.recovery
        assert (report.interrupted, report.adopted, report.orphans) == ((), (), ())
        assert report.head_bundle_id == A1 and report.first_ids == {"epoch": 2, "revision": 3, "context_revision": 3}

        r3 = rt.submit_instruction(SITS)
        rec3 = _published(rt, r3)
        assert r3 == r3_ref  # ids continue from the database
        payload = site.director.payloads[-1]  # the restarted director's first request
        assert payload == reference  # byte-identical: system prompt + rebuilt context + head anchor image
        system = payload["messages"][0]["content"]
        assert 'revision 2: requested "set the table"; outcome committed; observed: not visually checked' in system
        render = site.renderer.requests[-1]
        head = site.media.published_root / A1 / "anchor.png"
        assert render.conditioning[0].path == os.path.realpath(head)
        assert _sha(head) == before.head_anchor.sha256 == rec3.boundary_anchor_sha256
        assert (render.job_id, render.prompt, render.seed) == (ref_render.job_id, ref_render.prompt, ref_render.seed)
        assert rt.store.scene_context(rec3.epoch) == rt.snapshot().context
    finally:
        rt.close()
    assert not list(site.root.rglob("*kv*")) and not list(site.root.rglob("*.bin"))  # no cache file anywhere


def test_interrupted_work_is_marked_and_requests_stay_planned(tmp_path) -> None:
    site = Site(tmp_path)
    rt = site.start()
    site.renderer.gates["continuation"] = gate = threading.Event()
    try:
        a0 = _published(rt, rt.submit_seed(site.image))
        r2 = rt.submit_instruction("set the table")
        job = rt.wait_until(_status(r2, Phase.RENDERING), TIMEOUT).active.job_id
        r3 = rt.submit_instruction("pour the wine")  # waiting behind the active render
    finally:
        _stop_mid_job(rt, gate)
    assert rt.store.closed and not (site.media.published_root / job).exists()  # nothing published after close

    rt = site.start()
    try:
        snap = rt.snapshot()
        assert snap.head_bundle_id == a0.result.bundle_id and snap.epoch_status is EpochStatus.READY
        assert snap.active is None  # nothing is resumed
        # The interrupted render is failed as before, never resumed or published ...
        assert rt.recovery.interrupted == (r2,) and rt.recovery.waiting == (r3,) and rt.recovery.held is None
        record = snap.record(r2)
        assert record.status is Phase.FAILED and record.error == INTERRUPTED_ERROR
        assert record.queue == {"interrupted": "restart"}
        assert record.instruction == "set the table"  # kept verbatim, as requested ...
        assert snap.record(r3).status is Phase.QUEUED and snap.record(r3).instruction == "pour the wine"
        assert snap.context.recent_beats == () and snap.context.observed == ()  # ... never asserted
        # ... and (post-S13 W3) it had not failed: a fresh render of it runs first when the queue resumes.
        assert rt.recovery.reruns == (r2,)
        rt.resume_queue()
        rerun = r3 + 1
        rec_rerun = _published(rt, rerun)
        assert rec_rerun.instruction == "set the table" and rec_rerun.queue == {"rerun_of": r2, "auto": "restart"}
        assert rec_rerun.job_id == f"e0001-r{rerun:06d}-action" != job  # a new job, never the interrupted one's
        assert rec_rerun.boundary_anchor_sha256 == a0.result.next_anchor_sha256
        assert rt.store.load_record(r2).queue == {"interrupted": "restart", "rerun_by": rerun}
        rec3 = _published(rt, r3)  # then the waiting one, from the re-run's render
        assert rec3.boundary_anchor_sha256 == rec_rerun.result.next_anchor_sha256
        assert [(o.kind, o.name) for o in rt.recovery.orphans] == [("staging", job)]
        assert not (site.media.staging_root / job).exists()  # reclaimed at startup (S12)
        assert rt.store.assets("orphan") == []
        # Removed at startup ("deleted"), and its row purged by a later run (W46b, F8: gone, its ids under the floors).
        assert rt.gc_startup["reclaimed"]["first"] == [f"staging:{job}"]
        rt.wait_reclaimed()
        assert f"staging:{job}" not in {a["id"] for a in rt.store.assets()}

        r5 = rt.submit_instruction("set the table")
        rec5 = _published(rt, r5)
        assert r5 == rerun + 1 and rec5.job_id == f"e0001-r{r5:06d}-action"
        assert rec5.boundary_anchor_sha256 == rec3.result.next_anchor_sha256
    finally:
        rt.close()
    assert rt.faults == []


def test_a_bundle_published_before_a_crash_is_adopted(tmp_path, caplog) -> None:
    site = Site(tmp_path)
    rt = site.start(CrashBeforeCommit)
    rt.store.crash_bundle = A1
    try:
        _published(rt, rt.submit_seed(site.image))
        r2 = rt.submit_instruction("set the table")
        rt.wait_until(lambda _: rt.storage_fault is not None, TIMEOUT)  # W45: a failed save is a storage fault
        assert "simulated crash" in caplog.text and (site.media.published_root / A1).is_dir()
        assert rt.store.load_record(r2).status is Phase.VALIDATED  # the database never saw the publish
        rt.faults.clear()
    finally:
        rt.close()

    rt = site.start()
    try:
        snap = rt.snapshot()
        assert rt.recovery.adopted == (A1,) and rt.recovery.interrupted == () and rt.recovery.orphans == ()
        assert snap.head_bundle_id == A1 and snap.head_revision == r2 and snap.epoch_status is EpochStatus.READY
        record = snap.record(r2)
        assert record.status is Phase.PUBLISHED and record.result.bundle_id == A1 and record.error is None
        head_sha = _sha(site.media.published_root / A1 / "anchor.png")
        assert record.result.next_anchor_sha256 == snap.head_anchor.sha256 == head_sha
        assert snap.context.recent_beats == (SceneBeat(r2, "set the table", "committed"),)
        assert snap.context.context_revision == 2 and rt.store.scene_context(1) == snap.context
        rec3 = _published(rt, rt.submit_instruction(SITS))
        assert rec3.boundary_anchor_sha256 == head_sha and rec3.context_revision == 2
    finally:
        rt.close()


def test_a_published_bundle_that_does_not_verify_is_reported_not_adopted(tmp_path) -> None:
    site = Site(tmp_path)
    rt = site.start(CrashBeforeCommit)
    rt.store.crash_bundle = A1
    try:
        a0 = _published(rt, rt.submit_seed(site.image))
        r2 = rt.submit_instruction("set the table")
        rt.wait_until(lambda _: rt.storage_fault is not None, TIMEOUT)  # W45: a failed save is a storage fault
        rt.faults.clear()
    finally:
        rt.close()
    (site.media.published_root / A1 / "action.mp4").unlink()  # a damaged bundle

    rt = site.start()
    try:
        snap = rt.snapshot()
        assert rt.recovery.adopted == () and rt.recovery.interrupted == (r2,)
        orphan = next(o for o in rt.recovery.orphans if o.name == A1)
        assert orphan.kind == "bundle" and "not adopted" in orphan.reason and "does not verify" in orphan.reason
        assert snap.head_bundle_id == a0.result.bundle_id and snap.record(r2).status is Phase.FAILED
        assert not (site.media.published_root / A1).exists()  # reported, then reclaimed (S12)
        assert next(a for a in rt.store.assets() if a["id"] == f"bundle:{A1}")["state"] == "deleted"
        rt.resume_queue()  # as the launch does: the cut-off direction is made again, as a fresh render
        assert _published(rt, r2 + 1).job_id == f"e0001-r{r2 + 1:06d}-action"  # never reuses A1
    finally:
        rt.close()


def test_literal_and_seeded_epochs_are_persisted_distinctly(tmp_path) -> None:
    site = Site(tmp_path)
    rt = site.start()
    try:
        r1 = _published(rt, rt.submit_seed(site.portrait, SEED))
        r2 = _published(rt, rt.submit_seed(site.image))
    finally:
        rt.close()
    rt = site.start()
    try:
        store = rt.store
        seeded, literal = store.session(1), store.session(2)
        assert (seeded.mode, seeded.seed_prompt, seeded.seed_prompt_provenance) == (
            SeedMode.SEEDED_OPENING, SEED, "user_requested")  # fmt: skip
        assert (literal.mode, literal.seed_prompt, literal.seed_prompt_provenance) == (
            SeedMode.LITERAL_ANCHOR, None, None)  # fmt: skip
        assert seeded.head_anchor.source == "render_last_frame" and seeded.head_anchor.sha256 != seeded.upload.sha256
        assert literal.head_anchor.source == "upload" and literal.head_anchor.sha256 == literal.upload.sha256
        assert [store.load_record(r).kind for r in (r1.revision, r2.revision)] == ["seeded_opening", "literal_anchor"]
        # The seed prompt is a requested action (a beat), never an observed fact.
        ctx = store.scene_context(1)
        assert ctx.recent_beats == (SceneBeat(r1.revision, SEED, "committed"),) and ctx.observed == ()
        snap = rt.snapshot()
        assert (snap.epoch, snap.mode, snap.head_bundle_id) == (2, SeedMode.LITERAL_ANCHOR, r2.result.bundle_id)
        assert snap.context == store.scene_context(2) and snap.context.recent_beats == ()
    finally:
        rt.close()


def test_an_interrupted_opening_fails_its_epoch_and_a_new_upload_starts_over(tmp_path) -> None:
    site = Site(tmp_path)
    rt = site.start()
    site.media.anchor_gate = gate = threading.Event()
    try:
        r1 = rt.submit_seed(site.image)
        rt.wait_until(_status(r1, Phase.RENDERING), TIMEOUT)
    finally:
        _stop_mid_job(rt, gate)
    rt = site.start()
    try:
        snap = rt.snapshot()
        assert snap.epoch == 1 and snap.epoch_status is EpochStatus.FAILED and snap.head_bundle_id is None
        assert snap.preview.sha256 == _sha(site.image) and "interrupted" in snap.last_error
        assert rt.recovery.interrupted == (r1,) and rt.store.session(1).status is EpochStatus.FAILED
        with pytest.raises(SubmissionRejected):
            rt.submit_instruction("set the table")
        again = _published(rt, rt.submit_seed(site.image))
        assert (again.epoch, again.revision) == (2, 2)
    finally:
        rt.close()


def test_a_missing_head_bundle_fails_the_epoch_instead_of_serving_nothing(tmp_path, caplog) -> None:
    site = Site(tmp_path)
    rt = site.start()
    try:
        a0 = _published(rt, rt.submit_seed(site.image))
    finally:
        rt.close()
    shutil.rmtree(site.media.published_root / a0.result.bundle_id)  # e.g. removed by hand
    with caplog.at_level("WARNING", logger="i_am_the_director_now.recovery"):
        rt = site.start()
    try:
        snap = rt.snapshot()
        assert snap.epoch_status is EpochStatus.FAILED and snap.head_bundle_id is None
        assert "does not verify" in snap.last_error
        # What the page may say of it names no bundle id; the log does.
        assert last_error_text(snap.last_error) == snap.last_error and a0.result.bundle_id not in snap.last_error
        assert any(a0.result.bundle_id in r.getMessage() for r in caplog.records)
    finally:
        rt.close()


def test_job_failure_text_keeps_its_summary_and_its_end() -> None:
    from i_am_the_director_now.application.runtime import clip_error

    assert clip_error("short") == "short"
    text = "WorkerCrashed: GPU worker failed (exit 1)\n" + "x" * 9000 + "\nPanicException: the real cause"
    clipped = clip_error(text, 1000)
    assert len(clipped) == 1000
    assert clipped.startswith("WorkerCrashed: GPU worker failed (exit 1)\n[...]\n")
    assert clipped.endswith("PanicException: the real cause")


def test_an_adopted_bundle_commits_the_appearance_anchor_its_direction_wrote(tmp_path) -> None:
    site = Site(tmp_path, composing=True)
    rt = site.start(CrashBeforeCommit)
    rt.store.crash_bundle = A1
    try:
        _published(rt, rt.submit_seed(site.image))
        r2 = rt.submit_instruction("set the table")
        rt.wait_until(lambda _: rt.storage_fault is not None, TIMEOUT)  # W45: a failed save is a storage fault
        written = rt.store.load_record(r2)
        assert written.appearance_origin == "observed" and written.resolved_prompt == GOOD_PROMPT
        assert written.appearance == description(("A person in a grey sweater.",), "A dim cafe with a round table.")
        rt.faults.clear()
    finally:
        rt.close()
    rt = site.start()
    try:
        ctx = rt.snapshot().context
        assert rt.recovery.adopted == (A1,)
        assert (ctx.appearance, ctx.appearance_origin, ctx.appearance_revision) == (written.appearance, "observed", r2)
        calls = len(site.director.payloads)
        rec3 = _published(rt, rt.submit_instruction(SITS))
        assert len(site.director.payloads) == calls + 1  # the scene has its description: no description request
        assert written.appearance in site.director.payloads[-1]["messages"][0]["content"]  # given as context
        assert rec3.appearance_origin == "kept" and rec3.resolved_prompt == GOOD_PROMPT  # its reply changes nothing
    finally:
        rt.close()


# --- the scene reference guide (post-S13 D5c) -------------------------------------------------

COAT = "she puts on a red coat"
OLD_LOOK = "One woman sits at a round table in a dim cafe. She wears a grey sweater."
NEW_LOOK = "One woman sits at a round table in a dim cafe. She wears a red coat."
COAT_ACTION = "She slips her arms into the coat and buttons it slowly, with soft fabric sounds, then settles."
COAT_PROMPT = f"{NEW_LOOK} {COAT_ACTION} The camera holds still."


class ChangingDirector(ComposingDirector):
    """The real Director; the model describes OLD_LOOK and answers COAT with a changed look (its Changes line)."""

    def chat(self, payload, timeout_s):
        self.payloads.append(payload)
        text = payload["messages"][1]["content"][1]["text"]
        if "appearance description mode" in text:
            return ChatReply(OLD_LOOK, "stop", {}, None)
        if COAT in text or COAT_PROMPT in text:  # W24: the scene description request carries the prompt
            return ChatReply(reply(COAT_PROMPT, persons=("A woman wears a red coat.",), place="A dim cafe.",
                                   changes="look"), "stop", {}, None)  # fmt: skip
        return ChatReply(GOOD_REPLY, "stop", {}, None)


def _continuations(renderer) -> list[RenderRequest]:
    return [r for r in renderer.requests if r.mode == "continuation"]


def test_every_continuation_is_guided_by_the_scenes_opening_anchor(rig) -> None:
    runtime, _, renderer, media, images = rig
    r0 = runtime.wait_for_revision(runtime.submit_seed(images / "table.png"), TIMEOUT)
    a0 = media.published_root / r0.result.bundle_id / "anchor.png"
    ra = runtime.wait_for_revision(runtime.submit_instruction("set the table"), TIMEOUT)
    rb = runtime.wait_for_revision(runtime.submit_instruction("pour the wine"), TIMEOUT)
    assert ra.status is rb.status is Phase.PUBLISHED
    for request, record in zip(_continuations(renderer), (ra, rb)):
        # The reference is A0 (never the moving head) as an out-of-clip guide after the frame-0 anchor.
        assert request.reference == request.conditioning[1]
        assert (request.reference.path, request.reference.binding) == (os.path.realpath(a0), "guide")
        assert request.reference.frame_idx == recipe.REFERENCE_GUIDE_FRAME_IDX < 0
        assert RenderRequest.from_json(request.to_json()) == request
        ref = record.conditioning["reference"]
        assert (ref["mode"], ref["anchor_id"], ref["revision"], ref["sha256"], ref["bundle_id"]) == (
            "guide", r0.result.next_anchor_id, r0.revision, _sha(a0), r0.result.bundle_id)  # fmt: skip
        assert ref["basis"] == f"the scene's opening anchor (revision {r0.revision})"
        assert runtime.store.load_record(record.revision).conditioning == record.conditioning
    assert _continuations(renderer)[1].conditioning[0].path != os.path.realpath(a0)  # the head moved on
    snap = runtime.snapshot()
    assert snap.reference_anchor.sha256 == _sha(a0) and os.path.realpath(snap.reference_anchor.path) == os.path.realpath(a0)
    holders, _, _ = runtime._holds()
    assert "server:reference" in holders[f"bundle:{r0.result.bundle_id}"]  # held against reclaim


def test_a_seeded_scene_is_guided_by_its_canonical_a0_not_the_upload(rig) -> None:
    runtime, _, renderer, media, images = rig
    opening = runtime.wait_for_revision(runtime.submit_seed(images / "portrait.png", SEED), TIMEOUT)
    record = runtime.wait_for_revision(runtime.submit_instruction("he smiles"), TIMEOUT)
    (cont,) = _continuations(renderer)
    a0 = media.published_root / opening.result.bundle_id / "anchor.png"
    assert cont.reference.path == os.path.realpath(a0) and _sha(a0) == opening.result.next_anchor_sha256
    assert _sha(a0) != _sha(images / "portrait.png")
    assert record.conditioning["reference"]["revision"] == opening.revision
    seeded = next(r for r in renderer.requests if r.mode == "seeded_opening")
    assert len(seeded.conditioning) == 1 and seeded.reference is None  # the opening protocol is unchanged


def test_a_reference_that_no_longer_verifies_falls_back_to_the_d5_conditioning(rig) -> None:
    runtime, _, renderer, media, images = rig
    r0 = runtime.wait_for_revision(runtime.submit_seed(images / "table.png"), TIMEOUT)
    runtime.wait_for_revision(runtime.submit_instruction("set the table"), TIMEOUT)
    a0 = media.published_root / r0.result.bundle_id / "anchor.png"
    a0.write_bytes(PNG_MAGIC + b"something else")
    record = runtime.wait_for_revision(runtime.submit_instruction("pour the wine"), TIMEOUT)
    assert record.status is Phase.PUBLISHED  # the scene goes on with the D5 conditioning
    assert record.conditioning["reference"] == {
        "mode": "none", "reason": "the scene's reference frame does not verify (its image changed)"}  # W4: no ids
    last = _continuations(renderer)[-1]
    assert last.reference is None and len(last.conditioning) == 1 and last.prefix is not None
    a0.unlink()
    record = runtime.wait_for_revision(runtime.submit_instruction("she leaves"), TIMEOUT)
    assert record.status is Phase.PUBLISHED and "is missing" in record.conditioning["reference"]["reason"]


def test_a_requested_appearance_change_renders_unguided_then_becomes_the_reference(tmp_path) -> None:
    site = Site(tmp_path, composing=True, director_cls=ChangingDirector)
    rt = site.start()
    try:
        r1 = _published(rt, rt.submit_seed(site.image))
        r2 = _published(rt, rt.submit_instruction("set the table"))
        r3 = _published(rt, rt.submit_instruction(COAT))
        r4 = _published(rt, rt.submit_instruction(SITS))
        assert (r2.appearance_origin, r3.appearance_origin, r4.appearance_origin) == ("observed", "requested", "kept")
        assert r3.resolved_prompt == COAT_PROMPT and "red coat" in r3.appearance
        c2, c3, c4 = _continuations(site.renderer)
        a0 = site.media.published_root / r1.result.bundle_id / "anchor.png"
        coat = site.media.published_root / r3.result.bundle_id / "anchor.png"
        assert c2.reference.path == os.path.realpath(a0)
        # The change itself renders without the old look pulling it back ...
        assert c3.reference is None and c3.prefix is not None
        assert r3.conditioning["reference"] == {
            "mode": "none",
            "reason": "this revision carries out a requested appearance change (the reference would undo it)"}
        # ... and its committed result is the scene's reference from then on.
        assert c4.reference.path == os.path.realpath(coat)
        basis = f"the result of the requested appearance change at revision {r3.revision}"
        assert r4.conditioning["reference"]["basis"] == basis
        before = rt.snapshot().reference_anchor
        assert before.revision == r3.revision
    finally:
        rt.close()
    rt = site.start()  # a restart re-derives the same reference from the records
    try:
        assert rt.snapshot().reference_anchor == before
        r5 = _published(rt, rt.submit_instruction("she stands up"))
        assert _continuations(site.renderer)[-1].reference.path == os.path.realpath(coat)
        assert r5.conditioning["reference"]["basis"] == basis
        holders, _, _ = rt._holds()
        assert "server:reference" in holders[f"bundle:{r3.result.bundle_id}"]
    finally:
        rt.close()


def test_a_reference_that_cannot_be_restored_is_recorded_and_the_scene_goes_on(tmp_path) -> None:
    site = Site(tmp_path)
    rt = site.start()
    try:
        r1 = _published(rt, rt.submit_seed(site.image))
        _published(rt, rt.submit_instruction("set the table"))
    finally:
        rt.close()
    (site.media.published_root / r1.result.bundle_id / "anchor.png").unlink()
    rt = site.start()
    try:
        snap = rt.snapshot()
        assert snap.epoch_status is EpochStatus.READY and snap.reference_anchor is None
        r3 = _published(rt, rt.submit_instruction(SITS))
        assert r3.conditioning["reference"] == {
            "mode": "none",
            "reason": "the scene's reference frame could not be restored (its media is missing or does not verify)"}
        assert _continuations(site.renderer)[-1].reference is None
    finally:
        rt.close()


def test_a_restarted_scene_keeps_its_size(tmp_path) -> None:
    """Post-S13 D-ui: the scene's size is persisted with its epoch; after a restart the next action
    of that scene still renders at it (never at the default or at a newer preference)."""
    site = Site(tmp_path)
    rt = site.start()
    try:
        _published(rt, rt.submit_seed(site.image, size=(768, 448)))
        _published(rt, rt.submit_instruction("she waves"))
        assert (site.renderer.requests[-1].width, site.renderer.requests[-1].height) == (768, 448)
    finally:
        rt.close()
    rt = site.start()
    try:
        assert rt.snapshot().profile == RenderProfile(768, 448, 24, 288)
        _published(rt, rt.submit_instruction("she sits down"))
        assert (site.renderer.requests[-1].width, site.renderer.requests[-1].height) == (768, 448)
        with pytest.raises(SubmissionRejected):
            rt.submit_seed(site.image, size=(640, 360))  # not a supported size: nothing changes
        assert rt.snapshot().profile.width == 768
    finally:
        rt.close()
