"""Pure scene coordinator: in-memory transition tests (no I/O, no threads, no clock)."""

import hashlib

import pytest

from i_am_the_director_now.domain.coordinator import (
    MAX_PROPOSAL_REDIRECTS,
    Coordinator,
    CoordinatorConfig,
    SubmissionRejected,
)
from i_am_the_director_now.domain.types import (
    ActionPackaged,
    ActionRendered,
    AnchorStaged,
    BundlePublished,
    DirectionFailed,
    DirectionMode,
    DirectionResolved,
    DirectorPromptObserved,
    DiscardStaging,
    EpochStatus,
    InstructionSubmitted,
    JobFailed,
    Lane,
    PackageAction,
    Phase,
    Proposal,
    PublishBundle,
    RenderAction,
    RenderOutcome,
    RenderProfile,
    RevisionKind,
    SeedMode,
    SeedSubmitted,
    StageAnchor,
    StartContinuationDirection,
    StartOpeningDirection,
    StopRender,
)


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


PROFILE = RenderProfile(576, 320, 24, 288)  # a scene's published segment profile
GPU = "ltx25-distilled@0123456789ab"
DIRECTOR = "gemma4-e2b-qat@abcdef012345"
PROMPT_1, PROMPT_2 = sha("system prompt 1"), sha("system prompt 2")
UPLOAD_A, UPLOAD_B = sha("portrait upload"), sha("table upload")
SEED = "he smiles and slowly turns his head toward the window"


class Sim:
    """Drives one coordinator and plays the driver's part with exact, scripted outcomes."""

    def __init__(self) -> None:
        self.c = Coordinator(CoordinatorConfig(GPU, DIRECTOR, PROMPT_1, PROFILE))
        self.events: list = []
        self.effects: list = []
        self.t = 0.0
        self.staged: dict[str, str] = {}

    def send(self, event):
        step = self.c.handle(event)
        self.events += step.events
        self.effects += step.effects
        return step

    def tick(self) -> float:
        self.t += 1.0
        return self.t

    def seed(self, upload: str = UPLOAD_A, prompt: str | None = None):
        return self.send(SeedSubmitted(rf"D:\media\uploads\{upload[:8]}.png", upload, prompt, self.tick()))

    def instruct(self, text: str):
        return self.send(InstructionSubmitted(text, self.tick()))

    def last(self, kind):
        return next(e for e in reversed(self.effects) if isinstance(e, kind))

    def direct(self, eff, **over):
        if isinstance(eff, StartOpeningDirection):
            base = dict(mode="seeded_opening", original_text=eff.seed_prompt, image_sha256=UPLOAD_OF[eff.image_path],
                        anchor_id=None, epoch=0, context_revision=None)  # fmt: skip
        else:
            base = dict(mode="continuation", original_text=eff.instruction, image_sha256=eff.anchor.sha256,
                        anchor_id=eff.anchor.anchor_id, epoch=eff.epoch,
                        context_revision=eff.context.context_revision)  # fmt: skip
        text = base["original_text"]
        base.update(prompt=f"Resolved: {text}. The camera holds a static frame.", enhanced=True, failure_reason=None,
                    prompt_sha256=eff.prompt_sha256, director_id=DIRECTOR, director_ms=1500.0)  # fmt: skip
        base.update(over)
        return self.send(DirectionResolved(eff.effect_id, Proposal(**base), self.tick()))

    def render(self, eff: RenderAction, **over):
        job = eff.job
        fields = dict(job_id=job.job_id, revision=job.revision, mode=job.render_mode, model_bundle_id=job.gpu_bundle_id,
                      profile=job.profile, conditioning_sha256=job.conditioning_sha256,
                      media_path=rf"D:\media\staging\{job.job_id}\{job.job_id}.mp4", worker_ms=19000.0)  # fmt: skip
        fields.update(over)
        return self.send(ActionRendered(eff.effect_id, RenderOutcome(**fields), 19500.0, self.tick()))

    def package(self, eff: PackageAction, anchor_sha: str | None = None):
        anchor_sha = anchor_sha or sha(f"last frame of {eff.job.job_id}")
        path = rf"D:\media\staging\{eff.job.job_id}\anchor.png"
        self.staged[eff.job.job_id] = anchor_sha
        return self.send(ActionPackaged(eff.effect_id, path, anchor_sha, 400.0, self.tick()))

    def stage_anchor(self, eff: StageAnchor, anchor_sha: str | None = None):
        self.staged[eff.job.job_id] = eff.anchor.sha256
        return self.send(AnchorStaged(eff.effect_id, anchor_sha or eff.anchor.sha256, 5.0, self.tick()))

    def publish(self, eff: PublishBundle):
        kind = "anchor" if eff.job.kind is RevisionKind.LITERAL_ANCHOR else "action"
        path = rf"D:\media\published\{eff.bundle_id}\anchor.png"
        return self.send(BundlePublished(eff.effect_id, eff.bundle_id, kind, path, self.staged[eff.job.job_id], 30.0,
                                         self.tick()))  # fmt: skip

    def complete_action(self, render_eff: RenderAction):
        """render -> package -> publish, as a healthy driver would report them."""
        step = self.render(render_eff)
        (pkg,) = [e for e in step.effects if isinstance(e, PackageAction)]
        step = self.package(pkg)
        (pub,) = [e for e in step.effects if isinstance(e, PublishBundle)]
        return self.publish(pub)

    def complete_literal(self):
        step = self.stage_anchor(self.last(StageAnchor))
        (pub,) = [e for e in step.effects if isinstance(e, PublishBundle)]
        return self.publish(pub)

    def phases(self, revision: int) -> list[str]:
        return [e.data["phase"] for e in self.events if e.kind == "revision.phase" and e.revision == revision]

    def kinds(self) -> list[str]:
        return [e.kind for e in self.events]


UPLOAD_OF = {rf"D:\media\uploads\{u[:8]}.png": u for u in (UPLOAD_A, UPLOAD_B)}


def literal_ready(sim: Sim, upload: str = UPLOAD_B) -> int:
    revision = sim.seed(upload).revision
    sim.complete_literal()
    assert sim.c.snapshot().epoch_status is EpochStatus.READY
    return revision


def test_literal_upload_commits_a0_and_publishes_it_as_an_anchor_only_bundle() -> None:
    sim = Sim()
    step = sim.seed(UPLOAD_B)
    r0 = step.revision
    snap = sim.c.snapshot()
    assert snap.mode is SeedMode.LITERAL_ANCHOR and snap.epoch == 1 and snap.epoch_status is EpochStatus.INITIALIZING
    # The normalized upload IS A0, committed at once; staging its anchor is the only effect.
    assert snap.head_anchor.sha256 == UPLOAD_B and snap.head_anchor.source == "upload"
    assert snap.head_bundle_id is None
    (staged,) = step.effects
    assert isinstance(staged, StageAnchor) and staged.anchor.sha256 == UPLOAD_B and staged.lane is Lane.GPU
    assert not any(isinstance(e, (StartOpeningDirection, RenderAction)) for e in step.effects)

    step = sim.complete_literal()
    snap = sim.c.snapshot()
    assert snap.epoch_status is EpochStatus.READY and snap.head_bundle_id == staged.job.job_id
    assert snap.head_anchor.sha256 == UPLOAD_B and snap.head_anchor.path.endswith(rf"{staged.job.job_id}\anchor.png")
    assert sim.phases(r0) == ["received", "queued", "rendering", "validated", "published"]
    published = [e for e in sim.events if e.kind == "bundle.published"]
    assert [e.data["kind"] for e in published] == ["anchor"]
    record = snap.record(r0)
    assert record.result.action_id is None and record.result.idle_id is None
    assert record.result.next_anchor_sha256 == UPLOAD_B and record.instruction is None
    assert step.commit is not None and step.commit[1] == staged.job.job_id


def test_blank_seed_prompt_means_literal_anchor() -> None:
    sim = Sim()
    sim.seed(UPLOAD_B, "   ")
    assert sim.c.snapshot().mode is SeedMode.LITERAL_ANCHOR


def test_seeded_opening_resolves_renders_and_commits_the_last_frame_as_a0() -> None:
    sim = Sim()
    step = sim.seed(UPLOAD_A, SEED)
    r0 = step.revision
    snap = sim.c.snapshot()
    assert snap.mode is SeedMode.SEEDED_OPENING and snap.head_anchor is None and snap.preview.sha256 == UPLOAD_A
    (direct,) = step.effects
    assert isinstance(direct, StartOpeningDirection) and direct.seed_prompt == SEED and direct.prompt_sha256 == PROMPT_1

    step = sim.direct(direct)
    (render,) = step.effects
    assert isinstance(render, RenderAction)
    job = render.job
    assert (job.render_mode, job.conditioning_sha256, job.conditioning_anchor_id) == ("seeded_opening", UPLOAD_A, None)
    assert job.prompt.startswith("Resolved: " + SEED)

    a0_sha = sha("canonical last frame of the opening")
    step = sim.render(render)
    (pkg,) = step.effects
    step = sim.package(pkg, a0_sha)
    (pub,) = step.effects
    assert isinstance(pub, PublishBundle) and pub.lane is Lane.COMMIT
    sim.publish(pub)

    snap = sim.c.snapshot()
    assert snap.epoch_status is EpochStatus.READY
    assert snap.head_anchor.sha256 == a0_sha != UPLOAD_A and snap.head_anchor.source == "render_last_frame"
    assert sim.phases(r0) == ["received", "queued", "directing", "directed", "rendering", "packaged", "validated",
                              "published"]  # fmt: skip
    # The seed prompt is recorded as a requested beat, never as an observed fact.
    beats = snap.context.recent_beats
    assert [(b.revision, b.requested, b.outcome, b.observed) for b in beats] == [(r0, SEED, "committed", None)]
    assert snap.context.observed == () and snap.context.anchor_revision == r0
    record = snap.record(r0)
    assert record.direction_mode is DirectionMode.IMAGE_GROUNDED and record.boundary_anchor_id is None
    assert record.boundary_anchor_sha256 == UPLOAD_A and record.result.next_anchor_sha256 == a0_sha
    assert record.result.action_id == f"{job.job_id}/action.mp4"


def test_seeded_opening_never_commits_the_upload_as_a0() -> None:
    sim = Sim()
    sim.seed(UPLOAD_A, SEED)
    sim.direct(sim.last(StartOpeningDirection))
    sim.render(sim.last(RenderAction))
    r_next = sim.instruct("set the table").revision
    step = sim.package(sim.last(PackageAction), anchor_sha=UPLOAD_A)  # "A0" identical to the upload
    snap = sim.c.snapshot()
    assert snap.epoch_status is EpochStatus.FAILED and snap.head_anchor is None and snap.head_bundle_id is None
    assert any(isinstance(e, DiscardStaging) for e in step.effects)
    assert not any(isinstance(e, PublishBundle) for e in sim.effects)
    assert "must not keep the uploaded image as the frame the scene continues from" in snap.record(1).error
    # The queued continuation fails with the opening; further instructions need a new upload.
    assert snap.record(r_next).status is Phase.FAILED
    with pytest.raises(SubmissionRejected):
        sim.instruct("again")


def test_continuation_waits_for_the_seeded_a0() -> None:
    sim = Sim()
    sim.seed(UPLOAD_A, SEED)
    r1 = sim.instruct("set the table").revision
    assert sim.c.snapshot().record(r1).status is Phase.QUEUED
    step = sim.direct(sim.last(StartOpeningDirection))
    # Neither directed (no committed A0 to ground it) nor rendered before the opening commits.
    assert not any(isinstance(e, StartContinuationDirection) for e in sim.effects)
    a0 = sha("seeded A0")
    step = sim.render(sim.last(RenderAction))
    step = sim.package(sim.last(PackageAction), a0)
    assert not any(isinstance(e, StartContinuationDirection) for e in step.effects)
    step = sim.publish(sim.last(PublishBundle))
    (cont,) = [e for e in step.effects if isinstance(e, StartContinuationDirection)]
    assert cont.revision == r1 and cont.anchor.sha256 == a0 and cont.anchor.path.startswith(r"D:\media\published")
    assert cont.context.recent_beats[-1].requested == SEED
    step = sim.direct(cont)
    (render,) = step.effects
    assert render.job.render_mode == "continuation" and render.job.conditioning_sha256 == a0


def test_literal_continuation_is_directed_while_a0_stages_but_renders_only_after_it_publishes() -> None:
    sim = Sim()
    sim.seed(UPLOAD_B)
    a0_stage = sim.last(StageAnchor)
    step = sim.instruct("set the table")
    r1 = step.revision
    # A0 is committed (literal), so the director may resolve against it while its bundle is staged.
    (cont,) = step.effects
    assert isinstance(cont, StartContinuationDirection) and cont.anchor.sha256 == UPLOAD_B
    step = sim.direct(cont)
    assert step.effects == () and sim.c.snapshot().record(r1).status is Phase.DIRECTED  # queued behind A0
    step = sim.stage_anchor(a0_stage)
    assert not any(isinstance(e, RenderAction) for e in step.effects)  # not before A0 is published
    step = sim.publish(sim.last(PublishBundle))
    (render,) = [e for e in step.effects if isinstance(e, RenderAction)]
    head = sim.c.snapshot().head_anchor
    assert render.job.revision == r1 and render.job.conditioning_sha256 == UPLOAD_B == head.sha256
    assert render.job.conditioning_path == head.path  # the published A0, same bytes the director saw


def test_later_instructions_queue_behind_the_active_render_and_never_interrupt_it() -> None:
    # Post-S13 W2 (the Owner's decision): several entered directions queue, first in, first out; none is replaced.
    sim = Sim()
    literal_ready(sim)
    ra = sim.instruct("set the table").revision
    sim.direct(sim.last(StartContinuationDirection))
    render_a = sim.last(RenderAction)
    effects_before = len(sim.effects)
    rb = sim.instruct("pour the wine").revision
    rc = sim.instruct("light the candles").revision
    # Nothing was emitted against the active job: no cancel, no second render, no direction
    # (the anchor will move when A publishes).
    assert len(sim.effects) == effects_before
    snap = sim.c.snapshot()
    assert snap.record(rb).status is Phase.QUEUED and snap.record(rc).status is Phase.QUEUED
    assert (snap.pending_revision, snap.queued_revisions) == (rb, (rc,))
    assert snap.active.revision == ra and snap.active.stage == "render"
    step = sim.complete_action(render_a)
    head_a = sim.c.snapshot().head_anchor
    assert sim.c.snapshot().record(ra).status is Phase.PUBLISHED
    (cont,) = [e for e in step.effects if isinstance(e, StartContinuationDirection)]
    assert cont.revision == rb and cont.anchor == head_a  # B first, directed against A's committed anchor
    step = sim.direct(cont)
    (render_b,) = [e for e in step.effects if isinstance(e, RenderAction)]
    assert render_b.job.revision == rb and sim.c.snapshot().pending_revision == rc
    step = sim.complete_action(render_b)
    (cont_c,) = [e for e in step.effects if isinstance(e, StartContinuationDirection)]
    assert cont_c.revision == rc and cont_c.anchor == sim.c.snapshot().head_anchor  # C continues B's render


def test_a_later_instruction_waits_while_the_first_one_is_directed() -> None:
    sim = Sim()
    literal_ready(sim)
    rb = sim.instruct("set the table").revision
    direct_b = sim.last(StartContinuationDirection)
    rc = sim.instruct("pour the wine").revision
    assert sim.c.snapshot().director_busy  # C waits for the one director slot (and for B's render)
    step = sim.direct(direct_b)
    (render,) = [e for e in step.effects if isinstance(e, RenderAction)]
    assert render.job.revision == rb and render.job.prompt.startswith("Resolved: set the table")
    assert not any(isinstance(e, StartContinuationDirection) for e in step.effects)  # C waits for B's anchor
    step = sim.complete_action(render)
    (direct_c,) = [e for e in step.effects if isinstance(e, StartContinuationDirection)]
    assert direct_c.revision == rc and direct_c.instruction == "pour the wine"


def test_proposal_on_an_obsolete_prompt_is_discarded_and_re_resolved() -> None:
    sim = Sim()
    sim.seed(UPLOAD_B)
    a0_stage = sim.last(StageAnchor)
    r1 = sim.instruct("set the table").revision
    sim.direct(sim.last(StartContinuationDirection))  # computed with PROMPT_1
    sim.send(DirectorPromptObserved(PROMPT_2))  # the user edited the system prompt
    sim.stage_anchor(a0_stage)
    step = sim.publish(sim.last(PublishBundle))
    assert not any(isinstance(e, RenderAction) for e in step.effects)
    (discarded,) = [e for e in step.events if e.kind == "revision.proposal_discarded"]
    assert discarded.revision == r1 and "system prompt changed" in discarded.data["reason"]
    (again,) = [e for e in step.effects if isinstance(e, StartContinuationDirection)]
    assert again.revision == r1 and again.prompt_sha256 == PROMPT_2
    step = sim.direct(again)
    (render,) = step.effects
    assert sim.c.snapshot().record(r1).director_prompt_sha256 == PROMPT_2 and render.job.revision == r1


@pytest.mark.parametrize(
    ("override", "outcome", "reason"),
    [
        ({"context_revision": 999}, "redirect", "context revision"),
        ({"anchor_id": "anchor_000099"}, "redirect", "computed on anchor"),
        ({"director_id": "gemma4-other@000000000000"}, "redirect", "active director"),
        ({"image_sha256": sha("a different image")}, "fail", "does not match committed anchor"),
    ],
)
def test_obsolete_continuation_proposal_never_reaches_the_gpu(override, outcome, reason) -> None:
    sim = Sim()
    literal_ready(sim)
    r1 = sim.instruct("set the table").revision
    step = sim.direct(sim.last(StartContinuationDirection), **override)
    assert not any(isinstance(e, RenderAction) for e in step.effects)
    (discarded,) = [e for e in step.events if e.kind == "revision.proposal_discarded"] or [None]
    record = sim.c.snapshot().record(r1)
    if outcome == "redirect":
        assert reason in discarded.data["reason"]
        (again,) = step.effects
        assert isinstance(again, StartContinuationDirection) and again.revision == r1
    else:
        assert record.status is Phase.FAILED and reason in record.error


def test_obsolete_proposals_are_not_re_resolved_forever() -> None:
    sim = Sim()
    literal_ready(sim)
    r1 = sim.instruct("set the table").revision
    for _ in range(MAX_PROPOSAL_REDIRECTS + 1):
        sim.direct(sim.last(StartContinuationDirection), context_revision=999)
    record = sim.c.snapshot().record(r1)
    assert record.status is Phase.FAILED and "kept going obsolete" in record.error
    assert not any(isinstance(e, RenderAction) for e in sim.effects)


def test_new_upload_supersedes_everything_and_drops_stale_results() -> None:
    sim = Sim()
    literal_ready(sim, UPLOAD_B)
    old_head = sim.c.snapshot().head_anchor
    ra = sim.instruct("set the table").revision
    sim.direct(sim.last(StartContinuationDirection))
    render_a = sim.last(RenderAction)
    rb = sim.instruct("pour the wine").revision  # pending
    step = sim.seed(UPLOAD_A, SEED)  # new epoch while A renders
    r_open = step.revision
    snap = sim.c.snapshot()
    assert snap.epoch == 2 and snap.mode is SeedMode.SEEDED_OPENING and snap.head_anchor is None
    assert snap.head_bundle_id is None and snap.context.epoch == 2 and snap.context.recent_beats == ()
    assert snap.record(ra).status is Phase.SUPERSEDED and snap.record(rb).status is Phase.SUPERSEDED
    assert snap.active.revision == ra and snap.active.stale  # stopped (W47), its result will be dropped
    # W47: the render of the replaced scene is stopped at once; the new opening is directed at once (CPU lane is
    # free); the GPU waits for the stopped job's outcome.
    stop, direct = step.effects
    assert isinstance(stop, StopRender) and stop.job_id == render_a.job.job_id
    assert isinstance(direct, StartOpeningDirection) and direct.epoch == 2
    step = sim.direct(direct)
    assert step.effects == ()  # GPU still busy with the stale render
    step = sim.render(render_a)  # the stale result arrives
    assert not any(isinstance(e, PackageAction) for e in step.effects)
    (discard,) = [e for e in step.effects if isinstance(e, DiscardStaging)]
    assert discard.job_id == render_a.job.job_id
    assert [e.kind for e in step.events][0] == "job.discarded" and step.events[0].epoch == 1
    (render_open,) = [e for e in step.effects if isinstance(e, RenderAction)]
    assert render_open.job.revision == r_open and render_open.job.epoch == 2
    # Revisions are monotonic across epochs; the old head is gone with its epoch.
    assert ra < rb < r_open
    assert sim.c.snapshot().head_anchor is None and old_head.sha256 == UPLOAD_B


def test_a_new_scene_stops_the_replaced_scenes_render_once_and_discards_its_outcome() -> None:
    """W47 (the Owner's decision of 2026-11-29): the render of the scene a new starting picture replaces is stopped
    (an inline StopRender in the scene start's step, recorded on its superseded phase); a second new scene before the
    stopped render answered does not stop it again; its outcome (the renderer's failure) is discarded with its
    staging, and only then does the GPU take the new opening."""
    sim = Sim()
    literal_ready(sim, UPLOAD_B)
    ra = sim.instruct("set the table").revision
    sim.direct(sim.last(StartContinuationDirection))
    render_a = sim.last(RenderAction)
    step = sim.seed(UPLOAD_A, SEED)
    stops = [e for e in step.effects if isinstance(e, StopRender)]
    assert [s.job_id for s in stops] == [render_a.job.job_id] and stops[0].lane is Lane.INLINE
    assert stops[0].reason == "superseded by a new starting image"
    superseded = [e for e in step.events if e.kind == "revision.phase" and e.revision == ra][-1]
    assert superseded.data["phase"] == "superseded" and superseded.data["stopped"] == "render"
    step = sim.direct(sim.last(StartOpeningDirection))
    assert step.effects == ()  # the GPU waits for the stopped render's outcome
    step = sim.seed(UPLOAD_B, SEED)  # yet another scene: the render is already stopping
    assert not any(isinstance(e, StopRender) for e in step.effects)
    step = sim.send(JobFailed(render_a.effect_id, "render", "RenderCancelled: CANCELLED: job was cancelled",
                              sim.tick()))  # fmt: skip
    assert [e.kind for e in step.events][0] == "job.discarded"
    assert [e.job_id for e in step.effects if isinstance(e, DiscardStaging)] == [render_a.job.job_id]
    assert sim.c.snapshot().active is None and sim.c.snapshot().record(ra).status is Phase.SUPERSEDED
    assert sim.c.snapshot().record(ra).error is None  # superseded, not failed: the stop is no error of its own


def test_a_new_scene_while_a_segment_is_packaged_lets_the_packaging_end_and_publishes_nothing() -> None:
    """W47: past its render (packaging) the transaction is not stopped (it is short); its result is discarded when
    it arrives, so nothing of it is published, and the new opening renders after it."""
    sim = Sim()
    literal_ready(sim, UPLOAD_B)
    ra = sim.instruct("set the table").revision
    sim.direct(sim.last(StartContinuationDirection))
    render_a = sim.last(RenderAction)
    (pkg,) = [e for e in sim.render(render_a).effects if isinstance(e, PackageAction)]
    step = sim.seed(UPLOAD_A, SEED)
    assert not any(isinstance(e, StopRender) for e in step.effects)
    superseded = [e for e in step.events if e.kind == "revision.phase" and e.revision == ra][-1]
    assert superseded.data["phase"] == "superseded" and "stopped" not in superseded.data
    sim.direct(sim.last(StartOpeningDirection))
    step = sim.package(pkg)
    assert not any(isinstance(e, PublishBundle) for e in step.effects)
    assert [e.job_id for e in step.effects if isinstance(e, DiscardStaging)] == [render_a.job.job_id]
    (render_open,) = [e for e in step.effects if isinstance(e, RenderAction)]
    assert render_open.job.epoch == 2 and not any(e.kind == "bundle.published" and e.revision == ra
                                                  for e in sim.events)  # fmt: skip


def test_late_director_result_from_a_previous_epoch_is_dropped() -> None:
    sim = Sim()
    literal_ready(sim)
    sim.instruct("set the table")
    stale_call = sim.last(StartContinuationDirection)
    step = sim.seed(UPLOAD_A)  # literal epoch 2: its A0 goes to the (free) GPU lane at once
    assert any(isinstance(e, StageAnchor) for e in step.effects)
    step = sim.direct(stale_call)
    assert [e.kind for e in step.events] == ["revision.proposal_discarded"]
    assert step.effects == ()


def test_render_result_with_wrong_bundle_or_anchor_never_publishes() -> None:
    sim = Sim()
    literal_ready(sim)
    head_before = sim.c.snapshot().head_anchor
    for override in ({"model_bundle_id": "ltx25-other@000000000000"}, {"conditioning_sha256": sha("swapped")},
                     {"profile": RenderProfile(768, 448, 24, 288)}, {"revision": 99}):  # fmt: skip
        r = sim.instruct("set the table").revision
        sim.direct(sim.last(StartContinuationDirection))
        step = sim.render(sim.last(RenderAction), **override)
        assert any(isinstance(e, DiscardStaging) for e in step.effects)
        assert not any(isinstance(e, (PackageAction, PublishBundle)) for e in step.effects)
        snap = sim.c.snapshot()
        assert snap.record(r).status is Phase.FAILED and "stale or mismatched" in snap.record(r).error
        assert snap.head_anchor == head_before and snap.epoch_status is EpochStatus.READY


@pytest.mark.parametrize("stage", ["render", "package", "publish"])
def test_failure_preserves_the_previously_published_scene(stage) -> None:
    sim = Sim()
    literal_ready(sim)
    ra = sim.instruct("set the table").revision
    sim.direct(sim.last(StartContinuationDirection))
    sim.complete_action(sim.last(RenderAction))
    snap = sim.c.snapshot()
    head, bundle, context = snap.head_anchor, snap.head_bundle_id, snap.context
    rb = sim.instruct("pour the wine").revision
    sim.direct(sim.last(StartContinuationDirection))
    render = sim.last(RenderAction)
    effect = render
    if stage != "render":
        sim.render(render)
        effect = sim.last(PackageAction)
    if stage == "publish":
        sim.package(effect)
        effect = sim.last(PublishBundle)
    step = sim.send(JobFailed(effect.effect_id, stage, "boom"))
    snap = sim.c.snapshot()
    assert snap.record(rb).status is Phase.FAILED and snap.record(rb).error == "boom"
    assert (snap.head_anchor, snap.head_bundle_id, snap.context) == (head, bundle, context)
    assert snap.head_revision == ra and snap.epoch_status is EpochStatus.READY and snap.active is None
    assert any(isinstance(e, DiscardStaging) for e in step.effects)
    # The scene goes on from the same anchor.
    sim.instruct("light the candles")
    assert sim.last(StartContinuationDirection).anchor == head


def test_opening_failure_fails_the_epoch_and_queued_instruction() -> None:
    sim = Sim()
    sim.seed(UPLOAD_A, SEED)
    r1 = sim.instruct("set the table").revision
    sim.direct(sim.last(StartOpeningDirection))
    sim.send(JobFailed(sim.last(RenderAction).effect_id, "render", "CUDA_FATAL"))
    snap = sim.c.snapshot()
    assert snap.epoch_status is EpochStatus.FAILED and snap.record(r1).status is Phase.FAILED
    with pytest.raises(SubmissionRejected):
        sim.instruct("try again")
    sim.seed(UPLOAD_B)  # a new upload recovers
    assert sim.c.snapshot().epoch_status is EpochStatus.INITIALIZING


def test_director_failure_fails_only_that_revision() -> None:
    sim = Sim()
    literal_ready(sim)
    head = sim.c.snapshot().head_anchor
    r1 = sim.instruct("set the table").revision
    sim.send(DirectionFailed(sim.last(StartContinuationDirection).effect_id, "DirectorInputError: unreadable"))
    snap = sim.c.snapshot()
    assert snap.record(r1).status is Phase.FAILED and snap.head_anchor == head
    assert snap.epoch_status is EpochStatus.READY


def test_literal_fallback_proposal_still_renders_with_its_mode_recorded() -> None:
    sim = Sim()
    literal_ready(sim)
    r1 = sim.instruct("set the table").revision
    step = sim.direct(sim.last(StartContinuationDirection), prompt="set the table", enhanced=False,
                      failure_reason="timeout")  # fmt: skip
    (render,) = step.effects
    assert render.job.prompt == "set the table"
    record = sim.c.snapshot().record(r1)
    assert record.direction_mode is DirectionMode.LITERAL_FALLBACK and record.director_failure == "timeout"


def test_director_result_must_carry_the_verbatim_instruction() -> None:
    sim = Sim()
    literal_ready(sim)
    r1 = sim.instruct("set the table").revision
    sim.direct(sim.last(StartContinuationDirection), original_text="Set the table.")
    assert sim.c.snapshot().record(r1).status is Phase.FAILED


def test_submissions_are_validated_without_changing_state() -> None:
    sim = Sim()
    with pytest.raises(SubmissionRejected, match="no scene"):
        sim.instruct("set the table")
    with pytest.raises(SubmissionRejected):
        sim.send(SeedSubmitted(r"D:\x.png", "not-a-sha", None))
    literal_ready(sim)
    before = sim.c.snapshot()
    for bad in ("", "   ", "x" * 2001):
        with pytest.raises(SubmissionRejected):
            sim.instruct(bad)
    assert sim.c.snapshot() == before


def test_unknown_or_duplicate_outcomes_are_ignored() -> None:
    sim = Sim()
    literal_ready(sim)
    sim.instruct("set the table")
    direct = sim.last(StartContinuationDirection)
    sim.direct(direct)
    before = sim.c.snapshot()
    step = sim.direct(direct)  # duplicate
    assert [e.kind for e in step.events] == ["event.ignored"] and step.effects == ()
    step = sim.send(AnchorStaged(9999, sha("x")))
    assert [e.kind for e in step.events] == ["event.ignored"]
    after = sim.c.snapshot()
    assert (after.active, after.head_anchor, after.records) == (before.active, before.head_anchor, before.records)


def test_session_record_has_the_architecture_fields_and_context_advances() -> None:
    sim = Sim()
    r0 = literal_ready(sim)
    ctx0 = sim.c.snapshot().context
    r1 = sim.instruct("set the table").revision
    sim.direct(sim.last(StartContinuationDirection))
    render = sim.last(RenderAction)
    sim.complete_action(render)
    snap = sim.c.snapshot()
    record = snap.record(r1).to_json()
    for key in ("revision", "instruction", "resolved_prompt", "direction_mode", "gpu_bundle_id", "cpu_director_id",
                "director_prompt_sha256", "context_revision", "render_profile", "boundary_anchor_id", "status",
                "result"):  # fmt: skip
        assert key in record
    assert record["instruction"] == "set the table" and record["status"] == "published"
    assert record["direction_mode"] == "image_grounded_enhancement"
    assert (record["gpu_bundle_id"], record["cpu_director_id"], record["director_prompt_sha256"]) == (
        GPU, DIRECTOR, PROMPT_1)  # fmt: skip
    assert record["context_revision"] == ctx0.context_revision
    assert record["boundary_anchor_id"] == f"anchor_{r0:06d}"
    assert record["render_profile"] == {"width": 576, "height": 320, "fps": 24, "frames": 288}
    assert record["result"]["next_anchor_id"] == f"anchor_{r1:06d}" == snap.head_anchor.anchor_id
    assert set(record["timings_ms"]) >= {"director_ms", "render_ms", "package_ms", "publish_ms", "total_ms"}
    assert snap.context.context_revision > ctx0.context_revision and snap.context.anchor_revision == r1
    assert snap.context.recent_beats[-1].requested == "set the table" and snap.context.recent_beats[-1].observed is None


def test_events_are_strictly_ordered_and_runs_are_deterministic() -> None:
    def script() -> list:
        sim = Sim()
        sim.seed(UPLOAD_A, SEED)
        sim.instruct("set the table")
        sim.direct(sim.last(StartOpeningDirection))
        sim.complete_action(sim.last(RenderAction))
        sim.direct(sim.last(StartContinuationDirection))
        sim.complete_action(sim.last(RenderAction))
        return [e.to_json() for e in sim.events] + [sim.c.snapshot().to_json()]

    first, second = script(), script()
    assert first == second
    seqs = [e["seq"] for e in first[:-1]]
    assert seqs == list(range(1, len(seqs) + 1))


def test_the_scene_description_is_committed_with_each_direction_and_requested_only_when_it_changes() -> None:
    sim = Sim()
    literal_ready(sim)
    assert sim.c.snapshot().context.appearance == ""
    anchor = "One woman sits at a round wooden table in a dim cafe, in a light grey parka."
    coat = "One woman sits at a round wooden table in a dim cafe, in a long red coat."

    def step(text: str, appearance: str, origin: str, publish: bool = True) -> int:
        revision = sim.instruct(text).revision
        sim.direct(sim.last(StartContinuationDirection), appearance=appearance, appearance_origin=origin,
                   prompt=f"{appearance} Resolved: {text}.")  # fmt: skip
        if publish:
            sim.complete_action(sim.last(RenderAction))
        return revision

    r1 = step("she smiles", anchor, "observed")  # the scene's first direction wrote it from A0
    ctx = sim.c.snapshot().context
    assert (ctx.appearance, ctx.appearance_origin, ctx.appearance_revision) == (anchor, "observed", r1)
    record = sim.c.snapshot().record(r1)
    assert (record.appearance, record.appearance_origin) == (anchor, "observed")
    # W22: the record keeps the user's words, the director's description and the prompt apart.
    assert (record.instruction, record.resolved_prompt) == ("she smiles", f"{anchor} Resolved: she smiles.")
    step("she nods", anchor, "kept")  # the director failed: the scene keeps its description
    assert sim.c.snapshot().context.appearance_revision == r1  # kept, not rewritten
    r3 = step("she looks up", anchor.replace("sits", "is seated"), "observed")  # an observed one is committed too
    ctx = sim.c.snapshot().context
    assert (ctx.appearance_origin, ctx.appearance_revision) == ("observed", r3) and "is seated" in ctx.appearance
    r4 = step("she puts on a red coat", coat, "requested")
    ctx = sim.c.snapshot().context
    assert (ctx.appearance, ctx.appearance_origin, ctx.appearance_revision) == (coat, "requested", r4)
    assert "changed as the user's direction at revision" in ctx.render()
    assert ctx.observed == ()  # a requested change is never an observed fact


# --- post-S13 D-ui: direct prompts, scene size, render progress, prompt fingerprints -----------


SIZES = ((576, 320), (768, 448), (1024, 576))


def sized_sim(**config) -> Sim:
    sim = Sim()
    sim.c = Coordinator(CoordinatorConfig(GPU, DIRECTOR, PROMPT_1, PROFILE, sizes=SIZES, **config))
    return sim


def test_a_direct_continuation_skips_the_director_and_renders_the_text_as_typed() -> None:
    sim = sized_sim()
    sim.seed()
    sim.complete_literal()
    typed = "  A woman lifts a red cup.  "
    step = sim.send(InstructionSubmitted(typed, sim.tick(), direct=True))
    rev = step.revision
    assert not [e for e in step.effects if isinstance(e, (StartContinuationDirection, StartOpeningDirection))]
    (render,) = [e for e in step.effects if isinstance(e, RenderAction)]
    assert render.job.prompt == typed and render.job.render_mode == "continuation"
    assert render.job.reference is not None  # the scene reference conditioning still applies
    assert sim.phases(rev) == ["received", "queued", "directed", "rendering"]
    sim.complete_action(render)
    record = sim.c.snapshot().record(rev)
    assert record.direction_mode is DirectionMode.DIRECT and record.resolved_prompt == typed
    assert record.appearance is None and record.appearance_origin is None  # no director-observed change
    assert record.director_prompt_sha256 is None and record.prompts is None
    context = sim.c.snapshot().context
    assert context.recent_beats[-1].requested == typed.strip() and context.appearance == ""  # requested, never observed


def test_a_direct_prompt_is_never_redirected_by_a_director_prompt_change() -> None:
    sim = sized_sim()
    sim.seed()
    sim.complete_literal()
    sim.instruct("she waves")
    sim.direct(sim.last(StartContinuationDirection))
    first = sim.last(RenderAction)
    queued = sim.send(InstructionSubmitted("A man nods.", sim.tick(), direct=True)).revision
    sim.send(DirectorPromptObserved(PROMPT_2, sim.tick()))
    sim.complete_action(first)
    render = sim.last(RenderAction)
    assert render.job.revision == queued and render.job.prompt == "A man nods."
    assert not [e for e in sim.events if e.kind == "revision.proposal_discarded" and e.revision == queued]


def test_a_direct_seeded_opening_renders_the_seed_prompt_and_keeps_the_opening_protocol() -> None:
    sim = sized_sim()
    step = sim.send(SeedSubmitted(r"D:\media\uploads\a.png", UPLOAD_A, SEED, sim.tick(), (768, 448), True))
    rev = step.revision
    assert not [e for e in step.effects if isinstance(e, StartOpeningDirection)]
    (render,) = [e for e in step.effects if isinstance(e, RenderAction)]
    assert render.job.render_mode == "seeded_opening" and render.job.prompt == SEED
    assert render.job.conditioning_sha256 == UPLOAD_A and render.job.conditioning_anchor_id is None
    assert render.job.profile == RenderProfile(768, 448, 24, 288)
    sim.complete_action(render)
    snap = sim.c.snapshot()
    assert snap.epoch_status is EpochStatus.READY and snap.head_anchor.sha256 != UPLOAD_A  # A0: the last frame
    assert snap.record(rev).direction_mode is DirectionMode.DIRECT


def test_the_scene_size_is_fixed_per_epoch_and_checked_on_every_render() -> None:
    sim = sized_sim()
    with pytest.raises(SubmissionRejected):
        sim.send(SeedSubmitted(r"D:\media\uploads\a.png", UPLOAD_A, None, sim.tick(), (800, 448)))
    step = sim.send(SeedSubmitted(r"D:\media\uploads\a.png", UPLOAD_A, None, sim.tick(), (1024, 576)))
    assert sim.c.snapshot().profile == RenderProfile(1024, 576, 24, 288)
    assert sim.last(StageAnchor).job.profile == RenderProfile(1024, 576, 24, 288)
    assert step.epoch_start.profile == RenderProfile(1024, 576, 24, 288)
    sim.complete_literal()
    sim.instruct("she waves")
    sim.direct(sim.last(StartContinuationDirection))
    render = sim.last(RenderAction)
    assert render.job.profile.width == 1024
    # A result at another size than the scene's is rejected (it would break the bundle contract).
    sim.render(render, profile=RenderProfile(576, 320, 24, 288))
    assert sim.c.snapshot().record(render.job.revision).status is Phase.FAILED
    # A new scene without a size uses the default profile.
    sim.seed(UPLOAD_B)
    assert sim.c.snapshot().profile == PROFILE


def test_render_progress_is_kept_for_the_active_job_only() -> None:
    from i_am_the_director_now.domain.types import RenderProgress

    sim = sized_sim()
    sim.seed()
    sim.complete_literal()
    sim.instruct("she waves")
    sim.direct(sim.last(StartContinuationDirection))
    render = sim.last(RenderAction)
    step = sim.send(RenderProgress(render.effect_id, render.job.job_id, "action", "diffusion", 4, 11, sim.tick()))
    (event,) = step.events
    assert event.kind == "job.progress" and event.data["step"] == 4 and event.data["stage"] == "render"
    assert sim.c.snapshot().active.progress == {"render": "action", "phase": "diffusion", "step": 4, "steps": 11}
    assert not step.records  # nothing to persist
    stale = sim.send(RenderProgress(render.effect_id + 99, render.job.job_id, "action", "decode", None, None))
    assert stale.events == ()  # another effect's progress is dropped quietly (no event.ignored noise)
    step = sim.render(render)
    assert [e.kind for e in step.events] == ["job.stage"] and step.events[0].data["stage"] == "package"
    assert sim.c.snapshot().active.progress is None
