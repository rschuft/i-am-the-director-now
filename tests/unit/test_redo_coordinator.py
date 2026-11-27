"""Post-S13 R1, the pure coordinator: redo a segment (latest / body), takes, supersession, refusals, atomicity."""

import pytest

from i_am_the_director_now.domain.coordinator import SubmissionRejected
from i_am_the_director_now.domain.types import (
    AnchorInfo,
    InstructionSubmitted,
    JobFailed,
    PackageAction,
    Phase,
    PublishBundle,
    RedoMode,
    RedoSpec,
    RedoSubmitted,
    RenderAction,
    StartContinuationDirection,
    StartOpeningDirection,
    TakeSelected,
)
from i_am_the_director_now.steering.scene_context import SceneContext

from .test_coordinator import SEED, UPLOAD_A, Sim, sha


def published_scene(segments: int = 3) -> tuple[Sim, list[int]]:
    """A seeded scene: the opening and ``segments - 1`` continuations, all published."""
    sim = Sim()
    revisions = [sim.seed(UPLOAD_A, SEED).revision]
    sim.direct(sim.last(StartOpeningDirection))
    sim.complete_action(sim.last(RenderAction))
    for n in range(1, segments):
        revisions.append(sim.instruct(f"direction {n}").revision)
        sim.direct(sim.last(StartContinuationDirection))
        sim.complete_action(sim.last(RenderAction))
    return sim, revisions


def anchor_of(sim: Sim, revision: int) -> AnchorInfo:
    rec = sim.c.snapshot().record(revision)
    return AnchorInfo(rec.result.next_anchor_id, rec.result.next_anchor_sha256,
                      rf"D:\media\published\{rec.result.bundle_id}\anchor.png", revision, "render_last_frame")


def spec(sim: Sim, revisions: list[int], index: int, mode: RedoMode, context: SceneContext | None = None) -> RedoSpec:
    slot = revisions[index]
    rec = sim.c.snapshot().record(slot)
    base = None if index == 0 else anchor_of(sim, revisions[index - 1])
    ctx = context or SceneContext(epoch=rec.epoch, context_revision=1 + index, anchor_revision=0 if base is None
                                  else base.revision)  # fmt: skip
    body = mode is RedoMode.BODY
    return RedoSpec(mode, slot, slot, rec.result.bundle_id, index + 1, base, ctx,
                    end_anchor=anchor_of(sim, slot) if body else None,
                    tail_path=rf"D:\media\published\{rec.result.bundle_id}\action.mp4" if body else None,
                    tail_frames=25 if body else 0)  # fmt: skip


def redo(sim: Sim, s: RedoSpec, text: str = "do it again", **kw):
    return sim.send(RedoSubmitted(text, s, sim.tick(), **kw))


def run_to_package(sim: Sim, render: RenderAction):
    step = sim.render(render)
    (pkg,) = [e for e in step.effects if isinstance(e, PackageAction)]
    return pkg


def test_latest_redo_renders_from_the_segments_own_start_and_its_anchor_becomes_the_head() -> None:
    sim, revs = published_scene(3)
    before = sim.c.snapshot()
    s = spec(sim, revs, 2, RedoMode.LATEST)
    step = redo(sim, s, "walk to the door instead")
    r = step.revision
    (direct,) = step.effects
    # The director sees the segment's start (anchor 2) and the context before the segment, not the head.
    assert isinstance(direct, StartContinuationDirection) and direct.anchor == s.base
    assert direct.context == s.base_context
    step = sim.direct(direct)
    (render,) = step.effects
    job = render.job
    assert job.redo == s and job.conditioning_sha256 == s.base.sha256 and job.conditioning_anchor_id == s.base.anchor_id
    sim.complete_action(render)
    snap = sim.c.snapshot()
    rec = snap.record(r)
    assert rec.status is Phase.PUBLISHED and rec.slot == revs[2] and rec.redo["mode"] == "latest"
    assert snap.head_revision == r and snap.head_slot == revs[2] and snap.head_anchor.sha256 == rec.result.next_anchor_sha256
    assert snap.head_anchor.sha256 != before.head_anchor.sha256
    assert dict(snap.takes) == {revs[2]: r}
    # The context is the one before the slot, advanced by this take (the replaced take's beat is gone).
    assert snap.context.recent_beats[-1].revision == r and snap.context.anchor_revision == r
    published = [e for e in sim.events if e.kind == "bundle.published"][-1]
    assert published.data["replaces_bundle_id"] == before.head_bundle_id and published.data["redo"] == "latest"


def test_body_redo_keeps_the_head_and_publishes_only_on_the_segments_own_anchor() -> None:
    sim, revs = published_scene(3)
    before = sim.c.snapshot()
    s = spec(sim, revs, 1, RedoMode.BODY)
    r = redo(sim, s, "set the plates down slower", direct=True).revision
    render = sim.last(RenderAction)
    assert render.job.redo == s and render.job.conditioning_sha256 == s.base.sha256
    assert render.job.hold_requested is None  # the hold does not apply: the end is pinned
    pkg = run_to_package(sim, render)
    step = sim.package(pkg, anchor_sha=s.end_anchor.sha256)
    (pub,) = [e for e in step.effects if isinstance(e, PublishBundle)]
    step = sim.publish(pub)
    snap = sim.c.snapshot()
    rec = snap.record(r)
    assert rec.status is Phase.PUBLISHED and rec.result.next_anchor_sha256 == s.end_anchor.sha256
    assert rec.result.next_anchor_id == s.end_anchor.anchor_id  # anchor k is the same anchor
    assert (snap.head_revision, snap.head_bundle_id, snap.head_anchor) == (
        before.head_revision, before.head_bundle_id, before.head_anchor)  # fmt: skip
    assert dict(snap.takes) == {revs[1]: r}
    assert step.commit is None and step.take_published == (rec.result.bundle_id, rec.epoch, r)
    assert step.takes == ((rec.epoch, revs[1], r),)
    # The slot's beat in the director context is now this take's request; the anchor revision stays.
    assert [b.revision for b in snap.context.recent_beats] == [revs[0], r, revs[2]]
    assert snap.context.anchor_revision == before.context.anchor_revision
    assert step.context == snap.context


def test_a_body_redo_whose_end_did_not_survive_is_rejected_and_the_slot_keeps_its_take() -> None:
    sim, revs = published_scene(3)
    before = sim.c.snapshot()
    s = spec(sim, revs, 1, RedoMode.BODY)
    r = redo(sim, s, direct=True).revision
    step = sim.package(run_to_package(sim, sim.last(RenderAction)), anchor_sha=sha("another last frame"))
    assert not any(isinstance(e, PublishBundle) for e in step.effects)
    snap = sim.c.snapshot()
    assert snap.record(r).status is Phase.FAILED and "does not end on the segment's anchor" in snap.record(r).error
    assert snap.takes == () and snap.head_bundle_id == before.head_bundle_id and snap.active is None


@pytest.mark.parametrize("stage", ["render", "package", "publish"])
def test_a_failed_redo_changes_nothing(stage) -> None:
    sim, revs = published_scene(2)
    before = sim.c.snapshot()
    r = redo(sim, spec(sim, revs, 1, RedoMode.LATEST), direct=True).revision
    render = sim.last(RenderAction)
    if stage == "render":
        sim.send(JobFailed(render.effect_id, "render", "boom", sim.tick()))
    else:
        pkg = run_to_package(sim, render)
        if stage == "package":
            sim.send(JobFailed(pkg.effect_id, "package", "boom", sim.tick()))
        else:
            step = sim.package(pkg)
            (pub,) = [e for e in step.effects if isinstance(e, PublishBundle)]
            sim.send(JobFailed(pub.effect_id, "publish", "boom", sim.tick()))
    snap = sim.c.snapshot()
    assert snap.record(r).status is Phase.FAILED
    assert (snap.head_bundle_id, snap.head_anchor, snap.takes, snap.context) == (
        before.head_bundle_id, before.head_anchor, (), before.context)  # fmt: skip


def test_latest_redo_runs_before_a_waiting_direction_which_continues_from_the_new_take() -> None:
    # Post-S13 W2: a waiting direction is never replaced by a redo; the redo renders first (it changes the segment the
    # direction continues from), and the direction is directed anew against the redo's take.
    sim, revs = published_scene(2)
    queued = sim.instruct("then sit down").revision  # directing: not on the GPU yet
    stale = sim.last(StartContinuationDirection)  # its director call, computed on the old take
    r = redo(sim, spec(sim, revs, 1, RedoMode.LATEST), direct=True).revision
    snap = sim.c.snapshot()
    assert snap.record(queued).status is Phase.QUEUED and snap.active.revision == r
    assert snap.pending_revision == queued  # first in line again, behind the redo's render
    # While the redo renders, another latest redo is refused (the active render is never interrupted).
    with pytest.raises(SubmissionRejected, match="being made"):
        redo(sim, spec(sim, revs, 1, RedoMode.LATEST))
    sim.complete_action(sim.last(RenderAction))
    step = sim.direct(stale)  # the old take's proposal comes back: discarded, the direction is directed again
    assert [e.revision for e in step.events if e.kind == "revision.proposal_discarded"] == [queued]
    direct = sim.last(StartContinuationDirection)
    assert direct.revision == queued and direct is not stale
    assert direct.anchor.sha256 == sim.c.snapshot().head_anchor.sha256 == sim.c.snapshot().record(r).result.next_anchor_sha256
    sim.complete_action([e for e in sim.direct(direct).effects if isinstance(e, RenderAction)][0])
    assert sim.c.snapshot().record(queued).status is Phase.PUBLISHED


def test_a_new_direction_waits_behind_a_waiting_redo_and_a_second_redo_is_refused() -> None:
    sim, revs = published_scene(2)
    r = redo(sim, spec(sim, revs, 1, RedoMode.LATEST)).revision  # directing
    later = sim.instruct("something else").revision
    snap = sim.c.snapshot()
    assert snap.record(r).status is Phase.DIRECTING and (snap.pending_revision, snap.queued_revisions) == (r, (later,))
    with pytest.raises(SubmissionRejected, match="already waits"):
        redo(sim, spec(sim, revs, 1, RedoMode.LATEST))
    assert sim.c.snapshot().takes == ()


def test_redo_refusals_name_the_reason() -> None:
    sim, revs = published_scene(3)
    with pytest.raises(SubmissionRejected, match="no longer the scene's latest"):
        redo(sim, spec(sim, revs, 1, RedoMode.LATEST))
    with pytest.raises(SubmissionRejected, match="redone freely"):
        redo(sim, spec(sim, revs, 2, RedoMode.BODY))
    with pytest.raises(SubmissionRejected, match="empty"):
        redo(sim, spec(sim, revs, 1, RedoMode.BODY), "   ")
    sim.instruct("a queued direction")
    with pytest.raises(SubmissionRejected, match="queued or being made"):
        redo(sim, spec(sim, revs, 1, RedoMode.BODY))


def test_a_redo_that_went_stale_before_dispatch_fails_instead_of_publishing() -> None:
    sim, revs = published_scene(3)
    s = spec(sim, revs, 1, RedoMode.BODY)
    r = redo(sim, s).revision  # directing (the director is on)
    direct = sim.last(StartContinuationDirection)
    # Meanwhile the slot's active take changes (a coordinator-level switch to a take of the same end).
    sim.c._takes[revs[1]] = 999  # noqa: SLF001 - simulate a concurrent take change the runtime would have refused
    step = sim.direct(direct)
    assert not any(isinstance(e, RenderAction) for e in step.effects)
    assert sim.c.snapshot().record(r).status is Phase.FAILED


def test_the_seeded_openings_take_renders_from_the_upload() -> None:
    sim, revs = published_scene(1)
    s = spec(sim, revs, 0, RedoMode.LATEST, SceneContext(epoch=1, context_revision=1))
    step = redo(sim, s, "he laughs")
    (direct,) = step.effects
    assert isinstance(direct, StartOpeningDirection) and direct.seed_prompt == "he laughs"
    (render,) = sim.direct(direct).effects
    assert render.job.render_mode == "seeded_opening" and render.job.conditioning_sha256 == UPLOAD_A
    sim.complete_action(render)
    snap = sim.c.snapshot()
    assert snap.head_slot == revs[0] and snap.reference_anchor.sha256 == snap.head_anchor.sha256  # the new A0


def test_take_switch_rules() -> None:
    sim, revs = published_scene(3)
    s = spec(sim, revs, 1, RedoMode.BODY)
    r = redo(sim, s, direct=True).revision
    step = sim.package(run_to_package(sim, sim.last(RenderAction)), anchor_sha=s.end_anchor.sha256)
    sim.publish(next(e for e in step.effects if isinstance(e, PublishBundle)))
    snap = sim.c.snapshot()
    old = snap.record(revs[1])
    new = snap.record(r)

    def switch(take, replaces, replaces_anchor, **kw):
        return sim.send(TakeSelected(revs[1], take, anchor_of(sim, take.revision), replaces,
                                     snap.record(replaces).result.bundle_id, replaces_anchor, at=sim.tick(), **kw))

    # Back to the first take: same end anchor, an earlier segment: allowed; the head stays.
    step = switch(old, r, new.result.next_anchor_sha256)
    after = sim.c.snapshot()
    assert dict(after.takes) == {} and after.head_bundle_id == snap.head_bundle_id
    assert step.takes == ((old.epoch, revs[1], revs[1]),)
    assert [e for e in step.events if e.kind == "take.selected"][0].data["replaces_bundle_id"] == new.result.bundle_id
    # A stale view (it thinks the redo is still active) is refused.
    with pytest.raises(SubmissionRejected, match="changed"):
        switch(new, r, new.result.next_anchor_sha256)
    # An earlier segment never switches to a take that ends elsewhere.
    with pytest.raises(SubmissionRejected, match="same frame"):
        switch(new, revs[1], sha("some other anchor"))
    # The latest segment switches freely and its take's anchor becomes the head.
    r2 = redo(sim, spec(sim, revs, 2, RedoMode.LATEST), direct=True).revision
    sim.complete_action(sim.last(RenderAction))
    first = sim.c.snapshot().record(revs[2])
    ctx = SceneContext(epoch=1, context_revision=2, anchor_revision=revs[1])
    sim.send(TakeSelected(revs[2], first, anchor_of(sim, revs[2]), r2, sim.c.snapshot().record(r2).result.bundle_id,
                          sim.c.snapshot().record(r2).result.next_anchor_sha256, ctx, at=sim.tick()))  # fmt: skip
    after = sim.c.snapshot()
    assert after.head_revision == revs[2] and after.head_anchor.sha256 == first.result.next_anchor_sha256
    assert after.context.recent_beats[-1].revision == revs[2]
    # Nothing switches while a direction is on its way.
    sim.send(InstructionSubmitted("queued", sim.tick()))
    with pytest.raises(SubmissionRejected, match="queued or being made"):
        sim.send(TakeSelected(revs[2], first, anchor_of(sim, revs[2]), revs[2], first.result.bundle_id,
                              first.result.next_anchor_sha256, ctx, at=sim.tick()))  # fmt: skip
