"""W83 outcome 2: the coordinator's one step that continues another scene (``SceneResumed``, ADR 0032).

In one step the current scene's work in progress ends exactly as a new starting picture ends it (its render stopped
once, its waiting directions superseded and its stored queue emptied, a director call dropped when it answers), the
models the event names are taken with it or both are refused, and the coordinator becomes the given scene as a restart
restores it. Pure, in the style of ``test_coordinator.py``: the restored scene is built from the coordinator's own
snapshot of that scene (what ``recovery.restored_scene`` rebuilds from the database).
"""

from __future__ import annotations

import dataclasses

import pytest

import i_am_the_director_now.domain.references as refs
from i_am_the_director_now.domain.coordinator import Coordinator, CoordinatorConfig, SubmissionRejected
from i_am_the_director_now.domain.types import (
    TERMINAL_PHASES,
    DiscardStaging,
    EpochStatus,
    GpuBundleRequested,
    JobFailed,
    PackageAction,
    Phase,
    PublishBundle,
    QueueState,
    ReferenceImage,
    ReferencesChanged,
    RenderAction,
    RestoredScene,
    SceneResumed,
    SceneSnapshot,
    StartContinuationDirection,
    StopRender,
)

from .test_cast_loras import ANNA, BASE2, CAST_BUNDLES, WREN
from .test_coordinator import DIRECTOR, GPU, PROFILE, PROMPT_1, UPLOAD_A, UPLOAD_B, Sim, literal_ready

REASON = "stopped: you continued another scene"


def scene_of(snap: SceneSnapshot) -> RestoredScene:
    """What a restart (and continuing) restores of the scene ``snap`` shows: its committed state, its own records."""
    return RestoredScene(
        epoch=snap.epoch, mode=snap.mode, status=snap.epoch_status, preview=snap.preview, head_anchor=snap.head_anchor,
        head_bundle_id=snap.head_bundle_id, head_revision=snap.head_revision, context=snap.context,
        records=tuple(r for r in snap.records if r.epoch == snap.epoch and r.status in TERMINAL_PHASES),
        reference_anchor=snap.reference_anchor, profile=snap.profile, references=snap.references, takes=snap.takes,
        head_slot=snap.head_slot,
    )  # fmt: skip


def two_scenes(sim: Sim) -> tuple[RestoredScene, int]:
    """Scene 1 with an opening and one segment (left idle), then scene 2 (the current one); scene 1's state and its
    segment's revision."""
    literal_ready(sim, UPLOAD_B)
    first = sim.instruct("she sets the table").revision
    sim.direct(sim.last(StartContinuationDirection))
    sim.complete_action(sim.last(RenderAction))
    scene = scene_of(sim.c.snapshot())
    literal_ready(sim, UPLOAD_A)
    return scene, first


def rendering(sim: Sim) -> tuple[int, RenderAction, list[int]]:
    """In the current scene: a direction rendering and two waiting behind it."""
    r = sim.instruct("he pours the wine").revision
    sim.direct(sim.last(StartContinuationDirection))
    render = sim.last(RenderAction)
    waiting = [sim.instruct("he sits down").revision, sim.instruct("he waves").revision]
    return r, render, waiting


def resume(sim: Sim, scene: RestoredScene, **kw):  # noqa: ANN003, ANN201
    return sim.send(SceneResumed(scene, REASON, sim.tick(), **kw))


def test_an_idle_continue_becomes_that_scene_and_its_next_direction_continues_its_head() -> None:
    sim = Sim()
    one, first = two_scenes(sim)
    before = sim.c.snapshot()
    step = resume(sim, one)
    snap = sim.c.snapshot()
    assert (snap.epoch, snap.epoch_status, snap.head_anchor, snap.head_bundle_id) == (
        1, EpochStatus.READY, one.head_anchor, one.head_bundle_id)  # fmt: skip
    assert (snap.context, snap.profile, snap.head_slot, snap.reference_anchor) == (
        one.context, one.profile, one.head_slot, one.reference_anchor)  # fmt: skip
    assert {r.epoch for r in snap.records} == {1} and snap.record(first).status is Phase.PUBLISHED
    assert step.edited == 1 and step.epoch_start is None and step.effects == ()
    (event,) = [e for e in step.events if e.kind == "scene.resumed"]
    assert event.epoch == 1 and event.data["left"] == 2 and event.data["head_bundle_id"] == one.head_bundle_id
    assert snap.seq > before.seq  # event numbers go on
    # The next direction is directed against the entered head and context; ids go on after the newest.
    step = sim.instruct("she lights a candle")
    assert step.revision > max(r.revision for r in before.records)
    call = sim.last(StartContinuationDirection)
    assert (call.epoch, call.anchor, call.context) == (1, one.head_anchor, one.context)
    sim.direct(call)
    render = sim.last(RenderAction)
    assert render.job.epoch == 1 and render.job.conditioning_sha256 == one.head_anchor.sha256
    sim.complete_action(render)
    snap = sim.c.snapshot()
    assert snap.head_revision == step.revision and snap.epoch == 1 and snap.context.context_revision > \
        before.context.context_revision  # fmt: skip


def test_leaving_a_scene_stops_its_render_once_and_clears_its_queue_in_the_same_step() -> None:
    sim = Sim()
    one, _ = two_scenes(sim)
    r, render, waiting = rendering(sim)
    step = resume(sim, one)
    stops = [e for e in step.effects if isinstance(e, StopRender)]
    assert [(s.job_id, s.reason) for s in stops] == [(render.job.job_id, REASON)]
    changed = {rec.revision: rec for rec in step.records}
    assert changed[r].status is Phase.SUPERSEDED
    for revision in waiting:
        assert changed[revision].status is Phase.SUPERSEDED and changed[revision].queue == {"cleared": "other_scene"}
    # T1: the left scene's stored queue is emptied by this very step (the entered scene's stays empty).
    assert step.queue == (QueueState(2), QueueState(1))
    cleared = sim.c.snapshot().queue_cleared
    assert cleared["reason"] == "other_scene" and cleared["label"] == "another scene" and cleared["count"] == 2
    # The left scene's records leave the history once the step is saved; the stopped render stays stale.
    snap = sim.c.snapshot()
    assert {rec.epoch for rec in snap.records} == {1} and snap.active.stale and snap.active.revision == r
    step = sim.send(JobFailed(render.effect_id, "render", "RenderCancelled: CANCELLED", sim.tick()))
    assert [e.kind for e in step.events][0] == "job.discarded"
    assert [e.job_id for e in step.effects if isinstance(e, DiscardStaging)] == [render.job.job_id]
    assert sim.c.snapshot().head_bundle_id == one.head_bundle_id and sim.c.snapshot().active is None


def test_a_continue_while_the_segment_is_packaged_lets_it_end_and_publishes_nothing() -> None:
    sim = Sim()
    one, _ = two_scenes(sim)
    _, render, _ = rendering(sim)
    (pkg,) = [e for e in sim.render(render).effects if isinstance(e, PackageAction)]
    step = resume(sim, one)
    assert not any(isinstance(e, StopRender) for e in step.effects)
    step = sim.package(pkg)
    assert not any(isinstance(e, PublishBundle) for e in step.effects)
    assert [e.job_id for e in step.effects if isinstance(e, DiscardStaging)] == [render.job.job_id]
    assert sim.c.snapshot().head_bundle_id == one.head_bundle_id


def test_leave_and_return_the_stopped_render_and_director_call_are_still_discarded() -> None:
    """T10: a scene can be the current one again; its old work is told apart by its stale mark, not by its epoch."""
    sim = Sim()
    one, _ = two_scenes(sim)
    r, render, _ = rendering(sim)
    resume(sim, one)
    sim.instruct("she smiles")  # a director call in scene 1 ...
    call = sim.last(StartContinuationDirection)
    step = resume(sim, _scene_two(sim))  # ... then back to scene 2, whose render was stopped when it was left
    assert sim.c.snapshot().epoch == 2 and not any(isinstance(e, StopRender) for e in step.effects)
    step = sim.direct(call)  # the call answers after the return: dropped
    assert [e.kind for e in step.events] == ["revision.proposal_discarded"] and step.effects == ()
    step = sim.render(render)  # the render stopped when scene 2 was left answers while scene 2 is current again
    assert [e.kind for e in step.events][0] == "job.discarded"
    assert not any(isinstance(e, PackageAction) for e in step.effects)
    assert not any(e.kind == "bundle.published" and e.revision == r for e in sim.events)
    assert sim.c.snapshot().head_bundle_id == sim.kept_two.head_bundle_id and sim.c.snapshot().active is None


def _scene_two(sim: Sim) -> RestoredScene:
    """Scene 2 as the database holds it after it was left (its committed state when its opening was published)."""
    return sim.kept_two


@pytest.fixture(autouse=True)
def _keep_scene_two(monkeypatch):  # noqa: ANN001, ANN202
    """Each Sim keeps scene 2's committed state at the moment it becomes ready (what the database holds of it)."""
    real = Sim.complete_literal

    def complete_literal(self):  # noqa: ANN001, ANN202
        step = real(self)
        snap = self.c.snapshot()
        if snap.epoch == 2:
            self.kept_two = scene_of(snap)
        return step

    monkeypatch.setattr(Sim, "complete_literal", complete_literal)


def _cast_sim() -> Sim:
    sim = Sim()
    sim.c = Coordinator(CoordinatorConfig(GPU, DIRECTOR, PROMPT_1, PROFILE, identity_loras=(WREN,),
                                          cast_bundles={GPU: {(WREN.id,): "g-w"}}))  # fmt: skip
    return sim


def test_the_models_come_with_the_continue_and_land_only_after_the_stale_render_ends() -> None:
    """As a scene start's (test_scene_start_models): a render still running keeps the models it has until it ends."""
    sim = _cast_sim()
    one, _ = two_scenes(sim)
    rendering(sim)
    render = sim.last(RenderAction)
    models = GpuBundleRequested(BASE2, "continue", sim.tick(), (WREN, ANNA), CAST_BUNDLES)
    step = resume(sim, one, gpu=models)
    assert sim.c.snapshot().gpu_bundle_id == GPU and not any(isinstance(e, RenderAction) for e in step.effects)
    sim.instruct("she lights a candle")
    sim.direct(sim.last(StartContinuationDirection))
    assert sim.last(RenderAction) is render  # nothing renders before the stopped render's outcome
    step = sim.send(JobFailed(render.effect_id, "render", "stopped", sim.tick()))
    new = next(e for e in step.effects if isinstance(e, RenderAction))
    assert sim.c.snapshot().gpu_bundle_id == BASE2 and new.job.gpu_bundle_id in CAST_BUNDLES[BASE2].values()
    assert new.job.epoch == 1 and new.job.conditioning_sha256 == one.head_anchor.sha256


def _state(c: Coordinator) -> tuple:
    snap = c.snapshot()
    return (snap, c._next_gpu_bundle, c._next_models, dict(c._loras), c._next_revision, c._next_effect,  # noqa: SLF001
            tuple(rec.record() for rec in c._revisions.values()), c._queue_saved)  # noqa: SLF001


def test_a_refused_continue_changes_nothing() -> None:
    sim = _cast_sim()
    one, _ = two_scenes(sim)
    rendering(sim)
    models = GpuBundleRequested(BASE2, "continue", sim.tick(), (WREN, ANNA), CAST_BUNDLES)
    current = scene_of(sim.c.snapshot())
    open_record = dataclasses.replace(one.records[-1], status=Phase.RENDERING)
    refused = {
        "a scene that never opened": dataclasses.replace(one, status=EpochStatus.FAILED, head_anchor=None,
                                                         head_bundle_id=None, head_revision=None),
        "the current scene": dataclasses.replace(current, records=()),
        "a record still in flight": dataclasses.replace(one, records=(*one.records[:-1], open_record)),
        "an epoch not made yet": dataclasses.replace(one, epoch=9, context=dataclasses.replace(one.context, epoch=9)),
        "a context of another scene": dataclasses.replace(one, context=dataclasses.replace(one.context, epoch=2)),
    }
    before = _state(sim.c)
    for why, scene in refused.items():
        with pytest.raises(SubmissionRejected):
            resume(sim, scene)
        assert _state(sim.c) == before, why
    for gpu in (dataclasses.replace(models, cast_bundles={}), dataclasses.replace(models, bundle_id="")):
        with pytest.raises(SubmissionRejected):
            resume(sim, one, gpu=gpu)
        assert _state(sim.c) == before
    with pytest.raises(SubmissionRejected):
        sim.send(SceneResumed(one, " ", sim.tick()))
    assert _state(sim.c) == before


def test_the_entered_scenes_records_stay_in_the_snapshot_and_the_left_ones_go() -> None:
    """T2: the entered scene's own records come back whatever their age, and none of another scene stays; a reference
    change after the continue is the user's, compared with the entered scene's own latest revision."""
    sim = Sim()
    one, _ = two_scenes(sim)
    for words in ("he waves", "he nods", "he sits"):  # scene 2 grows past scene 1
        sim.instruct(words)
        sim.direct(sim.last(StartContinuationDirection))
        sim.complete_action(sim.last(RenderAction))
    resume(sim, one)
    snap = sim.c.snapshot()
    assert sorted(r.revision for r in snap.records) == sorted(r.revision for r in one.records)
    unchanged = sim.instruct("she lights a candle").revision
    anna = ReferenceImage("upload_00000000000000aa", "subject", "Anna", "C:\\m\\a.png", "a" * 64, 10, 10)
    sim.send(ReferencesChanged((anna,), "add"))
    changed = sim.instruct("she sits down").revision
    snap = sim.c.snapshot()
    assert snap.record(unchanged).references["change"] is None
    assert snap.record(changed).references["change"] == refs.CHANGE_USER
