"""A refused scene start changes nothing of the models (W66).

A scene start adopts the video-model picks made since the last one. The selection is planned first; the start's one
step carries its bundle and LoRAs to the coordinator, and the runtime adopts it only once that step is accepted. So
whatever refuses a start, the current scene keeps its bundle, identity LoRAs, per-cast bundles, adopted picks and model
records, its work goes on, the page gets the real reason, and the pending picks stay pending for the next start. A
video-model preview of the next scene adopts the picks in the same way.

The model selections are real (``test_lora_strength``'s synthetic models and rig); nothing loads.
"""

from __future__ import annotations

import dataclasses
import threading
from pathlib import Path

import pytest

from i_am_the_director_now.domain.coordinator import Coordinator, CoordinatorConfig, SubmissionRejected
from i_am_the_director_now.domain.types import (
    GpuBundleRequested,
    JobFailed,
    Phase,
    RenderAction,
    RenderProfile,
    SeedSubmitted,
)
from i_am_the_director_now.application.runtime import bundle_options
from i_am_the_director_now.inference.client import GpuWorkerClient, WorkerConfig, pinned_bundle_probe
from i_am_the_director_now.inference.worker import FAKE_ENV
from i_am_the_director_now.media.anchors import AnchorError
from i_am_the_director_now.models import picks as model_picks
from i_am_the_director_now.models.resolver import select_bundle

from .test_cast_loras import ANNA, BASE2, CAST_BUNDLES, WREN
from .test_lora_strength import LTX, StrengthRig, models  # noqa: F401 - a fixture
from .test_scene_runtime import GPU, SEED, TIMEOUT

PLAIN = model_picks.lora_switch_key(LTX, "plain")
FAULT = "Saving to the app's database failed"
DISK = OSError(28, "No space left on device")


def _state(rt) -> dict:  # noqa: ANN001
    """Everything a scene start may change of the models, in the runtime, its context and the coordinator."""
    with rt._lock:  # noqa: SLF001
        c, ctx, snap = rt._coordinator, rt.models_context, rt.snapshot()  # noqa: SLF001
        return {"epoch": snap.epoch, "bundle": snap.gpu_bundle_id, "next": c._next_gpu_bundle,  # noqa: SLF001
                "next models": c._next_models, "coordinator's LoRAs": dict(c._loras),  # noqa: SLF001
                "coordinator's cast bundles": {b: dict(m) for b, m in c._cast_bundles.items()},  # noqa: SLF001
                "LoRAs": rt.identity_loras, "cast bundles": {b: dict(m) for b, m in rt.cast_bundles.items()},
                "plain": rt._plain_bundle, "context's plain": ctx.plain, "adopted": dict(ctx.adopted_picks),  # noqa: SLF001
                "pending": ctx.dirty, "planned": ctx.planned, "scene's model": rt._scene_model,  # noqa: SLF001
                "scene's record": rt.store.session(snap.epoch).model if snap.epoch else None,
                "models": rt.models, "bundles known": set(ctx.bundles)}  # fmt: skip


CHANGES = pytest.mark.parametrize("change", ["a LoRA less", "a LoRA more", "another model and a LoRA more"])


def _another_model(rig: StrengthRig) -> None:
    """From now on the selections are of another base bundle (as another transformer's pick makes them)."""
    ctx, real = rig.runtime.models_context, rig.runtime.models_context.reselect

    def reselect(*args):  # noqa: ANN002, ANN202
        made = real(*args)
        options = dataclasses.replace(made.options, cast_bundles={BASE2: made.options.cast_bundles[made.bundle_id]})
        rig.selections[-1] = dataclasses.replace(made, bundle_id=BASE2, options=options)
        return rig.selections[-1]

    ctx.reselect = reselect


def _pending(rig: StrengthRig, change: str):  # noqa: ANN202
    """A scene, then a video pick for the next one: the LoRA ``plain`` switched off ("a LoRA less"), or on again after
    a scene that started without it ("a LoRA more"), with another base bundle too (the bundle of before, asked for
    again, cannot serve the LoRAs of now)."""
    rt = rig.start()
    if change != "a LoRA less":
        rt.set_model_pick(PLAIN, "off")
    rig.published(rt.submit_seed(rig.image, SEED))
    if change == "another model and a LoRA more":
        _another_model(rig)
    rt.set_model_pick(PLAIN, "off" if change == "a LoRA less" else None)
    assert rt.models_context.dirty
    return rt, ("look",) if change == "a LoRA less" else ("look", "plain")


def _starts_with_the_picks(rig: StrengthRig, loras: tuple[str, ...]) -> None:
    """The next scene start works and uses the pending picks (the W63 finding: it was refused too)."""
    rt = rig.runtime
    record = rig.published(rt.submit_seed(rig.image, SEED))
    planned = rig.selections[-1]
    assert tuple(sorted(lora.id for lora in planned.identity_loras)) == loras == \
        tuple(sorted(lora.id for lora in rt.identity_loras))  # fmt: skip
    assert rig.request(record.revision).model_bundle_id == planned.options.cast_bundles[planned.bundle_id][loras]
    state = _state(rt)
    assert state["bundle"] == state["plain"] == state["context's plain"] == planned.bundle_id
    assert state["scene's record"]["bundle_id"] == state["scene's model"].bundle_id == planned.bundle_id
    assert not state["pending"] and state["planned"] is None and state["adopted"] == planned.picks


@CHANGES
def test_a_start_refused_by_a_storage_fault_changes_nothing_and_says_so(models, tmp_path: Path, change) -> None:  # noqa: F811
    rig = StrengthRig(tmp_path / "rig", models)
    rt, loras = _pending(rig, change)
    try:
        before, seq = _state(rt), rt.snapshot().seq
        rt._storage_failed(DISK)  # noqa: SLF001 - an earlier write failed
        with pytest.raises(SubmissionRejected) as refused:
            rt.submit_seed(rig.image, SEED)
        assert str(refused.value) == rt.storage_fault and FAULT in str(refused.value)
        assert _state(rt) == before and rt.snapshot().seq == seq  # not even an event
        rt._storage_fault = None  # noqa: SLF001 - as after a restart, with the same models
        _starts_with_the_picks(rig, loras)
    finally:
        rt.close()
    assert rt.faults == []


@CHANGES
@pytest.mark.parametrize("why", ["the words are too long", "a picture that cannot be used", "no such end picture",
                                 "no such actor"])  # fmt: skip
def test_an_ordinary_refusal_changes_nothing_and_the_next_start_uses_the_picks(models, tmp_path: Path, change,  # noqa: F811
                                                                               why, monkeypatch) -> None:  # fmt: skip
    rig = StrengthRig(tmp_path / "rig", models)
    rt, loras = _pending(rig, change)
    words, kw, expect = SEED, {}, SubmissionRejected
    if why == "the words are too long":
        words = "a" * 2001
    elif why == "no such end picture":
        kw["keyframe"] = "k_000000000000"
    elif why == "no such actor":
        kw["actors"], expect = ["actor_nobody"], Exception
    try:
        before = _state(rt)
        with monkeypatch.context() as patch:
            if why == "a picture that cannot be used":
                def unusable(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
                    raise AnchorError("no picture")

                patch.setattr(rig.media, "normalize_upload", unusable)
                expect = AnchorError
            with pytest.raises(expect) as refused:
                rt.submit_seed(rig.image, words, **kw)
        assert "GPU bundle" not in str(refused.value)
        assert _state(rt) == before
        _starts_with_the_picks(rig, loras)
    finally:
        rt.close()
    assert rt.faults == []


@pytest.mark.parametrize("step", ["the picture is prepared", "the models are selected", "the prompt is observed",
                                  "the start is delivered"])  # fmt: skip
def test_a_save_that_fails_at_any_step_before_the_starts_own_refuses_it_whole(models, tmp_path: Path, step,  # noqa: F811
                                                                              monkeypatch) -> None:  # fmt: skip
    """A write of something else fails meanwhile (another step's, or one the start's own delivery makes first)."""
    rig = StrengthRig(tmp_path / "rig", models)
    rt, loras = _pending(rig, "another model and a LoRA more")
    try:
        before = _state(rt)
        with monkeypatch.context() as patch:
            if step == "the prompt is observed":  # the delivery's own first step (the prompt was edited): not saved
                patch.setattr(rt.director, "current_prompt_sha", lambda: "cd" * 32)
                real = rt.store.save_step

                def save(saved, **kwargs):  # noqa: ANN001, ANN003, ANN202
                    if any(e.kind == "director.prompt" for e in saved.events):
                        raise DISK
                    return real(saved, **kwargs)

                patch.setattr(rt.store, "save_step", save)
            else:
                owner, name = {"the picture is prepared": (rig.media, "normalize_upload"),
                               "the models are selected": (rt.models_context, "reselect"),
                               "the start is delivered": (rt, "_deliver")}[step]
                original = getattr(owner, name)

                def faulty(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
                    if rt.storage_fault is None:
                        rt._storage_failed(DISK)  # noqa: SLF001
                    return original(*args, **kwargs)

                patch.setattr(owner, name, faulty)
            with pytest.raises(SubmissionRejected, match=FAULT):
                rt.submit_seed(rig.image, SEED)
        assert _state(rt) == before
        rt._storage_fault = None  # noqa: SLF001
        _starts_with_the_picks(rig, loras)
    finally:
        rt.close()
    assert rt.faults == []


def test_a_start_whose_own_save_fails_goes_on_whole_and_a_restart_returns_to_the_scene_before(models,  # noqa: F811
                                                                                              tmp_path: Path,
                                                                                              monkeypatch) -> None:  # fmt: skip
    """The one failure left once a start is accepted (W45: a step whose write failed still runs): the new scene runs
    whole on its models, nothing else can start, and the database still holds the whole scene before."""
    rig = StrengthRig(tmp_path / "rig", models)
    rt, loras = _pending(rig, "another model and a LoRA more")
    try:
        old = rt.store.session(1)
        real = rt.store.save_step

        def save(step, **kwargs):  # noqa: ANN001, ANN003, ANN202
            if step.epoch_start is not None:
                raise DISK
            return real(step, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(rt.store, "save_step", save)
            revision = rt.submit_seed(rig.image, SEED)
        state = _state(rt) if rt.store.session(2) else None
        assert state is None and rt.store.session(1) == old and FAULT in rt.storage_fault
        assert rt.wait_for_revision(revision, TIMEOUT).epoch == 2
        assert rt.snapshot().epoch == 2 and tuple(x.id for x in rt.identity_loras) == loras
        assert rt.snapshot().gpu_bundle_id == rt._plain_bundle == rt.models_context.plain  # noqa: SLF001
        with pytest.raises(SubmissionRejected, match=FAULT):
            rt.submit_seed(rig.image, SEED)
    finally:
        rt.close()
    rt = rig.start()
    try:
        assert rt.snapshot().epoch == 1 and rt.storage_fault is None
    finally:
        rt.close()


def test_models_that_cannot_serve_the_scene_refuse_the_start_and_change_nothing(models, tmp_path: Path) -> None:  # noqa: F811
    rig = StrengthRig(tmp_path / "rig", models)
    rt, loras = _pending(rig, "another model and a LoRA more")
    try:
        ctx = rt.models_context
        real = ctx.reselect

        def incomplete():  # noqa: ANN202 - a selection without a bundle for every cast
            selection = real()
            return dataclasses.replace(selection, options=dataclasses.replace(selection.options, cast_bundles={}))

        before = _state(rt)
        ctx.reselect = incomplete
        with pytest.raises(SubmissionRejected, match="no GPU bundle is known"):  # here it is the real reason
            rt.submit_seed(rig.image, SEED)
        ctx.reselect = real
        assert _state(rt) == before
        _starts_with_the_picks(rig, loras)
    finally:
        rt.close()
    assert rt.faults == []


def test_a_refused_start_leaves_the_render_and_the_directions_of_the_scene_as_they_are(models, tmp_path: Path) -> None:  # noqa: F811
    rig = StrengthRig(tmp_path / "rig", models)
    rt, _ = _pending(rig, "another model and a LoRA more")
    try:
        bundle = rig.renderer.requests[-1].model_bundle_id
        rig.renderer.gates["continuation"] = gate = threading.Event()
        rendering = rt.submit_instruction("he waves", direct=True)
        rt.wait_until(lambda s: s.record(rendering).status is Phase.RENDERING, TIMEOUT)
        waiting = rt.submit_instruction("he sits down", direct=True)
        before = _state(rt)
        with pytest.raises(SubmissionRejected):
            rt.submit_seed(rig.image, "a" * 2001)
        assert _state(rt) == before
        gate.set()
        for revision in (rendering, waiting):
            rig.published(revision)
            assert rig.request(revision).model_bundle_id == bundle
    finally:
        gate.set()
        rt.close()
    assert rt.faults == []


def test_a_start_is_one_step_and_nothing_of_the_scene_before_starts_on_its_models(models, tmp_path: Path) -> None:  # noqa: F811
    """The bundle came in a step of its own before the start: what waited in the old scene could start on it."""
    rig = StrengthRig(tmp_path / "rig", models)
    rt, loras = _pending(rig, "another model and a LoRA more")
    try:
        delivered, real = [], rt._apply  # noqa: SLF001

        def apply(event, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003, ANN202
            delivered.append(type(event))
            return real(event, *args, **kwargs)

        rt._apply = apply  # noqa: SLF001
        _starts_with_the_picks(rig, loras)
        assert GpuBundleRequested not in delivered and delivered.count(SeedSubmitted) == 1
    finally:
        rt.close()


def test_the_worker_of_the_scene_stays_after_a_refused_start_and_the_next_one_switches_it(models, tmp_path: Path) -> None:  # noqa: F811
    """The real GPU client and worker processes (fake pipeline). The client only learns the planned bundles: what it
    serves and would start next stays (adopting them reset it, also under a render that was switching its worker)."""
    from i_am_the_director_now.childproc import ManagedChild

    root = tmp_path / "rig"
    root.mkdir()
    spawned: list[str] = []

    def spawn(args, **kw):  # noqa: ANN001, ANN003, ANN202
        spawned.append(args[args.index("--bundle-id") + 1])
        return ManagedChild(args, **kw)

    launch = select_bundle(models.settings, "ltx", picks={})
    client = GpuWorkerClient(
        WorkerConfig(allow_roots=(root / "media",), cwd=root, ready_timeout_s=60.0, log_file=root / "gpu-worker.log",
                     extra_env=((FAKE_ENV, "1"),)),
        bundle_probe=pinned_bundle_probe(launch.bundle_id), spawn=spawn,
        variants=bundle_options(launch, {}).variants)  # fmt: skip
    rig = StrengthRig(root, models, renderer=client)
    rt = rig.start()
    try:
        first = rig.published(rt.submit_seed(rig.image, SEED)).gpu_bundle_id
        rt.set_model_pick(PLAIN, "off")
        target, probe = client._target, client._probe  # noqa: SLF001
        with pytest.raises(SubmissionRejected):
            rt.submit_seed(rig.image, "a" * 2001)
        planned = rig.selections[-1]
        wanted = planned.options.cast_bundles[planned.bundle_id][("look",)]
        assert (client._target, client._probe, client.serving()) == (target, probe, first)  # noqa: SLF001
        assert wanted in client._variants and first in client._variants  # noqa: SLF001
        assert rig.published(rt.submit_instruction("he waves")).gpu_bundle_id == first and spawned == [first]
        assert rig.published(rt.submit_seed(rig.image, SEED)).gpu_bundle_id == wanted
    finally:
        rt.close()
    assert rt.faults == [] and spawned == [first, wanted]


# --- the coordinator's one step ---------------------------------------------------------------------------------------


def _coordinator() -> Coordinator:
    return Coordinator(CoordinatorConfig(GPU, "director@test", "ab" * 32, RenderProfile(768, 448, 24, 288),
                                         identity_loras=(WREN,), cast_bundles={GPU: {(WREN.id,): "g-w"}}))  # fmt: skip


def test_the_coordinator_takes_a_start_and_its_models_together_or_refuses_both() -> None:
    c = _coordinator()
    models = GpuBundleRequested(BASE2, "scene start", 1.0, (WREN, ANNA), CAST_BUNDLES)
    seed = SeedSubmitted("C:\\m\\upload.png", "cd" * 32, "he waves", 1.0, None, True, (), None, models)
    for refused in (dataclasses.replace(seed, seed_prompt="a" * 2001), dataclasses.replace(seed, size=(1, 1)),
                    dataclasses.replace(seed, gpu=dataclasses.replace(models, cast_bundles={}))):  # fmt: skip
        with pytest.raises(SubmissionRejected):
            c.handle(refused)
        snap = c.snapshot()
        assert (snap.epoch, snap.gpu_bundle_id, snap.seq) == (0, GPU, 0)
        assert c._next_gpu_bundle is None and c._next_models is None and list(c._loras) == [WREN.id]  # noqa: SLF001
    step = c.handle(seed)
    assert [e.kind for e in step.events][:3] == ["gpu.bundle_requested", "gpu.bundle", "scene.epoch"]
    render = step.effects[0]
    assert render.job.gpu_bundle_id == CAST_BUNDLES[BASE2][(ANNA.id, WREN.id)]  # both are given to no actor
    assert c.snapshot().gpu_bundle_id == BASE2 and set(c._loras) == {WREN.id, ANNA.id}  # noqa: SLF001


def test_a_render_still_running_keeps_the_models_it_has_until_it_ends() -> None:
    """The new scene's models land between two transactions."""
    c = _coordinator()
    c.handle(SeedSubmitted("C:\\m\\upload.png", "cd" * 32, "he waves", 1.0, None, True))
    models = GpuBundleRequested(BASE2, "scene start", 2.0, (WREN, ANNA), CAST_BUNDLES)
    step = c.handle(SeedSubmitted("C:\\m\\other.png", "ef" * 32, "he sits", 2.0, None, True, (), None, models))
    assert c.snapshot().gpu_bundle_id == GPU and not any(isinstance(e, RenderAction) for e in step.effects)
    step = c.handle(JobFailed(c._active.effect_id, "render", "stopped", 3.0))  # noqa: SLF001 - its outcome
    render = next(e for e in step.effects if isinstance(e, RenderAction))
    assert c.snapshot().gpu_bundle_id == BASE2 and render.job.gpu_bundle_id in CAST_BUNDLES[BASE2].values()


# --- a preview of the next scene --------------------------------------------------------------------------------------


@pytest.mark.parametrize("why", ["no such picture", "a picture that cannot be used", "models that cannot serve it"])
def test_a_refused_preview_of_the_next_scene_keeps_the_picks_pending_too(models, tmp_path: Path, why) -> None:  # noqa: F811
    rig = StrengthRig(tmp_path / "rig", models)
    rt = rig.start()
    try:
        rt.set_model_pick(PLAIN, "off")
        ctx, real = rt.models_context, rt.models_context.reselect
        before, kw = _state(rt), {"image": rig.image}
        if why == "no such picture":
            kw = {"from_keyframe": "k_000000000000"}
        elif why == "a picture that cannot be used":
            kw = {}
        else:
            def incomplete():  # noqa: ANN202
                selection = real()
                return dataclasses.replace(selection, options=dataclasses.replace(selection.options, cast_bundles={
                    selection.bundle_id: {}}))  # fmt: skip

            ctx.reselect = incomplete
        with pytest.raises(SubmissionRejected):
            rt.start_keyframe_preview("she smiles", direct=True, opening=True, **kw)
        ctx.reselect = real
        assert _state(rt) == before and rt._gpu.claimed() is None and rt._live_previews == set()  # noqa: SLF001
        job = rt.start_keyframe_preview("she smiles", direct=True, opening=True, image=rig.image)  # the next one works
        assert rt.wait_keyframe_job(job["id"], TIMEOUT)["state"] == "done"
        planned = rig.selections[-1]
        assert rig.renderer.requests[-1].model_bundle_id == planned.options.cast_bundles[planned.bundle_id][("look",)]
        assert not ctx.dirty and rt.snapshot().gpu_bundle_id == planned.bundle_id == ctx.plain
    finally:
        rt.close()
    assert rt.faults == []


def test_a_scene_that_started_meanwhile_keeps_its_models_when_a_preview_is_accepted(models, tmp_path: Path,  # noqa: F811
                                                                                    monkeypatch) -> None:  # fmt: skip
    """The preview planned the picks with no scene; one started (and a pick was made) before it was accepted."""
    rig = StrengthRig(tmp_path / "rig", models)
    rt = rig.start()
    try:
        rt.set_model_pick(PLAIN, "off")
        ctx, real, states = rt.models_context, rt.models_context.reselect, []

        def reselect():  # noqa: ANN202 - the preview's own selection: a scene starts before it is accepted
            planned = real()
            ctx.reselect = real
            rig.published(rt.submit_seed(rig.image))
            rt.set_model_pick(PLAIN, None)
            states.append(_state(rt))
            return planned

        monkeypatch.setattr(ctx, "reselect", reselect)
        job = rt.start_keyframe_preview("she smiles", direct=True, opening=True, image=rig.image)
        assert rt.wait_keyframe_job(job["id"], TIMEOUT)["state"] == "done"
        assert len(states) == 1 and _state(rt) == states[0] and ctx.dirty
    finally:
        rt.close()
