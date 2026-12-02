"""W83 outcome 3: the runtime continues another scene (``SceneRuntime.continue_scene``, ADR 0032).

The rule the models decision leans on, stated before the operation was written: a restart continues the restored scene
on the launch's selection, with a pick made before it. A continue applies the pending picks as a scene start applies
them (adopted in its accepted step; refused for whatever reason, they stay pending), restores the scene exactly as a
restart restores it (``recovery.restored_scene``), checked against the disk (W85: the app never removes a scene's media
by itself, so a scene is continued whole), and runs the stops a new starting picture runs (ADR 0024). The runtime is the real
:class:`SceneRuntime` over the fake media, director and renderer of ``test_scene_runtime.py`` (and the real model
selections of ``test_lora_strength.py`` for the models).
"""

from __future__ import annotations

import dataclasses
import shutil
import threading
from pathlib import Path

import pytest

from i_am_the_director_now.application.runtime import ReferenceUpload, SceneRuntime, SubmissionRejected
from i_am_the_director_now.application.runtime_gpu import BUSY_SCENE, GpuWork
from i_am_the_director_now.application.runtime_keyframes import LEFT_WORDS
from i_am_the_director_now.application.runtime_seed import (
    CONTINUE_CLOSING,
    CONTINUE_CURRENT,
    CONTINUE_HEAD_GONE,
    CONTINUE_NEVER_OPENED,
)
from i_am_the_director_now.domain.coordinator import AppStopping
from i_am_the_director_now.domain.types import EpochStatus, NotFound, Phase
from i_am_the_director_now.models import picks as model_picks

from .test_keyframe_gpu_exclusion import _running
from .test_keyframes import SIZE, _scene
from .test_lora_strength import LTX, StrengthRig, models  # noqa: F401 - a fixture
from .test_scene_runtime import FakeDirector, Site, _published, _status, _stop_mid_job
from .test_scene_start_models import DISK, FAULT, _another_model, _state
from .test_start_again import _normalize_reference
from .test_supersede_stop import (
    PAUSE,
    _keyframe_rig,
    _preview_id,
    _published_bundles,
    _superseded_event,
    rig,  # noqa: F401 - a fixture
)

PLAIN = model_picks.lora_switch_key(LTX, "plain")
SEED = "he smiles and slowly turns his head toward the window"
TIMEOUT = 30.0
LEFT = "stopped: you went on with another scene"


def test_a_restart_continues_the_restored_scene_on_the_launchs_selection_with_a_pick_made_before_it(
        models, tmp_path: Path) -> None:  # noqa: F811
    rig = StrengthRig(tmp_path / "rig", models)
    rt = rig.start()
    try:
        opening = rig.published(rt.submit_seed(rig.image, SEED))
        first = rig.launch.bundle_id
        assert "plain" in [lora.id for lora in rt.identity_loras]
        rt.set_model_pick(PLAIN, "off")  # a pick made while the scene is live: pending until a scene start
        assert rt.models_context.dirty
    finally:
        rt.close()
    rt = rig.start()  # the launch selects with the stored picks
    try:
        launch = rig.launch
        assert rt.snapshot().epoch == opening.epoch and not rt.models_context.dirty
        assert [lora.id for lora in launch.identity_loras] == ["look"]
        record = rig.published(rt.submit_instruction("he waves", direct=True))
        assert record.epoch == opening.epoch
        assert rig.request(record.revision).model_bundle_id == launch.options.cast_bundles[launch.bundle_id][("look",)]
        assert rt.snapshot().gpu_bundle_id == launch.bundle_id
        # The scene's opening record names the models it opened on; it is never rewritten.
        assert rt.store.session(opening.epoch).model["bundle_id"] == first
        assert rig.request(opening.revision).model_bundle_id != rig.request(record.revision).model_bundle_id  # plain went
    finally:
        rt.close()
    assert rt.faults == []


# --- the models: as a scene start applies them (W66) ---------------------------------------------------------------


def _two_strength_scenes(rig: StrengthRig):  # noqa: ANN202
    rt = rig.start()
    one = rig.published(rt.submit_seed(rig.image, SEED))
    two = rig.published(rt.submit_seed(rig.image, SEED))
    return rt, one, two


def test_a_continue_applies_the_pending_picks_in_its_step_and_keeps_the_scenes_opening_record(models,  # noqa: F811
                                                                                              tmp_path: Path) -> None:  # fmt: skip
    rig = StrengthRig(tmp_path / "rig", models)
    rt, one, _ = _two_strength_scenes(rig)
    try:
        opened = rt.store.session(one.epoch).model
        _another_model(rig)
        rt.set_model_pick(PLAIN, "off")
        assert rt.models_context.dirty
        assert rt.continue_scene(one.epoch) == one.epoch
        planned = rig.selections[-1]
        state = _state(rt)
        assert state["epoch"] == one.epoch and state["bundle"] == state["plain"] == planned.bundle_id
        assert not state["pending"] and state["adopted"] == planned.picks
        record = rig.published(rt.submit_instruction("he waves", direct=True))
        assert record.epoch == one.epoch
        assert rig.request(record.revision).model_bundle_id == planned.options.cast_bundles[planned.bundle_id][("look",)]
        assert rt.store.session(one.epoch).model == opened  # the opening's record is never rewritten
        assert state["scene's model"].bundle_id == opened["bundle_id"]  # the scene's record, as a restart restores it
    finally:
        rt.close()
    assert rt.faults == []


@pytest.mark.parametrize("why", ["a storage fault", "a save that fails meanwhile", "a scene that never opened",
                                 "the current scene", "models that cannot serve it"])  # fmt: skip
def test_a_refused_continue_changes_nothing_and_keeps_the_picks_pending(models, tmp_path: Path, why) -> None:  # noqa: F811
    rig = StrengthRig(tmp_path / "rig", models)
    rt, one, two = _two_strength_scenes(rig)
    try:
        _another_model(rig)
        rt.set_model_pick(PLAIN, "off")
        target, words = one.epoch, None
        ctx, real = rt.models_context, rt.models_context.reselect
        if why == "a storage fault":
            rt._storage_failed(DISK)  # noqa: SLF001
            words = FAULT
        elif why == "a save that fails meanwhile":
            def faulty():  # noqa: ANN202 - another step's write fails while the continue selects its models
                rt._storage_failed(DISK)  # noqa: SLF001
                return real()

            ctx.reselect = faulty
            words = FAULT
        elif why == "a scene that never opened":
            rig.renderer.fail_prompts = {"never"}  # noqa: B010
            failed = rt.wait_for_revision(rt.submit_seed(rig.image, "never opens", direct=True), TIMEOUT)
            assert failed.status is Phase.FAILED
            rig.published(rt.submit_seed(rig.image, SEED))
            target, words = failed.epoch, CONTINUE_NEVER_OPENED
        elif why == "the current scene":
            target, words = two.epoch, CONTINUE_CURRENT
        else:
            def incomplete():  # noqa: ANN202
                selection = real()
                return dataclasses.replace(selection, options=dataclasses.replace(selection.options, cast_bundles={}))

            ctx.reselect = incomplete
            words = "no GPU bundle is known"
        before, seq = _state(rt), rt.snapshot().seq
        stored = rt.store.load_preferences().get("edited_scene")
        with pytest.raises(SubmissionRejected) as refused:
            rt.continue_scene(target)
        assert words in str(refused.value)
        ctx.reselect = real
        assert _state(rt) == before and rt.snapshot().seq == seq  # not even an event
        assert rt.store.load_preferences().get("edited_scene") == stored
        assert rt._gpu.claimed() is None  # noqa: SLF001 - the scene start's place on the GPU was let go
    finally:
        rt.close()


# --- a continue against the work in progress (the supersede rig of W47) ----------------------------------------------


def _two(runtime: SceneRuntime, images: Path) -> tuple:
    """Scene 1 (an image-only opening and one segment), then scene 2 (image only, current)."""
    runtime.wait_for_revision(runtime.submit_seed(images / "table.png"), TIMEOUT)
    first = runtime.wait_for_revision(runtime.submit_instruction("set the table"), TIMEOUT)
    one = runtime.snapshot()
    runtime.wait_for_revision(runtime.submit_seed(images / "kitchen.png"), TIMEOUT)
    return one, first


def test_an_idle_continue_then_a_direction_continues_the_entered_scenes_timeline(rig) -> None:  # noqa: F811
    runtime, renderer, media, images = rig
    one, first = _two(runtime, images)
    two = runtime.snapshot()
    assert runtime.continue_scene(1) == 1
    snap = runtime.snapshot()
    assert (snap.epoch, snap.head_bundle_id, snap.context) == (1, one.head_bundle_id, one.context)
    assert {r.epoch for r in snap.records} == {1} and snap.seq > two.seq
    events = [e for e in runtime.events_after(two.seq) if e.kind == "scene.resumed"]
    assert len(events) == 1 and events[0].data["left"] == 2
    record = runtime.wait_for_revision(runtime.submit_instruction("pour the wine"), TIMEOUT)
    assert record.status is Phase.PUBLISHED and record.epoch == 1
    assert record.revision > max(r.revision for r in two.records)  # ids go on after the newest
    assert record.boundary_anchor_sha256 == one.head_anchor.sha256
    assert renderer.requests[-1].conditioning[0].path.endswith("anchor.png")
    assert runtime.scene_bundle_ids() == [*runtime.store.epoch_bundles(1)][:3]
    assert runtime.scene_bundle_ids()[-1] == record.result.bundle_id  # the segment joins scene 1's timeline
    assert runtime.store.epoch_bundles(2) == [two.head_bundle_id]  # scene 2 as it was
    assert runtime.store.session(1).head_bundle_id == record.result.bundle_id
    assert runtime.store.load_preferences()["edited_scene"] == 1


def test_a_continue_during_a_render_stops_it_once_and_clears_the_left_scenes_queue(rig) -> None:  # noqa: F811
    runtime, renderer, media, images = rig
    one, _ = _two(runtime, images)
    renderer.hold("continuation")
    ra = runtime.submit_instruction("he sits down")
    job = renderer.wait_entered("continuation")
    rb = runtime.submit_instruction("he waves")
    rc = runtime.submit_instruction("he nods", direct=True)
    bundles = _published_bundles(runtime)
    assert runtime.continue_scene(1) == 1
    assert renderer.cancels == [(job, True)]  # in the continue's own step
    renderer.open("continuation")  # the next render of scene 1 is not held
    assert _superseded_event(runtime, ra) == {"phase": "superseded", "kind": "continuation", "reason": LEFT,
                                              "stopped": "render"}  # fmt: skip
    for revision in (rb, rc):
        assert runtime.store.load_record(revision).queue == {"cleared": "other_scene"}
    assert runtime.store.live_queue(2).waiting == ()  # emptied in the same step
    record = runtime.wait_for_revision(runtime.submit_instruction("pour the wine"), TIMEOUT)
    assert record.status is Phase.PUBLISHED and record.boundary_anchor_sha256 == one.head_anchor.sha256
    assert renderer.stopped == [job] and job not in [r.job_id for r in renderer.requests]
    assert _published_bundles(runtime) == [*bundles, record.result.bundle_id]  # nothing of the stopped render
    assert runtime.store.session(2).head_bundle_id == bundles[-1]
    assert runtime.store.load_record(ra).status is Phase.SUPERSEDED


def test_a_continue_during_packaging_lets_it_end_and_publishes_nothing_of_it(rig) -> None:  # noqa: F811
    runtime, renderer, media, images = rig
    _two(runtime, images)
    bundles = _published_bundles(runtime)
    media.hold_package = threading.Event()
    ra = runtime.submit_instruction("he sits down")
    assert media.package_entered.wait(TIMEOUT)
    job = runtime.snapshot().active.job_id
    runtime.continue_scene(1)
    assert renderer.cancels == [] and "stopped" not in _superseded_event(runtime, ra)
    media.hold_package.set()
    record = runtime.wait_for_revision(runtime.submit_instruction("pour the wine"), TIMEOUT)
    assert record.status is Phase.PUBLISHED and record.epoch == 1
    assert _published_bundles(runtime) == [*bundles, record.result.bundle_id]
    assert not (media.staging_root / job).exists()


def test_a_continue_during_the_publish_waits_and_the_publish_wins_in_its_own_scene(rig) -> None:  # noqa: F811
    runtime, renderer, media, images = rig
    _two(runtime, images)
    moved: list = []
    mover = threading.Thread(target=lambda: moved.append(runtime.continue_scene(1)))

    def publishing(bundle_id: str) -> None:
        assert runtime._lock._is_owned()  # noqa: SLF001
        mover.start()  # the continue asks now: it waits for the lock

    media.on_publish = publishing
    ra = runtime.submit_instruction("he sits down")
    published = runtime.wait_for_revision(ra, TIMEOUT)
    mover.join(TIMEOUT)
    assert not mover.is_alive() and moved == [1]
    assert published.status is Phase.PUBLISHED and published.epoch == 2
    assert runtime.store.session(2).head_bundle_id == published.result.bundle_id  # committed whole in scene 2
    events = runtime.events_after(0)
    assert next(e.seq for e in events if e.kind == "bundle.published" and e.revision == ra) < \
        next(e.seq for e in events if e.kind == "scene.resumed")  # fmt: skip
    assert renderer.cancels == [] and runtime.snapshot().epoch == 1


def test_no_exclusive_job_takes_the_gpu_between_the_check_and_the_step(rig) -> None:  # noqa: F811
    """A continue holds a scene start's place on the GPU from its first check to its step (``starts_scene``)."""
    runtime, renderer, media, images = rig
    _two(runtime, images)
    hold = runtime.pause_renders(PAUSE)
    with pytest.raises(SubmissionRejected) as refused:
        runtime.continue_scene(1)
    assert str(refused.value) == PAUSE and runtime.snapshot().epoch == 2
    runtime.resume_renders(hold)
    inside, go, seen = threading.Event(), threading.Event(), []
    real = runtime._plan_model_picks  # noqa: SLF001 - the continue's first step, before its check

    def planned():  # noqa: ANN202 - an exclusive job asks the GPU owner meanwhile (from another thread)
        asked = threading.Thread(target=lambda: seen.append(runtime._gpu.refusal(GpuWork.TRAINING)))  # noqa: SLF001
        asked.start()
        asked.join(TIMEOUT)
        inside.set()
        assert go.wait(TIMEOUT)
        return real()

    runtime._plan_model_picks = planned  # noqa: SLF001
    mover = threading.Thread(target=runtime.continue_scene, args=(1,))
    mover.start()
    assert inside.wait(TIMEOUT)
    assert seen == [BUSY_SCENE] and runtime._gpu.claimed() == BUSY_SCENE  # noqa: SLF001 - its place is held
    go.set()
    mover.join(TIMEOUT)
    assert not mover.is_alive() and runtime.snapshot().epoch == 1
    assert runtime._gpu.claimed() is None  # noqa: SLF001 - let go once the step was delivered


def test_closing_refuses_a_continue_with_words(rig) -> None:  # noqa: F811
    runtime, renderer, media, images = rig
    _two(runtime, images)
    real = runtime._plan_model_picks  # noqa: SLF001

    def closing():  # noqa: ANN202 - the app closes while the continue plans its models
        runtime._closed = True  # noqa: SLF001
        return real()

    runtime._plan_model_picks = closing  # noqa: SLF001
    try:
        with pytest.raises(AppStopping) as refused:
            runtime.continue_scene(1)
        assert str(refused.value) == CONTINUE_CLOSING and runtime.snapshot().epoch == 2
    finally:
        runtime._closed = False  # noqa: SLF001
        runtime._plan_model_picks = real  # noqa: SLF001
    with pytest.raises(NotFound):
        runtime.continue_scene(9)


# --- the left scene's end pictures and previews (W47s) ---------------------------------------------------------------


def test_the_left_scenes_previews_and_end_pictures_stop_and_the_next_new_scenes_go_on(tmp_path) -> None:
    rig, renderer, stills = _keyframe_rig(tmp_path)
    rt = rig.runtime
    try:
        _scene(rig)
        _scene(rig)  # scene 2 is current
        renderer.hold("continuation")
        ra = rt.submit_instruction("she stands up")
        job = renderer.wait_entered("continuation")
        edit = rt.start_keyframe_edit("last", "she stands by the window")
        old_preview = rt.start_keyframe_preview("she sits down", direct=True)
        next_preview = rt.start_keyframe_preview("he waves", opening=True, image=rig.image)
        for waiting in (edit["id"], old_preview["id"], next_preview["id"]):
            _running(rt, waiting, "waiting")
        old_pid = _preview_id(rt, old_preview["id"])
        edits_before = len(stills.jobs)
        rt.continue_scene(1)
        assert renderer.cancels[0] == (job, True) and (f"preview-{old_pid}", False) in renderer.cancels
        for left in (edit["id"], old_preview["id"]):
            done = rt.wait_keyframe_job(left, TIMEOUT)
            assert done["state"] == "failed" and done["error"] == LEFT_WORDS and done["result"] is None, done
        assert rt.wait_keyframe_job(next_preview["id"], TIMEOUT)["state"] == "done"  # the next new scene's: whole
        assert f"preview-{old_pid}" not in renderer.called and len(stills.jobs) == edits_before
        assert rt.store.load_record(ra).status is Phase.SUPERSEDED and rt.snapshot().epoch == 1
        with pytest.raises(SubmissionRejected) as refused:  # asked for the left scene afterwards: refused, same words
            rt.start_keyframe_edit("last", "she waves", scene_epoch=2)
        assert str(refused.value) == LEFT_WORDS
        assert rt.training_busy_reason() is None
    finally:
        renderer.open("continuation")
        rt.close()
    assert rt.faults == [] and renderer.overlaps == 0


def test_a_continue_keeps_the_next_new_scenes_drafts_and_previews_and_lets_the_left_scenes_go(tmp_path) -> None:
    """Q50 (W83b): the starting-image panel's end picture and preview are for the next NEW scene: a switch leaves them
    alone. Only the left scene's preview goes (at the collector's next run). W86 (ADR 0033) changed this test on
    purpose: the left scene's end picture made and not sent stays in its place too, and is there when the user comes
    back; the confirmation no longer says it is let go."""
    rig, renderer, stills = _keyframe_rig(tmp_path)
    rt = rig.runtime
    try:
        first = _scene(rig)
        second = _scene(rig)  # scene 2 is current
        new_draft = rt.keyframe_from_upload(rig.real, opening=True, size=SIZE)["id"]
        new_job = rt.start_keyframe_preview("he waves", direct=True, opening=True, image=rig.image)
        assert rt.wait_keyframe_job(new_job["id"], TIMEOUT)["state"] == "done"
        new_preview = _preview_id(rt, new_job["id"])
        # Only the next new scene's work exists: continuing lets nothing of it go, so the confirmation says nothing.
        assert not any("end picture" in note for note in rt.continue_view(first.epoch)["notes"])
        left_draft = rt.keyframe_from_upload(rig.real)["id"]
        left_job = rt.start_keyframe_preview("she sits down", direct=True)
        assert rt.wait_keyframe_job(left_job["id"], TIMEOUT)["state"] == "done"
        left_preview = _preview_id(rt, left_job["id"])
        assert not any("end picture" in note for note in rt.continue_view(first.epoch)["notes"])  # nothing goes
        rt.continue_scene(first.epoch)
        rt.collect_media("test")  # the collector's run: what nothing holds goes now
        assert rt.keyframe(new_draft)["id"] == new_draft  # the next new scene's: kept
        assert rt.preview_file(new_preview) is not None
        assert rt.keyframe(left_draft)["id"] == left_draft  # the left scene's end picture: kept in its place
        assert rt.end_picture_view("scene")["keyframe"] is None  # scene 1's place is its own (empty)
        assert rt.preview_file(left_preview) is None  # its preview goes, as before
        rt.continue_scene(second.epoch)  # back: the end picture is there, as it was
        rt.collect_media("test")
        assert rt.end_picture_view("scene")["keyframe"]["id"] == left_draft
        assert rt.end_picture_view("new", size=SIZE)["keyframe"]["id"] == new_draft
    finally:
        rt.close()
    assert rt.faults == []


# --- the media of a continued scene (W85: kept until the user deletes it) ------------------------------------------


def _site_runtime(site: Site, **kw) -> SceneRuntime:  # noqa: ANN003
    from i_am_the_director_now.persistence.store import MediaRoots, SqliteSceneStore

    from .test_scene_runtime import GPU, LEGACY

    site.director = FakeDirector()
    store = SqliteSceneStore.open(site.db, MediaRoots.of(site.media))
    return SceneRuntime(director=site.director, renderer=site.renderer, media=site.media, gpu_bundle_id=GPU,
                        store=store, fixed_length=LEGACY, **kw)  # fmt: skip


def _site(tmp_path: Path) -> Site:
    site = Site(tmp_path)
    site.media.normalize_reference = _normalize_reference
    return site


def _scenes(site: Site, rt: SceneRuntime) -> tuple:
    """Scene 1: a seeded opening (segment 1, from its starting picture), a reference picture, segment 2 (its head);
    then scene 2 (current)."""
    rt._check_start_size = lambda *args: None  # noqa: SLF001 - the fake media's images are no pictures
    opening = _published(rt, rt.submit_seed(site.image, SEED, direct=True,
                                            references=[ReferenceUpload(site.portrait, "Anna", "subject")]))  # fmt: skip
    head = _published(rt, rt.submit_instruction("she pours the wine", direct=True))
    one = rt.snapshot()
    _published(rt, rt.submit_seed(site.portrait))
    return opening, head, one


def test_a_scene_continued_after_any_collection_is_whole_and_its_confirmation_names_nothing_gone(tmp_path,
                                                                                                  monkeypatch) -> None:
    """W85 (the Owner, 2026-12-02: "do not remove the beginning of the movie"): however much the media weighs, a
    collection keeps every segment, starting picture and reference picture of a scene that is not the current one; it is
    continued whole, its first segment can be made again, and the confirmation says nothing is gone."""
    import i_am_the_director_now.media.gc as gc_module

    monkeypatch.setattr(gc_module, "tree_bytes", lambda path: 64 << 30)  # every entry weighs 64 GiB
    site = _site(tmp_path)
    rt = _site_runtime(site)
    try:
        opening, head, one = _scenes(site, rt)
        rt.collect_media("test")
        assert rt.continue_view(1) == {"epoch": 1, "can": True, "why": None, "notes": []}
        rt.continue_scene(1)
        rt.collect_media("test")
        snap = rt.snapshot()
        assert snap.epoch == 1 and snap.head_bundle_id == head.result.bundle_id
        assert snap.reference_anchor == one.reference_anchor and [r.status for r in snap.references] == ["ok"]
        assert all((site.media.published_root / b).is_dir() for b in rt.store.epoch_take_bundles(2))  # the left one
        # Its first segment can be made again from its starting picture (the fake media cannot splice the new take).
        redo = rt.wait_for_revision(rt.submit_redo(opening.revision, "she waves", direct=True), TIMEOUT)
        request = site.renderer.requests[-1]
        assert request.revision == redo.revision and request.mode == "seeded_opening"
        assert Path(request.conditioning[0].path).samefile(snap.preview.path)
    finally:
        rt.close()
    assert rt.faults == []


def test_a_scene_whose_last_segment_is_missing_on_disk_cannot_be_continued(tmp_path) -> None:
    """The app never removes it; something outside the app did (or the file changed): the continue is refused in
    plain words, and the scene list says so."""
    site = _site(tmp_path)
    rt = _site_runtime(site)
    try:
        _, head, _ = _scenes(site, rt)
        shutil.rmtree(site.media.published_root / head.result.bundle_id)
        assert rt.continue_view(1) == {"epoch": 1, "can": False, "why": CONTINUE_HEAD_GONE, "notes": []}
        assert rt.continue_refusal(rt.store.session(1)) == CONTINUE_HEAD_GONE
        with pytest.raises(SubmissionRejected) as refused:
            rt.continue_scene(1)
        assert str(refused.value) == CONTINUE_HEAD_GONE and rt.snapshot().epoch == 2
        assert "missing" in CONTINUE_HEAD_GONE and "space" not in CONTINUE_HEAD_GONE
    finally:
        rt.close()


def test_a_storyboard_beat_cleared_by_leaving_its_scene_reads_planned_with_its_reason() -> None:
    """T6: the beat's note names the switch, not a new starting picture."""
    import i_am_the_director_now.domain.storyboard as sb
    from types import SimpleNamespace

    record = SimpleNamespace(status=Phase.SUPERSEDED, queue={"cleared": "other_scene"})
    assert sb.state_of(record) == (sb.DRAFT, "Stopped when you went on with another scene, before its video was made.")


def test_the_confirmation_says_that_a_scene_that_never_opened_is_stranded_once_left(tmp_path) -> None:
    """Finding 5 (W83b): Start again is offered for the current scene only, so leaving a scene whose opening failed (or
    is still being made) strands it; the confirmation says so, in one sentence, before the switch."""
    site = _site(tmp_path)
    rt = _site_runtime(site)
    stranded = ("Scene 2 never opened: once you leave it, it can no longer be continued or started again.")
    try:
        _published(rt, rt.submit_seed(site.image))  # scene 1
        site.renderer.fail_prompts.add("never")
        failed = rt.wait_for_revision(rt.submit_seed(site.portrait, "it never opens", direct=True), TIMEOUT)
        assert failed.status is Phase.FAILED and rt.snapshot().epoch_status is EpochStatus.FAILED
        assert rt.continue_view(1) == {"epoch": 1, "can": True, "why": None, "notes": [stranded]}
        site.renderer.fail_prompts.clear()
        site.renderer.gates["seeded_opening"] = gate = threading.Event()
        try:
            opening = rt.submit_seed(site.portrait, "it opens slowly", direct=True)  # scene 3, its opening rendering
            rt.wait_until(_status(opening, Phase.RENDERING), TIMEOUT)
            notes = rt.continue_view(1)["notes"]
            assert notes == ["Scene 3 never opened: once you leave it, it can no longer be continued or started again."]
        finally:
            gate.set()
        rt.wait_for_revision(opening, TIMEOUT)
        assert rt.continue_view(1)["notes"] == []  # it opened: nothing is stranded, no confirmation
    finally:
        rt.close()
    assert rt.faults == []


# --- a restart after a continue ----------------------------------------------------------------------------------


def test_a_restart_after_a_continue_resumes_that_scene_with_its_queue_and_its_cut_off_render(tmp_path) -> None:
    site = _site(tmp_path)
    rt = _site_runtime(site)
    gate = threading.Event()
    try:
        _, head, _ = _scenes(site, rt)
        site.renderer.gates["continuation"] = gate
        rt.continue_scene(1)
        cut = rt.submit_instruction("she lights a candle", direct=True)
        rt.wait_until(_status(cut, Phase.RENDERING), TIMEOUT)
        waiting = rt.submit_instruction("she sits down", direct=True)
    finally:
        _stop_mid_job(rt, gate)
    site.renderer.gates.clear()
    rt = _site_runtime(site)
    try:
        snap = rt.snapshot()
        assert (snap.epoch, snap.epoch_status, snap.head_bundle_id) == (1, EpochStatus.READY, head.result.bundle_id)
        assert rt.recovery.waiting == (waiting,) and rt.recovery.reruns == (cut,)
        rt.resume_queue()
        rerun = _published(rt, waiting + 1)
        assert rerun.instruction == "she lights a candle" and rerun.epoch == 1
        assert _published(rt, waiting).boundary_anchor_sha256 == rerun.result.next_anchor_sha256
    finally:
        rt.close()
    assert rt.faults == []


# --- the length model's "No" for the next scene (T3) ------------------------------------------------------------------


def test_a_no_for_the_next_scene_binds_to_the_next_new_scene_never_to_a_continued_one(tmp_path) -> None:
    site = _site(tmp_path)
    rt = _site_runtime(site)
    try:
        _scenes(site, rt)  # scenes 1 and 2
        rt.continue_scene(1)  # scene 1 is edited: "the next scene" is not scene 2, which exists
        rt.decline_length(None)  # "No" for the next scene
        rt.continue_scene(2)
        assert not rt.length_declined(2) and not rt.length_declined(1)
        new = _published(rt, rt.submit_seed(site.image))
        assert rt.length_declined(new.epoch) and new.epoch == 3
    finally:
        rt.close()
