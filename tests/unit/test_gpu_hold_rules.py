"""The rules around an exclusive GPU job's hold of the lane (ADR 0023): the grant and its timeout, whose hold it is, a
scene start's place, what is asked again in the step that accepts work, a restored queue, and the app's close. The order
of every race is set with events; everything that loads a model is a fake."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest

from i_am_the_director_now.application import runtime_keyframes, runtime_storyboard
from i_am_the_director_now.application.runtime_downloads import Gate
from i_am_the_director_now.application.runtime_gpu import (
    BUSY_PICTURE,
    BUSY_PREVIEW,
    BUSY_SCENE,
    BUSY_SEGMENT,
    NOT_GRANTED,
    GpuWork,
)
from i_am_the_director_now.application.runtime_support import _PrepareGpu, _RestartGpu
from i_am_the_director_now.domain.coordinator import SubmissionRejected
from i_am_the_director_now.domain.types import InstructionSubmitted, Phase, RenderAction
from i_am_the_director_now.imagegen import start_jobs
from i_am_the_director_now.media.anchors import AnchorError
from i_am_the_director_now.models.downloads import LENGTH
from i_am_the_director_now.training import jobs as training_jobs

from .gpu_hold_site import (  # noqa: F401 - a fixture
    FIT,
    GENERATE,
    KINDS,
    TIMEOUT,
    TRAINING,
    KeyframeRig,
    Site,
    make_site,
    until,
)

HELD_BY = "Rendering is paused while Wren's LoRA trains (about 20 min); new segments start after it."
REFUSED = "Rendering is paused while Wren's LoRA trains"


def _raises(exc: BaseException):  # noqa: ANN202
    def call(*args, **kw):  # noqa: ANN002, ANN003, ANN202
        raise exc

    return call


def _idle(rt) -> None:  # noqa: ANN001
    rt.wait_until(lambda _: rt.training_busy_reason() is None, TIMEOUT)


def _scene(site: Site) -> int:
    """An image-only scene (nothing loads for it); its epoch."""
    record = site.rt.wait_for_revision(site.rt.submit_seed(site.scene.image), TIMEOUT)
    assert record.status is Phase.PUBLISHED
    _idle(site.rt)
    return record.epoch


def _render_waits(rt) -> bool:  # noqa: ANN001
    return any(isinstance(item, RenderAction) for item in rt._gpu_lane.items())  # noqa: SLF001


def _behind(rt) -> int:  # noqa: ANN001
    """A direction delivered past its checks, as a late one would be: its render waits behind the hold on the lane."""
    step = rt._deliver(InstructionSubmitted("she waves", rt._clock(), True))  # noqa: SLF001
    until(lambda: _render_waits(rt), "its render is not on the lane")
    return step.revision


def _preloading(site: Site) -> None:
    """The lane loads klein ahead of an edit, until ``site.klein.load_gate``."""
    site.worker.bundle = "a ready worker"
    site.klein.load_gate = threading.Event()
    site.rt.prepare_keyframe_edit((768, 448))
    assert site.klein.loading.wait(TIMEOUT)


# --- the hold --------------------------------------------------------------------------------------------------------


def test_work_that_reaches_the_lane_behind_a_held_job_waits_its_turn_and_is_not_failed(make_site) -> None:  # noqa: F811
    """The hold promises the lane's order (here with the same bundle before and after it)."""
    site: Site = make_site()
    _scene(site)
    hold = site.rt.pause_renders(HELD_BY)
    site.rt.stop_renderer(hold)
    revision = _behind(site.rt)
    assert site.rt._gpu_lane.running is hold and site.worker.requests == []  # noqa: SLF001
    assert site.rt.snapshot().record(revision).status is Phase.RENDERING
    site.rt.resume_renders(hold)
    assert site.rt.wait_for_revision(revision, TIMEOUT).status is Phase.PUBLISHED


def test_the_page_reads_the_state_again_when_a_hold_starts_and_when_it_ends(make_site) -> None:  # noqa: F811
    """So it names a paused render's steps only while they are there: the event comes after the change it tells of."""
    site: Site = make_site()
    _scene(site)
    rt, told = site.rt, []
    tell = rt._gpu._tell_indicator  # noqa: SLF001
    rt._gpu._tell_indicator = lambda indicator: (told.append(rt.renders_paused), tell(indicator))  # noqa: SLF001

    def events() -> int:
        return sum(e.kind == "gpu.worker" for e in rt.events_after(0))

    before = events()
    hold = rt.pause_renders(HELD_BY)
    assert (told, events()) == ([HELD_BY], before + 1)
    with pytest.raises(SubmissionRejected):
        rt.pause_renders("another job")  # refused: nothing changed
    assert (told, events()) == ([HELD_BY], before + 1)
    rt.resume_renders(hold)
    assert (told, events()) == ([HELD_BY, None], before + 2)


def test_a_hold_that_ends_at_the_close_tells_the_page_nothing(make_site) -> None:  # noqa: F811
    site: Site = make_site()
    _scene(site)
    rt, told = site.rt, []
    hold = rt.pause_renders(HELD_BY)
    rt._gpu._tell_indicator = told.append  # noqa: SLF001
    rt._gpu.begin_close()  # noqa: SLF001
    rt.resume_renders(hold)
    assert told == [] and rt.renders_paused is None


@KINDS
def test_a_preload_that_is_loading_ends_first_and_klein_is_then_released(make_site, kind) -> None:  # noqa: F811
    site: Site = make_site()
    _preloading(site)
    site.begin(kind)
    assert site.blocked.wait(TIMEOUT)
    assert site.children == [] and site.klein.releases == 0 and site.worker.stops == 0
    site.klein.load_gate.set()
    assert site.spawned.wait(TIMEOUT)
    assert site.noted == ["klein"] and site.klein.releases >= 1 and site.unsafe == []
    site.runner(kind).cancel()
    assert site.ended(kind)["state"] == "cancelled"


@KINDS
def test_a_job_the_lane_does_not_reach_in_time_is_refused_and_its_hold_is_passed(make_site, kind,  # noqa: F811
                                                                                 monkeypatch) -> None:  # fmt: skip
    site: Site = make_site()
    rt, real = site.rt, site.rt.stop_renderer
    _preloading(site)
    with monkeypatch.context() as patch:
        patch.setattr(rt, "stop_renderer", lambda hold: real(hold, 0.0))
        site.begin(kind)
        last = site.ended(kind)
    assert last["state"] == "failed" and last["message"].endswith(f"while pausing rendering: {NOT_GRANTED}")
    assert site.children == [] and site.worker.stops == 0 and site.klein.releases == 0  # no model was touched
    assert rt.renders_paused is None and rt.training_busy_reason() is None  # its passed item is nobody's work
    site.klein.load_gate.set()
    site.begin(kind)  # the lane passed the abandoned hold: the next one is granted
    assert site.spawned.wait(TIMEOUT)
    site.runner(kind).cancel()
    assert site.ended(kind)["state"] == "cancelled" and site.unsafe == []
    assert _scene(site)


def test_a_hold_that_was_not_granted_in_time_is_passed_before_it_is_given_back(make_site) -> None:  # noqa: F811
    """The job that was refused has not ended yet: the lane never stops for it."""
    site: Site = make_site()
    rt = site.rt
    _scene(site)
    _preloading(site)
    hold = rt.pause_renders(HELD_BY)
    with pytest.raises(SubmissionRejected, match=f"^{NOT_GRANTED}$"):
        rt.stop_renderer(hold, 0.0)
    revision = _behind(rt)
    site.klein.load_gate.set()
    assert rt.wait_for_revision(revision, TIMEOUT).status is Phase.PUBLISHED
    assert not hold.granted and rt.renders_paused == HELD_BY  # its reason stays until it is given back
    rt.resume_renders(hold)
    assert rt.renders_paused is None


@KINDS
@pytest.mark.parametrize("waiting", [True, False])
def test_a_cancelled_job_gives_the_gpu_back(make_site, kind, waiting) -> None:  # noqa: F811
    """While it waits for the GPU, and while it holds it."""
    site: Site = make_site()
    if waiting:
        _preloading(site)
    site.begin(kind)
    assert (site.blocked if waiting else site.spawned).wait(TIMEOUT)
    site.runner(kind).cancel()
    if waiting:
        site.klein.load_gate.set()
    assert site.ended(kind)["state"] == "cancelled"
    assert bool(site.children) is not waiting
    assert site.rt.renders_paused is None and site.rt.training_busy_reason() is None
    assert _scene(site) and site.unsafe == []


def test_each_hold_is_its_own_and_an_ended_one_is_never_taken_for_work(make_site) -> None:  # noqa: F811
    rt = make_site().rt
    for _ in range(20):  # one after the other, asked at once: the lane may not have left the ended one yet
        old = rt.pause_renders("the first job")
        rt.stop_renderer(old)
        rt.resume_renders(old)
        assert rt.training_busy_reason() is None and rt.renders_paused is None
        new = rt.pause_renders("the second job")
        rt.resume_renders(old)  # late
        rt.resume_renders(old)
        assert rt.renders_paused == "the second job"
        with pytest.raises(SubmissionRejected, match=f"^{NOT_GRANTED}$"):
            rt.stop_renderer(old)  # nor is the GPU handed over to it again
        with pytest.raises(SubmissionRejected, match="another GPU job holds the GPU: the second job"):
            rt.pause_renders("a third job")  # no hold, and nothing on the lane for it
        rt.stop_renderer(new)
        assert rt.renders_paused == "the second job"
        assert rt._gpu_lane.running is new and rt._gpu_lane.items() == []  # noqa: SLF001
        rt.resume_renders(new)
        rt.resume_renders(new)
        assert rt.training_busy_reason() is None and rt.renders_paused is None


def test_a_take_that_cannot_put_its_hold_on_the_lane_leaves_none(make_site, monkeypatch) -> None:  # noqa: F811
    rt = make_site().rt
    monkeypatch.setattr(rt._gpu, "put", _raises(RuntimeError("no lane")))  # noqa: SLF001
    with pytest.raises(RuntimeError, match="no lane"):
        rt.pause_renders(HELD_BY)
    assert rt.renders_paused is None


@KINDS
def test_a_normal_job_goes_through_the_same_states(make_site, kind, monkeypatch) -> None:  # noqa: F811
    site: Site = make_site()
    runner, states = site.runner(kind), []
    real = runner._set  # noqa: SLF001
    monkeypatch.setattr(runner, "_set", lambda live, state, **kw: (states.append(state), real(live, state, **kw)))
    runner._spawn = site.real_spawn[kind]  # noqa: SLF001
    site.worker.bundle = "a ready worker"
    site.begin(kind)
    last = site.ended(kind)
    assert last["state"] == "done", last
    assert states == {TRAINING: ["preparing", "pausing", "preprocessing", "loading", "training", "exporting",
                                 "restarting", "done"],
                      GENERATE: ["preparing", "pausing", "loading", "rendering", "composing", "done"],
                      FIT: ["preparing", "pausing", "loading", "rendering", "composing", "done"]}[kind]  # fmt: skip
    assert site.worker.stops == 1 and site.rt.renders_paused is None and site.rt.training_busy_reason() is None


# --- a scene start holds its place -----------------------------------------------------------------------------------


def _preparing_scene(site: Site):  # noqa: ANN202
    """A scene start whose picture is being prepared: ``(its thread, its outcome, go)``."""
    media, real = site.scene.media, site.scene.media.normalize_upload
    preparing, go, out = threading.Event(), threading.Event(), []

    def normalize(*args, **kw):  # noqa: ANN002, ANN003, ANN202
        preparing.set()
        assert go.wait(TIMEOUT)
        return real(*args, **kw)

    media.normalize_upload = normalize

    def start() -> None:
        try:
            out.append(site.rt.submit_seed(site.scene.image))
        except Exception as exc:  # noqa: BLE001 - the test reads it
            out.append(exc)

    thread = threading.Thread(target=start, daemon=True)
    thread.start()
    assert preparing.wait(TIMEOUT)
    return thread, out, go


@KINDS
def test_a_job_is_refused_plainly_while_a_scene_is_being_started(make_site, kind) -> None:  # noqa: F811
    site: Site = make_site()
    thread, out, go = _preparing_scene(site)
    with pytest.raises(ValueError, match=f"^{BUSY_SCENE}$"):
        site.begin(kind)
    go.set()
    thread.join(TIMEOUT)
    assert site.rt.wait_for_revision(out[0], TIMEOUT).status is Phase.PUBLISHED
    _idle(site.rt)


def test_delete_history_waits_for_a_scene_start_and_says_so(make_site) -> None:  # noqa: F811
    site: Site = make_site()
    thread, out, go = _preparing_scene(site)
    busy = "Wait until the new scene is ready: it is being started. Nothing was removed."
    assert site.rt.history_busy() == busy
    with pytest.raises(SubmissionRejected, match=f"^{busy}$"):
        site.rt.delete_history()
    go.set()
    thread.join(TIMEOUT)
    assert site.rt.wait_for_revision(out[0], TIMEOUT).status is Phase.PUBLISHED
    site.rt.wait_until(lambda _: site.rt.history_busy() is None, TIMEOUT)


@KINDS
def test_a_job_that_was_preparing_is_refused_plainly_when_it_reaches_for_the_gpu(make_site, kind,  # noqa: F811
                                                                                 monkeypatch) -> None:  # fmt: skip
    """The job's own preparation runs before it takes the GPU; meanwhile a scene start began."""
    site: Site = make_site()
    here, go_on = threading.Event(), threading.Event()
    name = "_assets" if kind == TRAINING else "_prepare"
    real = getattr(site.runner(kind), name)

    def slow(*args):  # noqa: ANN002, ANN202
        here.set()
        assert go_on.wait(TIMEOUT)
        return real(*args)

    monkeypatch.setattr(site.runner(kind), name, slow)
    site.begin(kind)
    assert here.wait(TIMEOUT)
    thread, out, go = _preparing_scene(site)
    go_on.set()
    last = site.ended(kind)
    assert last["state"] == "failed" and last["message"].endswith(f"while pausing rendering: {BUSY_SCENE}")
    assert "Rejected" not in last["message"] and site.children == []
    go.set()
    thread.join(TIMEOUT)
    assert site.rt.wait_for_revision(out[0], TIMEOUT).status is Phase.PUBLISHED and site.unsafe == []


@pytest.mark.parametrize("how", ["the picture alone", "directed", "words as typed"])
def test_a_scene_starts_place_goes_to_its_opening_without_a_gap(make_site, how, monkeypatch) -> None:  # noqa: F811
    site: Site = make_site()
    rt = site.rt
    site.worker.gates["seeded_opening"] = site.scene.media.anchor_gate = gate = threading.Event()
    real, after = rt._gpu.release, []  # noqa: SLF001

    def release(key: str) -> None:
        with rt._lock:  # noqa: SLF001 - what a job that asked at that moment would be told
            real(key)
            after.append(rt._gpu.busy())  # noqa: SLF001

    monkeypatch.setattr(rt._gpu, "release", release)  # noqa: SLF001
    words = {} if how == "the picture alone" else {"seed_prompt": "she smiles", "direct": how == "words as typed"}
    revision = rt.submit_seed(site.scene.image, **words)
    gate.set()
    assert after == [BUSY_SEGMENT]  # released once, and its opening counted by then
    assert rt.wait_for_revision(revision, TIMEOUT).status is Phase.PUBLISHED
    _idle(rt)


@pytest.mark.parametrize("end", ["refused before", "a picture that cannot be used", "a disk error", "refused at its step"])
def test_a_scene_start_that_fails_lets_go_of_its_place_and_its_files(make_site, end, monkeypatch) -> None:  # noqa: F811
    site: Site = make_site()
    rt, media = site.rt, site.scene.media
    kw: dict = {}
    if end == "refused before":
        kw["size"] = (100, 100)
    elif end == "a picture that cannot be used":
        monkeypatch.setattr(media, "normalize_upload", _raises(AnchorError("no picture")))
    elif end == "a disk error":
        monkeypatch.setattr(media, "normalize_upload", _raises(OSError("the disk")))
    else:
        rt._storage_fault = "made-up fault"  # noqa: SLF001
    with pytest.raises((SubmissionRejected, AnchorError, OSError)):
        rt.submit_seed(site.scene.image, **kw)
    assert rt._gpu.claimed() is None and rt.training_busy_reason() is None  # noqa: SLF001
    assert list(media.uploads_root.iterdir()) == [] and rt.snapshot().epoch == 0


def test_a_scene_start_after_a_job_took_the_gpu_changes_nothing(make_site, monkeypatch) -> None:  # noqa: F811
    """Refused at its first step, with the job's reason: no picture is prepared and no model pick adopted. A preview of
    the next scene adopts the picks too."""
    site: Site = make_site()
    hold = site.rt.pause_renders(HELD_BY)
    monkeypatch.setattr(site.rt, "_plan_model_picks", _raises(AssertionError("the picks were planned")))
    monkeypatch.setattr(site.scene.media, "normalize_upload", _raises(AssertionError("a picture was prepared")))
    before = len(site.rt.events_after(0))
    for start in (lambda: site.rt.submit_seed(site.scene.image),
                  lambda: site.rt.start_keyframe_preview("she smiles", opening=True, image=site.scene.image)):  # fmt: skip
        with pytest.raises(SubmissionRejected, match=REFUSED):
            start()
    assert len(site.rt.events_after(0)) == before and site.rt._gpu.claimed() is None  # noqa: SLF001
    assert list(site.scene.media.uploads_root.iterdir()) == []
    site.rt.resume_renders(hold)


@pytest.mark.parametrize("what", ["a scene start", "a preview of the next scene"])
def test_no_job_takes_the_gpu_while_the_model_picks_are_adopted(make_site, what, monkeypatch) -> None:  # noqa: F811
    site: Site = make_site()
    rt, told = site.rt, []
    real = rt._plan_model_picks  # noqa: SLF001

    def plan():  # noqa: ANN202
        with pytest.raises(SubmissionRejected) as refused:
            rt.pause_renders(HELD_BY)
        told.append(str(refused.value))
        return real()

    monkeypatch.setattr(rt, "_plan_model_picks", plan)
    if what == "a scene start":
        assert rt.wait_for_revision(rt.submit_seed(site.scene.image), TIMEOUT).status is Phase.PUBLISHED
        assert told == [BUSY_SCENE]
    else:
        job = rt.start_keyframe_preview("she smiles", direct=True, opening=True, image=site.scene.image)
        assert rt.wait_keyframe_job(job["id"], TIMEOUT)["state"] == "done" and told == [BUSY_PREVIEW]
    _idle(rt)


# --- the other work is asked again in the step that accepts it ---------------------------------------------------------


def _late_work(site: Site, what: str):  # noqa: ANN202
    """What is submitted late (the scene it needs is made first)."""
    rt = site.rt
    if what == "a direction":
        return lambda: rt.submit_instruction("she nods", direct=True)
    if what == "an end picture":
        return lambda: rt.start_keyframe_edit("last", "she stands")
    if what == "a storyboard picture":
        beat = rt.add_beat("scene", text="she sits down")["beats"][0]["id"]
        return lambda: rt.make_beat_picture("scene", beat, direct=True)
    if what == "a retry":
        site.worker.fail_prompts.add("she frowns")
        failed = rt.submit_instruction("she frowns", direct=True)
        assert rt.wait_for_revision(failed, TIMEOUT).status is Phase.FAILED
        site.worker.fail_prompts.clear()
        _idle(rt)
        return lambda: rt.retry(failed)
    made = rt.wait_for_revision(rt.submit_instruction("she waves", direct=True), TIMEOUT)
    assert made.status is Phase.PUBLISHED
    _idle(rt)
    return lambda: rt.submit_redo(made.slot_id, "she nods", direct=True)


@pytest.mark.parametrize("what", ["a direction", "a redo", "a retry", "an end picture", "a storyboard picture"])
def test_late_work_is_refused_in_the_step_that_accepts_it_and_nothing_of_it_stays(make_site, what,  # noqa: F811
                                                                                  monkeypatch) -> None:  # fmt: skip
    """A job takes the GPU right after the submission's first check."""
    site: Site = make_site()
    rt = site.rt
    _scene(site)
    submit = _late_work(site, what)
    requests, records = len(site.worker.requests), len(rt.snapshot().records)
    real, holds = rt._check_gpu, []  # noqa: SLF001

    def check(work) -> None:  # noqa: ANN001
        real(work)
        if not holds:
            holds.append(rt.pause_renders(HELD_BY))

    monkeypatch.setattr(rt, "_check_gpu", check)
    with pytest.raises(SubmissionRejected, match=REFUSED):
        submit()
    assert len(holds) == 1 and rt.renders_paused == HELD_BY
    assert rt._gpu.claimed() is None and rt._keyframe_jobs == {} and rt._beat_pictures == {}  # noqa: SLF001
    assert not any(role == "keyframe" for role, _ in rt._effect_inputs.values())  # noqa: SLF001
    assert len(rt.snapshot().records) == records and len(site.worker.requests) == requests
    rt.resume_renders(holds[0])
    submit()  # the same, once the GPU is free


def test_a_storyboard_refused_at_a_later_beat_says_so_there_as_before(make_site, monkeypatch) -> None:  # noqa: F811
    """The beats already sent stay sent, the next one says why it was not, the rest are still to send."""
    site: Site = make_site()
    rt = site.rt
    _scene(site)
    for text in ("she sits down", "she reads", "she stands up"):
        rt.add_beat("scene", text=text)
    real, sent = rt.submit_instruction, []

    def submit(text: str, **kw) -> int:  # noqa: ANN003
        if sent:  # (no hold can come while the first one renders: its refusal itself is what is tried here)
            raise SubmissionRejected(HELD_BY)
        sent.append(real(text, **kw))
        return sent[-1]

    monkeypatch.setattr(rt, "submit_instruction", submit)
    view = rt.render_storyboard(direct=True)
    assert view["queued"] == sent
    board = rt._board(rt._board_key("scene")[0])  # noqa: SLF001
    assert [beat.get("note") for beat in board["beats"]] == [None, f"not sent: {HELD_BY}", None]
    assert [beat.get("revision") for beat in board["beats"]] == [sent[0], None, None]
    assert rt.wait_for_revision(sent[0], TIMEOUT).status is Phase.PUBLISHED


def test_accepted_work_of_every_kind_keeps_a_job_from_taking_the_gpu(make_site) -> None:  # noqa: F811
    site: Site = make_site()
    rt = site.rt
    _scene(site)
    for work, why in ((GpuWork.SCENE_START, BUSY_SCENE), (GpuWork.PREVIEW, BUSY_PREVIEW),
                      (GpuWork.END_PICTURE, BUSY_PICTURE)):  # fmt: skip
        rt._gpu.claim("k", work)  # noqa: SLF001
        with pytest.raises(SubmissionRejected, match=f"^{why}$"):
            rt.pause_renders(HELD_BY)
        rt._gpu.release("k")  # noqa: SLF001
    site.worker.gates["continuation"] = threading.Event()
    revision = rt.submit_instruction("she waves", direct=True)
    with pytest.raises(SubmissionRejected, match=f"^{BUSY_SEGMENT}$"):
        rt.pause_renders(HELD_BY)
    site.worker.gates["continuation"].set()
    assert rt.wait_for_revision(revision, TIMEOUT).status is Phase.PUBLISHED


@pytest.mark.parametrize("what", ["an end picture", "a preview", "a storyboard picture"])
def test_work_that_cannot_be_started_lets_go_of_its_claim(make_site, what, monkeypatch) -> None:  # noqa: F811
    """Its lane item cannot be put, or its thread cannot start."""
    site: Site = make_site()
    rt = site.rt
    _scene(site)
    beat = rt.add_beat("scene", text="she sits down")["beats"][0]["id"]
    act = {"an end picture": lambda: rt.start_keyframe_edit("last", "she stands"),
           "a preview": lambda: rt.start_keyframe_preview("she stands", direct=True),
           "a storyboard picture": lambda: rt.make_beat_picture("scene", beat, direct=True)}[what]  # fmt: skip
    with monkeypatch.context() as patch:
        if what == "an end picture":
            patch.setattr(rt._gpu, "put", _raises(RuntimeError("it broke")))  # noqa: SLF001
        else:
            patch.setattr(runtime_keyframes if what == "a preview" else runtime_storyboard, "threading",
                          SimpleNamespace(Thread=_raises(RuntimeError("it broke"))))  # fmt: skip
        with pytest.raises(RuntimeError, match="it broke"):
            act()
    assert rt._gpu.claimed() is None and rt._keyframe_jobs == {} and rt._beat_pictures == {}  # noqa: SLF001
    assert not any(role == "keyframe" for role, _ in rt._effect_inputs.values())  # noqa: SLF001
    assert rt.training_busy_reason() is None


# --- a restored queue ------------------------------------------------------------------------------------------------


def _cut_off(root, cut: str):  # noqa: ANN001, ANN202
    """A scene whose direction's render the app's close cut off: ``(its rig, the direction)``. ``cut``: while it rendered,
    or while it waited on the lane behind a held job."""
    rig = KeyframeRig(root / "saved", persistent=True)
    rt = rig.start()
    rt.wait_for_revision(rt.submit_seed(rig.image), TIMEOUT)
    _idle(rt)
    if cut == "it rendered":
        gate = rig.renderer.gates["continuation"] = threading.Event()
        rig.renderer.stop = gate.set
        revision = rt.submit_instruction("she waves", direct=True)
        until(lambda: rig.renderer.requests, "it does not render")
    else:
        hold = rt.pause_renders(HELD_BY)
        rt.stop_renderer(hold)
        revision = _behind(rt)
    rt.close()
    if cut != "it rendered":
        assert rig.renderer.requests == []  # the close loaded nothing
    rig.renderer.gates.clear()
    rig.renderer.requests.clear()
    return rig, revision


def test_a_render_skipped_by_the_close_is_saved_as_one_the_close_cut_off(tmp_path) -> None:
    saved = []
    for cut in ("it rendered", "it waited"):
        rig, revision = _cut_off(tmp_path / cut.replace(" ", ""), cut)
        rt = rig.start()
        try:
            record = rt.store.load_record(revision)
            saved.append((record.status, record.error, rt.recovery.interrupted, len(rt.recovery.reruns),
                          rt.recovery.waiting))  # fmt: skip
            rt.resume_queue()
            again = max(r.revision for r in rt.snapshot().records)
            assert again > revision and rt.wait_for_revision(again, TIMEOUT).status is Phase.PUBLISHED
        finally:
            rt.close()
    assert saved[0] == saved[1] and saved[0][3] == 1  # each runs again at the next start, the same way


def _unanswered(root):  # noqa: ANN001, ANN202
    rig, _ = _cut_off(root, "it rendered")
    rt = rig.start()
    assert rt.snapshot().queue_hold is not None  # from the restore on, until it goes on
    return rig, rt


def test_the_answer_for_a_restored_direction_is_refused_while_a_job_holds_the_gpu(tmp_path) -> None:
    """Nothing of the answer is kept, so it can be given when the GPU is free."""
    rig, rt = _unanswered(tmp_path)
    try:
        epoch = rt.snapshot().epoch
        hold = rt.pause_renders(HELD_BY)  # an unanswered question keeps no job from the GPU
        for answer in (lambda: rt.answer_length_question(False), lambda: rt.answer_length_question(True),
                       lambda: rt.decline_length(epoch)):  # fmt: skip
            with pytest.raises(SubmissionRejected, match=REFUSED):
                answer()
        assert rt._declined_epochs() == set() and rt.snapshot().queue_hold is not None  # noqa: SLF001
        assert rt.snapshot().pending_revision is None and rig.renderer.requests == []
        rt.resume_renders(hold)
        assert rt.snapshot().queue_hold is not None and rig.renderer.requests == []  # giving it back answers nothing
        gate = rig.renderer.gates["continuation"] = threading.Event()
        rt.decline_length(epoch)
        assert rt._declined_epochs() == {epoch} and rt.snapshot().queue_hold is None  # noqa: SLF001
        with pytest.raises(SubmissionRejected, match=f"^{BUSY_SEGMENT}$"):  # accepted: no job takes the GPU now
            rt.pause_renders(HELD_BY)
        gate.set()
        rt.wait_until(lambda _: len(rig.renderer.requests) == 1 and rt.training_busy_reason() is None, TIMEOUT)
    finally:
        rt.close()


def test_a_restored_queue_that_goes_on_by_itself_waits_for_the_gpu_and_goes_on_once(tmp_path, monkeypatch) -> None:
    """Its models arrived during the job (a download's end, the page's own poll): it goes on at the give-back."""
    rig, rt = _unanswered(tmp_path)
    try:
        real, resumed = rt.resume_queue, []
        monkeypatch.setattr(rt, "resume_queue", lambda: (resumed.append(1), real()))
        hold = rt.pause_renders(HELD_BY)
        for _ in range(3):
            assert rt.length_question() is None  # the page's poll
            rt._release_length_hold()  # noqa: SLF001 - a download's end
        assert resumed == [] and rt.snapshot().queue_hold is not None and rig.renderer.requests == []
        rt.resume_renders(hold)
        rt.resume_renders(hold)
        rt._release_length_hold()  # noqa: SLF001
        rt.wait_until(lambda _: len(rig.renderer.requests) == 1 and rt.training_busy_reason() is None, TIMEOUT)
        assert resumed == [1]
    finally:
        rt.close()


def test_a_request_that_would_let_a_restored_queue_go_on_is_refused_and_a_downloads_end_waits(tmp_path) -> None:
    """A direction, a redo or a storyboard's beats answer the length question too (its model is there by now). The
    request itself is refused before anything changes; the end of a download has nobody to refuse."""
    rig, rt = _unanswered(tmp_path)
    try:
        acted: list[str] = []
        hold = rt.pause_renders(HELD_BY)
        with pytest.raises(SubmissionRejected, match=REFUSED):
            rt.models_gate([Gate(LENGTH, ("duration-head",))], None, lambda: acted.append("a direction"))
        assert acted == [] and not rt._length_release_due  # noqa: SLF001
        later: list = []
        with pytest.MonkeyPatch.context() as patch:  # a download that ends on its own thread
            patch.setattr(rt, "_models_gate", lambda gates, download, act, **kw: later.append(act))
            rt.models_gate([Gate(LENGTH, ("duration-head",))], True, lambda: acted.append("after the download"))
        ended = threading.Thread(target=later[0], daemon=True)
        ended.start()
        ended.join(TIMEOUT)
        assert acted == ["after the download"] and rt._length_release_due  # noqa: SLF001
        assert rt.snapshot().queue_hold is not None
        assert rig.renderer.requests == []
        rt.resume_renders(hold)
        rt.wait_until(lambda _: len(rig.renderer.requests) == 1 and rt.training_busy_reason() is None, TIMEOUT)
    finally:
        rt.close()


def test_a_restored_queue_stays_as_it_is_stored_when_the_app_closes_first(tmp_path, monkeypatch) -> None:
    rig, rt = _unanswered(tmp_path)
    monkeypatch.setattr(rt, "resume_queue", _raises(AssertionError("it went on")))
    hold = rt.pause_renders(HELD_BY)
    rt._release_length_hold()  # noqa: SLF001
    rt._gpu.begin_close()  # noqa: SLF001
    rt.resume_renders(hold)
    assert rt.snapshot().queue_hold is not None
    rt.close()
    assert rig.renderer.requests == []


# --- closing ----------------------------------------------------------------------------------------------------------


@KINDS
@pytest.mark.parametrize("waiting", [True, False])
def test_closing_frees_the_lane_and_what_waits_there_loads_nothing(make_site, kind, waiting) -> None:  # noqa: F811
    """A job that waits for the GPU, and one that holds it, with a render, an end picture, a worker's restart and a
    preload behind it. The close is bounded and the job ends as interrupted."""
    site: Site = make_site()
    rt = site.rt
    _scene(site)
    if waiting:
        _preloading(site)  # it loads already: that ends as it does today
    site.begin(kind)
    assert (site.blocked if waiting else site.spawned).wait(TIMEOUT)
    _behind(rt)
    job = runtime_keyframes._KeyframeJob("w_000000000001", "edit", rt.snapshot().epoch, False, 768, 448)  # noqa: SLF001
    with rt._lock:  # noqa: SLF001 - put past the checks, as no submission can be now
        rt._keyframe_jobs[job.id] = job  # noqa: SLF001
        rt._gpu._claims[f"keyframe:{job.id}"] = GpuWork.END_PICTURE  # noqa: SLF001
        for item in (runtime_keyframes._KeyframeGpu(job.id), _RestartGpu(), _PrepareGpu()):  # noqa: SLF001
            rt._gpu.put(item)  # noqa: SLF001
        rt._gpu._prepare_klein = (768, 448, "behind the job", None)  # noqa: SLF001
    lane = rt._gpu_lane  # noqa: SLF001
    closing = threading.Thread(target=rt.close, daemon=True)
    closing.start()
    until(lambda: rt._gpu.closing, "the close did not begin")  # noqa: SLF001
    if waiting:
        site.klein.load_gate.set()
    closing.join(TIMEOUT)
    assert not closing.is_alive() and not lane.thread.is_alive() and lane.items() == []
    assert site.worker.requests == [] and site.noted == (["klein"] if waiting else []) and site.unsafe == []
    assert rt._gpu.claimed() is None and rt.faults == []  # noqa: SLF001
    last, module = site.ended(kind), training_jobs if kind == TRAINING else start_jobs
    assert (last["state"], last["message"]) == ("cancelled", module.INTERRUPTED)


def test_once_the_app_closes_nothing_new_is_accepted(make_site) -> None:  # noqa: F811
    site: Site = make_site()
    rt = site.rt
    _scene(site)
    rt._gpu.begin_close()  # noqa: SLF001 - and before the rest of the close
    for act in (lambda: rt.pause_renders(HELD_BY), lambda: rt.submit_seed(site.scene.image),
                lambda: rt.submit_instruction("she waves", direct=True),
                lambda: rt.start_keyframe_edit("last", "she stands"),
                lambda: rt.start_keyframe_preview("she stands", direct=True),
                lambda: rt._gpu.claim("k", GpuWork.PREVIEW), lambda: rt._gpu.put_claimed(object())):  # fmt: skip
        with pytest.raises(SubmissionRejected, match="^the app is stopping$"):
            act()
    rt.prepare_keyframe_edit((768, 448))
    assert rt._gpu.claimed() is None and rt._prepare_blockers() == "closed" and site.noted == []  # noqa: SLF001


def test_a_preview_whose_prompt_comes_after_the_close_began_lets_go_of_its_claim(make_site, monkeypatch) -> None:  # noqa: F811
    site: Site = make_site()
    rt = site.rt
    _scene(site)
    writing, go = threading.Event(), threading.Event()

    def prompt(job) -> str:  # noqa: ANN001
        writing.set()
        assert go.wait(TIMEOUT)
        return "she stands"

    monkeypatch.setattr(rt, "_preview_prompt", prompt)
    job = rt.start_keyframe_preview("she stands")
    assert writing.wait(TIMEOUT)
    rt._gpu.begin_close()  # noqa: SLF001
    go.set()
    until(lambda: rt.keyframe_job(job["id"])["state"] == "failed", "the preview did not end")
    assert rt.keyframe_job(job["id"])["error"] == "the app is stopping" and rt._gpu.claimed() is None  # noqa: SLF001
