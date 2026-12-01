"""The one owner of GPU work (post-S13 W46a, the architecture pass's F2 (c)): one rule answers "may this GPU work start
now, and if not, why" for renders, end pictures, previews, starting images and trainings. The owner on a stub host
(the scene, the runners); the runtime's own paths are covered by test_keyframe_gpu_exclusion and the GPU rigs."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest

from i_am_the_director_now.domain.coordinator import SubmissionRejected
from i_am_the_director_now.application.runtime_gpu import (
    BUSY_LANE,
    BUSY_PICTURE,
    BUSY_PREVIEW,
    BUSY_QUEUE,
    BUSY_SEGMENT,
    START_IMAGE_RUNS,
    STOPPING,
    TRAINING_RUNS,
    GpuOwner,
    GpuWork,
)
from i_am_the_director_now.application.runtime_ports import RendererCannot

TIMEOUT = 10.0
HOLD = "Rendering is paused while Wren's LoRA trains (about 20 min); new segments start after it."


class Host:
    def __init__(self) -> None:
        self.renderer = RendererCannot()
        self.stills = None
        self.training = SimpleNamespace(running=False, end_process=lambda: True)
        self.start_images = SimpleNamespace(running=False, end_process=lambda: True)
        self.device_free_gib = lambda: 30.0
        self.closed = False
        self.snap = SimpleNamespace(active=None, pending_revision=None, director_busy=False, queued_revisions=())

    def snapshot(self):  # noqa: ANN201
        return self.snap


@pytest.fixture
def owned():  # noqa: ANN201
    host = Host()
    lock = threading.RLock()
    gate, started, finished = threading.Event(), threading.Event(), threading.Event()

    def run(item):  # noqa: ANN001, ANN202
        started.set()
        assert gate.wait(TIMEOUT)

    owner = GpuOwner(host, lock=lock, changed=threading.Condition(lock), run=run, done=lambda _: finished.set(),
                     fault=lambda m: pytest.fail(m), indicator=lambda _: None, clock=lambda: 0.0,
                     work_dir=lambda j: None, discard_work=lambda j: None)  # fmt: skip
    owner.open()
    host.started, host.finished = started, finished
    yield owner, host, gate
    gate.set()
    owner.lane.stop()
    owner.lane.thread.join(TIMEOUT)


EXCLUSIVE = (GpuWork.START_IMAGE, GpuWork.TRAINING)


def test_renders_end_pictures_and_previews_are_refused_only_while_an_exclusive_job_holds_the_gpu(owned) -> None:  # noqa: ANN001
    owner, host, _ = owned
    host.snap.active = object()  # a render runs: the others wait their turn on the lane, they are not refused
    owner.claim("keyframe:w1", GpuWork.PREVIEW)
    assert [owner.refusal(w) for w in (GpuWork.RENDER, GpuWork.END_PICTURE, GpuWork.PREVIEW)] == [None, None, None]
    host.snap.active = None
    owner.release("keyframe:w1")
    hold = owner.take(HOLD)
    assert owner.refusal(GpuWork.RENDER) == owner.refusal(GpuWork.SCENE_START) == HOLD
    for work in (GpuWork.END_PICTURE, GpuWork.PREVIEW):
        assert owner.refusal(work) == (f"The GPU is in use: {HOLD} Make the end picture or the preview again when "
                                       "it is done.")  # fmt: skip
    owner.give_back(hold)
    assert owner.refusal(GpuWork.RENDER) is None and owner.paused is None


@pytest.mark.parametrize("work", EXCLUSIVE)
def test_an_exclusive_job_needs_the_whole_gpu(owned, work: GpuWork) -> None:  # noqa: ANN001
    owner, host, gate = owned
    assert owner.refusal(work) is None
    host.training.running = True
    assert owner.refusal(work) == TRAINING_RUNS
    host.training.running, host.start_images.running = False, True
    assert owner.refusal(work) == START_IMAGE_RUNS
    host.start_images.running = False
    for field, value, reason in (("active", object(), BUSY_SEGMENT), ("pending_revision", 3, BUSY_QUEUE),
                                 ("director_busy", True, BUSY_SEGMENT), ("queued_revisions", (4,), BUSY_QUEUE)):  # fmt: skip
        before = getattr(host.snap, field)
        setattr(host.snap, field, value)
        assert owner.refusal(work) == reason, field
        setattr(host.snap, field, before)
    for making in ("active", "director_busy"):  # a direction waits while a segment is being made: that comes first
        host.snap.pending_revision, before = 3, getattr(host.snap, making)
        setattr(host.snap, making, True)
        assert owner.refusal(work) == BUSY_SEGMENT, making
        setattr(host.snap, making, before)
    host.snap.pending_revision = None
    owner.claim("picture:a", GpuWork.END_PICTURE)
    assert owner.refusal(work) == BUSY_PICTURE
    owner.claim("keyframe:b", GpuWork.PREVIEW)
    assert owner.refusal(work) == BUSY_PREVIEW  # a preview is named first: it renders on the video model
    owner.release("keyframe:b")
    owner.release("picture:a")
    owner.put(object())  # anything on the lane (not early work)
    assert host.started.wait(TIMEOUT)
    assert owner.refusal(work) == BUSY_LANE
    gate.set()
    assert host.finished.wait(TIMEOUT)  # the lane's done signal: it runs nothing now
    assert owner.refusal(work) is None
    host.closed = True
    assert owner.refusal(work) == STOPPING


def test_taking_the_gpu_is_the_same_rule_checked_and_held_in_one_step(owned) -> None:  # noqa: ANN001
    owner, host, _ = owned
    host.training.running = True  # the job taking the GPU is the one running: it does not refuse itself
    hold = owner.take(HOLD)
    assert owner.paused == HOLD
    with pytest.raises(SubmissionRejected, match="another GPU job holds the GPU: Rendering is paused"):
        owner.take("a starting image")
    owner.give_back(hold)
    owner.claim("keyframe:w2", GpuWork.END_PICTURE)
    with pytest.raises(SubmissionRejected, match="an end picture is being made"):
        owner.take(HOLD)
    assert owner.paused is None
