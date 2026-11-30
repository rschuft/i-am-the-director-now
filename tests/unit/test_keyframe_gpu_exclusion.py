"""Keyframe GPU work under the GPU exclusion and the media holds (post-S13 W45, the architecture pass's F1).

End pictures (image-model edits, the storyboard's included) and video-model previews run on the GPU lane beside the
coordinator's transactions. They now count as GPU work for the other GPU jobs (a starting image, a LoRA training),
are refused plainly while such a job holds the GPU, do not start if one took it while they waited, and keep the media
they read until they are done (a delete waits). One test per scenario of the finding, on the W41 keyframe rig (real
coordinator and runtime, fake renderer held at its gate, fake image editor held at its own).
"""

from __future__ import annotations

import threading
import time

import pytest

from i_am_the_director_now.domain.coordinator import SubmissionRejected

from .test_keyframes import SIZE, KeyframeRig, _scene
from .test_scene_runtime import TIMEOUT
from .test_storyboard_pictures import HeldStills

BUSY_PREVIEW = "a video-model preview is being made; start this when it is done"
BUSY_PICTURE = "an end picture is being made; start this when it is done"
PAUSE = "Rendering is paused while Wren's LoRA trains (about 20 min); new segments start after it."


@pytest.fixture
def rig(tmp_path):  # noqa: ANN001, ANN201
    r = KeyframeRig(tmp_path, stills_=HeldStills())
    r.start()
    yield r
    for gate in r.renderer.gates.values():
        gate.set()
    if r.stills.hold is not None:
        r.stills.hold.set()
    r.runtime.close()
    assert r.runtime.faults == []


def _running(rt, job_id: str, state: str) -> None:  # noqa: ANN001
    """Wait until the keyframe job reaches ``state`` (re-checked on the runtime's signal, as wait_keyframe_job)."""
    deadline = time.monotonic() + TIMEOUT
    while rt.keyframe_job(job_id)["state"] != state:
        assert time.monotonic() < deadline, rt.keyframe_job(job_id)
        with rt._changed:  # noqa: SLF001
            rt._changed.wait(0.05)  # noqa: SLF001


def test_a_preview_rendering_keeps_a_starting_image_or_a_training_from_taking_the_gpu(rig) -> None:  # noqa: ANN001
    """Scenario 1: a preview renders; Generate or Train would stop the worker under it."""
    rt = rig.runtime
    _scene(rig)
    rig.renderer.gates["continuation"] = threading.Event()
    job = rt.start_keyframe_preview("she stands up")
    _running(rt, job["id"], "rendering")
    assert rt.training_busy_reason() == BUSY_PREVIEW
    with pytest.raises(SubmissionRejected, match="preview is being made"):
        rt.pause_renders(PAUSE)
    assert rt.renders_paused is None
    rig.renderer.gates["continuation"].set()
    assert rt.wait_keyframe_job(job["id"], TIMEOUT)["state"] == "done"
    assert rt.training_busy_reason() is None


def test_a_keyframe_job_waiting_for_the_gpu_counts_and_does_not_start_after_another_job_took_it(rig) -> None:  # noqa: ANN001
    """Scenario 2: a preview waits on the GPU lane (behind an end picture being made) when another job asks for the
    GPU: refused; and if the GPU was taken anyway while it waited, it does not start (a plain reason)."""
    rt = rig.runtime
    _scene(rig)
    rig.stills.hold = threading.Event()
    edit = rt.start_keyframe_edit("last", "she stands by the door")
    _running(rt, edit["id"], "editing")
    preview = rt.start_keyframe_preview("she sits down")
    _running(rt, preview["id"], "waiting")
    assert rt.training_busy_reason() == BUSY_PREVIEW
    with pytest.raises(SubmissionRejected, match="preview is being made"):
        rt.pause_renders(PAUSE)
    with rt._lock:  # noqa: SLF001 - the race the check closes: the pause landed while the preview waited
        rt._renders_paused = PAUSE  # noqa: SLF001
    rig.stills.hold.set()
    assert rt.wait_keyframe_job(edit["id"], TIMEOUT)["state"] == "done"
    done = rt.wait_keyframe_job(preview["id"], TIMEOUT)
    assert done["state"] == "failed" and done["error"].startswith(f"The GPU is in use: {PAUSE}")
    assert all(not r.job_id.startswith("preview-") for r in rig.renderer.requests)  # it never rendered
    rt.resume_renders()
    assert rt.training_busy_reason() is None and not rt._effect_inputs  # noqa: SLF001 - nothing held any more


def test_an_end_picture_while_another_job_holds_the_gpu_is_refused_plainly(rig) -> None:  # noqa: ANN001
    """Scenario 3: an edit (or a storyboard end picture) asked while renders are paused gets the reason, not an
    image-model memory error later."""
    rt = rig.runtime
    _scene(rig)
    rt.pause_renders(PAUSE)
    with pytest.raises(SubmissionRejected) as refused:
        rt.start_keyframe_edit("last", "she stands by the door")
    assert str(refused.value) == f"The GPU is in use: {PAUSE} Make the end picture or the preview again when it is done."
    with pytest.raises(SubmissionRejected, match="The GPU is in use"):
        rt.start_keyframe_preview("she sits down")
    beat = rt.add_beat("scene", text="she sits down")["beats"][0]["id"]
    with pytest.raises(SubmissionRejected, match="The GPU is in use"):
        rt.make_beat_picture("scene", beat)
    assert rig.stills.jobs == []
    rt.resume_renders()
    made = rt.wait_keyframe_job(rt.start_keyframe_edit("last", "she stands by the door")["id"], TIMEOUT)
    assert made["state"] == "done"


def test_the_scene_a_preview_renders_from_is_not_deleted_under_it(rig) -> None:  # noqa: ANN001
    """Scenario 4: a segment or the history deleted while a preview renders from the scene's last frame."""
    rt = rig.runtime
    opening = _scene(rig)
    bundle = f"bundle:{opening.result.bundle_id}"
    rig.renderer.gates["continuation"] = threading.Event()
    job = rt.start_keyframe_preview("she stands up")
    _running(rt, job["id"], "rendering")
    holders = rt._holds()[0]  # noqa: SLF001 - the reclaimer's view: the preview's start is held
    assert "server:keyframe" in holders.get(bundle, [])
    refusal = "A video-model preview is being made from this scene: delete it when the preview is done."
    assert rt.delete_preview("segment", epoch=opening.epoch, slot=1)["blocked"] == refusal
    for kind, target in (("segment", {"epoch": opening.epoch, "slot": 1}), ("scene", {"epoch": opening.epoch}),
                         ("all", {})):  # fmt: skip
        with pytest.raises(SubmissionRejected) as refused:
            rt.delete(kind, **target)
        assert str(refused.value) == refusal
    assert rt.history_busy() == "Wait until the video-model preview is done: it reads this scene. Nothing was removed."
    with pytest.raises(SubmissionRejected, match="preview is done"):
        rt.delete_history()
    assert (rig.media.published_root / opening.result.bundle_id).is_dir()
    rig.renderer.gates["continuation"].set()
    assert rt.wait_keyframe_job(job["id"], TIMEOUT)["state"] == "done"
    assert rt.history_busy() is None and "server:keyframe" not in rt._holds()[0].get(bundle, [])  # noqa: SLF001
    assert rt.delete("scene", epoch=opening.epoch)["ended_scene"] is True


def test_a_storyboard_end_picture_on_its_way_counts_as_gpu_work(rig) -> None:  # noqa: ANN001
    rt = rig.runtime
    rt.set_storyboard_start(size=SIZE, image=rig.real)
    beat = rt.add_beat("new", text="she waves", size=SIZE)["beats"][0]["id"]
    rig.stills.hold = threading.Event()
    rt.make_beat_picture("new", beat, size=SIZE, direct=True)
    with rt._changed:  # noqa: SLF001
        assert rt._changed.wait_for(lambda: rt.storyboard_view("new", size=SIZE)["beats"][0]["picture"]["state"]  # noqa: SLF001
                                    == "making", TIMEOUT)  # fmt: skip
    assert rt.training_busy_reason() == BUSY_PICTURE
    rig.stills.hold.set()
    assert rt.wait_beat_picture(beat, TIMEOUT)["state"] == "made"
    assert rt.training_busy_reason() is None
