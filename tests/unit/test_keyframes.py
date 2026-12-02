"""Keyframe directions (post-S13 W41): the four sources, the preview, what a render does with a keyframe, records,
lifetimes, the interactions (split parts, redos) and the API.

The runtime tests drive the real coordinator and :class:`SceneRuntime` with the fake director/renderer/media of
``test_scene_runtime`` and the fake image editor of ``test_end_hold`` (a real picture per edit, no GPU, no image model).
Pictures are real PNG/JPEG files (a keyframe is normalized like an upload). Waits use the runtime's own signals.
"""

from __future__ import annotations

import dataclasses
import hashlib
import io
import json
import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from i_am_the_director_now.domain.coordinator import SubmissionRejected
from i_am_the_director_now.application.runtime_keyframes import PINNED, RECORD_KEY, _KeyframeGpu
from i_am_the_director_now.domain.types import Phase, RedoMode
from i_am_the_director_now.imagegen import still as stills
from i_am_the_director_now.inference import recipe
from i_am_the_director_now.media import keyframes as kf
from i_am_the_director_now.persistence.migrations import SCHEMA_VERSION
from i_am_the_director_now.persistence.store import MediaRoots, SqliteSceneStore

from .test_end_hold import FakeStills, HoldDirector, HoldRig
from .test_scene_runtime import SEED, TIMEOUT, FakeMedia

SIZE = (768, 448)


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _picture(path: Path, size=(1200, 800), color=(120, 90, 60)) -> Path:
    Image.new("RGB", size, color).save(path)
    return path


class KeyframeDirector(HoldDirector):
    """The fake director (``She <words>.`` prompts), recording the end keyframe each request saw (W41's keyword)."""

    def __init__(self) -> None:
        super().__init__()
        self.keyframes: list[tuple[str, Path | None]] = []

    def resolve_opening(self, image, seed_prompt, prompt_sha, keyframe=None, **kw):  # noqa: ANN001, ANN003, ANN201
        self.keyframes.append((seed_prompt, keyframe))
        return super().resolve_opening(image, seed_prompt, prompt_sha, **kw)

    def resolve_direction(self, anchor, instruction, context, prompt_sha, keyframe=None, **kw):  # noqa: ANN001, ANN003, ANN201
        self.keyframes.append((instruction, keyframe))
        return super().resolve_direction(anchor, instruction, context, prompt_sha, **kw)


class FrameMedia(FakeMedia):
    """The fake media plus the frame extraction a picked keyframe uses: a real picture per frame asked for."""

    def __init__(self, root: Path) -> None:
        super().__init__(root)
        self.frames: list[tuple[Path, int]] = []

    def extract_frame(self, video, index, dest):  # noqa: ANN001, ANN201
        self.frames.append((Path(video), index))
        return _picture(Path(dest), (768, 448), (10, 20 + index % 200, 30))


class KeyframeRig(HoldRig):
    def __init__(self, root: Path, **kw) -> None:  # noqa: ANN003
        super().__init__(root, **kw)
        self.media = FrameMedia(root / "kmedia")  # (HoldRig made a plain one under media)
        self.director = KeyframeDirector()
        self.real = _picture(self.images / "real.png")

    @property
    def keyframes_root(self) -> Path:
        return self.media.uploads_root.parent / "keyframes"


@pytest.fixture
def krig(tmp_path):  # noqa: ANN001, ANN201
    rig = KeyframeRig(tmp_path)
    rig.start()
    yield rig
    rig.runtime.close()
    assert rig.runtime.faults == []


def _scene(rig: KeyframeRig):  # noqa: ANN202
    return rig.published(rig.runtime.submit_seed(rig.image, SEED))


def _edit(rt, base: str, text: str = "she stands up", **kw):  # noqa: ANN001, ANN003, ANN202
    job = rt.start_keyframe_edit(base, text, **kw)
    done = rt.wait_keyframe_job(job["id"], TIMEOUT)
    assert done["state"] == "done", done
    return done["result"]


# --- (c) an upload, and what a render does with a keyframe ---------------------------------------------------------


def test_an_uploaded_keyframe_is_sent_with_the_words_and_guides_the_renders_last_frame(krig: KeyframeRig) -> None:
    rt = krig.runtime
    _scene(krig)
    view = rt.keyframe_from_upload(krig.real)
    assert view["source"] == "upload" and (view["width"], view["height"]) == SIZE and "path" not in json.dumps(view)
    draft = krig.keyframes_root / "drafts" / view["id"] / kf.FILE
    with Image.open(draft) as img:
        assert img.size == SIZE  # normalized like an upload to the scene's size
    record = krig.published(rt.submit_instruction("stands up", keyframe=view["id"]))
    request = krig.request(record.revision)
    guide = request.end_guide
    assert guide is not None and guide == request.conditioning[-1]
    assert (guide.binding, guide.frame_idx, guide.strength) == ("guide", request.frames - 1, recipe.HOLD_GUIDE_STRENGTH)
    bound = krig.keyframes_root / record.job_id / kf.FILE
    assert Path(guide.path) == bound.resolve() and _sha(bound) == view["sha256"]
    assert request.reference is not None  # the scene reference guide stays; the keyframe is the last item
    rec = record.recipe[RECORD_KEY]
    assert rec["source"] == "upload" and rec["guided"] is True and rec["bound"] is True and rec["sha256"] == view["sha256"]
    assert rec["guide"] == {"binding": "guide", "frame_idx": request.frames - 1, "strength": 1.0}
    assert rec["file"] == f"keyframes/{record.job_id}/keyframe.png"
    assert record.keyframe["draft"] == view["id"] and record.keyframe["file"].startswith("keyframes/drafts/")
    # The director saw the keyframe with the start (the second picture); the next direction without one did not.
    assert krig.director.keyframes[-1][0] == "stands up" and Path(krig.director.keyframes[-1][1]) == draft
    plain = krig.published(rt.submit_instruction("waves"))
    assert krig.request(plain.revision).end_guide is None and RECORD_KEY not in plain.recipe
    assert krig.director.keyframes[-1] == ("waves", None)
    # The canonical anchor is untouched: the bundle's anchor is the packaged last frame, never the keyframe.
    assert record.result.next_anchor_sha256 != view["sha256"]


def test_a_keyframe_must_be_the_scenes_size_and_exist(krig: KeyframeRig) -> None:
    rt = krig.runtime
    with pytest.raises(SubmissionRejected, match="no scene yet"):
        rt.keyframe_from_upload(krig.real)  # a continuation's keyframe needs a scene
    _scene(krig)
    other = rt.keyframe_from_upload(krig.real, opening=True, size=(1024, 576))  # for a next scene at another size
    with pytest.raises(SubmissionRejected, match="not the scene's 768x448"):
        rt.submit_instruction("stands up", keyframe=other["id"])
    with pytest.raises(SubmissionRejected, match="gone"):
        rt.submit_instruction("stands up", keyframe="k_000000000000")
    view = rt.keyframe_from_upload(krig.real)
    (krig.keyframes_root / "drafts" / view["id"] / kf.FILE).write_bytes(b"changed")
    with pytest.raises(SubmissionRejected, match="changed"):
        rt.submit_instruction("stands up", keyframe=view["id"])
    assert rt.snapshot().pending_revision is None  # nothing was queued


# --- (a) an image-model edit --------------------------------------------------------------------------------------


def test_an_edit_follows_the_description_from_its_base_with_a_new_seed_each_time(krig: KeyframeRig) -> None:
    rt = krig.runtime
    opening = _scene(krig)
    last = _edit(rt, "last", "She stands beside the table.")
    job, keep = krig.stills.jobs[-1]
    head = rt.snapshot().head_anchor
    assert job.reference == os.path.realpath(head.path) and keep is True  # resident: a Redo may follow
    assert job.template == stills.KEYFRAME_PROMPT and job.clause == "she stands beside the table"
    assert (job.width, job.height) == SIZE
    assert last["source"] == "edit" and last["made"]["description"] == "She stands beside the table."
    assert last["made"]["base"]["kind"] == "last" and last["made"]["base"]["sha256"] == head.sha256
    again = _edit(rt, "last", "She stands beside the table.")  # Redo
    assert again["made"]["seed"] != last["made"]["seed"] and krig.stills.jobs[-1][0].seed != job.seed
    start = _edit(rt, "start", "she waves")
    assert krig.stills.jobs[-1][0].reference == os.path.realpath(rt.snapshot().preview.path)
    refined = _edit(rt, "keyframe", "she waves with both hands", keyframe=start["id"])
    assert krig.stills.jobs[-1][0].reference == str(krig.keyframes_root / "drafts" / start["id"] / kf.FILE)
    assert refined["made"]["base"] == {"kind": "keyframe", "sha256": start["sha256"], "label": "the current end picture"}
    with pytest.raises(SubmissionRejected, match="say what"):
        rt.start_keyframe_edit("last", "  ")
    with pytest.raises(SubmissionRejected, match="no end picture to edit"):
        rt.start_keyframe_edit("keyframe", "x")
    assert not (krig.keyframes_root / "work").exists() or list((krig.keyframes_root / "work").iterdir()) == []
    assert opening.status is Phase.PUBLISHED and krig.renderer.overlaps == 0


def test_an_edit_leaves_no_work_folder_once_it_says_it_is_done(krig: KeyframeRig) -> None:
    """W86b: an edit said done (or failed) before its work folder was removed, so whoever saw it done could still find
    the folder (a flaky check above). It is removed first now: the state is read at the exact step."""
    rt = krig.runtime
    _scene(krig)
    seen: dict[str, str] = {}  # each job's state when its work folder was first removed
    discard = rt._keyframes.discard_work  # noqa: SLF001

    def spy(work_id: str) -> None:
        job = rt._keyframe_jobs.get(work_id)  # noqa: SLF001
        if job is not None:
            seen.setdefault(work_id, job.state)
        discard(work_id)

    rt._keyframes.discard_work = spy  # noqa: SLF001
    made = rt.start_keyframe_edit("last", "she stands by the window")
    assert rt.wait_keyframe_job(made["id"], TIMEOUT)["state"] == "done"
    krig.stills.raise_ = RuntimeError("the image model stopped")
    failed = rt.start_keyframe_edit("last", "she sits")
    assert rt.wait_keyframe_job(failed["id"], TIMEOUT)["state"] == "failed"
    assert seen == {made["id"]: "editing", failed["id"]: "editing"}

def test_an_edit_that_does_not_fit_beside_the_video_worker_lets_the_worker_go_first(krig: KeyframeRig) -> None:
    """The Owner's rule (W18): "just wait if it doesn't have room and run sequentially": the worker stops (the next
    render starts it again) and the edit runs."""
    rt = krig.runtime
    _scene(krig)
    stopped: list[bool] = []
    krig.renderer.serving = lambda: None if stopped else "ltx@x"  # a worker runs until its stop
    krig.renderer.stop = lambda: stopped.append(True)
    calls = {"n": 0}
    make = krig.stills.make

    def tight(job, *, keep_resident, exclusive=False):  # noqa: ANN001, ANN202
        calls["n"] += 1
        if calls["n"] == 1:
            raise stills.StillUnavailable("memory", "host RAM: 7.0 GiB available, 9.0 GiB needed")
        return make(job, keep_resident=keep_resident, exclusive=exclusive)

    krig.stills.make = tight
    assert _edit(rt, "last")["source"] == "edit" and stopped == [True] and calls["n"] == 2


# W48b2: the free memory the image model's child reports (as the cap makes the card look), and the card's whole memory.
BESIDE = {"ok": True, "load_s": 19.0, "seconds": 1.7, "free_gib_before": 26.0, "total_gib": 31.84,
          "idle": {"allocated_gib": 14.9, "reserved_gib": 15.2, "free_gib": 9.0}}  # fmt: skip
CROWDED = {"ok": False, "no_fit": True, "free_gib_before": 15.0, "total_gib": 31.84}  # the worker holds the rest
SMALL = {"ok": False, "no_fit": True, "free_gib_before": 3.0, "total_gib": 4.0}  # a 4 GiB card (or the cap)


@pytest.mark.parametrize("results, stops, state", [
    ([BESIDE], 0, "done"),  # fits beside the worker: it keeps serving
    ([CROWDED, BESIDE], 1, "done"),  # fits only without the worker: it goes first (W18), the edit is made
    ([SMALL], 0, "failed"),  # the card is too small even alone and offloaded: refused, the worker keeps serving
])  # fmt: skip
def test_the_worker_is_stopped_for_an_edit_only_when_the_edit_then_fits(tmp_path, results, stops, state) -> None:
    """W48b2: before the video worker is stopped for an edit (the W18 rule), the image model's own fit check decides
    from the card's whole memory (as the measurement-only cap makes it look) whether it could load even with nothing
    else on the card; when it could not, the worker is not stopped for nothing and the edit is refused in plain
    words. The real image-model client (:class:`~.still.KleinStills`) over a scripted child."""
    from .test_end_hold import KleinRig

    (tmp_path / "klein").mkdir()
    klein = KleinRig(tmp_path / "klein")
    rig = KeyframeRig(tmp_path / "rig", stills_=klein.maker)
    rig.start()
    try:
        rt = rig.runtime
        _scene(rig)
        stopped: list[bool] = []
        rig.renderer.serving = lambda: None if stopped else "ltx@x"  # a worker runs until its stop
        rig.renderer.stop = lambda: stopped.append(True)
        for result in results:
            klein.results.put(result)
        job = rt.start_keyframe_edit("last", "she stands up")
        done = rt.wait_keyframe_job(job["id"], TIMEOUT)
        assert done["state"] == state and len(stopped) == stops, done
        assert sum(len(c.jobs) for c in klein.children) == len(results)  # no second try on a card too small
        if state == "done":
            assert done["error_code"] is None and done["result"]["source"] == "edit"
        else:
            assert done["error_code"] == stills.CARD_TOO_SMALL
            assert done["error"] == ("this graphics card has 4.0 GB of memory, and changing a picture with the image "
                                     "model needs about 6 GB; upload a picture instead")  # fmt: skip
    finally:
        rt.close()
    assert rt.faults == []


def test_the_memory_refusals_name_the_fact_and_the_next_action_never_a_model_code_name() -> None:
    """W48b2: what the page shows for the image model's memory refusals (end pictures, Generate and Fit) names no
    model code name, unit or internal figure; the technical figures go to the log."""
    from i_am_the_director_now.imagegen import start_jobs

    texts = [stills.card_too_small_text(4.0), stills.card_too_small_text(3.6), stills.vram_busy_text(4.5),
             stills.vram_busy_text(None), stills.host_busy_text(7.25, 9.0),
             stills.stop_no_help_text(5.0, 5.4, card=True), stills.stop_no_help_text(12.0, 16.6, card=False),
             stills.host_busy_text(18.86, 24.6),
             start_jobs.out_of_memory_text(start_jobs.GENERATE, 15.99),
             start_jobs.out_of_memory_text(start_jobs.FIT, 0.0)]  # fmt: skip
    for text in texts:
        lowered = text.lower()
        for word in ("klein", "flux", "gib", "vram", "headroom", "21.0", "22.5", "3.9", "5.4", "1.5", "memoryerror",
                     "cuda", "offload"):
            assert word not in lowered, (word, text)
        assert " instead" in text or "try again" in text, text  # the next action
    assert stills.card_too_small_text(4.0) == ("this graphics card has 4.0 GB of memory, and changing a picture with "
                                                "the image model needs about 6 GB; upload a picture instead")
    assert stills.card_too_small_text(3.6).startswith("this graphics card has 3.6 GB of memory")
    # ADR 0031: refused only when not even klein offloaded fits, on any card (a large one said "about 23 GB" before)
    assert stills.vram_busy_text(4.5) == ("the graphics card has 4.5 GB free, and changing a picture with the "
                                                "image model needs about 6 GB free; close other programs that use "
                                                "the graphics card, then try again")  # fmt: skip
    assert start_jobs.out_of_memory_text(start_jobs.GENERATE, 15.99) == (
        "The graphics card (16 GB) ran out of memory while the image model made the picture. Upload a starting image "
        "instead.")  # fmt: skip
    assert start_jobs.out_of_memory_text(start_jobs.FIT, 0.0) == (
        "The graphics card ran out of memory while the image model filled the sides. Choose Blurred sides instead.")
    # W51: too small only below the offloaded need (3.9 + 1.5 GiB since W61's larger peak; 5.2 before)
    assert stills.card_too_small(4.0) and stills.card_too_small(5.39) and not stills.card_too_small(5.4)
    assert not stills.card_too_small(8.0) and not stills.card_too_small(12.0)
    assert not stills.card_too_small(16.0) and not stills.card_too_small(22.1)
    assert not stills.card_too_small(None) and not stills.card_too_small(31.84)


def test_an_opening_edit_starts_from_the_scene_to_be_and_a_literal_anchor_takes_no_keyframe(krig: KeyframeRig) -> None:
    rt = krig.runtime
    made = _edit(rt, "start", "she stands up", opening=True, image=krig.image)
    assert (made["width"], made["height"]) == SIZE
    with pytest.raises(SubmissionRejected, match="opening action"):
        rt.submit_seed(krig.image, None, keyframe=made["id"])  # image only: nothing renders
    opening = krig.published(rt.submit_seed(krig.image, SEED, keyframe=made["id"]))
    request = krig.request(opening.revision)
    assert request.mode == "seeded_opening" and request.end_guide is not None
    assert request.end_guide.frame_idx == request.frames - 1 and len(request.conditioning) == 2
    assert opening.recipe[RECORD_KEY]["guided"] is True and opening.keyframe["source"] == "edit"
    assert krig.director.keyframes[0][0] == SEED and krig.director.keyframes[0][1] is not None
    with pytest.raises(SubmissionRejected, match="no previous segment"):
        rt.start_keyframe_edit("last", "x", opening=True, image=krig.image)


# --- (b) Generate, (d) a frame and the preview ------------------------------------------------------------------------


class FakeStartImages:
    """The starting images' job runner (``imagegen/start_jobs.py``): ``take`` hands a made picture over."""

    def __init__(self, picture: Path) -> None:
        self.picture = picture
        self.taken: list[tuple[str, tuple[int, int]]] = []
        self.discarded: list[str] = []
        self.running = False

    def take(self, job_id: str, size: tuple[int, int]):  # noqa: ANN201
        self.taken.append((job_id, size))
        return self.picture, {"mode": "generate", "text": "she stands by the window", "seed": 7, "model": {"id": "k"}}

    def discard(self, job_id: str) -> None:
        self.discarded.append(job_id)

    def view(self) -> dict:
        return {"modes": [{"id": "generate", "available": True, "note": None}]}

    def close(self) -> None:
        pass


def test_generate_keeps_its_picture_in_its_place_when_it_is_made(krig: KeyframeRig) -> None:
    """W86 changed this test on purpose: a Generate picture made for an end picture is kept by its job when it is made
    (``keep_generated``), as an edit's result is; the route that took it from the runner at Use is gone."""
    rt = krig.runtime
    first = _scene(krig)
    rt.start_images = FakeStartImages(_picture(krig.images / "made.png", SIZE))
    record = {"mode": "generate", "text": "she stands by the window", "seed": 7, "model": {"id": "k"}}
    view = rt.keep_generated(krig.images / "made.png", record, SIZE, opening=False, epoch=first.epoch)
    assert view["source"] == "generate" and view["made"]["text"] == "she stands by the window"
    assert rt.end_picture_view("scene")["result"]["id"] == view["id"]  # its result not used yet
    assert rt.keyframes_view()["generate"]["available"] is True


def test_a_frame_of_a_published_segment_becomes_the_keyframe(krig: KeyframeRig) -> None:
    rt = krig.runtime
    opening = _scene(krig)
    view = rt.keyframe_from_frame(opening.result.bundle_id, 17)
    assert view["source"] == "frame" and view["made"] == {"segment": opening.result.bundle_id, "frame": 17}
    assert krig.media.frames[-1] == (krig.media.published_root / opening.result.bundle_id / "action.mp4", 17)
    with pytest.raises(SubmissionRejected, match="not a published segment of this scene"):
        rt.keyframe_from_frame("e0009-r000009-action", 0)
    with pytest.raises(SubmissionRejected, match="whole number"):
        rt.keyframe_from_frame(opening.result.bundle_id, -1)


def test_a_preview_renders_the_action_unpublished_and_goes_when_the_direction_is_sent(krig: KeyframeRig) -> None:
    rt = krig.runtime
    opening = _scene(krig)
    before = len(rt.snapshot().records)
    job = rt.start_keyframe_preview("she stands up")
    done = rt.wait_keyframe_job(job["id"], TIMEOUT)
    assert done["state"] == "done", done
    preview = done["result"]
    request = krig.renderer.requests[-1]
    assert request.job_id == f"preview-{preview['id']}" and request.mode == "continuation"
    assert request.end_guide is None and request.prompt == "She she stands up."  # the director's prompt, unheld
    assert request.conditioning[0].path == os.path.realpath(rt.snapshot().head_anchor.path)  # the real start
    assert request.prefix is not None and request.output_frames == recipe.SEGMENT_FRAMES  # the segment's length
    assert (request.width, request.height) == SIZE and preview["frames"] == request.output_frames
    assert len(rt.snapshot().records) == before and rt.snapshot().head_revision == opening.revision  # never published
    video = krig.keyframes_root / "previews" / preview["id"] / kf.PREVIEW_FILE
    assert video.is_file() and rt.preview_file(preview["id"]) == video
    view = rt.keyframe_from_preview(preview["id"], 200)
    assert view["source"] == "preview-frame" and view["made"]["frame"] == 200 and krig.media.frames[-1] == (video, 200)
    record = krig.published(rt.submit_instruction("she stands up", keyframe=view["id"]))
    assert not video.exists() and rt.preview_file(preview["id"]) is None  # sent: the preview goes
    assert record.recipe[RECORD_KEY]["source"] == "preview-frame" and krig.renderer.overlaps == 0
    gone = rt.start_keyframe_preview("she sits")  # discarded: it goes too
    rt.wait_keyframe_job(gone["id"], TIMEOUT)
    pid = rt.keyframe_job(gone["id"])["result"]["id"]
    assert rt.discard_preview(pid) is True and not (krig.keyframes_root / "previews" / pid).exists()


# --- the interactions: split parts, redos ------------------------------------------------------------------------


def test_a_redo_keeps_its_takes_keyframe(krig: KeyframeRig) -> None:
    rt = krig.runtime
    _scene(krig)
    view = rt.keyframe_from_upload(krig.real)
    take = krig.published(rt.submit_instruction("stands up", keyframe=view["id"]))
    redo = krig.published(rt.submit_redo(take.revision, "stands up slower"))  # the latest segment: guided again
    request = krig.request(redo.revision)
    assert request.end_guide is not None and _sha(Path(request.end_guide.path)) == view["sha256"]
    assert redo.keyframe["from_job"] == take.job_id and redo.recipe[RECORD_KEY]["guided"] is True
    assert redo.keyframe["file"] == f"keyframes/{take.job_id}/keyframe.png"
    # A body redo's pinned end already ends on the keyframe: recorded and kept, never guided twice. The plan binds the
    # keyframe into a folder of a job id the runtime does not know: the redo's reclaimer run (W46b: on scene-gc, its
    # keyframe collector after it) must have ended first, or it may remove that folder while the plan writes into it.
    assert rt.wait_reclaimed()
    body_job = SimpleNamespace(job_id="e0001-r000099-action", keyframe=redo.keyframe, profile=take.render_profile,
                               redo=SimpleNamespace(mode=RedoMode.BODY))  # fmt: skip
    path, rec = rt._keyframe_plan(body_job)  # noqa: SLF001 - the plan is the contract under test
    assert path is None and rec["guided"] is False and rec["reason"] == PINNED and rec["bound"] is True
    assert (krig.keyframes_root / "e0001-r000099-action" / kf.FILE).is_file()


# --- lifetimes: drafts, the segment's keyframe, previews, the work folders --------------------------------------------


def test_keyframes_live_as_long_as_their_direction_and_their_segment(krig: KeyframeRig) -> None:
    """W86 (ADR 0033) changed this test on purpose: a picture made is kept in its place (the scene's end-picture place)
    until the user replaces or removes it, never "while the page holds it"; a new scene lets no picture go."""
    rt = krig.runtime
    _scene(krig)
    replaced = rt.keyframe_from_upload(krig.real)
    sent = rt.keyframe_from_upload(krig.real)  # Change: the picture it replaces goes (the user cleared it)
    rt.collect_media("timer")
    drafts = krig.keyframes_root / "drafts"
    assert sorted(p.name for p in drafts.iterdir()) == [sent["id"]] and rt.end_picture_view("scene")["keyframe"]["id"] == sent["id"]
    gate = threading.Event()
    krig.renderer.gates["continuation"] = gate
    revision = rt.submit_instruction("stands up", keyframe=sent["id"])
    assert rt.end_picture_view("scene")["keyframe"] is None  # sending empties the place: its record holds it now
    deadline = time.monotonic() + TIMEOUT
    while not any(r.revision == revision for r in krig.renderer.requests):  # its render runs (held by the gate)
        assert time.monotonic() < deadline
        threading.Event().wait(0.01)
    assert rt.discard_keyframe(sent["id"]) is False  # a direction names it: kept
    rt.collect_media("timer")
    assert (drafts / sent["id"]).is_dir() and (krig.keyframes_root / f"e0001-r{revision:06d}-action").is_dir()
    gate.set()
    record = krig.published(revision)
    rt.collect_media("timer")
    assert not (drafts / sent["id"]).exists() and not (drafts / replaced["id"]).exists()  # the segment's copy holds it
    job_dir = krig.keyframes_root / record.job_id
    assert (job_dir / kf.FILE).is_file() and (job_dir / kf.RECORD).is_file()
    assert json.loads((job_dir / kf.RECORD).read_text(encoding="utf-8"))["job_id"] == record.job_id
    rt.delete("segment", epoch=record.epoch, slot=record.revision)  # its media goes: so does its keyframe
    rt.collect_media("timer")
    assert not job_dir.exists()
    # A new scene lets no picture go: one made and not sent stays in the scene's place.
    unsent = rt.keyframe_from_upload(krig.real)
    krig.published(rt.submit_seed(krig.image, SEED))
    rt.collect_media("timer")
    assert (drafts / unsent["id"]).is_dir()


def test_delete_history_removes_every_keyframe(krig: KeyframeRig) -> None:
    rt = krig.runtime
    _scene(krig)
    sent = rt.keyframe_from_upload(krig.real)
    record = krig.published(rt.submit_instruction("stands up", keyframe=sent["id"]))
    rt.keyframe_from_upload(krig.real)  # one more the page still holds
    assert (krig.keyframes_root / record.job_id / kf.FILE).is_file()
    rt.delete_history()
    rt.collect_media("timer")
    left = [p for p in krig.keyframes_root.rglob("*") if p.is_file()]
    assert left == []  # the segments' copies with their bundles, the drafts with the scene that ended


def test_the_collector_never_removes_an_in_flight_image_jobs_work_folder(krig: KeyframeRig) -> None:
    """W40 found ``HoldStills.prune`` deleting an in-flight klein folder under ``media\\holds`` (the product's klein
    preload put its work folder there, and the collector took it for a dead job's). Edits and loads now work under
    ``keyframes\\work``, registered in flight: a collector run in the middle of one leaves its folder alone."""
    rt = krig.runtime
    _scene(krig)
    seen: list[bool] = []
    make = krig.stills.make

    def collect_mid_job(job, *, keep_resident, exclusive=False):  # noqa: ANN001, ANN202
        job.work_dir.mkdir(parents=True, exist_ok=True)
        (job.work_dir / "events.jsonl").write_text("{}\n", encoding="utf-8")
        rt.collect_media("timer")  # the GC timer fires while klein works
        seen.append((job.work_dir / "events.jsonl").is_file())
        return make(job, keep_resident=keep_resident, exclusive=exclusive)

    krig.stills.make = collect_mid_job
    _edit(rt, "last")
    assert seen == [True]
    # The klein preload too (its folder was under media\holds before W41).
    loads: list[bool] = []

    def preload(width, height, work_dir):  # noqa: ANN001, ANN202
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "events.jsonl").write_text("{}\n", encoding="utf-8")
        rt.collect_media("timer")
        loads.append((work_dir / "events.jsonl").is_file() and work_dir.parent.name == kf.WORK)
        return stills.StillOutcome(None, stills.RESIDENT, None, 1.0, 1.0, {"id": "klein"}, {})

    krig.stills.preload = preload
    krig.renderer.serving = lambda: "ltx@x"
    rt._gpu._prepare_still(768, 448, "test")  # noqa: SLF001 - the lane's preload step (W46a: the GPU owner's)
    assert loads == [True]
    leftover = krig.keyframes_root / "work" / "w_dead00000000"  # a crash mid-job: removed at the next run
    leftover.mkdir(parents=True)
    rt.collect_media("timer")
    assert not leftover.exists()


def test_a_waiting_directions_keyframe_survives_a_restart(tmp_path: Path) -> None:
    rig = KeyframeRig(tmp_path, persistent=True)
    rt = rig.start()
    rig.published(rt.submit_seed(rig.image, SEED))
    view = rt.keyframe_from_upload(rig.real)
    revision = rig.published(rt.submit_instruction("stands up", keyframe=view["id"])).revision
    rt.close()
    store = SqliteSceneStore.open(rig.db, MediaRoots.of(rig.media))
    try:
        record = store.load_record(revision)
        assert store.schema_version() == SCHEMA_VERSION == 27
        assert record.keyframe["draft"] == view["id"] and record.recipe[RECORD_KEY]["guided"] is True
    finally:
        store.close()
    rt = rig.start()  # a launch: the published direction's draft goes; its segment's copy stays
    try:
        assert not (rig.keyframes_root / "drafts" / view["id"]).exists()
        assert (rig.keyframes_root / record.job_id / kf.FILE).is_file()
    finally:
        rt.close()


# --- the store: drafts, ids, the job folder ------------------------------------------------------------------------------


def test_the_keyframe_files_refuse_paths_outside_their_folder_and_bind_verified_copies(tmp_path: Path) -> None:
    files = kf.KeyframeFiles(tmp_path / "media")
    record = files.store_draft(_picture(tmp_path / "p.png"), 768, 448, {"x": 1}, source=kf.UPLOAD)
    assert kf.is_draft_id(record["id"]) and files.draft(record["id"])["sha256"] == record["sha256"]
    for bad in ("../x.png", "uploads/upload_1.png", "keyframes/../uploads/x.png", None):
        with pytest.raises(kf.KeyframeMissing):
            files.path(bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        files.store_draft(tmp_path / "p.png", 768, 448, {}, source="hold")
    path, sha = files.bind("e0001-r000002-action", record)
    assert sha == record["sha256"] and path.name == kf.FILE and files.job_file("e0001-r000002-action") is not None
    assert files.prune_jobs({"e0001-r000002-action"}) == []
    assert files.prune_jobs(set()) == ["e0001-r000002-action"]  # no bundle, no staging, not live
    with pytest.raises(kf.KeyframeMissing):
        files.bind("e0001-r000003-action", {**record, "sha256": "0" * 64})


# --- the API --------------------------------------------------------------------------------------------------------------


def _png(size=(1200, 800), color=(30, 60, 90)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, "PNG")
    return buf.getvalue()


def test_the_api_sets_sends_shows_and_lets_go_of_keyframes(tmp_path: Path) -> None:
    from .test_api import BASE, Rig, _jpeg, _seed

    class ApiRig(Rig):
        def factory(self, settings):  # noqa: ANN001, ANN202
            runtime = super().factory(settings)
            runtime.stills = FakeStills()
            return runtime

    rig = ApiRig(tmp_path)
    rig.director = KeyframeDirector()
    with TestClient(rig.app(web_dist=rig.settings.repo_root / "no-dist"), base_url=BASE) as c:
        assert c.get("/").status_code == 200
        assert c.get("/api/keyframes").json()["edit"]["available"] is True
        assert "hold" not in c.get("/api/state").json()  # Preserve styling's switch is gone
        assert c.put("/api/scene/hold", json={"enabled": True}).status_code in (404, 405)
        # The opening: an uploaded keyframe for the scene about to start, sent with the action.
        up = c.post("/api/keyframes/upload", files={"image": ("k.png", _png(), "image/png"), "opening": (None, "true")})
        assert up.status_code == 200, up.text
        k0 = up.json()
        assert c.get(k0["url"]).status_code == 200
        seeded = c.post("/api/seed", files={"image": ("photo.jpg", _jpeg(), "image/jpeg")},
                        data={"seed_prompt": SEED, "keyframe": k0["id"]})  # fmt: skip
        assert seeded.status_code == 202, seeded.text
        opening = rig.wait_published(seeded.json()["revision"])
        assert opening.recipe[RECORD_KEY]["guided"] is True
        view = next(r for r in c.get("/api/state").json()["revisions"] if r["revision"] == opening.revision)
        assert view["keyframe"]["source"] == "upload" and view["keyframe"]["guided"] is True
        assert "path" not in json.dumps(view["keyframe"]) and c.get(view["keyframe"]["url"]).status_code == 200
        # A continuation's keyframe from an edit (a job to poll), sent with the words.
        job = c.post("/api/keyframes/edit", files={"base": (None, "last"), "description": (None, "she stands")})
        assert job.status_code == 202, job.text
        polled = rig.runtime.wait_keyframe_job(job.json()["id"], TIMEOUT)
        assert c.get(f"/api/keyframes/jobs/{job.json()['id']}").json()["state"] == polled["state"] == "done"
        k1 = polled["result"]
        sent = c.post("/api/scene", json={"instruction": "she stands up", "keyframe": k1["id"]})
        assert sent.status_code == 202 and sent.json()["keyframe"] == k1["id"], sent.text
        assert rig.wait_published(sent.json()["revision"]).recipe[RECORD_KEY]["source"] == "edit"
        # A frame of a segment, then let go.
        bundle = opening.result.bundle_id
        framed = c.post("/api/keyframes/frame", json={"bundle_id": bundle, "frame": 3})
        assert framed.status_code in (200, 409), framed.text  # this rig's media takes no frames: plainly refused
        if framed.status_code == 409:
            assert "frames cannot be taken" in framed.json()["detail"]
        # W86 changed this on purpose: the place keeps an upload (no route deletes a picture); Remove clears it.
        k2 = c.post("/api/keyframes/upload", files={"image": ("k.png", _png(), "image/png")}).json()
        assert c.get("/api/keyframes/place", params={"scope": "scene"}).json()["keyframe"]["id"] == k2["id"]
        removed = c.put("/api/keyframes/place", json={"scope": "scene", "keyframe": None})
        assert removed.status_code == 200 and removed.json()["keyframe"] is None, removed.text
        assert c.get(k2["url"]).status_code == 404
        # Plain refusals.
        assert c.post("/api/scene", json={"instruction": "x", "keyframe": "../etc"}).status_code == 422
        assert c.post("/api/scene", json={"instruction": "x", "hold": True}).status_code == 422
        assert c.post("/api/keyframes/edit", files={"base": (None, "elsewhere"), "description": (None, "x")}).status_code == 409
        assert c.post("/api/keyframes/frame", json={"frame": 1}).status_code == 422
        assert c.get("/api/keyframes/jobs/nope").status_code == 404
        bad = c.post("/api/seed", files={"image": ("p.jpg", _jpeg(), "image/jpeg")}, data={"keyframe": "nope"})
        assert bad.status_code == 422
        assert _seed(c).status_code == 202  # no keyframe: as before
