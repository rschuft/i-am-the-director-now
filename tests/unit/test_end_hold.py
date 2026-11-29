"""The end-frame hold (post-S13 H1): switches, reference re-base, release reasons, the guide item, storage, klein.

The runtime tests drive the real coordinator and :class:`SceneRuntime` with the fake director/renderer/media of
``test_scene_runtime`` plus a fake end-still maker (no GPU, no image model). Waits use the runtime's own signal.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import queue
import sqlite3
import threading
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

import i_am_the_director_now.domain.end_hold as end_hold
import i_am_the_director_now.domain.runtime as runtime_mod
from i_am_the_director_now.domain.runtime import SceneRuntime, SubmissionRejected
from i_am_the_director_now.domain.types import JobSpec, Phase, RenderProfile, RevisionKind, UploadRef
from i_am_the_director_now.imagegen import detect
from i_am_the_director_now.imagegen import still as stills
from i_am_the_director_now.inference import recipe
from i_am_the_director_now.inference.protocol import (
    Conditioning,
    MotionPrefix,
    ProtocolError,
    ReferenceAdapterRef,
    ReferenceInput,
    RenderRequest,
    decode_server_message,
    encode,
)
from i_am_the_director_now.media.hold_stills import RECORD_FILE, STILL_FILE, HoldStills
from i_am_the_director_now.persistence.migrations import SCHEMA_VERSION
from i_am_the_director_now.persistence.store import MediaRoots, SqliteSceneStore
from i_am_the_director_now.settings import Settings
from i_am_the_director_now.steering.director import Director, EndStateResult
from i_am_the_director_now.steering.llama_server import ChatReply
from i_am_the_director_now.steering.prompt_loader import PromptLoader
from i_am_the_director_now.steering.prompts import SPECS, PromptCatalog

from .schema_undo import UNDO_V24, UNDO_V23, UNDO_V22, UNDO_V21, UNDO_V20, UNDO_V19, UNDO_V18, UNDO_V13, UNDO_V14, UNDO_V15, UNDO_V16, UNDO_V17
from .test_scene_runtime import GPU, PNG_MAGIC, SEED, TIMEOUT, FakeDirector, FakeMedia, FakeRenderer

REPO = Path(__file__).resolve().parents[2]
END_STATE = "she rests both hands on the table and smiles at the camera"


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# --- fakes -------------------------------------------------------------------------------------------------------


class HoldDirector(FakeDirector):
    """The fake director, with a prompt the end state reads (the real one writes the whole LTX prompt), and end
    states."""

    def __init__(self) -> None:
        super().__init__()
        self.end_states: list[tuple[Path, str]] = []
        self.families: list[str | None] = []
        self.sentence: str | None = END_STATE
        self.failure = "guard: markup"
        self.fallback = False

    def _result(self, mode, text, image, anchor, epoch, ctx_rev, sha):  # noqa: ANN001, ANN202
        result = super()._result(mode, text, image, anchor, epoch, ctx_rev, sha)
        if self.fallback:
            return dataclasses.replace(result, enhanced=False, failure_reason="timeout", prompt=text)
        return dataclasses.replace(result, prompt=f"She {text}.")

    def end_state(self, image: Path, action: str, family: str | None = None) -> EndStateResult:
        self.end_states.append((Path(image), action))
        self.families.append(family)
        if self.sentence is None:
            return EndStateResult(None, self.failure, 3.0, self.bundle_id, "f" * 64)
        return EndStateResult(self.sentence, None, 3.0, self.bundle_id, "f" * 64)


class FakeStills:
    """The end-still maker's port: records each job, writes a real PNG edit."""

    def __init__(self, *, model: bool = True) -> None:
        self.jobs: list[tuple[stills.StillJob, bool]] = []
        self.released: list[str] = []
        self.has_model = model
        self.raise_: Exception | None = None

    def model(self):  # noqa: ANN201
        if not self.has_model:
            return None, stills.ONLY_QWEN
        return detect.ImageModel("klein", stills.FAMILY, detect.DIFFUSERS, "x", "x", "Flux2KleinPipeline", None, 1, "t"), "ok"

    def make(self, job: stills.StillJob, *, keep_resident: bool) -> stills.StillOutcome:
        self.jobs.append((job, keep_resident))
        if self.raise_ is not None:
            raise self.raise_
        job.work_dir.mkdir(parents=True, exist_ok=True)
        out = job.work_dir / "edit.png"
        w, h = stills.edit_size(job.width, job.height)
        Image.new("RGB", (w, h), (40, 80, 120)).save(out)
        return stills.StillOutcome(out, stills.RESIDENT if keep_resident else stills.UNLOAD, 1.7, 0.0, 1.8,
                                   {"id": "klein"}, {"host_avail_gib": 20.0})  # fmt: skip

    def release(self, reason: str) -> None:
        self.released.append(reason)

    def view(self) -> dict:
        return {"available": self.has_model, "note": "klein", "model": None, "resident": False, "last": None}


class HoldRig:
    def __init__(self, root: Path, *, persistent: bool = False, stills_: FakeStills | None = None) -> None:
        self.root = root
        self.images = root / "images"
        self.images.mkdir(parents=True, exist_ok=True)
        self.image = self.images / "table.png"
        self.image.write_bytes(PNG_MAGIC + b"pixels of table")
        self.media = FakeMedia(root / "media")
        self.renderer = FakeRenderer()
        self.director = HoldDirector()
        self.stills = stills_ if stills_ is not None else FakeStills()
        self.db = root / "data" / "state.sqlite3" if persistent else None
        self.runtime: SceneRuntime | None = None

    def start(self) -> SceneRuntime:
        store = None if self.db is None else SqliteSceneStore.open(self.db, MediaRoots.of(self.media))
        self.runtime = SceneRuntime(director=self.director, renderer=self.renderer, media=self.media, gpu_bundle_id=GPU,
                                    store=store, stills=self.stills, fixed_length=recipe.SEGMENT_FRAMES)  # fmt: skip
        return self.runtime

    def published(self, revision: int):  # noqa: ANN201
        record = self.runtime.wait_for_revision(revision, TIMEOUT)
        assert record.status is Phase.PUBLISHED, record
        return record

    def request(self, revision: int) -> RenderRequest:
        return next(r for r in self.renderer.requests if r.revision == revision)


@pytest.fixture
def hrig(tmp_path):  # noqa: ANN001, ANN201
    rig = HoldRig(tmp_path)
    rig.start()
    yield rig
    rig.runtime.close()
    assert rig.runtime.faults == []


def _hold(record) -> dict:  # noqa: ANN001
    return record.recipe[end_hold.RECORD_KEY]


# --- the reference re-base rule (pure) --------------------------------------------------------------------------


START = ("C:\\m\\uploads\\upload_1.png", "a" * 64)
ANCHOR = ("C:\\m\\published\\e1-r3\\anchor.png", "b" * 64)


def _ref(**kw):  # noqa: ANN003, ANN202
    args = {"opening": False, "starting": START, "anchor": ANCHOR, "previous_kind": "continuation",
            "previous_revision": 3, "previous_hold": None}  # fmt: skip
    args.update(kw)
    return end_hold.reference_for(**args)


def test_the_reference_is_the_starting_image_until_a_segment_renders_unheld() -> None:
    assert _ref(opening=True, anchor=None).to_json()["source"] == end_hold.SOURCE_START
    assert _ref(previous_kind="literal_anchor").path == START[0]  # an image-only scene's A0 is the upload
    held = {"held": True, "reference": {"path": START[0], "sha256": START[1], "source": "start", "revision": None}}
    kept = _ref(previous_hold=held)
    assert (kept.path, kept.source) == (START[0], end_hold.SOURCE_START)
    # The previous segment rendered unheld (toggled off or released): its committed anchor is the new reference.
    for unheld in ({"held": False, "reason": end_hold.NOT_HELD}, {"held": False, "reason": end_hold.MEMORY}, None):
        rebased = _ref(previous_hold=unheld)
        assert (rebased.path, rebased.sha256, rebased.source, rebased.revision) == (*ANCHOR, end_hold.SOURCE_ANCHOR, 3)
    # Later held segments keep the re-based reference (carried by the held record), never an image-model output.
    carried = _ref(previous_hold={"held": True, "reference": rebased.to_json(), "still": {"path": "C:\\x\\end.png"}})
    assert (carried.path, carried.source, carried.revision) == (ANCHOR[0], end_hold.SOURCE_ANCHOR, 3)
    assert _ref(previous_revision=None, previous_kind=None).path == START[0]
    assert _ref(opening=True, starting=None) is None


def test_the_end_state_must_not_name_a_garment_the_direction_does_not_change() -> None:
    assert end_hold.garment_conflict("she smiles with her hood up", "she smiles at the camera") == "hood"
    assert end_hold.garment_conflict("she has pulled her hood down", "she pulls her hood down") is None
    assert end_hold.garment_conflict("he takes off his glasses and smiles", "he removes his glasses") is None
    assert end_hold.garment_conflict("she watches the camera, hands on the table", "she looks up") is None
    assert end_hold.garment_conflict("her jackets are on the chair", "she sits") == "jacket"
    assert end_hold.end_state_clause("  She smiles at the camera. ") == "she smiles at the camera"


# --- the runtime: held, unheld, re-base ---------------------------------------------------------------------------


def test_a_held_scene_guides_each_render_and_an_unheld_direction_re_bases_the_reference(hrig: HoldRig) -> None:
    rt = hrig.runtime
    opening = hrig.published(rt.submit_seed(hrig.image, SEED, hold=True))
    upload = rt.snapshot().preview
    first = hrig.request(opening.revision)
    guide = first.end_guide
    assert guide is not None and guide == first.conditioning[-1] and len(first.conditioning) == 2
    assert (guide.binding, guide.frame_idx, guide.strength) == ("guide", recipe.OPENING_RENDER_FRAMES - 1, 1.0)
    rec = _hold(opening)
    assert rec["held"] is True and rec["requested"] is True and rec["toggle"] is True and rec["reason"] is None
    assert rec["reference"]["source"] == "start" and rec["reference"]["sha256"] == upload.sha256
    assert rec["end_state"] == END_STATE and rec["still"]["residency"] == stills.RESIDENT
    assert Path(guide.path) == Path(rec["still"]["path"]) and _sha(Path(guide.path)) == rec["still"]["sha256"]
    folder = hrig.media.uploads_root.parent / "holds" / first.job_id
    assert Path(guide.path).parent == folder.resolve() and (folder / RECORD_FILE).is_file()
    assert not (folder / "work").exists()  # the raw edit and the job files are not kept
    with Image.open(guide.path) as img:
        assert img.size == (first.width, first.height)  # normalized like an upload to the scene's size
    assert json.loads((folder / RECORD_FILE).read_text(encoding="utf-8"))["end_state"] == END_STATE
    job, keep = hrig.stills.jobs[0]
    assert job.reference == os.path.realpath(upload.path) and keep is True and job.seed == first.seed
    assert job.clause == END_STATE  # lower-case start, no period: the edit prompt's clause
    assert hrig.director.end_states[0] == (Path(os.path.realpath(upload.path)), f"She {SEED}.")
    assert hrig.director.families == [stills.FAMILY]  # the detected image model's family picks its guide (PE)
    assert "end_state_guides" not in rec  # no guides composed: the record is the pre-PE one
    # The canonical anchor is untouched: the bundle's anchor is the packaged last frame, never the still.
    assert opening.result.next_anchor_sha256 != rec["still"]["sha256"]

    second = hrig.published(rt.submit_instruction("pours the wine"))  # follows the scene's switch
    assert second.hold_requested is None and _hold(second)["held"] is True
    assert _hold(second)["reference"]["source"] == "start"
    cont = hrig.request(second.revision)
    assert cont.end_guide.frame_idx == cont.frames - 1 and cont.reference is not None  # the D5c guide stays

    # Post-S13 P2: a held render reports its two steps as progress phases before the render itself.
    held_phases = [e.data.get("phase") for e in rt.events_after(0)
                   if e.kind == "job.progress" and e.revision == second.revision]  # fmt: skip
    assert held_phases[:2] == [runtime_mod.END_STATE_PHASE, runtime_mod.END_STILL_PHASE]

    unheld = hrig.published(rt.submit_instruction("stands up", hold=False))
    assert unheld.hold_requested is False and _hold(unheld)["held"] is False
    unheld_phases = [e.data.get("phase") for e in rt.events_after(0)
                   if e.kind == "job.progress" and e.revision == unheld.revision]  # fmt: skip
    assert runtime_mod.END_STATE_PHASE not in unheld_phases and runtime_mod.END_STILL_PHASE not in unheld_phases
    assert _hold(unheld)["reason"] == end_hold.NOT_HELD and hrig.request(unheld.revision).end_guide is None

    rebased = hrig.published(rt.submit_instruction("waves", hold=True))
    ref = _hold(rebased)["reference"]
    assert (ref["source"], ref["revision"], ref["sha256"]) == ("anchor", unheld.revision, unheld.result.next_anchor_sha256)
    assert hrig.stills.jobs[-1][0].reference == ref["path"]
    later = hrig.published(rt.submit_instruction("sits down again"))
    assert _hold(later)["reference"]["revision"] == unheld.revision  # carried forward, not the held still
    assert len(hrig.stills.jobs) == 4 and hrig.renderer.overlaps == 0


def test_every_release_reason_renders_unheld_and_is_recorded(tmp_path) -> None:
    def run(rig: HoldRig, *, direct: bool = False, instruction: str = "pours the wine") -> tuple:
        rt = rig.runtime
        if rt.snapshot().epoch == 0:
            hrig_open = rig.published(rt.submit_seed(rig.image, SEED, hold=False))
            assert _hold(hrig_open)["reason"] == end_hold.NOT_HELD and rig.request(hrig_open.revision).end_guide is None
        record = rig.published(rt.submit_instruction(instruction, direct=direct, hold=True))
        return _hold(record), rig.request(record.revision)

    rig = HoldRig(tmp_path / "a")
    rig.start()
    try:
        rec, req = run(rig, direct=True)
        assert rec["reason"] == end_hold.DIRECT_PROMPT and req.end_guide is None
        rig.director.sentence = None
        rec, req = run(rig)
        assert rec["reason"] == end_hold.NO_END_STATE and rec["detail"] == "guard: markup" and req.end_guide is None
        rig.director.sentence = "she smiles with her hood up"
        rec, req = run(rig)
        assert rec["reason"] == end_hold.NO_END_STATE and "hood" in rec["detail"] and req.end_guide is None
        rig.director.sentence = END_STATE
        rig.stills.raise_ = stills.StillUnavailable(end_hold.MEMORY, "host RAM: 9.0 GiB available, 17.0 GiB needed")
        rec, req = run(rig)
        assert rec["reason"] == end_hold.MEMORY and "host RAM" in rec["detail"] and req.end_guide is None
        rig.stills.raise_ = stills.StillFailed("the image model stopped (exit 1)")
        rec, req = run(rig)
        assert rec["reason"] == end_hold.STILL_FAILED and req.end_guide is None
        assert not (rig.media.uploads_root.parent / "holds" / req.job_id).exists()  # nothing left of a failed still
        rig.stills.raise_ = None
        rig.stills.has_model = False
        rec, req = run(rig)
        assert rec["reason"] == end_hold.NO_IMAGE_MODEL and rec["detail"] == stills.ONLY_QWEN and req.end_guide is None
        for rec_reason in end_hold.REASONS:
            assert end_hold.REASONS[rec_reason].startswith("Styling not preserved")
    finally:
        rig.runtime.close()
    fallback = HoldRig(tmp_path / "b")
    fallback.director.fallback = True
    fallback.start()
    try:
        rec, req = run(fallback)
        assert rec["reason"] == end_hold.DIRECTOR_FALLBACK and req.end_guide is None
    finally:
        fallback.runtime.close()
    none = HoldRig(tmp_path / "c")
    none.start()
    none.runtime.stills = None
    try:
        rec, req = run(none)
        assert rec["reason"] == end_hold.NO_IMAGE_MODEL and req.end_guide is None
    finally:
        none.runtime.close()
    # Post-S13 W1e: a scene whose description counts nobody never asks for a person's end pose.
    empty = HoldRig(tmp_path / "d")
    real_result = empty.director._result
    empty.director._result = lambda *a: dataclasses.replace(real_result(*a), appearance="An empty room.",
                                                            appearance_people=0)  # fmt: skip
    empty.start()
    try:
        rec, req = run(empty)
        assert rec["reason"] == end_hold.NO_PERSON and req.end_guide is None and rec["reason_text"]
        assert empty.director.end_states == [] and empty.stills.jobs == []
    finally:
        empty.runtime.close()
    counted = HoldRig(tmp_path / "e")  # a scene of one person holds as before
    real_one = counted.director._result
    counted.director._result = lambda *a: dataclasses.replace(real_one(*a), appearance="A man.", appearance_people=1)
    counted.start()
    try:
        rec, req = run(counted)
        assert rec["held"] and req.end_guide is not None
    finally:
        counted.runtime.close()


def test_identity_hold_releases_the_end_frame_hold(hrig: HoldRig) -> None:
    rt = hrig.runtime
    opening = hrig.published(rt.submit_seed(hrig.image, SEED, hold=True))
    upload = rt.snapshot().preview
    rt._directions[99] = hrig.director._result("continuation", "waves", hrig.image, None, 1, None, "p")
    job = JobSpec("e0001-r000099-action", opening.epoch, 99, RevisionKind.CONTINUATION, "continuation", "p",
                  hrig.image.as_posix(), _sha(hrig.image), opening.result.next_anchor_id, 7, GPU,
                  RenderProfile(768, 448, 24, 288), starting_image=UploadRef(upload.path, upload.sha256),
                  hold_requested=True)  # fmt: skip
    still, rec = rt._end_hold_plan(job, identity_active=True)
    assert still is None and rec["reason"] == end_hold.IDENTITY_HOLD and rec["requested"] is True
    still, rec = rt._end_hold_plan(dataclasses.replace(job, hold_requested=False), identity_active=False)
    assert still is None and rec["reason"] == end_hold.NOT_HELD


def test_the_image_model_is_released_when_the_scene_ends_holds_go_off_or_the_gpu_is_needed(hrig: HoldRig) -> None:
    rt = hrig.runtime
    hrig.published(rt.submit_seed(hrig.image, SEED, hold=True))
    rt.set_scene_hold(False)
    assert hrig.stills.released[-1] == "holds were switched off"
    rt.submit_seed(hrig.image, None)
    assert hrig.stills.released[-1].startswith("the scene ended")
    rt.stop_renderer()
    assert "paused" in hrig.stills.released[-1]


# --- switches persist -------------------------------------------------------------------------------------------


def test_the_scene_switch_and_the_direction_toggle_persist_across_a_restart(tmp_path) -> None:
    rig = HoldRig(tmp_path, persistent=True)
    rt = rig.start()
    with pytest.raises(SubmissionRejected):
        rt.set_scene_hold(True)  # no scene yet
    assert rt.hold_view()["enabled"] is end_hold.SCENE_DEFAULT is False
    opening = rig.published(rt.submit_seed(rig.image, SEED))  # off by default
    assert _hold(opening)["held"] is False and opening.hold_requested is False
    assert rt.set_scene_hold(True)["enabled"] is True
    off = rig.published(rt.submit_instruction("pours the wine", hold=False))
    with pytest.raises(SubmissionRejected):
        rt.submit_instruction("waves", hold="yes")  # type: ignore[arg-type]
    epoch = rt.snapshot().epoch
    rt.close()
    rt = rig.start()
    try:
        assert rt.hold_view()["enabled"] is True and rt.store.session(epoch).hold is True
        assert rt.store_record(off.revision).hold_requested is False
        assert rt.store_record(opening.revision).hold_requested is False
        held = rig.published(rt.submit_instruction("waves"))
        assert rt.store_record(held.revision).hold_requested is None and _hold(held)["held"] is True
        assert _hold(held)["reference"]["revision"] == off.revision  # the re-base survives a restart
        new_scene = rig.published(rt.submit_seed(rig.image, SEED, hold=False))
        assert rt.hold_view()["enabled"] is False and rt.store.session(new_scene.epoch).hold is False
    finally:
        rt.close()


def test_migration_13_adds_the_hold_columns_and_earlier_scenes_are_off(tmp_path) -> None:
    rig = HoldRig(tmp_path, persistent=True)
    rt = rig.start()
    opening = rig.published(rt.submit_seed(rig.image, SEED, hold=True))
    rt.close()
    assert SCHEMA_VERSION == 24
    conn = sqlite3.connect(rig.db, isolation_level=None)
    for statement in (*UNDO_V24, *UNDO_V23, *UNDO_V22, *UNDO_V21, *UNDO_V20, *UNDO_V19, *UNDO_V18, *UNDO_V17, *UNDO_V16, *UNDO_V15, *UNDO_V14, *UNDO_V13):
        conn.execute(statement)
    conn.close()
    store = SqliteSceneStore.open(rig.db, MediaRoots.of(rig.media))
    try:
        assert store.migration.from_version == 12 and store.migration.applied == (13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24)
        assert store.session(opening.epoch).hold is False  # a scene of an earlier build: off
        assert store.load_record(opening.revision).hold_requested is None
    finally:
        store.close()


# --- requests: byte for byte with hold off, the guide item with it on ------------------------------------------------

# Encoded by the pre-H1 build (e98ffdd) from the same constructor calls (see _golden_requests).
GOLDEN = [
    '{"protocol":1,"type":"render","job_id":"e0001-r000001-opening","revision":1,"mode":"seeded_opening","model_bundle_id":"ltx25-distilled@0123456789ab","prompt":"A woman at a table. She smiles.","conditioning":[{"path":"C:\\\\m\\\\uploads\\\\upload_0123456789abcdef.png","frame_idx":0,"binding":"replace","strength":1.0}],"width":768,"height":448,"fps":24,"frames":289,"seed":123456789,"output_dir":"C:\\\\m\\\\staging\\\\e0001-r000002-action"}\n',
    '{"protocol":1,"type":"render","job_id":"e0001-r000002-action","revision":2,"mode":"continuation","model_bundle_id":"ltx25-distilled@0123456789ab","prompt":"A woman at a table. She smiles.","conditioning":[{"path":"C:\\\\m\\\\published\\\\e0001-r000001-opening\\\\anchor.png","frame_idx":0,"binding":"replace","strength":1.0},{"path":"C:\\\\m\\\\published\\\\e0001-r000001-opening\\\\anchor.png","frame_idx":-121,"binding":"guide","strength":1.0}],"width":768,"height":448,"fps":24,"frames":313,"seed":123456789,"output_dir":"C:\\\\m\\\\staging\\\\e0001-r000002-action","prefix":{"path":"C:\\\\m\\\\published\\\\e0001-r000001-opening\\\\action.mp4","start_frame":263,"frames":24,"strength":1.0}}\n',
    '{"protocol":1,"type":"render","job_id":"e0001-r000002-action","revision":2,"mode":"continuation","model_bundle_id":"ltx25-distilled@0123456789ab","prompt":"A woman at a table. She smiles.","conditioning":[{"path":"C:\\\\m\\\\published\\\\e0001-r000001-anchor\\\\anchor.png","frame_idx":0,"binding":"replace","strength":1.0}],"width":1024,"height":576,"fps":24,"frames":289,"seed":123456789,"output_dir":"C:\\\\m\\\\staging\\\\e0001-r000002-action"}\n',
]  # fmt: skip


def _golden_requests(end_still: str | None = None) -> list[RenderRequest]:
    extra = {} if end_still is None else {"end_still_path": end_still}
    common = dict(job_id="e0001-r000002-action", revision=2, model_bundle_id="ltx25-distilled@0123456789ab",
                  prompt="A woman at a table. She smiles.", seed=123456789,
                  output_dir=r"C:\m\staging\e0001-r000002-action")  # fmt: skip
    return [
        RenderRequest.seeded_opening(image_path=r"C:\m\uploads\upload_0123456789abcdef.png",
                                     **{**common, "job_id": "e0001-r000001-opening", "revision": 1}, **extra),
        RenderRequest.continuation(anchor_path=r"C:\m\published\e0001-r000001-opening\anchor.png",
                                   prefix=MotionPrefix(r"C:\m\published\e0001-r000001-opening\action.mp4", 263, 24, 1.0),
                                   reference_path=r"C:\m\published\e0001-r000001-opening\anchor.png", **common, **extra),
        RenderRequest.continuation(anchor_path=r"C:\m\published\e0001-r000001-anchor\anchor.png", width=1024,
                                   height=576, **common, **extra),
    ]  # fmt: skip


def test_with_hold_off_the_requests_are_byte_for_byte_the_pre_hold_ones(hrig: HoldRig) -> None:
    for request, golden in zip(_golden_requests(), GOLDEN, strict=True):
        assert encode(request) == golden.encode("utf-8")
        assert request.end_guide is None and decode_server_message(golden) == request
    # Through the runtime with the switch off: no end guide, no extra key, nothing made, the director not asked.
    rt = hrig.runtime
    hrig.published(rt.submit_seed(hrig.image, SEED))
    hrig.published(rt.submit_instruction("pours the wine"))
    hrig.published(rt.submit_instruction("smiles", direct=True))
    for request in hrig.renderer.requests:
        assert request.end_guide is None and len(request.conditioning) == (2 if request.reference else 1)
        rebuilt = (RenderRequest.seeded_opening(image_path=request.conditioning[0].path, **_kw(request))
                   if request.mode == "seeded_opening" else
                   RenderRequest.continuation(anchor_path=request.conditioning[0].path, prefix=request.prefix,
                                              reference_path=None if request.reference is None else request.reference.path,
                                              **_kw(request)))  # fmt: skip
        assert encode(rebuilt) == encode(request)
    assert hrig.stills.jobs == [] and hrig.director.end_states == []
    assert not (hrig.media.uploads_root.parent / "holds").exists()


def _kw(r: RenderRequest) -> dict:
    return {"job_id": r.job_id, "revision": r.revision, "model_bundle_id": r.model_bundle_id, "prompt": r.prompt,
            "seed": r.seed, "output_dir": r.output_dir, "width": r.width, "height": r.height}  # fmt: skip


def test_the_hold_guide_is_the_last_item_at_the_last_render_frame_and_recipe_locked() -> None:
    still = r"C:\m\holds\e0001-r000002-action\end-still.png"
    opening, prefixed, plain = _golden_requests(still)
    assert opening.conditioning[-1] == Conditioning(still, recipe.OPENING_RENDER_FRAMES - 1, "guide", 1.0)
    assert prefixed.conditioning[-1] == Conditioning(still, recipe.CONTINUATION_RENDER_FRAMES - 1, "guide", 1.0)
    assert prefixed.reference.frame_idx == recipe.REFERENCE_GUIDE_FRAME_IDX and len(prefixed.conditioning) == 3
    assert plain.conditioning[-1].frame_idx == 288 and plain.reference is None and plain.end_guide is not None
    assert recipe.HOLD_GUIDE_STRENGTH == 1.0 and recipe.hold_guide_frame_idx(313) == 312
    for request in (opening, prefixed, plain):
        data = json.loads(encode(request))
        assert set(data) == set(json.loads(encode(dataclasses.replace(request, conditioning=request.conditioning[:-1]))))
        assert RenderRequest.from_json(data) == request
    # Only the recipe's frame and strength are accepted, and never beside identity hold.
    for frame_idx, strength in ((recipe.OPENING_RENDER_FRAMES - 2, 1.0), (recipe.OPENING_RENDER_FRAMES - 1, 0.5)):
        data = json.loads(encode(opening))
        data["conditioning"][-1].update(frame_idx=frame_idx, strength=strength)
        with pytest.raises(ProtocolError):
            RenderRequest.from_json(data)
    with pytest.raises(ProtocolError, match="identity hold"):
        RenderRequest.continuation(anchor_path=r"C:\m\a.png", end_still_path=still, job_id="j", revision=1,
                                   model_bundle_id="ltx25-distilled@0123456789ab", prompt="p", seed=1,
                                   output_dir=r"C:\m\o", references=(ReferenceInput(r"C:\m\r.png", "subject", "A", 1),),
                                   reference_adapter=ReferenceAdapterRef("msr", "c" * 64))  # fmt: skip


# --- the end-state prompt -----------------------------------------------------------------------------------------


class Capture:
    def __init__(self, content: str) -> None:
        self.content = content
        self.payloads: list[dict] = []

    def chat(self, payload: dict, timeout_s: float) -> ChatReply:
        self.payloads.append(payload)
        return ChatReply(self.content, "stop", {}, 1)


# An edit of the director system prompt keeps its reply form's labels (W22), so it is served.
OWNER_POLICY = ("An owner's own director policy. Reply with Changes: and Prompt: lines; in the ## Scene description "
                "task with People: and Place: lines.")


def test_the_end_state_prompt_is_its_own_default_and_the_owner_override_path_is_unaffected(tmp_path) -> None:
    settings = Settings(repo_root=REPO, port=8765)
    default = Path(settings.default_end_state_prompt)
    assert default == REPO / "config" / "guidance" / "requests" / "hold-end-still.md" and default.is_file()
    text = default.read_text(encoding="utf-8").strip()
    assert "Never name a garment" in text and "end state" in text
    # The editable prompts are unchanged: the director system prompt and the appearance request only.
    assert [s.id for s in SPECS] == ["director_system", "appearance_request"]
    config = tmp_path / "config"
    config.mkdir()
    override = config / "director.system.md"
    override.write_text(OWNER_POLICY + "\n", encoding="utf-8")
    before = {p.name: p.read_bytes() for p in config.iterdir()}
    catalog = PromptCatalog.open(config, REPO / "config" / "director.system.default.md")
    loader = PromptLoader(default, None)
    image = tmp_path / "frame.png"
    image.write_bytes(PNG_MAGIC + b"frame")
    transport = Capture("She smiles at the camera.")
    director = Director(transport, catalog.loader("director_system"), "gemma4-e2b@0123456789ab",
                        appearance=catalog.loader("appearance_request"), end_state=loader)  # fmt: skip
    result = director.end_state(image, "she smiles")
    assert result.text == "She smiles at the camera." and result.failure is None
    assert result.request_sha256 == hashlib.sha256(text.encode("utf-8")).hexdigest()
    system = transport.payloads[0]["messages"][0]["content"]
    assert system.startswith(text) and "owner's own" not in system  # the director policy is not involved
    user = transport.payloads[0]["messages"][1]["content"]
    assert user[0]["type"] == "image_url" and user[1]["text"] == "Action: she smiles"
    assert catalog.current("director_system").text == OWNER_POLICY  # the override still works
    assert {p.name: p.read_bytes() for p in config.iterdir()} == before  # nothing written, nothing removed
    assert loader.active_path is None
    # A reply the guard refuses is no end state; a director without the request writes none.
    assert Director(Capture("<video>x</video>"), catalog.loader("director_system"), "d@0123456789ab",
                    end_state=loader).end_state(image, "she smiles").text is None  # fmt: skip
    assert Director(transport, catalog.loader("director_system"), "d@0123456789ab").end_state(image, "x").text is None


# --- storage ----------------------------------------------------------------------------------------------------


def test_a_still_lives_as_long_as_its_segments_media(tmp_path) -> None:
    media = tmp_path / "media"
    for area in ("published", "staging", "uploads"):
        (media / area).mkdir(parents=True)
    holds = HoldStills(media)
    edit = tmp_path / "edit.png"
    Image.new("RGB", (1344, 784), (1, 2, 3)).save(edit)
    for job in ("e0001-r000002-action", "e0001-r000003-action", "e0001-r000004-action", "e0001-r000005-action"):
        path, sha = holds.store(job, edit, 768, 448, {"end_state": "x"})
        assert path.name == STILL_FILE and _sha(path) == sha
    (media / "published" / "e0001-r000002-action").mkdir()  # its bundle exists (maybe leased): kept
    (media / "staging" / "e0001-r000003-action").mkdir()  # in flight or not yet reclaimed: kept
    removed = holds.prune({"e0001-r000004-action"})  # the active job: kept
    assert removed == ["e0001-r000005-action"]
    assert sorted(p.name for p in (media / "holds").iterdir()) == [
        "e0001-r000002-action", "e0001-r000003-action", "e0001-r000004-action"]  # fmt: skip


# --- klein beside the LTX worker (fake child) ---------------------------------------------------------------------


class FakeChild:
    """The ``serve`` driver child: one RESULT line per job path, as scripted."""

    def __init__(self, results: queue.Queue) -> None:
        self.results = results
        self.lines: queue.Queue = queue.Queue()
        self.alive = True
        self.jobs: list[dict] = []
        child = self

        class Stdin:
            def write(self, data: bytes) -> None:
                cmd = data.decode().strip()
                if cmd == "EXIT":
                    child._exit()
                    return
                job = json.loads(Path(cmd).read_text(encoding="utf-8"))
                child.jobs.append(job)
                result = child.results.get_nowait()
                if result.get("ok") and job["views"]:  # a preload (post-S13 W1) has no view
                    view = job["views"][0]  # the edit at its planned size (a still the runtime can store)
                    Image.new("RGB", (view["width"], view["height"]), (40, 80, 120)).save(view["output"])
                child.lines.put(("RESULT " + json.dumps(result)).encode())

            def flush(self) -> None:
                pass

        self.stdin = Stdin()

    @property
    def stdout(self):  # noqa: ANN201
        while True:
            line = self.lines.get()
            if line is None:
                return
            yield line + b"\n"

    def _exit(self) -> None:
        if self.alive:
            self.alive = False
            self.lines.put(None)

    def poll(self):  # noqa: ANN201
        return None if self.alive else 0

    def wait(self, timeout=None):  # noqa: ANN001, ANN201
        return 0

    def terminate_tree(self, timeout: float = 10.0):  # noqa: ANN201
        self._exit()
        return 0


class KleinRig:
    def __init__(self, tmp_path: Path, *, families=("flux2-klein",), avail: float | None = 25.0) -> None:
        self.results: queue.Queue = queue.Queue()
        self.children: list[FakeChild] = []
        self.avail = avail
        models = tuple(detect.ImageModel(f, f, detect.DIFFUSERS, str(tmp_path), str(tmp_path), "P", "rev", 1, "t")
                       for f in families)  # fmt: skip
        settings = Settings(repo_root=tmp_path, port=8765)

        def spawn(args, **kw):  # noqa: ANN001, ANN003, ANN202
            assert args[-1] == "serve" and kw["protocol_pipes"] is True
            child = FakeChild(self.results)
            self.children.append(child)
            return child

        self.maker = stills.KleinStills(settings, spawn=spawn, scan=lambda s: detect.ImageModels("x", models),
                                        python=Path("python.exe"), host_available=lambda: self.avail, timeout_s=10)  # fmt: skip
        self.tmp = tmp_path

    def job(self, n: int = 1, width: int = 768, height: int = 448) -> stills.StillJob:
        return stills.StillJob(f"job{n}", str(self.tmp / "ref.png"), END_STATE, 7, width, height, self.tmp / f"w{n}")


def _ok(idle_free: float, load_s: float = 19.0) -> dict:
    return {"ok": True, "load_s": load_s, "seconds": 1.7, "free_gib_before": 30.8, "total_gib": 31.84,
            "idle": {"allocated_gib": 14.9, "reserved_gib": 15.2, "free_gib": idle_free}}  # fmt: skip


def test_klein_stays_resident_while_the_switch_is_on_and_the_lane_decides_the_room(tmp_path) -> None:
    """W18: klein no longer predicts an LTX render's room after a still (the GPU lane checks the device right before
    the video work, ``test_a_held_opening_...`` below): it stays resident while the scene's switch is on."""
    rig = KleinRig(tmp_path)
    rig.results.put(_ok(13.3))
    first = rig.maker.make(rig.job(1), keep_resident=True)
    assert first.residency == stills.RESIDENT and first.output.is_file() and len(rig.children) == 1
    job = rig.children[0].jobs[0]
    assert job["fit"] == {"headroom_gib": stills.HEADROOM_GIB, "load_peak_gib": stills.KLEIN_LOAD_PEAK_GIB}
    view = job["views"][0]
    assert (view["width"], view["height"], view["steps"], view["guidance"]) == (1344, 784, 4, 1.0)
    assert view["prompt"] == stills.edit_prompt(END_STATE) and view["images"] == [str(tmp_path / "ref.png")]
    assert first.figures["host_need_gib"] == stills.HOST_FLOOR_GIB + stills.KLEIN_HOST_LOAD_GIB
    rig.results.put(_ok(13.3, load_s=0.0))
    second = rig.maker.make(rig.job(2), keep_resident=True)  # the resident child: no new process, no load need
    assert second.residency == stills.RESIDENT and len(rig.children) == 1
    assert second.figures["host_need_gib"] == stills.HOST_FLOOR_GIB and second.figures["was_resident"] is True
    rig.maker.release("holds were switched off")
    assert not rig.children[0].alive and rig.maker.released == "holds were switched off"
    # Little room left with klein idle: still resident (the lane releases it before a render that does not fit);
    # a scene whose switch is off: unloaded after each still.
    rig.results.put(_ok(10.0))
    low = rig.maker.make(rig.job(3), keep_resident=True)
    assert low.residency == stills.RESIDENT and low.figures["idle_free_gib"] == 10.0
    assert "ltx_render_gib" not in low.figures and "resident_headroom_gib" not in low.figures
    rig.maker.release("the test")
    rig.results.put(_ok(13.3))
    assert rig.maker.make(rig.job(4), keep_resident=False).residency == stills.UNLOAD and not rig.children[-1].alive
    rig.results.put(_ok(13.3))
    assert rig.maker.make(rig.job(5, 1536, 896), keep_resident=True).residency == stills.RESIDENT
    assert stills.edit_size(1536, 896) == (1344, 784) and stills.edit_size(1024, 576) == (1376, 768)


@pytest.mark.parametrize("avail, loads", [(16.4, True), (15.0, True), (9.0, True), (8.9, False), (6.5, False)])
def test_klein_loads_beside_the_resident_worker_when_the_floor_survives_its_measured_load(tmp_path, avail,
                                                                                         loads) -> None:  # fmt: skip
    """Post-S13 W1 (after HR): klein's host need is its measured load fall beside the resident LTX worker and the
    director with the bounded positional loader (at most 2.20 GiB, dev/warm_w1 W1-H) plus HR's 0.7 GiB margin, rounded
    up to 0.1: 3.0, so a load needs 9.0 GiB available (HR's mapped load needed 15.0) and the 6 GiB floor still holds."""
    import math

    from i_am_the_director_now.domain import end_hold as eh

    measured_fall = 2.203  # dev/warm_w1 W1-H: the largest of 4 loads and a preload beside the resident worker
    assert stills.HOST_FLOOR_GIB == 6.0
    assert stills.KLEIN_HOST_LOAD_GIB == math.ceil((measured_fall + 0.7) * 10) / 10 == 3.0
    assert stills.HOST_FLOOR_GIB + stills.KLEIN_HOST_LOAD_GIB - measured_fall >= stills.HOST_FLOOR_GIB + 0.7
    rig = KleinRig(tmp_path, avail=avail)
    if loads:
        rig.results.put(_ok(15.1))
        made = rig.maker.make(rig.job(), keep_resident=False)
        assert made.residency == stills.UNLOAD and made.figures["host_need_gib"] == 9.0 and len(rig.children) == 1
        return
    with pytest.raises(stills.StillUnavailable) as host:
        rig.maker.make(rig.job(), keep_resident=False)
    assert host.value.code == eh.MEMORY and rig.children == []
    assert str(host.value) == f"host RAM: {avail:.1f} GiB available, 9.0 GiB needed"
    assert host.value.figures == {"host_avail_gib": avail, "host_need_gib": 9.0, "was_resident": False}


def test_klein_is_not_loaded_without_room_and_only_qwen_releases(tmp_path) -> None:
    from i_am_the_director_now.domain import end_hold as eh

    rig = KleinRig(tmp_path, avail=8.0)  # below 6 + KLEIN_HOST_LOAD_GIB (post-S13 W1: 9.0)
    with pytest.raises(stills.StillUnavailable) as host:
        rig.maker.make(rig.job(), keep_resident=True)
    assert host.value.code == eh.MEMORY and "host RAM" in str(host.value) and rig.children == []
    rig.avail = 25.0
    rig.results.put({"ok": False, "no_fit": True, "free_gib_before": 15.0, "total_gib": 31.84})
    with pytest.raises(stills.StillUnavailable) as device:
        rig.maker.make(rig.job(), keep_resident=True)
    assert device.value.code == eh.MEMORY and "VRAM" in str(device.value) and not rig.children[0].alive
    rig.results.put({"ok": False, "error": "OutOfMemoryError: CUDA out of memory"})
    with pytest.raises(stills.StillFailed, match="out of memory"):
        rig.maker.make(rig.job(), keep_resident=True)
    assert not rig.children[1].alive
    qwen = KleinRig(tmp_path, families=("qwen-image-edit",))
    with pytest.raises(stills.StillUnavailable) as only:
        qwen.maker.make(qwen.job(), keep_resident=True)
    assert only.value.code == eh.NO_IMAGE_MODEL and str(only.value) == stills.ONLY_QWEN
    assert qwen.maker.view()["available"] is False


# --- the API ---------------------------------------------------------------------------------------------------------


def test_the_api_switches_the_scene_hold_and_carries_the_direction_toggle(tmp_path) -> None:
    from .test_api import BASE, Rig, _seed

    class ApiRig(Rig):
        def factory(self, settings):  # noqa: ANN001, ANN202
            runtime = super().factory(settings)
            runtime.stills = FakeStills()
            return runtime

    rig = ApiRig(tmp_path)
    rig.director = HoldDirector()
    with TestClient(rig.app(web_dist=rig.settings.repo_root / "no-dist"), base_url=BASE) as c:
        assert c.get("/").status_code == 200
        assert c.get("/api/state").json()["hold"]["enabled"] is False
        assert c.put("/api/scene/hold", json={"enabled": True}).status_code == 409  # no scene yet
        files = {"image": ("photo.jpg", _jpeg_bytes(), "image/jpeg")}
        seeded = c.post("/api/seed", files=files, data={"seed_prompt": SEED, "hold": "true"}).json()
        opening = rig.wait_published(seeded["revision"])
        assert _hold(opening)["held"] is True
        state = c.get("/api/state").json()
        assert state["hold"]["enabled"] is True and state["hold"]["experimental"] is True
        view = next(r for r in state["revisions"] if r["revision"] == opening.revision)["hold"]
        assert view["held"] is True and view["end_state"] == END_STATE and "path" not in json.dumps(view)
        unheld = c.post("/api/scene", json={"instruction": "pours the wine", "hold": False}).json()
        assert unheld["hold"] is False and rig.wait_published(unheld["revision"]).hold_requested is False
        assert c.put("/api/scene/hold", json={"enabled": False}).json()["hold"]["enabled"] is False
        assert c.put("/api/scene/hold", json={"enabled": "yes"}).status_code == 422
        assert c.post("/api/scene", json={"instruction": "waves", "hold": "on"}).status_code == 422
        bad = c.post("/api/seed", files={"image": ("p.jpg", _jpeg_bytes(), "image/jpeg")}, data={"hold": "maybe"})
        assert bad.status_code == 422
        assert _seed(c).status_code == 202  # no hold field: off
        assert c.get("/api/state").json()["hold"]["enabled"] is False


def _jpeg_bytes() -> bytes:
    from .test_api import _jpeg

    return _jpeg()


def test_holds_never_overlap_two_gpu_jobs(hrig: HoldRig) -> None:
    gate = threading.Event()
    hrig.renderer.gates["continuation"] = gate
    rt = hrig.runtime
    hrig.published(rt.submit_seed(hrig.image, SEED, hold=True))
    first = rt.submit_instruction("pours the wine")
    rt.wait_until(lambda s: s.active is not None and s.active.revision == first, TIMEOUT)
    second = rt.submit_instruction("waves")
    gate.set()
    hrig.published(first)
    hrig.published(second)
    assert hrig.renderer.overlaps == 0 and len(hrig.stills.jobs) == 3


def test_the_end_still_keeps_the_pictures_own_style() -> None:
    """Post-S13 W1e: the product accepts artwork as a starting image; the edit asks for image 1's style."""
    prompt = stills.edit_prompt("she sits down")
    assert "photorealistic" not in prompt.lower() and prompt.endswith("the same style as image 1.")


# --- W18: room on demand at the GPU lane's hand-over ------------------------------------------------------------------


class DeviceRenderer(FakeRenderer):
    """The fake renderer plus the GPU client's ``serving`` port; no worker runs until a render starts one (W18: nothing
    at launch). ``log`` orders the stills, klein's release, the worker's start and the render."""

    def __init__(self, log: list) -> None:
        super().__init__()
        self.running: str | None = None
        self.log = log

    def serving(self) -> str | None:
        return self.running

    def render(self, request, *, timeout_s: float, on_progress=None):  # noqa: ANN001, ANN201
        if self.running != request.model_bundle_id:  # the real client's lazy start
            self.log.append(("render-worker-start", request.model_bundle_id))
            self.running = request.model_bundle_id
        self.log.append(("render", request.model_bundle_id))
        return super().render(request, timeout_s=timeout_s, on_progress=on_progress)


class Device:
    """The GPU as nvidia-smi counts it (GiB): the desktop, klein while it is resident, the LTX worker while it runs."""

    TOTAL, DESKTOP, WORKER = 31.84, 1.7, stills.LTX_WORKER_GIB

    def __init__(self, renderer: DeviceRenderer, klein_gib: float, log: list) -> None:
        self.renderer, self.klein_gib, self.log = renderer, klein_gib, log
        self.maker: stills.KleinStills | None = None

    def get_nowait(self) -> dict:  # the fake driver child's result for one still
        self.log.append(("still", self.renderer.running))
        return _ok(round(self.TOTAL - self.DESKTOP - self.klein_gib, 2))

    def free_gib(self) -> float:
        klein = self.maker is not None and self.maker.resident()
        used = self.DESKTOP + (self.klein_gib if klein else 0.0) + (self.WORKER if self.renderer.running else 0.0)
        return round(self.TOTAL - used, 2)


def _until_render(log: list) -> list[str]:
    """The kinds of the log up to the render (the runtime's close releases klein after it)."""
    kinds = [entry[0] for entry in log]
    return kinds[: kinds.index("render") + 1]


def _held_opening(tmp_path: Path, size: tuple[int, int], klein_gib: float):  # noqa: ANN202
    log: list = []
    (tmp_path / "klein").mkdir()
    klein = KleinRig(tmp_path / "klein")
    renderer = DeviceRenderer(log)
    device = Device(renderer, klein_gib, log)
    device.maker = klein.maker
    klein.results = device  # the fake child takes its results from the device
    release = klein.maker.release
    klein.maker.release = lambda reason: (klein.maker.resident() and log.append(("klein-released", reason)),
                                          release(reason))[1]  # fmt: skip
    rig = HoldRig(tmp_path / "rig")
    rig.renderer = renderer
    rig.stills = klein.maker
    rt = rig.start()
    rt.device_free_gib = device.free_gib
    try:
        opening = rig.published(rt.submit_seed(rig.image, SEED, size=size, hold=True))
        resident = klein.maker.resident()
    finally:
        rt.close()
    return log, opening.recipe, resident


def test_a_held_opening_without_a_worker_releases_klein_when_the_render_has_no_room(tmp_path) -> None:
    """No worker at launch (W18): the held opening makes its end still first (klein loads, resident for the switch);
    at the hand-over the device has no room for the worker and its render beside klein, so klein is released, then
    the render starts the worker: strictly one after the other."""
    log, recipe_rec, resident = _held_opening(tmp_path, (768, 448), klein_gib=16.0)
    assert _until_render(log) == ["still", "klein-released", "render-worker-start", "render"]
    assert log[0] == ("still", None)  # no worker while klein made the still
    room = recipe_rec["gpu_room"]
    need = stills.LTX_RENDER_GIB_768 + stills.LTX_WORKER_GIB + stills.HEADROOM_GIB
    assert room["klein"] == "released" and room["need_gib"] == round(need, 2) and room["free_gib"] == 14.14
    assert room["worker_running"] is False and recipe_rec[end_hold.RECORD_KEY]["held"] is True and not resident


def test_klein_stays_when_the_render_fits_beside_it(tmp_path) -> None:
    log, recipe_rec, resident = _held_opening(tmp_path, (768, 448), klein_gib=12.0)
    assert _until_render(log) == ["still", "render-worker-start", "render"]
    assert recipe_rec["gpu_room"]["klein"] == "kept" and recipe_rec["gpu_room"]["free_gib"] == 18.14 and resident


def test_above_768x448_klein_is_released_before_the_render(tmp_path) -> None:
    """The same klein that stays at 768x448 is released at 1024x576: that render needs 15.3 GiB beside it."""
    log, recipe_rec, resident = _held_opening(tmp_path, (1024, 576), klein_gib=12.0)
    assert _until_render(log) == ["still", "klein-released", "render-worker-start", "render"]
    room = recipe_rec["gpu_room"]
    assert room["klein"] == "released" and room["need_gib"] == round(
        stills.LTX_RENDER_GIB_LARGE + stills.LTX_WORKER_GIB + stills.HEADROOM_GIB, 2) and not resident


def test_without_a_measurement_klein_is_released(tmp_path) -> None:
    log: list = []
    renderer = DeviceRenderer(log)
    rig = HoldRig(tmp_path)
    rig.renderer = renderer
    stills_ = FakeStills()
    stills_.resident = True
    stills_.release = lambda reason: (stills_.resident and log.append(("klein-released", reason)),
                                      setattr(stills_, "resident", False))  # fmt: skip
    rig.stills = stills_
    rt = rig.start()
    rt.device_free_gib = lambda: None  # nvidia-smi unreadable
    try:
        rig.published(rt.submit_seed(rig.image, SEED))
    finally:
        rt.close()
    assert _until_render(log) == ["klein-released", "render-worker-start", "render"]
