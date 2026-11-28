"""The GPU bundle per scene (post-S13 I8): Ingredients scenes on the official transformer, every other scene on the
default bundle, chosen when the scene starts and never switched inside it.

Torch-free. The runtime runs with the fake director/renderer/media of ``test_scene_runtime`` and a renderer that also
exposes the GPU client's switch port (``serving`` / ``switch_to`` / ``select``), so the tests see when the worker would
be switched. Byte identity of the requests without an Ingredients scene is checked against the requests the pre-I8
build (a5f46b1) encoded for the same script (``byte_scenario.py``, ``dev/switch_i8/byte_identity.py``).
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

import i_am_the_director_now.domain.end_hold as end_hold
import i_am_the_director_now.domain.scene_model as scene_models
from i_am_the_director_now.domain.runtime import SceneRuntime, official_problem
from i_am_the_director_now.domain.types import Phase
from i_am_the_director_now.inference import recipe
from i_am_the_director_now.persistence.store import MediaRoots, SqliteSceneStore

from . import byte_scenario
from .byte_scenario import ADAPTER, BUNDLES, HOLD_MSR, HOLD_SHEET, SHEET
from .test_end_hold import FakeStills, HoldDirector
from .test_scene_runtime import GPU, SEED, TIMEOUT, FakeMedia, FakeRenderer

# Encoded by the pre-I8 build (a5f46b1) from byte_scenario.run (dev/switch_i8/byte_identity.py).
GOLDEN = [
    '{"protocol":1,"type":"render","job_id":"e0001-r000001-opening","revision":1,"mode":"seeded_opening","model_bundle_id":"ltx25-distilled@0123456789ab","prompt":"Test prompt for: he smiles and slowly turns his head toward the window. The camera holds a static frame.","conditioning":[{"path":"<root>\\\\media\\\\uploads\\\\upload_0000000000000001.png","frame_idx":0,"binding":"replace","strength":1.0}],"width":768,"height":448,"fps":24,"frames":289,"seed":841993210128169783,"output_dir":"<root>\\\\media\\\\staging\\\\e0001-r000001-opening"}\n',
    '{"protocol":1,"type":"render","job_id":"e0001-r000002-action","revision":2,"mode":"continuation","model_bundle_id":"ltx25-distilled@0123456789ab","prompt":"Test prompt for: pours the wine. The camera holds a static frame.","conditioning":[{"path":"<root>\\\\media\\\\published\\\\e0001-r000001-opening\\\\anchor.png","frame_idx":0,"binding":"replace","strength":1.0},{"path":"<root>\\\\media\\\\published\\\\e0001-r000001-opening\\\\anchor.png","frame_idx":-121,"binding":"guide","strength":1.0}],"width":768,"height":448,"fps":24,"frames":313,"seed":1124673564750689697,"output_dir":"<root>\\\\media\\\\staging\\\\e0001-r000002-action","prefix":{"path":"<root>\\\\media\\\\published\\\\e0001-r000001-opening\\\\action.mp4","start_frame":263,"frames":24,"strength":1.0}}\n',
    '{"protocol":1,"type":"render","job_id":"e0001-r000003-action","revision":3,"mode":"continuation","model_bundle_id":"ltx25-distilled@0123456789ab","prompt":"smiles","conditioning":[{"path":"<root>\\\\media\\\\published\\\\e0001-r000002-action\\\\anchor.png","frame_idx":0,"binding":"replace","strength":1.0},{"path":"<root>\\\\media\\\\published\\\\e0001-r000001-opening\\\\anchor.png","frame_idx":-121,"binding":"guide","strength":1.0}],"width":768,"height":448,"fps":24,"frames":313,"seed":58958782128858097,"output_dir":"<root>\\\\media\\\\staging\\\\e0001-r000003-action","prefix":{"path":"<root>\\\\media\\\\published\\\\e0001-r000002-action\\\\action.mp4","start_frame":263,"frames":24,"strength":1.0}}\n',
    '{"protocol":1,"type":"render","job_id":"e0001-r000004-action","revision":4,"mode":"continuation","model_bundle_id":"ltx25-distilled@feedfacecafe","prompt":"Image 1: Test prompt for: looks up. The camera holds a static frame.","conditioning":[{"path":"<root>\\\\media\\\\published\\\\e0001-r000003-action\\\\anchor.png","frame_idx":0,"binding":"replace","strength":1.0}],"width":768,"height":448,"fps":24,"frames":313,"seed":707480099291432763,"output_dir":"<root>\\\\media\\\\staging\\\\e0001-r000004-action","prefix":{"path":"<root>\\\\media\\\\published\\\\e0001-r000003-action\\\\action.mp4","start_frame":263,"frames":24,"strength":1.0},"references":[{"path":"<root>\\\\media\\\\uploads\\\\upload_0000000000000001.png","role":"subject","label":"Starting image","slot":1}],"reference_adapter":{"id":"licon-msr-v2","sha256":"abababababababababababababababababababababababababababababababab"}}\n',
    '{"protocol":1,"type":"render","job_id":"e0001-r000005-action","revision":5,"mode":"continuation","model_bundle_id":"ltx25-distilled@0123456789ab","prompt":"Test prompt for: waves. The camera holds a static frame.","conditioning":[{"path":"<root>\\\\media\\\\published\\\\e0001-r000004-action\\\\anchor.png","frame_idx":0,"binding":"replace","strength":1.0},{"path":"<root>\\\\media\\\\published\\\\e0001-r000001-opening\\\\anchor.png","frame_idx":-121,"binding":"guide","strength":1.0}],"width":768,"height":448,"fps":24,"frames":313,"seed":966282255506842788,"output_dir":"<root>\\\\media\\\\staging\\\\e0001-r000005-action","prefix":{"path":"<root>\\\\media\\\\published\\\\e0001-r000004-action\\\\action.mp4","start_frame":263,"frames":24,"strength":1.0}}\n',
    '{"protocol":1,"type":"render","job_id":"e0002-r000007-action","revision":7,"mode":"continuation","model_bundle_id":"ltx25-distilled@feedfacecafe","prompt":"Image 1: Test prompt for: nods. The camera holds a static frame.","conditioning":[{"path":"<root>\\\\media\\\\published\\\\e0002-r000006-anchor\\\\anchor.png","frame_idx":0,"binding":"replace","strength":1.0}],"width":768,"height":448,"fps":24,"frames":289,"seed":780341703439585985,"output_dir":"<root>\\\\media\\\\staging\\\\e0002-r000007-action","references":[{"path":"<root>\\\\media\\\\uploads\\\\upload_0000000000000002.png","role":"subject","label":"Starting image","slot":1}],"reference_adapter":{"id":"licon-msr-v2","sha256":"abababababababababababababababababababababababababababababababab"}}\n',
    '{"protocol":1,"type":"render","job_id":"e0003-r000008-opening","revision":8,"mode":"seeded_opening","model_bundle_id":"ltx25-distilled@0123456789ab","prompt":"Test prompt for: he smiles and slowly turns his head toward the window. The camera holds a static frame.","conditioning":[{"path":"<root>\\\\media\\\\uploads\\\\upload_0000000000000003.png","frame_idx":0,"binding":"replace","strength":1.0}],"width":768,"height":448,"fps":24,"frames":289,"seed":711666277588975201,"output_dir":"<root>\\\\media\\\\staging\\\\e0003-r000008-opening"}\n',
]  # fmt: skip


class SwitchRenderer(FakeRenderer):
    """The fake renderer plus the GPU client's switch port; ``log`` orders renders, switches and image releases."""

    def __init__(self, log: list | None = None) -> None:
        super().__init__()
        self.running: str | None = None
        self.switches: list[tuple[str | None, str]] = []
        self.selected: list[str] = []
        self.log = log if log is not None else []

    def serving(self) -> str | None:
        return self.running

    def select(self, bundle_id: str) -> None:
        self.selected.append(bundle_id)

    def switch_to(self, bundle_id: str) -> None:
        self.log.append(("switch", bundle_id))
        self.switches.append((self.running, bundle_id))
        self.running = bundle_id

    def render(self, request, *, timeout_s: float, on_progress=None):  # noqa: ANN001, ANN201
        done = super().render(request, timeout_s=timeout_s, on_progress=on_progress)
        self.running = request.model_bundle_id  # the real client starts (or switches to) the request's bundle
        self.log.append(("render", request.model_bundle_id))
        return done


class LoggedStills(FakeStills):
    def __init__(self, log: list) -> None:
        super().__init__()
        self.log = log

    def make(self, job, *, keep_resident):  # noqa: ANN001, ANN201
        self.log.append(("still", job.job_id))
        return super().make(job, keep_resident=keep_resident)

    def release(self, reason: str) -> None:
        self.log.append(("release", reason))
        super().release(reason)


class Site:
    """One media tree and database; ``start()`` is one launch."""

    def __init__(self, root: Path, *, bundles: dict | None = None, check=None, official_note: str | None = None) -> None:  # noqa: ANN001
        self.root = root
        self.media = FakeMedia(root / "media")
        self.db = root / "data" / "state.sqlite3"
        self.image = root / "table.png"
        Image.new("RGB", (64, 48), (120, 90, 60)).save(self.image)  # a real picture: the sheet is composed from it
        self.bundles = dict(BUNDLES if bundles is None else bundles)
        self.check = check
        self.official_note = official_note
        self.log: list = []
        self.runtime: SceneRuntime | None = None

    def start(self) -> SceneRuntime:
        self.renderer = SwitchRenderer(self.log)
        self.stills = LoggedStills(self.log)
        self.director = HoldDirector()
        store = SqliteSceneStore.open(self.db, MediaRoots.of(self.media))
        self.runtime = SceneRuntime(director=self.director, renderer=self.renderer, media=self.media, gpu_bundle_id=GPU,
                                    store=store, reference_adapter=ADAPTER, reference_sheet=SHEET,
                                    hold_bundles=dict(self.bundles), stills=self.stills, official_check=self.check,
                                    official_note=self.official_note, fixed_length=recipe.SEGMENT_FRAMES)  # fmt: skip
        return self.runtime

    def published(self, revision: int):  # noqa: ANN201
        record = self.runtime.wait_for_revision(revision, TIMEOUT)
        assert record.status is Phase.PUBLISHED, record
        return record

    def request(self, revision: int):  # noqa: ANN201
        return next(r for r in self.renderer.requests if r.revision == revision)

    def session_model(self, epoch: int) -> scene_models.SceneModel | None:
        return scene_models.SceneModel.from_json(self.runtime.store.session(epoch).model)


@pytest.fixture
def site(tmp_path):  # noqa: ANN001, ANN201
    s = Site(tmp_path)
    yield s
    if s.runtime is not None:
        s.runtime.close()


def _ingredients(rt: SceneRuntime, on: bool = True) -> None:
    rt.set_identity_hold(on, "ingredients")
    rt.wait_prepared(TIMEOUT)  # post-S13 W1: an early switch for the next scene finishes before the test goes on


# --- the model record --------------------------------------------------------------------------------------------


def test_the_scene_model_record_round_trips_and_says_what_the_page_shows() -> None:
    official = scene_models.SceneModel(HOLD_SHEET, scene_models.OFFICIAL, True, True)
    released = scene_models.released(GPU, scene_models.NOT_INSTALLED)
    default = scene_models.SceneModel(GPU, scene_models.DEFAULT, False)
    for model in (official, released, default):
        assert scene_models.SceneModel.from_json(json.loads(json.dumps(model.to_json()))) == model
    assert scene_models.note(official) == scene_models.OFFICIAL_NOTE
    assert scene_models.note(released) == ("Ingredients is off for this scene: the official LTX transformer is not "
                                           "installed or does not verify. It renders on the video model of the scenes "
                                           "without Ingredients.")  # fmt: skip
    assert scene_models.note(default) is None and scene_models.view(None) is None
    assert scene_models.SceneModel.from_json(None) is None and scene_models.SceneModel.from_json({"x": 1}) is None
    with pytest.raises(ValueError):
        scene_models.SceneModel(GPU, scene_models.DEFAULT, True)  # Ingredients only on the official transformer
    with pytest.raises(ValueError):
        scene_models.SceneModel(GPU, scene_models.DEFAULT, False, False, "why")  # a reason needs a wanted Ingredients
    assert "<path>" in official_problem(OSError(r"cannot open C:\models\x.safetensors")) and "C:" not in \
        official_problem(OSError(r"cannot open C:\models\x.safetensors"))  # fmt: skip


# --- no Ingredients scene: nothing changes -------------------------------------------------------------------------


def test_without_an_ingredients_scene_the_requests_are_the_pre_i8_bytes_and_nothing_restarts(tmp_path) -> None:  # noqa: ANN001
    renderer = SwitchRenderer()
    assert byte_scenario.run(tmp_path, renderer) == GOLDEN
    assert renderer.switches == []  # the I8 switch never runs; MSR's own switch stays inside the client's render


def test_a_default_scene_is_recorded_with_its_bundle_and_never_switches(site: Site) -> None:
    rt = site.start()
    opening = site.published(rt.submit_seed(site.image, SEED))
    site.published(rt.submit_instruction("pours the wine"))
    assert site.session_model(opening.epoch) == scene_models.SceneModel(GPU, scene_models.DEFAULT, False)
    assert rt.scene_model_view() == {"bundle_id": GPU, "model": "default", "ingredients": False, "wanted": False,
                                     "reason": None, "note": None, "video_model": None, "overrides": None,
                                     "overrides_text": None}  # fmt: skip
    assert site.renderer.switches == [] and all(r.model_bundle_id == GPU for r in site.renderer.requests)
    assert not any(e.kind.startswith("gpu.bundle") for e in rt.events_after(0))
    assert "model_switch" not in opening.recipe


# --- per-scene selection ----------------------------------------------------------------------------------------


def test_ingredients_scenes_render_on_the_official_bundle_chosen_at_scene_start(site: Site) -> None:
    rt = site.start()
    first = site.published(rt.submit_seed(site.image, SEED))
    _ingredients(rt)  # inside a default scene: waits for the next scene
    assert rt.identity_hold_view()["applies_to"] == "the next scene"
    waited = site.published(rt.submit_instruction("pours the wine"))
    assert site.request(waited.revision).model_bundle_id == GPU and site.request(waited.revision).reference_sheet is None
    # Post-S13 W1: the idle worker switched early for the next scene; this scene's direction switched it back.
    assert waited.recipe["reason"] == scene_models.NEXT_SCENE and site.renderer.switches == [(GPU, HOLD_SHEET), (HOLD_SHEET, GPU)]
    assert waited.recipe["model_switch"]["from"] == HOLD_SHEET and rt.prepared[-1]["to"] == HOLD_SHEET

    second = site.published(rt.submit_seed(site.image, SEED))  # a new scene: Ingredients, on the official bundle
    opening = site.request(second.revision)
    assert opening.model_bundle_id == HOLD_SHEET and opening.reference_sheet is not None
    assert second.recipe["reference_mode"] == "ingredients" and second.gpu_bundle_id == HOLD_SHEET
    assert site.renderer.switches[2:] == [(GPU, HOLD_SHEET)]  # once, before the opening's render
    assert second.recipe["model_switch"]["from"] == GPU and second.recipe["model_switch"]["to"] == HOLD_SHEET
    phases = [e.data.get("phase") for e in rt.events_after(0) if e.kind == "job.progress" and e.revision == second.revision]
    assert phases[:1] == [scene_models.SWITCHING_PHASE]
    assert site.session_model(second.epoch) == scene_models.SceneModel(HOLD_SHEET, scene_models.OFFICIAL, True, True)
    assert rt.scene_model_view()["note"] == scene_models.OFFICIAL_NOTE
    assert site.session_model(first.epoch).model == scene_models.DEFAULT

    rt.set_identity_hold(False)  # inside an Ingredients scene: it keeps Ingredients until it ends
    rt.wait_prepared(TIMEOUT)
    assert rt.identity_hold_view()["applies_to"] == "the next scene"
    kept = site.published(rt.submit_instruction("smiles"))
    assert site.request(kept.revision).model_bundle_id == HOLD_SHEET and kept.recipe["reference_mode"] == "ingredients"
    rt.set_identity_hold(True, "msr")
    rt.wait_prepared(TIMEOUT)
    kept2 = site.published(rt.submit_instruction("nods"))
    assert site.request(kept2.revision).model_bundle_id == HOLD_SHEET and site.request(kept2.revision).reference_adapter is None

    third = site.published(rt.submit_seed(site.image, SEED))  # the next scene follows the preference (MSR)
    assert site.request(third.revision).model_bundle_id == HOLD_MSR and third.recipe["reference_mode"] == "msr"
    # Post-S13 W1: each identity-hold change inside the idle Ingredients scene switched the worker early for the next
    # scene (to the default, then to MSR's bundle) and the scene's next direction switched it back.
    assert site.renderer.switches[2:] == [(GPU, HOLD_SHEET), (HOLD_SHEET, GPU), (GPU, HOLD_SHEET),
                                          (HOLD_SHEET, HOLD_MSR), (HOLD_MSR, HOLD_SHEET), (HOLD_SHEET, HOLD_MSR)]
    rt.set_identity_hold(False)
    fourth = site.published(rt.submit_seed(site.image, SEED))
    assert site.request(fourth.revision).model_bundle_id == GPU
    assert site.renderer.switches[-1] == (HOLD_SHEET, HOLD_MSR)  # MSR -> plain is the client's own switch, as before


def test_an_official_bundle_equal_to_the_default_never_restarts_the_worker(tmp_path) -> None:  # noqa: ANN001
    """Without a transformer override the default bundle has the official transformer, so the Ingredients bundle may
    end up with the same id; when the two ids are equal nothing switches (neither early, post-S13 W1, nor at render)."""
    same = Site(tmp_path, bundles={False: GPU, "msr": HOLD_MSR, "ingredients": GPU})
    rt = same.start()
    try:
        first = same.published(rt.submit_seed(same.image, SEED))
        _ingredients(rt)
        second = same.published(rt.submit_seed(same.image, SEED))
        assert same.request(second.revision).model_bundle_id == GPU == same.request(first.revision).model_bundle_id
        assert same.renderer.switches == [] and "model_switch" not in second.recipe
        phases = [e.data.get("phase") for e in rt.events_after(0) if e.kind == "job.progress"]
        assert scene_models.SWITCHING_PHASE not in phases
    finally:
        rt.close()


def test_a_refused_scene_start_keeps_the_current_scenes_bundle(site: Site) -> None:
    from i_am_the_director_now.domain.runtime import SubmissionRejected

    rt = site.start()
    site.published(rt.submit_seed(site.image, SEED))
    _ingredients(rt)
    with pytest.raises(SubmissionRejected):
        rt.submit_seed(site.image, SEED, size=(123, 45))  # an unsupported size: nothing is accepted
    assert rt.snapshot().gpu_bundle_id == GPU
    done = site.published(rt.submit_instruction("pours the wine"))
    assert site.request(done.revision).model_bundle_id == GPU


# --- when the official transformer cannot be used ----------------------------------------------------------------


def test_an_official_bundle_that_does_not_verify_releases_ingredients_and_the_scene_goes_on(tmp_path) -> None:  # noqa: ANN001
    asked: list[str] = []

    def check(bundle_id: str) -> str | None:
        asked.append(bundle_id)
        return scene_models.CHANGED

    site = Site(tmp_path, check=check)
    rt = site.start()
    try:
        _ingredients(rt)
        opening = site.published(rt.submit_seed(site.image, SEED))
        cont = site.published(rt.submit_instruction("pours the wine"))
        model = site.session_model(opening.epoch)
    finally:
        rt.close()
    assert asked == [HOLD_SHEET, HOLD_SHEET]  # post-S13 W1: the early intent checks too, then the scene start
    assert model == scene_models.released(GPU, scene_models.CHANGED) and not model.ingredients
    for record in (opening, cont):
        request = site.request(record.revision)
        assert request.model_bundle_id == GPU and request.reference_sheet is None
        assert record.recipe["reason"] == f"Ingredients is off for this scene: {scene_models.CHANGED}"
    assert site.renderer.switches == []
    assert scene_models.note(model).startswith("Ingredients is off for this scene: the official LTX model files changed")


def test_an_official_bundle_missing_at_launch_or_a_failing_check_releases_ingredients(tmp_path) -> None:  # noqa: ANN001
    note = official_problem(OSError("transformer.safetensors is 12 bytes, the verified file was 42"))
    missing = Site(tmp_path / "missing", bundles={False: GPU, "msr": HOLD_MSR}, official_note=note)
    rt = missing.start()
    try:
        assert rt.identity_hold_view()["official_note"] == note
        _ingredients(rt)  # still offered: the Owner opts in, scenes say why they start without it
        opening = missing.published(rt.submit_seed(missing.image, SEED))
        assert missing.session_model(opening.epoch) == scene_models.released(GPU, note)
    finally:
        rt.close()
    assert missing.request(opening.revision).model_bundle_id == GPU

    def broken(bundle_id: str) -> str | None:
        raise RuntimeError("disk gone")

    failing = Site(tmp_path / "failing", check=broken)
    rt = failing.start()
    try:
        _ingredients(rt)
        opening = failing.published(rt.submit_seed(failing.image, SEED))
        assert failing.session_model(opening.epoch).reason == f"{scene_models.NOT_INSTALLED} (RuntimeError)"
    finally:
        rt.close()
    assert failing.request(opening.revision).model_bundle_id == GPU


# --- hold (H1) and redo (R1) -----------------------------------------------------------------------------------


def test_the_image_model_is_released_before_the_switch_and_returns_for_held_default_scenes(site: Site) -> None:
    rt = site.start()
    held = site.published(rt.submit_seed(site.image, SEED, hold=True))  # a held default scene: klein makes a still
    assert held.recipe[end_hold.RECORD_KEY]["held"] is True
    site.log.clear()
    _ingredients(rt)  # post-S13 W1: the idle worker switches early for the next scene
    switch = site.log.index(("switch", HOLD_SHEET))
    assert ("release", "the video model is switching") in site.log[:switch]  # klein out before the restart
    site.log.clear()
    ingredients = site.published(rt.submit_seed(site.image, SEED, hold=True))
    assert ingredients.recipe[end_hold.RECORD_KEY]["held"] is False
    assert ingredients.recipe[end_hold.RECORD_KEY]["reason"] == end_hold.IDENTITY_HOLD  # the holds exclude each other
    assert not any(kind in ("still", "switch") for kind, _ in site.log)  # klein not loaded; the worker already switched
    site.log.clear()
    rt.set_identity_hold(False)
    rt.wait_prepared(TIMEOUT)  # early again: back to the default bundle for the next scene, klein released first
    kinds = [kind for kind, _ in site.log]
    assert kinds.index("release") < kinds.index("switch") and ("switch", GPU) in site.log
    site.log.clear()
    back = site.published(rt.submit_seed(site.image, SEED, hold=True))  # default again: klein returns
    assert back.recipe[end_hold.RECORD_KEY]["held"] is True
    kinds = [kind for kind, _ in site.log]
    assert "switch" not in kinds and kinds.index("still") < kinds.index("render")
    assert site.request(back.revision).model_bundle_id == GPU


def test_a_redo_and_a_take_switch_in_an_ingredients_scene_use_its_bundle(site: Site) -> None:
    rt = site.start()
    _ingredients(rt)
    site.published(rt.submit_seed(site.image, SEED))
    first = site.published(rt.submit_instruction("pours the wine"))
    rt.set_identity_hold(False)  # the preference changes; the scene does not
    rt.wait_prepared(TIMEOUT)
    redo = site.published(rt.submit_redo(first.revision, "pours the wine slowly"))
    request = site.request(redo.revision)
    assert request.model_bundle_id == HOLD_SHEET and request.reference_sheet is not None
    assert redo.recipe["reference_mode"] == "ingredients" and redo.gpu_bundle_id == HOLD_SHEET
    rt.select_take(first.revision, first.revision)
    after = site.published(rt.submit_instruction("smiles"))
    assert site.request(after.revision).model_bundle_id == HOLD_SHEET
    # Ingredients was on before the scene's first render, so the worker started on its bundle. Post-S13 W1: switching
    # identity hold off for the next scene switched the idle worker early; the redo switched it back.
    assert site.renderer.switches == [(HOLD_SHEET, GPU), (GPU, HOLD_SHEET)]
    assert {r.model_bundle_id for r in site.renderer.requests} == {HOLD_SHEET}


def test_a_restarted_ingredients_scene_keeps_its_bundle(tmp_path) -> None:  # noqa: ANN001
    site = Site(tmp_path)
    rt = site.start()
    try:
        _ingredients(rt)
        opening = site.published(rt.submit_seed(site.image, SEED))
    finally:
        rt.close()
    rt = site.start()  # a new launch: the scene's bundle is restored, a worker started for it serves that one
    try:
        assert site.renderer.selected == [HOLD_SHEET] and rt.snapshot().gpu_bundle_id == HOLD_SHEET
        rt.set_identity_hold(False)
        cont = site.published(rt.submit_instruction("pours the wine"))
    finally:
        rt.close()
    assert site.request(cont.revision).model_bundle_id == HOLD_SHEET and cont.epoch == opening.epoch
    assert cont.recipe["reference_mode"] == "ingredients"


# --- the app: state, scene list and history --------------------------------------------------------------------


def test_the_page_gets_the_scene_model_and_each_revisions_bundle(tmp_path) -> None:  # noqa: ANN001
    from .test_api import SEED as API_SEED
    from .test_api import _seed
    from .test_identity_hold import _client
    from .test_ingredients import HOLD_SHEET as RIG_SHEET
    from .test_ingredients import BothRig
    from .test_references_api import _direct

    rig = BothRig(tmp_path, adapter=None)
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        assert c.get("/api/state").json()["scene_model"] is None  # no scene yet
        first = rig.wait_published(_seed(c, prompt=API_SEED).json()["revision"])
        assert c.put("/api/settings/identity-hold", json={"enabled": True}).status_code == 200
        second = rig.wait_published(_seed(c, prompt=API_SEED).json()["revision"])
        _direct(rig, c, "pour the wine")
        state = c.get("/api/state").json()
        history = c.get("/api/history").json()["revisions"]
        scenes = c.get("/api/scenes").json()["scenes"]
        detail = c.get(f"/api/scenes/{first.epoch}").json()
    assert state["scene_model"]["model"] == "official" and state["scene_model"]["bundle_id"] == RIG_SHEET
    assert state["scene_model"]["note"] == scene_models.OFFICIAL_NOTE
    assert {r["gpu_bundle_id"] for r in state["revisions"] if r["epoch"] == second.epoch} == {RIG_SHEET}
    by_rev = {r["revision"]: r for r in history}
    assert by_rev[first.revision]["gpu_bundle_id"] == byte_scenario.GPU
    assert by_rev[first.revision]["scene_model"]["model"] == "default"
    assert by_rev[second.revision]["scene_model"]["model"] == "official"
    assert {s["epoch"]: s["model"]["model"] for s in scenes} == {first.epoch: "default", second.epoch: "official"}
    assert [r["scene_model"]["bundle_id"] for r in detail["revisions"]] == [byte_scenario.GPU]


# --- selection: the official transformer, everything else as the launch selected it -------------------------------


def test_the_ingredients_bundle_is_the_official_transformer_with_every_other_slot_as_selected(monkeypatch) -> None:
    from i_am_the_director_now.models import resolver

    calls = []
    monkeypatch.setattr(resolver, "resolve_bundle", lambda settings, name: calls.append(("resolve", name)) or (_ for _ in ()).throw(resolver.BundleUnavailableError("x")))  # noqa: E501
    with pytest.raises(resolver.BundleUnavailableError):
        resolver.select_ingredients_bundle(SimpleNamespace(), disabled=frozenset({"director"}))
    with pytest.raises(ValueError, match="only the LTX bundle"):
        resolver.select_bundle(SimpleNamespace(), "director", official_transformer=True)
    seen = {}

    def spy(settings, name, **kw):  # noqa: ANN001, ANN202
        seen.update(kw)
        return SimpleNamespace(bundle_id="x")

    monkeypatch.setattr(resolver, "select_bundle", spy)
    resolver.select_ingredients_bundle(SimpleNamespace(), disabled=frozenset({"director"}))
    assert seen.pop("cast_loras") == ()  # post-S13 L1: no cast LoRAs unless named
    assert seen == {"disabled": frozenset({"director"}), "reference_sheet": True, "official_transformer": True,
                    "picks": None}  # fmt: skip


def test_the_worker_selects_the_official_bundle_for_the_ingredients_variant(monkeypatch) -> None:
    from i_am_the_director_now.inference import worker
    from i_am_the_director_now.models import resolver

    made = []
    # The worker also logs where each part lies (post-S13 L7: ``layout.models_root`` reads the overrides folder).
    settings = SimpleNamespace(models_overrides_dir=Path("models") / "overrides")
    monkeypatch.setattr("i_am_the_director_now.settings.load_settings", lambda: settings)
    monkeypatch.setattr(resolver, "select_ingredients_bundle",
                        lambda settings, **kw: made.append(("official", kw)) or SimpleNamespace(bundle_id="b@1", identity=(), model=None))  # fmt: skip
    monkeypatch.setattr(resolver, "select_bundle",
                        lambda settings, name, **kw: made.append(kw) or SimpleNamespace(bundle_id="b@2", identity=(), model=None))  # fmt: skip
    monkeypatch.delenv(worker.CAST_LORAS_ENV, raising=False)
    monkeypatch.setenv(worker.REFERENCE_ADAPTER_ENV, worker.HOLD_ENV_INGREDIENTS)
    assert worker.verify_ltx_bundle("b@1").bundle_id == "b@1"
    monkeypatch.setenv(worker.REFERENCE_ADAPTER_ENV, worker.HOLD_ENV_MSR)
    assert worker.verify_ltx_bundle("b@2").bundle_id == "b@2"
    # Post-S13 L1: the client names the segment cast's identity LoRAs; the worker fuses exactly those.
    monkeypatch.setenv(worker.CAST_LORAS_ENV, worker.cast_loras_env(["wren", "anna"]))
    assert worker.verify_ltx_bundle("b@2").bundle_id == "b@2"
    monkeypatch.setenv(worker.REFERENCE_ADAPTER_ENV, worker.HOLD_ENV_INGREDIENTS)
    assert worker.verify_ltx_bundle("b@1").bundle_id == "b@1"
    assert made == [("official", {"cast_loras": ()}), {"reference_adapter": True, "cast_loras": ()},
                    {"reference_adapter": True, "cast_loras": ("anna", "wren")},
                    ("official", {"cast_loras": ("anna", "wren")})]  # fmt: skip


def test_identity_hold_options_keep_ingredients_offered_when_the_official_bundle_is_missing(monkeypatch) -> None:
    from i_am_the_director_now.domain import runtime as rt_mod
    from i_am_the_director_now.models import reference_sheet as ms
    from i_am_the_director_now.models import resolver

    gpu = SimpleNamespace(bundle_id=GPU, reference_adapter=None, reference_sheet=SimpleNamespace(id="ic"))
    monkeypatch.setattr(ms, "find_reference_sheet", lambda loras: (SHEET, "loaded"))

    def missing(settings, **kw):  # noqa: ANN001, ANN202
        raise resolver.BundleUnavailableError(r"D:\models\transformer.safetensors is 3 bytes, the verified file was 4")

    monkeypatch.setattr(resolver, "select_ingredients_bundle", missing)
    options = rt_mod.identity_hold_options(None, gpu, frozenset())
    assert options.sheet is SHEET and options.hold_bundles == {False: GPU}
    assert options.official_note.startswith(scene_models.NOT_INSTALLED) and "D:" not in options.official_note
    assert options.runtime_kwargs()["official_note"] == options.official_note
    monkeypatch.setattr(resolver, "select_ingredients_bundle", lambda settings, **kw: SimpleNamespace(bundle_id=HOLD_SHEET))
    check = rt_mod.official_checker(None, frozenset())
    assert check(HOLD_SHEET) is None and check("other@1") == scene_models.CHANGED
    monkeypatch.setattr(resolver, "select_ingredients_bundle", missing)
    assert check(HOLD_SHEET).startswith(scene_models.NOT_INSTALLED)
    assert "D:" not in check(HOLD_SHEET) and "<path>" in check(HOLD_SHEET)
