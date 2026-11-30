"""The GPU bundle per scene: every scene on the launch's bundle, recorded when it starts. Post-S13 W37 removed I8's
switch per scene (an Ingredients scene on the official transformer): the requests are still exactly the pre-I8 build's
bytes. W48a removed the readers of the records an Ingredients scene left (the baseline schema starts without them).

Torch-free. The runtime runs with the fake director/renderer/media of ``test_scene_runtime`` and a renderer that also
exposes the GPU client's switch port (``serving`` / ``switch_to`` / ``select``), so the tests see when the worker would
be switched. Byte identity is checked against the requests the pre-I8 build (a5f46b1) encoded for the same script
(``byte_scenario.py``, ``dev/switch_i8/byte_identity.py``).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

import i_am_the_director_now.application.scene_model as scene_models
from i_am_the_director_now.application.runtime import SceneRuntime
from i_am_the_director_now.domain.types import Phase
from i_am_the_director_now.inference import recipe
from i_am_the_director_now.persistence.store import MediaRoots, SqliteSceneStore

from . import byte_scenario
from .test_end_hold import FakeStills, HoldDirector
from .test_scene_runtime import GPU, SEED, TIMEOUT, FakeMedia, FakeRenderer

# Encoded by the pre-I8 build (a5f46b1) from byte_scenario.run (dev/switch_i8/byte_identity.py); revisions 4 and 7,
# which that script once rendered with identity hold on, by 8174f20 with it off (W49 removed identity hold).
GOLDEN = [
    '{"protocol":1,"type":"render","job_id":"e0001-r000001-opening","revision":1,"mode":"seeded_opening","model_bundle_id":"ltx25-distilled@0123456789ab","prompt":"Test prompt for: he smiles and slowly turns his head toward the window. The camera holds a static frame.","conditioning":[{"path":"<root>\\\\media\\\\uploads\\\\upload_0000000000000001.png","frame_idx":0,"binding":"replace","strength":1.0}],"width":768,"height":448,"fps":24,"frames":289,"seed":841993210128169783,"output_dir":"<root>\\\\media\\\\staging\\\\e0001-r000001-opening"}\n',
    '{"protocol":1,"type":"render","job_id":"e0001-r000002-action","revision":2,"mode":"continuation","model_bundle_id":"ltx25-distilled@0123456789ab","prompt":"Test prompt for: pours the wine. The camera holds a static frame.","conditioning":[{"path":"<root>\\\\media\\\\published\\\\e0001-r000001-opening\\\\anchor.png","frame_idx":0,"binding":"replace","strength":1.0},{"path":"<root>\\\\media\\\\published\\\\e0001-r000001-opening\\\\anchor.png","frame_idx":-121,"binding":"guide","strength":1.0}],"width":768,"height":448,"fps":24,"frames":313,"seed":1124673564750689697,"output_dir":"<root>\\\\media\\\\staging\\\\e0001-r000002-action","prefix":{"path":"<root>\\\\media\\\\published\\\\e0001-r000001-opening\\\\action.mp4","start_frame":263,"frames":24,"strength":1.0}}\n',
    '{"protocol":1,"type":"render","job_id":"e0001-r000003-action","revision":3,"mode":"continuation","model_bundle_id":"ltx25-distilled@0123456789ab","prompt":"smiles","conditioning":[{"path":"<root>\\\\media\\\\published\\\\e0001-r000002-action\\\\anchor.png","frame_idx":0,"binding":"replace","strength":1.0},{"path":"<root>\\\\media\\\\published\\\\e0001-r000001-opening\\\\anchor.png","frame_idx":-121,"binding":"guide","strength":1.0}],"width":768,"height":448,"fps":24,"frames":313,"seed":58958782128858097,"output_dir":"<root>\\\\media\\\\staging\\\\e0001-r000003-action","prefix":{"path":"<root>\\\\media\\\\published\\\\e0001-r000002-action\\\\action.mp4","start_frame":263,"frames":24,"strength":1.0}}\n',
    '{"protocol":1,"type":"render","job_id":"e0001-r000004-action","revision":4,"mode":"continuation","model_bundle_id":"ltx25-distilled@0123456789ab","prompt":"Test prompt for: looks up. The camera holds a static frame.","conditioning":[{"path":"<root>\\\\media\\\\published\\\\e0001-r000003-action\\\\anchor.png","frame_idx":0,"binding":"replace","strength":1.0},{"path":"<root>\\\\media\\\\published\\\\e0001-r000001-opening\\\\anchor.png","frame_idx":-121,"binding":"guide","strength":1.0}],"width":768,"height":448,"fps":24,"frames":313,"seed":707480099291432763,"output_dir":"<root>\\\\media\\\\staging\\\\e0001-r000004-action","prefix":{"path":"<root>\\\\media\\\\published\\\\e0001-r000003-action\\\\action.mp4","start_frame":263,"frames":24,"strength":1.0}}\n',
    '{"protocol":1,"type":"render","job_id":"e0001-r000005-action","revision":5,"mode":"continuation","model_bundle_id":"ltx25-distilled@0123456789ab","prompt":"Test prompt for: waves. The camera holds a static frame.","conditioning":[{"path":"<root>\\\\media\\\\published\\\\e0001-r000004-action\\\\anchor.png","frame_idx":0,"binding":"replace","strength":1.0},{"path":"<root>\\\\media\\\\published\\\\e0001-r000001-opening\\\\anchor.png","frame_idx":-121,"binding":"guide","strength":1.0}],"width":768,"height":448,"fps":24,"frames":313,"seed":966282255506842788,"output_dir":"<root>\\\\media\\\\staging\\\\e0001-r000005-action","prefix":{"path":"<root>\\\\media\\\\published\\\\e0001-r000004-action\\\\action.mp4","start_frame":263,"frames":24,"strength":1.0}}\n',
    '{"protocol":1,"type":"render","job_id":"e0002-r000007-action","revision":7,"mode":"continuation","model_bundle_id":"ltx25-distilled@0123456789ab","prompt":"Test prompt for: nods. The camera holds a static frame.","conditioning":[{"path":"<root>\\\\media\\\\published\\\\e0002-r000006-anchor\\\\anchor.png","frame_idx":0,"binding":"replace","strength":1.0},{"path":"<root>\\\\media\\\\published\\\\e0002-r000006-anchor\\\\anchor.png","frame_idx":-121,"binding":"guide","strength":1.0}],"width":768,"height":448,"fps":24,"frames":289,"seed":780341703439585985,"output_dir":"<root>\\\\media\\\\staging\\\\e0002-r000007-action"}\n',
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

    def __init__(self, root: Path) -> None:
        self.root = root
        self.media = FakeMedia(root / "media")
        self.db = root / "data" / "state.sqlite3"
        self.image = root / "table.png"
        Image.new("RGB", (64, 48), (120, 90, 60)).save(self.image)
        self.log: list = []
        self.runtime: SceneRuntime | None = None

    def start(self) -> SceneRuntime:
        self.renderer = SwitchRenderer(self.log)
        self.stills = LoggedStills(self.log)
        self.director = HoldDirector()
        store = SqliteSceneStore.open(self.db, MediaRoots.of(self.media))
        self.runtime = SceneRuntime(director=self.director, renderer=self.renderer, media=self.media, gpu_bundle_id=GPU,
                                    store=store,
                                    stills=self.stills, fixed_length=recipe.SEGMENT_FRAMES)  # fmt: skip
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


# --- the model record --------------------------------------------------------------------------------------------


def test_the_scene_model_record_round_trips() -> None:
    default = scene_models.SceneModel(GPU)
    listed = scene_models.SceneModel(GPU, "ltx-2.5", (("transformer", "my.safetensors"),))
    for model in (default, listed):
        assert scene_models.SceneModel.from_json(json.loads(json.dumps(model.to_json()))) == model
    assert default.to_json() == {"bundle_id": GPU}
    assert listed.to_json() == {"bundle_id": GPU, "video_model": "ltx-2.5",
                                "overrides": [{"kind": "transformer", "name": "my.safetensors"}]}  # fmt: skip
    assert scene_models.view(None) is None
    assert scene_models.SceneModel.from_json(None) is None and scene_models.SceneModel.from_json({"x": 1}) is None


# --- the requests: nothing changed ---------------------------------------------------------------------------------


def test_the_requests_are_the_pre_i8_bytes_and_nothing_restarts(tmp_path) -> None:  # noqa: ANN001
    renderer = SwitchRenderer()
    assert byte_scenario.run(tmp_path, renderer) == GOLDEN
    assert renderer.switches == []


def test_a_default_scene_is_recorded_with_its_bundle_and_never_switches(site: Site) -> None:
    rt = site.start()
    opening = site.published(rt.submit_seed(site.image, SEED))
    site.published(rt.submit_instruction("pours the wine"))
    assert site.session_model(opening.epoch) == scene_models.SceneModel(GPU)
    assert rt.scene_model_view() == {"bundle_id": GPU, "video_model": None, "overrides": None,
                                     "overrides_text": None}  # fmt: skip
    assert site.renderer.switches == [] and all(r.model_bundle_id == GPU for r in site.renderer.requests)
    assert not any(e.kind.startswith("gpu.bundle") for e in rt.events_after(0))
    assert "model_switch" not in opening.recipe
