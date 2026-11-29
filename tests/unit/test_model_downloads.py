"""W16: every operation that needs a model that is not on disk asks, downloads it, verifies it and goes ahead; a no means
that operation does not happen.

The Owner: "Yes, if we need it for an operation, it needs to be downloaded. It's fine to confirm, but if they say no, no
training will happen." and, for the other operations: "Yes, same rule."

The downloads are real (the app's download child, ``models/fetch_child.py``, in its own process, against W11's local fake
Hub with one small fixture model per operation: ``download_fakes.py``; the face detector is a URL file from the same
server). The app runs as the API rigs do (fake director, renderer and media; ``test_cast.CastRig``) with the app's shared
download service over the fixture models (``runtime.downloads``). No GPU, no network, no Hugging Face.
"""

from __future__ import annotations

import json
import shutil
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

import i_am_the_director_now.domain.end_hold as end_hold
import i_am_the_director_now.domain.scene_model as scene_models
from i_am_the_director_now.cast.library import CastLibrary
from i_am_the_director_now.domain.runtime import SceneRuntime
from i_am_the_director_now.domain.runtime_bundles import GpuSelection, HoldOptions
from i_am_the_director_now.domain.runtime_downloads import LENGTH_DECLINED
from i_am_the_director_now.domain.runtime_startup import NO_VIDEO_BUNDLE
from i_am_the_director_now.models.hub_account import HubAccount
from i_am_the_director_now.imagegen import detect, start_jobs
from i_am_the_director_now.imagegen import jobs as sheet_jobs
from i_am_the_director_now.imagegen.sheets import SheetLibrary
from i_am_the_director_now.inference import recipe
from i_am_the_director_now.inference.protocol import LengthResult
from i_am_the_director_now.models import downloader
from i_am_the_director_now.models import downloads as dl
from i_am_the_director_now.models.reference_adapter import UNAVAILABLE_NO_ADAPTER
from i_am_the_director_now.models.reference_sheet import UNAVAILABLE_NO_SHEET_LORA
from i_am_the_director_now.persistence.store import MediaRoots, SqliteSceneStore
from i_am_the_director_now.settings import Settings
from i_am_the_director_now.steering.prompts import PromptCatalog

from . import imagegen_fakes as fakes
from .byte_scenario import ADAPTER, HOLD_MSR, HOLD_SHEET, SHEET
from .download_fakes import APP_SPECS, FakeHub, FakeHubLibrary, app_path, install, installed
from .test_api import GPU, REPO, TIMEOUT, FakeRenderer, _jpeg, _seed
from .test_cast import CastRig, FakeDetector, _png_bytes
from .test_end_hold import FakeStills
from .test_training import _client, _ready_actor

COMMANDS = ("python", "bootstrap", "--bundle", "hf auth", ".venv", "models fetch", "restart the app")


@pytest.fixture
def hub():
    server = FakeHub()
    yield server
    server.release.set()
    server.shutdown()
    server.server_close()


# --- the rig ----------------------------------------------------------------------------------------------------------


class LengthRenderer(FakeRenderer):
    """The fake renderer with the GPU worker's length port: a predicted length only once the length model is on disk
    (the worker picks a downloaded head up at its next prediction, ``Worker.length``)."""

    def __init__(self, head_installed) -> None:  # noqa: ANN001
        super().__init__()
        self.head_installed = head_installed
        self.predictions: list[bool] = []

    def predict_length(self, request, *, timeout_s: float) -> LengthResult:  # noqa: ANN001
        ok = self.head_installed()
        self.predictions.append(ok)
        if not ok:
            return LengthResult(request.job_id, None, "the duration head is not installed", None, 1.0)
        return LengthResult(request.job_id, 6.0, None, "fixture-head@0123456789ab", 1.0)


class DiskStills(FakeStills):
    """The end-still maker whose image model is there once the klein fixture is on disk."""

    def __init__(self, klein_installed) -> None:  # noqa: ANN001
        super().__init__()
        self.klein_installed = klein_installed

    @property
    def has_model(self) -> bool:  # FakeStills reads it
        return self.klein_installed()

    @has_model.setter
    def has_model(self, value: bool) -> None:
        pass


class W16Rig(CastRig):
    """The API rig (cast, fake director and renderer) with the app's download service over the fixture models.

    ``ingredients``: the reference-sheet IC-LoRA is installed (identity hold's Ingredients mechanism) while the official
    transformer is not; the models are selected again (``reselect``, the app's reload path) from what is on disk."""

    def __init__(self, root: Path, hub: FakeHub, *, ingredients: bool = False, preinstall=(),  # noqa: ANN001
                 detector: bool = True, video: bool = True, library: FakeHubLibrary | None = None) -> None:  # fmt: skip
        super().__init__(root, loras=())
        self.settings = Settings(repo_root=root, port=self.settings.port, state_root=root / "state")
        shutil.copytree(REPO / "config" / "guidance", root / "config" / "guidance", dirs_exist_ok=True)
        self.hub = hub
        self.ingredients = ingredients
        # The face detector is there unless a test asks about it (W16b: a new scene's crop asks for it too).
        self.preinstall = tuple(preinstall) + (("face-detector",) if detector else ())
        self.renderer = LengthRenderer(lambda: installed(self.settings, "duration-head"))
        self.stills = DiskStills(lambda: installed(self.settings, "flux2-klein-4b"))
        self.reselected = 0
        self.detectors_built = 0
        self.slots = {k: fakes.image_slot(root / "slots" / k, qwen=False, flux=k != "none", lora=False)
                      for k in ("none", "klein", "green")}  # fmt: skip
        fakes.outpaint_lora(self.slots["green"] / "flux2-klein-4b" / "lora")
        self.image_jobs: list = []
        # W16c: the launch has the video model unless ``video`` is False; the Hugging Face sign-in is a fake library
        # (signed in, every fixture license accepted, unless a test hands in its own).
        self.video = video
        self.library = library or FakeHubLibrary(
            signed_in=True, accepted={spec.repo_id for spec in APP_SPECS.values()} | {"org/dev"})

    # -- what is on disk -------------------------------------------------------------------------------------------

    def scan(self, settings) -> detect.ImageModels:  # noqa: ANN001
        if not installed(self.settings, "flux2-klein-4b"):
            return detect.scan(self.slots["none"])
        green = installed(self.settings, "flux2-klein-4b-outpaint")
        return detect.scan(self.slots["green" if green else "klein"])

    def make_detector(self) -> FakeDetector:  # the cast's detector factory: the face detector must be on disk
        if not installed(self.settings, "face-detector"):
            raise RuntimeError("the face detector is not installed")
        self.detectors_built += 1
        return FakeDetector()

    def hold_options(self) -> HoldOptions:
        adapter = ADAPTER if installed(self.settings, "licon-msr-v2") else None
        sheet = SHEET if self.ingredients else None
        official = installed(self.settings, "ltx")
        bundles: dict = {False: GPU}
        if adapter is not None:
            bundles["msr"] = HOLD_MSR
        if sheet is not None and official:
            bundles["ingredients"] = HOLD_SHEET
        if adapter is None and sheet is None:
            return HoldOptions(None, UNAVAILABLE_NO_ADAPTER, None, UNAVAILABLE_NO_SHEET_LORA, None, None)
        return HoldOptions(adapter, "MSR" if adapter else UNAVAILABLE_NO_ADAPTER, sheet, "Ingredients", bundles, None,
                           None if official or sheet is None else scene_models.NOT_INSTALLED)  # fmt: skip

    def reselect(self, picks=None) -> GpuSelection:  # noqa: ANN001
        from i_am_the_director_now.models.resolver import BundleUnavailableError

        if not self.video and not installed(self.settings, "ltx"):
            raise BundleUnavailableError("Model bundle 'ltx' is not installed and verified.")
        self.reselected += 1
        return GpuSelection(GPU, (), self.hold_options(), None)

    # -- the app ---------------------------------------------------------------------------------------------------

    def factory(self, settings):  # noqa: ANN001, ANN201
        for name in self.preinstall:
            install(settings, name)
        cast_root = settings.cast_dir
        store = SqliteSceneStore.open(settings.state_db_file, MediaRoots.of(self.media, cast_root))
        cast = CastLibrary(cast_root, store, detector_factory=self.make_detector, captioner=self.captioner)
        cast.sheets = SheetLibrary(cast_root, store)
        prompts = PromptCatalog.open(settings.config_dir, REPO / "config" / "director.system.default.md")
        self.runtime = SceneRuntime(director=self.director, renderer=self.renderer, media=self.media,
                                    gpu_bundle_id=GPU if self.video else NO_VIDEO_BUNDLE,
                                    store=store, prompts=prompts, cast=cast, reselect=self.reselect, stills=self.stills,
                                    **self.hold_options().runtime_kwargs())  # fmt: skip
        from .download_fakes import make_app_downloads

        self.runtime.hub_account = HubAccount(self.library)
        self.runtime.downloads = make_app_downloads(settings, self.hub, access=self.runtime.hub_account.check_access)
        self.runtime.video_model_missing = not self.video
        self.runtime.start_images = start_jobs.StartImageRunner(
            settings, self.runtime, root=Path(self.media.uploads_root).parent / start_jobs.ROOT_DIR, actors=cast.sheets,
            spawn=fakes.spawner(fakes.paints_start, seen=self.image_jobs), scan=self.scan, poll_s=0.01, store=store,
            cutout_model=lambda s: fakes.CUTOUT_MODEL if installed(self.settings, "birefnet") else fakes.NO_CUTOUT_MODEL)  # fmt: skip
        self.runtime.sheets = sheet_jobs.SheetRunner(
            settings, cast.sheets, self.runtime, spawn=fakes.spawner(fakes.by_command(), seen=self.image_jobs),
            scan=self.scan, poll_s=0.01, store=store, cutout_model=lambda s: fakes.CUTOUT_MODEL,
            cutout_installed=lambda s: installed(self.settings, "birefnet"))  # fmt: skip
        return self.runtime

    # -- waiting ---------------------------------------------------------------------------------------------------

    def wait_download(self, timeout: float = TIMEOUT) -> dict | None:
        """The download ended and the operation it was for ran; its view (None: it verified, nothing to say)."""
        downloads = self.runtime.downloads
        assert downloads.wait_idle(timeout), "the download did not end"
        return downloads.view()

    def wait_scene(self, timeout: float = TIMEOUT) -> int:
        deadline = time.monotonic() + timeout
        while not self.runtime.snapshot().epoch:
            assert time.monotonic() < deadline, "no scene started"
            threading.Event().wait(0.02)
        return self.runtime.snapshot().epoch

    def opening(self):  # noqa: ANN201
        epoch = self.wait_scene()
        revision = next(r.revision for r in self.runtime.snapshot().records if r.epoch == epoch)
        return self.wait_published(revision)

    def requested(self) -> list[str]:
        """The repository files the fake Hub was asked for (nothing else was downloaded)."""
        return sorted({p.split("/resolve/")[0] if "/resolve/" in p else p for p in self.hub.requests
                       if "/auth-check" not in p})  # fmt: skip


@pytest.fixture
def make_rig(tmp_path, hub):
    made: list[W16Rig] = []

    def make(**kw) -> W16Rig:
        rig = W16Rig(tmp_path / f"rig{len(made)}", hub, **kw)
        made.append(rig)
        return rig

    yield make


def _answer(c, download: str):  # noqa: ANN001, ANN202
    """The new-scene form sent again with the Owner's answer (``download`` true / false)."""
    files = {"image": ("photo.jpg", _jpeg(), "image/jpeg")}
    return c.post("/api/seed", files=files, data={"seed_prompt": "she smiles", "download": download})


def _placed_seed(c, image: bytes | None = None, download: str | None = None):  # noqa: ANN001, ANN202
    """A new scene whose crop the Owner placed (the proposal's window sent back as the frame): no face detection."""
    image = image if image is not None else _jpeg()
    box = c.post("/api/seed/frame", files={"image": ("photo.jpg", image, "image/jpeg")}).json()["box"]
    files = {"image": ("photo.jpg", image, "image/jpeg")}
    data = {"seed_prompt": "she smiles", "frame": json.dumps(box), **({} if download is None else {"download": download})}
    return c.post("/api/seed", files=files, data=data)


def _no_command(text: str | None) -> None:
    assert text is not None and not any(c in text for c in COMMANDS), text


def _offer(response) -> dict:  # noqa: ANN001
    assert response.status_code == 409, response.text
    offer = response.json()["models_needed"]
    _no_command(offer["text"])
    _no_command(offer["no_text"])
    return offer


# --- (1) automatic segment lengths ----------------------------------------------------------------------------------


def test_length_yes_starts_the_scene_after_the_download_with_a_predicted_length(make_rig) -> None:
    rig = make_rig()
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        offer = _offer(_seed(c, prompt="she smiles"))
        assert offer["operation"] == dl.LENGTH and [m["name"] for m in offer["models"]] == ["duration-head"]
        assert offer["text"].startswith("Automatic segment lengths need a model that isn't downloaded yet: Fixture "
                                        "duration-head (")  # fmt: skip
        assert rig.runtime.snapshot().epoch == 0 and rig.requested() == []  # nothing started, nothing downloaded
        r = _answer(c, "true")
        assert r.status_code == 202 and r.json()["download"]["operation"] == dl.LENGTH, r.text
        assert rig.wait_download() is None  # verified, then the scene started
        opening = rig.opening()
    assert opening.recipe["length"]["source"] == "duration-head"  # the waiting start rendered with a predicted length
    assert installed(rig.settings, "duration-head") and rig.requested() == ["org/duration-head"]
    with _client(rig) as c:  # a later direction asks nothing: the length model is there
        assert c.get("/").status_code == 200
        r = c.post("/api/scene", json={"instruction": "she waves"})
        assert r.status_code == 202, r.text


def test_length_no_renders_the_scene_at_10s_says_so_and_asks_at_most_once(make_rig) -> None:
    rig = make_rig()
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        _offer(_seed(c, prompt="she smiles"))
        r = _answer(c, "false")
        assert r.status_code == 202, r.text
        opening = rig.opening()
        assert opening.recipe["length"] == {"frames": recipe.LENGTH_FALLBACK_FRAMES,
                                            "seconds": recipe.LENGTH_FALLBACK_FRAMES / recipe.FPS, "source": "fallback",
                                            "predicted_s": None, "reason": LENGTH_DECLINED}  # fmt: skip
        r = c.post("/api/scene", json={"instruction": "she waves"})  # the same scene: not asked again
        assert r.status_code == 202, r.text
        cont = rig.wait_published(r.json()["revision"])
        assert cont.recipe["length"]["reason"] == LENGTH_DECLINED
        assert rig.renderer.predictions == []  # the scene renders at 10 s without asking the worker
        assert rig.runtime.store.load_preferences()["length_model_declined"] == [opening.epoch]  # kept with the scene
    assert rig.requested() == [] and not installed(rig.settings, "duration-head")


def test_length_is_asked_at_a_direction_of_a_scene_that_never_answered(make_rig) -> None:
    rig = make_rig(preinstall=("duration-head",))
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        r = _seed(c, prompt="she smiles")  # the head is there: no question
        assert r.status_code == 202, r.text
        rig.wait_published(r.json()["revision"])
        app_path(rig.settings, "duration-head").unlink()  # gone since (a scene of before, restored)
        offer = _offer(c.post("/api/scene", json={"instruction": "she waves"}))
        assert offer["operation"] == dl.LENGTH
        r = c.post("/api/scene", json={"instruction": "she waves", "download": False})
        assert r.status_code == 202, r.text
        assert rig.wait_published(r.json()["revision"]).recipe["length"]["reason"] == LENGTH_DECLINED
        r = c.post("/api/scene", json={"instruction": "she sits"})  # once per scene
        assert r.status_code == 202, r.text


# --- (2) Preserve styling -------------------------------------------------------------------------------------------


def test_preserve_styling_switch_yes_turns_on_after_the_download_and_no_stays_off(make_rig) -> None:
    rig = make_rig(preinstall=("duration-head",))
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        rig.wait_published(_seed(c, prompt="she smiles").json()["revision"])
        offer = _offer(c.put("/api/scene/hold", json={"enabled": True}))
        assert offer["operation"] == dl.HOLD and [m["name"] for m in offer["models"]] == ["flux2-klein-4b"]
        assert c.get("/api/state").json()["hold"]["enabled"] is False
        r = c.put("/api/scene/hold", json={"enabled": True, "download": False})  # no: the switch stays off
        assert r.status_code == 200 and r.json()["hold"]["enabled"] is False and r.json()["declined"] is True
        assert rig.requested() == []
        r = c.put("/api/scene/hold", json={"enabled": True, "download": True})
        assert r.status_code == 202 and r.json()["download"]["running"] is True and r.json()["hold"]["enabled"] is False
        assert rig.wait_download() is None
        assert c.get("/api/state").json()["hold"]["enabled"] is True  # on once the image model verified
    assert installed(rig.settings, "flux2-klein-4b")


def test_a_direction_asking_to_preserve_styling_asks_and_no_sends_it_unheld(make_rig) -> None:
    rig = make_rig(preinstall=("duration-head",))
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        rig.wait_published(_seed(c, prompt="she smiles").json()["revision"])
        offer = _offer(c.post("/api/scene", json={"instruction": "she waves", "hold": True}))
        assert offer["operation"] == dl.HOLD
        r = c.post("/api/scene", json={"instruction": "she waves", "hold": True, "download": False})
        assert r.status_code == 202 and r.json()["hold"] is False, r.text
        record = rig.wait_published(r.json()["revision"])
        assert record.recipe[end_hold.RECORD_KEY]["requested"] is False  # the direction is not held
        r = c.post("/api/scene", json={"instruction": "she sits", "hold": True, "download": True})
        assert r.status_code == 202 and r.json()["waiting"] is True, r.text  # sent when the model is there
        assert rig.wait_download() is None
        deadline = time.monotonic() + TIMEOUT
        while not any(x.instruction == "she sits" for x in rig.runtime.snapshot().records):
            assert time.monotonic() < deadline
            threading.Event().wait(0.02)
        held = next(x for x in rig.runtime.snapshot().records if x.instruction == "she sits")
        assert rig.wait_published(held.revision).recipe[end_hold.RECORD_KEY]["requested"] is True


def test_the_new_scene_switch_asks_and_yes_downloads(make_rig) -> None:
    rig = make_rig()
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        offer = _offer(c.put("/api/next-scene", json={"preparing": True, "hold": True}))
        assert offer["operation"] == dl.HOLD
        r = c.put("/api/next-scene", json={"preparing": True, "hold": True, "download": False})
        assert r.status_code == 200 and rig.requested() == []
        r = c.put("/api/next-scene", json={"preparing": True, "hold": True, "download": True})
        assert r.status_code == 202 and r.json()["download"]["operation"] == dl.HOLD
        assert rig.wait_download() is None and installed(rig.settings, "flux2-klein-4b")
        assert c.put("/api/next-scene", json={"preparing": True, "hold": True}).status_code == 200  # no question now


# --- (3) reference sheets -------------------------------------------------------------------------------------------


def _wait_image_job(runner) -> dict:  # noqa: ANN001
    deadline = time.monotonic() + TIMEOUT
    while runner.running:
        assert time.monotonic() < deadline
        threading.Event().wait(0.02)
    return runner.view()


def test_a_sheet_asks_for_its_models_yes_makes_it_after_the_download_and_no_makes_none(make_rig) -> None:
    rig = make_rig(preinstall=("face-detector",))
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        aid = _ready_actor(c, photos=2)["actor_id"]
        sheets = c.get("/api/cast").json()["sheets"]
        assert sheets["available"] is False and sheets["download"] is True  # Make stays pressable: it asks
        offer = _offer(c.post(f"/api/cast/actors/{aid}/sheet"))
        assert offer["operation"] == dl.SHEET
        assert sorted(m["name"] for m in offer["models"]) == ["birefnet", "flux2-klein-4b"]  # cut-outs, the model
        r = c.post(f"/api/cast/actors/{aid}/sheet", json={"download": False})
        assert r.status_code == 409 and r.json()["detail"] == dl.OPERATIONS[dl.SHEET].no
        assert rig.image_jobs == [] and rig.requested() == []
        r = c.post(f"/api/cast/actors/{aid}/sheet", json={"download": True})
        assert r.status_code == 202 and r.json()["download"]["count"] == 2, r.text
        assert rig.wait_download() is None
        view = _wait_image_job(rig.runtime.sheets)
    assert [p.args[-3] for p in rig.image_jobs] == ["cutout", "render"]  # cut out, never the original photos
    assert view["last"][aid]["state"] == "done"


# --- (4) Generate and Fit -------------------------------------------------------------------------------------------


def _start_image(c, mode: str, **fields):  # noqa: ANN001, ANN202
    parts = {k: (None, str(v).lower() if isinstance(v, bool) else v) for k, v in {"mode": mode, **fields}.items()}
    if mode == "fit":
        parts["image"] = ("tall.png", _png_bytes((600, 1050), (90, 120, 150)), "image/png")
    return c.post("/api/seed/start-image", files=parts)  # multipart, as the page's FormData


def test_generate_asks_for_klein_yes_makes_the_picture_after_the_download_and_no_makes_none(make_rig) -> None:
    rig = make_rig()
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        generate = next(m for m in c.get("/api/seed/start-image").json()["modes"] if m["id"] == "generate")
        assert generate["available"] is False and generate["download"] is True  # the page lets it be pressed
        offer = _offer(_start_image(c, "generate", text="A quiet kitchen at dawn."))
        assert offer["operation"] == dl.GENERATE and [m["name"] for m in offer["models"]] == ["flux2-klein-4b"]
        r = _start_image(c, "generate", text="A quiet kitchen at dawn.", download=False)
        assert r.status_code == 409 and r.json()["detail"] == dl.OPERATIONS[dl.GENERATE].no
        assert rig.image_jobs == [] and rig.requested() == []
        r = _start_image(c, "generate", text="A quiet kitchen at dawn.", download=True)
        assert r.status_code == 202 and r.json()["download"]["operation"] == dl.GENERATE
        assert rig.wait_download() is None
        view = _wait_image_job(rig.runtime.start_images)
    assert view["last"]["state"] == "done" and view["result"]["mode"] == "generate"


def test_fit_with_outpaint_asks_for_klein_and_its_lora_and_blurred_sides_needs_none(make_rig) -> None:
    rig = make_rig()
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        r = _start_image(c, "fit", fit_mode="blurred")  # the Owner's own choice: no model, no question
        assert r.status_code == 202, r.text
        offer = _offer(_start_image(c, "fit", fit_mode="outpaint"))
        assert offer["operation"] == dl.FIT
        assert [m["name"] for m in offer["models"]] == ["flux2-klein-4b", "flux2-klein-4b-outpaint"]
        r = _start_image(c, "fit", fit_mode="outpaint", download=False)
        assert r.status_code == 409 and r.json()["detail"] == dl.OPERATIONS[dl.FIT].no and rig.requested() == []
        r = _start_image(c, "fit", fit_mode="outpaint", download=True)
        assert r.status_code == 202, r.text
        assert rig.wait_download() is None
        view = _wait_image_job(rig.runtime.start_images)
    assert view["last"]["state"] == "done" and view["result"]["fit_mode"] == "outpaint"
    assert len(rig.image_jobs) == 1  # the outpaint render (blurred sides used no model)


# --- (5) identity hold, without a restart ---------------------------------------------------------------------------


def test_identity_hold_yes_downloads_the_adapter_and_turns_on_without_a_restart(make_rig) -> None:
    rig = make_rig(preinstall=("duration-head",))
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        runtime = rig.runtime
        offer = _offer(c.put("/api/settings/identity-hold", json={"enabled": True}))
        assert offer["operation"] == dl.IDENTITY and [m["name"] for m in offer["models"]] == ["licon-msr-v2"]
        r = c.put("/api/settings/identity-hold", json={"enabled": True, "download": False})
        assert r.status_code == 200 and r.json()["identity_hold"]["enabled"] is False and rig.requested() == []
        r = c.put("/api/settings/identity-hold", json={"enabled": True, "download": True})
        assert r.status_code == 202 and r.json()["download"]["operation"] == dl.IDENTITY
        assert rig.wait_download() is None
        hold = c.get("/api/settings").json()["identity_hold"]
        assert hold["enabled"] is True and hold["available"] is True and hold["mechanism"] == "msr"
        assert rig.reselected == 1 and rig.runtime is runtime  # the reload path, the same running app
        opening = rig.wait_published(_seed(c, prompt="she smiles").json()["revision"])
    assert rig.renderer.requests[-1].model_bundle_id == HOLD_MSR  # renders through the downloaded adapter
    assert rig.renderer.requests[-1].reference_adapter is not None and opening.recipe["reference_mode"] == "msr"


# --- (6) this scene's model ----------------------------------------------------------------------------------------


def test_a_scene_on_the_official_transformer_asks_yes_starts_it_there_and_no_does_not_start(make_rig) -> None:
    rig = make_rig(ingredients=True, preinstall=("duration-head",))
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        r = c.put("/api/settings/identity-hold", json={"enabled": True, "mechanism": "ingredients"})
        assert r.status_code == 200, r.text
        offer = _offer(_seed(c, prompt="she smiles"))
        assert offer["operation"] == dl.SCENE_MODEL and [m["name"] for m in offer["models"]] == ["ltx"]
        r = _answer(c, "false")
        assert r.status_code == 409 and r.json()["detail"] == dl.OPERATIONS[dl.SCENE_MODEL].no
        assert rig.runtime.snapshot().epoch == 0 and rig.requested() == []  # no scene, nothing downloaded
        r = _answer(c, "true")
        assert r.status_code == 202, r.text
        assert rig.wait_download() is None
        epoch = rig.wait_scene()
        model = scene_models.SceneModel.from_json(rig.runtime.store.session(epoch).model)
    assert model is not None and model.ingredients and model.bundle_id == HOLD_SHEET  # the official bundle
    assert rig.reselected == 1  # selected again after the download: no restart


# --- (7) face detection ---------------------------------------------------------------------------------------------


def test_face_detection_asks_once_yes_finds_the_waiting_faces_and_no_leaves_the_boxes_to_draw(make_rig) -> None:
    rig = make_rig(detector=False)
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        actor = next(a for a in c.post("/api/cast/actors", json={"name": "Ada"}).json()["actors"])
        r = c.post(f"/api/cast/actors/{actor['actor_id']}/photos", files={"image": ("p.png", _png_bytes(), "image/png")})
        assert r.status_code == 200, r.text
        offer = r.json()["models_needed"]
        _no_command(offer["text"])
        assert offer["operation"] == dl.DETECTION and [m["name"] for m in offer["models"]] == ["face-detector"]
        photo = r.json()["actors"][0]["photos"][0]
        assert photo["faces"] == [] and photo["box"] is None  # waiting: drawn by hand, as today
        r = c.post("/api/downloads/detection", json={"download": True})
        assert r.status_code == 202 and r.json()["download"]["operation"] == dl.DETECTION
        assert rig.wait_download() is None
        photo = c.get("/api/cast").json()["actors"][0]["photos"][0]
    assert len(photo["faces"]) == 1 and photo["box"] is not None  # found after the download, the one face chosen
    assert installed(rig.settings, "face-detector") and rig.requested() == ["zoo/face-fixture.onnx"]


def test_face_detection_no_is_remembered_for_the_launch(make_rig) -> None:
    rig = make_rig(detector=False)
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        actor = next(a for a in c.post("/api/cast/actors", json={"name": "Ada"}).json()["actors"])
        add = lambda: c.post(f"/api/cast/actors/{actor['actor_id']}/photos",  # noqa: E731
                             files={"image": ("p.png", _png_bytes(), "image/png")})  # fmt: skip
        assert "models_needed" in add().json()
        r = c.post("/api/downloads/detection", json={"download": False})
        assert r.status_code == 200 and r.json() == {"download": None, "declined": True}
        assert "models_needed" not in add().json()  # one ask
        files = {"image": ("ref.png", _png_bytes(), "image/png")}
        assert "models_needed" not in c.post("/api/references", files=files, data={"label": "Ada"}).json()
    assert rig.requested() == [] and rig.detectors_built == 0


def test_a_reference_picture_asks_and_yes_finds_its_faces(make_rig) -> None:
    rig = make_rig(preinstall=("duration-head",), detector=False)
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        rig.wait_published(_placed_seed(c).json()["revision"])  # the Owner placed the crop: no face needed
        files = {"image": ("ref.png", _png_bytes(), "image/png")}
        r = c.post("/api/references", files=files, data={"label": "Ada"})
        assert r.status_code == 200 and r.json()["models_needed"]["operation"] == dl.DETECTION, r.text
        assert rig.runtime.references()[0].person.detector is None
        assert c.post("/api/downloads/detection", json={"download": True}).status_code == 202
        assert rig.wait_download() is None
        person = rig.runtime.references()[0].person
    assert person.detector == "fake-detector" and len(person.faces) == 1 and person.face == 0


# --- one shared download ------------------------------------------------------------------------------------------


def test_one_download_at_a_time_across_training_and_a_scene(make_rig, hub) -> None:
    from i_am_the_director_now.models import training_assets as assets
    from i_am_the_director_now.training import jobs as training_jobs

    from .download_fakes import DEV_ASSET
    from .training_fakes import FakeChild, fake_detect, plenty_memory, train_ok

    rig = make_rig(preinstall=("face-detector",))
    hub.hold_after = 1024 * 1024  # the training's 3 MiB transformer (W11's fixture) waits mid-way
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        rt = rig.runtime
        rt.training = training_jobs.TrainingRunner(  # W11's training on the app's one download service
            rig.settings, rt.store, rt.cast, rt, spawn=lambda args, **kw: FakeChild(args, script=train_ok, **kw),
            environment=lambda s, log: Path("python.exe"), assets=lambda s: assets.verified_transformer(s, DEV_ASSET),
            base_files=lambda s: (Path("te"), Path("vae")), detect=fake_detect, measure=plenty_memory, steps=6,
            checkpoint_every=3, poll_s=0.01, downloads=rt.downloads)  # fmt: skip
        ada = _ready_actor(c, photos=9)["actor_id"]
        r = c.post(f"/api/cast/actors/{ada}/train", json={"download": True})
        assert r.status_code == 202 and r.json()["training"]["download"]["operation"] == dl.TRAINING
        # A scene operation meanwhile: its question is asked, but its yes waits for the one download.
        r = c.put("/api/settings/identity-hold", json={"enabled": True, "download": True})
        assert r.status_code == 409 and r.json()["detail"] == ("The models for Ada's training are downloading; one "
                                                                "download runs at a time.")  # fmt: skip
        assert c.get("/api/downloads").json()["download"]["operation"] == dl.TRAINING
        assert c.get("/api/state").json()["download"]["operation"] == dl.TRAINING  # the page's bar
        r = _answer(c, "true")  # a scene too
        assert r.status_code == 409 and "one download runs at a time" in r.json()["detail"]
        assert c.post("/api/downloads/cancel").status_code == 200  # Cancel: the training never starts
        view = c.get("/api/downloads").json()["download"]
        assert view["state"] == "cancelled" and view["operation"] == dl.TRAINING
        assert c.post("/api/downloads/cancel").status_code == 200  # dismissed
        hub.hold_after = None
        hub.release.set()
        # Now the scene's own download runs, and the training's Train says one runs.
        r = c.put("/api/settings/identity-hold", json={"enabled": True, "download": True})
        assert r.status_code == 202 and r.json()["download"]["operation"] == dl.IDENTITY
        assert rig.wait_download() is None
        assert c.get("/api/settings").json()["identity_hold"]["enabled"] is True


def test_a_failed_download_installs_nothing_and_retry_downloads_then_runs_the_operation(make_rig, hub) -> None:
    rig = make_rig(preinstall=("duration-head",))
    hub.corrupt.add(APP_SPECS["licon-msr-v2"].files[0])
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        assert c.put("/api/settings/identity-hold", json={"enabled": True, "download": True}).status_code == 202
        view = rig.wait_download()
        assert view["state"] == "failed" and view["kind"] == "mismatch" and view["operation"] == dl.IDENTITY
        assert view["message"] == ("The downloaded Fixture licon-msr-v2 did not match its pinned checksum, so it was "
                                   "deleted. Nothing was installed and identity hold stays off.")  # fmt: skip
        _no_command(view["message"])
        assert not installed(rig.settings, "licon-msr-v2")
        folder = app_path(rig.settings, "licon-msr-v2").parent
        assert not downloader.staging_dir(folder).exists()  # nothing half-installed
        assert c.get("/api/settings").json()["identity_hold"]["enabled"] is False
        hub.corrupt.clear()
        r = c.post("/api/downloads/retry")
        assert r.status_code == 202 and r.json()["download"]["operation"] == dl.IDENTITY
        assert rig.wait_download() is None
        assert c.get("/api/settings").json()["identity_hold"]["enabled"] is True  # the operation ran after it
        assert c.post("/api/downloads/retry").status_code == 409  # nothing left to retry


def test_a_url_model_is_staged_verified_and_placed_and_a_restart_clears_its_leftovers(make_rig, hub) -> None:
    rig = make_rig(detector=False)
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        downloads = rig.runtime.downloads
        hub.files["zoo/face-fixture.onnx"] = b"x" * len(hub.files["zoo/face-fixture.onnx"])  # same size, other bytes
        downloads.start(dl.DETECTION, lambda: None)
        view = rig.wait_download()
        assert view["state"] == "failed" and view["kind"] == "mismatch"
        assert "the connection" not in view["message"] and not installed(rig.settings, "face-detector")
        staging = downloader.staging_dir(app_path(rig.settings, "face-detector").parent)
        staging.mkdir(parents=True)
        (staging / "face-fixture.onnx").write_bytes(b"partial")  # what a killed child leaves
    from .download_fakes import make_app_downloads

    again = make_app_downloads(rig.settings, hub)  # the next launch
    assert "face-detector" in again.recovered and not staging.exists()


def test_every_operation_says_what_no_means_and_names_no_terminal_command(tmp_path) -> None:
    for op in dl.OPERATIONS.values():
        _no_command(op.no)
        _no_command(op.nothing)
        _no_command(dl.offer_text([{"label": "X", "bytes": 3_800_000}], op.id))
    for kind in dl.FAILURES:
        _no_command(dl.failure_text(kind, "X", "org/x"))
    assert dl.offer_text([{"label": "LTX-2.5 length model", "bytes": 3_843_690}], dl.LENGTH) == (
        "Automatic segment lengths need a model that isn't downloaded yet: LTX-2.5 length model (4 MB). Download it "
        "now? What is waiting renders when it's ready, with a predicted length.")  # fmt: skip
    names = {r.name: set(r.operations) for r in dl.app_requirements()}
    assert names == {"ltx-dev-transformer": {dl.TRAINING}, "birefnet": {dl.TRAINING, dl.SHEET, dl.GENERATE},
                     "duration-head": {dl.LENGTH}, "flux2-klein-4b": {dl.HOLD, dl.SHEET, dl.GENERATE, dl.FIT},
                     "flux2-klein-4b-outpaint": {dl.FIT}, "licon-msr-v2": {dl.IDENTITY},
                     "ic-lora-ingredients": {dl.IDENTITY}, "ltx": {dl.SCENE_MODEL, dl.VIDEO},
                     "face-detector": {dl.DETECTION}, "director": {dl.DIRECTOR, dl.TRAINING},
                     "training-environment": {dl.TRAINING},
                     "ltx-nvfp4-transformer": {dl.VIDEO_OPTION}}  # fmt: skip (S14: asked for in Settings only)
    from i_am_the_director_now.models.face_detector import YUNET

    detector = next(r for r in dl.app_requirements() if r.url is not None)
    assert (detector.url.url, detector.url.bytes, detector.url.sha256) == (YUNET.url, YUNET.size, YUNET.sha256)


def test_the_gpu_worker_picks_up_a_length_model_downloaded_after_it_started(monkeypatch) -> None:
    """(1) without a restart: the worker's length request finds a head installed since it started
    (``Worker.length`` -> ``engine.refresh_duration_head``)."""
    from i_am_the_director_now.inference import worker as worker_mod
    from i_am_the_director_now.inference.protocol import LengthRequest
    from i_am_the_director_now.inference.engine import LengthPrediction

    state = {"path": None}

    class Engine:
        model_bundle_id = GPU
        duration_head = None

        def refresh_duration_head(self, find):  # noqa: ANN001, ANN201
            if self.duration_head is None:
                found = find()
                if found.path is not None:
                    self.duration_head = found

        def predict_length(self, prompt, fps):  # noqa: ANN001, ANN201
            if self.duration_head is None:
                return LengthPrediction(None, "no duration head is loaded", None)
            return LengthPrediction(5.0, None, "head@0123456789ab")

    sent: list = []
    monkeypatch.setattr(worker_mod, "find_duration_head", lambda: SimpleNamespace(path=state["path"]))
    w = worker_mod.Worker.__new__(worker_mod.Worker)
    w.engine, w.out = Engine(), SimpleNamespace(send=sent.append)
    w.length(LengthRequest("job_1", GPU, "she smiles", 24))
    state["path"] = Path("head.safetensors")  # the app downloaded it
    w.length(LengthRequest("job_2", GPU, "she smiles", 24))
    assert [(m.seconds, m.failure) for m in sent] == [(None, "no duration head is loaded"), (5.0, None)]


def test_restart_leaves_nothing_half_installed_and_starts_nothing(make_rig, hub) -> None:
    rig = make_rig()
    hub.hold_after = 1 << 16  # two of its chunks reach the child's 64 KiB reads, then it waits
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        r = c.put("/api/next-scene", json={"preparing": True, "hold": True, "download": True})
        assert r.status_code == 202
        deadline = time.monotonic() + TIMEOUT
        while not (c.get("/api/downloads").json()["download"] or {}).get("done_bytes"):
            assert time.monotonic() < deadline
            threading.Event().wait(0.02)
    # The app stopped mid-download (the client's exit closes the runtime): nothing in place, nothing pending.
    hub.release.set()
    assert not installed(rig.settings, "flux2-klein-4b")
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        assert c.get("/api/downloads").json()["download"] is None  # nothing restarts by itself
        assert not downloader.staging_dir(app_path(rig.settings, "flux2-klein-4b").parent).exists()
    assert not installed(rig.settings, "flux2-klein-4b")



# --- W16b: the starting image's crop, a new scene's reference pictures, a restored queue ---------------------------


def _tall_png() -> bytes:
    return _png_bytes((900, 1600), (90, 110, 130))  # the fake detector finds a face near the top of a portrait


def test_the_crop_proposal_without_the_detector_asks_yes_places_it_by_face_no_leaves_it_centred(make_rig) -> None:
    """(1) The page lets the Owner drag the crop (SeedFrame), so a no leaves the centred proposal to him; it says it
    was not placed by face (the note)."""
    from i_am_the_director_now.media.anchors import NO_DETECTOR_NOTE

    def propose(c):  # noqa: ANN001, ANN202
        r = c.post("/api/seed/frame", files={"image": ("tall.png", _tall_png(), "image/png")})
        assert r.status_code == 200, r.text
        return r.json()

    rig = make_rig(detector=False)
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        first = propose(c)
        assert first["reason"] == "center" and first["note"] == NO_DETECTOR_NOTE and first["faces"] == []
        assert first["models_needed"]["operation"] == dl.DETECTION  # the face-detection question
        assert c.post("/api/downloads/detection", json={"download": True}).status_code == 202
        assert rig.wait_download() is None
        again = propose(c)
    assert again["reason"] == "faces" and len(again["faces"]) == 1 and "models_needed" not in again
    assert again["box"]["y"] < first["box"]["y"]  # around the face near the top, not centred

    rig = make_rig(detector=False)
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        assert "models_needed" in propose(c)
        assert c.post("/api/downloads/detection", json={"download": False}).status_code == 200
        declined = propose(c)  # the same once-per-launch answer: not asked again, never placed by face
    assert declined["reason"] == "center" and declined["note"] == NO_DETECTOR_NOTE and "models_needed" not in declined
    # The page says it plainly from the same note (web/src/framingRules.ts NO_DETECTOR_NOTE).
    assert f'NO_DETECTOR_NOTE = "{NO_DETECTOR_NOTE}"' in (REPO / "web" / "src" / "framingRules.ts").read_text(encoding="utf-8")
    assert not installed(rig.settings, "face-detector") and rig.detectors_built == 0  # nothing downloaded


def _seed_with_reference(c, download: str | None = None):  # noqa: ANN001, ANN202
    files = [("image", ("photo.jpg", _jpeg(), "image/jpeg")), ("reference", ("ada.png", _png_bytes(), "image/png"))]
    data = {"seed_prompt": "she smiles", "references": json.dumps([{"label": "Ada", "role": "subject"}])}
    if download is not None:
        data["download"] = download
    return c.post("/api/seed", files=files, data=data)


def test_a_new_scene_with_reference_pictures_asks_for_the_detector_first(make_rig) -> None:
    """(2) A new scene's reference pictures (and its crop placed by face) need the face detector: asked, never a
    silent no-detector path. Yes: the scene starts after the download with the faces found; no: it starts with the
    boxes left to draw and a centred crop."""
    rig = make_rig(preinstall=("duration-head",), detector=False)
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        offer = _offer(_seed_with_reference(c))
        assert offer["operation"] == dl.DETECTION and [m["name"] for m in offer["models"]] == ["face-detector"]
        assert rig.runtime.snapshot().epoch == 0  # nothing started while it asks
        r = _seed_with_reference(c, "true")
        assert r.status_code == 202 and r.json()["download"]["operation"] == dl.DETECTION, r.text
        assert rig.wait_download() is None
        rig.opening()
        person = rig.runtime.references()[0].person
        session = rig.runtime.store.session(rig.runtime.snapshot().epoch)
    assert person.detector == "fake-detector" and len(person.faces) == 1  # found: the scene waited for it
    assert session.framing["reason"] == "faces"

    rig = make_rig(preinstall=("duration-head",), detector=False)
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        assert _seed_with_reference(c).status_code == 409
        r = _seed_with_reference(c, "false")
        assert r.status_code == 202, r.text
        rig.opening()
        person = rig.runtime.references()[0].person
        session = rig.runtime.store.session(rig.runtime.snapshot().epoch)
        assert _seed(c, prompt="again").status_code == 202  # the answer lasts the launch: no question again
    assert person.detector is None and person.faces == ()  # the box is the Owner's to draw
    assert session.framing["reason"] == "center" and rig.detectors_built == 0
    assert not installed(rig.settings, "face-detector")  # nothing downloaded


def test_a_new_scenes_crop_placed_by_face_asks_but_a_crop_the_owner_placed_does_not(make_rig) -> None:
    rig = make_rig(preinstall=("duration-head",), detector=False)
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        assert _offer(_seed(c, prompt="she smiles"))["operation"] == dl.DETECTION  # Fill, placed by face
        r = _placed_seed(c)  # the Owner dragged the window: no face is needed
        assert r.status_code == 202, r.text


class QueueSite:
    """One installation (media tree + database) whose launches restore the queue, with the app's downloads."""

    def __init__(self, root: Path, hub: FakeHub) -> None:
        from .test_scene_runtime import Site

        self.site = Site(root)
        self.settings = Settings(repo_root=root / "repo", port=8799, state_root=root / "state")
        self.renderer = LengthRenderer(lambda: installed(self.settings, "duration-head"))
        self.hub = hub

    def start(self) -> SceneRuntime:
        from .download_fakes import make_app_downloads
        from .test_scene_runtime import FakeDirector

        self.director = FakeDirector()
        store = SqliteSceneStore.open(self.site.db, MediaRoots.of(self.site.media))
        rt = SceneRuntime(director=self.director, renderer=self.renderer, media=self.site.media, gpu_bundle_id=GPU,
                          store=store)  # fmt: skip
        rt.downloads = make_app_downloads(self.settings, self.hub)
        return rt


def _restored_queue(tmp_path, hub) -> tuple[QueueSite, list[int]]:  # noqa: ANN001
    """A scene whose head was installed (no question), two directions waiting when the app stopped, and the length
    model gone at the next launch: the restored scene never answered the length question."""
    from i_am_the_director_now.domain.types import Phase

    from .test_scene_runtime import _published, _status

    q = QueueSite(tmp_path, hub)
    install(q.settings, "duration-head")
    rt = q.start()
    try:
        _published(rt, rt.submit_seed(q.site.image))
        q.director.gate = gate = threading.Event()  # the director is busy with the next one when the app stops
        waiting = [rt.submit_instruction("pour the wine"), rt.submit_instruction("light the candles", direct=True)]
        rt.wait_until(_status(waiting[0], Phase.DIRECTING), TIMEOUT)
    finally:
        rt.close(timeout_s=0.05)
        gate.set()
        rt._director_lane.thread.join(TIMEOUT)
    app_path(q.settings, "duration-head").unlink()
    return q, waiting


def test_a_restored_queue_of_an_unanswered_scene_waits_for_the_length_question_yes(tmp_path, hub) -> None:
    """(3) yes: the queue is held (nothing renders) until the Owner answers; the length model downloads and the
    waiting directions render with predicted lengths."""
    from .test_scene_runtime import _published

    q, waiting = _restored_queue(tmp_path, hub)
    rt = q.start()
    try:
        before = len(q.renderer.requests)
        assert rt.resume_restored_queue() is True  # held
        question = rt.length_question()
        assert question is not None and question["operation"] == dl.LENGTH
        assert rt.snapshot().pending_revision == waiting[0] and len(q.renderer.requests) == before  # nothing moved
        view = rt.answer_length_question(True)
        assert view is not None and view["operation"] == dl.LENGTH
        assert rt.downloads.wait_idle(TIMEOUT) and rt.downloads.view() is None
        records = [_published(rt, r) for r in waiting]
        assert rt.length_question() is None
    finally:
        rt.close()
    assert [r.recipe["length"]["source"] for r in records] == ["duration-head", "duration-head"]


def test_a_restored_queue_of_an_unanswered_scene_no_renders_at_10s_and_says_so(tmp_path, hub) -> None:
    from .test_scene_runtime import _published

    q, waiting = _restored_queue(tmp_path, hub)
    rt = q.start()
    try:
        assert rt.resume_restored_queue() is True
        assert rt.answer_length_question(False) is None
        records = [_published(rt, r) for r in waiting]
        assert rt.length_question() is None
        with pytest.raises(Exception, match="no restored direction waits"):
            rt.answer_length_question(False)
    finally:
        rt.close()
    assert [r.recipe["length"]["reason"] for r in records] == [LENGTH_DECLINED, LENGTH_DECLINED]
    assert [r.recipe["length"]["frames"] for r in records] == [recipe.LENGTH_FALLBACK_FRAMES] * 2
    assert q.hub.requests == []


def test_a_restored_queue_with_the_length_model_is_not_held(tmp_path, hub) -> None:
    from .test_scene_runtime import _published

    q, waiting = _restored_queue(tmp_path, hub)
    install(q.settings, "duration-head")  # back on disk: nothing to ask
    rt = q.start()
    try:
        assert rt.resume_restored_queue() is False and rt.length_question() is None
        assert _published(rt, waiting[-1]).recipe["length"]["source"] == "duration-head"
    finally:
        rt.close()


def test_the_page_reads_and_answers_the_held_queues_question_through_the_api(make_rig) -> None:
    """The held queue's question in /api/state and its answer route."""
    rig = make_rig(preinstall=("duration-head",))
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        assert c.get("/api/state").json()["length_question"] is None
        assert c.post("/api/downloads/length", json={"download": True}).status_code == 409  # nothing is held
        rig.wait_published(_seed(c, prompt="she smiles").json()["revision"])
        rig.runtime._length_held = True  # as a launch that restored an unanswered queue leaves it
        app_path(rig.settings, "duration-head").unlink()
        assert c.get("/api/state").json()["length_question"]["operation"] == dl.LENGTH
        r = c.post("/api/downloads/length", json={"download": False})
        assert r.status_code == 200 and r.json() == {"download": None, "declined": True}
        assert c.get("/api/state").json()["length_question"] is None


# --- W16c: the Hugging Face sign-in and licenses in the app; a launch without the video model -----------------------
#
# The Hub library is the fake of download_fakes.FakeHubLibrary behind the app's HubAccount: no test reads, writes or
# checks this PC's real sign-in (tests/conftest.py makes the library's own login, logout, token lookup and account calls
# refuse in every test).

SECRET = "good-token-0001"  # the fixture library's valid token: it must never come back in any answer, log or error


def test_the_access_check_tells_not_signed_in_from_a_license_not_accepted() -> None:
    library = FakeHubLibrary(signed_in=False)
    account = HubAccount(library)
    repos = ["org/ltx", "org/ic-lora-ingredients"]
    out = account.check_access(repos)
    assert out["state"] == "not_signed_in" and out["name"] is None
    assert [r["url"] for r in out["repos"]] == ["https://huggingface.co/org/ltx", "https://huggingface.co/org/ic-lora-ingredients"]
    library.token, library.valid = "expired", {SECRET}
    assert account.check_access(repos)["state"] == "not_signed_in"  # a token Hugging Face refuses
    library.token, library.valid = SECRET, {SECRET}
    out = account.check_access(repos)
    assert out["state"] == "license" and out["name"] == "fixture-user"
    assert [r["accepted"] for r in out["repos"]] == [False, False]
    library.accepted = {"org/ltx"}
    out = account.check_access(repos)
    assert out["state"] == "license" and [r["accepted"] for r in out["repos"]] == [True, False]
    assert dl.access_text(out) == ("The license for org/ic-lora-ingredients is not accepted yet with the account "
                                   "fixture-user. Open its license page, accept it, then Check again.")  # fmt: skip
    library.accepted.add("org/ic-lora-ingredients")
    assert account.check_access(repos)["state"] == "ok"
    library.unreachable = True
    assert account.check_access(repos)["state"] == "network"
    assert account.check_access([])["state"] == "ok"  # nothing gated: nothing asked


def test_sign_in_validates_stores_with_the_library_and_sign_out_removes(tmp_path, caplog) -> None:
    library = FakeHubLibrary(signed_in=False)
    account = HubAccount(library)
    assert account.status() == {"signed_in": False, "name": None, "tokens_url": "https://huggingface.co/settings/tokens",
                                "error": None}  # fmt: skip
    from i_am_the_director_now.models.hub_account import SignInRejected

    for bad in ("", "   ", "two words", "x" * 500, None, 7):
        with pytest.raises(SignInRejected, match="not a Hugging Face access token"):
            account.sign_in(bad)
    with pytest.raises(SignInRejected) as refused:
        account.sign_in("wrong-token-9")
    assert str(refused.value) == "Hugging Face did not accept that token: check it and try again."
    assert "login" not in library.calls  # a refused token is never stored
    view = account.sign_in(f"  {SECRET} ")
    assert view["signed_in"] is True and view["name"] == "fixture-user" and library.token == SECRET
    assert library.calls.count("login") == 1
    assert account.sign_out()["signed_in"] is False and library.token is None
    assert SECRET not in caplog.text and "wrong-token-9" not in caplog.text


def test_the_real_library_adapter_stores_with_login_without_a_git_credential_helper(monkeypatch) -> None:
    """HubLibrary calls the Hub library's own login (no git credential helper, replacing a stored token) and logout;
    patched here, so nothing touches the real sign-in."""
    import huggingface_hub

    from i_am_the_director_now.models.hub_account import HubLibrary

    seen: list = []
    monkeypatch.setattr(huggingface_hub, "login", lambda **kw: seen.append(("login", kw)))
    monkeypatch.setattr(huggingface_hub, "logout", lambda *a, **kw: seen.append(("logout", kw)))
    HubLibrary().login(SECRET)
    HubLibrary().logout()
    assert seen == [("login", {"token": SECRET, "add_to_git_credential": False, "skip_if_logged_in": False}),
                    ("logout", {})]  # fmt: skip


def test_nothing_is_staged_before_the_access_check_passes_and_check_again_carries_on(make_rig) -> None:
    library = FakeHubLibrary(signed_in=False)
    rig = make_rig(video=False, library=library, preinstall=("duration-head",))
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        offer = _offer(_placed_seed(c))
        assert offer["operation"] == dl.VIDEO and [m["name"] for m in offer["models"]] == ["ltx"]
        assert offer["licenses"] == [{"repo": "org/ltx", "url": "https://huggingface.co/org/ltx"}]
        assert offer["models"][0]["gated"] is True and offer["models"][0]["license_url"] == "https://huggingface.co/org/ltx"
        r = _placed_seed(c, download="true")  # yes: the access check first
        assert r.status_code == 409, r.text
        access = r.json()["models_needed"]["access"]
        assert access["state"] == "not_signed_in" and "Sign in below" in access["text"]
        folder = Path(rig.settings.cache_dir) / "model-downloads"
        assert not folder.exists() and rig.hub.requests == []  # nothing staged, nothing asked of the Hub
        assert not downloader.staging_dir(app_path(rig.settings, "ltx").parent).exists()
        r = c.post("/api/settings/hub/sign-in", content=json.dumps({"token": SECRET}),
                   headers={"Content-Type": "application/json"})  # fmt: skip
        assert r.status_code == 200 and r.json()["signed_in"] is True and SECRET not in r.text
        r = _placed_seed(c, download="true")  # Check again: signed in now, the license is not accepted
        assert r.status_code == 409 and r.json()["models_needed"]["access"]["state"] == "license"
        assert r.json()["models_needed"]["access"]["repos"][0]["url"] == "https://huggingface.co/org/ltx"
        assert not folder.exists() and rig.hub.requests == []
        library.accepted.add("org/ltx")  # accepted on its license page
        r = _placed_seed(c, download="true")  # Check again: it passes and the download goes on
        assert r.status_code == 202 and r.json()["download"]["operation"] == dl.VIDEO, r.text
        assert rig.wait_download() is None
        opening = rig.opening()
    assert opening.status == "published"


def test_a_launch_without_the_video_model_downloads_it_at_the_first_scene_and_renders_without_a_restart(make_rig) -> None:
    rig = make_rig(video=False, preinstall=("duration-head",))
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        runtime = rig.runtime
        assert runtime.video_model_missing and runtime.snapshot().gpu_bundle_id == NO_VIDEO_BUNDLE
        offer = _offer(_placed_seed(c))
        assert offer["text"].startswith("A scene needs a model that isn't downloaded yet: Fixture ltx (")
        r = _placed_seed(c, download="false")
        assert r.status_code == 409 and r.json()["detail"] == dl.OPERATIONS[dl.VIDEO].no
        assert runtime.snapshot().epoch == 0
        r = _placed_seed(c, download="true")
        assert r.status_code == 202, r.text
        assert rig.wait_download() is None
        opening = rig.opening()
        assert rig.runtime is runtime and rig.reselected == 1  # the reload path: no restart
        assert not runtime.video_model_missing
        r = c.post("/api/scene", json={"instruction": "she waves"})  # nothing asked any more
        assert r.status_code == 202, r.text
    assert opening.status == "published" and rig.renderer.requests[0].model_bundle_id == GPU


def test_the_launch_selection_starts_without_a_video_model_that_is_not_downloaded(tmp_path) -> None:
    from i_am_the_director_now.domain.runtime_startup import launch_video_selection, no_video_probe
    from i_am_the_director_now.inference.client import WorkerUnavailable

    settings = Settings(repo_root=tmp_path / "clone", port=8799, state_root=tmp_path / "state")
    assert launch_video_selection(settings, frozenset(), {}) is None  # not downloaded: the app starts and asks
    with pytest.raises(WorkerUnavailable, match="asks to download it when a scene starts"):
        no_video_probe()


def test_the_sign_in_routes_never_return_or_log_the_token(make_rig, caplog) -> None:
    library = FakeHubLibrary(signed_in=False)
    rig = make_rig(library=library)
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        assert c.get("/api/settings/hub").json() == {"available": True, "signed_in": False, "name": None,
                                                     "tokens_url": "https://huggingface.co/settings/tokens",
                                                     "error": None}  # fmt: skip
        texts = []
        for body in ({"token": "wrong-token-9"}, {"token": ["x"]}, {"token": SECRET + " x"}, {"nope": 1}):
            r = c.post("/api/settings/hub/sign-in", content=json.dumps(body), headers={"Content-Type": "application/json"})
            assert r.status_code == 422, r.text
            texts.append(r.text)
        r = c.post("/api/settings/hub/sign-in", content=b"{not json", headers={"Content-Type": "application/json"})
        assert r.status_code == 422
        texts.append(r.text)
        r = c.post("/api/settings/hub/sign-in", content=json.dumps({"token": SECRET}),
                   headers={"Content-Type": "application/json"})  # fmt: skip
        assert r.status_code == 200 and r.json() == {"available": True, "signed_in": True, "name": "fixture-user",
                                                     "tokens_url": "https://huggingface.co/settings/tokens",
                                                     "error": None}  # fmt: skip
        texts += [r.text, c.get("/api/settings/hub").text, c.get("/api/state").text]
        r = c.post("/api/settings/hub/sign-out", content=b"{}", headers={"Content-Type": "application/json"})
        assert r.status_code == 200 and r.json()["signed_in"] is False
        texts.append(r.text)
    for text in texts:
        assert SECRET not in text and "wrong-token-9" not in text
    assert SECRET not in caplog.text and "wrong-token-9" not in caplog.text
    log_files = list(Path(rig.settings.logs_dir).rglob("*")) if Path(rig.settings.logs_dir).exists() else []
    for f in log_files:
        if f.is_file():
            assert SECRET.encode() not in f.read_bytes()


def test_no_page_facing_text_names_the_terminal_sign_in() -> None:
    """The page never says "hf auth login": the app signs in itself."""
    hits = [str(p) for p in (REPO / "web" / "src").rglob("*.ts*")
            if ".test." not in p.name and "auth login" in p.read_text(encoding="utf-8")]  # the page's own sources
    assert hits == []
    for op in dl.OPERATIONS.values():
        assert "auth login" not in op.no + op.nothing
    for kind in dl.FAILURES:
        assert "auth login" not in dl.failure_text(kind, "X", "org/x") and "https://" not in dl.failure_text(kind, "X", "org/x")
