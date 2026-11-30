"""Browser contract (W16): every operation that needs a model that is not on disk asks with the one question, downloads
it, verifies it and goes ahead; a no means that operation does not happen. Headless Microsoft Edge.

The cast contract's app (``test_browser_cast.py``: the real runtime, API and built page, fake services) with the app's
shared download service over the fixture models of ``tests/unit/download_fakes.py`` (one small model per operation,
served by a local fake HTTP server: no Hugging Face, no token, no GPU). A model counts as installed when its fixture file
is at its place: the renderer predicts lengths with the length model, a keyframe edit finds its image model (W41), the
models are selected again with the downloaded adapter (the app's reload path, no restart), the cast's detector is built
once the face detector is there. Covers (1) automatic lengths at a scene start, (2) a keyframe edit's image model, (5)
identity hold in Settings and (7) face detection in the Cast, each through the same question component and the one
download bar.

Skips like ``test_browser_player.py``. ``IATDN_SHOTS_DIR=<folder>`` saves the screenshots.
"""

import importlib.util
import sys
import threading
import time
from pathlib import Path

from i_am_the_director_now.cast.library import CastLibrary
from i_am_the_director_now.application.runtime import SceneRuntime
from i_am_the_director_now.application.runtime_bundles import GpuSelection, HoldOptions
from i_am_the_director_now.inference.protocol import LengthResult
from i_am_the_director_now.models.reference_adapter import UNAVAILABLE_NO_ADAPTER, ReferenceAdapterInfo
from i_am_the_director_now.persistence.store import MediaRoots, SqliteSceneStore
from i_am_the_director_now.application.runtime_ports import ServiceDirector, StillsCannot
from i_am_the_director_now.application.runtime_startup import NO_VIDEO_BUNDLE
from i_am_the_director_now.models.hub_account import HubAccount
from i_am_the_director_now.settings import Settings
from i_am_the_director_now.steering.prompts import PromptCatalog

HERE = Path(__file__).resolve().parent
UNIT = HERE.parent / "unit"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


cast_contract = _load("browser_cast", HERE / "test_browser_cast.py")
player = cast_contract.player
pytestmark = player.pytestmark
edge = player.edge
clips = player.clips
expect = player.expect
download_fakes = _load("download_fakes", UNIT / "download_fakes.py")
_shot = cast_contract._shot
TIMEOUT = player.TIMEOUT
HOLD_MSR = "ltx25-distilled@feedfacecafe"


class LengthClipRenderer(player.ClipRenderer):
    """The clip renderer with the worker's length port: a prediction once the length model is on disk."""

    def __init__(self, clips_, head_installed) -> None:  # noqa: ANN001
        super().__init__(clips_)
        self.head_installed = head_installed

    def predict_length(self, request, *, timeout_s: float) -> LengthResult:  # noqa: ANN001
        if not self.head_installed():
            return LengthResult(request.job_id, None, "the duration head is not installed", None, 1.0)
        return LengthResult(request.job_id, 6.0, None, "fixture-head@0123456789ab", 1.0)


class Stills(StillsCannot):
    """The keyframe edits' image model: there once the klein fixture is on disk (an edit writes a plain picture)."""

    def __init__(self, installed) -> None:  # noqa: ANN001
        self.installed = installed

    def model(self):  # noqa: ANN201
        from i_am_the_director_now.imagegen import detect
        from i_am_the_director_now.imagegen import still

        if not self.installed():
            return None, still.NO_KLEIN
        return detect.ImageModel("klein", still.FAMILY, detect.DIFFUSERS, "x", "x", "Flux2KleinPipeline", None, 1, "t"), "ok"

    def view(self) -> dict:
        return {"available": self.installed(), "note": None if self.installed() else "no image model", "model": None,
                "resident": False, "last": None}  # fmt: skip

    def release(self, reason: str) -> None:
        pass

    def make(self, job, *, keep_resident):  # noqa: ANN001, ANN201
        from PIL import Image

        from i_am_the_director_now.imagegen import still

        job.work_dir.mkdir(parents=True, exist_ok=True)
        out = job.work_dir / "edit.png"
        Image.new("RGB", still.edit_size(job.width, job.height), (60, 90, 120)).save(out)
        return still.StillOutcome(out, still.UNLOAD, 1.0, 0.0, 1.0, {"id": "klein-fixture"}, {})

    def preload(self, width, height, work_dir):  # noqa: ANN001, ANN201
        from i_am_the_director_now.imagegen.still import StillUnavailable

        raise StillUnavailable("no_image_model", "not in this contract")


ADAPTER = ReferenceAdapterInfo(  # as tests/unit/byte_scenario.py's (a header-checked MSR adapter's record)
    id="licon-msr-v2", sha256="ab" * 32, ref="downloaded/video/ltx-2.5/lora/licon-msr-v2/msr.safetensors",
    method="Licon MSR (Multiple Subject Reference) for LTX-2.5", embedding_keys=(("slot", "msr.slot"),),
    embedding_dim=128, frequencies=16,
)  # fmt: skip


class App(cast_contract.App):
    def __init__(self, root: Path, clips_: list[Path], hub, *, preinstall=(), detector: bool = True,  # noqa: ANN001
                 video: bool = True, library=None, director: bool = True) -> None:  # noqa: ANN001
        super().__init__(root, clips_)
        self.hub = hub
        # W17: the launch has the director's model unless ``director`` is False (then the first directed operation asks).
        self.director_present = director
        self.directors_started = 0
        # W16c: the launch has the video model unless ``video`` is False; the Hugging Face sign-in is a fake library
        # (signed in, every fixture license accepted, unless a test hands in its own): never the real one.
        self.video = video
        self.library = library or download_fakes.FakeHubLibrary(
            signed_in=True, accepted={s.repo_id for s in download_fakes.APP_SPECS.values()})
        # The face detector is there unless a test asks about it (W16b: a new scene's crop asks for it too).
        self.preinstall = tuple(preinstall) + (("face-detector",) if detector else ())
        self.settings_ = Settings(repo_root=root, port=self.port)
        self.renderer = LengthClipRenderer(clips_, lambda: download_fakes.installed(self.settings_, "duration-head"))
        self.reselected = 0

    def hold_options(self) -> HoldOptions:
        if not download_fakes.installed(self.settings_, "licon-msr-v2"):
            return HoldOptions(None, UNAVAILABLE_NO_ADAPTER, None, None)
        return HoldOptions(ADAPTER, "MSR", {False: player.GPU, "msr": HOLD_MSR}, None)

    def reselect(self, picks=None) -> GpuSelection:  # noqa: ANN001
        from i_am_the_director_now.models.resolver import BundleUnavailableError

        if not self.video and not download_fakes.installed(self.settings_, "ltx"):
            raise BundleUnavailableError("Model bundle 'ltx' is not installed and verified.")
        self.reselected += 1
        return GpuSelection(player.GPU, (), self.hold_options(), None)

    def detector(self):  # noqa: ANN201 - the cast's factory: built once the face detector is on disk
        if not download_fakes.installed(self.settings_, "face-detector"):
            raise RuntimeError("the face detector is not installed")
        return cast_contract._detector()

    def _factory(self, settings: Settings) -> SceneRuntime:
        self.settings_ = settings
        for name in self.preinstall:
            download_fakes.install(settings, name)
        store = SqliteSceneStore.open(self.cast_root.parent / "state.sqlite3", MediaRoots.of(self.media, self.cast_root))
        captioner = self.captioner if self.director_present else None
        cast = CastLibrary(self.cast_root, store, detector_factory=self.detector, captioner=captioner)
        fake = player.FakeDirector()
        service = DirectorService(fake)
        director = fake if self.director_present else ServiceDirector(None, service.prompts)
        self.runtime = SceneRuntime(director=director, renderer=self.renderer, media=self.media,
                                    gpu_bundle_id=player.GPU if self.video else NO_VIDEO_BUNDLE, store=store,
                                    cast=cast, reselect=self.reselect,
                                    prompts=PromptCatalog.open(settings.config_dir,
                                                               player.REPO / "config" / "director.system.default.md"),
                                    stills=Stills(lambda: download_fakes.installed(settings, "flux2-klein-4b")),
                                    **self.hold_options().runtime_kwargs())  # fmt: skip
        self.runtime.hub_account = HubAccount(self.library)
        self.runtime.downloads = download_fakes.make_app_downloads(settings, self.hub, free=812_400_000_000,
                                                                   access=self.runtime.hub_account.check_access)
        self.runtime.video_model_missing = not self.video
        if not self.director_present:
            self.runtime.director_missing = True

            def start() -> DirectorService:
                assert download_fakes.installed(settings, "director"), "the director's model is not there"
                self.directors_started += 1
                return service

            self.runtime.start_director = start
        return self.runtime


class DirectorService:
    """W17: the director service the app starts after the download, around the page contract's fake director."""

    def __init__(self, director) -> None:  # noqa: ANN001
        from types import SimpleNamespace

        self.director = director
        self.prompts = SimpleNamespace(current=lambda: SimpleNamespace(sha256=director.current_prompt_sha()))
        self.selection = SimpleNamespace(to_json=lambda: {"bundle_id": director.bundle_id}, picks={}, slots=())
        self.fallback_reason = None

    def close(self) -> None:
        pass


class Hub:
    def __enter__(self):  # noqa: ANN204
        self.hub = download_fakes.FakeHub()
        return self.hub

    def __exit__(self, *exc) -> None:
        self.hub.release.set()
        self.hub.shutdown()
        self.hub.server_close()


def _question(page, operation: str):  # noqa: ANN202
    """The one question (the same component for every operation), asking for ``operation``."""
    gate = page.get_by_test_id("models-gate")
    expect(gate).to_be_visible()
    question = gate.get_by_test_id("models-question")
    expect(question).to_have_attribute("data-operation", operation)
    expect(question).to_have_class("models-question cast-train-confirm")
    for word in ("python", "bootstrap", "--bundle", "restart the app"):
        assert word not in question.inner_text()
    return question


def _wait_idle(app) -> None:
    assert app.runtime.downloads.wait_idle(TIMEOUT), "the download did not end"


def test_a_scene_start_asks_for_the_length_model_and_starts_after_the_download(edge, clips, tmp_path) -> None:
    with Hub() as hub, App(tmp_path / "app", clips, hub) as app:
        hub.hold_after = 1 << 20  # the bar is seen mid-way (1 MiB of the fixture)
        page = edge.new_page()
        page.set_viewport_size({"width": 1280, "height": 900})
        page.goto(app.base + "/")
        page.get_by_test_id("seed-file").set_input_files(str(player.IMAGE))
        page.get_by_test_id("seed-prompt").fill("she smiles at the window")
        page.get_by_test_id("seed-start").click()
        question = _question(page, "length")
        expect(question.get_by_test_id("models-question-text")).to_contain_text(
            "Automatic segment lengths need a model that isn't downloaded yet: Fixture duration-head (")
        expect(question.get_by_test_id("models-question-no")).to_have_text(
            "No: this scene renders every segment at the longest length (Settings), and its notes say so.")
        expect(question.get_by_test_id("models-question-cancel")).to_have_text("No")
        assert app.runtime.snapshot().epoch == 0  # nothing started while it asks
        _shot(page, "w16-01-length-question")
        question.get_by_test_id("models-question-download").click()
        bar = page.get_by_test_id("download-bar")
        expect(bar).to_have_attribute("data-operation", "length")
        expect(page.get_by_test_id("download-bar-status")).to_contain_text("Downloading Fixture duration-head")
        expect(page.get_by_test_id("download-bar-purpose")).to_have_text("For automatic segment lengths")
        expect(page.get_by_test_id("download-bar-status")).to_contain_text("1 MB of 2 MB · ")  # bytes and %, mid-way
        _shot(page, "w16-02-length-downloading")
        hub.release.set()
        _wait_idle(app)
        expect(bar).to_have_count(0)  # it verified; the bar goes
        opening = app.record(lambda r: r.kind == "seeded_opening")
        app.published(opening.revision)
        record = app.runtime.store_record(opening.revision)
        assert record.recipe["length"]["source"] == "duration-head"  # the waiting start: a predicted length
        expect(page.get_by_test_id("direction")).to_be_visible()
        _shot(page, "w16-03-length-scene-started")
        page.close()


def test_a_keyframe_edit_asks_for_the_image_model_no_makes_none_yes_downloads(edge, clips, tmp_path) -> None:
    """W41 (before it, the scene's Preserve styling switch asked here): an edit with the image model asks for it; No
    makes no edit (the other ways to set one still work), Download installs it and the edit goes ahead."""
    with Hub() as hub, App(tmp_path / "app", clips, hub, preinstall=("duration-head",)) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": 1280, "height": 900})
        page.goto(app.base + "/")
        player._upload(page, "she smiles")
        app.published(app.record(lambda r: r.kind == "seeded_opening").revision)
        page.get_by_test_id("keyframe-add").click()
        page.get_by_test_id("keyframe-source-edit").click()
        page.get_by_test_id("keyframe-description").fill("she stands up")
        page.get_by_test_id("keyframe-edit-go").click()
        question = _question(page, "hold")
        expect(question.get_by_test_id("models-question-text")).to_contain_text("End pictures need a model")
        _shot(page, "w16-04-keyframe-edit-question")
        question.get_by_test_id("models-question-cancel").click()  # No: no edit is made
        expect(page.get_by_test_id("models-gate")).to_have_count(0)
        expect(page.get_by_test_id("keyframe-result")).to_have_count(0)
        assert app.runtime.downloads.view() is None and hub.requests == []
        page.get_by_test_id("keyframe-edit-go").click()
        _question(page, "hold").get_by_test_id("models-question-download").click()
        deadline = time.monotonic() + TIMEOUT
        while app.runtime.stills.model()[0] is None:  # the download started, ran and verified
            assert time.monotonic() < deadline, "the image model was not installed"
            threading.Event().wait(0.05)
        _wait_idle(app)
        page.get_by_test_id("keyframe-edit-go").click()  # the image model is there: the edit is made
        expect(page.get_by_test_id("keyframe-result")).to_be_visible()
        _shot(page, "w16-05-keyframe-edit-after-download")
        page.close()


def test_identity_hold_asks_downloads_the_adapter_and_turns_on_without_a_restart(edge, clips, tmp_path) -> None:
    with Hub() as hub, App(tmp_path / "app", clips, hub) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": 1280, "height": 900})
        page.goto(app.base + "/")
        runtime = app.runtime
        page.get_by_test_id("settings-open").click()
        page.get_by_test_id("settings-tab-identity").click()
        switch = page.get_by_test_id("identity-hold-switch")
        expect(switch).to_have_attribute("aria-checked", "false")
        expect(page.get_by_test_id("identity-hold-note")).to_contain_text("turning identity hold on asks to download")
        switch.click()
        question = _question(page, "identity")
        expect(question.get_by_test_id("models-question-text")).to_contain_text("Identity hold needs a model")
        expect(question.get_by_test_id("models-question-cancel")).to_have_text("Cancel")
        _shot(page, "w16-06-identity-question")
        question.get_by_test_id("models-question-download").click()
        _wait_idle(app)
        expect(switch).to_have_attribute("aria-checked", "true")
        view = app.runtime.identity_hold_view()
        assert view["active"] is True and "mechanism" not in view
        assert app.runtime is runtime and app.reselected == 1  # selected again in the running app: no restart
        _shot(page, "w16-07-identity-on")
        page.close()


def test_a_cast_photo_without_the_face_detector_asks_once_and_yes_finds_its_face(edge, clips, tmp_path) -> None:
    with Hub() as hub, App(tmp_path / "app", clips, hub, detector=False) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": 1400, "height": 1200})
        page.goto(app.base + "/")
        page.get_by_test_id("cast-open").click()
        page.get_by_test_id("cast-add-name").fill("Ben")
        page.get_by_test_id("cast-add-submit").click()
        expect(page.get_by_test_id("cast-actor")).to_have_count(1)
        page.get_by_test_id("cast-photo-files").set_input_files(str(cast_contract.PORTRAIT))
        question = _question(page, "detection")
        expect(question.get_by_test_id("models-question-text")).to_contain_text("Face detection needs a model")
        expect(question.get_by_test_id("models-question-no")).to_contain_text("No: draw the boxes by hand")
        expect(page.get_by_test_id("cast-photo")).to_have_count(1)  # the photo is in; its box waits
        _shot(page, "w16-08-detection-question")
        question.get_by_test_id("models-question-download").click()
        _wait_idle(app)
        photo = cast_contract._photo(page, 0)
        expect(photo).to_have_attribute("data-box-origin", "proposed")  # found after the download
        _shot(page, "w16-09-detection-found")
        page.close()



def test_the_starting_images_crop_asks_for_the_detector_and_yes_places_it_by_face(edge, clips, tmp_path) -> None:
    """W16b (1): the crop proposal without the face detector is centred and says it was not placed by face (the Owner
    can drag it: the page's own crop window); the face-detection question asks once; yes proposes it again around the
    face after the download."""
    from PIL import Image

    tall = tmp_path / "tall.png"
    Image.new("RGB", (900, 1600), (90, 110, 130)).save(tall)
    with Hub() as hub, App(tmp_path / "app", clips, hub, detector=False) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": 1280, "height": 1100})
        page.goto(app.base + "/")
        page.get_by_test_id("seed-file").set_input_files(str(tall))
        question = _question(page, "detection")
        frame = page.get_by_test_id("seed-frame")
        expect(frame).to_have_attribute("data-reason", "center")
        expect(page.get_by_test_id("seed-frame-note")).to_contain_text("not placed by face (no face detector)")
        expect(question.get_by_test_id("models-question-cancel")).to_have_text("No")
        _shot(page, "w16b-01-crop-question")
        question.get_by_test_id("models-question-download").click()
        _wait_idle(app)
        expect(frame).to_have_attribute("data-reason", "faces")  # proposed again around the face
        expect(page.get_by_test_id("seed-frame-face")).to_have_count(1)
        _shot(page, "w16b-02-crop-placed-by-face")
        page.close()



def test_a_first_scene_without_the_video_model_asks_with_its_license_and_the_sign_in(edge, clips, tmp_path) -> None:
    """W16c (the Owner: "We don't need it in the setup instructions, which users often skip, if the app just supports
    the condition"): the app started without the gated video model; the first scene asks for it with its license page;
    the yes finds this PC not signed in: the sign-in field (a password field, cleared after use) signs in and checks
    again; the license is not accepted yet: its page, Check again; then the download, and the scene starts."""
    library = download_fakes.FakeHubLibrary(signed_in=False)
    with Hub() as hub, App(tmp_path / "app", clips, hub, video=False, library=library,
                           preinstall=("duration-head",)) as app:  # fmt: skip
        page = edge.new_page()
        page.set_viewport_size({"width": 1280, "height": 1000})
        page.goto(app.base + "/")
        page.get_by_test_id("seed-file").set_input_files(str(player.IMAGE))
        page.get_by_test_id("seed-prompt").fill("she smiles at the window")
        page.get_by_test_id("seed-start").click()
        question = _question(page, "video")
        license_ = question.get_by_test_id("models-question-license")
        expect(license_).to_have_count(1)
        expect(license_).to_have_text("Open license page")
        expect(license_).to_have_attribute("href", "https://huggingface.co/org/ltx")
        expect(license_).to_have_attribute("target", "_blank")
        expect(license_).to_have_attribute("rel", "noopener noreferrer")
        _shot(page, "w16c-01-video-model-question-with-license")
        question.get_by_test_id("models-question-download").click()
        question = _question(page, "video")
        expect(question.get_by_test_id("models-question-access")).to_have_attribute("data-state", "not_signed_in")
        token = question.get_by_test_id("models-question-sign-in-token")
        expect(token).to_have_attribute("type", "password")
        expect(question.get_by_test_id("models-question-sign-in-tokens")).to_have_attribute(
            "href", "https://huggingface.co/settings/tokens")
        expect(question.get_by_test_id("models-question-download")).to_have_text("Check again")
        _shot(page, "w16c-02-not-signed-in-sign-in-field")
        token.fill(download_fakes.FakeHubLibrary.NAME + "-wrong")
        question.get_by_test_id("models-question-sign-in-submit").click()
        expect(question.get_by_test_id("models-question-sign-in-error")).to_have_text(
            "Hugging Face did not accept that token: check it and try again.")
        expect(token).to_have_value("")  # cleared after each try
        token.fill("good-token-0001")
        question.get_by_test_id("models-question-sign-in-submit").click()  # signs in, then checks again
        expect(question.get_by_test_id("models-question-access")).to_have_attribute("data-state", "license")
        expect(question.get_by_test_id("models-question-sign-in-token")).to_have_count(0)
        assert library.token == "good-token-0001" and "good-token-0001" not in page.content()
        _shot(page, "w16c-03-license-not-accepted")
        library.accepted.add("org/ltx")  # accepted on the license page
        question.get_by_test_id("models-question-download").click()  # Check again
        expect(page.get_by_test_id("models-gate")).to_have_count(0)
        _wait_idle(app)
        opening = app.record(lambda r: r.kind == "seeded_opening")
        app.published(opening.revision)
        assert app.reselected == 1 and not app.runtime.video_model_missing  # selected again: no restart
        expect(page.get_by_test_id("direction")).to_be_visible()
        page.get_by_test_id("settings-open").click()
        expect(page.get_by_test_id("settings-hub-status")).to_contain_text("Signed in as fixture-user")
        _shot(page, "w16c-04-settings-signed-in")
        page.get_by_test_id("settings-hub-sign-out").click()
        expect(page.get_by_test_id("settings-hub-status")).to_contain_text("Not signed in")
        expect(page.get_by_test_id("settings-hub-sign-in-token")).to_have_attribute("type", "password")
        assert library.token is None
        page.close()


def test_a_first_directed_scene_without_the_director_asks_no_says_so_and_yes_starts_it(edge, clips, tmp_path) -> None:
    """W17 (the Owner: the app handles its own preconditions instead of relying on setup instructions): the app started
    without the director's model; a new scene with words and the director on asks for it with the same question; No
    says plainly that the scene did not start; asked again, Download fetches it in the bar, the director starts on it
    (no restart) and the scene starts."""
    with Hub() as hub, App(tmp_path / "app", clips, hub, director=False, preinstall=("duration-head",)) as app:
        hub.hold_after = 1 << 20  # the bar is seen mid-way
        page = edge.new_page()
        page.set_viewport_size({"width": 1280, "height": 900})
        page.goto(app.base + "/")
        page.get_by_test_id("seed-file").set_input_files(str(player.IMAGE))
        page.get_by_test_id("seed-prompt").fill("she smiles at the window")
        page.get_by_test_id("seed-start").click()
        question = _question(page, "director")
        expect(question.get_by_test_id("models-question-text")).to_contain_text(
            "The director needs a model that isn't downloaded yet: Fixture director (")
        expect(question.get_by_test_id("models-question-no")).to_contain_text("No: nothing that needs the director happens")
        expect(question.get_by_test_id("models-question-license")).to_have_count(0)  # ungated
        _shot(page, "w17-01-director-question")
        question.get_by_test_id("models-question-cancel").click()  # No
        expect(page.get_by_test_id("models-gate")).to_have_count(0)
        error = page.get_by_test_id("seed-panel").locator(".field-error")
        expect(error).to_have_text(
            "The scene did not start: its opening needs the director, whose model is not downloaded. Turn the director "
            "off to start it with your words as typed.")
        assert app.runtime.snapshot().epoch == 0 and app.directors_started == 0 and hub.requests == []
        _shot(page, "w17-02-director-declined")
        page.get_by_test_id("seed-start").click()  # asked again
        question = _question(page, "director")
        question.get_by_test_id("models-question-download").click()
        bar = page.get_by_test_id("download-bar")
        expect(bar).to_have_attribute("data-operation", "director")
        expect(page.get_by_test_id("download-bar-status")).to_contain_text("Downloading Fixture director")
        _shot(page, "w17-03-director-downloading")
        hub.release.set()
        _wait_idle(app)
        expect(bar).to_have_count(0)
        opening = app.record(lambda r: r.kind == "seeded_opening")
        app.published(opening.revision)
        assert app.directors_started == 1 and not app.runtime.director_missing  # started on it: no restart
        assert app.runtime.snapshot().director_id == player.FakeDirector().bundle_id
        expect(page.get_by_test_id("direction")).to_be_visible()
        _shot(page, "w17-04-director-scene-started")
        page.close()
