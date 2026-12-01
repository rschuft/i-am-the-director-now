"""W17: the app starts without the director's model; the first operation that needs the director asks to download it.

The Owner (2026-11-27): the app handles its own preconditions instead of relying on setup instructions, which users
skip; the W16 rule holds: ask; yes downloads, verifies and goes ahead (here: the director service starts on it, no
restart); no: that operation does not happen, and its message says so plainly. The operations: a direction (or redo,
or Retry) with the director on, a scene start whose opening is directed, a caption draft and a training's descriptions.

The rig is W16's (``test_model_downloads.W16Rig``: the app's shared download service over one fixture model per
operation, the real download child against a local fake Hub), launched without the director: the runtime's director
port has no service (``ServiceDirector(None, ...)``) and ``start_director`` hands it a fake service around the rig's fake
director when its fixture model is on disk. No GPU, no network, no Hugging Face, no llama.cpp.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from i_am_the_director_now.application.runtime_ports import NO_DIRECTOR_BUNDLE, DirectorNotDownloaded, ServiceDirector
from i_am_the_director_now.models import downloads as dl
from i_am_the_director_now.settings import Settings
from i_am_the_director_now.steering.director import CaptionResult, DirectorStatus, caption_request_sha256

from .download_fakes import FakeHub, installed
from .test_api import TIMEOUT
from .test_cast import _png_bytes
from .test_model_downloads import W16Rig, _no_command, _offer, _placed_seed
from .test_references_api import RefDirector
from .test_training import _client

CAPTION = "A woman with short dark hair in a grey sweater, head and shoulders, plain light background."


class Director(RefDirector):
    """The fake director, also the captioner (as the real one is)."""

    def __init__(self) -> None:
        super().__init__()
        self.captions: list[Path] = []

    def caption_key(self):  # noqa: ANN201
        return self.bundle_id, caption_request_sha256()

    def split_direction(self, text):  # noqa: ANN001, ANN201
        return ("split", text)

    def caption_image(self, image, previous=None, *, note=None):  # noqa: ANN001, ANN201
        self.captions.append(Path(image))
        return CaptionResult(CAPTION, None, 1.0, self.bundle_id, caption_request_sha256())


class Service:
    """The director service ``start_director_service`` would return (its selection, prompts, close)."""

    def __init__(self, director: Director) -> None:
        self.director = director
        self.prompts = SimpleNamespace(current=lambda: SimpleNamespace(sha256=director.current_prompt_sha()))
        self.selection = SimpleNamespace(to_json=lambda: {"bundle_id": director.bundle_id, "source": "default"},
                                         picks={}, slots=())  # fmt: skip
        self.fallback_reason = None
        self.closed = False

    def close(self) -> None:
        self.closed = True

    def status(self) -> DirectorStatus:
        return DirectorStatus(self.director.bundle_id, self.director.bundle_id, True, "ok", "p", True, None, True, 1, 4,
                              4096, 0)  # fmt: skip


class DirectorRig(W16Rig):
    """W16's rig launched without the director's model. ``fails``: the director does not start on it."""

    def __init__(self, root: Path, hub: FakeHub, *, fails: bool = False, **kw) -> None:  # noqa: ANN003
        super().__init__(root, hub, preinstall=("duration-head",), **kw)
        self.fake = Director()
        self.fails = fails
        self.started: list[Service] = []
        self.director = ServiceDirector(None, Service(self.fake).prompts)
        self.captioner = None  # the cast has no captioner until the director starts

    def start_director(self) -> Service:
        if not installed(self.settings, "director"):
            raise RuntimeError("the director's model is not there")
        if self.fails:
            raise RuntimeError("llama-server exited during its startup probe")
        service = Service(self.fake)
        self.started.append(service)
        return service

    def factory(self, settings):  # noqa: ANN001, ANN201
        runtime = super().factory(settings)
        runtime.director_missing = True
        runtime.start_director = self.start_director
        return runtime


@pytest.fixture
def hub():
    server = FakeHub()
    yield server
    server.release.set()
    server.shutdown()
    server.server_close()


@pytest.fixture
def make_rig(tmp_path, hub):
    made: list[DirectorRig] = []

    def make(**kw) -> DirectorRig:  # noqa: ANN003
        rig = DirectorRig(tmp_path / f"rig{len(made)}", hub, **kw)
        made.append(rig)
        return rig

    yield make


def _wait(predicate, what: str) -> None:  # noqa: ANN001
    deadline = time.monotonic() + TIMEOUT
    while not predicate():
        assert time.monotonic() < deadline, what
        threading.Event().wait(0.02)


# --- a scene start ----------------------------------------------------------------------------------------------------


def test_a_directed_scene_start_asks_no_starts_nothing_and_yes_starts_the_director_and_the_scene(make_rig) -> None:
    rig = make_rig()
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        runtime = rig.runtime
        assert runtime.director_missing and runtime.snapshot().director_id == NO_DIRECTOR_BUNDLE
        offer = _offer(_placed_seed(c))
        assert offer["operation"] == dl.DIRECTOR and [m["name"] for m in offer["models"]] == ["director"]
        assert offer["text"].startswith("The director needs a model that isn't downloaded yet: Fixture director (")
        assert offer["licenses"] == [] and rig.requested() == []  # ungated; nothing downloaded yet
        r = _placed_seed(c, download="false")
        assert r.status_code == 409 and r.json()["detail"] == dl.DIRECTOR_DECLINED["scene"], r.text
        _no_command(r.json()["detail"])
        assert runtime.snapshot().epoch == 0 and rig.started == [] and rig.requested() == []
        r = _placed_seed(c, download="true")
        assert r.status_code == 202 and r.json()["download"]["operation"] == dl.DIRECTOR, r.text
        assert rig.wait_download() is None
        opening = rig.opening()
        assert rig.runtime is runtime and len(rig.started) == 1  # the director started on it: no restart
        assert not runtime.director_missing and runtime.snapshot().director_id == rig.fake.bundle_id
        assert rig.fake.kwargs and rig.fake.kwargs[0][0] == "opening"  # the opening was directed
        r = c.post("/api/scene", json={"instruction": "she waves"})  # nothing asked any more
        assert r.status_code == 202, r.text
        assert rig.wait_published(r.json()["revision"]).status == "published"
        status = c.get("/api/director/status").json()
        assert status["bundle_id"] == rig.fake.bundle_id and "not_downloaded" not in status
    assert opening.status == "published" and rig.requested() == ["org/director"]


def test_a_scene_with_the_director_off_starts_without_asking(make_rig) -> None:
    rig = make_rig()
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        files = {"image": ("photo.jpg", _png_bytes(), "image/png")}
        box = c.post("/api/seed/frame", files=files).json()["box"]
        import json

        r = c.post("/api/seed", files=files, data={"seed_prompt": "she smiles", "direct": "true",
                                                   "frame": json.dumps(box)})  # fmt: skip
        assert r.status_code == 202, r.text
        assert rig.wait_published(r.json()["revision"]).status == "published"
        r = c.post("/api/scene", json={"instruction": "she waves", "direct": True})  # the words as typed
        assert r.status_code == 202, r.text
        assert rig.wait_published(r.json()["revision"]).status == "published"
        status = c.get("/api/director/status").json()
        assert status["bundle_id"] == NO_DIRECTOR_BUNDLE and "is not downloaded yet" in status["not_downloaded"]
    assert rig.fake.kwargs == [] and rig.started == [] and rig.requested() == []


# --- a direction ------------------------------------------------------------------------------------------------------


def test_a_direction_asks_no_does_not_send_it_and_yes_directs_it_after_the_download(make_rig) -> None:
    rig = make_rig()
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        import json

        files = {"image": ("photo.jpg", _png_bytes(), "image/png")}
        box = c.post("/api/seed/frame", files=files).json()["box"]
        r = c.post("/api/seed", files=files, data={"seed_prompt": "she smiles", "direct": "true",
                                                   "frame": json.dumps(box)})  # fmt: skip
        rig.wait_published(r.json()["revision"])
        before = len(rig.runtime.snapshot().records)
        offer = _offer(c.post("/api/scene", json={"instruction": "she waves"}))
        assert offer["operation"] == dl.DIRECTOR
        r = c.post("/api/scene", json={"instruction": "she waves", "download": False})
        assert r.status_code == 409 and r.json()["detail"] == dl.DIRECTOR_DECLINED["direction"]
        assert len(rig.runtime.snapshot().records) == before and rig.requested() == []
        r = c.post("/api/scene", json={"instruction": "she waves", "download": True})
        assert r.status_code == 202 and r.json()["waiting"] is True, r.text
        assert rig.wait_download() is None
        _wait(lambda: len(rig.runtime.snapshot().records) > before, "the direction was not sent after the download")
        revision = max(x.revision for x in rig.runtime.snapshot().records)
        assert rig.wait_published(revision).status == "published"
    assert [k for k, _ in rig.fake.kwargs] == ["continuation"] and len(rig.started) == 1


def test_a_director_that_does_not_start_says_so_and_the_next_direction_asks_again(make_rig, caplog) -> None:
    rig = make_rig(fails=True)
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        r = _placed_seed(c, download="true")
        assert r.status_code == 202, r.text
        view = rig.wait_download()
        assert view["state"] == "failed" and view["kind"] == "start", view
        assert view["message"] == ("The models are downloaded, but the director did not start: the director's server "
                                   "could not be started; try again, and restart the app if it fails again")  # fmt: skip
        assert "llama-server exited during its startup probe" in caplog.text
        assert rig.runtime.director_missing and rig.runtime.snapshot().epoch == 0
        rig.fails = False
        r = _placed_seed(c)  # the model is there now: the start goes ahead, starting the director first
        assert r.status_code == 202, r.text
        assert rig.opening().status == "published" and len(rig.started) == 1
    assert rig.requested() == ["org/director"]  # downloaded once


def test_retry_of_a_directed_direction_asks_too(make_rig) -> None:
    rig = make_rig()
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        r = c.post("/api/scene/retry", json={"revision": 99})
        assert r.status_code == 409 and r.json()["models_needed"]["operation"] == dl.DIRECTOR, r.text
        r = c.post("/api/scene/retry", json={"revision": 99, "download": False})
        assert r.status_code == 409 and r.json()["detail"] == dl.DIRECTOR_DECLINED["direction"]
    assert rig.requested() == []


# --- a caption --------------------------------------------------------------------------------------------------------


def _actor(c) -> str:  # noqa: ANN001
    return next(a for a in c.post("/api/cast/actors", json={"name": "Ada"}).json()["actors"])["actor_id"]


def _photo(c, aid: str, shade: int = 0):  # noqa: ANN001, ANN202
    return c.post(f"/api/cast/actors/{aid}/photos",
                  files={"image": ("p.png", _png_bytes((1200, 900), (shade, 90, 110)), "image/png")})  # fmt: skip


def test_a_caption_asks_once_no_drafts_nothing_and_yes_drafts_the_waiting_captions(make_rig) -> None:
    rig = make_rig()
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        aid = _actor(c)
        r = _photo(c, aid)
        assert r.status_code == 200, r.text
        assert r.json()["models_needed"]["operation"] == dl.DIRECTOR  # the photo is in; its caption asks
        assert "not downloaded yet" in r.json()["captions"]["note"]
        r = c.post("/api/downloads/director", json={"download": False})
        assert r.status_code == 200 and r.json()["declined"] is True
        r = _photo(c, aid, 60)  # asked once per launch
        assert r.status_code == 200 and "models_needed" not in r.json()
        photo = r.json()["actors"][0]["photos"][0]["photo_id"]
        r = c.post(f"/api/cast/photos/{photo}/caption", json={})  # drafting again asks (the Owner's request)
        assert r.status_code == 409 and r.json()["models_needed"]["operation"] == dl.DIRECTOR, r.text
        r = c.post(f"/api/cast/photos/{photo}/caption", json={"download": False})
        assert r.status_code == 409 and r.json()["detail"] == dl.DIRECTOR_DECLINED["caption"]
        assert rig.fake.captions == [] and rig.requested() == []
        r = c.post(f"/api/cast/photos/{photo}/caption", json={"download": True})
        assert r.status_code == 202 and r.json()["download"]["operation"] == dl.DIRECTOR, r.text
        assert rig.wait_download() is None
        _wait(lambda: all(p["caption"] for p in c.get("/api/cast").json()["actors"][0]["photos"]),
              "the waiting captions were not drafted")  # fmt: skip
        photos = c.get("/api/cast").json()["actors"][0]["photos"]
        assert [p["caption"] for p in photos] == [CAPTION, CAPTION] and len(rig.fake.captions) == 2
        assert c.get("/api/cast").json()["captions"]["note"] is None
    assert len(rig.started) == 1


def test_the_director_question_through_the_caption_answer_route(make_rig) -> None:
    rig = make_rig()
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        aid = _actor(c)
        assert _photo(c, aid).json()["models_needed"]["operation"] == dl.DIRECTOR
        r = c.post("/api/downloads/director", json={"download": True})
        assert r.status_code == 202 and r.json()["download"]["operation"] == dl.DIRECTOR, r.text
        assert rig.wait_download() is None
        _wait(lambda: c.get("/api/cast").json()["actors"][0]["photos"][0]["caption"] == CAPTION, "no caption")
        r = _photo(c, aid, 80)  # the director runs now: drafted at once, nothing asked
        assert r.status_code == 200 and "models_needed" not in r.json()
    assert not rig.runtime.director_missing


# --- the port and the launch ------------------------------------------------------------------------------------------


def test_the_port_without_a_service_refuses_every_request_plainly() -> None:
    prompts = SimpleNamespace(current=lambda: SimpleNamespace(sha256="p" * 64))
    port = ServiceDirector(None, prompts)
    assert port.bundle_id == NO_DIRECTOR_BUNDLE and not port.running and port.current_prompt_sha() == "p" * 64
    for call in (lambda: port.caption_image(Path("x.png")), lambda: port.status(), lambda: port.caption_key()):
        with pytest.raises(DirectorNotDownloaded, match="the app asks to download it"):
            call()
    # A direction dispatched anyway (a restored one) waits for the director on its lane, then runs on it.
    director = Director()
    out: list = []
    waiting = threading.Thread(target=lambda: out.append(port.split_direction("she waves")))
    waiting.start()
    waiting.join(0.2)
    assert waiting.is_alive() and out == []
    port.attach(Service(director))
    waiting.join(TIMEOUT)
    assert not waiting.is_alive() and len(out) == 1
    port = ServiceDirector(None, prompts)
    port.stop_waiting()  # the runtime is closing: it fails now
    for call in (lambda: port.resolve_opening(Path("x.png"), "hi", "p"), lambda: port.caption_image(Path("x.png")),
                 lambda: port.split_direction("hi"), lambda: port.status(), lambda: port.caption_key()):
        with pytest.raises(DirectorNotDownloaded, match="the app asks to download it"):
            call()
    port.close()  # nothing to close
    service = Service(director)
    port.attach(service)
    assert port.running and port.bundle_id == director.bundle_id
    port.close()
    assert service.closed


def test_the_launch_has_no_director_until_its_files_are_there(tmp_path) -> None:
    from i_am_the_director_now.application.runtime_startup import launch_director_missing, model_report
    from i_am_the_director_now.models.manifest import DIRECTOR, ModelLock, local_file

    repo = Path(__file__).resolve().parents[2]
    settings = Settings(repo_root=tmp_path / "clone", port=8799, state_root=tmp_path / "state")
    (tmp_path / "clone").mkdir()
    import shutil

    shutil.copy(repo / "models.lock.json", settings.models_lock_file)
    assert launch_director_missing(settings)  # not downloaded: the app starts and asks
    report = model_report(None, None, settings)
    assert report["director"] is None and "is not downloaded yet" in report["director_model"]
    lock = ModelLock.load(Path(settings.models_lock_file)).bundles["director"]
    for f in lock.files:  # files of the pinned sizes: no longer "missing" (a broken one stops the launch as before)
        path = local_file(Path(settings.models_downloaded_dir), DIRECTOR, f.path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as fh:
            fh.truncate(f.bytes)
    assert not launch_director_missing(settings)


# --- a queue restored after a restart -----------------------------------------------------------------------------------


def _restored_without_director(tmp_path, hub):  # noqa: ANN001, ANN202
    """W16b's restored queue (two directions waiting when the app stopped), restored by a launch without the director's
    model (the length model is there): the queue waits for the director question."""
    from i_am_the_director_now.application.runtime import SceneRuntime
    from i_am_the_director_now.persistence.store import MediaRoots, SqliteSceneStore

    from .download_fakes import install, make_app_downloads
    from .test_model_downloads import GPU, _restored_queue
    from .test_scene_runtime import FakeDirector

    q, waiting = _restored_queue(tmp_path, hub)
    install(q.settings, "duration-head")
    fake = FakeDirector()
    store = SqliteSceneStore.open(q.site.db, MediaRoots.of(q.site.media))
    rt = SceneRuntime(director=ServiceDirector(None, Service(fake).prompts), renderer=q.renderer, media=q.site.media,
                      gpu_bundle_id=GPU, store=store)  # fmt: skip
    rt.downloads = make_app_downloads(q.settings, hub)
    rt.director_missing = True
    started: list = []

    def start() -> Service:
        assert installed(q.settings, "director")
        started.append(Service(fake))
        return started[-1]

    rt.start_director = start
    return q, rt, waiting, started


def test_a_restored_queue_waits_for_the_director_and_yes_renders_it(tmp_path, hub) -> None:
    from .test_scene_runtime import _published

    q, rt, waiting, started = _restored_without_director(tmp_path, hub)
    try:
        before = len(q.renderer.requests)
        assert rt.resume_restored_queue() is True  # held: its directions need the director
        question = rt.length_question()
        assert question is not None and question["operation"] == dl.DIRECTOR
        assert len(q.renderer.requests) == before
        view = rt.answer_length_question(True)
        assert view is not None and view["operation"] == dl.DIRECTOR
        assert rt.downloads.wait_idle(TIMEOUT)
        records = [_published(rt, r) for r in waiting]
        assert rt.length_question() is None and not rt.director_missing and len(started) == 1
    finally:
        rt.close()
    assert [r.status for r in records] == ["published", "published"]


def test_a_restored_queue_stays_held_when_the_director_is_declined(tmp_path, hub) -> None:
    q, rt, waiting, started = _restored_without_director(tmp_path, hub)
    try:
        before = len(q.renderer.requests)
        assert rt.resume_restored_queue() is True
        assert rt.answer_length_question(False) is None
        assert rt.length_question() is None  # not asked again in this launch
        assert rt.snapshot().pending_revision == waiting[0] and len(q.renderer.requests) == before  # nothing ran
    finally:
        rt.close()
    assert started == [] and hub.requests == []
