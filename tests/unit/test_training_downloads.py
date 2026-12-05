"""W11: a training that needs a model that is not on disk asks once, downloads it, verifies it and trains; no is no.

The downloads are real: the app's download child (``models/fetch_child.py``, the same ``run_fetch`` as ``models
fetch``) runs in its own process against a local fake HTTP server serving small fixture files (``fake_hub_child.py``
hands it a hub client for that server: no Hugging Face, no token), with a fixture lock pinning their sizes and SHA-256
and two fixture requirements shaped like the real ones (a gated "dev transformer" in the system video model's training
folder; a "background removal" model needed by every background setting but "keep"). The trainer is the fake trainer
of ``training_fakes.py``; nothing touches a GPU. Settings use a scratch repository root and state root.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest

from i_am_the_director_now.models import downloader
from i_am_the_director_now.models import training_assets as assets
from i_am_the_director_now.models.manifest import (
    METADATA_ONLY,
    VERIFIED,
    LockedBundle,
    LockedFile,
    ModelLock,
    read_bundle_manifest,
)
from i_am_the_director_now.persistence.training import TrainingRows
from i_am_the_director_now.training import backgrounds, jobs

from .download_fakes import (BG_BYTES, DEV_ASSET, DEV_BYTES, DEV_PATH, DEV_SPEC, HERE, REV, FakeHub, bg_path, write_lock,
                             make_downloads)
from .test_api import TIMEOUT, _seed
from .test_training import JobRig, TrainRig, _client, _ready_actor, _wait_job
from .training_fakes import FakeChild, fake_detect, plenty_memory


@pytest.fixture
def hub():
    server = FakeHub()
    yield server
    server.release.set()
    server.shutdown()
    server.server_close()


class DownloadRig(JobRig):
    """The job rig (fake trainer, fake host) whose runner downloads the fixture models from the fake Hub."""

    def __init__(self, tmp_path: Path, hub: FakeHub, **download_kw) -> None:
        self.hub = hub
        self.download_kw = download_kw
        self.spawned: list[Path] = []
        self.tmp_path = tmp_path
        super().__init__(tmp_path)
        write_lock(self.settings)

    def make_runner(self) -> jobs.TrainingRunner:
        def spawn(args, **kw):
            child = FakeChild(args, script=self.script, **kw)
            self.children.append(child)
            return child

        downloads = make_downloads(self.settings, self.hub, spawned=self.spawned, **self.download_kw)
        return jobs.TrainingRunner(
            self.settings, self.store, self.cast, self.host, spawn=spawn, environment=lambda s, log: Path("python.exe"),
            assets=lambda s: assets.verified_transformer(s, DEV_ASSET), base_files=lambda s: (Path("te"), Path("vae")),
            detect=fake_detect, measure=self.measure, steps=self.steps, checkpoint_every=3, poll_s=0.01,
            picture=None, downloads=downloads,
        )  # fmt: skip

    def placed(self) -> dict[str, bool]:
        return {"dev": assets.asset_path(self.settings, DEV_ASSET).exists(), "bg": bg_path(self.settings).exists()}

    def staging(self) -> list[Path]:
        dev_dir = Path(self.settings.models_downloaded_dir) / "video" / "ltx-2.5" / "training"
        return [d for d in (downloader.staging_dir(dev_dir), downloader.staging_dir(bg_path(self.settings).parent))
                if d.exists()]  # fmt: skip

    def wait_download(self, timeout: float = TIMEOUT) -> dict | None:
        deadline = time.monotonic() + timeout
        while self.runner.downloads.running:
            assert time.monotonic() < deadline, "the download did not end"
            threading.Event().wait(0.02)
        return self.runner.downloads.view()

    def wait_progress(self, timeout: float = TIMEOUT) -> dict:
        deadline = time.monotonic() + timeout
        while True:
            view = self.runner.downloads.view()
            if view and view.get("running") and view["done_bytes"] > 0:
                return view
            assert time.monotonic() < deadline, "no progress"
            threading.Event().wait(0.02)

    def wait_job(self, timeout: float = TIMEOUT) -> dict:
        deadline = time.monotonic() + timeout
        while not TrainingRows(self.store).jobs() or self.runner.running:
            assert time.monotonic() < deadline, "no training ended"
            threading.Event().wait(0.02)
        return TrainingRows(self.store).jobs()[0]


@pytest.fixture
def rig(tmp_path, hub):
    r = DownloadRig(tmp_path, hub)
    yield r
    hub.release.set()
    r.close()


def _events(rig) -> list[dict]:
    path = Path(rig.settings.cache_dir) / "model-downloads" / "events.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


# --- asking ---------------------------------------------------------------------------------------------------------


def test_train_asks_first_listing_each_model_its_size_and_the_free_space(rig, hub) -> None:
    aid = rig.actor()
    with pytest.raises(jobs.ModelsNeeded) as caught:
        rig.runner.start(aid)
    offer = caught.value.offer
    assert [m["label"] for m in offer["models"]] == ["Dev transformer", "Background removal"]  # mask: both
    assert [m["bytes"] for m in offer["models"]] == [len(DEV_BYTES), len(BG_BYTES)]
    assert offer["enough_space"] is True and offer["space_text"] is None
    assert offer["models"][0]["free_bytes"] == 10**15 and offer["models"][0]["gated"] is True
    assert offer["text"] == ("Training needs 2 models that aren't downloaded yet: Dev transformer (3 MB), Background "
                             "removal (1 MB). Download them now? Training starts when they're ready.")  # fmt: skip
    assert str(caught.value) == offer["text"]


def test_no_means_no_training_and_no_files(rig, hub) -> None:
    aid = rig.actor()
    for _ in range(2):  # asking twice changes nothing either
        with pytest.raises(jobs.ModelsNeeded):
            rig.runner.start(aid)
    assert TrainingRows(rig.store).jobs() == [] and rig.children == [] and not rig.runner.running
    assert rig.spawned == [] and hub.requests == []  # nothing downloaded, not even asked for
    assert rig.placed() == {"dev": False, "bg": False} and rig.staging() == []
    assert rig.runner.downloads.view() is None and rig.runner.view()["download"] is None
    assert not (Path(rig.settings.cache_dir) / "model-downloads").exists()


def test_without_enough_free_space_there_is_no_download(tmp_path, hub) -> None:
    rig = DownloadRig(tmp_path, hub, free=len(DEV_BYTES) + downloader.DISK_MARGIN_BYTES - 1)
    try:
        aid = rig.actor()
        with pytest.raises(jobs.ModelsNeeded) as caught:
            rig.runner.start(aid, download=True)  # a yes cannot override it
        offer = caught.value.offer
        assert offer["enough_space"] is False
        assert "Not enough free space" in offer["space_text"] and "Settings → Storage" in offer["space_text"]
        assert "1.1 GB margin" in offer["space_text"]
        assert offer["space_text"] in str(caught.value)
        assert rig.spawned == [] and hub.requests == [] and TrainingRows(rig.store).jobs() == []
    finally:
        rig.close()


def test_background_removal_is_needed_only_by_the_settings_that_use_it(rig, hub) -> None:
    labels = lambda mode: [m["label"] for m in (rig.runner.models_offer(mode) or {"models": []})["models"]]  # noqa: E731
    assert labels("keep") == ["Dev transformer"]
    for mode in ("mask", "grey", "varied"):
        assert labels(mode) == ["Dev transformer", "Background removal"]
    path = assets.asset_path(rig.settings, DEV_ASSET)  # the dev transformer in place: keep needs nothing
    path.parent.mkdir(parents=True)
    path.write_bytes(DEV_BYTES)
    assert rig.runner.models_offer("keep") is None and labels("mask") == ["Background removal"]
    rig.store.save_preferences({backgrounds.PREFERENCE_KEY: "keep"})
    rig.runner.start(rig.actor())  # no question: it trains
    assert rig.wait_job()["state"] == "done" and hub.requests == []


# --- yes: download, verify, train ------------------------------------------------------------------------------------


def test_yes_downloads_verifies_and_then_trains_as_train_would_have(rig, hub) -> None:
    aid = rig.actor()
    with pytest.raises(jobs.ModelsNeeded):
        rig.runner.start(aid)
    view = rig.runner.start(aid, download=True)
    assert view["download"]["running"] is True and view["download"]["actor_id"] == aid
    assert TrainingRows(rig.store).jobs() == []  # the training starts when the models verify
    job = rig.wait_job()
    assert job["state"] == "done" and job["actor_id"] == aid
    assert rig.placed() == {"dev": True, "bg": True} and rig.staging() == []
    assert assets.asset_path(rig.settings, DEV_ASSET).read_bytes() == DEV_BYTES
    assert bg_path(rig.settings).read_bytes() == BG_BYTES
    # The trainer got the downloaded file, verified the way a placed file is.
    assert rig.children[0].config["training_strategy"]["model"]["model_path"] == str(assets.asset_path(rig.settings, DEV_ASSET))
    assert assets.status(rig.settings, DEV_ASSET)["state"] == "verified"
    # The same lock and manifest update as `models fetch`.
    lock = ModelLock.load(Path(rig.settings.models_lock_file))
    assert [f.verification for f in lock.bundles["fixture-dev"].files] == [VERIFIED]
    assert set(read_bundle_manifest(Path(rig.settings.bundle_manifest_file))) == {"fixture-dev", "fixture-bg"}
    events = _events(rig)
    kinds = [e["event"] for e in events]
    assert kinds.count("downloading") == 2 and kinds.count("verified") == 2 and "progress" in kinds
    assert events[-1] == {**events[-1], "event": "done", "code": 0, "torch_loaded": False}  # never the GPU stack
    assert rig.runner.downloads.view() is None  # nothing left to say
    assert hub.requests.count("api/models/org/dev/auth-check") == 1  # gated: the access check first


def test_the_download_is_said_to_run_until_the_training_it_was_for_has_started(rig, hub) -> None:
    """The Cast follows a training's download while it runs and the training while it runs, and stops following when
    neither does: while the verified download hands over to its training, the download still says it runs."""
    aid = rig.actor()
    handing, go = threading.Event(), threading.Event()
    downloaded = rig.runner._downloaded

    def held(actor_id: str, picture_only: bool = False) -> None:  # the training starts late (#46)
        handing.set()
        assert go.wait(TIMEOUT)
        downloaded(actor_id, picture_only)

    rig.runner._downloaded = held
    rig.runner.start(aid, download=True)
    assert handing.wait(TIMEOUT)
    assert not rig.runner.downloads.running  # the training it starts may start a download itself
    view = rig.runner.view()
    assert view["running"] is None and TrainingRows(rig.store).jobs() == []
    assert view["download"]["running"] is True and view["download"]["actor_id"] == aid
    assert view["download"]["done_bytes"] == view["download"]["total_bytes"]  # every model is verified
    go.set()
    assert rig.wait_job()["state"] == "done"
    assert rig.runner.downloads.wait_idle(TIMEOUT) and rig.runner.downloads.view() is None


def test_the_busy_reason_names_the_training_a_finished_download_hands_over_to(rig, hub) -> None:
    """#152: while the verified download hands over to its training, the Cast's busy reason names what the download
    view says still runs (Ada's training), as it does while the models download."""
    aid = rig.actor()
    handing, go = threading.Event(), threading.Event()
    downloaded = rig.runner._downloaded
    said = "The models for Ada's training are downloading; one download runs at a time."

    def held(actor_id: str, picture_only: bool = False) -> None:  # the training starts late
        handing.set()
        assert go.wait(TIMEOUT)
        downloaded(actor_id, picture_only)

    rig.runner._downloaded = held
    view = rig.runner.start(aid, download=True)
    assert view["download"]["busy"] == said  # while the models download
    try:
        assert handing.wait(TIMEOUT)
        assert not rig.runner.downloads.running
        download = rig.runner.view()["download"]
        assert download["running"] is True and download["actor_id"] == aid
        assert rig.runner.downloads.busy_text() == said and download["busy"] == said
    finally:
        go.set()
    assert rig.wait_job()["state"] == "done"
    assert rig.runner.downloads.wait_idle(TIMEOUT) and rig.runner.downloads.view() is None


def test_progress_names_the_model_and_counts_bytes(rig, hub) -> None:
    hub.hold_after = 1024 * 1024
    aid = rig.actor()
    rig.runner.start(aid, download=True)
    view = rig.wait_progress()
    assert view["model"] == "Dev transformer" and (view["index"], view["count"]) == (1, 2)
    assert view["total_bytes"] == len(DEV_BYTES) + len(BG_BYTES)
    deadline = time.monotonic() + TIMEOUT
    while rig.runner.downloads.view()["done_bytes"] < 1024 * 1024:
        assert time.monotonic() < deadline
        threading.Event().wait(0.02)
    view = rig.runner.downloads.view()
    assert view["state"] == "downloading" and 0 < view["percent"] < 100
    assert rig.runner.view()["download"]["running"] is True and rig.runner.view()["running"] is None
    hub.release.set()
    assert rig.wait_job()["state"] == "done"


# --- no, cancel, failures, restarts ----------------------------------------------------------------------------------


def test_cancel_mid_download_deletes_the_partial_file_and_never_trains(rig, hub) -> None:
    hub.hold_after = 1024 * 1024
    aid = rig.actor()
    rig.runner.start(aid, download=True)
    rig.wait_progress()
    assert rig.staging()  # the partial file
    view = rig.runner.cancel()
    assert view["download"]["state"] == "cancelled" and "no training started" in view["download"]["message"]
    assert rig.staging() == [] and rig.placed() == {"dev": False, "bg": False}
    hub.release.set()  # cancel returned after the download's thread ended: nothing can start a training any more
    assert not rig.runner.downloads._thread.is_alive()
    assert TrainingRows(rig.store).jobs() == [] and rig.children == []
    assert rig.runner.cancel() == {"download": {"state": "dismissed", "running": False}}  # the note is dismissed
    assert rig.runner.cancel() is None


def test_a_checksum_mismatch_installs_nothing_and_the_same_question_retries(rig, hub) -> None:
    hub.corrupt.add(DEV_PATH)
    aid = rig.actor()
    rig.runner.start(aid, download=True)
    view = rig.wait_download()
    assert view["state"] == "failed" and view["kind"] == "mismatch"
    assert view["message"] == ("The downloaded Dev transformer did not match its pinned checksum, so it was deleted. "
                               "Nothing was installed and no training started.")  # fmt: skip
    assert rig.placed()["dev"] is False and rig.staging() == [] and TrainingRows(rig.store).jobs() == []
    assert [m["label"] for m in view["offer"]["models"]][0] == "Dev transformer"  # asked again
    lock = ModelLock.load(Path(rig.settings.models_lock_file))
    assert [f.verification for f in lock.bundles["fixture-dev"].files] == [METADATA_ONLY]
    assert "fixture-dev" not in read_bundle_manifest(Path(rig.settings.bundle_manifest_file))
    hub.corrupt.clear()  # retry from the same question
    rig.runner.start(aid, download=True)
    assert rig.wait_job()["state"] == "done" and rig.placed() == {"dev": True, "bg": True}


@pytest.mark.parametrize("failure", ["network", "access", "space"])
def test_failures_are_said_plainly_with_nothing_half_installed(tmp_path, hub, failure: str) -> None:
    quota = 0
    if failure == "network":
        hub.drop_after = 512 * 1024
    elif failure == "access":
        hub.denied.add("org/dev")
    else:
        quota = 1024 * 1024  # the disk fills up after 1 MiB
    rig = DownloadRig(tmp_path, hub, quota=quota)
    try:
        aid = rig.actor()
        rig.runner.start(aid, download=True)
        view = rig.wait_download()
        assert view["state"] == "failed" and view["kind"] == failure, view
        expected = {
            "network": "Downloading Dev transformer stopped: the connection to Hugging Face failed.",
            "access": "Hugging Face refused access to Dev transformer: the account this PC is signed in with has not "
                      "accepted its license (or no account is signed in). Open its license page, accept it, then "
                      "download again.",  # W16c: the address is the page's button, never text
            "space": "The disk filled up while downloading Dev transformer; the partial file was deleted. Free some "
                     "space (Settings → Storage), then download again.",
        }[failure]  # fmt: skip
        assert view["message"] == expected + " Nothing was installed and no training started."
        assert rig.placed()["dev"] is False and rig.staging() == [] and TrainingRows(rig.store).jobs() == []
        assert rig.runner.view()["running"] is None
    finally:
        rig.close()


def test_an_app_stopped_mid_download_leaves_nothing_installed_and_never_trains_after_a_restart(rig, hub) -> None:
    hub.hold_after = 1024 * 1024
    aid = rig.actor()
    rig.runner.start(aid, download=True)
    rig.wait_progress()
    downloads = rig.runner.downloads
    downloads._end = lambda live, code: None  # the app dies: nothing of it runs after the kill
    downloads._live.child.terminate_tree()  # its kill-on-close job ends the download child with it
    assert rig.staging() and rig.placed() == {"dev": False, "bg": False}  # a partial file, not installed
    hub.release.set()
    downloads._thread.join(TIMEOUT)
    assert not downloads._thread.is_alive()
    rig.runner = rig.make_runner()  # the next start
    assert rig.runner.downloads.recovered == ["fixture-dev"] and rig.staging() == []
    assert TrainingRows(rig.store).jobs() == [] and rig.children == [] and rig.runner.view()["download"] is None
    with pytest.raises(jobs.ModelsNeeded):  # Train asks again
        rig.runner.start(aid)


def test_closing_the_app_stops_the_download_and_no_training_starts(rig, hub) -> None:
    hub.hold_after = 1024 * 1024
    aid = rig.actor()
    rig.runner.start(aid, download=True)
    rig.wait_progress()
    rig.runner.close()
    assert not rig.runner.downloads.running and rig.staging() == [] and rig.placed()["dev"] is False
    hub.release.set()  # close returned after the download's thread ended
    assert not rig.runner.downloads._thread.is_alive()
    assert TrainingRows(rig.store).jobs() == []


# --- one at a time, the rest of the app keeps working -----------------------------------------------------------------


class ApiDownloadRig(TrainRig):
    """The API rig (scene runtime, fake renderer and trainer) with the fixture downloads."""

    hub: FakeHub

    def factory(self, settings):
        runtime = super().factory(settings)
        write_lock(settings)
        old = runtime.training
        runtime.training = jobs.TrainingRunner(
            settings, old.store, old.cast, runtime, spawn=old._spawn, environment=old._environment,
            assets=lambda s: assets.verified_transformer(s, DEV_ASSET), base_files=old._base_files,
            detect=old._detect, measure=plenty_memory, steps=6, checkpoint_every=3, poll_s=0.01,
            picture=None, downloads=make_downloads(settings, self.hub),
        )  # fmt: skip
        return runtime


def test_through_the_api_one_download_at_a_time_while_scenes_keep_working(tmp_path, hub) -> None:
    rig = ApiDownloadRig(tmp_path)
    rig.hub = hub
    hub.hold_after = 1024 * 1024
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        ada = _ready_actor(c)["actor_id"]
        bob = _ready_actor(c, name="Bob")["actor_id"]
        r = c.post(f"/api/cast/actors/{ada}/train")
        assert r.status_code == 409 and r.json()["models_needed"]["enough_space"] is True
        assert r.json()["detail"].startswith("Training needs 2 models") and r.json()["training"]["download"] is None
        r = c.post(f"/api/cast/actors/{ada}/train", json={"download": True})
        assert r.status_code == 202 and r.json()["training"]["download"]["running"] is True
        deadline = time.monotonic() + TIMEOUT
        while not (c.get("/api/cast").json()["training"]["download"] or {}).get("done_bytes"):
            assert time.monotonic() < deadline
            threading.Event().wait(0.02)
        for who in (ada, bob):  # a second request says a download runs
            r = c.post(f"/api/cast/actors/{who}/train", json={"download": True})
            assert r.status_code == 409 and r.json()["detail"] == ("The models for Ada's training are downloading; "
                                                                    "one download runs at a time.")  # fmt: skip
        assert c.get("/api/state").json()["renders_paused"] is None  # rendering is not paused
        seeded = _seed(c, prompt="she smiles")
        assert seeded.status_code in (200, 202), seeded.text  # a scene starts meanwhile
        hub.release.set()
        view = _wait_job(c)
        deadline = time.monotonic() + TIMEOUT
        while view["training"]["last"].get(ada, {}).get("state") != "done":
            assert time.monotonic() < deadline
            threading.Event().wait(0.02)
            view = _wait_job(c)
        assert view["training"]["download"] is None


def test_cancel_through_the_api(tmp_path, hub) -> None:
    rig = ApiDownloadRig(tmp_path)
    rig.hub = hub
    hub.hold_after = 1024 * 1024
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        ada = _ready_actor(c)["actor_id"]
        assert c.post(f"/api/cast/actors/{ada}/train", json={"download": True}).status_code == 202
        r = c.post("/api/cast/training/cancel")
        assert r.status_code == 200 and r.json()["training"]["download"]["state"] == "cancelled"
        assert c.post("/api/cast/training/cancel").status_code == 200  # dismisses the note
        assert c.post("/api/cast/training/cancel").status_code == 409
        assert c.get("/api/cast").json()["training"]["last"] == {}
        hub.release.set()


def test_the_page_facing_refusal_names_no_terminal_command(tmp_path) -> None:
    from i_am_the_director_now.settings import Settings

    settings = Settings(repo_root=tmp_path / "clone")
    with pytest.raises(assets.TrainingAssetUnavailable) as caught:
        assets.verified_transformer(settings)
    text = str(caught.value)
    assert "python" not in text and "fetch" not in text and "press Train again" in text


def test_the_production_requirements_name_the_real_models() -> None:
    from i_am_the_director_now.models.downloads import PICTURE_PART, PICTURE_TRAINER, TRAINING_ENVIRONMENT, VIDEO_PART
    from i_am_the_director_now.models.manifest import (
        BIREFNET, DIRECTOR, FLUX2_KLEIN, FLUX2_KLEIN_BASE_TRANSFORMER, LTX, LTX_DEV_TRANSFORMER,
    )  # fmt: skip
    from i_am_the_director_now.training.downloads import REQUIREMENTS as REAL

    # W17: the director (it describes what is trained, except with the backgrounds kept) and the environment too; the
    # video model, whose text encoder and VAE it reads (at the version the app pins). W87: the picture LoRA's part
    # needs the image model, its base transformer and its trainer script (and BiRefNet and the environment too).
    video, picture, both = (VIDEO_PART,), (PICTURE_PART,), (VIDEO_PART, PICTURE_PART)
    assert [(r.spec or r.name, r.for_mode("keep"), r.for_mode("mask"), r.parts) for r in REAL] == [
        (LTX_DEV_TRANSFORMER, True, True, video), (BIREFNET, False, True, both), (FLUX2_KLEIN, True, True, picture),
        (FLUX2_KLEIN_BASE_TRANSFORMER, True, True, picture), (PICTURE_TRAINER, True, True, picture),
        (LTX, True, True, video), (DIRECTOR, False, True, video), (TRAINING_ENVIRONMENT, True, True, both)]
    assert all(r.for_mode(m) for m in ("grey", "varied") for r in REAL)


def test_the_download_child_runs_the_fetch_with_every_bundle_required(tmp_path, hub) -> None:
    """An optional bundle's failure is a failure here (``models fetch`` only warns about it)."""
    from i_am_the_director_now.models import fetch_child

    spec = fetch_child.spec_from_json(fetch_child.spec_to_json(DEV_SPEC))
    assert spec == DEV_SPEC and spec.optional
    hub.denied.add("org/dev")
    root = tmp_path / "root"
    lock = root / "models.lock.json"
    root.mkdir()
    ModelLock({"fixture-dev": LockedBundle(DEV_SPEC.label, DEV_SPEC.repo_id, REV, True, (
        LockedFile(DEV_PATH, len(DEV_BYTES), DEV_ASSET.sha256, METADATA_ONLY),))}).save(lock)  # fmt: skip
    request = tmp_path / "request.json"
    request.write_text(json.dumps({"bundles": [fetch_child.spec_to_json(DEV_SPEC)], "lock": str(lock),
                                   "downloaded_root": str(root / "d"), "manifest": str(root / "bundles.json"),
                                   "hub_cache": str(root / "hub"), "repo_root": str(root)}), encoding="utf-8")  # fmt: skip
    events = tmp_path / "events.jsonl"
    hub_client = _load_fake_hub_child().HttpHub(hub.base, 0)
    assert fetch_child.main([str(request), str(events)], hub=hub_client, every_s=0.05) == downloader.EXIT_ACCESS_REQUIRED
    kinds = [json.loads(line) for line in events.read_text(encoding="utf-8").splitlines()]
    assert [(e["event"], e.get("kind")) for e in kinds][:1] == [("failed", "access")]
    assert kinds[-1]["event"] == "done" and kinds[-1]["code"] == downloader.EXIT_ACCESS_REQUIRED


def _load_fake_hub_child():
    import importlib.util

    spec = importlib.util.spec_from_file_location("fake_hub_child", HERE / "fake_hub_child.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_free_space_is_read_on_the_drive_that_will_hold_the_models(tmp_path, hub) -> None:
    seen: list[Path] = []
    rig = DownloadRig(tmp_path, hub)
    try:
        rig.runner.downloads._disk_free = lambda p: seen.append(p) or 10**15
        offer = rig.runner.models_offer("mask")
        assert seen and all(Path(rig.settings.repo_root) in [p, *p.parents] for p in seen)  # the nearest existing folder
        assert offer["drives"][0]["drive"] == str(tmp_path)[:2]
    finally:
        rig.close()

