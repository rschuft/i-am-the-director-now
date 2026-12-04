"""Browser contract (W11): a training whose models are not downloaded asks first, in headless Microsoft Edge.

The training contract's app (``test_browser_training.py``: the real runtime, API and built page, the fake trainer) with
the training's real downloads: the app's download child fetches the fixture models of ``tests/unit/download_fakes.py``
from a local fake HTTP server (no Hugging Face, no token). Covers: Train asks once, listing each model with its size and
its drive's free space; Cancel downloads nothing and trains nothing; without enough free space there is no Download,
only the space needed and Settings → Storage; Download shows the progress (the model, bytes, %) where the training
status appears, with Cancel; a checksum mismatch is said plainly and the same question is asked again; the retry
downloads, verifies and trains.

Skips like ``test_browser_player.py``. ``IATDN_SHOTS_DIR=<folder>`` saves the screenshots.
"""

import importlib.util
import sys
import threading
import time
from pathlib import Path

from i_am_the_director_now.device_memory import Card
from i_am_the_director_now.models import training_assets as assets
from i_am_the_director_now.persistence.training import TrainingRows
from i_am_the_director_now.training import export, handoff, jobs

HERE = Path(__file__).resolve().parent


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


training_contract = _load("browser_training", HERE / "test_browser_training.py")
cast_contract = training_contract.cast_contract
player = training_contract.player
pytestmark = player.pytestmark
edge = player.edge
clips = player.clips
expect = player.expect
UI_MS = player.UI_MS  # the bound of a wait on work in the background (the photos' captions, the download child)
download_fakes = _load("download_fakes", HERE.parent / "unit" / "download_fakes.py")


class App(training_contract.App):
    """The training contract's app whose training downloads the fixture models from ``hub``."""

    def __init__(self, root: Path, clips_: list[Path], hub, **kw) -> None:
        super().__init__(root, clips_, training_contract.training_fakes, **kw)
        self.hub = hub
        self.free = 812_400_000_000

    def _factory(self, settings):
        runtime = super()._factory(settings)
        download_fakes.write_lock(settings)
        old = runtime.training
        runtime.training = jobs.TrainingRunner(
            settings, old.store, old.cast, runtime, spawn=old._spawn, environment=old._environment,
            assets=lambda s: assets.verified_transformer(s, download_fakes.DEV_ASSET), base_files=old._base_files,
            detect=old._detect, measure=self.fakes.plenty_memory, steps=6, checkpoint_every=3, poll_s=0.02,
            picture=None, downloads=download_fakes.make_downloads(settings, self.hub),
        )  # fmt: skip
        runtime.training.downloads._disk_free = lambda p: self.free
        return runtime


def _until(predicate, timeout: float = player.TIMEOUT) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "timed out"
        threading.Event().wait(0.02)


def test_a_training_asks_before_it_downloads_its_models(edge, clips, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(export, "_suffix", lambda: "0001")
    hub = download_fakes.FakeHub()
    shots = cast_contract._shot
    try:
        with App(tmp_path, clips, hub) as app:
            page = edge.new_page()
            page.set_viewport_size({"width": 1400, "height": 1300})
            page.goto(app.base + "/")
            page.get_by_test_id("cast-open").click()
            page.get_by_test_id("cast-add-name").fill("Ada")
            page.get_by_test_id("cast-add-submit").click()
            expect(page.get_by_test_id("cast-actor")).to_have_count(1)
            page.get_by_test_id("cast-photo-files").set_input_files(
                [str(p) for p in training_contract._photos(tmp_path, 10)])
            expect(page.get_by_test_id("cast-photo")).to_have_count(10, timeout=UI_MS)
            app.runtime.cast.wait_captions(player.TIMEOUT)
            train = page.get_by_test_id("actor-train")
            expect(train).to_be_enabled(timeout=UI_MS)  # the page reads the cast again every 1.5 s while captions run
            confirm = page.get_by_test_id("actor-train-confirm")
            training = page.get_by_test_id("actor-training")

            # A card that cannot hold the trainer: refused where the Cast shows its refusals, without the question.
            roomy = handoff.read_card
            monkeypatch.setattr(handoff, "read_card", lambda: Card(23.0, 24.0))
            train.click()
            refused = page.get_by_test_id("cast-error")
            expect(refused).to_have_text("training an actor needs 28 GB of free video memory, so it cannot run on this card")
            expect(refused).to_be_in_viewport(ratio=0.99)  # with no scroll (test_browser_cast_error.py: both widths)
            shots(page, "w65-train-refused-small-card")
            expect(confirm).to_have_count(0)
            assert hub.requests == [] and TrainingRows(app.runtime.store).jobs() == []
            monkeypatch.setattr(handoff, "read_card", roomy)

            # Not enough free space: no Download, the space needed and Settings → Storage.
            app.free = 5 * 10**6
            train.click()
            expect(confirm).to_have_attribute("data-enough", "false")
            expect(refused).to_have_count(0)
            # W16: the same question component every other operation shows (ModelsQuestion), here inline.
            expect(confirm).to_have_class("models-question cast-train-confirm")
            expect(confirm).to_have_attribute("data-operation", "training")
            expect(page.get_by_test_id("actor-train-confirm-download")).to_have_count(0)
            expect(page.get_by_test_id("actor-train-confirm-space")).to_contain_text("Settings → Storage")
            training.scroll_into_view_if_needed()
            shots(page, "w11-04-not-enough-space")
            page.get_by_test_id("actor-train-confirm-cancel").click()
            expect(confirm).to_have_count(0)

            # The question: each model, its size, its drive's free space; Cancel downloads and trains nothing.
            app.free = 812_400_000_000
            train.click()
            expect(confirm).to_have_attribute("data-enough", "true")
            expect(page.get_by_test_id("actor-train-confirm-text")).to_have_text(
                "Training needs 2 models that aren't downloaded yet: Dev transformer (3 MB), Background removal (1 MB). "
                "Download them now? Training starts when they're ready.")
            models = page.get_by_test_id("actor-train-confirm-model")
            expect(models).to_have_count(2)
            expect(models.nth(0)).to_contain_text("Dev transformer · 3 MB · ")
            expect(models.nth(0)).to_contain_text(" has 812.4 GB free")
            training.scroll_into_view_if_needed()
            shots(page, "w11-01-confirmation")
            page.get_by_test_id("actor-train-confirm-cancel").click()
            expect(confirm).to_have_count(0)
            assert hub.requests == [] and TrainingRows(app.runtime.store).jobs() == []

            # Download: the progress where the training status appears, with Cancel.
            hub.hold_after = 1024 * 1024
            train.click()
            page.get_by_test_id("actor-train-confirm-download").click()
            status = page.get_by_test_id("actor-train-download-status")
            # The download child reports what it has on disk about twice a second, once it has started.
            expect(status).to_contain_text("Downloading Dev transformer (1 of 2) · 1 MB of 3 MB · 32%", timeout=UI_MS)
            expect(train).to_be_disabled()
            expect(page.get_by_test_id("actor-train-cancel")).to_be_visible()
            training.scroll_into_view_if_needed()
            shots(page, "w11-02-progress")
            page.get_by_test_id("actor-train-cancel").click()
            expect(page.get_by_test_id("actor-train-download-note")).to_contain_text("Download cancelled", timeout=UI_MS)
            expect(status).to_have_count(0)
            hub.release.set()
            assert TrainingRows(app.runtime.store).jobs() == []

            # A checksum mismatch: said plainly, the same question again; the retry trains.
            hub.hold_after = None
            hub.corrupt.add(download_fakes.DEV_PATH)
            train.click()
            page.get_by_test_id("actor-train-confirm-download").click()
            failed = page.get_by_test_id("actor-train-download-failed")
            expect(failed).to_have_text("The downloaded Dev transformer did not match its pinned checksum, so it was "
                                        "deleted. Nothing was installed and no training started.", timeout=UI_MS)
            expect(failed).to_have_attribute("data-kind", "mismatch")
            expect(page.get_by_test_id("actor-train-confirm-download")).to_be_visible()
            training.scroll_into_view_if_needed()
            shots(page, "w11-03-failure")
            hub.corrupt.clear()
            page.get_by_test_id("actor-train-confirm-download").click()
            result = page.get_by_test_id("actor-train-result")
            expect(result).to_have_attribute("data-state", "done", timeout=player.TIMEOUT * 1000)
            expect(result).to_contain_text("Bound: ada-0001.")
            expect(confirm).to_have_count(0)
            _until(lambda: TrainingRows(app.runtime.store).jobs())
            assert assets.asset_path(app.settings, download_fakes.DEV_ASSET).read_bytes() == download_fakes.DEV_BYTES
    finally:
        hub.release.set()
        hub.shutdown()
        hub.server_close()
