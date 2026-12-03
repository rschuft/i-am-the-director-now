"""W17: the training environment is one more thing a training's question fetches; nothing else builds it; its stamp does
not depend on line endings.

The Owner (2026-11-27): the app handles its own preconditions instead of relying on setup instructions, with the W16 rule
(ask; yes downloads, verifies and goes ahead; no: the operation does not happen). The question is W11's training
question over the shared download service; the build runs in the app's own download child (``models/fetch_child.py``)
through ``fake_hub_child.py``, whose ``IATDN_TEST_BUILD`` stands in for uv and the network (no download). The trainer
is the fake trainer of ``training_fakes.py``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from i_am_the_director_now.childproc import child_environment
from i_am_the_director_now.models import downloads as dl
from i_am_the_director_now.models import fetch_child
from i_am_the_director_now.models import training_assets as assets
from i_am_the_director_now.persistence.training import TrainingRows
from i_am_the_director_now.training import environment, jobs

from .download_fakes import DEV_ASSET, DEV_BYTES, HERE, REQUIREMENTS, FakeHub
from .test_training_downloads import DownloadRig
from .training_fakes import FakeChild, fake_detect


@pytest.fixture
def hub():
    server = FakeHub()
    yield server
    server.release.set()
    server.shutdown()
    server.server_close()


def _built(settings) -> bool:  # noqa: ANN001
    return (Path(settings.training_venv_dir) / "built.txt").is_file()


ENV = dl.Requirement(None, "Training environment (Python packages and the LTX-2 trainer)", lambda s: not _built(s),
                     operations=(dl.TRAINING,), build=dl.EnvironmentBuild(dl.TRAINING_ENVIRONMENT, 80_000_000,
                                                                         lambda s: Path(s.training_venv_dir)))  # fmt: skip


class EnvRig(DownloadRig):
    """W11's download rig with the training environment among the training's requirements; ``build`` is how the
    download child's build ends (ok / network / fail)."""

    def __init__(self, tmp_path: Path, hub: FakeHub, build: str = "ok") -> None:
        self.build = build
        super().__init__(tmp_path, hub)
        path = assets.asset_path(self.settings, DEV_ASSET)  # the models are there: only the environment is missing
        path.parent.mkdir(parents=True)
        path.write_bytes(DEV_BYTES)

    def make_runner(self) -> jobs.TrainingRunner:
        def spawn(args, **kw):  # noqa: ANN001, ANN202
            child = FakeChild(args, script=self.script, **kw)
            self.children.append(child)
            return child

        def args(request: Path, events: Path) -> list[str]:
            self.spawned.append(request)
            return [sys.executable, "-I", str(HERE / "fake_hub_child.py"), self.hub.base, "0", str(request), str(events)]

        env = child_environment(drop_names=("PYTHONPATH", "PYTHONHOME"),
                                extra={"CUDA_VISIBLE_DEVICES": "-1", "IATDN_TEST_BUILD": self.build})  # fmt: skip
        downloads = dl.ModelDownloads(self.settings, (*REQUIREMENTS, ENV), child_args=args, env=env,
                                      disk_free=lambda p: 10**15, poll_s=0.02)  # fmt: skip
        return jobs.TrainingRunner(
            self.settings, self.store, self.cast, self.host, spawn=spawn, environment=lambda s, log: Path("python.exe"),
            assets=lambda s: assets.verified_transformer(s, DEV_ASSET), base_files=lambda s: (Path("te"), Path("vae")),
            detect=fake_detect, measure=self.measure, steps=self.steps, checkpoint_every=3, poll_s=0.01,
            picture=None, downloads=downloads,
        )  # fmt: skip


@pytest.fixture
def make_rig(tmp_path, hub):
    made: list[EnvRig] = []

    def make(build: str = "ok") -> EnvRig:
        rig = EnvRig(tmp_path / f"rig{len(made)}", hub, build)
        made.append(rig)
        return rig

    yield make
    hub.release.set()
    for rig in made:
        rig.close()


def _keep(rig) -> str:  # noqa: ANN001
    from i_am_the_director_now.training import backgrounds

    rig.store.save_preferences({backgrounds.PREFERENCE_KEY: backgrounds.KEEP})  # BiRefNet not needed
    return rig.actor()


# --- the question -----------------------------------------------------------------------------------------------------


def test_the_training_question_lists_the_environment_with_its_estimated_size(make_rig) -> None:
    rig = make_rig()
    aid = _keep(rig)
    with pytest.raises(jobs.ModelsNeeded) as caught:
        rig.runner.start(aid)
    offer = caught.value.offer
    assert [(m["name"], m["size_text"], m["estimated"]) for m in offer["models"]] == [
        (dl.TRAINING_ENVIRONMENT, "about 80 MB", True)]
    assert offer["text"] == ("Training needs a model that isn't downloaded yet: Training environment (Python packages and "
                             "the LTX-2 trainer) (about 80 MB). Download it now? Training starts when it's ready.")  # fmt: skip
    assert offer["licenses"] == [] and offer["enough_space"] is True


def test_no_builds_nothing_and_trains_nothing(make_rig) -> None:
    rig = make_rig()
    aid = _keep(rig)
    for _ in range(2):
        with pytest.raises(jobs.ModelsNeeded):
            rig.runner.start(aid)
    assert rig.spawned == [] and rig.children == [] and TrainingRows(rig.store).jobs() == []
    assert not Path(rig.settings.training_venv_dir).exists()


def test_yes_builds_the_environment_in_the_download_child_then_trains(make_rig) -> None:
    rig = make_rig()
    aid = _keep(rig)
    adopted: list[int] = []
    rig.host.adopt_director = lambda: adopted.append(1)  # the runtime starts a director downloaded with it first
    view = rig.runner.start(aid, download=True)
    assert view["download"]["models"][0]["name"] == dl.TRAINING_ENVIRONMENT
    job = rig.wait_job()
    assert job["state"] == "done" and _built(rig.settings) and adopted == [1]
    request = json.loads(rig.spawned[0].read_text(encoding="utf-8"))
    assert request["bundles"] == [] and request["urls"] == []
    assert [b["name"] for b in request["builds"]] == [dl.TRAINING_ENVIRONMENT]
    assert request["builds"][0]["training_venv_dir"] == str(rig.settings.training_venv_dir)
    events = [json.loads(x) for x in (Path(rig.settings.cache_dir) / "model-downloads" / "events.jsonl")
              .read_text(encoding="utf-8").splitlines()]  # fmt: skip
    kinds = [e["event"] for e in events]
    assert kinds[0] == "downloading" and "progress" in kinds and kinds[-2:] == ["verified", "done"]
    done = [e["done"] for e in events if e["event"] == "progress"]
    assert done == sorted(done) and 0 < done[-1] < 80_000_000  # each build step moves the bar


@pytest.mark.parametrize("build, words", [
    ("network", "the connection to PyPI or GitHub failed"),
    ("fail", "Building Training environment (Python packages and the LTX-2 trainer) failed"),
])  # fmt: skip
def test_a_failed_build_says_so_plainly_and_no_training_starts(make_rig, build, words) -> None:
    rig = make_rig(build)
    aid = _keep(rig)
    rig.runner.start(aid, download=True)
    view = rig.wait_download()
    assert view["state"] == "failed" and words in view["message"], view
    assert "no training started" in view["message"]
    assert TrainingRows(rig.store).jobs() == [] and not _built(rig.settings)
    assert view["offer"]["models"][0]["name"] == dl.TRAINING_ENVIRONMENT  # the same question again (Retry)


# --- nothing else builds it -------------------------------------------------------------------------------------------


def _settings(tmp_path: Path):  # noqa: ANN202
    from i_am_the_director_now.settings import Settings

    root = tmp_path / "clone"
    root.mkdir()
    (root / "components.lock.toml").write_text((Path(__file__).resolve().parents[2] / "components.lock.toml")
                                               .read_text(encoding="utf-8"), encoding="utf-8")  # fmt: skip
    return Settings(repo_root=root, port=8799, state_root=tmp_path / "state")


def test_the_training_job_never_builds_the_environment(tmp_path) -> None:
    settings = _settings(tmp_path)
    calls: list = []
    with pytest.raises(environment.BuildNeeded, match="Train asks to build it"):
        environment.ensure_environment(settings, run=lambda args, env: calls.append(args) or (0, ""))
    assert calls == [] and not Path(settings.training_venv_dir).exists()
    with pytest.raises(environment.BuildNeeded):
        jobs.default_environment(settings, lambda line: None)  # the job's own path
    assert environment.build_needed(settings) and not Path(settings.training_venv_dir).exists()


def test_only_the_apps_packages_changed_needs_no_build(tmp_path) -> None:
    settings = _settings(tmp_path)
    venv = Path(settings.training_venv_dir)
    environment.venv_python(venv).parent.mkdir(parents=True)
    environment.venv_python(venv).write_bytes(b"")
    key = environment.environment_key(settings)
    (venv / environment.STAMP).write_text(json.dumps({**key, environment.APP_PACKAGES_KEY: "0" * 64}), encoding="utf-8")
    assert not environment.build_needed(settings) and not environment.is_current(settings)  # the probe checks it
    (venv / environment.STAMP).write_text(json.dumps({**key, "trainer": "another"}), encoding="utf-8")
    assert environment.build_needed(settings)


def test_the_child_reports_each_build_step_over_the_estimate(tmp_path) -> None:
    seen: list[dict] = []

    def ensure(settings, log, *, build=False):  # noqa: ANN001, ANN202
        assert build and isinstance(settings.training_venv_dir, Path)
        for step in ("building x", "create the venv", "install the trainer's packages (hashed)"):
            log(f"training environment: {step}")

    item = {"name": "training-environment", "bytes": 100, **dl.environment_paths(_settings(tmp_path))}
    fetch_child.build_environment(item, lambda e: seen.append(dict(e)), lambda line: None, ensure=ensure)
    assert [(e["event"], e.get("done")) for e in seen] == [
        ("downloading", None), ("progress", 20), ("progress", 40), ("verifying", None), ("verified", None)]

    def broken(settings, log, *, build=False):  # noqa: ANN001, ANN202
        raise environment.TrainingEnvironmentError("could not install ltx-trainer (exit 1): error: Failed to fetch git")

    with pytest.raises(fetch_child.BuildFailed) as caught:
        fetch_child.build_environment(item, lambda e: None, lambda line: None, ensure=broken)
    assert caught.value.kind == "network"


# --- the stamp and line endings (W15's finding) ---------------------------------------------------------------------


def test_the_stamp_is_the_same_for_a_crlf_and_an_lf_checkout(tmp_path, monkeypatch) -> None:
    settings = _settings(tmp_path)
    text = environment.REQUIREMENTS.read_bytes().replace(b"\r\n", b"\n")
    lf, crlf = tmp_path / "lf.txt", tmp_path / "crlf.txt"
    lf.write_bytes(text)
    crlf.write_bytes(text.replace(b"\n", b"\r\n"))
    keys = {}
    for name, path in (("lf", lf), ("crlf", crlf)):
        monkeypatch.setattr(environment, "REQUIREMENTS", path)
        keys[name] = environment.environment_key(settings)
    assert keys["lf"] == keys["crlf"]
    assert environment.requirements_digests(crlf.read_bytes()) == environment.requirements_digests(lf.read_bytes())
    # An environment built from either checkout is current in the other (a stamp written before W17 hashed the bytes
    # as checked out: CRLF on a core.autocrlf=true clone).
    import hashlib

    venv = Path(settings.training_venv_dir)
    environment.venv_python(venv).parent.mkdir(parents=True)
    environment.venv_python(venv).write_bytes(b"")
    for stamped in (lf, crlf):
        old = {**keys["lf"], environment.REQUIREMENTS_KEY: hashlib.sha256(stamped.read_bytes()).hexdigest()}
        (venv / environment.STAMP).write_text(json.dumps(old), encoding="utf-8")
        for checkout in (lf, crlf):
            monkeypatch.setattr(environment, "REQUIREMENTS", checkout)
            assert environment.is_current(settings), (stamped.name, checkout.name)
            assert not environment.build_needed(settings)
    changed = tmp_path / "changed.txt"  # a real change of the requirements still rebuilds
    changed.write_bytes(text + b"extra==1.0\n")
    monkeypatch.setattr(environment, "REQUIREMENTS", changed)
    assert not environment.is_current(settings) and environment.build_needed(settings)
