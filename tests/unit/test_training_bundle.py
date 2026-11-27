"""The dev transformer as a system download (W10): pinned to the training asset, fetched only when named, into the
folder the trainer reads; the doctor keeps reporting it once (``models.training``) and names the fetch."""

from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from i_am_the_director_now import doctor
from i_am_the_director_now.models import __main__ as models_cli
from i_am_the_director_now.models import downloader as dl
from i_am_the_director_now.models import training_assets as assets
from i_am_the_director_now.models.manifest import (
    BUNDLE_SPECS,
    LTX,
    LTX_DEV_TRANSFORMER,
    TRAINING_SPECS,
    VERIFIED,
    ModelLock,
)
from i_am_the_director_now.settings import Settings

REPO = Path(__file__).resolve().parents[2]


def test_the_bundle_is_the_training_pin_gated_optional_and_fetched_only_on_request() -> None:
    spec = BUNDLE_SPECS["ltx-dev-transformer"]
    assert spec is LTX_DEV_TRANSFORMER and spec in TRAINING_SPECS
    assert spec.on_request and spec.optional and spec.gated
    assert (spec.repo_id, spec.revision, spec.files) == (assets.REPOSITORY, assets.DEV_TRANSFORMER.revision,
                                                         (assets.DEV_TRANSFORMER.path,))  # fmt: skip
    locked = ModelLock.load(REPO / "models.lock.json")
    assert locked.bundles["ltx-dev-transformer"].revision == locked.bundles["ltx"].revision == spec.revision
    (f,) = locked.bundles["ltx-dev-transformer"].files
    assert (f.path, f.bytes, f.sha256, f.verification) == (assets.DEV_TRANSFORMER.path, assets.DEV_TRANSFORMER.size,
                                                           assets.DEV_TRANSFORMER.sha256, VERIFIED)  # fmt: skip
    assert (f.bytes, f.sha256) == (42018190584, "792a2bad501ca03262c0bc2ce7a2949e85b142ce18e30894aad5bc849c8e7584")
    assert LTX.files[0] != f.path  # never a render part


def test_a_fetch_puts_it_where_the_trainer_reads_it(tmp_path) -> None:
    settings = Settings(repo_root=tmp_path / "clone")
    data = b"dev-transformer-bytes"
    small = replace(LTX_DEV_TRANSFORMER, revision="c" * 40)

    class Hub:
        def resolve(self, spec, revision):
            return dl.RemoteBundle(revision, {spec.files[0]: dl.RemoteFile(len(data), hashlib.sha256(data).hexdigest())})

        def check_access(self, spec):
            pass

        def download(self, spec, revision, path, local_dir):
            target = local_dir.joinpath(*path.split("/"))
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)

    code = dl.run_fetch([small], lock_path=tmp_path / "models.lock.json", downloaded_root=settings.models_downloaded_dir,
                        manifest_path=settings.bundle_manifest_file, hub=Hub(), log=lambda _l: None,
                        error=lambda _l: None, disk_free=lambda _p: 10**15)  # fmt: skip
    assert code == dl.EXIT_OK
    assert assets.asset_path(settings).read_bytes() == data
    asset = assets.TrainingAsset("t", assets.DEV_TRANSFORMER.path, small.revision, len(data),
                                 hashlib.sha256(data).hexdigest(), "test")  # fmt: skip
    assert assets.verified_transformer(settings, asset) == assets.asset_path(settings)


def _fetched(monkeypatch, tmp_path, argv: list[str]) -> list[str]:
    names: list[str] = []
    monkeypatch.setattr(models_cli, "load_settings", lambda: Settings(repo_root=tmp_path / "clone"))
    monkeypatch.setattr(models_cli, "fetch_face_detector", lambda *a: 0)
    monkeypatch.setattr(dl, "configure_hub_environment", lambda *a: None)
    monkeypatch.setattr(dl, "HfHubClient", lambda *a: None)
    monkeypatch.setattr(dl, "run_fetch", lambda specs, **kw: names.extend(s.name for s in specs) or 0)
    assert models_cli.main(argv) == 0
    return names


def test_a_plain_fetch_never_downloads_it_and_naming_it_does(monkeypatch, tmp_path) -> None:
    plain = _fetched(monkeypatch, tmp_path, ["fetch"])
    assert "ltx" in plain and "ltx-dev-transformer" not in plain
    assert _fetched(monkeypatch, tmp_path, ["fetch", "--bundle", "ltx-dev-transformer"]) == ["ltx-dev-transformer"]


def test_the_doctor_reports_it_once_and_names_the_fetch(tmp_path) -> None:
    settings = Settings(repo_root=tmp_path / "clone")
    ctx = SimpleNamespace(settings=settings)
    state = doctor.BundleState("ltx-dev-transformer", False, "not installed (fetched only on request)", 0)
    assert doctor.check_models(ctx, [state]) == []  # models.training reports it
    check = doctor.check_training(ctx)
    assert check.status == "WARN" and "--bundle ltx-dev-transformer" in check.fix and "gated" in check.fix
