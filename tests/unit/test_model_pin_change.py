"""An update that pins a new version of the video model or the director: the app asks for it as for a missing model.

An update is ``git pull`` and a start, and the setup that start runs fetches no models, so the app itself handles a
verified copy (``bundles.json``) that is another version than ``models.lock.json`` pins (ADR 0017): the launch starts
without that model, the operation that needs it asks for the new version in plain words, and neither the doctor nor
``start.ps1``'s preflight stops the start over it.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from i_am_the_director_now import doctor
from i_am_the_director_now.doctor import FAIL, WARN
from i_am_the_director_now.models import downloads as dl
from i_am_the_director_now.models import resolver
from i_am_the_director_now.models.manifest import BUNDLE_SPECS, VERIFIED, LockedBundle, LockedFile, ModelLock
from i_am_the_director_now.settings import Settings

from .test_doctor import CommandResult, Runner, _clone, _ctx, _free_port, _install_models

NEW_REVISION = "f" * 40


def _pin_a_new_version(root: Path, name: str, *, same_size: bool = False) -> None:
    """What an update does to ``models.lock.json``: a new revision whose first file has new bytes (or, ``same_size``,
    new bytes of the same size). The verified copy on disk and in ``bundles.json`` stays the old one."""
    lock = ModelLock.load(root / "models.lock.json")
    old = lock.bundles[name]
    first = old.files[0]
    size = first.bytes if same_size else first.bytes + 7
    files = (LockedFile(first.path, size, hashlib.sha256(b"new %d" % size).hexdigest(), VERIFIED), *old.files[1:])
    lock.bundles[name] = LockedBundle(old.label, old.repository, NEW_REVISION, old.gated, files)
    lock.save(root / "models.lock.json")


def _installed_then_updated(tmp_path: Path, *, same_size: bool = False) -> Path:
    root = _clone(tmp_path)
    _install_models(root)
    for name in ("ltx", "director"):
        _pin_a_new_version(root, name, same_size=same_size)
    return root


def test_the_doctor_and_the_start_preflight_leave_a_changed_pin_to_the_app(tmp_path) -> None:
    root = _installed_then_updated(tmp_path)
    ctx = _ctx(root, Runner({"hf.exe": CommandResult(0, "")}), port=_free_port())
    checks = {c.name: c for c in doctor.check_models(ctx)}
    for name in ("models.ltx", "models.director"):
        assert checks[name].status == WARN, checks[name].line()
        assert "is not the pinned" in checks[name].detail and "pins a new version" in checks[name].detail
        assert "the app asks to download it" in checks[name].detail and "-Models" in checks[name].fix
    printed: list[str] = []
    preflight = doctor.run_preflight(ctx, lambda c: printed.append(c.line()))
    assert printed == [] and not any(c.status == FAIL for c in preflight)  # start.ps1 starts the app


def test_the_launch_starts_without_a_video_model_whose_pin_changed(tmp_path, monkeypatch) -> None:
    from i_am_the_director_now.application.runtime_startup import launch_director_missing, launch_video_selection

    root = _installed_then_updated(tmp_path, same_size=True)  # even when every file keeps its size
    settings = Settings(root)
    selected = []
    monkeypatch.setattr(resolver, "select_bundle", lambda *a, **k: selected.append(a) or "the old bundle")
    assert launch_video_selection(settings, frozenset(), {}) is None and selected == []  # asked at the first scene
    assert launch_director_missing(settings)  # asked when something first needs the director


def test_a_scene_asks_for_the_new_version_in_plain_words(tmp_path) -> None:
    root = _installed_then_updated(tmp_path)
    downloads = dl.ModelDownloads(Settings(root), disk_free=lambda path: 10**13)
    offer = downloads.offer(dl.VIDEO)
    assert offer is not None and [m["name"] for m in offer["models"]] == ["ltx"]
    assert offer["text"].startswith("A scene needs a new version of a model (this version of the app pins it): "
                                    "LTX-2.5 video model ("), offer["text"]  # fmt: skip
    director = downloads.offer(dl.DIRECTOR)
    assert director is not None and "a new version of a model" in director["text"]
    # Not the case for a model that is simply not downloaded: the words stay as they were.
    fresh = _clone(tmp_path / "fresh")
    _install_models(fresh, installed=("director",))
    plain = dl.ModelDownloads(Settings(fresh), disk_free=lambda path: 10**13).offer(dl.VIDEO)
    assert plain is not None and plain["text"].startswith("A scene needs a model that isn't downloaded yet: ")


def test_the_pinned_copy_is_neither_changed_nor_asked_for(tmp_path, monkeypatch) -> None:
    from i_am_the_director_now.application.runtime_startup import launch_director_missing, launch_video_selection

    root = _clone(tmp_path)
    _install_models(root)
    settings = Settings(root)
    assert dl.ModelDownloads(settings, disk_free=lambda path: 10**13).offer(dl.VIDEO) is None
    monkeypatch.setattr(resolver, "select_bundle", lambda *a, **k: "the pinned bundle")
    assert launch_video_selection(settings, frozenset(), {}) == "the pinned bundle"
    assert not launch_director_missing(settings)
    assert all(not dl.bundle_changed(settings, BUNDLE_SPECS[name]) for name in ("ltx", "director"))


def test_a_training_asks_for_the_new_video_model_and_never_reads_the_old_copy(tmp_path) -> None:
    """A training reads the video model's text encoder and VAE: after an update that pins a new version, Train asks for
    the new files with the training's download question (as a scene does), and the old copy is never read."""
    import pytest

    from i_am_the_director_now.training import backgrounds, jobs

    root = _installed_then_updated(tmp_path, same_size=True)
    settings = Settings(root)
    offer = dl.ModelDownloads(settings, disk_free=lambda path: 10**13).offer(dl.TRAINING, mode=backgrounds.KEEP)
    assert offer is not None
    ltx = [m for m in offer["models"] if m["name"] == "ltx"]
    assert len(ltx) == 1 and ltx[0]["changed"] is True and "LTX-2.5 video model" in offer["text"]
    with pytest.raises(jobs.TrainingRejected, match="earlier version"):
        jobs.default_base_files(settings)
    # The pinned copy: not asked for, and read.
    pinned = _clone(tmp_path / "pinned")
    _install_models(pinned)
    kept = Settings(pinned)
    again = dl.ModelDownloads(kept, disk_free=lambda path: 10**13).offer(dl.TRAINING, mode=backgrounds.KEEP)
    assert again is None or "ltx" not in [m["name"] for m in again["models"]]
    encoder, vae = jobs.default_base_files(kept)
    assert encoder.is_file() and vae.is_file()
