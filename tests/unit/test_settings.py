from pathlib import Path

import pytest

from i_am_the_director_now.settings import (
    DEFAULT_PORT,
    LOOPBACK_HOST,
    STATE_DIRS,
    STATE_ROOT_ENV,
    Settings,
    StateRootError,
    find_repo_root,
    load_settings,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_repo_root_is_the_clone() -> None:
    assert find_repo_root() == REPO_ROOT
    assert (REPO_ROOT / "pyproject.toml").is_file()


def test_managed_paths_resolve_under_clone(monkeypatch) -> None:
    monkeypatch.delenv("IATDN_STATE_ROOT", raising=False)  # the shell's scratch state root moves the state paths
    settings = load_settings()
    assert settings.repo_root == REPO_ROOT
    assert settings.venv_dir == REPO_ROOT / ".venv"
    assert settings.local_dir == REPO_ROOT / ".local"
    for name, path in settings.managed_paths().items():
        assert path.is_relative_to(REPO_ROOT), name
        if name not in ("venv", "local"):
            assert path.is_relative_to(settings.local_dir), name


def test_settings_from_other_root_stay_under_that_root(tmp_path: Path) -> None:
    settings = Settings(repo_root=tmp_path)
    for path in settings.managed_paths().values():
        assert path.is_relative_to(tmp_path.resolve())


def test_host_is_loopback_only() -> None:
    settings = load_settings(port=9999)
    assert settings.host == LOOPBACK_HOST == "127.0.0.1"
    assert settings.port == 9999
    assert load_settings().port == DEFAULT_PORT


def test_find_repo_root_fails_outside_a_clone(tmp_path: Path, monkeypatch) -> None:
    # Only tmp_path is real: whatever folder the run's basetemp sits in (often a checkout, whose pyproject.toml would be
    # found above tmp_path), the folders above it hold no file at all here.
    real_is_file = Path.is_file
    monkeypatch.setattr(Path, "is_file", lambda p, *a, **kw: p.is_relative_to(tmp_path) and real_is_file(p, *a, **kw))
    start = tmp_path / "not" / "a" / "clone"
    start.mkdir(parents=True)
    with pytest.raises(RuntimeError):
        find_repo_root(start)
    (tmp_path / "pyproject.toml").write_text("", encoding="utf-8")
    assert find_repo_root(start) == tmp_path


@pytest.mark.parametrize("port", [0, 65536])
def test_port_out_of_range_rejected(port: int) -> None:
    with pytest.raises(ValueError):
        Settings(repo_root=REPO_ROOT, port=port)


# --- IATDN_STATE_ROOT: the user's state on another root (test seam), fail-closed ------------------


def test_without_a_state_root_the_state_stays_under_local(tmp_path: Path) -> None:
    settings = load_settings(repo_root=tmp_path, environ={})
    local = tmp_path.resolve() / ".local"
    assert settings.state_root is None
    assert (settings.config_dir, settings.data_dir, settings.media_dir, settings.logs_dir, settings.cast_dir,
            settings.training_dir) == tuple(local / n for n in STATE_DIRS)
    # post-S13 L1b: training jobs are state; the training venv is tooling; post-S13 L7: the trained LoRAs live in the
    # video model they were trained on
    assert settings.trained_lora_dir == local / "models" / "overrides" / "video" / "ltx-2.5" / "trained"
    assert settings.training_jobs_dir == local / "training" / "jobs"
    assert settings.training_venv_dir == local / "tools" / "training-venv"
    assert settings.state_db_file == local / "data" / "state.sqlite3"
    assert settings.director_prompt_file == local / "config" / "director.system.md"
    assert settings.ffmpeg_config_file == local / "config" / "ffmpeg.json"


def test_a_state_root_moves_every_state_path_and_nothing_else(tmp_path: Path) -> None:
    clone, scratch = tmp_path / "clone", tmp_path / "scratch"
    settings = load_settings(port=9001, repo_root=clone, environ={STATE_ROOT_ENV: str(scratch)})
    plain = Settings(repo_root=clone)
    assert settings.state_root == scratch.resolve() and settings.port == 9001
    for name, path in settings.state_paths().items():
        assert path.is_relative_to(scratch.resolve()) and not path.is_relative_to(plain.local_dir), name
    assert settings.config_dir == scratch.resolve() / "config" and settings.logs_dir == scratch.resolve() / "logs"
    assert settings.cast_dir == scratch.resolve() / "cast"  # post-S13 L1a: the cast moves with the state
    # post-S13 L1b: so do the training jobs and (L7: under <state root>/models) the trained LoRAs (a test never adds a
    # LoRA to the Owner's models)
    assert settings.trained_lora_dir == scratch.resolve() / "models" / "overrides" / "video" / "ltx-2.5" / "trained"
    for unchanged in ("ffmpeg_config_file", "models_downloaded_dir", "models_overrides_dir", "bundle_manifest_file",
                      "cache_dir", "tools_dir", "upstream_dir", "local_dir", "default_director_prompt",
                      "face_detector_dir", "training_venv_dir", "training_models_dir"):
        assert getattr(settings, unchanged) == getattr(plain, unchanged), unchanged


def test_the_picture_loras_move_with_the_state_root_and_the_picture_trainers_base_stays(tmp_path: Path) -> None:
    """W87: the actors' picture LoRAs are kept like their video LoRAs; the trainer's base is a system download."""
    clone, scratch = tmp_path / "clone", tmp_path / "scratch"
    settings = load_settings(port=9001, repo_root=clone, environ={STATE_ROOT_ENV: str(scratch)})
    plain = Settings(repo_root=clone)
    image = Path("overrides", "image", "flux2-klein-4b", "trained")
    assert settings.trained_picture_lora_dir == scratch.resolve() / "models" / image
    assert plain.trained_picture_lora_dir == plain.local_dir / "models" / image
    assert settings.state_paths()["trained_picture_loras"] == settings.trained_picture_lora_dir
    training = plain.local_dir / "models" / "downloaded" / "image" / "flux2-klein-4b" / "training"
    assert settings.picture_training_models_dir == plain.picture_training_models_dir == training


@pytest.mark.parametrize("value", ["", "   ", "relative\roots", ".local"])
def test_an_empty_or_relative_state_root_is_refused(tmp_path: Path, value: str) -> None:
    with pytest.raises(StateRootError):
        load_settings(repo_root=tmp_path, environ={STATE_ROOT_ENV: value})


@pytest.mark.parametrize("rel", ["", ".local", ".local/data", ".local/media/x", ".local/logs", ".local/config",
                                 ".local/config/sub", ".local/cast", ".local/training", ".local/training/loras"])
def test_a_state_root_overlapping_the_clones_own_state_is_refused(tmp_path: Path, rel: str, monkeypatch) -> None:
    clone = tmp_path / "clone"
    resolved: list[Path] = []
    real_resolve = Path.resolve
    monkeypatch.setattr(Path, "resolve", lambda self, strict=False: resolved.append(self) or real_resolve(self, strict))
    with pytest.raises(StateRootError, match="overlaps"):
        load_settings(repo_root=clone, environ={STATE_ROOT_ENV: str(clone / rel)})
    # refused by name: the clone's own state folders are never resolved (resolving opens the folder)
    assert not [p for p in resolved for n in STATE_DIRS if p.is_relative_to(clone / ".local" / n)], resolved
    with pytest.raises(StateRootError, match="overlaps"):
        Settings(repo_root=clone, state_root=Path(clone.anchor))  # a drive root holds everything


def test_a_state_root_beside_the_state_folders_is_accepted(tmp_path: Path) -> None:
    clone = tmp_path / "clone"
    settings = load_settings(repo_root=clone, environ={STATE_ROOT_ENV: str(clone / ".local" / "cache" / "roots")})
    assert settings.state_db_file == (clone / ".local" / "cache" / "roots" / "data" / "state.sqlite3").resolve()


def test_a_subclass_moving_a_state_path_off_the_state_root_is_refused(tmp_path: Path) -> None:
    class Leaky(Settings):
        @property
        def logs_dir(self) -> Path:
            return self.local_dir / "logs"

    with pytest.raises(StateRootError, match="outside the state root"):
        Leaky(repo_root=tmp_path / "clone", state_root=tmp_path / "scratch")
