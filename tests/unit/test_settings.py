from pathlib import Path

import pytest

from i_am_the_director_now.settings import (
    DEFAULT_PORT,
    LOOPBACK_HOST,
    Settings,
    find_repo_root,
    load_settings,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_repo_root_is_the_clone() -> None:
    assert find_repo_root() == REPO_ROOT
    assert (REPO_ROOT / "pyproject.toml").is_file()


def test_managed_paths_resolve_under_clone() -> None:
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


def test_find_repo_root_fails_outside_a_clone(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError):
        find_repo_root(tmp_path)


@pytest.mark.parametrize("port", [0, 65536])
def test_port_out_of_range_rejected(port: int) -> None:
    with pytest.raises(ValueError):
        Settings(repo_root=REPO_ROOT, port=port)
