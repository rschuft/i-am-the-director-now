"""Scratch roots for the opt-in real smokes: the app's settings with every path it writes redirected.

The Owner's scene database, media, logs and prompt edits are never a test's input or output: a real smoke runs on
:class:`ScratchSettings` under its own temp directory (the models, the tools and the recorded FFmpeg stay the clone's
own, read-only). This is the app's own state-root redirect (``Settings.state_root``, the ``IATDN_STATE_ROOT`` seam that
``start.ps1``, the doctor and the app honour), so it fails closed the same way. Run as a script, this file is the app's
own entry point on such roots, for a smoke that needs the app as a separate process::

    .venv\\Scripts\\python.exe -I tests\\windows_gpu\\scratch_roots.py <scratch dir> --port N
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from i_am_the_director_now.settings import DEFAULT_PORT, STATE_ROOT_ENV, Settings

REPO = Path(__file__).resolve().parents[2]
OWN_STATE = tuple(REPO / ".local" / name for name in ("config", "data", "media", "logs", "cast", "training"))  # by name


class ScratchSettings(Settings):
    """The app's settings with its configuration, database, media and logs under ``scratch``."""

    @property
    def scratch(self) -> Path:
        assert self.state_root is not None
        return self.state_root


def assert_scratch_only(settings: Settings, scratch: Path) -> None:
    """Every state path (database, media, logs, prompt edits) is under ``scratch`` and none is the clone's own."""
    from i_am_the_director_now.steering.prompts import SPECS

    root = Path(scratch).resolve()
    assert settings.state_root == root, (settings.state_root, root)
    paths = {**settings.state_paths(), **{s.file_name: settings.config_dir / s.file_name for s in SPECS},
             "idle.prompt.md": settings.config_dir / "idle.prompt.md"}  # fmt: skip
    for name, path in paths.items():
        assert path.is_relative_to(root), (name, path)
        assert not any(path.is_relative_to(own) for own in OWN_STATE), (name, path)


def scratch_settings(scratch: Path, port: int = DEFAULT_PORT) -> ScratchSettings:
    """Settings rooted at ``scratch`` (created), refusing any written path that is not under it."""
    root = Path(scratch).resolve()
    settings = ScratchSettings(repo_root=REPO, port=port, state_root=root)
    assert_scratch_only(settings, root)
    for directory in (settings.config_dir, settings.data_dir, settings.media_dir, settings.logs_dir):
        directory.mkdir(parents=True, exist_ok=True)
    return settings


def scratch_environment(scratch: Path, base: dict[str, str] | None = None) -> dict[str, str]:
    """An environment for ``start.ps1`` / the doctor / the app on ``scratch`` (the ``IATDN_STATE_ROOT`` seam)."""
    env = dict(os.environ if base is None else base)
    env[STATE_ROOT_ENV] = str(Path(scratch).resolve())
    return env


def main(argv: list[str]) -> int:
    """``python -m i_am_the_director_now`` on scratch roots: the same ``main``, only its settings differ."""
    import i_am_the_director_now.__main__ as app

    scratch, *arguments = argv
    app.load_settings = lambda port=DEFAULT_PORT: scratch_settings(Path(scratch), port)
    return app.main(arguments)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
