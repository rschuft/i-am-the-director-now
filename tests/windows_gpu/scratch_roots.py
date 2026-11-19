"""Scratch roots for the opt-in real smokes: the app's settings with every path it writes redirected.

The Owner's scene database, media, logs and prompt edits are never a test's input or output: a real smoke runs on
:class:`ScratchSettings` under its own temp directory (the models, the tools and the recorded FFmpeg stay the clone's
own, read-only). Run as a script, this file is the app's own entry point on such roots, for a smoke that needs the
app as a separate process::

    .venv\\Scripts\\python.exe -I tests\\windows_gpu\\scratch_roots.py <scratch dir> --port N
"""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

from i_am_the_director_now.settings import DEFAULT_PORT, Settings

REPO = Path(__file__).resolve().parents[2]


@dataclasses.dataclass(frozen=True)
class ScratchSettings(Settings):
    """The app's settings with its configuration, database, media and logs under ``scratch``."""

    scratch: Path = Path(".")

    @property
    def config_dir(self) -> Path:
        return self.scratch / "config"

    @property
    def ffmpeg_config_file(self) -> Path:
        return self.repo_root / ".local" / "config" / "ffmpeg.json"  # the tool paths bootstrap recorded

    @property
    def data_dir(self) -> Path:
        return self.scratch / "data"

    @property
    def media_dir(self) -> Path:
        return self.scratch / "media"

    @property
    def logs_dir(self) -> Path:
        return self.scratch / "logs"


def scratch_settings(scratch: Path, port: int = DEFAULT_PORT) -> ScratchSettings:
    """Settings rooted at ``scratch`` (created), refusing any written path that is not under it."""
    root = Path(scratch).resolve()
    settings = ScratchSettings(repo_root=REPO, port=port, scratch=root)
    for path in (settings.state_db_file, settings.media_dir, settings.gpu_worker_log, settings.director_log,
                 settings.director_prompt_file):  # fmt: skip
        assert Path(path).is_relative_to(root), path
    for directory in (settings.config_dir, settings.data_dir, settings.media_dir, settings.logs_dir):
        directory.mkdir(parents=True, exist_ok=True)
    return settings


def main(argv: list[str]) -> int:
    """``python -m i_am_the_director_now`` on scratch roots: the same ``main``, only its settings differ."""
    import i_am_the_director_now.__main__ as app

    scratch, *arguments = argv
    app.load_settings = lambda port=DEFAULT_PORT: scratch_settings(Path(scratch), port)
    return app.main(arguments)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
