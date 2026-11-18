"""Clone-relative application settings.

The clone is the installation root: every managed path resolves under it, and
runtime state lives under the ignored ``.local/`` directory. The web server
binds to the IPv4 loopback address only; the host is not configurable.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

LOOPBACK_HOST = "127.0.0.1"
DEFAULT_PORT = 8765

_PACKAGE_DIR = Path(__file__).resolve().parent


def find_repo_root(start: Path = _PACKAGE_DIR) -> Path:
    """Return the clone root: the nearest ancestor holding ``pyproject.toml``."""
    for candidate in (start, *start.parents):
        if (candidate / "pyproject.toml").is_file():
            return candidate
    raise RuntimeError(f"Cannot locate the clone root (pyproject.toml) above {start}")


@dataclass(frozen=True)
class Settings:
    repo_root: Path
    port: int = DEFAULT_PORT

    def __post_init__(self) -> None:
        root = self.repo_root.resolve()
        object.__setattr__(self, "repo_root", root)
        if not 1 <= self.port <= 65535:
            raise ValueError(f"port out of range: {self.port}")

    @property
    def host(self) -> str:
        return LOOPBACK_HOST

    @property
    def venv_dir(self) -> Path:
        return self.repo_root / ".venv"

    @property
    def local_dir(self) -> Path:
        return self.repo_root / ".local"

    @property
    def tools_dir(self) -> Path:
        return self.local_dir / "tools"

    @property
    def upstream_dir(self) -> Path:
        return self.local_dir / "upstream"

    @property
    def models_downloaded_dir(self) -> Path:
        return self.local_dir / "models" / "downloaded"

    @property
    def models_overrides_dir(self) -> Path:
        return self.local_dir / "models" / "overrides"

    @property
    def models_lock_file(self) -> Path:
        """Tracked Hub revisions, file sizes and SHA-256 for every model bundle."""
        return self.repo_root / "models.lock.json"

    @property
    def bundle_manifest_file(self) -> Path:
        """Read-only manifest of the bundles verified on this machine."""
        return self.local_dir / "models" / "bundles.json"

    @property
    def cache_dir(self) -> Path:
        return self.local_dir / "cache"

    @property
    def config_dir(self) -> Path:
        return self.local_dir / "config"

    @property
    def data_dir(self) -> Path:
        return self.local_dir / "data"

    @property
    def state_db_file(self) -> Path:
        """SQLite scene memory: sessions, records, context, preferences (S10). Metadata only."""
        return self.data_dir / "state.sqlite3"

    @property
    def media_dir(self) -> Path:
        return self.local_dir / "media"

    @property
    def media_staging_dir(self) -> Path:
        """Same-volume staging: one directory per job; never served (S04)."""
        return self.media_dir / "staging"

    @property
    def media_published_dir(self) -> Path:
        """Published, immutable media bundles: one directory per bundle (S04/S06)."""
        return self.media_dir / "published"

    @property
    def media_uploads_dir(self) -> Path:
        return self.media_dir / "uploads"

    @property
    def ffmpeg_config_file(self) -> Path:
        """FFmpeg/ffprobe resolution recorded by bootstrap; never a hardcoded tool path."""
        return self.config_dir / "ffmpeg.json"

    @property
    def logs_dir(self) -> Path:
        return self.local_dir / "logs"

    @property
    def gpu_worker_log(self) -> Path:
        """The GPU worker's stderr (every generation of one app run; earlier runs in ``.1`` ...)."""
        return self.logs_dir / "gpu-worker.log"

    @property
    def director_log(self) -> Path:
        """The CPU director's llama-server output (rotated per app run like the worker log)."""
        return self.logs_dir / "director-llama-server.log"

    def run_logs(self) -> tuple[Path, ...]:
        """The child-process logs that start fresh at each app start (the previous runs are kept)."""
        return (self.gpu_worker_log, self.director_log)

    @property
    def default_director_prompt(self) -> Path:
        return self.repo_root / "config" / "director.system.default.md"

    @property
    def director_prompt_file(self) -> Path:
        """Active, user-editable director system prompt (ignored; created from the default)."""
        return self.config_dir / "director.system.md"

    @property
    def components_lock_file(self) -> Path:
        """Tracked pins for non-Python components (llama.cpp, FFmpeg, uv, LTX source)."""
        return self.repo_root / "components.lock.toml"

    def managed_paths(self) -> dict[str, Path]:
        return {
            "venv": self.venv_dir,
            "local": self.local_dir,
            "tools": self.tools_dir,
            "upstream": self.upstream_dir,
            "models_downloaded": self.models_downloaded_dir,
            "models_overrides": self.models_overrides_dir,
            "cache": self.cache_dir,
            "config": self.config_dir,
            "data": self.data_dir,
            "media": self.media_dir,
            "media_staging": self.media_staging_dir,
            "media_published": self.media_published_dir,
            "media_uploads": self.media_uploads_dir,
            "logs": self.logs_dir,
        }


def load_settings(port: int = DEFAULT_PORT) -> Settings:
    return Settings(repo_root=find_repo_root(), port=port)
