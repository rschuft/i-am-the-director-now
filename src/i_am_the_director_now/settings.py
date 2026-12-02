"""Clone-relative application settings.

The clone is the installation root: every managed path resolves under it, and
runtime state lives under the ignored ``.local/`` directory. The web server
binds to the IPv4 loopback address only; the host is not configurable.

Test seam: ``IATDN_STATE_ROOT=<absolute dir>`` moves the user's state - the scene
database, the media tree, the run logs, the prompt edit files and the cast - to
``<dir>\\data``, ``\\media``, ``\\logs``, ``\\config``, ``\\cast`` and ``\\training`` (actor LoRA
training jobs and the trained LoRAs), for ``start.ps1``, the
doctor and the app alike (models, tools, the recorded FFmpeg and caches stay the
clone's). Unset, nothing changes. Set, it fails closed: a value that is empty,
relative, or overlaps the clone's own ``.local`` state folders stops the launch
(:class:`StateRootError`); there is no fallback to ``.local``.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

LOOPBACK_HOST = "127.0.0.1"
DEFAULT_PORT = 8765
STATE_ROOT_ENV = "IATDN_STATE_ROOT"
STATE_DIRS = ("config", "data", "media", "logs", "cast", "training")  # the user's state under .local (or a state root)

_PACKAGE_DIR = Path(__file__).resolve().parent


class StateRootError(ValueError):
    """``IATDN_STATE_ROOT`` is set but unusable: nothing may start on it (and nothing falls back to ``.local``)."""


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
    state_root: Path | None = None  # None: the state lives under .local (see IATDN_STATE_ROOT)

    def __post_init__(self) -> None:
        root = self.repo_root.resolve()
        object.__setattr__(self, "repo_root", root)
        if not 1 <= self.port <= 65535:
            raise ValueError(f"port out of range: {self.port}")
        if self.state_root is not None:
            object.__setattr__(self, "state_root", _checked_state_root(root, Path(self.state_root)))
            outside = {name: path for name, path in self.state_paths().items()
                       if not path.is_relative_to(self.state_root)}  # fmt: skip
            if outside:
                raise StateRootError(f"state paths outside the state root {self.state_root}: {outside}")

    def _state_dir(self, name: str) -> Path:
        return (self.state_root if self.state_root is not None else self.local_dir) / name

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
        """The user's prompt edit files (``ffmpeg.json`` stays under the clone's ``.local\\config``)."""
        return self._state_dir("config")

    @property
    def data_dir(self) -> Path:
        return self._state_dir("data")

    @property
    def state_db_file(self) -> Path:
        """SQLite scene memory: sessions, records, context, preferences (S10). Metadata only."""
        return self.data_dir / "state.sqlite3"

    @property
    def media_dir(self) -> Path:
        return self._state_dir("media")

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
    def cast_dir(self) -> Path:
        """The Cast: one folder per actor with its photos and crops; outside the media tree and its GC."""
        return self._state_dir("cast")

    @property
    def training_dir(self) -> Path:
        """Actor LoRA training: ``jobs\\<job id>`` work folders and the trained LoRAs (``loras``)."""
        return self._state_dir("training")

    @property
    def training_jobs_dir(self) -> Path:
        return self.training_dir / "jobs"

    @property
    def trained_lora_dir(self) -> Path:
        """The actors' trained LoRAs (the Owner's decision of 2026-11-25: in the video model
        they were trained on, ``models\\overrides\\video\\ltx-2.5\\trained\\``, one ``<actor id>-<n>\\`` folder each;
        ``models.layout.trained_dir`` under :attr:`trained_models_root`)."""
        return self.trained_models_root / "overrides" / "video" / "ltx-2.5" / "trained"

    @property
    def trained_picture_lora_dir(self) -> Path:
        """The actors' trained picture LoRAs (W87): in the image model they were trained for,
        ``models\\overrides\\image\\flux2-klein-4b\\trained\\`` (``models.layout.image_trained_dir`` under
        :attr:`trained_models_root`, so a state root moves it with the video ones)."""
        from i_am_the_director_now.models import layout

        return layout.image_trained_dir(self.trained_models_root)

    @property
    def trained_models_root(self) -> Path:
        """The models root the trained LoRAs are written to and read from: ``.local\\models``, or with
        ``IATDN_STATE_ROOT`` (the test seam) ``<state root>\\models``, so a test run never adds a LoRA to the user's
        models (and never reads their trained LoRAs)."""
        return self.state_root / "models" if self.state_root is not None else self.models_overrides_dir.parent

    @property
    def training_venv_dir(self) -> Path:
        """The separate training environment, built on first use; the app's ``.venv`` is unchanged."""
        return self.tools_dir / "training-venv"

    @property
    def training_models_dir(self) -> Path:
        """Training-only model assets: the LTX-2.5 dev transformer the trainer starts from
        (the Owner's decision of 2026-11-25): contained in the system video model it trains for,
        ``.local\\models\\downloaded\\video\\ltx-2.5\\training\\`` (``models.layout.training_dir``)."""
        from i_am_the_director_now.models import layout

        return layout.training_dir(self.models_downloaded_dir.parent)

    @property
    def picture_training_models_dir(self) -> Path:
        """The picture trainer's base transformer (W87): contained in the system image model it trains for,
        ``.local\\models\\downloaded\\image\\flux2-klein-4b\\training\\`` (``models.layout.image_training_dir``)."""
        from i_am_the_director_now.models import layout

        return layout.image_training_dir(self.models_downloaded_dir.parent)

    @property
    def face_detector_dir(self) -> Path:
        """The app-owned face-detector model: ``.local\\models\\downloaded\\face-detector``."""
        return self.models_downloaded_dir / "face-detector"

    @property
    def ffmpeg_config_file(self) -> Path:
        """FFmpeg/ffprobe resolution recorded by bootstrap; never a hardcoded tool path."""
        return self.local_dir / "config" / "ffmpeg.json"

    @property
    def logs_dir(self) -> Path:
        return self._state_dir("logs")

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
    def default_split_prompt(self) -> Path:
        """The direction split request (``steering/split.py``; shipped default, not edited under .local)."""
        return self.repo_root / "config" / "director.split.default.md"

    @property
    def default_movement_prompt(self) -> Path:
        """W42: the storyboard's movement suggestion request (``steering/movement.py``; shipped default)."""
        return self.repo_root / "config" / "director.movement.default.md"

    @property
    def default_endframe_prompt(self) -> Path:
        """W44: the storyboard's end-frame request (``steering/endframe.py``; shipped default)."""
        return self.repo_root / "config" / "director.endframe.default.md"

    @property
    def default_guidance_dir(self) -> Path:
        """The shipped director guidance by task and by model (``steering/guidance.py``)."""
        return self.repo_root / "config" / "guidance"

    @property
    def guidance_override_dir(self) -> Path:
        """The user's guide overrides (same relative paths as the shipped guides; read only by the app)."""
        return self.config_dir / "guidance"

    @property
    def director_prompt_file(self) -> Path:
        """Active, user-editable director system prompt (ignored; created from the default)."""
        return self.config_dir / "director.system.md"

    @property
    def components_lock_file(self) -> Path:
        """Tracked pins for non-Python components (llama.cpp, FFmpeg, uv, LTX source)."""
        return self.repo_root / "components.lock.toml"

    def state_paths(self) -> dict[str, Path]:
        """Every path of the user's state: what ``IATDN_STATE_ROOT`` moves (prompt edits are files in ``config``)."""
        return {
            "config": self.config_dir,
            "director_prompt": self.director_prompt_file,
            "data": self.data_dir,
            "state_db": self.state_db_file,
            "media": self.media_dir,
            "media_staging": self.media_staging_dir,
            "media_published": self.media_published_dir,
            "media_uploads": self.media_uploads_dir,
            "logs": self.logs_dir,
            "gpu_worker_log": self.gpu_worker_log,
            "director_log": self.director_log,
            "cast": self.cast_dir,
            "training": self.training_dir,
            "training_jobs": self.training_jobs_dir,
            "trained_loras": self.trained_lora_dir,  # only under a state root (see trained_models_root)
            "trained_picture_loras": self.trained_picture_lora_dir,  # likewise
        }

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
            "cast": self.cast_dir,
            "training": self.training_dir,
            "training_venv": self.training_venv_dir,
        }


def _checked_state_root(repo_root: Path, given: Path) -> Path:
    """The resolved state root, refusing one that is relative or overlaps the clone's own state folders.

    The clone's ``.local`` state folders are compared by name only (never opened or resolved), and the
    given path is checked by name before it is resolved, so a value naming one of them is refused
    without touching it; the resolved path (junctions followed) is checked again.
    """
    if not given.is_absolute():
        raise StateRootError(f"{STATE_ROOT_ENV} must be an absolute path, not {str(given)!r}")
    named = _refuse_overlap(repo_root, Path(os.path.normpath(given)))  # by name first: never resolve .local\data
    return _refuse_overlap(repo_root, named.resolve())


def _refuse_overlap(repo_root: Path, root: Path) -> Path:
    for name in STATE_DIRS:
        own = repo_root / ".local" / name
        if root.is_relative_to(own) or own.is_relative_to(root):
            raise StateRootError(f"{STATE_ROOT_ENV}={root} overlaps the clone's own state folder {own}; "
                                 "use a separate folder")  # fmt: skip
    return root


def state_root_from(environ: Mapping[str, str]) -> Path | None:
    """``IATDN_STATE_ROOT`` from ``environ``: None when unset; set but empty is an error, never "unset"."""
    if STATE_ROOT_ENV not in environ:
        return None
    value = environ[STATE_ROOT_ENV]
    if not value.strip():
        raise StateRootError(f"{STATE_ROOT_ENV} is set but empty")
    return Path(value)


def load_settings(
    port: int = DEFAULT_PORT, *, repo_root: Path | None = None, environ: Mapping[str, str] | None = None
) -> Settings:
    """The settings every entry point uses (the app, the doctor, the GPU worker); honours ``IATDN_STATE_ROOT``.

    Raises :class:`StateRootError` when that variable is set but unusable.
    """
    root = find_repo_root() if repo_root is None else repo_root
    state_root = state_root_from(os.environ if environ is None else environ)
    return Settings(repo_root=root, port=port, state_root=state_root)
