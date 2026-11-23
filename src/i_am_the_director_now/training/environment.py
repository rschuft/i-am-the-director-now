"""The training environment (post-S13 L1b): a separate venv for Lightricks' ``ltx-trainer``, built on first use.

**Why separate.** ``ltx-trainer`` (Apache-2.0, ``packages/ltx-trainer`` of Lightricks/LTX-2 at the same commit as the
app's ``ltx-core`` / ``ltx-pipelines`` pin) declares 42 more packages than the app has, among them cloud SDKs (wandb,
openai, google-genai) and captioning/scene-detection extras the app never uses. Installing them into ``.venv`` would
change the app's lock for a feature that runs a few times per actor. Resolved against the app's pins, training needs
only seven packages beyond ``.venv`` (``training/requirements.txt``, exact and hashed): peft, optimum-quanto (+ ninja),
pandas (+ python-dateutil, tzdata) and pillow-heif. wandb is imported unconditionally by ``ltx_trainer.trainer`` but
never used here (``wandb.enabled: false``): the driver puts a stub module in its place (``training/driver.py``).

**Layout.** ``.local\\tools\\training-venv`` (:attr:`Settings.training_venv_dir`, app-owned tooling, never the user's
state): a stdlib venv created from the app's own interpreter, whose site-packages holds those seven packages and
``ltx-trainer`` (``--no-deps``, from the pinned commit), plus one ``.pth`` that appends the app's ``.venv``
site-packages (``site.addsitedir``), so torch, ltx-core, transformers, accelerate and this package are exactly the
app's, read-only. Nothing is written into ``.venv``.

**Build.** :func:`ensure_environment`, on the first training (or when the requirements, the trainer pin or the app's
site-packages changed: the stamp ``iatdn-training-env.json`` records them): the pinned ``uv`` (``.local\\tools\\uv``)
installs from PyPI with ``--require-hashes`` (wheels come from uv's cache ``.local\\cache\\uv`` when present) and the
trainer from the LTX-2 git commit; then a probe imports the trainer, peft and quanto in the new interpreter. A failure
removes the half-built venv and says what failed (typically: no network on the very first training).
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tomllib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REQUIREMENTS = Path(__file__).with_name("requirements.txt")
STAMP = "iatdn-training-env.json"
APP_SITE_PTH = "iatdn-app-site.pth"
TRAINER_SUBDIRECTORY = "packages/ltx-trainer"
STAMP_SCHEMA = "iatdn-training-env.v1"
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
PROBE_MARK = "IATDN-TRAINING-PROBE "  # training.driver.PROBE_MARK (that module runs in the training venv)


class TrainingEnvironmentError(RuntimeError):
    """The training environment cannot be built or used; the message is user-facing."""


@dataclass(frozen=True)
class TrainingEnvironment:
    venv: Path
    python: Path
    stamp: dict[str, Any]


def venv_python(venv: Path) -> Path:
    return Path(venv) / "Scripts" / "python.exe"


def site_packages(venv: Path) -> Path:
    return Path(venv) / "Lib" / "site-packages"


def trainer_requirement(settings: Any) -> str:
    """``ltx-trainer @ git+<LTX-2>@<commit>#subdirectory=packages/ltx-trainer`` at the app's LTX pin."""
    try:
        lock = tomllib.loads(settings.components_lock_file.read_text(encoding="utf-8"))
        repository, commit = lock["ltx"]["repository"], lock["ltx"]["commit"]
    except (OSError, KeyError, tomllib.TOMLDecodeError) as exc:
        raise TrainingEnvironmentError(f"cannot read the LTX pin from components.lock.toml: {exc}") from None
    return f"ltx-trainer @ git+{repository}@{commit}#subdirectory={TRAINER_SUBDIRECTORY}"


def environment_key(settings: Any) -> dict[str, Any]:
    """What the built environment must match (its stamp): requirements, trainer pin, the app's site-packages."""
    return {
        "schema": STAMP_SCHEMA,
        "requirements_sha256": hashlib.sha256(REQUIREMENTS.read_bytes()).hexdigest(),
        "trainer": trainer_requirement(settings),
        "app_site_packages": str(site_packages(settings.venv_dir)),
        "python": f"{sys.version_info.major}.{sys.version_info.minor}",
    }


def read_stamp(venv: Path) -> dict[str, Any] | None:
    try:
        data = json.loads((Path(venv) / STAMP).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def is_current(settings: Any) -> bool:
    """Whether the training environment exists and matches this clone (no build needed)."""
    venv = settings.training_venv_dir
    stamp = read_stamp(venv)
    if stamp is None or not venv_python(venv).is_file():
        return False
    key = environment_key(settings)
    return all(stamp.get(k) == v for k, v in key.items())


def uv_executable(settings: Any) -> Path:
    return Path(settings.tools_dir) / "uv" / "uv.exe"


def child_env(settings: Any) -> dict[str, str]:
    """The environment of the build's child processes: uv confined to the clone (as bootstrap does)."""
    env = {k: v for k, v in os.environ.items()
           if k not in ("VIRTUAL_ENV", "CONDA_PREFIX", "PYTHONHOME", "PYTHONPATH", "UV_PROJECT_ENVIRONMENT")}  # fmt: skip
    env["UV_CACHE_DIR"] = str(Path(settings.cache_dir) / "uv")
    env["UV_PYTHON_DOWNLOADS"] = "never"
    env["UV_NO_PROGRESS"] = "1"
    index = int(env.get("GIT_CONFIG_COUNT", "0") or 0)  # long paths for uv's git checkout (bootstrap does the same)
    env[f"GIT_CONFIG_KEY_{index}"], env[f"GIT_CONFIG_VALUE_{index}"] = "core.longpaths", "true"
    env["GIT_CONFIG_COUNT"] = str(index + 1)
    return env


Runner = Callable[[Sequence[str], dict[str, str]], tuple[int, str]]


def run_child(args: Sequence[str], env: dict[str, str]) -> tuple[int, str]:
    """Run one build step windowless; returns ``(exit code, combined output)``."""
    done = subprocess.run(list(args), env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          creationflags=_NO_WINDOW, check=False)  # fmt: skip
    return done.returncode, done.stdout.decode("utf-8", "replace")


def probe_args(python: Path) -> list[str]:
    return [str(python), "-I", "-m", "i_am_the_director_now.training.driver", "probe"]


def ensure_environment(settings: Any, log: Callable[[str], None] = lambda _l: None, *,
                       run: Runner = run_child) -> TrainingEnvironment:  # fmt: skip
    """The training environment, built when missing or stale (see the module). Raises
    :class:`TrainingEnvironmentError` with the failing step's message."""
    venv = Path(settings.training_venv_dir)
    python = venv_python(venv)
    key = environment_key(settings)
    if is_current(settings):
        return TrainingEnvironment(venv, python, read_stamp(venv) or key)
    app_python = venv_python(settings.venv_dir)
    uv = uv_executable(settings)
    for what, path in (("the app's Python", app_python), ("the pinned uv", uv)):
        if not path.is_file():
            raise TrainingEnvironmentError(f"{what} is missing ({path}); run scripts\\bootstrap.ps1 first")
    env = child_env(settings)
    log("training environment: building " + str(venv))
    if venv.exists():
        shutil.rmtree(venv)
    steps: list[tuple[str, list[str]]] = [
        ("create the venv", [str(app_python), "-I", "-m", "venv", "--without-pip", str(venv)]),
    ]
    try:
        _step(run, env, log, *steps[0])
        site = site_packages(venv)
        site.mkdir(parents=True, exist_ok=True)
        (site / APP_SITE_PTH).write_text(
            f"import site; site.addsitedir({str(site_packages(settings.venv_dir))!r})\n", encoding="utf-8")  # fmt: skip
        _step(run, env, log, "install the trainer's packages (hashed)",
              [str(uv), "pip", "install", "--python", str(python), "--no-deps", "--require-hashes", "--link-mode",
               "copy", "-r", str(REQUIREMENTS)])  # fmt: skip
        _step(run, env, log, "install ltx-trainer (pinned commit)",
              [str(uv), "pip", "install", "--python", str(python), "--no-deps", "--link-mode", "copy",
               key["trainer"]])  # fmt: skip
        code, output = run(probe_args(python), env)
        if code != 0:
            raise TrainingEnvironmentError("the training environment does not import the trainer: "
                                           + _tail(output))  # fmt: skip
        try:
            line = next(x for x in output.splitlines() if x.startswith(PROBE_MARK))
            probe = json.loads(line[len(PROBE_MARK):])
        except (ValueError, StopIteration):
            raise TrainingEnvironmentError("the training environment's probe printed no result: " + _tail(output)) from None
        stamp = {**key, "probe": probe}
        (venv / STAMP).write_text(json.dumps(stamp, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        log("training environment: ready (" + ", ".join(f"{k} {v}" for k, v in sorted(probe.items())) + ")")
        return TrainingEnvironment(venv, python, stamp)
    except BaseException:
        shutil.rmtree(venv, ignore_errors=True)
        raise


def _step(run: Runner, env: dict[str, str], log: Callable[[str], None], what: str, args: list[str]) -> None:
    log(f"training environment: {what}")
    code, output = run(args, env)
    if code != 0:
        raise TrainingEnvironmentError(f"could not {what} (exit {code}): {_tail(output)}")


def _tail(text: str, lines: int = 6) -> str:
    kept = [line for line in text.strip().splitlines() if line.strip()][-lines:]
    return " | ".join(kept)[:1200] or "no output"
