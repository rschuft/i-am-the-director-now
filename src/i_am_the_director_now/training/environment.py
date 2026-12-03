"""The training environment: a separate venv for Lightricks' ``ltx-trainer``, built on first use.

**Why separate.** ``ltx-trainer`` (Apache-2.0, ``packages/ltx-trainer`` of Lightricks/LTX-2 at the same commit as the
app's ``ltx-core`` / ``ltx-pipelines`` pin) declares 42 more packages than the app has, among them cloud SDKs (wandb,
openai, google-genai) and captioning/scene-detection extras the app never uses. Installing them into ``.venv`` would
change the app's lock for a feature that runs a few times per actor. Resolved against the app's pins, training needs
only six packages beyond ``.venv`` (``training/requirements.txt``, exact and hashed): peft, optimum-quanto (+ ninja) and
pandas (+ python-dateutil, tzdata). wandb is imported unconditionally by ``ltx_trainer.trainer`` but never used here
(``wandb.enabled: false``), and pillow-heif (whose Windows wheel bundles LGPL and GPL libraries, W87) by its media module
though the training never opens a HEIF file: the driver puts a stub module in the place of each (``training/driver.py``).
The picture trainer (diffusers' DreamBooth LoRA script, ``training/picture_driver.py``) runs in the same environment
with the app's own diffusers and needs nothing more.

**Layout.** ``.local\\tools\\training-venv`` (:attr:`Settings.training_venv_dir`, app-owned tooling, never the user's
state): a stdlib venv created from the app's own interpreter, whose site-packages holds those six packages and
``ltx-trainer`` (``--no-deps``, from the pinned commit), plus one ``.pth`` that appends the app's ``.venv``
site-packages (``site.addsitedir``), so torch, ltx-core, transformers, accelerate and this package are exactly the
app's, read-only. Nothing is written into ``.venv``.

**Build.** :func:`ensure_environment` with ``build=True``, only after the training's question (W17: the environment
is one of the things a training asks to fetch, ``models/downloads.py``; the download's own process builds it), when it
is missing or the requirements, the trainer pin or the app's site-packages changed (the stamp
``iatdn-training-env.json`` records them; the requirements by their line-ending-independent digest): the pinned ``uv``
(``.local\\tools\\uv``)
installs from PyPI with ``--require-hashes`` (wheels come from uv's cache ``.local\\cache\\uv`` when present) and the
trainer from the LTX-2 git commit; then a probe imports the trainer, peft and quanto in the new interpreter. A failure
removes the half-built venv and says what failed (typically: no network on the very first training).

**Its processes** (:func:`run_child`) are windowless, each in its own kill-on-close job with bounded output
(``childproc.ManagedChild``), and a step's tree has gone when the next one starts. The steps that download and install
have no time limit of their own (a slow connection is fine). The probe has one (:data:`CHECK_TIMEOUT_S`): past it, its
tree is ended, its exit confirmed, and the failure says what to try (:class:`CheckStopped`). The stamp, which is what
makes an environment current, is written only after the probe passed.

**The app's packages.** The stamp also records a digest of the distributions installed in the app's
``.venv`` (``app_packages_sha256``: their ``.dist-info`` names). When only that changed (the app gained or updated a
package, as ``diffusers`` for the reference sheets did), nothing is rebuilt: the probe runs again in the existing
environment, and the stamp is updated when it passes; when it fails the training stops in *preparing* with the
import error, instead of minutes later while loading the model.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import tomllib
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from i_am_the_director_now.childproc import ManagedChild, end_confirmed
from i_am_the_director_now.domain.user_error import UserError

REQUIREMENTS = Path(__file__).with_name("requirements.txt")
STAMP = "iatdn-training-env.json"
APP_SITE_PTH = "iatdn-app-site.pth"
TRAINER_SUBDIRECTORY = "packages/ltx-trainer"
STAMP_SCHEMA = "iatdn-training-env.v1"
# The ceiling on the probe, never an estimate. It reads the trainer's packages once: torch, whose libraries alone are
# about 3.4 GB installed, and some ten thousand small files. At a slow hard disk's 50 MB/s and 10 ms per file that is
# about three minutes when nothing is cached (derived, not measured); this leaves room for a virus scanner that reads
# every file first.
CHECK_TIMEOUT_S = 600.0
POLL_S = 0.5  # how often a running step is asked whether it was cancelled or its time is up
_DRAIN_S = 5.0  # bound on reading an ended step's last output
_clock = time.monotonic
PROBE_MARK = "IATDN-TRAINING-PROBE "  # training.driver.PROBE_MARK (that module runs in the training venv)


# User-facing: the probe took too long, and it was ended or not (then nothing else starts beside it, ADR 0031).
CHECK_TOO_LONG = ("checking the training setup took longer than {minutes} minutes, so it was stopped. Close other "
                  "programs, then try again; if it happens again, restart the computer")  # fmt: skip
CHECK_STUCK = ("checking the training setup took longer than {minutes} minutes and could not be ended, so nothing else "
               "starts beside it; restart the app, then try again")  # fmt: skip
# User-facing: the folder cannot be removed for a new build.
IN_USE = ("files of the training setup are still in use, so it was not built again; restart the app, then try again")


class TrainingEnvironmentError(RuntimeError):
    """The training environment cannot be built or used; the message says which step failed and how (for the log)."""


class InUse(UserError, TrainingEnvironmentError):
    """The folder cannot be removed for a new build; the message is user-facing."""


class CheckStopped(UserError, TrainingEnvironmentError):
    """The probe took longer than :data:`CHECK_TIMEOUT_S`; ``gone``: its exit is confirmed. The message is
    user-facing."""

    def __init__(self, gone: bool) -> None:
        super().__init__((CHECK_TOO_LONG if gone else CHECK_STUCK).format(minutes=round(CHECK_TIMEOUT_S / 60)))
        self.gone = gone


class StepCancelled(Exception):
    """The caller does not want the running step any more (its tree was ended)."""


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


APP_PACKAGES_KEY = "app_packages_sha256"


def app_packages_digest(site: Path) -> str:
    """SHA-256 of the sorted ``.dist-info`` folder names in ``site`` (name and version of every installed package)."""
    try:
        names = sorted(p.name.lower() for p in Path(site).iterdir() if p.name.lower().endswith(".dist-info"))
    except OSError:
        names = []
    return hashlib.sha256("\n".join(names).encode("utf-8")).hexdigest()


REQUIREMENTS_KEY = "requirements_sha256"


def requirements_digests(data: bytes) -> tuple[str, str]:
    """The requirements' SHA-256 with LF line endings (the stamp's) and with CRLF ones (a stamp written before W17 by
    a checkout with ``core.autocrlf=true``): the same requirements in either checkout give the same environment."""
    lf = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(lf).hexdigest(), hashlib.sha256(lf.replace(b"\n", b"\r\n")).hexdigest()


def environment_key(settings: Any) -> dict[str, Any]:
    """What the built environment must match (its stamp): requirements, trainer pin, the app's site-packages and
    the packages installed there."""
    return {
        "schema": STAMP_SCHEMA,
        REQUIREMENTS_KEY: requirements_digests(REQUIREMENTS.read_bytes())[0],
        "trainer": trainer_requirement(settings),
        "app_site_packages": str(site_packages(settings.venv_dir)),
        "python": f"{sys.version_info.major}.{sys.version_info.minor}",
        APP_PACKAGES_KEY: app_packages_digest(site_packages(settings.venv_dir)),
    }


def read_stamp(venv: Path) -> dict[str, Any] | None:
    try:
        data = json.loads((Path(venv) / STAMP).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def matches(stamp: dict[str, Any], key: dict[str, Any], *, skip: tuple[str, ...] = ()) -> bool:
    """Whether ``stamp`` records ``key`` (but ``skip``); the requirements match in either line ending."""
    accepted = set(requirements_digests(REQUIREMENTS.read_bytes()))
    for k, v in key.items():
        if k in skip:
            continue
        if k == REQUIREMENTS_KEY and stamp.get(k) in accepted:
            continue
        if stamp.get(k) != v:
            return False
    return True


def is_current(settings: Any) -> bool:
    """Whether the training environment exists and matches this clone (no build needed)."""
    venv = settings.training_venv_dir
    stamp = read_stamp(venv)
    if stamp is None or not venv_python(venv).is_file():
        return False
    return matches(stamp, environment_key(settings))


def build_needed(settings: Any) -> bool:
    """Whether a training must first build the environment (missing, or its requirements, trainer pin, Python or the
    app's site-packages folder changed). Only the app's packages changed is no build: the probe checks them."""
    venv = settings.training_venv_dir
    stamp = read_stamp(venv)
    if stamp is None or not venv_python(venv).is_file():
        return True
    try:
        key = environment_key(settings)
    except TrainingEnvironmentError:
        return True
    return not matches(stamp, key, skip=(APP_PACKAGES_KEY,))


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


@contextmanager
def own_child(args: Sequence[str], **kwargs: Any) -> Iterator[ManagedChild]:
    """A step's process, its whole tree ended however the block ends."""
    child = ManagedChild(args, **kwargs)
    try:
        yield child
    finally:
        end_confirmed(child)


def run_child(args: Sequence[str], env: dict[str, str], *, timeout_s: float | None = None,
              child: Callable[..., AbstractContextManager[Any]] = own_child,
              cancelled: Callable[[], bool] = lambda: False) -> tuple[int, str]:  # fmt: skip
    """Run one step to its end; returns ``(exit code, the end of its combined output)``. ``child`` starts its process
    and ends its tree when the block ends (the app's own: in its stuck-process rule). Past ``timeout_s`` (None: no
    limit) raises :class:`CheckStopped`, once ``cancelled()`` :class:`StepCancelled`; the tree is ended first."""
    deadline = None if timeout_s is None else _clock() + timeout_s
    code: int | None = None
    late = False
    with child(list(args), env=env, cwd=Path.cwd()) as process:
        while code is None and not late:
            try:
                code = process.wait(POLL_S)
            except subprocess.TimeoutExpired:
                if cancelled():
                    raise StepCancelled() from None
                late = deadline is not None and _clock() >= deadline
        if code is not None:
            process.drain(_DRAIN_S)
    if code is None:
        raise CheckStopped(process.gone())
    return code, "\n".join(process.output.lines())


def run_check(args: Sequence[str], env: dict[str, str], **how: Any) -> tuple[int, str]:
    """:func:`run_child` with the probe's time limit."""
    return run_child(args, env, timeout_s=CHECK_TIMEOUT_S, **how)


def probe_args(python: Path) -> list[str]:
    return [str(python), "-I", "-m", "i_am_the_director_now.training.driver", "probe"]


class BuildNeeded(UserError, TrainingEnvironmentError):
    """The environment must be built first, and this caller may not build it (the training asks first, W17). The
    message is user-facing."""


def ensure_environment(settings: Any, log: Callable[[str], None] = lambda _l: None, *, run: Runner | None = None,
                       check: Runner | None = None, build: bool = False) -> TrainingEnvironment:  # fmt: skip
    """The training environment, built when missing or stale (see the module) when ``build``; without it a needed build
    raises :class:`BuildNeeded` (nothing is fetched: the training's question builds it). ``run`` runs a build's steps
    (:func:`run_child`), ``check`` the probe (``run`` when only that is given, else :func:`run_check`). Raises
    :class:`TrainingEnvironmentError` with the failing step's message."""
    check = check or run or run_check
    run = run or run_child
    venv = Path(settings.training_venv_dir)
    python = venv_python(venv)
    key = environment_key(settings)
    if is_current(settings):
        return TrainingEnvironment(venv, python, read_stamp(venv) or key)
    stamp = read_stamp(venv)
    if stamp is not None and python.is_file() and matches(stamp, key, skip=(APP_PACKAGES_KEY,)):
        # Only the app's packages changed: check the trainer still imports with them, rebuild nothing.
        log("training environment: the app's packages changed; checking that the trainer still imports")
        try:
            probe = _probe(check, python, child_env(settings))
        except CheckStopped:
            raise
        except TrainingEnvironmentError as exc:
            raise TrainingEnvironmentError(f"the training environment no longer works with the app's packages: {exc}"
                                           ) from None  # fmt: skip
        stamp = {**key, "probe": probe}
        (venv / STAMP).write_text(json.dumps(stamp, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        log("training environment: ready with the app's current packages")
        return TrainingEnvironment(venv, python, stamp)
    if not build:
        raise BuildNeeded("the training environment is not built yet: Train asks to build it first")
    app_python = venv_python(settings.venv_dir)
    uv = uv_executable(settings)
    for what, path in (("the app's Python", app_python), ("the pinned uv", uv)):
        if not path.is_file():
            raise TrainingEnvironmentError(f"{what} is missing ({path}); run scripts\\bootstrap.ps1 first")
    env = child_env(settings)
    log("training environment: building " + str(venv))
    if venv.exists():
        try:
            shutil.rmtree(venv)
        except OSError as exc:
            log(f"training environment: {venv} cannot be removed: {exc}")
            raise InUse(IN_USE) from None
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
        probe = _probe(check, python, env)
        stamp = {**key, "probe": probe}
        (venv / STAMP).write_text(json.dumps(stamp, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        log("training environment: ready (" + ", ".join(f"{k} {v}" for k, v in sorted(probe.items())) + ")")
        return TrainingEnvironment(venv, python, stamp)
    except BaseException:
        shutil.rmtree(venv, ignore_errors=True)
        raise


def _probe(check: Runner, python: Path, env: dict[str, str]) -> dict[str, Any]:
    """Run the driver's probe in the training interpreter; its versions, or :class:`TrainingEnvironmentError`."""
    code, output = check(probe_args(python), env)
    if code != 0:
        raise TrainingEnvironmentError("the training environment does not import the trainer: " + _error(output))
    try:
        line = next(x for x in output.splitlines() if x.startswith(PROBE_MARK))
        return json.loads(line[len(PROBE_MARK):])
    except (ValueError, StopIteration):
        raise TrainingEnvironmentError("the training environment's probe printed no result: " + _tail(output)) from None


PICTURE_PROBE_MARK = "IATDN-PICTURE-PROBE "  # training.picture_driver.PROBE_MARK (that module runs in the training venv)


def picture_probe_args(python: Path, script: Path) -> list[str]:
    return [str(python), "-I", "-m", "i_am_the_director_now.training.picture_driver", "probe", str(script)]


def picture_probe(settings: Any, script: Path, *, check: Runner | None = None, python: Path | None = None) -> dict[str, Any]:
    """W87: the picture trainer's imports, in the training environment (``python``: its interpreter, default the
    settings'), in a process of their own (the pinned script, its bytes checked, then the app's loaders;
    ``training/picture_driver.py``): its versions, or :class:`TrainingEnvironmentError` with the import error."""
    python = Path(python) if python is not None else venv_python(settings.training_venv_dir)
    code, output = (check or run_check)(picture_probe_args(python, script), child_env(settings))
    if code != 0:
        raise TrainingEnvironmentError("the training environment does not import the picture trainer: " + _error(output))
    try:
        line = next(x for x in output.splitlines() if x.startswith(PICTURE_PROBE_MARK))
        return json.loads(line[len(PICTURE_PROBE_MARK):])
    except (ValueError, StopIteration):
        raise TrainingEnvironmentError("the picture trainer's probe printed no result: " + _tail(output)) from None


def _error(output: str) -> str:
    """The exception line of a Python traceback in ``output`` (library noise printed after it is skipped), else the
    output's tail."""
    from i_am_the_director_now.training.jobs import exception_line

    return exception_line(output.splitlines()) or _tail(output)


def _step(run: Runner, env: dict[str, str], log: Callable[[str], None], what: str, args: list[str]) -> None:
    log(f"training environment: {what}")
    code, output = run(args, env)
    if code != 0:
        raise TrainingEnvironmentError(f"could not {what} (exit {code}): {_tail(output)}")


def _tail(text: str, lines: int = 6) -> str:
    kept = [line for line in text.strip().splitlines() if line.strip()][-lines:]
    return " | ".join(kept)[:1200] or "no output"
