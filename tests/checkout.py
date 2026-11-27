"""What a test run takes from the checkout it runs in: its own code, and an FFmpeg it can name.

Every clone of the repository runs its own tests. ``tests/conftest.py`` stops a run whose interpreter, or the
``python -I -m i_am_the_director_now...`` children that interpreter starts, would import another checkout's
``src`` (see :func:`code_problems`); ``tests/checkout_venv.py`` makes a clone's own ``.venv`` in one command.

The FFmpeg contracts take their tools from :func:`ffmpeg_tools`: the folder named by ``IATDN_TEST_FFMPEG_DIR``,
else this checkout's bootstrap record (``.local\\config\\ffmpeg.json``), else ``ffmpeg`` and ``ffprobe`` on
``PATH``. Without any of them the module fails with the three places it looked.

Test modules load this file by path (``importlib.util.spec_from_file_location``), as they load their other
shared helpers.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

CHECKOUT = Path(__file__).resolve().parents[1]
SRC = CHECKOUT / "src"
PACKAGE = SRC / "i_am_the_director_now"
FFMPEG_DIR_ENV = "IATDN_TEST_FFMPEG_DIR"
SETUP_COMMAND = r"<a Python 3.12 venv with the app's packages>\Scripts\python.exe -I tests\checkout_venv.py"
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_CHILD_PROBE = "import i_am_the_director_now, sys; sys.stdout.write(i_am_the_director_now.__file__)"


def _package_dir(file: str) -> Path:
    return Path(file).resolve().parent


def code_problems(python: str | os.PathLike[str] = sys.executable) -> list[str]:
    """Why this run would not test this checkout's code: an empty list when the test process and an isolated child of
    ``python`` (``-I``, as the app starts its workers and drivers) both import :data:`PACKAGE`."""
    import i_am_the_director_now

    problems = []
    here = _package_dir(i_am_the_director_now.__file__)
    if here != PACKAGE:
        problems.append(f"the test process imports {here}")
    done = subprocess.run([str(python), "-I", "-c", _CHILD_PROBE], capture_output=True, text=True, timeout=60,
                          creationflags=NO_WINDOW, check=False)  # fmt: skip
    if done.returncode != 0:
        problems.append(f"a child of {python} cannot import the app: {done.stderr.strip()[-400:]}")
    elif _package_dir(done.stdout.strip()) != PACKAGE:
        problems.append(f"children of {python} import {_package_dir(done.stdout.strip())}")
    return problems


def ffmpeg_tools():
    """The FFmpeg and ffprobe these tests run, or ``pytest.fail`` naming every place that was looked at."""
    import pytest

    from i_am_the_director_now.media.ffmpeg import FFmpegError, FFmpegTools
    from i_am_the_director_now.settings import Settings

    looked = []
    named = os.environ.get(FFMPEG_DIR_ENV)
    if named:
        folder = Path(named)
        tools = FFmpegTools(folder / "ffmpeg.exe", folder / "ffprobe.exe")
        missing = [str(exe) for exe in (tools.ffmpeg, tools.ffprobe) if not exe.is_file()]
        if not missing:
            return tools
        pytest.fail(f"{FFMPEG_DIR_ENV}={named} does not hold {', '.join(missing)}", pytrace=False)
    record = Settings(repo_root=CHECKOUT).ffmpeg_config_file
    if record.is_file():
        try:
            return FFmpegTools.from_settings(Settings(repo_root=CHECKOUT))
        except FFmpegError as exc:
            pytest.fail(f"this checkout's FFmpeg record is unusable: {exc}", pytrace=False)
    looked.append(f"{FFMPEG_DIR_ENV} is not set")
    looked.append(f"{record} does not exist")
    found = [shutil.which(name) for name in ("ffmpeg", "ffprobe")]
    if all(found):
        return FFmpegTools(Path(found[0]), Path(found[1]))
    looked.append("ffmpeg and ffprobe are not both on PATH")
    pytest.fail("FFmpeg is needed by this module and was not found: " + "; ".join(looked) + ". Set "
                f"{FFMPEG_DIR_ENV} to the folder holding ffmpeg.exe and ffprobe.exe, or run scripts\\bootstrap.ps1",
                pytrace=False)  # fmt: skip

