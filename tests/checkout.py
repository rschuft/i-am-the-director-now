"""What a test run takes from the checkout it runs in: its own code, and an FFmpeg it can name.

Every clone of the repository runs its own tests. ``tests/conftest.py`` stops a run whose interpreter, or the
``python -I -m i_am_the_director_now...`` children that interpreter starts, would import another checkout's
``src`` (see :func:`code_problems`); ``tests/checkout_venv.py`` makes a clone's own ``.venv`` in one command.

The FFmpeg contracts take their tools from :func:`ffmpeg_tools`: the folder named by ``IATDN_TEST_FFMPEG_DIR``, else
this checkout's bootstrap record (``.local\\config\\ffmpeg.json``). Never ``PATH`` (W53): an unset variable must not
test whatever FFmpeg happens to be found there. Without either the FFmpeg modules are skipped, the reason naming both
places (collection still works, ``--collect-only`` included); a variable or record that names missing tools fails the
module. Every run's header names the FFmpeg it tests, or why none (``tests/conftest.py``).

Test modules load this file by path (``importlib.util.spec_from_file_location``), as they load their other
shared helpers.
"""

from __future__ import annotations

import os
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


class FFmpegSource:
    """Where this run's FFmpeg comes from: ``tools`` (None without one), ``where`` (the variable or the record),
    ``problem`` (a variable or record naming missing tools: a failure) and ``absent`` (neither: a skip's reason)."""

    def __init__(self, tools=None, where: str = "", problem: str = "", absent: str = "") -> None:  # noqa: ANN001
        self.tools, self.where, self.problem, self.absent = tools, where, problem, absent


def ffmpeg_source() -> FFmpegSource:
    """The FFmpeg these tests run: ``IATDN_TEST_FFMPEG_DIR``, else this checkout's bootstrap record; never ``PATH``."""
    from i_am_the_director_now.media.ffmpeg import FFmpegError, FFmpegTools
    from i_am_the_director_now.settings import Settings

    named = os.environ.get(FFMPEG_DIR_ENV)
    if named:
        folder = Path(named)
        tools = FFmpegTools(folder / "ffmpeg.exe", folder / "ffprobe.exe")
        missing = [str(exe) for exe in (tools.ffmpeg, tools.ffprobe) if not exe.is_file()]
        if missing:
            return FFmpegSource(problem=f"{FFMPEG_DIR_ENV}={named} does not hold {', '.join(missing)}")
        return FFmpegSource(tools, FFMPEG_DIR_ENV)
    settings = Settings(repo_root=CHECKOUT)
    record = settings.ffmpeg_config_file
    if record.is_file():
        try:
            return FFmpegSource(FFmpegTools.from_settings(settings), f"this checkout's record {record}")
        except FFmpegError as exc:
            return FFmpegSource(problem=f"this checkout's FFmpeg record is unusable: {exc}")
    return FFmpegSource(absent=(
        f"{FFMPEG_DIR_ENV} is not set and {record} does not exist (PATH is never used). "
        f"Set {FFMPEG_DIR_ENV} to the folder holding ffmpeg.exe and ffprobe.exe, or record one with python -I -m "
        "i_am_the_director_now.media.ffmpeg_setup --repo <checkout> --dir <folder>"))


def ffmpeg_tools():
    """The FFmpeg and ffprobe these tests run (module level). Without one the module is skipped with the reason (and so
    is every module that loads it); a variable or record naming missing tools fails it."""
    import pytest

    source = ffmpeg_source()
    if source.problem:
        pytest.fail(source.problem, pytrace=False)
    if source.tools is None:
        pytest.skip(f"no FFmpeg for the tests: {source.absent}", allow_module_level=True)
    return source.tools


def ffmpeg_header() -> str:
    """The line every run's header shows: the FFmpeg the media tests run, or why there is none."""
    source = ffmpeg_source()
    if source.tools is not None:
        return f"FFmpeg for the tests: {source.tools.ffmpeg} (from {source.where})"
    if source.problem:
        return f"FFmpeg for the tests: {source.problem} (the FFmpeg modules fail)"
    return f"FFmpeg for the tests: none, so the FFmpeg modules are skipped. {source.absent}"

