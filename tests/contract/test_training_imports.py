"""Contract (post-S13 C2a): the load failure's mechanism with the app's real packages, and the driver's isolation.

The training environment borrows the app's ``.venv``. There, ``ltx_core.color`` imports ``colour``, whose
``colour.plotting`` leaves ``unittest.mock.MagicMock`` objects (without ``__spec__``) in ``sys.modules`` for matplotlib;
``diffusers`` (in ``.venv`` since L1c) calls ``find_spec("matplotlib")`` at import and raises. optimum-quanto imports
diffusers whenever ``find_spec("diffusers")`` finds it, so the trainer's block-wise load failed. Each check runs in a
fresh interpreter of the app's Python (about 5 s each): the import order matters and must not leak into this process.
"""

import os
import subprocess
import sys
from pathlib import Path

import i_am_the_director_now

SRC = Path(i_am_the_director_now.__file__).resolve().parents[1]
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _run(code: str) -> subprocess.CompletedProcess:
    env = {**os.environ, "PYTHONPATH": str(SRC)}
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=300,
                          creationflags=NO_WINDOW, check=False)  # fmt: skip


def test_colours_matplotlib_mock_breaks_diffusers_after_ltx_core() -> None:
    done = _run("import ltx_core.color.hlg\nimport diffusers\nprint('IMPORTED')")
    assert done.returncode != 0 and "IMPORTED" not in done.stdout
    assert "ValueError: matplotlib.__spec__ is not set" in done.stderr


def test_the_driver_hides_diffusers_so_quantos_check_says_no() -> None:
    done = _run("from i_am_the_director_now.training.driver import isolate_app_packages\n"
                "print('HIDDEN', isolate_app_packages())\n"
                "import ltx_core.color.hlg\n"
                "import importlib.util\n"
                "print('FIND', importlib.util.find_spec('diffusers'))\n")  # fmt: skip
    assert done.returncode == 0, done.stderr[-2000:]
    assert "HIDDEN ['diffusers']" in done.stdout and "FIND None" in done.stdout
