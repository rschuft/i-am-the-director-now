"""Collection works without an FFmpeg for the tests (``tests/checkout.py``): only the FFmpeg modules skip.

A child pytest collects this checkout's whole ``tests`` tree with ``IATDN_TEST_FFMPEG_DIR`` unset and the checkout's
FFmpeg record pointed at a missing file (the child moves ``Settings.ffmpeg_config_file`` before pytest starts; nothing
of the checkout's own ``.local`` is read for it). Every module that loads ``test_browser_player.py`` is then skipped at
module level; a module that loads such a module by path must skip with it, never fail collection on what the skipped
load left half made in ``sys.modules`` (the browser training contracts once did).
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
FFMPEG_DIR_ENV = "IATDN_TEST_FFMPEG_DIR"
CHILD = (
    "import sys\n"
    "from pathlib import Path\n"
    "import pytest\n"
    "from i_am_the_director_now import settings\n"
    "settings.Settings.ffmpeg_config_file = property(lambda self: Path(sys.argv[1]))\n"
    "sys.exit(pytest.main(['--collect-only', '-q', '-rs', '-c', 'pyproject.toml', '--rootdir', '.', '--basetemp',"
    " sys.argv[2], 'tests']))\n"
)


def test_the_whole_tree_collects_without_ffmpeg_and_only_the_ffmpeg_modules_skip(tmp_path) -> None:
    env = {k: v for k, v in os.environ.items() if k.upper() != FFMPEG_DIR_ENV}
    missing = tmp_path / "no-record" / "ffmpeg.json"
    done = subprocess.run([sys.executable, "-I", "-c", CHILD, str(missing), str(tmp_path / "bt")], cwd=REPO, env=env,
                          capture_output=True, text=True, timeout=600, check=False, creationflags=NO_WINDOW)  # fmt: skip
    out = done.stdout
    (tmp_path / "collect.txt").write_text(out + "\n--- stderr ---\n" + done.stderr, encoding="utf-8")
    assert done.returncode == 0, out[-4000:] + done.stderr[-2000:]
    summary = [line for line in out.splitlines() if line.strip()][-1]
    assert re.fullmatch(r"\d+/\d+ tests collected \(\d+ deselected\) in .*", summary), summary
    # Every skip is a module without FFmpeg, and there is at least one.
    skips = [line for line in out.splitlines() if line.startswith("SKIPPED [")]
    assert skips and all("no FFmpeg for the tests" in line for line in skips), skips
    ids = [line for line in out.splitlines() if "::" in line and not line.startswith("SKIPPED")]
    assert not [i for i in ids if i.startswith("tests/contract/test_browser_")], ids[:20]  # they load the player
    assert any(i.startswith("tests/contract/test_collection_without_ffmpeg.py::") for i in ids)
    assert any(i.startswith("tests/unit/") for i in ids)
