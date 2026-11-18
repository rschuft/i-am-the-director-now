"""Real Windows contract: terminating a managed child kills its whole process tree."""

import os
import subprocess
import sys
import threading
import time

import pytest

from i_am_the_director_now.childproc import ManagedChild

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Windows job objects")

_PARENT = r"""
import subprocess, sys, time
child = subprocess.Popen([sys.executable, "-I", "-c", "import time; time.sleep(120)"],
                         creationflags=0x08000000)
print(f"GRANDCHILD {child.pid}", flush=True)
time.sleep(120)
"""


def _alive(pid: int) -> bool:
    out = subprocess.run(
        ["tasklist", "/FI", f"PID eq {pid}", "/NH", "/FO", "CSV"],
        capture_output=True,
        text=True,
        creationflags=0x08000000,
        check=True,
    ).stdout
    return f'"{pid}"' in out


def test_terminate_tree_kills_grandchildren(tmp_path) -> None:
    child = ManagedChild([sys.executable, "-I", "-c", _PARENT], env=dict(os.environ), cwd=tmp_path)
    try:
        deadline = time.monotonic() + 30
        grandchild = None
        idle = threading.Event()
        while grandchild is None and time.monotonic() < deadline:
            for line in child.output.lines():
                if line.startswith("GRANDCHILD "):
                    grandchild = int(line.split()[1])
            idle.wait(0.05)
        assert grandchild is not None, child.output.lines()
        assert _alive(child.pid) and _alive(grandchild)
    finally:
        child.terminate_tree()
    assert child.poll() is not None
    deadline = time.monotonic() + 10
    while _alive(grandchild) and time.monotonic() < deadline:
        idle.wait(0.1)
    assert not _alive(grandchild)
