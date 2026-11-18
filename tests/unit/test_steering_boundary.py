"""Steering stays CPU-side: no torch import; fixtures match their recorded provenance."""

import hashlib
import re
import subprocess
import sys
from pathlib import Path

IMAGES = Path(__file__).resolve().parents[1] / "fixtures" / "images"


def test_steering_does_not_import_torch() -> None:
    code = (
        "import sys, i_am_the_director_now.steering.director, i_am_the_director_now.steering.scene_context;"
        "print('torch' in sys.modules)"
    )
    out = subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, check=True, creationflags=0x08000000
    )
    assert out.stdout.strip() == "False"


def test_fixture_hashes_match_provenance() -> None:
    table = (IMAGES / "PROVENANCE.md").read_text(encoding="utf-8")
    recorded = dict(re.findall(r"\| `([\w.]+\.jpg)` \| \d+x\d+ \| `([0-9a-f]{64})` \|", table))
    assert set(recorded) == {"person_beside_table.jpg", "portrait.jpg"}
    for name, digest in recorded.items():
        assert hashlib.sha256((IMAGES / name).read_bytes()).hexdigest() == digest
