"""The D5d drift runs as calibration material (``.local/cache/drift-d5d``, read-only).

D5d (docs/build-provenance.md "Identity drift diagnosis (post-S13 D5d)") rendered two fixtures through
ten neutral directions per arm on main ace936f: chain arms ``baseline`` (the Owner's INT8 remix
transformer), ``official`` (official transformer), ``lossless``, ``s768``, ``s1024``, and the ``star``
control (every direction rendered from A0, so each clip starts on the uploaded identity). Its clips are
the old flow (A0 + idle, 217/241-frame actions), so only identity and ageing calibrate on them; seams do not.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
D5D_RUNS = REPO / ".local" / "cache" / "drift-d5d" / "runs"
FIXTURES = REPO / "tests" / "fixtures" / "images"
# Fixture name -> the tracked image the scene was opened from (the identity reference).
REFERENCE_IMAGES = {"table": FIXTURES / "person_beside_table.jpg", "portrait": FIXTURES / "portrait.jpg"}
CHAIN_ARMS = ("baseline", "official", "lossless", "s768", "s1024")
ARMS = ("star", *CHAIN_ARMS)


@dataclass(frozen=True)
class Clip:
    arm: str
    fixture: str
    step: int
    path: Path


def clips(runs: Path = D5D_RUNS) -> list[Clip]:
    out: list[Clip] = []
    for arm in CHAIN_ARMS:
        run = json.loads((runs / arm / "run.json").read_text(encoding="utf-8"))
        for fixture, chain in run["chains"].items():
            for rev in chain["revisions"]:
                path = runs / arm / "media" / "published" / rev["bundle_id"] / "action.mp4"
                out.append(Clip(arm, fixture, int(rev["step"]), path))
    star = json.loads((runs / "star" / "star.json").read_text(encoding="utf-8"))
    for render in star["renders"]:
        out.append(Clip("star", render["name"], int(render["step"]), runs / "star" / f"{render['name']}-s{render['step']}" / "render.mp4"))
    return out
