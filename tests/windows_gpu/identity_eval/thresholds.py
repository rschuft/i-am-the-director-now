"""The yardstick's thresholds file (``thresholds.json``) and its frozen hash.

The file is frozen before any candidate GPU run: :data:`FROZEN_SHA256` is the SHA-256 of its exact bytes
as committed, and :func:`load` refuses a file that differs (``check_frozen=True``, the default). A later
slice judges its candidate with this file unchanged; changing a threshold means a new file version, a new
hash and a recorded reason.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from identity_eval.metrics import Gate

THRESHOLDS_FILE = Path(__file__).resolve().parent / "thresholds.json"
FROZEN_SHA256: str | None = "6cbd77bc821151b063579b39b68ae3b7c2ef1ece14a9e20e781555f5e8dfad72"


class ThresholdsChanged(RuntimeError):
    pass


@dataclass(frozen=True)
class Thresholds:
    raw: dict[str, Any]
    sha256: str

    @property
    def gate(self) -> Gate:
        g = self.raw["face_gate"]
        return Gate(float(g["min_detector_score"]), float(g["min_face_px"]), bool(g["inside_frame"]), int(g["min_frames"]))

    @property
    def sampling_fps(self) -> float:
        return float(self.raw["sampling"]["fps"])

    @property
    def identity(self) -> dict[str, Any]:
        return self.raw["identity"]

    @property
    def ageing(self) -> dict[str, Any]:
        return self.raw["ageing"]

    @property
    def seams(self) -> dict[str, Any]:
        return self.raw["seams"]

    @property
    def cost(self) -> dict[str, Any]:
        return self.raw["cost"]

    @property
    def calibration_rules(self) -> dict[str, Any]:
        return self.raw["calibration_rules"]


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path: Path | None = None, *, check_frozen: bool = True) -> Thresholds:
    path = Path(path or THRESHOLDS_FILE)
    sha = file_sha256(path)
    if check_frozen and sha != FROZEN_SHA256:
        raise ThresholdsChanged(f"{path} has SHA-256 {sha}, the frozen file is {FROZEN_SHA256}")
    return Thresholds(json.loads(path.read_text(encoding="utf-8")), sha)
