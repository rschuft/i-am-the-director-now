"""The two face models of the yardstick, pinned to the official OpenCV Zoo (Git LFS objects).

* YuNet face detector, ``face_detection_yunet_2023mar.onnx`` (MIT, Shiqi Yu), last changed in
  opencv/opencv_zoo commit f12e1279 (2023-06-06).
* SFace face recognizer, ``face_recognition_sface_2021dec.onnx`` (Apache-2.0), last changed in
  opencv/opencv_zoo commit ba91a3b9 (2022-01-06).

The SHA-256 and size are the Git LFS pointer's ``oid``/``size`` in the zoo repository at those
commits; a fetched file must match both. Files live in ``.local/cache/eval-models/`` (ignored).
No InsightFace and no non-commercial weights.
"""

from __future__ import annotations

import hashlib
import urllib.request
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
MODEL_DIR = REPO / ".local" / "cache" / "eval-models"
_ZOO = "https://media.githubusercontent.com/media/opencv/opencv_zoo"


@dataclass(frozen=True)
class EvalModel:
    name: str
    commit: str
    zoo_path: str
    size: int
    sha256: str
    license: str

    @property
    def url(self) -> str:
        return f"{_ZOO}/{self.commit}/{self.zoo_path}"

    @property
    def path(self) -> Path:
        return MODEL_DIR / self.name


YUNET = EvalModel(
    name="face_detection_yunet_2023mar.onnx",
    commit="f12e12798e8314f7c074a6656816c048dcc95b7a",
    zoo_path="models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    size=232589,
    sha256="8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    license="MIT",
)
SFACE = EvalModel(
    name="face_recognition_sface_2021dec.onnx",
    commit="ba91a3b91d00d76e86540d4013f944bd6b514e39",
    zoo_path="models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
    size=38696353,
    sha256="0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
    license="Apache-2.0",
)
MODELS = (YUNET, SFACE)


class ModelUnavailable(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verified(model: EvalModel) -> Path:
    """The model's local path if present and matching its pinned size and SHA-256, else ModelUnavailable."""
    path = model.path
    if not path.is_file():
        raise ModelUnavailable(f"{model.name} is missing: run python -I tests/windows_gpu/identity_eval/fetch_models.py")
    if path.stat().st_size != model.size or sha256_file(path) != model.sha256:
        raise ModelUnavailable(f"{path} does not match its pinned SHA-256 {model.sha256}")
    return path


def fetch(model: EvalModel, *, timeout_s: float = 120.0) -> Path:
    """Download ``model`` (only when absent or wrong) and verify it; atomic replace."""
    try:
        return verified(model)
    except ModelUnavailable:
        pass
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    partial = model.path.with_suffix(".partial")
    with urllib.request.urlopen(model.url, timeout=timeout_s) as response, open(partial, "wb") as out:  # noqa: S310
        while block := response.read(1 << 20):
            out.write(block)
    if partial.stat().st_size != model.size or sha256_file(partial) != model.sha256:
        partial.unlink()
        raise ModelUnavailable(f"{model.url} did not match its pinned size and SHA-256")
    partial.replace(model.path)
    return verified(model)
