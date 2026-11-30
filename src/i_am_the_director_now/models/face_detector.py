"""The Cast screen's face detector model: YuNet, pinned, fetched and verified by the app.

* **Model.** ``face_detection_yunet_2023mar.onnx`` from the official OpenCV Zoo (MIT, Shiqi Yu), the Git LFS
  object last changed in opencv/opencv_zoo commit ``f12e1279`` (2023-06-06); its SHA-256 and size are the LFS
  pointer's ``oid``/``size`` there. The identity yardstick
  (``tests/windows_gpu/identity_eval/eval_models.py``) pins the same file. No other model is involved: no person detector, no recognizer.
* **Location.** The app-owned model area ``.local\\models\\downloaded\\face-detector\\`` (:attr:`Settings.
  face_detector_dir`); never the override folders.
* **Fetch.** ``python -m i_am_the_director_now.models fetch`` (``bootstrap.ps1 -Models``) downloads it once (only when
  absent or wrong), verifies size and SHA-256 and replaces it atomically. The doctor reports it (``models.face-
  detector``, a WARN when missing: the Cast still works, boxes are then drawn by hand).
* **Use.** :func:`verified_model` returns the path only when the file matches its pin (hashed once per process for
  an unchanged file); the app never runs an unverified detector.
"""

from __future__ import annotations

import hashlib
import os
import threading
import urllib.request
from dataclasses import dataclass
from pathlib import Path

ZOO = "https://media.githubusercontent.com/media/opencv/opencv_zoo"
BUNDLE = "face-detector"  # the fetch CLI's --bundle name


@dataclass(frozen=True)
class DetectorModel:
    name: str
    commit: str
    zoo_path: str
    size: int
    sha256: str
    license: str
    author: str

    @property
    def url(self) -> str:
        return f"{ZOO}/{self.commit}/{self.zoo_path}"

    @property
    def id(self) -> str:
        return f"yunet-2023mar@{self.sha256[:12]}"


YUNET = DetectorModel(
    name="face_detection_yunet_2023mar.onnx",
    commit="f12e12798e8314f7c074a6656816c048dcc95b7a",
    zoo_path="models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    size=232589,
    sha256="8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    license="MIT",
    author="Shiqi Yu (OpenCV Zoo)",
)


class DetectorUnavailable(RuntimeError):
    """The face-detector model is missing or does not match its pin; the message is user-facing."""


# What a page-facing reason says (W16: the app downloads it, after asking, when an operation needs it; the doctor keeps
# the fetch command as a fallback).
FETCH_HINT = "the app asks to download it when something needs it"


def model_path(directory: Path, model: DetectorModel = YUNET) -> Path:
    return Path(directory) / model.name


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


_verified: dict[tuple[str, int, int], bool] = {}
_lock = threading.Lock()


def verified_model(directory: Path, model: DetectorModel = YUNET) -> Path:
    """The model file if present and matching its pinned size and SHA-256, else :class:`DetectorUnavailable`."""
    path = model_path(directory, model)
    try:
        st = os.stat(path)
    except OSError:
        raise DetectorUnavailable(f"the face detector ({model.name}) is not installed; {FETCH_HINT}") from None
    key = (os.path.normcase(str(path)), st.st_size, st.st_mtime_ns)
    with _lock:
        known = _verified.get(key)
    if known is None:
        known = st.st_size == model.size and sha256_file(path) == model.sha256
        with _lock:
            _verified[key] = known
    if not known:
        raise DetectorUnavailable(f"{path.name} does not match its pinned SHA-256 {model.sha256}; {FETCH_HINT}")
    return path


def fetch(directory: Path, model: DetectorModel = YUNET, *, timeout_s: float = 120.0,
          opener=urllib.request.urlopen) -> tuple[Path, bool]:  # fmt: skip
    """Download ``model`` into ``directory`` only when absent or wrong, verify it, replace atomically.

    Returns ``(path, downloaded)``. Raises :class:`DetectorUnavailable` when the download does not match the pin
    (the partial file is removed).
    """
    try:
        return verified_model(directory, model), False
    except DetectorUnavailable:
        pass
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    partial = model_path(directory, model).with_suffix(".partial")
    try:
        with opener(model.url, timeout=timeout_s) as response, open(partial, "wb") as out:
            while block := response.read(1 << 20):
                out.write(block)
        if partial.stat().st_size != model.size or sha256_file(partial) != model.sha256:
            raise DetectorUnavailable(f"{model.url} did not match its pinned size and SHA-256")
        os.replace(partial, model_path(directory, model))
    finally:
        partial.unlink(missing_ok=True)
    return verified_model(directory, model), True
