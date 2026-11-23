"""YuNet face detection for the Cast screen (post-S13 L1a; OpenCV DNN, CPU).

The pinned model (``models/face_detector.py``) runs on a copy of the photo scaled to at most
:data:`DETECT_WIDTH` pixels wide: YuNet scores large faces low (a ~500 px face scores ~0.65 at full
resolution and ~0.9 at 768 px wide, docs/build-provenance.md R1), so a big photo is detected small and the
boxes are scaled back to the photo's pixels. Faces come largest first, each with YuNet's five landmarks
(right eye, left eye, nose tip, right and left mouth corner) and its score; only faces at or above
:data:`SCORE_FLOOR` are kept. Nothing here is a recognizer: which face is the actor is the user's click.
"""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
from PIL import Image

from i_am_the_director_now.cast.geometry import Face
from i_am_the_director_now.models.face_detector import YUNET, verified_model

DETECT_WIDTH = 768
SCORE_FLOOR = 0.6
NMS = 0.3  # OpenCV's documented YuNet default
TOP_K = 5000


class FaceDetector:
    """One YuNet detector (thread-safe: one detection at a time)."""

    def __init__(self, model_dir: Path) -> None:
        import cv2  # runtime dependency (opencv-python-headless); imported only when the Cast detects

        self.model_id = YUNET.id
        path = verified_model(model_dir)
        self._cv2 = cv2
        self._net = cv2.FaceDetectorYN.create(str(path), "", (320, 320), SCORE_FLOOR, NMS, TOP_K)
        self._lock = threading.Lock()

    def detect(self, image: Image.Image) -> list[Face]:
        """The faces in ``image`` (RGB), in its own pixel coordinates, largest first."""
        rgb = image.convert("RGB")
        scale = min(1.0, DETECT_WIDTH / rgb.width)
        small = rgb if scale >= 1.0 else rgb.resize((max(1, round(rgb.width * scale)), max(1, round(rgb.height * scale))),
                                                     Image.Resampling.LANCZOS)  # fmt: skip
        bgr = np.ascontiguousarray(np.asarray(small)[:, :, ::-1])
        with self._lock:
            self._net.setInputSize((small.width, small.height))
            _, rows = self._net.detect(bgr)
        if rows is None:
            return []
        back = 1.0 / scale
        faces = []
        for row in rows:
            values = [float(v) * back for v in row[:14]]
            landmarks = tuple((values[4 + 2 * i], values[5 + 2 * i]) for i in range(5))
            faces.append(Face(values[0], values[1], values[2], values[3], round(float(row[14]), 4), landmarks))
        return sorted(faces, key=lambda f: f.w * f.h, reverse=True)
