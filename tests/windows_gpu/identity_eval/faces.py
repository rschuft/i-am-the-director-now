"""YuNet face detection and SFace identity embeddings (OpenCV DNN), on RGB uint8 frames.

* :meth:`FaceModels.detect` returns every face YuNet finds above a low internal floor
  (:data:`DETECT_FLOOR`), largest first; the yardstick's own gates (detector score, face size) are
  applied by the caller from the frozen thresholds, so a rejected face is still counted and reported.
* :meth:`FaceModels.align` is SFace's own ``alignCrop`` (5-landmark similarity warp to 112x112), the
  input SFace was trained on; colour and texture measures use the same aligned crop, so they look at
  the same face region whatever the pose distance or framing.
* :meth:`FaceModels.embed` is SFace's 128-d feature, L2-normalized: a dot product of two embeddings
  is OpenCV's ``FR_COSINE`` match score.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from identity_eval.eval_models import SFACE, YUNET, verified

DETECT_FLOOR = 0.5  # YuNet's internal score floor; the gate itself is a frozen threshold
NMS = 0.3  # OpenCV's documented YuNet default
ALIGNED = 112  # SFace's aligned crop side


@dataclass(frozen=True)
class Face:
    x: float
    y: float
    w: float
    h: float
    score: float
    row: np.ndarray  # YuNet's 15 values: box (4), 5 landmarks (10), score

    @property
    def size(self) -> float:
        """The face box's shorter side in pixels (the size gate)."""
        return float(min(self.w, self.h))

    @property
    def landmarks(self) -> np.ndarray:
        """(5, 2): right eye, left eye, nose tip, right and left mouth corner (image coordinates)."""
        return self.row[4:14].reshape(5, 2)


class FaceModels:
    def __init__(self) -> None:
        self.detector = cv2.FaceDetectorYN.create(str(verified(YUNET)), "", (320, 320), DETECT_FLOOR, NMS, 5000)
        self.recognizer = cv2.FaceRecognizerSF.create(str(verified(SFACE)), "")
        self._size: tuple[int, int] | None = None

    def detect(self, rgb: np.ndarray) -> list[Face]:
        h, w = rgb.shape[:2]
        if self._size != (w, h):
            self.detector.setInputSize((w, h))
            self._size = (w, h)
        _, rows = self.detector.detect(cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2BGR))
        if rows is None:
            return []
        faces = [Face(float(r[0]), float(r[1]), float(r[2]), float(r[3]), float(r[14]), np.asarray(r, np.float32))
                 for r in rows]  # fmt: skip
        return sorted(faces, key=lambda f: f.w * f.h, reverse=True)

    def align(self, rgb: np.ndarray, face: Face) -> np.ndarray:
        """SFace's 112x112 aligned crop of ``face`` (RGB uint8)."""
        bgr = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2BGR)
        return cv2.cvtColor(self.recognizer.alignCrop(bgr, face.row), cv2.COLOR_BGR2RGB)

    def embed(self, aligned_rgb: np.ndarray) -> np.ndarray:
        feature = self.recognizer.feature(cv2.cvtColor(np.ascontiguousarray(aligned_rgb), cv2.COLOR_RGB2BGR))
        vector = np.asarray(feature, np.float64).reshape(-1)
        return vector / max(float(np.linalg.norm(vector)), 1e-12)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """OpenCV's FR_COSINE score of two L2-normalized SFace embeddings."""
    return float(np.dot(a, b))
