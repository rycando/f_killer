import importlib.util
import time
from dataclasses import dataclass
from typing import List, Optional

import cv2
import numpy as np

from .utils import cosine_similarity

INSIGHTFACE_AVAILABLE = importlib.util.find_spec("insightface") is not None
FACE_RECOGNITION_AVAILABLE = importlib.util.find_spec("face_recognition") is not None

if INSIGHTFACE_AVAILABLE:
    import insightface

if FACE_RECOGNITION_AVAILABLE:
    import face_recognition


@dataclass
class FaceDet:
    bbox: List[float]
    embedding: np.ndarray
    det_score: float
    blur_score: float
    size: float

    def quality_score(self) -> float:
        return float(self.det_score + min(self.blur_score / 1000.0, 1.0) + self.size / 1e5)


class FaceDetector:
    def __init__(self, provider: Optional[str] = None):
        if not INSIGHTFACE_AVAILABLE and not FACE_RECOGNITION_AVAILABLE:
            raise RuntimeError("insightface 또는 face_recognition을 사용할 수 없습니다.")
        self.provider = provider
        self._init_model()

    def _init_model(self) -> None:
        if INSIGHTFACE_AVAILABLE:
            providers = [self.provider] if self.provider else None
            self.model = insightface.app.FaceAnalysis(name="buffalo_l", providers=providers)
            self.model.prepare(ctx_id=0 if self.provider else -1)
            self.backend = "insightface"
            self.model_info = {
                "backend": "insightface",
                "model": "buffalo_l",
                "providers": providers or ["cpu"],
            }
        else:
            self.model = None
            self.backend = "face_recognition"
            self.model_info = {
                "backend": "face_recognition",
                "model": "hog",
                "providers": ["cpu"],
            }

    def _detect_insightface(self, frame: np.ndarray) -> List[FaceDet]:
        results = self.model.get(frame)
        faces: List[FaceDet] = []
        for det in results:
            bbox = det.bbox.astype(float).tolist()
            emb = det.embedding.astype(np.float32)
            det_score = float(det.det_score)
            x1, y1, x2, y2 = bbox
            size = max(0.0, (x2 - x1) * (y2 - y1))
            blur_score = self._blur_on_crop(frame, bbox)
            faces.append(
                FaceDet(
                    bbox=bbox,
                    embedding=emb,
                    det_score=det_score,
                    blur_score=blur_score,
                    size=size,
                )
            )
        return faces

    def _detect_face_recognition(self, frame: np.ndarray) -> List[FaceDet]:
        rgb = frame[:, :, ::-1]
        locations = face_recognition.face_locations(rgb, model="hog")
        encodings = face_recognition.face_encodings(rgb, known_face_locations=locations)
        faces: List[FaceDet] = []
        for bbox, emb in zip(locations, encodings):
            top, right, bottom, left = bbox
            size = max(0.0, (right - left) * (bottom - top))
            blur_score = self._blur_on_crop(frame, [left, top, right, bottom])
            faces.append(
                FaceDet(
                    bbox=[float(left), float(top), float(right), float(bottom)],
                    embedding=np.asarray(emb, dtype=np.float32),
                    det_score=1.0,
                    blur_score=blur_score,
                    size=size,
                )
            )
        return faces

    def _blur_on_crop(self, frame: np.ndarray, bbox: List[float]) -> float:
        x1, y1, x2, y2 = [int(v) for v in bbox]
        x1 = max(x1, 0)
        y1 = max(y1, 0)
        x2 = min(x2, frame.shape[1] - 1)
        y2 = min(y2, frame.shape[0] - 1)
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return 0.0
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        val = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        return val

    def detect(self, frame: np.ndarray) -> List[FaceDet]:
        if self.backend == "insightface":
            return self._detect_insightface(frame)
        return self._detect_face_recognition(frame)

    def best_face(self, frame: np.ndarray) -> Optional[FaceDet]:
        faces = self.detect(frame)
        if not faces:
            return None
        return max(faces, key=lambda f: f.quality_score())
