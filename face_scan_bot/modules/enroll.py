from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import List

import cv2
import numpy as np
from tqdm import tqdm

from .faces import FaceDetector
from .utils import DEFAULT_HIGH_THRESHOLD, DEFAULT_LOW_THRESHOLD, ensure_dir, save_json, serialize_embeddings


@dataclass
class EnrollmentSample:
    file: str
    det_score: float
    blur_score: float
    size: float


def enroll_user(user_id: str, image_dir: str | Path, out_dir: str | Path) -> Path:
    image_dir = Path(image_dir)
    out_dir = Path(out_dir) / user_id
    ensure_dir(out_dir)

    detector = FaceDetector()
    embeddings: List[np.ndarray] = []
    quality: List[EnrollmentSample] = []

    image_files = [p for p in sorted(image_dir.iterdir()) if p.is_file()]
    for img_path in tqdm(image_files, desc="이미지 처리"):
        frame = cv2.imread(str(img_path))
        if frame is None:
            continue
        face = detector.best_face(frame)
        if face is None:
            continue
        embeddings.append(face.embedding)
        quality.append(
            EnrollmentSample(
                file=img_path.name,
                det_score=face.det_score,
                blur_score=face.blur_score,
                size=face.size,
            )
        )

    if not embeddings:
        raise RuntimeError("얼굴을 포함한 이미지가 없습니다.")

    centroid = np.mean(np.stack(embeddings, axis=0), axis=0)
    template = {
        "user_id": user_id,
        "created_at": datetime.utcnow().isoformat() + "Z",
        "embeddings": serialize_embeddings(embeddings),
        "centroid": centroid.tolist(),
        "quality": [asdict(q) for q in quality],
        "model_info": detector.model_info,
        "recommended_thresholds": {"low": DEFAULT_LOW_THRESHOLD, "high": DEFAULT_HIGH_THRESHOLD},
    }

    template_path = out_dir / "template.json"
    save_json(template, template_path)
    return template_path
