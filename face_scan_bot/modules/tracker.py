from dataclasses import dataclass, field
from typing import Dict, List, Optional

import cv2
import numpy as np

from .faces import FaceDet


def iou(boxA: List[float], boxB: List[float]) -> float:
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    interW = max(0.0, xB - xA)
    interH = max(0.0, yB - yA)
    interArea = interW * interH
    areaA = max(0.0, (boxA[2] - boxA[0]) * (boxA[3] - boxA[1]))
    areaB = max(0.0, (boxB[2] - boxB[0]) * (boxB[3] - boxB[1]))
    union = areaA + areaB - interArea
    if union <= 0:
        return 0.0
    return interArea / union


def crop_face(frame: np.ndarray, bbox: List[float]) -> Optional[np.ndarray]:
    x1, y1, x2, y2 = [int(v) for v in bbox]
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(frame.shape[1], x2)
    y2 = min(frame.shape[0], y2)
    if x2 <= x1 or y2 <= y1:
        return None
    return frame[y1:y2, x1:x2].copy()


@dataclass
class TrackSample:
    timestamp: float
    bbox: List[float]
    embedding: np.ndarray
    quality: float
    crop: Optional[np.ndarray] = None


@dataclass
class Track:
    track_id: int
    samples: List[TrackSample] = field(default_factory=list)
    last_bbox: Optional[List[float]] = None
    last_seen: int = 0
    total_frames: int = 0

    def add_sample(self, det: FaceDet, timestamp: float, topk: int, frame: Optional[np.ndarray] = None, save_crop: bool = False) -> None:
        crop_img = crop_face(frame, det.bbox) if (save_crop and frame is not None) else None
        sample = TrackSample(
            timestamp=timestamp,
            bbox=det.bbox,
            embedding=det.embedding,
            quality=det.quality_score(),
            crop=crop_img,
        )
        self.total_frames += 1
        self.last_bbox = det.bbox
        self.last_seen = 0
        self.samples.append(sample)
        self.samples.sort(key=lambda s: s.quality, reverse=True)
        if len(self.samples) > topk:
            self.samples = self.samples[:topk]

    def miss(self) -> None:
        self.last_seen += 1

    def is_valid(self, min_frames: int) -> bool:
        return self.total_frames >= min_frames and len(self.samples) > 0

    def embeddings(self) -> List[np.ndarray]:
        return [s.embedding for s in self.samples]

    def timestamps(self) -> List[float]:
        return [s.timestamp for s in self.samples]


class Tracker:
    def __init__(self, iou_threshold: float = 0.3, max_missed: int = 10, topk: int = 10, save_crop: bool = False):
        self.iou_threshold = iou_threshold
        self.max_missed = max_missed
        self.topk = topk
        self.save_crop = save_crop
        self.tracks: Dict[int, Track] = {}
        self.next_id = 1

    def update(self, detections: List[FaceDet], timestamp: float, frame: Optional[np.ndarray] = None) -> None:
        assigned: Dict[int, int] = {}
        for det in detections:
            best_id = None
            best_score = 0.0
            for track_id, track in self.tracks.items():
                if track.last_bbox is None:
                    continue
                score = iou(track.last_bbox, det.bbox)
                if score > best_score:
                    best_score = score
                    best_id = track_id
            if best_id is not None and best_score >= self.iou_threshold:
                self.tracks[best_id].add_sample(det, timestamp, self.topk, frame, self.save_crop)
                assigned[best_id] = assigned.get(best_id, 0) + 1
            else:
                self._create_track(det, timestamp, frame)

        for track_id, track in list(self.tracks.items()):
            if track_id not in assigned:
                track.miss()
            if track.last_seen > self.max_missed:
                del self.tracks[track_id]

    def _create_track(self, det: FaceDet, timestamp: float, frame: Optional[np.ndarray]) -> None:
        track = Track(track_id=self.next_id)
        track.add_sample(det, timestamp, self.topk, frame, self.save_crop)
        self.tracks[self.next_id] = track
        self.next_id += 1

    def finalize(self, min_track_frames: int) -> List[Track]:
        return [track for track in self.tracks.values() if track.is_valid(min_track_frames)]
