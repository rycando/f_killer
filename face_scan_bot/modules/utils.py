import base64
import json
import os
import re
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List

import numpy as np

DEFAULT_LOW_THRESHOLD = 0.35
DEFAULT_HIGH_THRESHOLD = 0.45


def ensure_dir(path: str | Path) -> Path:
    path_obj = Path(path)
    path_obj.mkdir(parents=True, exist_ok=True)
    return path_obj


def save_json(data: Dict[str, Any], path: str | Path) -> None:
    path_obj = Path(path)
    path_obj.parent.mkdir(parents=True, exist_ok=True)
    with path_obj.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_json(path: str | Path) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def serialize_embeddings(arrays: Iterable[np.ndarray]) -> List[List[float]]:
    return [np.asarray(emb, dtype=np.float32).tolist() for emb in arrays]


def deserialize_embeddings(data: Iterable[Iterable[float]]) -> List[np.ndarray]:
    return [np.asarray(vec, dtype=np.float32) for vec in data]


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a_norm = np.linalg.norm(a)
    b_norm = np.linalg.norm(b)
    if a_norm == 0.0 or b_norm == 0.0:
        return 0.0
    return float(np.dot(a, b) / (a_norm * b_norm))


def b64_encode_vector(vec: np.ndarray) -> str:
    return base64.b64encode(np.asarray(vec, dtype=np.float32).tobytes()).decode("utf-8")


def b64_decode_vector(data: str) -> np.ndarray:
    raw = base64.b64decode(data.encode("utf-8"))
    return np.frombuffer(raw, dtype=np.float32)


def sanitized_id(text: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9_-]+", "_", text)
    return clean.strip("_") or "input"


def dataclass_to_dict(dc_obj: Any) -> Dict[str, Any]:
    return asdict(dc_obj)
