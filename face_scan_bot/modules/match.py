from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np

from .utils import (
    DEFAULT_HIGH_THRESHOLD,
    DEFAULT_LOW_THRESHOLD,
    cosine_similarity,
    deserialize_embeddings,
    load_json,
)


@dataclass
class Template:
    embeddings: List[np.ndarray]
    centroid: np.ndarray
    thresholds: Dict[str, float]
    meta: Dict[str, object]


@dataclass
class MatchResult:
    score: float
    decision: str
    stats: Dict[str, float]


def load_template(path: str | Path) -> Template:
    data = load_json(path)
    embeddings = deserialize_embeddings(data.get("embeddings", []))
    centroid = np.asarray(data.get("centroid", []), dtype=np.float32)
    thresholds = data.get(
        "recommended_thresholds",
        {"low": DEFAULT_LOW_THRESHOLD, "high": DEFAULT_HIGH_THRESHOLD},
    )
    meta = {k: v for k, v in data.items() if k not in {"embeddings", "centroid"}}
    return Template(embeddings=embeddings, centroid=centroid, thresholds=thresholds, meta=meta)


def _sample_scores(embeddings: Iterable[np.ndarray], template: Template) -> List[float]:
    scores: List[float] = []
    for emb in embeddings:
        if emb.size == 0:
            continue
        sim_centroid = cosine_similarity(emb, template.centroid)
        sim_best = max(cosine_similarity(emb, t_emb) for t_emb in template.embeddings)
        scores.append(max(sim_centroid, sim_best))
    return scores


def match_embeddings(
    embeddings: Iterable[np.ndarray],
    template: Template,
    threshold_low: float | None = None,
    threshold_high: float | None = None,
    top_k: int = 5,
    min_samples_high: int = 3,
) -> MatchResult:
    scores = _sample_scores(embeddings, template)
    if not scores:
        return MatchResult(score=0.0, decision="LOW", stats={"n": 0})
    sorted_scores = sorted(scores, reverse=True)
    selected = sorted_scores[:top_k] if top_k > 0 else sorted_scores
    score_mean = float(np.mean(selected))
    stats = {
        "n": len(scores),
        "top_k": len(selected),
        "mean": score_mean,
        "median": float(np.median(selected)),
        "max": float(np.max(selected)),
    }
    th_low = threshold_low if threshold_low is not None else template.thresholds.get("low", DEFAULT_LOW_THRESHOLD)
    th_high = threshold_high if threshold_high is not None else template.thresholds.get("high", DEFAULT_HIGH_THRESHOLD)
    if score_mean >= th_high and len(selected) >= min_samples_high:
        decision = "HIGH"
    elif score_mean >= th_low:
        decision = "MEDIUM"
    else:
        decision = "LOW"
    return MatchResult(score=score_mean, decision=decision, stats=stats)
