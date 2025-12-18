import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest

from modules.match import Template, match_embeddings


def make_template(vec: np.ndarray, low: float = 0.35, high: float = 0.45) -> Template:
    emb = np.asarray(vec, dtype=np.float32)
    return Template(
        embeddings=[emb],
        centroid=emb,
        thresholds={"low": low, "high": high},
        meta={},
    )


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def test_high_decision():
    template = make_template(np.array([1.0, 0.0, 0.0], dtype=np.float32))
    embeddings = [np.array([1.0, 0.0, 0.0], dtype=np.float32) for _ in range(3)]
    result = match_embeddings(embeddings, template, top_k=3, min_samples_high=3)
    assert result.decision == "HIGH"
    assert result.score == pytest.approx(1.0)


def test_medium_decision():
    template = make_template(np.array([1.0, 0.0, 0.0], dtype=np.float32))
    emb = np.array([0.4, 0.4, 0.82], dtype=np.float32)
    result = match_embeddings([emb], template, top_k=1, min_samples_high=1)
    assert result.decision == "MEDIUM"
    assert 0.35 <= result.score < 0.45


def test_topk_average():
    template_vec = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    template = make_template(template_vec)
    emb1 = np.array([0.9, 0.1, 0.0], dtype=np.float32)
    emb2 = np.array([0.8, 0.2, 0.0], dtype=np.float32)
    emb3 = np.array([0.2, 0.9, 0.0], dtype=np.float32)
    result = match_embeddings([emb1, emb2, emb3], template, top_k=2, min_samples_high=1)
    expected_scores = [cosine(emb1, template_vec), cosine(emb2, template_vec), cosine(emb3, template_vec)]
    expected_mean = np.mean(sorted(expected_scores, reverse=True)[:2])
    assert result.stats["top_k"] == 2
    assert result.score == pytest.approx(expected_mean)
