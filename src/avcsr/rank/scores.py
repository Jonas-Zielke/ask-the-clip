from __future__ import annotations

import numpy as np

EPS = 1e-6


def logit(p, eps: float = EPS):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def zscore_rows(scores: np.ndarray) -> np.ndarray:
    return (scores - scores.mean(1, keepdims=True)) / (scores.std(1, keepdims=True) + 1e-6)


def rank_matrix(
    scores: np.ndarray, query_ids: list[str], clip_ids: list[str], *, top_k: int = 100
) -> dict[str, list[str]]:
    order = np.argsort(-scores, axis=1)[:, :top_k]
    return {q: [clip_ids[j] for j in row] for q, row in zip(query_ids, order)}
