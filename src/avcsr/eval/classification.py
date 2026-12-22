from __future__ import annotations

import math


def binary_metrics(probs: list[float], labels: list[int]) -> dict:
    n = len(labels)
    pairs = list(zip(probs, labels))
    accuracy = sum((p >= 0.5) == bool(label) for p, label in pairs) / max(1, n)
    eps = 1e-6
    log_loss = -sum(math.log(p + eps) if label else math.log(1 - p + eps) for p, label in pairs)
    positives = [p for p, label in pairs if label]
    negatives = [p for p, label in pairs if not label]
    auc = float("nan")
    if positives and negatives:
        wins = sum((p > q) + 0.5 * (p == q) for p in positives for q in negatives)
        auc = wins / (len(positives) * len(negatives))
    return {
        "n": n,
        "acc": round(accuracy, 4),
        "auc": round(auc, 4),
        "logloss": round(log_loss / max(1, n), 4),
        "pos_rate": round(len(positives) / max(1, n), 3),
    }
