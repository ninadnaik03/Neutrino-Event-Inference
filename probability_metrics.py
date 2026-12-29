"""Reliability diagnostics for held-out Track probabilities."""

import numpy as np
from sklearn.metrics import (
    average_precision_score, balanced_accuracy_score, brier_score_loss,
    log_loss, roc_auc_score,
)


def reliability_bins(y, probabilities, n_bins=10):
    y, p = np.asarray(y), np.asarray(probabilities, dtype=float)
    if n_bins < 1 or not len(y) or y.shape != p.shape or p.ndim != 1:
        raise ValueError("Expected nonempty matching one-dimensional arrays and positive n_bins")
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any() or not np.isin(y, [0, 1]).all():
        raise ValueError("Expected binary labels and finite probabilities in [0, 1]")
    assignments = np.minimum((p * n_bins).astype(int), n_bins - 1)
    bins = []
    for i in range(n_bins):
        mask = assignments == i
        count = int(mask.sum())
        if count:
            confidence = float(p[mask].mean())
            frequency = float(y[mask].mean())
            bins.append({
                "lower": i / n_bins, "upper": (i + 1) / n_bins,
                "count": count, "mean_probability": confidence,
                "track_fraction": frequency, "gap": abs(confidence - frequency),
            })
    return bins


def probability_report(y, probabilities, n_bins=10):
    y, p = np.asarray(y), np.asarray(probabilities)
    bins = reliability_bins(y, p, n_bins)
    return {
        "n": len(y),
        "prevalence": float(y.mean()),
        "average_precision": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "balanced_accuracy": float(balanced_accuracy_score(y, p >= 0.5)),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "ece": sum(b["count"] * b["gap"] for b in bins) / len(y),
        "reliability_bins": bins,
    }
