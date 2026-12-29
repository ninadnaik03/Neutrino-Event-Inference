"""Paired held-out detector-quality stress tests and energy-bin summaries."""

import numpy as np

from probability_metrics import probability_report


def quality_stress(X, y, fitted, scales=(0.0, 0.1, 0.25, 0.5), seed=42):
    """Perturb only held-out drlogl using outer training standard deviation.

    Use one seeded noise draw per event so comparisons across model and scale
    are paired. Models are not refitted or recalibrated on noisy events.
    """
    X, y = np.asarray(X), np.asarray(y)
    if any(not np.isfinite(s) or s < 0 for s in scales):
        raise ValueError("Noise scales must be finite and nonnegative")
    noise = np.random.default_rng(seed).normal(size=len(y))
    reports = {}
    for name, folds in fitted.items():
        level_reports = []
        for scale in scales:
            p = np.full(len(y), np.nan)
            for fold in folds:
                held = fold.test_indexes
                perturbed = X[held].copy()
                train_std = X[fold.train_indexes, 1].std()
                perturbed[:, 1] += scale * train_std * noise[held]
                p[held] = fold.model.predict_proba(perturbed[:, fold.columns])[:, 1]
            metrics = probability_report(y, p)
            level_reports.append({
                "noise_scale": float(scale),
                "average_precision": metrics["average_precision"],
                "roc_auc": metrics["roc_auc"],
                "brier": metrics["brier"],
                "balanced_accuracy": metrics["balanced_accuracy"],
            })
        reports[name] = level_reports
    return reports


def energy_summary(energy, labels, probabilities, n_bins=6):
    """Summarize held-out scores and observed Track fractions by energy quantile.

    Wilson intervals apply to observed binary labels, not the fitted model scores.
    """
    energy, y, p = map(np.asarray, (energy, labels, probabilities))
    if n_bins < 1 or energy.ndim != 1 or not len(energy) or energy.shape != y.shape or y.shape != p.shape:
        raise ValueError("Expected nonempty matching arrays and positive n_bins")
    if not np.isfinite(energy).all() or (energy <= 0).any():
        raise ValueError("Energy must be finite and positive")
    if not np.isin(y, [0, 1]).all() or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Expected binary labels and finite probabilities in [0, 1]")
    edges = np.unique(np.quantile(energy, np.linspace(0, 1, n_bins + 1)))
    if len(edges) == 1:
        edges = np.repeat(edges, 2)
    assignments = np.searchsorted(edges[1:-1], energy, side="right")
    result = []
    for i in range(len(edges) - 1):
        mask = assignments == i
        n = int(mask.sum())
        if not n:
            continue
        observed = float(y[mask].mean())
        z = 1.959963984540054
        denominator = 1 + z**2 / n
        center = (observed + z**2 / (2 * n)) / denominator
        radius = z * np.sqrt(observed * (1 - observed) / n + z**2 / (4 * n**2)) / denominator
        lower = 0.0 if observed == 0 else max(0.0, float(center - radius))
        upper = 1.0 if observed == 1 else min(1.0, float(center + radius))
        result.append({
            "energy_lower": float(edges[i]), "energy_upper": float(edges[i + 1]),
            "n": n, "mean_oof_probability": float(p[mask].mean()),
            "observed_track_fraction": observed,
            "observed_wilson_95": [lower, upper],
        })
    return result
