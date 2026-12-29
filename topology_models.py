"""Cross-fitted topology probabilities, including an inner calibration loop."""

from dataclasses import dataclass

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from event_data import event_folds


@dataclass(frozen=True)
class FoldModel:
    train_indexes: np.ndarray
    test_indexes: np.ndarray
    model: object
    columns: tuple[int, ...]


def model_candidates(seed, inner_splits):
    forest = RandomForestClassifier(
        n_estimators=200, min_samples_leaf=2, class_weight="balanced",
        random_state=seed, n_jobs=1,
    )
    calibrator = CalibratedClassifierCV(
        estimator=forest, method="sigmoid", ensemble=False,
        cv=StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=seed),
    )
    return {
        "energy_logistic": (make_pipeline(StandardScaler(), LogisticRegression()), (0,)),
        "full_logistic": (make_pipeline(StandardScaler(), LogisticRegression()), (0, 1)),
        "forest": (forest, (0, 1)),
        "calibrated_forest": (calibrator, (0, 1)),
    }


def cross_fit(X, y, n_splits=5, seed=42):
    """Fit each model only on outer training rows and predict its held-out rows.

    Calibrated forest uses inner out-of-fold predictions, also restricted to the
    outer training partition. Returns fitted fold models for paired interventions.
    """
    X, y = np.asarray(X), np.asarray(y)
    predictions, fitted = {}, {}
    for fold, (fit, held) in enumerate(event_folds(y, n_splits, seed)):
        inner_splits = min(3, int(np.min(np.bincount(y[fit]))))
        if inner_splits < 2:
            raise ValueError("Too few training examples for inner calibration")
        for name, (model, columns) in model_candidates(seed + fold, inner_splits).items():
            if name not in predictions:
                predictions[name] = np.full(len(y), np.nan)
                fitted[name] = []
            model.fit(X[fit][:, columns], y[fit])
            predictions[name][held] = model.predict_proba(X[held][:, columns])[:, 1]
            fitted[name].append(FoldModel(fit, held, model, columns))
    return predictions, fitted
