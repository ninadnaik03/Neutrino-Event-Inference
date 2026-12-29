"""Read the IceCube HESE table used by the original notebook."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold


@dataclass(frozen=True)
class Events:
    energy: np.ndarray
    drlogl: np.ndarray
    track: np.ndarray

    @property
    def features(self):
        return np.column_stack((np.log10(self.energy), self.drlogl))


def load_events(path: str | Path) -> Events:
    table = pd.read_csv(path, sep=r"\s+", comment="#")
    required = {"energy", "drlogl", "reconstruction"}
    if not required.issubset(table.columns) or table.empty:
        raise ValueError("Expected a nonempty table with energy, drlogl and reconstruction")
    energy = pd.to_numeric(table["energy"], errors="raise").to_numpy(dtype=float)
    drlogl = pd.to_numeric(table["drlogl"], errors="raise").to_numpy(dtype=float)
    labels = table["reconstruction"]
    if not labels.isin(["Track", "Shower"]).all():
        raise ValueError("reconstruction must be Track or Shower")
    if not np.isfinite(energy).all() or (energy <= 0).any():
        raise ValueError("Energy must be finite and positive")
    if not np.isfinite(drlogl).all():
        raise ValueError("drlogl must be finite")
    return Events(energy, drlogl, (labels == "Track").to_numpy(dtype=int))


def event_folds(labels, n_splits=5, seed=42):
    """Keep both topologies in each held-out fold."""
    labels = np.asarray(labels)
    if n_splits < 2 or set(np.unique(labels)) != {0, 1}:
        raise ValueError("Need at least two folds and both topology labels")
    if np.min(np.bincount(labels)) < n_splits:
        raise ValueError("Too few examples of the minority topology for requested folds")
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(splitter.split(np.zeros(len(labels)), labels))
