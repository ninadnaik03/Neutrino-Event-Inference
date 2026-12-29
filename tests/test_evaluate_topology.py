import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from evaluate_topology import run


class EvaluationTests(unittest.TestCase):
    def test_synthetic_event_table_end_to_end(self):
        rng = np.random.default_rng(11)
        n = 48
        labels = np.tile([0, 1], n // 2)
        table = pd.DataFrame({
            "energy": rng.lognormal(3, 1, n),
            "drlogl": rng.normal(size=n) + labels,
            "reconstruction": np.where(labels == 1, "Track", "Shower"),
        })
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.tab"
            table.to_csv(path, sep=" ", index=False)
            report = run(path, n_splits=3)
        self.assertEqual(report["n_events"], n)
        self.assertEqual(len(report["models"]), 4)
        json.dumps(report, allow_nan=False)
        for model in report["models"].values():
            self.assertEqual(sum(b["n"] for b in model["energy_summary"]), n)
