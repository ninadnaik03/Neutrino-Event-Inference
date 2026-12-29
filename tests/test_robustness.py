import unittest
import numpy as np

from probability_metrics import probability_report
from robustness import energy_summary, quality_stress
from topology_models import cross_fit


class RobustnessTests(unittest.TestCase):
    def test_zero_noise_matches_oof_and_energy_only_ignores_quality(self):
        rng = np.random.default_rng(3)
        x = rng.normal(size=(36, 2))
        y = np.tile([0, 1], 18)
        predictions, models = cross_fit(x, y, n_splits=3)
        reports = quality_stress(x, y, models, scales=(0.0, 0.5))
        for name, levels in reports.items():
            self.assertAlmostEqual(levels[0]["brier"], probability_report(y, predictions[name])["brier"])
        self.assertEqual(reports["energy_logistic"][0]["brier"], reports["energy_logistic"][1]["brier"])

    def test_energy_bins_keep_duplicates_and_all_events(self):
        energy = [10, 10, 10, 100, 100, 100]
        result = energy_summary(energy, [0, 0, 0, 1, 1, 1], [0.2] * 3 + [0.8] * 3)
        self.assertEqual(sum(b["n"] for b in result), len(energy))
        for b in result:
            low, high = b["observed_wilson_95"]
            self.assertLessEqual(low, b["observed_track_fraction"])
            self.assertGreaterEqual(high, b["observed_track_fraction"])
        self.assertEqual(len(energy_summary([10, 10], [0, 1], [0.2, 0.8])), 1)
