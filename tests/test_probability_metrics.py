import unittest

from probability_metrics import probability_report, reliability_bins


class ProbabilityTests(unittest.TestCase):
    def test_perfect_and_overconfident_predictions(self):
        labels = [0, 0, 1, 1]
        perfect = probability_report(labels, [0, 0, 1, 1])
        self.assertEqual(perfect["ece"], 0)
        self.assertEqual(perfect["brier"], 0)
        wrong = probability_report(labels, [1, 1, 0, 0])
        self.assertEqual(wrong["ece"], 1)
        self.assertEqual(wrong["brier"], 1)
        self.assertEqual(sum(b["count"] for b in perfect["reliability_bins"]), 4)
        with self.assertRaises(ValueError):
            reliability_bins(labels, [0, 0, 1, 1.1])
