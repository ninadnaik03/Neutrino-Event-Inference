import unittest
import numpy as np

from topology_models import cross_fit


class CrossFitTests(unittest.TestCase):
    def test_oof_probabilities_match_their_held_out_models(self):
        rng = np.random.default_rng(4)
        x = rng.normal(size=(48, 2))
        y = np.tile([0, 1], 24)
        x[:, 1] += y
        predictions, models = cross_fit(x, y, n_splits=3)
        self.assertEqual(len(predictions), 4)
        for name, folds in models.items():
            seen = np.zeros(len(y), dtype=int)
            for fold in folds:
                self.assertFalse(set(fold.train_indexes) & set(fold.test_indexes))
                seen[fold.test_indexes] += 1
                expected = fold.model.predict_proba(x[fold.test_indexes][:, fold.columns])[:, 1]
                np.testing.assert_allclose(predictions[name][fold.test_indexes], expected)
            np.testing.assert_array_equal(seen, 1)
            self.assertTrue(np.isfinite(predictions[name]).all())
