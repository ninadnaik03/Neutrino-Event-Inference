import tempfile
from pathlib import Path
import unittest
import numpy as np

from event_data import event_folds, load_events


class EventDataTests(unittest.TestCase):
    def test_input_mapping_and_log_energy(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.tab"
            path.write_text("energy drlogl reconstruction\n10 0.4 Shower\n100 0.6 Track\n")
            events = load_events(path)
            np.testing.assert_array_equal(events.track, [0, 1])
            np.testing.assert_allclose(events.features, [[1, 0.4], [2, 0.6]])
            path.write_text("energy drlogl reconstruction\n0 0.4 Shower\n")
            with self.assertRaisesRegex(ValueError, "positive"):
                load_events(path)
            path.write_text("energy drlogl reconstruction\n10 0.4 Other\n")
            with self.assertRaisesRegex(ValueError, "Track or Shower"):
                load_events(path)

    def test_each_event_held_out_once(self):
        y = np.tile([0, 1], 12)
        folds = event_folds(y, 4)
        seen = np.zeros(len(y), dtype=int)
        for fit, held in folds:
            self.assertFalse(set(fit) & set(held))
            self.assertEqual(set(y[held]), {0, 1})
            seen[held] += 1
        np.testing.assert_array_equal(seen, 1)
        with self.assertRaisesRegex(ValueError, "Too few"):
            event_folds(y, 13)
