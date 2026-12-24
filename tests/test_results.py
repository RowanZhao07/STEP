"""CPU-only checks for the released three-model comparison."""

import unittest

import numpy as np
from step.metrics import confusion, histogram
from step.presets import FILES, MODELS
from tools.compare import compare
from tools.verify import verify


class ReleaseTests(unittest.TestCase):
    def test_boundary_breakdown(self):
        rows = compare()
        base = rows["psp4"]
        self.assertEqual((base["valid_pixels"], base["boundary_pixels"]), (560758523, 7117096))
        self.assertEqual(base["boundary_errors"], 1524356)
        for name, errors, improved, reduction, share, native in (
            ("query4", 1132051, 1269, 25.74, 71.08, 88.03),
            ("no_coord4", 1136169, 1271, 25.47, 59.45, 88.09),
        ):
            with self.subTest(model=name):
                row = rows[name]
                self.assertEqual(row["boundary_errors"], errors)
                self.assertEqual(row["improved_classes"], 21)
                self.assertEqual((row["improved_images"], row["eligible_images"]), (improved, 1435))
                self.assertEqual(round(row["boundary_reduction_pct"], 2), reduction)
                self.assertEqual(round(row["boundary_share_of_net_pct"], 2), share)
                self.assertEqual(round(row["native_miou"], 2), native)

    def test_void_pixels(self):
        truth = np.array([0, 1, 255, 20], dtype=np.uint8)
        pred = np.array([0, 3, 8, 20], dtype=np.uint8)
        cm = confusion(truth, pred)
        self.assertEqual(cm.sum(), 3)
        self.assertEqual(cm[1, 3], 1)
        np.testing.assert_array_equal(cm, histogram(truth, pred))

    def test_scores(self):
        self.assertEqual(set(MODELS), set(FILES))
        scores = verify()
        actual = {key: tuple(round(x, 2) for x in pair) for key, pair in scores.items()}
        self.assertEqual(
            actual, {"psp4": (87.58, 62.80), "query4": (88.16, 70.35), "no_coord4": (88.21, 70.29)}
        )


if __name__ == "__main__":
    unittest.main()
