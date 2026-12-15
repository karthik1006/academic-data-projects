import unittest

import numpy as np

from fraud_detection import evaluate, transactions


class FraudTests(unittest.TestCase):
    def test_synthetic_data_is_reproducible_and_imbalanced(self):
        x, y = transactions(6000, 42)
        x2, y2 = transactions(6000, 42)
        np.testing.assert_array_equal(x, x2)
        np.testing.assert_array_equal(y, y2)
        self.assertEqual(x.shape, (6000, 4))
        self.assertTrue(0 < y.mean() < 0.15)

    def test_holdout_report(self):
        report = evaluate(1200, 42)
        self.assertTrue(report["synthetic"])
        self.assertEqual(report["train_rows"] + report["test_rows"], 1200)
        self.assertEqual(set(report["models"]), {"logistic_regression", "random_forest"})
        for model in report["models"].values():
            self.assertEqual(sum(model["confusion_matrix"].values()), report["test_rows"])
            for metric in ("average_precision", "precision", "recall"):
                self.assertTrue(0 <= model[metric] <= 1)


if __name__ == "__main__":
    unittest.main()
