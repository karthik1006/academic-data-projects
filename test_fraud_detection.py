import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from fraud_detection import ULB_COLUMNS, evaluate, load_ulb_csv, transactions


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

    def test_ulb_csv_loader_and_evaluation(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "creditcard.csv"
            with path.open("w", newline="") as stream:
                writer = csv.writer(stream, quoting=csv.QUOTE_ALL)
                writer.writerow(ULB_COLUMNS)
                for i in range(40):
                    writer.writerow([i, *([i % 5] * 28), 2.0 * i, int(i % 5 == 0)])
            x, y = load_ulb_csv(path)
            self.assertEqual(x.shape, (40, 30))
            self.assertEqual(y.sum(), 8)
            report = evaluate(csv_path=path)
            self.assertFalse(report["synthetic"])
            self.assertEqual(report["train_rows"] + report["test_rows"], 40)

    def test_ulb_csv_rejects_wrong_schema(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "creditcard.csv"
            path.write_text("Amount,Class\n12,0\n")
            with self.assertRaisesRegex(ValueError, "ULB creditcard.csv schema"):
                load_ulb_csv(path)


if __name__ == "__main__":
    unittest.main()
