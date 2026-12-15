import csv
import shutil
import sqlite3
import tempfile
import unittest
from pathlib import Path

from hospital_pipeline import run

FIXTURES = Path(__file__).resolve().parent


class PipelineTests(unittest.TestCase):
    def test_loading_counts_and_normalization(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            summary = run(FIXTURES, out)
            self.assertEqual(summary, {
                "patients": {"loaded": 2, "quarantined": 2},
                "staff": {"loaded": 2, "quarantined": 1},
                "visits": {"loaded": 2, "quarantined": 3},
            })
            with sqlite3.connect(out / "hospital.sqlite") as db:
                self.assertEqual(db.execute("SELECT name FROM patients WHERE patient_id='P001'").fetchone(),
                                 ("Demo Patient A",))
                self.assertEqual(db.execute("PRAGMA foreign_key_check").fetchall(), [])
            self.assertEqual(run(FIXTURES, out), summary)

    def test_quarantine_excludes_source_values(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            run(FIXTURES, out)
            with (out / "quarantine.csv").open(newline="") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(len(rows), 6)
            self.assertEqual(set(rows[0]), {"source", "line", "reason"})
            reasons = [row["reason"] for row in rows]
            self.assertEqual(reasons.count("FOREIGN KEY constraint failed"), 2)
            self.assertIn("visit precedes patient birth date", reasons)

    def test_bad_headers_do_not_replace_previous_database(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            output = root / "output"
            run(FIXTURES, output)
            source = root / "input"
            source.mkdir()
            for name in ("staff.csv", "patients.csv", "visits.csv"):
                shutil.copy2(FIXTURES / name, source / name)
            (source / "visits.csv").write_text("wrong,header\n")
            with self.assertRaisesRegex(ValueError, "expected headers"):
                run(source, output)
            with sqlite3.connect(output / "hospital.sqlite") as db:
                self.assertEqual(db.execute("SELECT COUNT(*) FROM visits").fetchone()[0], 2)


if __name__ == "__main__":
    unittest.main()
