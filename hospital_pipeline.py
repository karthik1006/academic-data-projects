"""Load synthetic hospital records into a constrained SQLite database."""
import argparse
import csv
import json
import re
import sqlite3
from datetime import date
from pathlib import Path

HEADERS = {
    "patients": ("patient_id", "name", "birth_date"),
    "staff": ("staff_id", "name", "role"),
    "visits": ("visit_id", "patient_id", "staff_id", "visit_date"),
}
SCHEMA = """
CREATE TABLE IF NOT EXISTS patients (
 patient_id TEXT PRIMARY KEY NOT NULL, name TEXT NOT NULL, birth_date TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS staff (
 staff_id TEXT PRIMARY KEY NOT NULL, name TEXT NOT NULL,
 role TEXT NOT NULL CHECK (role IN ('nurse', 'physician', 'technician'))
);
CREATE TABLE IF NOT EXISTS visits (
 visit_id TEXT PRIMARY KEY NOT NULL,
 patient_id TEXT NOT NULL REFERENCES patients(patient_id),
 staff_id TEXT NOT NULL REFERENCES staff(staff_id),
 visit_date TEXT NOT NULL
);
"""


def clean_id(raw, prefix):
    value = raw.strip().upper()
    if not re.fullmatch(prefix + r"[0-9]{3}", value):
        raise ValueError(f"invalid {prefix} identifier")
    return value


def clean_name(raw):
    value = " ".join(raw.split())
    if not 1 <= len(value) <= 80:
        raise ValueError("invalid name length")
    return value


def clean_date(raw):
    value = raw.strip()
    if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value):
        raise ValueError("date must use YYYY-MM-DD")
    return date.fromisoformat(value).isoformat()


def clean(table, row):
    if None in row or any(value is None for value in row.values()):
        raise ValueError("incorrect number of fields")
    if table == "patients":
        return clean_id(row["patient_id"], "P"), clean_name(row["name"]), clean_date(row["birth_date"])
    if table == "staff":
        role = row["role"].strip().casefold()
        if role not in {"nurse", "physician", "technician"}:
            raise ValueError("unknown staff role")
        return clean_id(row["staff_id"], "S"), clean_name(row["name"]), role
    return (clean_id(row["visit_id"], "V"), clean_id(row["patient_id"], "P"),
            clean_id(row["staff_id"], "S"), clean_date(row["visit_date"]))


def run(input_dir, output_dir):
    """Replace the output snapshot atomically in SQLite; return an audit summary."""
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    rejected = []
    connection = sqlite3.connect(output_dir / "hospital.sqlite")
    try:
        connection.execute("PRAGMA foreign_keys = ON")
        connection.executescript(SCHEMA)
        with connection:
            for table in reversed(HEADERS):
                connection.execute(f"DELETE FROM {table}")
            for table, fields in HEADERS.items():
                accepted = skipped = 0
                with (input_dir / f"{table}.csv").open(encoding="utf-8", newline="") as file:
                    rows = csv.DictReader(file, strict=True)
                    if tuple(rows.fieldnames or ()) != fields:
                        raise ValueError(f"{table}.csv does not have the expected headers")
                    for raw in rows:
                        try:
                            values = clean(table, raw)
                            if table == "visits":
                                birth = connection.execute(
                                    "SELECT birth_date FROM patients WHERE patient_id = ?", (values[1],)
                                ).fetchone()
                                if birth and values[3] < birth[0]:
                                    raise ValueError("visit precedes patient birth date")
                            placeholders = ",".join("?" for _ in fields)
                            connection.execute(f"INSERT INTO {table} VALUES ({placeholders})", values)
                            accepted += 1
                        except (ValueError, sqlite3.IntegrityError) as error:
                            skipped += 1
                            rejected.append({"source": table + ".csv", "line": rows.line_num, "reason": str(error)})
                summary[table] = {"loaded": accepted, "quarantined": skipped}
    finally:
        connection.close()
    with (output_dir / "quarantine.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["source", "line", "reason"])
        writer.writeheader()
        writer.writerows(rejected)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output-dir", type=Path, required=True, help="dedicated demo output directory")
    args = parser.parse_args()
    print(json.dumps(run(args.input_dir, args.output_dir), indent=2))


if __name__ == "__main__":
    main()
