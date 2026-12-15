# Academic Data Projects

Runnable portfolio reconstructions of two academic projects. This is newly
written demonstration code, not a release of the original coursework or the
original team application. All examples are synthetic; no real card, patient,
or staff data is included.

## Credit Card Fraud Detection

[Python source](fraud_detection.py) · [Tests](test_fraud_detection.py)

Generate an imbalanced synthetic transaction dataset, split it into stratified
training and holdout sets, and compare logistic regression and random forest.
The CLI reports average precision, precision, recall, and confusion counts.
Scores are for synthetic data only and are not original project results or
evidence of production performance.

```sh
python -m pip install -r requirements.txt
python fraud_detection.py --rows 1200 --seed 42
```

## Hospital Management System: Data Integration

[Python source](hospital_pipeline.py) · [Tests](test_hospital_pipeline.py) ·
[Synthetic patients](patients.csv) · [Synthetic staff](staff.csv) ·
[Synthetic visits](visits.csv)

Clean and validate records, quarantine invalid or unlinked rows, and load the
accepted records into SQLite. This demo reconstructs the data preparation
portion of the team project, not the full hospital application. The command
writes a SQLite database, rejected-row CSV, and quality summary.

```sh
python hospital_pipeline.py --output-dir build/hospital
```

Python 3.10+; the hospital pipeline uses only the standard library.
After installing the fraud dependencies, run both test suites with:

```sh
python -m unittest discover -v
```
