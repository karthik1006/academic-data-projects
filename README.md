# Academic Data Projects

Runnable portfolio reconstructions of two academic projects. This is newly
written demonstration code, not a release of the original coursework or the
original team application. Included examples are synthetic. Real card data can
be downloaded separately as described below; no card, patient, or staff data is committed.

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

### Run with Kaggle’s ULB / Worldline dataset

Download [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
from Kaggle and extract `creditcard.csv` in the project folder. Credit: the
ULB Machine Learning Group and Worldline. Follow the license listed by Kaggle.
The full CSV is about 151 MB and is not stored in Git.

```sh
python fraud_detection.py --csv creditcard.csv
```

This mode uses Time, V1–V28 and Amount as features and Class as the binary
label. The report uses a stratified random holdout, not a future-period test,
and does not reproduce scores from the original coursework.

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
