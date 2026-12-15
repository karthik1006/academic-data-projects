"""Compare fraud classifiers on synthetic or Kaggle ULB transactions."""

import argparse
import csv
import json

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def transactions(rows, seed):
    rng = np.random.default_rng(seed)
    amount = rng.lognormal(3.8, 1.0, rows)
    night = rng.binomial(1, 0.22, rows)
    attempts = rng.poisson(0.7, rows)
    new_device = rng.binomial(1, 0.12, rows)
    score = -5 + 0.28 * np.log1p(amount) + 0.6 * night + 0.48 * attempts + new_device
    y = rng.binomial(1, 1 / (1 + np.exp(-score)))
    return np.column_stack([amount, night, attempts, new_device]), y


ULB_COLUMNS = ("Time", *(f"V{i}" for i in range(1, 29)), "Amount", "Class")


def load_ulb_csv(path):
    """Load the Kaggle ULB schema; reject missing fields and nonbinary labels."""
    with open(path, newline="", encoding="utf-8-sig") as source:
        header = next(csv.reader(source), [])
    missing = set(ULB_COLUMNS).difference(header)
    if missing or len(set(header)) != len(header):
        raise ValueError("Expected the ULB creditcard.csv schema (Time, V1–V28, Amount, Class).")
    data = np.loadtxt(path, delimiter=",", skiprows=1, usecols=[header.index(k) for k in ULB_COLUMNS],
                      ndmin=2, encoding="utf-8-sig", quotechar=chr(34))
    if not np.isfinite(data).all():
        raise ValueError("Transactions must contain only finite numeric values.")
    labels = data[:, -1]
    if not np.isin(labels, [0, 1]).all() or len(labels) < 8 or min(
        np.count_nonzero(labels == 0), np.count_nonzero(labels == 1)
    ) < 4:
        raise ValueError("Expected binary Class values and at least four rows per class.")
    return data[:, :-1], labels.astype(int)


def evaluate(rows=6000, seed=42, csv_path=None):
    if csv_path is None:
        if rows < 500:
            raise ValueError("Use at least 500 rows for a holdout with positive examples.")
        x, y = transactions(rows, seed)
    else:
        x, y = load_ulb_csv(csv_path)
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.25, stratify=y, random_state=seed
    )
    models = {
        "logistic_regression": make_pipeline(
            StandardScaler(), LogisticRegression(class_weight="balanced", random_state=seed)
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=100, min_samples_leaf=5, class_weight="balanced", random_state=seed
        ),
    }
    report = {
        "synthetic": csv_path is None, "seed": seed, "train_rows": len(y_train),
        "test_rows": len(y_test), "test_fraud_prevalence": float(y_test.mean()),
        "threshold": 0.5, "models": {},
    }
    for name, model in models.items():
        model.fit(x_train, y_train)
        probabilities = model.predict_proba(x_test)[:, 1]
        predicted = probabilities >= report["threshold"]
        tn, fp, fn, tp = confusion_matrix(y_test, predicted, labels=[0, 1]).ravel()
        report["models"][name] = {
            "average_precision": float(average_precision_score(y_test, probabilities)),
            "precision": float(precision_score(y_test, predicted, zero_division=0)),
            "recall": float(recall_score(y_test, predicted, zero_division=0)),
            "confusion_matrix": dict(zip(("tn", "fp", "fn", "tp"), map(int, (tn, fp, fn, tp)))),
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=6000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--csv", help="Path to the Kaggle ULB creditcard.csv file")
    args = parser.parse_args()
    if args.rows < 500 or not 0 <= args.seed < 2**32:
        parser.error("rows must be >= 500 and seed must be a 32-bit unsigned integer")
    try:
        print(json.dumps(evaluate(args.rows, args.seed, csv_path=args.csv), indent=2))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
