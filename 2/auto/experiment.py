"""Time-ordered validation, threshold tuning and CSV output."""

import csv
import sys
from itertools import groupby
from pathlib import Path

AUTO_DIR = Path(__file__).resolve().parent
DATA_DIR = AUTO_DIR.parent
sys.path.insert(0, str(DATA_DIR))

from bayes import (
    DEFAULT_THRESHOLD, classification_metrics, outlier_probability, power_trend_rows, training,
)

RESULTS = AUTO_DIR / "results"
THRESHOLDS = tuple(step / 100 for step in range(1, 100))


def prepare_data(instances, labels, *, history=()):
    indexed_rows = list(power_trend_rows(instances, history=history))
    return [row for _, row in indexed_rows], [labels[index] for index, _ in indexed_rows]


def monthly_folds(instances, labels):
    start = 0
    for _, month in groupby(instances, key=lambda row: row[0][:7]):
        stop = start + sum(1 for _ in month)
        earlier_labels = labels[:start]
        # Estimate each class variance from at least two earlier observations.
        if min(earlier_labels.count(0), earlier_labels.count(1)) >= 2:
            yield start, stop
        start = stop


def validate_feature_set(instances, labels, features, folds):
    probabilities = []
    answers = []
    for start, stop in folds:
        model = training(instances[:start], labels[:start], features=features)
        probabilities.extend(outlier_probability(row, model) for row in instances[start:stop])
        answers.extend(labels[start:stop])
    return threshold_scores(answers, probabilities)


def threshold_scores(answers, probabilities):
    return {
        threshold: classification_metrics(answers, [int(p >= threshold) for p in probabilities])
        for threshold in THRESHOLDS
    }


def threshold_rank(threshold, metrics):
    # Prefer higher outlier F1, then the threshold closest to the usual 0.50.
    return metrics.f1, -abs(threshold - DEFAULT_THRESHOLD)


def save_records(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
