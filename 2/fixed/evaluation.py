"""Validate and evaluate the fixed feature sets."""

import sys
from collections import Counter
from itertools import groupby
from pathlib import Path
from typing import NamedTuple

DATA_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(DATA_DIR))

from bayes import (
    DEFAULT_FEATURES,
    DEFAULT_THRESHOLD,
    HISTORY_DAYS,
    Metrics,
    classification_metrics,
    load_raw_data,
    outlier_probability,
    power_trend_rows,
    training,
)


FEATURE_SET_OPTIONS = {
    "power-discomfort": ("Daily electricity use\n+ discomfort index", DEFAULT_FEATURES),
    "trend": (
        "Deviation from prior 7-day mean\n+ prior 14-day standard deviation",
        ("moving_mean_residual_7d", "prior_power_volatility"),
    ),
    "discomfort": ("Discomfort index only", ("peak_discomfort_index",)),
}
PRIMARY_FEATURE_SETS = dict(FEATURE_SET_OPTIONS[option] for option in ("power-discomfort", "trend"))
RESULT_FEATURE_SETS = dict(FEATURE_SET_OPTIONS.values())
THRESHOLDS = tuple(step / 100 for step in range(1, 100))


class ExperimentResult(NamedTuple):
    training_days: int
    validation_days: int
    validation_months: int
    validation: dict[tuple[str, ...], dict[float, Metrics]]
    tuned_thresholds: dict[tuple[str, ...], float]
    models: dict[tuple[str, ...], dict]
    test_rows: list[list]
    test_labels: list[int]
    default_predictions: dict[tuple[str, ...], list[int]]
    tuned_predictions: dict[tuple[str, ...], list[int]]


def prepare_data(rows, labels, *, history=()):
    indexed_rows = list(power_trend_rows(rows, history=history))
    return [row for _, row in indexed_rows], [labels[index] for index, _ in indexed_rows]


def monthly_folds(rows, labels):
    start = 0
    for _, month in groupby(rows, key=lambda row: row[0][:7]):
        stop = start + sum(1 for _ in month)
        earlier_labels = labels[:start]
        # Both classes need at least two earlier observations to estimate variance.
        if min(earlier_labels.count(0), earlier_labels.count(1)) >= 2:
            yield start, stop
        start = stop


def tune_thresholds(rows, labels, feature_sets):
    folds = list(monthly_folds(rows, labels))
    if not folds or set(labels[folds[0][0]:]) != {0, 1}:
        raise ValueError("Forward validation needs prior power history and both classes in fit and validation")

    validation, thresholds = {}, {}
    for features in feature_sets:
        probabilities, answers = [], []
        for start, stop in folds:
            model = training(rows[:start], labels[:start], features=features)
            probabilities.extend(outlier_probability(row, model) for row in rows[start:stop])
            answers.extend(labels[start:stop])
        scores = {
            threshold: classification_metrics(answers, [int(p >= threshold) for p in probabilities])
            for threshold in THRESHOLDS
        }
        validation[features] = scores
        # Prefer the threshold closest to 0.50 when F1 scores tie.
        thresholds[features] = max(scores, key=lambda value: (scores[value].f1, -abs(value - DEFAULT_THRESHOLD)))
    return validation, thresholds, folds


def predictions_at_thresholds(probabilities, thresholds):
    return {
        features: [int(value >= thresholds[features]) for value in values]
        for features, values in probabilities.items()
    }


def test_result(labels, predictions):
    scores = classification_metrics(labels, predictions)
    counts = Counter(zip(labels, predictions))
    return scores.f1, counts[1, 1], counts[0, 1]


def run_experiment(
    feature_sets=tuple(RESULT_FEATURE_SETS.values()),
    *,
    training_file=DATA_DIR / "training.csv",
    testing_file=DATA_DIR / "testing.csv",
):
    feature_sets = tuple(feature_sets)
    raw_train_rows, raw_train_labels = load_raw_data(training_file)
    train_rows, train_labels = prepare_data(raw_train_rows, raw_train_labels)
    test_rows, test_labels = prepare_data(
        *load_raw_data(testing_file), history=raw_train_rows[-HISTORY_DAYS:],
    )
    validation, tuned_thresholds, folds = tune_thresholds(train_rows, train_labels, feature_sets)
    models = {
        features: training(train_rows, train_labels, features=features)
        for features in feature_sets
    }
    test_probabilities = {
        features: [outlier_probability(row, model) for row in test_rows]
        for features, model in models.items()
    }
    default_thresholds = dict.fromkeys(feature_sets, DEFAULT_THRESHOLD)
    return ExperimentResult(
        training_days=len(train_rows),
        validation_days=sum(stop - start for start, stop in folds),
        validation_months=len(folds),
        validation=validation,
        tuned_thresholds=tuned_thresholds,
        models=models,
        test_rows=test_rows,
        test_labels=test_labels,
        default_predictions=predictions_at_thresholds(test_probabilities, default_thresholds),
        tuned_predictions=predictions_at_thresholds(test_probabilities, tuned_thresholds),
    )
