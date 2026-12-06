"""Gaussian Naïve Bayes for the four candidate features in Project 2."""

import csv
from collections import deque
from datetime import date
from itertools import chain
from math import exp, log, pi
from operator import itemgetter
from statistics import fmean, pstdev
from typing import NamedTuple


def discomfort_index(temperature_c, humidity_percent):
    """Calculate the KMA discomfort index from temperature and relative humidity."""
    temperature = 1.8 * temperature_c
    humidity_fraction = humidity_percent / 100
    return temperature - 0.55 * (1 - humidity_fraction) * (temperature - 26) + 32


POWER_COLUMN = 7
HISTORY_DAYS = 14
DEFAULT_THRESHOLD = 0.50
FEATURES = {
    "power": itemgetter(POWER_COLUMN),
    "peak_discomfort_index": lambda row: discomfort_index(row[2], row[4]),
    "moving_mean_residual_7d": itemgetter(8),
    "prior_power_volatility": itemgetter(9),
}


def power_trend_rows(instances, *, history=()):
    """Build both historical features before appending today's power."""
    observed = deque(maxlen=HISTORY_DAYS)
    previous_day = None
    for index, row in enumerate(chain(history, instances), start=-len(history)):
        day = date.fromisoformat(row[0])
        if previous_day is not None:
            gap = (day - previous_day).days
            if gap <= 0:
                raise ValueError("Dates must be unique and increasing")
            if gap > 1:
                observed.clear()
        power = row[POWER_COLUMN]
        if index >= 0 and len(observed) == HISTORY_DAYS:
            residual = power - fmean(list(observed)[-7:])
            yield index, [*row, residual, pstdev(observed)]
        observed.append(power)
        previous_day = day


def training(instances, labels, *, features=("power", "peak_discomfort_index"), threshold=DEFAULT_THRESHOLD):
    """Fit a Gaussian likelihood for each feature within each class."""
    if len(instances) != len(labels):
        raise ValueError("Training rows and labels must have the same length")
    if not 0 < threshold < 1:
        raise ValueError("The probability threshold must be between 0 and 1")

    extractors = tuple(FEATURES[name] for name in features)
    rows_by_class = {0: [], 1: []}
    for instance, label in zip(instances, labels):
        if label not in rows_by_class:
            raise ValueError("Training labels must be either 0 or 1")
        rows_by_class[label].append(tuple(extract(instance) for extract in extractors))

    classes = {}
    for label, rows in rows_by_class.items():
        if not rows:
            raise ValueError("Training requires both normal and outlier examples")

        log_prior = log(len(rows) / len(instances))
        gaussians = []
        for name, values in zip(features, zip(*rows)):
            mean = sum(values) / len(values)
            variance = sum((value - mean) ** 2 for value in values) / len(values)
            if variance == 0 or min(values) == max(values):
                raise ValueError(f"Cannot fit a Gaussian for {name}: class {label} has zero variance")
            gaussians.append((mean, variance))
        classes[label] = (log_prior, gaussians)

    return {"extractors": extractors, "classes": classes, "threshold": threshold}


def outlier_probability(instance, parameters):
    """Return P(label=1 | features) under the fitted model."""
    values = [extract(instance) for extract in parameters["extractors"]]
    log_joints = {}
    for label, (log_prior, gaussians) in parameters["classes"].items():
        # Given the class, treat the features as independent and add log densities.
        log_likelihood = sum(
            -0.5 * (log(2 * pi * variance) + (value - mean) ** 2 / variance)
            for value, (mean, variance) in zip(values, gaussians)
        )
        log_joints[label] = log_prior + log_likelihood

    # Bayes' rule divides the outlier joint density by the sum for both classes.
    # Shift both logs by the same amount before exponentiating to avoid underflow.
    largest = max(log_joints.values())
    normal = exp(log_joints[0] - largest)
    outlier = exp(log_joints[1] - largest)
    return outlier / (normal + outlier)


def predict(instance, parameters):
    return int(outlier_probability(instance, parameters) >= parameters["threshold"])


class Metrics(NamedTuple):
    accuracy: float
    precision: float
    recall: float
    f1: float


def classification_metrics(labels, predictions):
    if len(labels) != len(predictions):
        raise ValueError("Labels and predictions must have the same length")
    if not labels:
        raise ValueError("No observations to evaluate")
    true_positives = sum(label == prediction == 1 for label, prediction in zip(labels, predictions))
    predicted_positives = sum(predictions)
    actual_positives = sum(labels)
    f1_denominator = predicted_positives + actual_positives
    correct = sum(label == prediction for label, prediction in zip(labels, predictions))
    return Metrics(
        correct / len(labels),
        true_positives / predicted_positives if predicted_positives else 0.0,
        true_positives / actual_positives if actual_positives else 0.0,
        2 * true_positives / f1_denominator if f1_denominator else 0.0,
    )


def load_raw_data(fname):
    instances, labels = [], []
    with open(fname, newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f, skipinitialspace=True)
        next(reader)
        for row in reader:
            if len(row) != 9 or row[8].strip() not in ("0", "1"):
                raise ValueError(f"Invalid data on line {reader.line_num} of {fname}")
            instances.append([row[0], *map(float, row[1:8])])
            labels.append(int(row[8]))
    return instances, labels


if __name__ == "__main__":
    # Keep the course command line (-t training.csv -u testing.csv).
    from f1_auto import main
    main()
