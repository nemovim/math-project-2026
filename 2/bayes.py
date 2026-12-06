import os
import sys
import argparse
import logging
from collections import deque
from datetime import date
from itertools import chain
from math import exp, log, pi
from operator import itemgetter
from statistics import fmean, linear_regression, median, pstdev
from typing import NamedTuple


def discomfort_index(temperature_c, humidity_percent):
    """Calculate the KMA discomfort index from temperature and relative humidity."""
    temperature = 1.8 * temperature_c
    humidity_fraction = humidity_percent / 100
    return temperature - 0.55 * (1 - humidity_fraction) * (temperature - 26) + 32


# Indices in the rows returned by load_raw_data (date comes first).
POWER_COLUMN = 7
WEEK_DAYS = 7
TREND_WINDOWS = (WEEK_DAYS, 2 * WEEK_DAYS)
WINDOW_FEATURE_TYPES = ("trend_level", "trend_residual", "moving_mean", "moving_mean_residual")
COOLING_REFERENCE_C = 18.3
FEATURES = {
    "power": itemgetter(POWER_COLUMN),
    "avg_temperature": itemgetter(1),
    "max_temperature": itemgetter(2),
    "min_temperature": itemgetter(3),
    "avg_humidity": itemgetter(4),
    "max_humidity": itemgetter(5),
    "min_humidity": itemgetter(6),
    "humidity_range": lambda row: row[5] - row[6],
    "min_temperature_x_min_humidity": lambda row: row[3] * row[6],
    # The input has daily average RH, but no RH reading at the daily high.
    "peak_discomfort_index": lambda row: discomfort_index(row[2], row[4]),
    "mean_input_discomfort_index": lambda row: discomfort_index(row[1], row[4]),
    # A warm-night proxy using the 65 F cooling-degree-day reference and the daily low.
    "night_cooling_excess": lambda row: max(0.0, row[3] - COOLING_REFERENCE_C),
}
for offset, window in enumerate(TREND_WINDOWS):
    window_column = POWER_COLUMN + 1 + len(WINDOW_FEATURE_TYPES) * offset
    for index, feature_type in enumerate(WINDOW_FEATURE_TYPES):
        FEATURES[f"{feature_type}_{window}d"] = itemgetter(window_column + index)
for offset, name in enumerate(
    ("prior_power_volatility", "same_weekday_residual", "recent_median_residual", "scaled_median_residual")
):
    FEATURES[name] = itemgetter(POWER_COLUMN + 1 + len(WINDOW_FEATURE_TYPES) * len(TREND_WINDOWS) + offset)

DEFAULT_FEATURES = ("power", "peak_discomfort_index")
DEFAULT_THRESHOLD = 0.50


def power_trend_rows(instances, *, history=()):
    """Yield (row index, augmented row) for days with complete prior windows."""
    observed = deque(maxlen=max(TREND_WINDOWS))
    previous_day = None
    for index, row in enumerate(chain(history, instances), start=-len(history)):
        day = date.fromisoformat(row[0])
        if previous_day is not None:
            gap = (day - previous_day).days
            if gap <= 0:
                raise ValueError("Rows must be in ascending date order with no duplicate days")
            if gap > 1:
                observed.clear()

        power = row[POWER_COLUMN]
        if index >= 0 and len(observed) == observed.maxlen:
            past = list(observed)
            trend_features = []
            for window in TREND_WINDOWS:
                # Day 0 is today. Fit on days -window through -1 only.
                window_power = past[-window:]
                trend_level = linear_regression(range(-window, 0), window_power).intercept
                moving_mean = fmean(window_power)
                trend_features.extend((trend_level, power - trend_level, moving_mean, power - moving_mean))

            # Compare to the same weekday in the two prior weeks.
            weekday_level = fmean((past[-WEEK_DAYS], past[-2 * WEEK_DAYS]))
            recent = past[-WEEK_DAYS:]
            median_residual = power - median(recent)
            yield index, [
                *row,
                *trend_features,
                pstdev(past),
                power - weekday_level,
                median_residual,
                median_residual / max(pstdev(recent), 1.0),
            ]

        observed.append(power)
        previous_day = day


class ZeroVarianceError(ValueError):
    """One class has no variation in a feature of the unsmoothed Gaussian model."""


def training(instances, labels, *, features=DEFAULT_FEATURES, threshold=DEFAULT_THRESHOLD):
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
                raise ZeroVarianceError(f"Cannot fit a Gaussian for {name}: class {label} has zero variance")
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


def report(predictions, answers):
    metrics = classification_metrics(answers, predictions)
    for name, value in metrics._asdict().items():
        logging.info("%s: %.1f%%", name, 100 * value)


def load_raw_data(fname):
    instances = []
    labels = []
    with open(fname, "r") as f:
        f.readline()
        for line in f:
            tmp = line.strip().split(", ")
            tmp[1] = float(tmp[1])
            tmp[2] = float(tmp[2])
            tmp[3] = float(tmp[3])
            tmp[4] = float(tmp[4])
            tmp[5] = int(tmp[5])
            tmp[6] = int(tmp[6])
            tmp[7] = float(tmp[7])
            tmp[8] = int(tmp[8])
            instances.append(tmp[:-1])
            labels.append(tmp[-1])
    return instances, labels

def run(train_file, test_file):
    # training phase
    instances, labels = load_raw_data(train_file)
    logging.debug("instances: {}".format(instances))
    logging.debug("labels: {}".format(labels))
    parameters = training(instances, labels)

    # testing phase
    instances, labels = load_raw_data(test_file)
    predictions = []
    for instance in instances:
        result = predict(instance, parameters)

        if result not in [0, 1]:
            logging.error("The result must be either 0 or 1")
            sys.exit(1)

        predictions.append(result)
    
    # report
    report(predictions, labels)

def command_line_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("-t", "--training", required=True, metavar="<file path to the training dataset>", help="File path of the training dataset", default="training.csv")
    parser.add_argument("-u", "--testing", required=True, metavar="<file path to the testing dataset>", help="File path of the testing dataset", default="testing.csv")
    parser.add_argument("-l", "--log", help="Log level (DEBUG/INFO/WARNING/ERROR/CRITICAL)", type=str, default="INFO")

    args = parser.parse_args()
    return args

def main():
    args = command_line_args()
    logging.basicConfig(level=args.log)

    if not os.path.exists(args.training):
        logging.error("The training dataset does not exist: {}".format(args.training))
        sys.exit(1)

    if not os.path.exists(args.testing):
        logging.error("The testing dataset does not exist: {}".format(args.testing))
        sys.exit(1)

    run(args.training, args.testing)

if __name__ == "__main__":
    main()
