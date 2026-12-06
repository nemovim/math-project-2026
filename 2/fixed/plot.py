"""Regenerate the Project 2 figures and results table in plots/."""

import math
from collections import Counter
from itertools import groupby
from pathlib import Path
from statistics import NormalDist
from typing import NamedTuple

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from bayes import (
    DEFAULT_FEATURES,
    DEFAULT_THRESHOLD,
    FEATURES,
    TREND_WINDOWS,
    load_raw_data,
    outlier_probability,
    power_trend_rows,
    training,
)


DATA_DIR = Path(__file__).resolve().parent.parent
PLOT_DIR = Path(__file__).resolve().parent / "plots"
FIGURE_SIZE = (12, 4.6)
COMPARISON_FIGURE_SIZE = (12, 8.0)
TREND_FEATURES = ("moving_mean_residual_7d", "prior_power_volatility")
PRIMARY_FEATURE_SETS = {
    "Daily electricity use\n+ discomfort index": DEFAULT_FEATURES,
    "Deviation from prior 7-day mean\n+ prior 14-day standard deviation": TREND_FEATURES,
}
RESULT_FEATURE_SETS = {
    **PRIMARY_FEATURE_SETS,
    "Discomfort index only": ("peak_discomfort_index",),
}
THRESHOLDS = tuple(step / 100 for step in range(1, 100))
FEATURE_DISPLAY = {
    "power": ("Daily electricity use", (35, 535)),
    "peak_discomfort_index": ("Discomfort index", (22, 103)),
    "moving_mean_residual_7d": ("Deviation from prior 7-day mean", (-185, 210)),
    "prior_power_volatility": ("Prior 14-day standard deviation", (0, 107)),
}


class Scores(NamedTuple):
    precision: float
    recall: float
    f1: float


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


def classification_scores(labels, predictions):
    true_positives = sum(label == prediction == 1 for label, prediction in zip(labels, predictions))
    predicted_positives = sum(predictions)
    actual_positives = sum(labels)
    f1_denominator = predicted_positives + actual_positives
    return Scores(
        true_positives / predicted_positives if predicted_positives else 0.0,
        true_positives / actual_positives if actual_positives else 0.0,
        2 * true_positives / f1_denominator if f1_denominator else 0.0,
    )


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
            threshold: classification_scores(answers, [int(p >= threshold) for p in probabilities])
            for threshold in THRESHOLDS
        }
        validation[features] = scores
        # Prefer the threshold closest to 0.50 when F1 scores tie.
        thresholds[features] = max(scores, key=lambda value: (scores[value].f1, -abs(value - DEFAULT_THRESHOLD)))
    return validation, thresholds, len(folds)


def save_figure(figure, filename):
    figure.savefig(PLOT_DIR / filename, dpi=200)
    plt.close(figure)


def plot_densities(fitted_models):
    figure = plt.figure(figsize=COMPARISON_FIGURE_SIZE, layout="constrained")
    figure.suptitle("Fitted Feature Densities (2021)")
    figure.legend(
        handles=[
            Line2D([], [], color="C0", label="Normal days"),
            Line2D([], [], color="C1", label="Outlier days"),
            Patch(facecolor="0.78", alpha=0.4, label="Density overlap"),
        ],
        loc="outside lower center", ncols=3,
    )
    for panel, (name, features) in zip(figure.subfigures(2, 1), PRIMARY_FEATURE_SETS.items()):
        panel.suptitle(" ".join(name.splitlines()), fontsize=10.5)
        _, curves = fitted_models[features]
        for index, (axis, feature) in enumerate(zip(panel.subplots(1, 2), features)):
            xlabel, xlim = FEATURE_DISPLAY[feature]
            xs = np.linspace(*xlim, 1200)
            ys = {
                label: np.array([distributions[index].pdf(x) for x in xs])
                for label, distributions in curves.items()
            }
            axis.fill_between(xs, np.minimum(ys[0], ys[1]), color="0.78", alpha=0.4)
            for label, color in ((0, "C0"), (1, "C1")):
                axis.plot(xs, ys[label], color=color)
            axis.set(
                xlabel=xlabel, ylabel="Probability density", xlim=xlim,
                ylim=(0, max(values.max() for values in ys.values()) * 1.12),
            )
    save_figure(figure, "feature-densities.png")


def plot_decision_regions(
    test_rows, test_labels, fitted_models, default_predictions, tuned_thresholds, tuned_predictions,
):
    figure, axes = plt.subplots(
        2, 2, figsize=COMPARISON_FIGURE_SIZE, layout="constrained", sharex="col", sharey="col",
    )
    figure.suptitle("Outlier Decision Regions (2022 Test Data)")
    figure.legend(
        handles=[
            Line2D([], [], marker="o", linestyle="none", color="C0", label="Actual normal"),
            Line2D([], [], marker="D", linestyle="none", color="C1", label="Actual outlier"),
            Patch(facecolor="C2", alpha=0.18, label="Predicted outlier region"),
        ],
        loc="outside lower center", ncols=3,
    )
    labels = np.asarray(test_labels)
    actual_outliers = sum(test_labels)
    for column, (name, features) in zip(axes.T, PRIMARY_FEATURE_SETS.items()):
        model, curves = fitted_models[features]
        y_feature, x_feature = features
        xy = np.array([[FEATURES[x_feature](row), FEATURES[y_feature](row)] for row in test_rows])
        padding = np.ptp(xy, axis=0) * (0.06, 0.08)
        minimum, maximum = xy.min(axis=0) - padding, xy.max(axis=0) + padding
        xs = np.linspace(minimum[0], maximum[0], 420)
        ys = np.linspace(minimum[1], maximum[1], 360)
        # Each class score is its prior times the two feature densities.
        weights = {
            label: math.exp(log_prior) * np.outer(
                [curves[label][0].pdf(y) for y in ys],
                [curves[label][1].pdf(x) for x in xs],
            )
            for label, (log_prior, _) in model["classes"].items()
        }
        posterior = weights[1] / (weights[0] + weights[1])
        normal, outliers = xy[labels == 0], xy[labels == 1]
        settings = (
            (f"{name}\nDefault threshold", DEFAULT_THRESHOLD, default_predictions[features]),
            ("Tuned threshold", tuned_thresholds[features], tuned_predictions[features]),
        )
        for axis, (heading, threshold, predictions) in zip(column, settings):
            axis.contourf(xs, ys, posterior, levels=[threshold, 1.01], colors=["C2"], alpha=0.18)
            axis.contour(xs, ys, posterior, levels=[threshold], colors=["C2"], linewidths=1.15)
            axis.scatter(normal[:, 0], normal[:, 1], color="C0", alpha=0.55, s=22)
            axis.scatter(outliers[:, 0], outliers[:, 1], color="C1", marker="D", s=27)
            counts = Counter(zip(test_labels, predictions))
            axis.set_title(
                f"{heading} {threshold:.2f} | "
                f"Detected {counts[1, 1]}/{actual_outliers} | False alarms {counts[0, 1]}",
                fontsize=10.5,
            )
            axis.set_ylabel(FEATURE_DISPLAY[y_feature][0])
        column[-1].set(
            xlabel=FEATURE_DISPLAY[x_feature][0], xlim=(minimum[0], maximum[0]),
            ylim=(minimum[1], maximum[1]),
        )
    save_figure(figure, "bayesian-decision-regions.png")


def plot_thresholds(validation, thresholds, fold_count):
    figure, axes = plt.subplots(1, 2, figsize=FIGURE_SIZE, sharey=True, layout="constrained")
    for axis, (name, features) in zip(axes, PRIMARY_FEATURE_SETS.items()):
        threshold = thresholds[features]
        metrics = validation[features]
        for metric, label in (("f1", "F1"), ("precision", "Precision"), ("recall", "Recall")):
            axis.plot(THRESHOLDS, [getattr(metrics[value], metric) for value in THRESHOLDS], label=label)
        axis.axvline(
            DEFAULT_THRESHOLD, color="0.65", ls=":", lw=1,
            label=f"Default threshold ({DEFAULT_THRESHOLD:.2f})",
        )
        axis.axvline(threshold, color="0.35", ls="--", lw=1, label="Selected threshold")
        axis.scatter(threshold, metrics[threshold].f1, color="C0", zorder=3)
        axis.set_title(f"{name}\nSelected threshold {threshold:.2f}", fontsize=10.5)
        axis.set(xlim=(0, 1), ylim=(0, 1.02), xticks=[0.0, 0.25, 0.50, 0.75, 1.0])
        axis.set_xlabel("Outlier probability threshold")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=len(labels))
    axes[0].set_ylabel("Validation score")
    figure.suptitle(f"Threshold Tuning ({fold_count} Months of Forward Validation)")
    save_figure(figure, "threshold-tuning.png")


def test_result_cells(labels, predictions):
    scores = classification_scores(labels, predictions)
    counts = Counter(zip(labels, predictions))
    return f"{scores.f1:.1%}", f"{counts[1, 1]}/{sum(labels)}", str(counts[0, 1])


def plot_results_table(tuned_thresholds, test_labels, default_predictions, tuned_predictions):
    rows = []
    for name, features in RESULT_FEATURE_SETS.items():
        rows.append([
            name,
            *test_result_cells(test_labels, default_predictions[features]),
            f"{tuned_thresholds[features]:.2f}",
            *test_result_cells(test_labels, tuned_predictions[features]),
        ])

    figure, axis = plt.subplots(figsize=(12, 3.0))
    figure.subplots_adjust(left=0.035, right=0.965, bottom=0.1, top=0.82)
    figure.suptitle("Outlier Detection Results (2022 Test Data)", y=0.95)
    axis.set_axis_off()
    metrics = ["Test F1", "Detected\noutliers", "False\nalarms"]
    widths = [0.29, 0.09, 0.115, 0.10, 0.10, 0.09, 0.115, 0.10]
    group_split = sum(widths[:4])
    axis.text(
        (widths[0] + group_split) / 2, 0.91, f"Default threshold ({DEFAULT_THRESHOLD:.2f})",
        ha="center", va="center", transform=axis.transAxes,
    )
    axis.text(
        (group_split + 1) / 2, 0.91, "Validation-tuned threshold",
        ha="center", va="center", transform=axis.transAxes,
    )
    axis.vlines(group_split, 0, 1, color="0.72", linewidth=0.6, transform=axis.transAxes)
    table = axis.table(
        cellText=rows,
        colLabels=["Feature set", *metrics, "Threshold", *metrics],
        colWidths=widths,
        cellLoc="center", bbox=(0, 0, 1, 0.82), edges="horizontal",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10.5)
    for (row, column), cell in table.get_celld().items():
        cell.set_edgecolor("0.72")
        cell.set_linewidth(0.6)
        if column == 0:
            cell.PAD = 0.025
            cell.get_text().set_ha("left")
        if row == 0 or column in (1, 5):
            cell.get_text().set_weight("bold")
    save_figure(figure, "model-results.png")


def predictions_at_thresholds(probabilities, thresholds):
    return {
        features: [int(value >= thresholds[features]) for value in values]
        for features, values in probabilities.items()
    }


def main():
    raw_train_rows, raw_train_labels = load_raw_data(DATA_DIR / "training.csv")
    train_rows, train_labels = prepare_data(raw_train_rows, raw_train_labels)
    test_rows, test_labels = prepare_data(
        *load_raw_data(DATA_DIR / "testing.csv"), history=raw_train_rows[-max(TREND_WINDOWS):],
    )
    feature_sets = RESULT_FEATURE_SETS.values()
    validation, tuned_thresholds, fold_count = tune_thresholds(train_rows, train_labels, feature_sets)

    plt.style.use("default")
    PLOT_DIR.mkdir(exist_ok=True)
    models = {
        features: training(train_rows, train_labels, features=features)
        for features in feature_sets
    }
    test_probabilities = {
        features: [outlier_probability(row, model) for row in test_rows]
        for features, model in models.items()
    }
    fitted_models = {}
    for features in PRIMARY_FEATURE_SETS.values():
        model = models[features]
        curves = {
            label: tuple(NormalDist(mean, math.sqrt(variance)) for mean, variance in stats)
            for label, (_, stats) in model["classes"].items()
        }
        fitted_models[features] = model, curves
    plot_densities(fitted_models)
    plot_thresholds(validation, tuned_thresholds, fold_count)

    default_thresholds = dict.fromkeys(feature_sets, DEFAULT_THRESHOLD)
    default_predictions = predictions_at_thresholds(test_probabilities, default_thresholds)
    tuned_predictions = predictions_at_thresholds(test_probabilities, tuned_thresholds)
    plot_decision_regions(
        test_rows, test_labels, fitted_models, default_predictions, tuned_thresholds, tuned_predictions,
    )
    plot_results_table(tuned_thresholds, test_labels, default_predictions, tuned_predictions)


if __name__ == "__main__":
    main()
