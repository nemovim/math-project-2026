"""Compare two interpretable feature sets and tune Gaussian Naive Bayes in date order."""

import argparse
import csv
from dataclasses import dataclass
from itertools import combinations, groupby, product
from pathlib import Path
from statistics import StatisticsError, correlation

from auto_features import CandidateHistory, feature_evidence, screen_features, update_candidate_history
from bayes import (
    DEFAULT_FEATURES,
    DEFAULT_THRESHOLD,
    FEATURES,
    TREND_WINDOWS,
    classification_metrics,
    load_raw_data,
    outlier_probability,
    power_trend_rows,
    training,
)


PRIMARY_FEATURE_SETS = {
    "Discomfort index": DEFAULT_FEATURES,
    "Time-series trend": ("moving_mean_residual_7d", "prior_power_volatility"),
}
DISCOMFORT_FEATURES = ("peak_discomfort_index", "mean_input_discomfort_index")
DEVIATION_FEATURES = (
    "same_weekday_residual",
    "recent_median_residual",
    "scaled_median_residual",
    *(f"{kind}_{days}d" for days in TREND_WINDOWS for kind in ("trend_residual", "moving_mean_residual")),
)
RECENT_LEVEL_FEATURES = tuple(
    f"{kind}_{days}d" for days in TREND_WINDOWS for kind in ("trend_level", "moving_mean")
)
# Each tuple is one role. Alternatives for the same role are tested separately.
AUTO_FEATURE_GROUPS = {
    "Discomfort index": {
        "required": (("power",), DISCOMFORT_FEATURES),
        "optional": (
            ("min_temperature", "night_cooling_excess"),
            ("min_humidity", "humidity_range"),
            ("prior_power_volatility",),
        ),
    },
    "Time-series trend": {
        "required": (DEVIATION_FEATURES,),
        "optional": (RECENT_LEVEL_FEATURES, ("prior_power_volatility",), DISCOMFORT_FEATURES),
    },
}
ROLE_NAMES = {
    "Discomfort index": ("observed demand", "heat and humidity", "night heat", "moisture", "variability"),
    "Time-series trend": ("deviation from baseline", "recent demand level", "variability", "heat and humidity"),
}
FEATURE_REASONS = {
    "Discomfort index": (
        "Daily electricity use records the observed demand. The discomfort index combines "
        "the daily high temperature and mean relative humidity as a proxy for cooling demand. "
        "Together they distinguish high use under different weather conditions."
    ),
    "Time-series trend": (
        "Subtract the preceding 7-day mean from today's electricity use to measure departure "
        "from the recent demand level. The preceding 14-day standard deviation measures "
        "how much electricity use was already fluctuating."
    ),
}
THRESHOLDS = tuple(step / 100 for step in range(1, 100))
DATA_DIR = Path(__file__).resolve().parent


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


def feature_set_name(features):
    return " + ".join(name.replace("_", " ") for name in features)


def generate_feature_sets(required, optional):
    """Generate two- and three-feature candidates with one feature per selected role."""
    minimum_optional = max(0, 2 - len(required))
    maximum_optional = 3 - len(required)
    for count in range(minimum_optional, maximum_optional + 1):
        for extra_groups in combinations(optional, count):
            yield from product(*required, *extra_groups)


def select_features(candidates, validation, best_thresholds):
    def rank(features):
        threshold = best_thresholds[features]
        return validation[features][threshold].f1, -len(features), -abs(threshold - DEFAULT_THRESHOLD)

    return max(candidates, key=rank)


@dataclass
class ScreenedResult:
    final_path: tuple
    size: int
    thresholds: dict
    curves: dict
    trace: list


def validate_screened(rows, labels, folds, family, *, filter_candidates=False):
    """In each fold, select on earlier days, then predict the entire next month."""
    groups = AUTO_FEATURE_GROUPS[family]
    roles = groups["required"] + groups["optional"]
    history = {name: CandidateHistory() for group in roles for name in group} if filter_candidates else None
    probabilities = {2: [], 3: []}
    answers = []
    trace = []

    def select_on(fit_rows, fit_labels, period):
        path, decisions = screen_features(fit_rows, fit_labels, **groups,
                                         role_names=ROLE_NAMES[family], history=history)
        fallback = len(path) < 2
        metadata = dict(family=family, evaluate_on=period, fit_through=fit_rows[-1][0],
                        n_normal=fit_labels.count(0), n_outlier=fit_labels.count(1),
                        used_primary_fallback=fallback)
        trace.extend({**metadata, **decision} for decision in decisions)
        return PRIMARY_FEATURE_SETS[family] if fallback else path

    for start, stop in folds:
        fit_rows, fit_labels = rows[:start], labels[:start]
        next_rows, next_labels = rows[start:stop], labels[start:stop]
        path = select_on(fit_rows, fit_labels, rows[start][0][:7])
        cached = {}
        for size in probabilities:
            features = path[:size]
            if features not in cached:
                model = training(fit_rows, fit_labels, features=features)
                cached[features] = [outlier_probability(row, model) for row in next_rows]
            probabilities[size].extend(cached[features])
        answers.extend(next_labels)
        # This month's labels become evidence only for later selections.
        if filter_candidates:
            update_candidate_history(history, fit_rows, fit_labels, next_rows, next_labels)

    final_path = select_on(rows, labels, "final_refit")
    curves = {
        size: threshold_scores(answers, values)
        for size, values in probabilities.items() if size <= len(final_path)
    }
    thresholds = {
        size: max(curve, key=lambda t: threshold_rank(t, curve[t])) for size, curve in curves.items()
    }
    size = max(curves, key=lambda n: (curves[n][thresholds[n]].f1, -n))
    for row in trace:
        row["used_for_chosen_size"] = (row["decision"] == "selected_at_step" and
                                      row["step"] <= size and not row["used_primary_fallback"])
    return ScreenedResult(final_path, size, thresholds, curves, trace)


def write_auto_trace(path, screened):
    records = [row for result in screened.values() for row in result.trace]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


def report_feature_correlations(rows, labels, features):
    added = features[-1]
    rows_by_class = {
        label: [row for row, answer in zip(rows, labels) if answer == label]
        for label in (0, 1)
    }
    for name in features:
        item = feature_evidence(tuple(rows_by_class.values()), name)
        if item.density_overlap is not None:
            print(f"  {name} fit-density overlap: {item.density_overlap:.1%}")
    print(f"  Training Pearson r for {feature_set_name((added,))}:")
    for existing in features[:-1]:
        values = []
        for class_rows in rows_by_class.values():
            try:
                r = correlation(
                    [FEATURES[added](row) for row in class_rows],
                    [FEATURES[existing](row) for row in class_rows],
                )
                values.append(f"{r:+.2f}")
            except StatisticsError:
                values.append("undefined")
        print(f"    vs {feature_set_name((existing,))}: normal {values[0]}, outlier {values[1]}")


def save_plot(path, validation, best_thresholds, fold_count, plt, screened, filter_candidates=False):
    figure, axes = plt.subplots(
        2 if screened else 1, len(PRIMARY_FEATURE_SETS), figsize=(11, 7.4 if screened else 4.6),
        sharey=True, squeeze=False, layout="constrained"
    )
    colors = {"f1": "#243b80", "precision": "#087e73", "recall": "#b75126"}
    legend = {}
    plot_titles = {
        "Discomfort index": "Daily electricity use + discomfort index",
        "Time-series trend": "7-day mean deviation + 14-day standard deviation",
    }
    for axis, (description, features) in zip(axes[0], PRIMARY_FEATURE_SETS.items()):
        threshold = best_thresholds[features]
        metrics = validation[features]
        for metric in ("f1", "precision", "recall"):
            axis.plot(
                THRESHOLDS, [getattr(metrics[t], metric) for t in THRESHOLDS],
                color=colors[metric], lw=2.5 if metric == "f1" else 1.6,
                label="F1" if metric == "f1" else metric.capitalize(),
            )
        axis.axvline(DEFAULT_THRESHOLD, color="#68717c", ls=":", lw=1.4, label="Default threshold (0.50)")
        axis.axvline(threshold, color=colors["f1"], ls="--", lw=1, label="Selected threshold")
        axis.scatter(threshold, metrics[threshold].f1, color=colors["f1"], zorder=3)
        axis.scatter(DEFAULT_THRESHOLD, metrics[DEFAULT_THRESHOLD].f1, facecolor="white",
                     edgecolor=colors["f1"], zorder=3)
        axis.set_title(
            f"{plot_titles[description]}\n"
            f"F1 at {DEFAULT_THRESHOLD:.2f}: {metrics[DEFAULT_THRESHOLD].f1:.1%}"
            f"    |    F1 at {threshold:.2f}: {metrics[threshold].f1:.1%}",
            fontsize=10,
        )
        axis.set(xlim=(0, 1), ylim=(0, 1.02), xticks=[0.0, 0.25, 0.50, 0.75, 1.0])
        axis.set_xlabel("Outlier posterior probability threshold")
        axis.grid(axis="y", alpha=0.2)
        handles, labels = axis.get_legend_handles_labels()
        legend.update(zip(labels, handles))
    method = "AP filter + guided selection" if filter_candidates else "Guided selection"
    for axis, (family, result) in zip(axes[-1], screened.items()):
        for size, curve in result.curves.items():
            axis.plot(THRESHOLDS, [curve[t].f1 for t in THRESHOLDS], lw=2,
                      color="#243b80" if size == 2 else "#087e73", label=f"Up to {size} features")
        size = result.size
        t = result.thresholds[size]
        axis.scatter(t, result.curves[size][t].f1, marker="*", s=85, color="#b75126", zorder=3)
        axis.axvline(DEFAULT_THRESHOLD, color="#68717c", ls=":", lw=1)
        axis.set(xlim=(0, 1), xlabel="Outlier posterior probability threshold",
                 title=f"{method} · {family}\n{size} features at {t:.2f} · F1 {result.curves[size][t].f1:.1%}")
        axis.legend(frameon=False, loc="upper right", fontsize=8)
        axis.grid(axis="y", alpha=0.2)
    if screened:
        axes[1, 0].set_ylabel("Validation F1")
    figure.legend(
        list(legend.values()), list(legend), loc="outside lower center",
        ncols=len(legend), frameon=False, fontsize=9,
    )
    axes[0, 0].set_ylabel("Validation score")
    figure.suptitle(f"Threshold tuning over {fold_count} monthly validation folds", fontsize=14)
    figure.savefig(path, dpi=170, facecolor="white")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-t", "--training", type=Path, default=DATA_DIR / "training.csv")
    parser.add_argument("-u", "--testing", type=Path, default=DATA_DIR / "testing.csv")
    parser.add_argument("--validation-only", action="store_true", help="Tune on training data only")
    search = parser.add_mutually_exclusive_group()
    search.add_argument("--auto-features", action="store_true", help="Screen features on preceding training days")
    search.add_argument("--exhaustive-features", action="store_true", help="Run the original exhaustive comparison")
    parser.add_argument("--filter-candidates", action="store_true", help="Pre-screen single features on earlier validation months")
    parser.add_argument("--auto-trace", type=Path, metavar="CSV", help="Save screening evidence for every step")
    parser.add_argument("--plot", type=Path, metavar="PNG", help="Save the threshold plot (requires Matplotlib)")
    args = parser.parse_args()

    if args.filter_candidates and not args.auto_features:
        parser.error("--filter-candidates requires --auto-features")
    if args.auto_trace:
        if not args.auto_features or args.auto_trace.suffix.lower() != ".csv":
            parser.error("--auto-trace requires --auto-features and a .csv path")
        if args.auto_trace.resolve() in (args.training.resolve(), args.testing.resolve()):
            parser.error("Choose a trace output distinct from the input datasets")

    if args.plot:
        if args.plot.suffix.lower() != ".png":
            parser.error("--plot requires a .png output path")
        try:
            import matplotlib
            matplotlib.use("Agg")
            from matplotlib import pyplot as plt
        except ModuleNotFoundError as error:
            if error.name != "matplotlib":
                raise
            parser.error("--plot requires Matplotlib (python -m pip install matplotlib)")

    raw_train_rows, raw_train_labels = load_raw_data(args.training)
    history = raw_train_rows[-max(TREND_WINDOWS):]
    try:
        train_rows, train_labels = prepare_data(raw_train_rows, raw_train_labels)
    except ValueError as error:
        parser.error(f"Training data: {error}")
    folds = list(monthly_folds(train_rows, train_labels))
    if not folds or set(train_labels[folds[0][0]:]) != {0, 1}:
        parser.error("Forward validation needs prior power history and both classes in fit and validation")

    feature_sets = {family: [features] for family, features in PRIMARY_FEATURE_SETS.items()}
    if args.exhaustive_features:
        for family, groups in AUTO_FEATURE_GROUPS.items():
            feature_sets[family] = list(generate_feature_sets(**groups))
    try:
        screened = {family: validate_screened(train_rows, train_labels, folds, family, filter_candidates=args.filter_candidates)
                    for family in PRIMARY_FEATURE_SETS} if args.auto_features else {}
        validation = {
            features: validate_feature_set(train_rows, train_labels, features, folds)
            for candidates in feature_sets.values()
            for features in candidates
        }
    except ValueError as error:
        parser.error(str(error))
    best_thresholds = {
        features: max(scores, key=lambda threshold: threshold_rank(threshold, scores[threshold]))
        for features, scores in validation.items()
    }
    print(f"Tuned {len(THRESHOLDS)} decision thresholds.")
    print(
        f"Validated on {len(folds)} subsequent months starting {train_rows[folds[0][0]][0]} "
        f"({len(train_rows) - folds[0][0]} days)."
    )
    if args.filter_candidates:
        print("Candidate filter: beat anomaly prevalence in a majority of informative past months "
              "and by outlier-weighted mean AP. Warm-up admits fit-capable candidates provisionally.")
    if screened:
        print("Guided selection: squared Gaussian Hellinger distance x (1 - max within-class r squared).")
        print("Validation F1 scores the selection rule: every month uses features chosen on earlier days.")
    auto_selections = {}
    for family, features in PRIMARY_FEATURE_SETS.items():
        threshold = best_thresholds[features]
        scores = validation[features]
        score = scores[threshold]
        print(f"\n{family}")
        print(f"  Primary features: {feature_set_name(features)}")
        print(f"  {FEATURE_REASONS[family]}")
        print(f"  Default threshold {DEFAULT_THRESHOLD:.2f} | F1 {scores[DEFAULT_THRESHOLD].f1:.1%}")
        print(
            f"  Chosen threshold {threshold:.2f} | "
            f"F1 {score.f1:.1%} | precision {score.precision:.1%} | recall {score.recall:.1%}"
        )
        report_feature_correlations(train_rows, train_labels, features)

        if family in screened:
            result = screened[family]
            size = result.size
            selected = result.final_path[:size]
            auto_selections[family] = (selected, result.thresholds[size])
            for n, curve in result.curves.items():
                t = result.thresholds[n]
                print(f"  Guided up-to-{n}-feature rule | threshold {t:.2f} | validation F1 {curve[t].f1:.1%}")
            pool = [r for r in result.trace if r["evaluate_on"] == "final_refit" and r["step"] == 0]
            kept = sum(r["decision"] in ("passed", "warmup", "unfiltered") for r in pool)
            print(f"  Final candidate pool: {kept}/{len(pool)} eligible.")
            fallback_periods = sorted({r["evaluate_on"] for r in result.trace if r["used_primary_fallback"]})
            if fallback_periods:
                print(f"  Fixed primary used when no eligible pair satisfied the required roles: {', '.join(fallback_periods)}")
            print(f"  Guided final fit ({size} features): {feature_set_name(selected)}")
            for row in result.trace:
                if row["evaluate_on"] == "final_refit" and row["used_for_chosen_size"]:
                    print(f"    {row['feature']}: density overlap {row['density_overlap']:.1%}, separation {row['separation']:.3f}, "
                          f"max |r| {row['max_abs_r']:.3f}, score {row['score']:.3f}")
        if args.exhaustive_features:
            auto = select_features(feature_sets[family], validation, best_thresholds)
            auto_selections[family] = (auto, best_thresholds[auto])
            threshold = best_thresholds[auto]
            print(
                f"  Automatic search ({len(feature_sets[family])} generated candidate sets): "
                f"{feature_set_name(auto)}"
            )
            print(
                f"    Threshold {threshold:.2f} | "
                f"F1 {validation[auto][threshold].f1:.1%}"
            )

    if args.auto_trace:
        write_auto_trace(args.auto_trace, screened)
        print(f"\nFeature screening evidence: {args.auto_trace}")
    if args.plot:
        save_plot(args.plot, validation, best_thresholds, len(folds), plt, screened, args.filter_candidates)
        print(f"\nThreshold plot: {args.plot}")
    if args.validation_only:
        return

    raw_test_rows, raw_test_labels = load_raw_data(args.testing)
    try:
        test_rows, test_labels = prepare_data(raw_test_rows, raw_test_labels, history=history)
    except ValueError as error:
        parser.error(f"Testing data: {error}")
    if not test_rows:
        parser.error("The testing dataset has no days with complete prior power history")
    print(f"Comparable days: {len(train_rows)}/{len(raw_train_rows)} train, "
          f"{len(test_rows)}/{len(raw_test_rows)} test.")
    for family, primary in PRIMARY_FEATURE_SETS.items():
        print(f"\n{family} test")
        comparisons = [("Primary", primary, best_thresholds[primary])]
        if family in auto_selections:
            selected, threshold = auto_selections[family]
            comparisons.append(("Guided" if screened else "Exhaustive", selected, threshold))
        for caption, features, chosen in comparisons:
            model = training(train_rows, train_labels, features=features)
            probabilities = [outlier_probability(row, model) for row in test_rows]
            thresholds = [("selected", chosen)]
            if caption == "Primary" and chosen != DEFAULT_THRESHOLD:
                thresholds.insert(0, ("default", DEFAULT_THRESHOLD))
            for source, threshold in thresholds:
                predictions = [int(p >= threshold) for p in probabilities]
                test = classification_metrics(test_labels, predictions)
                print(
                    f"  {caption} ({source} {threshold:.2f}): accuracy {test.accuracy:.1%} | "
                    f"precision {test.precision:.1%} | recall {test.recall:.1%} | F1 {test.f1:.1%}"
                )


if __name__ == "__main__":
    main()
