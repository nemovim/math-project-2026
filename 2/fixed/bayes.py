"""Train and evaluate Gaussian Naive Bayes for one fixed feature set."""

import argparse
from pathlib import Path

from evaluation import DATA_DIR, FEATURE_SET_OPTIONS, THRESHOLDS, run_experiment, test_result
from bayes import DEFAULT_THRESHOLD


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--features",
        choices=tuple(FEATURE_SET_OPTIONS),
        default="power-discomfort",
        help="Fixed feature set to evaluate (default: %(default)s)",
    )
    parser.add_argument("-t", "--training", type=Path, default=DATA_DIR / "training.csv")
    parser.add_argument("-u", "--testing", type=Path, default=DATA_DIR / "testing.csv")
    args = parser.parse_args()

    name, features = FEATURE_SET_OPTIONS[args.features]
    try:
        result = run_experiment((features,), training_file=args.training, testing_file=args.testing)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    actual_outliers = sum(result.test_labels)
    print(" ".join(name.splitlines()))
    print(
        f"Forward validation: {result.validation_months} months, {result.validation_days} days, "
        f"{len(THRESHOLDS)} threshold candidates ({THRESHOLDS[0]:.2f}-{THRESHOLDS[-1]:.2f})"
    )
    print(
        f"Final training: {result.training_days} days | "
        f"Test: {len(result.test_rows)} days, {actual_outliers} outliers"
    )
    for setting, threshold, predictions in (
        ("Default", DEFAULT_THRESHOLD, result.default_predictions[features]),
        ("Tuned", result.tuned_thresholds[features], result.tuned_predictions[features]),
    ):
        validation_f1 = result.validation[features][threshold].f1
        f1, detected, false_alarms = test_result(result.test_labels, predictions)
        print(
            f"  {setting:<7} {threshold:.2f} | Validation F1 {validation_f1:>6.1%} | "
            f"Test F1 {f1:>6.1%} | Detected {detected:>2}/{actual_outliers} | False alarms {false_alarms}"
        )


if __name__ == "__main__":
    main()
