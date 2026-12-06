"""Compare a frozen AP-guided model with monthly expanding-window refits."""

import csv
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory

from bayes import TREND_WINDOWS, classification_metrics, load_raw_data, outlier_probability, training
from experiment import DATA_DIR, PRIMARY_FEATURE_SETS, monthly_folds, prepare_data, validate_screened


def evaluate_months(train_rows, train_labels, test_rows, test_labels):
    if not train_rows or not test_rows or train_rows[-1][0][:7] >= test_rows[0][0][:7]:
        raise ValueError("Training and testing must cover distinct, consecutive months.")
    # power_trend_rows only uses earlier power values, including the previous December.
    rows, labels = prepare_data(train_rows, train_labels)
    future, answers = prepare_data(test_rows, test_labels, history=train_rows[-max(TREND_WINDOWS):])
    if len(future) != len(test_rows):
        raise ValueError("Each test day needs 14 consecutive prior days of power data.")
    frozen = {}
    records = []
    daily = []
    trace = []
    offset = 0
    for month, group in groupby(future, key=lambda row: row[0][:7]):
        days = list(group)
        folds = list(monthly_folds(rows, labels))
        if not folds:
            raise ValueError("Need at least one earlier validation month to tune the model.")
        predictions = {}
        for family in PRIMARY_FEATURE_SETS:
            result = validate_screened(rows, labels, folds, family, filter_candidates=True)
            features = result.final_path[:result.size]
            threshold = result.thresholds[result.size]
            model = training(rows, labels, features=features, threshold=threshold)
            if family not in frozen:
                frozen[family] = model
            decisions = [r for r in result.trace if r["evaluate_on"] == "final_refit"]
            trace.extend({**r, "evaluate_on": month} for r in decisions)
            candidates = [r for r in decisions if r["step"] == 0]
            choices = {
                "month": month, "family": family, "fit_through": rows[-1][0],
                "train_days": len(rows), "ap_months": candidates[0]["ap_months"],
                "eligible": sum(r["decision"] in ("passed", "warmup") for r in candidates),
                "fallback": candidates[0]["used_primary_fallback"],
                "features": " + ".join(features), "threshold": threshold,
                "validation_f1_max2": result.curves[2][result.thresholds[2]].f1,
                "validation_f1_max3": result.curves[3][result.thresholds[3]].f1 if 3 in result.curves else None,
            }
            probabilities = [outlier_probability(day, model) for day in days]
            baseline = frozen[family]
            fixed = [int(outlier_probability(day, baseline) >= baseline["threshold"]) for day in days]
            predictions[family] = (choices, probabilities, fixed)

        # Both families have finished predicting. Reveal labels for scoring, then expand history.
        actual = answers[offset:offset + len(days)]
        for family, (choices, probabilities, fixed) in predictions.items():
            predicted = [int(p >= choices["threshold"]) for p in probabilities]
            hits = sum(y * p for y, p in zip(actual, predicted))
            stats = classification_metrics(actual, predicted)
            records.append({
                **choices, "days": len(days), "actual_outliers": sum(actual),
                "tp": hits, "fp": sum(predicted) - hits, "fn": sum(actual) - hits,
                "monthly_f1": stats.f1 if sum(actual) + sum(predicted) else None,
            })
            for day, p, pred, base, y in zip(days, probabilities, predicted, fixed, actual):
                daily.append(dict(date=day[0], family=family, probability=p, threshold=choices["threshold"],
                                  prediction=pred, frozen_prediction=base, label=y))
        rows.extend(days)
        labels.extend(actual)
        offset += len(days)
    return records, daily, trace


def save_records(path, records):
    with TemporaryDirectory(dir=path.parent) as directory:
        temp = Path(directory) / path.name
        with temp.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=records[0].keys())
            writer.writeheader()
            writer.writerows(records)
        temp.replace(path)


def main():
    records, daily, trace = evaluate_months(
        *load_raw_data(DATA_DIR / "training.csv"), *load_raw_data(DATA_DIR / "testing.csv")
    )
    for record in records:
        print(f"{record['month']}  {record['family']:<18}  fit through {record['fit_through']}  "
              f"t={record['threshold']:.2f}  {record['features']}")
    for family in PRIMARY_FEATURE_SETS:
        subset = [r for r in daily if r["family"] == family]
        actual = [r["label"] for r in subset]
        for mode, column in (("Frozen", "frozen_prediction"), ("Monthly", "prediction")):
            predicted = [r[column] for r in subset]
            hits = sum(y * p for y, p in zip(actual, predicted))
            stats = classification_metrics(actual, predicted)
            print(f"{family:<18} {mode:<8} {len(actual)} days  TP={hits}  FP={sum(predicted)-hits}  "
                  f"FN={sum(actual)-hits}  F1={stats.f1:.1%}")
    save_records(DATA_DIR / "monthly-selection.csv", records)
    save_records(DATA_DIR / "monthly-predictions.csv", daily)
    save_records(DATA_DIR / "monthly-trace.csv", trace)


if __name__ == "__main__":
    main()
