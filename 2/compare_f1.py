"""같은 예측일과 학습 기간을 사용해 세 가지 피처 선택 규칙을 비교한다."""

from bayes import classification_metrics, load_raw_data
from experiment import RESULTS, save_records, DATA_DIR
from f1_auto import PREFIXES, evaluate_months, save_results


def summarize(mode, daily):
    labels = [r["label"] for r in daily]
    preds = [r["prediction"] for r in daily]
    metrics = classification_metrics(labels, preds)
    tp = sum(y * p for y, p in zip(labels, preds))
    return dict(mode=mode, days=len(labels), actual=sum(labels), tp=tp, fp=sum(preds) - tp,
                fn=sum(labels) - tp, tn=len(labels) - sum(labels) - sum(preds) + tp,
                **metrics._asdict())


def main():
    data = (*load_raw_data(DATA_DIR / "training.csv"), *load_raw_data(DATA_DIR / "testing.csv"))
    summary, details = [], {}
    for mode, prefix in PREFIXES.items():
        result = evaluate_months(*data, mode=mode)
        save_results(result, prefix)
        monthly, _, daily = result
        stats = summarize(mode, daily)
        summary.append(stats)
        print(f"{mode:14} TP {stats['tp']}  FP {stats['fp']}  FN {stats['fn']}  "
              f"Precision {stats['precision']:.2%}  Recall {stats['recall']:.2%}  F1 {stats['f1']:.2%}")
        for r in monthly:
            row = details.setdefault(r["month"], {"month": r["month"], "fit_through": r["fit_through"]})
            for key in ("features", "threshold", "validation_f1", "tp", "fp", "fn"):
                row[f"{mode}_{key}"] = r[key]
    save_records(RESULTS / "comparison.csv", summary)
    save_records(RESULTS / "comparison-monthly.csv", list(details.values()))


if __name__ == "__main__":
    main()
