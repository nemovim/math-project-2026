"""매월 과거 검증 F1을 기준으로 피처와 임계값을 선택한다. 단일 피처와 두세 개의 피처 조합을 함께 평가한다."""

import argparse
import logging
from itertools import combinations, groupby

from bayes import FEATURES, HISTORY_DAYS, classification_metrics, load_raw_data, outlier_probability, training
from experiment import (
    DATA_DIR,
    RESULTS,
    save_records,
    monthly_folds,
    prepare_data,
    threshold_rank,
    validate_feature_set,
)


CANDIDATES = tuple(FEATURES)


def choose_features(rows, labels):
    """두 피처 6쌍, 가장 좋은 쌍을 확장한 2개 조합, 단일 피처 4개를 비교한다."""
    folds = list(monthly_folds(rows, labels))
    if not folds or set(labels[folds[0][0]:]) != {0, 1}:
        raise ValueError("정상일과 이상일이 모두 있는 과거 검증 기간이 필요합니다.")

    scores = {}
    curves = {}

    def evaluate(features):
        curve = validate_feature_set(rows, labels, features, folds)
        threshold = max(curve, key=lambda t: threshold_rank(t, curve[t]))
        scores[features] = (curve[threshold].f1, threshold)
        curves[features] = curve

    for pair in combinations(CANDIDATES, 2):
        evaluate(pair)
    base = max(scores, key=lambda pair: scores[pair][0])

    # 가장 좋은 두 피처에 세 번째 피처를 하나씩 붙인다.
    for name in CANDIDATES:
        if name not in base:
            evaluate(base + (name,))
    for name in CANDIDATES:
        evaluate((name,))

    # 검증 F1이 같으면 피처 수가 적은 쪽을 고른다.
    selected = max(scores, key=lambda f: (scores[f][0], -len(f)))
    return base, selected, scores, curves[selected]


def evaluate_months(train_rows, train_labels, test_rows, test_labels):
    if not train_rows or not test_rows or train_rows[-1][0][:7] >= test_rows[0][0][:7]:
        raise ValueError("학습 자료와 평가 자료는 월 단위로 구분해 주세요.")
    rows, labels = prepare_data(train_rows, train_labels)
    history = train_rows[-HISTORY_DAYS:]
    future, answers = prepare_data(test_rows, test_labels, history=history)
    if len(future) != len(test_rows):
        raise ValueError("각 평가일 직전 14일의 연속된 전력량 기록이 필요합니다.")

    monthly, comparisons, daily, thresholds = [], [], [], []
    for month, group in groupby(future, key=lambda row: row[0][:7]):
        days = list(group)
        base, selected, scores, curve = choose_features(rows, labels)
        validation_f1, threshold = scores[selected]
        model = training(rows, labels, features=selected, threshold=threshold)
        probabilities = [outlier_probability(day, model) for day in days]
        predictions = [int(p >= threshold) for p in probabilities]

        # 이번 달 판정이 끝난 뒤에만 정답을 꺼낸다.
        actual = answers[len(daily):len(daily) + len(days)]
        hits = sum(y * pred for y, pred in zip(actual, predictions))
        monthly.append({
            "month": month, "fit_through": rows[-1][0],
            "base_pair": " + ".join(base), "pair_f1": scores[base][0],
            "best_triple_f1": max(f1 for f, (f1, _) in scores.items() if len(f) == 3),
            "added_feature": selected[2] if len(selected) == 3 else "",
            "features": " + ".join(selected), "validation_f1": validation_f1,
            "threshold": threshold, "tp": hits, "fp": sum(predictions) - hits,
            "fn": sum(actual) - hits,
        })
        for features, (f1, cutoff) in scores.items():
            comparisons.append({
                "month": month, "stage": {1: "single", 2: "pair", 3: "add_one"}[len(features)],
                "features": " + ".join(features), "validation_f1": f1,
                "threshold": cutoff, "best_pair": features == base, "selected": features == selected,
            })
        for t, metrics in curve.items():
            thresholds.append(dict(month=month, features=" + ".join(selected), threshold=t,
                                   selected=t == threshold, **metrics._asdict()))
        for day, p, pred, y in zip(days, probabilities, predictions, actual):
            daily.append(dict(date=day[0], features=" + ".join(selected), probability=p,
                              threshold=threshold, prediction=pred, label=y))
        rows.extend(days)
        labels.extend(actual)
    return monthly, comparisons, daily, thresholds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-t", "--training", default=DATA_DIR / "training.csv")
    parser.add_argument("-u", "--testing", default=DATA_DIR / "testing.csv")
    parser.add_argument("-l", "--log", type=str.upper, default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"])
    args = parser.parse_args()
    logging.basicConfig(level=args.log)
    logging.debug("Training: %s, testing: %s", args.training, args.testing)
    monthly, candidates, daily, thresholds = evaluate_months(
        *load_raw_data(args.training), *load_raw_data(args.testing)
    )
    save_records(RESULTS / "allow-single-selection.csv", monthly)
    save_records(RESULTS / "allow-single-candidates.csv", candidates)
    save_records(RESULTS / "allow-single-predictions.csv", daily)
    save_records(RESULTS / "threshold-curves.csv", thresholds)
    for row in monthly:
        print(f"{row['month']}  {row['features']}  검증 F1 {row['validation_f1']:.2%}  "
              f"임계값 {row['threshold']:.2f}")
    metrics = classification_metrics([r["label"] for r in daily], [r["prediction"] for r in daily])
    print(f"전체 {len(daily)}일  탐지 {sum(r['tp'] for r in monthly)}일  "
          f"오탐 {sum(r['fp'] for r in monthly)}일  미탐 {sum(r['fn'] for r in monthly)}일")
    print(f"Accuracy {metrics.accuracy:.2%}  Precision {metrics.precision:.2%}  "
          f"Recall {metrics.recall:.2%}  F1 {metrics.f1:.2%}")


if __name__ == "__main__":
    main()
