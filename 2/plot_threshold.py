"""Rebuild validation curves after running compare_f1.py."""
import csv
from functools import lru_cache
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from bayes import load_raw_data
from experiment import RESULTS, save_records, DATA_DIR, prepare_data, monthly_folds, threshold_rank, validate_feature_set
from f1_auto import PREFIXES


def main():
    train, train_y = load_raw_data(DATA_DIR / "training.csv")
    test, test_y = load_raw_data(DATA_DIR / "testing.csv")
    rows, labels = prepare_data(train + test, train_y + test_y)

    @lru_cache(None)
    def curve_for(month, features):
        stop = next(i for i, row in enumerate(rows) if row[0][:7] == month)
        x, y = rows[:stop], labels[:stop]
        return validate_feature_set(x, y, features, list(monthly_folds(x, y)))

    records = []
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 5), sharey=True)
    fig.subplots_adjust(left=.07, right=.975, top=.69, bottom=.24, wspace=.17)
    fig.text(.034,.91,"How the threshold changed validation F1", fontsize=20, weight="bold", color="#142D42")
    fig.text(.035,.835,"July 2022 model selection   /   Validation from July 2021 through June 2022   /   99 thresholds per feature set",
             fontsize=11, color="#40566B")
    names = ["A    Daily use required", "B    Daily use optional", "C    Single feature allowed"]
    descriptions = ["Discomfort index + daily electricity use", "Discomfort index + prior 14-day usage SD", "Discomfort index alone"]
    for i, (mode, prefix) in enumerate(PREFIXES.items()):
        with (RESULTS / f"{prefix}-selection.csv").open(encoding="utf-8") as f:
            choices = list(csv.DictReader(f))
        for row in choices:
            features = tuple(row["features"].split(" + "))
            curve = curve_for(row["month"], features)
            best = max(curve, key=lambda t: threshold_rank(t, curve[t]))
            assert best == float(row["threshold"]) and abs(curve[best].f1-float(row["validation_f1"])) < 1e-10
            for t, metrics in curve.items():
                records.append(dict(mode=mode, month=row["month"], features=row["features"],
                                    threshold=t, selected=t == best, **metrics._asdict()))
            if row["month"] != "2022-07":
                continue
            ax = axes[i]
            ax.set_title(names[i], loc="left", y=1.11, fontsize=12, weight="bold", color="#142D42")
            ax.text(0,1.025,descriptions[i],transform=ax.transAxes,fontsize=9.8,color="#40566B")
            ax.plot(list(curve), [m.f1 for m in curve.values()], lw=2.3,color="#126A82")
            score = curve[best].f1
            ax.vlines(best, 0, score, lw=1.2, color="#BA490B", linestyles="--")
            ax.scatter(best,score,s=49,c="#BA490B",edgecolors="white",zorder=5)
            ax.text(best,score+.055,f"{best:.2f}  /  {score:.2%}",ha="center",color="#A33C08",weight="bold",fontsize=10)
            ax.set(xlim=(0,1),ylim=(0,.8),xlabel="Probability threshold")
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.spines[["top","right","left"]].set_visible(False)
            ax.spines["bottom"].set_color("#B9C9D1")
            ax.tick_params(length=0,pad=6,colors="#40566B")
            ax.grid(axis="y",color="#DFE7ED")
            ax.set_axisbelow(True)
    axes[0].set_ylabel("Validation F1",labelpad=8)
    fig.text(.035,.052,"Orange marks the selected threshold and its F1. Each validation month uses only earlier observations for training.",
             color="#40566B",fontsize=10)
    fig.savefig(RESULTS / "f1-threshold-tuning.png", dpi=170)
    plt.close(fig)
    save_records(RESULTS / "threshold-curves.csv", records)


if __name__ == "__main__":
    main()
