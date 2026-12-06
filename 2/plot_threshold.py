"""Plot the validation scores saved by f1_auto.py for one prediction month."""

import argparse
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from experiment import RESULTS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--month", default="2022-07", help="Prediction month (YYYY-MM)")
    month = parser.parse_args().month
    with (RESULTS / "threshold-curves.csv").open(encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["month"] == month]
    if not rows:
        parser.error(f"No results for {month}. Run f1_auto.py or choose another month.")
    best = next(r for r in rows if r["selected"] == "True")
    cutoff, score = float(best["threshold"]), float(best["f1"])
    x = [float(r["threshold"]) for r in rows]

    fig, ax = plt.subplots(figsize=(10, 5.3))
    fig.subplots_adjust(left=.09, right=.96, top=.74, bottom=.16)
    fig.text(.055, .90, "Choosing the anomaly threshold", fontsize=19,
             weight="bold", color="#162E45")
    features = best["features"].replace("_", " ")
    fig.text(.055, .825, f"Prediction month: {month}    /    Features: {features}",
             fontsize=11.5, color="#3C536D")
    styles = [("precision", "#6885AE", "--"), ("recall", "#BB6822", ":"),
              ("f1", "#007467", "-")]
    for key, color, style in styles:
        ax.plot(x, [float(r[key]) for r in rows], style, color=color,
                lw=2.9 if key == "f1" else 2, label=key.capitalize())
    ax.vlines(cutoff, 0, score, lw=1.4, color="#007467", linestyles="--")
    ax.scatter(cutoff, score, s=75, color="#007467", edgecolors="white", zorder=5)
    ax.annotate(f"Threshold {cutoff:.2f}   /   F1 {score:.2%}", (cutoff, score),
                xytext=(10 if cutoff < .55 else -10, 21 if score < .84 else -30),
                textcoords="offset points", ha="left" if cutoff < .55 else "right",
                color="#005C52", fontsize=11, weight="bold",
                bbox=dict(boxstyle="round,pad=.4", fc="#E4F4EF", ec="none"))
    ax.set(xlim=(0, 1), ylim=(0, 1.04), xlabel="Probability threshold", ylabel="Validation score")
    ax.set_xticks([i / 10 for i in range(11)])
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6, colors="#425C71")
    ax.grid(axis="y", color="#DCE4EA")
    ax.set_axisbelow(True)
    ax.legend(loc="center right", frameon=True, edgecolor="none", facecolor="white")
    filename = "f1-threshold-tuning.png" if month == "2022-07" else f"threshold-{month}.png"
    fig.savefig(RESULTS / filename, dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
