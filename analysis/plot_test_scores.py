"""Plot the paper model's test score distributions from the bundled class counts."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb


ROOT = Path(__file__).resolve().parents[1]


def log_odds(scores):
    scores = np.asarray(scores)
    return np.log10(scores / (1 - scores))


def plot(summary, cutoff, output):
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 10.5,
            "svg.fonttype": "none",
            "text.color": "#253c42",
            "axes.labelcolor": "#253c42",
            "xtick.color": "#465c63",
        }
    )
    edges = np.array(summary["log10_odds_edges"])
    score_limits = 1 / (1 + 10 ** -edges[[0, -1]])
    groups = [
        ("labeled_positives", "Labeled positives", "#a2502e"),
        ("negative_controls", "Negative controls", "#28767a"),
    ]
    positives = summary["classes"]["labeled_positives"]
    spacing = max(10, 100 * max(positives["histogram"]) / positives["sites"]) + 9
    fig, ax = plt.subplots(figsize=(8.6, 3.7))
    for i in reversed(range(len(groups))):
        key, title, color = groups[i]
        group = summary["classes"][key]
        baseline = spacing * i
        percent = 100 * np.asarray(group["histogram"]) / group["sites"]
        heights = np.r_[percent, percent[-1]]
        light = 0.5 * np.array(to_rgb(color)) + 0.5
        ax.axhline(baseline + 10, color="#b9c7c8", lw=0.8, ls=":", zorder=0)
        ax.text(
            1.007,
            baseline + 10,
            "10%",
            transform=ax.get_yaxis_transform(),
            ha="left",
            va="center",
            color="#65777b",
            fontsize=9,
        )
        ax.fill_between(
            edges,
            baseline,
            baseline + heights,
            step="post",
            color=light,
            alpha=0.85,
            zorder=2,
        )
        ax.step(
            edges,
            baseline + heights,
            where="post",
            color=color,
            linewidth=1.6,
            zorder=3,
        )

        median = group["median"]
        x = log_odds(np.clip(median, *score_limits))
        idx = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(percent) - 1)
        top = baseline + percent[idx]
        ax.plot([x, x], [baseline, top], color=color, lw=1.2, ls="--", zorder=4)
        ax.annotate(
            f"Median {median:.6f}",
            (x, baseline + percent.max()),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            color=color,
            fontsize=10,
        )
        ax.text(
            -0.025,
            baseline + 4.5,
            title,
            transform=ax.get_yaxis_transform(),
            ha="right",
            va="bottom",
            color=color,
            fontweight="bold",
        )
        ax.text(
            -0.025,
            baseline + 3.2,
            f"{group['sites']:,} sites",
            transform=ax.get_yaxis_transform(),
            ha="right",
            va="top",
            color="#596c71",
            fontsize=9.5,
        )

    x = log_odds(cutoff)
    ax.axvline(x, color="#374c52", lw=1.2, ls=(0, (5, 3)), zorder=5)
    ax.annotate(
        f"Paper cutoff {cutoff:g}",
        xy=(x, 1),
        xycoords=ax.get_xaxis_transform(),
        xytext=(0, 4),
        textcoords="offset points",
        ha="center",
        color="#374c52",
        fontsize=10,
    )
    ticks = [0.0001, 0.001, 0.01, 0.1, 0.5, 0.9, 0.99, 0.999, 0.9999]
    ax.set_xticks(log_odds(ticks), [str(t) for t in ticks])
    ax.set_xlim(edges[0], edges[-1])
    ax.margins(y=0.13)
    ax.set_ylim(bottom=-2)
    ax.set_yticks([])
    ax.set_xlabel("nanopore_5hdc score (log-odds spacing)", labelpad=8)
    ax.spines[["left", "top", "right"]].set_visible(False)
    ax.spines["bottom"].set_color("#9aaeb1")
    fig.suptitle(
        "nanopore_5hdc scores on the study test reads",
        x=0.035,
        y=0.98,
        ha="left",
        fontsize=16,
        fontweight="bold",
    )
    fig.subplots_adjust(left=0.19, right=0.95, bottom=0.19, top=0.80)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--summary", type=Path, default=ROOT / "analysis/source_counts/test_scores.json"
    )
    parser.add_argument(
        "--output", type=Path, default=Path("runs/test-score-distribution.png")
    )
    args = parser.parse_args()
    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    cutoff = json.loads((ROOT / "calibration.json").read_text(encoding="utf-8"))[
        "threshold"
    ]
    plot(summary, cutoff, args.output)


if __name__ == "__main__":
    main()
