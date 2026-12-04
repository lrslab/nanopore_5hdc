"""Plot the two target sites in the README using the generated two-read example.

Run these commands in the prediction environment from the repository root.

    python examples/smoke_test.py --output-dir example-output
    python -m pip install matplotlib
    python examples/plot_prediction_window.py --output runs/prediction-window.svg
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pod5
import pysam

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from features import extract  # noqa: E402

READ_ID = "00000000-0000-4000-8000-000000000001"
POSITIONS = (10, 13)


def read_window(directory):
    with pysam.AlignmentFile(directory / "moves.bam", "rb") as bam:
        record = next(
            r
            for r in bam
            if r.query_name == READ_ID and not r.is_secondary and not r.is_supplementary
        )
        sequence = record.get_forward_sequence()
        tags = {name: record.get_tag(name) for name in ("mv", "ts", "ns", "sm", "sd")}
    with pod5.Reader(directory / "reads.pod5") as pod:
        read = next(pod.reads(selection=[READ_ID]))
        currents, _, focus, _ = extract(sequence, read, tags, np.array(POSITIONS))

    if not np.array_equal(currents[0], currents[1]):
        raise ValueError("These example sites must share a signal window.")
    return currents[0].reshape(64, 6), focus


def plot_window(samples, focus, output):
    # At a README width of 768 px, an 8-inch figure displays at its native size.
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 11,
            "text.color": "#243a40",
            "axes.labelcolor": "#243a40",
            "xtick.color": "#475d63",
            "ytick.color": "#475d63",
            "svg.fonttype": "none",
        }
    )
    x = np.arange(len(samples))
    quantiles = np.quantile(samples, [0, 0.10, 0.25, 0.50, 0.75, 0.90, 1], axis=1)
    median = quantiles[3]
    color = "#387f83"

    fig, ax = plt.subplots(figsize=(8.0, 3.6))
    ax.axhspan(quantiles.min(), quantiles.max(), color=color, alpha=0.02, zorder=0)

    # Describe variation among the six actual samples in each frame.
    for low, high, alpha in [(0, 6, 0.15), (1, 5, 0.08), (2, 4, 0.03)]:
        ax.fill_between(
            x, quantiles[low], quantiles[high], alpha=alpha, color=color, linewidth=0
        )
    ax.plot(
        x,
        median,
        "o-",
        color=color,
        linewidth=1.8,
        markersize=3.5,
        markeredgecolor="white",
        markeredgewidth=0.55,
        zorder=3,
    )

    # Offset the labels to keep both nearby focus frames visible.
    for pos, frame, label_x, ink, marker in zip(
        POSITIONS, focus, [0.28, 0.62], ["#40596f", "#ad512f"], ["o", "s"], strict=True
    ):
        ax.scatter(
            frame,
            median[frame],
            s=82,
            color=ink,
            marker=marker,
            edgecolor="white",
            linewidth=1.5,
            zorder=4,
        )
        ax.annotate(
            f"C at position {pos}\nFocus frame {frame}",
            xy=(frame, median[frame]),
            xytext=(label_x, 0.96),
            textcoords="axes fraction",
            va="top",
            ha="center",
            fontsize=11,
            color=ink,
            arrowprops=dict(arrowstyle="->", color=ink, lw=1.2, shrinkB=6),
            bbox=dict(
                boxstyle="round,pad=0.32",
                facecolor="white",
                edgecolor=ink,
                linewidth=0.8,
            ),
            zorder=5,
        )
    ax.set_xlabel("Frame in the signal window (zero-based)")
    ax.set_ylabel("Normalized current")
    ax.set_title(
        "Two target cytosines in one signal window",
        fontsize=15,
        fontweight="bold",
        loc="left",
        pad=11,
    )
    ax.set_xticks([0, 8, 16, 24, 32, 40, 48, 56, 63])
    ax.set_xlim(-0.7, 63.7)
    ax.set_ylim(quantiles.min() - 0.2, quantiles.max() + 1.15)
    ax.set_yticks(np.arange(np.ceil(quantiles.min()), np.floor(quantiles.max()) + 1))
    ax.grid(axis="y", alpha=0.23, linestyle="--", color="#70898c")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#acbabc")
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=170, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--example-dir", type=Path, default=Path("example-output"))
    parser.add_argument(
        "--output", type=Path, default=Path("runs/prediction-window.svg")
    )
    args = parser.parse_args()
    samples, focus = read_window(args.example_dir)
    plot_window(samples, focus, args.output)


if __name__ == "__main__":
    main()
