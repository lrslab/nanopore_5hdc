"""Summarize nanopore_5hdc site scores from a labeled study Parquet file as JSON."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl


# The first and last histogram bins also include the endpoints 0 and 1.
LOG_ODDS_EDGES = np.linspace(-5, 5, 101)
CUTOFFS = [0.01, 0.5, 0.99, 0.994, 0.995, 0.996, 0.999]


def summarize(path):
    sites = pl.read_parquet(path, columns=["label", "probability"])
    labels = sites["label"].unique().to_list()
    if set(labels) != {0, 1}:
        raise ValueError("Expected positive and negative study labels (1 and 0).")
    summary = {"log10_odds_edges": LOG_ODDS_EDGES.round(5).tolist(), "classes": {}}
    boundaries = 1 / (1 + 10 ** -LOG_ODDS_EDGES[1:-1])
    for label, name in [(0, "negative_controls"), (1, "labeled_positives")]:
        scores = np.sort(
            sites.filter(pl.col("label") == label)["probability"].to_numpy()
        )
        if not np.isfinite(scores).all() or scores[0] < 0 or scores[-1] > 1:
            raise ValueError("Expected finite site scores in the interval [0, 1].")
        split = np.searchsorted(scores, boundaries)
        counts = np.diff(np.r_[0, split, len(scores)])
        middle = scores[(len(scores) - 1) // 2 : len(scores) // 2 + 1]
        # Compare at the precision of the stored scores, as in the study evaluation.
        called = len(scores) - np.searchsorted(
            scores, np.asarray(CUTOFFS, dtype=scores.dtype)
        )
        summary["classes"][name] = {
            "sites": len(scores),
            "median": float(middle.mean(dtype=np.float64)),
            "histogram": counts.tolist(),
            "at_or_above": dict(zip(map(str, CUTOFFS), called.tolist(), strict=True)),
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "scores",
        type=Path,
        help="For the paper test set, use data/evaluate/test.parquet.",
    )
    args = parser.parse_args()
    print(json.dumps(summarize(args.scores), indent=2))


if __name__ == "__main__":
    main()
