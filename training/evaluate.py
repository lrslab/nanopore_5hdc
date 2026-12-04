"""Reproduce the 0.995 study metrics from the complete labeled calibration and test scores."""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("POLARS_MAX_THREADS", "4")
import polars as pl

ROOT = Path(__file__).resolve().parents[1]


def counts(scores, partition, variant, cutoff):
    called = pl.col("probability") >= cutoff
    pos = pl.col("label") == 1
    neg = pl.col("label") == 0
    columns = [
        pos.sum().alias("positive_C"),
        neg.sum().alias("negative_C"),
        (called & pos).sum().alias("TP"),
        (called & neg).sum().alias("FP"),
        (~called & pos).sum().alias("FN"),
        (~called & neg).sum().alias("TN"),
    ]
    families = {
        "NC_012971.2": "Genome",
        "pET21b-TK": "TK",
        "pET28a-dCTPase-hydroxylase": "pET28a",
    }
    by_dna = (
        scores.group_by(pl.col("source_contig").replace_strict(families).alias("DNA"))
        .agg(columns)
        .collect()
    )
    overall = by_dna.select(pl.lit("Overall").alias("DNA"), pl.exclude("DNA").sum())
    return pl.concat([overall, by_dna.sort("DNA")]).with_columns(
        pl.lit(partition).alias("partition"),
        pl.lit(variant).alias("variant"),
        (pl.col("TP") / pl.col("positive_C")).alias("recall"),
        (pl.col("TP") / (pl.col("TP") + pl.col("FP"))).alias("precision"),
        (pl.col("FP") / pl.col("negative_C")).alias("negative_FPR"),
        pl.lit(cutoff).alias("threshold"),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    cutoff = json.loads((ROOT / "calibration.json").read_text())["threshold"]
    excluded = json.loads((ROOT / "provenance/calibration_exclusion.json").read_text())[
        "excluded_read_id"
    ]
    cal = pl.scan_parquet(args.data / "evaluate/calibration.parquet")
    test = pl.scan_parquet(args.data / "evaluate/test.parquet")
    tables = [
        counts(cal, "calibration", "original", cutoff),
        counts(
            cal.filter(pl.col("read_id") != excluded),
            "calibration",
            "read_excluded",
            cutoff,
        ),
        counts(test, "test", "unchanged_test", cutoff),
    ]
    expected = pl.read_csv(ROOT / "provenance/evaluation_metrics.tsv", separator="\t")
    keys = ["partition", "variant", "DNA"]
    result = pl.concat(tables).select(expected.columns).sort(keys)
    for name in ["positive_C", "negative_C", "TP", "FP", "FN", "TN"]:
        if (
            result.select(keys + [name]).rows()
            != expected.sort(keys).select(keys + [name]).rows()
        ):
            raise ValueError(f"{name} differs from the study counts")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.write_csv(args.output, separator="\t")
    print(
        result.filter(pl.col("DNA") == "Overall").select(
            "partition", "variant", "TP", "FP", "recall", "precision"
        )
    )


if __name__ == "__main__":
    main()
