"""Recalculate the prediction figure tables or the paper model's test performance."""

import argparse
import json
import os
import tempfile
from pathlib import Path

os.environ.setdefault("POLARS_MAX_THREADS", "4")
import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REFERENCE = HERE / "reference"


def read_table(path, columns=None):
    return pl.read_csv(path, separator="\t", columns=columns, infer_schema_length=None)


def check_table(observed, expected, keys):
    observed = observed.sort(keys)
    expected = expected.select(observed.columns).sort(keys)
    if observed.height != expected.height:
        raise ValueError(f"Group counts differ for {keys}")
    for name, dtype in observed.schema.items():
        if dtype.is_float():
            np.testing.assert_allclose(
                observed[name].to_numpy(),
                expected[name].to_numpy(),
                atol=1e-12,
                rtol=1e-12,
                equal_nan=True,
                err_msg=name,
            )
        elif observed[name].to_list() != expected[name].to_list():
            raise ValueError(f"Values differ in {name}")


def read_fractions(reads, out):
    eligible = reads.filter(pl.col("C") >= 50).with_columns(
        (pl.col("model_C") / pl.col("C")).alias("model_fraction")
    )
    eligible.write_csv(out / "read_fractions.tsv", separator="\t")
    groups = pl.concat(
        [eligible, eligible.with_columns(pl.lit("Overall").alias("DNA"))]
    )
    four_calls = 4 * pl.col("model_C")
    high = four_calls >= pl.col("C")
    summary = (
        groups.group_by("sample", "DNA")
        .agg(
            pl.len().alias("reads"),
            high.sum().alias("high_reads"),
            high.mean().alias("high_fraction"),
            (four_calls > pl.col("C")).sum().alias("high_strict_gt25"),
            (four_calls == pl.col("C")).sum().alias("exactly25"),
        )
        .sort("sample", "DNA")
    )
    check_table(
        summary, read_table(REFERENCE / "read_fraction_summary.tsv"), ["sample", "DNA"]
    )
    summary.write_csv(out / "read_fraction_summary.tsv", separator="\t")
    return eligible.height


def test_performance(source, out):
    count_columns = ["TP", "FP", "FN", "TN"]
    counts = read_table(source / "test_confusion_counts.tsv", ["DNA", *count_columns])
    overall = counts.select(pl.lit("Overall").alias("DNA"), pl.col(count_columns).sum())
    result = (
        pl.concat([counts, overall])
        .with_columns(
            (pl.col("TP") + pl.col("FN")).alias("positive_C"),
            (pl.col("FP") + pl.col("TN")).alias("negative_C"),
            (pl.col("TP") / (pl.col("TP") + pl.col("FN"))).alias("recall"),
            (pl.col("TP") / (pl.col("TP") + pl.col("FP"))).alias("precision"),
        )
        .sort("DNA")
    )
    expected = read_table(ROOT / "provenance/evaluation_metrics.tsv").filter(
        pl.col("partition") == "test"
    )
    check_table(result, expected, ["DNA"])
    intervals = read_table(
        REFERENCE / "test_read_bootstrap.tsv",
        [
            "DNA",
            "recall_lo",
            "recall_hi",
            "precision_lo",
            "precision_hi",
        ],
    )
    result.join(intervals, on="DNA", how="left", validate="1:1").write_csv(
        out / "test_performance.tsv", separator="\t"
    )
    return result.filter(pl.col("DNA") == "Overall").row(0, named=True)


def reproduce(source, out):
    reads = read_table(
        source / "read_counts.tsv.gz",
        [
            "read_order",
            "barcode",
            "sample",
            "DNA",
            "C",
            "model_C",
        ],
    )
    n_eligible = read_fractions(reads, out)

    eligible = pl.col("C") >= 50
    high = eligible & (4 * pl.col("model_C") >= pl.col("C"))
    pooled = (
        reads.group_by("sample", "DNA")
        .agg(
            pl.len().alias("reads"),
            pl.col("C", "model_C").sum(),
            eligible.sum().alias("eligible_reads"),
            high.sum().alias("high_reads"),
            (pl.col("model_C") / pl.col("C"))
            .filter(high)
            .mean()
            .alias("mean_C_fraction_in_high_reads"),
        )
        .with_columns(
            (pl.col("model_C") / pl.col("C")).alias("C_fraction"),
            (pl.col("high_reads") / pl.col("eligible_reads")).alias(
                "high_read_fraction"
            ),
        )
        .sort("DNA", "sample")
    )
    check_table(
        pooled, read_table(REFERENCE / "sample_DNA_summary.tsv"), ["sample", "DNA"]
    )
    pooled.write_csv(out / "pooled_counts.tsv", separator="\t")

    sites = read_table(
        source / "shared_plasmid_sites.tsv.gz",
        [
            "sample",
            "DNA",
            "target_pos0",
            "strand",
            "coverage",
            "calls",
        ],
    )
    profiles = (
        sites.with_columns((pl.col("target_pos0") // 50 * 50 + 25).alias("position"))
        .group_by("sample", "DNA", "position")
        .agg(
            pl.col("coverage", "calls").sum(), pl.len().alias("observed_stranded_sites")
        )
        .with_columns((pl.col("calls") / pl.col("coverage")).alias("fraction"))
        .sort("DNA", "sample", "position")
    )
    check_table(
        profiles,
        read_table(REFERENCE / "plasmid_profiles_50bp.tsv"),
        ["sample", "DNA", "position"],
    )
    profiles.write_csv(out / "plasmid_profiles_50bp.tsv", separator="\t")
    return dict(
        reads=reads.height,
        eligible_scatter_reads=n_eligible,
        occupied_plasmid_windows=profiles.height,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=HERE / "source_counts")
    parser.add_argument(
        "--test-performance",
        action="store_true",
        help="Produce the labeled-test performance table",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New directory for the output tables",
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        dest = Path(tmp) / "tables"
        dest.mkdir()
        if args.test_performance:
            result = test_performance(args.source, dest)
        else:
            result = reproduce(args.source, dest)
        dest.rename(args.output)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
