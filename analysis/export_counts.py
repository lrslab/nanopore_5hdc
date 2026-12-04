"""Export model predictions and aggregate test outcomes from the original study archive."""

import argparse
import gzip
import json
import os
import tempfile
from pathlib import Path

os.environ.setdefault("POLARS_MAX_THREADS", "4")
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
FAMILIES = {
    "NC_012971.2": "Genome",
    "pET21b-TK": "TK",
    "pET28a-dCTPase-hydroxylase": "pET28a",
    "pET28a-hydroxylase": "pET28a",
}


def write_counts(table, path):
    with (
        path.open("wb") as handle,
        gzip.GzipFile(filename="", mode="wb", fileobj=handle, mtime=0) as compressed,
    ):
        compressed.write(table.write_csv(separator="\t").encode("utf-8"))


def export(study, out):
    run = study / "single_C_current_augmentation_20261110"
    summaries = run / "profiles/threshold0995/read_summary"
    threshold = json.loads((ROOT / "calibration.json").read_text())["threshold"]
    exclude = json.loads((ROOT / "provenance/calibration_exclusion.json").read_text())[
        "excluded_read_id"
    ]
    reads = []
    for bc in (15, 16, 92, 93, 94, 95):
        partition = "all" if bc in (93, 94) else "test"
        sample = "Neg" if bc in (15, 16, 92) else str(bc - 92)
        for source in ("plasmid",) if bc in (15, 16) else ("genome", "plasmid"):
            path = summaries / f"barcode{bc}_{partition}_{source}_reads.parquet"
            frame = pl.read_parquet(
                path, columns=["read_id", "source_contig", "C", "model_C"]
            )
            reads.append(
                frame.select(
                    "read_id",
                    pl.lit(bc).alias("barcode"),
                    pl.lit(sample).alias("sample"),
                    pl.col("source_contig").replace_strict(FAMILIES).alias("DNA"),
                    "C",
                    "model_C",
                )
            )
    counts = (
        pl.concat(reads)
        .sort("read_id", "barcode", "DNA")
        .with_row_index("read_order", offset=1)
    )
    if (
        counts.n_unique(["read_id", "barcode", "DNA"]) != counts.height
        or exclude in counts["read_id"]
    ):
        raise ValueError(
            "Unexpected duplicate or excluded read in the prediction cohorts"
        )
    counts = counts.sort("DNA", "sample", "barcode", "read_order").drop("read_id")
    write_counts(counts, out / "read_counts.tsv.gz")

    test = pl.scan_parquet(run / "results/final_test/labeled_C_scores.parquet").select(
        pl.col("source_contig").replace_strict(FAMILIES).alias("DNA"),
        "label",
        (pl.col("probability") >= threshold).alias("called"),
    )
    positive = pl.col("label") == 1
    negative = pl.col("label") == 0
    called = pl.col("called")
    outcomes = (
        test.group_by("DNA")
        .agg(
            (positive & called).sum().alias("TP"),
            (negative & called).sum().alias("FP"),
            (positive & ~called).sum().alias("FN"),
            (negative & ~called).sum().alias("TN"),
        )
        .sort("DNA")
        .collect()
    )
    outcomes.write_csv(out / "test_confusion_counts.tsv", separator="\t")

    shared = pl.scan_parquet(
        study / "biological_signal_figure_20261110/source_data/shared_plasmid_C.parquet"
    ).select("read_id", "sample", "DNA", "target_pos0", "strand", "probability")
    sites = (
        shared.filter(pl.col("read_id") != exclude)
        .group_by("sample", "DNA", "target_pos0", "strand")
        .agg(
            pl.len().alias("coverage"),
            (pl.col("probability") >= threshold).sum().alias("calls"),
        )
        .sort("DNA", "sample", "target_pos0", "strand")
        .collect()
    )
    write_counts(sites, out / "shared_plasmid_sites.tsv.gz")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-root", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New directory for model count tables",
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output already exists")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        dest = Path(tmp) / "counts"
        dest.mkdir()
        export(args.study_root, dest)
        dest.rename(args.output)


if __name__ == "__main__":
    main()
