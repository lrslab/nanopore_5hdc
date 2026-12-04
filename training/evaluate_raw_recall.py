"""Measure recall on archived positive labels using raw barcode 95 predictions."""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("POLARS_MAX_THREADS", "4")
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
KEYS = ["read_id", "query_C_pos0", "source_contig", "reference_pos0", "strand"]


def evaluate(data, partition, predictions):
    gold = (
        pl.scan_parquet(data / "evaluate" / f"{partition}.parquet")
        .filter(pl.col("label") == 1)
        .select(KEYS)
        .collect()
    )
    if not gold.height or gold.n_unique() != gold.height:
        raise ValueError("Expected distinct, nonempty positive labels")
    profile = None
    matched = []
    for folder in predictions:
        current = json.loads((folder / "profile.json").read_text(encoding="utf-8"))
        if profile is not None and current != profile:
            raise ValueError(
                "Prediction directories have different models or thresholds"
            )
        profile = current
        cohort = pl.read_csv(folder / "summary.tsv", separator="\t")
        if set(cohort["barcode"]) != {95} or set(cohort["partition"]) != {partition}:
            raise ValueError(f"Expected barcode 95 {partition} predictions in {folder}")
        for part in sorted((folder / "per_C").glob("*.parquet")):
            sites = pl.read_parquet(
                part, columns=[*KEYS, "probability", "called_modified"]
            )
            matched.append(sites.join(gold, on=KEYS, how="semi"))
    if not matched:
        raise ValueError("No per-C prediction shards found")
    sites = pl.concat(matched)
    if sites.height != gold.height or sites.n_unique(KEYS) != gold.height:
        raise ValueError(
            "The raw predictions must cover each labeled positive exactly once"
        )
    calibrated = pl.col("probability") >= profile["threshold"]
    if sites.filter(
        ~pl.col("probability").is_finite()
        | pl.col("probability").is_null()
        | pl.col("called_modified").is_null()
        | (calibrated != pl.col("called_modified"))
    ).height:
        raise ValueError(
            "Invalid score or call inconsistent with the recorded threshold"
        )
    original_cutoff = json.loads((ROOT / "calibration.json").read_text())["threshold"]
    per_source = (
        sites.group_by("source_contig")
        .agg(
            pl.len().alias("positive_C"),
            pl.col("called_modified").sum().alias("true_positives"),
        )
        .sort("source_contig")
    )
    tp = int(sites["called_modified"].sum())
    raw_tp = int((sites["probability"] >= original_cutoff).sum())
    return {
        **profile,
        "partition": partition,
        "positive_C": sites.height,
        "positive_reads": sites["read_id"].n_unique(),
        "true_positives": tp,
        "false_negatives": sites.height - tp,
        "recall": tp / sites.height,
        "reference_threshold": original_cutoff,
        "true_positives_at_reference_threshold": raw_tp,
        "recall_at_reference_threshold": raw_tp / sites.height,
        "by_source": per_source.to_dicts(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--partition", choices=["calibration", "test"], default="test")
    parser.add_argument(
        "--predictions",
        type=Path,
        nargs="+",
        required=True,
        help="Genome and plasmid output directories from predict_study.py",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(args.data, args.partition, args.predictions)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
