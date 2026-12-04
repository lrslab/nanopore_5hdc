"""Reconstruct parent partitions and CV roles from the original read metadata."""

import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("POLARS_MAX_THREADS", "4")
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
STRATA = ["barcode", "source_contig", "run_folder", "candidate95"]


def read_hash(seed, rid):
    return int.from_bytes(
        hashlib.sha256(f"{seed}:{rid}".encode()).digest()[:8], "little"
    )


def rank_parents(reads, seed):
    groups = reads.group_by("parent_id").agg(pl.col(*STRATA).first())
    blocks = []
    for _, group in groups.group_by(STRATA):
        ranked = group.with_columns(
            pl.col("parent_id")
            .map_elements(lambda rid: read_hash(seed, rid), return_dtype=pl.UInt64)
            .alias("_hash")
        )
        blocks.append(ranked.sort("_hash").with_row_index("_rank"))
    return pl.concat(blocks)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New directory for partitions and fold roles",
    )
    args = ap.parse_args()
    cfg = json.loads((ROOT / "config/protocol.json").read_text())
    reads = pl.read_parquet(
        args.data / "estimate/read_metadata.parquet",
        columns=["read_id", "parent_id", *STRATA],
    )
    ranked = rank_parents(reads, cfg["outer_test_seed"])
    # In each stratum every fifth parent goes to test. In the residual sorted
    # parents, every tenth goes to calibration. Ranks start at zero.
    rank = pl.col("_rank").cast(pl.Int64)
    devrank = rank - ((rank + 4) // 5)
    partitions = ranked.select(
        "parent_id",
        pl.when(rank % 5 == 0)
        .then(pl.lit("test"))
        .when(devrank % 10 == 0)
        .then(pl.lit("calibration"))
        .otherwise(pl.lit("fit"))
        .alias("partition"),
    )
    split = reads.join(partitions, on="parent_id", validate="m:1")
    expected = (
        pl.scan_parquet(args.data / "fit/sites.parquet")
        .select("read_id", "partition")
        .unique()
        .collect()
    )
    observed = expected.join(
        split.select("read_id", pl.col("partition").alias("rebuilt")),
        on="read_id",
        validate="1:1",
    )
    if (
        observed.height != expected.height
        or not (observed["partition"] == observed["rebuilt"]).all()
    ):
        raise ValueError("The rebuilt outer partitions differ from the site table")
    args.output.mkdir(parents=True, exist_ok=False)
    split.select("read_id", "parent_id", "partition").write_parquet(
        args.output / "read_partitions.parquet"
    )
    fit = split.filter(pl.col("partition") == "fit")
    seed = cfg["cv_split_seeds"][0]
    fold_ids = rank_parents(fit, seed).select(
        "parent_id", (pl.col("_rank") % 5).alias("outer_fold")
    )
    assigned = fit.join(fold_ids, on="parent_id", validate="m:1")
    for k in range(5):
        role = (
            pl.when(pl.col("outer_fold") == k)
            .then(pl.lit("test"))
            .when(
                pl.col("parent_id").map_elements(
                    lambda rid: read_hash(f"inner:{seed}:{k}", rid) % 10 == 0,
                    return_dtype=pl.Boolean,
                )
            )
            .then(pl.lit("validation"))
            .otherwise(pl.lit("train"))
        )
        roles = assigned.select("read_id", role.alias("role"))
        name = f"roles_{seed}_{k}.parquet"
        frozen = pl.read_parquet(args.data / "folds" / name)
        if not roles.sort("read_id").equals(frozen.sort("read_id")):
            raise ValueError(f"Fold {k} differs from its original roles")
        roles.write_parquet(args.output / name)
    print(
        json.dumps(
            dict(
                outer_labeled_reads=expected.height,
                fit_reads_including_unlabeled=fit.height,
                folds_checked=5,
            )
        )
    )


if __name__ == "__main__":
    main()
