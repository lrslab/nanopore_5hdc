"""Predict cytosine calls for a study sample using its raw reads, basecalls and reference."""

import argparse
import json
import os
import re
import tempfile
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("POLARS_MAX_THREADS", "4")
import numpy as np
import pod5
import polars as pl
import pysam

from predict import (
    ROOT,
    aligned_positions,
    model_and_profile,
    query_positions,
    read_fasta,
    score_sites,
)


def motif_mask(seq, circular=False):
    """Both forward-strand Cs of CCWGG, including origin-crossing occurrences."""
    mask = np.zeros(len(seq), dtype=bool)
    for hit in re.finditer("(?=CC[AT]GG)", seq + seq[:4] if circular else seq):
        mask[hit.start() % len(seq)] = True
        mask[(hit.start() + 1) % len(seq)] = True
    return mask


def sources(args, allowed):
    bc = args.barcode
    if bc in (15, 16):
        archive = args.study_root / "negative_20261106_supplement_20261108"
        name = "pET21b-TK" if bc == 16 else "pET28a-dCTPase-hydroxylase"
        tier = "TK_tier" if bc == 16 else "DH_tier"
        pools = [f"barcode{bc}", "unclassified"]
        evidence = pl.concat(
            [
                pl.read_parquet(archive / "results" / f"{pool}.read_evidence.parquet")
                for pool in pools
            ],
            how="diagonal_relaxed",
        )
        eligible = evidence.filter(
            pl.col(tier).is_in(["original_barcode", "rescued_both_ends"])
        )
        eligible = eligible.join(allowed, on="read_id", how="semi")
        ids = set(eligible["read_id"])
        best = {}
        for pool in pools:
            with pysam.AlignmentFile(
                archive / "bams" / f"{pool}.competitive.bam"
            ) as bam:
                for r in bam:
                    if (
                        r.query_name in ids
                        and not r.is_supplementary
                        and not r.is_unmapped
                        and r.reference_name == name
                    ):
                        previous = best.get(r.query_name)
                        if previous is None or r.get_tag("AS") > previous.get_tag("AS"):
                            best[r.query_name] = r
        if best.keys() != ids:
            raise ValueError("Missing competitive plasmid alignment for a control read")
        bams = [archive / "bams" / f"{pool}.unmapped.bam" for pool in pools]
        fasta = archive / "refs/competitive_linear.fasta"
    else:
        archive = args.study_root / "dorado_mh_read_candidates_20261108"
        families = ["genome"] if args.dna == "genome" else ["pET21b", "pET28a"]
        eligible = pl.read_parquet(
            archive / "results/summary/all_read_metrics.parquet",
            columns=["read_id", "barcode", "DNA_source", "raw_relative_path"],
        ).filter((pl.col("barcode") == bc) & pl.col("DNA_source").is_in(families))
        if allowed is not None:
            eligible = eligible.join(allowed, on="read_id", how="semi")
        best = {}
        bams = [
            archive / "bams" / f"barcode{bc}.{run}.bam"
            for run in ("20260708_1", "20260708_2")
        ]
        fasta = archive / "refs" / f"barcode{bc}.fasta"
    files = dict(eligible.select("read_id", "raw_relative_path").iter_rows())
    return bams, archive / "raw", read_fasta(fasta), files, best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-root", type=Path, required=True)
    parser.add_argument(
        "--barcode", type=int, choices=[15, 16, 92, 93, 94, 95], required=True
    )
    parser.add_argument(
        "--partition", choices=["all", "calibration", "test"], required=True
    )
    parser.add_argument("--dna", choices=["genome", "plasmid"], required=True)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New directory for per-C Parquet and per-read summaries",
    )
    parser.add_argument("--model", type=Path, default=ROOT / "model.pt")
    parser.add_argument(
        "--threshold", type=float, help="Override the cutoff stored for this checkpoint"
    )
    args = parser.parse_args()
    if (args.partition == "all") != (args.barcode in (93, 94)):
        parser.error(
            "Use all for barcodes 93/94, and calibration or test for labeled study barcodes"
        )
    if args.barcode in (15, 16) and args.dna != "plasmid":
        parser.error("The 15/16 cohorts contain only plasmid controls")
    if args.output.exists():
        parser.error("--output must be a new directory")
    model, model_name, cutoff = model_and_profile(args, parser)
    allowed = None
    if args.partition != "all":
        split = (
            args.study_root
            / "single_C_model_validation_20261110/results/read_partitions.parquet"
        )
        allowed = (
            pl.read_parquet(split, columns=["read_id", "partition"])
            .filter(pl.col("partition") == args.partition)
            .select("read_id")
        )
    bams, raw_root, refs, files, best = sources(args, allowed)
    masks = {}
    seen = set()
    read_rows = []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        dest = Path(tmp) / "result"
        parts_dir = dest / "per_C"
        parts_dir.mkdir(parents=True)
        pending = []
        n_pending = part = 0
        for bam in bams:
            pools = defaultdict(dict)
            with pysam.AlignmentFile(bam, check_sq=False) as handle:
                for r in handle:
                    if (
                        r.is_secondary
                        or r.is_supplementary
                        or r.query_name not in files
                    ):
                        continue
                    pool = pools[files[r.query_name]]
                    if r.query_name in pool:
                        raise ValueError(f"Duplicate primary {r.query_name}")
                    pool[r.query_name] = r
            for file, records in pools.items():
                with pod5.Reader(raw_root / file) as reader:
                    for raw in reader.reads(selection=list(records)):
                        rid = str(raw.read_id)
                        if rid in seen:
                            raise ValueError(f"Duplicated study read {rid}")
                        seen.add(rid)
                        r = records[rid]
                        seq = r.get_forward_sequence()
                        al = best.get(rid, r)
                        if best and (
                            al.infer_query_length() != len(seq)
                            or any(op == 5 for op, _ in al.cigartuples)
                            or al.get_forward_sequence() not in (None, seq)
                        ):
                            raise ValueError(
                                f"Incompatible control alignment for {rid}"
                            )
                        name = al.reference_name
                        cp, coords = aligned_positions(
                            al, len(seq), query_positions(seq, None), refs, {name}
                        )
                        pos = np.asarray([coords[q] for q in cp], dtype=np.int64)
                        if args.dna == "plasmid" and (
                            args.barcode in (15, 16)
                            or (args.barcode == 92 and name.startswith("pET21b"))
                        ):
                            key = (name, al.is_reverse)
                            if key not in masks:
                                ref = refs[name]
                                if al.is_reverse:
                                    ref = ref.translate(str.maketrans("ACGT", "TGCA"))[
                                        ::-1
                                    ]
                                masks[key] = motif_mask(ref, circular=True)
                            oriented = (
                                len(refs[name]) - 1 - pos if al.is_reverse else pos
                            )
                            keep = ~(motif_mask(seq)[cp] | masks[key][oriented])
                            cp, pos = cp[keep], pos[keep]
                        if not len(cp):
                            continue
                        info = {
                            tag: r.get_tag(tag)
                            for tag in ("ts", "ns", "mv", "sd", "sm")
                        }
                        scores = np.fromiter(
                            score_sites(model, seq, raw, info, cp, args.device),
                            dtype=np.float32,
                            count=len(cp),
                        )
                        calls = scores >= cutoff
                        strand = "-" if al.is_reverse else "+"
                        pending.append(
                            pl.DataFrame(
                                dict(
                                    query_C_pos0=cp,
                                    reference_pos0=pos,
                                    probability=scores,
                                    called_modified=calls,
                                )
                            ).with_columns(
                                pl.lit(rid).alias("read_id"),
                                pl.lit(name).alias("source_contig"),
                                pl.lit(strand).alias("strand"),
                            )
                        )
                        n_pending += len(cp)
                        read_rows.append(
                            dict(
                                read_id=rid,
                                source_contig=name,
                                C=len(cp),
                                model_C=int(calls.sum()),
                            )
                        )
                        if n_pending >= 150000:
                            pl.concat(pending).write_parquet(
                                parts_dir / f"part{part:05d}.parquet"
                            )
                            pending = []
                            n_pending = 0
                            part += 1
        if seen != files.keys():
            raise ValueError(
                f"Missing {len(files) - len(seen)} expected BAM/POD5 pairs"
            )
        if not read_rows:
            raise ValueError("No eligible sites in cohort")
        if pending:
            pl.concat(pending).write_parquet(parts_dir / f"part{part:05d}.parquet")
        reads = pl.DataFrame(read_rows)
        reads.write_parquet(dest / "reads.parquet")
        summary = (
            reads.group_by("source_contig")
            .agg(
                pl.len().alias("reads"),
                pl.col("C", "model_C").sum(),
                (pl.col("C") >= 50).sum().alias("read_burden_eligible"),
                ((pl.col("C") >= 50) & (pl.col("model_C") / pl.col("C") >= 0.25))
                .sum()
                .alias("model_high_burden_reads"),
            )
            .sort("source_contig")
        )
        summary = summary.with_columns(
            pl.lit(args.barcode).alias("barcode"),
            pl.lit(args.partition).alias("partition"),
            pl.lit(cutoff).alias("threshold"),
            (pl.col("model_C") / pl.col("C")).alias("model_C_fraction"),
        )
        summary.write_csv(dest / "summary.tsv", separator="\t")
        (dest / "profile.json").write_text(
            json.dumps({"model": model_name, "threshold": cutoff}, indent=2) + "\n"
        )
        dest.rename(args.output)
    print(json.dumps(summary.to_dicts()))


if __name__ == "__main__":
    main()
