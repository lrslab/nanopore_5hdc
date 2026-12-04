"""Rebuild indexed feature rows from the study BAM/POD5 pairs, or verify a few reads."""

import argparse
import json
import os
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("POLARS_MAX_THREADS", "4")
import numpy as np
import pod5
import polars as pl
import pysam

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from features import auxiliary, extract


def visit_rows(study, sites, consume):
    read_count = 0
    for (archive, bam_name), table in sites.group_by(["archive", "bam_name"]):
        lookup = {}
        for (rid,), group in table.group_by("read_id"):
            lookup[rid] = (
                group["raw_relative_path"][0],
                group["chunk_index"].to_numpy(),
                group["query_C_pos0"].to_numpy(),
            )
        grouped = defaultdict(dict)
        with pysam.AlignmentFile(
            study / archive / "bams" / bam_name, check_sq=False
        ) as bam:
            for record in bam:
                rid = record.query_name
                if rid not in lookup or record.is_secondary or record.is_supplementary:
                    continue
                pool = grouped[lookup[rid][0]]
                if rid in pool:
                    raise ValueError(f"Multiple primary alignments for {rid}")
                pool[rid] = record
        seen = set()
        for raw_path, records in grouped.items():
            with pod5.Reader(study / archive / "raw" / raw_path) as reader:
                for raw in reader.reads(selection=list(records)):
                    rid = str(raw.read_id)
                    if rid in seen:
                        raise ValueError(f"Duplicate raw read {rid}")
                    seen.add(rid)
                    record = records[rid]
                    indices, positions = lookup[rid][1:]
                    seq = record.get_forward_sequence()
                    info = {
                        t: record.get_tag(t) for t in ("mv", "ts", "ns", "sm", "sd")
                    }
                    current, codes, focus, _ = extract(seq, raw, info, positions)
                    aux = auxiliary(seq, info, positions)
                    consume(
                        indices,
                        {
                            "signals.npy": current,
                            "seq_codes.npy": codes,
                            "focus.npy": focus,
                            "auxiliary.npy": aux,
                        },
                    )
        if seen != lookup.keys():
            raise ValueError(
                f"Missing {len(lookup) - len(seen)} BAM/POD5 pairs in {bam_name}"
            )
        read_count += len(seen)
    return read_count


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--study-root",
        type=Path,
        required=True,
        help="Archive with the original input BAMs and POD5 files",
    )
    ap.add_argument(
        "--data",
        type=Path,
        required=True,
        help="Bundle with the extraction index, metadata, and feature descriptions",
    )
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--check-reads",
        nargs="+",
        help="Compare selected read rows to the archived arrays",
    )
    mode.add_argument(
        "--output", type=Path, help="New directory for the four full-size NPY files"
    )
    args = ap.parse_args()
    idx = pl.scan_parquet(args.data / "raw-index/selected_sites.parquet")
    md = pl.scan_parquet(args.data / "estimate/read_metadata.parquet")
    if args.check_reads:
        idx = idx.filter(pl.col("read_id").is_in(args.check_reads))
        md = md.filter(pl.col("read_id").is_in(args.check_reads))
    idx = idx.select("chunk_index", "query_C_pos0", "read_id", "raw_relative_path")
    # Historical BAM paths contain an obsolete absolute prefix. The archive
    # directory and filename identify the same files on a relocated copy.
    md = md.select(
        "read_id",
        pl.col("bam_path").str.extract(r"([^/]+)/bams/[^/]+$", 1).alias("archive"),
        pl.col("bam_path").str.split("/").list.last().alias("bam_name"),
    )
    sites = idx.join(md, on="read_id", how="left", validate="m:1").collect()
    if sites["archive"].null_count() or sites["bam_name"].null_count():
        raise ValueError("Some indexed reads lack their source BAM")
    if args.check_reads and set(sites["read_id"].unique()) != set(args.check_reads):
        raise ValueError("A requested UUID is absent from the extraction index")
    spec = json.loads((ROOT / "provenance/feature_validation.json").read_text())[
        "arrays"
    ]
    if args.check_reads:
        arrays = {key: np.load(args.data / "fit" / key, mmap_mode="r") for key in spec}

        def compare(rows, values):
            for name, values_for_column in values.items():
                np.testing.assert_array_equal(
                    values_for_column, arrays[name][rows], err_msg=name
                )

        read_count = visit_rows(args.study_root, sites, compare)
    else:
        if args.output.exists():
            ap.error("--output must be a new directory")
        count = sites.height
        if (
            sites["chunk_index"].n_unique() != count
            or sites["chunk_index"].min() != 0
            or sites["chunk_index"].max() != count - 1
        ):
            raise ValueError(
                "The full extraction index must cover every output row exactly once"
            )
        args.output.parent.mkdir(exist_ok=True, parents=True)
        with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
            dest = Path(tmp) / "features"
            dest.mkdir()
            arrays = {}
            for name, shape in spec.items():
                if shape["shape"][0] != count:
                    raise ValueError(f"{name}: incompatible extraction index length")
                arrays[name] = np.lib.format.open_memmap(
                    dest / name,
                    mode="w+",
                    dtype=shape["dtype"],
                    shape=tuple(shape["shape"]),
                )

            def save(rows, values):
                for name, array in values.items():
                    arrays[name][rows] = array

            read_count = visit_rows(args.study_root, sites, save)
            for buf in arrays.values():
                buf.flush()
            dest.rename(args.output)
    print(
        json.dumps(
            dict(reads=read_count, sites=sites.height, arrays=list(spec), passed=True)
        )
    )


if __name__ == "__main__":
    main()
