"""Compare fresh predictions on archived POD5/BAM reads to their held-out batch scores."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("POLARS_MAX_THREADS", "4")
import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
# Same five held-out reads used for the archived CPU deployment check.
READS = [
    "dc76dd48-8ad9-4ba0-a572-1acf64dd5e44",
    "8ea46fc3-6ca7-4ece-bae3-2dfa30751faa",
    "093e9265-94b3-4422-a1d4-a605c657b0f0",
    "10375e23-2f8c-4c1f-9594-fc9a10a197fc",
    "083ae6c9-6976-4a12-8435-ca4443b7904e",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-root", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = args.study_root / "dorado_mh_read_candidates_20261108"
    sites = pl.scan_parquet(args.data / "fit/sites.parquet").filter(
        pl.col("read_id").is_in(READS)
    )
    md = (
        sites.select(
            "read_id", "barcode", "run_folder", "raw_relative_path", "partition"
        )
        .unique()
        .collect()
    )
    if md.height != len(READS) or set(md["partition"]) != {"test"}:
        raise ValueError("Expected one held-out input pair per read")
    expected = (
        pl.scan_parquet(args.data / "evaluate/test.parquet")
        .filter(pl.col("read_id").is_in(READS))
        .select("read_id", "query_C_pos0", "probability")
        .collect()
    )
    rows = []
    cut = json.loads((ROOT / "calibration.json").read_text())["threshold"]
    with tempfile.TemporaryDirectory() as tmp:
        for r in md.sort("read_id").iter_rows(named=True):
            rid = r["read_id"]
            bam = source / "bams" / f"barcode{r['barcode']}.{r['run_folder']}.bam"
            raw = source / "raw" / r["raw_relative_path"]
            original = expected.filter(pl.col("read_id") == rid).sort("query_C_pos0")
            cp = original["query_C_pos0"].to_list()
            if not cp:
                raise ValueError(f"No historical scores for {rid}")
            out = Path(tmp) / f"{rid}.tsv"
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts/predict.py"),
                    "--read-id",
                    rid,
                    "--positions",
                    ",".join(map(str, cp)),
                    "--bam",
                    str(bam),
                    "--pod5",
                    str(raw),
                    "--output",
                    str(out),
                ],
                check=True,
            )
            got = pl.read_csv(out, separator="\t")
            if got["query_C_pos0"].to_list() != cp or set(got["read_id"]) != {rid}:
                raise ValueError(f"Output site identities differ for {rid}")
            historic = original["probability"].to_numpy()
            delta = float(np.abs(got["probability"].to_numpy() - historic).max())
            mismatches = int(
                np.count_nonzero(got["called_modified"].to_numpy() != (historic >= cut))
            )
            if not np.isfinite(delta) or delta >= 1e-5 or mismatches:
                raise ValueError(
                    f"{rid}: probability delta={delta}, call mismatches={mismatches}"
                )
            rows.append(
                dict(
                    read_id=rid,
                    sites=len(cp),
                    called=int(got["called_modified"].sum()),
                    max_absolute_error=delta,
                    call_mismatches=mismatches,
                )
            )
    result = dict(
        threshold=cut,
        device="cpu",
        reads=rows,
        total_sites=sum(r["sites"] for r in rows),
        max_absolute_error=max(r["max_absolute_error"] for r in rows),
        call_mismatches=sum(r["call_mismatches"] for r in rows),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
