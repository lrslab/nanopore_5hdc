"""Generate two synthetic nanopore reads and predict modified Cs with the paper model."""

import argparse
import csv
import json
import subprocess
import sys
import tempfile
from array import array
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID

import numpy as np
import pod5
import pysam

ROOT = Path(__file__).resolve().parents[1]


def create_inputs(out):
    rng = np.random.default_rng(1729)
    stamp = datetime(2026, 1, 1, tzinfo=timezone.utc)
    run = pod5.RunInfo(
        acquisition_id="synthetic",
        acquisition_start_time=stamp,
        adc_max=2047,
        adc_min=-2048,
        context_tags={},
        experiment_name="fixture",
        flow_cell_id="fixture",
        flow_cell_product_code="fixture",
        protocol_name="fixture",
        protocol_run_id="fixture",
        protocol_start_time=stamp,
        sample_id="synthetic",
        sample_rate=5000,
        sequencing_kit="fixture",
        sequencer_position="fixture",
        sequencer_position_type="fixture",
        software="fixture",
        system_name="fixture",
        system_type="fixture",
        tracking_id={},
    )
    seqs = ["".join(rng.choice(list("ACGT"), n)) for n in (116, 137)]
    revcomp = seqs[1].translate(str.maketrans("ACGT", "TGCA"))[::-1]
    ref = seqs[0] + "AAAA" + revcomp
    (out / "reference.fa").write_text(">example\n" + ref + "\n", encoding="ascii")
    header = {"HD": {"VN": "1.6"}, "SQ": [{"SN": "example", "LN": len(ref)}]}
    ids = []
    with (
        pod5.Writer(out / "reads.pod5") as writer,
        pysam.AlignmentFile(out / "moves.bam", "wb", header=header) as bam,
    ):
        for i, seq in enumerate(seqs):
            rid = UUID(f"00000000-0000-4000-8000-{i + 1:012d}")
            ids.append(str(rid))
            dwell = rng.integers(1, 5, size=len(seq))
            starts = np.r_[0, np.cumsum(dwell)[:-1]]
            moves = np.zeros(dwell.sum(), dtype=np.int8)
            moves[starts] = 1
            levels = np.repeat(rng.normal(500, 70, len(seq)), dwell * 6)
            adc = (
                np.r_[np.full(12, 480), levels + rng.normal(0, 6, len(levels))]
                .round()
                .astype(np.int16)
            )
            writer.add_read(
                pod5.Read(
                    read_id=rid,
                    pore=pod5.Pore(i + 1, 1, "synthetic"),
                    calibration=pod5.Calibration(0, 0.15),
                    read_number=i + 1,
                    start_sample=0,
                    median_before=75.0,
                    end_reason=pod5.EndReason(pod5.EndReasonEnum.UNKNOWN, False),
                    run_info=run,
                    signal=adc,
                )
            )
            r = pysam.AlignedSegment(bam.header)
            r.query_name = str(rid)
            r.query_sequence = seq if i == 0 else revcomp
            r.flag = 16 if i else 0
            r.reference_id = 0
            r.reference_start = 0 if i == 0 else len(seqs[0]) + 4
            r.cigar = [(0, len(seq))]
            r.mapping_quality = 60
            r.set_tag("mv", array("b", [6, *moves]))
            for tag, value in (
                ("ts", 12),
                ("ns", len(adc)),
                ("sm", 75.0),
                ("sd", 12.0),
            ):
                r.set_tag(tag, value)
            bam.write(r)
    return ids


def run(out):
    create_inputs(out)
    calls = out / "calls.tsv"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/predict.py"),
            "--bam",
            str(out / "moves.bam"),
            "--pod5",
            str(out / "reads.pod5"),
            "--reference",
            str(out / "reference.fa"),
            "--output",
            str(calls),
        ],
        check=True,
    )
    with calls.open() as f, (ROOT / "examples/expected.tsv").open() as g:
        got = list(csv.DictReader(f, delimiter="\t"))
        expected = list(csv.DictReader(g, delimiter="\t"))
    keys = ("read_id", "query_C_pos0", "reference_pos0", "strand", "called_modified")
    if [tuple(row[k] for k in keys) for row in got] != [
        tuple(row[k] for k in keys) for row in expected
    ]:
        raise ValueError(
            "C coordinates, strand or calls differ from the released predictor"
        )
    delta = max(
        abs(float(a["probability"]) - float(b["probability"]))
        for a, b in zip(got, expected, strict=True)
    )
    if delta >= 1e-5 or not np.isfinite(delta):
        raise ValueError(f"Probability difference {delta} exceeds tolerance")
    print(
        json.dumps(
            dict(
                synthetic_reads=2, sites=len(got), max_absolute_error=delta, passed=True
            )
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Keep the generated BAM, POD5, reference and calls in a new directory",
    )
    args = parser.parse_args()
    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=False)
        run(args.output_dir)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            run(Path(tmp))
