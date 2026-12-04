"""Call individual query cytosines from a Dorado move-bearing BAM and matching POD5."""

import argparse
import csv
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pod5
import pysam
import torch
from torch.nn import functional as F

from features import chunk_starts, normalized
from refit_profile import checkpoint_name, load_refit_profile

ROOT = Path(__file__).resolve().parents[1]
FIELDS = (
    "read_id",
    "query_C_pos0",
    "reference_name",
    "reference_pos0",
    "strand",
    "probability",
    "called_modified",
    "threshold",
    "Q_annotation",
    "model",
)


def read_fasta(path):
    records = {}
    name = None
    with path.open(encoding="ascii") as handle:
        for line in handle:
            line = line.strip()
            if line.startswith(">"):
                name = line[1:].split()[0]
                if name in records:
                    raise ValueError(f"Duplicate reference {name}")
                records[name] = []
            elif line:
                if name is None:
                    raise ValueError("Expected a FASTA header")
                records[name].append(line.upper())
    return {name: "".join(parts) for name, parts in records.items()}


def query_positions(seq, positions):
    if positions is None:
        return (
            np.flatnonzero(np.frombuffer(seq.encode("ascii"), dtype="S1")[4:-4] == b"C")
            + 4
        )
    if any(q < 4 or q >= len(seq) - 4 or seq[q] != "C" for q in positions):
        raise ValueError(
            "Each requested position must be a forward-query C with four flanking bases on both sides"
        )
    return np.asarray(positions, dtype=np.int64)


def aligned_positions(record, length, positions, references, circular):
    if record.is_unmapped:
        return (positions if references is None else positions[:0]), {}
    name = record.reference_name
    pairs = {
        length - 1 - q if record.is_reverse else q: rp
        for q, rp in record.get_aligned_pairs(matches_only=True)
    }
    if references is None:
        return positions, pairs
    reference = references[name]
    if not reference:
        raise ValueError(f"Empty FASTA sequence for {name}")
    if name in circular:
        pairs = {q: rp % len(reference) for q, rp in pairs.items()}
    elif record.header.get_reference_length(name) != len(reference):
        raise ValueError(f"BAM and FASTA lengths differ for {name}")
    keep = []
    seen = set()
    expected = "G" if record.is_reverse else "C"
    for q in sorted(positions) if name in circular else positions:
        rp = pairs.get(q)
        if (
            rp is not None
            and reference[rp] == expected
            and (name not in circular or rp not in seen)
        ):
            keep.append(q)
            seen.add(rp)
    return np.asarray(keep, dtype=np.int64), pairs


def score_sites(model, seq, raw, info, positions, device):
    # Use the study's Dorado rough scaling once per read. Build bounded batches
    # with the same chunk choice and repeat padding as the original extractor.
    signal, mapping, codes, _ = normalized(seq, raw, info)
    starts = chunk_starts(mapping, codes)
    padded = np.pad(codes, (4, 4), constant_values=4)
    frame_map = mapping // 6
    with torch.inference_mode():
        for offset in range(0, len(positions), 512):
            cp = positions[offset : offset + 512]
            hit = mapping[cp]
            start = starts[np.searchsorted(starts + 288, hit, side="left")]
            end = np.minimum(start + 384, len(signal))
            current = signal[start[:, None] + np.arange(384) % (end - start)[:, None]]
            frame_counts = (end // 6 - start // 6)[:, None]
            if np.any(frame_counts <= 0):
                raise ValueError("A signal chunk contains no full stride")
            frames = start[:, None] // 6 + np.arange(64) % frame_counts
            bases = np.clip(
                np.searchsorted(frame_map, frames, side="right") - 1, 0, len(seq) - 1
            )
            kmer = padded[bases[:, None, :] + np.arange(9)[None, :, None]]
            duration = np.maximum(mapping[bases + 1] - mapping[bases], 1)
            phase = np.clip((frames * 6 - mapping[bases]) / duration, 0, 1)
            aux = np.stack((np.log1p(duration) / np.log(7.0), phase), axis=1).astype(
                np.float32
            )
            focus = (hit - start) // 6
            kmer = torch.as_tensor(kmer, dtype=torch.long, device=device)
            sequence = (
                F.one_hot(kmer, num_classes=5)[..., :4]
                .permute(0, 1, 3, 2)
                .reshape(-1, 36, 64)
                .float()
            )
            logits = model(
                torch.as_tensor(current, device=device).unsqueeze(1),
                sequence,
                torch.as_tensor(aux, device=device),
                torch.as_tensor(focus, device=device),
            )
            yield from logits.softmax(1)[:, 1].cpu().tolist()


def model_and_profile(args, parser):
    path = args.model.resolve()
    threshold = args.threshold
    if threshold is None:
        if path.name != "model.pt" and path.with_name("model.pt").is_file():
            parser.error(
                "This directory contains another model.pt. "
                "Pass --threshold for the selected model."
            )
        release_profile = path.with_name("calibration.json")
        if (
            release_profile.is_file()
            and path.with_name("refit_calibration.json").is_file()
        ):
            parser.error(
                "Both calibration profiles are present. "
                "Keep each model with its own profile or pass --threshold."
            )
        if release_profile.is_file():
            profile = json.loads(release_profile.read_text(encoding="utf-8"))
        else:
            try:
                profile = load_refit_profile(path)
            except ValueError as exc:
                parser.error(str(exc))
            if profile is None:
                parser.error(
                    "Keep the calibration profile beside the model or pass --threshold."
                )
        threshold = profile.get("threshold")
    if type(threshold) not in (int, float) or not 0 <= threshold <= 1:
        parser.error("The threshold must be between zero and one")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = torch.jit.load(str(path), map_location=args.device).eval()
    return model, checkpoint_name(path), threshold


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bam", type=Path, required=True)
    parser.add_argument(
        "--pod5",
        type=Path,
        required=True,
        help="POD5 file or directory (searched recursively)",
    )
    ids = parser.add_mutually_exclusive_group()
    ids.add_argument(
        "--read-id",
        help="One original read UUID; default processes all primary records",
    )
    ids.add_argument(
        "--read-ids", type=Path, help="Text file with one query UUID per line"
    )
    parser.add_argument(
        "--positions",
        help="Comma-separated forward-query C offsets, zero-based (one read only)",
    )
    parser.add_argument(
        "--reference",
        type=Path,
        help="Keep only aligned query Cs matching the supplied FASTA",
    )
    parser.add_argument(
        "--circular-contig",
        action="append",
        default=[],
        help="Fold coordinates modulo this single-copy reference and keep the first query hit",
    )
    parser.add_argument("--model", type=Path, default=ROOT / "model.pt")
    parser.add_argument(
        "--threshold",
        type=float,
        help="Override the cutoff stored for this checkpoint",
    )
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.positions is not None and not args.read_id:
        parser.error("--positions requires --read-id")
    if args.circular_contig and not args.reference:
        parser.error("--circular-contig requires a single-copy --reference FASTA")
    requested = None
    if args.positions is not None:
        try:
            requested = [int(x) for x in args.positions.split(",")]
        except ValueError:
            parser.error("Expected comma-separated integer positions")
        if len(requested) != len(set(requested)):
            parser.error("Duplicate query position")
    wanted = {args.read_id} if args.read_id else None
    if args.read_ids:
        wanted = set(args.read_ids.read_text().split())
        if not wanted:
            parser.error("Empty --read-ids file")
    if args.output.exists() and any(
        args.output.samefile(p)
        for p in (args.bam, args.pod5, args.model, args.reference, args.read_ids)
        if p
    ):
        parser.error("Output path points to an input file")
    refs = read_fasta(args.reference) if args.reference else None
    circular = set(args.circular_contig)
    if circular and not circular <= refs.keys():
        parser.error("A circular contig name is absent from the FASTA")
    model, model_name, threshold = model_and_profile(args, parser)
    seen = set()
    n_sites = n_called = 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        staged = Path(tmp) / "calls.tsv"
        with (
            pysam.AlignmentFile(args.bam, check_sq=False) as bam,
            pod5.DatasetReader(args.pod5, recursive=True) as reads,
            staged.open("w", encoding="utf-8", newline="") as out,
        ):
            if reads.has_duplicate():
                raise ValueError("POD5 input contains duplicate read UUIDs")
            writer = csv.writer(out, delimiter="\t", lineterminator="\n")
            writer.writerow(FIELDS)
            for record in bam:
                rid = record.query_name
                if (
                    record.is_secondary
                    or record.is_supplementary
                    or (wanted is not None and rid not in wanted)
                ):
                    continue
                if rid in seen:
                    raise ValueError(f"{rid}: multiple primary BAM records")
                seen.add(rid)
                seq = record.get_forward_sequence()
                if not seq or set(seq) - set("ACGT"):
                    raise ValueError(
                        f"{rid}: full canonical A/C/G/T basecall required for rough scaling"
                    )
                positions = query_positions(seq, requested)
                positions, refmap = aligned_positions(
                    record, len(seq), positions, refs, circular
                )
                if not len(positions):
                    continue
                missing = [
                    t for t in ("mv", "ts", "ns", "sm", "sd") if not record.has_tag(t)
                ]
                if missing:
                    raise ValueError(
                        f"{rid}: required BAM tags missing: {', '.join(missing)}"
                    )
                info = {t: record.get_tag(t) for t in ("mv", "ts", "ns", "sm", "sd")}
                raw = reads.get_read(rid)
                if raw is None:
                    raise ValueError(
                        f"{rid}: no matching raw read in the supplied POD5"
                    )
                if not (
                    0 <= info["ts"] < info["ns"] <= raw.num_samples
                    and info["sd"] > 0
                    and info["mv"][0] == 6
                ):
                    raise ValueError(
                        f"{rid}: incompatible move stride, raw interval or scale"
                    )
                scores = score_sites(model, seq, raw, info, positions, args.device)
                strand = "" if record.is_unmapped else "-" if record.is_reverse else "+"
                quality = record.get_tag("qs") if record.has_tag("qs") else ""
                for q, score in zip(positions, scores, strict=True):
                    called = int(score >= threshold)
                    writer.writerow(
                        (
                            rid,
                            int(q),
                            record.reference_name or "",
                            refmap.get(q, ""),
                            strand,
                            score,
                            called,
                            threshold,
                            quality,
                            model_name,
                        )
                    )
                    n_sites += 1
                    n_called += called
        if wanted is not None and wanted != seen:
            missing = sorted(wanted - seen)
            raise ValueError(
                f"{len(missing)} requested UUID(s) absent from primary BAM records, e.g. {missing[0]}"
            )
        os.replace(staged, args.output)
    print(
        json.dumps(
            dict(
                reads=len(seen),
                C=n_sites,
                called_modified=n_called,
                threshold=threshold,
                model=model_name,
            )
        )
    )


if __name__ == "__main__":
    main()
