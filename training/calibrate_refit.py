"""Choose a refit's operating threshold on the original reserved calibration positives."""

import argparse
import json
import os
import tempfile
from pathlib import Path

os.environ.setdefault("POLARS_MAX_THREADS", "4")

import numpy as np
import polars as pl
import torch

from site_scores import score_models

ROOT = Path(__file__).resolve().parents[1]


def recall_cutoff(scores, target_true_positives):
    """Largest observed float32 cutoff reaching the requested count under >=."""
    if not 0 < target_true_positives <= len(scores) or not np.isfinite(scores).all():
        raise ValueError("Invalid calibration target or scores")
    rank = len(scores) - target_true_positives
    return float(np.partition(scores, rank)[rank])


def calibrate(data, checkpoint, device):
    policy = json.loads((ROOT / "config/refit_calibration.json").read_text())
    if checkpoint.with_name("calibration.json").is_file():
        raise ValueError(
            "The released checkpoint already has its frozen calibration.json"
        )
    metadata = json.loads(checkpoint.with_name("metadata.json").read_text())
    if (
        metadata["run_id"] != "final"
        or metadata["final_calibration_used"]
        or metadata["final_test_used"]
    ):
        raise ValueError("Expected a final checkpoint trained on the fit partition")
    sites = (
        pl.scan_parquet(data / "fit/sites.parquet")
        .filter((pl.col("partition") == "calibration") & (pl.col("label") == 1))
        .select("read_id", "query_C_pos0", "chunk_index", "parent_id")
        .sort("read_id", "query_C_pos0")
        .collect()
    )
    if sites.height != policy["positive_sites"]:
        raise ValueError(
            "The calibration positives differ from the frozen, non-test study cohort"
        )
    model = torch.jit.load(str(checkpoint), map_location=device).eval()
    (scores,) = score_models([model], data, sites["chunk_index"].to_numpy(), device)
    cutoff = recall_cutoff(scores, policy["target_true_positives"])
    return {
        **policy,
        "threshold": cutoff,
        "partition": "calibration",
        "test_used": False,
        "positive_parents": sites["parent_id"].n_unique(),
        "positive_calls_at_reference_threshold": int(
            (scores >= policy["reference_threshold"]).sum()
        ),
        "positive_calls_at_threshold": int((scores >= cutoff).sum()),
        "tied_at_threshold": int((scores == cutoff).sum()),
        "score_device": device,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument(
        "--model",
        type=Path,
        required=True,
        help="Final refit model.pt with its training metadata.json",
    )
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    path = args.model.resolve().with_name("refit_calibration.json")
    profile = calibrate(args.data, args.model.resolve(), args.device)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        staged.write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")
        staged.replace(path)
    print(json.dumps(profile), flush=True)


if __name__ == "__main__":
    main()
