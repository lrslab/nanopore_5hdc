"""Compare the paper model with a retrained model at the paper and retrained cutoffs."""

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("POLARS_MAX_THREADS", "4")
import numpy as np
import polars as pl
import torch

from site_scores import score_models

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from refit_profile import checkpoint_name, load_refit_profile  # noqa: E402


def metrics(called, positive, weights):
    pos_tp = int(called[positive].sum())
    estimated_fp = float(weights[~positive & called].sum())
    return dict(
        positive_called=pos_tp,
        positive_recall=pos_tp / int(positive.sum()),
        sampled_negative_called=int(called[~positive].sum()),
        weighted_negative_FPR=estimated_fp / weights[~positive].sum(),
        estimated_population_FP=estimated_fp,
        estimated_precision=pos_tp / (pos_tp + estimated_fp)
        if pos_tp + estimated_fp
        else None,
    )


def paired_recall(sites, reference, candidate):
    # Resample entire positive parents; all positive C sites on a parent stay together.
    pos = sites["label"].to_numpy() == 1
    parents = (
        sites.filter(pl.col("label") == 1)
        .select("parent_id")
        .with_columns(
            pl.Series(
                "difference",
                candidate[pos].astype(np.int64) - reference[pos].astype(np.int64),
            )
        )
        .group_by("parent_id")
        .agg(pl.len().alias("n"), pl.col("difference").sum())
        .sort("parent_id")
    )
    n = parents["n"].to_numpy()
    delta = parents["difference"].to_numpy()
    rng = np.random.default_rng(20261120)
    sample = rng.integers(0, len(n), size=(2000, len(n)))
    interval = np.quantile(
        delta[sample].sum(axis=1) / n[sample].sum(axis=1), [0.025, 0.975]
    )
    return dict(
        positive_parents=len(n),
        recovered_vs_reference=int((candidate & ~reference & pos).sum()),
        lost_vs_reference=int((reference & ~candidate & pos).sum()),
        difference=float(delta.sum() / n.sum()),
        parent_bootstrap_95=[float(v) for v in interval],
        resamples=2000,
        seed=20261120,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument(
        "--model", type=Path, required=True, help="Final independently fitted model.pt"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--partition", choices=["calibration", "test"], default="test")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    release = ROOT / "model.pt"
    release_profile = json.loads((ROOT / "calibration.json").read_text())
    cutoff = release_profile["threshold"]
    refit_profile = load_refit_profile(args.model)
    models = [
        torch.jit.load(str(path), map_location=args.device).eval()
        for path in (release, args.model)
    ]
    original, fitted = [m.state_dict() for m in models]
    if original.keys() != fitted.keys():
        raise ValueError("Refit state dictionary differs in structure")
    equal = sum(torch.equal(v, fitted[k]) for k, v in original.items())
    sites = (
        pl.scan_parquet(args.data / "fit/sites.parquet")
        .filter(pl.col("partition") == args.partition)
        .select(
            "chunk_index", "parent_id", "label", "population_weight", "source_contig"
        )
        .collect()
    )
    scores = score_models(
        models, args.data, sites["chunk_index"].to_numpy(), args.device
    )
    pos = sites["label"].to_numpy() == 1
    weight = sites["population_weight"].to_numpy()
    calls = dict(release=scores[0] >= cutoff, refit=scores[1] >= cutoff)
    result = dict(
        partition=args.partition,
        threshold=cutoff,
        release_model=checkpoint_name(release),
        refit_model=checkpoint_name(args.model),
        equal_state_tensors=equal,
        total_state_tensors=len(original),
        positive_C=int(pos.sum()),
        sampled_negative_C=int((~pos).sum()),
        weighted_negative_C=float(weight[~pos].sum()),
        call_disagreements=int(np.count_nonzero(calls["release"] != calls["refit"])),
        raw_paired_recall=paired_recall(sites, calls["release"], calls["refit"]),
    )
    if refit_profile is not None:
        calls["refit_calibrated"] = scores[1] >= refit_profile["threshold"]
        result["refit_threshold"] = refit_profile["threshold"]
        result["calibrated_paired_recall"] = paired_recall(
            sites, calls["release"], calls["refit_calibrated"]
        )
        result["calibrated_call_disagreements"] = int(
            np.count_nonzero(calls["release"] != calls["refit_calibrated"])
        )
    result["scores"] = {
        key: metrics(value, pos, weight) for key, value in calls.items()
    }
    sources = sites["source_contig"].to_numpy()
    result["by_source"] = {}
    for name in sorted(set(sources)):
        keep = sources == name
        result["by_source"][name] = dict(
            positive_C=int(pos[keep].sum()),
            sampled_negative_C=int((~pos[keep]).sum()),
            scores={
                key: metrics(value[keep], pos[keep], weight[keep])
                for key, value in calls.items()
            },
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                key: result[key]
                for key in [
                    "partition",
                    "refit_model",
                    "positive_C",
                    "sampled_negative_C",
                    "scores",
                ]
            }
        )
    )


if __name__ == "__main__":
    main()
