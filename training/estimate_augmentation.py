"""Freeze one conservative affine augmentation rule from training negatives only."""

import os

os.environ.setdefault("POLARS_MAX_THREADS", "4")
from pathlib import Path
import json, itertools, argparse
import numpy as np, polars as pl
from sklearn.linear_model import HuberRegressor

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--data", type=Path, required=True)
parser.add_argument(
    "--output",
    type=Path,
    required=True,
    help="A new directory for the fitted amplitudes",
)
args = parser.parse_args()
outdir = args.output
outdir.mkdir(parents=True, exist_ok=False)
cfg = json.loads((ROOT / "config/protocol.json").read_text())
rule = cfg["augmentation"]
s = pl.read_parquet(args.data / "fit/sites.parquet")
neg = s.filter((pl.col("partition") == "fit") & (pl.col("label") == 0))
assert not neg.filter(~pl.col("barcode").is_in([92, 15, 16])).height
md = pl.read_parquet(args.data / "estimate/read_metadata.parquet").select(
    "read_id",
    pl.col("run_group").str.split("_dna_").list.first().alias("acquisition_run"),
)
sig = np.load(args.data / "fit/signals.npy", mmap_mode="r")
focus = np.load(args.data / "fit/focus.npy", mmap_mode="r")
ctx = np.load(args.data / "estimate/exact_context.npy", mmap_mode="r")
ix = neg["chunk_index"].to_numpy()
levels = []
contexts = []
for j in range(0, len(ix), 100000):
    z = ix[j : j + 100000]
    start = focus[z].astype(np.int64) * 6
    assert (start + 6 <= sig.shape[1]).all()
    levels.append(
        sig[z[:, None], start[:, None] + np.arange(6)].mean(1, dtype=np.float64)
    )
    contexts.append(ctx[z].astype(np.int64) @ (4 ** np.arange(8, -1, -1)))
proxy = (
    neg.select("chunk_index", "read_id", "barcode", "source_contig")
    .with_columns(
        pl.Series("context9", np.concatenate(contexts)),
        pl.Series("current_first6_mean", np.concatenate(levels)),
    )
    .join(md, on="read_id", validate="m:1")
)
assert proxy["current_first6_mean"].is_finite().all()
assert not proxy["acquisition_run"].null_count()
proxy.write_parquet(outdir / "training_negative_current_proxy.parquet")
reports = []
for fold in list(range(5)) + ["final"]:
    if fold == "final":
        d = proxy
    else:
        roles = pl.read_parquet(args.data / f"folds/roles_2026111002_{fold}.parquet")
        allowed = roles.filter(pl.col("role") == "train").select("read_id")
        d = proxy.join(allowed, on="read_id", validate="m:1")
    assert d.height
    # Give each read one contribution per context before estimating run medians.
    perread = d.group_by(
        ["read_id", "source_contig", "acquisition_run", "context9"]
    ).agg(pl.col("current_first6_mean").mean())
    med = (
        perread.group_by(["source_contig", "acquisition_run", "context9"])
        .agg(
            pl.len().alias("reads"),
            pl.col("current_first6_mean").median().alias("level"),
        )
        .filter(pl.col("reads") >= rule["minimum_reads_per_context_per_group"])
    )
    pairs = []
    omitted = []
    for source in sorted(med["source_contig"].unique()):
        sub = med.filter(pl.col("source_contig") == source)
        for run1, run2 in itertools.combinations(
            sorted(sub["acquisition_run"].unique()), 2
        ):
            left = sub.filter(pl.col("acquisition_run") == run1).select(
                "context9", pl.col("level").alias("x")
            )
            right = sub.filter(pl.col("acquisition_run") == run2).select(
                "context9", pl.col("level").alias("y")
            )
            z = left.join(right, on="context9", validate="1:1")
            item = dict(source=source, run1=run1, run2=run2, paired_contexts=z.height)
            if z.height < rule["minimum_paired_contexts"]:
                omitted.append(item)
                continue
            x = z["x"].to_numpy()
            y = z["y"].to_numpy()
            fit = HuberRegressor(epsilon=1.35, alpha=0, max_iter=1000, tol=1e-7).fit(
                x[:, None], y
            )
            a = float(fit.coef_[0])
            b = float(fit.intercept_)
            assert a > 0 and np.isfinite(a + b)
            pairs.append(
                dict(
                    **item,
                    slope=a,
                    offset=b,
                    median_absolute_fit_residual=float(
                        np.median(np.abs(y - a * x - b))
                    ),
                    iterations=int(fit.n_iter_),
                )
            )
    assert pairs, (
        "No supported same-context negative comparisons; do not invent amplitudes"
    )
    q = np.quantile(d["current_first6_mean"].to_numpy(), [0.25, 0.75])
    robust_sd = float((q[1] - q[0]) / 1.349)
    assert robust_sd > 0
    observed_log_scale = max(abs(np.log(r["slope"])) for r in pairs)
    observed_offset = max(abs(r["offset"]) for r in pairs)
    log_bound = float(min(np.log(rule["scale_cap"]), observed_log_scale))
    offset_bound = float(
        min(
            rule["offset_cap_fraction_of_robust_current_SD"] * robust_sd,
            observed_offset,
        )
    )
    out = dict(
        fold=fold,
        negative_C=d.height,
        negative_reads=d["read_id"].n_unique(),
        identity_read_probability=rule["identity_read_probability"],
        log_scale_halfwidth=log_bound,
        scale_low=float(np.exp(-log_bound)),
        scale_high=float(np.exp(log_bound)),
        offset_halfwidth=offset_bound,
        robust_current_SD=robust_sd,
        observed_log_scale_max=float(observed_log_scale),
        observed_offset_max=float(observed_offset),
        supported_pairs=pairs,
        insufficient_support_pairs=omitted,
        calibration_or_test_used=False,
        positive_data_used=False,
        estimate_only_support_thresholds_not_training_filters=True,
    )
    path = (
        outdir
        / f"augmentation_{'final' if fold == 'final' else 'fold' + str(fold)}.json"
    )
    path.write_text(json.dumps(out, indent=2) + "\n")
    reference = json.loads((ROOT / "config" / path.name).read_text())
    if not np.allclose(
        [log_bound, offset_bound],
        [reference["log_scale_halfwidth"], reference["offset_halfwidth"]],
        rtol=1e-7,
        atol=1e-9,
    ):
        raise ValueError(
            f"Estimated augmentation does not match the frozen amplitudes for {fold}"
        )
    reports.append(
        {
            k: out[k]
            for k in [
                "fold",
                "negative_C",
                "negative_reads",
                "scale_low",
                "scale_high",
                "offset_halfwidth",
                "robust_current_SD",
            ]
        }
    )
pl.DataFrame([{**r, "fold": str(r["fold"])} for r in reports]).write_csv(
    outdir / "augmentation_amplitudes.tsv", separator="\t"
)
(outdir / "augmentation_preparation_validation.json").write_text(
    json.dumps(
        dict(
            passed=True,
            fit_negative_C=proxy.height,
            amplitude_configurations=6,
            estimator="matched DNA/9mer negative context medians; Huber affine fits across acquisition runs",
            augmentation_bound_fitted_to_training_portion_only=True,
            all_baseline_sites_and_partitions_retained=True,
            run_balancing=False,
            Q_filter=False,
        ),
        indent=2,
    )
    + "\n"
)
print(pl.DataFrame([{**r, "fold": str(r["fold"])} for r in reports]))
