"""Train the nanopore_5hdc model on the prepared study data."""

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("POLARS_MAX_THREADS", "4")
# cuBLAS reads this before its first CUDA context is created.
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import numpy as np
import polars as pl
import torch
from sklearn.metrics import roc_curve
from torch.nn import functional as F

from augmentation import affine, epoch_parameters
from model import make_model

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--data", type=Path, required=True, help="Prepared study inputs")
parser.add_argument(
    "--output",
    type=Path,
    required=True,
    help="Parent directory for new run directories",
)
mode = parser.add_mutually_exclusive_group(required=True)
mode.add_argument(
    "--fold", type=int, choices=range(5), help="Development fold 0 through 4"
)
mode.add_argument(
    "--final", action="store_true", help="Train for 94 epochs on all training reads"
)
mode.add_argument(
    "--from-folds",
    action="store_true",
    help="Final fit using the median selected epoch from five new runs",
)
args = parser.parse_args()
cfg = json.loads((ROOT / "config/protocol.json").read_text())
recipe = json.loads((ROOT / "config/fit.json").read_text())
args.split = recipe["split_seed"]
args.seed = recipe["initialization_seed"]
fold = args.fold if args.fold is not None else 0
final = args.final or args.from_folds
epochs = recipe["selected_epoch"] if final else cfg["epochs_max"]
if args.from_folds:
    records = [
        json.loads((args.output / f"fold{i}" / "metadata.json").read_text())
        for i in range(5)
    ]
    for i, record in enumerate(records):
        if (
            record["fold"],
            record["run_id"],
            record["initialization_seed"],
            record["split_seed"],
        ) != (i, f"fold{i}", args.seed, args.split):
            parser.error(f"Fold {i} metadata does not match this recipe.")
    epochs = round(statistics.median(r["selected_epoch"] for r in records))
if not torch.cuda.is_available():
    parser.error("Training requires a CUDA GPU. CPU inference uses scripts/predict.py.")
features = args.data / "fit"
assert json.loads((features / "feature_validation.json").read_text())["passed"]
run_id = "final" if final else f"fold{fold}"
O = args.output / run_id
O.mkdir(parents=True, exist_ok=False)
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.deterministic = True
torch.set_num_threads(8)
torch.backends.cudnn.benchmark = False
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
seed = args.seed
rng = np.random.default_rng(seed)
torch.manual_seed(seed)
s = pl.read_parquet(features / "sites.parquet").filter(pl.col("partition") == "fit")
if final:
    s = s.with_columns(pl.lit("train").alias("role"))
else:
    roles = pl.read_parquet(args.data / "folds" / f"roles_{args.split}_{fold}.parquet")
    s = s.join(roles, on="read_id", validate="m:1")
assert not s.filter((pl.col("label") == 1) & (pl.col("barcode") != 95)).height
assert not s.filter(pl.col("barcode").is_in([93, 94, 96])).height
assert s.group_by("parent_id").agg(pl.col("role").n_unique().alias("n"))["n"].max() == 1
tr = s.filter(pl.col("role") == "train")
val = s.filter(pl.col("role") == "validation")
test = s.filter(pl.col("role") == "test")
assert not (
    set(tr["parent_id"]) & set(val["parent_id"])
    | set(tr["parent_id"]) & set(test["parent_id"])
    | set(val["parent_id"]) & set(test["parent_id"])
)
s.group_by(["role", "barcode", "source_contig", "label"]).agg(
    pl.len().alias("C"), pl.col("read_id").n_unique().alias("reads")
).write_csv(O / "actual_cohort.tsv", separator="\t")
augfile = (
    ROOT
    / "config"
    / ("augmentation_final.json" if final else f"augmentation_fold{fold}.json")
)
augcfg = json.loads(augfile.read_text())
assert not augcfg["calibration_or_test_used"] and not augcfg["positive_data_used"]
# Stored old probabilities are excluded from all model and training-sampling inputs.
sig = torch.as_tensor(np.load(features / "signals.npy", mmap_mode="r"), device="cuda")
codes = torch.as_tensor(
    np.load(features / "seq_codes.npy", mmap_mode="r"), device="cuda", dtype=torch.uint8
)
aux = torch.as_tensor(np.load(features / "auxiliary.npy", mmap_mode="r"), device="cuda")
focus = torch.as_tensor(
    np.load(features / "focus.npy", mmap_mode="r"), device="cuda", dtype=torch.long
)
read_ids, read_inverse = np.unique(tr["read_id"].to_numpy(), return_inverse=True)
row_read = np.full(len(sig), -1, np.int64)
row_read[tr["chunk_index"].to_numpy()] = read_inverse
row_read = torch.as_tensor(row_read, device="cuda")
aug_scales = torch.ones(len(read_ids), device="cuda")
aug_offsets = torch.zeros(len(read_ids), device="cuda")
aug_history = []
print(
    "DATA",
    json.dumps(
        dict(
            fold=fold,
            train_C=tr.height,
            validation_C=val.height,
            test_sample_C=test.height,
            train_reads=tr["read_id"].n_unique(),
            validation_reads=val["read_id"].n_unique(),
            test_reads=test["read_id"].n_unique(),
            cuda_device=torch.cuda.get_device_name(0),
        )
    ),
    flush=True,
)


def inputs(ix, augment=False):
    ix = torch.as_tensor(np.asarray(ix, dtype=np.int64), device="cuda")
    ss = sig[ix].unsqueeze(1)
    kk = codes[ix].long()
    aa = aux[ix]
    ff = focus[ix]
    if augment:
        assert model.training
        ss = affine(ss, row_read[ix], aug_scales, aug_offsets)
    q = (
        F.one_hot(kk, num_classes=5)[..., :4]
        .permute(0, 1, 3, 2)
        .reshape(-1, 36, 64)
        .float()
    )
    return ss, q, aa, ff


def scores(model, ix):
    model.eval()
    out = []
    with torch.inference_mode():
        for j in range(0, len(ix), 1024):
            out.append(model(*inputs(ix[j : j + 1024])).softmax(1)[:, 1].cpu().numpy())
    return np.concatenate(out)


yv = val["label"].to_numpy()
wv = val["population_weight"].to_numpy()
vix = val["chunk_index"].to_numpy()


def calibrate(p):
    f, t, th = roc_curve(yv, p, sample_weight=wv, drop_intermediate=False)
    tp = t * wv[yv == 1].sum()
    fp = f * wv[yv == 0].sum()
    prec = np.divide(tp, tp + fp, out=np.zeros(len(tp)), where=tp + fp > 0)
    ap = float(np.sum(np.diff(t) * prec[1:]))
    good = np.flatnonzero((prec >= 0.95) & (tp >= 100) & np.isfinite(th))
    if len(good):
        k = int(good[np.argmax(t[good])])
        cut = float(th[k])
        rec = float(t[k])
        precision = float(prec[k])
    else:
        cut = float(np.nextafter(np.float32(1), np.float32(np.inf)))
        rec = 0.0
        precision = None
    return cut, rec, ap, precision


names = sorted(tr["source_contig"].unique())
assert len(names) == 3
pos = {
    n: tr.filter((pl.col("source_contig") == n) & (pl.col("label") == 1))[
        "chunk_index"
    ].to_numpy()
    for n in names
}
neg = {
    n: {
        bc[0]: g["chunk_index"].to_numpy()
        for bc, g in tr.filter(
            (pl.col("source_contig") == n) & (pl.col("label") == 0)
        ).group_by("barcode")
    }
    for n in names
}
hard = {n: {bc: ix for bc, ix in gg.items()} for n, gg in neg.items()}
hard_rows = []


def negatives(n, count, hard_enabled):
    groups = neg[n]
    bc = list(sorted(groups))
    result = []
    for j in range(count):
        b = bc[int(rng.integers(len(bc)))]
        pool = hard[n][b] if hard_enabled and j % 2 else groups[b]
        result.append(pool[int(rng.integers(len(pool)))])
    return np.asarray(result, dtype=np.int64)


model = make_model("transformer").cuda()
opt = torch.optim.AdamW(
    model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"]
)


def lr_factor(e):
    if e < 3:
        return (e + 1) / 3
    return (1e-5 / cfg["learning_rate"]) + (1 - 1e-5 / cfg["learning_rate"]) * 0.5 * (
        1 + math.cos(math.pi * (e - 3) / (cfg["epochs_max"] - 3))
    )


scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
best = (-1.0, -1.0)
stale = 0
history = []
started = time.time()
for epoch in range(1, epochs + 1):
    if epoch > 5 and (epoch - 1) % 5 == 0:
        for n, groups in neg.items():
            for bc, ix in groups.items():
                pp = scores(model, ix)
                number = max(1, int(math.ceil(0.05 * len(ix))))
                top = np.argpartition(pp, len(pp) - number)[-number:]
                hard[n][bc] = ix[top]
                hard_rows.append(
                    dict(
                        epoch=epoch,
                        source_contig=n,
                        barcode=bc,
                        C=number,
                        minimum_score=float(pp[top].min()),
                    )
                )
        pl.DataFrame(hard_rows).write_csv(
            O / f"hard_mining_fold{fold}.tsv", separator="\t"
        )
        print("HARD MINING", epoch, flush=True)
    av, bv, active = epoch_parameters(
        len(read_ids),
        args.seed,
        epoch,
        augcfg["identity_read_probability"],
        augcfg["log_scale_halfwidth"],
        augcfg["offset_halfwidth"],
    )
    aug_scales = torch.as_tensor(av, device="cuda")
    aug_offsets = torch.as_tensor(bv, device="cuda")
    aug_history.append(
        dict(
            epoch=epoch,
            train_reads=len(read_ids),
            augmented_reads=int(active.sum()),
            scale_min=float(av.min()),
            scale_max=float(av.max()),
            offset_min=float(bv.min()),
            offset_max=float(bv.max()),
        )
    )
    pl.DataFrame(aug_history).write_csv(O / "augmentation_history.tsv", separator="\t")
    losses = []
    model.train()
    for step in range(cfg["steps_per_epoch"]):
        counts = np.bincount(
            rng.integers(0, 3, size=cfg["batch_size"] // 2), minlength=3
        )
        ix = []
        yy = []
        for n, count in zip(names, counts):
            ix.extend(rng.choice(pos[n], int(count), replace=True))
            yy.extend([1] * int(count))
            ix.extend(negatives(n, int(count), epoch > 5))
            yy.extend([0] * int(count))
        order = rng.permutation(len(ix))
        ix = np.asarray(ix, dtype=np.int64)[order]
        yy = torch.as_tensor(np.asarray(yy, dtype=np.int64)[order], device="cuda")
        out = model(*inputs(ix, augment=True))
        loss = F.cross_entropy(out, yy)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        losses.append(float(loss.detach()))
    scheduler.step()
    if final:
        row = dict(
            epoch=epoch, loss=float(np.mean(losses)), seconds=time.time() - started
        )
        history.append(row)
        pl.DataFrame(history).write_csv(O / "training_history.tsv", separator="\t")
        print(json.dumps(row), flush=True)
        continue
    pv = scores(model, vix)
    cut, rec, ap, precision = calibrate(pv)
    key = (rec, ap)
    if key > best:
        best = key
        stale = 0
        torch.save(
            dict(
                state_dict=model.state_dict(),
                epoch=epoch,
                cutoff=cut,
                inner_recall=rec,
                inner_AP=ap,
                inner_precision=precision,
            ),
            O / "best.checkpoint",
        )
    else:
        stale += 1
    row = dict(
        architecture="transformer",
        fold=fold,
        epoch=epoch,
        loss=float(np.mean(losses)),
        inner_recall_at_precision95=rec,
        inner_precision=precision,
        inner_weighted_AP=ap,
        cutoff=cut,
        seconds=time.time() - started,
    )
    history.append(row)
    pl.DataFrame(history).write_csv(
        O / f"training_history_fold{fold}.tsv", separator="\t"
    )
    print(json.dumps(row), flush=True)
    if epoch >= cfg["epochs_min"] and stale >= cfg["early_stopping_patience"]:
        break
if final:
    selected_epoch = epochs
    cut = None
    rec = None
    ap = None
    precision = None
else:
    ck = torch.load(O / "best.checkpoint", weights_only=True)
    model.load_state_dict(ck["state_dict"])
    selected_epoch = ck["epoch"]
model.eval()
scripted = torch.jit.script(model)
scripted.save(str(O / "model.pt"))
if not final:
    pv = scores(scripted, vix)
    cut, rec, ap, precision = calibrate(pv)
    val.with_columns(pl.Series("probability", pv)).write_parquet(
        O / "inner_validation.parquet"
    )
    pt = scores(scripted, test["chunk_index"].to_numpy())
    test.with_columns(
        pl.Series("probability", pt),
        pl.lit(cut).alias("calibrated_cutoff"),
        pl.Series("call_calibrated", pt >= cut),
    ).write_parquet(O / "development_holdout.parquet")
meta = dict(
    augmentation=augcfg,
    training_only_augmentation=True,
    validation_calibration_prediction_augmented=False,
    run_balancing=False,
    run_id=run_id,
    arm="full",
    split_seed=args.split,
    initialization_seed=seed,
    fold=fold,
    selected_epoch=selected_epoch,
    threshold=cut,
    inner_precision=precision,
    inner_recall=rec,
    inner_AP=ap,
    parameter_count=sum(x.numel() for x in model.parameters()),
    pretrained_weights_loaded=False,
    deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
    cudnn_deterministic=torch.backends.cudnn.deterministic,
    cublas_workspace_config=os.environ["CUBLAS_WORKSPACE_CONFIG"],
    gpu=torch.cuda.get_device_name(0),
    torch_version=torch.__version__,
    cuda_version=torch.version.cuda,
    cudnn_version=torch.backends.cudnn.version(),
    final_test_used=False,
    final_calibration_used=False,
    parent_role_overlap=0,
    negative95_C=0,
    Q_filter=False,
    actual_data_counts="actual_cohort.tsv",
    old_model_scores_used=False,
    seconds=time.time() - started,
)
(O / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
if final:
    # Calibrate the serialized model with the same inference settings used by the CLI.
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "training/calibrate_refit.py"),
            "--data",
            str(args.data),
            "--model",
            str(O / "model.pt"),
            "--device",
            "cuda",
        ],
        check=True,
    )
print("COMPLETE", run_id, flush=True)
