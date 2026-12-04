"""Score indexed feature rows in the original chunk representation."""

from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F


def score_models(models, data, indices, device):
    arrays = {
        name: np.load(Path(data) / "fit" / (name + ".npy"), mmap_mode="r")
        for name in ("signals", "seq_codes", "auxiliary", "focus")
    }
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    scores = [np.empty(len(indices), dtype=np.float32) for model in models]
    with torch.inference_mode():
        for start in range(0, len(indices), 512):
            batch = slice(start, start + 512)
            rows = indices[batch]
            current = torch.as_tensor(arrays["signals"][rows], device=device).unsqueeze(
                1
            )
            codes = torch.as_tensor(
                arrays["seq_codes"][rows], dtype=torch.long, device=device
            )
            sequence = (
                F.one_hot(codes, num_classes=5)[..., :4]
                .permute(0, 1, 3, 2)
                .reshape(-1, 36, 64)
                .float()
            )
            timing = torch.as_tensor(arrays["auxiliary"][rows], device=device)
            focus = torch.as_tensor(arrays["focus"][rows], device=device)
            for model, values in zip(models, scores, strict=True):
                values[batch] = (
                    model(current, sequence, timing, focus)
                    .softmax(1)[:, 1]
                    .cpu()
                    .numpy()
                )
    for values in scores:
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite model scores")
    return scores
