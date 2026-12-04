"""Load an operating point that belongs to a specific independently trained model."""

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POLICY_PATH = ROOT / "config/refit_calibration.json"


def checkpoint_name(checkpoint):
    path = Path(checkpoint).resolve()
    return str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path)


def load_refit_profile(checkpoint):
    path = Path(checkpoint).with_name("refit_calibration.json")
    if not path.is_file():
        return None
    profile = json.loads(path.read_text(encoding="utf-8"))
    policy = json.loads(POLICY_PATH.read_text(encoding="utf-8"))
    if (
        any(profile.get(key) != expected for key, expected in policy.items())
        or profile.get("partition") != "calibration"
        or profile.get("test_used") is not False
    ):
        raise ValueError(f"Incompatible refit calibration policy: {path}")
    threshold = profile.get("threshold")
    if (
        type(threshold) not in (float, int)
        or not math.isfinite(threshold)
        or not 0 <= threshold <= 1
    ):
        raise ValueError(f"Invalid calibration threshold: {path}")
    return profile
