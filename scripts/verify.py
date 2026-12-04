"""Compare a new training replay with the bundled deterministic refit."""

import argparse
from pathlib import Path

from refit_profile import load_refit_profile

ROOT = Path(__file__).resolve().parents[1]


def verify_refit(candidate):
    import torch

    reference = ROOT / "models/reproducible-refit/model.pt"
    expected = torch.jit.load(str(reference), map_location="cpu").state_dict()
    actual = torch.jit.load(str(candidate), map_location="cpu").state_dict()
    if expected.keys() != actual.keys():
        raise SystemExit("The replay has different state tensor names")
    for name, value in expected.items():
        if value.dtype != actual[name].dtype or not torch.equal(value, actual[name]):
            raise SystemExit(f"The replay differs in state tensor {name}")
    cutoffs = []
    for checkpoint in (reference, candidate):
        profile = load_refit_profile(checkpoint)
        if profile is None:
            raise SystemExit(f"Missing calibration profile beside {checkpoint}")
        cutoffs.append(profile["threshold"])
    if cutoffs[0] != cutoffs[1]:
        raise SystemExit(f"Replay threshold {cutoffs[1]} differs from {cutoffs[0]}")
    print(
        f"Replay matches all {len(expected)} state tensors and threshold {cutoffs[0]}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--refit",
        type=Path,
        help="Compare a new final model.pt and its calibration profile",
    )
    args = parser.parse_args()
    if args.refit:
        verify_refit(args.refit)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
