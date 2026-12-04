"""Regression checks for inclusive operating points and checkpoint-specific profiles."""

import argparse
import io
import json
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))
sys.path.insert(0, str(ROOT / "scripts"))
from calibrate_refit import recall_cutoff  # noqa: E402
from predict import model_and_profile  # noqa: E402
from refit_profile import load_refit_profile  # noqa: E402


class RefitCalibrationTests(unittest.TestCase):
    def test_predictor_defaults_and_explicit_raw_cutoff(self):
        parser = argparse.ArgumentParser()
        refit = ROOT / "models/reproducible-refit/model.pt"
        profile = json.loads(refit.with_name("refit_calibration.json").read_text())
        for model, override, expected in (
            (ROOT / "model.pt", None, 0.995),
            (refit, None, profile["threshold"]),
            (refit, 0.995, 0.995),
        ):
            with self.subTest(model=model, override=override):
                args = argparse.Namespace(model=model, threshold=override, device="cpu")
                _, _, cutoff = model_and_profile(args, parser)
                self.assertEqual(cutoff, expected)

    def test_moved_checkpoint_uses_its_profile_or_an_explicit_threshold(self):
        parser = argparse.ArgumentParser()
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "model.pt"
            shutil.copyfile(ROOT / "model.pt", model)
            args = argparse.Namespace(model=model, threshold=0.8, device="cpu")
            _, name, cutoff = model_and_profile(args, parser)
            self.assertEqual(name, str(model.resolve()))
            self.assertEqual(cutoff, 0.8)
            args.threshold = None
            with (
                redirect_stderr(io.StringIO()) as errors,
                self.assertRaises(SystemExit),
            ):
                model_and_profile(args, parser)
            self.assertIn("--threshold", errors.getvalue())
            model.with_name("calibration.json").write_text('{"threshold": 0.995}')
            self.assertEqual(model_and_profile(args, parser)[2], 0.995)
            other = model.with_name("different.pt")
            shutil.copyfile(ROOT / "models/reproducible-refit/model.pt", other)
            args.model = other
            with (
                redirect_stderr(io.StringIO()) as errors,
                self.assertRaises(SystemExit),
            ):
                model_and_profile(args, parser)
            self.assertIn("--threshold", errors.getvalue())

    def test_largest_inclusive_cutoff_with_ties(self):
        scores = np.array([0.9, 0.7, 0.7, 0.3], dtype=np.float32)
        cutoff = recall_cutoff(scores, 2)
        self.assertEqual(cutoff, float(scores[1]))
        self.assertEqual((scores >= cutoff).sum(), 3)
        self.assertLess((scores > cutoff).sum(), 2)
        for n in (1, len(scores)):
            cut = recall_cutoff(scores, n)
            self.assertGreaterEqual((scores >= cut).sum(), n)
            self.assertLess((scores > cut).sum(), n)

    def test_invalid_calibration_inputs(self):
        for scores, target in (([0.1], 0), ([0.1], 2), ([np.nan], 1)):
            with self.assertRaises(ValueError):
                recall_cutoff(np.array(scores, dtype=np.float32), target)

    def test_refit_profile_uses_the_reserved_calibration_policy(self):
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "model.pt"
            path = model.with_name("refit_calibration.json")
            policy = json.loads((ROOT / "config/refit_calibration.json").read_text())
            good = {
                **policy,
                "partition": "calibration",
                "test_used": False,
                "threshold": 0.98,
            }
            self.assertIsNone(load_refit_profile(model))
            path.write_text(json.dumps(good))
            self.assertEqual(load_refit_profile(model), good)
            for change in (
                {"partition": "test"},
                {"test_used": True},
                {"target_true_positives": 1},
                {"threshold": float("nan")},
                {"threshold": True},
            ):
                path.write_text(json.dumps({**good, **change}))
                with self.assertRaises(ValueError):
                    load_refit_profile(model)


if __name__ == "__main__":
    unittest.main()
