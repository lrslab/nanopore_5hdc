import json
import sys
import tempfile
import unittest
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
from evaluate_raw_recall import KEYS, evaluate  # noqa: E402


class RawRecallTests(unittest.TestCase):
    def test_raw_join_uses_each_labeled_site_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "evaluate").mkdir()
            folder = root / "pred"
            (folder / "per_C").mkdir(parents=True)
            scores = pl.DataFrame(
                {
                    "read_id": ["a", "a", "b"],
                    "query_C_pos0": [9, 14, 9],
                    "source_contig": ["g"] * 3,
                    "reference_pos0": [11, 16, 11],
                    "strand": ["+"] * 3,
                    "probability": [0.98, 0.999, 0.4],
                    "called_modified": [True, True, False],
                }
            )
            scores[[0, 2]].select(KEYS).with_columns(
                pl.lit(1).alias("label")
            ).write_parquet(root / "evaluate/test.parquet")
            (folder / "summary.tsv").write_text("barcode\tpartition\n95\ttest\n")
            (folder / "profile.json").write_text(
                json.dumps(
                    {"model": "models/reproducible-refit/model.pt", "threshold": 0.98}
                )
            )
            shard = folder / "per_C/part.parquet"
            scores.write_parquet(shard)
            result = evaluate(root, "test", [folder])
            self.assertEqual(
                (result["positive_C"], result["true_positives"], result["recall"]),
                (2, 1, 0.5),
            )
            self.assertEqual(result["true_positives_at_reference_threshold"], 0)
            for invalid in (scores.head(2), scores[[0, 0, 1]]):
                invalid.write_parquet(shard)
                with self.assertRaisesRegex(ValueError, "exactly once"):
                    evaluate(root, "test", [folder])


if __name__ == "__main__":
    unittest.main()
