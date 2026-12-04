"""Locate prepared training inputs or assemble them from the study archive."""

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def require_file(path):
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing bundle input: {path}. See docs/TRAINING.md for the export command."
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", required=True, type=Path, help="Portable input directory"
    )
    parser.add_argument(
        "--study-root",
        type=Path,
        help="Study archive used to link or copy the selected inputs",
    )
    parser.add_argument(
        "--copy",
        action="store_true",
        help="Copy the selected inputs to make a movable bundle",
    )
    parser.add_argument(
        "--groups",
        nargs="+",
        choices=["fit", "folds", "estimate", "evaluate", "raw-index"],
        default=["fit", "folds", "estimate", "evaluate"],
    )
    args = parser.parse_args()
    if args.copy and not args.study_root:
        parser.error("--copy requires --study-root")
    manifest = json.loads((ROOT / "provenance/training_inputs.json").read_text())
    for record in manifest:
        if record["use"] not in args.groups:
            continue
        path = args.data / record["path"]
        if args.study_root and not path.exists() and not path.is_symlink():
            source = (args.study_root / record["study_path"]).resolve(strict=True)
            path.parent.mkdir(parents=True, exist_ok=True)
            if args.copy:
                with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
                    staged = Path(tmp) / path.name
                    shutil.copyfile(source, staged)
                    os.link(staged, path)
            else:
                require_file(source)
                path.symlink_to(source)
        else:
            if args.copy and path.is_symlink():
                parser.error(
                    f"{path} is a link. Choose a new directory for a movable copy."
                )
            require_file(path)
        print(path, flush=True)


if __name__ == "__main__":
    main()
