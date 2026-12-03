"""Create deterministic 70/15/15 splits for Kaggle and AzSLD Fingerspelling."""

import argparse
from pathlib import Path

import pandas as pd

from avaaz.data.splits import build_splits, write_splits
from avaaz.paths import PROCESSED, SPLITS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=PROCESSED / "manifest.csv")
    parser.add_argument("--near-dups", type=Path, default=PROCESSED / "near_dups.csv")
    parser.add_argument("--output-dir", type=Path, default=SPLITS)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    try:
        manifest = pd.read_csv(args.manifest, dtype={"sample_id": str, "source": str, "letter": str})
        near_dups = pd.read_csv(args.near_dups, dtype={"sample_id": str, "group_id": str})
        splits = build_splits(manifest, near_dups, seed=args.seed)
        written = write_splits(splits, args.output_dir)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"Error: {exc}\n")

    for source, path in written.items():
        print(f"Wrote {len(splits[source])} {source} samples to {path}")


if __name__ == "__main__":
    main()
