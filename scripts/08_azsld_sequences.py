
"""Build and write sentence-level AzSLD letter splits."""

import argparse
from pathlib import Path

import pandas as pd

from avaaz.data.azsld_sequences import (
    build_azsld_splits,
    find_unavailable_recordings,
    write_azsld_splits,
)
from avaaz.paths import PROCESSED, ROOT, SPLITS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--annotations",
        type=Path,
        default=PROCESSED / "azsld_letters.csv",
    )
    parser.add_argument(
        "--landmarks",
        type=Path,
        default=ROOT / "data" / "landmarks" / "azsld",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=PROCESSED / "landmark_report.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=SPLITS / "azsld.csv",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not args.annotations.is_file():
        parser.error(f"Annotations file not found: {args.annotations}")

    try:
        annotations = pd.read_csv(
            args.annotations,
            dtype={
                "sample_id": str,
                "recording_id": str,
                "letter": str,
            },
        )
        report = None
        if args.report.is_file():
            report = pd.read_csv(args.report, dtype={"sample_id": str})

        unavailable = find_unavailable_recordings(annotations, args.landmarks, report)
        n_clips = int(annotations["recording_id"].isin(unavailable).sum())
        print(
            f"Skipped {len(unavailable)} recordings without usable landmarks "
            f"({n_clips} clips)"
        )

        splits = build_azsld_splits(
            annotations,
            args.landmarks,
            seed=args.seed,
            report=report,
        )
        output = write_azsld_splits(splits, args.output)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Error: {error}\n")

    counts = splits["split"].value_counts().to_dict()
    print(f"Created {len(splits)} AzSLD splits: {counts}")
    print(f"Output: {output}")


if __name__ == "__main__":
    main()
