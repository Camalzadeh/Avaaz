import sys
import argparse
from pathlib import Path

from avaaz.data.manifest import build_manifest
from avaaz.paths import PROCESSED, RAW


def main():
    sys.stdout.reconfigure(errors="backslashreplace")
    sys.stderr.reconfigure(errors="backslashreplace")
    parser = argparse.ArgumentParser(
        description="Build the Avaaz dataset manifest on the Linux server. "
        "OpenCV on Windows may fail to open video paths containing Azerbaijani letters."
    )

    parser.add_argument(
        "--kaggle",
        type=Path,
        default=RAW / "AzSL Dataset",
    )

    parser.add_argument(
        "--zenodo",
        type=Path,
        default=RAW / "AzSLD" / "AzSLD_Fingerspelling.zip",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=PROCESSED / "manifest.csv",
    )

    args = parser.parse_args()

    errors = []
    try:
        manifest = build_manifest(args.kaggle, args.zenodo, args.output, errors=errors)
    finally:
        print(f"Skipped files: {len(errors)}")
        for path, reason in errors:
            print(f"  {path}: {reason}")

    print(f"Manifest created: {args.output}")
    print(f"Total samples: {len(manifest)}")
    print(manifest.groupby(["source", "media"]).size())


if __name__ == "__main__":
    main()
