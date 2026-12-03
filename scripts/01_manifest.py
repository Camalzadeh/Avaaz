import argparse
from pathlib import Path

from avaaz.data.manifest import build_manifest

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(
        description="Build the Avaaz dataset manifest"
    )

    parser.add_argument(
        "--kaggle",
        type=Path,
        default=ROOT / "data/raw/AzSL Dataset",
    )

    parser.add_argument(
        "--zenodo",
        type=Path,
        default=ROOT / "data/raw/AzSLD/AzSLD_Fingerspelling.zip",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "data/processed/manifest.csv",
    )

    args = parser.parse_args()

    manifest = build_manifest(
        kaggle_dir=args.kaggle.resolve(),
        zenodo_zip=args.zenodo.resolve(),
        output=args.output.resolve(),
        repo_root=ROOT,
    )

    print(f"Manifest created: {args.output}")
    print(f"Total samples: {len(manifest)}")
    print(manifest.groupby(["source", "media"]).size())


if __name__ == "__main__":
    main()
