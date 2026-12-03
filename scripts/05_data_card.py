"""Write docs/data_card.md and the data figures from the manifest and split files."""

import argparse
import sys
from pathlib import Path

from avaaz.data.data_card import build_data_card
from avaaz.paths import PROCESSED, ROOT, SPLITS


def main():
    sys.stdout.reconfigure(errors="backslashreplace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", type=Path, default=PROCESSED)
    parser.add_argument("--splits", type=Path, default=SPLITS)
    parser.add_argument("--card", type=Path, default=ROOT / "docs" / "data_card.md")
    parser.add_argument("--figures", type=Path, default=ROOT / "report" / "figures")
    args = parser.parse_args()

    try:
        card = build_data_card(args.processed, args.splits, args.card, args.figures)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Error: {exc}\n")
    print(f"Wrote {card}")


if __name__ == "__main__":
    main()
