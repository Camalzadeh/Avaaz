"""Run the saved model once on its test split."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from avaaz.predict import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
