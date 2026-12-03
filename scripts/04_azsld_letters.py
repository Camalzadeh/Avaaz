import argparse
import re
import zipfile
from collections import Counter
from pathlib import Path

import pandas as pd

from avaaz.data.azsld import audit, build_table
from avaaz.paths import PROCESSED, RAW


def main():
    parser = argparse.ArgumentParser(
        description="Build the AzSLD letter-clip table from the Sentences annotations. "
        "The zip is read in place and never extracted."
    )
    parser.add_argument("--zip", type=Path, default=RAW / "AzSLD" / "AzSLD_Sentences.zip")
    parser.add_argument("--output", type=Path, default=PROCESSED / "azsld_letters.csv")
    parser.add_argument("--dropped", type=Path, default=PROCESSED / "azsld_dropped.csv")
    parser.add_argument("--id-col", default=None, help="sentence id column of sentence_list.csv (auto-detected)")
    parser.add_argument("--text-col", default=None, help="sentence text column of sentence_list.csv (auto-detected)")
    parser.add_argument("--audit", action="store_true", help="print frame base, C/Ç and signer checks, then exit")
    args = parser.parse_args()

    try:
        if args.audit:
            audit(args.zip, id_col=args.id_col, text_col=args.text_col)
            return
        errors = []
        table = build_table(args.zip, errors, id_col=args.id_col, text_col=args.text_col)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(args.output, index=False, encoding="utf-8")
        pd.DataFrame(errors, columns=["key", "reason"]).to_csv(args.dropped, index=False, encoding="utf-8")
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
        parser.exit(2, f"Error: {exc}\n")

    print(f"Skipped tags: {len(errors)} (listed in {args.dropped})")
    for reason, count in Counter(
        re.sub(r"\d+", "#", reason) for _, reason in errors
    ).most_common():
        print(f"  {reason}: {count}")

    cam2 = int(table.groupby("recording_id")["cam"].first().eq("Cam2").sum())
    print(f"Recordings using the Cam2 fallback: {cam2} (data.md expects 105)")
    print(f"Letter table created: {args.output}")
    print(f"Sentences: {table['sentence'].nunique()}, recordings: {table['recording_id'].nunique()}, "
          f"clips: {len(table)}")
    print(f"Clips without a word match: {(table['position'] < 0).sum()}")
    print(table["letter"].value_counts().to_string())


if __name__ == "__main__":
    main()