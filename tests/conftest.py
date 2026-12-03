import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pytest

from avaaz.data.manifest import build_manifest
from avaaz.data.splits import build_splits, write_splits
from fixtures.mini import MiniData, build_mini

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class MiniPipeline:
    raw: MiniData
    manifest: Path
    near_dups: Path
    splits: Path
    manifest_errors: list


@pytest.fixture(scope="session")
def mini_raw(tmp_path_factory):
    return build_mini(tmp_path_factory.mktemp("mini_raw"))


@pytest.fixture(scope="session")
def mini_pipeline(mini_raw, tmp_path_factory):
    out = tmp_path_factory.mktemp("mini_pipeline")
    processed = out / "processed"
    splits = out / "splits"
    errors = []
    build_manifest(mini_raw.kaggle, mini_raw.zenodo, processed / "manifest.csv", errors=errors)
    subprocess.run(
        [
            sys.executable, str(ROOT / "scripts" / "02_near_duplicates.py"),
            "--manifest", str(processed / "manifest.csv"),
            "--kaggle", str(mini_raw.kaggle),
            "--zenodo", str(mini_raw.zenodo),
            "--output", str(processed / "near_dups.csv"),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    manifest = pd.read_csv(processed / "manifest.csv", dtype={"sample_id": str})
    near_dups = pd.read_csv(processed / "near_dups.csv", dtype={"sample_id": str, "group_id": str})
    write_splits(build_splits(manifest, near_dups, seed=42), splits)
    return MiniPipeline(
        raw=mini_raw,
        manifest=processed / "manifest.csv",
        near_dups=processed / "near_dups.csv",
        splits=splits,
        manifest_errors=errors,
    )
