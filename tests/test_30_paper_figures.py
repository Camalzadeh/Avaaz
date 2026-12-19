import json
from pathlib import Path
import runpy

import numpy as np
import pytest

from avaaz.labels import LABEL_ID, LETTERS, NUM_CLASSES


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/30_paper_figures.py"


def write_run(runs, name, macro_f1, errors=0):
    counts = np.eye(NUM_CLASSES, dtype=int) * 10
    counts[LABEL_ID["Ö"], LABEL_ID["O"]] = errors
    split = {"macro_f1": macro_f1,
             "confusion_matrix": {"letters": list(LETTERS), "counts": counts.tolist()}}
    (runs / name).mkdir(parents=True)
    (runs / name / "metrics.json").write_text(json.dumps({"val": split, "test": split}), encoding="utf-8")


@pytest.fixture
def runs(tmp_path):
    root = tmp_path / "runs"
    for seed in range(3):
        write_run(root, f"landmark_gru_s{seed}", 0.93)
        write_run(root, f"rgb_resnet18_kaggle_s{seed}", 0.89, errors=seed + 1)
        write_run(root, f"landmark_gru_s{seed}_on_azsld", 0.1 + seed / 100)
        for share in (10, 25, 50, 100):
            write_run(root, f"landmark_gru_azsld{share}_s{seed}", 0.92)
            write_run(root, f"landmark_gru_azsld{share}_s{seed}_on_azsld", share / 125 + seed / 100)
    return root


def test_pair_block_sums_seeds_and_keeps_pair_order(runs):
    script = runpy.run_path(str(SCRIPT))
    counts, shares = script["pair_block"](script["summed_confusion"](runs, "rgb_resnet18_kaggle", "test"))
    letters = script["PAIR_LETTERS"]
    assert letters == ("C", "Ç", "O", "Ö", "U", "Ü", "Ş", "G")
    assert counts[letters.index("Ö"), letters.index("O")] == 6
    assert counts[letters.index("Ö"), letters.index("Ö")] == 30
    assert shares[letters.index("O"), letters.index("O")] == 1


def test_curve_points_are_seed_means(runs):
    points = runpy.run_path(str(SCRIPT))["curve_points"](runs, "val")
    assert [point[0] for point in points] == [0, 10, 25, 50, 100]
    assert points[0][1] == pytest.approx(0.11)
    assert points[-1][1] == pytest.approx(0.81)
    assert points[-1][3] == pytest.approx(0.92)


def test_writes_both_figures(runs, tmp_path):
    script = runpy.run_path(str(SCRIPT))
    script["style"]()
    script["plot_pairs"](runs, "test", tmp_path / "pairs.pdf")
    script["plot_curve"](runs, "val", tmp_path / "curve.pdf")
    for name in ("pairs.pdf", "curve.pdf"):
        assert (tmp_path / name).read_bytes()[:5] == b"%PDF-"


def test_missing_run_is_reported(tmp_path):
    script = runpy.run_path(str(SCRIPT))
    with pytest.raises(ValueError, match="landmark_gru_s0"):
        script["summed_confusion"](tmp_path, "landmark_gru", "val")
