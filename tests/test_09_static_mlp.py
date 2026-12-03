from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from avaaz.labels import LABEL_ID, NUM_CLASSES, STATIC
from avaaz.models.landmark import StaticMLP


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"


def test_static_mlp_returns_32_logits():
    model = StaticMLP()
    landmarks = torch.randn(4, 1, 2, 21, 3)

    logits = model(landmarks)

    assert logits.shape == (4, NUM_CLASSES)
    assert torch.isfinite(logits).all()


def test_static_mlp_rejects_more_than_one_frame():
    model = StaticMLP()

    with pytest.raises(ValueError, match="expects input shaped"):
        model(torch.randn(2, 3, 2, 21, 3))


def test_static_mlp_can_overfit_100_static_samples():
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            landmarks = torch.randn(100, 1, 2, 21, 3)
            static_label_ids = torch.tensor([LABEL_ID[letter] for letter in STATIC])
            targets = static_label_ids[torch.arange(100) % len(static_label_ids)]

            model = StaticMLP()
            optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
            accuracy = 0.0

            for epoch in range(500):
                model.train()
                optimizer.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(landmarks), targets)
                loss.backward()
                optimizer.step()

                if (epoch + 1) % 10 == 0:
                    model.eval()
                    with torch.no_grad():
                        accuracy = (model(landmarks).argmax(dim=1) == targets).float().mean().item()
                    if accuracy >= 0.99:
                        break

            assert accuracy >= 0.99
    finally:
        torch.set_num_threads(previous_threads)


@pytest.mark.data
def test_static_mlp_run_has_expected_artifacts():
    run_dirs = sorted(path for path in RUNS.glob("static_mlp*") if path.is_dir())
    if not run_dirs:
        pytest.skip("Run the static MLP training config first")

    run_dir = run_dirs[-1]
    expected_files = {"config.yaml", "meta.json", "train_log.csv", "preds.csv", "metrics.json"}
    missing = sorted(name for name in expected_files if not (run_dir / name).is_file())
    assert not missing, f"Static MLP run is missing files: {', '.join(missing)}"
