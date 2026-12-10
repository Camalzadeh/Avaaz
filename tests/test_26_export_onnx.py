import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from avaaz.labels import LETTERS
from avaaz.models.landmark_gru import LandmarkGRU

ROOT = Path(__file__).resolve().parents[1]


def test_onnx_cli_matches_torch_at_multiple_lengths(tmp_path):
    run = tmp_path / "runs" / "landmark"
    checkpoint = tmp_path / "checkpoints" / run.name / "best.pt"
    output = tmp_path / "demo"
    run.mkdir(parents=True)
    checkpoint.parent.mkdir(parents=True)
    model = LandmarkGRU(hidden_size=8, num_layers=2).eval()
    (run / "config.yaml").write_text(
        "model:\n  name: landmark_gru\n  hidden_size: 8\n  num_layers: 2\n",
        encoding="utf-8",
    )
    torch.save({"model_state_dict": model.state_dict()}, checkpoint)

    subprocess.run(
        [sys.executable, str(ROOT / "scripts/26_export_onnx.py"), "--run", str(run), "--output-dir", str(output)],
        check=True,
        capture_output=True,
        text=True,
    )
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(
        str(output / "model.onnx"), sess_options=options, providers=["CPUExecutionProvider"]
    )
    fixture = json.loads((output / "fixture.json").read_text(encoding="utf-8"))
    assert fixture["letters"] == list(LETTERS)
    x = np.asarray(fixture["x"], dtype=np.float32)
    mask = np.asarray(fixture["mask"], dtype=bool)
    actual = session.run(["probabilities"], {"x": x, "mask": mask})[0]
    np.testing.assert_allclose(actual, fixture["probabilities"], rtol=0, atol=1e-4)

    for valid_frames in ([True], [False, True, False, True, True], [True] * 13):
        mask = torch.tensor([valid_frames], dtype=torch.bool)
        x = torch.randn(1, len(valid_frames), 2, 21, 3)
        with torch.inference_mode():
            expected = model(x, mask).softmax(dim=1).numpy()
        actual = session.run(["probabilities"], {"x": x.numpy(), "mask": mask.numpy()})[0]
        assert actual.shape == (1, len(LETTERS))
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-4)
