"""Export a trained LandmarkGRU for the browser demo."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import onnx
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from avaaz.labels import LETTERS  # noqa: E402
from avaaz.models.landmark_gru import LandmarkGRU  # noqa: E402
from avaaz.predict import load_run  # noqa: E402


class _BrowserGRU(nn.Module):
    """Use the dense GRU path after selecting the valid frames in batch size one."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x, mask):
        valid_frames = x[:, mask[0]]
        return self.model(valid_frames).softmax(dim=1)


def export_run(run_dir, output_dir, *, checkpoints_dir=None):
    model = load_run(run_dir, device="cpu", checkpoints_dir=checkpoints_dir)
    if not isinstance(model, LandmarkGRU) or model.classifier[-1].out_features != len(LETTERS):
        raise ValueError("ONNX export requires a trained 32-class LandmarkGRU run")

    generator = torch.Generator().manual_seed(26)
    x = torch.randn((1, 8, 2, 21, 3), generator=generator)
    mask = torch.tensor([[True, False, True, True, False, True, False, False]])
    with torch.inference_mode():
        probabilities = model(x, mask).softmax(dim=1)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir) as directory:
        model_path = Path(directory) / "model.onnx"
        fixture_path = Path(directory) / "fixture.json"
        torch.onnx.export(
            _BrowserGRU(model).eval(),
            (x, mask),
            model_path,
            input_names=["x", "mask"],
            output_names=["probabilities"],
            dynamic_axes={"x": {1: "frames"}, "mask": {1: "frames"}},
            opset_version=17,
            dynamo=False,
        )
        onnx.checker.check_model(model_path)
        fixture = {
            "x": x.tolist(),
            "mask": mask.tolist(),
            "probabilities": probabilities.tolist(),
            "letters": list(LETTERS),
        }
        fixture_path.write_text(json.dumps(fixture, ensure_ascii=False) + "\n", encoding="utf-8")
        model_path.replace(output_dir / model_path.name)
        fixture_path.replace(output_dir / fixture_path.name)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path, help="Training run containing config.yaml")
    parser.add_argument("--checkpoints-dir", type=Path, help="Override the root containing <run>/best.pt")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "demo", help="Output directory (default: demo)")
    args = parser.parse_args(argv)
    try:
        export_run(args.run, args.output_dir, checkpoints_dir=args.checkpoints_dir)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Error: {error}\n")
    print(f"Wrote model.onnx and fixture.json to {args.output_dir}")


if __name__ == "__main__":
    main()
