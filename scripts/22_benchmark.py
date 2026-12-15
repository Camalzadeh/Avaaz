"""Measure model size and CPU inference latency for saved Avaaz runs."""

import argparse
import csv
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from avaaz.data.datasets import DEFAULT_IMAGE_SIZE  # noqa: E402
from avaaz.models.landmark import STATIC_INPUT_SHAPE  # noqa: E402
from avaaz.predict import best_checkpoint_path, load_run  # noqa: E402
from avaaz.train import _load_config  # noqa: E402

COLUMNS = ("run", "model", "parameters", "checkpoint_mb", "cpu_latency_ms", "input_shape")


def _benchmark_input(config):
    name = config["model"]["name"]
    if name == "static_mlp":
        x = torch.zeros(1, *STATIC_INPUT_SHAPE)
    elif name == "landmark_gru":
        x = torch.zeros(1, 32, *STATIC_INPUT_SHAPE[1:])
    else:
        size = config.get("data", {}).get("image_size", DEFAULT_IMAGE_SIZE)
        return torch.zeros(1, 3, size, size), None
    return x, torch.ones(x.shape[:2], dtype=torch.bool)


def benchmark_runs(runs, output, *, checkpoints_dir=None):
    """Benchmark batch-one forward passes after 20 warmups, using one CPU thread."""
    previous_threads = torch.get_num_threads()
    rows = []
    torch.set_num_threads(1)
    try:
        with torch.inference_mode():
            for run in runs:
                run = (ROOT / Path(run).expanduser()).resolve()
                config = _load_config(run / "config.yaml")
                model = load_run(run, device="cpu", checkpoints_dir=checkpoints_dir)
                checkpoint = best_checkpoint_path(run, checkpoints_dir)
                x, mask = _benchmark_input(config)

                for _ in range(20):
                    model(x, mask)

                durations = []
                for _ in range(100):
                    start = perf_counter_ns()
                    model(x, mask)
                    durations.append(perf_counter_ns() - start)

                rows.append({
                    "run": run.name,
                    "model": config["model"]["name"],
                    "parameters": sum(parameter.numel() for parameter in model.parameters()),
                    "checkpoint_mb": checkpoint.stat().st_size / 1_000_000,
                    "cpu_latency_ms": median(durations) / 1_000_000,
                    "input_shape": "x".join(map(str, x.shape)),
                })
    finally:
        torch.set_num_threads(previous_threads)

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", required=True, nargs="+", type=Path, help="Training run directories")
    parser.add_argument("--checkpoints-dir", type=Path, help="Override the root containing <run>/best.pt")
    parser.add_argument("--output", type=Path, default=ROOT / "report/tables/efficiency.csv")
    args = parser.parse_args(argv)
    try:
        benchmark_runs(args.runs, args.output, checkpoints_dir=args.checkpoints_dir)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Error: {error}\n")
    print(f"Wrote efficiency metrics to {args.output}")


if __name__ == "__main__":
    main()
