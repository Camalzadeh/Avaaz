import csv
from pathlib import Path
import subprocess
import sys

import pytest
import torch
import yaml

from avaaz.train import build_datasets, build_model

ROOT = Path(__file__).resolve().parents[1]


def test_kaggle_only_resnet_config_uses_only_kaggle_ids(mini_pipeline):
    base = yaml.safe_load((ROOT / "configs/rgb_resnet18.yaml").read_text(encoding="utf-8"))
    config = yaml.safe_load((ROOT / "configs/rgb_resnet18_kaggle.yaml").read_text(encoding="utf-8"))
    del base["data"]["split_files"]["azslfs"]
    assert config == base

    config["data"].update(
        manifest=mini_pipeline.manifest,
        split_files={source: mini_pipeline.splits / Path(path).name
                     for source, path in config["data"]["split_files"].items()},
        kaggle_root=mini_pipeline.raw.kaggle,
        azslfs_zip=mini_pipeline.raw.zenodo,
    )
    datasets, _ = build_datasets(config)
    for dataset in datasets.values():
        assert len(dataset) > 0
        assert dataset.rows["sample_id"].str.startswith("kaggle-").all()


def test_benchmark_cli_reads_checkpoints_and_reports_cpu_latency(tmp_path):
    expected = {}
    runs = []
    for model_config, shape in (
        ({"name": "static_mlp"}, "1x1x2x21x3"),
        ({"name": "landmark_gru", "hidden_size": 8}, "1x32x2x21x3"),
        ({"name": "small_cnn"}, "1x3x32x32"),
        ({"name": "rgb_resnet18", "pretrained": False}, "1x3x32x32"),
    ):
        name = model_config["name"]
        run = tmp_path / "runs" / f"{name}_s0"
        run.mkdir(parents=True)
        (run / "config.yaml").write_text(
            yaml.safe_dump({"model": model_config, "data": {"image_size": 32}}), encoding="utf-8"
        )
        model = build_model(model_config)
        checkpoint = tmp_path / "checkpoints" / run.name / "best.pt"
        checkpoint.parent.mkdir(parents=True)
        torch.save({"model_state_dict": model.state_dict()}, checkpoint)
        expected[run.name] = (name, sum(p.numel() for p in model.parameters()), checkpoint.stat().st_size, shape)
        runs.append(run)

    output = tmp_path / "out" / "efficiency.csv"
    subprocess.run(
        [sys.executable, str(ROOT / "scripts/22_benchmark.py"), "--runs", *(str(run) for run in runs),
         "--output", str(output)],
        check=True,
        capture_output=True,
        text=True,
    )
    with output.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [row["run"] for row in rows] == list(expected)
    for row in rows:
        name, parameters, checkpoint_bytes, shape = expected[row["run"]]
        assert row["model"] == name
        assert int(row["parameters"]) == parameters
        assert float(row["checkpoint_mb"]) == pytest.approx(checkpoint_bytes / 1_000_000)
        assert float(row["cpu_latency_ms"]) > 0
        assert row["input_shape"] == shape
