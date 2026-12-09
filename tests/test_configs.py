from pathlib import Path

import pytest
import torch
import yaml
from torchvision.models import ResNet18_Weights, resnet18

from avaaz.train import build_model

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
LANDMARK_MODELS = {"static_mlp", "landmark_gru"}
RGB_MODELS = {"small_cnn", "rgb_resnet18"}


@pytest.fixture
def offline_resnet_weights(monkeypatch):
    state = resnet18(weights=None).state_dict()
    monkeypatch.setattr(ResNet18_Weights, "get_state_dict", lambda _weights, **_kwargs: state)


def load_configs():
    return [
        (path, yaml.safe_load(path.read_text(encoding="utf-8")))
        for path in sorted(CONFIGS.glob("*.yaml"))
    ]


def test_every_config_builds_a_model(offline_resnet_weights):
    configs = load_configs()

    assert configs
    for _path, config in configs:
        assert isinstance(build_model(config["model"]), torch.nn.Module)


def test_landmark_configs_have_required_data_paths():
    configs = load_configs()

    for path, config in configs:
        if config["model"]["name"] in LANDMARK_MODELS:
            assert {"manifest", "split_file", "landmarks_dir"} <= set(config["data"]), path.name


def test_rgb_configs_set_worker_count():
    configs = load_configs()

    for path, config in configs:
        if config["model"]["name"] in RGB_MODELS:
            assert config["train"].get("num_workers") == 8, path.name
