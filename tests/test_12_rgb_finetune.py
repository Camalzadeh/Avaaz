from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from torchvision.models import ResNet18_Weights, resnet18

from avaaz.data.datasets import ImageDataset, _augment_rgb_clip, collate_rgb
from avaaz.models.rgb import RGBResNet18

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "rgb_resnet18.yaml"


def test_resnet18_loads_pretrained_backbone_before_replacing_head(monkeypatch):
    state = resnet18(weights=None).state_dict()
    state["conv1.weight"].fill_(0.125)
    requested = []

    def load_weights(weights, **_kwargs):
        requested.append(weights)
        return state

    monkeypatch.setattr(ResNet18_Weights, "get_state_dict", load_weights)
    model = RGBResNet18().eval()
    assert requested == [ResNet18_Weights.DEFAULT]
    torch.testing.assert_close(model.frame_model.conv1.weight, state["conv1.weight"])
    assert model.frame_model.fc.out_features == 32


def test_augmentation_preserves_clip_alignment_and_orientation(monkeypatch):
    frame = np.zeros((20, 40, 3), dtype=np.uint8)
    frame[:, :20] = 100
    values = iter([0.9, 0.0, 1.1])
    monkeypatch.setattr("avaaz.data.datasets.random.uniform", lambda *_: next(values))
    monkeypatch.setattr("avaaz.data.datasets.random.random", lambda: 0.5)

    first, second = _augment_rgb_clip([frame, frame])
    np.testing.assert_array_equal(first, second)
    assert first.shape == (18, 36, 3)
    assert np.all(first[:, :18] == 110)
    assert np.all(first[:, 18:] == 0)


def test_debug_finetune_reuses_optimizer(mini_pipeline):
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    data = {
        **config["data"],
        "manifest": mini_pipeline.manifest,
        "split_files": {
            source: mini_pipeline.splits / Path(path).name
            for source, path in config["data"]["split_files"].items()
        },
        "kaggle_root": mini_pipeline.raw.kaggle,
        "azslfs_zip": mini_pipeline.raw.zenodo,
        "image_size": 48,
        "frames_per_video": 2,
    }
    dataset = ImageDataset(**data)
    assert dataset.augment
    assert not ImageDataset(**data, split="val").augment

    model = RGBResNet18(pretrained=False)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["train"]["learning_rate"])
    original = model.frame_model.conv1.weight.detach().clone()
    loss_fn = torch.nn.CrossEntropyLoss()
    for batch, _ in zip(DataLoader(dataset, batch_size=2, collate_fn=collate_rgb), range(2)):
        optimizer.zero_grad(set_to_none=True)
        logits = model(batch["x"], mask=batch["mask"])
        assert logits.shape == (2, 32)
        loss = loss_fn(logits, batch["label"])
        assert torch.isfinite(loss)
        loss.backward()
        optimizer.step()

    weight = model.frame_model.conv1.weight
    assert not torch.equal(weight, original)
    assert optimizer.state[weight]["step"].item() == 2
