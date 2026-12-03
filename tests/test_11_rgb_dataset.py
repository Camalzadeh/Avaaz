import pytest
import torch
from torch.utils.data import DataLoader

from avaaz.data.datasets import ImageDataset, collate_rgb
from avaaz.models.rgb import SmallCNN


@pytest.fixture(scope="module")
def rgb_train(mini_pipeline):
    return ImageDataset(
        mini_pipeline.manifest,
        {
            "kaggle": mini_pipeline.splits / "kaggle.csv",
            "azslfs": mini_pipeline.splits / "azslfs.csv",
        },
        kaggle_root=mini_pipeline.raw.kaggle,
        azslfs_zip=mini_pipeline.raw.zenodo,
        split="train",
        frames_per_video=2,
    )


def test_dataset_loads_image_video_and_zip_sample(rgb_train):
    rows = rgb_train.rows
    kaggle_image_index = rows.index[(rows["source"] == "kaggle") & (rows["media"] == "image")][0]
    kaggle_video_index = rows.index[(rows["source"] == "kaggle") & (rows["media"] == "video")][0]
    zip_image_index = rows.index[(rows["source"] == "azslfs") & (rows["media"] == "image")][0]

    assert rgb_train[kaggle_image_index]["x"].shape == (3, 224, 224)
    assert rgb_train[kaggle_video_index]["x"].shape == (2, 3, 224, 224)
    assert rgb_train[zip_image_index]["x"].shape == (3, 224, 224)


def test_small_cnn_outputs_logits_for_images_videos_and_masked_batches():
    model = SmallCNN().eval()
    images = torch.randn(3, 3, 224, 224)
    videos = torch.randn(2, 4, 3, 224, 224)
    with torch.no_grad():
        assert model(images).shape == (3, 32)
        assert model(videos).shape == (2, 32)
        mask = torch.tensor([[True, True, False, False], [True, True, True, False]])
        assert model(videos, mask=mask).shape == (2, 32)


def test_one_epoch_on_mini_training_split(rgb_train):
    loader = DataLoader(rgb_train, batch_size=128, shuffle=False, collate_fn=collate_rgb)
    model = SmallCNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = torch.nn.CrossEntropyLoss()
    model.train()
    batches = 0
    for batch in loader:
        optimizer.zero_grad(set_to_none=True)
        logits = model(batch["x"], mask=batch["mask"])
        loss = criterion(logits, batch["label"])
        loss.backward()
        optimizer.step()
        batches += 1
    assert batches > 0
