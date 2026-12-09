import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader

from miniclip.data.datamodule import CLIPDataModule
from miniclip.data.dataset import ImageTextDataset

pytestmark = pytest.mark.usefixtures("local_tokenizer")


def test_single_item() -> None:
    df = pd.read_csv("data/sample/captions.csv")
    ds = ImageTextDataset(df=df, images_dir="data/sample/images")

    assert len(ds) == 25
    item = ds[0]

    assert item["image"].shape == (3, 128, 128)
    assert item["image"].dtype == torch.float32
    assert item["input_ids"].shape == (32,)
    assert item["input_ids"].dtype == torch.long
    assert item["attention_mask"].shape == (32,)
    assert item["attention_mask"].dtype == torch.long


def test_dataloader_batch() -> None:
    df = pd.read_csv("data/sample/captions.csv")
    ds = ImageTextDataset(df=df, images_dir="data/sample/images")

    loader = DataLoader(ds, batch_size=4, shuffle=False)
    batch = next(iter(loader))

    assert batch["image"].shape == (4, 3, 128, 128)
    assert batch["input_ids"].shape == (4, 32)
    assert batch["attention_mask"].shape == (4, 32)


def test_clip_datamodule() -> None:
    dm = CLIPDataModule(
        images_dir="data/sample/images",
        captions_file="data/sample/captions.csv",
        batch_size=4,
        val_split=0.2,
        seed=42,
    )
    dm.setup()

    assert len(dm.train_set) == 20
    assert len(dm.val_set) == 5

    # Check data leakage between train and validation sets
    train_images = set(dm.train_set.df["image"])
    val_images = set(dm.val_set.df["image"])
    assert train_images.isdisjoint(val_images)

    train_batch = next(iter(dm.train_dataloader()))
    val_batch = next(iter(dm.val_dataloader()))

    assert train_batch["image"].shape == (4, 3, 128, 128)
    assert train_batch["input_ids"].shape == (4, 32)
    assert val_batch["image"].shape == (4, 3, 128, 128)
    assert val_batch["input_ids"].shape == (4, 32)
