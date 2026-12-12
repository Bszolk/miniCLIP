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
    assert item["image_id"] == str(df.iloc[0]["image"])


def test_dataloader_batch() -> None:
    df = pd.read_csv("data/sample/captions.csv")
    ds = ImageTextDataset(df=df, images_dir="data/sample/images")

    loader = DataLoader(ds, batch_size=4, shuffle=False)
    batch = next(iter(loader))

    assert batch["image"].shape == (4, 3, 128, 128)
    assert batch["input_ids"].shape == (4, 32)
    assert batch["attention_mask"].shape == (4, 32)
    assert len(batch["image_id"]) == 4
    assert all(isinstance(image_id, str) for image_id in batch["image_id"])


def test_clip_datamodule() -> None:
    dm = CLIPDataModule(
        images_dir="data/sample/images",
        captions_file="data/sample/captions.csv",
        batch_size=4,
        val_split=0.2,
        test_split=0.15,
        seed=42,
    )
    dm.setup()

    assert len(dm.train_set) == 15
    assert len(dm.val_set) == 5
    assert len(dm.test_set) == 5

    # Check there is no image leakage across train, validation, and test sets
    train_images = set(dm.train_set.df["image"])
    val_images = set(dm.val_set.df["image"])
    test_images = set(dm.test_set.df["image"])
    assert train_images.isdisjoint(val_images)
    assert train_images.isdisjoint(test_images)
    assert val_images.isdisjoint(test_images)

    train_batch = next(iter(dm.train_dataloader()))
    val_batch = next(iter(dm.val_dataloader()))
    test_batch = next(iter(dm.test_dataloader()))

    for batch in (train_batch, val_batch, test_batch):
        assert batch["image"].shape == (4, 3, 128, 128)
        assert batch["input_ids"].shape == (4, 32)
        assert len(batch["image_id"]) == 4


def test_clip_datamodule_zero_test_split() -> None:
    dm = CLIPDataModule(
        images_dir="data/sample/images",
        captions_file="data/sample/captions.csv",
        batch_size=4,
        val_split=0.2,
        test_split=0.0,
        seed=42,
    )
    dm.setup()

    assert len(dm.train_set) == 20
    assert len(dm.val_set) == 5
    assert len(dm.test_set) == 0


def test_clip_datamodule_invalid_splits_raise() -> None:
    with pytest.raises(ValueError, match="val_split \\+ test_split must be less than 1.0"):
        CLIPDataModule(val_split=0.5, test_split=0.5)
