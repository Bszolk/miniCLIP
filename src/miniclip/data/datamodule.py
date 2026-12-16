from pathlib import Path

import lightning as L
import pandas as pd
import torch
from torch.utils.data import DataLoader

from miniclip.data.dataset import ImageTextDataset


class CLIPDataModule(L.LightningDataModule):

    def __init__(
        self,
        images_dir: str | Path = "data/sample/images",
        captions_file: str | Path = "data/sample/captions.csv",
        tokenizer_name: str = "bert-base-uncased",
        max_length: int = 32,
        image_size: int = 128,
        batch_size: int = 4,
        val_split: float = 0.1,
        test_split: float = 0.15,
        num_workers: int = 0,
        seed: int = 42,
        horizontal_flip_prob: float = 0.5,
        color_jitter: float = 0.1,
        random_resized_crop: bool = True,
    ) -> None:
        super().__init__()
        if val_split + test_split >= 1.0:
            raise ValueError("val_split + test_split must be less than 1.0")
        self.save_hyperparameters()
        self.train_set: ImageTextDataset | None = None
        self.val_set: ImageTextDataset | None = None
        self.test_set: ImageTextDataset | None = None

    def _build_dataset(
        self, df: pd.DataFrame, augment: bool = False
    ) -> ImageTextDataset:
        return ImageTextDataset(
            df=df,
            images_dir=self.hparams.images_dir,
            tokenizer_name=self.hparams.tokenizer_name,
            max_length=self.hparams.max_length,
            image_size=self.hparams.image_size,
            augment=augment,
            horizontal_flip_prob=self.hparams.horizontal_flip_prob,
            color_jitter=self.hparams.color_jitter,
            random_resized_crop=self.hparams.random_resized_crop,
        )

    def setup(self, stage: str | None = None) -> None:
        df = pd.read_csv(self.hparams.captions_file)
        unique_images = df["image"].unique()

        generator = torch.Generator().manual_seed(self.hparams.seed)
        perm = torch.randperm(len(unique_images), generator=generator).tolist()
        shuffled_images = [unique_images[i] for i in perm]

        test_count = max(1, int(len(shuffled_images) * self.hparams.test_split)) if self.hparams.test_split > 0 else 0
        val_count = max(1, int(len(shuffled_images) * self.hparams.val_split)) if self.hparams.val_split > 0 else 0

        test_images = set(shuffled_images[:test_count])
        val_images = set(shuffled_images[test_count : test_count + val_count])

        test_df = df[df["image"].isin(test_images)].sample(frac=1.0, random_state=self.hparams.seed)
        val_df = df[df["image"].isin(val_images)].sample(frac=1.0, random_state=self.hparams.seed)
        train_df = df[~df["image"].isin(val_images | test_images)].sample(frac=1.0, random_state=self.hparams.seed)

        self.train_set = self._build_dataset(train_df, augment=True)
        self.val_set = self._build_dataset(val_df)
        self.test_set = self._build_dataset(test_df)

    def _loader(self, dataset: ImageTextDataset, shuffle: bool = False) -> DataLoader:
        return DataLoader(
            dataset,
            batch_size=self.hparams.batch_size,
            shuffle=shuffle,
            num_workers=self.hparams.num_workers,
            drop_last=shuffle,
        )

    def train_dataloader(self) -> DataLoader:
        return self._loader(self.train_set, shuffle=True)

    def val_dataloader(self) -> DataLoader:
        return self._loader(self.val_set, shuffle=False)

    def test_dataloader(self) -> DataLoader:
        return self._loader(self.test_set, shuffle=False)
