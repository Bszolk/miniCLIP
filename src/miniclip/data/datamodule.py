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
        val_split: float = 0.2,
        num_workers: int = 0,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()
        self.train_set: ImageTextDataset | None = None
        self.val_set: ImageTextDataset | None = None

    def setup(self, stage: str | None = None) -> None:
        df = pd.read_csv(self.hparams.captions_file)
        unique_images = df["image"].unique()

        generator = torch.Generator().manual_seed(self.hparams.seed)
        perm = torch.randperm(len(unique_images), generator=generator).tolist()
        shuffled_images = [unique_images[i] for i in perm]

        val_count = max(1, int(len(shuffled_images) * self.hparams.val_split))
        val_images = set(shuffled_images[:val_count])

        val_df = df[df["image"].isin(val_images)]
        train_df = df[~df["image"].isin(val_images)]

        self.train_set = ImageTextDataset(
            df=train_df,
            images_dir=self.hparams.images_dir,
            tokenizer_name=self.hparams.tokenizer_name,
            max_length=self.hparams.max_length,
            image_size=self.hparams.image_size,
        )
        self.val_set = ImageTextDataset(
            df=val_df,
            images_dir=self.hparams.images_dir,
            tokenizer_name=self.hparams.tokenizer_name,
            max_length=self.hparams.max_length,
            image_size=self.hparams.image_size,
        )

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