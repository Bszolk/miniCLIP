from pathlib import Path

import pandas as pd
from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset
from torchvision import transforms
from transformers import AutoTokenizer


class ImageTextDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        images_dir: str | Path,
        tokenizer_name: str = "bert-base-uncased",
        max_length: int = 32,
        image_size: int = 128,
        augment: bool = False,
        horizontal_flip_prob: float = 0.5,
        color_jitter: float = 0.1,
        random_resized_crop: bool = True,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.images_dir = Path(images_dir)
        self.max_length = max_length

        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        self.random_resized_crop = augment and random_resized_crop
        if self.random_resized_crop:
            spatial_transforms = [
                transforms.RandomResizedCrop(
                    image_size, scale=(0.8, 1.0), ratio=(0.9, 1.1)
                ),
            ]
        else:
            spatial_transforms = [
                transforms.Resize(image_size),
                transforms.CenterCrop(image_size),
            ]

        image_transforms = []
        if augment and horizontal_flip_prob > 0:
            image_transforms.append(
                transforms.RandomHorizontalFlip(p=horizontal_flip_prob)
            )
        if augment and color_jitter > 0:
            image_transforms.append(
                transforms.ColorJitter(
                    brightness=color_jitter,
                    contrast=color_jitter,
                    saturation=color_jitter,
                )
            )
        image_transforms.extend(
            [
                *spatial_transforms,
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.5, 0.5, 0.5],
                    std=[0.5, 0.5, 0.5],
                ),
            ]
        )
        self.transform = transforms.Compose(image_transforms)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict[str, Tensor | str]:
        row = self.df.iloc[idx]
        image_id = str(row["image"])
        image_path = self.images_dir / image_id

        with Image.open(image_path) as img:
            image = img.convert("RGB")
            if self.random_resized_crop:
                image = transforms.RandomCrop(min(image.size))(image)
            image = self.transform(image)

        encoded = self.tokenizer(
            str(row["caption"]),
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )

        return {
            "image": image,
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
            "image_id": image_id,
        }
