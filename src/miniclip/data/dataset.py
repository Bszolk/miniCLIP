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
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.images_dir = Path(images_dir)
        self.max_length = max_length

        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        self.transform = transforms.Compose(
            [
                transforms.Resize(image_size),
                transforms.CenterCrop(image_size),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.5, 0.5, 0.5],
                    std=[0.5, 0.5, 0.5],
                ),
            ]
        )

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict[str, Tensor | str]:
        row = self.df.iloc[idx]
        image_id = str(row["image"])
        image_path = self.images_dir / image_id

        with Image.open(image_path) as img:
            image = self.transform(img.convert("RGB"))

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