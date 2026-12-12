from typing import Any

import lightning as L
import torch
from torch import Tensor

from miniclip.loss import clip_contrastive_loss
from miniclip.models.clip import CLIPModel


class CLIPTrainingModule(L.LightningModule):
    def __init__(
        self,
        model: CLIPModel,
        lr: float = 1e-3,
        weight_decay: float = 1e-2,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(ignore=["model"])
        self.model = model

    def forward(
        self, images: Tensor, input_ids: Tensor, attention_mask: Tensor
    ) -> tuple[Tensor, Tensor]:
        return self.model(images, input_ids, attention_mask)

    def training_step(self, batch: dict[str, Any], batch_idx: int) -> Tensor:
        image_embeds, text_embeds = self(
            batch["image"], batch["input_ids"], batch["attention_mask"]
        )
        logit_scale = self.model.logit_scale.exp()
        loss = clip_contrastive_loss(
            image_embeds, text_embeds, temperature=1.0 / logit_scale
        )

        self.log("train/loss", loss, prog_bar=True, on_step=True, on_epoch=True, batch_size=len(image_embeds))
        self.log("train/logit_scale", logit_scale, on_step=False, on_epoch=True, batch_size=len(image_embeds))
        return loss

    def validation_step(self, batch: dict[str, Any], batch_idx: int) -> dict[str, Tensor]:
        image_embeds, text_embeds = self(
            batch["image"], batch["input_ids"], batch["attention_mask"]
        )
        loss = clip_contrastive_loss(
            image_embeds, text_embeds, temperature=1.0 / self.model.logit_scale.exp()
        )
        self.log("val/loss", loss, prog_bar=True, on_step=False, on_epoch=True, batch_size=len(image_embeds))

        return {
            "image_embeds": image_embeds.detach().cpu(),
            "text_embeds": text_embeds.detach().cpu(),
        }

    def configure_optimizers(self) -> torch.optim.Optimizer:
        return torch.optim.AdamW(
            self.parameters(),
            lr=self.hparams.lr,
            weight_decay=self.hparams.weight_decay,
        )