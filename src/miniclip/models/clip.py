import math
from typing import Any

import lightning as L
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from miniclip.evaluation import RetrievalEvaluator
from miniclip.models.projection import ProjectionHead


class CLIPModule(L.LightningModule):
    def __init__(
        self,
        image_tower: nn.Module,
        text_tower: nn.Module,
        image_projection: ProjectionHead,
        text_projection: ProjectionHead,
        evaluator: RetrievalEvaluator | None = None,
        lr: float = 1e-3,
        weight_decay: float = 1e-2,
        init_temperature: float = 0.07,
    ) -> None:
        super().__init__()
        if image_projection.out_dim != text_projection.out_dim:
            raise ValueError(
                f"Projection dimensions must match, got {image_projection.out_dim} "
                f"and {text_projection.out_dim}"
            )

        self.save_hyperparameters(
            ignore=["image_tower", "text_tower", "image_projection", "text_projection", "evaluator"]
        )

        self.image_tower = image_tower
        self.text_tower = text_tower
        self.image_projection = image_projection
        self.text_projection = text_projection
        self.evaluator = evaluator or RetrievalEvaluator()

        # Uczony parametr temperatury (skaluje kosinus przed softmaxem)
        self.logit_scale = nn.Parameter(
            torch.tensor(math.log(1.0 / init_temperature), dtype=torch.float32)
        )

        # Bufory na embeddingi zbierane w trakcie epoki walidacyjnej
        self._val_image_embeds: list[Tensor] = []
        self._val_text_embeds: list[Tensor] = []
        self._val_image_ids: list[str] = []

    def encode_image(self, images: Tensor) -> Tensor:
        features = self.image_tower(images)
        return self.image_projection(features)

    def encode_text(self, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
        features = self.text_tower(input_ids, attention_mask)
        return self.text_projection(features)

    def forward(
        self, images: Tensor, input_ids: Tensor, attention_mask: Tensor
    ) -> tuple[Tensor, Tensor]:
        image_embeds = self.encode_image(images)
        text_embeds = self.encode_text(input_ids, attention_mask)
        return image_embeds, text_embeds

    def _compute_clip_loss(
        self, image_embeds: Tensor, text_embeds: Tensor
    ) -> tuple[Tensor, Tensor]:
        logit_scale = self.logit_scale.exp()
        logits_per_image = logit_scale * (image_embeds @ text_embeds.T)
        logits_per_text = logits_per_image.T

        targets = torch.arange(len(image_embeds), device=self.device)
        loss_i2t = F.cross_entropy(logits_per_image, targets)
        loss_t2i = F.cross_entropy(logits_per_text, targets)
        loss = 0.5 * (loss_i2t + loss_t2i)
        return loss, logit_scale

    def training_step(self, batch: dict[str, Any], batch_idx: int) -> Tensor:
        image_embeds, text_embeds = self(
            batch["image"], batch["input_ids"], batch["attention_mask"]
        )
        loss, logit_scale = self._compute_clip_loss(image_embeds, text_embeds)

        self.log("train/loss", loss, prog_bar=True, on_step=True, on_epoch=True, batch_size=len(image_embeds))
        self.log("train/logit_scale", logit_scale, on_step=False, on_epoch=True, batch_size=len(image_embeds))
        return loss

    def validation_step(self, batch: dict[str, Any], batch_idx: int) -> None:
        image_embeds, text_embeds = self(
            batch["image"], batch["input_ids"], batch["attention_mask"]
        )
        loss, _ = self._compute_clip_loss(image_embeds, text_embeds)
        self.log("val/loss", loss, prog_bar=True, on_step=False, on_epoch=True, batch_size=len(image_embeds))

        self._val_image_embeds.append(image_embeds.detach().cpu())
        self._val_text_embeds.append(text_embeds.detach().cpu())
        self._val_image_ids.extend(batch["image_id"])

    def on_validation_epoch_end(self) -> None:
        if not self._val_image_embeds:
            return

        all_img_embeds = torch.cat(self._val_image_embeds, dim=0)
        all_txt_embeds = torch.cat(self._val_text_embeds, dim=0)

        unique_img_embeds: list[Tensor] = []
        unique_image_ids: list[str] = []
        seen_image_ids: set[str] = set()

        for row_idx, img_id in enumerate(self._val_image_ids):
            if img_id not in seen_image_ids:
                seen_image_ids.add(img_id)
                unique_image_ids.append(img_id)
                unique_img_embeds.append(all_img_embeds[row_idx])

        results = self.evaluator.evaluate(
            image_embeddings=torch.stack(unique_img_embeds, dim=0),
            text_embeddings=all_txt_embeds,
            image_ids=unique_image_ids,
            caption_image_ids=self._val_image_ids,
        )

        prefix_by_direction = {
            "image_to_text": "i2t",
            "text_to_image": "t2i",
        }
        for direction, result in results.items():
            prefix = prefix_by_direction.get(direction, direction)
            for metric_name, value in result["metrics"].items():
                name = f"{prefix}_{metric_name}"
                self.log(f"val/{name}", value, prog_bar=(name in {"i2t_r@1", "t2i_r@1"}))

        self._val_image_embeds.clear()
        self._val_text_embeds.clear()
        self._val_image_ids.clear()

    def configure_optimizers(self) -> torch.optim.Optimizer:
        return torch.optim.AdamW(
            self.parameters(),
            lr=self.hparams.lr,
            weight_decay=self.hparams.weight_decay,
        )