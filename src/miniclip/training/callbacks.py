from typing import Any

import lightning as L
import torch
from lightning.pytorch.callbacks import Callback
from torch import Tensor

from miniclip.evaluation import RetrievalEvaluator


class RetrievalCallback(Callback):
    def __init__(
        self, evaluator: RetrievalEvaluator | None = None, keep_embeddings: bool = False
    ) -> None:
        self.keep_embeddings = keep_embeddings
        self.gallery: dict[str, Any] | None = None
        self.evaluator = evaluator or RetrievalEvaluator()
        self._image_embeds: list[Tensor] = []
        self._text_embeds: list[Tensor] = []
        self._image_ids: list[str] = []

    def on_validation_batch_end(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
        outputs: dict[str, Tensor],
        batch: dict[str, Any],
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        if trainer.sanity_checking:
            return
        self._image_embeds.append(outputs["image_embeds"])
        self._text_embeds.append(outputs["text_embeds"])
        self._image_ids.extend(batch["image_id"])

    def on_validation_epoch_end(
        self, trainer: L.Trainer, pl_module: L.LightningModule
    ) -> None:
        if trainer.sanity_checking or not self._image_embeds:
            return

        all_img_embeds = torch.cat(self._image_embeds, dim=0)
        all_txt_embeds = torch.cat(self._text_embeds, dim=0)
        unique_img_embeds, unique_image_ids = self._deduplicate(
            all_img_embeds, self._image_ids
        )

        gallery = {
            "image_embeddings": unique_img_embeds,
            "text_embeddings": all_txt_embeds,
            "image_ids": unique_image_ids,
            "caption_image_ids": self._image_ids,
        }
        results = self.evaluator.evaluate(**gallery)
        if self.keep_embeddings:
            self.gallery = gallery

        prefix_by_direction = {"image_to_text": "i2t", "text_to_image": "t2i"}
        for direction, result in results.items():
            prefix = prefix_by_direction.get(direction, direction)
            for metric_name, value in result["metrics"].items():
                name = f"{prefix}_{metric_name}"
                pl_module.log(f"val/{name}", value, prog_bar=(name in {"i2t_r@1", "t2i_r@1"}))

        self._image_embeds.clear()
        self._text_embeds.clear()
        self._image_ids = []

    @staticmethod
    def _deduplicate(
        embeddings: Tensor, image_ids: list[str]
    ) -> tuple[Tensor, list[str]]:
        unique_embeds: list[Tensor] = []
        unique_ids: list[str] = []
        seen: set[str] = set()

        for idx, img_id in enumerate(image_ids):
            if img_id not in seen:
                seen.add(img_id)
                unique_ids.append(img_id)
                unique_embeds.append(embeddings[idx])

        return torch.stack(unique_embeds, dim=0), unique_ids


class EpochSummaryCallback(Callback):
    def on_train_epoch_end(
        self, trainer: L.Trainer, pl_module: L.LightningModule
    ) -> None:
        if not trainer.is_global_zero:
            return

        metrics = trainer.callback_metrics
        names = ["train/loss_epoch"]
        names.extend(sorted(name for name in metrics if name.startswith("val/")))
        values = [f"{name}={metrics[name].item():.4f}" for name in names if name in metrics]
        print(f"Epoch {trainer.current_epoch + 1}: " + ", ".join(values), flush=True)
