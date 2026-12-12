import math

import torch
from torch import Tensor, nn

from miniclip.models.projection import ProjectionHead


class CLIPModel(nn.Module):
    def __init__(
        self,
        image_tower: nn.Module,
        text_tower: nn.Module,
        image_projection: ProjectionHead,
        text_projection: ProjectionHead,
        init_temperature: float = 0.07,
    ) -> None:
        super().__init__()
        if image_projection.out_dim != text_projection.out_dim:
            raise ValueError(
                f"Projection dimensions must match, got {image_projection.out_dim} "
                f"and {text_projection.out_dim}"
            )

        self.image_tower = image_tower
        self.text_tower = text_tower
        self.image_projection = image_projection
        self.text_projection = text_projection
        self.logit_scale = nn.Parameter(
            torch.tensor(math.log(1.0 / init_temperature), dtype=torch.float32)
        )

    def encode_image(self, images: Tensor) -> Tensor:
        return self.image_projection(self.image_tower(images))

    def encode_text(self, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
        return self.text_projection(self.text_tower(input_ids, attention_mask))

    def forward(
        self, images: Tensor, input_ids: Tensor, attention_mask: Tensor
    ) -> tuple[Tensor, Tensor]:
        return self.encode_image(images), self.encode_text(input_ids, attention_mask)
