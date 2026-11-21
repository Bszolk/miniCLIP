import torch
from torch import Tensor
from torch.nn import functional as F


def clip_contrastive_loss(
    image_embeddings: Tensor,
    text_embeddings: Tensor,
    *,
    temperature: float = 0.1,
) -> Tensor:
    if image_embeddings.shape != text_embeddings.shape:
        raise ValueError(f"Embeddings must have the same [batch, embedding_dim] shape. \
                         Current shapes: img_shape={image_embeddings.shape}, text_shape{text_embeddings.shape}")
    batch_size, _ = image_embeddings.shape

    logits = (image_embeddings @ text_embeddings.T) / temperature  # [B, B]
    targets = torch.arange(batch_size, device=logits.device)

    image_to_text = F.cross_entropy(logits, targets)
    text_to_image = F.cross_entropy(logits.T, targets)
    return (image_to_text + text_to_image) / 2
