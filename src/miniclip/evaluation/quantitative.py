from collections.abc import Sequence

import torch
from torch import Tensor


class RetrievalEvaluator:
    def __init__(
        self,
        ks: Sequence[int] = (1, 5, 10),
        ndcg_ks: Sequence[int] = (5, 10),
    ) -> None:
        self.ks = ks
        self.ndcg_ks = ndcg_ks

    @torch.no_grad()
    def evaluate(
        self,
        image_embeddings: Tensor,
        text_embeddings: Tensor,
        image_ids: Sequence[str],
        caption_image_ids: Sequence[str],
    ) -> dict:
        """Rank the gallery by cosine similarity.

        Args:
            image_embeddings: L2-normalized image vectors [images, dim].
            text_embeddings: L2-normalized caption vectors [captions, dim].
            image_ids: Unique IDs aligned with image rows.
            caption_image_ids: Target image IDs aligned with caption rows.
        """
        if len(image_ids) != len(image_embeddings) or len(set(image_ids)) != len(image_ids):
            raise ValueError("image_ids must be unique and match the embedding count")
        caption_image_indices = _caption_image_indices(
            image_ids, caption_image_ids, len(text_embeddings)
        )

        scores = image_embeddings @ text_embeddings.T

        image_indices = torch.arange(len(image_embeddings), device=scores.device)
        caption_image_indices = torch.tensor(
            caption_image_indices, device=scores.device
        )
        return {
            "image_to_text": self._score_direction(
                scores, image_indices, caption_image_indices, self.ndcg_ks
            ),
            "text_to_image": self._score_direction(
                scores.T, caption_image_indices, image_indices
            ),
        }

    def _score_direction(
        self,
        scores: Tensor,
        query_image_indices: Tensor,
        gallery_image_indices: Tensor,
        ndcg_ks: tuple[int, ...] = (),
    ) -> dict:
        num_queries, gallery_size = scores.shape
        ranked = scores.argsort(dim=1, descending=True)
        matches = query_image_indices[:, None] == gallery_image_indices[ranked]
        first_rank = matches.to(torch.int8).argmax(dim=1) + 1
        positive_counts = matches.sum(dim=1)

        metrics = {"mrr": first_rank.float().reciprocal().mean().item()}
        metrics.update(
            {
                f"r@{k}": (matches[:, :k].sum(dim=1) / positive_counts).mean().item()
                for k in self.ks
            }
        )
        valid_ndcg_ks = tuple(k for k in ndcg_ks if k <= gallery_size)
        metrics.update(_ndcg(matches, positive_counts, valid_ndcg_ks))

        return {
            "metrics": metrics,
            "num_queries": num_queries,
            "gallery_size": gallery_size,
        }

def _caption_image_indices(
    image_ids: Sequence[str], caption_image_ids: Sequence[str], num_captions: int
) -> list[int]:
    if len(caption_image_ids) != num_captions or set(caption_image_ids) != set(image_ids):
        raise ValueError("caption_image_ids must match caption count and image IDs")
    
    image_index_by_id = {image_id: i for i, image_id in enumerate(image_ids)}
    return [image_index_by_id[image_id] for image_id in caption_image_ids]


def _ndcg(matches: Tensor, positive_counts: Tensor, ks: tuple[int, ...]) -> dict[str, float]:
    if not ks:
        return {}
    ranks = torch.arange(2, ks[-1] + 2, device=matches.device, dtype=torch.float32)
    discounts = ranks.log2().reciprocal()
    ideal_dcg = discounts.cumsum(dim=0)
    metrics = {}
    for k in ks:
        dcg = (matches[:, :k] * discounts[:k]).sum(dim=1)
        ideal = ideal_dcg[positive_counts.clamp(max=k) - 1]
        metrics[f"ndcg@{k}"] = (dcg / ideal).mean().item()
    return metrics
