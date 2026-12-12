import math

import pytest
import torch
from torch import Tensor, nn

from miniclip.loss import clip_contrastive_loss
from miniclip.models.clip import CLIPModel
from miniclip.models.projection import ProjectionHead


class DummyImageTower(nn.Module):
    def __init__(self, out_dim: int = 32) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(3 * 8 * 8, out_dim))

    def forward(self, images: Tensor) -> Tensor:
        return self.net(images)


class DummyTextTower(nn.Module):
    def __init__(self, vocab_size: int = 50, out_dim: int = 24) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, out_dim)

    def forward(self, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
        return self.emb(input_ids).mean(dim=1)


@pytest.fixture
def clip_model() -> CLIPModel:
    return CLIPModel(
        image_tower=DummyImageTower(out_dim=32),
        text_tower=DummyTextTower(out_dim=24),
        image_projection=ProjectionHead(in_dim=32, dims=[16]),
        text_projection=ProjectionHead(in_dim=24, dims=[16]),
        init_temperature=0.07,
    )


def test_init_raises_on_mismatched_projection_dims() -> None:
    with pytest.raises(ValueError, match="Projection dimensions must match"):
        CLIPModel(
            image_tower=DummyImageTower(out_dim=32),
            text_tower=DummyTextTower(out_dim=24),
            image_projection=ProjectionHead(in_dim=32, dims=[16]),
            text_projection=ProjectionHead(in_dim=24, dims=[32]),
        )


def test_encode_image_and_text_independently(clip_model: CLIPModel) -> None:
    images = torch.randn(3, 3, 8, 8)
    input_ids = torch.randint(0, 50, (5, 6))
    attention_mask = torch.ones(5, 6, dtype=torch.long)

    img_emb = clip_model.encode_image(images)
    txt_emb = clip_model.encode_text(input_ids, attention_mask)

    assert img_emb.shape == (3, 16)
    assert txt_emb.shape == (5, 16)
    assert torch.allclose(img_emb.norm(dim=-1), torch.ones(3), atol=1e-5)
    assert torch.allclose(txt_emb.norm(dim=-1), torch.ones(5), atol=1e-5)


def test_forward_and_contrastive_loss_gradients(clip_model: CLIPModel) -> None:
    assert clip_model.logit_scale.item() == pytest.approx(math.log(1.0 / 0.07))

    images = torch.randn(4, 3, 8, 8)
    input_ids = torch.randint(0, 50, (4, 6))
    attention_mask = torch.ones(4, 6, dtype=torch.long)

    img_emb, txt_emb = clip_model(images, input_ids, attention_mask)
    logit_scale = clip_model.logit_scale.exp()
    loss = clip_contrastive_loss(img_emb, txt_emb, temperature=1.0 / logit_scale)

    assert img_emb.shape == (4, 16)
    assert txt_emb.shape == (4, 16)
    assert loss.ndim == 0
    assert torch.isfinite(loss)

    loss.backward()
    assert clip_model.logit_scale.grad is not None
    assert all(p.grad is not None for p in clip_model.parameters())
