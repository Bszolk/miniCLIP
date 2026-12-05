from typing import Any

import lightning as L
import pytest
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset

from miniclip.models.clip import CLIPModule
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


class DummyEvaluator:
    def __init__(self) -> None:
        self.last_call: dict[str, Any] = {}

    def evaluate(
        self,
        image_embeddings: Tensor,
        text_embeddings: Tensor,
        image_ids: list[str],
        caption_image_ids: list[str],
    ) -> dict[str, Any]:
        self.last_call = {
            "image_embeddings": image_embeddings,
            "text_embeddings": text_embeddings,
            "image_ids": list(image_ids),
            "caption_image_ids": list(caption_image_ids),
        }
        return {
            "image_to_text": {"metrics": {"r@1": 0.5, "mrr": 0.5}, "num_queries": len(image_ids), "gallery_size": len(caption_image_ids)},
            "text_to_image": {"metrics": {"r@1": 0.5, "mrr": 0.5}, "num_queries": len(caption_image_ids), "gallery_size": len(image_ids)},
        }


class DummyClipDataset(Dataset):
    def __len__(self) -> int:
        return 4

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return {
            "image": torch.randn(3, 8, 8),
            "input_ids": torch.randint(0, 50, (6,)),
            "attention_mask": torch.ones(6, dtype=torch.long),
            "image_id": f"img_{idx // 2}.jpg",  # 2 unikalne zdjęcia po 2 opisy
        }


@pytest.fixture
def clip_module() -> CLIPModule:
    return CLIPModule(
        image_tower=DummyImageTower(out_dim=32),
        text_tower=DummyTextTower(out_dim=24),
        image_projection=ProjectionHead(in_dim=32, dims=[16]),
        text_projection=ProjectionHead(in_dim=24, dims=[16]),
        evaluator=DummyEvaluator(),
    )


def test_init_raises_on_mismatched_projection_dims() -> None:
    with pytest.raises(ValueError, match="Projection dimensions must match"):
        CLIPModule(
            image_tower=DummyImageTower(out_dim=32),
            text_tower=DummyTextTower(out_dim=24),
            image_projection=ProjectionHead(in_dim=32, dims=[16]),
            text_projection=ProjectionHead(in_dim=24, dims=[32]),
        )


def test_encode_image_and_text_independently(clip_module: CLIPModule) -> None:
    images = torch.randn(3, 3, 8, 8)
    input_ids = torch.randint(0, 50, (5, 6))
    attention_mask = torch.ones(5, 6, dtype=torch.long)

    img_emb = clip_module.encode_image(images)
    txt_emb = clip_module.encode_text(input_ids, attention_mask)

    assert img_emb.shape == (3, 16)
    assert txt_emb.shape == (5, 16)
    assert torch.allclose(img_emb.norm(dim=-1), torch.ones(3), atol=1e-5)
    assert torch.allclose(txt_emb.norm(dim=-1), torch.ones(5), atol=1e-5)


def test_clip_loss_and_gradients(clip_module: CLIPModule) -> None:
    images = torch.randn(4, 3, 8, 8)
    input_ids = torch.randint(0, 50, (4, 6))
    attention_mask = torch.ones(4, 6, dtype=torch.long)

    img_emb, txt_emb = clip_module(images, input_ids, attention_mask)
    loss, logit_scale = clip_module._compute_clip_loss(img_emb, txt_emb)

    assert loss.ndim == 0
    assert torch.isfinite(loss)
    assert logit_scale.item() <= 100.0

    loss.backward()
    assert clip_module.logit_scale.grad is not None


def test_validation_deduplication_and_buffer_cleanup(
    clip_module: CLIPModule, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(clip_module, "log", lambda *args, **kwargs: None)

    batch = {
        "image": torch.randn(4, 3, 8, 8),
        "input_ids": torch.randint(0, 50, (4, 6)),
        "attention_mask": torch.ones(4, 6, dtype=torch.long),
        "image_id": ["pies.jpg", "pies.jpg", "kot.jpg", "kot.jpg"],
    }

    clip_module.validation_step(batch, batch_idx=0)
    clip_module.on_validation_epoch_end()

    called = clip_module.evaluator.last_call
    assert called["image_embeddings"].shape == (2, 16)
    assert called["text_embeddings"].shape == (4, 16)
    assert called["image_ids"] == ["pies.jpg", "kot.jpg"]
    assert called["caption_image_ids"] == ["pies.jpg", "pies.jpg", "kot.jpg", "kot.jpg"]

    assert clip_module._val_image_embeds == []
    assert clip_module._val_text_embeds == []
    assert clip_module._val_image_ids == []


def test_trainer_fast_dev_run(clip_module: CLIPModule) -> None:
    loader = DataLoader(DummyClipDataset(), batch_size=2)
    trainer = L.Trainer(
        fast_dev_run=True,
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
    )
    trainer.fit(clip_module, train_dataloaders=loader, val_dataloaders=loader)