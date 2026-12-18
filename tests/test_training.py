from collections.abc import Sequence
from typing import Any

import lightning as L
import pytest
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset

from miniclip.evaluation import RetrievalEvaluator
from miniclip.models.clip import CLIPModel
from miniclip.models.projection import ProjectionHead
from miniclip.training import CLIPTrainingModule, RetrievalCallback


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


class DummyEvaluator(RetrievalEvaluator):
    def __init__(self) -> None:
        super().__init__()
        self.last_call: dict[str, Any] | None = None

    def evaluate(
        self,
        image_embeddings: Tensor,
        text_embeddings: Tensor,
        image_ids: Sequence[str],
        caption_image_ids: Sequence[str],
    ) -> dict[str, Any]:
        self.last_call = {
            "image_embeddings": image_embeddings,
            "text_embeddings": text_embeddings,
            "image_ids": list(image_ids),
            "caption_image_ids": list(caption_image_ids),
        }
        return {
            "image_to_text": {
                "metrics": {"r@1": 0.5, "mrr": 0.75},
                "num_queries": len(image_ids),
                "gallery_size": len(caption_image_ids),
            },
            "text_to_image": {
                "metrics": {"r@1": 0.25, "mrr": 0.5},
                "num_queries": len(caption_image_ids),
                "gallery_size": len(image_ids),
            },
        }


class DummyClipDataset(Dataset):
    def __len__(self) -> int:
        return 4

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return {
            "image": torch.randn(3, 8, 8),
            "input_ids": torch.randint(0, 50, (6,)),
            "attention_mask": torch.ones(6, dtype=torch.long),
            "image_id": f"img_{idx // 2}.jpg",
        }


@pytest.fixture
def trainer() -> L.Trainer:
    return L.Trainer(accelerator="cpu", logger=False, enable_checkpointing=False)


@pytest.fixture
def training_module() -> CLIPTrainingModule:
    model = CLIPModel(
        image_tower=DummyImageTower(out_dim=32),
        text_tower=DummyTextTower(out_dim=24),
        image_projection=ProjectionHead(in_dim=32, dims=[16]),
        text_projection=ProjectionHead(in_dim=24, dims=[16]),
    )
    return CLIPTrainingModule(model=model, lr=5e-4, weight_decay=1e-3)


def _sample_batch() -> dict[str, Any]:
    return {
        "image": torch.randn(4, 3, 8, 8),
        "input_ids": torch.randint(0, 50, (4, 6)),
        "attention_mask": torch.ones(4, 6, dtype=torch.long),
        "image_id": ["pies.jpg", "pies.jpg", "kot.jpg", "kot.jpg"],
    }


def test_training_step_logs_and_backpropagates_logit_scale(
    training_module: CLIPTrainingModule, monkeypatch: pytest.MonkeyPatch
) -> None:
    logged: dict[str, Any] = {}
    monkeypatch.setattr(
        training_module, "log", lambda name, value, **kwargs: logged.setdefault(name, value)
    )

    loss = training_module.training_step(_sample_batch(), batch_idx=0)

    assert loss.ndim == 0
    assert torch.isfinite(loss)
    assert "train/loss" in logged
    assert "train/logit_scale" in logged

    loss.backward()
    assert training_module.model.logit_scale.grad is not None


def test_validation_step_returns_detached_cpu_embeddings(
    training_module: CLIPTrainingModule, monkeypatch: pytest.MonkeyPatch
) -> None:
    logged: dict[str, Any] = {}
    monkeypatch.setattr(
        training_module, "log", lambda name, value, **kwargs: logged.setdefault(name, value)
    )

    outputs = training_module.validation_step(_sample_batch(), batch_idx=0)

    assert "val/loss" in logged
    assert outputs["image_embeds"].shape == (4, 16)
    assert outputs["text_embeds"].shape == (4, 16)
    assert not outputs["image_embeds"].requires_grad
    assert not outputs["text_embeds"].requires_grad
    assert outputs["image_embeds"].device.type == "cpu"
    assert outputs["text_embeds"].device.type == "cpu"


def test_configure_optimizers(training_module: CLIPTrainingModule) -> None:
    optimizer = training_module.configure_optimizers()

    assert isinstance(optimizer, torch.optim.AdamW)
    assert optimizer.defaults["lr"] == pytest.approx(5e-4)
    assert optimizer.defaults["weight_decay"] == pytest.approx(1e-3)


def test_retrieval_callback_deduplication_logging_and_cleanup(
    training_module: CLIPTrainingModule, trainer: L.Trainer, monkeypatch: pytest.MonkeyPatch
) -> None:
    logged: dict[str, tuple[float, bool]] = {}
    monkeypatch.setattr(
        training_module,
        "log",
        lambda name, value, prog_bar=False, **kwargs: logged.__setitem__(
            name, (value, prog_bar)
        ),
    )

    evaluator = DummyEvaluator()
    callback = RetrievalCallback(evaluator=evaluator)
    batch = _sample_batch()

    outputs = training_module.validation_step(batch, batch_idx=0)
    callback.on_validation_batch_end(trainer, training_module, outputs, batch, batch_idx=0)
    callback.on_validation_epoch_end(trainer, training_module)

    assert evaluator.last_call is not None
    assert evaluator.last_call["image_embeddings"].shape == (2, 16)
    assert evaluator.last_call["text_embeddings"].shape == (4, 16)
    assert evaluator.last_call["image_ids"] == ["pies.jpg", "kot.jpg"]
    assert evaluator.last_call["caption_image_ids"] == [
        "pies.jpg",
        "pies.jpg",
        "kot.jpg",
        "kot.jpg",
    ]

    assert logged["val/i2t_r@1"] == (0.5, True)
    assert logged["val/t2i_r@1"] == (0.25, True)
    assert logged["val/i2t_mrr"] == (0.75, False)
    assert logged["val/t2i_mrr"] == (0.5, False)

    assert callback._image_embeds == []
    assert callback._text_embeds == []
    assert callback._image_ids == []


def test_retrieval_callback_skips_sanity_checking(
    training_module: CLIPTrainingModule, trainer: L.Trainer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(training_module, "log", lambda *args, **kwargs: None)

    evaluator = DummyEvaluator()
    callback = RetrievalCallback(evaluator=evaluator)
    trainer.sanity_checking = True
    batch = _sample_batch()

    outputs = training_module.validation_step(batch, batch_idx=0)
    callback.on_validation_batch_end(trainer, training_module, outputs, batch, batch_idx=0)
    callback.on_validation_epoch_end(trainer, training_module)

    assert evaluator.last_call is None
    assert callback._image_embeds == []
    assert callback._text_embeds == []
    assert callback._image_ids == []


def test_trainer_fast_dev_run_with_retrieval_callback(
    training_module: CLIPTrainingModule,
) -> None:
    evaluator = DummyEvaluator()
    callback = RetrievalCallback(evaluator=evaluator)
    loader = DataLoader(DummyClipDataset(), batch_size=2)
    trainer = L.Trainer(
        fast_dev_run=True,
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        callbacks=[callback],
    )
    trainer.fit(training_module, train_dataloaders=loader, val_dataloaders=loader)

    assert evaluator.last_call is not None
    assert callback._image_embeds == []
