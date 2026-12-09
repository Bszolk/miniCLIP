from pathlib import Path

import torch
import torchtest2
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from torchtest2.plugins.lightning import LightningPlugin


def test_training_batch_with_torchtest2(local_tokenizer):
    config_dir = Path(__file__).resolve().parents[1] / "conf"
    with initialize_config_dir(version_base="1.3", config_dir=str(config_dir)):
        config = compose(config_name="config")

    torch.manual_seed(config.seed)
    datamodule = instantiate(config.data)
    datamodule.setup("fit")
    datamodule.train_set.df = datamodule.train_set.df.drop_duplicates("image")
    batch = next(iter(datamodule.train_dataloader()))
    assert len(set(batch["image_id"])) == len(batch["image_id"]) > 1

    model = instantiate(config.model.clip)
    inputs = {
        "images": batch["image"],
        "input_ids": batch["input_ids"],
        "attention_mask": batch["attention_mask"],
    }
    plugin = LightningPlugin(
        make_batch=lambda inputs, targets: {
            "image": inputs["images"],
            "input_ids": inputs["input_ids"],
            "attention_mask": inputs["attention_mask"],
        }
    )
    report = torchtest2.check_model(model, inputs, plugin=plugin, overfit_steps=100)
    print(report)

    for check in (
        "forward",
        "loss",
        "gradient_flow",
        "params_change",
        "optimizer_coverage",
        "overfit_batch",
    ):
        assert report[check].status == torchtest2.Status.PASS, str(report)
