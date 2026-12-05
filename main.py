import hydra
import lightning as L
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from lightning.pytorch.callbacks import ModelCheckpoint
from omegaconf import DictConfig, OmegaConf


@hydra.main(version_base="1.3", config_path="conf", config_name="config")
def main(config: DictConfig) -> None:
    print(OmegaConf.to_yaml(config, resolve=True), end="")

    out_dir = HydraConfig.get().runtime.output_dir
    L.seed_everything(config.seed, workers=True)

    datamodule = instantiate(config.data)
    model = instantiate(config.model.clip)

    checkpoint = ModelCheckpoint(
        dirpath=f"{out_dir}/checkpoints",
        monitor="val/loss",
        mode="min",
    )
    trainer = instantiate(config.trainer, callbacks=[checkpoint])

    if trainer.logger is not None:
        trainer.logger.log_hyperparams(OmegaConf.to_container(config, resolve=True))

    trainer.fit(model=model, datamodule=datamodule)


if __name__ == "__main__":
    main()