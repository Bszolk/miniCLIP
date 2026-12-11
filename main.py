import hydra
import lightning as L
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf


@hydra.main(version_base="1.3", config_path="conf", config_name="config")
def main(config: DictConfig) -> None:
    print(OmegaConf.to_yaml(config, resolve=True), end="")

    L.seed_everything(config.seed, workers=True)

    datamodule = instantiate(config.data)
    module = instantiate(config.training)
    callbacks = [instantiate(cb) for cb in config.callbacks.values()]
    trainer = instantiate(config.trainer, callbacks=callbacks)

    if trainer.logger is not None:
        trainer.logger.log_hyperparams(OmegaConf.to_container(config, resolve=True))

    trainer.fit(model=module, datamodule=datamodule)


if __name__ == "__main__":
    main()