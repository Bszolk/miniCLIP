import hydra
from omegaconf import DictConfig, OmegaConf


@hydra.main(version_base="1.3", config_path="conf", config_name="config")
def main(config: DictConfig) -> None:
    print(OmegaConf.to_yaml(config, resolve=True), end="")


if __name__ == "__main__":
    main()
